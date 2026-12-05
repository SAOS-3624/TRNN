#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可插拔的支路表示：把「2n 个数代表什么」从代码里解耦（第五轮 §9 的落地）。

两种表示
--------
*bins*（现状，默认）
    选 n 个频点 → 复系数实化（幅值+相位，2n 个实数）；回溯时缺失频点**补零**。
    支撑 S 属于「冻结配置」（模板/密钥），不占每步带宽。

*poly*（新增，可选）
    幅度谱 `â(ω)` 与相位谱 `φ̂(ω)` 各一条 Chebyshev 多项式，系数总数恰为 2n
    （`d_a+d_φ = 2n−2`）；回溯时**整条谱由模型给出**（不再补零）。
    零学习参数：系数每步由信号闭式最小二乘现算，编解码两端同一函数、与 t 无关。

选择（`select_representation`）
    只用重建误差：一族自己的帧 → 拟合集上选 → 留出集验证 → 冻结成该族的密钥。
    无标签、无任务损失、不碰 A —— 与 §7 学频点模板同一套逻辑，只是从「选点」扩到「选表示」。
    实测（第五轮 §9.6）：18/18 格自动选择 = oracle，后悔 0.00 个百分点。

设计约束（不许破）
------------------
- `2n+2k=K` 不变：两种表示的维数都恰好 2n。
- 表示选择属于**配置**（冻结、两端共享），不是逐步缓存 ⇒ 不破「推理不外存」。
- `branch=None` 时 `cell.py` 走原路径，输出与备份版本逐位一致（单测钉住）。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

EPS_REL = 1e-6          # 幅值地板：eps = EPS_REL · max|c|
LOG_CLIP = 40.0         # exp() 的数值护栏（log 幅值超过 40 就钳住）


# --------------------------------------------------------------------------- #
def spec_of(v: np.ndarray) -> np.ndarray:
    """酉单边谱 c = rfft(v)/√L。"""
    v = np.asarray(v, dtype=float).ravel()
    return np.fft.rfft(v) / np.sqrt(v.size)


@lru_cache(maxsize=64)
def cheb_vander(L: int, deg: int) -> np.ndarray:
    """(L/2+1, deg+1)：ω_i = i/(L/2) 映射到 [−1,1] 的 Chebyshev 设计阵（缓存）。"""
    omega = np.arange(L // 2 + 1) / (L // 2)
    D = np.polynomial.chebyshev.chebvander(2.0 * omega - 1.0, deg)
    D.setflags(write=False)
    return D


def wls(D: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """加权最小二乘（极小 ridge 只为数值稳定）。"""
    sw = np.sqrt(np.maximum(w, 0.0))
    A = D * sw[:, None]
    b = y * sw
    lam = 1e-10 * max(float(np.trace(A.T @ A)) / max(A.shape[1], 1), 1e-30)
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)


# --------------------------------------------------------------------------- #
class PolyBranch:
    """幅度/相位各一条 Chebyshev 多项式；系数总数 = (d_a+1)+(d_φ+1) = 2n。"""

    kind = "poly"

    def __init__(self, L: int, n: int, weight: str = "abs",
                 degrees: Optional[Tuple[int, int]] = None,
                 mode: str = "log", amp_cap: Optional[float] = None):
        self.L, self.n = int(L), int(n)
        if self.n < 1:
            raise ValueError("n 必须 ≥ 1")
        d_total = 2 * self.n - 2
        if degrees is None:
            da = d_total // 2
            dphi = d_total - da
        else:
            da, dphi = int(degrees[0]), int(degrees[1])
            if da + 1 + dphi + 1 != 2 * self.n:
                raise ValueError(f"度数之和必须 = 2n−2，收到 ({da},{dphi})")
        self.deg_a, self.deg_phi = da, dphi
        self.weight = weight
        # mode="log"：幅值在对数域拟合（纯表示更准，但**解码是指数映射**）
        # mode="linear"：幅值线性域拟合（纯表示差 1.3~4 倍，但解码是线性的、链里稳定）
        if mode not in ("log", "linear"):
            raise ValueError("mode 只能是 log | linear")
        self.mode = mode
        # amp_cap：解码时幅值的硬上限（**冻结常数**，由选择器从训练帧标定后写进密钥）
        self.amp_cap = None if amp_cap is None else float(amp_cap)
        self._Da = cheb_vander(self.L, self.deg_a)
        self._Dp = cheb_vander(self.L, self.deg_phi)

    # ---- 预算 ----
    @property
    def dim(self) -> int:
        return (self.deg_a + 1) + (self.deg_phi + 1)

    # ---- 编码：v → 2n 个实数 ----
    def _weights(self, a: np.ndarray) -> np.ndarray:
        if self.weight == "abs":
            return a / max(float(a.max()), 1e-30)
        if self.weight == "sq":
            return (a / max(float(a.max()), 1e-30)) ** 2
        return np.ones_like(a)

    def encode(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float).ravel()
        if v.size != self.L:
            raise ValueError(f"v 长度需为 {self.L}")
        c = spec_of(v)
        a = np.abs(c)
        eps = EPS_REL * max(float(a.max()), 1e-30)
        w = self._weights(a)
        y_a = np.log(a + eps) if self.mode == "log" else a
        ca = wls(self._Da, y_a, w)
        cp = wls(self._Dp, np.unwrap(np.angle(c)), w)
        out = np.concatenate([ca, cp])
        if out.size != self.dim:
            raise AssertionError(f"编码维数 {out.size} != 2n={self.dim}")
        return out

    # ---- 解码：2n 个实数 → v̂ ----
    def decode(self, packed: Sequence[float], L: Optional[int] = None) -> np.ndarray:
        L = self.L if L is None else int(L)
        if L != self.L:
            raise ValueError(f"decode 的 L={L} 与 branch 的 L={self.L} 不一致")
        packed = np.asarray(packed, dtype=float).ravel()
        if packed.size != self.dim:
            raise ValueError(f"packed 长度应为 {self.dim}，收到 {packed.size}")
        ca = packed[: self.deg_a + 1]
        cp = packed[self.deg_a + 1:]
        ph = self._Dp @ cp
        if self.mode == "log":
            hi = (np.log(self.amp_cap) if self.amp_cap else LOG_CLIP)
            amp = np.exp(np.clip(self._Da @ ca, np.log(1e-12), hi))
        else:
            amp = np.clip(self._Da @ ca, 0.0, self.amp_cap if self.amp_cap else np.inf)
        ch = amp * np.exp(1j * ph)
        ch[0] = ch[0].real
        ch[-1] = ch[-1].real
        ch = np.nan_to_num(ch, nan=0.0, posinf=0.0, neginf=0.0)
        return np.fft.irfft(ch * np.sqrt(L), n=L)

    def spec(self) -> dict:
        return {"kind": "poly", "L": self.L, "n": self.n,
                "deg_a": self.deg_a, "deg_phi": self.deg_phi,
                "weight": self.weight, "mode": self.mode,
                "amp_cap": self.amp_cap, "dim": self.dim}

    def __repr__(self) -> str:
        return (f"PolyBranch(L={self.L}, n={self.n}, deg=({self.deg_a},{self.deg_phi}), "
                f"w={self.weight}, mode={self.mode}, cap={self.amp_cap})")


# --------------------------------------------------------------------------- #
def make_branch(spec: Optional[dict], L: int, n: int):
    """从 ckpt/配置里的 spec 造 branch；spec=None 或 kind=bins 时返回 None（走原路径）。"""
    if not spec or spec.get("kind", "bins") == "bins":
        return None
    if spec["kind"] == "poly":
        return PolyBranch(int(spec.get("L", L)), int(spec.get("n", n)),
                          weight=spec.get("weight", "abs"),
                          degrees=(spec.get("deg_a"), spec.get("deg_phi"))
                          if spec.get("deg_a") is not None else None,
                          mode=spec.get("mode", "log"),
                          amp_cap=spec.get("amp_cap"))
    raise ValueError(f"未知表示 kind: {spec['kind']!r}")


def make_torch_branch(spec: Optional[dict], L: int, n: int):
    """从同一份 spec 造 torch 版分支 —— 训练侧与推理侧**必须**用同一个 spec，
    否则 mode/amp_cap 会不一致（实测：训练用无上限 log 版、评估用带 cap 版 ⇒ 1e5% 假数字）。"""
    if not spec or spec.get("kind", "bins") == "bins":
        return None
    if spec["kind"] == "poly":
        return TorchPolyBranch(int(spec.get("L", L)), int(spec.get("n", n)),
                               weight=spec.get("weight", "abs"),
                               degrees=(spec.get("deg_a"), spec.get("deg_phi"))
                               if spec.get("deg_a") is not None else None,
                               mode=spec.get("mode", "log"),
                               amp_cap=spec.get("amp_cap"))
    raise ValueError(f"未知表示 kind: {spec['kind']!r}")


# --------------------------------------------------------------------------- #
# 表示选择：只用重建误差，拟合集选 / 留出集验
# --------------------------------------------------------------------------- #
def _rel_rms(v: np.ndarray, v_hat: np.ndarray) -> float:
    return float(np.linalg.norm(v - v_hat) / max(np.linalg.norm(v), 1e-30))


def _bins_support(seqs, L: int, n: int, skip_endpoints: bool) -> np.ndarray:
    """按该族平均功率谱取 top-n（固定支撑 ⇒ 编解码两端共享，等价 §7 模板）。"""
    w = np.full(L // 2 + 1, 2.0)
    w[0] = 1.0
    w[-1] = 1.0
    P = np.mean([np.abs(spec_of(v)) ** 2 for v in seqs], axis=0)
    score = w * P
    order = list(np.argsort(-score, kind="stable"))
    if skip_endpoints:
        order = [i for i in order if i not in (0, L // 2)] + \
                [i for i in order if i in (0, L // 2)]
    return np.sort(np.asarray(order[:n], dtype=int))


def select_representation(seqs_fit: Sequence[np.ndarray], seqs_val: Sequence[np.ndarray],
                          L: int, n: int, bins_S: Optional[Sequence[int]] = None,
                          verbose: bool = False) -> dict:
    """返回 {"kind":..., ...} 的冻结 spec + 候选表。

    候选：bins(top-n 含端点) / bins(跳端点) / poly(log-amp, w=|c|)。
    **没有 per-frame 选点**：bins 的支撑从拟合集的平均功率谱学一次（§7 的做法）。
    """
    # 入参可能是 (T,N) 的序列列表，也可能是 (N,) 的帧列表 —— 统一展开成帧
    def _frames(seqs):
        out = []
        for a in seqs:
            a = np.asarray(a, dtype=float)
            out.extend(list(a) if a.ndim == 2 else [a.ravel()])
        return out

    seqs_fit, seqs_val = _frames(seqs_fit), _frames(seqs_val)
    if not seqs_val:
        seqs_val = seqs_fit

    cands: List[Tuple[str, dict, Callable[[np.ndarray], np.ndarray]]] = []

    def _bins_cand(name: str, S, skip: bool):
        spec = {"kind": "bins", "S": list(map(int, S)), "skip_endpoints": bool(skip)}
        cands.append((name, spec,
                      lambda v, S=np.asarray(S): np.fft.irfft(
                          np.where(np.isin(np.arange(L // 2 + 1), S), spec_of(v), 0)
                          * np.sqrt(L), n=L)))

    if bins_S is not None:
        # 用 run 里真的要用的那个 S（否则对 bins 不公平：会系统性高估它的误差、偏向 poly）
        _bins_cand("bins_fixed_S", bins_S, False)
    else:
        for name, skip in (("bins_topn", False), ("bins_skip_ep", True)):
            _bins_cand(name, _bins_support(seqs_fit, L, n, skip), skip)
    # 多项式：幅值上限由拟合帧标定后**冻结**（写进密钥）——这是链里不发散的关键
    a_max = max(float(np.abs(spec_of(v)).max()) for v in seqs_fit)
    cap = 1.5 * max(a_max, 1e-12)
    for mode in ("log", "linear"):
        br = PolyBranch(L, n, mode=mode, amp_cap=cap)
        cands.append((f"poly_{mode}", {"kind": "poly", **br.spec()},
                      lambda v, br=br: br.decode(br.encode(v))))

    def _gain(fn, spec_) -> float:
        """稳定性筛查：在系数上加小扰动，量解码的放大倍数（链里每层都会注入这种扰动）。"""
        g = 0.0
        rng = np.random.default_rng(7)
        for v in seqs_fit[:8]:
            enc = (spec_ and None) or None
            # 用候选自己的编码器
            if spec_["kind"] == "poly":
                br = PolyBranch(L, n, weight=spec_["weight"], mode=spec_["mode"],
                                degrees=(spec_["deg_a"], spec_["deg_phi"]),
                                amp_cap=spec_["amp_cap"])
                p = br.encode(v)
                d = rng.normal(size=p.size) * (1e-3 * max(np.linalg.norm(p), 1e-30))
                num = np.linalg.norm(br.decode(p + d) - br.decode(p))
                g = max(g, float(num / max(np.linalg.norm(d), 1e-30)))
        return g

    rows = []
    for name, spec, fn in cands:
        e_fit = float(np.mean([_rel_rms(v, fn(v)) for v in seqs_fit]))
        e_val = float(np.mean([_rel_rms(v, fn(v)) for v in seqs_val]))
        gain = _gain(fn, spec) if spec["kind"] == "poly" else 1.0
        rows.append({"name": name, "fit": e_fit, "val": e_val, "spec": spec,
                     "gain": gain, "stable": bool(gain <= 20.0)})
    # 先筛稳定性（发散的直接淘汰），再按拟合误差取最小
    stable = [r for r in rows if r["stable"]] or rows
    rows.sort(key=lambda r: (not r["stable"], r["fit"]))
    picked = next(r for r in rows if r["stable"]) if stable else rows[0]
    if verbose:
        for r in rows:
            print(f"    [选表示] {r['name']:12s} fit={r['fit'] * 100:6.2f}%  "
                  f"val={r['val'] * 100:6.2f}%  增益={r['gain']:6.1f} "
                  f"{'稳定' if r['stable'] else '不稳定→淘汰'}")
    return {"spec": picked["spec"], "name": picked["name"],
            "fit": picked["fit"], "val": picked["val"], "table": rows}


# --------------------------------------------------------------------------- #
# 判据（第二轮修正）：**在链里**选，而不是只看单帧重建
# --------------------------------------------------------------------------- #
def select_representation_chain(seqs_train, seqs_val, mcfg: dict, S_in, S_m,
                                A0: np.ndarray, T_trace: int = 10,
                                epochs: int = 20, verbose: bool = False) -> dict:
    """用「短训练 + 量 τ=1..5 的回溯误差」来选表示。

    为什么必须这样：单帧重建误差（上一版判据）只看 τ=0，会挑中"单帧更准、但链里放大扰动"的表示。
    实测（第五轮 §10）多项式单帧 19.2% < bins 46.6%，但链里 τ=1..5 是 96% > 46% —— 上一版就是这么选错的。

    代价：每个候选要短训 `epochs` 轮（默认 20），一次 per 家族，秒级。
    三个候选共用同一个初始 A0、同一损失、同一验证集 ⇒ 唯一变量就是「表示」。
    """
    import torch
    from torch_cell import TorchTRNN
    from train import polar_orth
    from losses import make_weights, weighted_traceback_loss
    from evaluate import eval_curves

    N, K, n, k = mcfg["N"], mcfg["K"], mcfg["n"], mcfg["k"]
    pack = mcfg.get("pack", "re_im")
    ts = torch.as_tensor(np.stack([np.asarray(s, float) for s in seqs_train]), dtype=torch.float64)
    w = make_weights(T_trace, "exp", 0.5, 1.0)

    # 候选：bins（用训练真要用的那个 S）+ poly(log/linear，幅度上限由训练帧标定后冻结）
    # 幅度上限：训练帧上观测到的最大 |c| × 1.5，标定后**冻结**（写进密钥）
    frames = np.vstack([np.asarray(s, float) for s in seqs_train])
    a_max = float(np.abs(np.fft.rfft(frames, axis=-1) / np.sqrt(N)).max())
    cap = 1.5 * max(a_max, 1e-12)

    cands = [("bins", {"kind": "bins", "S": list(map(int, S_in))})]
    for mode in ("log", "linear"):
        cands.append((f"poly_{mode}", PolyBranch(N, n, mode=mode, amp_cap=cap).spec()))

    rows = []
    for name, spec in cands:
        tbr = make_torch_branch(spec, N, n)
        nbr = make_branch(spec, N, n)
        S_in_use = None if nbr is not None else list(map(int, S_in))
        model = TorchTRNN(N, K, n, k, S_in, S_m, A0, pack=pack, branch_in=tbr)
        P = torch.as_tensor(np.ascontiguousarray(A0), dtype=torch.float64).clone().requires_grad_(True)
        opt = torch.optim.Adam([P], lr=8e-3)
        for _ in range(int(epochs)):
            opt.zero_grad()
            model.A = P                       # P 恒在正交群上（末尾硬投影）
            st, _ = model.run(ts)
            loss, _info = weighted_traceback_loss(model, st, ts, w, gamma=0.2, normalize=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                P.copy_(polar_orth(P.detach()))
        A = polar_orth(P.detach()).numpy()
        e_in, _e_m = eval_curves(A, list(seqs_val), S_in_use, S_m, mcfg, T_trace, branch_in=nbr)
        score = float(np.mean(e_in[1:6])) if len(e_in) > 5 else float(np.mean(e_in[1:]))
        rows.append({"name": name, "spec": spec, "chain_score": score,
                     "tau0": float(e_in[0]), "tau1": float(e_in[1]) if len(e_in) > 1 else None,
                     "curve": e_in.tolist()})
    rows.sort(key=lambda r: r["chain_score"])
    if verbose:
        for r in rows:
            print(f"    [链里选] {r['name']:12s} τ=0 {r['tau0'] * 100:7.2f}%  "
                  f"τ=1..5 {r['chain_score'] * 100:7.2f}%")
    best = rows[0]
    return {"spec": best["spec"], "name": best["name"], "fit": best["chain_score"],
            "val": best["chain_score"], "table": rows,
            "criterion": f"短训 {epochs} epoch 后 τ=1..5 的验证误差（越小越好）"}


# --------------------------------------------------------------------------- #
# torch 镜像（训练 A 时用；与 numpy 版 parity 由单测钉住）
# --------------------------------------------------------------------------- #
class TorchPolyBranch:
    kind = "poly"

    def __init__(self, L: int, n: int, weight: str = "abs",
                 degrees: Optional[Tuple[int, int]] = None, dtype=None,
                 mode: str = "log", amp_cap: Optional[float] = None):
        import torch
        self._torch = torch
        self.L, self.n, self.weight = int(L), int(n), weight
        d_total = 2 * self.n - 2
        if degrees is None:
            da, dphi = d_total // 2, d_total - d_total // 2
        else:
            da, dphi = int(degrees[0]), int(degrees[1])
            if da + 1 + dphi + 1 != 2 * self.n:
                raise ValueError("度数之和必须 = 2n−2")
        self.deg_a, self.deg_phi = da, dphi
        self.mode = mode
        self.amp_cap = None if amp_cap is None else float(amp_cap)
        self.dtype = dtype or torch.float64
        self._Da = torch.as_tensor(np.ascontiguousarray(cheb_vander(self.L, da)), dtype=self.dtype)
        self._Dp = torch.as_tensor(np.ascontiguousarray(cheb_vander(self.L, dphi)), dtype=self.dtype)

    @property
    def dim(self) -> int:
        return (self.deg_a + 1) + (self.deg_phi + 1)

    def _w(self, a):
        torch = self._torch
        if self.weight == "abs":
            return a / torch.clamp(a.max(), min=1e-30)
        if self.weight == "sq":
            return (a / torch.clamp(a.max(), min=1e-30)) ** 2
        return torch.ones_like(a)

    def _fit(self, D, y, w):
        torch = self._torch
        sw = torch.sqrt(torch.clamp(w, min=0.0))
        A = D * sw[..., None]
        b = y * sw
        AtA = A.transpose(-1, -2) @ A
        lam = 1e-10 * torch.clamp(torch.diagonal(AtA, dim1=-2, dim2=-1).mean(), min=1e-30)
        rhs = A.transpose(-1, -2) @ b.unsqueeze(-1)
        return torch.linalg.solve(AtA + lam * torch.eye(A.shape[-1], dtype=self.dtype), rhs).squeeze(-1)

    def encode(self, v):
        """v: (B, L) → (B, 2n)。"""
        torch = self._torch
        L = v.shape[-1]
        c = torch.fft.rfft(v, dim=-1) / (L ** 0.5)
        a = c.abs()
        eps = EPS_REL * torch.clamp(a.max(dim=-1, keepdim=True).values, min=1e-30)
        w = self._w(a)
        ca = self._fit(self._Da, (torch.log(a + eps) if self.mode == "log" else a), w)
        cp = self._fit(self._Dp, self._unwrap(torch.angle(c)), w)
        return torch.cat([ca, cp], dim=-1)

    def _unwrap(self, ph):
        """沿最后一维做 unwrap（numpy.unwrap 的等价实现，保持可微）。"""
        torch = self._torch
        d = ph[..., 1:] - ph[..., :-1]
        d = (d + torch.pi) % (2 * torch.pi) - torch.pi
        return torch.cat([ph[..., :1], ph[..., :1] + torch.cumsum(d, dim=-1)], dim=-1)

    def decode(self, packed, L: Optional[int] = None):
        torch = self._torch
        L = self.L if L is None else int(L)
        ca = packed[..., : self.deg_a + 1]
        cp = packed[..., self.deg_a + 1:]
        ph = (self._Dp @ cp.unsqueeze(-1)).squeeze(-1)
        raw = (self._Da @ ca.unsqueeze(-1)).squeeze(-1)
        if self.mode == "log":
            hi = float(np.log(self.amp_cap)) if self.amp_cap else LOG_CLIP
            amp = torch.exp(torch.clamp(raw, min=float(np.log(1e-12)), max=hi))
        else:
            amp = torch.clamp(raw, min=0.0,
                              max=(self.amp_cap if self.amp_cap else float("inf")))
        ch = amp * torch.exp(1j * ph)
        ch = torch.cat([ch[..., :1].real.to(ch.dtype), ch[..., 1:-1], ch[..., -1:].real.to(ch.dtype)],
                       dim=-1)
        return torch.fft.irfft(ch * (L ** 0.5), n=L, dim=-1)

    def spec(self) -> dict:
        return {"kind": "poly", "L": self.L, "n": self.n,
                "deg_a": self.deg_a, "deg_phi": self.deg_phi,
                "weight": self.weight, "mode": self.mode,
                "amp_cap": self.amp_cap, "dim": self.dim}
