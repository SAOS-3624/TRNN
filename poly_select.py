#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""取点 / 加权 / 多项式重建的纯表示实验（不训练、不改 cell.py、不动架构）。

背景事实（可证，先说清免得白跑）：
  零填充臂的误差 = Σ_{i∉S} w_i|c_i|²，正交基下任何 g_i≠1 只会再加 |1−g_i|²·w_i|c_i|²。
  ⇒ **「取 w·|c|² 最大的 n 个 + 权重恒 1」就是零填充臂的最优解**，没有更好的取点规则。
  增益只可能来自两处：
    (1) **换重建模型**：bin 之间不再补 0，而由多项式给出（本次 B 组）
    (2) **换损失**：真正要压的是 A 之后 in 块里的误差（不是原始 L2），于是最优支撑会变（本次 D 组）

变体（同一预算 2n）：
  A 组（零填充，支撑选择）
    A1 能量 top-n（含端点）
    A2 能量 top-n 但跳过端点（现有模板规则，保秩）
    A3 连续前 n 个（S0）
  B 组（多项式，2n 个系数 = 幅度 d_a+1 + 相位 d_φ+1，d_a+d_φ = 2n−2）
    B1 锚点插值：在 top-n 个点上拟合（= 用户说的「n 阶多项式过 n 个点」）
    B2 全局 LS：所有 bin 上最小二乘（均匀权重）
    B3 全局 LS，权重 |c|²（≈ 最小化绝对谱误差）
    B4 全局 LS，权重 (|c|/max)²（只看有能量的地方）
    B5 ridge：所有 bin 权重 1 + 锚点加权 10（锚点精确 + 中间平滑）
  D 组（同一个 A 下的 τ=1 误差，只对窄带的两档 ckpt 做，看「换损失」有没有用）

度量：`rel_rms = ‖v − v̂‖ / ‖v‖`（信号空间，与全篇一致）。
另记：锚点能量占比（族有多稀疏）、`‖v̂‖/‖v‖` 的过冲、以及「可预测尾部」比例
   `gain = (A2_err² − B_err²) / A2_err²`（>0 表示多项式真的把尾部猜回来了一部分）。

用法：
    python poly_select.py                 # 三族 + 一个「谱平滑」探测族
    python poly_select.py --no-anchor-check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

EPS_REL = 1e-6


# --------------------------------------------------------------------------- #
# 基础件
# --------------------------------------------------------------------------- #
def spec(v: np.ndarray) -> np.ndarray:
    """酉单边谱 c = rfft(v)/√L。"""
    v = np.asarray(v, float).ravel()
    return np.fft.rfft(v) / np.sqrt(v.size)


def bin_w(L: int) -> np.ndarray:
    """共轭对称配额：端点 1，内部 2。"""
    w = np.full(L // 2 + 1, 2.0)
    w[0] = 1.0
    w[-1] = 1.0
    return w


def rebuild_from_spec(c: np.ndarray, L: int) -> np.ndarray:
    return np.fft.irfft(np.asarray(c, complex) * np.sqrt(L), n=L)


def rel_rms(v: np.ndarray, v_hat: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(v) - np.asarray(v_hat)) / max(np.linalg.norm(v), 1e-30))


# --------------------------------------------------------------------------- #
# A 组：零填充支撑
# --------------------------------------------------------------------------- #
def support_energy(c: np.ndarray, n: int, skip_endpoints: bool = False) -> np.ndarray:
    L = 2 * (len(c) - 1)
    w = bin_w(L)
    score = w * np.abs(c) ** 2
    order = list(np.argsort(-score, kind="stable"))
    if skip_endpoints:
        order = [i for i in order if i not in (0, len(c) - 1)] + \
                [i for i in order if i in (0, len(c) - 1)]
    return np.asarray(sorted(order[:n]), dtype=int)


def support_contiguous(c: np.ndarray, n: int) -> np.ndarray:
    return np.arange(n)


def rebuild_bins(c: np.ndarray, S: np.ndarray, L: int) -> np.ndarray:
    ch = np.zeros_like(c)
    ch[S] = c[S]
    return rebuild_from_spec(ch, L)


# --------------------------------------------------------------------------- #
# B 组：多项式谱模型（幅度 + 相位，Chebyshev）
# --------------------------------------------------------------------------- #
from functools import lru_cache


@lru_cache(maxsize=64)
def _cheb_design_cached(L: int, deg: int) -> np.ndarray:
    omega = np.arange(L // 2 + 1) / (L // 2)
    D = np.polynomial.chebyshev.chebvander(2.0 * omega - 1.0, deg)
    D.setflags(write=False)
    return D


def cheb_design(L: int, deg: int) -> np.ndarray:
    """(L/2+1, deg+1)：ω_i = i/(L/2) 映射到 [−1,1] 的 Chebyshev 设计阵。"""
    return _cheb_design_cached(int(L), int(deg))


def wls(D: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """加权最小二乘（ridge 极小，只为数值稳定）。"""
    sw = np.sqrt(np.maximum(w, 0.0))
    A = D * sw[:, None]
    b = y * sw
    lam = 1e-10 * max(float(np.trace(A.T @ A)) / max(A.shape[1], 1), 1e-30)
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)


def fit_poly(c: np.ndarray, S: np.ndarray, deg_a: int, deg_phi: int,
             mode: str = "anchors", w_amp: Optional[np.ndarray] = None,
             w_phi: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """在 S（anchors）或全部 bin（global）上拟合 log 幅值与 unwrap 相位。"""
    L = 2 * (len(c) - 1)
    a = np.abs(c)
    eps = EPS_REL * max(a.max(), 1e-30)
    y_a = np.log(a + eps)
    y_p = np.unwrap(np.angle(c))
    Da = cheb_design(L, deg_a)
    Dp = cheb_design(L, deg_phi)

    if mode == "anchors":
        idx = np.asarray(S, dtype=int)
        wa = np.ones(len(idx)) if w_amp is None else w_amp[idx]
        wp = np.ones(len(idx)) if w_phi is None else w_phi[idx]
        ca = wls(Da[idx], y_a[idx], wa)
        cp = wls(Dp[idx], y_p[idx], wp)
        return ca, cp

    # global：默认权重（幅值用 |c|²，相位用 (|c|/max)²），可被覆盖
    rel = (a / max(a.max(), 1e-30)) ** 2
    wa = rel.copy() if w_amp is None else w_amp.copy()
    wp = rel.copy() if w_phi is None else w_phi.copy()
    if mode == "ridge":                    # 全局 + 锚点加权
        boost = np.ones(len(a))
        boost[np.asarray(S, dtype=int)] = 10.0
        wa, wp = wa * boost, wp * boost
    ca = wls(Da, y_a, wa)
    cp = wls(Dp, y_p, wp)
    return ca, cp


def fit_poly_linear_amp(c: np.ndarray, deg_a: int, deg_phi: int, w: np.ndarray):
    """幅值在**线性域**拟合（对照组：看 log 域是不是真的更好）。"""
    L = 2 * (len(c) - 1)
    Da = cheb_design(L, deg_a)
    Dp = cheb_design(L, deg_phi)
    ca = wls(Da, np.abs(c), w)
    cp = wls(Dp, np.unwrap(np.angle(c)), w)
    return ca, cp


def rebuild_poly_lin(c: np.ndarray, S: np.ndarray, deg_a: int, deg_phi: int):
    """线性幅值域版本（幅值不取 log）。"""
    L = 2 * (len(c) - 1)
    rel = (np.abs(c) / max(np.abs(c).max(), 1e-30)) ** 2
    ca, cp = fit_poly_linear_amp(c, deg_a, deg_phi, rel)
    amp = np.clip(cheb_design(L, deg_a) @ ca, 0.0, np.abs(c).max())
    ph = cheb_design(L, deg_phi) @ cp
    ch = amp * np.exp(1j * ph)
    ch[0] = ch[0].real
    ch[-1] = ch[-1].real
    return rebuild_from_spec(ch, L), ch


def rebuild_poly(c: np.ndarray, S: np.ndarray, deg_a: int, deg_phi: int,
                 mode: str = "anchors", clamp: bool = True,
                 **kw) -> Tuple[np.ndarray, np.ndarray]:
    """多项式谱模型重建。

    clamp（默认开）：把模型输出钳在**观测到的范围**内 —— log 幅值钳到
    [log(ε), log(max|c|)]、相位钳到 [min φ̂, max φ̂] ± 20%。
    没有这一步，锚点插值会在「真实谱为零」的缝隙里外推，exp() 直接溢出（实测 1e50 / inf）。
    钳制只是防失真，不改变"模型必须给缝隙填东西"这个结构性缺陷。
    """
    L = 2 * (len(c) - 1)
    ca, cp = fit_poly(c, S, deg_a, deg_phi, mode=mode, **kw)
    log_amp = cheb_design(L, deg_a) @ ca
    ph = cheb_design(L, deg_phi) @ cp
    if clamp:
        a = np.abs(c)
        eps = EPS_REL * max(a.max(), 1e-30)
        log_amp = np.clip(log_amp, np.log(eps), np.log(max(a.max(), eps)))
        phi_obs = np.unwrap(np.angle(c))
        span = max(phi_obs.max() - phi_obs.min(), 1.0)
        ph = np.clip(ph, phi_obs.min() - 0.2 * span, phi_obs.max() + 0.2 * span)
    amp = np.exp(log_amp)
    ch = amp * np.exp(1j * ph)
    ch[0] = ch[0].real                      # 端点只能取实数（irfft 只看实部）
    ch[-1] = ch[-1].real
    return rebuild_from_spec(ch, L), ch


# --------------------------------------------------------------------------- #
# 探测族：谱平滑（低频主导）—— 只用于估计「多项式最好能到什么程度」
# --------------------------------------------------------------------------- #
def smooth_probe(L: int, J: int, rng: np.random.Generator, alpha: float = 6.0) -> np.ndarray:
    out = np.empty((J, L))
    omega = np.arange(L // 2 + 1) / (L // 2)
    for j in range(J):
        amp = np.exp(-alpha * omega) * (0.6 + 0.6 * rng.random())
        ph = rng.normal(0, 0.35, len(omega)).cumsum() * 0.15
        c = amp * np.exp(1j * ph)
        c[0] = c[0].real
        c[-1] = c[-1].real
        out[j] = np.fft.irfft(c * np.sqrt(L), n=L)
    return out


# --------------------------------------------------------------------------- #
def run_group(X: np.ndarray, n: int) -> Dict[str, float]:
    """对一批信号跑全部变体，返回 rel_rms 与过冲。"""
    L = X.shape[1]
    d_total = 2 * n - 2
    d_a = d_phi = max(0, d_total // 2)
    if d_a + d_phi != d_total:                      # 2n 为奇数时把多的一点给相位
        d_phi += 1
    res: Dict[str, float] = {}
    over: Dict[str, float] = {}
    for name, fn in (
        ("A1_bins_energy", lambda c, v: rebuild_bins(c, support_energy(c, n), L)),
        ("A2_bins_skip_ep", lambda c, v: rebuild_bins(c, support_energy(c, n, True), L)),
        ("A3_bins_contiguous", lambda c, v: rebuild_bins(c, support_contiguous(c, n), L)),
        ("B1_poly_anchor", lambda c, v: rebuild_poly(c, support_energy(c, n, True),
                                                     d_a, d_phi, "anchors")[0]),
        ("B2_poly_global", lambda c, v: rebuild_poly(c, support_energy(c, n, True),
                                                     d_a, d_phi, "global")[0]),
        ("B5_poly_ridge", lambda c, v: rebuild_poly(c, support_energy(c, n, True),
                                                    d_a, d_phi, "ridge")[0]),
        ("B2u_poly_uniform", lambda c, v: rebuild_poly(
            c, support_energy(c, n, True), d_a, d_phi, "global",
            w_amp=np.ones(len(c)), w_phi=np.ones(len(c)))[0]),
        ("B6_poly_w_abs", lambda c, v: rebuild_poly(
            c, support_energy(c, n, True), d_a, d_phi, "global",
            w_amp=np.abs(c), w_phi=np.abs(c))[0]),
        ("B7_poly_linamp", lambda c, v: rebuild_poly_lin(c, support_energy(c, n, True),
                                                         d_a, d_phi)[0]),
    ):
        errs, overs = [], []
        for v in X:
            c = spec(v)
            v_hat = fn(c, v)
            errs.append(rel_rms(v, v_hat))
            overs.append(float(np.linalg.norm(v_hat) / max(np.linalg.norm(v), 1e-30)))
        res[name] = float(np.mean(errs))
        over[name] = float(np.max(overs))
    rough, rough_p = [], []
    for v in X:
        c = spec(v)
        a = np.log(np.abs(c) + EPS_REL * max(np.abs(c).max(), 1e-30))
        rough.append(float(np.mean(np.abs(np.diff(a)))))
        rough_p.append(float(np.mean(np.abs(np.diff(np.unwrap(np.angle(c)))))))
    res["rough_amp"] = float(np.mean(rough))
    res["rough_phase"] = float(np.mean(rough_p))
    # 先验判据：用当前度数**全局**拟合 log 幅值/相位，残差越小 ⇒ poly 越可能赢
    ra, rp = [], []
    L = X.shape[1]
    Da, Dp = cheb_design(L, d_a), cheb_design(L, d_phi)
    for v in X:
        c = spec(v)
        a = np.abs(c)
        la = np.log(a + EPS_REL * max(a.max(), 1e-30))
        rel = (a / max(a.max(), 1e-30)) ** 2
        ea = Da @ wls(Da, la, rel)
        ep = Dp @ wls(Dp, np.unwrap(np.angle(c)), rel)
        # 残差要按**同一权重**归一（否则零幅 bin 的对数地板会把指标带偏）
        wsum = max(float(rel.sum()), 1e-30)
        ra.append(float(np.sqrt(((la - ea) ** 2 * rel).sum() / wsum)
                        / max(np.sqrt((la ** 2 * rel).sum() / wsum), 1e-30)))
        ph = np.unwrap(np.angle(c))
        rp.append(float(np.sqrt(((ph - ep) ** 2 * rel).sum() / wsum)
                        / max(np.sqrt((ph ** 2 * rel).sum() / wsum), 1e-30)))
    res["poly_fit_resid_amp"] = float(np.mean(ra))
    res["poly_fit_resid_phase"] = float(np.mean(rp))
    res.update({"anchor_energy_ratio": float(np.mean([
        float((bin_w(L) * np.abs(spec(v)) ** 2)[support_energy(spec(v), n, True)].sum()
              / max((bin_w(L) * np.abs(spec(v)) ** 2).sum(), 1e-30)) for v in X])),
        "d_a": d_a, "d_phi": d_phi, "overshoot_max": max(over.values())})
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="取点 / 加权 / 多项式重建的纯表示实验")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--J", type=int, default=64)
    ap.add_argument("--families", default=None)
    args = ap.parse_args()

    from verify import load_config, load_tpl_module, make_seqs
    cfg = load_config(Path(args.config))
    tpl = load_tpl_module()
    seed = int(cfg["verify"].get("seed", 0))
    fams = ([f.strip() for f in args.families.split(",")] if args.families
            else ["窄带三正弦", "高斯脉冲包", "线性扫频"])
    out = Path(args.out) if args.out else HERE / "runs" / "poly-select"
    out.mkdir(parents=True, exist_ok=True)

    plan = [(16, 2), (16, 4), (32, 2), (32, 4), (64, 4), (64, 8), (128, 8)]
    rows: List[dict] = []
    print("== 取点 / 加权 / 多项式重建（同一 2n 预算；rel_rms 越低越好）==")
    print(f"{'族':8s} {'N':>4s} {'n':>2s} {'锚点能量':>7s} {'尾部能量':>7s} | {'A1能量':>7s} {'A2跳端点':>8s} "
          f"{'A3连续':>7s} | {'B1锚点插值':>9s} {'B2全局LS':>8s} {'B5ridge':>8s} | {'B2 相对 A2':>9s}")
    for fam in fams:
        for (N, n) in plan:
            if N < 2 * n:
                continue
            rng = np.random.default_rng(seed + 11 + N * 7 + n)
            X = np.vstack(make_seqs(tpl, fam, args.J, 8, N, rng))
            r = run_group(X, n)
            r.update({"family": fam, "N": N, "n": n})
            rows.append(r)
            gain = ((r["A2_bins_skip_ep"] ** 2 - r["B2_poly_global"] ** 2)
                    / max(r["A2_bins_skip_ep"] ** 2, 1e-6)) if r["A2_bins_skip_ep"] > 1e-3 else float("nan")
            r["gain_vs_A2"] = gain
            print(f"{fam[:6]:8s} {N:4d} {n:2d} {r['anchor_energy_ratio'] * 100:6.1f}% "
                  f"{(1 - r['anchor_energy_ratio']) * 100:6.1f}% | "
                  f"{r['A1_bins_energy'] * 100:7.2f}% {r['A2_bins_skip_ep'] * 100:8.2f}% "
                  f"{r['A3_bins_contiguous'] * 100:7.2f}% | {r['B1_poly_anchor'] * 100:9.2f}% "
                  f"{r['B2_poly_global'] * 100:8.2f}% {r['B5_poly_ridge'] * 100:8.2f}% | {gain * 100:+8.1f}%")

    # 探测族：谱平滑（多项式的主场），用来看"最好能到多少"
    print("\n-- 探测族（谱平滑 exp(−6ω)，非现有数据族，只用来看上界）--")
    for (N, n) in plan:
        if N < 2 * n:
            continue
        rng = np.random.default_rng(seed + 31 + N)
        X = smooth_probe(N, args.J, rng)
        r = run_group(X, n)
        r.update({"family": "探测_谱平滑", "N": N, "n": n})
        rows.append(r)
        gain = (r["A2_bins_skip_ep"] ** 2 - r["B2_poly_global"] ** 2) / max(r["A2_bins_skip_ep"] ** 2, 1e-30)
        print(f"{'探测谱平滑':8s} {N:4d} {n:2d} {r['anchor_energy_ratio'] * 100:6.1f}% "
              f"{(1 - r['anchor_energy_ratio']) * 100:6.1f}% | "
              f"{r['A1_bins_energy'] * 100:7.2f}% {r['A2_bins_skip_ep'] * 100:8.2f}% "
              f"{r['A3_bins_contiguous'] * 100:7.2f}% | {r['B1_poly_anchor'] * 100:9.2f}% "
              f"{r['B2_poly_global'] * 100:8.2f}% {r['B5_poly_ridge'] * 100:8.2f}% | {gain * 100:+8.1f}%")

    print("\n== 加权/幅值域 对照（rel_rms %；同一 2n、同一支撑）==")
    print(f"{'族':8s} {'N':>4s} {'n':>2s} | {'均匀':>7s} {'|c|²(默认)':>10s} {'|c|':>7s} {'线性幅值':>8s} {'锚点加重':>8s}")
    for r in rows:
        if r["family"].startswith("探测") and r["N"] > 64:
            continue
        print(f"{r['family'][:6]:8s} {r['N']:4d} {r['n']:2d} | "
              f"{r['B2u_poly_uniform'] * 100:7.2f}% {r['B2_poly_global'] * 100:9.2f}% "
              f"{r['B6_poly_w_abs'] * 100:7.2f}% {r['B7_poly_linamp'] * 100:8.2f}% "
              f"{r['B5_poly_ridge'] * 100:8.2f}%")

    (out / "report.json").write_text(
        json.dumps({"poly_select": {"rows": rows,
                                    "note": "纯表示实验；同一 2n 预算；rel_rms 相对 RMS；"
                                            "B 组用 Chebyshev、log 幅值、相位 unwrap、端点取实、模型输出钳在观测范围内。"
                                            "注：poly_fit_resid_* 这个先验判据实测不可用（窄带残差 0 但 poly 误差 133%），"
                                            "保留只为记录；判族只能直接量 E_in(0)"}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    plot(rows, out / "取点与多项式.png")
    print(f"\n→ {out/'report.json'}")
    return 0


def plot(rows: List[dict], out_png: Path) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fams = sorted({r["family"] for r in rows}, key=lambda f: (f.startswith("探测"), f))
    fig, axes = plt.subplots(1, len(fams), figsize=(4.6 * len(fams), 4.0), squeeze=False)
    keys = [("A1_bins_energy", "A1 能量 top-n(含端点)", "#90a4ae", "o", "--"),
            ("A2_bins_skip_ep", "A2 能量 top-n(跳端点)", "#1976d2", "s", "-"),
            ("A3_bins_contiguous", "A3 连续前 n 个", "#8d6e63", "^", ":"),
            ("B1_poly_anchor", "B1 多项式@锚点", "#00897b", "D", "-"),
            ("B2_poly_global", "B2 多项式全局 LS", "#c2185b", "o", "-"),
            ("B5_poly_ridge", "B5 ridge(锚点加重)", "#f57c00", "v", "-"),
            ("B2u_poly_uniform", "B2u 多项式(均匀权重)", "#6a1b9a", "P", "-")]
    for ax, fam in zip(axes[0], fams):
        sel = [r for r in rows if r["family"] == fam]
        for key, lab, col, mk, ls in keys:
            xs, ys = [], []
            for r in sel:
                xs.append(r["n"] / (r["N"] / 2))       # 预算占单边谱的比例
                ys.append(r[key] * 100)
            order = np.argsort(xs)
            ax.plot(np.asarray(xs)[order], np.asarray(ys)[order], marker=mk, ms=4, lw=1.6,
                    ls=ls, color=col, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("2n 预算 / 单边谱长度")
        ax.set_ylabel("相对重建误差 %")
        ax.set_title(fam, fontsize=10)
        ax.grid(alpha=0.3, which="both")
    axes[0][0].legend(fontsize=6.5, frameon=False)
    fig.suptitle("取点/加权/多项式重建：同一 2n 预算下的纯表示对比", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    raise SystemExit(main())
