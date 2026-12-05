#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 C：换基消融（第五轮 §5）—— 固定 FFT 基 vs 学出来的正交基。

两组：
  C1  固定 FFT 基 + 训 A（现有路线，基线）
  C2  显式学一组正交基 U_{2k} + 简单 A（A 不重点训）

为什么可以换：一串酉变换复合起来仍是一个酉阵，「变换几次」的自由度最后只落到
「选哪组正交基」。固定槽位数下，该族协方差的前 |S| 个本征向量就是最优基
（截断误差 = Σ_{i>|S|}λ_i ≤ 任意固定基）。正交投影、补零唯一、Parseval、A 可逆、
2n+2k=K —— 一条都不用改，只是把 F 换成 U。

三个必须写进实现的约束（§5.3）：
1. 绑 pack=re_im（自适应基是线性的，极坐标下 PCA 对不齐）
2. C2 要报「保护 I 块」的那一版：能量最优 ≠ 保护本步输入（第四轮 §4.4）
3. 判据用 rank(S_m) ≥ d_in，不用谱陡降

C2 的三个变体（同 K、同 (n,k)、同 A 才能比）：
  C2a 纯 KLT：U = 协方差前 2k 个本征向量（能量最优）
  C2b 保 I 块：U 张成的空间包含 in 块全部坐标（等价于把丢弃子空间放进 M 块）
  C2a⁻ 纯 KLT + 未训练的 A（区分「换基」与「训 A」各自的贡献）

用法：
    python basis_ablation.py --ckpt runs/train-K32/窄带三正弦 --N 64 --K 32 --n 2 --k 14
    python basis_ablation.py --cells
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cell import TRNNCell, bin_count, rfft_len                        # noqa: E402
from selector import TemplateSelector                                  # noqa: E402


# --------------------------------------------------------------------------- #
# C2 的载体：m 路用学到的正交基（不动 cell.py，也不复制它的 FFT 逻辑）
# --------------------------------------------------------------------------- #
class BasisCell:
    """m 路 = 正交基 U(K×2k)，in 路复用 TRNNCell 的 FFT 支路。维数仍是 2n+2k=K。"""

    def __init__(self, N: int, K: int, n: int, k: int, U: np.ndarray,
                 A: np.ndarray, S_in, pack: str = "re_im", m0=None):
        if U.shape != (K, 2 * k):
            raise ValueError(f"U 形状应为 {(K, 2 * k)}，收到 {U.shape}")
        if 2 * n + 2 * k != K:
            raise ValueError("2n+2k 必须等于 K")
        self.N, self.K, self.n, self.k = N, K, n, k
        self.U = np.asarray(U, dtype=float)
        self.A = np.asarray(A, dtype=float)
        self.d_in, self.d_m = 2 * n, 2 * k
        # in 路还是 FFT 支路：借一个 cell 只干低通/复原（S_m 给它一个合法占位）
        # in 路还是 FFT 支路：借一个 cell 只干低通/复原（m 路的选择器对它没用）
        self.fft = TRNNCell(N, K, n, k, selector_in=TemplateSelector(N, indices=S_in, M=n),
                            pack=pack)
        self.m0 = np.zeros(K) if m0 is None else np.asarray(m0, float)

    # ---- m 路：正交基投影 / 反投影（秩 = 2k，没有端点浪费）----
    def m_lowpass(self, v: np.ndarray) -> np.ndarray:
        return self.U.T @ np.asarray(v, dtype=float).ravel()

    def m_reconstruct(self, c: np.ndarray) -> np.ndarray:
        return self.U @ np.asarray(c, dtype=float).ravel()

    def step(self, in_t, m_prev):
        I = self.fft.lowpass(in_t, self.fft.selector_in.static_indices())
        c = self.m_lowpass(m_prev)
        s = np.concatenate([c, I])
        if s.size != self.K:
            raise AssertionError(f"拼接维数 {s.size} != K={self.K}")
        return self.A @ s

    def run(self, seq: np.ndarray):
        seq = np.asarray(seq, float)
        m = self.m0.copy()
        states = [m.copy()]
        for t in range(seq.shape[0]):
            m = self.step(seq[t], m)
            states.append(m.copy())
        return np.asarray(states)

    def traceback(self, m_t, T: int):
        cur, out = np.asarray(m_t, float), []
        S_in = self.fft.selector_in.static_indices()
        for _ in range(int(T)):
            s = np.linalg.solve(self.A, cur)
            c, I = s[: self.d_m], s[self.d_m:]
            in_hat = self.fft.reconstruct(I, self.N, S_in)
            m_prev = self.m_reconstruct(c)
            out.append((m_prev, in_hat))
            cur = m_prev
        return out


# --------------------------------------------------------------------------- #
def learn_basis(C: np.ndarray, K: int, d_m: int, d_in: int, protect_i: bool):
    """C2a：协方差前 d_m 个本征向量。C2b：张成空间包含 in 块（丢弃子空间放进 M 块）。"""
    if protect_i:
        # 丢弃子空间 = 前 d_in 个坐标（都在 M 块里）⇒ in 块（最后 d_in 个坐标）全保留。
        # 保留维数 = K − d_in = d_m（需要 2k ≥ 2n）。
        keep = np.ones(K, dtype=bool)
        keep[:d_in] = False
        U = np.eye(K)[:, keep]
        if U.shape[1] != d_m:
            raise ValueError(f"protect_i 需要 2k ≥ 2n（当前 2k={d_m}, 2n={d_in}）")
        return U
    lam, V = np.linalg.eigh(C)
    return np.ascontiguousarray(V[:, ::-1][:, :d_m])


def init_A_align(C: np.ndarray, K: int, d_m: int, V: np.ndarray) -> np.ndarray:
    """与 train.init_A_pca 同一套逻辑，只把「保留子空间」换成 V（C2c 用它）。

    A 前 d_m 列 = V 的正交基，其余补正交补 ⇒ A 把 s 的前 d_m 个主方向映射到 V。
    """
    _, vec = np.linalg.eigh(C)
    U_r = np.ascontiguousarray(vec[:, ::-1][:, :d_m])
    Vp = np.linalg.svd(np.eye(K) - V @ V.T)[0][:, : K - d_m]
    Up = np.linalg.svd(np.eye(K) - U_r @ U_r.T)[0][:, : K - d_m]
    return np.ascontiguousarray(np.column_stack([V, Vp]) @ np.column_stack([U_r, Up]).T)


def iprotect_A_for_basis(U: np.ndarray, K: int, d_in: int) -> np.ndarray:
    """给定保留子空间 span(U)，构造「代数最优」A：把 in 块直接映射进 span(U)。

    A = [U⊥ 的正交基 | U 的前 d_in 列]。因为 2n+2k=K ⇒ d_in + d_m = K，
    所以 A 恰好 K×K 且正交。它让 τ=1 只受 in 路截断限制（基的上界参照）。
    """
    d_m = U.shape[1]
    # A 的最后 d_in 列必须落在 span(U) 里（它们负责把 in 块送进保留子空间）；
    # 剩下的 K-d_in = d_m 列由 [U⊥ | U 的其余列] 补成完整正交基。
    Uc = np.linalg.svd(np.eye(K) - U @ U.T)[0][:, : K - d_m] if d_m < K else np.zeros((K, 0))
    perm = np.concatenate([np.arange(d_in, d_m), np.arange(0, d_in)])   # 让 U 的前 d_in 列排到末尾
    A = np.column_stack([Uc, U[:, perm]])
    assert A.shape == (K, K), A.shape
    return np.ascontiguousarray(A)


def train_A_with_basis(U: np.ndarray, mcfg: dict, S_in, A_init: np.ndarray,
                       seqs, epochs: int = 300, gamma: float = 0.2,
                       lr: float = 8e-3, tau0: float = 0.5) -> np.ndarray:
    """给定冻结的正交基 U，按与 C1 完全相同的目标/参数化训 A（极分解硬投影）。

    这样 C1 与 C2c 才是同一协议：只差「保留子空间是 FFT 频点还是 U」。
    """
    import torch
    from torch_cell import TorchTRNN
    from train import polar_orth
    from losses import make_weights, weighted_traceback_loss

    K, n = mcfg["K"], mcfg["n"]
    ts = torch.as_tensor(np.stack(seqs), dtype=torch.float64)
    model = TorchTRNN(mcfg["N"], K, n, mcfg["k"], S_in, None, A_init,
                      pack=mcfg.get("pack", "re_im"), basis=U)
    P = torch.as_tensor(A_init, dtype=torch.float64).clone().requires_grad_(True)
    opt = torch.optim.Adam([P], lr=lr)
    w = make_weights(10, "exp", tau0, 1.0)
    for _ in range(int(epochs)):
        opt.zero_grad()
        model.A = P                       # P 就在正交群上（末尾硬投影回去）
        st, _ = model.run(ts)
        loss, _info = weighted_traceback_loss(model, st, ts, w, gamma=gamma, normalize=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            P.copy_(polar_orth(P.detach()))
    return polar_orth(P.detach()).numpy()


def eval_basis(cell: BasisCell, seqs, T_trace: int) -> Tuple[np.ndarray, np.ndarray]:
    ni = np.zeros(T_trace); di = np.zeros(T_trace)
    nm = np.zeros(T_trace); dm = np.zeros(T_trace)
    for seq in seqs:
        st = cell.run(seq)
        T = seq.shape[0]
        for i, (m_hat, in_hat) in enumerate(cell.traceback(st[-1], T_trace)):
            ref_in, ref_m = seq[T - 1 - i], st[T - 1 - i]
            ni[i] += float(((in_hat - ref_in) ** 2).sum()); di[i] += float((ref_in ** 2).sum())
            nm[i] += float(((m_hat - ref_m) ** 2).sum()); dm[i] += float((ref_m ** 2).sum())
    return (np.sqrt(ni / np.maximum(di, 1e-30)), np.sqrt(nm / np.maximum(dm, 1e-30)))


def m_covariance(mcfg: dict, A, seqs) -> Tuple[np.ndarray, np.ndarray]:
    cell = TRNNCell(mcfg["N"], mcfg["K"], mcfg["n"], mcfg["k"],
                    selector_in=TemplateSelector(mcfg["N"], indices=[0] * mcfg["n"] if False else
                                                 list(range(mcfg["n"])), M=mcfg["n"]),
                    selector_m=TemplateSelector(mcfg["K"], indices=list(range(1, 1 + mcfg["k"])),
                                                M=mcfg["k"]),
                    pack=mcfg.get("pack", "re_im"), A=A)
    st = np.vstack([cell.run(s)["states"][1:] for s in seqs])
    return st, st.T @ st / max(len(st), 1)


# --------------------------------------------------------------------------- #
def run_cell(mcfg: dict, cfg: dict, tpl, family: str, A_tr: np.ndarray,
             S_in, S_m, bias=None) -> dict:
    from evaluate import curve_metrics, eval_curves
    from verify import make_seqs

    N, K, n, k = mcfg["N"], mcfg["K"], mcfg["n"], mcfg["k"]
    rng = np.random.default_rng(int(cfg["seed"]) + 11 + K * 17 + n)
    train_seqs = make_seqs(tpl, family, 48, int(cfg["T"]), N, rng)
    val = make_seqs(tpl, family, 16, int(cfg["T"]), N, rng)
    T_trace = 10

    # C1：固定 FFT 基 + 训 A
    c1_in, c1_m = eval_curves(A_tr, val, S_in, S_m, mcfg, T_trace)

    # C2：学基（用当前 A 的真实 m 样本；A 不训）
    A0 = np.asarray(A_tr) if bias is None or bias == "same" else bias
    _, C = m_covariance(mcfg, A_tr, train_seqs)
    res = {"family": family, "N": N, "K": K, "n": n, "k": k,
           "rank_m": int(bin_count(K, S_m)), "S_in": list(map(int, S_in)),
           "S_m": list(map(int, S_m)),
           "C1_FFT_Atrained": {"E_in": c1_in.tolist(), "E_m": c1_m.tolist()}}
    # C2c：学基 + **重新训 A**（同一目标、同一参数化、同一 epoch 数）—— 回答「换基后该不该重训 A」
    from diagnostics import s_trajectory
    from cell import TRNNCell as _C
    _c = _C(N, K, n, k, selector_in=TemplateSelector(N, indices=S_in, M=n),
            selector_m=TemplateSelector(K, indices=S_m, M=k),
            pack=mcfg.get("pack", "re_im"), A=A_tr)
    S_all = np.vstack([s_trajectory(_c, x)[0] for x in train_seqs])
    C_s = S_all.T @ S_all / max(len(S_all), 1)
    # C2e：学基 + 代数最优 A（不训练）= 这个基的 τ=1 上界参照；用来分清「基不好」还是「没训到」
    for tag, protect in (("C2e_KLT", False), ("C2f_protectI", True)):
        if protect and 2 * k < 2 * n:
            continue
        U = learn_basis(C, K, 2 * k, 2 * n, protect)
        A_opt = iprotect_A_for_basis(U, K, 2 * n)
        bcell = BasisCell(N, K, n, k, U, A_opt, S_in, pack=mcfg.get("pack", "re_im"))
        e_in, e_m = eval_basis(bcell, val, T_trace)
        res[f"{tag}_A_algebraic"] = {
            "E_in": e_in.tolist(), "E_m": e_m.tolist(),
            "orth_err": float(np.abs(A_opt.T @ A_opt - np.eye(K)).max()),
            "metrics": curve_metrics(c1_in, c1_m, e_in, e_m),
        }

    for tag, protect in (("C2c_KLT", False), ("C2d_protectI", True)):
        if protect and 2 * k < 2 * n:
            continue
        U = learn_basis(C, K, 2 * k, 2 * n, protect)
        A_init = init_A_align(C_s, K, 2 * k, U)
        A_new = train_A_with_basis(U, mcfg, S_in, A_init, train_seqs,
                                   epochs=int(cfg.get("C2_epochs", 300)))
        bcell = BasisCell(N, K, n, k, U, A_new, S_in, pack=mcfg.get("pack", "re_im"))
        e_in, e_m = eval_basis(bcell, val, T_trace)
        res[f"{tag}_A_retrained"] = {
            "E_in": e_in.tolist(), "E_m": e_m.tolist(),
            "A_init_shift": float(np.linalg.norm(A_new - A_init)),
            "metrics": curve_metrics(c1_in, c1_m, e_in, e_m),
            "orth_err": float(np.abs(U.T @ U - np.eye(2 * k)).max()),
        }

    for tag, protect in (("C2a_KLT", False), ("C2b_protectI", True)):
        if protect and 2 * k < 2 * n:
            continue
        for a_tag, A_use in (("A_trained", np.asarray(A_tr)), ("A_untrained", A0 if bias is not None else None)):
            if A_use is None:
                from constraints import make_A
                A_use = make_A("cayley", K, seed=0)
            U = learn_basis(C, K, 2 * k, 2 * n, protect)
            # 正交性自检（换基必须仍是正交基）
            err = float(np.abs(U.T @ U - np.eye(2 * k)).max())
            cell = BasisCell(N, K, n, k, U, A_use, S_in, pack=mcfg.get("pack", "re_im"))
            e_in, e_m = eval_basis(cell, val, T_trace)
            res[f"{tag}_{a_tag}"] = {
                "E_in": e_in.tolist(), "E_m": e_m.tolist(),
                "orth_err": err,
                "metrics": curve_metrics(c1_in, c1_m, e_in, e_m),
            }
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="实验 C：换基消融")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--cells", action="store_true", help="跑 K=32/64 窄带 + 副族一组")
    ap.add_argument("--family", default="窄带三正弦")
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from verify import load_config, load_tpl_module
    from train import run_train
    cfg_all = load_config(Path(args.config))
    tpl = load_tpl_module()
    cfg = {"T": int(cfg_all["verify"].get("T", 20)),
           "C2_epochs": 300,
           "seed": int(cfg_all["verify"].get("seed", 0)),
           "A": cfg_all["A"]}
    out = Path(args.out) if args.out else HERE / "runs" / time.strftime("basis-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    if args.cells:
        plan = [("窄带三正弦", "runs/train-K32/窄带三正弦", 64, 32, 2, 14),
                ("窄带三正弦", "runs/train-K64/窄带三正弦", 128, 64, 4, 28),
                ("高斯脉冲包", None, 64, 32, 8, 8),
                ("线性扫频", None, 64, 32, 8, 8)]
    else:
        K = args.K or 32
        N = args.N or K * 2
        n = args.n or max(1, K // 4)
        k = args.k or (K // 2 - n)
        plan = [(args.family, args.ckpt, N, K, n, k)]

    rows = []
    print("== 实验 C：固定 FFT 基（训 A） vs 学出来的正交基（A 不重点训）==")
    for (fam, ck, N, K, n, k) in plan:
        mcfg = {"N": N, "K": K, "n": n, "k": k, "pack": "re_im",
                "dim_mode": "draft", "seed": 0}
        if ck and (Path(ck) / "ckpt.json").exists():
            ckd = json.loads((Path(ck) / "ckpt.json").read_text(encoding="utf-8"))
            A_tr, S_in, S_m = np.load(Path(ck) / "A.npy"), ckd["S_in"], ckd["S_m"]
        else:
            ns = argparse.Namespace(rounds=2, epochs=150, batch=48, lr=8e-3, t_trace=10,
                                    weight_kind="exp", tau0=0.5, alpha=1.0, gamma=0.2,
                                    no_norm=False, init="pca", allow_endpoints=False,
                                    verbose=False, param="polar")
            r = run_train(mcfg, cfg, tpl, fam, ns)
            A_tr, S_in, S_m = r["A"], r["S_in"], r["S_m"]
        res = run_cell(mcfg, cfg, tpl, fam, A_tr, S_in, S_m)
        rows.append(res)
        base = res["C1_FFT_Atrained"]["E_in"]
        print(f"  {fam:6s} N={N:3d} K={K:2d} n={n:2d} k={k:2d} 秩{res['rank_m']:2d} | "
              f"C1 FFT τ=1 {base[1] * 100:5.1f}% τ½ {_th(base)}")
        for kk in ("C2e_KLT_A_algebraic", "C2f_protectI_A_algebraic",
                   "C2c_KLT_A_retrained", "C2d_protectI_A_retrained",
                   "C2a_KLT_A_trained", "C2b_protectI_A_trained",
                   "C2a_KLT_A_untrained"):
            if kk not in res:
                continue
            e = res[kk]["E_in"]
            m = res[kk]["metrics"]
            print(f"       {kk:26s} τ=1 {e[1] * 100:5.1f}%  τ=1..5 {m['slope_trained'] * 100:5.1f}%"
                  f"  τ½ {m['tau_half_trained']}  正交误差 {res[kk]['orth_err']:.1e}")

    (out / "report.json").write_text(
        json.dumps({"basis_ablation": {"rows": rows,
                                       "note": "C1=固定 FFT 基+训 A；C2x=学正交基+简单 A；"
                                               "同 K/同 (n,k)/同验证集"}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    plot(rows, out / "换基消融.png")
    print(f"\n→ {out/'report.json'}")
    return 0


def _th(curve) -> Optional[int]:
    c = np.asarray(curve)
    hit = np.where(c > 0.5)[0]
    return int(hit[0]) if len(hit) else None


def plot(rows: List[dict], out_png: Path) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, len(rows), figsize=(5.6 * len(rows), 4.2), squeeze=False)
    for ax, r in zip(axes[0], rows):
        tau = np.arange(len(r["C1_FFT_Atrained"]["E_in"]))
        style = [("C1_FFT_Atrained", "C1 固定 FFT 基 + 训 A", "#c2185b", "-"),
                 ("C2c_KLT_A_retrained", "C2c 学基(KLT) + **重训 A**", "#e65100", "-"),
                 ("C2d_protectI_A_retrained", "C2d 学基(保 I) + 重训 A", "#6a1b9a", "--"),
                 ("C2e_KLT_A_algebraic", "C2e 学基 + 代数最优 A（上界）", "#f57c00", ":"),
                 ("C2a_KLT_A_trained", "C2a 学基(KLT) + 同 A", "#1976d2", "-"),
                 ("C2b_protectI_A_trained", "C2b 学基(保 I 块) + 同 A", "#00897b", "--"),
                 ("C2a_KLT_A_untrained", "C2a 学基(KLT) + 未训 A", "#8d6e63", ":")]
        for key, lab, col, ls in style:
            if key not in r:
                continue
            ax.plot(tau, np.array(r[key]["E_in"]) * 100, marker="o", ms=3, lw=1.8, ls=ls,
                    color=col, label=lab)
        ax.axhline(50, color="#9e9e9e", ls=":", lw=1)
        ax.set_title(f"{r['family']} K={r['K']} n={r['n']} k={r['k']}", fontsize=10)
        ax.set_xlabel("τ")
        ax.set_ylabel("E_in(τ) %")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("实验 C：换基是否优于 FFT（同 K / 同 (n,k) / 同验证集）", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    raise SystemExit(main())
