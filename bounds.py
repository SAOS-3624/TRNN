#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 A：代数上界（只算，不训练）—— 第五轮 §3。

问题：低秩投影能做到多好？
    min_{rank(Q)=r}  E‖ P_I (I−Q) s ‖²,   r = rank(S_m) = bin_count(S_m)

**闭式解**（本文件实现的就是这条，不是数值优化）：
放宽 Q 为任意 rank≤r 的线性算子 R，则
    E‖(G − R)s‖² = ‖(G − R)L‖²_F   （C = LLᵀ 为 s 的协方差，G = P_I 取 in 块）
    ⇒ 最优 = Ĝ = G·L 的**第 r 个之后的奇异值平方和**
又 Ĝ Ĝᵀ = G C G ⇒ σ²(Ĝ) = λ(G C G)，即 **in 块协方差子阵的本征值**。所以

    bound² = Σ_{i>r} λ_i(G C G)          （r ≥ d_in 时恒为 0）

注意它与实测 τ=1 的口径差：这是 s 空间里的残差能量，换算成 E_in 的**保守上界**是
`sqrt(bound²)/rms‖in‖`（因为 reconstruct 是正交投影、只会收缩）。

判定表（第五轮 §3）：
    上界 ≈ 实测  ⇒ 结构（槽位/秩）不够，别再调优化
    上界 ≪ 实测  ⇒ 优化没到（换初始化 / 加轮数 / Riemannian）

用法：
    python bounds.py                      # 主表：三族 × K=8/16/32/64 的最优配比
    python bounds.py --epochs 100 --K 16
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

from cell import TRNNCell, bin_count                                    # noqa: E402
from diagnostics import s_trajectory                                     # noqa: E402

FAMILIES = ["窄带三正弦", "高斯脉冲包", "线性扫频"]
# 每个 K 下的「甜区」配比（第四轮 §3.2 实测），外加 K=16 的 (4,4) 用于与网格对齐
RATIOS = {8: [(2, 2)], 16: [(2, 6), (4, 4)], 32: [(2, 14), (8, 8)], 64: [(4, 28), (16, 16)]}


# --------------------------------------------------------------------------- #
# 上界（纯 numpy，闭式）
# --------------------------------------------------------------------------- #
def s_matrix(A: np.ndarray, mcfg: dict, S_in, S_m, seqs) -> np.ndarray:
    cell = TRNNCell(mcfg["N"], mcfg["K"], mcfg["n"], mcfg["k"],
                    selector_in=__import__("selector").TemplateSelector(
                        mcfg["N"], indices=S_in, M=mcfg["n"]),
                    selector_m=__import__("selector").TemplateSelector(
                        mcfg["K"], indices=S_m, M=mcfg["k"]),
                    pack=mcfg.get("pack", "re_im"), A=A)
    return np.vstack([s_trajectory(cell, s)[0] for s in seqs])


def algebraic_bound(S: np.ndarray, d_in: int, r: int) -> dict:
    """Σ_{i>r} λ_i(G C G)：in 块协方差子阵的本征值尾巴。"""
    K = S.shape[1]
    C = S.T @ S / max(len(S), 1)
    G = np.zeros((K, K))
    G[K - d_in:, K - d_in:] = np.eye(d_in)
    CII = G @ C @ G
    lam = np.sort(np.linalg.eigvalsh(CII))[::-1]
    lam = np.maximum(lam, 0.0)
    tail = float(lam[r:].sum()) if r < len(lam) else 0.0
    return {"bound_s2": tail, "eig_cii": lam.tolist(),
            "r": int(r), "d_in": int(d_in),
            "saturated": bool(r >= d_in),
            "trace_cii": float(lam.sum())}


def bound_to_relative(bound_s2: float, seqs) -> float:
    """把 s 空间的残差能量换成 E_in 的相对量（保守上界）。"""
    rms_in = float(np.sqrt(np.mean([float((np.asarray(s) ** 2).mean()) for s in seqs])))
    return float(np.sqrt(max(bound_s2, 0.0)) / max(rms_in, 1e-30))


def verdict_of(bound_rel: float, measured: float, iprotect: Optional[float]) -> str:
    """三列读数 → 判定。

    上界 = 0 是常态（只要 rank(S_m) ≥ d_in，「保住 I 块」就存在）⇒ 上界对 τ=1 没有判别力，
    真正的分水岭是「代数构造解能不能到 0」。所以判定按：
      构造解 ≈ 0 而训练实测大  ⇒ 优化没到（结构允许 0）
      构造解本身大（rank < d_in）⇒ 结构不够
    """
    if bound_rel <= 1e-9:                     # 饱和：结构上允许 0
        if measured <= 0.05:
            return "达标"
        if iprotect is not None and iprotect > 0.2:
            return "结构不够（构造解也压不下）"
        return "优化没到（结构允许 0，训练没到）"
    if measured <= 1.5 * bound_rel + 0.02:
        return "结构不够（贴住上界）"
    if measured > 3 * bound_rel + 0.05:
        return "优化没到"
    return "介于两者"


def iprotect_tau1(A_trained, mcfg: dict, S_in, S_m, seqs, T_trace: int = 10) -> dict:
    """代数构造解：A 取「把 in 块旋进保留子空间」的那一组（不训练），量它的 τ=1。

    A = [V⊥ 的正交基 | V 的正交基]，V = 保留子空间（低通算子的值域）。
    条件：rank(S_m) ≥ d_in = 2n；否则不可构造，返回 None。
    """
    from evaluate import eval_curves, lowpass_matrix
    K, N, n = mcfg["K"], mcfg["N"], mcfg["n"]
    d_in = 2 * n
    cell = TRNNCell(N, K, n, mcfg["k"],
                    selector_in=__import__("selector").TemplateSelector(N, indices=S_in, M=n),
                    selector_m=__import__("selector").TemplateSelector(K, indices=S_m, M=mcfg["k"]),
                    pack=mcfg.get("pack", "re_im"), A=A_trained)
    P = lowpass_matrix(cell, S_m, K)
    r = int(np.linalg.matrix_rank(P))
    if r < d_in:
        return {"applicable": False, "rank": r, "tau1": None}
    V = np.linalg.svd(P)[0][:, :r]
    Uc = np.linalg.svd(np.eye(K) - V @ V.T)[0][:, : K - r] if r < K else np.zeros((K, 0))
    A = np.column_stack([Uc, V])
    e_in, _e_m = eval_curves(A, seqs, S_in, S_m, mcfg, T_trace)
    return {"applicable": True, "rank": r, "tau1": float(e_in[1]), "E_in": e_in.tolist()}


# --------------------------------------------------------------------------- #
# 测量：训一遍（rounds=1）拿到实测 τ=1
# --------------------------------------------------------------------------- #
def measure(mcfg: dict, cfg: dict, tpl, family: str, args, seqs, val) -> dict:
    from train import run_train
    ns = argparse.Namespace(
        rounds=args.rounds, epochs=args.epochs, batch=args.batch, lr=8e-3,
        t_trace=10, weight_kind="exp", tau0=0.5, alpha=1.0, gamma=0.2,
        no_norm=False, init="pca", allow_endpoints=False, verbose=False, param="polar")
    r = run_train(mcfg, cfg, tpl, family, ns, train_seqs=seqs, val_seqs=val)
    return {"S_in": r["S_in"], "S_m": r["S_m"], "rank_m": r["rank_m"],
            "tau1_base": r["tau1_base"], "tau1_trained": r["tau1_trained"],
            "E_in": r["trained_in"], "A": r["A"]}


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="实验 A：代数上界 vs 实测")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--families", default=None)
    ap.add_argument("--K", default=None, help="只跑某个 K（逗号分隔）")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--pack", default="re_im", choices=["amp_phase", "re_im"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from verify import load_config, load_tpl_module, make_seqs
    cfg_all = load_config(Path(args.config))
    tpl = load_tpl_module()
    base = {"A": cfg_all["A"], "T": int(cfg_all["verify"].get("T", 20)),
            "sigma_e": 0.0, "seed": int(cfg_all["verify"].get("seed", 0))}
    fams = [f.strip() for f in args.families.split(",")] if args.families else FAMILIES
    Ks = [int(x) for x in args.K.split(",")] if args.K else [8, 16, 32, 64]
    out = Path(args.out) if args.out else HERE / "runs" / time.strftime("bounds-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    print("== 实验 A：代数上界 vs 实测 τ=1（上界是 E_in 的保守下界参照）==")
    for fam in fams:
        for K in Ks:
            N = K * 2
            for (n, k) in RATIOS.get(K, [(max(1, K // 4), K // 2 - max(1, K // 4))]):
                rng = np.random.default_rng(int(base["seed"]) + 7 + K * 131 + n)
                seqs = make_seqs(tpl, fam, int(args.batch), int(base["T"]), N, rng)
                val = make_seqs(tpl, fam, 16, int(base["T"]), N, rng)
                mcfg = {"N": N, "K": K, "n": n, "k": k, "pack": args.pack,
                        "dim_mode": "draft", "seed": 0}
                cfg = dict(base, model=mcfg)
                t0 = time.time()
                m = measure(mcfg, cfg, tpl, fam, args, seqs, val)
                S = s_matrix(m["A"], mcfg, m["S_in"], m["S_m"], seqs)
                b = algebraic_bound(S, 2 * n, bin_count(K, m["S_m"]))
                brel = bound_to_relative(b["bound_s2"], seqs)
                # 「代数构造解」：把 I 块直接旋进保留子空间（rank ≥ d_in 时存在）。
                # 这是不训练就能拿到的最优 τ=1，用来区分「结构不够」与「优化没到」。
                ip = iprotect_tau1(m["A"], mcfg, m["S_in"], m["S_m"], val, 10)
                verdict = verdict_of(brel, m["tau1_trained"], ip["tau1"])
                rows.append({
                    "family": fam, "N": N, "K": K, "n": n, "k": k,
                    "rank_m": b["r"], "d_in": b["d_in"],
                    "S_m": m["S_m"], "S_in": m["S_in"],
                    "bound_s2": b["bound_s2"], "bound_rel": brel,
                    "saturated": b["saturated"],
                    "tau1_base": m["tau1_base"], "tau1_trained": m["tau1_trained"],
                    "E_in_trained": m["E_in"],
                    "iprotect_rank": ip["rank"], "iprotect_applicable": ip["applicable"],
                    "iprotect_tau1": ip["tau1"], "verdict": verdict,
                    "train_s": time.time() - t0,
                })
                print(f"  {fam:6s} N={N:3d} K={K:2d} n={n:2d} k={k:2d} 秩{b['r']:2d}/d_in={b['d_in']:2d} | "
                      f"上界 {brel * 100:6.1f}%  构造解 {ip['tau1'] * 100 if ip['tau1'] is not None else float('nan'):6.1f}%  "
                      f"训练实测 {m['tau1_trained'] * 100:6.1f}% (基线 {m['tau1_base'] * 100:5.1f}%)  → {verdict}")

    (out / "report.json").write_text(
        json.dumps({"algebraic_bound": {"rows": rows,
                                        "config": {"epochs": args.epochs, "rounds": args.rounds,
                                                   "pack": args.pack, "batch": args.batch},
                                        "note": "上界 = sqrt(Σ_{i>r}λ_i(G C G))/rms‖in‖，"
                                                "在 s 空间闭式算出；实测来自 rounds=1 的训练"}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    plot(rows, out / "上界_vs_实测.png")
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
    fams = sorted({r["family"] for r in rows}, key=FAMILIES.index)
    fig, axes = plt.subplots(1, len(fams), figsize=(5.0 * len(fams), 4.0), squeeze=False)
    for ax, fam in zip(axes[0], fams):
        sel = [r for r in rows if r["family"] == fam]
        Ks = sorted({r["K"] for r in sel})
        x = np.arange(len(Ks))
        b = [np.mean([r["bound_rel"] for r in sel if r["K"] == K]) for K in Ks]
        m = [np.mean([r["tau1_trained"] for r in sel if r["K"] == K]) for K in Ks]
        base = [np.mean([r["tau1_base"] for r in sel if r["K"] == K]) for K in Ks]
        ax.plot(x, np.array(base) * 100, ls=":", marker="o", ms=4, color="#90a4ae", label="未训练基线")
        ax.plot(x, np.array(m) * 100, marker="s", ms=4, lw=2, color="#c2185b", label="实测 τ=1（训练后）")
        ax.plot(x, np.array(b) * 100, marker="^", ms=5, lw=2, ls="--", color="#00897b",
                label="代数上界（保守）")
        ax.set_xticks(x)
        ax.set_xticklabels([f"K={K}" for K in Ks])
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylabel("相对误差 %")
        ax.set_title(fam, fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("实验 A：上界贴着实测 ⇒ 结构不够；实测远高于上界 ⇒ 优化没到", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    raise SystemExit(main())
