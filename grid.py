#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第三轮：K × (n/k) 二维网格 + 按路分开的账 + 资源账（§4 / §5 / §6）。

对每个 (N,K) 与每个允许的 n（k = K/2 − n），训练 A + 模板交替对齐，记录：
  τ=1 误差、τ=1..5 均值（斜率代理）、τ½（可用页数）、E_in(τ)、E_m(τ)、
  保留子空间的实际秩 bin_count(S_m)、cond/σmin、参数量、单步耗时。

产出：
  report.json（含 grid_K_ratio、control_bad_ratio、spectral_bounds、resources）
  两张热力图（τ½ / 斜率）
  每族每 K 的诊断图（§4.5）
  两个谱下界随 K 的变化图（§3.4）

用法：
    python grid.py --quick                 # 小网格（默认，约 10 分钟）
    python grid.py --families 窄带三正弦    # 只跑一族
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

FAMILIES = ["窄带三正弦", "高斯脉冲包", "线性扫频"]
LADDER = [(16, 8), (32, 16), (64, 32), (128, 64)]


# --------------------------------------------------------------------------- #
# 网格定义
# --------------------------------------------------------------------------- #
def n_grid(K: int, N: int, full: bool = False) -> List[int]:
    """允许的 n：1 ≤ n ≤ min(K/2−1, rfft_len(N))，保证 k=K/2−n ≥ 1。"""
    hi = min(K // 2 - 1, N // 2 + 1)
    if full:
        return list(range(1, hi + 1))
    cand = [1, 2, 4, 8, 12, 16, 24, 31]
    pick = [n for n in cand if n <= hi]
    if hi >= 1 and (not pick or pick[-1] != hi):
        pick.append(hi)
    if len(pick) < 3 and hi >= 3:
        pick = sorted(set([1, hi // 2 or 1, hi]))
    return sorted(set(n for n in pick if 1 <= n <= hi))


def measure_step_ms(cell, N: int, reps: int = 200) -> float:
    rng = np.random.default_rng(0)
    v = rng.normal(size=N)
    m = cell.initial_state()
    cell.step(v, m)                       # 预热
    t0 = time.perf_counter()
    for _ in range(reps):
        m = cell.step(v, m)
    return (time.perf_counter() - t0) / reps * 1000.0


def spectral_bounds(tpl, family: str, N: int, K: int, mcfg: dict, seqs, thr: float = 0.95):
    """§3.4：in 族协方差与 m 样本谱的显著本征值个数（覆盖 thr 能量）。"""
    from diagnostics import s_trajectory
    from train import make_cell
    from cell import TRNNCell
    from constraints import make_A
    from selector import FixedLowpass

    X = np.vstack(seqs)
    Ci = np.cov(X.T)
    li = np.sort(np.linalg.eigvalsh(Ci))[::-1]
    li = np.maximum(li, 0)
    n_in = int(np.searchsorted(np.cumsum(li) / max(li.sum(), 1e-30), thr) + 1)

    boot = TRNNCell(N, K, mcfg["n"], mcfg["k"], selector_in=FixedLowpass(N, mcfg["n"]),
                    selector_m=FixedLowpass(K, mcfg["k"]), A=make_A("cayley", K, seed=0),
                    pack=mcfg.get("pack", "re_im"))
    S = np.vstack([s_trajectory(boot, s)[0][:, :K] for s in seqs])   # 用 s 的 m 块近似
    Xm = np.vstack([boot.run(s)["states"][:-1] for s in seqs])
    Cm = np.cov(Xm.T)
    lm = np.sort(np.linalg.eigvalsh(Cm))[::-1]
    lm = np.maximum(lm, 0)
    n_m = int(np.searchsorted(np.cumsum(lm) / max(lm.sum(), 1e-30), thr) + 1)
    return {"n_sig_in": n_in, "n_sig_m": n_m,
            "eig_in_rel": (li / max(li.sum(), 1e-30)).tolist(),
            "eig_m_rel": (lm / max(lm.sum(), 1e-30)).tolist()}


# --------------------------------------------------------------------------- #
# 出图
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def heatmap(rows: List[dict], key: str, family: str, out_png: Path,
            title: str, fmt: str = "{:.1f}") -> Optional[Path]:
    """(K, n/K) 网格热力图：行=K，列=n（只画该族）。"""
    plt = _plt()
    sel = [r for r in rows if r["family"] == family]
    if not sel:
        return None
    Ks = sorted({r["K"] for r in sel})
    ns = sorted({r["n"] for r in sel})
    M = np.full((len(Ks), len(ns)), np.nan)
    for r in sel:
        M[Ks.index(r["K"]), ns.index(r["n"])] = r[key] if r[key] is not None else np.nan
    fig, ax = plt.subplots(figsize=(1.0 * len(ns) + 3.2, 0.9 * len(Ks) + 2.2))
    im = ax.imshow(M, cmap="viridis", aspect="auto", origin="lower")
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([f"n={n}" for n in ns], fontsize=8)
    ax.set_yticks(range(len(Ks)))
    N_of = {r["K"]: r["N"] for r in sel}
    ax.set_yticklabels([f"K={K}\n(N={N_of.get(K, '?')})" for K in Ks], fontsize=8)
    ax.set_xlabel("n（in 路槽位 2n；k = K/2 − n）")
    for i in range(len(Ks)):
        for j in range(len(ns)):
            v = M[i, j]
            if not np.isnan(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                        color="white" if v < np.nanmax(M) * 0.6 else "black")
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_png


def plot_bounds(bounds: dict, out_png: Path) -> Optional[Path]:
    plt = _plt()
    fams = list(bounds.keys())
    fig, axes = plt.subplots(1, len(fams), figsize=(4.6 * len(fams), 3.6), squeeze=False)
    for ax, fam in zip(axes[0], fams):
        d = bounds[fam]
        Ks = sorted(int(k) for k in d)
        ax.plot(Ks, [d[str(K) if str(K) in d else K]["n_sig_in"] for K in Ks],
                marker="o", lw=2, color="#c2185b", label="in 族显著本征值个数")
        ax.plot(Ks, [d[str(K) if str(K) in d else K]["n_sig_m"] for K in Ks],
                marker="s", lw=2, color="#1976d2", label="m 样本显著本征值个数")
        ax.plot(Ks, [K // 2 for K in Ks], ls=":", lw=1.4, color="#9e9e9e",
                label="可用槽位 n+k=K/2")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("K")
        ax.set_ylabel("个数")
        ax.set_title(fam, fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("§3.4 两个谱下界 vs 可用槽位：K 小时两条下界常常没法同时满足", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_png


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="K × (n/k) 二维网格")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--families", default=None, help="逗号分隔；默认三族（副族只跑两档 K）")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--tau0", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.2)
    ap.add_argument("--pack", default="re_im", choices=["amp_phase", "re_im"])
    ap.add_argument("--param", default="polar", choices=["polar", "cayley"])
    ap.add_argument("--init", default="pca", choices=["random", "pca"])
    ap.add_argument("--full", action="store_true", help="每个 K 扫遍所有 n（很慢）")
    ap.add_argument("--control-K", default="16,32", help="固定 N=16 只放大 K 的对照档")
    ap.add_argument("--no-diagnose", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from train import run_train
    from evaluate import make_cell
    from verify import load_config, load_tpl_module, make_seqs
    from selector import TemplateSelector
    import diagnostics as dg

    cfg_all = load_config(Path(args.config))
    tpl = load_tpl_module()
    base_cfg = {"A": cfg_all["A"], "T": int(cfg_all["verify"].get("T", 20)),
                "sigma_e": float(cfg_all["verify"].get("sigma_e", 0.0) or 0.0),
                "seed": int(cfg_all["verify"].get("seed", 0))}
    fams = [f.strip() for f in args.families.split(",")] if args.families else FAMILIES
    main_fam = fams[0]

    out = Path(args.out) if args.out else HERE / "runs" / time.strftime("grid-%Y%m%d-%H%M%S")
    (out / "图").mkdir(parents=True, exist_ok=True)
    (out / "诊断").mkdir(parents=True, exist_ok=True)

    ta = argparse.Namespace(rounds=args.rounds, epochs=args.epochs, batch=args.batch,
                            lr=8e-3, t_trace=10, weight_kind="exp", tau0=args.tau0,
                            alpha=1.0, gamma=args.gamma, no_norm=False, init=args.init,
                            allow_endpoints=False, verbose=False, param=args.param)

    rows: List[dict] = []
    bounds: Dict[str, dict] = {}
    res_table: List[dict] = []

    plan = [(N, K, main_fam) for N, K in LADDER]
    for (N, K) in LADDER:
        for fam in fams[1:]:
            if K == 16:                             # 副族只跑一档，控制总时长
                plan.append((N, K, fam))
    ctrl_Ks = [int(x) for x in str(args.control_K).split(",") if x.strip()]
    for K in ctrl_Ks:
        plan.append((16, K, main_fam))              # 固定 N=16 只放大 K 的对照

    seen = set()
    t_all = time.time()
    for (N, K, fam) in plan:
        for n in n_grid(K, N, full=args.full):
            k = K // 2 - n
            if k < 1:
                continue
            key = (N, K, n, fam)
            if key in seen:
                continue
            seen.add(key)
            mcfg = {"N": N, "K": K, "n": n, "k": k, "pack": args.pack,
                    "dim_mode": "draft", "seed": 0}
            cfg = dict(base_cfg, model=mcfg)
            t0 = time.time()
            try:
                r = run_train(mcfg, cfg, tpl, fam, ta)
            except Exception as e:                  # 单格失败不许拖垮整个网格
                print(f"  [跳过] {fam} N={N} K={K} n={n}：{type(e).__name__}: {e}")
                continue
            dt = time.time() - t0
            rng = np.random.default_rng(1)
            cell = make_cell(mcfg, r["A"], r["S_in"], r["S_m"])
            step_ms = measure_step_ms(cell, N)
            rows.append({
                "family": fam, "N": N, "K": K, "n": n, "k": k, "pack": args.pack,
                "rank_in": r["rank_in"], "rank_m": r["rank_m"],
                "S_in": r["S_in"], "S_m": r["S_m"],
                "tau1_base": r["tau1_base"], "tau1_trained": r["tau1_trained"],
                "slope_base": r["slope_base"], "slope_trained": r["slope_trained"],
                "tau_half_base": r["tau_half_base"], "tau_half_trained": r["tau_half_trained"],
                "E_in_trained": r["trained_in"], "E_m_trained": r["trained_m"],
                "E_in_base": r["baseline_in"], "E_m_base": r["baseline_m"],
                "cond": r["cond"], "sigma_min": r["sigma_min"],
                "params": K * K, "step_ms": step_ms, "train_s": dt,
            })
            print(f"  {fam:6s} N={N:3d} K={K:2d} n={n:2d} k={k:2d} | "
                  f"τ=1 {r['tau1_base'] * 100:5.1f}→{r['tau1_trained'] * 100:5.1f}%  "
                  f"τ½ {r['tau_half_base']}→{r['tau_half_trained']}  "
                  f"秩 {r['rank_m']}/{K}  {step_ms:.3f} ms/step  ({dt:.0f}s)")

        # 每 K 的谱下界与诊断图（主族）
        rng = np.random.default_rng(int(base_cfg["seed"]))
        seqs = make_seqs(tpl, main_fam, 32, int(base_cfg["T"]), N, rng)
        bounds.setdefault(main_fam, {})[str(K)] = spectral_bounds(
            tpl, main_fam, N, K, {"N": N, "K": K, "n": max(1, K // 4), "k": max(1, K // 4),
                                  "pack": args.pack}, seqs)
        if not args.no_diagnose:
            from constraints import make_A
            nm = max(1, K // 4)
            for fam in fams:
                sq = seqs if fam == main_fam else make_seqs(tpl, fam, 16, int(base_cfg["T"]), N, rng)
                try:
                    cell = make_cell({"N": N, "K": K, "n": nm, "k": nm, "pack": args.pack},
                                     make_A("cayley", K, seed=0),
                                     list(range(nm)), list(range(1, 1 + nm)))
                except Exception:
                    continue
                d = dg.diagnose(cell, sq[:8], tpl=tpl, family=fam)
                dg.plot_family(d, out / "诊断" / f"诊断_{fam}_K{K}.png")

    res_table = [{"K": r["K"], "N": r["N"], "params": r["params"],
                  "step_ms": r["step_ms"], "fft_ops": f"O({r['N']}log{r['N']}+{r['K']}log{r['K']})",
                  "loop_ops": f"O({r['K']}²)"} for r in rows]
    seen_k = {}
    for t in res_table:                                  # 每个 K 取中位
        seen_k.setdefault((t["N"], t["K"]), []).append(t["step_ms"])
    res_table = [{"N": n_, "K": k_, "params": k_ * k_,
                  "step_ms_median": float(np.median(v)), "n_cells": len(v)}
                 for (n_, k_), v in sorted(seen_k.items())]

    report = {
        "grid_K_ratio": rows,
        "spectral_bounds": bounds,
        "resources": res_table,
        "control_bad_ratio": _bad_ratio_baseline(),
        "config": {"epochs": args.epochs, "rounds": args.rounds, "batch": args.batch,
                   "tau0": args.tau0, "gamma": args.gamma, "pack": args.pack,
                   "param": args.param, "init": args.init},
        "families": fams,
        "ladder": LADDER,
    }
    (out / "report.json").write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    heatmap(rows, "tau_half_trained", main_fam, out / "图" / f"热力图_τ½_{main_fam}.png",
            f"τ½（可用页数，训练后）— {main_fam}", fmt="{:.0f}")
    heatmap(rows, "slope_trained", main_fam, out / "图" / f"热力图_斜率_{main_fam}.png",
            f"τ=1..5 均值误差（%，训练后）— {main_fam}", fmt="{:.0f}")
    heatmap(rows, "tau1_trained", main_fam, out / "图" / f"热力图_τ1_{main_fam}.png",
            f"τ=1 相对误差（%，训练后）— {main_fam}", fmt="{:.0f}")
    if bounds:
        plot_bounds(bounds, out / "图" / "谱下界_vs_K.png")

    print(f"\n总耗时 {(time.time() - t_all) / 60:.1f} 分钟 → {out}")
    print("资源账（每个 K 单步耗时中位）：")
    for t in res_table:
        print(f"  N={t['N']:3d} K={t['K']:2d}  参数 {t['params']:5d}  {t['step_ms_median']:.3f} ms/step"
              f"  ({t['n_cells']} 格)")
    return 0


def _bad_ratio_baseline() -> dict:
    """上一轮「选了不好的比值」那次的完整配置与结果（§1 要求单独留档，不许覆盖）。"""
    cands = [
        ("runs/verify-20261205-021303/report.json",
         "未训练 · N=16 K=8 n=2 k=2 · 模板选了端点 S_m={0,4}（秩 2）"),
        ("runs/_try2/窄带三正弦/ckpt.json",
         "训练 2 轮 · 模板 S_m={1,3} · amp_phase · Cayley（τ=1 86.6%，几乎没动）"),
    ]
    out = []
    for rel, note in cands:
        p = HERE / rel
        if not p.exists():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        keep = {k: d[k] for k in ("family", "N", "K", "n", "k", "pack", "S_in", "S_m",
                                 "tau", "traj") if k in d}
        if "curve" in d:
            keep["curve"] = d["curve"].get("families", {})
        if "trained_in" in d:
            keep["trained_in"] = d["trained_in"]
            keep["baseline_in"] = d.get("baseline_in")
        out.append({"source": rel, "note": note, "result": keep})
    return {"note": "对照基线：上一轮选错比值/选点时的完整结果，只留档不覆盖", "records": out}


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


if __name__ == "__main__":
    raise SystemExit(main())
