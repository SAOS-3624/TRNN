#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""混合表示：尖峰精确 + 多项式补缝（2n 预算内自动分配），以及"怎么给一族选表示"。

混合模型 H(n')：
    花 2n' 个实数传 n' 个**精确**尖峰（= 能量 top-n' 的复系数）；
    剩下 2(n−n') 个实数用**多项式拟合残差**（Re/Im 两个多项式，不走 log/相位，因为残差可正可负）。
    端点 H(n)=A1（全给尖峰）、H(0)=全给多项式（Re/Im 版）。
    ⇒ 三种先验（缝隙为 0 / 整条谱平滑 / 混合）变成一个可调量 n'，由数据自己选。

"普适的训练方法"（回答用户的核心问题）：
    对每一族，**只用该族自己的训练帧 + 重建误差**做一次模型选择：
        ① 候选集 = {A1, A2, 多项式(log-amp), H(1..n−1) × 两种权重}
        ② 在**拟合集**上算每个候选的重建误差
        ③ 在**留出集**上验证，取留出误差最小的候选 → 冻结成该族的"密钥"
    没有任何标签、没有任务损失、不需要碰 A —— 与 §7 学频点模板是同一套逻辑，
    只是把"选哪些 bin"扩成"选哪种表示 + 多少尖峰"。

用法：
    python hybrid_select.py                # 逐族逐 (N,n) 扫描 + 自动选择对比
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from poly_select import (EPS_REL, bin_w, cheb_design, rebuild_bins, rebuild_from_spec,
                         rebuild_poly, rel_rms, spec, support_energy, wls)


# --------------------------------------------------------------------------- #
def residual_poly_channel(c: np.ndarray, S: np.ndarray, n_poly: int,
                          w_mode: str = "c") -> np.ndarray:
    """用 n_poly 个「复系数对」（= 2·n_poly 个实数）拟合**非锚点**位置的残差。

    残差可正可负、可复 ⇒ 用 Re/Im 两个多项式（不用 log/相位）。
    预算：(d_re+1) + (d_im+1) = 2·n_poly ⇒ d_re + d_im = 2·n_poly − 2。
    """
    L = 2 * (len(c) - 1)
    ch = np.zeros_like(c)
    if len(S):
        ch[S] = c[S]
    if n_poly <= 0:
        return ch

    d_total = 2 * n_poly - 2
    d_re = d_total // 2
    d_im = d_total - d_re
    deg = max(d_re, d_im)
    D = cheb_design(L, deg)

    mask = np.ones(len(c), dtype=bool)
    mask[S] = False
    if mask.sum() == 0:
        return ch

    r = c.copy()
    r[S] = 0.0
    w = np.abs(c) if w_mode == "c" else np.abs(r)
    coef_re = wls(D[mask, : d_re + 1], r[mask].real, w[mask])
    coef_im = wls(D[mask, : d_im + 1], r[mask].imag, w[mask])
    rec = (D[:, : d_re + 1] @ coef_re) + 1j * (D[:, : d_im + 1] @ coef_im)
    ch = np.where(mask, rec, ch)
    ch[S] = c[S]
    ch[0] = ch[0].real
    ch[-1] = ch[-1].real
    return ch


def hybrid_recon(v: np.ndarray, n: int, n_anchor: int, w_mode: str = "c") -> np.ndarray:
    L = v.size
    c = spec(v)
    S = support_energy(c, n_anchor) if n_anchor > 0 else np.array([], dtype=int)
    ch = residual_poly_channel(c, S, n - n_anchor, w_mode=w_mode)
    return rebuild_from_spec(ch, L)


# --------------------------------------------------------------------------- #
def candidates(n: int) -> List[Tuple[str, callable]]:
    """候选表示（同一个 2n 预算）。"""
    out: List[Tuple[str, callable]] = [
        ("A1_bins_topn", lambda v: rebuild_bins(spec(v), support_energy(spec(v), n), v.size)),
        ("A2_bins_skip_ep", lambda v: rebuild_bins(spec(v), support_energy(spec(v), n, True), v.size)),
    ]
    # （log-amp 多项式只有一个权重版：|c|，上一轮已证最好）
    out.append(("P_logamp", lambda v: rebuild_poly(
            spec(v), support_energy(spec(v), n, True), *deg_pair(n), "global",
            w_amp=np.abs(spec(v)) / max(np.abs(spec(v)).max(), 1e-30),
            w_phi=np.abs(spec(v)) / max(np.abs(spec(v)).max(), 1e-30))[0]))
    for k in range(1, n):
        for wm in ("c", "r"):
            out.append((f"H{k}_{wm}", lambda v, k=k, wm=wm: hybrid_recon(v, n, k, wm)))
    return out


def deg_pair(n: int) -> Tuple[int, int]:
    d = 2 * n - 2
    return d // 2, d - d // 2


# --------------------------------------------------------------------------- #
def run_cell(X_fit: np.ndarray, X_val: np.ndarray, n: int) -> dict:
    """返回每个候选在 fit/val 上的误差，以及自动选择的结果。"""
    cand = candidates(n)
    rows = []
    for name, fn in cand:
        e_fit = float(np.mean([rel_rms(v, fn(v)) for v in X_fit]))
        e_val = float(np.mean([rel_rms(v, fn(v)) for v in X_val]))
        rows.append({"name": name, "fit": e_fit, "val": e_val})
    rows.sort(key=lambda r: r["fit"])
    picked = rows[0]
    oracle = min(rows, key=lambda r: r["val"])
    return {"rows": rows, "picked": picked, "oracle": oracle,
            "regret": picked["val"] - oracle["val"]}


def main() -> int:
    ap = argparse.ArgumentParser(description="混合表示 + 按族自动选表示")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--J", type=int, default=48)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--families", default=None)
    args = ap.parse_args()

    from verify import load_config, load_tpl_module, make_seqs
    cfg = load_config(Path(args.config))
    tpl = load_tpl_module()
    seed = int(cfg["verify"].get("seed", 0))
    fams = ([f.strip() for f in args.families.split(",")] if args.families
            else ["窄带三正弦", "高斯脉冲包", "线性扫频"])
    out = Path(args.out) if args.out else HERE / "runs" / "hybrid"
    out.mkdir(parents=True, exist_ok=True)

    plan = [(16, 2), (32, 2), (32, 4), (64, 4), (64, 8), (128, 8)]
    summary: List[dict] = []
    print("== 混合表示：每个 (族, N, n) 扫所有候选，看 oracle 与「自动选择」是否一致 ==")
    for fam in fams:
        for (N, n) in plan:
            if N < 2 * n + 2:
                continue
            X = np.vstack(make_seqs(tpl, fam, args.J, 8, N,
                                    np.random.default_rng(seed + 11 + N * 7 + n)))
            rng = np.random.default_rng(seed + 101 + N + n)
            reg, pick_hits, orc_hits = [], [], []
            for _ in range(int(args.folds)):
                idx = rng.permutation(len(X))
                n_val = max(8, len(X) // 4)
                val, fit = X[idx[:n_val]], X[idx[n_val:]]
                r = run_cell(fit, val, n)
                reg.append(r["regret"])
                pick_hits.append(r["picked"]["name"])
                orc_hits.append(r["oracle"]["name"])
            # 用全量 fit、单独留出集做最终一次报告
            idx = rng.permutation(len(X))
            val, fit = X[idx[:16]], X[idx[16:]]
            r = run_cell(fit, val, n)
            row = {"family": fam, "N": N, "n": n,
                   "picked": r["picked"]["name"], "picked_val": r["picked"]["val"],
                   "oracle": r["oracle"]["name"], "oracle_val": r["oracle"]["val"],
                   "regret_median": float(np.median(reg)),
                   "pick_stability": float(np.mean([p == max(set(pick_hits), key=pick_hits.count)
                                                    for p in pick_hits])),
                   "all": r["rows"]}
            summary.append(row)
            print(f"{fam[:6]:8s} N={N:3d} n={n:2d} | 自动选 {r['picked']['name']:14s} "
                  f"{r['picked']['val'] * 100:6.2f}%  | oracle {r['oracle']['name']:14s} "
                  f"{r['oracle']['val'] * 100:6.2f}%  | 后悔 {np.median(reg) * 100:5.2f}pt  "
                  f"| 选择稳定度 {row['pick_stability'] * 100:3.0f}%")

    print("\n-- 混合扫描（窄带 / 高斯 / 平滑探测：n' 从 0 到 n，看有没有中间最优）--")
    for fam, X in (("窄带三正弦", None), ("高斯脉冲包", None)):
        for (N, n) in ((32, 4), (64, 8)):
            Xf = np.vstack(make_seqs(tpl, fam, args.J, 8, N,
                                     np.random.default_rng(seed + 11 + N * 7 + n)))
            vals = [float(np.mean([rel_rms(v, hybrid_recon(v, n, k)) for v in Xf]))
                    for k in range(0, n + 1)]
            best_k = int(np.argmin(vals))
            print(f"  {fam[:6]:6s} N={N:3d} n={n:2d}  H(n')=" +
                  " ".join(f"{v * 100:5.1f}" for v in vals) + f"   → 最优 n'={best_k}")
            summary.append({"family": fam, "N": N, "n": n, "hybrid_curve": vals,
                            "hybrid_best_n_anchor": best_k})

    (out / "report.json").write_text(
        json.dumps({"hybrid": {"rows": summary,
                               "note": "候选 = A1/A2/多项式(log-amp)/混合 H(n')×{w=|c|,w=|r|}；"
                                       "自动选择 = 拟合集上误差最小者在留出集上的表现；"
                                       "后悔 = 自动选 vs 留出集 oracle 的差（百分点）"}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {out/'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
