#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评估与度量（不依赖 torch —— 推理/验收路径只用 numpy + cell.py）。

`train.py` 与 `verify.py` 共用这一份，避免两处算 τ 曲线算出两个数。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from cell import TRNNCell, bin_count
from selector import TemplateSelector


def make_cell(mcfg: dict, A: np.ndarray, S_in, S_m,
              branch_in=None, branch_m=None) -> TRNNCell:
    """S_in/S_m 为 None 表示该支路走 branch（表示层）；否则走原来的 bins 路径。"""
    return TRNNCell(mcfg["N"], mcfg["K"], mcfg["n"], mcfg["k"],
                    selector_in=(TemplateSelector(mcfg["N"], indices=S_in, M=mcfg["n"])
                                 if S_in is not None else None),
                    selector_m=(TemplateSelector(mcfg["K"], indices=S_m, M=mcfg["k"])
                                if S_m is not None else None),
                    pack=mcfg.get("pack", "amp_phase"),
                    dim_mode=mcfg.get("dim_mode", "draft"), A=A,
                    branch_in=branch_in, branch_m=branch_m)


def lowpass_matrix(cell: TRNNCell, S: Sequence[int], L: int) -> np.ndarray:
    """把「低通再补零逆变换」写成显式 L×L 矩阵（逐列去问 cell 自己，只读）。

    与 §1 的 P_low 对应；注意它的**秩是 bin_count(S)** 而不是 2|S| ——
    端点频点占 2 个槽位只给 1 个实自由度。
    """
    return np.stack([cell.reconstruct(cell.lowpass(e, S), L, S) for e in np.eye(L)], axis=1)


def eval_curves(A: np.ndarray, seqs: List[np.ndarray], S_in, S_m,
                mcfg: dict, T_trace: int,
                branch_in=None, branch_m=None) -> Tuple[np.ndarray, np.ndarray]:
    """分路 RMS 相对误差随 τ 的曲线：(E_in(τ), E_m(τ))。"""
    cell = make_cell(mcfg, A, S_in, S_m, branch_in=branch_in, branch_m=branch_m)
    ni = np.zeros(T_trace); di = np.zeros(T_trace)
    nm = np.zeros(T_trace); dm = np.zeros(T_trace)
    for seq in seqs:
        r = cell.run(seq)
        states = r["states"]
        T = seq.shape[0]
        for i, (m_hat, in_hat) in enumerate(cell.traceback(states[-1], T_trace)):
            ref_in, ref_m = seq[T - 1 - i], states[T - 1 - i]
            ni[i] += float(((in_hat - ref_in) ** 2).sum()); di[i] += float((ref_in ** 2).sum())
            nm[i] += float(((m_hat - ref_m) ** 2).sum()); dm[i] += float((ref_m ** 2).sum())
    return (np.sqrt(ni / np.maximum(di, 1e-30)), np.sqrt(nm / np.maximum(dm, 1e-30)))


def tau_half(curve: Sequence[float], thr: float = 0.5) -> Optional[int]:
    """可用页数：误差首次越过阈值的 τ。None = 全程都没越过（最理想）。"""
    hit = np.where(np.asarray(curve) > thr)[0]
    return int(hit[0]) if len(hit) else None


def is_monotone_non_decreasing(curve: Sequence[float], win: int = 3,
                               tol: float = 0.15) -> bool:
    """E(τ) 非降（允许小波动）：滑动中位数逐段比较，回落超过 tol 相对量才算违反。"""
    c = np.asarray(curve, dtype=float)
    if len(c) < win + 1:
        return True
    med = np.array([np.median(c[i:i + win]) for i in range(len(c) - win + 1)])
    drops = med[:-1] - med[1:]                       # 正值 = 误差在下降
    return bool(np.all(drops <= tol * np.maximum(med[:-1], 1e-30)))


def stability_report(cell: TRNNCell, tpl, family: str, T_long: int = 200) -> dict:
    """‖m_t‖ 随 t：长发散 / 塌零都算失稳（第二轮 §5.5、第三轮禁区）。"""
    seq = tpl.make_family(family, T_long, cell.N, np.random.default_rng(99))
    st = cell.run(seq)["states"][1:]
    norms = np.linalg.norm(st, axis=1)
    ratio = float(norms.max() / max(norms.min(), 1e-12))
    return {"m_norm_first": float(norms[0]), "m_norm_last": float(norms[-1]),
            "norms": norms.tolist(),
            "m_norm_min": float(norms.min()), "m_norm_max": float(norms.max()),
            "max_over_min": ratio,
            "ok_bounded": bool(1e-3 < ratio < 1e2 and norms.max() < 1e3)}


def slope(curve: Sequence[float], lo: int = 1, hi: int = 6) -> float:
    """τ=lo..hi 的均值（斜率代理）。"""
    c = np.asarray(curve, dtype=float)
    return float(np.mean(c[lo:min(hi, len(c))]))


def rank_info(mcfg: dict, S_in, S_m) -> Dict[str, int]:
    return {"rank_in": int(bin_count(mcfg["N"], S_in)),
            "rank_m": int(bin_count(mcfg["K"], S_m)),
            "d_in": 2 * mcfg["n"], "d_m": 2 * mcfg["k"]}


def curve_metrics(base_in, base_m, tr_in, tr_m, thr: float = 0.5) -> dict:
    """第二轮 §5 的四项判读（1..5 全都在这里算出来）。"""
    b = np.asarray(base_in); t = np.asarray(tr_in)
    return {
        "tau0_trained": float(t[0]),
        "tau1_base": float(b[1]) if len(b) > 1 else None,
        "tau1_trained": float(t[1]) if len(t) > 1 else None,
        "slope_base": slope(b), "slope_trained": slope(t),
        "slope_gain": float(slope(b) - slope(t)),
        "tau_half_base": tau_half(b, thr), "tau_half_trained": tau_half(t, thr),
        "pages_gain": (None if (tau_half(t, thr) is None or tau_half(b, thr) is None)
                       else int(tau_half(t, thr) - tau_half(b, thr))),
        "em_slope_base": slope(base_m), "em_slope_trained": slope(tr_m),
        "monotone_trained": is_monotone_non_decreasing(t),
        "below_zero_predict": bool(np.mean(t[1:6]) < 0.9) if len(t) >= 6 else None,
    }
