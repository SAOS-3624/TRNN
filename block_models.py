#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""块模型实验：把单边谱均分成 n 块，用 2n 个数表示 —— 用户提的两种方案。

三个候选（同一 2n 预算）：
  Q1 块「平均幅值 + 圆均值相位」      ← 用户原话「取平均值，并在小块上都用平均值」
  Q2 块「复数均值」（最优块常数模型）  ← Q1 的对偶；误差有闭式：块内加权方差
  Q3 块「一个尖峰」：
      Q3a 尖峰放在块内最大 bin（位置由模板/密钥给出）⇒ 只是 A1 的受限版
      Q3b 只传块总能量（实数）放到块内最大 bin，相位钉 0/π ⇒ 丢了相位

关键闭式（用来判"天花板"，不用试就知道有没有戏）：
  块常数的**最优**误差 = Σ_b Σ_{i∈b} w_i·|c_i − c̄_b|²   （c̄_b 为块内加权复均值）
  ⇒ 只要"块内方差"大，块模型就不可能赢，与你怎么编码无关。

对比基线：A1（能量 top-n 零填充）、A2（跳端点）、P1（多项式全局 LS，w=|c| —— 上一轮最好的 poly 变体）。

用法：
    python block_models.py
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

from poly_select import (EPS_REL, bin_w, cheb_design, rebuild_from_spec, rel_rms, spec,
                         support_energy, rebuild_bins, rebuild_poly, wls, smooth_probe)


# --------------------------------------------------------------------------- #
def blocks(L: int, n: int) -> List[np.ndarray]:
    """把单边谱 0..L/2 均分成 n 个连续块（尽量等长）。"""
    idx = np.arange(L // 2 + 1)
    return [b for b in np.array_split(idx, n) if len(b)]


def q1_block_amp_phase(c: np.ndarray, n: int, L: int) -> np.ndarray:
    """每块：加权平均幅值 + 圆均值相位，块内所有 bin 都用这一对。"""
    w = bin_w(L)
    ch = np.zeros_like(c)
    for b in blocks(L, n):
        wb = w[b]
        amp = float((wb * np.abs(c[b])).sum() / max(wb.sum(), 1e-30))
        ph = float(np.angle((wb * np.exp(1j * np.angle(c[b]))).sum()))
        ch[b] = amp * np.exp(1j * ph)
    ch[0] = ch[0].real
    ch[-1] = ch[-1].real
    return rebuild_from_spec(ch, L)


def q2_block_complex_mean(c: np.ndarray, n: int, L: int) -> Tuple[np.ndarray, float]:
    """每块：加权复均值（块常数模型的最优解）。返回 (重建, 闭式最优误差²)。"""
    w = bin_w(L)
    ch = np.zeros_like(c)
    err2 = 0.0
    for b in blocks(L, n):
        wb = w[b]
        cb = (wb * c[b]).sum() / max(wb.sum(), 1e-30)
        ch[b] = cb
        err2 += float((wb * np.abs(c[b] - cb) ** 2).sum())
    ch[0] = ch[0].real
    ch[-1] = ch[-1].real
    return rebuild_from_spec(ch, L), err2


def q3a_block_peak(c: np.ndarray, n: int, L: int) -> np.ndarray:
    """每块只保留块内最大 bin（位置由模板给出 ⇒ 只剩 n 个复数 = 2n 个数）。"""
    w = bin_w(L)
    ch = np.zeros_like(c)
    for b in blocks(L, n):
        p = b[np.argmax(w[b] * np.abs(c[b]) ** 2)]
        ch[p] = c[p]
    return rebuild_from_spec(ch, L)


def q3b_block_energy(c: np.ndarray, n: int, L: int) -> np.ndarray:
    """每块只传「总能量」（实数），放到块内最大 bin，相位钉 0（端点 π 由符号给出）。"""
    w = bin_w(L)
    ch = np.zeros_like(c)
    for b in blocks(L, n):
        p = b[np.argmax(w[b] * np.abs(c[b]) ** 2)]
        e = float((w[b] * np.abs(c[b]) ** 2).sum())        # 块内加权总能量
        ch[p] = np.sqrt(max(e, 0.0)) * (1.0 if (c[p].real >= 0) else -1.0)
    return rebuild_from_spec(ch, L)


def run_group(X: np.ndarray, n: int) -> Dict[str, float]:
    L = X.shape[1]
    d_total = 2 * n - 2
    d_a = d_phi = max(0, d_total // 2)
    if d_a + d_phi != d_total:
        d_phi += 1
    out = {k: [] for k in ("A1_topn", "A2_skip_ep", "P1_poly", "Q1_blk_amp",
                           "Q2_blk_cmean", "Q2_bound", "Q3a_blk_peak", "Q3b_blk_energy")}
    for v in X:
        c = spec(v)
        out["A1_topn"].append(rel_rms(v, rebuild_bins(c, support_energy(c, n), L)))
        out["A2_skip_ep"].append(rel_rms(v, rebuild_bins(c, support_energy(c, n, True), L)))
        out["P1_poly"].append(rel_rms(v, rebuild_poly(
            c, support_energy(c, n, True), d_a, d_phi, "global",
            w_amp=np.abs(c) / max(np.abs(c).max(), 1e-30),
            w_phi=np.abs(c) / max(np.abs(c).max(), 1e-30))[0]))
        out["Q1_blk_amp"].append(rel_rms(v, q1_block_amp_phase(c, n, L)))
        v2, e2 = q2_block_complex_mean(c, n, L)
        out["Q2_blk_cmean"].append(rel_rms(v, v2))
        # 闭式下界：Σ_b Σ_{i∈b} w|c−c̄_b|² / Σ w|c|²（酉 Parseval 下 = ‖·‖²/‖v‖²）
        den = float((bin_w(L) * np.abs(c) ** 2).sum())
        out["Q2_bound"].append(float(np.sqrt(max(e2, 0.0) / max(den, 1e-30))))
        out["Q3a_blk_peak"].append(rel_rms(v, q3a_block_peak(c, n, L)))
        out["Q3b_blk_energy"].append(rel_rms(v, q3b_block_energy(c, n, L)))
    res = {k: float(np.mean(v)) for k, v in out.items()}
    res["d_a"], res["d_phi"] = d_a, d_phi
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="块模型（块平均 / 块尖峰）vs 零填充 vs 多项式")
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
    out = Path(args.out) if args.out else HERE / "runs" / "block-models"
    out.mkdir(parents=True, exist_ok=True)

    plan = [(16, 2), (16, 4), (32, 2), (32, 4), (64, 4), (64, 8), (128, 8)]
    rows: List[dict] = []
    print("== 块模型 vs 零填充 vs 多项式（同一 2n 预算；rel_rms %，越低越好）==")
    print(f"{'族':8s} {'N':>4s} {'n':>2s} {'块宽':>4s} | {'A1':>7s} {'A2':>7s} {'P1多项式':>8s} | "
          f"{'Q1块幅相':>8s} {'Q2块复均':>8s} {'Q2闭式下界':>9s} {'Q3a块峰':>8s} {'Q3b块能量':>9s}")
    for fam in fams:
        for (N, n) in plan:
            if N < 2 * n:
                continue
            rng = np.random.default_rng(seed + 11 + N * 7 + n)
            X = np.vstack(make_seqs(tpl, fam, args.J, 8, N, rng))
            r = run_group(X, n)
            r.update({"family": fam, "N": N, "n": n,
                      "block_width": float((N // 2 + 1) / n)})
            rows.append(r)
            print(f"{fam[:6]:8s} {N:4d} {n:2d} {r['block_width']:4.1f} | "
                  f"{r['A1_topn'] * 100:7.2f} {r['A2_skip_ep'] * 100:7.2f} {r['P1_poly'] * 100:8.2f} | "
                  f"{r['Q1_blk_amp'] * 100:8.2f} {r['Q2_blk_cmean'] * 100:8.2f} "
                  f"{r['Q2_bound'] * 100:9.2f} {r['Q3a_blk_peak'] * 100:8.2f} {r['Q3b_blk_energy'] * 100:9.2f}")

    print("\n-- 探测族（谱平滑 exp(−6ω)，看这些模型的上界）--")
    for (N, n) in plan:
        if N < 2 * n:
            continue
        X = smooth_probe(N, args.J, np.random.default_rng(seed + 31 + N))
        r = run_group(X, n)
        r.update({"family": "探测_谱平滑", "N": N, "n": n, "block_width": float((N // 2 + 1) / n)})
        rows.append(r)
        print(f"{'探测谱平滑':8s} {N:4d} {n:2d} {r['block_width']:4.1f} | "
              f"{r['A1_topn'] * 100:7.2f} {r['A2_skip_ep'] * 100:7.2f} {r['P1_poly'] * 100:8.2f} | "
              f"{r['Q1_blk_amp'] * 100:8.2f} {r['Q2_blk_cmean'] * 100:8.2f} "
              f"{r['Q2_bound'] * 100:9.2f} {r['Q3a_blk_peak'] * 100:8.2f} {r['Q3b_blk_energy'] * 100:9.2f}")

    (out / "report.json").write_text(
        json.dumps({"block_models": {
            "rows": rows,
            "note": "Q2_bound 是块常数模型的闭式最优误差（块内加权方差），"
                    "Q2 实测若≈bound 说明实现正确；Q3a 是 A1 的受限版（每块只留一个）；"
                    "Q3b 只传块总能量、相位钉 0/π"}},
            ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {out/'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
