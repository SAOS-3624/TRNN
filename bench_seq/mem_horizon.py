#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mem_horizon.py —— 不算训练，纯线性代数：**这个循环矩阵能记住几步。**

`h_t = W h_{t-1}` 的"记忆"就是 `W^n` 什么时候把 ‖·‖ 压到一半。所以
**记忆半衰步数 = min{ n : ‖W^n‖₂ < 0.5 }** —— 与任务、数据、训练全都无关，
是结构本身的常数。

跑法：
    python mem_horizon.py            # 默认扫 K × 2n，两种 P_m 归一化
    python mem_horizon.py --plot     # 顺手出一张图
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from models import dft_lowpass, random_skew, skew_to_A


def horizon(Wh: torch.Tensor, thr: float = 0.5, nmax: int = 400) -> int:
    v = torch.eye(Wh.shape[0], dtype=Wh.dtype)
    s = 1.0
    for n in range(1, nmax + 1):
        v = v @ Wh.T
        s = float(torch.linalg.matrix_norm(v, 2))
        if s < thr:
            return n
    return nmax + 1


def sweep(K: int, n2: int, scale: float, seed: int = 0) -> dict:
    k = (K - n2) // 2
    Pm = dft_lowpass(K, k, scale=scale)
    A = skew_to_A(random_skew(K, 0.6, seed))
    Wh = A[:, : 2 * k] @ Pm
    return {"K": K, "n2": n2, "k": k, "scale": round(scale, 4),
            "A_orth_err": float((A @ A.T - torch.eye(K)).abs().max()),
            "norm_Wh": round(float(torch.linalg.matrix_norm(Wh, 2)), 4),
            "norm_Pm": round(float(torch.linalg.matrix_norm(Pm, 2)), 4),
            "horizon": horizon(Wh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    rows = []
    for K, n2 in [(32, 4), (32, 8), (64, 4), (64, 8), (64, 16), (128, 8), (128, 16), (256, 8)]:
        for scale, name in [(1.0, "cell(1/√2)"), (math.sqrt(2), "√2")]:
            r = sweep(K, n2, scale)
            r["name"] = name
            rows.append(r)

    print(f"{'name':12s} {'K':>4s} {'2n':>3s} {'k':>4s} {'‖Pm‖':>6s} {'‖Wh‖':>6s} {'半衰步数':>8s}")
    for r in rows:
        print(f"{r['name']:12s} {r['K']:4d} {r['n2']:3d} {r['k']:4d} "
              f"{r['norm_Pm']:6.3f} {r['norm_Wh']:6.3f} {r['horizon']:8d}")

    if a.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
            fig, ax = plt.subplots(figsize=(7, 4))
            for name, c in [("cell(1/√2)", "#90a4ae"), ("√2", "#c2185b")]:
                sub = [r for r in rows if r["name"] == name]
                ax.plot([f"{r['K']}/{r['n2']}" for r in sub],
                        [r["horizon"] for r in sub], "o-", label=name, color=c)
            ax.set_yscale("log")
            ax.set_ylabel("记忆半衰步数（log）")
            ax.set_xlabel("K / 2n")
            ax.set_title("P_m 归一化决定记忆跨度：不补 √2 时恒为 3 步")
            ax.grid(alpha=.3, which="both")
            ax.legend(frameon=False)
            out = Path(__file__).parent / "runs" / "mem-horizon.png"
            out.parent.mkdir(exist_ok=True)
            fig.tight_layout()
            fig.savefig(out, dpi=140)
            print(f"\n→ {out}")
        except Exception as e:
            print("画图跳过：", e)
    return rows


if __name__ == "__main__":
    main()
