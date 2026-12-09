#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bench_speed_calc.py —— 分家之后各档的**推理开销实测**（只看 forward，不含训练）。

报四样，因为它们经常被混着说：
  1. 参数：模型里要学的数字个数
  2. 每步乘加（理论，单样本）
  3. PyTorch 实测延迟（GPU / CPU），两种部署形态：逐帧在线（B=1）与整段批处理（B=16）
  4. 帧/秒 —— 对 25fps 视频的余量

    python bench_speed_calc.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from models import build                                     # noqa: E402

D_IN, H, C, T = 12, 64, 1, 240
KINDS = ["trnn", "trnn_iso", "trnn_calc32", "trnn_calc32_bi",
         "gru", "bi_gru", "lstm", "bi_lstm", "cfc"]


def timeit(fn, warm=3, rep=10, dev="cuda"):
    for _ in range(warm):
        fn()
    if dev == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(rep):
        fn()
    if dev == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / rep * 1000.0


def macs(kind: str, p: int, out_hidden: int = 0) -> int:
    """每步乘加（单样本，理论）。分家后：记忆环 K×K + Z 的 q×K + q×q。"""
    K, d, q = H, D_IN, 32
    ring = K * K + d * 8                              # A 环（含输入块 2n=8）
    z = q * q + q * K
    f = 1
    if "bi" in kind:
        f = 2                                        # 双向 = 同一套权重正反各跑一遍
    if kind.startswith("trnn_calc"):
        return f * (ring + z)
    if kind in ("trnn", "trnn_iso"):
        return ring
    if kind == "gru":
        return 3 * K * (K + d)
    if kind == "lstm":
        return 4 * K * (K + d)
    if kind == "bi_gru":
        return 2 * 3 * K * (K + d)
    if kind == "bi_lstm":
        return 2 * 4 * K * (K + d)
    return 0                                          # CfC 不手算


def main():
    print(f"{'模型':<17s}{'参数':>7s}{'每步乘加':>10s}"
          f"{'GPU B=1':>10s}{'GPU B=16':>10s}{'CPU B=1':>10s}{'帧/秒(GPU,B=1)':>16s}")
    rows = []
    for kind in KINDS:
        try:
            m = build(kind, D_IN, H, C, seed=0)
        except Exception as e:                                   # noqa: BLE001
            print(f"{kind:<17s} 跳过：{e}")
            continue
        p = m.n_params()
        row = {"kind": kind, "params": p, "macs": macs(kind, p)}
        for dev, B in (("cuda", 1), ("cuda", 16), ("cpu", 1)):
            mm = m.to(dev).eval()
            x = torch.randn(B, T, D_IN, device=dev)
            with torch.no_grad():
                ms = timeit(lambda: mm(x), dev=dev)
            key = f"{dev}_B{B}"
            row[key] = round(ms, 3)
            if dev == "cuda" and B == 1:
                row["fps_gpu_b1"] = round(T / (ms / 1000), 0)
        rows.append(row)
        print(f"{kind:<17s}{p:>7,}{row['macs']:>10,}"
              f"{row['cuda_B1']:>10.1f}{row['cuda_B16']:>10.1f}{row['cpu_B1']:>10.1f}"
              f"{row.get('fps_gpu_b1', 0):>16,.0f}")
    import json
    out = HERE / "runs" / "speed_calc.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n（单位：ms / 整段 {T} 步；帧/秒按 1 帧 1 步算）\n→ {out}")


if __name__ == "__main__":
    main()
