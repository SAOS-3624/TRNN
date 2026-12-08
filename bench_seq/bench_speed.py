#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bench_speed.py —— **推理速度 / 开销实测**。只看 forward（no_grad），不含训练。

分三层报，因为这三层经常被混着说：

1. **理论每步乘加**：TRNN 每步 1 次 `K×K`；vanilla RNN 同量级；LSTM 是 4 组门。
2. **PyTorch 实测延迟**：`nn.LSTM/GRU` 走 cuDNN 的 fused kernel（整个序列一把算完），
   而 TRNN 是 Python `for t in range(T)` —— **每步一次 kernel launch**。所以实测慢≠算法慢。
3. **numpy 单步**（`cell.py` 原实现，CPU）：部署到手机/进程内时真正相关的那个数。

    python bench_speed.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from models import build                                     # noqa: E402

D_IN, H, C = 12, 64, 1
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def timeit(fn, warm=5, rep=20):
    for _ in range(warm):
        fn()
    if DEV == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(rep):
        fn()
    if DEV == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / rep * 1000.0        # ms


def torch_bench():
    print(f"=== PyTorch 推理延迟（{DEV}）· 只看 forward ===")
    rows = []
    for T in (32, 240):
        for B in (1, 64):
            print(f"\n-- 序列 {T} 步 · batch {B} --")
            print(f"{'模型':<11s}{'参数':>8s}{'整段 ms':>10s}{'每步 µs':>10s}{'帧/秒':>10s}")
            for kind in ["rnn", "gru", "lstm", "trnn", "trnn_gain"]:
                m = build(kind, D_IN, H, C, seed=0).to(DEV).eval()
                x = torch.randn(B, T, D_IN, device=DEV)
                with torch.no_grad():
                    ms = timeit(lambda: m(x))
                rows.append({"dev": DEV, "model": kind, "T": T, "B": B,
                             "params": m.n_params(), "ms": round(ms, 3),
                             "us_per_step": round(ms / T * 1000, 2),
                             "fps": round(B * T / (ms / 1000), 0)})
                print(f"{kind:<11s}{m.n_params():>8,}{ms:>10.2f}{ms / T * 1000:>10.1f}"
                      f"{B * T / (ms / 1000):>10,.0f}")
    return rows


def numpy_bench():
    """`cell.py` 原实现（numpy，CPU）单步：部署时最相关的数。"""
    sys.path.insert(0, str(ROOT))
    from cell import TRNNCell
    from constraints import cayley_A, random_skew

    cell = TRNNCell(16, 64, 4, 28, A=cayley_A(random_skew(64, seed=0, scale=0.5)),
                    pack="re_im")
    m = cell.initial_state()
    x = np.random.randn(16)
    for _ in range(200):
        m = cell.step(x, m)
    t = time.perf_counter()
    for _ in range(2000):
        m = cell.step(x, m)
    us = (time.perf_counter() - t) / 2000 * 1e6
    print(f"\n=== numpy 单步（cell.py 原实现，CPU，K=64 / N=16）===")
    print(f"  step()  {us:.1f} µs  ⇒  {1e6 / us:,.0f} 步/秒  （= 帧/秒，因为一帧一步）")
    # 回溯一步
    t = time.perf_counter()
    for _ in range(500):
        cell.traceback(m, 1)
    us2 = (time.perf_counter() - t) / 500 * 1e6
    print(f"  traceback(1 层)  {us2:.1f} µs")
    return {"numpy_step_us": round(us, 2), "numpy_traceback1_us": round(us2, 2)}


def ops_per_step():
    """每步乘加（理论）：TRNN vs vanilla RNN vs LSTM。"""
    K, d = H, D_IN
    n2 = 8
    print("\n=== 每步乘加（理论，单个样本）===")
    print(f"  TRNN       2n·d + K·K            = {n2 * d + K * K:,}")
    print(f"  vanilla RNN K·d + K·K            = {K * d + K * K:,}")
    print(f"  GRU        3·K·(K+d)             = {3 * K * (K + d):,}")
    print(f"  LSTM       4·K·(K+d)             = {4 * K * (K + d):,}")
    print("  ⇒ 理论上 TRNN ≈ vanilla RNN，比 LSTM 省 3.5 倍（没有门）")


def main():
    out = {"torch": torch_bench()}
    out["numpy"] = numpy_bench()
    ops_per_step()
    import json
    p = HERE / "runs" / "speed.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {p}")


if __name__ == "__main__":
    main()
