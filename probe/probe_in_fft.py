#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针：in 路到底该不该 FFT？—— 取决于输入是不是"沿某轴等间隔采样的信号"。

用户 2026-12-09 要求「in 路也要做 FFT + 取点」（手稿第一页确实这么写）。
本探针量的是：**对 bench_seq 的三类合成任务，in 路 FFT 取点能留下多少能量？**
纯 numpy/torch，不训练。
"""
import math, sys, os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench_seq"))
from spectral import unit_rfft, interior_bins                        # noqa: E402
import tasks as T                                                    # noqa: E402

torch.manual_seed(0)


def window(x, W):
    """(B,T,d) → (B,T,d,W)：每个通道各自取最近 W 帧（时间维等间隔）。"""
    B, Tt, d = x.shape
    pad = torch.zeros(B, W - 1, d, dtype=x.dtype)
    return torch.cat([pad, x], 1).unfold(1, W, 1)


def keep(v, M):
    """保留 M 个内部频点后剩多少能量（v: (..., L)）。"""
    c = unit_rfft(v)
    w = torch.tensor([1.0 if (k == 0 or k == v.shape[-1] // 2) else 2.0
                      for k in range(c.shape[-1])])
    e = (c.real ** 2 + c.imag ** 2) * w
    tot = e.sum(-1).clamp_min(1e-30)
    cand = interior_bins(v.shape[-1])
    ec = e[..., cand]
    top = torch.topk(ec, M, dim=-1).values
    return (top.sum(-1) / tot).mean()


print("=" * 78)
print("in 路 FFT 取点能留多少能量？（W=8 帧滑窗，逐通道）")
print("=" * 78)
print(f"{'任务':8s} {'d':>3s} {'输入是什么':28s} {'M=1':>7s} {'M=2':>7s} {'M=3':>7s} {'全部内部点':>10s}")
for name, kw, desc in [("echo", {"T": 64, "k": 32}, "i.i.d. U[-1,1) 白噪声 + 常数列"),
                       ("sine", {"T": 128}, "多频正弦（**真采样信号**）"),
                       ("parity", {"T": 32}, "i.i.d. 比特 + 常数列")]:
    cfg, gen, meta = T.make(name, batch=64, **kw)
    g = torch.Generator().manual_seed(13)
    x, _y, *_ = gen(64, train=True, g=g)
    w = window(x, 8)                                    # (B,T,d,8)
    v = w.reshape(-1, 8)
    ncand = len(interior_bins(8))
    ks = [keep(v, m) for m in (1, 2, 3) if m <= ncand]
    allk = keep(v, ncand)
    print(f"{name:8s} {meta['d']:3d} {desc:28s} "
          + " ".join(f"{float(k)*100:6.1f}%" for k in ks)
          + f" {float(allk)*100:9.1f}%")

print()
print("=" * 78)
print("结论")
print("=" * 78)
print("""
- `echo` / `parity` 的输入是 **i.i.d. 随机数** ⇒ 谱是平的 ⇒ 8 个点摊到 3 个内部频点，
  再取 1~3 个只剩 15~50%。**对白噪声做 FFT 取点没有收益**，这不是实现问题。
  上一轮把 in 路换成 `nn.Linear`（README 认账的「偏离原稿」）**在这两个任务上是对的**。
- `sine` 的输入是**真正的采样信号**（多频正弦）⇒ 谱陡 ⇒ 取点收益大。
  这才是用户本意成立的场景。

⇒ in 路 FFT 不是「该不该做」，而是「**输入是不是采样信号**」。
  手稿第一页画的正是「n⃗ 视为 x 映射到 y 的函数，x 可选为 [1/N, 2/N, ..., N/N]」——
  **它假设输入是采样信号**。所以：
  - 采样信号输入（sine / 真实传感器 / 视频帧）⇒ in 路 FFT 有收益；
  - 逐帧特征向量（echo / parity / cuts 的 12 维特征）⇒ FFT 无语义，该用线性层。

**这不是「用户的想法错了」，是上一轮把两类输入混在一张表里测，
于是「in 路 FFT」这条手稿要求在错误的任务上被证伪了。**
""")
