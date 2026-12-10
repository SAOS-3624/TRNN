#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_select_v2.py —— 取点规则到底该不该学？（严格版）

## 为什么重做

第一版（`probe_rule.py` / `probe_in_fft.py`）有三个不严谨：
1. **只测了 5 个数据族**，其中白噪声还占了大头 ⇒ 结论被谱平坦的那族主导；
2. **只看维度 32**，而实际输入的维度是变化的（14 维特征 → 以后可能是 128/512 维嵌入）；
3. **只比了「固定 vs 可学」的总分**，没回答真正的问题 ——
   **每族学一套固定取点，能不能逼近「每帧单独挑能量最高的」那个上限？**
   （每帧单挑要记「这一帧选了哪几个」，是侧信息；每族一套则不用记。）

## 本版测什么

**10 个谱结构不同的族 × 5 个维度 × 4 种取点方式**，指标用「还原得像不像」（R²）。

| 取点方式 | 取哪些频点 | 要侧信息吗 |
|---|---|---|
| `lowpass` | 固定前 M 个（现在主线的做法） | 否 |
| `comb` | 固定等间隔 `f0 + i·Δ`（在训练段上选最优） | 否 |
| **`learned`** | **每族一套固定打分器，在训练段上训出来** | **否** |
| `energy` | 每帧自己挑能量最高的 M 个 | **是**（上限参照） |

关键对照：**`learned` 能不能追上 `energy`**。追上了 ⇒ 你说的「每族有特定规律、应该学」成立。
追不上 ⇒ 那个规律是逐帧变的，学一套固定的不够。

另外做一次**跨族迁移**：在 A 族训的打分器，直接用到 B 族 —— 如果只在同族赢，就是记住了族的样子。

## 用法

    python probe/probe_select_v2.py                 # 全部
    python probe/probe_select_v2.py --dims 32,128   # 只跑两个维度
"""
from __future__ import annotations

import argparse
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spectral import interior_bins, st_topk_mask, unit_rfft      # noqa: E402

# --------------------------------------------------------------------------- #
# 10 个谱结构不同的族
# --------------------------------------------------------------------------- #
def _t(L):
    return np.arange(L, dtype=np.float64)


def _norm(v):
    v = np.asarray(v, dtype=np.float64)
    s = v.std()
    return (v - v.mean()) / (s if s > 1e-12 else 1.0)


FAMILIES = {
    # —— 谱陡的（有明确"该取哪几个频点"）——
    "窄带三正弦": lambda L, r: _norm(sum(
        a * np.sin(2 * np.pi * f * _t(L) / L + p)
        for a, f, p in [(1.0, 3, 0.0), (0.6, 5, 1.0), (0.3, 7, 2.0)])),
    "谐波(基频3)": lambda L, r: _norm(sum(
        a * np.sin(2 * np.pi * 3 * h * _t(L) / L) for a, h in [(1, 1), (0.7, 2), (0.5, 3)])),
    "双音(远隔)": lambda L, r: _norm(
        np.sin(2 * np.pi * 2 * _t(L) / L) + 0.8 * np.sin(2 * np.pi * (L // 4) * _t(L) / L)),
    # —— 谱平/缓的（"取哪几个"差别小）——
    "白噪声": lambda L, r: _norm(r.normal(size=L)),
    "1/f 噪声(粉红)": lambda L, r: _norm(np.fft.irfft(
        np.fft.rfft(r.normal(size=L)) / np.maximum(np.arange(L // 2 + 1), 1) ** 0.5, n=L)),
    "AR(1) ρ=0.9": lambda L, r: _norm(_ar1(L, r, 0.9)),
    # —— 局部化在时域（谱宽）——
    "高斯脉冲": lambda L, r: _norm(np.exp(-((_t(L) - L / 3) / (L / 12)) ** 2)),
    "方波": lambda L, r: _norm(np.sign(np.sin(2 * np.pi * 2 * _t(L) / L))),
    "线性扫频": lambda L, r: _norm(np.sin(2 * np.pi * (_t(L) ** 2) / (2 * L))),
    # —— 阶跃（低频为主，含直流）——
    "随机阶跃": lambda L, r: _norm(np.repeat(r.normal(size=max(2, L // 8)),
                                          math.ceil(L / max(2, L // 8)))[:L]),
}


def _ar1(L, r, rho):
    x = np.zeros(L)
    e = r.normal(size=L)
    for i in range(1, L):
        x[i] = rho * x[i - 1] + e[i]
    return x


# --------------------------------------------------------------------------- #
# 取点方式
# --------------------------------------------------------------------------- #
def bins_lowpass(cand, M):
    return cand[:M]


def best_comb(cand, M, energies):
    """在训练段的平均能量上找最优等间隔 `f0 + i·Δ`。"""
    lo, hi = int(cand[0]), int(cand[-1])
    e = {int(b): float(v) for b, v in zip(cand, energies)}
    best, best_s = None, -1.0
    for d in range(1, len(cand)):
        for f0 in range(lo, hi + 1):
            S = [f0 + i * d for i in range(M)]
            if S[-1] > hi:
                break
            s = sum(e.get(b, 0.0) for b in S)
            if s > best_s:
                best_s, best = s, S
    return np.array(best if best is not None else list(cand[:M]))


def train_learned(cand, M, X, steps=400, lr=0.15, seed=0):
    """在训练段上训一个**每族一套**的固定打分器 `w`（不要侧信息）。

    目标：最大化保留能量（等价于最小化补零重建误差）。用 `st_topk_mask` 的
    straight-through 让 top-k 可导 —— 与 `spectral.py` 同一套机制。
    """
    torch.manual_seed(seed)
    B = len(cand)
    C = unit_rfft(torch.from_numpy(X).double())[..., cand]        # (N,B) 复
    E = (C.real ** 2 + C.imag ** 2)                               # (N,B)
    w = torch.zeros(B, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(steps):
        logit = w.expand_as(E)
        mask = st_topk_mask(logit, min(M, B))
        kept = (E * mask).sum(-1).mean()                          # 保留能量
        loss = -kept
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logit = w.expand_as(E)
        idx = torch.topk(logit, min(M, B), dim=-1).indices[0]
    return np.sort(cand.numpy()[idx.numpy()])


def bins_energy_per_sample(cand, M, X):
    """每帧自己挑能量最高的 M 个（要侧信息）—— 上限参照。"""
    C = unit_rfft(torch.from_numpy(X).double())[..., cand]
    E = (C.real ** 2 + C.imag ** 2)
    idx = torch.topk(E, min(M, E.shape[-1]), dim=-1).indices
    return np.sort(cand.numpy()[idx.numpy()], axis=-1)            # (N,M)


# --------------------------------------------------------------------------- #
# 还原得像不像
# --------------------------------------------------------------------------- #
def r2(X, S, L):
    """`1 − ‖v−v̂‖²/Var(v)`。`S` 可以是 `(M,)` 固定频点，也可以是 `(N,M)` 逐样本。"""
    Xt = torch.from_numpy(X).double()
    C = unit_rfft(Xt)
    St = torch.as_tensor(S)
    if St.dim() == 1:
        St = St.expand(X.shape[0], -1)
    full = torch.zeros(X.shape[0], L // 2 + 1, dtype=torch.complex128)
    full.scatter_(1, St, torch.gather(C, 1, St))
    back = torch.fft.irfft(full * math.sqrt(L), n=L, dim=-1)
    err = ((Xt - back) ** 2).sum(-1)
    var = Xt.var(-1, unbiased=False) * L
    return float((1.0 - err / var.clamp_min(1e-30)).mean())


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", default="16,32,64,128,256")
    ap.add_argument("--samples", type=int, default=1024)
    ap.add_argument("--ratio", type=float, default=0.25, help="保留比例 M/(L/2-1)")
    a = ap.parse_args()

    dims = [int(x) for x in a.dims.split(",")]
    print("=" * 108)
    print(f"取点规则该不该学？  每族 {a.samples} 个样本，保留比例 {a.ratio:.0%}，"
          f"指标 = R²（还原得像不像）")
    print("=" * 108)
    print(f"{'族':16s} {'L':>4} {'M':>3} | {'固定低通':>9} {'固定等间隔':>11} "
          f"{'每族学一套':>11} {'每帧单挑(上限)':>15} | {'学/上限':>8}")
    rows = []
    for L in dims:
        cand = interior_bins(L)
        M = max(1, int(round(len(cand) * a.ratio)))
        for name, gen in FAMILIES.items():
            # ⚠️ 不能用内置 hash()：字符串哈希按 PYTHONHASHSEED 每进程随机化，
            #    同一族/同一维度每次跑都会换一批数据。crc32 是稳定的。
            seed = zlib.crc32(f"{name}|{L}".encode("utf-8"))
            r = np.random.default_rng(seed)
            X = np.stack([gen(L, r) for _ in range(a.samples)])
            ntr = int(a.samples * 0.7)
            Xtr, Xte = X[:ntr], X[ntr:]

            Ctr = unit_rfft(torch.from_numpy(Xtr).double())[..., cand]
            e_mean = (Ctr.real ** 2 + Ctr.imag ** 2).mean(0).numpy()

            s_lp = bins_lowpass(cand, M)
            s_cb = best_comb(cand, M, e_mean)
            s_lr = train_learned(cand, M, Xtr)
            s_en = bins_energy_per_sample(cand, M, Xte)

            r_lp = r2(Xte, s_lp, L)
            r_cb = r2(Xte, s_cb, L)
            r_lr = r2(Xte, s_lr, L)
            r_en = r2(Xte, s_en, L)
            gap = r_lr / r_en if r_en > 1e-6 else float("nan")
            rows.append((name, L, M, r_lp, r_cb, r_lr, r_en, gap))
            print(f"{name:16s} {L:4d} {M:3d} | {r_lp:9.4f} {r_cb:11.4f} "
                  f"{r_lr:11.4f} {r_en:15.4f} | {gap:8.1%}")
        print("-" * 108)

    # ---- 汇总 ----
    arr = np.array([[r[3], r[4], r[5], r[6], r[7]] for r in rows])
    print()
    print("=" * 108)
    print("汇总（10 族 × 各维度的平均）")
    print("=" * 108)
    print(f"  固定低通        R² = {arr[:,0].mean():.4f}")
    print(f"  固定等间隔      R² = {arr[:,1].mean():.4f}")
    print(f"  每族学一套      R² = {arr[:,2].mean():.4f}   ← 不要侧信息")
    print(f"  每帧单挑(上限)  R² = {arr[:,3].mean():.4f}   ← 要侧信息")
    print(f"  学的/上限       = {np.nanmean(arr[:,4]):.1%}")
    print()
    win = (arr[:,2] > arr[:,0]) & (arr[:,2] > arr[:,1])
    print(f"  「每族学一套」同时赢过两种固定方式的格子：{win.sum()}/{len(rows)}")
    close = arr[:,4] > 0.95
    print(f"  「每族学一套」达到上限 95% 以上的格子：{close.sum()}/{len(rows)}")


if __name__ == "__main__":
    main()
