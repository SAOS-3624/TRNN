#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针：有规律的取点（规则可写进 I 路槽位）vs 自由 top-M，能留住多少能量？

用户 2026-12-09 的方案：不要随机取点（解码端不知道取了哪些频点，无法重建），
改成**有规律的取点**，规则本身（起始频率 f0、采样间隔 Δ）写进 I 路的几个槽里，
解码端读规则 → 还原 S → 补零逆 FFT。保证**有损可重建**。

本探针量三档规则的保留能量，决定规则需要几个参数：
    band  S = {f0, f0+1, ..., f0+M-1}          ← 1 个参数（f0）。「区域」的直译
    comb  S = {f0 + k·Δ}                        ← 2 个参数（f0, Δ）。谐波信号
    free  top-M（任意 M 个）                    ← 需要 log2 C(|cand|,M) bit 侧信息
"""
import math, sys, os
import numpy as np

rng = np.random.default_rng(0)


def spec(v):
    L = v.size
    return np.fft.rfft(v) / math.sqrt(L)


def energy(c, L):
    w = np.array([1.0 if (k == 0 or k == L // 2) else 2.0 for k in range(c.size)])
    return w * np.abs(c) ** 2


def keep_of(e, S, L):
    tot = e.sum()
    if tot <= 0:
        return 0.0
    return float(e[list(S)].sum() / tot)


def best_rule(e, L, M, kind):
    cand = np.arange(1, L // 2)
    best, arg = -1.0, None
    if kind == "band":
        for f0 in cand:
            if f0 + M - 1 > L // 2 - 1:
                break
            S = range(f0, f0 + M)
            k = keep_of(e, S, L)
            if k > best:
                best, arg = k, ("band", f0)
    elif kind == "comb":
        for d in range(1, L // 2):
            for f0 in cand:
                S = [f0 + i * d for i in range(M)]
                if S[-1] > L // 2 - 1:
                    break
                k = keep_of(e, S, L)
                if k > best:
                    best, arg = k, ("comb", f0, d)
    return best, arg


def best_free(e, L, M):
    cand = np.arange(1, L // 2)
    ec = e[cand]
    return float(np.sort(ec)[::-1][:M].sum() / e.sum())


FAM = {
    "窄带三正弦": lambda L: sum(a * np.sin(2 * np.pi * f * np.arange(L) / L + p)
                            for a, f, p in [(1.0, 3, 0.0), (0.6, 5, 1.0), (0.3, 7, 2.0)]),
    "谐波（基频2）": lambda L: sum(a * np.sin(2 * np.pi * 2 * h * np.arange(L) / L)
                             for a, h in [(1.0, 1), (0.7, 2), (0.5, 3), (0.4, 4)]),
    "高斯脉冲包": lambda L: np.exp(-((np.arange(L) - L // 3) / (L / 12)) ** 2),
    "线性扫频":   lambda L: np.sin(2 * np.pi * (np.arange(L) ** 2) / (2 * L)),
    "白噪声":     lambda L: rng.normal(size=L),
}

L = 32
print("=" * 86)
print(f"保留能量对比（L={L}，候选内部频点 1..{L//2-1}）")
print("=" * 86)
print(f"{'族':14s} {'M':>2s} | {'band(1参)':>11s} {'comb(2参)':>11s} {'free(侧信息)':>13s} | "
      f"{'band 规则':>12s} {'comb 规则':>14s}")
for name, gen in FAM.items():
    for M in (2, 4):
        ks = {"band": [], "comb": [], "free": []}
        args = {"band": [], "comb": []}
        for _ in range(16):
            v = gen(L)
            e = energy(spec(v), L)
            kb, ab = best_rule(e, L, M, "band")
            kc, ac = best_rule(e, L, M, "comb")
            ks["band"].append(kb); ks["comb"].append(kc); ks["free"].append(best_free(e, L, M))
            args["band"].append(ab); args["comb"].append(ac)
        m = {k: np.mean(v) * 100 for k, v in ks.items()}
        print(f"{name:14s} {M:2d} | {m['band']:10.1f}% {m['comb']:10.1f}% {m['free']:12.1f}% | "
              f"{str(args['band'][0]):>12s} {str(args['comb'][0]):>14s}")

print()
print("=" * 86)
print("侧信息代价（每步每支路）")
print("=" * 86)
B = L // 2 - 1
for M in (2, 4, 8):
    n_band = B - M + 1
    n_comb = sum(1 for d in range(1, B) for f0 in range(1, B)
                 if f0 + (M - 1) * d <= B)
    n_free = math.comb(B, M)
    print(f"  M={M}:  band {n_band:4d} 种 = {math.log2(n_band):5.1f} bit  |  "
          f"comb {n_comb:5d} 种 = {math.log2(n_comb):5.1f} bit  |  "
          f"free {n_free:9d} 种 = {math.log2(n_free):5.1f} bit")
print()
print("⇒ 规则的「规律性」换来的是**规则本身可以写进槽位**（band 1 个槽、comb 2 个槽），")
print("  而不是零成本 —— 但它比 free 少 log2 C(|cand|,M) − 1~2 bit，")
print("  而且**解码端能自解释**，不需要另外的侧信道。")
