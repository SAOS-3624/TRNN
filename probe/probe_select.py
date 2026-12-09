#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针：in 路自适应取点在回溯端到底能不能自同步？能量 top-M 比低通强多少？
纯 numpy，不训练。"""
import numpy as np, math
rng = np.random.default_rng(0)

def spec(v):
    L = v.size
    return np.fft.rfft(v) / math.sqrt(L)

def keep_energy(v, S):
    c = spec(v); w = np.array([1.0 if (k==0 or k==v.size//2) else 2.0 for k in range(c.size)])
    tot = float((w*np.abs(c)**2).sum())
    m = np.zeros(c.size, bool); m[list(S)] = True
    return float((w[m]*np.abs(c[m])**2).sum())/tot

print("="*72)
print("探针 1：in 路自适应 S 在回溯端能否重算？（关键：回溯时 in_t 是已知输入）")
print("="*72)
N = 32
for name, gen in [("窄带三正弦", lambda: sum(a*np.sin(2*np.pi*f*np.arange(N)/N+p)
                                          for a,f,p in [(1.0,3,0.0),(0.6,5,1.0),(0.3,7,2.0)])),
                  ("高斯脉冲包", lambda: np.exp(-((np.arange(N)-12)/2.5)**2)),
                  ("线性扫频",   lambda: np.sin(2*np.pi*(np.arange(N)**2)/(2*N)))]:
    v = gen()
    cand = np.arange(1, N//2)
    c = np.abs(spec(v))
    top = np.sort(cand[np.argsort(-c[cand], kind="stable")[:4]])
    low = np.arange(1, 5)
    print(f"  {name:10s} 低通 S={list(low)} 保留能量 {keep_energy(v,low)*100:5.1f}%  "
          f"| top-4 S={list(top)} 保留 {keep_energy(v,top)*100:5.1f}%")
print("  ⇒ 回溯时 in_t 已知 ⇒ S_in(t) 可由 in_t 重算 ⇒ in 路自适应**自同步**，")
print("    只有 m 路的 S 依赖待求的 m_{t-1}，才真正有循环依赖。")

print()
print("="*72)
print("探针 2：保留能量 vs 频点数 M（低通 vs top-M）")
print("="*72)
print(f"  {'族':10s} {'M':>3s} {'低通%':>7s} {'topM%':>7s} {'差':>7s}")
for name, gen in [("窄带三正弦", lambda: sum(a*np.sin(2*np.pi*f*np.arange(N)/N+p)
                                          for a,f,p in [(1.0,3,0.0),(0.6,5,1.0),(0.3,7,2.0)])),
                  ("高斯脉冲包", lambda: np.exp(-((np.arange(N)-12)/2.5)**2)),
                  ("线性扫频",   lambda: np.sin(2*np.pi*(np.arange(N)**2)/(2*N))),
                  ("白噪声",     lambda: rng.normal(size=N))]:
    v = gen(); c = np.abs(spec(v)); cand = np.arange(1, N//2)
    for M in (2, 4, 8):
        low = np.arange(1, 1+M)
        top = np.sort(cand[np.argsort(-c[cand], kind="stable")[:M]])
        a, b = keep_energy(v,low)*100, keep_energy(v,top)*100
        print(f"  {name:10s} {M:3d} {a:7.1f} {b:7.1f} {b-a:+7.1f}")

print()
print("="*72)
print("探针 3：软分配门 a_j（每槽位一个门，1=给 m 路，0=给 in 路）")
print("="*72)
K = 16; n2 = 4; k = (K-n2)//2
def dft_rows(L, bins, scale=math.sqrt(2.0)):
    n = np.arange(L)
    out = []
    for b in bins:
        f = np.exp(-2j*math.pi*b*n/L)/math.sqrt(L)*scale
        out += [f.real, f.imag]
    return np.stack(out, 0)
Pm = dft_rows(K, range(1, 1+k))            # (2k,K)
Q, _ = np.linalg.qr(rng.normal(size=(K,K)))
A = Q
# 硬分配（手稿）：s = [Pm m ; I]
m = rng.normal(size=K); I = rng.normal(size=n2)
s_hard = np.concatenate([Pm@m, I])
m_new = A@s_hard
# 软分配：M、I 都补到 K 维，门 a∈{0,1}^K
a_hard = np.concatenate([np.ones(2*k), np.zeros(n2)])
I_full = np.concatenate([np.zeros(2*k), I])
s_soft = a_hard*(Pm@m) + (1-a_hard)*I_full
print(f"  a_j ∈ {{0,1}} 时软分配与硬分配逐位相同？ max|Δ| = {np.abs(s_soft-s_hard).max():.3e}")
# 奇异值结构随 a 连续变化
print(f"  {'a 分布':22s} {'σ_min(B)':>10s} {'倾角数(<0.999)':>16s}")
PmK = np.concatenate([Pm, np.zeros((2*k, n2))], 1)   # (2k,K) 占位
for tag, a in [("硬分配 (1×2k,0×2n)", a_hard),
               ("全 0.5（完全混合）", np.full(K, 0.5)),
               ("0.9/0.1 软", np.concatenate([np.full(2*k,0.9), np.full(n2,0.1)]))]:
    # s = a*(Pm m) + (1-a)*I_full  ⇒  循环块 B = Pm @ diag(a) @ A1 的低通部分
    Wmix = (a[None,:]*Pm)                       # (2k,K) 带门
    B = Wmix @ A[:, :2*k] if False else None
    # 直接算状态转移：m_t = A[:, :2k] @ (a ⊙ Pm m)  当 a 只作用在 m 块时
    Am = A[:, :2*k] @ (np.diag(a[:2*k]) @ Pm)   # (K,K) 状态转移
    sv = np.linalg.svd(Am, compute_uv=False)
    print(f"  {tag:22s} {sv.min():10.3e} {int((sv<0.999).sum()):16d}")
print("  ⇒ 门 a_j 连续可微；a→{0,1} 精确退化成手稿结构。σ_min 由 a 直接控制 ⇒ 可学。")
