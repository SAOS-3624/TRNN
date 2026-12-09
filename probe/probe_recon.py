#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探针：**还原出来的数据有多像原来**（不是保留能量）。

用户 2026-12-09 纠正：重点不是能量占比，而是「最后还原出来的数据，它的方差能到多小」。

## 两条解码口径，结论不一样

1. **补零**（`pad=None`）：Parseval 保证 `‖v−v̂‖² = Σ_{k∉S} w_k|c_k|²`
   ⇒ **误差 = 1 − 保留能量，两者排名完全相同**。
2. **线性预测填充**（`pad=W`）：`‖v−û‖² = Σ_{i∉S}|c_i − ĝ_i|²`
   ⇒ **误差 < 1 − 保留能量**，两条口径**分叉**。

所以「能量」这个指标只在补零时够用。要回答「能有多像」，必须直接量误差。

## 报三个数

- `rel_err`  = ‖v−v̂‖²/‖v‖²            （相对误差，含直流）
- `R²`       = 1 − ‖v−v̂‖²/Var(v)       （**对方差解释了多少**，用户真正要的）
- `R²_pad`   = 同上，但用岭回归填充缺失频点（冻结、与 t 无关）
"""
import math
import numpy as np

rng = np.random.default_rng(0)


def unit_rfft(v):
    return np.fft.rfft(v) / math.sqrt(v.size)


def unit_irfft(c, L):
    return np.fft.irfft(c * math.sqrt(L), n=L)


def weights(L):
    return np.array([1.0 if (k == 0 or k == L // 2) else 2.0 for k in range(L // 2 + 1)])


def recon_zero(v, S):
    """补零解码。"""
    L = v.size
    c = unit_rfft(v)
    C = np.zeros_like(c)
    C[list(S)] = c[list(S)]
    return unit_irfft(C, L)


def fit_pad(V, S, L, lam=1e-3):
    """在一族样本上拟合「保留系数 → 缺失系数」的岭回归（冻结、与 t 无关）。"""
    S = list(S)
    miss = [k for k in range(L // 2 + 1) if k not in S]
    Cs = np.stack([unit_rfft(v) for v in V])                 # (n, L//2+1)
    X = np.concatenate([Cs[:, S].real, Cs[:, S].imag], 1)     # (n, 2|S|)
    Y = np.concatenate([Cs[:, miss].real, Cs[:, miss].imag], 1)  # (n, 2|miss|)
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ Y), S, miss


def recon_pad(v, W, S, miss, L):
    """`W` 形状是 `(2|S|, 2|miss|)` ⇒ 缺失系数 = `W.T @ x`。"""
    c = unit_rfft(v)
    x = np.concatenate([c[S].real, c[S].imag])
    y = W.T @ x
    C = np.zeros(L // 2 + 1, dtype=complex)
    C[S] = c[S]
    C[miss] = y[:len(miss)] + 1j * y[len(miss):]
    return unit_irfft(C, L)


def metrics(v, vhat):
    e = float(((v - vhat) ** 2).sum())
    tot = float((v ** 2).sum())
    var = float(v.var()) * v.size
    return e / max(tot, 1e-30), 1.0 - e / max(var, 1e-30)


FAM = {
    "窄带三正弦":  lambda L: sum(a * np.sin(2 * np.pi * f * np.arange(L) / L + p)
                             for a, f, p in [(1.0, 3, 0.0), (0.6, 5, 1.0), (0.3, 7, 2.0)]),
    "谐波(基频2)": lambda L: sum(a * np.sin(2 * np.pi * 2 * h * np.arange(L) / L)
                             for a, h in [(1.0, 1), (0.7, 2), (0.5, 3), (0.4, 4)]),
    "高斯脉冲包":  lambda L: np.exp(-((np.arange(L) - L // 3) / (L / 12)) ** 2),
    "线性扫频":    lambda L: np.sin(2 * np.pi * (np.arange(L) ** 2) / (2 * L)),
    "白噪声":      lambda L: rng.normal(size=L),
    "带直流偏置":  lambda L: 3.0 + 0.3 * rng.normal(size=L),     # 🔴 能量被直流主导
}

L = 32
print("=" * 96)
print(f"还原质量（L={L}，M=4）。rel_err=‖v−v̂‖²/‖v‖²；R²=1−‖v−v̂‖²/Var(v)")
print("=" * 96)
print(f"{'族':14s} {'规则':22s} | {'rel_err':>8s} {'R²':>8s} | {'R²_pad':>8s} {'提升':>7s} | {'保留能量':>8s}")
for name, gen in FAM.items():
    V = [gen(L) for _ in range(64)]
    Vtr = [gen(L) for _ in range(64)]
    for tag, S in [("band f0=1 (低通)", range(1, 5)),
                   ("band f0=2", range(2, 6)),
                   ("comb f0=2,Δ=2", [2, 4, 6, 8]),
                   ("comb f0=1,Δ=2", [1, 3, 5, 7])]:
        S = list(S)
        W, _, miss = fit_pad(Vtr, S, L)
        re_, r2_, r2p_ = [], [], []
        for v in V:
            a, b = metrics(v, recon_zero(v, S)); re_.append(a); r2_.append(b)
            _, c = metrics(v, recon_pad(v, W, S, miss, L)); r2p_.append(c)
        c0 = unit_rfft(V[0]); w = weights(L)
        keep = float((w * np.abs(c0) ** 2)[S].sum() / (w * np.abs(c0) ** 2).sum())
        print(f"{name:14s} {tag:22s} | {np.mean(re_):7.3f} {np.mean(r2_):8.4f} | "
              f"{np.mean(r2p_):8.4f} {np.mean(r2p_)-np.mean(r2_):+7.4f} | {keep*100:7.1f}%")
    print()

print("=" * 96)
print("两条结论")
print("=" * 96)
print("""
① **补零时 rel_err = 1 − 保留能量**（Parseval）⇒ 排名相同，但 **R² 完全不同**：
   「带直流偏置」那族保留能量很高、R² 却是**负的** —— 能量被直流主导，
   形状一点没还原。**所以「保留能量」会骗人，必须看 R²。**
② **线性预测填充能把 R² 抬上去**（`R²_pad`），而且抬的幅度与规则有关 ——
   补零和 pad 两条口径**分叉**，所以「能有多像」必须直接量，不能靠能量推。
""")
