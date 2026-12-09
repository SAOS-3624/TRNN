#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_flip.py —— 「整步状态翻转（回溯 h_t → h_{t-1}）到底行不行」的代数体检。

一句话结论（脚本跑出来就是它）：
    **丢信息的不是 FFT+低通，是 A 把「保留带」斜着切过去的那个角。**
    低通把 K=64 切窄成 2k=56，只切掉 2n=8 维；而 A[:, :2k] 的列空间（56 维）
    和保留子空间（56 维）在 R^64 里 **必然有 ≥ 56+56−64 = 48 维的公共部分**
    ⇒ `B = Pm A[:, :2k]` 的奇异值恒为 `[1×48, cos(θ_1..θ_8)]`，**永远只有 8 个角**。
    - `min cos θ`  = 每层回溯误差放大率的分母 ⇒ 决定「能不能倒带」
    - `sin θ`      = 该方向的输入写入门 ⇒ 决定「能不能写进去」
    - `cos² + sin² = 1` ⇒ **可逆度与写入量是同一个角的余弦和正弦**（手稿版「可逆 vs 能算」）

用法： python probe_flip.py [K] [k_bins] [2n]
"""
from __future__ import annotations

import math
import sys

import numpy as np

K_DEF, KB_DEF, N2_DEF = 64, 28, 8          # K=64 ⇒ k=28 bin ⇒ 2k=56, 2n=8


# ---------------------------------------------------------------- 基础件
def dft_lowpass(K: int, k: int, scale: float = math.sqrt(2.0)) -> np.ndarray:
    """与 bench_seq/models.py:dft_lowpass 逐位同口径：(2k, K)，跳端点，scale=√2 ⇒ 行正交。"""
    rl = K // 2 + 1
    bins = list(range(1, rl - 1))[:k]
    assert len(bins) == k, (K, k, len(bins))
    n = np.arange(K, dtype=float)
    rows = []
    for b in bins:
        f = np.exp(-2j * math.pi * b * n / K) / math.sqrt(K) * scale
        rows.append(f.real)
        rows.append(f.imag)
    return np.asarray(rows, dtype=float)


def cayley_A(K: int, seed: int = 0, scale: float = 0.6) -> np.ndarray:
    """与 models.py:random_skew + skew_to_A 同口径（P 是上三角参数，W=P−Pᵀ 才是反对称）。"""
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(K, K)) * scale
    P = np.triu(U - U.T, 1)
    W = P - P.T
    I = np.eye(K)
    return np.linalg.solve(I + W, I - W)


def kept_basis(Pm: np.ndarray):
    """保留带的 **频点坐标基** Q = Pmᵀ（K×2k）与补空间 Qp（K×2n）。

    取 Q = Pmᵀ 而不是随便一组 range(Pmᵀ) 的正交基，是为了让
    `Pm Q = Pm Pmᵀ = I` —— 于是「y 的第 j 个分量」就是「第 j 个频点的系数」，
    B 落成对角。用 SVD 给的基会让 B 变成 `diag(c,1)·Σ`，公式全对但读不出「哪个 bin 怎么了」。
    """
    K = Pm.shape[1]
    d = Pm.shape[0]
    Q = Pm.T.copy()
    Qp = np.linalg.svd(np.eye(K) - Q @ Q.T)[0][:, : K - d]
    return Q, Qp


def tilt_A(K: int, d: int, theta: np.ndarray, Pm: np.ndarray) -> np.ndarray:
    """**倾角族 A**：唯一能显式保证 σ(B)=[cos θ, 1…] 的参数化。

        A[:, j]      = Q e_j cos θ_j + Qp e_j sin θ_j    (j < 2n = 8，被"斜切"的 8 个方向)
        A[:, j]      = Q e_j                             (其余 2k−2n = 48 个，原样留在带内)
        A[:, 2k + i] = −Q e_i sin θ_i + Qp e_i cos θ_i   (输入列 = 对应的正交补)

    ⇒ `B = Pm A[:, :2k] = diag(cos θ_1..cos θ_8, 1, .., 1)`，`‖Pm A[:, 2k:]‖_col = sin θ`。
    θ≡0 ⇒ B=I（完美倒带）但输入闸门全关（线性口径下输入写不进去）。
    """
    Q, Qp = kept_basis(Pm)
    m = K - d                                            # = 2n
    A1 = Q.copy()
    A2 = np.zeros((K, m))
    for j in range(min(m, d)):
        c, s = math.cos(theta[j]), math.sin(theta[j])
        A1[:, j] = Q[:, j] * c + Qp[:, j] * s
        A2[:, j] = -Q[:, j] * s + Qp[:, j] * c
    return np.concatenate([A1, A2], axis=1)


# ---------------------------------------------------------------- phi
class Phi:
    """doc §6 定稿口径：α + a x + b s tanh(x/s) + c x²（逐元素、单调单射）。"""

    def __init__(self, a=1.0, b=0.0, c=0.0, alpha=0.0, s=1.0):
        self.a, self.b, self.c, self.alpha, self.s = a, b, c, alpha, s

    def __call__(self, x):
        return (self.alpha + self.a * x
                + self.b * self.s * np.tanh(x / self.s) + self.c * x * x)

    def grad(self, x):
        return self.a + self.b * (1.0 - np.tanh(x / self.s) ** 2) + 2.0 * self.c * x

    def inv(self, y, iters=80):
        x = np.array(y, dtype=float, copy=True)
        for _ in range(iters):
            x = x - (self(x) - y) / self.grad(x)
        return x


# ---------------------------------------------------------------- 前向 / 回溯
def forward(seq, h0, A, Pm, phi, b0):
    d = Pm.shape[0]
    A1, A2 = A[:, :d], A[:, d:]
    hs = [np.array(h0, dtype=float, copy=True)]
    for I in seq:
        m = A1 @ (Pm @ hs[-1]) + A2 @ I + b0
        hs.append(phi(m))
    return np.asarray(hs)


def flip(seq, hs, A, Pm, phi, b0, iters=40):
    """给定整段输入 + 终态 h_T，逐层倒推，返回 [(t, ĥ_t)] 与最坏牛顿步数。

    每层两步：
      ① `y_{t-1} = Pm h_{t-1} = A1ᵀ (φ⁻¹(h_t) − a_t)`       ← A1 列正交 ⇒ 伪逆即转置，不用解方程
      ② `y_{t-2}`：解 `Pm φ(A1 y + a_{t-1}) = y_{t-1}`     ← 2k 维牛顿（Jacobian 解析）
      ③ `h_{t-1} = φ(A1 y_{t-2} + a_{t-1})`                ← 用解出的 y_{t-2} 精确重建 K 维状态
    ② 是唯一的非线性；① ③ 都是恒等式。
    """
    d = Pm.shape[0]
    A1, A2 = A[:, :d], A[:, d:]
    a_list = [A2 @ I + b0 for I in seq]
    T = len(seq)

    def F(y, a):
        return Pm @ phi(A1 @ y + a)

    def J(y, a):
        return Pm @ (phi.grad(A1 @ y + a)[:, None] * A1)

    y = A1.T @ (phi.inv(hs[-1]) - a_list[T - 1])          # y_{T-1}，精确
    out = []
    worst_it = 0
    for j in range(T - 1, 0, -1):
        rhs, a = y, a_list[j - 1]       # y_j = F(y_{j-1}; a_{j-1}) ⇒ 反解 y_{j-1}
        yp = rhs.copy()                                    # 热启动
        for it in range(iters):
            r = F(yp, a) - rhs
            if np.max(np.abs(r)) < 1e-14:
                break
            yp = yp - np.linalg.solve(J(yp, a), r)
        worst_it = max(worst_it, it)
        out.append((j, phi(A1 @ yp + a)))     # h_j = φ(A1 y_{j-1} + a_{j-1})，K 维精确重建
        y = yp
    return out, worst_it


# ---------------------------------------------------------------- 体检
def main():
    K = int(sys.argv[1]) if len(sys.argv) > 1 else K_DEF
    kb = int(sys.argv[2]) if len(sys.argv) > 2 else KB_DEF
    n2 = int(sys.argv[3]) if len(sys.argv) > 3 else N2_DEF
    d = 2 * kb
    Pm = dft_lowpass(K, kb)
    rng = np.random.default_rng(7)
    phi = Phi(a=1.0, b=0.2, c=0.0, alpha=0.0, s=1.0)
    b0 = np.zeros(K)
    T = 32
    seq = [rng.normal(size=n2) * 0.5 for _ in range(T)]

    print(f"K={K}  k(bins)={kb}  2k={d}  2n={K-d}  rank(Pm)={np.linalg.matrix_rank(Pm)}  "
          f"PmPmᵀ=I:{np.allclose(Pm @ Pm.T, np.eye(d), atol=1e-12)}")

    # ---- 1. 随机 A：B 的谱恒为 [1×48, cos×8] ----
    print("\n== 1. 随机 Cayley A：σ(Pm A[:, :2k]) 的形状 ==")
    print(f"{'seed':>4} {':≈1 的个数':>11} {'σ_min':>9} {'放大1/σ_min':>12}")
    for sd in range(6):
        sv = np.linalg.svd(Pm @ cayley_A(K, seed=sd)[:, :d], compute_uv=False)
        print(f"{sd:>4} {int((sv > 1 - 1e-9).sum()):>11} {sv.min():9.5f} "
              f"{1/sv.min():12.2f}")
    A = cayley_A(K, seed=0)
    sv0 = np.linalg.svd(Pm @ A[:, :d], compute_uv=False)
    print(f"   ⇒ seed0 最小的 10 个：{np.round(np.sort(sv0)[:10], 5)}"
          f"；其余 {int((sv0 > 1-1e-9).sum())} 个精确 = 1")

    # ---- 2. 随机 A 的倒带 ----
    hs = forward(seq, np.zeros(K), A, Pm, phi, b0)
    out, it = flip(seq, hs, A, Pm, phi, b0)
    err = {k: np.max(np.abs(h - hs[k])) for k, h in out}
    print(f"\n== 2. 随机 A 的倒带（T={T}，φ 带 b=0.2 弯曲）==  "
          f"1/σ_min = {1/sv0.min():.1f} ⇒ 每层放大这么多倍")
    for k in (T - 1, T - 2, T - 3, T - 6, 2, 1):
        print(f"   回到 t={k:>2}: max|Δh| = {err[k]:.3e}")

    # ---- 3. 倾角族 ----
    print(f"\n== 3. 倾角族 A(θ)：σ_min=cos θ，输入闸门=sin θ，T={T} 全链倒带误差 ==")
    print(f"{'θ':>6} {'cos θ':>7} {'sin θ':>7} {'预测放大^T':>12} "
          f"{'t=0 误差':>11} {'t=8 误差':>11} {'牛顿':>4}")
    for th in [0.0, 0.05, 0.1, 0.25, 0.4, 0.6, 0.9, 1.2, math.pi / 2 - 0.02]:
        At = tilt_A(K, d, np.full(K - d, th), Pm)
        hst = forward(seq, np.zeros(K), At, Pm, phi, b0)
        out2, it2 = flip(seq, hst, At, Pm, phi, b0)
        e = {k: np.max(np.abs(h - hst[k])) for k, h in out2}
        pred = (1 / math.cos(th)) ** T
        print(f"{th:6.2f} {math.cos(th):7.4f} {math.sin(th):7.4f} {pred:12.2f} "
              f"{e[T-1]:11.2e} {e[T-9]:11.2e} {it2:4d}")

    # ---- 4. 同一个角的两个用途（线性口径）----
    print("\n== 4. 线性口径（φ=id）：记忆半衰 与 倒带放大 用的是同一个 cos θ ==")
    print("   丢输入后 ‖y_t‖ = cos(θ)^t ⇒ τ½ ≈ ln2/(1−cos θ)；倒带每层放大 1/cos θ")
    print(f"{'θ':>6} {'cos θ':>7} {'τ½(步)':>8} {'写入门 sinθ':>12} {'100 层放大':>11}")
    for th in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5]:
        c = math.cos(th)
        tau = math.log(2) / max(-math.log(c), 1e-12)
        print(f"{th:6.2f} {c:7.4f} {tau:8.1f} {math.sin(th):12.4f} {c ** -100:11.1f}")

    # ---- 5. 实测「终态带噪声时，倒带误差被放大多少」----
    print("\n== 5. 终态搅动 1e-9（模拟浮点/量化误差），倒带 T=64 后误差放大倍数 ==")
    print("   φ=id（φ'=1）⇒ 理论放大 = (1/cos θ)^(T−1)；φ 带弯时 φ'>1 反而**收缩**倒带误差")
    rng2 = np.random.default_rng(99)
    T2 = 64
    seq2 = [np.random.default_rng(1).normal(size=n2) * 0.5 for _ in range(T2)]
    print(f"{'θ':>6} {'cos θ':>7} {'理论放大':>11} {'实测(φ=id)':>12} {'实测(φ=1+0.2tanh)':>18}")
    for th in [0.1, 0.25, 0.4, 0.6, 0.9, 1.2]:
        At = tilt_A(K, d, np.full(K - d, th), Pm)
        for nm, ph in (("id", Phi(a=1.0)), ("bent", Phi(a=1.0, b=0.2))):
            hs2 = forward(seq2, np.zeros(K), At, Pm, ph, b0)
            noise = hs2.copy()
            noise[-1] = hs2[-1] + 1e-9 * rng2.normal(size=K)
            o, _ = flip(seq2, noise, At, Pm, ph, b0)
            e = {j: np.max(np.abs(h - hs2[j])) for j, h in o}
            if nm == "id":
                mid = e[1] / 1e-9
            else:
                mib = e[1] / 1e-9
        print(f"{th:6.2f} {math.cos(th):7.4f} {(1/math.cos(th))**(T2-1):11.1f} "
              f"{mid:12.1f} {mib:18.2f}")


if __name__ == "__main__":
    main()
