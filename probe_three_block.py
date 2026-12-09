#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_three_block.py —— 第三个向量：**拼进 A** 还是 **单开矩阵**？

三问，逐个用数说话：

1. **拼进 A（K′=72）买到什么？** 只买到"倾角个数不变、参数 +26%"。三段账里
   窄口保留 2k+q、丢 2n ⇒ σ 谱形状恒为 `[1×(2k+q−2n), cos×2n]` —— 倾角还是 2n 个，
   而且 A′ 正交 ⇒ Z 也被锁进"必须可逆"，翻转依旧没地方放。**贵且不解决问题。**
2. **单开矩阵（A 仍 64×64，Z 自己 q×q、允许不满秩）** ⇒ 可逆性一分不受影响（M 路没变），
   资源只 +3%，而且翻转/多对一终于有了家。实测两条边界：
   ① Z 只读 x（因果）⇒ 倒带可用 x 前向重算 Z，误差 1e-14；
   ② Z 读状态（Pm h）⇒ 只给 x 就倒不回去（要么把 Z 序列记下来，要么放弃那部分可逆）。
3. **资源对比**：三种接法的参数 / 每步乘加。

用法： python probe_three_block.py
"""
from __future__ import annotations

import math

import numpy as np

import probe_flip as pf


def dft_lowpass_bins(K: int, bins: list[int]) -> np.ndarray:
    """按给定频点表造酉低通（调用方保证不含端点 0 / K÷2）。"""
    n = np.arange(K, dtype=float)
    rows = []
    for b in bins:
        f = np.exp(-2j * math.pi * b * n / K) / math.sqrt(K) * math.sqrt(2.0)
        rows.append(f.real)
        rows.append(f.imag)
    return np.asarray(rows, dtype=float)


def main():
    rng = np.random.default_rng(5)
    K, kb, n2 = 64, 28, 8
    d = 2 * kb                                   # 56
    Pm = pf.dft_lowpass(K, kb)
    theta = 0.25
    A = pf.tilt_A(K, d, np.full(n2, theta), Pm)   # A 保持 64×64，一行不改
    b0 = np.zeros(K)
    phi = pf.Phi(a=1.0, b=0.2)

    # ------------------------------------------------------------------ 1
    print("== 1. 拼进 A：K′=72（2k=56, 2n=8, q=8），窄口保留 64、丢 8 ==")
    Kp, kept, drop = 72, 64, 8
    bins = list(range(1, Kp // 2))[: kept // 2]
    PmB = dft_lowpass_bins(Kp, bins)
    print(f"   Pm 形状 {PmB.shape} 行正交 {np.allclose(PmB @ PmB.T, np.eye(kept), atol=1e-12)}")
    print(f"{'seed':>4} {':=1 的个数':>11} {'σ_min':>9} {'1/σ_min':>10} {'倾角个数':>8}")
    for sd in range(5):
        Ab = pf.cayley_A(Kp, seed=sd)
        sv = np.linalg.svd(PmB @ Ab[:, :kept], compute_uv=False)
        n_one = int((sv > 1 - 1e-9).sum())
        print(f"{sd:>4} {n_one:>11} {sv.min():9.5f} {1/sv.min():10.2f} {kept-n_one:>8}")
    print(f"   ⇒ 正常方向 恒 = 2k+q−2n = {kept-drop}，倾角 恒 = 2n = {drop}"
          f"：**多开维度不减少撞墙的方向数**")

    # ------------------------------------------------------------------ 2
    print("\n== 2. 单开矩阵：A 仍 64×64；Z 自己 8×8、rank=2、tanh ==")
    q, dx = 8, 4
    L = rng.normal(size=(q, 2))
    Rz = L @ L.T                                  # 秩 2 ⇒ 天生不满秩
    U = rng.normal(size=(q, dx)) * 0.6
    V = rng.normal(size=(q, d)) * 0.35
    W_in = rng.normal(size=(n2, dx + q)) * 0.5

    def run(xs, read_state: bool, hs_ref=None):
        """read_state=True 时 Z 读 Pm h（不可从前向 x 重算）；返回 (I 序列, z 序列, h 序列)"""
        z = np.zeros(q)
        Is, zs, hs = [], [], [np.zeros(K)]
        for t, x in enumerate(xs):
            drv = U @ x + (V @ (Pm @ hs[-1]) if read_state else 0.0)
            z = np.tanh(Rz @ z + drv)
            zs.append(z.copy())
            Is.append(W_in @ np.concatenate([x, z]))
            hs.append(phi(A[:, :d] @ (Pm @ hs[-1]) + A[:, d:] @ Is[-1] + b0))
        return Is, zs, np.asarray(hs)

    T = 32
    xs = [rng.normal(size=dx) for _ in range(T)]

    # ① Z 只读 x：倒带时 Z 可重算
    Is, zs, hs = run(xs, read_state=False)
    out, nit = pf.flip(Is, hs, A, Pm, phi, b0)
    e = {j: np.max(np.abs(h - hs[j])) for j, h in out}
    print(f"   ① Z←(x, z) 因果、不读状态：T={T} 最远层误差 {e[1]:.2e}，"
          f"t={T//2} 误差 {e[T//2]:.2e}，牛顿 ≤{nit} 步  ⇒ **A 路完全不受影响**")

    # ② Z 读 Pm h：只给 x 就倒不回去；把 Z 序列记下来就还是精确
    Is2, zs2, hs2 = run(xs, read_state=True)
    Is_bad = [W_in @ np.concatenate([x, z]) for x, z in zip(xs, zs)]   # 用①的 z（错的）
    out_bad, _ = pf.flip(Is_bad, hs2, A, Pm, phi, b0)
    eb = {j: np.max(np.abs(h - hs2[j])) for j, h in out_bad}
    out_ok, _ = pf.flip(Is2, hs2, A, Pm, phi, b0)
    eo = {j: np.max(np.abs(h - hs2[j])) for j, h in out_ok}
    print(f"   ② Z←(x, Pm h)：只用 x 重算 Z ⇒ 最远层误差 {eb[1]:.2e}（崩）"
          f"；把 Z 序列一起记下 ⇒ {eo[1]:.2e}（精确）")
    # Z 路确实多对一：沿 ker(Rz) 挪一步，下一步完全重合 ⇒ 不可逆
    u_, s_, _ = np.linalg.svd(Rz)
    dker = u_[:, np.linalg.matrix_rank(Rz)]
    x0 = xs[0]
    z1 = np.zeros(q)
    z2 = z1 + dker * 2.0
    print(f"   Z 路多对一的硬证据：rank(Rz)={np.linalg.matrix_rank(Rz)}/{q}"
          f"（每步丢 {q - np.linalg.matrix_rank(Rz)} 维）；"
          f"初值沿 ker(Rz) 差 2.0，下一步差 "
          f"{np.max(np.abs(np.tanh(Rz@z1+U@x0) - np.tanh(Rz@z2+U@x0))):.1e}"
          f" ⇒ **瞬时坍缩，逆行无解**（但反正由 x 前向重算，不需要逆）")



    # ------------------------------------------------------------------ 3
    print("\n== 3. 资源：三种接法（K=64, 2k=56, 2n=8, q=8, dx=4）==")
    rowsx = [
        ("现状：两段 A=64×64", 64 * 64, 0, 0),
        ("拼进 A：A′=72×72", 72 * 72, 0, 0),
        ("单开 q=8：+8×8 +8×(dx+q)", 64 * 64, 8 * 8, 8 * (dx + 8)),
        ("单开 q=16：+16×16 +16×(dx+q)", 64 * 64, 16 * 16, 16 * (dx + 16)),
    ]
    print(f"{'接法':>34} {'A 参数':>8} {'Z 参数':>8} {'每步乘加':>10} {'相对现状':>9}")
    base = 64 * 64
    for nm, pa, pz, pm in rowsx:
        tot = pa + pz + pm if nm.startswith("单开") else pa
        print(f"{nm:>34} {pa:>8} {pz:>8} {tot:>10} {tot/base:>8.1%}")
    print("   ⇒ 拼进去每次多算 1088 个乘加（+26.6%）；单开只多 160 个（+3.9%），"
          "而且 A 的正交性/容量一行不用改。")


if __name__ == "__main__":
    main()
