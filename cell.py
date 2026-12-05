#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TRNN 循环单元 —— 《TRNN 制作方案与原理解析》§6 骨架的完整实现。

核心链路（硬约束，不许改）：
    in_t (N)   --F_N--> 选 S_in --pack--> I_t (2n)   ┐
                                                     ├--> s_t = [M_{t-1}; I_t] (K) --A--> m_t (K)
    m_{t-1}(K) --F_K--> 选 S_m  --pack--> M_{t-1} (2k)┘

维度口径（§1 第 3 条，二选一，不许混用）：
    dim_mode="draft"  草稿口径：每个选中频点记 (幅值, 相位) = 2 个实数，断言 2n+2k == K
    dim_mode="strict" 严格口径：端点 k=0 / k=L/2 只记 1 个实数，断言 bin_count(S_in)+bin_count(S_m) == K

误差口径（§3.1）：酉 DFT ⇒ ‖u - û‖² = Σ_{k∉S} w_k |c_k|²，可用 Parseval 直接对账。
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

PACK_MODES = ("amp_phase", "re_im")
DIM_MODES = ("draft", "strict")


# --------------------------------------------------------------------------- #
# 单边 DFT / 共轭对称记账等基础件
# --------------------------------------------------------------------------- #
def rfft_len(L: int) -> int:
    """单边谱长度；L 取正偶数 ⇒ L//2+1。"""
    return L // 2 + 1


def bin_weight(L: int, k: int) -> float:
    """§7.3 的共轭对称配额：端点 k=0、k=L/2 占 1 份，内部点占 2 份。"""
    return 1.0 if (k == 0 or k == L // 2) else 2.0


def bin_count(L: int, S: Iterable[int]) -> int:
    """实际参与 IFFT 的 bin 数（严格口径的维度）。"""
    return int(sum(bin_weight(L, int(k)) for k in S))


def fft_unitary(v: np.ndarray) -> np.ndarray:
    """酉归一化单边 DFT（§1 的 F 取 norm="ortho"）。

    保证 Σ_k w_k |c_k|² == Σ_i v_i²，于是 §3.1 的 Parseval 误差公式可以直接对账。
    """
    v = np.asarray(v, dtype=float).ravel()
    return np.fft.rfft(v) / np.sqrt(v.size)


def ifft_unitary(c: Sequence[complex], L: int) -> np.ndarray:
    """酉归一化逆变换；调用前应已把未选频点补零。"""
    return np.fft.irfft(np.asarray(c, dtype=complex) * np.sqrt(L), n=int(L))


def pack_bins(c_sel: np.ndarray, S: Sequence[int], L: int,
              mode: str = "amp_phase", dim_mode: str = "draft") -> np.ndarray:
    """把选中的复系数实化（§1：默认 幅值+相位）。

    c_sel 已经按 S 的顺序取出，形状 (|S|,)。
    端点系数本身是实数，strict 口径下只记实部 1 个数。
    """
    if mode not in PACK_MODES:
        raise ValueError(f"pack 只能是 {PACK_MODES}，收到 {mode!r}")
    c_sel = np.asarray(c_sel, dtype=complex).ravel()
    if len(c_sel) != len(S):
        raise ValueError(f"c_sel 长度 {len(c_sel)} 与 |S|={len(S)} 不一致")
    out: List[float] = []
    for j, k in enumerate(S):
        k = int(k)
        ck = c_sel[j]
        if dim_mode == "strict" and bin_weight(L, k) == 1.0:
            out.append(float(ck.real))          # 端点：1 个实数
        elif mode == "amp_phase":
            out.append(float(abs(ck)))          # 幅值
            out.append(float(np.angle(ck)))     # 相位（负数实系数会自动给 π，反解无损）
        else:                                   # re_im
            out.append(float(ck.real))
            out.append(float(ck.imag))
    return np.asarray(out, dtype=float)


def unpack_bins(packed: Sequence[float], S: Sequence[int], L: int,
                mode: str = "amp_phase", dim_mode: str = "draft") -> np.ndarray:
    """pack_bins 的逆，返回按 S 顺序的复系数。"""
    packed = np.asarray(packed, dtype=float).ravel()
    S = [int(k) for k in S]
    c = np.zeros(len(S), dtype=complex)
    i = 0
    for j, k in enumerate(S):
        if dim_mode == "strict" and bin_weight(L, k) == 1.0:
            c[j] = packed[i] + 0j
            i += 1
        elif mode == "amp_phase":
            c[j] = packed[i] * np.exp(1j * packed[i + 1])
            i += 2
        else:
            c[j] = packed[i] + 1j * packed[i + 1]
            i += 2
    if i != packed.size:
        raise ValueError(f"packed 长度 {packed.size} 与该口径下的期望 {i} 不一致")
    return c


# --------------------------------------------------------------------------- #
# 循环单元
# --------------------------------------------------------------------------- #
class TRNNCell:
    """一级 TRNN 循环单元：一次 `step` 消耗一个 in_t，产出新隐状态 m_t。"""

    def __init__(self, N: int, K: int, n: int, k: int,
                 selector_in=None, selector_m=None,
                 pack: str = "amp_phase", dim_mode: str = "draft",
                 A: Optional[np.ndarray] = None, m0: Optional[np.ndarray] = None,
                 learnable_m0: bool = False, seed: int = 0,
                 pad_m: Optional[np.ndarray] = None,
                 pad_in: Optional[np.ndarray] = None,
                 branch_in=None, branch_m=None):
        # ---- 维度与取整（§1 第 4 条：N、K 取正偶数）----
        if N <= 0 or N % 2:
            raise ValueError("N 必须为正偶数（单边谱端点才好处理）")
        if K <= 0 or K % 2:
            raise ValueError("K 必须为正偶数")
        if not (1 <= n <= rfft_len(N)):
            raise ValueError(f"n 需在 [1, {rfft_len(N)}] 内")
        if not (1 <= k <= rfft_len(K)):
            raise ValueError(f"k 需在 [1, {rfft_len(K)}] 内")
        if pack not in PACK_MODES:
            raise ValueError(f"pack 只能是 {PACK_MODES}")
        if dim_mode not in DIM_MODES:
            raise ValueError(f"dim_mode 只能是 {DIM_MODES}")

        self.N, self.K, self.n, self.k = int(N), int(K), int(n), int(k)
        self.pack_mode, self.dim_mode = pack, dim_mode

        # 两条独立支路的取点器：S0 / §7 模板时是静态的，init 时刻就能定维度
        from selector import FixedLowpass        # 延迟导入，避免循环依赖
        self.selector_in = selector_in or FixedLowpass(self.N, self.n)
        self.selector_m = selector_m or FixedLowpass(self.K, self.k)

        self.S_in = self.selector_in.static_indices()
        self.S_m = self.selector_m.static_indices()

        # ---- 维度闭环（§8 第 1 项）----
        if self.dim_mode == "draft":
            if 2 * self.n + 2 * self.k != self.K:
                raise AssertionError(
                    f"草稿口径要求 2n+2k == K，当前 2*{self.n}+2*{self.k}="
                    f"{2 * self.n + 2 * self.k} != {self.K}")
            len_in = self.n if self.S_in is None else len(self.S_in)
            len_m = self.k if self.S_m is None else len(self.S_m)
            self.d_in, self.d_m = 2 * len_in, 2 * len_m
        else:  # strict：以 bin_count 为准（2n+2k==K 在含端点时不成立，故此处不断言）
            self.d_in = bin_count(self.N, self.S_in if self.S_in is not None else range(self.n))
            self.d_m = bin_count(self.K, self.S_m if self.S_m is not None else range(self.k))
            if self.d_in + self.d_m != self.K:
                raise AssertionError(
                    f"严格口径要求 bin_count(S_in)+bin_count(S_m) == K，当前 "
                    f"{self.d_in}+{self.d_m} != {self.K}")
        # 第五轮 §9：可插拔表示。branch=None ⇒ 走原路径（逐位不变，单测钉住）。
        self.branch_in = branch_in
        self.branch_m = branch_m
        if branch_in is not None:
            if int(branch_in.dim) != 2 * self.n:
                raise AssertionError(f"branch_in 维数 {branch_in.dim} != 2n={2 * self.n}")
            self.d_in = int(branch_in.dim)
        if branch_m is not None:
            if int(branch_m.dim) != 2 * self.k:
                raise AssertionError(f"branch_m 维数 {branch_m.dim} != 2k={2 * self.k}")
            self.d_m = int(branch_m.dim)
        if self.d_in + self.d_m != self.K:   # 两种口径 + 两种表示都必须过这一条
            raise AssertionError(f"拼接维数 {self.d_m}+{self.d_in} != K={self.K}")

        # ---- A：满秩方阵（§4，默认 Cayley 正交参数化，cond(A)≡1）----
        if A is None:
            from constraints import cayley_A, random_skew
            A = cayley_A(random_skew(self.K, seed=seed, scale=0.5))
        A = np.asarray(A, dtype=float)
        if A.shape != (self.K, self.K):
            raise ValueError(f"A 形状需为 ({self.K},{self.K})，收到 {A.shape}")
        self.A = A

        self.m0 = np.zeros(self.K) if m0 is None else np.asarray(m0, dtype=float).ravel()
        if self.m0.size != self.K:
            raise ValueError("m0 长度需为 K")
        self.learnable_m0 = bool(learnable_m0)

        # 第五轮实验 B：补零位置「填什么」
        # pad 是一个 real-linear 映射：把保留频点的 (Re,Im) 线性映射到缺失频点的 (Re,Im)。
        # 只影响 reconstruct（回溯端），**前向一步完全不碰它**；pad=None 就是原补零。
        self.pad_m = None if pad_m is None else np.asarray(pad_m, dtype=float)
        self.pad_in = None if pad_in is None else np.asarray(pad_in, dtype=float)

    # ------------------------------------------------------------------ #
    # 低通 / 复原（§6 骨架的 lowpass / reconstruct）
    # ------------------------------------------------------------------ #
    def lowpass(self, v: np.ndarray, S: Sequence[int]) -> np.ndarray:
        """取低频并实化：酉 DFT → 选 S → pack，返回该口径下的实数向量。"""
        v = np.asarray(v, dtype=float).ravel()
        L = v.size
        c = fft_unitary(v)[np.asarray(S, dtype=int)]
        return pack_bins(c, S, L, self.pack_mode, self.dim_mode)

    def reconstruct(self, packed: Sequence[float], L: int, S: Sequence[int],
                    pad: Optional[np.ndarray] = None) -> np.ndarray:
        """实化向量 → 填缺失频点 → 逆 FFT。

        pad=None：缺失位置补 0，得到所有原像里最平滑、范数最小的那一个（§3.1）。
        pad=W  ：缺失位置由保留系数**线性预测**（第五轮 §4），仍是正交基下的唯一解，
                 误差从「丢掉的全部能量」变成「猜错的部分能量」：
                 ‖u − û‖² = Σ_{i∉S}|c_i − ĝ_i|²。
        正交基不变 ⇒ Parseval 照算；编解码两端共用同一个冻结 W，与 t 无关。
        """
        S = [int(k) for k in S]
        c = unpack_bins(packed, S, L, self.pack_mode, self.dim_mode)
        C = np.zeros(rfft_len(L), dtype=complex)
        C[np.asarray(S, dtype=int)] = c
        if pad is not None:
            pad = np.asarray(pad, dtype=float)
            all_idx = np.arange(rfft_len(L))
            miss = np.setdiff1d(all_idx, np.asarray(S, dtype=int))
            if miss.size:
                x = np.concatenate([c.real, c.imag])
                if pad.shape != (2 * miss.size, 2 * len(S)):
                    raise ValueError(f"pad 形状应为 {(2 * miss.size, 2 * len(S))}，收到 {pad.shape}")
                y = pad @ x
                C[miss] = y[:miss.size] + 1j * y[miss.size:]
        return ifft_unitary(C, L)

    # ------------------------------------------------------------------ #
    # 前向一步（§2）
    # ------------------------------------------------------------------ #
    def step(self, in_t: np.ndarray, m_prev: np.ndarray,
             S_in: Optional[Sequence[int]] = None,
             S_m: Optional[Sequence[int]] = None) -> np.ndarray:
        in_t = np.asarray(in_t, dtype=float).ravel()
        m_prev = np.asarray(m_prev, dtype=float).ravel()
        if in_t.size != self.N:
            raise ValueError(f"in_t 长度需为 N={self.N}")
        if m_prev.size != self.K:
            raise ValueError(f"m_prev 长度需为 K={self.K}")

        if S_in is None:
            S_in = self.selector_in.select(in_t, m_prev)
        if S_m is None:
            S_m = self.selector_m.select(m_prev)

        # branch 优先：表示层接管「2n 个数怎么来」，其余（拼接/A/回溯）一律不变
        I = (self.branch_in.encode(in_t) if self.branch_in is not None
             else self.lowpass(in_t, S_in))          # 2n，独立的一路（§1 第 1 条）
        M = (self.branch_m.encode(m_prev) if self.branch_m is not None
             else self.lowpass(m_prev, S_m))         # 2k，另一路，各自变换后再拼接
        s = np.concatenate([M, I])        # K = 2k + 2n
        if s.size != self.K:
            raise AssertionError(f"拼接维数 {s.size} != K={self.K}")
        return self.A @ s                 # m_t

    def initial_state(self) -> np.ndarray:
        return self.m0.copy()

    def run(self, seq: np.ndarray, m0: Optional[np.ndarray] = None) -> dict:
        """整段前向；顺带记 §9 要求的「两条支路高频能量占比」与单步 Parseval 误差。"""
        seq = np.asarray(seq, dtype=float)
        if seq.ndim != 2 or seq.shape[1] != self.N:
            raise ValueError(f"seq 形状需为 (T, {self.N})")
        m = self.initial_state() if m0 is None else np.asarray(m0, dtype=float).ravel()
        states = [m.copy()]
        ratios = {"in": [], "m": []}
        for t in range(seq.shape[0]):
            S_in = self.selector_in.select(seq[t], m) if self.branch_in is None else None
            S_m = self.selector_m.select(m) if self.branch_m is None else None
            ratios["in"].append(self.branch_residual(seq[t], "in", S_in))
            ratios["m"].append(self.branch_residual(m, "m", S_m))
            m = self.step(seq[t], m, S_in=S_in, S_m=S_m)
            states.append(m.copy())
        return {"states": np.asarray(states), "dropped_ratio": ratios}

    # ------------------------------------------------------------------ #
    # 逐层回溯（§3.2 / §3.3）
    # ------------------------------------------------------------------ #
    def traceback(self, m_t: np.ndarray, T: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """从 m_t 往回剥 T 层，返回 [(m̂_{t-1}, în_t), (m̂_{t-2}, în_{t-1}), ...]。"""
        cur = np.asarray(m_t, dtype=float).ravel()
        if cur.size != self.K:
            raise ValueError(f"m_t 长度需为 K={self.K}")
        out: List[Tuple[np.ndarray, np.ndarray]] = []
        for _ in range(int(T)):
            s = np.linalg.solve(self.A, cur)      # A^{-1} cur；不显式求逆
            M_prev = s[: self.d_m]
            I_cur = s[self.d_m:]
            # 选点必须与编码端确定性一致（S0/模板天然满足，§5）
            if self.branch_in is not None:
                in_hat = self.branch_in.decode(I_cur, self.N)
            else:
                S_in = self.selector_in.select(None, cur)
                in_hat = self.reconstruct(I_cur, self.N, S_in, pad=self.pad_in)
            if self.branch_m is not None:
                m_prev = self.branch_m.decode(M_prev, self.K)
            else:
                S_m = self.selector_m.select(cur)
                m_prev = self.reconstruct(M_prev, self.K, S_m, pad=self.pad_m)
            out.append((m_prev, in_hat))
            cur = m_prev                          # 带着误差继续往回剥
        return out

    # ------------------------------------------------------------------ #
    # 观测 / 记账
    # ------------------------------------------------------------------ #
    def dropped_ratio(self, v: np.ndarray, S: Sequence[int]) -> float:
        """被丢弃的高频能量占比（§9：它直接决定该步复原误差）。"""
        v = np.asarray(v, dtype=float).ravel()
        L = v.size
        c = fft_unitary(v)
        w = np.array([bin_weight(L, k) for k in range(c.size)])
        total = float((w * np.abs(c) ** 2).sum())
        if total <= 0.0:
            return 0.0
        keep = np.zeros(c.size, dtype=bool)
        keep[np.asarray(S, dtype=int)] = True
        return 1.0 - float((w[keep] * np.abs(c[keep]) ** 2).sum()) / total

    def branch_residual(self, v: np.ndarray, which: str, S) -> float:
        """该步的「表示残差占比」：branch=None 时就是原来的丢高频占比；
        有 branch 时是 ‖v − branch.decode(branch.encode(v))‖²/‖v‖²（模型建模残差）。"""
        branch = self.branch_in if which == "in" else self.branch_m
        v = np.asarray(v, dtype=float).ravel()
        if branch is None:
            return self.dropped_ratio(v, S)
        v_hat = branch.decode(branch.encode(v), v.size)
        return float(np.sum((v - v_hat) ** 2) / max(np.sum(v ** 2), 1e-30))

    def parseval_error(self, v: np.ndarray, S: Sequence[int]) -> float:
        """§3.1 的理论复原误差 Σ_{k∉S} w_k|c_k|²。"""
        v = np.asarray(v, dtype=float).ravel()
        L = v.size
        r = self.dropped_ratio(v, S)
        w = np.array([bin_weight(L, k) for k in range(rfft_len(L))])
        c = fft_unitary(v)
        return r * float((w * np.abs(c) ** 2).sum())

    def n_params(self) -> int:
        """参数量；与时刻 t 无关（§8 第 5 项）。"""
        return int(self.A.size + (self.K if self.learnable_m0 else 0))

    def __repr__(self) -> str:
        return (f"TRNNCell(N={self.N}, K={self.K}, n={self.n}, k={self.k}, "
                f"pack={self.pack_mode}, dim={self.dim_mode}, "
                f"S_in={None if self.S_in is None else list(map(int, self.S_in))}, "
                f"S_m={None if self.S_m is None else list(map(int, self.S_m))})")


if __name__ == "__main__":
    # 最小自检：N=16, K=8, n=2, k=2（§8 建议配置）
    cell = TRNNCell(16, 8, 2, 2)
    print(cell, "params=", cell.n_params())
    rng = np.random.default_rng(0)
    m = cell.initial_state()
    for _ in range(3):
        m = cell.step(rng.normal(size=16), m)
        print("m_t", np.round(m, 4))
    tb = cell.traceback(m, 3)
    print("traceback layers:", len(tb), "finite:", all(np.isfinite(a).all() and np.isfinite(b).all() for a, b in tb))
