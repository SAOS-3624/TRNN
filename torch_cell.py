#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""`cell.py` 的可微镜像 —— **只用于训练**（要梯度），推理/验收一律走 `cell.py`。

与 cell.py 逐项对应，口径不许分叉：
  两条独立 FFT 支路 → 各取低频 → pack 成 2n / 2k → 拼 K 维 s_t → A s_t = m_t
  回溯：solve(A, m_t) → 拆段 → 补零逆 FFT

已用 `test_trnn.TorchParity` 钉住：同一 A / 同一输入下，前向与回溯与 cell.py 一致到 1e-10。
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from cell import bin_weight, rfft_len

DTYPE = torch.float64


class TorchTRNN:
    """批量版（第一维是 batch）。dim_mode / pack 与 cell.py 同义。"""

    def __init__(self, N: int, K: int, n: int, k: int,
                 S_in: Sequence[int], S_m: Optional[Sequence[int]],
                 A: np.ndarray, pack: str = "amp_phase", dim_mode: str = "draft",
                 m0: Optional[np.ndarray] = None, dtype=torch.float64,
                 basis: Optional[np.ndarray] = None,
                 pad_m: Optional[np.ndarray] = None,
                 pad_in: Optional[np.ndarray] = None,
                 branch_in=None, branch_m=None):
        self.N, self.K, self.n, self.k = int(N), int(K), int(n), int(k)
        self.pack, self.dim_mode = pack, dim_mode
        self.dtype = dtype
        self.S_in = torch.as_tensor(list(S_in), dtype=torch.long)
        # 走 basis 时 m 路不用 S_m（占位成空表，调用路径不会碰它）
        self.S_m = None if S_m is None else torch.as_tensor(list(S_m), dtype=torch.long)
        self.A = torch.as_tensor(np.ascontiguousarray(np.asarray(A)), dtype=dtype)
        # 第五轮 C：可选「学习到的正交基」替代 m 路的 FFT 支路（与 BasisCell 对应）。
        # 给 basis 时 m 路就是 Uᵀ / U，S_m 不再参与；维数仍是 d_m = 2k = U 的列数。
        self.basis = (None if basis is None
                      else torch.as_tensor(np.ascontiguousarray(np.asarray(basis)), dtype=dtype))
        # 第五轮 §9：可插拔表示（branch=None ⇒ 原路径）
        self.branch_in = branch_in
        self.branch_m = branch_m
        self.d_in = (int(branch_in.dim) if branch_in is not None
                     else self._dim(self.N, self.S_in))
        self.d_m = (int(branch_m.dim) if branch_m is not None
                    else (int(self.basis.shape[1]) if self.basis is not None
                          else self._dim(self.K, self.S_m)))
        if self.d_in + self.d_m != self.K:
            raise AssertionError(f"维数 {self.d_m}+{self.d_in} != K={self.K}")
        # 第五轮 B：预测填充（只在 reconstruct 里生效，与 cell.py 同一条公式）
        self.pad_m = (None if pad_m is None
                      else torch.as_tensor(np.ascontiguousarray(np.asarray(pad_m)), dtype=dtype))
        self.pad_in = (None if pad_in is None
                       else torch.as_tensor(np.ascontiguousarray(np.asarray(pad_in)), dtype=dtype))
        base = np.zeros(self.K) if m0 is None else np.asarray(m0, float).ravel()
        self.m0 = torch.as_tensor(base, dtype=dtype)

    # ---- 维度记账（与 cell.py 逐字对应）----
    def _dim(self, L: int, S: torch.Tensor) -> int:
        if self.dim_mode == "strict":
            return int(sum(bin_weight(L, int(k)) for k in S.tolist()))
        return 2 * int(S.numel())

    # ---- pack / unpack ----
    def _pack(self, cs: torch.Tensor, S: torch.Tensor, L: int) -> torch.Tensor:
        cols = []
        for j, k in enumerate(S.tolist()):
            end = (k == 0 or k == L // 2)
            c = cs[..., j]
            if self.dim_mode == "strict" and end:
                cols.append(c.real.unsqueeze(-1))
            elif self.pack == "amp_phase":
                cols.append(torch.stack([c.abs(), torch.angle(c)], dim=-1))
            else:
                cols.append(torch.stack([c.real, c.imag], dim=-1))
        return torch.cat(cols, dim=-1)

    def _unpack(self, packed: torch.Tensor, S: torch.Tensor, L: int) -> torch.Tensor:
        i, out = 0, []
        for k in S.tolist():
            end = (k == 0 or k == L // 2)
            if self.dim_mode == "strict" and end:
                out.append(packed[..., i].to(torch.complex128 if packed.dtype == torch.float64
                                             else torch.complex64))
                i += 1
            elif self.pack == "amp_phase":
                out.append(packed[..., i] * torch.exp(1j * packed[..., i + 1]))
                i += 2
            else:
                out.append(packed[..., i] + 1j * packed[..., i + 1])
                i += 2
        return torch.stack(out, dim=-1)

    # ---- 低通 / 复原 ----
    def m_lowpass(self, v: torch.Tensor) -> torch.Tensor:
        if self.branch_m is not None:
            return self.branch_m.encode(v)
        if self.basis is None:
            return self.lowpass(v, self.S_m)
        return v @ self.basis                       # (B,K) → (B,d_m)

    def m_reconstruct(self, c: torch.Tensor) -> torch.Tensor:
        if self.branch_m is not None:
            return self.branch_m.decode(c, self.K)
        if self.basis is None:
            return self.reconstruct(c, self.K, self.S_m, pad=self.pad_m)
        return c @ self.basis.T                     # (B,d_m) → (B,K)

    def lowpass(self, v: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        L = v.shape[-1]
        c = torch.fft.rfft(v, dim=-1) / math.sqrt(L)      # 酉归一化，与 cell.fft_unitary 一致
        return self._pack(c.index_select(-1, S), S, L)

    def reconstruct(self, packed: torch.Tensor, L: int, S: torch.Tensor,
                    pad: Optional[torch.Tensor] = None) -> torch.Tensor:
        c = self._unpack(packed, S, L)
        C = torch.zeros(*packed.shape[:-1], rfft_len(L),
                        dtype=torch.complex128 if self.dtype == torch.float64 else torch.complex64)
        C = C.index_copy(-1, S, c)
        if pad is not None:
            allidx = torch.arange(rfft_len(L))
            mask = torch.ones(rfft_len(L), dtype=torch.bool)
            mask[S] = False
            miss = allidx[mask]
            if miss.numel():
                x = torch.cat([c.real, c.imag], dim=-1)          # (B, 2|S|)
                y = x @ pad.T                                     # (B, 2|miss|)
                m = miss.numel()
                C = C.clone()
                C[..., miss] = y[..., :m] + 1j * y[..., m:]
        return torch.fft.irfft(C * math.sqrt(L), n=L, dim=-1)

    # ---- 前向一步 ----
    def step(self, in_t: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        I = (self.branch_in.encode(in_t) if self.branch_in is not None
             else self.lowpass(in_t, self.S_in))  # 独立支路 1
        M = self.lowpass(m_prev, self.S_m)       # 独立支路 2
        s = torch.cat([M, I], dim=-1)
        return s @ self.A.T                      # = A s

    def run(self, seq: torch.Tensor,
            m0: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """seq (B,T,N) → (states (B,T+1,K), s_traj (B,T,K))。"""
        B, T, _ = seq.shape
        m = self.m0.unsqueeze(0).expand(B, -1).clone() if m0 is None else m0
        states, ss = [m], []
        for t in range(T):
            I = (self.branch_in.encode(seq[:, t]) if self.branch_in is not None
                 else self.lowpass(seq[:, t], self.S_in))
            M = self.m_lowpass(m)
            s = torch.cat([M, I], dim=-1)
            ss.append(s)
            m = s @ self.A.T
            states.append(m)
        return torch.stack(states, dim=1), torch.stack(ss, dim=1)

    # ---- 逐层回溯（全部可微）----
    def traceback(self, m_t: torch.Tensor, T: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        cur, out = m_t, []
        for _ in range(int(T)):
            s = torch.linalg.solve(self.A, cur.unsqueeze(-1)).squeeze(-1)   # A^{-1} cur
            M_prev, I_cur = s[..., : self.d_m], s[..., self.d_m:]
            in_hat = (self.branch_in.decode(I_cur, self.N) if self.branch_in is not None
                      else self.reconstruct(I_cur, self.N, self.S_in, pad=self.pad_in))
            m_prev = self.m_reconstruct(M_prev)
            out.append((m_prev, in_hat))
            cur = m_prev
        return out


# --------------------------------------------------------------------------- #
# 正交参数化（与 constraints.py 同一套 Cayley，只是换成 torch）
# --------------------------------------------------------------------------- #
def skew_to_A(P: torch.Tensor) -> torch.Tensor:
    """P 无约束 → W = P − Pᵀ（反对称） → A = (I+W)^{-1}(I−W)，cond(A)≡1。"""
    W = P - P.T
    I = torch.eye(P.shape[0], dtype=P.dtype)
    return torch.linalg.solve(I + W, I - W)


def A_to_P(A: torch.Tensor) -> torch.Tensor:
    """Cayley 逆：W = (I−A)(I+A)^{-1}；A 正交时 W 反对称。

    返回训练参数 P（只存严格上三角），使 skew_to_A(P) == A：P − Pᵀ 就是 W。
    """
    I = torch.eye(A.shape[0], dtype=A.dtype)
    W = torch.linalg.solve((I + A).T, (I - A).T).T
    return torch.triu(W, diagonal=1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, K, n, k = 16, 8, 2, 2
    from constraints import cayley_A, random_skew
    A = cayley_A(random_skew(K, seed=1))
    tcell = TorchTRNN(N, K, n, k, [0, 1], [0, 1], A)
    P = A_to_P(tcell.A)
    print("Cayley 往返误差", float((skew_to_A(P) - tcell.A).abs().max()))
    seq = torch.as_tensor(rng.normal(size=(3, 5, N)))
    st, ss = tcell.run(seq)
    print("states", tuple(st.shape), "s", tuple(ss.shape))
