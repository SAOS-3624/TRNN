#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_invertible.py —— 记忆环的**可逆性门**。

## 先把"可逆"这个词钉死（这一步很重要）

环的一步是：

    m_t = φ( A · [ Pm·m_{t-1} ; Ī_t ] )          Ī_t = W_x·x_t

- `A` 满秩可逆 —— 没问题；
- `φ` 逐点一一映射 —— 没问题；
- **但 `Pm` 是 `(2k, K)` 的低通投影，秩只有 `2k < K`** ⇒ 每步**真丢** `2n` 维。
  所以**状态本身不可倒回**（这是"遗忘"，不是 bug；`README` 里叫「有限可逆」）。

所以这个架构能承诺的可逆性只有一条，也只有这条值得守：

> **从状态序列可以精确恢复每一步的输入** —— 因为
> `A⁻¹(φ⁻¹(m_t) − b) = [ Pm·m_{t-1} + 0 ; Ī_t ]`，最后 `2n` 块就是 `Ī_t = W_x·x_t`。

这正好也覆盖了 2026-12-11 用户放开的两件事：`A` **不必正交**（只要求可逆）、
环里的 `φ` **可以换成有界双射**（`tanh` / `atan`）—— 两者都不影响这条。

    python test_invertible.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench_seq"))

from models import TRNN_Calc32                                    # noqa: E402

CASES = [
    ("expm",   "none", True,  "正交 A + 无激活（纯线性，手稿原样）"),
    ("expm",   "tanh", True,  "正交 A + tanh（有界双射）"),
    ("expm",   "atan", True,  "正交 A + atan（有界双射）"),
    ("scaled", "atan", False, "e^s·R（可放大、仍可逆）+ atan"),
]


def phi_inv(y: torch.Tensor, name: str) -> torch.Tensor:
    if name == "none":
        return y
    if name == "tanh":
        return 0.5 * torch.log((1 + y) / (1 - y))          # artanh，torch 无此名
    if name == "atan":
        return torch.tan(y / 2.0)                             # 正向是 2·atan
    raise ValueError(name)


def check(orth_param: str, ring_act: str, clip: bool, label: str):
    V, K, N2, B, T = 65, 64, 16, 2, 16
    torch.manual_seed(0)
    m = TRNN_Calc32(V, K, V, n2=N2, seed=0, orth_param=orth_param,
                    ring_act=ring_act, clip_norm=clip)
    if orth_param == "scaled":                                # 先把放大打开，才有意义
        with torch.no_grad():
            m.amp_raw.fill_(2.0)                              # tanh(2)≈0.96 ⇒ e^{0.29}
    x = torch.randn(B, T, V) * 0.5

    with torch.no_grad():
        A = m.A_()
        Wh = m.ring_matrix(A)
        k2 = m.k * 2
        Ito = m.Wx.weight @ x.reshape(-1, V).T                # (2n, B*T) 真值 Ī_t
        Ito = Ito.T.reshape(B, T, -1)
        drive = x @ (m.Wx.weight.T @ A[:, k2:].T) + m.b

        h = torch.zeros(B, K)
        err = 0.0
        for t in range(T):
            h = m._hid(torch.addmm(drive[:, t], h, Wh.T))
            # 从这一个状态倒出本步输入：A⁻¹(φ⁻¹(h_t) − b) 的最后 2n 块
            back = torch.linalg.solve(A, (phi_inv(h, ring_act) - m.b).T).T
            err = max(err, (back[:, k2:] - Ito[:, t]).abs().max().item())

    ok = err < 1e-4
    print(f"{label:40s} 输入还原 max|Δ| = {err:.2e}  {'OK' if ok else 'FAIL'}")
    assert ok, f"{label}：输入不可精确还原（{err:.2e}）"


if __name__ == "__main__":
    for c in CASES:
        check(*c)
    print("全部通过：状态里的输入块可以精确倒回（A 不必正交，φ 可以有界）")
