#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stateful.py —— **带初始状态的前向**（状态化训练的底座）。

## 为什么需要新代码

现有两条通路都假设"状态从零开始"：

  - `linear_scan(Wh, xs)` 的闭式解就是 `h_{-1}=0` 的解；
  - `_pass_ref` / `_z_eager` 里 `h = zeros(...)`、`z = zeros(...)`。

所以想做"chunk 之间续状态"，就得给两者都加上 `h0` / `z0`。

## 环这边是把它拆开算，不是逐步跑

    h_t = Wh^{t+1} h0  +  (零初态解)_t

零初态解还是用 `linear_scan`（分块 + 闭式，O(T/L) 次 matmul）；`h0` 那一项用
**块内幂**算：先取 `c_l = Wh^{l+1} h0`（L 次 matvec），再对第 b 块乘一次 `Wh^{bL}`
（每块 1 次 matmul）。总 matmul ≈ L + 2·T/L，T=128、L=16 时是 **32 次**，不是 128 次。

## Z 这边必须逐步

`tanh` 没有闭式解，只能逐步。训练本来就走 eager（`z_scan` 的 CUDA graph 只在
`no_grad` 下抓），所以这里只是把初态从 `zeros` 换成 `z0`，**不额外变慢**。

## 验收

`test()`：与 `model.step()` 逐步走出来的结果比，要求 max|Δ| < 1e-5。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_BENCH = _HERE.parent / "bench_seq"
if str(_BENCH) not in sys.path:                     # `fast_scan` 在 bench_seq 里
    sys.path.insert(0, str(_BENCH))

from fast_scan import linear_scan                   # noqa: E402


# --------------------------------------------------------------------------- #
def scan_ring(Wh: torch.Tensor, xs: torch.Tensor, h0: torch.Tensor | None = None,
              L: int = 16) -> torch.Tensor:
    """`h_t = Wh h_{t-1} + xs_t`，初值 `h_{-1} = h0`。`xs:(B,T,K)` → `h:(B,T,K)`。"""
    z = linear_scan(Wh, xs)                             # 零初态解（h_{-1}=0）
    if h0 is None:
        return z
    B, T, K = xs.shape
    L = min(L, T)

    c = []
    cur = h0
    for _ in range(L):
        cur = cur @ Wh.T                                # Wh^{l+1} h0，l=0..L-1
        c.append(cur)
    c = torch.stack(c, 1)                               # (B,L,K)

    WhL = torch.linalg.matrix_power(Wh, L)              # Wh^L
    out = z
    Q = None                                            # Wh^{bL}，None 表示 b=0
    for b0 in range(0, T, L):
        n = min(L, T - b0)
        blk = c[:, :n] if Q is None else c[:, :n] @ Q.T
        out[:, b0: b0 + n] = out[:, b0: b0 + n] + blk
        Q = WhL if Q is None else WhL @ Q
    return out


def z_pass(pre: torch.Tensor, WhzT: torch.Tensor, bz: torch.Tensor,
           z0: torch.Tensor | None = None) -> torch.Tensor:
    """`z_t = tanh(addmm(bz, z_{t-1}, WhzT) + pre_t)`，初值 `z0`（默认零）。"""
    B, T, q = pre.shape
    z = torch.zeros(B, q, device=pre.device, dtype=pre.dtype) if z0 is None else z0
    out = []
    for t in range(T):
        z = torch.tanh(torch.addmm(bz, z, WhzT) + pre[:, t])
        out.append(z)
    return torch.stack(out, 1)


# --------------------------------------------------------------------------- #
def forward_stateful(m, x: torch.Tensor, state=None, A=None):
    """`x:(B,T,d)` 原始输入 + `state=(h0,z0)` → `(logits, (h_T, z_T))`。

    只支持 `trnn_calc` 家族且 `act='none'`（环是纯线性）。别的档会 raise，
    不要静默改成"悄悄清零" —— 那样实验就没意义了。
    """
    if getattr(m, "act_name", "none") != "none":
        raise ValueError(f"{m.kind} 的环带非线性，闭式扫描不成立，不能做状态化前向")
    if getattr(m, "bidir", False):
        raise ValueError("双向档不能做状态化前向（倒着那一遍没有起点状态）")

    A = m.A_() if A is None else A
    k2 = m.k * 2
    xs = x @ (m.Wx.weight.T @ A[:, k2:].T) + m.b
    h0, z0 = state if state is not None else (None, None)
    h = scan_ring(m.ring_matrix(A), xs, h0)
    pre = h @ m.Wsh.weight.T.contiguous()
    z = z_pass(pre, m.Whz.weight.T.contiguous(), m.Wsh.bias, z0)
    feat = torch.cat([h, z], -1)
    return m.out(feat), (h[:, -1], z[:, -1])


def forward_via_rnn_h0(m, x, state=None, A=None):
    """基线用：`VanillaRNN` 本来就吃 `h0`，只要把末尾状态接回来。"""
    h0, _ = state if state is not None else (None, None)
    logits, hs = m(x, h0)
    return logits, (hs[:, -1], None)


# --------------------------------------------------------------------------- #
def pick_forward(m):
    """按模型能力选前向：有 `step` 的走状态化，`rnn` 走 h0，其余不支持。"""
    if hasattr(m, "step") and hasattr(m, "ring_matrix"):
        return forward_stateful
    if m.kind == "rnn":
        return forward_via_rnn_h0
    return None


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT / "bench_seq"))
    from models import TRNN_Calc32                                   # noqa: E402

    V, H, N2, B, T = 65, 64, 16, 3, 37
    torch.manual_seed(0)
    m = TRNN_Calc32(V, H, V, n2=N2, in_mode="linear").eval()
    x = torch.nn.functional.one_hot(torch.randint(0, V, (B, T)), V).float()
    h0 = torch.randn(B, H) * 0.7
    z0 = torch.randn(B, 32) * 0.7

    with torch.no_grad():
        ref = []
        state = (h0, z0)
        A = m.A_()
        for t in range(T):                                   # 逐步（真值）
            lg, state = m.step(x[:, t], state, A)
            ref.append(lg)
        ref = torch.stack(ref, 1)
        got, (hT, zT) = forward_stateful(m, x, (h0, z0))

    d = (ref - got).abs().max().item()
    dh = (hT - state[0]).abs().max().item()
    dz = (zT - state[1]).abs().max().item()
    print(f"logits max|Δ| = {d:.3e}   h_T max|Δ| = {dh:.3e}   z_T max|Δ| = {dz:.3e}")
    assert max(d, dh, dz) < 1e-5, "状态化前向与逐步实现不等价"
    print("OK")
