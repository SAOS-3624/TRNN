#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ring.py —— **记忆环**（独立模块）。

    m_t = A[:, :2k] · Pm · m_{t-1}  +  A[:, 2k:] · (Wx · x_t)  +  b

它只回答一个问题：**状态怎么随时间走**。它不知道读出、不知道计算支路、不知道任务，
所以"换个环"（换低通、换正交参数化、换成别的线性递推、换成流式）只需要换这一个对象，
不用碰模型别的地方。

## 为什么是"纯线性 + 正交 × 固定低通"

  - 正交 ⇒ `‖A‖ = 1`，状态不放大也不衰减 ⇒ 长程记忆不掉；
  - 固定低通 `Pm` ⇒ 保留哪些频点是**先验**，不学 ⇒ 环本身没有"注意力"也没有门；
  - 纯线性 ⇒ **可逆**：`A⁻¹` 一步倒回去，连牛顿迭代都不用。

## 三个接口

  - `plan()`   一次 forward 只解一次 `A`，返回 `RingPlan`（含 `Wh` 与驱动矩阵）；
  - `scan(xs)` 整段闭式扫描（等价变换，误差 ~1e-6，比逐步快 4~10 倍）；
  - `step(h, x)` 单步（流式 / 逐帧用）。

参数**不归这个对象所有**：`P` / `Pm` / `Wx` / `b` 仍然注册在模型上（`state_dict` 的键不变），
这里只持有引用 + 全部数学。这样"解耦"和"不破坏已有权重"两件事同时成立。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from fast_scan import linear_scan


@dataclass
class RingPlan:
    """一次 forward 的"已解好"的环：`A` 只解一次，`Wh`/驱动矩阵都从它派生。"""

    A: torch.Tensor          # (K,K) 正交
    Wh: torch.Tensor         # (K,K) 状态转移 = A[:, :2k] @ Pm
    W: torch.Tensor          # (d,K) 输入驱动 = Wx.weight.T @ A[:, 2k:].T
    b: torch.Tensor          # (K,)
    k: int

    def drive(self, x: torch.Tensor) -> torch.Tensor:
        """`(B,T,d)` → `(B,T,K)`，每帧的驱动（bias 已加好）。"""
        return x @ self.W + self.b

    def scan(self, xs: torch.Tensor) -> torch.Tensor:
        """整段状态（闭式扫描）。"""
        return linear_scan(self.Wh, xs)

    def step(self, h: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        """单步：`h` `(B,K)`、`x_t` `(B,d)` → 新 `h`。流式推理用这个。"""
        return h @ self.Wh.T + x_t @ self.W + self.b

    def export(self) -> dict:
        """部署导出：JS 侧只需要这三个矩阵（`A`/`Pm`/`Wx` 已经乘好）。"""
        return {"Wh": self.Wh.tolist(), "Wx": self.W.T.tolist(), "b": self.b.tolist()}


class MemoryRing:
    """记忆环。参数由外部持有（见模块头），这里只有数学。

    ⚠️ **只存模块引用，不存张量引用**：`nn.Module.to()/.cuda()/.double()` 会**换掉**
    buffer/parameter 的对象（`self._buffers[k] = fn(buf)`），构造时抓下来的引用会变成
    旧设备/旧精度的死张量。所以每次 `plan()` 现取。
    """

    def __init__(self, owner, k: int, n2: int,
                 A_fn: Callable[[], torch.Tensor], free_h: bool = False):
        self.owner = owner
        self.k, self.n2 = int(k), int(n2)
        self._A = A_fn
        self.free_h = bool(free_h)

    @property
    def K(self) -> int:
        return int(self.owner.H)

    def plan(self) -> RingPlan:
        A = self._A()
        Pm, Wx, b = self.owner.Pm, self.owner.Wx, self.owner.b
        if self.free_h:                       # 自由 H：整块 A 都给状态（调试/对照用）
            return RingPlan(A=A, Wh=A, W=Wx.weight.T, b=b, k=self.k)
        Wh = A[:, : 2 * self.k] @ Pm
        W = Wx.weight.T @ A[:, 2 * self.k:].T
        return RingPlan(A=A, Wh=Wh, W=W, b=b, k=self.k)

    # ---- 便捷入口（内部都会走 plan）----
    def scan(self, x: torch.Tensor) -> torch.Tensor:
        p = self.plan()
        return p.scan(p.drive(x))

    def step(self, h: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        return self.plan().step(h, x_t)
