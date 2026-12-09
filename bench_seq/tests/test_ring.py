#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_ring.py —— 记忆环（`ring.py`）自己的门。

环是**可逆性**的载体，所以它的门必须独立于任何模型：
  1. `A` 正交（`AᵀA = I`），`Pm` 行正交 ⇒ `‖Wh‖ ≤ 1`，长程不放大不衰减
  2. 闭式扫描 == 逐步递推（等价变换，差只在浮点）
  3. **可逆**：给定 `h_T` 与输入序列，能一步倒回 `h_0`（纯线性，不需要牛顿）
  4. 导出（`Wh` / `Wx` / `b`）后用它重算，与环内逐步结果一致

跑法：cd trnn/bench_seq && python -m unittest tests.test_ring -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from models import build                                      # noqa: E402
from ring import MemoryRing                                   # noqa: E402

D, H, C, N2 = 12, 64, 1, 8


class TestRing(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        self.m = build("trnn", D, H, C, seed=3, n2=N2)
        self.plan = self.m.ring.plan()

    def test_A_orthogonal(self):
        A = self.plan.A
        err = float((A.T @ A - torch.eye(A.shape[0])).abs().max())
        self.assertLess(err, 1e-4, msg=f"A 不正交：{err:.2e}")

    def test_Pm_row_orthogonal(self):
        Pm = self.m.Pm
        err = float((Pm @ Pm.T - torch.eye(Pm.shape[0])).abs().max())
        self.assertLess(err, 1e-4, msg=f"Pm 行不正交：{err:.2e}")

    def test_scan_equals_step(self):
        x = torch.randn(2, 96, D)
        xs = self.plan.drive(x)
        scan = self.plan.scan(xs)
        h = torch.zeros(2, H)
        ref = []
        for t in range(xs.shape[1]):
            h = self.plan.step(h, x[:, t])
            ref.append(h)
        ref = torch.stack(ref, 1)
        err = float((scan - ref).abs().max())
        self.assertLess(err, 1e-4, msg=f"闭式扫描与逐步不一致：{err:.2e}")

    def test_rank_is_2k(self):
        """**环是窄通道**：`Wh` 的秩只有 `2k`（不是 K）。

        `Pm` 是 `(2k, K)` 的低通 ⇒ 每步把 K 维状态压到 2k 维再旋回去，
        剩下 `K−2k = 2n` 维**永久丢失**。这是"可逆"这件事的边界：
        手稿里写的是「有限可逆」，不是「精确可逆」。
        """
        Wh = self.plan.Wh
        rank = int(torch.linalg.matrix_rank(Wh))
        self.assertEqual(rank, 2 * self.m.k,
                         msg=f"rank(Wh)={rank}，期望 2k={2 * self.m.k}")

    def test_rewind_recovers_up_to_nullspace(self):
        """倒带：给 `h_T` 与全部输入，用伪逆逐步倒回 `h_0`。

        期望值不是 0 —— 丢掉的 `2n` 维（`Wh` 的零空间）**找不回来**，
        所以只能要求"相对误差很小"。这条门的作用是：**别把可逆说过头**。
        """
        x = torch.randn(2, 40, D)
        Wh, W, b = self.plan.Wh, self.plan.W, self.plan.b
        h = torch.zeros(2, H)
        for t in range(x.shape[1]):
            h = h @ Wh.T + x[:, t] @ W + b
        hT = h.clone()
        pinv = torch.linalg.pinv(Wh)
        for t in reversed(range(x.shape[1])):
            h = (h - x[:, t] @ W - b) @ pinv.T
        rel = float(h.abs().max() / hT.norm())
        self.assertLess(rel, 0.05, msg=f"倒带相对残差 {rel:.3f}（> 5%）")

    def test_export_roundtrip(self):
        """导出的三个矩阵必须能独立复现环（JS 侧只拿得到这三个）。"""
        ex = self.plan.export()
        Wh = torch.tensor(ex["Wh"])
        W = torch.tensor(ex["Wx"]).T          # 导出是 (K,d)
        b = torch.tensor(ex["b"])
        x = torch.randn(2, 20, D)
        h = torch.zeros(2, H)
        ref = []
        for t in range(x.shape[1]):
            h = h @ Wh.T + x[:, t] @ W + b
            ref.append(h)
        ref = torch.stack(ref, 1)
        got = self.plan.scan(self.plan.drive(x))
        err = float((ref - got).abs().max())
        self.assertLess(err, 1e-4, msg=f"导出权重复现不出来：{err:.2e}")


if __name__ == "__main__":
    unittest.main()
