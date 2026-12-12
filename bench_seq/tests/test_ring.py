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
        """`Pm` 的行应当正交归一，**但 DC 行是恒零的**（已知的 1 维浪费）。

        `include_dc=True` 时取到 `c_0` 这个频点，它的虚部恒为 0 ⇒ 那半行是零向量，
        白占 1 个槽位（2k 里少 1 维有效）。这是**已知代价**，不是 bug：
        要修得改 `dft_lowpass` 的取点方式，但那会让之前所有数字失效（需整轮重跑）。

        所以这里断言的是**真实行为**：非零行必须正交归一，且恰好 1 行是零。
        """
        Pm = self.m.Pm
        norms = Pm.norm(dim=1)
        dead = (norms < 1e-8)
        expect_dead = 1 if self.m.include_dc else 0
        self.assertEqual(int(dead.sum()), expect_dead,
                         msg=f"零行数 {int(dead.sum())}，期望 {expect_dead}")
        live = Pm[~dead]
        err = float((live @ live.T - torch.eye(live.shape[0])).abs().max())
        self.assertLess(err, 1e-4, msg=f"Pm 非零行不正交：{err:.2e}")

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
        # `include_dc=True` 时 Pm 有一行恒零 ⇒ 有效秩是 2k−1（见 test_Pm_row_orthogonal）
        expect = 2 * self.m.k - (1 if self.m.include_dc else 0)
        self.assertEqual(rank, expect,
                         msg=f"rank(Wh)={rank}，期望 {expect}（=2k−DC 死行）")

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
