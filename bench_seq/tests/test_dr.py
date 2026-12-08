#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_dr.py —— `A = D·R` 的五条硬性不变量。**改完任何一处先跑这个。**

    1. `λ=0` 时逐位等于纯正交（不许偷偷改变旧行为）
    2. 可逆：`σ_min(A) > 0`、`A·A⁻¹ = I`（这是**唯一**的真实要求）
    3. `cond(A) ≤ e^λ`：`λ` 是"允许多少遗忘"的硬上界，不能只是个装饰
    4. `λ>0` 时确实**不是正交阵**（否则这个改动等于没做）
    5. 梯度能流到 `s`，而且 64 个 `d_i` 会分叉（否则"衰减谱"是假的）

跑法：
    cd trnn/bench_seq && D:/asr-local/.venv/Scripts/python.exe -m unittest tests.test_dr -v
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import build  # noqa: E402

D, H, C, N2 = 10, 64, 11, 8


def make(kind, lam=0.0, seed=3):
    torch.manual_seed(1234)
    return build(kind, D, H, C, seed=seed, n2=N2, dr_lam=lam)


class TestZeroLambdaIsOldBehaviour(unittest.TestCase):
    """`λ=0` 必须逐位等于纯正交 —— 这是"没搞坏旧模型"的唯一证据。"""

    def test_bit_identical(self):
        torch.manual_seed(0)
        x = torch.randn(4, 23, D)
        a = make("trnn")
        b = make("trnn_dr", lam=0.0)
        oa, ha = a(x)
        ob, hb = b(x)
        self.assertEqual(float((oa - ob).abs().max()), 0.0)
        self.assertEqual(float((ha - hb).abs().max()), 0.0)

    def test_no_extra_param(self):
        self.assertFalse(hasattr(make("trnn_dr", lam=0.0), "s")
                         and make("trnn_dr", lam=0.0).s is not None)
        self.assertIsNotNone(make("trnn_dr", lam=2.0).s)


class TestInvertible(unittest.TestCase):
    """**唯一的真实要求**：A 可逆。"""

    def test_sigma_min_positive(self):
        for lam in (0.5, 2.0, 4.0, 8.0):
            A = make("trnn_dr", lam=lam).A_().detach()
            self.assertGreater(float(torch.linalg.svdvals(A).min()), 0.0,
                               msg=f"λ={lam} 出现奇异方向")

    def test_inverse_is_identity(self):
        A = make("trnn_dr", lam=4.0).A_().detach()
        err = float((A @ torch.linalg.inv(A) - torch.eye(H)).abs().max())
        self.assertLess(err, 1e-4, msg=f"A·A⁻¹ 偏差 {err:.2e}")

    def test_inv_gain_bounded(self):
        """回溯误差放大上界 `‖A⁻¹‖ ≤ e^λ` —— 这是取代 'cond≡1' 的那条安全绳。"""
        for lam in (1.0, 2.0, 4.0):
            m = make("trnn_dr", lam=lam)
            g = m.spectrum()["inv_gain"]
            self.assertLessEqual(g, math.exp(lam) * 1.001,
                                 msg=f"λ={lam}: ‖A⁻¹‖={g:.3f} 超过 e^λ={math.exp(lam):.3f}")


class TestNotOrthogonal(unittest.TestCase):
    def test_orthogonality_is_broken(self):
        for lam in (2.0, 4.0):
            self.assertGreater(make("trnn_dr", lam=lam).spectrum()["orth_err"], 0.05,
                               msg=f"λ={lam} 竟然还是正交阵")

    def test_d_in_range(self):
        for lam in (2.0, 4.0):
            m = make("trnn_dr", lam=lam)
            sp = m.spectrum()
            self.assertGreaterEqual(sp["d_min"], math.exp(-lam) - 1e-6)
            self.assertLessEqual(sp["d_max"], 1.0 + 1e-6)

    def test_cond_bounded_by_exp_lambda(self):
        """随机扰动 s 之后 cond 仍受 e^λ 约束（不只是初值那一点）。"""
        for lam in (2.0, 4.0):
            m = make("trnn_dr", lam=lam)
            torch.manual_seed(7)
            m.s.data = torch.randn(H) * 3.0              # 把 σ(s) 铺满 (0,1)
            self.assertLessEqual(m.spectrum()["cond_A"], math.exp(lam) * 1.001)


class TestGain(unittest.TestCase):
    """可学增益 `g`：初值 1 时逐位不变；能长大；能把 parity 救回来（见 docs §10）。"""

    def test_gain_one_is_bit_identical(self):
        x = torch.randn(4, 23, D)
        torch.manual_seed(1234)
        a = build("trnn_tanh", D, H, C, seed=3, n2=N2)      # 无 gain
        torch.manual_seed(1234)                             # 两次 build 的 Wx/out 初值必须相同
        b = build("trnn_gain", D, H, C, seed=3, n2=N2)
        err = float((a(x)[0] - b(x)[0]).abs().max())
        self.assertEqual(err, 0.0, msg=f"g=1 竟不逐位一致：{err:.2e}")

    def test_gain_is_one_param(self):
        self.assertEqual(make("trnn_gain").n_params(), make("trnn_tanh").n_params() + 1)

    def test_gain_gets_gradient(self):
        """g 必须在优化器里、且梯度非零 —— 否则"可学增益"是摆设。"""
        torch.manual_seed(0)
        m = build("trnn_gain", D, H, C, seed=3, n2=N2)
        self.assertIn(id(m.log_gain), {id(p) for p in m.parameters()})
        o, _ = m(torch.randn(4, 23, D))
        o.pow(2).mean().backward()
        self.assertIsNotNone(m.log_gain.grad)
        self.assertGreater(abs(float(m.log_gain.grad)), 0.0)


class TestSpectrumIsReal(unittest.TestCase):
    """衰减谱必须真的分叉，否则 `D` 就退化成"整体乘个常数"。"""

    def test_gradient_reaches_s(self):
        m = make("trnn_dr", lam=2.0)
        x = torch.randn(4, 23, D)
        o, _ = m(x)
        o.pow(2).mean().backward()
        self.assertIsNotNone(m.s.grad)
        self.assertGreater(float(m.s.grad.abs().max()), 0.0)

    def test_symmetry_breaks_after_step(self):
        m = make("trnn_dr", lam=4.0)
        x = torch.randn(4, 23, D)
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        for _ in range(30):
            o, _ = m(x)
            loss = o.pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        d = torch.exp(-m.dr_lam * torch.sigmoid(m.s.detach()))
        self.assertGreater(float(d.max() - d.min()), 1e-3,
                           msg="30 步后 d 仍然全相等 ⇒ D 没在学")


if __name__ == "__main__":
    unittest.main(verbosity=2)
