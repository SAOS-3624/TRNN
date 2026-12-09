#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_iso.py —— 用户那个「逐元素单调单射 φ」的四条硬门。

    1. 初值是恒等：`trnn_iso` 初始时逐位等于同参数的纯线性模型（它是纯增量）
    2. **单调**：任意 x1 < x2 ⇒ φ(x1) < φ(x2)（含平方项、且 c 拉到上限）
    3. **导数有正下界**：在定义域 [-R, R] 内 φ' ≥ a/2 > 0
    4. **可反推**：φ⁻¹(φ(x)) ≈ x（牛顿迭代），这是"可逆"能被验证的那一半

跑法：
    cd trnn/bench_seq && D:/asr-local/.venv/Scripts/python.exe -m unittest tests.test_iso -v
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

import models as _models  # noqa: E402
from models import build  # noqa: E402

D, H, C, N2 = 12, 64, 1, 8


class slow_path:
    """在逐步实现下跑一段。

    `fast_scan.py` 的闭式扫描是**等价变换但舍入顺序不同**（实测 6e-7），所以凡是断言
    "逐位一致"的门必须在逐步实现下跑；快路径本身由 `TestFastPath` 单独对拍。
    """

    def __enter__(self):
        self.old = _models._FAST
        _models._FAST = False
        return self

    def __exit__(self, *a):
        _models._FAST = self.old


def reset():
    torch.manual_seed(1234)


class TestIdentityInit(unittest.TestCase):
    """初值必须是恒等 —— 否则"加了非线性"这件事会混进"换了初始化"的效应。"""

    def test_bit_identical_to_linear(self):
        x = torch.randn(4, 23, D)
        with slow_path():                                     # 逐位断言 ⇒ 必须逐步实现
            reset()
            a = build("trnn_expm", D, H, C, seed=3, n2=N2)   # 纯线性，expm
            reset()
            b = build("trnn_iso", D, H, C, seed=3, n2=N2)     # 加 φ
            err = float((a(x)[0] - b(x)[0]).abs().max())
        self.assertEqual(err, 0.0, msg=f"初值不逐位一致：{err:.3e}")

    def test_phi_is_identity(self):
        reset()
        m = build("trnn_iso2", D, H, C, seed=0, n2=N2)
        x = torch.linspace(-3, 3, 61)
        err = float((m._phi(x) - x).abs().max())
        self.assertLess(err, 1e-3, msg=f"φ(x) 与 x 差 {err:.2e}")


class TestMonotone(unittest.TestCase):
    """**单射的唯一可验证判据就是单调**。平方项拉到上限也要单调。"""

    def _check(self, kind, c_mult=1.0):
        reset()
        m = build(kind, D, H, C, seed=0, n2=N2)
        # 把 b 拉大、c 拉到上限，往最坏情况推
        with torch.no_grad():
            m.a_raw.fill_(0.5)
            m.b_raw.fill_(1.5)
            if m.c_raw is not None:
                m.c_raw.fill_(c_mult * 3.0)          # tanh(3)≈0.995 ⇒ 接近上限
        x = torch.linspace(-4, 4, 2001)
        y = m._phi(x)
        self.assertTrue(bool((y[1:] > y[:-1]).all()),
                        msg=f"{kind} 在 [-4,4] 上出现非单调")
        return m

    def test_iso_no_sq(self):
        self._check("trnn_iso")

    def test_iso2_with_sq(self):
        m = self._check("trnn_iso2")
        st = m.phi_stats()
        self.assertGreater(st["grad_min"], 0.0, msg=f"导数出现非正：{st}")


class TestGradBound(unittest.TestCase):
    def test_grad_min_positive(self):
        for kind in ("trnn_iso", "trnn_iso2"):
            reset()
            m = build(kind, D, H, C, seed=0, n2=N2)
            with torch.no_grad():
                m.a_raw.fill_(0.5)
                m.b_raw.fill_(1.0)
                if m.c_raw is not None:
                    m.c_raw.fill_(3.0)
            st = m.phi_stats()
            self.assertGreater(st["grad_min"], 0.0, msg=f"{kind}: {st}")

    def test_grad_bound_is_a_over_2(self):
        """理论下界 a/2：c 顶到上限时，区间内的最小导数不应低于 a/2 的九成。"""
        reset()
        m = build("trnn_iso2", D, H, C, seed=0, n2=N2)
        with torch.no_grad():
            m.a_raw.fill_(0.5)
            m.c_raw.fill_(50.0)                     # tanh 饱和 ⇒ c ≈ a/(4R)，即上限
        st = m.phi_stats()
        self.assertGreaterEqual(st["grad_min"], 0.9 * st["a"] / 2, msg=f"{st}")


class TestInvertible(unittest.TestCase):
    def test_roundtrip(self):
        for kind in ("trnn_iso", "trnn_iso2"):
            reset()
            m = build(kind, D, H, C, seed=0, n2=N2)
            with torch.no_grad():
                m.b_raw.fill_(1.0)
                if m.c_raw is not None:
                    m.c_raw.fill_(2.0)
            x = torch.linspace(-3.5, 3.5, 501)
            xr = m.phi_inv(m._phi(x))
            err = float((xr - x).abs().max())
            self.assertLess(err, 1e-4, msg=f"{kind} 往返误差 {err:.2e}")

    def test_inv_outside_range_still_ok(self):
        """定义域外（|x|>R）牛顿也能收敛 —— 只是导数下界不再保证。"""
        reset()
        m = build("trnn_iso", D, H, C, seed=0, n2=N2)
        x = torch.linspace(-8, 8, 301)
        err = float((m.phi_inv(m._phi(x)) - x).abs().max())
        self.assertLess(err, 1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestFastPath(unittest.TestCase):
    """快路径（`fast_scan.py`）必须和逐步实现**等价**：只差浮点，不差语义。"""

    def test_fast_matches_slow(self):
        for kind in ("trnn", "trnn_calc32"):
            reset()
            m = build(kind, D, H, C, seed=0, n2=N2)
            x = torch.randn(2, 240, D)
            with slow_path():
                slow = m(x)[0]
            fast = m(x)[0]
            err = float((slow - fast).abs().max())
            self.assertLess(err, 1e-5, msg=f"{kind}: 快慢路径差 {err:.3e}（> 1e-5）")
