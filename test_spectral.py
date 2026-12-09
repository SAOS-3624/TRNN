#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_spectral.py —— `spectral.py` 的硬门单测（纯数值，不训练）。

    python -m unittest test_spectral -v

14 项全绿才准用。里面钉住的三条是**踩过坑才有的**：
  ① 批量 decode 不能跨样本串位（`C[..., S] = ...` 在 S 为 (B,m) 时会串位）；
  ② ST top-k 前向必须**不衰减**（软门 <1 等价衰减，记忆半衰会塌）；
  ③ `energy` 档的 `w` 无梯度、`learned` 档初值下 `ρ` 无梯度 —— 都是设计使然，
     不是 bug，但要钉住，否则以后有人"修"它。
"""
from __future__ import annotations

import math
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spectral import (SpectralBranch, interior_bins, rule_to_bins,      # noqa: E402
                      st_topk_mask, RULES)

SCORES = ("energy", "learned", "hybrid")


class TestParseval(unittest.TestCase):
    """编解码必须是收缩投影：‖v−v̂‖/‖v‖ = sqrt(1−keep)。"""

    def test_contraction_matches_keep_ratio(self):
        for sc in SCORES:
            with self.subTest(score=sc):
                torch.manual_seed(0)
                br = SpectralBranch(32, 8, score=sc)
                v = torch.randn(6, 32)
                S = br.selected(v)
                back = br.decode(br.encode(v), S)
                r = float((v - back).norm() / v.norm())
                keep = float(br.keep_ratio(v).mean())
                self.assertLessEqual(r, 1.0 + 1e-6, "投影必须收缩")
                self.assertAlmostEqual(r, math.sqrt(max(0.0, 1 - keep)), delta=0.03)

    def test_output_dim_is_fixed(self):
        """输出维数恒等于 out_dim（维度闭环靠它，A 的形状才不变）。"""
        for out_dim in (8, 16, 56):
            br = SpectralBranch(64, out_dim, score="hybrid")
            self.assertEqual(br.encode(torch.randn(3, 64)).shape[-1], out_dim)


class TestStraightThrough(unittest.TestCase):
    """ST top-k：前向硬取点（不衰减），反向梯度可穿过。

    ⚠️ 默认 `rule="comb"`，此时选点走**规则**打分（`w_rule`），频点打分器 `w` 不参与。
    所以凡是断言 `w` / 频点 mask 的测试都要显式 `rule="free"`。
    """

    def test_selected_mask_is_exactly_one(self):
        """🔴 选中处 mask 恒为 1 —— 软门 <1 会等价于衰减，记忆半衰会塌（探针 3）。"""
        br = SpectralBranch(32, 8, score="energy", rule="free")
        _, mask, m_hard, _ = br._select(torch.randn(2, 32))
        for row in mask:
            sel = row[row.detach() > 0.5]
            self.assertEqual(len(sel), m_hard)
            for x in sel:
                self.assertAlmostEqual(float(x), 1.0, places=6)

    def test_rule_mask_is_exactly_one(self):
        """规则模式下 mask 同样恒为 1（规则覆盖的频点不被缩小）。"""
        for rule in ("band", "comb"):
            with self.subTest(rule=rule):
                br = SpectralBranch(32, 10, score="hybrid", rule=rule)
                _, mask, m_hard, _ = br._select(torch.randn(2, 32))
                for row in mask:
                    sel = row[row.detach() > 0.5]
                    self.assertEqual(len(sel), m_hard)
                    for x in sel:
                        self.assertAlmostEqual(float(x), 1.0, places=6)

    def test_gradient_reaches_scorer(self):
        """`rule='free'` 时频点打分器 `w` 必须有梯度。"""
        for sc in ("learned", "hybrid"):
            with self.subTest(score=sc):
                br = SpectralBranch(64, 56, score=sc, rule="free")
                br.encode(torch.randn(4, 64)).pow(2).sum().backward()
                self.assertIsNotNone(br.w.grad)
                self.assertGreater(float(br.w.grad.abs().sum()), 0.0)

    def test_energy_scorer_has_no_gradient_by_design(self):
        """🔴 `energy` 档的 `w` 不参与打分 ⇒ 无梯度。这是设计，不是 bug。"""
        br = SpectralBranch(64, 56, score="energy", rule="free")
        br.encode(torch.randn(4, 64)).pow(2).sum().backward()
        self.assertTrue(br.w.grad is None or float(br.w.grad.abs().sum()) == 0.0)

    def test_rho_gradient_direction(self):
        """重建误差对 ρ 的梯度必须为负 ⇒ 「多留频点能降误差」这个方向是对的。"""
        br = SpectralBranch(32, 16, score="energy", rule="free")
        v = torch.randn(8, 32)
        S = br.selected(v)
        ((v - br.decode(br.encode(v), S)) ** 2).sum().backward()
        self.assertLess(float(br.rho_raw.grad), 0.0)

    def test_learned_rho_has_no_gradient_at_init(self):
        """🔴 `learned` 档初值 w≡0 ⇒ 所有频点同分 ⇒ 排序无差别 ⇒ ρ 无梯度信号。
        训练中 w 一旦分开，ρ 就有梯度了（`hybrid` 档一开始就有）。"""
        br = SpectralBranch(64, 56, score="learned", rule="free")
        br.encode(torch.randn(4, 64)).pow(2).sum().backward()
        g = br.rho_raw.grad
        self.assertTrue(g is None or abs(float(g)) < 1e-12)

    def test_hybrid_rho_has_gradient(self):
        br = SpectralBranch(64, 56, score="hybrid", rule="free")
        br.encode(torch.randn(4, 64)).pow(2).sum().backward()
        self.assertGreater(abs(float(br.rho_raw.grad)), 0.0)

    def test_rule_rho_has_gradient(self):
        """规则模式下 ρ 也必须有梯度（阈值按 ρ 插值这条路径不能断）。"""
        for rule in ("band", "comb"):
            with self.subTest(rule=rule):
                br = SpectralBranch(32, 10, score="hybrid", rule=rule)
                br.encode(torch.randn(4, 32)).pow(2).sum().backward()
                self.assertIsNotNone(br.rho_raw.grad)


class TestBudget(unittest.TestCase):
    """预算 ρ 与槽位口径。"""

    def test_rho_upper_bound(self):
        for rmax in (0.3, 0.5, 1.0):
            br = SpectralBranch(64, 56, score="hybrid", rho_max=rmax)
            self.assertLessEqual(float(br.rho()), rmax + 1e-6)

    def test_rho_max_rejects_bad_values(self):
        for bad in (0.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                SpectralBranch(64, 56, rho_max=bad)

    def test_slots_can_exceed_candidates(self):
        """槽位多于候选频点时，M_eff 夹到候选数（多出的槽恒为 0）。"""
        br = SpectralBranch(8, 8, score="hybrid", rule="free")   # N=8 ⇒ 4 个候选（含 DC）
        self.assertEqual(len(br.cand), 4)
        self.assertLessEqual(br.budget()[1], 4)
        self.assertEqual(br.encode(torch.randn(2, 8)).shape[-1], 8)

    def test_m_eff_within_bounds(self):
        br = SpectralBranch(64, 56, score="hybrid")
        _, m = br.budget()
        self.assertGreaterEqual(m, 1)
        self.assertLessEqual(m, min(br.M_max, len(br.cand)))


class TestDecodeNoCrossTalk(unittest.TestCase):
    """🔴 批量 decode 不能跨样本串位。"""

    def test_batch_equals_per_sample(self):
        """`C[..., S] = ...` 在 S 为 (B,m) 时会让 PyTorch 跨样本串位
        （实测 ‖v−v̂‖/‖v‖ 从 0.68 变成 1.06）。必须逐样本一致。"""
        torch.manual_seed(0)
        br = SpectralBranch(32, 8, score="energy")
        v = torch.randn(5, 32)
        S = br.selected(v)
        batched = br.decode(br.encode(v), S)
        single = torch.stack([br.decode(br.encode(v[i:i + 1]), S[i:i + 1])[0]
                              for i in range(5)])
        self.assertLess(float((batched - single).abs().max()), 1e-6)


class TestEndpoints(unittest.TestCase):
    """端点：bin 0 默认**要**（直流），bin L/2 不要。"""

    def test_dc_included_by_default(self):
        """🔴 2026-12-09 修正上一轮的过度收紧：含 bin 0 的代价只是 rank 少 1
        （`Im c_0 ≡ 0` ⇒ 那两行线性相关），而 `A` 的那一列被乘 0 ⇒ 无害。
        收益巨大：带直流偏置的信号 R² 从 −115 变成 +0.22。"""
        br = SpectralBranch(32, 10, score="hybrid")
        self.assertTrue(br.include_dc)
        self.assertEqual(int(br.cand[0]), 0)

    def test_dc_excluded_when_asked(self):
        br = SpectralBranch(32, 10, score="hybrid", include_dc=False)
        self.assertFalse(br.include_dc)
        self.assertEqual(int(br.cand[0]), 1)

    def test_nyquist_always_excluded(self):
        for inc in (True, False):
            br = SpectralBranch(32, 10, score="hybrid", include_dc=inc)
            self.assertLess(int(br.cand[-1]), 32 // 2)

    def test_dc_matters_for_biased_signals(self):
        """带直流偏置的信号：不含 bin 0 ⇒ R² 深度为负；含 ⇒ 正常。"""
        torch.manual_seed(0)
        v = 3.0 + 0.3 * torch.randn(16, 32)
        r2_no = float(SpectralBranch(32, 10, rule="comb", include_dc=False).r2(v).mean())
        r2_yes = float(SpectralBranch(32, 10, rule="comb", include_dc=True).r2(v).mean())
        self.assertLess(r2_no, -10.0, "不含 bin 0 应该完全还原不了直流")
        self.assertGreater(r2_yes, 0.0, "含 bin 0 应该能还原")

    def test_interior_bins_helper(self):
        self.assertEqual(interior_bins(8).tolist(), [1, 2, 3])
        self.assertEqual(interior_bins(8, include_dc=True).tolist(), [0, 1, 2, 3])
        self.assertEqual(interior_bins(16).tolist(), list(range(1, 8)))


class TestRules(unittest.TestCase):
    """🔴 规律取点：规则写进槽位 ⇒ 解码端自解释，不需要侧信道。"""

    def test_decode_without_side_info(self):
        """`rule != 'free'` 时 `decode` **不传 S** 也能重建（规则在槽里）。"""
        for rule in ("band", "comb"):
            with self.subTest(rule=rule):
                torch.manual_seed(0)
                br = SpectralBranch(32, 10, score="hybrid", rule=rule)
                v = torch.randn(4, 32)
                back = br.decode(br.encode(v))              # ← 不传 S
                self.assertEqual(back.shape, v.shape)
                self.assertTrue(torch.isfinite(back).all())

    def test_free_requires_side_info(self):
        """`rule='free'` 必须传 S，否则报错。"""
        br = SpectralBranch(32, 8, score="hybrid", rule="free")
        v = torch.randn(4, 32)
        with self.assertRaises(ValueError):
            br.decode(br.encode(v))
        back = br.decode(br.encode(v), br.selected(v))
        self.assertEqual(back.shape, v.shape)

    def test_rule_slot_count(self):
        self.assertEqual(SpectralBranch(32, 10, rule="free").n_rule, 0)
        self.assertEqual(SpectralBranch(32, 10, rule="band").n_rule, 1)
        self.assertEqual(SpectralBranch(32, 10, rule="comb").n_rule, 2)

    def test_rule_slots_take_data_slots(self):
        """规则槽占位置 ⇒ 数据槽变少（`M_max` 相应减少）。"""
        for rule, n in (("free", 0), ("band", 1), ("comb", 2)):
            br = SpectralBranch(32, 10, rule=rule)
            self.assertEqual(br.M_max, (10 - n) // 2)

    def test_rule_candidates_are_valid(self):
        """每条规则都必须落在候选频点范围内、且不重复。"""
        for rule in ("band", "comb"):
            br = SpectralBranch(32, 10, rule=rule)
            lo, hi = int(br.cand[0]), int(br.cand[-1])
            for a in br._rules:
                bins = rule_to_bins(rule, a, br.M_max)
                self.assertEqual(len(set(bins)), len(bins), f"{rule}{a} 有重复频点")
                self.assertGreaterEqual(min(bins), lo)
                self.assertLessEqual(max(bins), hi)

    def test_rule_selection_is_learnable(self):
        """规则偏置 `w_rule` 必须有梯度（否则规则选不动）。"""
        for rule in ("band", "comb"):
            with self.subTest(rule=rule):
                br = SpectralBranch(32, 10, score="hybrid", rule=rule)
                br.encode(torch.randn(4, 32)).pow(2).sum().backward()
                self.assertIsNotNone(br.w_rule.grad)
                self.assertGreater(float(br.w_rule.grad.abs().sum()), 0.0)

    def test_batch_decode_no_crosstalk_with_rules(self):
        """规则模式下批量 decode 也不能跨样本串位。"""
        torch.manual_seed(0)
        for rule in ("band", "comb"):
            with self.subTest(rule=rule):
                br = SpectralBranch(32, 10, score="hybrid", rule=rule)
                v = torch.randn(5, 32)
                batched = br.decode(br.encode(v))
                single = torch.stack([br.decode(br.encode(v[i:i + 1]))[0]
                                      for i in range(5)])
                self.assertLess(float((batched - single).abs().max()), 1e-5)


class TestR2(unittest.TestCase):
    """🔴 「有多像」用 R² 量，不是保留能量（用户 2026-12-09 纠正）。"""

    def test_r2_is_finite_and_bounded(self):
        for rule in RULES:
            br = SpectralBranch(32, 10, score="hybrid", rule=rule)
            r2 = float(br.r2(torch.randn(8, 32)).mean())
            self.assertTrue(math.isfinite(r2))
            self.assertLessEqual(r2, 1.0 + 1e-6, "R² 不可能超过 1")

    def test_r2_vs_keep_can_diverge(self):
        """直流主导时 keep 高而 R² 低 —— 证明两者不是一回事。"""
        torch.manual_seed(0)
        v = 3.0 + 0.3 * torch.randn(16, 32)
        br = SpectralBranch(32, 10, score="hybrid", rule="comb")
        self.assertGreater(float(br.keep_ratio(v).mean()), 0.9, "keep 应该很高")
        self.assertLess(float(br.r2(v).mean()), 0.5, "但 R² 不高（形状没还原）")

    def test_keep_ratio_never_exceeds_one(self):
        """bin 0 的权重是 1 不是 2 ⇒ keep 不会算出 >1 的假数。"""
        torch.manual_seed(0)
        for rule in RULES:
            br = SpectralBranch(32, 10, score="hybrid", rule=rule)
            k = float(br.keep_ratio(3.0 + 0.3 * torch.randn(16, 32)).mean())
            self.assertLessEqual(k, 1.0 + 1e-6)


class TestStTopkMask(unittest.TestCase):
    def test_exactly_m_selected(self):
        logit = torch.randn(3, 20)
        for M in (1, 5, 20):
            mask = st_topk_mask(logit, M)
            self.assertTrue(bool(((mask > 0.5).sum(-1) == M).all()))

    def test_rejects_out_of_range(self):
        for bad in (0, 21):
            with self.assertRaises(ValueError):
                st_topk_mask(torch.randn(2, 20), bad)

    def test_soft_path_saturates_less_than_absolute_logit(self):
        """软路径用「相对第 M 大的值」，所以大 logit 不会把梯度压没。"""
        logit = (torch.randn(2, 20) * 5.0).requires_grad_(True)
        mask = st_topk_mask(logit, 10)
        g = torch.autograd.grad(mask.sum(), logit)[0]
        self.assertGreater(float(g.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
