#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TRNN 单测：钉住「核心链路不许错」的那些点。

跑法：python -m unittest -v test_trnn
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import constraints as cons
from cell import TRNNCell, bin_count, bin_weight, fft_unitary, pack_bins, unpack_bins
import losses
from selector import (AdaptiveSelector, FixedLowpass, TemplateSelector,
                      dims_of, make_selector)


def _proj_supported(rng, cell, S, L):
    """造一个谱支撑完全落在 S 上的向量（即 lowpass 无损的那种）。"""
    return cell.reconstruct(cell.lowpass(rng.normal(size=L), S), L, S)


class TestDims(unittest.TestCase):
    def test_step_output_is_K(self):
        cell = TRNNCell(16, 8, 2, 2)
        m = cell.step(np.random.default_rng(0).normal(size=16), cell.initial_state())
        self.assertEqual(cell.d_in + cell.d_m, 8)
        self.assertEqual(m.shape, (8,))

    def test_core_equation_enforced(self):
        with self.assertRaises(AssertionError):
            TRNNCell(16, 8, 2, 3)          # 2*2+2*3 = 10 != 8

    def test_odd_dims_rejected(self):
        with self.assertRaises(ValueError):
            TRNNCell(15, 8, 2, 2)
        with self.assertRaises(ValueError):
            TRNNCell(16, 7, 2, 2)

    def test_strict_dim_mode_uses_bin_count(self):
        # N=16: S_in={0,1,2} → 1+2+2 = 5；K=8: S_m={0,1} → 1+2 = 3；5+3 = 8
        cell = TRNNCell(16, 8, 3, 2, dim_mode="strict")
        self.assertEqual((cell.d_in, cell.d_m), (5, 3))
        self.assertEqual(cell.d_in + cell.d_m, 8)
        m = cell.step(np.random.default_rng(1).normal(size=16), np.zeros(8))
        self.assertEqual(m.shape, (8,))

    def test_strict_mismatch_rejected(self):
        with self.assertRaises(AssertionError):
            TRNNCell(16, 8, 2, 2, dim_mode="strict")   # 3+3=6 != 8

    def test_bin_count_matches_weights(self):
        self.assertEqual(bin_count(16, [0]), 1)
        self.assertEqual(bin_count(16, [8]), 1)
        self.assertEqual(bin_count(16, [0, 1, 2]), 5)
        self.assertEqual(bin_count(8, [0, 1, 2, 3, 4]), 8)


class TestPack(unittest.TestCase):
    def test_roundtrip_amp_phase_with_endpoints(self):
        rng = np.random.default_rng(2)
        v = rng.normal(size=16)
        c = fft_unitary(v)
        for S in ([0, 1], [0, 8], [1, 2, 3]):
            p = pack_bins(c[np.asarray(S)], S, 16, "amp_phase", "draft")
            self.assertEqual(p.size, 2 * len(S))
            back = unpack_bins(p, S, 16, "amp_phase", "draft")
            np.testing.assert_allclose(back, c[np.asarray(S)], atol=1e-12)

    def test_roundtrip_re_im(self):
        rng = np.random.default_rng(3)
        v = rng.normal(size=8)
        c = fft_unitary(v)
        p = pack_bins(c, list(range(5)), 8, "re_im", "draft")
        np.testing.assert_allclose(unpack_bins(p, list(range(5)), 8, "re_im", "draft"), c, atol=1e-12)

    def test_strict_endpoint_is_one_real(self):
        rng = np.random.default_rng(4)
        v = rng.normal(size=16)
        c = fft_unitary(v)
        S = [0, 1]
        p = pack_bins(c[np.asarray(S)], S, 16, "amp_phase", "strict")
        self.assertEqual(p.size, 3)                       # 端点 1 + 内部 2
        np.testing.assert_allclose(unpack_bins(p, S, 16, "amp_phase", "strict"),
                                   c[np.asarray(S)], atol=1e-12)


class TestChain(unittest.TestCase):
    """决定性测试：只要 m_prev 的谱支撑落在 S_m 上，A⁻¹ + 拆段 + 补零逆变换必须精确。"""

    def test_traceback_exact_when_supported(self):
        rng = np.random.default_rng(5)
        for n, k, S_m in ((2, 2, [0, 1]), (2, 2, [1, 2]), (2, 2, [0, 4]), (1, 3, [1, 2, 3])):
            cell = TRNNCell(16, 8, n, k,
                            selector_in=FixedLowpass(16, n),
                            selector_m=TemplateSelector(8, indices=S_m, M=k))
            S_in = cell.selector_in.static_indices()
            m_prev = _proj_supported(rng, cell, S_m, 8)
            in_t = _proj_supported(rng, cell, S_in, 16)
            s = np.concatenate([cell.lowpass(m_prev, S_m), cell.lowpass(in_t, S_in)])
            self.assertEqual(s.size, 8)
            m_t = cell.A @ s
            m_hat, in_hat = cell.traceback(m_t, 1)[0]
            np.testing.assert_allclose(m_hat, m_prev, atol=1e-9)
            np.testing.assert_allclose(in_hat, in_t, atol=1e-9)

    def test_traceback_layers_and_finite(self):
        cell = TRNNCell(16, 8, 2, 2)
        rng = np.random.default_rng(6)
        seq = rng.normal(size=(5, 16))
        r = cell.run(seq)
        tb = cell.traceback(r["states"][-1], 5)
        self.assertEqual(len(tb), 5)
        for m_hat, in_hat in tb:
            self.assertEqual(m_hat.shape, (8,))
            self.assertEqual(in_hat.shape, (16,))
            self.assertTrue(np.all(np.isfinite(m_hat)) and np.all(np.isfinite(in_hat)))


class TestParseval(unittest.TestCase):
    def test_error_equals_dropped_energy(self):
        rng = np.random.default_rng(7)
        cell = TRNNCell(16, 8, 2, 2)
        for _ in range(20):
            v = rng.normal(size=16)
            for S in ([0, 1], [2, 3], [0, 1, 2, 3]):
                packed = cell.lowpass(v, S)
                rec = cell.reconstruct(packed, 16, S)
                emp = float(((v - rec) ** 2).sum())
                th = cell.parseval_error(v, S)
                self.assertAlmostEqual(emp, th, places=10)

    def test_full_band_is_lossless(self):
        cell = TRNNCell(16, 8, 2, 2)
        v = np.random.default_rng(8).normal(size=16)
        S = list(range(9))
        np.testing.assert_allclose(cell.reconstruct(cell.lowpass(v, S), 16, S), v, atol=1e-12)


class TestParamsAndA(unittest.TestCase):
    def test_param_count_independent_of_t(self):
        cell = TRNNCell(16, 8, 2, 2)
        p = cell.n_params()
        self.assertEqual(p, 64)                       # A: 8x8
        _ = cell.run(np.zeros((200, 16)))
        self.assertEqual(cell.n_params(), p)

    def test_cayley_and_expm_orthogonal(self):
        for A in (cons.cayley_A(cons.random_skew(8, seed=1)),
                  cons.expm_A(cons.random_skew(8, seed=1))):
            np.testing.assert_allclose(A.T @ A, np.eye(8), atol=1e-9)
            self.assertAlmostEqual(abs(np.linalg.det(A)), 1.0, places=9)
            self.assertAlmostEqual(cons.sigma_min(A), 1.0, places=9)
            np.testing.assert_allclose(np.linalg.inv(A), A.T, atol=1e-9)

    def test_projection_and_cond(self):
        A = cons.free_A(8, seed=2, scale=0.6)
        self.assertGreaterEqual(cons.sigma_min(cons.project_sigma_min(A, 0.3)), 0.3 - 1e-12)
        self.assertAlmostEqual(cons.cond(cons.set_cond(A, 7.5)), 7.5, places=6)

    def test_det_regularizer_inf_on_singular(self):
        A = np.zeros((8, 8))
        self.assertTrue(math.isinf(cons.det_regularizer(A, 1.0)))
        self.assertEqual(cons.det_regularizer(np.eye(8), 1.0), 0.0)


class TestSelectors(unittest.TestCase):
    def test_s0_and_dims(self):
        s = make_selector(16, 2, "s0")
        self.assertEqual(list(s.static_indices()), [0, 1])
        self.assertEqual(dims_of(s, 16, "draft"), 4)

    def test_template_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tpl.json"
            p.write_text(json.dumps({"version": 1, "N": 16, "K": 9,
                                     "M_recommended": 2, "selected_k": [5, 7],
                                     "bin_count": 4}), encoding="utf-8")
            sel = TemplateSelector(16, path=p, M=2)
            self.assertEqual(list(sel.static_indices()), [5, 7])
            with self.assertRaises(ValueError):
                TemplateSelector(8, path=p, M=2)      # N 不符

    def test_adaptive_refuses_decode(self):
        s = AdaptiveSelector(16, 2)
        with self.assertRaises(RuntimeError):         # §5：解码端算不出同一套 S
            s.select(None, None)
        picked = s.select(np.random.default_rng(0).normal(size=16), None)
        self.assertEqual(len(picked), 2)
        self.assertTrue(all(0 < k < 8 for k in picked))


class TestTorchParity(unittest.TestCase):
    """可微镜像 torch_cell.py 必须与 cell.py 前向/回溯逐位一致（否则训练的东西不是模型）。"""

    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:                                  # pragma: no cover
            self.skipTest("没有 torch")

    def _pair(self, N, K, n, k, pack, S_in, S_m, seed=11):
        from cell import TRNNCell
        from constraints import cayley_A, random_skew
        from selector import TemplateSelector
        from torch_cell import TorchTRNN
        A = cayley_A(random_skew(K, seed=seed))
        np_cell = TRNNCell(N, K, n, k,
                           selector_in=TemplateSelector(N, indices=S_in, M=n),
                           selector_m=TemplateSelector(K, indices=S_m, M=k),
                           pack=pack, A=A)
        t_cell = TorchTRNN(N, K, n, k, S_in, S_m, A, pack=pack)
        return np_cell, t_cell

    def test_forward_and_traceback_match(self):
        import torch
        for pack in ("amp_phase", "re_im"):
            np_cell, t_cell = self._pair(16, 8, 2, 2, pack, [5, 7], [0, 4])
            seq = np.random.default_rng(12).normal(size=(3, 6, 16))
            states_np = np.stack([np.asarray(np_cell.run(seq[b])["states"]) for b in range(3)])
            st_t, _ss = t_cell.run(torch.as_tensor(seq))
            np.testing.assert_allclose(st_t.numpy(), states_np, atol=1e-10)
            tb_t = t_cell.traceback(st_t[:, -1], 5)
            for b in range(3):
                for (m_hat, in_hat), (m_t, in_t) in zip(np_cell.traceback(states_np[b, -1], 5), tb_t):
                    np.testing.assert_allclose(m_t[b].numpy(), m_hat, atol=1e-10)
                    np.testing.assert_allclose(in_t[b].numpy(), in_hat, atol=1e-10)

    def test_cayley_roundtrip(self):
        from torch_cell import A_to_P, skew_to_A
        from constraints import cayley_A, random_skew
        A = cayley_A(random_skew(8, seed=3))
        import torch
        At = torch.as_tensor(A)
        np.testing.assert_allclose(skew_to_A(A_to_P(At)).numpy(), A, atol=1e-10)


class TestEvaluate(unittest.TestCase):
    """评估口径（evaluate.py）与「保留子空间的秩 = bin_count」这条硬事实。"""

    def test_rank_equals_bin_count(self):
        from cell import TRNNCell
        from evaluate import lowpass_matrix
        from selector import TemplateSelector
        cell = TRNNCell(16, 8, 2, 2)
        for S in ([0, 4], [1, 2], [0, 1], [1, 2, 3]):
            P = lowpass_matrix(cell, S, 8)
            r = np.linalg.matrix_rank(P)
            self.assertEqual(r, bin_count(8, S))       # 端点占 2 槽位只给 1 自由度
            np.testing.assert_allclose(P @ P, P, atol=1e-10)
            np.testing.assert_allclose(P, P.T, atol=1e-10)

    def test_tau_half_and_slope(self):
        from evaluate import slope, tau_half
        c = np.array([0.0, 0.2, 0.4, 0.9, 1.0])
        self.assertEqual(tau_half(c), 3)
        self.assertEqual(tau_half(np.array([0.0, 0.1])), None)
        self.assertAlmostEqual(slope(c), np.mean([0.2, 0.4, 0.9, 1.0]), places=12)

    def test_metrics_and_monotone(self):
        from evaluate import curve_metrics, is_monotone_non_decreasing
        base = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        tr = np.array([0.0, 0.1, 0.9, 1.0, 1.0, 1.0])
        m = curve_metrics(base, base, tr, tr)
        self.assertAlmostEqual(m["tau1_base"], 1.0)
        self.assertAlmostEqual(m["tau1_trained"], 0.1)
        self.assertEqual(m["tau_half_base"], 1)
        self.assertEqual(m["tau_half_trained"], 2)
        self.assertEqual(m["pages_gain"], 1)
        self.assertTrue(m["below_zero_predict"])
        self.assertTrue(is_monotone_non_decreasing(tr))
        # 持续回落（滑动中位能看出趋势）才算违反；单个尖峰不算
        self.assertFalse(is_monotone_non_decreasing(np.array([0.0, 0.9, 0.9, 0.1, 0.1, 0.1])))

    def test_pca_init_is_orthogonal(self):
        import argparse
        from train import fit_templates, init_A_pca
        from constraints import make_A
        from verify import load_tpl_module, make_seqs
        tpl = load_tpl_module()
        mcfg = {"N": 16, "K": 8, "n": 2, "k": 2, "pack": "re_im", "dim_mode": "draft"}
        A0 = make_A("cayley", 8, seed=0)
        seqs = make_seqs(tpl, "窄带三正弦", 8, 6, 16, np.random.default_rng(0))
        fit = fit_templates(tpl, A0, seqs, mcfg)
        A = init_A_pca(A0, mcfg, list(fit["S_in"]), list(map(int, fit["S_m"])), seqs)
        np.testing.assert_allclose(A.T @ A, np.eye(8), atol=1e-8)


class TestPredictivePad(unittest.TestCase):
    """第五轮 §4：补零位填什么。g≡0 必须退化成原补零，Parseval 口径照旧。"""

    def test_pad_zero_equals_no_pad(self):
        from cell import TRNNCell, rfft_len
        from selector import TemplateSelector
        cell0 = TRNNCell(16, 8, 2, 2, selector_m=TemplateSelector(8, indices=[1, 2], M=2))
        W0 = np.zeros((2 * (rfft_len(8) - 2), 2 * 2))     # 缺失 3 个 bin，保留 2 个
        cellP = TRNNCell(16, 8, 2, 2, selector_m=TemplateSelector(8, indices=[1, 2], M=2),
                         pad_m=W0)
        seq = np.random.default_rng(0).normal(size=(6, 16))
        st0, stP = cell0.run(seq), cellP.run(seq)
        np.testing.assert_allclose(st0["states"], stP["states"], atol=0, rtol=0)   # 前向一点没动
        for (m0, i0), (m1, i1) in zip(cell0.traceback(st0["states"][-1], 6),
                                      cellP.traceback(stP["states"][-1], 6)):
            np.testing.assert_allclose(m0, m1, atol=1e-12)
            np.testing.assert_allclose(i0, i1, atol=1e-12)

    def test_pad_parseval_counts_prediction_error(self):
        """有 pad 时：‖u−û‖² = Σ_{i∉S} w_i·|c_i − ĝ_i|²（正交基不变，公式照算）。

        端点 bin（0 与 L/2）的自共轭系数只有实部有效 —— irfft 会丢掉预测出来的虚部，
        所以端点要按 Re(ĝ) 记账，这条正是 pad 实现里必须对齐的细节。
        """
        from cell import TRNNCell, bin_weight, fft_unitary, rfft_len
        rng = np.random.default_rng(1)
        L, S = 8, [1, 2]
        cell = TRNNCell(16, 8, 2, 2)
        miss = np.setdiff1d(np.arange(rfft_len(L)), np.asarray(S))
        W = rng.normal(size=(2 * miss.size, 2 * len(S))) * 0.3
        v = rng.normal(size=L)
        packed = cell.lowpass(v, S)
        rec = cell.reconstruct(packed, L, S, pad=W)
        c = fft_unitary(v)
        x = np.concatenate([c[S].real, c[S].imag])
        y = W @ x
        ghat = y[:miss.size] + 1j * y[miss.size:]
        ghat = np.array([g.real + 0j if (k == 0 or k == L // 2) else g
                         for g, k in zip(ghat, miss)])
        th = float(sum(bin_weight(L, int(k)) * abs(c[k] - g) ** 2
                       for k, g in zip(miss, ghat)))
        emp = float(((v - rec) ** 2).sum())
        self.assertAlmostEqual(emp, th, places=10)


class TestBounds(unittest.TestCase):
    """实验 A 的代数件：上界闭式 + 构造解 + 判定标签。"""

    def test_bound_matches_truncated_svd(self):
        from bounds import algebraic_bound
        rng = np.random.default_rng(0)
        K, d_in, r = 8, 4, 2
        S = rng.normal(size=(300, K))
        C = S.T @ S / len(S)
        L = np.linalg.cholesky(C + 1e-12 * np.eye(K))
        G = np.zeros((K, K))
        G[K - d_in:, K - d_in:] = np.eye(d_in)
        sig = np.linalg.svd(G @ L, compute_uv=False) ** 2
        b = algebraic_bound(S, d_in, r)
        self.assertAlmostEqual(b["bound_s2"], float(sig[r:].sum()), places=8)
        self.assertAlmostEqual(float(np.sort(np.linalg.eigvalsh(G @ C @ G))[::-1][r:].sum()),
                               b["bound_s2"], places=8)
        self.assertFalse(b["saturated"])
        self.assertTrue(algebraic_bound(S, d_in, d_in)["saturated"])   # r=d_in ⇒ 上界 0

    def test_iprotect_construction_hits_tau0(self):
        """把 I 块旋进保留子空间后，τ=1 不再额外掉东西（≈τ=0）。"""
        from bounds import iprotect_tau1
        from verify import load_tpl_module, make_seqs
        tpl = load_tpl_module()
        mcfg = {"N": 16, "K": 8, "n": 2, "k": 2, "pack": "re_im", "dim_mode": "draft"}
        seqs = make_seqs(tpl, "窄带三正弦", 6, 10, 16, np.random.default_rng(3))
        ip = iprotect_tau1(None, mcfg, [5, 7], [1, 2], seqs, 6)
        self.assertTrue(ip["applicable"])
        e = ip["E_in"]
        self.assertLess(e[1], 0.05)
        self.assertAlmostEqual(e[1], e[0], delta=0.02)
        ip2 = iprotect_tau1(None, mcfg, [5, 7], [0, 4], seqs, 6)   # 端点：秩 2 < d_in=4
        self.assertFalse(ip2["applicable"])

    def test_verdict_labels(self):
        from bounds import verdict_of
        self.assertEqual(verdict_of(0.0, 0.30, 0.0), "优化没到（结构允许 0，训练没到）")
        self.assertEqual(verdict_of(0.0, 0.60, 0.60), "结构不够（构造解也压不下）")
        self.assertEqual(verdict_of(0.0, 0.01, 0.0), "达标")
        self.assertEqual(verdict_of(0.25, 0.28, None), "结构不够（贴住上界）")


class TestBasisAblation(unittest.TestCase):
    """实验 C 的基：必须正交、维数对、且「保 I 块」那版真的把 in 块保住。"""

    def test_bases_are_orthonormal(self):
        from basis_ablation import learn_basis
        rng = np.random.default_rng(0)
        K, d_m, d_in = 16, 12, 4
        C = rng.normal(size=(K, K))
        C = C @ C.T
        for protect in (False, True):
            U = learn_basis(C, K, d_m, d_in, protect)
            self.assertEqual(U.shape, (K, d_m))
            np.testing.assert_allclose(U.T @ U, np.eye(d_m), atol=1e-10)

    def test_protect_i_keeps_input_block(self):
        """保 I 块的基：in 块的每个坐标都必须落在 U 的张成空间里（否则 τ=1 必崩）。"""
        from basis_ablation import learn_basis
        rng = np.random.default_rng(0)
        K, d_m, d_in = 16, 12, 4
        C = rng.normal(size=(K, K)); C = C @ C.T
        U = learn_basis(C, K, d_m, d_in, protect_i=True)
        P = U @ U.T
        for i in range(K - d_in, K):                    # in 块 = 最后 d_in 个坐标
            np.testing.assert_allclose(P @ np.eye(K)[:, i], np.eye(K)[:, i], atol=1e-10)
        # 而丢弃的方向必须全在 M 块里
        R = np.eye(K) - P
        for i in range(K - d_in, K):
            self.assertLess(float(np.linalg.norm(R @ np.eye(K)[:, i])), 1e-10)

    def test_basiscell_dim_equation(self):
        from basis_ablation import BasisCell
        rng = np.random.default_rng(1)
        N, K, n, k = 16, 8, 2, 2
        U = np.linalg.qr(rng.normal(size=(K, 2 * k)))[0]
        A = np.linalg.qr(rng.normal(size=(K, K)))[0]
        cell = BasisCell(N, K, n, k, U, A, [5, 7])
        m = cell.step(rng.normal(size=N), np.zeros(K))
        self.assertEqual(m.shape, (K,))
        tb = cell.traceback(m, 3)
        self.assertEqual(len(tb), 3)
        self.assertEqual(tb[0][1].shape, (N,))
        with self.assertRaises(ValueError):
            BasisCell(N, K, n, k, U, A, [5, 7]) if False else BasisCell(16, 8, 2, 1, U[:, :2], A, [5])


    def test_torch_basis_matches_basiscell(self):
        """训练用（torch，带 basis）与推理用（BasisCell）必须逐位一致。"""
        try:
            import torch
        except ImportError:                                  # pragma: no cover
            self.skipTest("没有 torch")
        from basis_ablation import BasisCell
        from torch_cell import TorchTRNN
        rng = np.random.default_rng(4)
        N, K, n, k = 16, 8, 2, 2
        S_in = [5, 7]
        U = np.linalg.qr(rng.normal(size=(K, 2 * k)))[0]
        A = np.linalg.qr(rng.normal(size=(K, K)))[0]
        cell = BasisCell(N, K, n, k, U, A, S_in, pack="re_im")
        tcell = TorchTRNN(N, K, n, k, S_in, None, A, pack="re_im", basis=U)
        seq = rng.normal(size=(2, 5, N))
        st_np = np.stack([cell.run(seq[b]) for b in range(2)])
        st_t, _ = tcell.run(torch.as_tensor(seq))
        np.testing.assert_allclose(st_t.numpy(), st_np, atol=1e-10)
        tb_t = tcell.traceback(st_t[:, -1], 4)
        for b in range(2):
            for (m_hat, in_hat), (m_t, in_t) in zip(cell.traceback(st_np[b, -1], 4), tb_t):
                np.testing.assert_allclose(m_t[b].numpy(), m_hat, atol=1e-10)
                np.testing.assert_allclose(in_t[b].numpy(), in_hat, atol=1e-10)


    def test_torch_pad_matches_numpy_pad(self):
        """torch 侧（训练用）与 cell.py（推理用）在同一个 W 下必须逐位一致。"""
        try:
            import torch
        except ImportError:                                  # pragma: no cover
            self.skipTest("没有 torch")
        from cell import TRNNCell, rfft_len
        from selector import TemplateSelector
        from torch_cell import TorchTRNN
        rng = np.random.default_rng(5)
        N, K, S_in, S_m = 16, 8, [5, 7], [1, 2]
        W = rng.normal(size=(2 * (rfft_len(K) - len(S_m)), 2 * len(S_m))) * 0.3
        cell = TRNNCell(N, K, 2, 2, selector_in=TemplateSelector(N, indices=S_in, M=2),
                        selector_m=TemplateSelector(K, indices=S_m, M=2), pack="re_im",
                        pad_m=W)
        tcell = TorchTRNN(N, K, 2, 2, S_in, S_m, cell.A, pack="re_im", pad_m=W)
        seq = rng.normal(size=(2, 5, N))
        st_np = np.stack([np.asarray(cell.run(seq[b])["states"]) for b in range(2)])
        st_t, _ = tcell.run(torch.as_tensor(seq))
        np.testing.assert_allclose(st_t.numpy(), st_np, atol=1e-10)
        tb_t = tcell.traceback(st_t[:, -1], 4)
        for b in range(2):
            for (m_hat, in_hat), (m_t, in_t) in zip(cell.traceback(st_np[b, -1], 4), tb_t):
                np.testing.assert_allclose(m_t[b].numpy(), m_hat, atol=1e-10)
                np.testing.assert_allclose(in_t[b].numpy(), in_hat, atol=1e-10)


class TestRepresentation(unittest.TestCase):
    """可插拔表示（第五轮 §9）：接线必须往后兼容，poly 必须与 torch 一致。"""

    def test_branch_none_is_bit_identical_to_backup(self):
        """branch=None 时必须与备份版本逐位一致（这是"没搞坏"的硬证据）。"""
        import importlib.util
        bks = sorted((HERE / "_backup").glob("src-*/cell.py"))
        if not bks:
            self.skipTest("没有备份可对照")
        spec = importlib.util.spec_from_file_location("cell_backup", bks[0])
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)

        from cell import TRNNCell
        from constraints import cayley_A, random_skew
        from selector import TemplateSelector
        A = cayley_A(random_skew(8, seed=3))
        new_cell = TRNNCell(16, 8, 2, 2,
                            selector_in=TemplateSelector(16, indices=[5, 7], M=2),
                            selector_m=TemplateSelector(8, indices=[1, 2], M=2), A=A)
        old_cell = old.TRNNCell(16, 8, 2, 2,
                                selector_in=TemplateSelector(16, indices=[5, 7], M=2),
                                selector_m=TemplateSelector(8, indices=[1, 2], M=2), A=A)
        seq = np.random.default_rng(7).normal(size=(5, 16))
        np.testing.assert_allclose(new_cell.run(seq)["states"],
                                   old_cell.run(seq)["states"], atol=0, rtol=0)
        tb_new = new_cell.traceback(np.asarray(new_cell.run(seq)["states"])[-1], 5)
        tb_old = old_cell.traceback(np.asarray(old_cell.run(seq)["states"])[-1], 5)
        for (m1, i1), (m0, i0) in zip(tb_new, tb_old):
            np.testing.assert_allclose(m1, m0, atol=0, rtol=0)
            np.testing.assert_allclose(i1, i0, atol=0, rtol=0)

    def test_poly_branch_dim_and_finite(self):
        from representation import PolyBranch
        for (L, n) in ((16, 2), (32, 4), (64, 8)):
            br = PolyBranch(L, n)
            self.assertEqual(br.dim, 2 * n)
            self.assertEqual(br.deg_a + 1 + br.deg_phi + 1, 2 * n)
            for v in (np.random.default_rng(0).normal(size=L),
                      np.eye(L)[0] * 3.0):                      # 冲激信号（最坏情况）
                p = br.encode(v)
                self.assertEqual(p.size, 2 * n)
                self.assertTrue(np.all(np.isfinite(p)))
                self.assertTrue(np.all(np.isfinite(br.decode(p))))

    def test_torch_poly_matches_numpy(self):
        try:
            import torch
        except ImportError:                                  # pragma: no cover
            self.skipTest("没有 torch")
        from representation import PolyBranch, TorchPolyBranch
        for (L, n) in ((16, 2), (32, 4)):
            br, tbr = PolyBranch(L, n), TorchPolyBranch(L, n)
            v = np.random.default_rng(1).normal(size=L)
            p = br.encode(v)
            pt = tbr.encode(torch.as_tensor(v[None, :], dtype=torch.float64))
            np.testing.assert_allclose(pt[0].detach().numpy(), p, atol=1e-10)
            dt = tbr.decode(torch.as_tensor(p[None, :], dtype=torch.float64))
            np.testing.assert_allclose(dt[0].numpy(), br.decode(p), atol=1e-10)

    def test_cell_with_poly_branch_still_closes_dims(self):
        from cell import TRNNCell
        from representation import PolyBranch
        from selector import TemplateSelector
        br = PolyBranch(16, 2)
        cell = TRNNCell(16, 8, 2, 2,
                        selector_in=TemplateSelector(16, indices=[5, 7], M=2),
                        selector_m=TemplateSelector(8, indices=[1, 2], M=2), branch_in=br)
        self.assertEqual(cell.d_in, 4)
        m = cell.step(np.random.default_rng(0).normal(size=16), np.zeros(8))
        self.assertEqual(m.shape, (8,))
        with self.assertRaises(AssertionError):              # 维数不匹配必须拒
            TRNNCell(16, 8, 2, 2, branch_in=PolyBranch(16, 3))

    def test_selector_prefers_bins_on_sparse_and_poly_on_smooth(self):
        """稀疏线谱选 bins、平滑谱选 poly —— 这是"让数据自己选"的最小验证。"""
        from representation import select_representation
        L, n = 32, 4
        rng = np.random.default_rng(0)
        t = np.arange(L) / L
        sparse = np.array([np.sin(2 * np.pi * 5 * t + rng.uniform(0, 6)) for _ in range(24)])
        om = np.arange(L // 2 + 1) / (L // 2)
        smooth = []
        for _ in range(24):
            c = np.exp(-6 * om) * np.exp(1j * rng.normal(0, 0.05, len(om)).cumsum())
            c[0], c[-1] = c[0].real, c[-1].real
            smooth.append(np.fft.irfft(c * np.sqrt(L), n=L))
        smooth = np.asarray(smooth)
        r1 = select_representation(sparse[:16], sparse[16:], L, n)
        r2 = select_representation(smooth[:16], smooth[16:], L, n)
        self.assertEqual(r1["spec"]["kind"], "bins")
        self.assertEqual(r2["spec"]["kind"], "poly")


    def test_spec_drives_both_numpy_and_torch(self):
        """同一份 spec 必须造出行为一致的两版分支（曾经踩过：torch 侧忽略 mode/amp_cap ⇒ 1e5% 假数字）。"""
        try:
            import torch
        except ImportError:                                  # pragma: no cover
            self.skipTest("没有 torch")
        from representation import make_branch, make_torch_branch
        spec = {"kind": "poly", "L": 32, "n": 4, "deg_a": 3, "deg_phi": 3,
                "weight": "abs", "mode": "linear", "amp_cap": 4.5, "dim": 8}
        nb = make_branch(spec, 32, 4)
        tb = make_torch_branch(spec, 32, 4)
        self.assertEqual(nb.mode, "linear")
        self.assertEqual(tb.mode, "linear")
        self.assertAlmostEqual(nb.amp_cap, 4.5)
        self.assertAlmostEqual(tb.amp_cap, 4.5)
        v = np.random.default_rng(2).normal(size=32)
        np.testing.assert_allclose(
            tb.encode(torch.as_tensor(v[None, :], dtype=torch.float64))[0].detach().numpy(),
            nb.encode(v), atol=1e-10)
        # amp_cap 必须真的生效（线性域：不超过 cap）
        self.assertLessEqual(float(np.abs(nb.decode(nb.encode(v))).max()),
                             nb.amp_cap * np.sqrt(32) + 1e-9)


    def test_chain_selector_picks_bins_on_sparse(self):
        """链里判据：稀疏族必须选 bins（上一版单帧判据会挑中链里更差的多项式）。"""
        try:
            import torch  # noqa: F401
        except ImportError:                                  # pragma: no cover
            self.skipTest("没有 torch")
        from representation import select_representation_chain
        from constraints import cayley_A, random_skew
        from verify import load_tpl_module, make_seqs
        tpl = load_tpl_module()
        N, K, n, k = 16, 8, 2, 2
        mcfg = {"N": N, "K": K, "n": n, "k": k, "pack": "re_im",
                "dim_mode": "draft", "seed": 0}
        tr = make_seqs(tpl, "窄带三正弦", 16, 6, N, np.random.default_rng(0))
        va = make_seqs(tpl, "窄带三正弦", 8, 6, N, np.random.default_rng(1))
        A0 = cayley_A(random_skew(K, seed=0))
        sel = select_representation_chain(tr, va, mcfg, [5, 7], [1, 2], A0,
                                          T_trace=6, epochs=2)
        self.assertEqual(sel["spec"]["kind"], "bins")
        self.assertEqual(len(sel["table"]), 3)
        self.assertTrue(all(np.isfinite(r["chain_score"]) for r in sel["table"]))


class TestLosses(unittest.TestCase):
    def test_tau_errors_alignment(self):
        cell = TRNNCell(16, 8, 2, 2)
        rng = np.random.default_rng(9)
        seq = rng.normal(size=(4, 16))
        r = cell.run(seq)
        tb = cell.traceback(r["states"][-1], 4)
        errs = losses.tau_errors(tb, seq, 3)
        self.assertEqual(len(errs), 4)
        self.assertAlmostEqual(errs[0], float(np.linalg.norm(tb[0][1] - seq[3])), places=12)

    def test_total_loss_composition(self):
        A = np.eye(8)
        out = losses.total_loss(0.5, A, beta=0.0, lam_det=0.0, mu_cond=0.0)
        self.assertAlmostEqual(out["total"], 0.5)
        out = losses.total_loss(0.5, A, lam_det=1.0, mu_cond=0.5)
        self.assertAlmostEqual(out["total"], 0.5 + 0.0 + 0.5 * 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
