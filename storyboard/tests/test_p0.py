#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 的三道硬门。**改完任何一处先跑这个。**

    1. 判卷口径与 JS 一致：`match_points` 对 `bench/eval/metrics.mjs` 的 `matchPoints`
       逐组对拍（夹具 `fixtures/match-js-40.json` 是 node 跑出来的原文）。
    2. 折划分与 JS 一致：`split_folds(39,5,7)` / `(38,5,7)` 对 `train/run.mjs` 的 `splitFolds`。
    3. 逻辑回归梯度：数值对拍 < 1e-6。

跑法：
    cd trnn/storyboard && D:/asr-local/.venv/Scripts/python.exe -m unittest tests.test_p0 -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metrics import PRF, auc, average_precision, decode_cuts, match_points  # noqa: E402
from p0_probe import grad_check, split_folds                                # noqa: E402

FIX = HERE / "fixtures" / "match-js-40.json"

#: `node .tmp-mcross.mjs` 里 `splitFolds(n, 5, 7)` 的原样输出（**顺序也是原样**，
#: 组内顺序 JS 不排序，这里只比集合）
JS_FOLDS_39 = [[1, 5, 38, 37, 22, 33, 17, 25], [10, 12, 9, 3, 11, 20, 7, 36],
               [14, 23, 28, 32, 6, 4, 15, 2], [26, 35, 34, 24, 8, 31, 13, 0],
               [16, 29, 30, 19, 27, 21, 18]]
JS_FOLDS_38 = [[9, 20, 22, 3, 11, 19, 7, 35], [1, 27, 28, 31, 6, 4, 14, 2],
               [34, 33, 15, 23, 8, 30, 13, 0], [32, 10, 29, 18, 26, 21, 17],
               [25, 37, 36, 5, 12, 16, 24]]


class TestMatchAgainstJS(unittest.TestCase):
    def test_fixture_matches_js(self):
        cases = json.loads(FIX.read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 40)
        for i, c in enumerate(cases):
            tp, fp, fn = match_points(c["P"], c["T"], 2)
            self.assertEqual((tp, fp, fn), (c["tp"], c["fp"], c["fn"]),
                             msg=f"第 {i} 组与 JS 不一致")

    def test_one_to_one_and_tolerance(self):
        self.assertEqual(match_points([10.0], [10.0]), (1, 0, 0))
        self.assertEqual(match_points([12.0], [10.0]), (1, 0, 0))        # 正好 ±2
        self.assertEqual(match_points([13.0], [10.0]), (0, 1, 1))        # 超一个单位
        self.assertEqual(match_points([10.0, 11.0], [10.0]), (1, 1, 0))  # 一对一抢占
        self.assertEqual(match_points([], []), (0, 0, 0))                # 不产生 NaN
        self.assertEqual(PRF().f1, 0.0)


class TestFoldSplitAgainstJS(unittest.TestCase):
    def test_39(self):
        mine = split_folds(39, 5, 7)
        for a, b in zip(JS_FOLDS_39, mine):
            self.assertEqual(sorted(a), sorted(b))

    def test_38(self):
        mine = split_folds(38, 5, 7)
        for a, b in zip(JS_FOLDS_38, mine):
            self.assertEqual(sorted(a), sorted(b))

    def test_partition(self):
        f = split_folds(39, 5, 7)
        flat = sorted(x for g in f for x in g)
        self.assertEqual(flat, list(range(39)))                          # 不重不漏


class TestGrad(unittest.TestCase):
    def test_logreg_gradient(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(400, 9)).astype(np.float32)
        y = (rng.random(400) < 0.2).astype(np.int8)
        self.assertLess(grad_check(X, y), 1e-6)


class TestThresholdFree(unittest.TestCase):
    def test_auc_ap_perfect(self):
        s = np.array([0.9, 0.1, 0.8, 0.2])
        y = np.array([1, 0, 1, 0])
        self.assertAlmostEqual(auc(s, y), 1.0, places=12)
        self.assertAlmostEqual(average_precision(s, y), 1.0, places=12)

    def test_auc_ties(self):
        s = np.array([0.5, 0.5, 0.5, 0.5])
        y = np.array([1, 0, 1, 0])
        self.assertAlmostEqual(auc(s, y), 0.5, places=12)

    def test_constant_predictor_is_half(self):
        rng = np.random.default_rng(3)
        s = np.zeros(1000)
        y = (rng.random(1000) < 0.05).astype(np.int8)
        self.assertAlmostEqual(auc(s, y), 0.5, places=12)


class TestDecode(unittest.TestCase):
    def test_peak_and_gap(self):
        p = np.zeros(200)
        p[10] = 0.9
        p[20] = 0.85
        self.assertEqual(decode_cuts(p, 25, 0.5).tolist(), [10, 20])

    def test_gap_suppresses(self):
        p = np.zeros(200)
        p[10] = 0.9
        p[13] = 0.88          # 3 帧 = 0.12 s < minGap 0.35 s
        self.assertEqual(decode_cuts(p, 25, 0.5).tolist(), [10])

    def test_below_theta_empty(self):
        p = np.full(100, 0.1)
        self.assertEqual(decode_cuts(p, 25, 0.5).size, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
