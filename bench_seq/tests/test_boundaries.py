#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_boundaries.py —— 通用仓库的**边界闸**（本仓库只放能力，不放应用）。

2026-12-10 的教训：应用侧曾把 `D:/deepseek/3-Life/trnn` 直接插进 `sys.path`（活链接），
于是这边清理一个无关文件，那边的评测就 `ModuleNotFoundError`。反过来，应用侧的东西
（切点数据、判据、BBC/SHOT 素材）也曾漏进本仓库，把"通用架构"的文档口径占满。

三条断言（扫**运行时代码**，跳过 docs/ 与 tests/ 自身）：

  1. 不出现 `storyboard` / `dsh-video-*`： 本仓库不是任何应用的依赖
  2. 不出现绝对路径 `D:/deepseek`、`C:/Users`…： 代码必须能在别的机器上跑
  3. 不出现 `cuts` / `bbc` / `shot` / `mad2` 作为**任务名**： 那是应用侧的素材

想加应用场景的实验？建一个独立目录（像 `bench_lm/`），不要往 `bench_seq/` 里塞。
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {"docs", "tests", "runs", "_backup", "_ref", "__pycache__", "data"}
PY_FILES = [p for p in ROOT.rglob("*.py")
            if not (SKIP_DIRS & set(p.relative_to(ROOT).parts))]

PATTERNS = {
    "应用侧引用": re.compile(r"storyboard|dsh-video|dsh-video-storyboard", re.I),
    "绝对路径": re.compile(r"[A-Za-z]:[\\/](deepseek|Users|asr-local|Android)"),
    "应用侧素材名": re.compile(r"\b(cuts|bbc|mad2|shot)\b"),
}


class TestBoundaries(unittest.TestCase):
    def test_files_found(self):
        self.assertGreater(len(PY_FILES), 5, "没扫到文件，路径算错了")

    def test_no_app_reference(self):
        hits = self._scan("应用侧引用")
        self.assertEqual(hits, [], f"通用仓库里出现了应用侧的引用：{hits}")

    def test_no_absolute_path(self):
        hits = self._scan("绝对路径")
        self.assertEqual(hits, [], f"硬编码了本机绝对路径：{hits}")

    def test_no_app_task_names(self):
        hits = self._scan("应用侧素材名")
        self.assertEqual(hits, [], f"出现了应用侧的任务/素材名：{hits}")

    def _scan(self, key):
        pat, hits = PATTERNS[key], []
        for p in PY_FILES:
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if pat.search(line):
                    hits.append(f"{p.relative_to(ROOT)}:{i}: {line.strip()[:90]}")
        return hits


if __name__ == "__main__":
    unittest.main(verbosity=2)
