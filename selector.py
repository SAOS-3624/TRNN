#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""频点选择器（§5 的三档 + §7 模板接入）。

接口固定为：
    selector.select(x, ref) -> 索引集合 S       编码端每步调用
    selector.static_indices() -> 固定 S 或 None  init 时刻用它定维度

自同步约束（§5，关键）：解码端拿不到「这一步选了哪些频点」，所以 S 必须是由
固定参数确定性给出的函数。S0 / §7 模板天然满足；S1 每步依赖当步信号，回溯端
算不出同一套 S，因此 S1 只允许在编码端使用，解码前必须先过同步测试。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np


# --------------------------------------------------------------------------- #
# 基类
# --------------------------------------------------------------------------- #
class Selector:
    """取点器基类。"""

    name = "base"

    def static_indices(self) -> Optional[np.ndarray]:
        """静态模板返回升序索引；逐样本自适应返回 None。"""
        return None

    def select(self, x: Optional[np.ndarray] = None,
               ref: Optional[np.ndarray] = None) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:
        S = self.static_indices()
        return f"{type(self).__name__}({self.name}, S={None if S is None else list(map(int, S))})"


# --------------------------------------------------------------------------- #
# S0：固定取前 M 个低频（§5 默认，先跑通 baseline）
# --------------------------------------------------------------------------- #
class FixedLowpass(Selector):
    name = "s0"

    def __init__(self, L: int, M: int):
        L = int(L)
        if L <= 0 or L % 2:
            raise ValueError("L 必须为正偶数")
        rt = L // 2 + 1
        if not (1 <= int(M) <= rt):
            raise ValueError(f"M 需在 [1, {rt}] 内，收到 {M}")
        self.L, self.M = L, int(M)

    def static_indices(self) -> np.ndarray:
        return np.arange(self.M)

    def select(self, x=None, ref=None) -> np.ndarray:
        return self.static_indices()          # 与输入无关，编解码两端一致


# --------------------------------------------------------------------------- #
# §7 模板：按族内平均功率谱学出的固定 S（S0 的升级版）
# --------------------------------------------------------------------------- #
class TemplateSelector(Selector):
    """读 `频点模板学习.py` 导出的 JSON，直接用它给的 selected_k（§7.3）。"""

    name = "template"

    def __init__(self, L: int, indices: Optional[Sequence[int]] = None,
                 path: Optional[str | Path] = None, M: Optional[int] = None):
        L = int(L)
        if L <= 0 or L % 2:
            raise ValueError("L 必须为正偶数")
        rt = L // 2 + 1
        payload = {}
        if path is not None:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if int(payload.get("N", L)) != L:
                raise ValueError(f"模板 N={payload.get('N')} 与支路长度 L={L} 不一致")
            idx = payload["selected_k"]
        elif indices is not None:
            idx = list(indices)
        else:
            raise ValueError("TemplateSelector 需要 indices 或 path 之一")

        idx = sorted({int(k) for k in idx})
        if not idx:
            raise ValueError("模板为空")
        if idx[0] < 0 or idx[-1] > L // 2:
            raise ValueError(f"模板索引越界（应在 [0, {L // 2}]）")
        if M is not None and len(idx) != int(M):
            raise ValueError(f"模板给了 {len(idx)} 个点，与 M={M} 不一致")
        self.L, self.M = L, len(idx)
        self.idx = np.asarray(idx, dtype=int)
        self.payload = payload

    def static_indices(self) -> np.ndarray:
        return self.idx

    def select(self, x=None, ref=None) -> np.ndarray:
        return self.idx


# --------------------------------------------------------------------------- #
# S1：逐样本自适应（§5 第 2 档）—— 只允许编码端，解码端必须先过同步测试
# --------------------------------------------------------------------------- #
class AdaptiveSelector(Selector):
    """按 |DFT| 幅值取 top-M。

    ⚠️ §5：S 依赖当步信号 ⇒ 回溯端（拿不到原始 in_t）算不出同一套 S。
    因此在 `select(x=None)` 时直接报错，禁止误用。真要用 S1，必须先在
    verify.py 里做「编码端/回溯端同一 S」的同步测试，并把测试结论存档。
    端点（k=0、k=L/2）不参与候选，保证不同步时维度也不会漂移。
    """

    name = "s1"

    def __init__(self, L: int, M: int):
        L = int(L)
        if L <= 0 or L % 2:
            raise ValueError("L 必须为正偶数")
        cand = np.arange(1, L // 2)           # 排除端点，维度恒为 2M
        if not (1 <= int(M) <= len(cand)):
            raise ValueError(f"M 需在 [1, {len(cand)}] 内，收到 {M}")
        self.L, self.M = L, int(M)
        self._cand = cand

    def static_indices(self) -> None:
        return None

    def select(self, x=None, ref=None) -> np.ndarray:
        if x is None:
            raise RuntimeError(
                "AdaptiveSelector(S1) 在回溯端无法重算同一套 S（§5 自同步约束）。"
                "请先用固定模板（S0 / §7），或补上同步测试后再启用 S1。")
        c = np.abs(np.fft.rfft(np.asarray(x, dtype=float).ravel()))
        score = c[self._cand]
        pick = self._cand[np.argsort(-score, kind="stable")[: self.M]]
        return np.sort(pick)


# --------------------------------------------------------------------------- #
# 工厂：从 config 的 selector 段落造出两条支路的取点器
# --------------------------------------------------------------------------- #
def make_selector(L: int, M: int, spec) -> Selector:
    """spec 可以是字符串（'s0'/'template'/'s1'）或 dict。"""
    if isinstance(spec, str):
        spec = {"kind": spec}
    spec = dict(spec or {"kind": "s0"})
    kind = str(spec.get("kind", "s0")).lower()
    if kind in ("s0", "fixed", "lowpass"):
        return FixedLowpass(L, M)
    if kind in ("template", "s7", "tpl"):
        path = spec.get("path")
        if not path:
            raise ValueError("selector=template 时必须在 config 里给 path（模板 JSON）")
        return TemplateSelector(L, path=path, M=M)
    if kind in ("s1", "adaptive"):
        return AdaptiveSelector(L, M)
    raise ValueError(f"未知 selector kind: {kind!r}")


def dims_of(sel: Selector, L: int, dim_mode: str) -> int:
    """按口径算该支路占的实数维度（adaptive 返回 2M）。"""
    S = sel.static_indices()
    if S is None:
        return 2 * sel.M
    return int(sum(1.0 if (k == 0 or k == L // 2) else 2.0 for k in S)) \
        if dim_mode == "strict" else 2 * len(S)
