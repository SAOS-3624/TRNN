#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""feat_io.py —— 读 `dsh-video-storyboard/bench/eval/probe/cache/<set>/<id>.feat`。

格式（`bench/eval/probe/extract.mjs` 的 `encode()`，逐字节对应）：

    "FEAT1"            5 字节魔数
    uint32 LE          json 头长度 L
    json (utf8)        { id, fps, frames, dim, featureVersion, pos, neg, ignore, cuts, ... }
    float32[frames*dim]  X，行主序
    int8[frames]         y：1 = 切点（±2 帧内），0 = 背景，-1 = 模糊（±2~±5 帧）

**只读，不改。** 抽特征/改标签是 JS 那边的事，Python 侧不许另造一份 —— 否则两边必然漂。

### 为什么 y 是三类

硬切只有一个正确帧，但判分容差是 ±2 帧。把 s±2 标成负样本 = 让模型去学一个与判卷
标准矛盾的答案。所以 s±2 内算正、±2~±5 算模糊（`-1`，损失里 mask 掉）、其余算负。
`cuts_from_y()` 就是从这三类标签里把真值切点帧号还原出来。
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

MAGIC = b"FEAT1"
#: 与 `extract.mjs` 的 `POS_FRAMES` / `BLUR_FRAMES` 一致（换了会还原错真值位置）
POS_FRAMES = 2
BLUR_FRAMES = 5


@dataclass
class Case:
    """一条素材。`X` 是 (frames, dim) 的 float32；`y` 是 (frames,) 的 int8。"""

    id: str
    fps: float
    X: np.ndarray
    y: np.ndarray
    meta: Dict

    @property
    def frames(self) -> int:
        return int(self.X.shape[0])

    @property
    def duration(self) -> float:
        return self.frames / float(self.fps)

    def cuts(self) -> np.ndarray:
        """真值切点，帧号（int）。"""
        return cuts_from_y(self.y)

    def __repr__(self) -> str:
        return (f"Case({self.id}, {self.frames}f @{self.fps:g}fps, "
                f"pos={int((self.y == 1).sum())}, cuts={len(self.cuts())})")


def read_feat(path: str | Path) -> Case:
    path = Path(path)
    raw = path.read_bytes()
    if raw[:5] != MAGIC:
        raise ValueError(f"{path.name}: 魔数不是 FEAT1（{raw[:5]!r}）")
    (jlen,) = struct.unpack("<I", raw[5:9])
    head = json.loads(raw[9:9 + jlen].decode("utf8"))
    n, dim = int(head["frames"]), int(head["dim"])
    off = 9 + jlen
    X = np.frombuffer(raw, dtype="<f4", count=n * dim, offset=off).reshape(n, dim)
    y = np.frombuffer(raw, dtype=np.int8, count=n, offset=off + n * dim * 4)
    return Case(id=str(head.get("id", path.stem)), fps=float(head["fps"]),
                X=X, y=y, meta=head)


def cuts_from_y(y: np.ndarray) -> np.ndarray:
    """从三类标签还原真值切点帧号。

    `y == 1` 的连续段 = 一个切点的 ±2 帧窗口 ⇒ 段中心就是切点。
    段长 5（端点处可能更短）。**长段是"两个切点太近、窗口粘在一起"**，
    按每 5 帧切一刀还原（真实标注里这种情况极少，但 SHOT 有）。
    """
    y = np.asarray(y)
    idx = np.flatnonzero(y == 1)
    if idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    # 找连续段
    brk = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([0], brk + 1))
    ends = np.concatenate((brk, [idx.size - 1]))
    out: List[int] = []
    for a, b in zip(starts, ends):
        i0, i1 = int(idx[a]), int(idx[b])
        span = i1 - i0 + 1
        expect = 2 * POS_FRAMES + 1                      # 5
        if span <= expect + 1:                           # 正常：一刀
            out.append(int(round((i0 + i1) / 2)))
        else:                                            # 粘在一起：均匀拆
            k = int(round(span / expect))
            k = max(1, k)
            for j in range(k):
                out.append(int(round(i0 + (j + 0.5) * span / k)))
    return np.asarray(sorted(set(out)), dtype=np.int64)


def list_cases(cache_dir: str | Path, sets: List[str]) -> List[Case]:
    cache_dir = Path(cache_dir)
    cases: List[Case] = []
    for s in sets:
        d = cache_dir / s
        if not d.is_dir():
            raise FileNotFoundError(f"没有这个集：{d}")
        for p in sorted(d.glob("*.feat")):
            c = read_feat(p)
            c.meta["set"] = s
            cases.append(c)
    return cases


def summarize(cases: List[Case]) -> str:
    lines = [f"{'set':8s} {'id':22s} {'fps':>6s} {'frames':>7s} {'min':>6s} "
             f"{'pos':>6s} {'ign':>7s} {'cuts':>5s}"]
    for c in cases:
        lines.append(f"{c.meta.get('set', '?'):8s} {c.id:22s} {c.fps:6g} {c.frames:7d} "
                     f"{c.duration / 60:6.1f} {int((c.y == 1).sum()):6d} "
                     f"{int((c.y == -1).sum()):7d} {len(c.cuts()):5d}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    cache = Path(sys.argv[1] if len(sys.argv) > 1 else
                 "D:/deepseek/3-Life/dsh-video-storyboard/bench/eval/probe/cache")
    sets = sys.argv[2].split(",") if len(sys.argv) > 2 else ["bbc", "shot", "mad2"]
    cs = list_cases(cache, sets)
    print(summarize(cs))
    print(f"\n合计 {len(cs)} 段 · {sum(c.frames for c in cs)} 帧 · "
          f"{sum(c.duration for c in cs) / 60:.1f} 分钟 · "
          f"{sum(len(c.cuts()) for c in cs)} 刀")
