#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cuts_data.py —— 切点检测数据集（BBC / SHOT）的 `.feat` 加载器。

## 为什么重新写

`tasks.py` 里的 `cuts` 任务随 storyboard 专用件一起被删了（2026-12-09），
但 `train.py` 里 cuts 的**评估逻辑还在**（`evaluate()` 的 `task_name == "cuts"` 分支）。
所以缺的只是数据层 —— 本文件补上，不动 `train.py`。

## `.feat` 格式（实测确认，与头部计数逐位对上）

    b'FEAT1'  +  uint32 头长度  +  JSON 头  +  float32[frames, dim]  +  int8[frames]

JSON 头：`{id, fps, frames, dim, w, h, featureVersion, pos, neg, ignore, cuts, video}`。

标签编码：`1` = 切点（pos）、`0` = 非切点（neg）、`-1` = 模糊区（ignore，不算损失也不算指标）。
实测 `shot-0052`：`{-1:72, 0:743, 1:57}` 与头里 `ignore=72 neg=743 pos=57` 完全一致。

## 口径（与历史结果对拍用）

- 窗口 **240 帧**，段间清状态（`train.py` 的 evaluate 已经这么做了）。
- BBC 训 9 段 → 留出 2 段当测试；SHOT 全 27 段当跨域测试。
- 特征 14 维（`featureVersion: 3`）。历史文档里出现过 12 维，那是更早的版本。

## 目录

    D:/deepseek/3-Life/.workbuddy/tmp/cache-v3/bbc/bbc-NN.feat    11 段
    D:/deepseek/3-Life/.workbuddy/tmp/cache-v3/shot/shot-NNNN.feat  27 段
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

FEAT_ROOT = Path("D:/deepseek/3-Life/.workbuddy/tmp/cache-v3")
MAGIC = b"FEAT1"
WIN = 240                       # 窗口帧数（与 train.py 的 evaluate 一致）


# --------------------------------------------------------------------------- #
@dataclass
class Clip:
    """一条素材：特征 + 标签 + 元信息。"""

    id: str
    fps: float
    frames: int
    dim: int
    x: np.ndarray            # (frames, dim) float32
    y: np.ndarray            # (frames,) int8 ∈ {-1, 0, 1}
    hdr: dict

    @property
    def n_pos(self) -> int:
        return int((self.y == 1).sum())

    def __repr__(self) -> str:
        return (f"Clip({self.id}, frames={self.frames}, dim={self.dim}, "
                f"pos={self.n_pos}, ignore={int((self.y == -1).sum())})")


def load_feat(path: str | Path) -> Clip:
    """读一个 `.feat`。"""
    b = Path(path).read_bytes()
    if b[:5] != MAGIC:
        raise ValueError(f"{path} 不是 FEAT1（magic={b[:5]!r}）")
    n = struct.unpack("<I", b[5:9])[0]
    hdr = json.loads(b[9:9 + n])
    pay = b[9 + n:]
    F, D = int(hdr["frames"]), int(hdr["dim"])
    need_feat = F * D * 4
    need_lab = F
    if len(pay) != need_feat + need_lab:
        raise ValueError(f"{path} payload {len(pay)} ≠ 特征 {need_feat} + 标签 {need_lab}")
    x = np.frombuffer(pay[:need_feat], dtype=np.float32).reshape(F, D)
    y = np.frombuffer(pay[need_feat:], dtype=np.int8)
    # 自检：标签计数必须与头部一致（这是格式判读对不对的硬门）
    if int((y == 1).sum()) != int(hdr["pos"]) or int((y == -1).sum()) != int(hdr["ignore"]):
        raise ValueError(f"{path} 标签计数与头部不符："
                         f"pos {int((y == 1).sum())} vs {hdr['pos']}，"
                         f"ignore {int((y == -1).sum())} vs {hdr['ignore']}")
    return Clip(id=hdr["id"], fps=float(hdr["fps"]), frames=F, dim=D,
                x=x, y=y, hdr=hdr)


def load_split(name: str, root: Path = FEAT_ROOT) -> List[Clip]:
    """读一整组（`bbc` / `shot`）。按 id 排序。"""
    d = root / name
    if not d.is_dir():
        raise FileNotFoundError(f"{d} 不存在")
    return [load_feat(p) for p in sorted(d.glob("*.feat"))]


# --------------------------------------------------------------------------- #
# 训练批次：从若干素材里随机切 240 帧窗口
# --------------------------------------------------------------------------- #
def sample_windows(clips: Sequence[Clip], n: int, win: int = WIN,
                   gen: Optional[torch.Generator] = None,
                   balance: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """抽 `n` 个窗口。`balance=True` 时一半窗口**保证含切点**（否则正样本太稀）。

    返回 `(x (n, win, dim), y (n, win))`，`y` 用 `-100` 标 ignore（与 `masked_ce` 口径一致）。
    """
    g = gen or torch.Generator()
    xs, ys = [], []
    n_pos_clips = [c for c in clips if c.n_pos > 0]
    for i in range(n):
        want_pos = balance and (i % 2 == 0)
        pool = n_pos_clips if (want_pos and n_pos_clips) else list(clips)
        c = pool[int(torch.randint(len(pool), (1,), generator=g))]
        if c.frames <= win:
            s0 = 0
        elif want_pos:
            # 让窗口中心对准某个切点（否则正样本落在窗口外的概率很高）
            pos_idx = np.flatnonzero(c.y == 1)
            j = int(torch.randint(len(pos_idx), (1,), generator=g))
            s0 = int(np.clip(pos_idx[j] - win // 2, 0, max(0, c.frames - win)))
        else:
            s0 = int(torch.randint(max(1, c.frames - win), (1,), generator=g))
        seg_x = c.x[s0:s0 + win]
        seg_y = c.y[s0:s0 + win]
        if seg_x.shape[0] < win:                       # 短素材补零，标签补 ignore
            pad = win - seg_x.shape[0]
            seg_x = np.concatenate([seg_x, np.zeros((pad, c.dim), np.float32)], 0)
            seg_y = np.concatenate([seg_y, np.full(pad, -1, np.int8)], 0)
        xs.append(seg_x)
        ys.append(seg_y)
    x = torch.from_numpy(np.stack(xs).astype(np.float32))
    y = torch.from_numpy(np.stack(ys).astype(np.int64))
    return x, torch.where(y == -1, torch.full_like(y, -100), y)


# --------------------------------------------------------------------------- #
@dataclass
class CutsDS:
    """`train.py` 期望的形状：`ds.train` 给训练批次，`ds.test` 是"整条素材"的可迭代对象。"""

    name: str
    train_clips: List[Clip]
    test_clips: List[Clip]
    dim: int

    def batch(self, n: int, train: bool = True, g=None, win: int = WIN):
        return sample_windows(self.train_clips if train else self.test_clips,
                              n, win=win, gen=g)

    @property
    def test(self):
        """`train.py:evaluate` 的 cuts 分支要的是 `(x, y)` 逐条迭代。"""
        return [(torch.from_numpy(c.x), torch.from_numpy(c.y.astype(np.int64)))
                for c in self.test_clips]


def make_cuts(holdout: Sequence[str] = ("bbc-05", "bbc-07"),
              root: Path = FEAT_ROOT) -> CutsDS:
    """BBC 训（11 − 留出）→ BBC 留出 + SHOT 全量当测试。

    `holdout` 用 **id**（`bbc-05`），不是文件名 —— 记忆里记着「按 (frames,fps) 配对会把
    bbc-05 配到另一集 ⇒ 假 F1 2.2」。
    """
    bbc = load_split("bbc", root)
    shot = load_split("shot", root)
    hold = set(holdout)
    tr = [c for c in bbc if c.id not in hold]
    te = [c for c in bbc if c.id in hold] + shot
    if not tr:
        raise ValueError(f"holdout={holdout} 把 BBC 全部排除了")
    return CutsDS(name="cuts", train_clips=tr, test_clips=te, dim=bbc[0].dim)


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    bbc = load_split("bbc")
    shot = load_split("shot")
    print(f"BBC  {len(bbc)} 段  dim={bbc[0].dim}  "
          f"frames {min(c.frames for c in bbc)}~{max(c.frames for c in bbc)}  "
          f"pos {sum(c.n_pos for c in bbc)}")
    print(f"SHOT {len(shot)} 段  dim={shot[0].dim}  "
          f"frames {min(c.frames for c in shot)}~{max(c.frames for c in shot)}  "
          f"pos {sum(c.n_pos for c in shot)}")
    print(f"fps: BBC {sorted({c.fps for c in bbc})}  SHOT {sorted({c.fps for c in shot})}")
    ds = make_cuts()
    print(f"\n训练 {len(ds.train_clips)} 段 / 测试 {len(ds.test_clips)} 段")
    x, y = ds.batch(8)
    print(f"批次 x{tuple(x.shape)} y{tuple(y.shape)}  "
          f"正样本 {int((y == 1).sum())}  ignore {int((y == -100).sum())}")
    print(f"正样本率 {(y == 1).float().mean():.4f}  （不均衡 ⇒ balance=True 有必要）")
