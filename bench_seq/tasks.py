#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tasks.py —— 五个任务，覆盖「RNN 被用在什么类型上」的四类。

选任务的依据（网上查到的标准基准，见 `docs/TRNN-vs-RNN-实验-20261205.md` 的文献表）：

| 任务 | 出处 | 考的是 | 对 TRNN 的预期 |
|---|---|---|---|
| `echo` | 本文档（`copy` 的**稠密监督**版） | **纯记忆深度**：输出 k 步之前的那个数 | **强，但只在 k ≤ 记忆跨度内** |
| `rparity` | 本文档（`parity` 的**稠密监督**版） | **非线性状态跟踪**：到目前为止的异或 | **弱**。线性核做不了异或 |
| `copy` / `adding` | Hochreiter & Schmidhuber 1997 | 离散记忆 / 长程累加 | **本轮没跑**：两者只有末端有监督，实测 4000 步内连 LSTM 都停在"猜均值"（见文档 §5）|
| `sine` | 本文档自定（TRNN 原本的验证族） | **多频振荡外推** | **强**。正交 A 的极点天然在单位圆上 |
| `parity` | 经典（Minsky-Papert 以来） | **非线性状态跟踪**：整段比特的异或 | **弱**。线性核做不了异或 |
| `smnist` | Le et al. 2015 | **逐像素读图的分类** | 中。784 步，靠读出非线性（**本轮没跑，见文档**）|
| `cuts` | 本项目真实数据（`.feat`） | **真实视频切点** | 待测 |

前四个是合成/公开数据，第五个是真实任务。**"预期"这一列是实验前写下的**，
跑完对不上就照实写 —— 那才是这套对比的价值。
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

CACHE = Path("D:/deepseek/3-Life/dsh-video-storyboard/bench/eval/probe/cache")


# --------------------------------------------------------------------------- #
# 1. copy：记住 10 个符号，等 T 步，原样吐出
# --------------------------------------------------------------------------- #
@dataclass
class CopyCfg:
    T: int = 20                # 延迟步数
    n_sym: int = 8             # 符号数
    n_copy: int = 10           # 要复制几个
    batch: int = 32

    @property
    def d(self) -> int:
        return self.n_sym + 2  # + blank + delimiter

    @property
    def C(self) -> int:
        return self.n_sym + 1  # + blank

    @property
    def steps(self) -> int:
        return self.n_copy + (self.T - 1) + 1 + self.n_copy


def copy_batch(cfg: CopyCfg, n: int, gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """返回 (x (n,S,d), y (n,S) 只在最后 n_copy 步有值、其余 -100, 起始步号)。"""
    BLANK, DELIM = cfg.n_sym, cfg.n_sym + 1
    S = cfg.steps
    sym = torch.randint(0, cfg.n_sym, (n, cfg.n_copy), generator=gen)
    x = torch.full((n, S), BLANK, dtype=torch.long)
    x[:, : cfg.n_copy] = sym
    x[:, cfg.n_copy + cfg.T - 1] = DELIM
    y = torch.full((n, S), -100, dtype=torch.long)
    y[:, -cfg.n_copy:] = sym
    return torch.nn.functional.one_hot(x, cfg.d).float(), y, cfg.n_copy


# --------------------------------------------------------------------------- #
# 2. adding：T 步里两个标记位，输出两数之和
# --------------------------------------------------------------------------- #
@dataclass
class AddingCfg:
    T: int = 100
    batch: int = 64
    d: int = 2
    C: int = 1


def adding_batch(cfg: AddingCfg, n: int, gen: torch.Generator):
    T = cfg.T
    v = torch.rand(n, T, generator=gen)
    m = torch.zeros(n, T)
    i1 = torch.randint(0, T // 2, (n,), generator=gen)
    i2 = torch.randint(T // 2, T, (n,), generator=gen)
    m[torch.arange(n), i1] = 1.0
    m[torch.arange(n), i2] = 1.0
    x = torch.stack([v, m], dim=-1)
    y = (v * m).sum(1, keepdim=True)                      # (n,1)
    return x, y


# --------------------------------------------------------------------------- #
# 3. sine：多频振荡外推
# --------------------------------------------------------------------------- #
@dataclass
class SineCfg:
    T: int = 200
    n_freq: int = 3
    batch: int = 64
    noise: float = 0.01
    d: int = 1
    C: int = 1
    f_lo: float = 0.02
    f_hi: float = 0.12


def _sine_signal(n: int, T: int, cfg: SineCfg, gen: torch.Generator) -> torch.Tensor:
    """每条序列 K 个随机频率 + 随机相位，叠加。返回 (n, T+1)。"""
    f = cfg.f_lo + (cfg.f_hi - cfg.f_lo) * torch.rand(n, cfg.n_freq, 1, generator=gen)
    ph = 2 * math.pi * torch.rand(n, cfg.n_freq, 1, generator=gen)
    amp = 0.5 + torch.rand(n, cfg.n_freq, 1, generator=gen)
    t = torch.arange(T + 1).float().view(1, 1, -1)
    s = (amp * torch.sin(2 * math.pi * f * t + ph)).sum(1)
    s = s / s.std(dim=1, keepdim=True).clamp_min(1e-6)
    if cfg.noise > 0:
        s = s + cfg.noise * torch.randn_like(s)
    return s


def sine_batch(cfg: SineCfg, n: int, gen: torch.Generator):
    s = _sine_signal(n, cfg.T, cfg, gen)                  # (n, T+1)
    x = s[:, :-1].unsqueeze(-1)                           # (n,T,1)
    y = s[:, 1:].unsqueeze(-1)                            # (n,T,1) 下一步
    return x, y


# --------------------------------------------------------------------------- #
# 2.5 echo：稠密监督的"延迟复制"。**每个时刻都要吐出 k 步之前的那个数。**
#
# 为什么用它替掉 copy：copy 只有末端 10 个位置有监督，梯度信号稀疏，4000 步内 LSTM
# 都学不动；echo 每一步都有监督，1500 步就能分出高下，而且它量的东西更纯 ——
# **就是"状态里能存住几步"**，正好对上 TRNN 的 K/(2n) 记忆跨度。
# --------------------------------------------------------------------------- #
@dataclass
class EchoCfg:
    k: int = 8                 # 延迟步数
    T: int = 64
    batch: int = 64
    d: int = 2                 # [x_t, 1]：常数列给线性读出兜底
    C: int = 1


def echo_batch(cfg: EchoCfg, n: int, gen: torch.Generator):
    z = torch.rand(n, cfg.T + cfg.k, generator=gen) * 2 - 1      # U[-1,1)
    x = torch.stack([z[:, cfg.k:], torch.ones(n, cfg.T)], dim=-1)  # (n,T,2)
    y = z[:, : cfg.T].unsqueeze(-1)                               # (n,T,1)：k 步之前
    return x, y


# --------------------------------------------------------------------------- #
# 3.5 rparity：**稠密监督**的"到目前为止的异或"
# --------------------------------------------------------------------------- #
@dataclass
class ParityCfg:
    T: int = 32
    batch: int = 64
    d: int = 2          # [bit, 1]：留一个常数列给线性读出当偏置
    C: int = 2


def parity_batch(cfg: ParityCfg, n: int, gen: torch.Generator):
    """`y_t = XOR(b_0..b_t)`：每一步都要出，稠密监督。只用前半段测（后半段见 evaluate）。"""
    b = torch.randint(0, 2, (n, cfg.T), generator=gen).float()
    x = torch.stack([b, torch.ones_like(b)], dim=-1)          # (n,T,2)
    y = (torch.cumsum(b, 1) % 2).long()                        # (n,T)
    return x, y


# --------------------------------------------------------------------------- #
# 4. sMNIST：784 步逐像素分类
# --------------------------------------------------------------------------- #
class SMNIST:
    d, C = 1, 10

    def __init__(self, root: str = "D:/tmp/mnist", permute: bool = False, seed: int = 0):
        self.perm = None
        self.train = self._load(root, True)
        self.test = self._load(root, False)
        if permute:                                       # pMNIST：固定一个像素顺序
            g = np.random.default_rng(seed)
            self.perm = g.permutation(784)
            self.train = (self.train[0][:, self.perm], self.train[1])
            self.test = (self.test[0][:, self.perm], self.test[1])

    @staticmethod
    def _load(root: str, train: bool):
        r = Path(root)
        # 支持两种目录：原始 idx 文件，或已经导出的 npz
        npz = r / ("train.npz" if train else "test.npz")
        if npz.exists():
            z = np.load(npz)
            return torch.from_numpy(z["x"]).float(), torch.from_numpy(z["y"]).long()
        from torchvision import datasets, transforms      # 只在没 npz 时用它
        ds = datasets.MNIST(root=str(r), train=train, download=True,
                            transform=transforms.ToTensor())
        x = torch.stack([a for a, _ in ds]).view(-1, 784) * 255.0
        y = torch.tensor([b for _, b in ds])
        return x, y

    def batch(self, train: bool, n: int, gen: torch.Generator):
        x, y = self.train if train else self.test
        i = torch.randint(0, x.shape[0], (n,), generator=gen)
        return x[i].unsqueeze(-1), y[i]


# --------------------------------------------------------------------------- #
# 5. cuts：真实视频切点（复用 P0 已经抽好的 .feat，零解码）
# --------------------------------------------------------------------------- #
class Cuts:
    """逐帧二分类。**输入只用 12 个活维**（去掉 dt / age，与现役模型一致）。"""

    d, C = 14, 1
    LIVE = [i for i in range(14) if i not in (12, 13)]

    def __init__(self, cache: Path = CACHE, sets=("bbc",), holdout=2, seed: int = 0):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "storyboard"))
        from feat_io import read_feat

        files = []
        for s in sets:
            files += sorted((Path(cache) / s).glob("*.feat"))
        cases = [read_feat(p) for p in files]
        g = np.random.default_rng(seed)
        idx = g.permutation(len(cases))
        self.test_ids = {cases[i].id for i in idx[:holdout]}
        tr = [cases[i] for i in idx[holdout:]]
        te = [cases[i] for i in idx[:holdout]]

        allx = np.concatenate([c.X[:, self.LIVE] for c in tr], 0)
        self.mu = allx.mean(0)
        self.sd = np.maximum(allx.std(0), 1e-6)
        self.train = [(self._x(c), torch.from_numpy(c.y.astype(np.int64))) for c in tr]
        self.test = [(self._x(c), torch.from_numpy(c.y.astype(np.int64))) for c in te]

    def _x(self, c) -> torch.Tensor:
        x = ((c.X[:, self.LIVE] - self.mu) / self.sd).clip(-8, 8)
        return torch.from_numpy(x.astype(np.float32))

    def batch(self, n: int, train: bool = True, g: torch.Generator | None = None):
        """切成 240 帧的小段（与现役 CfC 的 seg 同长），段内保持时间连续。

        ⚠️ 参数顺序必须与 `copy/adding/sine/echo` 的 `gen_batch(n, train, g)` 一致 ——
        一开始写成 `(train, n, gen)`，调用方按位置传 `n` 就撞成 `multiple values for 'train'`。
        """
        gen = g if g is not None else torch.Generator().manual_seed(17)
        data = self.train if train else self.test
        seg = 240
        xs, ys = [], []
        for _ in range(n):
            c, y = data[int(torch.randint(0, len(data), (1,), generator=gen))]
            if c.shape[0] <= seg:
                xs.append(c)
                ys.append(y)
                continue
            s = int(torch.randint(0, c.shape[0] - seg, (1,), generator=gen))
            xs.append(c[s: s + seg])
            ys.append(y[s: s + seg])
        L = max(a.shape[0] for a in xs)
        X = torch.zeros(len(xs), L, self.d - 2)
        Y = torch.full((len(xs), L), -100, dtype=torch.long)
        for i, (a, b) in enumerate(zip(xs, ys)):
            X[i, : a.shape[0]] = a
            Y[i, : b.shape[0]] = b
        return X, Y


# --------------------------------------------------------------------------- #
def make(name: str, batch: int = 0, **kw):
    """统一入口：(task_obj, x_batch_fn, meta)。"""
    if name == "copy":
        cfg = CopyCfg(**(kw or {}))
        if batch:
            cfg.batch = batch
        gen = torch.Generator().manual_seed(1234)

        def gen_batch(n, train=True, g=None):
            return copy_batch(cfg, n, g or gen)
        return cfg, gen_batch, {"d": cfg.d, "C": cfg.C, "steps": cfg.steps,
                                "loss": "ce", "y_offset": cfg.n_copy}
    if name == "adding":
        cfg = AddingCfg(**(kw or {}))
        if batch:
            cfg.batch = batch

        def gen_batch(n, train=True, g=None):
            return adding_batch(cfg, n, g or torch.Generator().manual_seed(7))
        return cfg, gen_batch, {"d": 2, "C": 1, "steps": cfg.T, "loss": "mse", "y_offset": 0}
    if name == "sine":
        cfg = SineCfg(**(kw or {}))
        if batch:
            cfg.batch = batch

        def gen_batch(n, train=True, g=None):
            return sine_batch(cfg, n, g or torch.Generator().manual_seed(11))
        return cfg, gen_batch, {"d": 1, "C": 1, "steps": cfg.T, "loss": "mse", "y_offset": 0}
    if name == "echo":
        cfg = EchoCfg(**(kw or {}))
        if batch:
            cfg.batch = batch

        def gen_batch(n, train=True, g=None):
            return echo_batch(cfg, n, g or torch.Generator().manual_seed(3))
        return cfg, gen_batch, {"d": 2, "C": 1, "steps": cfg.T, "loss": "mse", "y_offset": 0}
    if name == "parity":
        cfg = ParityCfg(**(kw or {}))
        if batch:
            cfg.batch = batch

        def gen_batch(n, train=True, g=None):
            return parity_batch(cfg, n, g or torch.Generator().manual_seed(5))
        return cfg, gen_batch, {"d": 2, "C": 2, "steps": cfg.T, "loss": "ce_dense", "y_offset": 0}
    if name in ("smnist", "pmnist"):
        ds = SMNIST(**(kw or {}), permute=(name == "pmnist"))
        return ds, ds.batch, {"d": 1, "C": 10, "steps": 784, "loss": "ce_cls", "y_offset": 0}
    if name == "cuts":
        ds = Cuts(**(kw or {}))
        return ds, ds.batch, {"d": 12, "C": 1, "steps": 240, "loss": "ce_seg", "y_offset": 0}
    raise ValueError(name)
