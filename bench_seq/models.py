#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""models.py —— 把 TRNN 写成一个**能直接和 RNN 对拍**的神经网络，外加三个基线。

## 一句话：TRNN 就是「W_h 被约束成 A∘P_m、且不带 tanh」的普通 RNN

把 TRNN 的两条支路展开：

    h_t = A · [ P_m h_{t-1} ;  P_in x_t ]          # 原式（K = 2k + 2n）
        = (A·P_m) h_{t-1} + (A·P_in) x_t           # 同一个式子，换个写法
        =       W_h h_{t-1} +     W_x x_t

**数学上逐位相等**，但这样写有三个好处：

1. 每步只有一次 `(B,K)@(K,K)`，和 vanilla RNN 的循环项**完全同构** ⇒ 控制变量对比时，
   唯一的差别就是「W_h 怎么来的」和「有没有激活」，不掺实现差异。
2. `W_h = A @ P_m` 是个 K×K 矩阵，可以算一次缓存（A 每次 forward 合成一次，代价可忽略）。
3. 于是对比变成一句人话：**「把循环矩阵锁成『正交旋转 × 固定低通』、再去掉 tanh」，值不值？**

## 五个变体（共用同一个读出）

| 名字 | 循环 | 循环矩阵 | 激活 | 想回答 |
|---|---|---|---|---|
| `rnn` | `tanh(Wx x + Wh h + b)` | 自由 | tanh | 基线 |
| `gru` / `lstm` | 门控 | 自由 | 门控 | 强基线 |
| `orth` | `tanh(Wx x + A h + b)` | **正交** | tanh | 「正交」本身值多少 |
| `trnn_tanh` | `tanh(Wx x + A P_m h + b)` | **正交×低通** | tanh | 「正交×低通」值多少 |
| `trnn` | `Wx x + A P_m h + b` | **正交×低通** | **无** | 再去掉激活值不值 |

`orth` 是把 TRNN 拆开的第一刀（正交但不低通），`trnn` vs `trnn_tanh` 是第二刀（要不要激活）。
**这两刀是这套实验的全部意义** —— 否则"TRNN 比 RNN 差"只是"线性模型比非线性模型差"。

## 关于 A：**只要求可逆，不要求正交**（2026-12-05 用户纠正）

原始需求只有一条：**A 可逆**（这样 `A⁻¹` 能把过去剥回来）。正交是上一个会话为了
"回溯不放大误差"自己加的手段 —— 因为正交 ⇒ `cond(A)≡1` ⇒ `‖A⁻¹‖=1`。

但它有代价，而且是实测出来的：**正交 A 的特征值全在单位圆上，一个都不衰减**，
所以模型学不到"遗忘"（`echo` k=32 上 `orth` 0.647 vs `trnn` 0.996 就是低通的功劳，
而 `rparity` 上 `orth` 0.51 vs `rnn` 1.00 是正交的代价）。见
`docs/TRNN-vs-RNN-实验-20261205.md` §4.3 / §5。

所以 A 改成 **`A = D · R`**：

    D = diag( exp(−λ·σ(s)) )   ← 每个方向一个衰减率，s 自由学
    R = 正交（Cayley 参数化）    ← 只负责"转"

- **可逆**：`det(A) = Π d_i · det(R)`，`d_i > 0` ⇒ 恒非零 ⇒ **A 永远可逆**，这就是原始要求。
- **衰减有硬上界**：`d_i ∈ [e^{−λ}, 1]` ⇒ `cond(A) ≤ e^λ`。
  于是 `‖A⁻¹‖ ≤ e^λ` —— 回溯误差最多放大 `e^λ` 倍，`λ` 就是"允许多少遗忘"的旋钮。
- **`λ = 0` 退化成纯正交**（`d ≡ 1`），逐位等于上一轮的 `trnn` / `orth`。

### D 的初值：**几何阶梯**，不是"全部等于 1"

第一版把 64 个 `d_i` 一律初始化成 0.788（λ=2），结果训练完还是 0.713~0.783 —— **谱没拉开**。
原因是 `log d = −λ·σ(s)` 在 `σ≈0` 附近梯度极小，模型推不动。

改成 **S4/HiPPO 那一族的做法：从一开就铺一条几何阶梯**

    d_i = exp( −λ · i/(K−1) ),   i = 0..K−1

⇒ K 个方向自带 K 个时间尺度，跨度正好 `λ`：λ=2 → 1~7 步、λ=4 → 1~55 步、λ=6 → 1~400 步。
于是 **`λ` 直接就是"这层状态能记多久"**，可以拿它做可验证的预测（见 `run_dr.py`）。
`dr_init=<float>` 可退回"全部相等"的旧初值做对照。

`λ` 扫三档：2 / 4 / 6（λ=0 就是纯正交，用旧 `trnn` 的结果当对照）。

## `trnn_iso`：**逐元素 + 单调单射**的非线性（2026-12-08，用户的方案）

用户手稿：`m_t --φ--> M'_t --> 输出`，`M'_t --FFT低通--> M_t` 回循环；
`φ` **逐元素**、**必须单射**（可逆的前提）、「一阶导恒正或恒负」。

实现（参数逐元素共享，只有 2~3 个）：

    φ(x) = α + a·x + b·s·tanh(x/s) + c·x²        s = 时间常数（弯曲尺度）
    α = R·tanh(d_raw)                  ← **零阶项**（手稿里的 α），|α| ≤ R，初值 0
    s = exp(clamp(log_s,−2,2)) ∈ [0.135, 7.4]  ← **时间常数**，初值 1（⇒ 退化成 tanh(x)）
    a = softplus(a_raw)                ∈ (0, ∞)      ← 导数有**正下界**的根
    b = a·0.25·tanh(b_raw)             ∈ (−a/4, a/4)，**初值严格 0**
    c = (a / 8R)·tanh(c_raw)           ← **硬夹住**：|c| ≤ a/(8R)

⇒ `φ'(x) = a + b·sech²(x/s) + 2c·x ≥ a − |b| − 2|c|·R ≥ a − a/4 − a/4 = a/2 > 0`
（只要 `|x| ≤ R`，默认 R=4）。

### 时间常数 s：写成 `b·s·tanh(x/s)`，**下界与 s 无关**

`d/dx [b·s·tanh(x/s)] = b·sech²(x/s)`，**s 在求导时被约掉了** ⇒ 导数下界仍是 `a/2`，
所以 s 可以随便学、不会破坏单射。s 的作用：**决定"在多大的 x 上开始弯"**。

第一版没有 s（等价 s=1），实测**加了 φ 和没加几乎一样**（echo 0.9953 vs 0.9948）。
原因很好懂：**状态经过低通投影后幅度只有 ~0.7，而 tanh 在 |x|<1 时几乎就是直线** ——
所以那个"非线性"从来没进过弯曲区，等于没加。**s 就是用来把它拉进弯曲区的旋钮。**

### 零阶项 α 为什么可以加、而且**必须**补

手稿写的是 `α + b·M + c·M² + d·M³`，**有 α**。第一版我漏了（只写了 `a·x + b·tanh + c·x²`）。
补它的理由和风险：

- **不影响单射**：平移不改导数，`φ'` 与 α 无关 ⇒ 单调、可逆都保住。
- **但会影响"稳不稳"**：α 是每轮都往状态里加的一个固定偏移，且它要经过低通投影再回循环。
  α 太大 ⇒ 状态整体挪出 `[-R, R]` ⇒ 导数下界失效 ⇒ 回溯放大。所以夹在 `|α| ≤ R`。
- **初值必须是 0**，否则"加了 α"会和"换了初始化"混在一起。

`α` 的作用是给单调函数一个**不对称的偏置**：`a·x + b·tanh(x)` 在 b≠0 时已不对称，
但 α 提供的是"平移"那种不对称 —— 让状态的工作点能离开 0 附近，去利用 tanh 某一侧的弯曲。

**b 为什么允许为负、而不写成 softplus**：`softplus(−8)≈3.4e-4`，初值就**不是**严格恒等
（实测 23 步累积出 1.4e-3 的偏差）；而把初值压到 −20 让梯度 2e-9 ⇒ b 永远学不动。
`b = a·0.25·tanh(b_raw)` 初值正好 **0**（⇒ φ(x)=x 严格成立），且 `∂b/∂b_raw = a/4 > 0` 能学。
代价是 b 可为负，所以 c 的夹子从 a/(4R) 收到 **a/(8R)**，下界仍是 a/2。

### 为什么要夹平方项

`c·x²` 的导数是 `2c·x`，在**负半轴是负的**。若 c 自由，`φ'` 会在 x→−∞ 时变负 ⇒
**单调性破 ⇒ 单射破 ⇒ 可逆破**。所以 c 不是自由参数，它的上界由 `a` 和定义域 R 决定。

### 为什么它比 tanh 好

tanh 在饱和区是**多对一**（3.1 与 3.2 映到几乎同一个数）⇒ 反推分不清 ⇒ **不可逆**。
`φ` 严格单调 ⇒ 反推唯一 ⇒ **整条链的可逆性保住**（`φ⁻¹` 用牛顿迭代，单调保证收敛）。

### 初值是恒等

`a_raw = log(e−1)`（⇒ a=1）、`b_raw = −8`（⇒ b≈3e-7）、`c_raw = 0` ⇒ **`φ(x) ≈ x`**，
所以 `trnn_iso` 在初始化时**逐位等于**同参数的纯线性模型（单测钉住），它是**纯增量**。

## 保留原架构到什么程度

- `P_m` **是固定的酉 DFT 低通矩阵**（取 k 个内部频点、re_im 展开成 2k 维、排除端点），
  **不学、不占参数** —— 这是"频域先验"的唯一残留。已数值验证 `P_m P_mᵀ = I` ⇒ ‖P_m‖=1
  ⇒ ‖W_h‖ ≤ 1 ⇒ 无激活也不会炸。
- `A` 是 K×K 正交阵，Cayley 参数化（`P → W=P−Pᵀ → A=(I+W)⁻¹(I−W)`），cond ≡ 1，只学上三角。
- `P_in`（`2n` 维输入编码）**改成可学习线性层**：通用任务的输入不是"沿某轴采样的信号"，
  对 d 维向量做 FFT 没有语义（论证见 `docs/方案-storyboard切点-20261205.md` §2.1）。
  ⚠️ 这是对原架构**唯一的实质改动**。方向是**放宽**（原版 `2n` 是硬容量约束），
  所以它只会让 TRNN 更强，不会放水给基线。
- `2n + 2k = K` 的维度账照旧：`P_in` 出 2n、`P_m` 出 2k、拼起来正好 K。
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# P_m：固定的酉 DFT 低通（re_im 口径），与 cell.py 的 lowpass 逐位对应
# --------------------------------------------------------------------------- #
def dft_lowpass(K: int, k: int, exclude_endpoints: bool = True,
                scale: float = math.sqrt(2.0)) -> torch.Tensor:
    """返回 **(2k, K)** 的实矩阵，作用 `R^K → R^{2k}`：`v ↦ [Re c_S ; Im c_S]`，c = rfft(v)/√K。

    ## `scale=√2` 是必须的（这是本轮挖出来的一个真问题）

    `cell.py` 的 `lowpass` 直接返回 `[Re c; Im c]`。但**实信号**的单边谱里，内部频点
    的 `|c|²` 在 Parseval 恒等式里要算**两份**，所以按 re_im 拼出来的向量，范数只有
    原信号的 `1/√2`。于是 `‖P_m‖ = 1/√2`、`‖W_h‖ ≤ 1/√2` —— **每一步都被固定衰减 30%，
    跟 K 无关**。实测（K=32/64/128、2n=4/8）：记忆半衰步数全是 **3 步**。

    把 `P_m` 乘 √2 之后，`P_m P_mᵀ = I`（在保留子空间上是等距），`‖W_h‖ = 1`，
    记忆半衰步数变成 **19 / 46 / 62 / 95**（K=32/64(2n=8)/64(2n=4)/128），
    **跟着 K/(2n) 走** —— 这才是"正交 ⇒ 不放大也不缩小，衰减只来自投影"本来的样子。

    ⇒ 默认 `scale=√2`（按设计意图）；`scale=1.0` 保留 `cell.py` 原口径，用来做那一列对照。

    - `S` 取**内部频点**（跳过 0 与 K/2）。README 硬事实 ①：端点在 re_im 口径下占 2 槽位
      只给 1 个实自由度，`rank(P_m)` 会掉，回溯立刻锁死。
    - Re/Im 对 v 都是线性的 ⇒ 整个 lowpass 可以烘成一个实矩阵，**不是近似**。
    - 行是标准正交的（|f_b| 每元素 1/√K、K 个元素）⇒ `P_m P_mᵀ = I`、‖P_m‖ = 1。
    """
    rl = K // 2 + 1
    lo, hi = (1, rl - 1) if exclude_endpoints else (0, rl)
    bins = list(range(lo, hi))[:k]
    if len(bins) != k:
        raise ValueError(f"K={K} 只有 {len(bins)} 个可用内部频点，要 {k} 个")
    n = torch.arange(K, dtype=torch.float64)
    rows = []
    for b in bins:
        f = torch.exp(-2j * math.pi * b * n / K) / math.sqrt(K) * scale   # ⚠️ scale 必须乘上
        rows.append(f.real.float())
        rows.append(f.imag.float())
    P = torch.stack(rows, dim=0)                          # (2k, K)
    return P


# --------------------------------------------------------------------------- #
# 正交参数化：Cayley（与 constraints.py / torch_cell.py 同一套）
# --------------------------------------------------------------------------- #
def skew_to_A(P: torch.Tensor) -> torch.Tensor:
    W = P - P.T
    I = torch.eye(P.shape[0], dtype=P.dtype, device=P.device)
    return torch.linalg.solve(I + W, I - W)


def expm_to_A(P: torch.Tensor) -> torch.Tensor:
    """`A = expm(P − Pᵀ)`。也是正交（`expm` 把反对称映到 SO(n)`），但**能到达本征值 −1**。

    为什么需要这一档：README 硬事实 ② 写着「Cayley 覆盖不到本征值 −1」。
    而 running parity 需要的正是**一次翻转**（`h ← 1 − h`），对应本征值 −1。
    所以 `orth`（Cayley）在 parity 上只有 0.51 —— 这可能是**参数化**的锅，不是正交的锅。
    `matrix_exp` 能到 −1，于是可以保住"正交 ⇒ cond≡1 ⇒ 记忆"的同时做翻转。
    """
    W = P - P.T
    return torch.matrix_exp(W)


def random_skew(K: int, scale: float = 0.6, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    U = torch.randn(K, K, generator=g) * scale
    return torch.triu(U - U.T, diagonal=1)


# --------------------------------------------------------------------------- #
# 读出：**所有模型共用**，不许哪个多一层 MLP
# --------------------------------------------------------------------------- #
class Readout(nn.Module):
    """读出。`hidden=0` 是纯线性（之前所有实验都用它）；`hidden>0` 加一层 tanh + 线性。

    ⚠️ 之前 `trnn` 的 parity 是 0.502 —— **那是因为"线性循环 + 线性读出"整体就是线性映射**，
    parity（异或）不是线性可分的。这不等于"A 没存住信息"。要分开这两件事，必须给读出加非线性。
    """

    def __init__(self, H: int, C: int, hidden: int = 0):
        super().__init__()
        self.fc = (nn.Sequential(nn.Linear(H, hidden), nn.Tanh(), nn.Linear(hidden, C))
                   if hidden else nn.Linear(H, C))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc(h)


# --------------------------------------------------------------------------- #
# 基线
# --------------------------------------------------------------------------- #
class VanillaRNN(nn.Module):
    kind = "rnn"

    def __init__(self, d: int, H: int, C: int, hidden: int = 0):
        super().__init__()
        self.H = H
        self.Wx = nn.Linear(d, H, bias=True)
        self.Wh = nn.Linear(H, H, bias=False)
        self.out = Readout(H, C, hidden)

    def forward(self, x, h0=None):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device) if h0 is None else h0
        xs = self.Wx(x)                                  # (B,T,H)，含 bias
        WhT = self.Wh.weight.T.contiguous()
        hs = []
        for xt in xs.unbind(1):                          # list+stack 比 hs[:,t]= 快 2×
            h = torch.tanh(torch.addmm(xt, h, WhT))
            hs.append(h)
        hs = torch.stack(hs, 1)
        return self.out(hs), hs

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class PeriodicReadout(nn.Module):
    """周期读出：`[sin(πk z), cos(πk z)]`，z = 线性投影。

    为什么需要它：`probe_parity.py` 实测到 `trnn` 的状态里 **`R²(Σb)=1.0000`**
    （"这一串有几个 1"一毫不差地线性可读），但 parity = Σb mod 2 **不是线性的**，
    线性读出只能到 0.538，一层 tanh MLP 也只能到 0.596（tanh 有界光滑，做不出周期台阶）。

    `cos(π·z)` 天然就是 `(-1)^z`：只要 z ≈ Σb，它直接给出奇偶。所以**取模应该放在读出端**，
    而不是往循环里塞非线性（那样会破坏可逆）。
    """

    def __init__(self, H: int, C: int, rank: int = 16, kmax: int = 2):
        super().__init__()
        self.proj = nn.Linear(H, rank)
        self.ks = list(range(1, kmax + 1))
        self.out = nn.Linear(rank * 2 * len(self.ks), C)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.proj(h)                                  # (B,T,rank)
        feats = []
        for k in self.ks:
            a = math.pi * k * z
            feats += [torch.sin(a), torch.cos(a)]
        return self.out(torch.cat(feats, dim=-1))


class GatedRNN(nn.Module):
    """GRU / LSTM，用 torch 内置（比自己手写稳，也是所有人认的强基线）。"""

    def __init__(self, d: int, H: int, C: int, kind: str = "gru", hidden: int = 0):
        super().__init__()
        self.kind, self.H = kind, H
        cls = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = cls(d, H, batch_first=True)
        self.out = Readout(H, C, hidden)

    def forward(self, x, h0=None):
        hs, _ = self.rnn(x)
        return self.out(hs), hs

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------------- #
# TRNN 家族
# --------------------------------------------------------------------------- #
class TRNNBase(nn.Module):
    """`h_t = act( W_x x_t + W_h h_{t-1} + b )`。

    `free_h=True`  ⇒ `W_h = A`（自由正交，= `orth`）
    `free_h=False` ⇒ `W_h = A[:, :2k] @ P_m`（TRNN 的约束）
    `act='none'`   ⇒ 线性核（TRNN 原样）
    """

    def __init__(self, d: int, H: int, C: int, *, n2: int = 8, free_h: bool = False,
                 act: str = "none", seed: int = 0, pm_scale: float = math.sqrt(2.0),
                 dr_lam: float = 0.0, dr_init: float | None = None,
                 orth_param: str = "cayley", gain: bool = False,
                 iso_sq: bool = True, iso_R: float = 4.0, out_hidden: int = 0,
                 out_periodic: int = 0):
        super().__init__()
        self.H, self.d, self.n2 = H, d, n2
        self.free_h, self.act_name = free_h, act
        self.dr_lam = float(dr_lam)
        if orth_param not in ("cayley", "expm"):
            raise ValueError(orth_param)
        self.orth_param = orth_param
        # 可学标量增益：`h = tanh( g · (Wx x + W_h h) )`，g = exp(log_gain)，初值 g=1。
        # 为什么需要它：正交 ⇒ 不能放大 ⇒ tanh 永远进不了饱和区 ⇒ 做不出"双稳态锁存器"
        # （parity 要的就是锁存）。给一个自由增益，模型自己决定要不要放大。
        # g=1 时乘 1.0 是精确的 ⇒ 不影响任何旧模型的逐位结果。
        self.log_gain = nn.Parameter(torch.zeros(())) if gain else None
        # 逐元素单调单射 φ（见文件头「trnn_iso」一节）
        self.iso_sq, self.iso_R = bool(iso_sq), float(iso_R)
        if act == "iso":
            self.a_raw = nn.Parameter(torch.tensor(math.log(math.e - 1.0)))  # softplus→1
            self.b_raw = nn.Parameter(torch.zeros(()))                       # ⇒ b=0
            self.c_raw = nn.Parameter(torch.zeros(())) if iso_sq else None
            self.d_raw = nn.Parameter(torch.zeros(()))                  # 零阶 α，初值 0
            self.log_s = nn.Parameter(torch.zeros(()))                  # 时间常数 s，初值 1
        else:
            self.a_raw = self.b_raw = self.c_raw = self.d_raw = self.log_s = None
        if H % 2:
            raise ValueError("H（=K）必须是偶数：2n+2k=K 要分块")
        self.k = (H - n2) // 2
        if 2 * self.k + n2 != H:
            raise ValueError(f"2n+2k={n2 + 2 * self.k} != K={H}")
        if not (1 <= self.k <= H // 2 - 1):
            raise ValueError(f"k={self.k} 越界（要 ≤ K/2−1：端点不放）")

        self.register_buffer("Pm", dft_lowpass(H, self.k, scale=pm_scale))   # (2k, K)
        self.P = nn.Parameter(random_skew(H, seed=seed))            # Cayley 参数（R 的）
        # D 的对数衰减参数。λ=0 时不建，保持"纯正交"逐位不变。
        # 默认初值 = **几何阶梯**（S4/HiPPO 那一族的做法）：d_i = exp(−λ·i/(K−1))，
        # 一开始就带上 K 个时间尺度，跨度恰好是 λ。全部相等的初值会被 σ 的饱和卡住（实测过）。
        if dr_lam > 0:
            if dr_init is None:
                p_ = (torch.arange(H, dtype=torch.float32) / (H - 1)).clamp(1e-3, 1 - 1e-3)
                s0 = torch.log(p_ / (1 - p_))                      # logit ⇒ σ(s0)=p_
            else:
                s0 = torch.full((H,), float(dr_init))
            self.s = nn.Parameter(s0)
        else:
            self.s = None
        self.Wx = nn.Linear(d, n2 if not free_h else H, bias=False)
        self.b = nn.Parameter(torch.zeros(H))
        self.out = (PeriodicReadout(H, C, rank=out_periodic)
                    if out_periodic else Readout(H, C, out_hidden))

    # ---- 逐元素单调单射 φ ----
    def _ab(self):
        a = torch.nn.functional.softplus(self.a_raw)
        b = a * 0.25 * torch.tanh(self.b_raw)         # ∈ (−a/4, a/4)，初值 0
        return a, b

    def _c(self, a: torch.Tensor):
        return ((a / (8.0 * self.iso_R)) * torch.tanh(self.c_raw)
                if self.c_raw is not None else None)  # |c| ≤ a/(8R)

    def _alpha(self):
        return self.iso_R * torch.tanh(self.d_raw)     # |α| ≤ R，初值 0

    def _s(self):
        return torch.exp(self.log_s.clamp(-2.0, 2.0))  # 时间常数，初值 1

    def _phi(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self._ab()
        sc = self._s()
        y = self._alpha() + a * x + b * sc * torch.tanh(x / sc)
        c = self._c(a)
        if c is not None:
            y = y + c * (x * x)
        return y

    def _phi_grad(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self._ab()
        g = a + b * (1.0 - torch.tanh(x / self._s()) ** 2)
        c = self._c(a)
        if c is not None:
            g = g + 2.0 * c * x
        return g

    @torch.no_grad()
    def phi_inv(self, y: torch.Tensor, iters: int = 25) -> torch.Tensor:
        """`φ⁻¹`：牛顿迭代。单调 ⇒ 收敛；这是"可逆"能被验证的那一半。"""
        x = y.clone()
        for _ in range(iters):
            x = x - (self._phi(x) - y) / self._phi_grad(x)
        return x

    def phi_stats(self) -> dict:
        with torch.no_grad():
            a, b = self._ab()
            a, b = float(a), float(b)
            cc = self._c(torch.tensor(a))
            c = float(cc) if cc is not None else 0.0
            g = self._phi_grad(torch.linspace(-self.iso_R, self.iso_R, 257,
                                              device=self.a_raw.device))
            return {"alpha": round(float(self._alpha()), 4),
                    "s": round(float(self._s()), 4),
                    "a": round(a, 4), "b": round(b, 4), "c": round(c, 5),
                    "grad_min": round(float(g.min()), 5),
                    "grad_max": round(float(g.max()), 4)}

    # ---- 循环矩阵 ----
    def A_(self) -> torch.Tensor:
        """`A = D · R`（行缩放）。`λ=0` 时 `s is None` ⇒ 直接返回 R，与正交版逐位一致。"""
        R = skew_to_A(self.P) if self.orth_param == "cayley" else expm_to_A(self.P)
        if self.s is None:
            return R
        d = torch.exp(-self.dr_lam * torch.sigmoid(self.s))        # (K,) ∈ [e^−λ, 1]
        return d.unsqueeze(1) * R                                  # 第 i 行乘 d_i

    def Wh(self) -> torch.Tensor:
        A = self.A_()
        if self.free_h:
            return A                                               # (K,K)
        return A[:, : 2 * self.k] @ self.Pm                        # (K,K)

    @torch.no_grad()
    def spectrum(self) -> dict:
        """诊断：衰减谱 + 条件数 + 回溯放大率。**只观测，不进计算图。**"""
        A = self.A_()
        d = (torch.exp(-self.dr_lam * torch.sigmoid(self.s)) if self.s is not None
             else torch.ones(self.H, device=A.device))
        sv = torch.linalg.svdvals(A)
        return {"d_min": float(d.min()), "d_max": float(d.max()),
                "d_mean": float(d.mean()),
                "cond_A": float(sv.max() / sv.min()),
                "inv_gain": float(1.0 / sv.min()),          # ‖A⁻¹‖ = 回溯误差放大上界
                "orth_err": float((A @ A.T - torch.eye(self.H, device=A.device)).abs().max()),
                "gain": float(torch.exp(self.log_gain)) if self.log_gain is not None else 1.0}

    def forward(self, x, h0=None):
        B, T, _ = x.shape
        h = torch.zeros(B, self.H, device=x.device) if h0 is None else h0
        A = self.A_()                                           # 每次 forward 只解一次
        if self.free_h:
            Wh = A
            w = self.Wx.weight.T                                # (d,H)
        else:
            Wh = A[:, : 2 * self.k] @ self.Pm                   # (K,K)
            w = self.Wx.weight.T @ A[:, 2 * self.k :].T         # (d,2n)@(2n,K)=(d,K)
        xs = x @ w + self.b                                     # (B,T,H)，bias 先加好
        WhT = Wh.T.contiguous()
        tanh = self.act_name == "tanh"
        act_iso = self.act_name == "iso"
        g = torch.exp(self.log_gain) if self.log_gain is not None else None
        hs = []
        for xt in xs.unbind(1):                              # list+stack 比 hs[:,t]= 快 2×
            z = torch.addmm(xt, h, WhT)                      # xt + h @ WhT
            if g is not None:
                z = z * g
            if tanh:
                h = torch.tanh(z)
            elif act_iso:
                h = self._phi(z)
            else:
                h = z
            hs.append(h)
        hs = torch.stack(hs, 1)
        return self.out(hs), hs

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class TRNN(TRNNBase):
    """原样 TRNN：线性核 + 正交 A + 固定低通。"""
    kind = "trnn"

    def __init__(self, d, H, C, *, n2=8, seed=0, pm_scale=math.sqrt(2.0), out_hidden=0):
        super().__init__(d, H, C, n2=n2, free_h=False, act="none", seed=seed,
                         pm_scale=pm_scale, out_hidden=out_hidden)


class TRNNTanh(TRNNBase):
    kind = "trnn_tanh"

    def __init__(self, d, H, C, *, n2=8, seed=0, pm_scale=math.sqrt(2.0)):
        super().__init__(d, H, C, n2=n2, free_h=False, act="tanh", seed=seed,
                         pm_scale=pm_scale)


class TRNN_Gain(TRNNBase):
    """正交 × 低通 + tanh + **可学增益**。用来验证"正交做不了 parity 是因为不能放大"。"""
    kind = "trnn_gain"

    def __init__(self, d, H, C, *, n2=8, seed=0, pm_scale=math.sqrt(2.0), gain=True):
        super().__init__(d, H, C, n2=n2, free_h=False, act="tanh", seed=seed,
                         pm_scale=pm_scale, gain=gain)


class OrthGain(TRNNBase):
    kind = "orth_gain"

    def __init__(self, d, H, C, *, n2=8, seed=0, pm_scale=math.sqrt(2.0), gain=True):
        super().__init__(d, H, C, n2=n2, free_h=True, act="tanh", seed=seed,
                         pm_scale=pm_scale, gain=gain)


class TRNN_Expm(TRNNBase):
    """`A = expm(P−Pᵀ)`：**正交、cond≡1**，但参数化能覆盖本征值 −1（Cayley 到不了）。"""
    kind = "trnn_expm"

    def __init__(self, d, H, C, *, n2=8, seed=0, pm_scale=math.sqrt(2.0), act="none",
                 out_hidden=0, out_periodic=0):
        super().__init__(d, H, C, n2=n2, free_h=False, act=act, seed=seed,
                         pm_scale=pm_scale, orth_param="expm", out_hidden=out_hidden,
                         out_periodic=out_periodic)


class TRNN_Periodic(TRNN_Expm):
    """**纯线性循环 + 周期读出**：循环一字不动（可逆保住），只把"取模"放到读出端。"""
    kind = "trnn_per"

    def __init__(self, d, H, C, *, n2=8, seed=0, pm_scale=math.sqrt(2.0), rank=16):
        super().__init__(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale,
                         out_hidden=0, out_periodic=rank)


class TRNN_Iso(TRNNBase):
    """原架构 + **逐元素单调单射** φ（`a·x + b·tanh + c·x²`，A 用 expm）。"""
    kind = "trnn_iso"

    def __init__(self, d, H, C, *, n2=8, seed=0, pm_scale=math.sqrt(2.0),
                 iso_sq=False, iso_R=4.0):
        super().__init__(d, H, C, n2=n2, free_h=False, act="iso", seed=seed,
                         pm_scale=pm_scale, orth_param="expm",
                         iso_sq=iso_sq, iso_R=iso_R)


class TRNN_Iso2(TRNN_Iso):
    """同上，但**带平方项**（c 被夹在 a/(4R) 以内 ⇒ 导数仍有下界）。"""
    kind = "trnn_iso2"

    def __init__(self, d, H, C, *, n2=8, seed=0, pm_scale=math.sqrt(2.0), iso_R=4.0):
        super().__init__(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale,
                         iso_sq=True, iso_R=iso_R)


class TRNN_DR(TRNNBase):
    """**A = D·R**：可逆，但允许学出衰减谱。`dr_lam` 是"允许多少遗忘"。"""
    kind = "trnn_dr"

    def __init__(self, d, H, C, *, n2=8, seed=0, pm_scale=math.sqrt(2.0),
                 dr_lam=2.0, dr_init=None, act="none", out_hidden=0):
        super().__init__(d, H, C, n2=n2, free_h=False, act=act, seed=seed,
                         pm_scale=pm_scale, dr_lam=dr_lam, dr_init=dr_init,
                         out_hidden=out_hidden)


class OrthRNN(TRNNBase):
    """消融：只留「正交」，去掉「低通投影」。用来分离 TRNN 的两半。"""
    kind = "orth"

    def __init__(self, d, H, C, *, n2=8, seed=0):
        super().__init__(d, H, C, n2=n2, free_h=True, act="tanh", seed=seed)


# --------------------------------------------------------------------------- #
def build(kind: str, d: int, H: int, C: int, seed: int = 0, n2: int = 8,
          pm_scale: float = math.sqrt(2.0), dr_lam: float = 2.0,
          out_hidden: int = 0) -> nn.Module:
    kind = kind.lower()
    if kind == "rnn":
        torch.manual_seed(seed)
        return VanillaRNN(d, H, C, hidden=out_hidden)
    if kind in ("gru", "lstm"):
        torch.manual_seed(seed)
        return GatedRNN(d, H, C, kind=kind, hidden=out_hidden)
    if kind == "orth":
        return OrthRNN(d, H, C, n2=n2, seed=seed, out_hidden=out_hidden)
    if kind == "trnn":
        return TRNN(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale, out_hidden=out_hidden)
    if kind == "trnn_tanh":
        return TRNNTanh(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale, out_hidden=out_hidden)
    if kind == "trnn_dr":
        return TRNN_DR(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale, dr_lam=dr_lam)
    if kind == "trnn_per":
        return TRNN_Periodic(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale)
    if kind == "trnn_iso":
        return TRNN_Iso(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale, out_hidden=out_hidden)
    if kind == "trnn_iso2":
        return TRNN_Iso2(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale, out_hidden=out_hidden)
    if kind == "trnn_gain":
        return TRNN_Gain(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale)
    if kind == "orth_gain":
        return OrthGain(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale)
    if kind == "trnn_expm":
        return TRNN_Expm(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale, out_hidden=out_hidden)
    if kind == "trnn_expm_tanh":
        return TRNN_Expm(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale, act="tanh")
    if kind == "trnn_dr_tanh":
        return TRNN_DR(d, H, C, n2=n2, seed=seed, pm_scale=pm_scale, dr_lam=dr_lam,
                       act="tanh")
    raise ValueError(f"不认识的模型 {kind}")


ALL_MODELS = ["rnn", "gru", "lstm", "orth", "trnn", "trnn_tanh",
              "trnn_dr", "trnn_dr_tanh", "trnn_expm", "trnn_expm_tanh",
              "trnn_gain", "orth_gain", "trnn_iso", "trnn_iso2", "trnn_per"]
