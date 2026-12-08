#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_parity.py —— 回应「A 是不是没训好」这个质疑。

## 要分开的三件事（之前被我混成一件了）

| # | 说法 | 怎么验 |
|---|---|---|
| ① | parity 的**答案**（异或）本身不是线性可分的 | 用线性读出：必然 ≈0.5，与 A 好坏无关 |
| ② | 但**奇偶所需的信息**（比如 Σb = 这一串里 1 的个数）**是线性的** | 拿 h_T 做**线性最小二乘**回归 Σb，看 R²。R² 高 ⇒ 信息在 |
| ③ | 从 Σb 到 parity 只需一个 `mod 2`（非线性） | 给读出加一层 MLP，看能不能读出 |

⇒ 如果 ②的 R² 高、而 ③的 MLP 读出能把 acc 拉起来，那就**证明"A 训得没问题，是读出不够"**，
跟循环里加不加 φ 无关。

## 表

`out=0` = 纯线性读出（之前所有实验用的）；`out=64` = 一层 tanh + 线性。

跑法：
    python probe_parity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tasks as T                                            # noqa: E402
from models import build                                     # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
T_STEPS, BATCH, STEPS, LR = 32, 128, 1500, 3e-3


def make_data(n, seed=999):
    cfg, fn, meta = T.make("parity", batch=n, T=T_STEPS)
    x, y = fn(n, train=False, g=torch.Generator().manual_seed(seed))
    return x.to(DEV), y.to(DEV)


def train(kind, out_hidden, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg, fn, meta = T.make("parity", batch=BATCH, T=T_STEPS)
    d, C = meta["d"], meta["C"]
    m = build(kind, d, 64, C, seed=seed, out_hidden=out_hidden).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed * 31 + 7)
    for _ in range(STEPS):
        xb, yb = fn(BATCH, train=True, g=g)
        xb, yb = xb.to(DEV), yb.to(DEV)
        o, _ = m(xb)
        loss = F.cross_entropy(o.reshape(-1, C), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return m


@torch.no_grad()
def evaluate(m, n=512):
    x, y = make_data(n)
    o, _ = m(x)
    h = y.shape[1] // 2
    return float((o[:, h:].argmax(-1) == y[:, h:]).float().mean())


@torch.no_grad()
def diagnose(m, n=2048):
    """取 h_T，用**线性最小二乘**分别回归 Σb 和 parity。

    - `r2_sum` 高 ⇒ 奇偶所需的线性信息确实在状态里（A 存住了）
    - `acc_lin_parity` ≈0.5 ⇒ 但线性读出读不出答案（因为 mod 2 不是线性的）
    """
    x, y = make_data(n, seed=4242)
    _, hs = m(x)
    H = hs[:, -1].double().cpu().numpy()                     # (n, 64) 最后一步状态
    bits = x[..., 0].double().cpu().numpy()                  # (n, T)
    s = bits.sum(1)                                          # Σb
    par = (s % 2)
    out = {}
    for name, tgt in (("sum", s), ("parity", par)):
        A = np.c_[H, np.ones(len(H))]
        w, *_ = np.linalg.lstsq(A, tgt, rcond=None)
        pred = A @ w
        ss = float(((tgt - tgt.mean()) ** 2).sum())
        out[f"r2_{name}"] = round(1 - float(((tgt - pred) ** 2).sum()) / ss, 4)
        if name == "parity":
            out["acc_lin_parity"] = round(float(((pred > 0.5) == (par > 0.5)).mean()), 4)
    out["sum_std"] = round(float(s.std()), 3)
    return out


def main():
    rows = []
    plan = [("trnn", 0), ("trnn", 64), ("trnn_expm", 64),
            ("rnn", 0), ("rnn", 64),
            ("lstm", 0), ("lstm", 64)]
    print(f"parity T={T_STEPS} · {STEPS} 步 · H=64 · {DEV}\n")
    print(f"{'模型':<12s}{'out':>4s}{'参数':>7s}{'acc':>8s}"
          f"{'R²(Σb)':>9s}{'R²(par)':>9s}{'线性acc':>9s}")
    print("-" * 62)
    for kind, oh in plan:
        m = train(kind, oh)
        acc = evaluate(m)
        dg = diagnose(m)
        rows.append({"model": kind, "out_hidden": oh, "params": m.n_params(),
                     "acc": round(acc, 4), **dg})
        print(f"{kind:<12s}{oh:>4d}{m.n_params():>7,}{acc:>8.3f}"
              f"{dg['r2_sum']:>9.3f}{dg['r2_parity']:>9.3f}{dg['acc_lin_parity']:>9.3f}",
              flush=True)
    p = HERE / "runs" / "probe-parity.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {p}")
    print("\n读法：`R²(Σb)` 高 = 奇偶信息**在状态里**；`acc` 高 = 真能算出来。")
    print("      如果 R²(Σb) 高而 out=0 的 acc 只有 0.5，就是**读出不够**，不是 A 没训好。")


if __name__ == "__main__":
    main()
