#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_decay.py —— **"允许多少衰减"才不至于把记忆弄没？**

`A = D·R` 里 `D` 一旦有衰减，`W_h = A∘P_m` 的每个方向就按 `d_i` 掉。记忆任务要把
`k` 步前的一个数原样保住，所以 `d` 掉一点就少一截。这个脚本把 `D` **冻成均匀的 d**
（不让它学），扫 d，看 `echo(k=32)` 什么时候塌 —— 这是 `λ` 的标定实验，不是调参。

    python probe_decay.py

产物：`runs/probe_decay.jsonl`
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from models import build                                        # noqa: E402
from train import DEV, run_one                                  # noqa: E402

OUT = HERE / "runs" / "probe_decay.jsonl"
LAM = 4.0
DS = [1.0 - 1e-6, 0.999, 0.995, 0.99, 0.98, 0.95, 0.90]


def force_uniform_d(model, d: float, lam: float):
    """把 `s` 设成让所有 `d_i = d`，并冻住（不给梯度）。"""
    p = (-torch.log(torch.tensor(d, dtype=torch.float32)) / lam).clamp(1e-9, 1 - 1e-9)
    s = torch.log(p / (1 - p))
    model.s.data = torch.full_like(model.s.data, float(s))
    model.s.requires_grad_(False)
    return model


def main():
    rows = []
    torch.manual_seed(0)
    for d in DS:
        m = build("trnn_dr", 2, 64, 1, seed=0, n2=8, dr_lam=LAM)
        force_uniform_d(m, d, LAM)
        # 用 run_one 走同一条训练链，但模型已经建好 —— 这里直接手写一遍最小循环，
        # 保证冻住的 s 不被重置。
        import torch.nn.functional as F
        import tasks as T
        cfg, gen_batch, meta = T.make("echo", batch=128, T=64, k=32)
        m = m.to(DEV)
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=3e-3)
        g = torch.Generator().manual_seed(13)
        for _ in range(1500):
            xb, yb = gen_batch(128, train=True, g=g)
            o, _ = m(xb.to(DEV))
            loss = F.mse_loss(o, yb.to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        ev = T.make("echo", T=64, k=32)[1](256, train=False,
                                           g=torch.Generator().manual_seed(999))
        with torch.no_grad():
            o, _ = m(ev[0].to(DEV))
            y = ev[1].to(DEV)
            h = o.shape[1] // 2
            r2 = float(1 - F.mse_loss(o[:, h:], y[:, h:]) / y[:, h:].var())
        sp = m.spectrum()
        rows.append({"uniform_d": d, "r2_tail": r2, "cond": sp["cond_A"],
                     "inv_gain": sp["inv_gain"]})
        print(f"d={d:.5f}  echo(k=32) R²={r2:+.4f}  cond={sp['cond_A']:.2f}  "
              f"‖A⁻¹‖={sp['inv_gain']:.2f}", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
