#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_dual_z.py —— 「分家之后，计算通道 Z 到底干了什么？」

只回答一个问题：parity 练完 1500 步，Z 里有没有东西？
三条独立证据：
  1. 参数范数：`Vz`（Z→I 的门）与读出层接在 z 上的那块，训练后是不是被压到 0（= 被优化器关掉）
  2. z 的幅度：z_t 是否有活动
  3. 线性探针：只用 z（或只用 h、或 [h;z]）做最小二乘分类，能到多少 acc
     —— 探针和模型读出是同一个假设类，所以「探针读不出」= 「模型也读不出」。

跑法： cd bench_seq && python probe_dual_z.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tasks as T                                        # noqa: E402
from models import build                                 # noqa: E402
from train import DEV, compute_loss, masked_ce           # noqa: E402


def train(kind: str, steps: int = 1500, seed: int = 0):
    torch.manual_seed(seed)
    cfg, gen, meta = T.make("parity", batch=64)
    m = build(kind, meta["d"], 64, meta["C"], seed=seed).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(seed * 7919 + 13)
    for _ in range(steps):
        xb, yb, *_ = gen(64, train=True, g=g)
        out, _ = m(xb.to(DEV))
        loss = compute_loss(meta, out, yb.to(DEV))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    ev_cfg, ev_fn, ev_meta = T.make("parity", batch=256)
    g2 = torch.Generator().manual_seed(999)
    x, y, *_ = ev_fn(256, train=False, g=g2)
    return m, x.to(DEV), y.to(DEV)


@torch.no_grad()
def probe(model, x, y, name: str):
    """后半段（与 evaluate 同口径）做最小二乘分类；返回 acc 与各通道的范数。"""
    out, hs = model(x)
    acc_model = (out[:, y.shape[1] // 2:].argmax(-1)
                 == y[:, y.shape[1] // 2:]).float().mean().item()
    H = model.H
    h = hs[:, :, :H]
    z = hs[:, :, H:]
    yh = y[:, y.shape[1] // 2:]
    hh = h[:, y.shape[1] // 2:]
    zz = z[:, y.shape[1] // 2:]

    def ls_acc(feat):
        X = torch.cat([feat.reshape(-1, feat.shape[-1]),
                       torch.ones(feat.shape[0] * feat.shape[1], 1, device=feat.device)], 1)
        Y = F.one_hot(yh.reshape(-1), 2).float()
        W = torch.linalg.lstsq(X, Y).solution
        pred = (X @ W).argmax(-1)
        return (pred == yh.reshape(-1)).float().mean().item()

    if z.shape[-1] == 0:
        print(f"  [{name}] 模型自带读出 acc={acc_model:.4f} | 探针 h={ls_acc(hh):.4f}（无 Z 通道）")
        return acc_model
    print(f"  [{name}] 模型自带读出 acc={acc_model:.4f} | "
          f"探针 h={ls_acc(hh):.4f}  z={ls_acc(zz):.4f}  [h;z]={ls_acc(torch.cat([hh, zz], -1)):.4f}")
    print(f"       ‖z_t‖_rms={z.norm(dim=-1).mean().item():.4f}  "
          f"‖Vz.weight‖={model.Vz.weight.norm().item():.4f}  "
          f"‖读出接 z 那块‖={model.out.fc.weight[:, H:].norm().item():.4f}")
    return acc_model


def main():
    for kind in ("trnn_iso", "trnn_dual"):
        m, x, y = train(kind)
        probe(m, x, y, kind)


if __name__ == "__main__":
    main()
