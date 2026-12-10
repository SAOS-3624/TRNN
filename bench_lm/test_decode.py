#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_decode.py —— `step()` 单步解码必须与 `forward()` 整段前向**逐位等价**。

这是"只喂新 token"这件事的验收：如果不等价，说明状态里漏了东西
（比如忘了给环带 `Pm`、或 Z 读的是旧 `m`）。

    python test_decode.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench_seq"))

from models import build                                             # noqa: E402

V, H, N2, B, T = 65, 64, 16, 3, 17


def check(kind: str):
    torch.manual_seed(0)
    m = build(kind, d=V, H=H, C=V, seed=0, n2=N2).eval()
    x = F.one_hot(torch.randint(0, V, (B, T)), V).float()
    with torch.no_grad():
        ref, _ = m(x)                                   # 整段：内部从零态起跑
        A = m.A_()
        state = m.init_state(B, x.device)
        outs = []
        for t in range(T):
            lg, state = m.step(x[:, t], state, A)       # 只喂第 t 个 token
            outs.append(lg)
        got = torch.stack(outs, 1)
    d = (ref - got).abs().max().item()
    print(f"{kind:22s} max|forward - step| = {d:.3e}  {'OK' if d < 2e-4 else 'FAIL'}")
    assert d < 2e-4, f"{kind} 单步与整段不等价（{d:.3e}）"


if __name__ == "__main__":
    for k in ("trnn_calc32", "trnn_calc32_legacy"):
        check(k)
    print("全部通过")
