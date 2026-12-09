#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_spec.py —— `trnn_spec`（手稿原样：两路 FFT + 可学取点）与现有档的同预算对拍。

    python run_spec.py --tasks echo,sine,parity --steps 1500 --seeds 0,1

控制变量照 `train.py` 的清单：同 H、同读出、同优化器、同 lr、同 batch、同数据 seed、
固定步数不做早停。**唯一的差别是「in 路有没有 FFT / 取点规则可不可学」**。
"""
from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tasks as T                                                    # noqa: E402
from models import build                                            # noqa: E402
from spec_model import TRNN_Spec                                    # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = HERE / "runs" / "spec.jsonl"
METRIC = {"echo": "r2_tail", "parity": "acc", "sine": "r2_tail"}
TASK_KW = {"echo": {"T": 64, "k": 32}, "sine": {"T": 128}, "parity": {"T": 32}}


def make_model(kind, d, C, H, n2, seed, out_hidden, score, in_win, zq, in_mode="fft"):
    if kind == "trnn_spec":
        return TRNN_Spec(d, H, C, n2=n2, seed=seed, in_win=in_win,
                         score=score, out_hidden=out_hidden, zq=zq, in_mode=in_mode)
    if kind == "trnn_spec_lin":            # in 路走线性层（逐帧特征向量的正确做法）
        return TRNN_Spec(d, H, C, n2=n2, seed=seed, in_win=in_win,
                         score=score, out_hidden=out_hidden, zq=zq, in_mode="linear")
    return build(kind, d, H, C, seed=seed, n2=n2, out_hidden=out_hidden)


def run_one(task, kind, *, H=64, n2=8, lr=3e-3, steps=1500, batch=128, seed=0,
            out_hidden=0, score="hybrid", in_win=8, zq=0, log_every=0,
            in_mode="fft"):
    torch.manual_seed(seed); np.random.seed(seed)
    kw = TASK_KW[task]
    cfg, gen, meta = T.make(task, batch=batch, **kw)
    d, C = meta["d"], meta["C"]
    model = make_model(kind, d, C, H, n2, seed, out_hidden, score, in_win, zq, in_mode).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    cfg2, gen2, _ = T.make(task, **kw)
    gv = torch.Generator().manual_seed(999)
    xv, yv, *_ = gen2(256, train=False, g=gv)
    xv, yv = xv.to(DEV), yv.to(DEV)
    g = torch.Generator().manual_seed(seed * 7919 + 13)
    t0 = time.time()
    for it in range(steps):
        model.train()
        xb, yb, *_ = gen(batch, train=True, g=g)
        xb, yb = xb.to(DEV), yb.to(DEV)
        out, _ = model(xb)
        if task == "parity":
            loss = F.cross_entropy(out.reshape(-1, C), yb.reshape(-1))
        else:                                   # echo / sine：全序列稠密监督
            loss = F.mse_loss(out, yb)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if log_every and (it + 1) % log_every == 0:
            print(f"    [{kind}/{task}] {it+1:5d} loss {float(loss):.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    with torch.no_grad():
        o, _ = model(xv)
        if task == "parity":
            m = float((o[:, -1].argmax(-1) == yv).float().mean())
        else:
            # r2_tail：只用最后 32 步（与 train.py 的 evaluate 同口径，稳态段）
            tail = max(1, o.shape[1] - 32)
            mse = F.mse_loss(o[:, tail:], yv[:, tail:]).item()
            m = 1.0 - mse / max(yv[:, tail:].var().item(), 1e-12)
    res = {"task": task, "model": kind, "seed": seed, METRIC[task]: round(m, 4),
           "params": model.n_params(), "sec": round(time.time() - t0, 1),
           "H": H, "n2": n2, "lr": lr, "steps": steps, "out_hidden": out_hidden}
    if kind.startswith("trnn_spec"):
        st = model.spec_stats(xv)
        res["spec"] = {k: (v if not isinstance(v, float) else round(v, 4))
                       for k, v in st.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="echo,sine,parity")
    ap.add_argument("--models", default="trnn,trnn_spec")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--n2", type=int, default=8)
    ap.add_argument("--out-hidden", type=int, default=0)
    ap.add_argument("--score", default="hybrid")
    ap.add_argument("--in-win", type=int, default=8)
    ap.add_argument("--zq", type=int, default=0)
    ap.add_argument("--in-mode", default="fft", choices=["fft", "linear"])
    a = ap.parse_args()
    print(f"device={DEV}")
    OUT.parent.mkdir(exist_ok=True)
    rows = []
    for task in a.tasks.split(","):
        for kind in a.models.split(","):
            for seed in [int(s) for s in a.seeds.split(",")]:
                r = run_one(task, kind, H=a.H, n2=a.n2, lr=a.lr, steps=a.steps,
                            batch=a.batch, seed=seed, out_hidden=a.out_hidden,
                            score=a.score, in_win=a.in_win, zq=a.zq, in_mode=a.in_mode)
                rows.append(r)
                with OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                m = METRIC[task]
                extra = ""
                if "spec" in r:
                    s = r["spec"]
                    extra = (f"  [in {s['in_mode']} {s['in_M_eff']}/{s['in_M_max']} keep={s['in_keep']}"
                             f" | m {s['m_M_eff']}/{s['m_M_max']} keep={s['m_keep']}]")
                print(f"  {task:7s} {kind:12s} s{seed} {m}={r[m]:.4f} "
                      f"params={r['params']:6d} {r['sec']:6.1f}s{extra}", flush=True)
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
