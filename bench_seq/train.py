#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train.py —— 一格实验 = (任务, 模型, 超参, 种子)。**所有模型走完全同一条训练代码。**

## 控制变量的清单（这是这套实验的全部可信度）

| 变量 | 怎么控 |
|---|---|
| 隐藏维度 | 同 `H`（TRNN 的 K = RNN 的 hidden）。不按参数量对齐 —— 但参数量**全部报出来** |
| 读出 | 同一个 `Readout`：`Linear(H, C)`。没有哪个多一层 MLP |
| 优化器 | Adam，同 lr，同 betas |
| 梯度裁剪 | 都 1.0 |
| 更新步数 | 同 `steps`（按步数不按 epoch，合成任务是无限流） |
| 批大小 | 同 `batch` |
| 初始化 | 同 seed；`orth`/`trnn*` 的 A 用同一个 skew 初值 |
| 数据 | 同一个生成器 + 同一个 seed（每个模型看到的序列**逐位相同**） |
| 早停 | **不用**。固定步数，最后一次评估 |
| 学习率搜索 | 不做 per-model 搜索（那是变相调参）。**同一任务所有模型共用一个 lr**，lr 由基线 LSTM 在 pilot 上定 |

## 为什么不用早停、不做 per-model lr 搜索

这两件事都能把任何一个模型"救"上去，但也都能把结论搞成"谁会调参谁赢"。
固定步数 + 共用 lr 更笨，但它量的是**同一预算下谁学得动**——这正是"潜力"该问的问题。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tasks as T                                                # noqa: E402
from models import ALL_MODELS, build                             # noqa: E402
from sklearn_lite import auc_ap_f1                               # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
def make_eval(task_name: str, kw: dict, n: int = 256, seed: int = 999):
    """固定一份验证集（同一任务的每个模型都用它，逐位相同）。"""
    if task_name in ("copy", "adding", "sine", "parity", "echo"):
        cfg, fn, _ = T.make(task_name, **kw)
        g = torch.Generator().manual_seed(seed)
        return fn(n, train=False, g=g)
    ds, fn, _ = T.make(task_name, **kw)
    if task_name in ("smnist", "pmnist"):
        x, y = ds.test
        return x[:n].unsqueeze(-1), y[:n]
    return ds.test                                                # cuts：整条素材


# --------------------------------------------------------------------------- #
def masked_ce(logits, y, offset: int = 0):
    """序列里只有一部分位置有标签（`y == -100` 是"这一步不算"）。"""
    if offset:
        logits = logits[:, offset:]
        y = y[:, offset:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                           ignore_index=-100)


def seg_bce(logits, y):
    """逐帧 BCE，`-100`（补齐）与 `-1`（模糊区）都不算。"""
    m = (y != -100) & (y != -1)
    if m.sum() == 0:
        return logits.sum() * 0
    return F.binary_cross_entropy_with_logits(logits[m], (y[m] == 1).float())


def compute_loss(meta: dict, out, y):
    kind = meta["loss"]
    if kind == "ce":
        return masked_ce(out, y, meta["y_offset"])
    if kind == "mse":
        if meta["steps"] and out.shape[1] != y.shape[1]:
            out = out[:, -y.shape[1]:]
        return F.mse_loss(out, y)
    if kind == "ce_cls":
        return F.cross_entropy(out[:, -1], y)
    if kind == "ce_dense":                       # 逐帧分类（parity 用）
        return F.cross_entropy(out.reshape(-1, out.shape[-1]), y.reshape(-1))
    if kind == "ce_seg":
        return seg_bce(out.squeeze(-1), y)
    raise ValueError(kind)


@torch.no_grad()
def evaluate(model, task_name, meta, ev, H):
    model.eval()
    if task_name in ("copy",):
        x, y, off = ev
        x, y = x.to(DEV), y.to(DEV)
        out, _ = model(x)
        lg = out[:, off:]
        yy = y[:, off:]
        pred = lg.argmax(-1)
        m = yy != -100                                   # ⚠️ 必须剔掉 -100，否则 seq 恒 0
        per_pos = (pred[m] == yy[m]).float().mean().item()
        ok = (pred == yy) | (yy == -100)
        seq = ok.all(1).float().mean().item()
        return {"acc_pos": per_pos, "acc_seq": seq,
                "loss": masked_ce(out, y, off).item()}
    if task_name == "adding":
        x, y = ev
        x, y = x.to(DEV), y.to(DEV)
        out, _ = model(x)
        mse = F.mse_loss(out[:, -1], y).item()
        # 相对"猜 1"基线（0.1667）的改善
        return {"mse": mse, "skill": 1 - mse / 0.16667}
    if task_name == "sine":
        x, y = ev
        x, y = x.to(DEV), y.to(DEV)
        out, _ = model(x)
        mse = F.mse_loss(out, y).item()
        var = y.var().item()
        h = out.shape[1] // 2                                    # 后半段（跳过起步瞬态）
        mse_t = F.mse_loss(out[:, h:], y[:, h:]).item()
        return {"mse": mse, "r2": 1 - mse / max(var, 1e-9),
                "r2_tail": 1 - mse_t / max(y[:, h:].var().item(), 1e-9)}
    if task_name == "echo":
        x, y = ev
        x, y = x.to(DEV), y.to(DEV)
        out, _ = model(x)
        mse = F.mse_loss(out, y).item()
        # 只报后半段（前半段状态还没"灌满"延迟线，报进来会虚高）
        h = out.shape[1] // 2
        mse_tail = F.mse_loss(out[:, h:], y[:, h:]).item()
        return {"mse": mse, "r2": 1 - mse / max(y.var().item(), 1e-9),
                "r2_tail": 1 - mse_tail / max(y[:, h:].var().item(), 1e-9)}
    if task_name == "parity":
        x, y = ev
        x, y = x.to(DEV), y.to(DEV)
        out, _ = model(x)
        # 只报后半段：前半段异或还没"进入稳态"，任何模型都容易蒙对
        h = y.shape[1] // 2
        return {"acc": (out[:, h:].argmax(-1) == y[:, h:]).float().mean().item()}
    if task_name in ("smnist", "pmnist"):
        x, y = ev
        x, y = x.to(DEV), y.to(DEV)
        out, _ = model(x)
        return {"acc": (out[:, -1].argmax(-1) == y).float().mean().item()}
    if task_name == "cuts":
        # holdout 整条素材逐段跑（240 帧一段，段间清状态），报 AUC / AP / 最好 F1
        probs, labels = [], []
        for x, y in ev:
            x = x.to(DEV)
            outs = []
            for s in range(0, x.shape[0], 240):
                seg = x[s: s + 240].unsqueeze(0)
                o, _ = model(seg)
                outs.append(o[0, :, 0])
            p = torch.cat(outs)
            probs.append(torch.sigmoid(p).cpu().numpy())
            labels.append(y.numpy())
        p = np.concatenate(probs)
        l = np.concatenate(labels)
        keep = l >= 0
        return auc_ap_f1(p[keep], l[keep])
    raise ValueError(task_name)


# --------------------------------------------------------------------------- #
def run_one(task_name: str, kind: str, *, H: int = 64, lr: float = 3e-3,
            steps: int = 2000, batch: int = 64, seed: int = 0, n2: int = 8,
            task_kw: dict | None = None, log_every: int = 0,
            eval_n: int = 256, pm_scale: float = math.sqrt(2.0),
            dr_lam: float = 2.0) -> dict:
    task_kw = task_kw or {}
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg, gen_batch, meta = T.make(task_name, batch=batch, **task_kw)
    d, C = meta["d"], meta["C"]
    model = build(kind, d, H, C, seed=seed, n2=n2, pm_scale=pm_scale,
                  dr_lam=dr_lam).to(DEV)
    nparam = model.n_params()

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ev = make_eval(task_name, task_kw, n=eval_n)
    g = torch.Generator().manual_seed(seed * 7919 + 13)          # 每个模型同一批数据

    t0 = time.time()
    hist = []
    for it in range(steps):
        model.train()
        xb, yb, *rest = gen_batch(batch, train=True, g=g)
        xb = xb.to(DEV)
        yb = yb.to(DEV)
        out, _ = model(xb)
        loss = compute_loss(meta, out, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if log_every and (it + 1) % log_every == 0:
            hist.append((it + 1, float(loss.detach())))
            print(f"    [{kind}/{task_name}] {it + 1:5d} loss {float(loss):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    res = evaluate(model, task_name, meta, ev, H)
    if hasattr(model, "spectrum"):                             # A=D·R 的衰减谱诊断
        res["spec"] = model.spectrum()
    if hasattr(model, "phi_stats"):                             # φ 学到什么（s 有没有变小）
        res["phi"] = model.phi_stats()
    res.update({"task": task_name, "model": kind, "H": H, "n2": n2,
                "pm_scale": round(pm_scale, 4), "dr_lam": round(dr_lam, 3),
                "params": nparam, "lr": lr, "steps": steps,
                "batch": batch, "seed": seed,
                "sec": round(time.time() - t0, 1), "dev": DEV})
    if log_every:
        res["hist"] = hist
    return res


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True,
                    choices=["copy", "adding", "sine", "parity", "echo", "smnist", "pmnist", "cuts"])
    ap.add_argument("--model", default="trnn", choices=ALL_MODELS)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--n2", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=None)
    ap.add_argument("--k", type=int, default=None, help="echo 的延迟步数")
    ap.add_argument("--pm-scale", type=float, default=math.sqrt(2.0))
    ap.add_argument("--dr-lam", type=float, default=2.0, help="A=D·R 的衰减跨度 λ（0=纯正交）")
    ap.add_argument("--log-every", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    kw = {}
    if a.T is not None:
        kw["T"] = a.T
    if a.k is not None and a.task == "echo":
        kw["k"] = a.k
    r = run_one(a.task, a.model, H=a.H, n2=a.n2, lr=a.lr, steps=a.steps,
                batch=a.batch, seed=a.seed, task_kw=kw, log_every=a.log_every,
                pm_scale=a.pm_scale, dr_lam=a.dr_lam)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
