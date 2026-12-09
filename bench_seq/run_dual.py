#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_dual.py —— 第三通道（Z）的最小对照表：echo32 / parity / sine × 2 模型 × 2 种子。

只跑三件必须跑的事（大道至简）：
  1. echo k=32  ← 记忆不许退化（这是 TRNN 唯一的卖点）
  2. parity     ← 唯一要证明的：0.50 的线性上界能不能越过
  3. sine       ← 顺带确认没把振荡弄坏

对照组 `trnn_iso`（定稿）与实验组 `trnn_dual_phase`（2 维相位累加器，+31 个参数）走
**完全同一条训练代码 / 同 lr / 同步数 / 同数据 seed**，差别只有 Z 这一路。

用法：
    python run_dual.py                    # 2 种子 × 1500 步
    python run_dual.py --steps 3000 --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from train import run_one                                    # noqa: E402

CASES = [
    ("echo", {"k": 32}, "r2_tail"),
    ("parity", {}, "acc"),
    ("sine", {}, "r2_tail"),
]
MODELS = ["trnn_iso", "trnn_dual_phase"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--tasks", default="echo,parity,sine")
    ap.add_argument("--out", default="runs/dual_20261208.jsonl")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    models = a.models.split(",")
    tasks = set(a.tasks.split(","))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for task, kw, key in CASES:
        if task not in tasks:
            continue
        for model in models:
            for seed in seeds:
                r = run_one(task, model, H=64, lr=3e-3, steps=a.steps, batch=64,
                            seed=seed, n2=8, task_kw=kw)
                rec = {"task": task, "model": model, "seed": seed,
                       "key": key, "value": r.get(key),
                       "params": r["params"], "sec": r["sec"], "kw": kw}
                for k in ("r2", "r2_tail", "acc", "mse", "acc_pos", "acc_seq"):
                    if k in r:
                        rec[k] = r[k]
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"[{time.time()-t0:6.0f}s] {task:7s} {model:16s} seed{seed} "
                      f"{key}={rec['value']:.4f} params={r['params']}", flush=True)
    print(f"done in {time.time()-t0:.0f}s → {out}")


if __name__ == "__main__":
    main()
