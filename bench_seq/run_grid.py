#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_grid.py —— 跑整张对比表。**结果逐条追加到 JSONL，可断点续跑。**

    python run_grid.py --phase pilot      # 只给每个任务定 lr（基线 LSTM + TRNN 各扫 3 档）
    python run_grid.py --phase full       # 全表：任务 × 模型 × 种子

**断点续跑**：每条结果 append 到 `runs/results.jsonl`，重跑会跳过已完成的
(task, model, T, seed)。所以中途被打断不用从头来。
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from models import ALL_MODELS                                     # noqa: E402
from train import DEV, run_one                                    # noqa: E402

OUT = HERE / "runs"
OUT.mkdir(exist_ok=True)
JSONL = OUT / "results.jsonl"

# --------------------------------------------------------------------------- #
# 任务表：每个任务一份固定配置。**同一任务所有模型共用这些数**（控制变量）。
# `lr` 由 `--phase pilot` 定，不是拍的（见文末记录）。
# --------------------------------------------------------------------------- #
TASKS = [
    # name      T     H   n2  steps  lr     batch      (T 是序列长度；echo 的延迟 k 见 k=)
    ("echo",     72,   64,  8,  1500,  3e-3,  128),   # k=8
    ("echo",     96,   64,  8,  1500,  3e-3,  128),   # k=32
    ("echo",    128,   64,  8,  1500,  3e-3,  128),   # k=64
    ("parity",   32,   64,  8,  1500,  3e-3,  128),
    ("sine",    128,   64,  8,  1200,  3e-3,   64),
    ("cuts",    240,   64,  8,   600,  1e-3,   32),
]
#: echo 的延迟 k（T = k + 64，保证有 64 步可学的稳态）
ECHO_K = {72: 8, 96: 32, 128: 64}
SEEDS = [0, 1, 2]
#: 每个任务的主指标（越大越好）
METRIC = {"echo": "r2_tail", "parity": "acc", "sine": "r2_tail", "cuts": "f1",
          "copy": "acc_seq", "adding": "skill"}


def key(r: dict) -> str:
    return f"{r['task']}|{r.get('T')}|{r['model']}|{r['seed']}"


def load_done() -> set:
    if not JSONL.exists():
        return set()
    done = set()
    for line in JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            done.add(key(r))
        except Exception:
            continue
    return done


def append(r: dict):
    with JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


def head(r: dict) -> str:
    m = METRIC.get(r["task"], "acc")
    v = r.get(m)
    if v is None:
        v = r.get("f1", r.get("acc", r.get("r2")))
    return f"{r['task']:<7s} T={r.get('T', 0):<4} {r['model']:<10s} s{r['seed']} " \
           f"{m}={v:.4f}" if isinstance(v, float) else f"{r['task']} {r['model']} {v}"


def run_cell(task, T, H, n2, steps, lr, batch, kind, seed):
    kw = {}
    if task == "echo":
        kw["T"] = 64
        kw["k"] = ECHO_K.get(T, 8)
    elif task in ("copy", "adding", "sine", "parity"):
        kw["T"] = T
    r = run_one(task, kind, H=H, n2=n2, lr=lr, steps=steps, batch=batch,
                seed=seed, task_kw=kw, eval_n=(256 if task != "cuts" else 0))
    r["T"] = T
    return r


def phase_pilot():
    """每个任务给 lr 定档：**只看 LSTM 与 TRNN 两家的平均**，不偏袒任何一方。"""
    grid = [1e-3, 3e-3, 1e-2]
    picks = {}
    for (task, T, H, n2, steps, _lr, batch) in TASKS:
        if task in picks:
            continue
        rows = []
        for lr in grid:
            best = []
            for kind in ("lstm", "trnn"):
                r = run_cell(task, T, H, n2, max(400, steps // 3), lr, batch, kind, 0)
                m = METRIC[task]
                best.append(r.get(m, 0.0))
                print(f"  pilot {task} lr={lr:g} {kind:5s} "
                      f"{m}={r.get(m):.3f} ({r['sec']:.0f}s)", flush=True)
            rows.append((lr, sum(best) / 2))
        rows.sort(key=lambda z: -z[1])
        picks[task] = rows[0][0]
        print(f"→ {task} 选 lr={picks[task]:g}  "
              f"(各档均值 {[round(v, 3) for _, v in rows]})", flush=True)
    (OUT / "pilot_lr.json").write_text(json.dumps(picks, indent=1), encoding="utf-8")
    return picks


def phase_full(models, seeds):
    done = load_done()
    total = len(TASKS) * len(models) * len(seeds)
    n = 0
    t0 = time.time()
    for (task, T, H, n2, steps, lr, batch), kind, seed in itertools.product(TASKS, models, seeds):
        n += 1
        k = f"{task}|{T}|{kind}|{seed}"
        if k in done:
            print(f"[{n}/{total}] skip {k}", flush=True)
            continue
        try:
            r = run_cell(task, T, H, n2, steps, lr, batch, kind, seed)
            append(r)
            print(f"[{n}/{total}] {head(r)}  ({r['sec']:.0f}s, "
                  f"总 {(time.time() - t0) / 60:.1f}min)", flush=True)
        except Exception as e:                                    # 单格失败不毁全表
            print(f"[{n}/{total}] FAIL {k}: {type(e).__name__}: {e}", flush=True)
            append({"task": task, "T": T, "model": kind, "seed": seed,
                    "error": f"{type(e).__name__}: {e}"})
    print(f"\n完成。{JSONL}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="full", choices=["pilot", "full"])
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    a = ap.parse_args()
    print(f"device={DEV}")
    if a.phase == "pilot":
        phase_pilot()
    else:
        phase_full(a.models.split(","), [int(s) for s in a.seeds.split(",")])


if __name__ == "__main__":
    main()
