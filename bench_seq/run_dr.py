#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_dr.py —— 只跑 `A = D·R` 的对比。**结果单独写 `runs/results_dr.jsonl`。**

为什么要单独一份：`run_grid.py` 的模型名就是主键，而 D·R 要扫 λ（同一个模型名对应多个 λ）。
分开写，`report.py` 会把两份合起来读，并按 `@λ` 区分。

跑法：
    python run_dr.py                 # 默认：parity + echo(k=32/64) + sine，λ∈{2,4}，2 个种子
    python run_dr.py --tasks parity  # 只跑一个任务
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

from train import DEV, run_one                                   # noqa: E402

OUT = HERE / "runs"
OUT.mkdir(exist_ok=True)
JSONL = OUT / "results_dr.jsonl"

#: (task, T, k, H, n2, steps, lr, batch) —— H/n2/steps/lr 与 `run_grid.py` 里**完全一致**，
#: 只有 A 的构造方式不同，这是这次对比唯一的变量。
CASES = [
    ("parity", 32, None, 64, 8, 1500, 3e-3, 128),
    ("echo", 64, 32, 64, 8, 1500, 3e-3, 128),
    ("echo", 64, 64, 64, 8, 1500, 3e-3, 128),
    ("sine", 128, None, 64, 8, 1200, 3e-3, 64),
]
#: λ = 衰减跨度（d 从 1 铺到 e^−λ）。λ=0 就是纯正交（= 上一轮 `trnn` 的结果，不重跑）
LAMS = [2.0, 4.0, 6.0]
#: 先只跑无 tanh 那一支（与旧 `trnn` 严格对齐），tanh 支等结论出来再补
MODELS = ["trnn_dr"]
SEEDS = [0, 1]


def key(r: dict) -> str:
    return f"{r['task']}|{r['T']}|{r['model']}|{r.get('dr_lam')}|{r['seed']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--lams", default=",".join(str(x) for x in LAMS))
    ap.add_argument("--seeds", default=",".join(str(x) for x in SEEDS))
    a = ap.parse_args()

    done = set()
    if JSONL.exists():
        for line in JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(key(json.loads(line)))
                except Exception:
                    pass

    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    cases = [c for c in CASES if not tasks or c[0] in tasks]
    models = a.models.split(",")
    lams = [float(x) for x in a.lams.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]

    total = len(cases) * len(models) * len(lams) * len(seeds)
    n, t0 = 0, time.time()
    print(f"device={DEV}  共 {total} 格", flush=True)
    for (task, T, k, H, n2, steps, lr, batch), kind, lam, seed in itertools.product(
            cases, models, lams, seeds):
        n += 1
        kk = f"{task}|{T}|{kind}|{lam}|{seed}"
        if kk in done:
            print(f"[{n}/{total}] skip {kk}", flush=True)
            continue
        kw = {"T": T}
        if k is not None:
            kw["k"] = k
        try:
            r = run_one(task, kind, H=H, n2=n2, lr=lr, steps=steps, batch=batch,
                        seed=seed, task_kw=kw, dr_lam=lam)
            r["T"] = T
            with JSONL.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            m = {"parity": "acc", "echo": "r2_tail", "sine": "r2_tail"}[task]
            sp = r.get("spec", {})
            print(f"[{n}/{total}] {task:<7s}T={T:<4}{kind:<12s}λ={lam:g} s{seed} "
                  f"{m}={r.get(m):+.4f}  d∈[{sp.get('d_min', 0):.3f},{sp.get('d_max', 0):.3f}] "
                  f"cond={sp.get('cond_A', 1):.2f}  ({r['sec']:.0f}s)", flush=True)
        except Exception as e:
            print(f"[{n}/{total}] FAIL {kk}: {type(e).__name__}: {e}", flush=True)
    print(f"\n完成，{(time.time() - t0) / 60:.1f} min → {JSONL}")


if __name__ == "__main__":
    main()
