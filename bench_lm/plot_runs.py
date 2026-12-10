#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plot_runs.py —— 把多个 `runs/<tag>-<时间>/results.json` 画到一张图上。

    python plot_runs.py runs/A3000-* runs/B3000-*

图例标 `模型名 (参数量)`；虚线是 `log2 V`（均匀瞎猜），用来一眼看出"学到没学到"。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402

HERE = Path(__file__).resolve().parent


def short(spec: str) -> str:
    if "[" not in spec:
        return spec.replace("trnn_", "").replace("trnn", "T")
    name, body = spec.split("[", 1)
    body = body.rstrip("]").replace("ring_mode=", "").replace("in_mode=", "")
    return f"{name.replace('trnn_', '').replace('trnn', 'T')}|{body.replace(',', '.')}"


def main(dirs, out: Path, V: int = 65):
    res, srcs = [], []
    for d in dirs:
        p = Path(d)
        p = p if p.name.endswith(".json") else p / "results.json"
        if not p.exists():
            print("跳过（没有 results.json）：", d)
            continue
        blob = json.loads(p.read_text(encoding="utf-8"))
        res += blob["results"]
        srcs += [p.parent.name] * len(blob["results"])

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    for r in res:
        s = [c["step"] for c in r["curve"]]
        v = [c["val_bpc"] for c in r["curve"]]
        ax.plot(s, v, marker="o", ms=2.5, lw=1.4,
                label=f"{short(r['kind'])} ({r['params'] / 1e3:.0f}k)")
    ax.axhline(math.log2(V), ls=":", c="gray", lw=1)
    ax.text(0.005, math.log2(V) + 0.04, f"log2 V = {math.log2(V):.2f} (uniform guess)",
            ha="left", transform=ax.get_yaxis_transform(), fontsize=7, color="gray")
    ax.set_xlabel("step")
    ax.set_ylabel("validation bits per character (lower = better)")
    ax.set_title("TRNN as a char-level language model (tiny shakespeare)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out)
    print("图：", out)
    print("\n| 模型 | 参数 | val BPC(final) |")
    print("|---|---|---|")
    for r in res:
        print(f"| {short(r['kind'])} | {r['params']:,} | {r['val_bpc_final']:.3f} |")


if __name__ == "__main__":
    args = sys.argv[1:]
    out = HERE / "runs" / "bpc_merged.png"
    if "--out" in args:
        i = args.index("--out")
        out = Path(args[i + 1])
        args = args[:i] + args[i + 2:]
    main(args or [str(HERE / "runs")], out)
