#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""report.py —— 把 `runs/results.jsonl` 变成 markdown 表。

    python report.py            # 打到屏幕
    python report.py --write    # 追加写进 docs/TRNN-vs-RNN-实验-20261205.md 的占位区

每个格子报 **mean（n=几）**，多个种子时带 ±（极差的一半，2 个种子时的诚实写法）。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
JSONLS = sorted((HERE / "runs").glob("results*.jsonl"))
DOC = HERE.parent / "docs" / "TRNN-vs-RNN-实验-20261205.md"

METRIC = {"echo": ("r2_tail", "R²(后64步)"), "parity": ("acc", "准确率"),
          "sine": ("r2_tail", "R²(后半段)"), "cuts": ("f1", "F1*"),
          "copy": ("acc_seq", "序列准确率"), "adding": ("skill", "skill")}
ORDER = ["rnn", "gru", "lstm", "orth", "trnn", "trnn_tanh",
         "trnn_dr", "trnn_dr_tanh"]
NICE = {"rnn": "RNN(tanh)", "gru": "GRU", "lstm": "LSTM", "orth": "OrthRNN",
        "trnn": "TRNN(正交)", "trnn_tanh": "TRNN+tanh",
        "trnn_dr": "**TRNN(D·R)**", "trnn_dr_tanh": "TRNN(D·R)+tanh"}
LABEL = {"echo": "echo", "parity": "rparity", "sine": "sine", "cuts": "cuts"}


def load():
    rows = []
    lines = []
    for p in JSONLS:
        lines += p.read_text(encoding="utf-8").splitlines()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "error" in r:
            continue
        rows.append(r)
    return rows


def cell(rows, key):
    v = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    if not v:
        return "—"
    m = sum(v) / len(v)
    if len(v) == 1:
        return f"{m:.4f} (n=1)"
    half = (max(v) - min(v)) / 2
    return f"{m:.4f} ±{half:.4f} (n={len(v)})"


def build(rows):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        # 同一个模型名可能对应不同 λ，用 λ 区分
        name = r["model"]
        if name.startswith("trnn_dr") and r.get("dr_lam"):
            name = f"{name}@λ{r['dr_lam']:g}"
        by[(r["task"], r["T"])][name].append(r)
    out = []
    for (task, T), models in by.items():
        key, name = METRIC[task]
        models_present = [m for m in ORDER if m in models]
        any_r = models[models_present[0]][0]
        extra = ""
        if task == "echo":
            extra = f"（k={ECHO_K.get(T, '?')}）"
        elif task in ("parity", "sine", "cuts"):
            extra = f"（T={T}）"
        out.append(f"\n### {LABEL[task]}{extra}  ·  H={any_r['H']} 2n={any_r['n2']} "
                   f"steps={any_r['steps']} lr={any_r['lr']:g}\n")
        out.append(f"主指标：**{name}**（越大越好）\n")
        out.append("| 模型 | " + name + " | 参数量 | 墙钟 |")
        out.append("|---|---|---|---|")
        for m in models_present:
            rs = models[m]
            out.append(f"| {NICE[m]} | {cell(rs, key)} | {rs[0]['params']:,} | "
                       f"{sum(r['sec'] for r in rs) / len(rs):.0f}s |")
        # 额外列
        if task == "echo":
            out.append("")
            out.append("同组的 MSE 与前半段 R²（看有没有过拟合/发散）：")
            out.append("")
            out.append("| 模型 | MSE | R²(全段) |")
            out.append("|---|---|---|")
            for m in models_present:
                rs = models[m]
                out.append(f"| {NICE[m]} | {cell(rs, 'mse')} | {cell(rs, 'r2')} |")
        if task == "cuts":
            out.append("")
            out.append("| 模型 | AUC | AP | P* | R* |")
            out.append("|---|---|---|---|---|")
            for m in models_present:
                rs = models[m]
                out.append(f"| {NICE[m]} | {cell(rs, 'auc')} | {cell(rs, 'ap')} | "
                           f"{cell(rs, 'p')} | {cell(rs, 'r')} |")
    return "\n".join(out)


ECHO_K = {72: 8, 96: 32, 128: 64}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows = load()
    if not rows:
        print("没有结果")
        return
    print(f"共 {len(rows)} 条结果，{len({r['model'] for r in rows})} 个模型，"
          f"{len({(r['task'], r['T']) for r in rows})} 组任务")
    md = build(rows)
    print(md)
    if a.write:
        txt = DOC.read_text(encoding="utf-8")
        head, _, _ = txt.partition("<!-- RESULTS -->")
        DOC.write_text(head + "<!-- RESULTS -->\n" + md + "\n", encoding="utf-8")
        print(f"\n→ 已写入 {DOC}")


if __name__ == "__main__":
    main()
