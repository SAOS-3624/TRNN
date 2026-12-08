#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_cuts.py —— **只在 BBC 上训，然后在 BBC 留出 + SHOT 全量上评。**

为什么单独一个脚本：`run_grid.py` 的 `cuts` 那格只评了 BBC 留出，
SHOT 一段都没碰。这个脚本补上 **跨域（BBC→SHOT）**那一半。

## 口径（必须写在结果旁边，否则数字没法比）

- **训练**：`bbc` 11 段里留 2 段不训；输入只用 12 个活维；标准化参数**只从训练段算**。
- **评估**：BBC 留出 2 段 + `shot` **全部 27 段**（SHOT 完全没参与训练，也没有用它算 mean/std）。
- **两种出点判据**（都报，别混着看）：
  - `F1*` —— 阈值网格上取最好（排序天花板）。
  - `F1@p` —— 现役 `pickTheta`（30 s 窗 p95 × k=1.0）+ 局部极大 + `minGap=0.35 s`。
- **匹配**：±2 帧一对一贪心；**没有 ignore 豁免**（`.feat` 的 `y=-1` 只是切点 ±2~±5 的模糊环，
  不是 `datasets.mjs` 那个转场空隙）。⇒ **绝对 F1 会比 bench 的 95.2/78.2 低**，
  那两个数有 ignore 豁免 + 自适应 θ，**不能直接比**。

跑法：
    python eval_cuts.py                       # 默认 lstm/gru/trnn/trnn_gain × 2 种子 × 1500 步
    python eval_cuts.py --models trnn_gain --steps 3000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT / "storyboard"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from feat_io import read_feat                                    # noqa: E402
from metrics import evaluate_case, summarize                     # noqa: E402
from models import build                                         # noqa: E402
from train import DEV                                            # noqa: E402

CACHE = Path("D:/deepseek/3-Life/dsh-video-storyboard/bench/eval/probe/cache")
LIVE = [i for i in range(14) if i not in (12, 13)]                # 去掉 dt / age
SEG = 240


# --------------------------------------------------------------------------- #
def load_set(name: str):
    return [read_feat(p) for p in sorted((CACHE / name).glob("*.feat"))]


class Seg:
    """把一条素材切成长度 240 的段（末尾不足的单独一段），并记住每段在原片里的起点。"""

    def __init__(self, case, mu, sd):
        x = ((case.X[:, LIVE] - mu) / sd).clip(-8, 8).astype(np.float32)
        self.y = case.y.astype(np.int64)
        self.fps = case.fps
        self.id = case.id
        self.parts = []
        n = x.shape[0]
        for s in range(0, n, SEG):
            e = min(n, s + SEG)
            self.parts.append((s, torch.from_numpy(x[s:e])))

    @torch.no_grad()
    def probs(self, model, bs: int = 16) -> np.ndarray:
        """整条素材的逐帧概率（段之间清状态，与训练一致）。"""
        out = np.zeros(len(self.y), dtype=np.float32)
        buf, spans = [], []
        for s, t in self.parts:
            buf.append(t)
            spans.append(s)
            if len(buf) == bs:
                self._flush(model, buf, spans, out)
                buf, spans = [], []
        if buf:
            self._flush(model, buf, spans, out)
        return out

    def _flush(self, model, buf, spans, out):
        L = max(t.shape[0] for t in buf)
        X = torch.zeros(len(buf), L, buf[0].shape[1], device=DEV)
        for i, t in enumerate(buf):
            X[i, : t.shape[0]] = t.to(DEV)
        o, _ = model(X)
        for i, s in enumerate(spans):
            k = buf[i].shape[0]
            out[s: s + k] = torch.sigmoid(o[i, :k, 0]).cpu().numpy()


# --------------------------------------------------------------------------- #
def train_model(kind, cases, mu, sd, steps, batch, lr, seed, H, n2, dr_lam):
    torch.manual_seed(seed)
    m = build(kind, len(LIVE), H, 1, seed=seed, n2=n2, dr_lam=dr_lam).to(DEV)
    data = [Seg(c, mu, sd) for c in cases]
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed * 31 + 5)
    t0 = time.time()
    for _ in range(steps):
        xs, ys = [], []
        for _ in range(batch):
            sg = data[int(torch.randint(0, len(data), (1,), generator=g))]
            s, t = sg.parts[int(torch.randint(0, len(sg.parts), (1,), generator=g))]
            e = min(s + SEG, len(sg.y))
            xs.append(t)
            ys.append(torch.from_numpy(sg.y[s:e]))
        L = max(a.shape[0] for a in xs)
        X = torch.zeros(len(xs), L, len(LIVE), device=DEV)
        Y = torch.full((len(xs), L), -100, dtype=torch.long, device=DEV)
        for i, (a, b) in enumerate(zip(xs, ys)):
            X[i, : a.shape[0]] = a.to(DEV)
            Y[i, : b.shape[0]] = b.to(DEV)
        o, _ = m(X)
        logit = o.squeeze(-1)
        msk = (Y != -100) & (Y != -1)
        loss = F.binary_cross_entropy_with_logits(logit[msk], (Y[msk] == 1).float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return m, time.time() - t0, float(loss)


def eval_domain(model, cases, mu, sd, tag):
    rows = []
    t0 = time.time()
    for c in cases:
        p = Seg(c, mu, sd).probs(model)
        ev = evaluate_case(p, c.y, c.fps)
        rows.append({"id": c.id, "set": tag, "fps": round(c.fps, 3),
                     "tp": ev["prf_pick"].tp, "fp": ev["prf_pick"].fp,
                     "fn": ev["prf_pick"].fn, "f1": ev["prf_pick"].f1,
                     "tp_star": ev["tp_star"], "fp_star": ev["fp_star"],
                     "fn_star": ev["fn_star"], "f1_star": ev["f1_star"],
                     "auc": ev["auc"], "ap": ev["ap"], "gt": ev["gt"],
                     "pred": ev["pred"]})
    agg = summarize(rows)
    star = summarize(rows, star=True)
    return {"name": tag, "cases": len(rows),
            "p": agg["p"], "r": agg["r"], "f1": agg["f1"], "macro_f1": agg["macro_f1"],
            "p_star": star["p"], "r_star": star["r"],
            "f1_star": star["f1"], "macro_f1_star": star["macro_f1"],
            "auc": round(float(np.nanmean([x["auc"] for x in rows])), 4),
            "ap": round(float(np.nanmean([x["ap"] for x in rows])), 4),
            "sec": round(time.time() - t0, 1)}, rows


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lstm,gru,trnn,trnn_gain")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--n2", type=int, default=8)
    ap.add_argument("--dr-lam", type=float, default=2.0)
    ap.add_argument("--holdout", type=int, default=2)
    ap.add_argument("--folds", type=int, default=1, help="按不同随机划分重复几次（≥3 才谈得上误差棒）")
    ap.add_argument("--out", default=str(HERE / "runs" / "eval-cuts.json"))
    a = ap.parse_args()

    bbc = load_set("bbc")
    shot = load_set("shot")
    out = {"cfg": vars(a), "holdouts": [], "runs": []}
    for fi in range(a.folds):
        g = np.random.default_rng(fi)
        idx = g.permutation(len(bbc))
        te_idx, tr_idx = set(idx[: a.holdout].tolist()), idx[a.holdout:].tolist()
        tr = [bbc[i] for i in tr_idx]
        te = [bbc[i] for i in te_idx]
        allx = np.concatenate([c.X[:, LIVE] for c in tr], 0)
        mu, sd = allx.mean(0), np.maximum(allx.std(0), 1e-6)
        out["holdouts"].append([c.id for c in te])
        print(f"[折{fi}] 训练 {len(tr)} 段 / 留出 {len(te)} 段 "
              f"({', '.join(c.id for c in te)}) / SHOT {len(shot)} 段", flush=True)
        for kind in a.models.split(","):
            for seed in [int(s) for s in a.seeds.split(",")]:
                model, ttr, last = train_model(kind, tr, mu, sd, a.steps, a.batch,
                                               a.lr, seed, a.H, a.n2, a.dr_lam)
                bbc_m, _ = eval_domain(model, te, mu, sd, "bbc-holdout")
                shot_m, _ = eval_domain(model, shot, mu, sd, "shot")
                rec = {"model": kind, "fold": fi, "seed": seed,
                       "train_sec": round(ttr, 1), "train_loss": round(last, 4),
                       "params": model.n_params(), "bbc": bbc_m, "shot": shot_m}
                if hasattr(model, "spectrum"):
                    rec["spec"] = model.spectrum()
                out["runs"].append(rec)
                print(f"  {kind:<11s}s{seed} 参数 {model.n_params():>6d} 训 {ttr:5.0f}s "
                      f"| BBC F1* {bbc_m['f1_star']:5.2f} F1@p {bbc_m['f1']:5.2f} "
                      f"AUC {bbc_m['auc']:.3f} "
                      f"| SHOT F1* {shot_m['f1_star']:5.2f} F1@p {shot_m['f1']:5.2f} "
                      f"AUC {shot_m['auc']:.3f}", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 汇总 ----
    print("\n| 模型 | 参数 | BBC留出 F1* | BBC留出 F1@p | SHOT F1* | SHOT F1@p | SHOT AUC |")
    print("|---|---|---|---|---|---|---|")
    from collections import defaultdict
    by = defaultdict(list)
    for r in out["runs"]:
        by[r["model"]].append(r)
    for kind, rs in by.items():
        def m(d, k):
            v = [r[d][k] for r in rs]
            mu_ = sum(v) / len(v)
            if len(v) < 2:
                return f"{mu_:.2f}"
            return f"{mu_:.2f} ±{(max(v) - min(v)) / 2:.2f}"
        print(f"| {kind} | {rs[0]['params']:,} | {m('bbc','f1_star')} | "
              f"{m('bbc','f1')} | {m('shot','f1_star')} | "
              f"{m('shot','f1')} | {m('shot','auc')} |")
    print(f"\n→ {a.out}")


if __name__ == "__main__":
    main()
