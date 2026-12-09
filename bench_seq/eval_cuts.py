#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_cuts.py —— 切点检测跑分（BBC 训 → BBC 留出 + SHOT 跨域）。

    python eval_cuts.py --models trnn_spec,trnn --steps 1500 --folds 1
    python eval_cuts.py --models trnn_spec,trnn_calc32,lstm --steps 1500 --folds 5

## 口径（与历史结果对拍，**不许改**）

- 特征 14 维 `.feat`（`featureVersion: 3`），**不吃像素**。
- 窗口 240 帧，段间清状态（`train.py:evaluate` 的 cuts 分支就是这么做的）。
- 损失 `seg_bce`：逐帧 BCE，`-100`（ignore）与 `-1`（模糊区）都不算。
- BBC 训（11 − 留出）→ 测试 = BBC 留出 2 段 + SHOT 全 27 段。
  **BBC 留出与 SHOT 分开报** —— 前者是同域、后者是跨域，混在一起看不出问题。
- 指标 `auc` / `ap` / `f1`（阈值网格上取最大 F1）+ `f1@p`（现役阈值）。
- `--folds 5` 用 5 个不同的 BBC 留出划分（`bbc-01/02` … `bbc-09/10`），
  `holdout` 用 **id** 不是文件名（记忆：按 `(frames,fps)` 配对会把 bbc-05 配到另一集 ⇒ 假 F1 2.2）。

## 为什么重写

`tasks.py` 里的 cuts 任务随 storyboard 专用件一起被删了（2026-12-09），`eval_cuts.py` 也一起。
`train.py` 的 cuts **评估逻辑还在**，所以本文件只补「数据层 + 驱动」，
口径照上面那份清单逐条对齐，保证能和 `eval-cuts-*.json` 的历史数字对拍。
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cuts_data import WIN, CutsDS, make_cuts                        # noqa: E402
from models import build                                            # noqa: E402
from sklearn_lite import auc_ap_f1                                  # noqa: E402
from spec_model import TRNN_Spec                                    # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FOLDS = [("bbc-05", "bbc-07"), ("bbc-01", "bbc-02"), ("bbc-03", "bbc-04"),
         ("bbc-06", "bbc-08"), ("bbc-09", "bbc-10")]


def make_model(kind: str, d: int, H: int, seed: int, n2: int, out_hidden: int,
               in_win: int, score: str, rule: str, in_mode: str, zq: int,
               rho_max_m: float):
    if kind == "trnn_spec":
        return TRNN_Spec(d, H, 1, n2=n2, seed=seed, in_win=in_win, score=score,
                         out_hidden=out_hidden, zq=zq, rho_max_m=rho_max_m,
                         in_mode=in_mode)
    if kind == "trnn_spec_lin":
        return TRNN_Spec(d, H, 1, n2=n2, seed=seed, in_win=in_win, score=score,
                         out_hidden=out_hidden, zq=zq, rho_max_m=rho_max_m,
                         in_mode="linear")
    if kind == "trnn_spec_rule":
        return TRNN_Spec(d, H, 1, n2=n2, seed=seed, in_win=in_win, score=score,
                         out_hidden=out_hidden, zq=zq, rho_max_m=rho_max_m,
                         in_mode="linear", rule=rule)
    return build(kind, d, H, 1, seed=seed, n2=n2, out_hidden=out_hidden)


def seg_bce(logits, y):
    """逐帧 BCE，`-100`（ignore）不算。"""
    m = y != -100
    if m.sum() == 0:
        return logits.sum() * 0
    return F.binary_cross_entropy_with_logits(logits[m], (y[m] == 1).float())


def decode_cuts(p: np.ndarray, theta: float = 0.5, peak_win: int = 3,
                min_gap: float = 0.35, fps: float = 25.0) -> np.ndarray:
    """逐帧概率 → 切点时刻（秒）。

    **照 `src/storyboard/cfc.js:decodeCuts` 逐行对齐**（顺序不能换）：

    1. `p[i] < theta` → 跳过（**绝对阈值**，不是中位数倍率 —— 我第一版写成
       `k × median(p)`，结果平坦背景恰好等于中位数、570 个候选全被当峰值，
       实测事件 F1 只有 18.55 而逐帧 F1 有 60.8）
    2. 局部峰：`p[i]` 在 `±peak_win` 内**严格最大**（`>` 不是 `>=`）
    3. `min_gap` 秒内不重复报（按**时间顺序**扫，不是按强度排序 —— 后者会把
       弱峰先占位、强峰被 minGap 挤掉）

    `theta` 由 `adaptive_theta()` 在训练段标定（历史 5 折用 1 折标定的 0.7）。
    """
    n = p.size
    out: list[float] = []
    last_t = -np.inf
    for i in range(n):
        v = float(p[i])
        if v < theta:
            continue
        lo, hi = max(0, i - peak_win), min(n - 1, i + peak_win)
        if any(p[j] > v for j in range(lo, hi + 1)):
            continue
        t = i / fps
        if t - last_t < min_gap:
            continue
        out.append(round(t, 3))
        last_t = t
    return np.asarray(out, dtype=float)


def adaptive_theta(p: np.ndarray, seg_sec: float = 30.0, fps: float = 25.0,
                   coef: float = 1.0, lo: float = 0.5, hi: float = 0.95) -> float:
    """**自适应阈值**（照 `cfc.js:pickTheta` 逐行对齐）。

    取「每 30 秒一段、各段 p95」里**最吵的那一段**，乘 `coef`，再**夹在 `[lo, hi]`**。

    🔴 **`lo=0.5` 这个夹子是必须的**：我第一版漏了它，结果平坦背景上 θ 掉到 0.007，
    实测 BBC recall 只有 19.8%（θ 太高）/ 合成用例误报 64 个（θ 太低）。
    真实数据上模型输出偏低时 `max(p95)` 会很小，没有下界就把背景全判成切点。

    为什么用**最吵的那段**而不是全片中位数：慢片里夹一段快剪时，θ 该按快剪那段定，
    否则那一段会整段被判成"每帧都是刀"。

    历史标定（38 个 case 全留出）：`k=1.0` 时 BBC 95.2 / SHOT 78.2，两域峰几乎重合。
    """
    n = p.size
    if n == 0:
        return lo
    seg = max(1, int(round(seg_sec * (fps if fps > 0 else 25.0))))

    def p95(a: int, b: int) -> float:
        s = np.sort(p[a:b])
        want = max(1, int(np.ceil((b - a) * 0.95)))
        return float(s[min(want, s.size) - 1])

    if n <= seg:
        noisy = p95(0, n)
    else:
        noisy = max(p95(i, i + seg) for i in range(0, n - seg + 1, seg))
        tail = n % seg
        if tail > seg * 0.3:                     # 尾巴不足一段也要算（"漏算"比"多算"危险）
            noisy = max(noisy, p95(n - tail, n))
    return float(min(hi, max(lo, round(noisy * coef, 3))))


def match_points(pred: np.ndarray, truth: np.ndarray, tol: float = 0.25) -> dict:
    """贪心一对一匹配（**全局按距离排序**，不是按预测顺序）。

    照 `bench/eval/metrics.mjs:matchPoints` 的实现。空集边界照它的 `prf`：
    两边都空 → 1/1/1；只有一侧空 → 另一侧 0。
    """
    P = np.sort(np.asarray(pred, dtype=float))
    T = np.sort(np.asarray(truth, dtype=float))
    pairs = []
    for i, pi in enumerate(P):
        for j, tj in enumerate(T):
            d = abs(pi - tj)
            if d <= tol:
                pairs.append((d, i, j))
    pairs.sort()
    used_p, used_t = set(), set()
    for d, i, j in pairs:
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
    tp = len(used_p)
    fp = len(P) - tp
    fn = len(T) - tp
    prec = 1.0 if tp + fp == 0 else tp / (tp + fp)
    rec = 1.0 if tp + fn == 0 else tp / (tp + fn)
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return {"p": round(prec * 100, 2), "r": round(rec * 100, 2), "f1": round(f1 * 100, 2),
            "tp": tp, "fp": fp, "fn": fn}


def truth_cuts(c) -> np.ndarray:
    """真值切点时刻（秒）。

    🔴 **不是每个标 1 的帧**：标签里一个切点被标成**连续 3~5 帧**（容差带），
    所以真值切点 = **每个连续段的中心**。实测 `bbc-05`：`pos=1984` 个标 1 的帧
    聚成 **458 个连续段 = 头里 `cuts=458`**（段长分布 {3:26, 4:254, 5:178}）。

    我第一版把 1984 帧全当独立切点 ⇒ fn 虚高 4 倍 ⇒ **recall 卡在 23%，且与 θ 无关**
    （θ 从 0.1 扫到 0.7，recall 都是 23.1% —— 这才暴露出口径错，而不是阈值问题）。
    """
    pos = np.flatnonzero(c.y == 1)
    if pos.size == 0:
        return np.zeros(0)
    runs: list[tuple[int, int]] = []
    s = p = int(pos[0])
    for i in pos[1:]:
        i = int(i)
        if i != p + 1:
            runs.append((s, p))
            s = i
        p = i
    runs.append((s, p))
    return np.array([(a + b) / 2.0 for a, b in runs]) / c.fps


def event_metrics(clips, probs, theta: float = 0.5, tol: float = 0.25):
    """**事件口径**（历史 `eval-cuts-*.json` 用的就是这个）：micro 平均。

    逐条素材解码出切点时刻 → 与真值切点做 ±`tol` 秒的贪心匹配 → TP/FP/FN 累加后算 P/R/F1。
    真值切点用 `truth_cuts()`（连续段中心），**不是**每个标 1 的帧。
    """
    tp = fp = fn = 0
    for c, p in zip(clips, probs):
        pred = decode_cuts(p, theta=theta, fps=c.fps)
        m = match_points(pred, truth_cuts(c), tol=tol)
        tp += m["tp"]; fp += m["fp"]; fn += m["fn"]
    prec = 1.0 if tp + fp == 0 else tp / (tp + fp)
    rec = 1.0 if tp + fn == 0 else tp / (tp + fn)
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    return {"p": round(prec * 100, 2), "r": round(rec * 100, 2),
            "f1": round(f1 * 100, 2), "tp": tp, "fp": fp, "fn": fn}


@torch.no_grad()
def predict_clips(model, clips, win: int = WIN):
    """整条素材逐段跑（段间清状态），返回**逐条**的概率数组。"""
    out = []
    for c in clips:
        x = torch.from_numpy(np.ascontiguousarray(c.x)).to(DEV)
        segs = []
        for s in range(0, x.shape[0], win):
            o, _ = model(x[s:s + win].unsqueeze(0))
            segs.append(o[0, :, 0])
        out.append(torch.sigmoid(torch.cat(segs)).cpu().numpy())
    return out


def predict(model, clips, win: int = WIN):
    """拼接版（给 `auc_ap_f1` 用）。"""
    ps = predict_clips(model, clips, win)
    return np.concatenate(ps), np.concatenate([c.y for c in clips])


def run_fold(kind: str, holdout, *, steps: int, lr: float, batch: int, H: int,
             n2: int, seed: int, out_hidden: int, in_win: int, score: str,
             rule: str, in_mode: str, zq: int, rho_max_m: float,
             event_k: float = 1.0, ds: CutsDS = None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = ds or make_cuts(holdout)
    model = make_model(kind, ds.dim, H, seed, n2, out_hidden, in_win, score,
                       rule, in_mode, zq, rho_max_m).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed * 7919 + 13)
    t0 = time.time()
    for it in range(steps):
        model.train()
        xb, yb = ds.batch(batch, train=True, g=g)
        xb, yb = xb.to(DEV), yb.to(DEV)
        out, _ = model(xb)
        loss = seg_bce(out.squeeze(-1), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    train_sec = time.time() - t0

    model.eval()
    # θ 在**训练段**上标定（自适应：每 30 秒一段取 p95、乘 coef），再用到测试段。
    # 历史 5 折用的是「1 折上标定 0.7」，这里改成对每个折都在自己的训练段上标。
    with torch.no_grad():
        tr_probs = predict_clips(model, ds.train_clips)
    theta = float(np.median([adaptive_theta(p, fps=c.fps, coef=event_k)
                             for c, p in zip(ds.train_clips, tr_probs)]))
    bbc_hold = [c for c in ds.test_clips if c.id.startswith("bbc")]
    shot = [c for c in ds.test_clips if c.id.startswith("shot")]
    res = {"model": kind, "holdout": list(holdout), "seed": seed,
           "params": model.n_params(), "train_sec": round(train_sec, 1),
           "theta": round(theta, 4)}
    for tag, clips in (("bbc", bbc_hold), ("shot", shot)):
        if not clips:
            continue
        ps = predict_clips(model, clips)
        p = np.concatenate(ps)
        l = np.concatenate([c.y for c in clips])
        keep = l >= 0
        frame = auc_ap_f1(p[keep], l[keep])                 # 逐帧口径（辅助）
        ev = event_metrics(clips, ps, theta=theta)           # 事件口径（历史对齐）
        res[tag] = {**ev, "auc": round(frame["auc"], 4), "ap": round(frame["ap"], 4),
                    "frame_f1": round(frame["f1"] * 100, 2),
                    "cases": len(clips)}
    if kind.startswith("trnn_spec"):
        with torch.no_grad():
            xb, _ = ds.batch(8, train=True, g=g)
            st = model.spec_stats(xb.to(DEV))
            res["spec"] = {k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in st.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="trnn_spec,trnn")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--n2", type=int, default=8)
    ap.add_argument("--folds", type=int, default=1)
    ap.add_argument("--out-hidden", type=int, default=0)
    ap.add_argument("--in-win", type=int, default=8)
    ap.add_argument("--score", default="hybrid")
    ap.add_argument("--rule", default="comb")
    ap.add_argument("--in-mode", default="linear",
                    help="cuts 吃的是 14 维逐帧特征（不是采样信号）⇒ linear 更合理；"
                         "要试 FFT 传 fft")
    ap.add_argument("--zq", type=int, default=0)
    ap.add_argument("--rho-max-m", type=float, default=0.5)
    ap.add_argument("--event-k", type=float, default=1.0,
                    help="pickTheta 的倍率 k（历史 38 case 全留出标定 k=1.0：BBC 95.2 / SHOT 78.2）")
    ap.add_argument("--out", default=str(HERE / "runs" / "eval-cuts-spec.json"))
    a = ap.parse_args()

    print(f"device={DEV}  folds={a.folds}  steps={a.steps}")
    out_path = Path(a.out)
    out_path.parent.mkdir(exist_ok=True)
    jsonl = out_path.with_suffix(".jsonl")          # 逐条落盘：中断也不丢结果
    if jsonl.exists():
        jsonl.unlink()
    runs = []
    folds = FOLDS[:a.folds]
    for kind in a.models.split(","):
        for fi, hold in enumerate(folds):
            for seed in [int(s) for s in a.seeds.split(",")]:
                t0 = time.time()
                r = run_fold(kind, hold, steps=a.steps, lr=a.lr, batch=a.batch,
                             H=a.H, n2=a.n2, seed=seed, out_hidden=a.out_hidden,
                             in_win=a.in_win, score=a.score, rule=a.rule,
                             in_mode=a.in_mode, zq=a.zq, rho_max_m=a.rho_max_m,
                             event_k=a.event_k)
                r["fold"] = fi
                runs.append(r)
                with jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                b, s = r.get("bbc", {}), r.get("shot", {})
                extra = ""
                if "spec" in r:
                    sp = r["spec"]
                    extra = (f"  [in {sp['in_mode']} {sp['in_M_eff']}/{sp['in_M_max']}"
                             f" keep={sp['in_keep']} | m {sp['m_M_eff']}/{sp['m_M_max']}"
                             f" keep={sp['m_keep']}]")
                print(f"  {kind:16s} f{fi} s{seed} params={r['params']:6d} | "
                      f"bbc F1={b.get('f1', float('nan')):5.2f} (p{b.get('p',0):.1f}/r{b.get('r',0):.1f}) "
                      f"AUC={b.get('auc', float('nan')):.3f} | "
                      f"shot F1={s.get('f1', float('nan')):5.2f} AUC={s.get('auc', float('nan')):.3f} | "
                      f"逐帧F1 {b.get('frame_f1',0):.1f}/{s.get('frame_f1',0):.1f} "
                      f"({r['train_sec']:.0f}s){extra}", flush=True)
    out_path.write_text(json.dumps({"cfg": vars(a), "runs": runs},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {out_path}  （逐条在 {jsonl}）")


if __name__ == "__main__":
    main()
