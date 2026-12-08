#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p0_probe.py —— P0：**先测信息，再测架构。**

不训练 TRNN，只回答一个问题：

> 在 12 维帧特征之外，**「最近 8 步的历史」到底有没有增量信息**？

三组特征，同一套逻辑回归探针、同一 5 折（按素材分，与 `train/run.mjs` 逐位一致）：

| 臂 | 维度 | 是什么 |
|---|---|---|
| `base` | 12 | 现状基线（去掉 dt / age，与现役模型 `dropped` 一致） |
| `hist` | 21 | base + 8 个多滞后差分范数 `‖x_t−x_{t−τ}‖` + AR(8) 预测残差范数 |
| `trnn` | 44 | base + TRNN 状态 `m_t`（K=32，**随机正交 A，不训练**） |
| `all`  | 53 | 三者相加（TRNN 与 hist 有多少重复，看这一格） |

## 为什么 `trnn` 用随机 A 而不是训好的 A

随机正交 A 的多滞后混合 ≈ 一组随机线性滤波器。如果连"多滞后线性混合"都带不来增量，
把 A 训到"历史可重建"只是把同一个空信息转得更整齐 —— 那是 P1 的事，不是 P0 的事。
**P0 花的是分钟，P1 花的是天。**

## 判据（写死，不许事后改）

- 主：`AP`（PR 曲线下面积）与 `AUC`，**逐条素材算再平均**（macro）——阈值无关，不受标定影响。
- 次：`F1@pickTheta(k=1.0)`，照抄现役规则。绝对水平会偏低（LR 的标定与 CfC 不同，且这里
  没有 ignore 豁免），**只用来横向比三组，不与 bench 的 95.2/78.2 对拍**。
- 通过线：`hist` 或 `trnn` 比 `base` **AP +≥0.01** 或 **AUC +≥0.010**。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from feat_io import Case, list_cases                          # noqa: E402
from metrics import (PRF, auc, average_precision, decode_cuts,  # noqa: E402
                     evaluate_case, match_points, pick_theta, summarize)

DEFAULT_CACHE = Path("D:/deepseek/3-Life/dsh-video-storyboard/bench/eval/probe/cache")

#: 与 `src/storyboard/features.js` 的 `FEATURES` 同序。改顺序 = 全废。
FEATURES = ["s_adj", "s_long", "s_mc", "v_mean", "fp_dist",
            "blk_mean", "blk_std", "blk_max", "blk_frac",
            "hist_h", "hist_sv", "bar", "dt", "age"]
#: 活维：去掉 dt（恒 0，防帧率泄漏）与 age（现役 `dropped` 也丢了，尺度 1441±872）
LIVE = [i for i, f in enumerate(FEATURES) if f not in ("dt", "age")]
LIVE_NAMES = [FEATURES[i] for i in LIVE]

AR_LAGS = 8


# --------------------------------------------------------------------------- #
# 折划分：与 `train/run.mjs` 的 `splitFolds(n, k, seed)` 逐位一致
# --------------------------------------------------------------------------- #
def mulberry32(seed: int):
    """JS `mulberry32` 的位精确复刻（int32 语义用掩码模拟）。"""
    a = seed & 0xFFFFFFFF

    def rnd() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = ((t ^ (t >> 15)) * (1 | t)) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return rnd


def split_folds(n: int, k: int = 5, seed: int = 7) -> List[List[int]]:
    idx = list(range(n))
    rand = mulberry32(seed)
    for i in range(n - 1, 0, -1):
        j = int(rand() * (i + 1))
        idx[i], idx[j] = idx[j], idx[i]
    folds: List[List[int]] = [[] for _ in range(k)]
    for i, v in enumerate(idx):
        folds[i % k].append(v)
    for f in folds:
        f.sort()
    return folds


# --------------------------------------------------------------------------- #
# 特征
# --------------------------------------------------------------------------- #
def standardize_stats(cases: Sequence[Case], live: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    n = sum(c.frames for c in cases)
    s = np.zeros(len(live), dtype=np.float64)
    s2 = np.zeros(len(live), dtype=np.float64)
    for c in cases:
        x = c.X[:, live].astype(np.float64)
        s += x.sum(0)
        s2 += (x ** 2).sum(0)
    mu = s / n
    var = np.maximum(s2 / n - mu ** 2, 1e-12)
    return mu, np.sqrt(var)


def live_matrix(c: Case, live: Sequence[int], mu: np.ndarray, sd: np.ndarray,
                clip: float = 8.0) -> np.ndarray:
    x = (c.X[:, live].astype(np.float32) - mu.astype(np.float32)) / sd.astype(np.float32)
    return np.clip(x, -clip, clip).astype(np.float32)


def fit_ar(cases: Sequence[Case], xs: Sequence[np.ndarray], lags: int = AR_LAGS,
           lam: float = 1e-2) -> np.ndarray:
    """岭回归 AR(lags)：`x_t ≈ Σ_j C_j x_{t-j}`。只吃这些 case（训练折）。

    增量累 `ZᵀZ` / `ZᵀY`，不把 (frames × dim*lags) 的大矩阵留在内存里。
    """
    d = xs[0].shape[1]
    dz = d * lags
    ZtZ = np.zeros((dz, dz), dtype=np.float64)
    ZtY = np.zeros((dz, d), dtype=np.float64)
    for x in xs:
        n = x.shape[0]
        if n <= lags + 1:
            continue
        Z = np.concatenate([x[lags - j - 1: n - j - 1] for j in range(lags)], axis=1)
        Y = x[lags:]
        ZtZ += Z.T.astype(np.float64) @ Z.astype(np.float64)
        ZtY += Z.T.astype(np.float64) @ Y.astype(np.float64)
    ZtZ[np.diag_indices_from(ZtZ)] += lam * max(1, sum(x.shape[0] for x in xs))
    return np.linalg.solve(ZtZ, ZtY).astype(np.float32)          # (d*lags, d)


def hist_features(x: np.ndarray, C: np.ndarray, lags: int = AR_LAGS) -> np.ndarray:
    """9 维：8 个多滞后差分范数 + 1 个 AR(8) 预测残差范数。"""
    n, d = x.shape
    out = np.zeros((n, lags + 1), dtype=np.float32)
    for tau in range(1, lags + 1):
        if n > tau:
            diff = x[tau:] - x[:-tau]
            v = np.sqrt((diff.astype(np.float64) ** 2).sum(1))
            out[tau:, tau - 1] = np.log1p(v).astype(np.float32)
            out[:tau, tau - 1] = out[tau, tau - 1] if n > tau else 0.0
    if n > lags:
        Z = np.concatenate([x[lags - j - 1: n - j - 1] for j in range(lags)], axis=1)
        e = x[lags:] - Z @ C
        v = np.sqrt((e.astype(np.float64) ** 2).sum(1))
        out[lags:, lags] = np.log1p(v).astype(np.float32)
        out[:lags, lags] = out[lags, lags] if n > lags else 0.0
    return out


def dft_lowpass_matrix(L: int, S: Sequence[int]) -> np.ndarray:
    """酉 DFT 取 S、按 re_im pack 的**实线性**矩阵：(2|S|, L)。

    `lowpass(v) = [Re c_S ; Im c_S]`，c = rfft(v)/√L。Re/Im 对 v 都是线性的 ⇒ 可烘成矩阵。
    """
    rows = []
    for k in S:
        f = np.exp(-2j * np.pi * k * np.arange(L) / L) / np.sqrt(L)
        rows.append(f.real)
        rows.append(f.imag)
    return np.asarray(rows, dtype=np.float32)


class RandomTRNN:
    """未训练的 TRNN：随机正交 A + 固定低通投影。**只用来生成 m_t 当特征。**

    N=12（活维数，偶数）、K=32、n=2、k=14：`2n+2k=2*2+2*14=32=K` ✓
    S 排除端点 0 与 L/2（README 硬事实 ①：端点占 2 槽位只给 1 自由度）。
    """

    def __init__(self, N: int = 12, K: int = 32, n: int = 2, k: int = 14, seed: int = 0):
        assert N % 2 == 0 and K % 2 == 0
        assert 2 * n + 2 * k == K, f"2n+2k={2 * n + 2 * k} != K={K}"
        self.N, self.K, self.n, self.k = N, K, n, k
        rl_n, rl_k = N // 2 + 1, K // 2 + 1
        self.S_in = [b for b in range(1, rl_n - 1)][:n]        # 1..(L/2-1)
        self.S_m = [b for b in range(1, rl_k - 1)][:k]
        assert len(self.S_in) == n and len(self.S_m) == k, (self.S_in, self.S_m)
        self.P_in = dft_lowpass_matrix(N, self.S_in)           # (2n, N)
        self.P_m = dft_lowpass_matrix(K, self.S_m)             # (2k, K)
        rng = np.random.default_rng(seed)
        Q, R = np.linalg.qr(rng.normal(size=(K, K)))
        A = Q * np.sign(np.diag(R))                            # 去 QR 的符号任意性
        if np.linalg.det(A) < 0:                               # det=+1，行列式 1
            A[:, 0] *= -1
        self.A = A.astype(np.float32)

    def run(self, x: np.ndarray) -> np.ndarray:
        """x (T, N) → m (T, K)。m_0 = 0，逐帧推进。"""
        T = x.shape[0]
        I = x @ self.P_in.T                                    # (T, 2n)
        out = np.zeros((T, self.K), dtype=np.float32)
        m = np.zeros(self.K, dtype=np.float32)
        Pm_T = self.P_m.T                                      # (K, 2k)
        A = self.A
        for t in range(T):
            M = m @ self.P_m.T                                 # (2k,)
            s = np.concatenate([M, I[t]])
            m = A @ s
            out[t] = m
        return out


# --------------------------------------------------------------------------- #
# 逻辑回归（加权 BCE + L2，L-BFGS）
# --------------------------------------------------------------------------- #
def fit_logreg(X: np.ndarray, y: np.ndarray, pos_weight: float,
               lam: float = 1e-3, maxiter: int = 300) -> Tuple[np.ndarray, float]:
    from scipy.optimize import minimize

    n, d = X.shape
    w = np.where(y == 1, pos_weight, 1.0).astype(np.float64)
    w /= w.mean()
    yy = (y == 1).astype(np.float64)

    def obj(theta: np.ndarray):
        b = theta[0]
        v = theta[1:]
        z = X @ v + b
        # 加权 BCE：`softplus(z) − y·z`。**少减这一项 = 目标函数与梯度对不上**
        # （实测症状：沿 −g 走一步 f 反而变大，L-BFGS 一次迭代就 ABNORMAL 退回 0）。
        loss = np.logaddexp(0.0, z) - yy * z
        p = 0.5 * (1.0 + np.tanh(0.5 * z))                     # σ(z)，避免 exp 溢出
        g = w * (p - yy) / n
        f = float((w * loss).mean() + 0.5 * lam * (v @ v))
        grad = np.empty_like(theta)
        grad[0] = g.sum()
        grad[1:] = X.T @ g + lam * v
        return f, grad

    theta0 = np.zeros(d + 1, dtype=np.float64)
    res = minimize(obj, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxcor": 12, "ftol": 1e-10})
    if not res.success and res.nit == 0:
        raise RuntimeError(f"逻辑回归一步都没走（{res.message}）—— 先查梯度对不对")
    return res.x[1:].astype(np.float32), float(res.x[0])


def grad_check(X: np.ndarray, y: np.ndarray, pos_weight: float = 5.0,
               lam: float = 1e-3, eps: float = 1e-6) -> float:
    """数值梯度对拍。**每次改完先跑这个，不许用"loss 在降"证明自己写对了。**
    实测抓出过一个真 bug：`loss` 少减了 `y·z`，f 与 g 不一致，L-BFGS 直接 ABNORMAL 退回 0。
    """
    n, d = X.shape
    w = np.where(y == 1, pos_weight, 1.0).astype(np.float64)
    w /= w.mean()
    yy = (y == 1).astype(np.float64)

    def f(th):
        z = X @ th[1:] + th[0]
        return float((w * (np.logaddexp(0.0, z) - yy * z)).mean() + 0.5 * lam * (th[1:] @ th[1:]))

    rng = np.random.default_rng(0)
    th = rng.normal(scale=0.3, size=d + 1)
    z = X @ th[1:] + th[0]
    p = 0.5 * (1.0 + np.tanh(0.5 * z))
    g = w * (p - yy) / n
    ana = np.concatenate(([g.sum()], X.T @ g + lam * th[1:]))
    num = np.zeros_like(ana)
    for i in range(d + 1):
        e = np.zeros(d + 1)
        e[i] = eps
        num[i] = (f(th + e) - f(th - e)) / (2 * eps)
    return float(np.abs(ana - num).max() / max(1e-12, np.abs(num).max()))


def predict_logreg(X: np.ndarray, v: np.ndarray, b: float) -> np.ndarray:
    z = X @ v + b
    return (0.5 * (1.0 + np.tanh(0.5 * z))).astype(np.float32)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def build_arms(cases: Sequence[Case], xs: Sequence[np.ndarray],
               hist: Sequence[np.ndarray], trnn: Sequence[np.ndarray],
               arm: str, shuf: Sequence[np.ndarray] | None = None) -> List[np.ndarray]:
    out = []
    for i in range(len(cases)):
        parts = [xs[i]]
        if arm in ("hist", "all"):
            parts.append(hist[i])
        if arm in ("trnn", "all"):
            parts.append(trnn[i])
        if arm == "shuf" and shuf is not None:
            parts.append(shuf[i])
        if arm == "lag":                     # 只放 8 个多滞后差分范数
            parts.append(hist[i][:, :AR_LAGS])
        if arm == "ar1":                     # 只放 AR(8) 预测残差范数
            parts.append(hist[i][:, AR_LAGS:])
        out.append(np.concatenate(parts, axis=1))
    return out


def run(args) -> dict:
    t0 = time.time()
    cache = Path(args.cache)
    cases = list_cases(cache, args.sets.split(","))
    n = len(cases)
    print(f"素材 {n} 段 · {sum(c.frames for c in cases)} 帧 · "
          f"{sum(c.duration for c in cases) / 60:.1f} 分钟 · "
          f"{sum(len(c.cuts()) for c in cases)} 刀  ({(time.time() - t0):.1f}s)")
    # 硬门：梯度不对一切数字都是假的（本项目抓出过一个真 bug，见 grad_check 注释）
    rng = np.random.default_rng(1)
    Xc = rng.normal(size=(400, 9)).astype(np.float32)
    yc = (rng.random(400) < 0.2).astype(np.int8)
    gerr = grad_check(Xc, yc)
    print(f"梯度对拍 rel err = {gerr:.2e}" + ("  ✓" if gerr < 1e-6 else "  ✗ 停，先修梯度"))
    if gerr >= 1e-6:
        raise SystemExit("梯度不对，不许往下跑")

    folds = split_folds(n, args.folds, args.seed)
    print("折划分：" + " | ".join(f"f{i}:{len(f)}" for i, f in enumerate(folds)))
    if args.dump_folds:
        print(json.dumps(folds))

    arms = args.arms.split(",")
    per_arm: Dict[str, List[dict]] = {a: [] for a in arms}
    info: Dict[str, dict] = {}

    for fi, test_idx in enumerate(folds):
        t1 = time.time()
        test_set = set(test_idx)
        train_cases = [cases[i] for i in range(n) if i not in test_set]
        train_rows = [i for i in range(n) if i not in test_set]

        mu, sd = standardize_stats(train_cases, LIVE)
        xs = [live_matrix(c, LIVE, mu, sd) for c in cases]

        C = fit_ar([xs[i] for i in train_rows], [xs[i] for i in train_rows], AR_LAGS)
        hist = [hist_features(x, C, AR_LAGS) for x in xs]

        tr = RandomTRNN(N=len(LIVE), K=args.K, n=args.n, k=args.k, seed=args.seed + 100)
        trnn = [tr.run(x) for x in xs]
        if fi == 0:
            info["trnn"] = {"N": tr.N, "K": tr.K, "n": tr.n, "k": tr.k,
                            "S_in": tr.S_in, "S_m_len": len(tr.S_m),
                            "max_abs_m": float(max(np.abs(m).max() for m in trnn))}

        # 标准化派生维（用训练折的统计量）
        def std_extra(mats: List[np.ndarray]) -> List[np.ndarray]:
            cat = np.concatenate([mats[i] for i in train_rows], axis=0)
            m_ = cat.mean(0)
            s_ = np.maximum(cat.std(0), 1e-6)
            return [np.clip((m - m_) / s_, -8, 8).astype(np.float32) for m in mats]

        hist = std_extra(hist)
        trnn = std_extra(trnn)
        # 对照臂：同一批 hist 特征，**逐条素材打乱时间顺序**（边缘分布不变、时间对齐被破坏）。
        # 若它也能涨同样多，说明涨的是"多了 9 维"而不是"历史"。
        prng = np.random.default_rng(1234 + fi)
        shuf = [h[prng.permutation(h.shape[0])] for h in hist]

        for arm in arms:
            Xs = build_arms(cases, xs, hist, trnn, arm, shuf)
            Xtr = np.concatenate([Xs[i] for i in train_rows], axis=0)
            ytr = np.concatenate([cases[i].y for i in train_rows])
            keep = ytr >= 0                                          # 丢掉模糊区
            Xtr, ytr = Xtr[keep], ytr[keep]
            pos = int((ytr == 1).sum())
            neg = int((ytr == 0).sum())
            pw = neg / max(1, pos) / 4.0
            v, b = fit_logreg(Xtr, ytr, pw, lam=args.lam, maxiter=args.maxiter)

            for i in test_idx:
                p = predict_logreg(Xs[i], v, b)
                c = cases[i]
                ev = evaluate_case(p, c.y, c.fps, k=args.theta_k)
                per_arm[arm].append({
                    "id": c.id, "set": c.meta.get("set"), "fold": fi,
                    "tp": ev["prf_pick"].tp, "fp": ev["prf_pick"].fp,
                    "fn": ev["prf_pick"].fn, "f1": ev["prf_pick"].f1,
                    "tp_star": ev["tp_star"], "fp_star": ev["fp_star"],
                    "fn_star": ev["fn_star"], "f1_star": ev["f1_star"],
                    "theta": round(ev["theta"], 4), "theta_star": round(ev["theta_star"], 4),
                    "pred": ev["pred"], "pred_star": ev["pred_star"], "gt": ev["gt"],
                    "auc": ev["auc"], "ap": ev["ap"],
                    "pw": round(pw, 2), "dim": int(Xs[i].shape[1]),
                })
        print(f"  折{fi} 完成 ({(time.time() - t1):.1f}s, 训练 {len(train_rows)} 段)")

    out = {"sets": args.sets, "cases": n, "folds": args.folds, "seed": args.seed,
           "arms": {}, "trnn": info.get("trnn", {}), "args": vars(args)}
    for arm in arms:
        rows = per_arm[arm]
        agg = summarize(rows)                     # 现役 pickTheta 规则
        star = summarize(rows, star=True)         # 阈值网格上的天花板
        agg["f1_star"] = star["f1"]
        agg["macro_f1_star"] = star["macro_f1"]
        agg["p_star"] = star["p"]
        agg["r_star"] = star["r"]
        agg["auc"] = round(float(np.nanmean([r["auc"] for r in rows])), 4)
        agg["ap"] = round(float(np.nanmean([r["ap"] for r in rows])), 4)
        agg["dim"] = rows[0]["dim"]
        agg["per_set"] = {}
        for s in sorted({r["set"] for r in rows}):
            sub = [r for r in rows if r["set"] == s]
            d = summarize(sub)
            d["f1_star"] = summarize(sub, star=True)["f1"]
            d["auc"] = round(float(np.nanmean([r["auc"] for r in sub])), 4)
            d["ap"] = round(float(np.nanmean([r["ap"] for r in sub])), 4)
            agg["per_set"][s] = d
        out["arms"][arm] = {"agg": agg, "rows": rows}
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


def report(out: dict) -> str:
    lines = []
    base = out["arms"].get("base", {}).get("agg", {})
    lines.append(f"素材：{out['sets']} · {out['cases']} 段 · {out['folds']} 折 · "
                 f"TRNN {out['trnn']}")
    lines.append("")
    head = (f"{'臂':6s} {'dim':>4s} {'AP':>7s} {'ΔAP':>7s} {'AUC':>7s} {'ΔAUC':>7s} "
            f"{'F1*':>6s} {'ΔF1*':>7s} {'P*':>6s} {'R*':>6s} {'F1@p':>6s}")
    lines.append(head)
    lines.append("-" * len(head))
    for arm, d in out["arms"].items():
        a = d["agg"]
        dap = a["ap"] - base.get("ap", a["ap"]) if arm != "base" else 0.0
        dauc = a["auc"] - base.get("auc", a["auc"]) if arm != "base" else 0.0
        df1 = a["f1_star"] - base.get("f1_star", a["f1_star"]) if arm != "base" else 0.0
        lines.append(f"{arm:6s} {a['dim']:4d} {a['ap']:7.4f} {dap:+7.4f} {a['auc']:7.4f} "
                     f"{dauc:+7.4f} {a['f1_star']:6.2f} {df1:+7.2f} {a['p_star']:6.2f} "
                     f"{a['r_star']:6.2f} {a['f1']:6.2f}")
    lines.append("")
    lines.append("F1* = 阈值网格上取最好（排序天花板）；F1@p = 现役 pickTheta(k=1.0) 规则。")
    lines.append("")
    for arm, d in out["arms"].items():
        a = d["agg"]
        cells = []
        for s, x in a["per_set"].items():
            cells.append(f"{s}: AP {x['ap']:.4f} AUC {x['auc']:.4f} F1* {x['f1_star']:.2f}")
        lines.append(f"  {arm:6s} " + " | ".join(cells))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="P0：多滞后/TRNN 状态有没有增量信息")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--sets", default="bbc,shot,mad2")
    ap.add_argument("--arms", default="base,hist,shuf,trnn,all")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--k", type=int, default=14)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--maxiter", type=int, default=300)
    ap.add_argument("--theta-k", type=float, default=1.0)
    ap.add_argument("--out", default=str(HERE.parent / "runs" / "p0"))
    ap.add_argument("--dump-folds", action="store_true")
    args = ap.parse_args()

    out = run(args)
    print()
    print(report(out))

    d = Path(args.out)
    d.mkdir(parents=True, exist_ok=True)
    # 标签里带臂名与正则：**换个臂表就是另一份文件**，不许互相覆盖
    tag = (args.sets.replace(",", "-") + f"-K{args.K}n{args.n}k{args.k}"
           + "-" + "-".join(args.arms.split(",")))
    (d / f"p0-{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    (d / f"p0-{tag}.md").write_text("# P0 " + tag + "\n\n" + report(out) + "\n",
                                    encoding="utf-8")
    print(f"\n→ {d / f'p0-{tag}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
