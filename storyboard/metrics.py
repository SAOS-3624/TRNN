#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""metrics.py —— 与 `dsh-video-storyboard/bench/eval/metrics.mjs` **同一套判卷规则**。

只实现 P0 需要的三个：

  1. **切点匹配**：一对一贪心，容差 ±`tol` 帧（默认 2）。全局按距离升序配对，
     已用过的点不再参与。**不是匈牙利**——点数几百量级，差 <0.5% 但少 40 行。
  2. **P / R / F1**：micro（先加总再算）与 macro（逐条算再平均）都出。
  3. **AUC / AP**：阈值无关，类极不平衡时 AP 比 AUC 更能看出差别。

⚠️ **没有实现的**：ignore 区（转场空隙）。`.feat` 里的 `y=-1` 只是切点周围 ±2~±5 帧的
模糊环，**不是** `datasets.mjs` 那个"两个镜头区间之间的空隙"。两者语义不同，混用会
把"差 3 帧"当成"转场"放过。所以这里**不做 ignore 豁免**：
落在 ±2 之外一律算 FP。

后果要说清：**绝对 F1 会比 bench 报告的数字低**（bench 有 ignore 豁免 + 自适应 θ）。
P0 只比"同样规则下三组特征谁高"，所以这个偏差是共模的、不影响结论。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

TOL_FRAMES = 2


# --------------------------------------------------------------------------- #
# 匹配
# --------------------------------------------------------------------------- #
def match_points(pred: Sequence[float], gt: Sequence[float],
                 tol: float = TOL_FRAMES) -> tuple[int, int, int]:
    """一对一贪心匹配。返回 (tp, fp, fn)。

    与 `metrics.mjs` 的 `matchPoints` 同序：所有 |pred-gt| <= tol 的配对按距离升序，
    依次占用；一个预测不能同时配两个真值，反之亦然。
    """
    p = np.asarray(sorted(pred), dtype=float)
    g = np.asarray(sorted(gt), dtype=float)
    if p.size == 0:
        return 0, 0, int(g.size)
    if g.size == 0:
        return 0, int(p.size), 0

    # 所有合法配对（i=pred, j=gt），距离升序
    pairs: list[tuple[float, int, int]] = []
    lo = 0
    for i, pv in enumerate(p):
        # gt 已排序：只需要扫窗口内的
        a = np.searchsorted(g, pv - tol, side="left")
        b = np.searchsorted(g, pv + tol, side="right")
        for j in range(a, b):
            pairs.append((abs(pv - g[j]), i, j))
    pairs.sort(key=lambda z: z[0])

    used_p = set()
    used_g = set()
    tp = 0
    for _d, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        tp += 1
    return tp, int(p.size) - tp, int(g.size) - tp


@dataclass
class PRF:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def p(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def r(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.p, self.r
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def __add__(self, o: "PRF") -> "PRF":
        return PRF(self.tp + o.tp, self.fp + o.fp, self.fn + o.fn)

    def as_dict(self) -> dict:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn,
                "p": round(self.p * 100, 2), "r": round(self.r * 100, 2),
                "f1": round(self.f1 * 100, 2)}


# --------------------------------------------------------------------------- #
# 阈值无关
# --------------------------------------------------------------------------- #
def auc(score: np.ndarray, label: np.ndarray) -> float:
    """ROC-AUC（Mann-Whitney，带并列平均秩）。`label` 只取 0/1，-1 由调用方先剔掉。"""
    s = np.asarray(score, dtype=np.float64)
    y = np.asarray(label) == 1
    n1 = int(y.sum())
    n0 = int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.size, dtype=np.float64)
    ranks[order] = np.arange(1, s.size + 1, dtype=np.float64)
    # 并列取平均秩
    uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if uniq.size < s.size:
        sums = np.zeros(uniq.size)
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    r1 = ranks[y].sum()
    return float((r1 - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(score: np.ndarray, label: np.ndarray) -> float:
    """AP（= PR 曲线下面积，阶梯法）。极不平衡时比 AUC 敏感。"""
    s = np.asarray(score, dtype=np.float64)
    y = np.asarray(label) == 1
    n1 = int(y.sum())
    if n1 == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, y.size + 1)
    return float((prec * y).sum() / n1)


# --------------------------------------------------------------------------- #
# 出点解码（照抄 `cfc.js` 的 pickTheta / decodeCuts 语义）
# --------------------------------------------------------------------------- #
def pick_theta(probs: np.ndarray, fps: float, k: float = 1.0,
               win_sec: float = 30.0, lo: float = 0.5, hi: float = 0.95) -> float:
    """每 30 秒一段的 p95 里取**最吵的那段** × k，再夹到 [lo, hi]。

    「最吵那段」不是全片中位数：慢片里夹一段快剪时，θ 必须按快剪那段的噪声定，
    否则那一段会整段被判成"每帧都是刀"。
    """
    n = int(probs.size)
    if n == 0:
        return lo

    def p95(a: int, b: int) -> float:
        if b <= a:
            return 0.0
        seg = np.sort(probs[a:b])
        i = max(0, min(seg.size - 1, int(np.ceil(seg.size * 0.95)) - 1))
        return float(seg[i])

    per = max(1, int(round(win_sec * (fps if fps > 0 else 25))))
    noisy = 0.0
    if n <= per:
        noisy = p95(0, n)
    else:
        for i in range(0, n - per + 1, per):
            noisy = max(noisy, p95(i, i + per))
        if n % per > per * 0.3:
            noisy = max(noisy, p95(n - (n % per), n))
    return float(min(hi, max(lo, round(noisy * k, 3))))


def decode_cuts(probs: np.ndarray, fps: float, theta: float,
                peak_win: int = 3, min_gap: float = 0.35) -> np.ndarray:
    """过阈 + 局部极大（±peak_win）+ 最小间隔。返回**帧号**（int）。

    与 `cfc.js:decodeCuts` 同序同判据：`isMax` 的含义是"窗口内没有严格更大的"，
    所以并列极小值会同时出点（`p >= mx` 而不是 `p > mx`）。
    """
    p = np.asarray(probs, dtype=np.float64)
    n = p.size
    if n == 0:
        return np.zeros(0, dtype=int)
    cand = np.flatnonzero(p >= theta)
    if cand.size == 0:
        return np.zeros(0, dtype=int)
    # 向量化局部极大：滑窗最大值（含自身）
    w = 2 * peak_win + 1
    pad = np.pad(p, (peak_win, peak_win), mode="edge")
    mx = np.lib.stride_tricks.sliding_window_view(pad, w).max(axis=1)
    cand = cand[p[cand] >= mx[cand]]
    if cand.size == 0:
        return np.zeros(0, dtype=int)
    out: list[int] = []
    last_t = -1e18
    step = 1.0 / (fps if fps > 0 else 25.0)
    for i in cand.tolist():
        t = i * step
        if t - last_t < min_gap:
            continue
        out.append(int(i))
        last_t = t
    return np.asarray(out, dtype=int)


def evaluate_case(probs: np.ndarray, y: np.ndarray, fps: float,
                  k: float = 1.0, grid: int = 40) -> dict:
    """一条素材出三组数：

    - `theta_pick` / `f1_pick`：**照抄现役规则**（`pickTheta` k=1.0）。绝对水平受标定影响，
      只用于横向比三组，**不与 bench 的 95.2/78.2 对拍**。
    - `f1_star`：在一组阈值网格上取最大 F1（= 这条素材上"这套特征能到多少"）。
      它衡量的是**排序质量的天花板**，与概率的绝对标定无关 —— 换损失/换权重都动不了它。
    - `auc` / `ap`：阈值无关。
    """
    from feat_io import cuts_from_y
    gt = cuts_from_y(y)
    n = int(probs.size)

    theta = pick_theta(probs, fps, k=k)
    pred = decode_cuts(probs, fps, theta)
    tp, fp, fn = match_points(pred, gt, TOL_FRAMES)
    prf = PRF(tp, fp, fn)

    best = {"f1": -1.0, "theta": theta, "pred": int(pred.size), "tp": 0, "fp": 0, "fn": int(gt.size)}
    if n and gt.size:
        qs = np.linspace(0.50, 0.9995, grid)
        ths = np.unique(np.quantile(probs, qs))
        for th in ths.tolist():
            pr = decode_cuts(probs, fps, th)
            t_, f_, n_ = match_points(pr, gt, TOL_FRAMES)
            f1 = PRF(t_, f_, n_).f1
            if f1 > best["f1"]:
                best = {"f1": f1, "theta": float(th), "pred": int(pr.size),
                        "tp": t_, "fp": f_, "fn": n_}

    m = y >= 0
    return {"prf_pick": prf, "theta": float(theta), "f1_star": max(0.0, best["f1"]),
            "theta_star": best["theta"], "pred_star": best["pred"],
            "tp_star": best["tp"], "fp_star": best["fp"], "fn_star": best["fn"],
            "gt": int(gt.size), "pred": int(pred.size),
            "auc": float(auc(probs[m], y[m])),
            "ap": float(average_precision(probs[m], y[m]))}


def summarize(rows: Iterable[dict], star: bool = False) -> dict:
    """把逐条结果汇总成 micro / macro。

    `star=True` 读 `tp_star/fp_star/fn_star/f1_star`（阈值网格上的最好那一刀），
    否则读 `tp/fp/fn/f1`（现役 `pickTheta` 规则）。
    """
    rows = list(rows)
    if not rows:
        return {}
    sfx = "_star" if star else ""
    tot = PRF()
    for r in rows:
        tot = tot + PRF(r["tp" + sfx], r["fp" + sfx], r["fn" + sfx])
    macro = float(np.mean([r["f1" + sfx] for r in rows]))
    return {"cases": len(rows), **tot.as_dict(), "macro_f1": round(macro * 100, 2)}


if __name__ == "__main__":
    # 自检：一对一抢占 / 容差内外 / 空集不产生 NaN
    assert match_points([10.0], [10.0]) == (1, 0, 0)
    assert match_points([12.0], [10.0]) == (1, 0, 0)          # 正好 ±2 帧
    assert match_points([13.0], [10.0]) == (0, 1, 1)          # 超容差
    assert match_points([10.0, 11.0], [10.0]) == (1, 1, 0)    # 一对一抢占
    assert match_points([], [10.0]) == (0, 0, 1)
    assert match_points([10.0], []) == (0, 1, 0)
    assert match_points([], []) == (0, 0, 0)
    f = PRF(0, 0, 0)
    assert f.f1 == 0.0                                        # 空集不产生 NaN
    s = np.array([0.9, 0.1, 0.8, 0.2])
    l = np.array([1, 0, 1, 0])
    assert abs(auc(s, l) - 1.0) < 1e-12
    assert abs(average_precision(s, l) - 1.0) < 1e-12
    p = np.zeros(50)
    p[10] = 0.9
    p[20] = 0.85
    assert decode_cuts(p, 25, 0.5).tolist() == [10, 20]
    print("metrics self-test OK")
