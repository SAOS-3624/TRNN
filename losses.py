#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练目标（§4）。

    L = L_task + L_det + β · Σ_τ || în_{t-τ} - in_{t-τ} ||²

- L_task：下游任务损失，输出头另接，不计入循环参数（本文件只给 MSE 通用实现）
- L_det：A 的满秩正则，两种形态见 constraints.det_regularizer / cond_penalty
- 回溯重构项：默认关闭（β=0），需要强化溯源能力时打开；不引入任何外部数据

回溯必须使用与前向同一个 A 的副本（训练结束后冻结），否则 A^{-1} 与前向不匹配。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:                                   # 允许从包里导入，也允许直接跑脚本
    from constraints import AStats, a_stats, cond_penalty, det_regularizer
except ImportError:                    # pragma: no cover
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from constraints import AStats, a_stats, cond_penalty, det_regularizer


# --------------------------------------------------------------------------- #
# L_task
# --------------------------------------------------------------------------- #
def task_loss(pred: np.ndarray, target: np.ndarray) -> float:
    """通用 MSE；换成别的任务损失时保持签名一致即可。"""
    pred = np.asarray(pred, dtype=float).ravel()
    target = np.asarray(target, dtype=float).ravel()
    if pred.size != target.size:
        raise ValueError(f"pred/target 维数不一致：{pred.size} vs {target.size}")
    return float(np.mean((pred - target) ** 2))


# --------------------------------------------------------------------------- #
# 回溯重构项
# --------------------------------------------------------------------------- #
def tau_errors(traces: Sequence[Tuple[np.ndarray, np.ndarray]],
               ins: np.ndarray, t_now: int) -> List[float]:
    """‖î − in‖₂ 随 τ 的曲线（τ=0 对应 t_now 这一步）。

    traces 是 cell.traceback(m_{t_now}, T) 的返回值：第 i 个元素对应
    (m̂_{t_now-i-1}, în_{t_now-i})，所以 τ=i ⇒ in 的真值是 ins[t_now-i]。
    """
    ins = np.asarray(ins, dtype=float)
    out: List[float] = []
    for i, (_m_hat, in_hat) in enumerate(traces):
        t = int(t_now) - i
        if t < 0:
            break
        out.append(float(np.linalg.norm(np.asarray(in_hat, dtype=float) - ins[t])))
    return out


def traceback_recon_loss(traces: Sequence[Tuple[np.ndarray, np.ndarray]],
                         ins: np.ndarray, t_now: int, beta: float = 1.0) -> float:
    """β · Σ_τ ‖ în_{t-τ} - in_{t-τ} ‖²；β=0 时整项关闭（默认）。"""
    if beta <= 0:
        return 0.0
    return float(beta * sum(e * e for e in tau_errors(traces, ins, t_now)))


# --------------------------------------------------------------------------- #
# 合成
# --------------------------------------------------------------------------- #
def total_loss(task_l: float, A: np.ndarray,
               traces: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
               ins: Optional[np.ndarray] = None, t_now: Optional[int] = None,
               beta: float = 0.0, lam_det: float = 0.0, mu_cond: float = 0.0) -> Dict[str, float]:
    """返回各项与总和，便于每 epoch 打日志（§4）。"""
    l_det = det_regularizer(A, lam_det)
    l_cond = cond_penalty(A, mu_cond)
    l_tb = 0.0
    if beta > 0 and traces is not None and ins is not None and t_now is not None:
        l_tb = traceback_recon_loss(traces, ins, t_now, beta)
    total = float(task_l) + l_det + l_cond + l_tb
    return {"task": float(task_l), "det": float(l_det), "cond": float(l_cond),
            "traceback": float(l_tb), "total": float(total)}


def epoch_log(cell, states: np.ndarray, dropped: Dict[str, List[float]],
              traces: Sequence[Tuple[np.ndarray, np.ndarray]],
              ins: np.ndarray, t_now: int,
              task_l: Optional[float] = None) -> Dict[str, object]:
    """§4 要求每 epoch 必打的四项：σ_min(A)、cond(A)、两条支路高频能量占比、各 τ 的误差。"""
    st: AStats = a_stats(cell.A)
    errs = tau_errors(traces, ins, t_now)
    return {
        "sigma_min(A)": st.sigma_min,
        "cond(A)": st.cond,
        "dropped_ratio.in": float(np.mean(dropped["in"])) if dropped["in"] else 0.0,
        "dropped_ratio.m": float(np.mean(dropped["m"])) if dropped["m"] else 0.0,
        "tau_error": {i: float(e) for i, e in enumerate(errs)},
        "task_loss": None if task_l is None else float(task_l),
    }


def format_epoch_log(log: Dict[str, object]) -> str:
    tau = log.get("tau_error") or {}
    tau_s = " ".join(f"τ{k}={v:.3e}" for k, v in tau.items())
    tl = log.get("task_loss")
    return (f"σmin={log['sigma_min(A)']:.4f} cond={log['cond(A)']:.4f} "
            f"drop_in={log['dropped_ratio.in'] * 100:.2f}% "
            f"drop_m={log['dropped_ratio.m'] * 100:.2f}%"
            + ("" if tl is None else f" task={tl:.4e}")
            + (f" | {tau_s}" if tau_s else ""))


# --------------------------------------------------------------------------- #
# §A1 主目标：整条回溯链的加权重构误差（torch，可端到端反传）
# --------------------------------------------------------------------------- #
def make_weights(T: int, kind: str = "exp", tau0: float = 2.0,
                 alpha: float = 1.0) -> np.ndarray:
    """w_τ 衰减 = 「接受远因糊」的旋钮，也是把损失往远处赶的手柄。

    exp : w_τ = exp(−τ/τ0)        —— τ0 越小越只顾近因
    poly: w_τ = (1+τ)^{−α}        —— 尾巴更厚
    归一到 w_0 = 1。
    """
    tau = np.arange(int(T), dtype=float)
    if kind == "exp":
        w = np.exp(-tau / max(float(tau0), 1e-6))
    elif kind == "poly":
        w = (1.0 + tau) ** (-float(alpha))
    else:
        raise ValueError(f"未知权重 kind: {kind!r}（exp | poly）")
    return w / w[0]


def weighted_traceback_loss(model, states, seq, weights, gamma: float = 0.5,
                            task_loss_fn=None, lam_task: float = 0.0,
                            lam_det: float = 0.0, mu_cond: float = 0.0,
                            normalize: bool = True):
    """§A1 的 L = Σ_τ w_τ(‖în−in‖² + γ‖m̂−m‖²) + λ_task·L_task + 护栏。

    normalize（第三轮 §3.2）：两路的绝对量级天然不等（in 是 N 维、m 是 K 维，
    随 n/k 比值还会变），不归一化时 A 的梯度会被量级大的那一路独占。
    归一化 = 各除以该路前向信号的均方范数，于是两条误差都变成「相对值」，
    γ 才真的是「两路的相对权重」而不是「两个数的事故」。

    states: (B,T+1,K) 前向轨迹；seq: (B,T,N)。
    监督用的 m_{t−τ} / in_{t−τ} 是训练时前向跑出来的轨迹真值，
    属于训练监督信号；推理/回溯时仍然只从 m_t 出发，不读任何历史缓存。
    返回 (loss, info)，info 里按路分开记 E_in / E_m（第三轮 §3.2/§5.4）。
    """
    import torch

    B, Tp1, K = states.shape
    T = Tp1 - 1
    n_tau = int(len(weights))
    traces = model.traceback(states[:, -1], n_tau)

    if normalize:
        # 固定尺度：用整批前向信号的均方范数，避免每个 τ 用不同分母（会把曲线拉平）
        s_in = float((seq ** 2).sum(dim=-1).mean().detach()) + 1e-30
        s_m = float((states[:, 1:] ** 2).sum(dim=-1).mean().detach()) + 1e-30
    else:
        s_in = s_m = 1.0

    loss = states.new_zeros(())
    per_tau = {}
    for tau, (m_hat, in_hat) in enumerate(traces):
        t = T - 1 - tau
        if t < 0:
            break
        e_in_abs = ((in_hat - seq[:, t]) ** 2).sum(dim=-1).mean()
        e_m_abs = ((m_hat - states[:, t]) ** 2).sum(dim=-1).mean()
        e_in, e_m = e_in_abs / s_in, e_m_abs / s_m
        w = float(weights[tau])
        loss = loss + w * (e_in + gamma * e_m)
        per_tau[tau] = {"in": float(e_in.detach()), "m": float(e_m.detach()),
                        "in_abs": float(e_in_abs.detach()), "m_abs": float(e_m_abs.detach()),
                        "w": w}

    l_task = task_loss_fn(states) if (task_loss_fn is not None and lam_task > 0) else states.new_zeros(())
    loss = loss + lam_task * l_task

    # 护栏（§A1：降为数值护栏，不再当主目标）
    A = model.A
    l_guard = states.new_zeros(())
    if lam_det > 0:
        _, logdet = torch.linalg.slogdet(A)
        l_guard = l_guard - lam_det * logdet
    if mu_cond > 0:
        sv = torch.linalg.svdvals(A)
        l_guard = l_guard + mu_cond * (sv[0] / sv[-1] - 1.0)
    loss = loss + l_guard

    return loss, {"per_tau": per_tau, "guard": float(l_guard.detach()),
                  "task": float(l_task.detach()) if torch.is_tensor(l_task) else 0.0,
                  "scale_in": s_in, "scale_m": s_m}
