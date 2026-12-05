#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A 的满秩约束（§4）。

三种实现，按推荐度：
  1. 结构化参数化（最稳）：Cayley  A = (I+W)^{-1}(I-W)  / 矩阵指数 A = expm(B)，W、B 反对称
     ⇒ det A ≠ 0 由构造保证，且 ||A^{-1}|| = 1，回溯误差不放大
  2. 软正则：L_det = -λ·log|det A|，配 μ·cond(A) 惩罚
  3. 硬投影：把 A 投影到 σ_min(A) ≥ σ0 的谱约束集合（SVD 奇异值截断）

三种可以叠加使用；结构化参数化下 σ_min ≡ 1、cond ≡ 1，软正则与硬投影都是空操作。
依赖仅 numpy。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional

import numpy as np


# --------------------------------------------------------------------------- #
# 结构化参数化
# --------------------------------------------------------------------------- #
def random_skew(K: int, seed: int = 0, scale: float = 0.5) -> np.ndarray:
    """随机反对称矩阵（Cayley / expm 的生成元）。"""
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, float(scale), size=(int(K), int(K)))
    return W - W.T


def cayley_A(W: np.ndarray) -> np.ndarray:
    """Cayley 变换：A = (I+W)^{-1}(I-W)，W 反对称 ⇒ A 正交，A^{-1} = Aᵀ。"""
    W = np.asarray(W, dtype=float)
    if W.shape[0] != W.shape[1]:
        raise ValueError("W 需为方阵")
    if not np.allclose(W, -W.T, atol=1e-9):
        raise ValueError("W 必须反对称，否则 A 不再正交")
    K = W.shape[0]
    I = np.eye(K)
    return np.linalg.solve(I + W, I - W)


def _expm(M: np.ndarray, terms: int = 20) -> np.ndarray:
    """scaling & squaring + Taylor，只为了不依赖 scipy。"""
    A = np.asarray(M, dtype=float)
    nrm = float(np.linalg.norm(A, 1))
    s = 0 if nrm < 1.0 else int(np.ceil(np.log2(nrm)))
    A = A / (2.0 ** s)
    K = A.shape[0]
    R = np.eye(K)
    term = np.eye(K)
    for i in range(1, terms + 1):
        term = term @ A / i
        R = R + term
    for _ in range(s):
        R = R @ R
    return R


def expm_A(S: np.ndarray) -> np.ndarray:
    """矩阵指数：A = expm(S)，S 反对称 ⇒ A 正交，det A = exp(tr S) = 1。"""
    S = np.asarray(S, dtype=float)
    if not np.allclose(S, -S.T, atol=1e-9):
        raise ValueError("S 必须反对称")
    return _expm(S)


def free_A(K: int, seed: int = 0, scale: float = 0.1) -> np.ndarray:
    """无结构初值（用于软正则 / 硬投影那一档做对照）。"""
    rng = np.random.default_rng(seed)
    K = int(K)
    return np.eye(K) + float(scale) * rng.normal(size=(K, K))


def make_A(kind: str = "cayley", K: int = 8, seed: int = 0,
           scale: float = 0.5, sigma0: Optional[float] = None) -> np.ndarray:
    """按 config 造一个可直接用的 A（含可选的硬投影）。"""
    kind = str(kind).lower()
    if kind == "cayley":
        A = cayley_A(random_skew(K, seed=seed, scale=scale))
    elif kind == "expm":
        A = expm_A(random_skew(K, seed=seed, scale=scale))
    elif kind == "free":
        A = free_A(K, seed=seed, scale=scale)
    else:
        raise ValueError(f"未知 A kind: {kind!r}")
    if sigma0 is not None:
        A = project_sigma_min(A, float(sigma0))
    return A


# --------------------------------------------------------------------------- #
# 谱统计（§4 每 epoch 必打的三项）
# --------------------------------------------------------------------------- #
def singular_values(A: np.ndarray) -> np.ndarray:
    return np.linalg.svd(np.asarray(A, dtype=float), compute_uv=False)


def sigma_min(A: np.ndarray) -> float:
    return float(singular_values(A)[-1])


def cond(A: np.ndarray) -> float:
    s = singular_values(A)
    if s[-1] <= 0.0:
        return float("inf")
    return float(s[0] / s[-1])


def logabs_det(A: np.ndarray) -> float:
    sign, ld = np.linalg.slogdet(np.asarray(A, dtype=float))
    if sign == 0:
        return float("-inf")
    return float(ld)


def inverse_norm(A: np.ndarray) -> float:
    """||A^{-1}||₂ = 1/σ_min，§3.3 的误差放大因子。"""
    smin = sigma_min(A)
    return float("inf") if smin <= 0.0 else 1.0 / smin


@dataclass
class AStats:
    sigma_min: float
    sigma_max: float
    cond: float
    logabs_det: float
    inv_norm: float
    fro: float

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


def a_stats(A: np.ndarray) -> AStats:
    A = np.asarray(A, dtype=float)
    s = singular_values(A)
    smin, smax = float(s[-1]), float(s[0])
    return AStats(sigma_min=smin, sigma_max=smax,
                  cond=float("inf") if smin <= 0.0 else smax / smin,
                  logabs_det=logabs_det(A),
                  inv_norm=float("inf") if smin <= 0.0 else 1.0 / smin,
                  fro=float(np.linalg.norm(A, "fro")))


# --------------------------------------------------------------------------- #
# 软正则
# --------------------------------------------------------------------------- #
def det_regularizer(A: np.ndarray, lam: float) -> float:
    """L_det = -λ·log|det A|；det=0 时返回 inf（不许出现不可逆 A）。"""
    if lam <= 0:
        return 0.0
    ld = logabs_det(A)
    if not np.isfinite(ld):
        return float("inf")
    return float(-lam * ld)


def cond_penalty(A: np.ndarray, mu: float) -> float:
    """μ·cond(A)。"""
    if mu <= 0:
        return 0.0
    return float(mu * cond(A))


# --------------------------------------------------------------------------- #
# 硬投影：σ_min(A) ≥ σ0
# --------------------------------------------------------------------------- #
def project_sigma_min(A: np.ndarray, sigma0: float) -> np.ndarray:
    """把奇异值截断到 ≥ σ0；这是到该集合的 Frobenius 最近点。"""
    A = np.asarray(A, dtype=float)
    sigma0 = float(sigma0)
    if sigma0 <= 0:
        return A.copy()
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    s2 = np.maximum(s, sigma0)
    return (U * s2) @ Vt


def set_cond(A: np.ndarray, target: float, keep_smax: bool = True) -> np.ndarray:
    """把条件数调到 target（消融用：看 cond 如何影响回溯误差）。"""
    A = np.asarray(A, dtype=float)
    target = float(target)
    if target < 1.0:
        raise ValueError("target 必须 ≥ 1")
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    smax = float(s[0]) if keep_smax else 1.0
    smin = smax / target
    s2 = np.geomspace(smax, smin, num=s.size)      # 其余奇异值等比铺开
    return (U * s2) @ Vt


if __name__ == "__main__":
    for kind in ("cayley", "expm", "free"):
        A = make_A(kind, K=8, seed=1)
        st = a_stats(A)
        print(f"{kind:7s} σmin={st.sigma_min:.4f} cond={st.cond:.4f} "
              f"logdet={st.logabs_det:.4f} ||A^-1||={st.inv_norm:.4f}")
    A = make_A("free", K=8, seed=2, scale=1.0)
    print("free+proj", a_stats(project_sigma_min(A, 0.3)).sigma_min)
    print("set_cond  ", a_stats(set_cond(A, 10.0)).cond)
