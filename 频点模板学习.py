#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
频点模板学习 (Spectral Template Learning)
=========================================

问题
----
同一个「规律 / 生成机制」下有一大批数据组 X = {x_1, ..., x_J}，每组长度 N。
希望学出一套**固定的 FFT 取点方式**（一个频点集合 S，|S| = M），以后同族的新数据
只采这 M 个频点即可完成重建 / 降传输 / 降功耗，不必每组都重算完整 FFT 再排序。
换一种规律时，算法与代码完全不变，只把训练数据换成新族重跑一次。

核心结论（闭式解，不是启发式搜索）
----------------------------------
由 Parseval 定理，重建误差在被置零的频点上可加：

    E‖s − ŝ‖² = (1/N) · Σ_{k∉S} w[k] · P̄[k]

    P̄[k] = E|S[k]|²          该族的平均功率谱（rfft 单边）
    w[k] = 2  (1 ≤ k < N/2)  实信号共轭对称，一个配额拿两个 bin
         = 1  (k = 0 或 N/2)

期望与求和可交换 ⇒ 最优固定 S 就是按 score[k] = w[k]·P̄[k] 降序取前 M 个。
没有交互项，因此贪心 / 遗传 / 迭代优化都不可能更好；多组数据的价值在于把 P̄[k]
估准，而不是让"选点"这件事变复杂。

用法
----
    tpl = SpectralTemplate(N=512).fit(X_train, noise_power=sigma_e**2)
    curve = tpl.sweep(X_val_clean, X_val_obs, Ms=[...])     # 验证集选 M、防过拟合
    M = tpl.recommend_M(curve, tol=0.05)
    S = tpl.mask(M)                      # 固定取点集合，导出给下游
    x_hat = tpl.reconstruct(x_new, M)    # 只采 M 个频点即重建

    # 换一种规律：只换 X_train，其余一行不改
    tpl2 = SpectralTemplate(N=512).fit(X_train_family_B, noise_power=...)

    # 命令行
    python 频点模板学习.py --demo
    python 频点模板学习.py --fit data.npy --out 模板.json --M 16
    python 频点模板学习.py --fit data.npy --noise-only noise.npy --out 模板.json

依赖：numpy（演示图另需 matplotlib）
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


# --------------------------------------------------------------------------- #
# 核心类
# --------------------------------------------------------------------------- #
class SpectralTemplate:
    """为一个信号族学习固定的 FFT 取点模板。"""

    def __init__(self, N: int, smooth: float = 0.0, shrink: float = 0.0,
                 oversub: float = 1.0):
        if N <= 0 or N % 2:
            raise ValueError("本实现要求 N 为正偶数（rfft 共轭对称端点才好处理）")
        self.N = int(N)
        self.K = self.N // 2 + 1
        # 共轭对称权重：内部点一个配额对应 {k, N-k} 两个 bin
        self.w = np.full(self.K, 2.0)
        self.w[0] = 1.0
        self.w[-1] = 1.0
        self.smooth = float(smooth)     # 谱的高斯平滑 sigma（bin 单位），抗小样本方差
        self.shrink = float(shrink)     # 向全局均值收缩比例，抗过拟合
        # 谱减过减因子：J 小时纯噪声 bin 的周期图有正残留，减掉 λ·σ² 可压掉假谱峰；
        # λ 太大也会压掉弱信号，建议 1.0~2.0，用验证集挑。
        self.oversub = float(oversub)
        self.P: Optional[np.ndarray] = None       # 去偏后的信号功率谱估计
        self.P_obs: Optional[np.ndarray] = None   # 观测平均周期图
        self.sigma2: Optional[np.ndarray] = None  # 每个 rfft bin 的噪声功率
        self.score: Optional[np.ndarray] = None
        self.order: Optional[np.ndarray] = None
        self.J = 0

    # ---------------------------------------------------------------- #
    # 噪声功率估计
    # ---------------------------------------------------------------- #
    @staticmethod
    def _estimate_noise_floor(P_obs: np.ndarray, tail_frac: float = 0.25,
                              scalar_time_var: Optional[float] = None,
                              N: Optional[int] = None) -> np.ndarray:
        """
        估 rfft 每个 bin 的噪声功率 sigma2[k]。

        - 给了 scalar_time_var（时域白噪声方差 σ_e²）：白噪声在 rfft 上功率恒为 N·σ_e²，
          此时加常数不改变排序，但仍要去偏才能算准「保留能量 / 误差」。
        - 未给：用最高频段（默认后 25% bin）的中位数估一个平坦噪声底，
          前提是信号能量在该频段可忽略；有色噪声建议直接传 noise_only 数据。
        """
        K = len(P_obs)
        if scalar_time_var is not None:
            if N is None:
                raise ValueError("给 scalar_time_var 时需同时给 N")
            return np.full(K, float(scalar_time_var) * N)

        n_tail = max(8, int(K * tail_frac))
        med = float(np.median(P_obs[-n_tail:]))
        # 指数分布中位数 = ln2 · 均值 ⇒ 反推均值
        mean_est = med / np.log(2.0)
        return np.full(K, max(mean_est, 0.0))

    @staticmethod
    def _gaussian_kernel(sigma: float) -> np.ndarray:
        r = max(1, int(np.ceil(3 * sigma)))
        x = np.arange(-r, r + 1, dtype=float)
        k = np.exp(-0.5 * (x / sigma) ** 2)
        return k / k.sum()

    # ---------------------------------------------------------------- #
    # 训练
    # ---------------------------------------------------------------- #
    def fit(
        self,
        X: np.ndarray,
        noise_power: Optional[float | np.ndarray] = None,
        noise_only: Optional[np.ndarray] = None,
        tail_frac: float = 0.25,
    ) -> "SpectralTemplate":
        """
        Parameters
        ----------
        X : (J, N) 同族观测数据组，可含噪
        noise_power : 时域白噪声方差 σ_e²，或每个 rfft bin 的噪声功率数组 (K,)
        noise_only : (J0, N) 纯噪声片段，优先用于有色噪声谱估计
        tail_frac : 用高频尾部估噪声底的比例（仅当上面两项都没给时生效）
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.N:
            raise ValueError(f"X 需为 (J, {self.N}) 的二维数组，当前 {X.shape}")
        self.J = X.shape[0]

        Z = np.fft.rfft(X, axis=1)                       # (J, K)
        self.P_obs = (np.abs(Z) ** 2).mean(axis=0)        # 平均周期图

        # 1) 噪声功率
        if noise_only is not None:
            Zn = np.fft.rfft(np.asarray(noise_only, float), axis=1)
            self.sigma2 = (np.abs(Zn) ** 2).mean(axis=0)
        elif noise_power is not None:
            if np.isscalar(noise_power):
                self.sigma2 = np.full(self.K, float(noise_power) * self.N)
            else:
                self.sigma2 = np.asarray(noise_power, float)
                if self.sigma2.shape != (self.K,):
                    raise ValueError(f"noise_power 数组长度需为 {self.K}")
        else:
            self.sigma2 = self._estimate_noise_floor(self.P_obs, tail_frac, N=self.N)

        # 2) 谱减去偏：白噪声是常数偏移（不改变排序），有色噪声则会改变排序，必须减。
        #    J 有限时纯噪声 bin 会留正的随机尖峰，用 oversub>1 过减把它压掉。
        P = np.maximum(self.P_obs - self.oversub * self.sigma2, 0.0)

        # 3) 降方差（可选）：小 J 时避免把单个样本的偶然噪声尖峰学进模板
        if self.smooth > 0:
            ker = self._gaussian_kernel(self.smooth)
            P = np.convolve(np.pad(P, (len(ker)//2, len(ker)//2), mode="edge"),
                            ker, mode="valid")[:self.K]
        if self.shrink > 0:
            P = (1 - self.shrink) * P + self.shrink * P.mean()

        self.P = np.maximum(P, 0.0)
        self.score = self.w * self.P
        # 稳定排序：score 相同时低频优先，便于复现
        self.order = np.lexsort((np.arange(self.K), -self.score))
        return self

    # ---------------------------------------------------------------- #
    # 取点模板
    # ---------------------------------------------------------------- #
    def mask(self, M: int, wiener: bool = False) -> np.ndarray:
        """
        返回长度 K 的 0/1（或 Wiener 增益）模板。

        wiener=True 时选中点不是原样保留，而是乘 H[k]=P/(P+sigma2)，
        在「取点」的同时顺手完成 MMSE 降噪（见上一轮讨论）。
        """
        if self.order is None:
            raise RuntimeError("请先调用 fit()")
        M = int(np.clip(M, 1, self.K))
        m = np.zeros(self.K)
        idx = self.order[:M]
        if wiener:
            H = self.P / np.maximum(self.P + self.sigma2, 1e-30)
            m[idx] = H[idx]
        else:
            m[idx] = 1.0
        return m

    def indices(self, M: int) -> np.ndarray:
        """选中的单边频点 k（升序），便于直接喂给采集端。"""
        if self.order is None:
            raise RuntimeError("请先调用 fit()")
        return np.sort(self.order[:int(np.clip(M, 1, self.K))])

    def bin_count(self, M: int) -> int:
        """实际参与 IFFT 的 bin 数（上一轮解释过的共轭对称配额换算）。"""
        return int(self.w[self.indices(M)].sum())

    def effective_points(self, rel: float = 1e-6) -> int:
        """
        去偏后 score 仍显著大于 0 的频点个数 ≈ 该族真实谱支撑的大小。
        **M 超过这个数就是在往模板里塞纯噪声 bin**，是选 M 的一个天然上界。
        """
        if self.score is None:
            raise RuntimeError("请先调用 fit()")
        return int((self.score > max(self.score.max() * rel, 1e-30)).sum())

    def ranked_indices(self, M: int) -> np.ndarray:
        """按 score 降序返回选中频点（不排序），便于看「谁排第一」。"""
        if self.order is None:
            raise RuntimeError("请先调用 fit()")
        return self.order[:int(np.clip(M, 1, self.K))].copy()

    def reconstruct(self, x: np.ndarray, M: int, wiener: bool = False) -> np.ndarray:
        """只采 M 个频点并重建。x 可为 (N,) 或 (J, N)。"""
        x = np.asarray(x, float)
        single = x.ndim == 1
        X = x[None, :] if single else x
        if X.shape[1] != self.N:
            raise ValueError(f"x 长度需为 {self.N}")
        m = self.mask(M, wiener=wiener)
        shat = np.fft.irfft(np.fft.rfft(X, axis=1) * m[None, :], n=self.N, axis=1)
        return shat[0] if single else shat

    # ---------------------------------------------------------------- #
    # 族内一致性：防止把别的规律混进训练集污染模板
    # ---------------------------------------------------------------- #
    def cohesion(self, X: np.ndarray, quantile: float = 0.10) -> dict:
        """
        每组数据自己的谱形状与族内平均谱的余弦相似度。
        若混入了别的规律，相似度会明显分叉；返回低分位阈值与离群组下标，
        便于先剔除 / 先聚类再逐簇学模板。
        """
        X = np.asarray(X, float)
        Z = np.fft.rfft(X, axis=1)
        Pj = np.abs(Z) ** 2
        ref = Pj.mean(axis=0)
        denom = np.linalg.norm(Pj, axis=1) * np.linalg.norm(ref)
        sim = (Pj @ ref) / np.maximum(denom, 1e-30)
        thr = float(np.quantile(sim, quantile))
        return {"similarity": sim.tolist(), "threshold": thr,
                "outliers": np.where(sim < thr)[0].tolist(),
                "median": float(np.median(sim))}

    # ---------------------------------------------------------------- #
    # 任务驱动取点：下游若不是「重建」而是「区分规律 / 检测」，换排序键
    # ---------------------------------------------------------------- #
    def fit_by_task(self, X: np.ndarray, labels: np.ndarray) -> "SpectralTemplate":
        """
        给每组数据一个类别 / 任务标签，按每个频点的判别力（单因素 ANOVA F 值）
        重新排序，学出对下游任务最有用的固定频点集合。算法框架不变，只换 score。
        """
        X = np.asarray(X, float)
        y = np.asarray(labels)
        if X.ndim != 2 or X.shape[1] != self.N or len(y) != X.shape[0]:
            raise ValueError("X 需为 (J, N)，labels 长度需为 J")
        A = np.abs(np.fft.rfft(X, axis=1)) ** 2       # (J, K) 每组的功率谱
        classes = np.unique(y)
        grand = A.mean(axis=0)
        ss_between = np.zeros(self.K)
        ss_within = np.zeros(self.K)
        for c in classes:
            Ac = A[y == c]
            ss_between += len(Ac) * (Ac.mean(axis=0) - grand) ** 2
            ss_within += ((Ac - Ac.mean(axis=0)) ** 2).sum(axis=0)
        df1, df2 = len(classes) - 1, max(1, len(y) - len(classes))
        F = (ss_between / df1) / np.maximum(ss_within / df2, 1e-30)
        self.J, self.P_obs, self.P = len(y), A.mean(axis=0), A.mean(axis=0)
        self.sigma2 = np.zeros(self.K)
        self.score = self.w * F
        self.order = np.lexsort((np.arange(self.K), -self.score))
        return self

    # ---------------------------------------------------------------- #
    # 评估 / 选 M
    # ---------------------------------------------------------------- #
    def sweep(
        self,
        S_clean: np.ndarray,
        S_obs: np.ndarray,
        Ms: Iterable[int],
        seed: int = 0,
    ) -> dict:
        """
        在**独立验证集**上扫 M，输出各基线的相对误差曲线。
        S_clean 是干净真值（有就用；没有时可换成 SURE / 交叉验证，见文档）。

        返回 {"M": [...], "learned": [...], "learned_wiener": [...],
              "uniform": [...], "random": [...], "per_sample": [...],
              "oracle": [...], "energy": [...]}
        """
        S_clean = np.asarray(S_clean, float)
        S_obs = np.asarray(S_obs, float)
        if S_clean.shape != S_obs.shape or S_clean.shape[1] != self.N:
            raise ValueError("验证集形状不匹配")
        den = float((S_clean ** 2).sum())
        rng = np.random.default_rng(seed)
        Z = np.fft.rfft(S_obs, axis=1)
        P_obs_val = np.abs(Z) ** 2
        Jv, K = Z.shape

        # oracle 模板：用干净验证集的真实平均功率谱，作为理论参考下界
        Zc = np.fft.rfft(S_clean, axis=1)
        P_true = (np.abs(Zc) ** 2).mean(axis=0)
        oracle_order = np.lexsort((np.arange(K), -(self.w * P_true)))

        def err(shat: np.ndarray) -> float:
            return float(np.sqrt(((S_clean - shat) ** 2).sum() / den))

        out = {k: [] for k in
               ("learned", "learned_wiener", "uniform", "random",
                "per_sample", "oracle", "oracle_topM_energy", "learned_energy")}
        out["M"] = []
        total_energy = float((self.w * P_true).sum())

        for M in Ms:
            M = int(np.clip(M, 1, self.K))
            out["M"].append(M)

            # 本方法：固定模板
            m = self.mask(M)
            out["learned"].append(err(np.fft.irfft(Z * m[None, :], n=self.N, axis=1)))
            out["learned_wiener"].append(
                err(np.fft.irfft(Z * self.mask(M, wiener=True)[None, :], n=self.N, axis=1)))
            out["oracle_topM_energy"].append(
                float((self.w[oracle_order[:M]] * P_true[oracle_order[:M]]).sum() / total_energy))
            out["learned_energy"].append(
                float((self.w[self.order[:M]] * P_true[self.order[:M]]).sum() / total_energy))

            # 基线 1：均匀等间隔（页面默认）
            mu = np.zeros(K)
            mu[np.unique(np.round(np.linspace(0, K - 1, M)).astype(int))] = 1.0
            out["uniform"].append(err(np.fft.irfft(Z * mu[None, :], n=self.N, axis=1)))

            # 基线 2：随机取点
            mr = np.zeros(K)
            mr[rng.choice(K, size=M, replace=False)] = 1.0
            out["random"].append(err(np.fft.irfft(Z * mr[None, :], n=self.N, axis=1)))

            # 基线 3：每个样本自己重排 top-M（需全谱 + 每组重算，工程上更贵）
            idx = np.argsort(-P_obs_val * self.w[None, :], axis=1)[:, :M]
            mp = np.zeros((Jv, K))
            np.put_along_axis(mp, idx, 1.0, axis=1)
            out["per_sample"].append(err(np.fft.irfft(Z * mp, n=self.N, axis=1)))

            # 理论参考：oracle 固定模板
            mo = np.zeros(K)
            mo[oracle_order[:M]] = 1.0
            out["oracle"].append(err(np.fft.irfft(Z * mo[None, :], n=self.N, axis=1)))

        return out

    @staticmethod
    def select_M(curve: dict, tol: float = 0.05, key: str = "learned_wiener") -> dict:
        """
        在验证曲线上选 M。

        注意：有噪声时硬阈值曲线是 **U 形** —— M 太小丢信号，M 太大把噪声全放进来
        （M=K 时重建 = 含噪观测，误差即噪声地板）。所以不能默认「M 越大越好」。
        默认用 learned_wiener 曲线（Wiener 收缩后单调下降，可安全取达标最小 M）。

        返回 M_best（全局误差最小）、M_at_tol（达标最小 M）、噪声地板等。
        """
        Ms = np.asarray(curve["M"])
        arr = np.asarray(curve[key], float)
        hard = np.asarray(curve["learned"], float)
        i_best = int(arr.argmin())
        hits = np.where(arr <= tol)[0]
        return {
            "key": key, "tol": tol,
            "M_best": int(Ms[i_best]), "err_best": float(arr[i_best]),
            "M_at_tol": int(Ms[hits[0]]) if len(hits) else None,
            "err_at_tol": float(arr[hits[0]]) if len(hits) else None,
            "hit": bool(len(hits)),
            "noise_floor": float(hard[-1]),
            "hard_u_shaped": bool(hard.argmin() < len(Ms) - 1),
            "wiener_monotone": bool(np.all(np.diff(np.asarray(curve["learned_wiener"]))
                                           <= 1e-3)),
        }

    @classmethod
    def recommend_M(cls, curve: dict, tol: float = 0.05,
                    key: str = "learned_wiener") -> tuple[int, float]:
        """薄封装：返回 (M, 误差)。优先给达标最小 M，达不到则给全局最优 M。"""
        r = cls.select_M(curve, tol, key)
        return (r["M_at_tol"], r["err_at_tol"]) if r["hit"] else (r["M_best"], r["err_best"])

    # ---------------------------------------------------------------- #
    # 导出 / 载入（给下游数据处理用）
    # ---------------------------------------------------------------- #
    def export(self, path: str | Path, M_recommended: Optional[int] = None,
               meta: Optional[dict] = None, curve: Optional[dict] = None) -> Path:
        if self.order is None:
            raise RuntimeError("请先调用 fit()")
        M = int(M_recommended or self.K)
        idx = self.indices(M)
        H = self.P / np.maximum(self.P + self.sigma2, 1e-30)
        payload = {
            "version": 1,
            "N": self.N,
            "K": self.K,
            "training_groups": self.J,
            "noise_model": "per-bin rfft power",
            "sigma2_mean": float(self.sigma2.mean()),
            "M_recommended": M,
            "effective_points": self.effective_points(),
            "bin_count": self.bin_count(M),
            "selected_k": idx.tolist(),
            "score": self.score[idx].tolist(),
            "wiener_gain": H[idx].tolist(),
            "full_score": self.score.tolist(),       # 下游想改 M 时直接重排即可
            "notes": "实信号需按 {k, N-k} 共轭对称使用；k=0 与 k=N/2 仅一次。",
            "meta": meta or {},
        }
        if curve is not None:
            payload["validation_curve"] = {k: (np.asarray(v).tolist()
                                               if isinstance(v, (list, np.ndarray)) else v)
                                           for k, v in curve.items()}
        p = Path(path)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> dict:
        return json.loads(Path(path).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 演示：三种「规律」，验证算法换族即用
# --------------------------------------------------------------------------- #
def make_family(name: str, J: int, N: int, rng: np.random.Generator) -> np.ndarray:
    """生成同一规律下的 J 组干净信号（幅度/相位/位置抖动，但生成机制固定）。"""
    t = np.arange(N) / N
    out = np.empty((J, N))
    for j in range(J):
        if name == "窄带三正弦":
            ks = (5, 23, 41)
            a = rng.uniform(0.35, 0.85, 3)
            ph = rng.uniform(0, 2 * np.pi, 3)
            s = sum(ai * np.sin(2 * np.pi * k * t + p) for k, ai, p in zip(ks, a, ph))
        elif name == "高斯脉冲包":
            mu = rng.uniform(0.35, 0.65)
            sg = rng.uniform(0.030, 0.070)
            sign = rng.choice([-1.0, 1.0])
            s = sign * 1.05 * np.exp(-0.5 * ((t - mu) / sg) ** 2) \
                - 0.35 * np.exp(-0.5 * ((t - (1 - mu)) / (sg * 1.8)) ** 2)
        elif name == "线性扫频":
            f0 = rng.uniform(1.0, 5.0)
            f1 = rng.uniform(25.0, 42.0)
            s = 0.85 * np.sin(2 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t ** 2)
                              + rng.uniform(0, 2 * np.pi))
        else:
            raise ValueError(name)
        out[j] = s
    return out


def run_demo(sigma_e: float = 0.15, J_train: int = 240, J_val: int = 100,
             N: int = 512, out_dir: str = "/data/workspace") -> None:
    Ms = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 257]
    families = ["窄带三正弦", "高斯脉冲包", "线性扫频"]
    rng = np.random.default_rng(20261205)
    all_curves = {}
    print(f"N={N}  训练组数 J={J_train}  验证组数 Jv={J_val}  时域噪声 σ_e={sigma_e}")
    print(f"噪声功率(rfft每bin) ≈ {sigma_e**2 * N:.3f}\n")

    for fam in families:
        s_tr = make_family(fam, J_train, N, rng)
        s_va = make_family(fam, J_val, N, rng)
        x_tr = s_tr + rng.normal(0, sigma_e, s_tr.shape)
        x_va = s_va + rng.normal(0, sigma_e, s_va.shape)

        # >>> 换一种规律，下面这三行完全不变 <<<
        tpl = SpectralTemplate(N=N).fit(x_tr, noise_power=sigma_e ** 2)
        curve = tpl.sweep(s_va, x_va, Ms, seed=42)
        all_curves[fam] = curve
        # ----------------------------------------

        r = tpl.select_M(curve, tol=0.05)
        top = tpl.indices(12)
        print(f"【{fam}】")
        print(f"  学到的前 12 个频点 k : {top.tolist()}")
        print(f"  硬阈值最优 M = {np.array(curve['M'])[np.array(curve['learned']).argmin()]:3d}"
              f"   Wiener 最优 M = {np.array(curve['M'])[np.array(curve['learned_wiener']).argmin()]:3d}"
              f"   噪声地板(M=257) = {r['noise_floor']*100:.2f}%"
              f"   {'硬阈值U形' if r['hard_u_shaped'] else '硬阈值单调'}, "
              f"Wiener{'单调' if r['wiener_monotone'] else '非单调'}")
        print(f"  误差≤5% 最小 M = {r['M_at_tol'] if r['hit'] else '未达标'}  "
              f"(全局最优 M={r['M_best']}, {r['err_best']*100:.2f}%)")
        i12 = int(np.where(np.array(curve["M"]) == 12)[0][0])
        print(f"  M=12 验证误差: 模板 {curve['learned'][i12]*100:6.2f}% | "
              f"模板+Wiener {curve['learned_wiener'][i12]*100:6.2f}% | "
              f"单样本重排 {curve['per_sample'][i12]*100:6.2f}% | "
              f"均匀 {curve['uniform'][i12]*100:6.2f}% | "
              f"随机 {curve['random'][i12]*100:6.2f}% | "
              f"oracle {curve['oracle'][i12]*100:6.2f}%")
        print(f"  M=12 模板实际保留能量 {curve['learned_energy'][i12]*100:.1f}%"
              f"（理论 top-12 上限 {curve['oracle_topM_energy'][i12]*100:.1f}%）\n")

        M_out = r["M_at_tol"] or r["M_best"]
        tpl.export(Path(out_dir) / f"模板_{fam}.json",
                   M_recommended=M_out,
                   meta={"family": fam, "sigma_e": sigma_e, "N": N,
                         "selection": r},
                   curve=curve)

    _plot(all_curves, Ms, Path(out_dir) / "频点模板_验证曲线.png")
    _selftest(N, sigma_e, out_dir)


def _selftest(N: int, sigma_e: float, out_dir: str) -> None:
    """三个工程自检：噪声底自动估计、混入异族时的检出、下游判别式取点。"""
    rng = np.random.default_rng(777)
    print("── 工程自检 ──")

    # 1) 不提供 σ_e，用高频尾部自动估噪声底，看学到的频点是否一致
    s = make_family("窄带三正弦", 240, N, rng)
    x = s + rng.normal(0, sigma_e, s.shape)
    a = SpectralTemplate(N).fit(x, noise_power=sigma_e ** 2).indices(3)
    b = SpectralTemplate(N).fit(x).indices(3)     # 完全不给噪声信息
    print(f"1) 自动估噪声底: 已知σ 学到 {a.tolist()} / 未知σ 学到 {b.tolist()} "
          f"→ {'一致' if np.array_equal(a, b) else '不一致'}")

    # 2) 训练集混入 15% 别的规律，族内一致性应能把它们挑出来
    sa = make_family("窄带三正弦", 200, N, rng)
    sb = make_family("线性扫频", 35, N, rng)
    mixed = np.vstack([sa, sb])
    rng.shuffle(mixed)
    coh = SpectralTemplate(N).cohesion(mixed, quantile=0.15)
    flags = len(coh["outliers"])
    print(f"2) 混入异族检出: 低分位阈值={coh['threshold']:.3f}, "
          f"标记 {flags} 组可疑（实际混入 35 组），族内中位相似度={coh['median']:.3f}")

    # 3) 下游若是「区分两种规律」，判别式取点应同时挑出两族各自独有的谱峰
    t = np.arange(N) / N
    def tones(ks, J):
        ph = rng.uniform(0, 2 * np.pi, (J, len(ks)))
        a = rng.uniform(.4, .8, (J, len(ks)))
        return (a[:, :, None] * np.sin(2 * np.pi * np.array(ks)[None, :, None] * t[None, None, :]
                                      + ph[:, :, None])).sum(axis=1)
    xa = tones((5, 23, 41), 120) + rng.normal(0, .1, (120, N))
    xb = tones((11, 37, 61), 120) + rng.normal(0, .1, (120, N))
    X2 = np.vstack([xa, xb]); y2 = np.r_[np.zeros(120), np.ones(120)]
    t_task = SpectralTemplate(N).fit_by_task(X2, y2)
    t_rec = SpectralTemplate(N).fit(xa)
    hit = lambda tp: len(set(tp.indices(6).tolist()) & {11, 37, 61})
    print(f"3) 任务驱动取点: 判别式 top-6={t_task.indices(6).tolist()} "
          f"(含 B 族独有峰 {hit(t_task)} 个), "
          f"重建式 top-6={t_rec.indices(6).tolist()} (含 B 族独有峰 {hit(t_rec)} 个)"
          f" → 排序键确实随目标改变")

    # 4) 小样本 + 过减：识别「这个族其实只有 1 个真实频点」
    t = np.arange(N) / N
    x1 = np.array([0.7 * np.sin(2 * np.pi * 5 * t + rng.uniform(0, 6.28))
                   + rng.normal(0, .1, N) for _ in range(60)])
    for lam in (1.0, 2.0):
        tp = SpectralTemplate(N, oversub=lam).fit(x1, noise_power=.1 ** 2)
        print(f"4) J=60, λ={lam}: 有效频点 {tp.effective_points():3d} 个, "
              f"排名第一 k={tp.ranked_indices(1)[0]}, "
              f"top-8={tp.ranked_indices(8).tolist()}")
    print("   （λ 足够时 M 不该超过有效频点数，否则只是在加噪声）")
    print()


def _plot(all_curves: dict, Ms: list[int], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("（未安装 matplotlib，跳过绘图）")
        return
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    series = [
        ("learned", "固定模板（本方法）", "#c2185b", 2.4, "-"),
        ("learned_wiener", "固定模板 + Wiener 收缩", "#ff7043", 1.8, "-"),
        ("per_sample", "单样本重排 top-M", "#7b1fa2", 1.6, "--"),
        ("uniform", "均匀等间隔", "#1976d2", 1.6, "-."),
        ("random", "随机取点", "#90a4ae", 1.4, ":"),
        ("oracle", "oracle 模板（理论参考）", "#455a64", 1.3, (0, (2, 2))),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for ax, (fam, c) in zip(axes, all_curves.items()):
        for key, label, color, lw, ls in series:
            ax.plot(c["M"], np.array(c[key]) * 100, label=label,
                    color=color, lw=lw, ls=ls, marker="o" if key == "learned" else None,
                    markersize=3.5, markevery=2)
        ax.set_xscale("log", base=2)
        ax.set_title(fam, fontsize=13)
        ax.set_xlabel("取点数量 M（log₂）")
        ax.grid(alpha=.3, which="both")
        ax.set_ylim(-3, 105)
    axes[0].set_ylabel("验证集相对重建误差（%）\n对干净信号")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=10,
               bbox_to_anchor=(.5, 1.10), frameon=False)
    fig.suptitle("同一算法在三种不同规律上的表现：按族内平均功率谱学固定取点模板",
                 fontsize=13, y=1.16)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"验证曲线图 → {path}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="为同一规律的数据组学习最佳 FFT 取点模板")
    ap.add_argument("--demo", action="store_true", help="跑三族演示并导出模板与验证图")
    ap.add_argument("--fit", type=str, help="训练数据 .npy / .csv，形状 (J, N)")
    ap.add_argument("--noise-only", type=str, help="纯噪声片段（有色噪声时用）")
    ap.add_argument("--sigma-e", type=float, default=None, help="已知时域白噪声标准差 σ_e")
    ap.add_argument("--M", type=int, default=16, help="导出模板的取点数量")
    ap.add_argument("--oversub", type=float, default=1.0,
                    help="谱减过减因子 λ，样本少/噪声尖峰多时调 1.5~2.0")
    ap.add_argument("--smooth", type=float, default=0.0, help="平均谱高斯平滑 sigma（bin）")
    ap.add_argument("--shrink", type=float, default=0.0, help="向全局均值收缩比例 0~1")
    ap.add_argument("--out", type=str, default="频点模板.json")
    args = ap.parse_args()

    if args.demo:
        run_demo()
        return
    if not args.fit:
        ap.print_help()
        return

    p = Path(args.fit)
    X = np.load(p) if p.suffix == ".npy" else np.loadtxt(p, delimiter=",")
    if X.ndim == 1:
        X = X[None, :]
    N = X.shape[1]
    noise_only = None
    if args.noise_only:
        q = Path(args.noise_only)
        noise_only = np.load(q) if q.suffix == ".npy" else np.loadtxt(q, delimiter=",")
    sigma = args.sigma_e ** 2 if args.sigma_e is not None else None

    tpl = SpectralTemplate(N=N, smooth=args.smooth, shrink=args.shrink,
                           oversub=args.oversub).fit(X, noise_power=sigma,
                                                     noise_only=noise_only)
    out = tpl.export(args.out, M_recommended=args.M,
                     meta={"source": str(p), "sigma_e": args.sigma_e,
                           "oversub": args.oversub})
    neff = tpl.effective_points()
    print(f"训练组数 J={tpl.J}，N={N}，导出 M={args.M}（实际 IFFT bin={tpl.bin_count(args.M)}）")
    print(f"选中频点 k = {tpl.indices(args.M).tolist()}")
    if args.M > neff:
        print(f"提示：该族去偏后仅 {neff} 个显著频点，M={args.M} 中有 "
              f"{args.M - neff} 个是零分占位点，会带进噪声；建议 M≤{neff} 或用 --oversub 调大")
    print(f"模板 → {out}")


if __name__ == "__main__":
    main()
