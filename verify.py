#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§8 最小验证实验：先把闭环跑通，再谈放大。

七项验收（§8 表格）：
  1 维度闭环      step 输出恒为 K；2n+2k==K（draft）/ bin_count 之和==K（strict）
  2 A 可逆        det(A)≠0，σ_min(A)、cond(A) 有限并落盘
  3 单步复原对账  实测 ‖în−in‖² ≈ Σ_{k∉S} w_k|c_k|²（Parseval）
  4 逐层回溯      traceback(m_T, T_trace) 返回 T_trace 组 (m̂, în)，无 NaN
  5 参数与 t 无关 序列长 20 / 200 两次参数量一致
  6 误差曲线      ‖în_{t−τ}−in_{t−τ}‖ 随 τ 的曲线 —— 交付物
  7 消融          S0 vs §7 模板 / 不同 (n,k) / 不同 σ0 / fit vs fit_by_task

用法：
    python verify.py                       # 读 config.yaml
    python verify.py --family 线性扫频
    python verify.py --selector template --fit-template   # 先学模板再验
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cell import TRNNCell, bin_count, bin_weight, fft_unitary, rfft_len          # noqa: E402
from constraints import (a_stats, cayley_A, cond, free_A, make_A,             # noqa: E402
                        project_sigma_min, random_skew, sigma_min)
from selector import AdaptiveSelector, FixedLowpass, TemplateSelector, make_selector  # noqa: E402

FAMILIES = ["窄带三正弦", "高斯脉冲包", "线性扫频"]


# --------------------------------------------------------------------------- #
# 基础设施
# --------------------------------------------------------------------------- #
def load_config(path: Path) -> dict:
    try:
        import yaml
    except ImportError:                                   # pragma: no cover
        raise SystemExit("读 config.yaml 需要 pyyaml：pip install pyyaml")
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_tpl_module():
    """把仓库内的 `频点模板学习.py` 作为模块载入（复用，不复制算法）。"""
    p = HERE / "频点模板学习.py"
    spec = importlib.util.spec_from_file_location("freq_template", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


def make_seqs(tpl, family: str, J: int, T: int, N: int, rng) -> List[np.ndarray]:
    """每步一个该族的采样向量（§0：不预设模态，也不假设局部平滑）。"""
    return [tpl.make_family(family, T, N, rng) for _ in range(J)]


# --------------------------------------------------------------------------- #
# 造 cell（含 §7.4 的模板学习流程）
# --------------------------------------------------------------------------- #
class Builder:
    def __init__(self, cfg: dict, tpl, rng, out: Path, seqs_by_family: Dict[str, List[np.ndarray]]):
        self.cfg = cfg
        self.tpl = tpl
        self.rng = rng
        self.out = out
        self.seqs = seqs_by_family
        m = cfg["model"]
        self.N, self.K = int(m["N"]), int(m["K"])
        self.n, self.k = int(m["n"]), int(m["k"])
        self._tpl_paths: Dict[Tuple[str, int, int], Path] = {}

    # ---- §7.4：用当前网络产生的 m 样本 + in 样本学一套固定 S ----
    def template_for(self, family: str, L: int, M: int) -> Path:
        key = (family, L, M)
        if key in self._tpl_paths:
            return self._tpl_paths[key]
        boot = self._cell("s0", family=family)
        X_in, X_m = [], []
        for seq in self.seqs[family]:
            X_in.append(seq)
            X_m.append(boot.run(seq)["states"][:-1])      # m_{t-1}：不是随机初始化的状态谱
        X_in_cat = np.vstack(X_in)
        X_m_cat = np.vstack(X_m)
        X = X_in_cat if L == self.N else X_m_cat
        # §7.6：m 是内部状态，无外部观测噪声（sigma2≈0、不过减）；in 支路才可能有噪声
        sigma_e = float(self.cfg["verify"].get("sigma_e", 0.0) or 0.0)
        noise = sigma_e ** 2 if (L == self.N and sigma_e > 0) else 0.0
        tp = self.tpl.SpectralTemplate(L).fit(X, noise_power=noise)
        p = self.out / f"模板_{family}_{'in' if L == self.N else 'm'}.json"
        tp.export(p, M_recommended=M,
                  meta={"family": family, "L": L, "M": M,
                        "effective_points": tp.effective_points(),
                        "note": "§7.4：S_m 用当前网络跑出的 m 状态样本学习"})
        if M > tp.effective_points():
            print(f"  [提示] {family} 支路长度 {L}：M={M} > 有效频点 "
                  f"{tp.effective_points()}，多余槽位是零分占位点（§7.5）")
        self._tpl_paths[key] = p
        return p

    def _cell(self, kind: str, n: Optional[int] = None, k: Optional[int] = None,
              A: Optional[np.ndarray] = None, family: Optional[str] = None,
              selector_kind: Optional[str] = None) -> TRNNCell:
        a = self.cfg["A"]
        n = self.n if n is None else int(n)
        k = self.k if k is None else int(k)
        if A is None:
            A = make_A(a["kind"], self.K, seed=int(self.cfg["model"].get("seed", 0)),
                       scale=float(a.get("scale", 0.5)), sigma0=a.get("sigma0"))
        kind = selector_kind or kind
        if kind == "template":
            if family is None:
                raise ValueError("kind=template 需要 family（每族一套模板）")
            p_in = self.template_for(family, self.N, n)
            p_m = self.template_for(family, self.K, k)
            sel_in, sel_m = TemplateSelector(self.N, path=p_in, M=n), \
                            TemplateSelector(self.K, path=p_m, M=k)
        elif kind == "s1":
            sel_in, sel_m = AdaptiveSelector(self.N, n), AdaptiveSelector(self.K, k)
        else:
            sel_in, sel_m = FixedLowpass(self.N, n), FixedLowpass(self.K, k)
        return TRNNCell(self.N, self.K, n, k, selector_in=sel_in, selector_m=sel_m,
                        pack=self.cfg["model"].get("pack", "amp_phase"),
                        dim_mode=self.cfg["model"].get("dim_mode", "draft"), A=A)

    def cell(self, kind: str = "s0", **kw) -> TRNNCell:
        return self._cell(kind, **kw)


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def tau_rel_errors(cell: TRNNCell, seqs: Sequence[np.ndarray], T_trace: int) -> Tuple[np.ndarray, float]:
    """RMS 相对误差随 τ 的曲线（τ=0 即最后一步 in_T）＋ 平均高频丢弃占比。"""
    num = np.zeros(T_trace)
    den = np.zeros(T_trace)
    drops: List[float] = []
    for seq in seqs:
        T = seq.shape[0]
        if T < T_trace:
            raise ValueError(f"序列长 {T} < T_trace={T_trace}")
        r = cell.run(seq)
        drops.extend(r["dropped_ratio"]["in"])
        for i, (_m_hat, in_hat) in enumerate(cell.traceback(r["states"][-1], T_trace)):
            ref = seq[T - 1 - i]
            num[i] += float(((in_hat - ref) ** 2).sum())
            den[i] += float((ref ** 2).sum())
    curve = np.sqrt(num / np.maximum(den, 1e-30))
    return curve, float(np.mean(drops)) if drops else 0.0


# --------------------------------------------------------------------------- #
# 七项验收
# --------------------------------------------------------------------------- #
def check_dims(cell: TRNNCell) -> dict:
    out = {}
    rng = np.random.default_rng(0)
    m = cell.initial_state()
    m2 = cell.step(rng.normal(size=cell.N), m)
    out["step_shape"] = list(m2.shape)
    out["K"] = cell.K
    out["ok_step"] = bool(m2.size == cell.K)
    out["draft_2n_plus_2k"] = 2 * cell.n + 2 * cell.k
    if cell.S_in is not None and cell.S_m is not None:
        out["bin_count_sum"] = bin_count(cell.N, cell.S_in) + bin_count(cell.K, cell.S_m)
    else:
        out["bin_count_sum"] = None
    out["dim_mode"] = cell.dim_mode
    out["d_in"], out["d_m"] = cell.d_in, cell.d_m
    out["ok_dims"] = bool(cell.d_in + cell.d_m == cell.K)
    out["ok"] = out["ok_step"] and out["ok_dims"]
    return out


def check_A(cell: TRNNCell) -> dict:
    st = a_stats(cell.A)
    out = st.as_dict()
    out["det_finite"] = bool(np.isfinite(st.logabs_det))
    out["ok"] = bool(out["det_finite"] and st.sigma_min > 0 and np.isfinite(st.cond))
    return out


def check_parseval(cell: TRNNCell, seqs: Sequence[np.ndarray]) -> dict:
    worst, worst_emp, worst_th = 0.0, 0.0, 0.0
    total_emp, total_th = 0.0, 0.0
    for seq in seqs:
        m = cell.initial_state()
        for t in range(seq.shape[0]):
            S_in = cell.selector_in.select(seq[t], m)
            S_m = cell.selector_m.select(m)
            for v, S, L in ((seq[t], S_in, cell.N), (m, S_m, cell.K)):
                rec = cell.reconstruct(cell.lowpass(v, S), L, S)
                emp = float(((v - rec) ** 2).sum())
                th = cell.parseval_error(v, S)
                total_emp += emp
                total_th += th
                rel = abs(emp - th) / max(th, 1e-12)
                if rel > worst:
                    worst, worst_emp, worst_th = rel, emp, th
            m = cell.step(seq[t], m, S_in=S_in, S_m=S_m)
    return {"max_rel_gap": worst, "at_empirical": worst_emp, "at_theory": worst_th,
            "sum_empirical": total_emp, "sum_theory": total_th,
            "ok": bool(worst < 1e-6)}


def check_traceback(cell: TRNNCell, seq: np.ndarray, T_trace: int) -> dict:
    r = cell.run(seq)
    tb = cell.traceback(r["states"][-1], T_trace)
    finite = all(np.all(np.isfinite(a)) and np.all(np.isfinite(b)) for a, b in tb)
    shapes_ok = all(a.size == cell.K and b.size == cell.N for a, b in tb)
    return {"layers": len(tb), "all_finite": bool(finite), "shapes_ok": bool(shapes_ok),
            "ok": bool(len(tb) == T_trace and finite and shapes_ok)}


def check_param_count(cell: TRNNCell, tpl, family: str, rng, N: int, T_short: int, T_long: int) -> dict:
    p_short = cell.n_params()
    cell_long = TRNNCell(cell.N, cell.K, cell.n, cell.k,
                         selector_in=cell.selector_in, selector_m=cell.selector_m,
                         pack=cell.pack_mode, dim_mode=cell.dim_mode, A=cell.A)
    long_seq = tpl.make_family(family, T_long, N, rng)
    _ = cell_long.run(long_seq)
    p_long = cell_long.n_params()
    return {"params_T{}".format(T_short): p_short, "params_T{}".format(T_long): p_long,
            "ok": bool(p_short == p_long)}


def state_stats(cell: TRNNCell, seqs: Sequence[np.ndarray]) -> Tuple[float, float]:
    """(‖m‖/‖in‖, m 支路丢高频占比)。

    这两个数是本方案的核心记账：每层丢掉的 m 高频能量 ≈ √d·‖m‖，
    而 ‖m‖ 的稳态是 ‖in‖/√d（自激平衡），于是 ε ≈ ‖in‖ —— 与 k 大小无关。
    """
    tot_m = tot_i = 0.0
    drops: List[float] = []
    for seq in seqs:
        r = cell.run(seq)
        tot_m += float((r["states"][1:] ** 2).sum())
        tot_i += float((seq ** 2).sum())
        drops.extend(r["dropped_ratio"]["m"])
    return float(np.sqrt(tot_m / max(tot_i, 1e-30))), float(np.mean(drops)) if drops else 0.0


def check_curve(builder: Builder, T_trace: int) -> dict:
    """第 6 项：每个数据族两条曲线（S0 baseline 与 §7 模板），核心交付物。"""
    fams: Dict[str, dict] = {}
    for fam in FAMILIES:
        d = {}
        for kind in ("s0", "template"):
            cell = builder.cell(kind, family=fam)      # 模板按族现学（§7.7）
            c, drop = tau_rel_errors(cell, builder.seqs[fam], T_trace)
            ratio, drop_m = state_stats(cell, builder.seqs[fam])
            d[kind] = {"curve": c, "dropped_in": drop, "dropped_m": drop_m,
                       "m_over_in": ratio}
        fams[fam] = d
    return {"tau": list(range(T_trace)), "families": fams}


def check_ablations(builder: Builder, tpl, rng, T_trace: int) -> List[dict]:
    rows: List[dict] = []
    fam0 = builder.cfg["verify"]["family"]
    seqs0 = builder.seqs[fam0]

    def add(name, note, cell, seqs, family):
        c, d = tau_rel_errors(cell, seqs, T_trace)
        st = a_stats(cell.A)
        ratio, drop_m = state_stats(cell, seqs)
        rows.append({"name": name, "note": note, "family": family,
                     "sigma_min": st.sigma_min, "cond": st.cond,
                     "err_tau0": float(c[0]), "err_tau1": float(c[1]) if len(c) > 1 else None,
                     "err_tauT": float(c[-1]),
                     "dropped_in": d, "dropped_m": drop_m, "m_over_in": ratio,
                     "S_in": None if cell.S_in is None else list(map(int, cell.S_in)),
                     "S_m": None if cell.S_m is None else list(map(int, cell.S_m)),
                     "_curve": list(map(float, c))})

    # (a) 取点方式：S0 vs §7 模板
    for fam in FAMILIES:
        add(f"a1_S0_{fam}", "S0 固定前 n/k 低频", builder.cell("s0"), builder.seqs[fam], fam)
        add(f"a2_template_{fam}", "§7 模板（按族内平均功率谱取点）",
            builder.cell("template", family=fam), builder.seqs[fam], fam)

    # (b) (n,k) 分配比例（K 固定，预算怎么分）
    for n_, k_ in ((1, 3), (2, 2), (3, 1)):
        add(f"b_n{n_}k{k_}", f"2*{n_}+2*{k_}={2 * n_ + 2 * k_}", builder.cell("s0", n=n_, k=k_),
            seqs0, fam0)

    # (c) A 的约束强度：cond / σ_min 如何影响回溯放大（§3.3）
    K = builder.K
    A_free = free_A(K, seed=3, scale=0.5)             # 无结构初值，cond 由谱决定
    for label, A in (
        ("c1_cayley_cond1", None),
        ("c2_free_unconstrained", A_free),
        ("c3_free_sigma0_0.30", project_sigma_min(A_free, 0.30)),
        ("c4_free_sigma0_0.10", project_sigma_min(A_free, 0.10)),
    ):
        add(label, "A 约束档位", builder.cell("s0", A=A), seqs0, fam0)

    # (d) fit vs fit_by_task（§7.6：判别式取点会牺牲重建精度）
    Xa = tpl.make_family("窄带三正弦", 240, builder.N, rng)
    Xb = tpl.make_family("线性扫频", 240, builder.N, rng)
    y = np.r_[np.zeros(240), np.ones(240)]
    t_rec = tpl.SpectralTemplate(builder.N).fit(Xa)
    t_task = tpl.SpectralTemplate(builder.N).fit_by_task(np.vstack([Xa, Xb]), y)
    seqs_a = builder.seqs["窄带三正弦"]
    for label, tp in (("d1_fit", t_rec), ("d2_fit_by_task", t_task)):
        sel = TemplateSelector(builder.N, indices=tp.indices(builder.n), M=builder.n)
        cell = TRNNCell(builder.N, builder.K, builder.n, builder.k,
                        selector_in=sel, selector_m=builder.cell("s0").selector_m,
                        pack=builder.cfg["model"].get("pack", "amp_phase"),
                        dim_mode=builder.cfg["model"].get("dim_mode", "draft"),
                        A=builder.cell("s0").A)
        add(label, "重建式 vs 判别式取点", cell, seqs_a, "窄带三正弦")
        rows[-1]["note"] += f" | top-{builder.n}={tp.indices(builder.n).tolist()}"

    # (e) 规模旋钮（§5：K 固定时 n/k 的分配；这里把 K 本身也放大，看 2k/K 的作用）
    for (N2, K2, n2, k2) in ((32, 32, 2, 14), (64, 64, 4, 28)):
        seqs2 = make_seqs(tpl, fam0, 4, 12, N2, rng)
        tp_in2 = tpl.SpectralTemplate(N2).fit(np.vstack(seqs2), noise_power=0.0)
        boot2 = TRNNCell(N2, K2, n2, k2)
        Xm2 = np.vstack([boot2.run(s)["states"][:-1] for s in seqs2])
        tp_m2 = tpl.SpectralTemplate(K2).fit(Xm2, noise_power=0.0)
        cell2 = TRNNCell(N2, K2, n2, k2,
                         selector_in=TemplateSelector(N2, indices=tp_in2.indices(n2), M=n2),
                         selector_m=TemplateSelector(K2, indices=tp_m2.indices(k2), M=k2))
        add(f"e_K{K2}_n{n2}k{k2}", f"N={N2} K={K2}，2k/K={2 * k2 / K2:.2f}", cell2, seqs2, fam0)
    return rows


# --------------------------------------------------------------------------- #
# 出图（第 6 项交付物）
# --------------------------------------------------------------------------- #
def plot_curves(curve: dict, rows: List[dict], out_png: Path) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("（未装 matplotlib，跳过第 6 项出图）")
        return None

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    tau = np.asarray(curve["tau"])

    fig, axes = plt.subplots(1, 3, figsize=(18.6, 4.6))
    colors = ["#c2185b", "#1976d2", "#00897b", "#8d6e63"]
    ax = axes[0]
    for i, (fam, d) in enumerate(curve["families"].items()):
        col = colors[i % 4]
        s0 = d["s0"]
        tf = d["template"]
        ax.plot(tau, np.asarray(s0["curve"]) * 100, marker="o", ms=3, lw=1.2, ls="--",
                color=col, alpha=0.75,
                label=f"{fam} · S0（丢 m 高频 {s0['dropped_m'] * 100:.0f}%）")
        ax.plot(tau, np.asarray(tf["curve"]) * 100, marker="s", ms=3.5, lw=2.2, ls="-",
                color=col,
                label=f"{fam} · §7 模板（丢 m 高频 {tf['dropped_m'] * 100:.0f}%）")
    ax.set_title("逐层回溯误差随 τ 的变化：S0 vs §7 模板", fontsize=12)
    ax.set_xlabel("回溯层数 τ")
    ax.set_ylabel(r"$\|\hat{in}_{t-\tau}-in_{t-\tau}\|\ /\ \|in\|$（%）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False, ncol=2)

    ax = axes[1]
    keys = [r for r in rows if r["name"].startswith("c")]
    labels = {"c1_cayley_cond1": "Cayley（cond=1）",
              "c2_free_unconstrained": "无结构 A（未约束）",
              "c3_free_sigma0_0.30": "无结构 A + σ0=0.30",
              "c4_free_sigma0_0.10": "无结构 A + σ0=0.10"}
    for i, r in enumerate(keys):
        cell_curve = _curve_of_row(r) * 100
        ax.plot(tau, cell_curve, marker="s", ms=3.5, lw=2, color=colors[i % 4],
                label=f"{labels.get(r['name'], r['name'])}  σmin={r['sigma_min']:.2f} cond={r['cond']:.1f}")
    ax.set_title("A 的条件数对回溯放大（§3.3）", fontsize=12)
    ax.set_xlabel("回溯层数 τ")
    ax.set_ylabel("相对误差（%，对数轴）")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[2]
    for i, r in enumerate([r for r in rows if r["name"].startswith("e")]):
        ax.plot(tau, _curve_of_row(r) * 100, marker="^", ms=3.5, lw=2, color=colors[i % 4],
                label=f"{r['name'][2:]}（丢 m 高频 {r['dropped_m'] * 100:.0f}%，"
                      f"‖m‖/‖in‖={r['m_over_in']:.2f}）")
    ax.set_title("把 K 放大到 32 / 64（2k/K→0.88）也不改变 τ≥1 的平台", fontsize=12)
    ax.set_xlabel("回溯层数 τ")
    ax.set_ylabel("相对误差（%）")
    ax.axhline(100, color="#9e9e9e", lw=1, ls=":")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)

    fig.suptitle(f"TRNN §8 验收：有损但可回溯（N={curve.get('N')} K={curve.get('K')} "
                 f"n={curve.get('n')} k={curve.get('k')}）", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_png


def _curve_of_row(r: dict) -> np.ndarray:
    """消融行里带了完整曲线，画图直接取。"""
    return np.asarray(r.get("_curve", []), dtype=float)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def load_ckpt(path: Path) -> dict:
    """读 train.py 的产物（A.npy + ckpt.json）；给 verify 做「训练后」验收。"""
    p = Path(path)
    if p.is_dir():
        p = p / "ckpt.json"
    ck = json.loads(p.read_text(encoding="utf-8"))
    a_path = p.with_name("A.npy")
    if not a_path.exists():
        raise FileNotFoundError(f"缺 A.npy：{a_path}")
    ck["A"] = np.load(a_path)
    return ck


def check_acceptance_v2(cfg: dict, ck: dict, tpl, rng, out: Path, T_trace: int) -> dict:
    """第二轮 §5 / 第三轮 §5 的新判读（旧的「误差接近 0」作废）。

    四条：① τ=0 仍接近 0 且 Parseval 对账不被训练破坏
          ② τ=1..5 斜率比未训练基线变缓、且脱离「常数 0 预测」
          ③ τ½（可用页数）是否往后挪
          ④ 分路：E_in / E_m 各自变化（确认改善的是哪一路）
          ⑤ 稳定性：E(τ) 非降、‖m_t‖ 不发散不塌零
    """
    from evaluate import curve_metrics, eval_curves, make_cell, stability_report

    fam = ck.get("family", cfg["verify"]["family"])
    mcfg = {"N": int(ck["N"]), "K": int(ck["K"]), "n": int(ck["n"]), "k": int(ck["k"]),
            "pack": ck.get("pack", "amp_phase"), "dim_mode": ck.get("dim_mode", "draft")}
    S_in, S_m = list(map(int, ck["S_in"])), list(map(int, ck["S_m"]))
    T = int(cfg["verify"].get("T", 20))
    seqs = make_seqs(tpl, fam, max(8, int(cfg["verify"].get("seqs", 6))), T, mcfg["N"], rng)

    A_tr = np.asarray(ck["A"])
    A_base = make_A("cayley", mcfg["K"], seed=int(cfg["model"].get("seed", 0)), scale=0.5)

    # ckpt 里的表示（bins=原路径 / poly=多项式谱模型）；poly 时 S_in 不参与
    from representation import make_branch
    rep = ck.get("representation") or {"kind": "bins"}
    branch_in = make_branch(rep, mcfg["N"], mcfg["n"])
    S_in_model = list(S_in) if branch_in is None else None

    base_in, base_m = eval_curves(A_base, seqs, S_in_model, S_m, mcfg, T_trace,
                                  branch_in=branch_in)
    tr_in, tr_m = eval_curves(A_tr, seqs, S_in_model, S_m, mcfg, T_trace,
                              branch_in=branch_in)
    met = curve_metrics(base_in, base_m, tr_in, tr_m)

    cell_tr = make_cell(mcfg, A_tr, S_in_model, S_m, branch_in=branch_in)
    stab = stability_report(cell_tr, tpl, fam)
    par = check_parseval(cell_tr, [seqs[0]])
    dims = check_dims(cell_tr)

    verdicts = {
        "1_tau0": bool(met["tau0_trained"] < 0.05 and par["ok"] and dims["ok"]),
        "2_slope": bool(met["slope_trained"] < met["slope_base"] * 0.9
                        and met["below_zero_predict"] is not False),
        "3_pages": bool(met["pages_gain"] is None or met["pages_gain"] >= 1),
        "4_paths": bool((met["em_slope_trained"] <= met["em_slope_base"] + 1e-9)
                        or (met["slope_trained"] < met["slope_base"])),
        "5_stability": bool(met["monotone_trained"] and stab["ok_bounded"]),
    }
    res = {"family": fam, "mcfg": mcfg, "S_in": S_in_model, "S_m": S_m,
           "representation": rep,
           "rank_m": int(bin_count(mcfg["K"], S_m)),
           "E_in_base": base_in.tolist(), "E_in_trained": tr_in.tolist(),
           "E_m_base": base_m.tolist(), "E_m_trained": tr_m.tolist(),
           "metrics": {k: (None if isinstance(v, (np.floating, np.integer)) and not np.isfinite(v)
                           else v) for k, v in met.items()},
           "stability": stab, "parseval_trained": par, "dims_trained": dims,
           "_long_norm": stab.get("norms"),
           "verdicts": verdicts, "all_pass": all(verdicts.values()),
           "tau": list(range(T_trace))}
    png = plot_acceptance_v2(res, out / "新验收_分路曲线.png")
    res["figure"] = None if png is None else str(png)
    return res


def plot_acceptance_v2(res: dict, out_png: Path) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    tau = np.asarray(res["tau"])
    fig, ax = plt.subplots(1, 3, figsize=(15.6, 4.2))

    ax[0].plot(tau, np.asarray(res["E_in_base"]) * 100, ls="--", marker="o", ms=3, lw=1.4,
               color="#90a4ae", label="未训练基线")
    ax[0].plot(tau, np.asarray(res["E_in_trained"]) * 100, marker="s", ms=3.5, lw=2.2,
               color="#c2185b", label="训练后")
    ax[0].axhline(50, color="#9e9e9e", ls=":", lw=1)
    ax[0].set_title(f"E_in(τ)：τ½ {res['metrics']['tau_half_base']} → "
                    f"{res['metrics']['tau_half_trained']}", fontsize=10)
    ax[0].set_xlabel("τ"); ax[0].set_ylabel("相对误差 %")
    ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7.5, frameon=False)

    ax[1].plot(tau, np.asarray(res["E_m_base"]) * 100, ls="--", marker="o", ms=3, lw=1.4,
               color="#90a4ae", label="未训练基线")
    ax[1].plot(tau, np.asarray(res["E_m_trained"]) * 100, marker="s", ms=3.5, lw=2.2,
               color="#1976d2", label="训练后")
    ax[1].set_title("E_m(τ)（状态那一路，按第二轮 §3.2 分开看）", fontsize=10)
    ax[1].set_xlabel("τ"); ax[1].set_ylabel("相对误差 %")
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7.5, frameon=False)

    st = res.get("_long_norm")
    if st is not None:
        ax[2].plot(np.arange(len(st)), st, lw=1.6, color="#00897b")
        ax[2].set_title(f"‖m_t‖ 随 t（T={len(st)}，max/min="
                        f"{res['stability']['max_over_min']:.2f}）", fontsize=10)
        ax[2].set_xlabel("t"); ax[2].set_ylabel("‖m_t‖")
        ax[2].grid(alpha=0.3)
    else:
        ax[2].axis("off")

    bad = [k for k, v in res["verdicts"].items() if not v]
    fig.suptitle(f"新验收 {res['family']} N={res['mcfg']['N']} K={res['mcfg']['K']} "
                 f"n={res['mcfg']['n']} k={res['mcfg']['k']}"
                 + ("  · 全部通过" if not bad else f"  · 未过：{','.join(bad)}"), fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_png


def run(cfg: dict, out: Path, T_trace: int, ckpt: Optional[str] = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tpl = load_tpl_module()
    rng = np.random.default_rng(int(cfg["verify"].get("seed", 0)))
    v = cfg["verify"]
    fam = v.get("family", FAMILIES[0])
    T, J = int(v.get("T", 20)), int(v.get("seqs", 6))
    N = int(cfg["model"]["N"])

    seqs_by_family = {f: make_seqs(tpl, f, J, T, N, rng) for f in FAMILIES + [fam]}
    builder = Builder(cfg, tpl, rng, out, seqs_by_family)
    kind = cfg["selector"]["kind"]
    print(f"== TRNN §8 验收 == N={builder.N} K={builder.K} n={builder.n} k={builder.k} "
          f"selector={kind} pack={cfg['model'].get('pack')} family={fam}")

    cell = builder.cell(kind, family=fam)
    print("cell:", cell)

    report: Dict[str, object] = {"config": cfg, "cell": repr(cell), "checks": {}}

    c1 = check_dims(cell)
    report["checks"]["1_dims"] = c1
    print(f"[{ 'PASS' if c1['ok'] else 'FAIL' }] 1 维度闭环：step→{c1['step_shape']}  "
          f"2n+2k={c1['draft_2n_plus_2k']} (K={c1['K']})  bin_count和={c1['bin_count_sum']}")

    c2 = check_A(cell)
    report["checks"]["2_A"] = c2
    print(f"[{ 'PASS' if c2['ok'] else 'FAIL' }] 2 A 可逆：σmin={c2['sigma_min']:.4f} "
          f"cond={c2['cond']:.4f} log|det|={c2['logabs_det']:.4f} ‖A⁻¹‖={c2['inv_norm']:.4f}")

    c3 = check_parseval(cell, [seqs_by_family[fam][0]])
    report["checks"]["3_parseval"] = c3
    print(f"[{ 'PASS' if c3['ok'] else 'FAIL' }] 3 单步对账：实测 {c3['sum_empirical']:.6f} "
          f"vs Parseval {c3['sum_theory']:.6f}（最大相对差 {c3['max_rel_gap']:.2e}）")

    c4 = check_traceback(cell, seqs_by_family[fam][0], T_trace)
    report["checks"]["4_traceback"] = c4
    print(f"[{ 'PASS' if c4['ok'] else 'FAIL' }] 4 逐层回溯：{c4['layers']} 层，"
          f"全有限={c4['all_finite']} 形状对={c4['shapes_ok']}")

    c5 = check_param_count(cell, tpl, fam, rng, N, 20, 200)
    report["checks"]["5_params"] = c5
    print(f"[{ 'PASS' if c5['ok'] else 'FAIL' }] 5 参数与 t 无关：T=20 → {c5['params_T20']} "
          f"个，T=200 → {c5['params_T200']} 个")

    curve = check_curve(builder, T_trace)
    curve.update({"N": builder.N, "K": builder.K, "n": builder.n, "k": builder.k})
    report["curve"] = curve
    print(" 6 误差曲线（相对 RMS，τ=0 即最后一步）：")
    for f, d in curve["families"].items():
        s0, tf = d["s0"]["curve"], d["template"]["curve"]
        print(f"    {f:6s} S0  τ=0 {s0[0] * 100:6.2f}% τ={T_trace - 1} {s0[-1] * 100:6.2f}% "
              f"丢高频 {d['s0']['dropped_in'] * 100:5.1f}%  ‖m‖/‖in‖={d['s0']['m_over_in']:4.2f}  ‖  "
              f"模板 τ=0 {tf[0] * 100:6.2f}% τ={T_trace - 1} {tf[-1] * 100:6.2f}% "
              f"丢高频 {d['template']['dropped_in'] * 100:5.1f}% "
              f"‖m‖/‖in‖={d['template']['m_over_in']:4.2f}")

    if v.get("ablations", True):
        rows = check_ablations(builder, tpl, rng, T_trace)
        report["ablations"] = [{k: val for k, val in r.items() if k != "_curve"} for r in rows]
        print(" 7 消融：")
        print(f"    {'项':28s} {'σmin':>6s} {'cond':>7s} {'τ=0':>8s} {'τ=1':>8s} {'τ=T':>8s} "
              f"{'丢_in':>6s} {'丢_m':>6s} {'‖m‖/‖in‖':>9s}")
        for r in rows:
            t1 = "     —  " if r["err_tau1"] is None else f"{r['err_tau1'] * 100:7.2f}%"
            print(f"    {r['name']:28s} {r['sigma_min']:6.3f} {r['cond']:7.2f} "
                  f"{r['err_tau0'] * 100:7.2f}% {t1} {r['err_tauT'] * 100:7.2f}% "
                  f"{r['dropped_in'] * 100:5.1f}% {r['dropped_m'] * 100:5.1f}% {r['m_over_in']:9.2f}")
    else:
        rows = []

    png = plot_curves(curve, rows, out / "回溯误差曲线.png")
    report["artifacts"] = {"figure": None if png is None else str(png)}

    if ckpt:
        ck = load_ckpt(Path(ckpt))
        print(f"\n 8 新验收（训练后）family={ck.get('family')} "
              f"N={ck['N']} K={ck['K']} n={ck['n']} k={ck['k']} pack={ck.get('pack')} "
              f"S_in={ck.get('S_in')} S_m={ck['S_m']} 秩 {bin_count(ck['K'], ck['S_m'])}/{ck['K']} "
              f"表示={ (ck.get('representation') or {'kind': 'bins'})['kind'] }")
        acc = check_acceptance_v2(cfg, ck, tpl, rng, out, T_trace)
        acc.pop("_long_norm", None)
        report["acceptance_v2"] = acc
        m = acc["metrics"]
        print(f"    τ=0 {m['tau0_trained'] * 100:.2f}%   τ=1 {m['tau1_base'] * 100:.1f}% → "
              f"{m['tau1_trained'] * 100:.1f}%   τ=1..5 {m['slope_base'] * 100:.1f}% → "
              f"{m['slope_trained'] * 100:.1f}%")
        print(f"    E_m τ=1..5 {m['em_slope_base'] * 100:.1f}% → {m['em_slope_trained'] * 100:.1f}%"
              f"   τ½ {m['tau_half_base']} → {m['tau_half_trained']}"
              f"   ‖m_t‖ max/min {acc['stability']['max_over_min']:.2f}")
        for kk, ok in acc["verdicts"].items():
            print(f"    [{'PASS' if ok else 'FAIL'}] {kk}")
        print(f"    分路曲线 → {acc.get('figure')}")

    hard_ok = all(bool(report["checks"][k]["ok"]) for k in report["checks"])
    report["all_hard_checks_pass"] = hard_ok
    (out / "report.json").write_text(json.dumps(jsonable(report), ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    print(f"\n{'全部硬判据通过' if hard_ok else '有硬判据未通过'} → {out / 'report.json'}")
    if png:
        print(f"误差曲线 → {png}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="TRNN §8 最小验证实验")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--family", default=None, help="覆盖 config 里的数据族")
    ap.add_argument("--selector", default=None, choices=["s0", "template", "s1"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--T-trace", type=int, default=None)
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--ckpt", default=None,
                    help="train.py 的输出目录（含 A.npy / ckpt.json）：跑训练后新验收")
    ap.add_argument("--fit-template", action="store_true",
                    help="先按 §7.4 用当前网络的状态样本学模板，再验收")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    if args.family:
        cfg["verify"]["family"] = args.family
    if args.selector:
        cfg["selector"]["kind"] = args.selector
    if args.no_ablation:
        cfg["verify"]["ablations"] = False
    out = Path(args.out) if args.out else \
        HERE / cfg["verify"].get("out_dir", "runs") / time.strftime("verify-%Y%m%d-%H%M%S")
    T_trace = int(args.T_trace or cfg["verify"].get("T_trace", 10))
    rep = run(cfg, out, T_trace, ckpt=args.ckpt)
    return 0 if rep["all_hard_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
