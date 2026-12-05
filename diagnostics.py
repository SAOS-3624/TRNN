#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯观测诊断（A4）—— 只读，不改前向、不改回溯。

按族记录五件事：
  1. 每层 m 的真实谱能量分布（按频点，逐层）
  2. 被填零系数的能量占比（m 支路 / in 支路，逐层）
  3. s_t 协方差的本征值谱 + 单步截断误差的理论下限 Σ_{i>d_m}λ_i / Σλ_i（§2.3）
  4. ‖ε_τ‖ = ‖m̂_{t-τ} − m_{t-τ}‖ 随 τ
  5. ‖m_t‖ 随 t（序列长度 20 与 200 各跑一次，看是否发散/塌零）

用法：
    python diagnostics.py                       # 三族各出一张图 + 诊断.json
    python diagnostics.py --family 窄带三正弦
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cell import TRNNCell, bin_weight, fft_unitary, rfft_len   # noqa: E402

FAMILIES = ["窄带三正弦", "高斯脉冲包", "线性扫频"]


# --------------------------------------------------------------------------- #
# 采集（全部只读：用 cell 自己的 lowpass / selector，不碰 step 与 traceback）
# --------------------------------------------------------------------------- #
def s_trajectory(cell: TRNNCell, seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """按 cell 的前向口径重算 s_t 轨迹，返回 (s (T,K), m_T (K,))。"""
    out = []
    m = cell.initial_state()
    for t in range(seq.shape[0]):
        S_in = cell.selector_in.select(seq[t], m)
        S_m = cell.selector_m.select(m)
        I = cell.lowpass(seq[t], S_in)
        M = cell.lowpass(m, S_m)
        out.append(np.concatenate([M, I]))
        m = cell.step(seq[t], m, S_in=S_in, S_m=S_m)
    return np.asarray(out), m


def diagnose(cell: TRNNCell, seqs: Sequence[np.ndarray],
             T_long: int = 200, tpl=None, family: str = "") -> dict:
    """算 §A4 的五项记录。seqs 里第一条会被换成 T_long 长的序列看 ‖m_t‖。"""
    S_list, m_norms, drop_m, drop_in = [], [], [], []
    for seq in seqs:
        S, _ = s_trajectory(cell, seq)
        S_list.append(S)
        r = cell.run(seq)
        m_norms.append(np.linalg.norm(r["states"][1:], axis=1))
        drop_m.extend(r["dropped_ratio"]["m"])
        drop_in.extend(r["dropped_ratio"]["in"])
    S_all = np.vstack(S_list)

    # 3) s_t 协方差本征值谱 + 理论下限
    C = np.cov(S_all.T)
    lam = np.sort(np.linalg.eigvalsh(C))[::-1]
    lam = np.maximum(lam, 0.0)
    lam_rel = lam / max(float(lam.sum()), 1e-30)
    d_m = int(cell.d_m)
    floor = float(lam_rel[d_m:].sum())          # Σ_{i>d_m}λ_i / Σλ_i
    part = np.cumsum(lam_rel)

    # 1) 每层 m 谱能量（单边、按 Parseval 权重）
    m_states = np.asarray([cell.run(s)["states"][1:] for s in seqs])   # (J,T,K)
    w = np.array([bin_weight(cell.K, k) for k in range(rfft_len(cell.K))])
    Msp = np.abs(np.fft.rfft(m_states, axis=-1) / np.sqrt(cell.K)) ** 2   # (J,T,bins)
    Msp = (Msp * w).mean(axis=0)                # (T, bins) 逐层
    spec_rel = Msp / np.maximum(Msp.sum(axis=1, keepdims=True), 1e-30)

    # 4) ‖ε_τ‖：从 m_T 回溯，与真轨迹比
    eps = []
    for seq in seqs:
        r = cell.run(seq)
        st = r["states"][1:]
        T = st.shape[0]
        tb = cell.traceback(st[-1], min(T, 10))
        e = [float(np.linalg.norm(m_hat - st[T - 1 - i])) for i, (m_hat, _in) in enumerate(tb)]
        eps.append(e)
    eps = np.asarray(eps).mean(axis=0)           # (τ,)
    m_ref = float(np.sqrt((m_states ** 2).mean()))

    # 5) ‖m_t‖ 随 t：用长序列看发散/塌零
    long_norm = None
    if tpl is not None and family:
        long_seq = tpl.make_family(family, T_long, cell.N, np.random.default_rng(99))
        long_states = cell.run(long_seq)["states"][1:]
        long_norm = np.linalg.norm(long_states, axis=1)

    return {
        "family": family,
        "N": cell.N, "K": cell.K, "n": cell.n, "k": cell.k,
        "d_in": cell.d_in, "d_m": d_m,
        "S_in": None if cell.S_in is None else list(map(int, cell.S_in)),
        "S_m": None if cell.S_m is None else list(map(int, cell.S_m)),
        "s_eig": lam.tolist(),
        "s_eig_rel": lam_rel.tolist(),
        "s_eig_cum": part.tolist(),
        "truncation_floor": floor,          # §2.3 的单步误差能量下限
        "m_spec_rel_per_layer": spec_rel.tolist(),      # (T, bins)
        "m_spec_rel_mean": spec_rel.mean(axis=0).tolist(),
        "dropped_m": float(np.mean(drop_m)) if drop_m else 0.0,
        "dropped_in": float(np.mean(drop_in)) if drop_in else 0.0,
        "eps_tau": eps.tolist(),
        "eps_tau_rel": (eps / max(m_ref, 1e-30)).tolist(),
        "m_norm_per_step": np.asarray(m_norms).mean(axis=0).tolist(),
        "m_norm_long": None if long_norm is None else long_norm.tolist(),
        "_lam": lam, "_long": long_norm,
    }


# --------------------------------------------------------------------------- #
# 出图（每族一张，四联）
# --------------------------------------------------------------------------- #
def plot_family(diag: dict, out_png: Path) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6))

    # ① 每层 m 谱能量
    ax = axes[0, 0]
    spec = np.asarray(diag["m_spec_rel_per_layer"])       # (T, bins)
    T, nb = spec.shape
    for k in range(nb):
        ax.plot(np.arange(T), spec[:, k] * 100, lw=1.8, marker="o", ms=3,
                label=f"bin {k}" + ("（端点）" if k in (0, nb - 1) else ""))
    ax.set_title(f"① 每层 m 的谱能量分布（{diag['family']}）", fontsize=11)
    ax.set_xlabel("层 t")
    ax.set_ylabel("该 bin 占总能量 %")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False, ncol=2)

    # ② 被填零系数的能量占比
    ax = axes[0, 1]
    ax.bar([0, 1], [diag["dropped_m"] * 100, diag["dropped_in"] * 100],
           color=["#c2185b", "#1976d2"], width=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["m 支路（S_m）", "in 支路（S_in）"])
    ax.set_ylabel("被填零的能量占比 %")
    ax.set_ylim(0, 105)
    ax.set_title("② 取点丢掉的能量（逐层平均）", fontsize=11)
    for i, v in enumerate([diag["dropped_m"], diag["dropped_in"]]):
        ax.text(i, v * 100 + 2, f"{v * 100:.1f}%", ha="center", fontsize=9)
    ax.grid(alpha=0.2, axis="y")

    # ③ s 协方差本征值谱 + 理论下限
    ax = axes[1, 0]
    rel = np.asarray(diag["s_eig_rel"])
    ax.bar(np.arange(len(rel)), rel * 100, color="#00897b", width=0.6)
    ax.plot(np.arange(len(rel)), np.asarray(diag["s_eig_cum"]) * 100,
            marker="o", ms=3.5, lw=1.4, color="#37474f", label="累计占比")
    ax.axvline(diag["d_m"] - 0.5, color="#c2185b", ls="--", lw=1.6,
               label=f"保留槽位 d_m={diag['d_m']}")
    ax.set_title(f"③ s_t 协方差本征谱：截断下限 {diag['truncation_floor'] * 100:.1f}%", fontsize=11)
    ax.set_xlabel("本征序号 i（降序）")
    ax.set_ylabel("%")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(alpha=0.3, axis="y")

    # ④ ‖ε_τ‖ 与 ‖m_t‖
    ax = axes[1, 1]
    eps = np.asarray(diag["eps_tau"])
    ax.plot(np.arange(len(eps)), eps, marker="s", ms=3.5, lw=2, color="#7b1fa2")
    ax.set_title("④ ‖ε_τ‖ = ‖m̂_{t−τ} − m_{t−τ}‖（m 域的回溯误差）", fontsize=11)
    ax.set_xlabel("回溯层数 τ")
    ax.set_ylabel("‖ε_τ‖")
    ax.grid(alpha=0.3)
    mn = np.asarray(diag["m_norm_per_step"])
    ax2 = ax.twinx()
    ax2.plot(np.arange(len(mn)), mn, lw=1.2, ls=":", color="#90a4ae")
    ax2.set_ylabel("‖m_t‖（虚线，右轴）", fontsize=8.5)

    fig.suptitle(f"诊断：{diag['family']}  N={diag['N']} K={diag['K']} "
                 f"n={diag['n']} k={diag['k']}  S_in={diag['S_in']} S_m={diag['S_m']}", fontsize=12)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_png


def strip(diag: dict) -> dict:
    return {k: v for k, v in diag.items() if not k.startswith("_")}


# --------------------------------------------------------------------------- #
# 入口：给一族造 cell（模板按族现学，与 verify.Builder 同一套流程）
# --------------------------------------------------------------------------- #
def build_family_cell(cfg: dict, tpl, family: str, rng, out_dir: Path,
                      kind: Optional[str] = None, seqs: Optional[List[np.ndarray]] = None):
    from verify import Builder, make_seqs
    N = int(cfg["model"]["N"])
    T = int(cfg["verify"].get("T", 20))
    J = int(cfg["verify"].get("seqs", 6))
    if seqs is None:
        seqs = make_seqs(tpl, family, J, T, N, rng)
    builder = Builder(cfg, tpl, rng, out_dir, {f: seqs for f in FAMILIES + [family]})
    kind = kind or cfg["selector"]["kind"]
    return builder.cell(kind, family=family), seqs


def main() -> int:
    ap = argparse.ArgumentParser(description="TRNN 纯观测诊断（§A4 / §4）")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--family", default=None)
    ap.add_argument("--kind", default=None, choices=["s0", "template"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from verify import load_config, load_tpl_module
    cfg = load_config(Path(args.config))
    tpl = load_tpl_module()
    rng = np.random.default_rng(int(cfg["verify"].get("seed", 0)))
    out = Path(args.out) if args.out else HERE / "runs" / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)

    fams = [args.family] if args.family else FAMILIES
    all_diag = {}
    print(f"== 诊断 == N={cfg['model']['N']} K={cfg['model']['K']} "
          f"n={cfg['model']['n']} k={cfg['model']['k']}")
    for fam in fams:
        cell, seqs = build_family_cell(cfg, tpl, fam, rng, out, kind=args.kind)
        d = diagnose(cell, seqs, tpl=tpl, family=fam)
        all_diag[fam] = strip(d)
        png = plot_family(d, out / f"诊断_{fam}.png")
        print(f"\n【{fam}】{cell}")
        print(f"  S_m={d['S_m']} 丢 m 高频 {d['dropped_m'] * 100:.1f}% / 丢 in "
              f"{d['dropped_in'] * 100:.1f}%")
        print(f"  s 本征谱相对值 {np.round(d['s_eig_rel'], 3).tolist()}")
        print(f"  截断下限（§2.3）{d['truncation_floor'] * 100:.1f}%  "
              f"→ 值得训? {'是' if d['truncation_floor'] < 0.35 else '否（谱太满）'}")
        print(f"  ‖ε_τ‖ {np.round(d['eps_tau'], 2).tolist()}")
        if d["m_norm_long"] is not None:
            ln = np.asarray(d["m_norm_long"])
            print(f"  ‖m_t‖ T=200：首/末 {ln[0]:.2f}/{ln[-1]:.2f}，"
                  f"max/min {ln.max() / max(ln.min(), 1e-12):.2f}")
        if png:
            print(f"  图 → {png}")

    (out / "诊断.json").write_text(
        json.dumps(all_diag, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n诊断汇总 → {out / '诊断.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
