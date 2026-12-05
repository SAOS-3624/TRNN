#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练 A + 模板交替对齐（第二轮 §A2/§A3），第三轮加了维度配置与分路记账。

不变：核心链路、`2n+2k=K`、两条独立 FFT 支路、pack 口径、参数与 T 无关。
只做：A 参与梯度（Cayley 正交，只学旋转）＋ 与 S_m / S_in 交替重估。

一轮 = 用**当前 A 真实跑出来的 m 样本**重估 S 并冻结 → 训 A 若干 epoch → 重估。

用法：
    python train.py                                   # 三族各训一套（config 的 N/K/n/k）
    python train.py --family 窄带三正弦 --rounds 3 --epochs 60
    python train.py --init pca --tau0 1.0 --gamma 0.1  # 初始化 / 权重 / 分路权重
    python train.py --n 1 --k 3 --K 16 --N 32          # 维度配置
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch                                                        # noqa: E402

from cell import TRNNCell, bin_count                                # noqa: E402
from constraints import a_stats, make_A                             # noqa: E402
from diagnostics import s_trajectory                                # noqa: E402
from evaluate import (eval_curves, lowpass_matrix, make_cell, tau_half)  # noqa: E402
from losses import make_weights, weighted_traceback_loss            # noqa: E402
from selector import TemplateSelector                               # noqa: E402
from torch_cell import TorchTRNN, A_to_P, skew_to_A                  # noqa: E402
from representation import TorchPolyBranch, make_torch_branch      # noqa: E402

FAMILIES = ["窄带三正弦", "高斯脉冲包", "线性扫频"]


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _s0(n: int, k: int):
    return list(range(n)), list(range(k))


# --------------------------------------------------------------------------- #
# §A2 模板重估（必须用当前 A 真实跑出来的 m_{t-1} 样本）
# --------------------------------------------------------------------------- #
def fit_templates(tpl, A: np.ndarray, seqs: List[np.ndarray], mcfg: dict,
                  sigma_e: float = 0.0, exclude_endpoints: bool = True) -> Dict[str, object]:
    """端点 bin 在 draft 口径下占 2 个槽位只给 1 个实自由度：保留子空间的实际秩
    = bin_count(S)，会比 2k 小。回溯要保住 in 块需要 rank(S_m) ≥ d_in = 2n，
    端点一进来秩就掉（实测秩 2 时 τ=1 的代数上界只有 57%，秩 4 时是 0%）。"""
    N, K, n, k = mcfg["N"], mcfg["K"], mcfg["n"], mcfg["k"]
    boot = TRNNCell(N, K, n, k, A=A, pack=mcfg.get("pack", "amp_phase"),
                    dim_mode=mcfg.get("dim_mode", "draft"))
    X_in = np.vstack(seqs)
    X_m = np.vstack([boot.run(s)["states"][:-1] for s in seqs])
    tp_in = tpl.SpectralTemplate(N).fit(X_in, noise_power=sigma_e ** 2)
    tp_m = tpl.SpectralTemplate(K).fit(X_m, noise_power=0.0)

    def pick(tp, L, M):
        order = list(map(int, tp.order))
        if exclude_endpoints:
            order = [b for b in order if b not in (0, L // 2)] + \
                    [b for b in order if b in (0, L // 2)]
        return np.sort(np.asarray(order[:M], dtype=int))

    S_in, S_m = pick(tp_in, N, n), pick(tp_m, K, k)
    return {"S_in": S_in, "S_m": S_m, "eff_in": tp_in.effective_points(),
            "eff_m": tp_m.effective_points(),
            "rank_in": int(bin_count(N, S_in)), "rank_m": int(bin_count(K, S_m))}


# --------------------------------------------------------------------------- #
# 初始化：把 s 协方差的主方向旋进保留子空间（§2.3 的做法，无梯度）
# --------------------------------------------------------------------------- #
def init_A_pca(A_rand: np.ndarray, mcfg: dict, S_in, S_m, seqs) -> np.ndarray:
    N, K, n, k = mcfg["N"], mcfg["K"], mcfg["n"], mcfg["k"]
    tmp = make_cell(mcfg, A_rand, S_in, S_m)
    S = np.vstack([s_trajectory(tmp, s)[0] for s in seqs])
    C = S.T @ S / max(len(S), 1)
    _, V = np.linalg.eigh(C)
    r = max(1, min(bin_count(K, S_m), K))
    U_r = V[:, ::-1][:, :r]                                       # 前 r 个主方向
    P = lowpass_matrix(tmp, S_m, K)
    Vr = np.linalg.svd(P)[0][:, :r]                                # 保留子空间的基
    U_perp = np.linalg.svd(np.eye(K) - U_r @ U_r.T)[0][:, : K - r]
    V_perp = np.linalg.svd(np.eye(K) - Vr @ Vr.T)[0][:, : K - r]
    return np.column_stack([Vr, V_perp]) @ np.column_stack([U_r, U_perp]).T


def polar_orth(A: "torch.Tensor") -> "torch.Tensor":
    """极分解把任意方阵投影成正交阵（U Vᵀ）。

    §4 允许的「硬投影」档。必须用它而不是只用 Cayley：Cayley 覆盖不到本征值 −1
    （A=−1 处 (I+W) 奇异），而数据驱动的 PCA 初始化恰好会给出 det=−1、带 −1 本征值的
    正交阵 —— 实测拿 Cayley 逆去接会得到误差 1.45 的假 A，训练一步就把对齐打飞。
    """
    U, _S, Vt = torch.linalg.svd(A)
    return U @ Vt


# --------------------------------------------------------------------------- #
# 训练一格（一种维度配置 + 一族）
# --------------------------------------------------------------------------- #
def run_train(mcfg: dict, cfg: dict, tpl, family: str, args,
              train_seqs=None, val_seqs=None, out_dir: Optional[Path] = None) -> dict:
    N, K, n, k = mcfg["N"], mcfg["K"], mcfg["n"], mcfg["k"]
    if n < 1 or 2 * n + 2 * k != K:
        raise ValueError(f"非法配置 n={n} k={k} K={K}（要 2n+2k=K 且 n≥1）")
    T = int(cfg.get("T", 20))
    T_trace = int(args.t_trace)
    B = int(args.batch)
    sigma_e = float(cfg.get("sigma_e", 0.0) or 0.0)
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 7 + K * 131 + n)

    from verify import make_seqs
    if train_seqs is None:
        train_seqs = make_seqs(tpl, family, B, T, N, rng)
    if val_seqs is None:
        val_seqs = make_seqs(tpl, family, max(8, B // 4), T, N, rng)

    weights = make_weights(T_trace, args.weight_kind, args.tau0, args.alpha)
    torch_seq = torch.as_tensor(np.stack(train_seqs), dtype=torch.float64)

    A = make_A("cayley", K, seed=int(mcfg.get("seed", 0)), scale=0.5)
    # 两条基线：① 原始口径（随机 A + S0）；② 同选点口径（随机 A + 与训练后相同的 S），
    # 后者才是「只换 A」的干净对照
    base_s0_in, base_s0_m = eval_curves(A, val_seqs, *_s0(n, k), mcfg, T_trace)
    base_in, base_m = base_s0_in, base_s0_m

    hist: Dict[str, List] = {"loss": [], "sigma_min": [], "cond": [], "logabs_det": [],
                             "per_tau_in": [], "per_tau_m": [], "val_in": [], "val_m": []}
    best = {"obj": float("inf"), "A": None, "S_in": None, "S_m": None,
            "curve_in": None, "curve_m": None, "rank_m": None}

    rep: Optional[dict] = {"kind": "bins"}
    branch_in = None
    for rnd in range(int(args.rounds)):
        if best["A"] is not None:            # 用「目前最好」的 A 去重估 S，别让差的一轮把 S 带偏
            A = best["A"].copy()
        fit = fit_templates(tpl, A, train_seqs, mcfg, sigma_e,
                            exclude_endpoints=not args.allow_endpoints)
        S_in, S_m = list(map(int, fit["S_in"])), list(map(int, fit["S_m"]))
        if rnd == 0 and args.representation != "bins":
            from representation import (PolyBranch, select_representation,
                                        select_representation_chain)
            mode = args.representation
            if mode == "poly":
                rep = PolyBranch(N, n).spec()
            elif mode == "auto":
                # 链里选：短训每个候选 20 epoch，量 τ=1..5 的验证误差（唯一变量是表示）
                sel = select_representation_chain(train_seqs, val_seqs, mcfg, S_in, S_m,
                                                  A0=A.copy(), T_trace=T_trace,
                                                  epochs=int(args.select_epochs),
                                                  verbose=True)
                rep = sel["spec"]
                print(f"  [链里选表示] {sel['name']}：τ=1..5 {sel['val'] * 100:.2f}% → "
                      f"冻结 {rep['kind']}{'/' + rep.get('mode', '') if rep['kind'] == 'poly' else ''}")
            else:                              # auto_single：旧的单帧判据（留档对照）
                sel = select_representation(train_seqs, val_seqs, N, n,
                                            bins_S=S_in, verbose=args.verbose)
                rep = sel["spec"]
                print(f"  [单帧选表示·旧判据] {sel['name']}: fit {sel['fit'] * 100:.2f}% / "
                      f"val {sel['val'] * 100:.2f}%")
            if rep.get("kind") == "poly":
                branch_in = PolyBranch(N, n, weight=rep.get("weight", "abs"),
                                       degrees=(rep.get("deg_a"), rep.get("deg_phi"))
                                       if rep.get("deg_a") is not None else None)
        if rnd == 0:                          # 同一选点下的未训练基线
            base_in, base_m = eval_curves(A, val_seqs, S_in, S_m, mcfg, T_trace,
                                          branch_in=branch_in)
        if args.init == "pca" and rnd == 0:
            A = init_A_pca(A, mcfg, S_in, S_m, train_seqs)

        model = TorchTRNN(N, K, n, k, S_in, S_m, A, pack=mcfg.get("pack", "amp_phase"),
                          branch_in=make_torch_branch(rep, N, n))
        if args.param == "cayley":
            P = A_to_P(model.A).clone().requires_grad_(True)
        else:                                     # polar：A 自由，每步投回正交群
            P = torch.as_tensor(A, dtype=torch.float64).clone().requires_grad_(True)
        opt = torch.optim.Adam([P], lr=float(args.lr))
        for _ep in range(int(args.epochs)):
            opt.zero_grad()
            # polar 口径：P 本身就在正交群上（每步末尾硬投影回去），图里不再过 SVD ——
            # 对正交阵做 SVD 的反传会除以 (σi²−σj²)=0，梯度直接 NaN
            model.A = skew_to_A(P) if args.param == "cayley" else P
            st, _ = model.run(torch_seq)
            loss, info = weighted_traceback_loss(
                model, st, torch_seq, weights, gamma=float(args.gamma),
                normalize=not args.no_norm,
                lam_det=float(cfg["A"].get("lam_det", 0.0) or 0.0),
                mu_cond=float(cfg["A"].get("mu_cond", 0.0) or 0.0))
            loss.backward()
            opt.step()
            with torch.no_grad():
                if args.param == "polar":          # 投影回正交群（硬投影，no_grad）
                    P.copy_(polar_orth(P.detach()))
                stt = a_stats(P.detach().numpy())
            pt = info["per_tau"]
            hist["loss"].append(float(loss.detach()))
            hist["sigma_min"].append(stt.sigma_min)
            hist["cond"].append(stt.cond)
            hist["logabs_det"].append(stt.logabs_det)
            hist["per_tau_in"].append([pt[t]["in"] for t in sorted(pt)])
            hist["per_tau_m"].append([pt[t]["m"] for t in sorted(pt)])

        A = (skew_to_A(P) if args.param == "cayley" else polar_orth(P.detach())).numpy()
        cin, cm = eval_curves(A, val_seqs, S_in, S_m, mcfg, T_trace,
                              branch_in=branch_in)
        hist["val_in"].append(cin.tolist())
        hist["val_m"].append(cm.tolist())
        obj = float((weights[1:6] * cin[1:6] ** 2).sum()) if len(cin) > 5 else float(cin[1:].mean())
        if obj < best["obj"]:
            best = {"obj": obj, "A": A.copy(), "S_in": S_in, "S_m": S_m,
                    "curve_in": cin, "curve_m": cm, "rank_m": fit["rank_m"]}
        if args.verbose:
            print(f"    [轮 {rnd}] S_in={S_in}(秩{fit['rank_in']}) S_m={S_m}(秩{fit['rank_m']}) "
                  f"E_in τ=1..5 {np.round(cin[1:6] * 100, 1).tolist()} "
                  f"E_m τ=1..5 {np.round(cm[1:6] * 100, 1).tolist()}")

    res = {"mcfg": mcfg, "family": family,
           "baseline_in": base_in.tolist(), "baseline_m": base_m.tolist(),
           "baseline_s0_in": base_s0_in.tolist(), "baseline_s0_m": base_s0_m.tolist(),
           "tau1_base": float(base_in[1]), "tau1_trained": float(best["curve_in"][1]),
           "trained_in": best["curve_in"].tolist(), "trained_m": best["curve_m"].tolist(),
           "S_in": best["S_in"], "S_m": best["S_m"],
           "rank_m": int(bin_count(K, best["S_m"])),
           "rank_in": int(bin_count(N, best["S_in"])),
           "sigma_min": float(a_stats(best["A"]).sigma_min),
           "cond": float(a_stats(best["A"]).cond),
           "representation": rep,
           "weights": {"kind": args.weight_kind, "tau0": args.tau0,
                       "alpha": args.alpha, "gamma": args.gamma,
                       "normalize": not args.no_norm, "init": args.init},
           "tau_half_base": tau_half(base_in), "tau_half_trained": tau_half(best["curve_in"]),
           "slope_base": float(np.mean(base_in[1:6])),
           "slope_trained": float(np.mean(best["curve_in"][1:6])),
           "hist": hist, "A": best["A"]}

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "A.npy", best["A"])
        ckpt = {kk: v for kk, v in res.items() if kk not in ("hist", "A")}
        ckpt.update({"N": N, "K": K, "n": n, "k": k,
                     "pack": mcfg.get("pack", "amp_phase"),
                     "dim_mode": mcfg.get("dim_mode", "draft")})
        (out_dir / "ckpt.json").write_text(json.dumps(ckpt, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
        (out_dir / "history.json").write_text(json.dumps(hist, ensure_ascii=False),
                                              encoding="utf-8")
        plot_training(hist, base_in, best["curve_in"], base_m, best["curve_m"],
                      out_dir / "训练曲线.png", family, mcfg)
    return res


# --------------------------------------------------------------------------- #
# 训练曲线（按路分开，第三轮 §3.2）
# --------------------------------------------------------------------------- #
def plot_training(hist, base_in, tr_in, base_m, tr_m, out_png, family, mcfg) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(1, 4, figsize=(20, 4.0))
    x = np.arange(len(hist["loss"]))
    ax[0].plot(x, hist["loss"], lw=1.8, color="#c2185b", label="总 loss")
    pt_in = np.asarray(hist["per_tau_in"])
    pt_m = np.asarray(hist["per_tau_m"])
    for t in range(min(4, pt_in.shape[1])):
        ax[0].plot(x, pt_in[:, t], lw=0.9, alpha=0.8, label=f"E_in τ={t}")
    for t in range(min(3, pt_m.shape[1])):
        ax[0].plot(x, pt_m[:, t], lw=0.9, ls=":", alpha=0.8, label=f"E_m τ={t}")
    ax[0].set_yscale("log")
    ax[0].set_title("loss（分路）", fontsize=10)
    ax[0].grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=6, frameon=False, ncol=2)

    ax[1].plot(x, hist["cond"], lw=1.6, color="#1976d2", label="cond(A)")
    ax[1].plot(x, hist["sigma_min"], lw=1.6, color="#00897b", label="σ_min(A)")
    ax[1].set_ylim(0, 2)
    ax[1].set_title("A 的护栏（正交 ⇒ 恒 1）", fontsize=10)
    ax[1].legend(fontsize=7.5, frameon=False)
    ax[1].grid(alpha=0.3)

    tau = np.arange(len(base_in))
    ax[2].plot(tau, np.asarray(base_in) * 100, ls="--", marker="o", ms=3, lw=1.4,
               color="#90a4ae", label="未训练基线")
    ax[2].plot(tau, np.asarray(tr_in) * 100, marker="s", ms=3.5, lw=2.2, color="#c2185b",
               label="训练后")
    ax[2].set_title("E_in(τ)", fontsize=10)
    ax[2].set_xlabel("τ"); ax[2].set_ylabel("%")
    ax[2].grid(alpha=0.3); ax[2].legend(fontsize=7.5, frameon=False)

    ax[3].plot(tau, np.asarray(base_m) * 100, ls="--", marker="o", ms=3, lw=1.4,
               color="#90a4ae", label="未训练基线")
    ax[3].plot(tau, np.asarray(tr_m) * 100, marker="s", ms=3.5, lw=2.2, color="#1976d2",
               label="训练后")
    ax[3].set_title("E_m(τ)（状态那一路）", fontsize=10)
    ax[3].set_xlabel("τ"); ax[3].set_ylabel("%")
    ax[3].grid(alpha=0.3); ax[3].legend(fontsize=7.5, frameon=False)

    fig.suptitle(f"{family}  N={mcfg['N']} K={mcfg['K']} n={mcfg['n']} k={mcfg['k']}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_png


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="训练 A 并与频点模板交替对齐")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--family", default=None)
    ap.add_argument("--select-epochs", type=int, default=20,
                    help="链里选表示时每个候选的短训 epoch 数")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=8e-3)
    ap.add_argument("--t-trace", type=int, default=10)
    ap.add_argument("--weight-kind", default="exp", choices=["exp", "poly"])
    ap.add_argument("--tau0", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.2, help="两路相对权重（已归一化）")
    ap.add_argument("--no-norm", action="store_true", help="关掉分路归一化（对照）")
    ap.add_argument("--param", default="polar", choices=["polar", "cayley"],
                    help="polar=极分解硬投影（能覆盖 det=−1，默认）；cayley=第二轮的正交参数化")
    ap.add_argument("--init", default="pca", choices=["random", "pca"],
                    help="pca = 先把 s 主方向旋进保留子空间（§2.3）")
    ap.add_argument("--allow-endpoints", action="store_true")
    ap.add_argument("--representation", default="bins",
                    choices=["bins", "poly", "auto", "auto_single"],
                    help="in 路的表示：bins（现状）/ poly（多项式）/ "
                         "auto（链里选：短训后量 τ=1..5，默认）/ auto_single（旧的单帧判据，仅留档对照）")
    ap.add_argument("--pack", default=None, choices=["amp_phase", "re_im"],
                    help="训练口径：re_im 是线性坐标，PCA 对齐与梯度都稳得多")
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    from verify import load_config, load_tpl_module
    cfg_all = load_config(Path(args.config))
    m = cfg_all["model"]
    mcfg = {"N": int(args.N or m["N"]), "K": int(args.K or m["K"]),
            "n": int(args.n or m["n"]), "k": int(args.k or m["k"]),
            "pack": args.pack or m.get("pack", "amp_phase"),
            "dim_mode": m.get("dim_mode", "draft"),
            "seed": int(m.get("seed", 0))}
    cfg = {"model": mcfg, "A": cfg_all["A"],
           "T": int(cfg_all["verify"].get("T", 20)),
           "sigma_e": float(cfg_all["verify"].get("sigma_e", 0.0) or 0.0),
           "seed": int(cfg_all["verify"].get("seed", 0))}
    tpl = load_tpl_module()

    ts = time.strftime("%Y%m%d-%H%M%S")
    root = Path(args.out) if args.out else HERE / "runs" / f"train-{ts}"
    if args.tag:
        root = root.with_name(f"{root.name}-{args.tag}")
    root.mkdir(parents=True, exist_ok=True)

    fams = [args.family] if args.family else FAMILIES
    summary = {}
    for fam in fams:
        res = run_train(mcfg, cfg, tpl, fam, args, out_dir=root / fam)
        summary[fam] = {kk: v for kk, v in res.items() if kk not in ("hist", "A")}
        print(f"\n【{fam}】N={mcfg['N']} K={mcfg['K']} n={mcfg['n']} k={mcfg['k']} "
              f"S_in={res['S_in']} S_m={res['S_m']} 秩 {res['rank_m']}/{mcfg['K']}")
        print(f"  E_in  τ=1 {res['tau1_base'] * 100:.1f}% → {res['tau1_trained'] * 100:.1f}%"
              f"   τ=1..5 均值 {res['slope_base'] * 100:.1f}% → {res['slope_trained'] * 100:.1f}%"
              f"   τ½ {res['tau_half_base']} → {res['tau_half_trained']}")
        print(f"  E_m   τ=1..5 {np.mean(res['baseline_m'][1:6]) * 100:.1f}% → "
              f"{np.mean(res['trained_m'][1:6]) * 100:.1f}%")
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"\n→ {root}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
