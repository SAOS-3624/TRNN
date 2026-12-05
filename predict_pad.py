#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验 B：预测填充（第五轮 §4）—— 补零位置从 0 换成「由当前量确定性猜一个」。

原理（§4.1）：正交基不变，只改缺失频点填什么：
    ĝ ≡ 0    ⇒ ‖u−û‖² = Σ_{i∉S}|c_i|²
    ĝ = W x  ⇒ ‖u−û‖² = Σ_{i∉S}|c_i − (Wx)_i|²      x = 保留频点的 (Re,Im)
仍是正交投影下的唯一解，不是解欠定方程；总账没多装任何东西。

可复现条件（§4.2，写死）：
- W **只吃当前 A⁻¹m_t 拆出来的保留系数**，不读历史、不存任何东西；与 t 无关
- 编解码两端同一个冻结 W（存 `pad.npz`，属模型配置，不是逐步缓存）
- 线性 g，绑 `pack=re_im`
- 只在 m 路用，in 路保持补零作对照
- W≡0 必须退化成原补零（单测 `test_pad_zero_equals_no_pad` 钉住）

边界（§4.3）：**它突破不了实验 A 的代数上界**——缺的方向压根没进 s_t，W 只能靠统计先验猜。

用法：
    python predict_pad.py --family 窄带三正弦 --N 64 --K 32 --n 2 --k 14
    python predict_pad.py --ckpt runs/train-K32/窄带三正弦     # 复用已训的 A
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cell import TRNNCell, bin_count, fft_unitary, rfft_len            # noqa: E402
from selector import TemplateSelector                                  # noqa: E402

FAMILIES = ["窄带三正弦", "高斯脉冲包", "线性扫频"]


# --------------------------------------------------------------------------- #
def _cell(mcfg: dict, A, S_in, S_m, pad_m=None, pad_in=None) -> TRNNCell:
    return TRNNCell(mcfg["N"], mcfg["K"], mcfg["n"], mcfg["k"],
                    selector_in=TemplateSelector(mcfg["N"], indices=S_in, M=mcfg["n"]),
                    selector_m=TemplateSelector(mcfg["K"], indices=S_m, M=mcfg["k"]),
                    pack=mcfg.get("pack", "re_im"), dim_mode=mcfg.get("dim_mode", "draft"),
                    A=A, pad_m=pad_m, pad_in=pad_in)


def true_coeffs(states: np.ndarray) -> np.ndarray:
    """(T,K) 的 m 序列 → (T, rfft_len(K)) 的酉单边系数。"""
    return np.stack([fft_unitary(v) for v in states])


def learn_pad(A, mcfg: dict, S_in, S_m, seqs, ridge: float = 1e-6) -> dict:
    """闭式岭回归：缺失系数 = W · (保留系数的 Re/Im)。只读当前模型的轨迹，不训练。"""
    cell = _cell(mcfg, A, S_in, S_m)
    S_m = list(map(int, S_m))
    all_idx = np.arange(rfft_len(mcfg["K"]))
    miss = np.setdiff1d(all_idx, np.asarray(S_m, dtype=int))
    Xs, Ys = [], []
    for seq in seqs:
        st = cell.run(seq)["states"][1:]
        C = true_coeffs(st)
        kept = C[:, S_m]
        Xs.append(np.concatenate([kept.real, kept.imag], axis=1))
        m = C[:, miss]
        Ys.append(np.concatenate([m.real, m.imag], axis=1))
    X = np.vstack(Xs).T                     # (2k, N)
    Y = np.vstack(Ys).T                     # (2m, N)
    G = X @ X.T + ridge * np.trace(X @ X.T) / X.shape[0] * np.eye(X.shape[0])
    W = Y @ X.T @ np.linalg.inv(G)
    resid = float(np.mean((Y - W @ X) ** 2))
    base = float(np.mean(Y ** 2))
    return {"W": W, "miss_bins": miss.tolist(), "kept_bins": S_m,
            "missing_energy_ratio": float(base / (base + float(np.mean(X ** 2)) + 1e-30)),
            "r2": float(1.0 - resid / max(base, 1e-30)),
            "resid": resid, "n_samples": int(X.shape[1])}


def eval_paths(cell: TRNNCell, seqs, T_trace: int) -> Tuple[np.ndarray, np.ndarray]:
    """分路 RMS 相对误差（cell 上带 pad 与不带 pad 都走这一条）。"""
    ni = np.zeros(T_trace); di = np.zeros(T_trace)
    nm = np.zeros(T_trace); dm = np.zeros(T_trace)
    for seq in seqs:
        r = cell.run(seq)
        st = r["states"]
        T = seq.shape[0]
        for i, (m_hat, in_hat) in enumerate(cell.traceback(st[-1], T_trace)):
            ref_in, ref_m = seq[T - 1 - i], st[T - 1 - i]
            ni[i] += float(((in_hat - ref_in) ** 2).sum()); di[i] += float((ref_in ** 2).sum())
            nm[i] += float(((m_hat - ref_m) ** 2).sum()); dm[i] += float((ref_m ** 2).sum())
    return (np.sqrt(ni / np.maximum(di, 1e-30)), np.sqrt(nm / np.maximum(dm, 1e-30)))


def train_A_pad(mcfg: dict, S_in, S_m, A_init: np.ndarray, W: Optional[np.ndarray],
                seqs, epochs: int = 150, gamma: float = 0.2, lr: float = 8e-3):
    """固定 pad（可为 None=补零）时训 A —— 与 C1 同一目标、同一极分解参数化、同一 epoch 数。

    这样「冻结 W」和「W+A 联合」才是同一协议下的两个臂。
    """
    import torch
    from torch_cell import TorchTRNN
    from train import polar_orth
    from losses import make_weights, weighted_traceback_loss

    N, K, n, k = mcfg["N"], mcfg["K"], mcfg["n"], mcfg["k"]
    ts = torch.as_tensor(np.stack(seqs), dtype=torch.float64)
    model = TorchTRNN(N, K, n, k, S_in, S_m, A_init,
                      pack=mcfg.get("pack", "re_im"), pad_m=W)
    P = torch.as_tensor(np.ascontiguousarray(A_init), dtype=torch.float64).clone().requires_grad_(True)
    opt = torch.optim.Adam([P], lr=lr)
    w = make_weights(10, "exp", 0.5, 1.0)
    for _ in range(int(epochs)):
        opt.zero_grad()
        model.A = P
        st, _ = model.run(ts)
        loss, _info = weighted_traceback_loss(model, st, ts, w, gamma=gamma, normalize=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            P.copy_(polar_orth(P.detach()))
    return polar_orth(P.detach()).numpy()


def run_one(mcfg: dict, cfg: dict, tpl, family: str, args) -> dict:
    from train import run_train
    from evaluate import tau_half, slope, curve_metrics
    from verify import make_seqs

    N, K, n, k = mcfg["N"], mcfg["K"], mcfg["n"], mcfg["k"]
    T_trace = int(args.t_trace)
    rng = np.random.default_rng(int(cfg["seed"]) + 7 + K * 131 + n)
    train_seqs = make_seqs(tpl, family, int(args.batch), int(cfg["T"]), N, rng)
    val = make_seqs(tpl, family, 16, int(cfg["T"]), N, rng)

    if args.ckpt:
        ck = json.loads((Path(args.ckpt) / "ckpt.json").read_text(encoding="utf-8"))
        A = np.load(Path(args.ckpt) / "A.npy")
        S_in, S_m = ck["S_in"], ck["S_m"]
    else:
        ns = argparse.Namespace(rounds=args.rounds, epochs=args.epochs, batch=args.batch,
                                lr=8e-3, t_trace=T_trace, weight_kind="exp", tau0=0.5,
                                alpha=1.0, gamma=0.2, no_norm=False, init="pca",
                                allow_endpoints=False, verbose=False, param="polar")
        r = run_train(mcfg, cfg, tpl, family, ns, train_seqs=train_seqs, val_seqs=val)
        A, S_in, S_m = r["A"], r["S_in"], r["S_m"]

    # 臂 1：补零（基线）
    cell0 = _cell(mcfg, A, S_in, S_m)
    base_in, base_m = eval_paths(cell0, val, T_trace)

    # 臂 2：冻结 W（W 学于「为补零训好的 A」）—— 第一版 B 的做法
    pad = learn_pad(A, mcfg, S_in, S_m, train_seqs)
    cellP = _cell(mcfg, A, S_in, S_m, pad_m=pad["W"])
    pad_in_c, pad_m_c = eval_paths(cellP, val, T_trace)
    met = curve_metrics(base_in, base_m, pad_in_c, pad_m_c)

    out = {"arm_zero": {"E_in": base_in.tolist(), "E_m": base_m.tolist()},
           "arm_frozenW": {"E_in": pad_in_c.tolist(), "E_m": pad_m_c.tolist(),
                           "r2": pad["r2"], "metrics": met}}

    # 臂 3（可选）：W 与 A 交替联合训练（每轮：用当前 A 的真轨迹重学 W → 在 W 冻结下训 A）
    if getattr(args, "joint", False):
        A_cur, W_cur = A, pad["W"]
        hist = []
        for rnd in range(int(args.joint_rounds)):
            A_cur = train_A_pad(mcfg, S_in, S_m, A_cur, W_cur, train_seqs,
                                epochs=int(args.epochs))
            pad_cur = learn_pad(A_cur, mcfg, S_in, S_m, train_seqs)
            W_cur = pad_cur["W"]
            e_in, e_m = eval_paths(_cell(mcfg, A_cur, S_in, S_m, pad_m=W_cur), val, T_trace)
            hist.append({"round": rnd, "r2": pad_cur["r2"],
                         "tau1": float(e_in[1]), "slope": float(np.mean(e_in[1:6]))})
            out.setdefault("joint_hist", []).append(hist[-1])
        j_in, j_m = eval_paths(_cell(mcfg, A_cur, S_in, S_m, pad_m=W_cur), val, T_trace)
        out["arm_joint"] = {"E_in": j_in.tolist(), "E_m": j_m.tolist(),
                            "r2": W_cur.shape and hist[-1]["r2"],
                            "metrics": curve_metrics(base_in, base_m, j_in, j_m)}

    out.update({"family": family, "N": N, "K": K, "n": n, "k": k,
                "rank_m": int(bin_count(K, S_m)), "S_in": list(map(int, S_in)),
                "S_m": list(map(int, S_m)), "miss_bins": pad["miss_bins"],
                "pad_r2": pad["r2"], "missing_energy_ratio": pad["missing_energy_ratio"],
                "E_in_zero": base_in.tolist(), "E_in_pad": pad_in_c.tolist(),
                "E_m_zero": base_m.tolist(), "E_m_pad": pad_m_c.tolist(),
                "metrics": met, "W": pad["W"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="实验 B：预测填充 vs 补零")
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--family", default="窄带三正弦")
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--ckpt", default=None, help="复用已训好的 A（目录含 A.npy/ckpt.json）")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--t-trace", type=int, default=10)
    ap.add_argument("--joint", action="store_true",
                    help="加上「W 与 A 交替联合训练」第三个臂（回答「学 W 后要不要重训 A」）")
    ap.add_argument("--joint-rounds", type=int, default=2)
    ap.add_argument("--cells", action="store_true",
                    help="跑第五轮 §4.4 要求的组合：窄带 K=32/64 + 副族各一组")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from verify import load_config, load_tpl_module
    cfg_all = load_config(Path(args.config))
    tpl = load_tpl_module()
    cfg = {"T": int(cfg_all["verify"].get("T", 20)),
           "seed": int(cfg_all["verify"].get("seed", 0)),
           "A": cfg_all["A"]}
    out = Path(args.out) if args.out else HERE / "runs" / time.strftime("pad-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    if args.cells:
        plan = [("窄带三正弦", 64, 32, 2, 14), ("窄带三正弦", 128, 64, 4, 28),
                ("高斯脉冲包", 64, 32, 8, 8), ("线性扫频", 64, 32, 8, 8)]
    else:
        N = args.N or args.K * 2
        n = args.n or max(1, args.K // 4)
        k = args.k or (args.K // 2 - n)
        plan = [(args.family, N, args.K, n, k)]

    rows = []
    print("== 实验 B：预测填充 vs 补零（W 只吃当前保留系数，冻结共享，与 t 无关）==")
    for (fam, N, K, n, k) in plan:
        mcfg = {"N": N, "K": K, "n": n, "k": k, "pack": "re_im",
                "dim_mode": "draft", "seed": 0}
        r = run_one(mcfg, cfg, tpl, fam, args)
        m = r["metrics"]
        rows.append({kk: v for kk, v in r.items() if kk != "W"})
        print(f"  {fam:6s} N={N:3d} K={K:2d} n={n:2d} k={k:2d} 秩{r['rank_m']:2d} "
              f"缺失频点{r['miss_bins']}")
        from evaluate import tau_half as _th
        for arm, lab in (("arm_zero", "补零（基线）"),
                         ("arm_frozenW", "冻结 W（第一版）"),
                         ("arm_joint", "W+A 交替（联合）")):
            if arm not in r:
                continue
            e = np.asarray(r[arm]["E_in"]); mm = np.asarray(r[arm]["E_m"])
            print(f"    {lab:16s} E_in τ=1 {e[1] * 100:5.1f}%  τ=1..5 {e[1:6].mean() * 100:5.1f}%  "
                  f"τ½ {_th(e)}  | E_m τ=1..5 {mm[1:6].mean() * 100:5.1f}%"
                  + (f"  (W 的 R²={r[arm]['r2']:.3f})" if "r2" in r[arm] else ""))
        np.savez(out / f"pad_{fam}_K{K}.npz", W=r["W"], miss_bins=r["miss_bins"],
                 kept_bins=r["S_m"])

    (out / "report.json").write_text(
        json.dumps({"predictive_pad": {"rows": rows,
                                       "note": "W 闭式岭回归学于当前模型真实 m 系数；"
                                               "只在 m 路启用，in 路保持补零",
                                       "config": {"rounds": args.rounds, "epochs": args.epochs,
                                                  "pack": "re_im"}}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    plot(rows, out / "预测填充_vs_补零.png")
    print(f"\n→ {out/'report.json'}")
    return 0


def plot(rows: List[dict], out_png: Path) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    n = len(rows)
    fig, axes = plt.subplots(2, n, figsize=(5.4 * n, 7.0), squeeze=False)
    for j, r in enumerate(rows):
        tau = np.arange(len(r["E_in_zero"]))
        ax = axes[0][j]
        ax.plot(tau, np.array(r["arm_zero"]["E_in"]) * 100, ls="--", marker="o", ms=3, lw=1.4,
                color="#90a4ae", label="补零（基线）")
        ax.plot(tau, np.array(r["arm_frozenW"]["E_in"]) * 100, marker="s", ms=3.5, lw=1.9,
                color="#1976d2", label=f"冻结 W（第一版，R²={r['arm_frozenW']['r2']:.2f}）")
        if "arm_joint" in r:
            ax.plot(tau, np.array(r["arm_joint"]["E_in"]) * 100, marker="^", ms=4, lw=2.2,
                    color="#c2185b", label=f"W+A 交替（联合，R²={r['arm_joint']['r2']:.2f}）")
        ax.axhline(50, color="#9e9e9e", ls=":", lw=1)
        from evaluate import tau_half as _th
        ax.set_title(f"{r['family']} K={r['K']} n={r['n']} k={r['k']}\n"
                     f"τ½ 补零 {_th(r['arm_zero']['E_in'])} / "
                     f"冻结 {_th(r['arm_frozenW']['E_in'])}"
                     + (f" / 联合 {_th(r['arm_joint']['E_in'])}" if 'arm_joint' in r else ""),
                     fontsize=8.5)
        ax.set_ylabel("E_in(τ) %")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.2, frameon=False)

        ax = axes[1][j]
        ax.plot(tau, np.array(r["arm_zero"]["E_m"]) * 100, ls="--", marker="o", ms=3, lw=1.4,
                color="#90a4ae", label="补零（基线）")
        ax.plot(tau, np.array(r["arm_frozenW"]["E_m"]) * 100, marker="s", ms=3.5, lw=1.9,
                color="#1976d2", label="冻结 W")
        if "arm_joint" in r:
            ax.plot(tau, np.array(r["arm_joint"]["E_m"]) * 100, marker="^", ms=4, lw=2.2,
                    color="#c2185b", label="W+A 交替")
        ax.set_title("E_m(τ)（W 就作用在这条路上）", fontsize=9)
        ax.set_xlabel("τ")
        ax.set_ylabel("E_m(τ) %")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("实验 B：补零 → 冻结 W → W+A 交替（in 路保持补零作对照）", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    raise SystemExit(main())
