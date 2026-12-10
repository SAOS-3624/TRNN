#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_lm.py —— 把 TRNN 当 **字符级语言模型** 训，看它能不能学出语言结构。

## 为什么用字符级

`bench_seq` 里所有任务都是"短序列 + 单一判据"（echo / parity / sine）。语言模型是第一个
**外部判据不由我们定义**的任务：没有阈值、没有 ±2 帧容差，唯一的数是 **BPC**
（bits per character，= 交叉熵 / ln2）。它没法被口径调好看，所以能验架构本身。

## 语料

默认 `data/tinyshakespeare.txt`（1,115,394 字符 / 65 个符号），char-rnn 的标准素材。
换中文只要 `--corpus 你的.txt` —— 词表从语料里现建，不写死。

下载（直连 GitHub 会被 reset，走 jsdelivr 镜像）：
    curl -sSL -x http://127.0.0.1:7813 --ssl-no-revoke -o data/tinyshakespeare.txt \
      https://fastly.jsdelivr.net/gh/karpathy/char-rnn@master/data/tinyshakespeare/input.txt

## 口径（和 bench_seq 对齐，便于横比）

  - 输入：one-hot，`d = C = V`（65）。**不给模型加 embedding** —— 那是架构外的东西，
    输入通路就是 `W_x`（`in_mode="linear"`）或 FFT+取点（`in_mode="fft"`，新默认）。
  - 读出：`Readout`，`out_hidden=0`（纯线性），与 bench_seq 一致。
  - 训练：定步数、不打乱窗口、同 batch/T/lr、同数据 seed。唯一变量是 `W_h` 怎么来。
  - 判据：**val BPC**（末 10% 字符，连续不重叠窗口，取均值）。初始 ≈ log2(65) = 6.02。

## 用法

    python train_lm.py --models "lstm;rnn;trnn_calc32;trnn_calc32_legacy" --steps 3000
    python train_lm.py --models "trnn_calc32[in_mode=linear]" --steps 8000   # 放长看天花板

`--models` 用**分号**分隔（规格里的逗号留给 `[...]` 参数）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT / "bench_seq"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fast_scan                                                     # noqa: E402
from models import build                                             # noqa: E402
from stateful import pick_forward                                    # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LN2 = math.log(2.0)


# --------------------------------------------------------------------------- #
# 语料 / 词表
# --------------------------------------------------------------------------- #
def load_corpus(path: Path):
    text = path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n_val = max(20_000, len(data) // 10)
    return data[:-n_val], data[-n_val:], chars, stoi


def batch_from(data: torch.Tensor, B: int, T: int, gen: torch.Generator):
    """随机起点、连续窗口。`x` 与 `y` 是同一条序列错一位。"""
    n = data.numel() - T - 1
    ix = torch.randint(0, n, (B,), generator=gen)
    x = torch.stack([data[i: i + T] for i in ix.tolist()])
    y = torch.stack([data[i + 1: i + T + 1] for i in ix.tolist()])
    return x, y


def val_windows(data: torch.Tensor, T: int, n_win: int):
    """定死的验证窗口（不随机、不重叠），保证各模型比的是同一批字符。"""
    out, step = [], max(1, (data.numel() - T - 1) // n_win)
    for k in range(n_win):
        i = min(k * step, data.numel() - T - 1)
        out.append((data[i: i + T], data[i + 1: i + T + 1]))
    return out


# --------------------------------------------------------------------------- #
# 训练 / 评估
# --------------------------------------------------------------------------- #
def forward_bpc(model, x, y, V):
    logits, _ = model(F.one_hot(x, V).float())
    return F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))


def forward_bpc_state(fwd, model, x, y, V, state):
    """状态化：把上一 chunk 的 `(h,z)` 接进来，返回 `(loss, 新状态)`。"""
    logits, state = fwd(model, F.one_hot(x, V).float(), state)
    return F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)), state


@torch.no_grad()
def evaluate(model, wins, V) -> float:
    model.eval()
    tot, n = 0.0, 0
    for x, y in wins:
        x, y = x.to(DEV).unsqueeze(0), y.to(DEV).unsqueeze(0)
        tot += forward_bpc(model, x, y, V).item()
        n += 1
    model.train()
    return tot / n / LN2


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- #
# 状态化训练：每行各自在语料上往前走，chunk 之间接上状态
# --------------------------------------------------------------------------- #
def detach_state(state):
    return tuple(None if s is None else s.detach() for s in state)


def stream_batch(trd: torch.Tensor, pos: torch.Tensor, T: int):
    """按每行自己的 `pos` 取 `(x, y)`，一块 `(B,T)` + 错一位的目标。"""
    idx = pos[:, None] + torch.arange(T + 1, device=trd.device)[None, :]
    seg = trd[idx]
    return seg[:, :-1], seg[:, 1:]


def advance(trd: torch.Tensor, pos: torch.Tensor, state, T: int):
    """往前走 T；走到语料尾部的那一行**换起点并清零自己的状态**（不跨文本边界）。"""
    n = trd.numel() - T - 1
    pos = pos + T
    wrap = pos > n
    if bool(wrap.any()):
        pos = torch.where(wrap, torch.randint(0, n + 1, pos.shape, device=trd.device), pos)
        h, z = state
        state = (h.masked_fill(wrap[:, None], 0.0),
                 None if z is None else z.masked_fill(wrap[:, None], 0.0))
    return pos, state


@torch.no_grad()
def eval_stream(model, data, V, chunk: int = 128) -> float:
    """**续状态**跑一整条连续文本的 BPC —— 状态跨 chunk 不清零。

    这才是"记忆环有无限跨度"这件事被真正考到的口径：`evaluate()` 那种 128 字符
    定长窗口每窗清零，模型的记忆被强行截断，等于只考了 n-gram。

    实现上按 `chunk` 一段段前向、把状态接过去 —— 与"逐 token 走"**数学等价**
    （`stateful.py` 的验收就是这条），但快几十倍。
    """
    fwd = pick_forward(model)
    if fwd is None:
        return float("nan")
    model.eval()
    A = model.A_() if hasattr(model, "A_") else None
    state = None
    tot, n = 0.0, 0
    L = data.numel()
    for i in range(0, L - 1, chunk):
        x = data[i: min(i + chunk, L - 1)]
        y = data[i + 1: min(i + chunk + 1, L)]
        if x.numel() < 2:
            break
        lg, state = fwd(model, F.one_hot(x[None], V).float(), state, A)
        tot += F.cross_entropy(lg.reshape(-1, V), y.reshape(-1), reduction="sum").item()
        n += x.numel()
    return tot / n / LN2


@torch.no_grad()
def sample(model, V, chars, stoi, prime: str = "ROMEO:", n: int = 400,
           temp: float = 0.8, window: int = 192, seed: int = 0, decode: str = "window"):
    """生成。`decode="state"` = **只喂新 token**（O(1)/token，状态自己带着走）；
    `decode="window"` = 每步重跑最近 `window` 个字符（与训练时"窗口从零态起跑"一致）。
    """
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = [stoi[c] for c in prime if c in stoi]
    if decode == "state" and not hasattr(model, "step"):
        decode = "window"          # 基线（rnn/lstm）没有单步接口，退回重跑前缀

    if decode == "state":
        A, state = model.A_(), model.init_state(1, DEV)
        logits = None
        for i in ids:                                       # 预热：只喂新 token
            logits, state = model.step(F.one_hot(torch.tensor([i], device=DEV), V).float(),
                                       state, A)
        for _ in range(n):
            p = F.softmax(logits[0].float() / temp, dim=-1).cpu()
            nxt = int(torch.multinomial(p, 1, generator=g))
            ids.append(nxt)
            logits, state = model.step(F.one_hot(torch.tensor([nxt], device=DEV), V).float(),
                                       state, A)
    else:
        saved, fast_scan.FAST = fast_scan.FAST, False      # 形状每步都变，别抓图
        for _ in range(n):
            ctx = torch.tensor([ids[-window:]], dtype=torch.long, device=DEV)
            logits, _ = model(F.one_hot(ctx, V).float())
            p = F.softmax(logits[0, -1].float() / temp, dim=-1).cpu()
            nxt = int(torch.multinomial(p, 1, generator=g))
            ids.append(nxt)
        fast_scan.FAST = saved
    model.train()
    return "".join(chars[i] for i in ids)


_CALC_CLS: dict = {}


def make_model(spec: str, V: int, args):
    """`spec` 形如 `trnn_calc32` 或 `trnn_calc32[in_mode=linear,pick=lowpass]`。

    为什么要这个语法：`build()` 里 `in_mode` / `pick` 只对少数别名暴露（`_legacy`），
    而语言模型恰恰要拆「输入走不走 FFT」和「环取点学不学」这两件事。直接构造类即可
    （`TRNN_Calc32` / `TRNN_Calc` / `TRNN_CalcGate` 都吃这两个关键字）。

    另有两个**事后开关**（不进构造器，只在这个脚本里用于诊断）：
      - `freeze=1|0`   `W_x` 冻不冻（`in_mode=fft` 默认就是冻的）
      - `wxinit=random` 把 `W_x` 重新初始化成随机（用来区分「初始化的锅」和「冻住的锅」）
    """
    from models import TRNN, TRNN_Calc, TRNN_Calc32, TRNN_CalcGate
    _CALC_CLS.update({"trnn": TRNN, "trnn_calc": TRNN_Calc,
                      "trnn_calc32": TRNN_Calc32, "trnn_calc_gate": TRNN_CalcGate,
                      "trnn_calc32_free": TRNN_Calc32})
    name, kw = spec, {}
    if "[" in spec:
        name, body = spec.split("[", 1)
        for kv in body.rstrip("]").split(","):
            k, _, v = kv.partition("=")
            kw[k.strip()] = int(v) if v.strip().lstrip("-").isdigit() else v.strip()
    post = {k: kw.pop(k) for k in ("freeze", "wxinit") if k in kw}

    if name == "trnn_calc32_free":                        # 别名 ⇒ 补上参数化
        kw.setdefault("orth_param", "expm_free")
    if kw:
        if name not in _CALC_CLS:                          # 🔴 别静默丢参数（踩过：use_phi 被吞）
            raise SystemExit(f"{name} 不接受参数 {list(kw)}；请在 _CALC_CLS 里登记它")
        m = _CALC_CLS[name](V, args.H, V, n2=args.n2, seed=args.seed,
                            out_hidden=args.out_hidden, **kw).to(DEV)
    else:
        m = build(name, d=V, H=args.H, C=V, seed=args.seed, n2=args.n2,
                  out_hidden=args.out_hidden).to(DEV)

    if post.get("wxinit") == "random":                    # 只动了输入映射
        with torch.no_grad():
            m.Wx.weight.copy_(torch.randn_like(m.Wx.weight) / math.sqrt(m.d))
    if "freeze" in post:
        m.Wx.weight.requires_grad_(not bool(post["freeze"]))
    return m


def run_one(kind: str, args, tr, va, chars, stoi, V, out_dir: Path):
    torch.manual_seed(args.seed)
    model = make_model(kind, V, args)
    fwd = pick_forward(model) if args.stateful else None
    if args.stateful and fwd is None:
        raise SystemExit(f"{kind} 不支持状态化前向（只有 trnn_calc 家族与 rnn）")
    trd = tr.to(DEV) if fwd is not None else None
    pos = (torch.randint(0, trd.numel() - args.T - 1, (args.batch,), device=DEV)
           if fwd is not None else None)
    state = None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            betas=(0.9, 0.98))
    gen = torch.Generator().manual_seed(args.seed + 1)
    wins = val_windows(va, args.T, args.eval_win)
    P = n_params(model)
    print(f"\n=== {kind}  params={P:,}  H={args.H} n2={args.n2} z_q={getattr(model,'z_q','-')} "
          f"in_mode={getattr(model,'in_mode','-')} pick={getattr(model,'pick','-')}"
          f"{'  状态化(chunk 间续状态)' if fwd is not None else ''}", flush=True)

    curve, best, t0, tok = [], float("inf"), time.time(), 0
    for step in range(1, args.steps + 1):
        warm = min(1.0, step / max(1, args.warmup))
        lr = args.lr * warm if step <= args.warmup else \
            args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) /
                                                       max(1, args.steps - args.warmup))))
        for gp in opt.param_groups:
            gp["lr"] = lr
        if fwd is None:                                   # 无状态：随机窗口、每窗清零
            x, y = batch_from(tr, args.batch, args.T, gen)
            x, y = x.to(DEV), y.to(DEV)
            loss = forward_bpc(model, x, y, V)
        else:                                             # 状态化：续上一 chunk 的状态
            x, y = stream_batch(trd, pos, args.T)
            loss, state = forward_bpc_state(fwd, model, x, y, V, state)
            state = detach_state(state)                   # TBPTT：梯度不跨 chunk
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tok += x.numel()
        if fwd is not None:
            pos, state = advance(trd, pos, state, args.T)

        if step % args.eval_every == 0 or step == args.steps:
            bpc = evaluate(model, wins, V)
            best = min(best, bpc)
            curve.append({"step": step, "train_bpc": round(loss.item() / LN2, 4),
                          "val_bpc": round(bpc, 4), "lr": round(lr, 6)})
            el = time.time() - t0
            print(f"  step {step:5d}  train {loss.item()/LN2:.3f}  val {bpc:.3f} bpc  "
                  f"{tok/el/1e3:6.1f}k tok/s  {el:5.0f}s", flush=True)

    sbpc = None
    if args.stream_tokens:
        n_tok = min(args.stream_tokens, va.numel() - 1)
        sbpc = eval_stream(model, va[:n_tok].to(DEV), V)
        print(f"  续状态 BPC（{n_tok:,} 字符连续流，状态不清零）: {sbpc:.3f}", flush=True)

    modes = ["window", "state"] if args.decode == "both" else [args.decode]
    samples = {}
    for dec in modes:
        txt = sample(model, V, chars, stoi, n=args.sample_len, temp=args.temp, decode=dec)
        samples[dec] = txt
        print(f"  --- 采样（{kind} / decode={dec}）---\n{txt[:600]}", flush=True)

    slug = kind.replace("[", "_").replace("]", "").replace(",", "_").replace("=", "")
    torch.save(model.state_dict(), out_dir / f"{slug}.pt")
    return {"kind": kind, "params": P, "val_bpc_best": round(best, 4),
            "val_bpc_final": curve[-1]["val_bpc"], "stream_bpc": None if sbpc is None
            else round(sbpc, 4), "curve": curve,
            "sample": samples[modes[-1]], "samples": samples,
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(HERE / "data" / "tinyshakespeare.txt"))
    ap.add_argument("--models", default="lstm;rnn;trnn_calc32;trnn_calc32_legacy")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--T", type=int, default=128, help="训练窗口长度")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--H", type=int, default=128, help="环维 K（必须是偶数）")
    ap.add_argument("--n2", type=int, default=16, help="输入支路维 2n")
    ap.add_argument("--out-hidden", type=int, default=0, help="读出 MLP 宽度，0=纯线性")
    ap.add_argument("--stateful", action="store_true",
                    help="状态化训练：每行沿语料往前走，chunk 之间续 (h,z)，TBPTT 不跨 chunk")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-win", type=int, default=64)
    ap.add_argument("--sample-len", type=int, default=400)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--decode", default="both", choices=["window", "state", "both"],
                    help="生成方式：window=每步重跑前缀；state=只喂新 token（O(1)）")
    ap.add_argument("--stream-tokens", type=int, default=20000,
                    help="续状态 BPC 用多少字符；0=不算")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="lm")
    args = ap.parse_args()

    tr, va, chars, stoi = load_corpus(Path(args.corpus))
    V = len(chars)
    print(f"语料 {args.corpus}：train {tr.numel():,} / val {va.numel():,} 字符，V={V}，"
          f"DEV={DEV}，TRNN_FAST={fast_scan.FAST}")

    out_dir = HERE / "runs" / f"{args.tag}-{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = []
    for kind in [m.strip() for m in args.models.split(";") if m.strip()]:
        res.append(run_one(kind, args, tr, va, chars, stoi, V, out_dir))
        (out_dir / "results.json").write_text(
            json.dumps({"args": vars(args), "V": V, "results": res},
                       ensure_ascii=False, indent=2), encoding="utf-8")

    plot(res, out_dir)
    print(f"\n写到 {out_dir}")


def short(spec: str) -> str:
    """图例用短名：`trnn_calc32[in_mode=linear]` → `calc32|linear`。"""
    if "[" not in spec:
        return spec.replace("trnn_", "").replace("trnn", "T")
    name, body = spec.split("[", 1)
    body = body.rstrip("]").replace("ring_mode=", "").replace("in_mode=", "")
    return f"{name.replace('trnn_', '').replace('trnn', 'T')}|{body.replace(',', '.')}"


def plot(res, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                        # noqa: BLE001
        print("画图跳过：", e)
        return
    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    for r in res:
        s = [c["step"] for c in r["curve"]]
        v = [c["val_bpc"] for c in r["curve"]]
        ax.plot(s, v, marker="o", ms=2.5, lw=1.4,
                label=f"{short(r['kind'])} ({r['params']/1e3:.0f}k)")
    ax.axhline(math.log2(65), ls=":", c="gray", lw=1)
    ax.text(0.99, math.log2(65) + 0.05, "log2 V = 6.02 (uniform guess)", ha="right",
            transform=ax.get_yaxis_transform(), fontsize=7, color="gray")
    ax.set_xlabel("step")
    ax.set_ylabel("val BPC")
    ax.set_title("TRNN as a char-level LM — validation bits per character")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out_dir / "bpc_curves.png")
    print("图：", out_dir / "bpc_curves.png")


if __name__ == "__main__":
    main()
