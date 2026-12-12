#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""serve.py —— 给训练好的字符级语言模型开一个小聊天窗（本地、零依赖）。

    python serve.py                 # 默认 http://127.0.0.1:8765
    python serve.py --port 8800

## 它是什么 / 不是什么

- **是**：字符级续写模型。给它一段英文开头，它接着往下写。
- **不是**：问答模型。它不会"回答问题"，只会顺着手感续写 —— 因为训练目标就是
  "预测下一个字符"，语料是 34MB 古腾堡英文小说（V=91）。

## 为什么做成 A/B 盲测

两边是同一份语料、同样的步数、同样的参数量、同样的种子：
**TRNN（门控 + n2=64）** vs **vanilla RNN**。
界面先把左右遮成 A / B，投票之后才揭晓 —— 这样收到的偏好是**没被名字影响**的。

反馈落到 `runs/feedback.jsonl`（一行一条），可以直接统计。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "bench_seq"))

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FEEDBACK = HERE / "runs" / "feedback.jsonl"

CORPUS = HERE / "data" / "gutenberg.txt"
CKPT_TRNN = HERE / "runs" / "S3-seed0-20261211-155200" / "trnn_calc_gate_skew_param1_z_q40.pt"
CKPT_RNN = HERE / "runs" / "S3-seed0-20261211-155200" / "rnn.pt"


def load_models():
    """两个模型 + 词表。任何一步失败都要**明确报出来**，不做静默兜底。"""
    from models import build, TRNN_CalcGate

    if not CORPUS.exists():
        sys.exit(f"找不到语料 {CORPUS}（先跑 fetch_corpus.py）")
    for p in (CKPT_TRNN, CKPT_RNN):
        if not p.exists():
            sys.exit(f"找不到 checkpoint {p}")

    # 只建词表，不建那 3400 万个 id 的张量（训练那边要张量，这里不要）——
    # 口径与 `train_lm.load_corpus` 完全一致：`sorted(set(text))`。
    chars = sorted(set(CORPUS.read_text(encoding="utf-8")))
    stoi = {c: i for i, c in enumerate(chars)}
    V = len(chars)

    trnn = TRNN_CalcGate(V, 128, V, n2=64, seed=0, out_hidden=64, z_q=40,
                         skew_param=True).to(DEV)
    trnn.load_state_dict(torch.load(CKPT_TRNN, map_location=DEV))
    trnn.eval()

    rnn = build("rnn", d=V, H=128, C=V, seed=0, out_hidden=64).to(DEV)
    rnn.load_state_dict(torch.load(CKPT_RNN, map_location=DEV))
    rnn.eval()

    n = lambda m: sum(p.numel() for p in m.parameters())     # noqa: E731
    print(f"语料 {CORPUS.name}  V={V}  设备 {DEV}")
    print(f"  TRNN  {n(trnn):,} 参数（n2=64, z_q=40, 门控）")
    print(f"  RNN   {n(rnn):,} 参数")
    return chars, stoi, V, {"trnn": trnn, "rnn": rnn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()

    chars, stoi, V, models = load_models()
    from train_lm import sample
    torch.set_grad_enabled(False)

    def gen(prompt: str, n: int, temp: float) -> dict:
        t0 = time.time()
        out = {}
        for name, m in models.items():
            txt = sample(m, V, chars, stoi, prime=prompt, n=n, temp=temp, seed=0)
            out[name] = txt
        return {"models": out, "ms": int((time.time() - t0) * 1000), "V": V}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):        # 别把每条请求都刷到终端
            pass

        def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                html = (HERE / "chat.html").read_bytes()
                self._send(200, html, "text/html; charset=utf-8")
            elif self.path == "/health":
                self._json({"ok": True, "V": V, "device": DEV})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception as e:                                  # noqa: BLE001
                return self._json({"error": f"bad json: {e}"}, 400)

            if self.path == "/gen":
                prompt = str(req.get("prompt", ""))[:400]
                nn = max(20, min(400, int(req.get("n", 120))))
                temp = float(req.get("temp", 0.8))
                if not prompt.strip():
                    return self._json({"error": "prompt 不能为空"}, 400)
                return self._json(gen(prompt, nn, temp))

            if self.path == "/feedback":
                FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
                rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "prompt": req.get("prompt", ""),
                       "A": req.get("A", ""), "B": req.get("B", ""),
                       "left": req.get("left"), "right": req.get("right"),
                       "vote": req.get("vote", ""), "note": req.get("note", "")}
                with FEEDBACK.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return self._json({"ok": True, "saved": str(FEEDBACK)})

            self._send(404, b"not found", "text/plain")

    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"\n打开 http://{a.host}:{a.port}   （Ctrl-C 停）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n停了")


if __name__ == "__main__":
    main()
