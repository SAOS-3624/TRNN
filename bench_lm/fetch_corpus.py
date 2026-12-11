#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fetch_corpus.py —— 拉一批古腾堡（Project Gutenberg，公有领域）英文小说拼成一个大语料。

    python fetch_corpus.py                 # 默认 ~30 本，落到 data/gutenberg.txt
    python fetch_corpus.py --max-mb 80     # 放宽上限
    python fetch_corpus.py --ids 2600 1342 # 只拉指定的几本

## 为什么需要

tinyshakespeare 只有 1.1M 字符，124k 参数的模型 22 遍就**背下来**了
（train 2.08 / val 2.38），结构差别被"背书"掩盖 —— 想看规模效应必须换大数据。

## 口径（改了就会和历史数字对不上）

- 去掉每本前后的 Gutenberg 声明（`*** START OF …` 到 `*** END OF …` 之间的正文）
- 统一换行 `\r\n` → `\n`
- **只保留可打印 ASCII + `\n`**（V 稳定在 ~98；带重音的字母会被丢掉）
- 书与书之间用空行隔开
- 单本失败就跳过，**不中断**（网络抖、古腾堡偶尔 404）
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DEFAULT = HERE / "data" / "gutenberg.txt"

# 常见的公版小说（ID → 书名，只用于日志）
BOOKS = {
    2600: "War and Peace", 1342: "Pride and Prejudice", 84: "Frankenstein",
    1661: "Sherlock Holmes", 2701: "Moby Dick", 98: "A Tale of Two Cities",
    1400: "Great Expectations", 1260: "Jane Eyre", 2554: "Crime and Punishment",
    1399: "Anna Karenina", 1184: "Count of Monte Cristo", 135: "Les Misérables",
    766: "David Copperfield", 174: "Dorian Gray", 345: "Dracula",
    43: "Jekyll and Hyde", 120: "Treasure Island", 36: "War of the Worlds",
    35: "The Time Machine", 5230: "The Invisible Man", 11: "Alice in Wonderland",
    16: "Peter Pan", 55: "Wizard of Oz", 1727: "The Odyssey", 6130: "The Iliad",
    1998: "Zarathustra", 8800: "Divine Comedy", 996: "Don Quixote",
    863: "Mysterious Island", 103: "Fall of the House of Usher",
    1232: "The Prince", 1322: "Leaves of Grass", 514: "Little Women",
    76: "Huck Finn", 74: "Tom Sawyer", 45: "Anne of Green Gables",
    19033: "Thus Spake Zarathustra", 4517: "Ulysses", 4300: "Ulysses(alt)",
}

URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
KEEP = re.compile(r"[ -~\n\t]")


def strip_gutenberg(text: str) -> str:
    """只留 `*** START OF …` 与 `*** END OF …` 之间的正文。"""
    m = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text, re.I | re.S)
    if m:
        text = text[m.end():]
    m = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG.*", text, re.I | re.S)
    if m:
        text = text[:m.start()]
    return text


def fetch(book_id: int, timeout: int = 40) -> str | None:
    url = URL.format(id=book_id)
    for attempt in (1, 2):                       # 失败重试一次
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                raw = r.read().decode("utf-8", errors="ignore")
            return strip_gutenberg(raw.replace("\r\n", "\n").replace("\r", "\n"))
        except Exception as e:                    # noqa: BLE001
            if attempt == 2:
                print(f"  ✗ {book_id:>6}  {type(e).__name__}: {str(e)[:60]}")
                return None
            time.sleep(1.0)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="*", default=None, help="只拉这些 ID")
    ap.add_argument("--max-mb", type=float, default=60.0, help="总大小上限（MB）")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    a = ap.parse_args()

    ids = a.ids if a.ids else list(BOOKS)
    cap = a.max_mb * 1024 * 1024
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    parts, total, ok, bad = [], 0, 0, []
    for bid in ids:
        if total >= cap:
            print(f"达到上限 {a.max_mb} MB，停")
            break
        t = time.time()
        txt = fetch(bid)
        if txt is None:
            bad.append(bid)
            continue
        txt = "".join(ch for ch in txt if KEEP.match(ch))       # 只留可打印 ASCII
        if len(txt) < 20_000:                                   # 太短的（多半抓到了目录页）
            print(f"  ✗ {bid:>6}  正文只有 {len(txt)} 字符，跳过")
            bad.append(bid)
            continue
        parts.append(txt)
        total += len(txt)
        ok += 1
        print(f"  ✓ {bid:>6}  {BOOKS.get(bid, '?'):<28} {len(txt)/1e6:5.2f} MB  "
              f"({time.time()-t:.1f}s)  累计 {total/1e6:6.2f} MB")

    if not parts:
        sys.exit("一本都没抓到，检查网络")
    blob = "\n\n".join(parts)
    out.write_text(blob, encoding="utf-8")
    chars = sorted(set(blob))
    print(f"\n写入 {out}")
    print(f"  {ok} 本成功 / {len(bad)} 本跳过 {bad if bad else ''}")
    print(f"  总字符 {len(blob):,}  词表 V={len(chars)}  文件 {len(blob.encode())/1e6:.1f} MB")


if __name__ == "__main__":
    main()
