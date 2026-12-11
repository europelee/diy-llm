"""怎么知道「几个 token 解码出哪些文字」——三个方向各给一个答案。

A. 文本 -> token：tokenizer.encode(text).offsets 直接给出每个 token 覆盖原文的字符区间
B. token -> 文本：按字节累积，用 UTF-8 解码器判断"这几个字节凑齐一个字了吗"
C. 统计：每个汉字平均花几个 token、分布长什么样
"""

import os
import sys
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TOKENIZER_PATH = os.path.join(REPO, "coursework", "assignment1-basics", "bpe_tokenizer", "tokenizer.json")
BIN = os.path.join(HERE, "tiny_train.bin")

EOS_ID = 4
TEXT_ZH = "我最近在读一本关于语言模型的书。"
TEXT_EN = "Hello world, tokenizers turn text into integers."


def build_unicode_table() -> dict:
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


U2B = {v: k for k, v in build_unicode_table().items()}


def piece_to_bytes(piece: str) -> bytes:
    return bytes(U2B[ch] for ch in piece)


def part_a(tok: Tokenizer) -> None:
    print("=" * 78)
    print("A. 文本 -> token：offsets 告诉你每个 token 盖住哪几个字符")
    print("=" * 78)
    enc = tok.encode(TEXT_ZH)
    print(f"原文 {TEXT_ZH!r}  共 {len(TEXT_ZH)} 个字符")
    print(f"  {'idx':>3} {'id':>6} {'token':<8} {'offsets':<10} 覆盖的原文片段")
    for i, (piece, tid, (s, e)) in enumerate(zip(enc.tokens, enc.ids, enc.offsets)):
        print(f"  {i:>3} {tid:>6} {piece!r:<8} ({s},{e}){'':<4} {TEXT_ZH[s:e]!r}")
    print(f"  => {len(enc.ids)} 个 token 换 {len(TEXT_ZH)} 个字符")
    print()


def part_b(tok: Tokenizer) -> None:
    print("=" * 78)
    print("B. token -> 文本：按字节累积，凑齐一个完整 UTF-8 才吐字")
    print("=" * 78)
    raw = open(BIN, "rb").read()
    ids = np.frombuffer(raw, dtype="<u2")
    buf = b""
    pending = []
    shown = 0
    for i, tid in enumerate(ids[:20]):
        tid = int(tid)
        b = piece_to_bytes(tok.id_to_token(tid))
        buf += b
        pending.append(i)
        try:
            ch = buf.decode("utf-8")          # 严格解码：不完整就抛异常
        except UnicodeDecodeError:
            print(f"  token[{i:>2}] {b.hex(' ').upper():<9} 累积 {buf.hex(' ').upper():<12} -> 还不完整，继续攒")
            continue
        print(f"  token[{i:>2}] {b.hex(' ').upper():<9} 累积 {buf.hex(' ').upper():<12} -> 拼出 {ch!r} "
              f"（用了 token {pending[0]}..{pending[-1]}，共 {len(pending)} 个）")
        buf = b""
        pending = []
        shown += 1
        if shown >= 8:
            break
    print()


def char_costs(tok: Tokenizer, ids: np.ndarray, start: int, end: int) -> Counter:
    """统计 [start, end) 这段 token 里，每个字符分别由几个 token 拼成。"""
    costs = Counter()
    buf = b""
    n_tok = 0
    for i in range(start, end):
        buf += piece_to_bytes(tok.id_to_token(int(ids[i])))
        n_tok += 1
        try:
            chars = buf.decode("utf-8")
        except UnicodeDecodeError:
            continue
        costs[n_tok] += len(chars)
        buf = b""
        n_tok = 0
    return costs


def part_c(tok: Tokenizer) -> None:
    print("=" * 78)
    print("C. 统计：一个字符要花几个 token")
    print("=" * 78)
    raw = open(BIN, "rb").read()
    ids = np.frombuffer(raw, dtype="<u2")
    cuts = [int(i) for i in np.where(ids == EOS_ID)[0]]
    bounds = [0] + cuts
    for d, (s, e) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
        costs = char_costs(tok, ids, s, e)
        total_chars = sum(costs.values())
        piece = tok.decode([int(t) for t in ids[s:e]], skip_special_tokens=True)
        print(f"  doc{d}: {e - s:>2} 个 token -> {total_chars:>2} 个字符（含前导空格），"
              f"平均 {((e - s) / total_chars):.2f} token/字符")
        dist = "  ".join(f"{k}token×{v}字" for k, v in sorted(costs.items()))
        print(f"         分布: {dist}")
        print(f"         原文: {piece!r}")
    print()
    print("  对比：同样 48 个 UTF-8 字节")
    for label, text in (("中文", TEXT_ZH), ("英文", TEXT_EN)):
        n = len(tok.encode(text).ids)
        print(f"    {label}: {len(text.encode('utf-8')):>2} 字节 -> {n:>2} token -> {len(text):>2} 字符")


def main() -> None:
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    part_a(tok)
    part_b(tok)
    part_c(tok)


if __name__ == "__main__":
    main()
