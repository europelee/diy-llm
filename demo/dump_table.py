"""把 tiny_train.bin 逐 token 摊开：偏移 -> 原始字节 -> uint16 小端 -> token id -> 片段。

回答一个误会：文件里并没有“149”这三个 ASCII 字符，
149 是把 `95 00` 两个字节按小端序当成 16 位无符号整数解释出来的结果。
"""

import os
import sys

import numpy as np
from tokenizers import Tokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TOKENIZER_PATH = os.path.join(REPO, "coursework", "assignment1-basics", "bpe_tokenizer", "tokenizer.json")
BIN = os.path.join(HERE, "tiny_train.bin")

EOS_ID = 4


def build_unicode_table() -> dict:
    """GPT-2 byte-level BPE 的字节 -> 字符 映射（tokenizers 里的 ByteLevel 用的就是它）。"""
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


B2U = build_unicode_table()
U2B = {v: k for k, v in B2U.items()}


def token_to_bytes(piece: str) -> bytes:
    return bytes(U2B[ch] for ch in piece)


def show(b: bytes) -> str:
    try:
        return repr(b.decode("utf-8"))
    except UnicodeDecodeError:
        return "(半个字符)"


def main() -> None:
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    raw = open(BIN, "rb").read()
    ids = np.frombuffer(raw, dtype="<u2")

    print(f"文件 {os.path.basename(BIN)}: {len(raw)} 字节, {len(ids)} 个 uint16")
    print()

    # 先证明：字节 == id 的小端表示
    print("== 证明 1：这两个字节就是那个整数（小端）==")
    for i in (0, 1, 16):
        b = raw[2 * i:2 * i + 2]
        le = int.from_bytes(b, "little")
        print(f"  token[{i:>3}]  offset 0x{2 * i:04x}  bytes {b.hex(' ').upper():<5} "
              f"-> int.from_bytes('little') = {le:>6}  == ids[{i}] {int(ids[i]):>6} ? {le == int(ids[i])}")
    print()

    print("== 证明 2：把 ids 原样写回去，得到的字节和磁盘文件完全相同 ==")
    print(f"  ids.astype('<u2').tobytes() == raw : {ids.astype('<u2').tobytes() == raw}")
    print()

    print("== 完整对照表（前 24 个 token）==")
    print(f"  {'idx':>4} {'offset':>7} {'bytes':<5} {'uint16':>6}  {'piece':<10} {'-> 还原字节':<12} 字符")
    for i in range(min(24, len(ids))):
        b = raw[2 * i:2 * i + 2]
        tid = int(ids[i])
        piece = tok.id_to_token(tid)
        pb = token_to_bytes(piece) if tid != EOS_ID else b""
        note = "  <-- EOS" if tid == EOS_ID else ""
        print(f"  {i:>4} 0x{2 * i:04x} {b.hex(' ').upper():<5} {tid:>6}  {piece!r:<10} "
              f"{pb.hex(' ').upper():<12} {show(pb)}{note}")
    print()

    print("== EOS 所在位置 ==")
    eos_idx = [i for i, t in enumerate(ids) if int(t) == EOS_ID]
    for i in eos_idx:
        print(f"  token[{i:>3}]  offset 0x{2 * i:04x}  bytes {raw[2 * i:2 * i + 2].hex(' ').upper()}  -> id {EOS_ID}")
    print()

    print("== doc1 的完整 id 序列（45 个，最后一个 4 是 EOS）==")
    doc1 = [int(t) for t in ids[:45]]
    for start in range(0, len(doc1), 15):
        print("  " + ", ".join(f"{v}" for v in doc1[start:start + 15]))
    print()

    print("== 同一个 token 的四种“样子” ==")
    print(f"  {'id':>6}  {'文件里':<6} {'token 字符串':<10} {'还原字节':<10} {'解码':<8} 说明")
    explain = {
        149: "byte-level 的 'Ġ' 就是 0x20 空格",
        8431: "整个 ' Hello' 被合并成一个 token",
        49290: "'一' 的三个字节被合并",
        4: "特殊 token，不占任何原文字节",
    }
    for tid in (149, 8431, 49290, 4):
        piece = tok.id_to_token(tid)
        file_bytes = tid.to_bytes(2, "little").hex(" ").upper()
        pb = token_to_bytes(piece) if tid != EOS_ID else b""
        print(f"  {tid:>6}  {file_bytes:<6} {piece!r:<10} {pb.hex(' ').upper():<10} "
              f"{show(pb):<8} {explain.get(tid, '')}")


if __name__ == "__main__":
    main()
