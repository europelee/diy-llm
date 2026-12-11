"""演示：分词后到底往磁盘里存了什么。

用仓库自带的 BPE 分词器（coursework/assignment1-basics/bpe_tokenizer/tokenizer.json），
走和作业里完全一样的路径：encode -> 追加 EOS -> np.array(uint16) -> tofile。

运行： python demo/show_token_bin.py
"""

import os
import random
import sys

import numpy as np
from tokenizers import Tokenizer

# Windows 控制台默认 GBK，BPE 的字节级 token（如 'Ġ'）会编码失败，强制 utf-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER_PATH = os.path.join(REPO, "coursework", "assignment1-basics", "bpe_tokenizer", "tokenizer.json")
OUT_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiny_train.bin")

DOCS = [
    "我最近在读一本关于语言模型的书。",
    "Hello world, tokenizers turn text into integers.",
    "分词就是切分：把「语义单元」映射成编号 🚀",
]

SEP = "=" * 72


def hexdump(data: bytes, per_line: int = 16, max_bytes: int = 48) -> str:
    lines = []
    for off in range(0, min(len(data), max_bytes), per_line):
        chunk = data[off:off + per_line]
        hexpart = " ".join(f"{b:02x}" for b in chunk)
        asciipart = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"  {off:04x}  {hexpart:<{per_line * 3}} |{asciipart}|")
    return "\n".join(lines)


def main() -> None:
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    eos_id = tok.token_to_id("<|eos|>")

    print(SEP)
    print("0. 环境")
    print(SEP)
    print(f"  tokenizer.json 词表大小 : {tok.get_vocab_size()}  (max id = {tok.get_vocab_size() - 1})")
    print(f"  EOS token               : <|eos|> -> id {eos_id}")
    print(f"  uint16 上限             : 65535  → {'装得下' if tok.get_vocab_size() < 65536 else '装不下'}")

    # ---------- 1. 分词 ----------
    print()
    print(SEP)
    print("1. 每篇文档编码 + 追加 EOS")
    print(SEP)
    doc_ids = []
    for i, text in enumerate(DOCS, 1):
        ids = tok.encode(text).ids + [eos_id]
        doc_ids.append(ids)
        preview = ids if len(ids) <= 14 else ids[:14]
        tail = "" if len(ids) <= 14 else f" ...(+{len(ids) - 14})"
        print(f"  doc{i} {text[:22]!r}")
        print(f"       原文 UTF-8 {len(text.encode('utf-8')):>2} 字节 -> {len(ids):>2} 个 token ")
        print(f"       ids = {preview}{tail}   (末尾 {ids[-1]} 就是 EOS)")
        # 逐个 token 反解，看清一个 id 对应什么字节
        pieces = [tok.id_to_token(t) for t in ids[:-1]]
        shown = pieces if len(pieces) <= 14 else pieces[:14]
        print(f"       token 片段 = {shown!r}")

    all_ids = [t for ids in doc_ids for t in ids]

    # ---------- 2. 保存 ----------
    print()
    print(SEP)
    print("2. 落盘：np.array(uint16).tofile()")
    print(SEP)
    arr = np.array(all_ids, dtype=np.uint16)
    arr.tofile(OUT_BIN)
    n = len(all_ids)
    size = os.path.getsize(OUT_BIN)
    print(f"  token 总数 : {n}")
    print(f"  文件大小   : {size} 字节")
    print(f"  校验       : {n} x 2 字节/token = {n * 2} 字节  ->  {'一致' if size == n * 2 else '不一致!'}")
    print(f"  文件头     : 无（直接就是第 0 个 token 的低字节）")
    print("  前 48 字节:")
    print(hexdump(open(OUT_BIN, "rb").read()))

    # ---------- 3. 读回 ----------
    print()
    print(SEP)
    print("3. 读回：必须自己声明 dtype")
    print(SEP)
    back = np.fromfile(OUT_BIN, dtype=np.uint16)
    print(f"  np.fromfile(..., dtype=uint16) -> 长度 {len(back)}，与原 ids 完全相等: {np.array_equal(back, arr)}")

    # ---------- 4. 按 EOS 还原文档边界 ----------
    print()
    print(SEP)
    print("4. 没有 offset 表，靠 EOS 切文档")
    print(SEP)
    unk_id = tok.token_to_id("<|unk|>")
    cuts = np.where(back == eos_id)[0]
    start = 0
    for i, end in enumerate(cuts, 1):
        body = back[start:end].tolist()
        text = tok.decode(body, skip_special_tokens=True)
        n_unk = body.count(unk_id)
        print(f"  doc{i}  tokens[{start:>2}:{end:>2}] 共 {end - start:>2} 个  ->  {text!r}")
        print(f"        与原文逐字一致: {text == DOCS[i - 1]}   其中 <|unk|> 个数: {n_unk}")
        start = end + 1

    print()
    print("  为什么还原不回原文？这不是 bug，是分词链路的三个既有设计：")
    print(f"    1) add_prefix_space=true：每段前导空格被并进第一个 token（'Ġ'），decode 也就带出一个空格")
    print(f"    2) normalizer=NFKC：全角标点被归一化，'：' 存进去时已经变成 ':'")
    print(f"    3) 词表外的字节落到 <|unk|>（id {unk_id}）：本仓库 BPE 只在小语料上训练，罕见汉字直接丢失")
    print("  => 落盘的是「归一化 + 有损」的 ID 序列，原文不可逐字节恢复；EOS 是唯一还能依赖的结构信息。")

    # ---------- 5. dtype 陷阱 ----------
    print()
    print(SEP)
    print("5. 反面教材：用 32 位整数读同一个文件")
    print(SEP)
    wrong = np.fromfile(OUT_BIN, dtype=np.uint32)
    vocab = tok.get_vocab_size()
    legal = [int(v) % vocab for v in wrong[:40]]
    print(f"  长度变成 {len(wrong)}（少了一半，因为每个 32 位整数吞掉两个 uint16）")
    print(f"  前 6 个“token”: {wrong[:6].tolist()}")
    print(f"  前 6 个正确值  : {back[:6].tolist()}")
    print(f"  强行 decode    : {tok.decode(legal, skip_special_tokens=True)!r}")
    print("  程序不会报错 —— 训练时只是 loss 莫名其妙降不下去。")

    # ---------- 6. 训练时怎么用 ----------
    print()
    print(SEP)
    print("6. 训练时的取样（对齐 cs336_basics/data.py get_batch）")
    print(SEP)
    random.seed(0)
    ctx = 8
    i = random.randrange(len(back) - ctx)
    x = back[i:i + ctx]
    y = back[i + 1:i + 1 + ctx]
    print(f"  随机起点 i = {i}, context_length = {ctx}")
    print(f"  x = {x.tolist()}")
    print(f"  y = {y.tolist()}   (即 x 右移一位，预测下一个 token)")
    print(f"  x 的明文: {tok.decode(x.tolist(), skip_special_tokens=True)!r}")
    print(f"  y 的明文: {tok.decode(y.tolist(), skip_special_tokens=True)!r}")

    # ---------- 7. 体积换算 ----------
    print()
    print(SEP)
    print("7. 体积换算（uint16 = 2 字节/token）")
    print(SEP)
    for count, label in ((10**6, "1M"), (10**9, "1B"), (10**12, "1T")):
        mib = count * 2 / 1024 ** 2
        print(f"  {label:>2} tokens -> {mib:>10,.1f} MiB = {mib / 1024:>8,.2f} GiB")
    print(f"  本 demo: {n} tokens -> {size} 字节")


if __name__ == "__main__":
    main()
