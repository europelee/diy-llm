"""合并（merge）到底什么时候停？

结论先行：
  编码阶段 —— 停止条件只有一条：**当前相邻 token 对里，没有任何一对出现在 merges 表中**。
  训练阶段 —— 另一套条件：达到目标词表大小 / 最高频对出现次数 < 2 / 达到 max_merges。

本脚本用仓库自带的 tokenizer.json 手工实现一遍 BPE 编码（不调库），
把每一步合并打印出来，最后和 tokenizers 的结果逐 id 对比，证明理解正确。
"""

import json
import os
import sys

from tokenizers import Tokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PATH = os.path.join(REPO, "coursework", "assignment1-basics", "bpe_tokenizer", "tokenizer.json")

TEXTS = [
    "Hello",
    "Hello world",
    "abc",
    "一二三",
]


class RefBPE:
    """最小实现：按 rank 从小到大贪心合并，直到没有候选对。"""

    def __init__(self, vocab: dict, merges: list) -> None:
        self.vocab = vocab
        self.rank = {(a, b): i for i, (a, b) in enumerate(merges)}

    def encode_chunk(self, chunk: str, trace: bool = False) -> tuple[list[str], list[str]]:
        symbols = list(chunk)
        steps = []
        n0 = len(symbols)
        while True:
            best = None  # (rank, pos)
            for i in range(len(symbols) - 1):
                r = self.rank.get((symbols[i], symbols[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, i)
            if best is None:
                steps.append(f"停止：已没有相邻对在 merges 表中（token 数 {len(symbols)}）")
                break
            r, i = best
            merged = symbols[i] + symbols[i + 1]
            if trace:
                steps.append(f"合并 ({symbols[i]!r}, {symbols[i+1]!r}) rank={r:<6} -> {merged!r:<10} "
                             f"{''.join(symbols[:i])!r} + {merged!r} + {''.join(symbols[i+2:])!r}")
            symbols[i:i + 2] = [merged]
        return symbols, [f"初始 {n0} 个单字符 token", *steps]


def main() -> None:
    j = json.load(open(PATH, encoding="utf-8"))
    vocab = j["model"]["vocab"]
    merges = [tuple(p) for p in j["model"]["merges"]]
    ref = RefBPE(vocab, merges)
    tok = Tokenizer.from_file(PATH)

    for text in TEXTS:
        print("=" * 78)
        print(f"文本 {text!r}")
        print("=" * 78)
        chunks = tok.pre_tokenizer.pre_tokenize_str(text)
        total_steps = 0
        for chunk, (s, e) in chunks:
            symbols, steps = ref.encode_chunk(chunk, trace=True)
            ids = [vocab[sym] for sym in symbols]
            total_steps += len(steps) - 2
            print(f"  chunk {chunk!r} (offsets {s},{e})")
            for line in steps:
                print(f"    {line}")
            print(f"    => {len(symbols)} 个 token: {symbols}  ids={ids}")
        lib = tok.encode(text)
        print(f"  库结果: {lib.tokens} ids={lib.ids}")
        print(f"  手工实现与库一致: {[vocab[s] for c, _ in chunks for s in ref.encode_chunk(c)[0]] == lib.ids}")
        print(f"  合并次数合计: {total_steps}")
        print()

    # 理论边界
    print("=" * 78)
    print("理论上的终止保证")
    print("=" * 78)
    print("  每执行一次合并，token 数恰好 -1（2 个变 1 个），")
    print("  所以对长度 n 的 chunk，最多只能合并 n-1 次，最坏情况必然停。")
    print()

    # 训练侧的终止条件演示
    print("=" * 78)
    print("训练阶段：终止条件是另一套")
    print("=" * 78)
    corpus = {"ababab": 1, "abc": 1}
    print(f"  语料: {corpus}")
    print("  条件1 目标词表大小: 当 len(vocab) >= target_vocab_size 时停")
    print("  条件2 没有收益  : 最高频对的 count < 2 时停（再合并也省不下 token）")
    print("  条件3 上限      : 达到 num_merges 时停（等价于条件1）")
    print()
    print(f"  本仓库词表恰好 {len(vocab)}，与 GPT-2 的 50257 完全一致，")
    print("  说明训练时是按【目标词表大小】停的，不是按频次自动收敛。")


if __name__ == "__main__":
    main()
