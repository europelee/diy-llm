"""拆开 tokenizer.json：vocab 与 merges 的真实格式。"""

import base64
import json
import os
import sys
from collections import OrderedDict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PATH = os.path.join(REPO, "coursework", "assignment1-basics", "bpe_tokenizer", "tokenizer.json")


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


def to_bytes(token: str) -> bytes:
    return bytes(U2B[ch] for ch in token)


def main() -> None:
    j = json.load(open(PATH, encoding="utf-8"), object_pairs_hook=OrderedDict)

    print("=" * 76)
    print("1. tokenizer.json 顶层结构")
    print("=" * 76)
    for k, v in j.items():
        desc = type(v).__name__
        if isinstance(v, dict):
            desc += f"({', '.join(list(v.keys())[:6])})"
        elif isinstance(v, list):
            desc += f"[{len(v)} 项]"
        print(f"  {k:<16} {desc}")

    model = j["model"]
    print()
    print("2. model 段")
    print(f"  model.type      = {model['type']}")
    print(f"  model.unk_token = {model.get('unk_token')!r}")
    print(f"  model.vocab     = {len(model['vocab'])} 条 (str -> int)")
    print(f"  model.merges    = {len(model['merges'])} 条")

    vocab = model["vocab"]
    print()
    print("=" * 76)
    print("3. vocab 长什么样（token 字符串 -> id）")
    print("=" * 76)
    print(f"  {'id':>6}  {'token':<12} {'字节':<14} 说明")
    samples = ["!", "#", "e", "t", "Ġ", "Ġt", "Ġthe", "æ", "Ī", "ĳ", "ä¸Ģ", "ãĢĤ"]
    for tok in samples:
        tid = vocab.get(tok)
        if tid is None:
            continue
        b = to_bytes(tok)
        note = ""
        if tok.startswith("Ġ"):
            note = "Ġ = 空格前缀（byte-level）"
        elif len(b) == 3:
            note = f"三字节合并 -> {b.decode('utf-8', 'replace')!r}"
        print(f"  {tid:>6}  {tok!r:<12} {b.hex(' ').upper():<14} {note}")

    print()
    print("  前 8 条原样（注意 id 从 0 开始连续）:")
    items = list(vocab.items())[:8]
    for tok, tid in items:
        print(f"    {tok!r:<12} : {tid}")
    print("  ...")
    print("  末尾 4 条:")
    for tok, tid in list(vocab.items())[-4:]:
        print(f"    {tok!r:<12} : {tid}")

    print()
    print("  特殊 token（在 added_tokens 里，不在 vocab 里）:")
    for t in j["added_tokens"]:
        print(f"    id={t['id']:<2} content={t['content']!r:<12} single_word={t['single_word']} "
              f"lstrip={t['lstrip']} rstrip={t['rstrip']} special={t['special']}")

    # ---------- merges ----------
    merges = model["merges"]
    print()
    print("=" * 76)
    print("4. merges 长什么样（有序数组，顺序 = 优先级）")
    print("=" * 76)
    print(f"  第 0 条（优先级最高）: {merges[0]!r}")
    print(f"  第 1 条              : {merges[1]!r}")
    print(f"  第 2 条              : {merges[2]!r}")
    print(f"  ...")
    print(f"  最后 1 条（优先级最低）: {merges[-1]!r}")

    def find_merge(result_token: str):
        """找出哪条 merge 规则产出了 result_token。"""
        for rank, pair in enumerate(merges):
            a, b = pair
            if a + b == result_token:
                return rank, a, b
        return None

    print()
    print("  反查：某几个 token 是哪条规则合并出来的")
    for target in ["ĠHello", "ä¸Ģ", "ãĢĤ"]:
        hit = find_merge(target)
        if not hit:
            print(f"    {target!r:<10} 不在 merges 里（可能是初始字节或不通过 merge 得到）")
            continue
        rank, a, b = hit
        print(f"    {target!r:<10} = {a!r} + {b!r}   rank={rank:<5} "
              f"字节 {to_bytes(a).hex(' ').upper()} + {to_bytes(b).hex(' ').upper()} "
              f"= {to_bytes(target).hex(' ').upper()}")

    print()
    print("  同一条规则在 vocab 里的落点（merge 结果必须在 vocab 里）:")
    for target in ["ĠHello", "ä¸Ģ"]:
        print(f"    {target!r:<10} -> vocab[{vocab[target]}]  字节 {to_bytes(target).hex(' ').upper()}")

    # ---------- 手写版的 base64 格式 ----------
    print()
    print("=" * 76)
    print("5. 教程手写版（chapter2）是两张 JSON 表，merges 用 base64")
    print("=" * 76)
    print("  为什么要 base64：合并单元是【字节】，可能是半个汉字，不是合法 UTF-8，")
    print("  直接塞进 JSON 字符串会坏掉，所以先 base64。")
    print()
    print(f"  {'原始字节':<14} {'latin-1 字符':<14} {'base64':<12} 说明")
    demo = [(b"\xe6", "半个'我'"), (b"\x88", "半个'我'"), (b"\x91", "半个'我'"),
            (b"\xe4\xb8\x80", "'一' 完整"), (b"\x20", "空格")]
    for b, note in demo:
        print(f"  {b.hex(' ').upper():<14} {b.decode('latin-1')!r:<14} "
              f"{base64.b64encode(b).decode():<12} {note}")
    print()
    print("  所以 chapter2 的 merges.json 长这样（数组即优先级）:")
    sample = [("æ", "\x88"), ("ä¸", "\x80")]   # 全是 latin-1 可表示的字节字符
    out = [[base64.b64encode(a.encode("latin-1")).decode(),
            base64.b64encode(b.encode("latin-1")).decode()] for a, b in sample]
    print("   " + json.dumps(out, indent=2).replace("\n", "\n   "))
    print()
    print("  单个汉字 '一'(E4 B8 80) 的来龙去脉：")
    print("    初始: 3 个字节 token  'ä'(E4)  '¸'(B8)  '\\x80'(80)")
    print("    规则1: ('ä','¸') -> 'ä¸'     本条规则生成 2 字节 token")
    print("    规则2: ('ä¸','\\x80') -> 'ä¸\\x80' 再合成 1 个 token = '一'")
    print("    vocab 里只登记结果，merges 里登记【怎么来的】+ 先后顺序。")


if __name__ == "__main__":
    main()
