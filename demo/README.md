# demo：分词与数据流验证脚本

配合仓库「分词器」「MoE」相关章节使用，用来把文字结论跑成可核对的数字。

## 脚本一览

| 脚本 | 演示内容 | 依赖 |
|---|---|---|
| `show_token_bin.py` | 分词 → 追加 EOS → `uint16` 落盘 → 读回验证，含六段完整输出 | `tokenizers` `numpy` |
| `dump_table.py` | 逐 token 摊开：偏移 / 原始字节 / `uint16` 小端值 / 片段 / 还原字节 | `tokenizers` `numpy` |
| `token_char_align.py` | 文本 ↔ token 的字符对齐：offsets、增量 UTF-8 解码、每字符消耗 token 数 | `tokenizers` `numpy` |
| `merge_stop.py` | 手工实现 BPE 编码并与库对拍，展示合并的终止条件（候选对为空） | `tokenizers` |
| `inspect_vocab_merges.py` | 拆解 `tokenizer.json`：vocab/merges 的真实格式、合并链、base64 手写版 | `tokenizers` |
| `build_docx.py` | 生成《分词数据流说明》Word 文档 | `python-docx` |

## 运行

```bash
# 需要 python-docx 之外的库：pip install tokenizers numpy
python demo/show_token_bin.py
python demo/dump_table.py
python demo/token_char_align.py
python demo/merge_stop.py
python demo/inspect_vocab_merges.py
python demo/build_docx.py
```

## 数据

- `tiny_train.bin`：由 `show_token_bin.py` 生成的示例数据（113 个 token / 226 字节），
  `dump_table.py` 与 `merge_stop.py` 会读取它。
- 所有脚本默认使用仓库内自带的 `coursework/assignment1-basics/bpe_tokenizer/tokenizer.json`
  （词表 50257，EOS = `<|eos|>`，id 4）。

## 说明

- `分词数据流说明.docx` 是 `build_docx.py` 的产物，属生成文件，未纳入版本管理；
  同内容的 Markdown 版本见 `分词数据流说明.md`。
- 文中出现的字节级 token 字符串（如 `Ġ`、`ä¸Ģ`）是 GPT-2 byte-level 映射后的显示形式，
  不是原始字符。
