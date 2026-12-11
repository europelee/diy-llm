"""生成《分词数据流说明》Word 文档：五个场景的输入输出 + bin 与词典的依赖关系。

用法：
    python demo/build_docx.py
    DOCX_OUT=其他路径.docx python demo/build_docx.py

模板说明：正常情况下 python-docx 自带 default.docx 即可；若运行时自带的模板是
私有容器格式（部分托管环境会这样），脚本会自动从 default-docx-template 目录
现打一个标准 docx 模板，失败则回退到 python-docx 默认模板。
"""

import os
import zipfile

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("DOCX_OUT") or os.path.join(HERE, "分词数据流说明.docx")
TPL = os.path.join(os.environ.get("TEMP", HERE), "dsh-docx-template.docx")


def resolve_template():
    """返回可用的 docx 模板路径；无法构造时返回 None（交给 python-docx 默认）。"""
    if os.path.exists(TPL):
        return TPL
    try:
        import docx as _docx

        src = os.path.join(os.path.dirname(_docx.__file__), "templates", "default-docx-template")
        if not os.path.isdir(src):
            return None
        with zipfile.ZipFile(TPL, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _dirs, files in os.walk(src):
                for name in files:
                    full = os.path.join(root, name)
                    zf.write(full, os.path.relpath(full, src).replace(os.sep, "/"))
        return TPL
    except Exception:
        return None


FONT = "Microsoft YaHei"
MONO = "Consolas"


def set_east_asian(target, name=FONT):
    """target 可以是 run、style 或它们的 lxml 元素。"""
    el = getattr(target, "_element", target)
    rpr = el.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)


def shade(cell, color="F2F2F2"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tc_pr.append(shd)


def add_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    hdr = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(10)
        set_east_asian(run)
        shade(hdr[i])
    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            run = p.add_run(text)
            run.font.size = Pt(10)
            set_east_asian(run)
    for r in table.rows:
        for i, w in enumerate(widths):
            r.cells[i].width = Cm(w)
    return table


def add_box(doc, lines):
    """等宽字体 + 浅灰底的代码块样式（用于流程图）。"""
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    cell.width = Cm(15.5)
    shade(cell, "F5F5F5")
    cell.text = ""
    p = cell.paragraphs[0]
    for i, line in enumerate(lines):
        run = p.add_run(line)
        run.font.name = MONO
        run.font.size = Pt(9)
        if i < len(lines) - 1:
            run.add_break()
    return table


def para(doc, text, bold_prefix=None, size=10.5):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.4
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
        r.font.size = Pt(size)
        set_east_asian(r)
    r2 = p.add_run(text)
    r2.font.size = Pt(size)
    set_east_asian(r2)
    return p


def bullet(doc, text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.35
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
        r.font.size = Pt(10.5)
        set_east_asian(r)
    r2 = p.add_run(text)
    r2.font.size = Pt(10.5)
    set_east_asian(r2)
    return p


def build() -> None:
    template = resolve_template()
    doc = Document(template) if template else Document()

    # 页面与默认样式
    sec = doc.sections[0]
    sec.page_width = Cm(21)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)
    sec.top_margin = Cm(2.4)
    sec.bottom_margin = Cm(2.4)

    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(10.5)
    set_east_asian(normal.element, FONT)
    normal.paragraph_format.line_spacing = 1.4

    for name, size, color in (("Heading 1", 15, "1F3864"), ("Heading 2", 12, "2E5496"), ("Heading 3", 11, "2E5496")):
        st = doc.styles[name]
        st.font.name = FONT
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor.from_string(color)
        set_east_asian(st.element)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = title.add_run("分词数据流说明")
    run.bold = True
    run.font.size = Pt(24)
    run.font.color.rgb = RGBColor.from_string("1F3864")
    set_east_asian(run)

    sub = doc.add_paragraph()
    run = sub.add_run("五个场景的输入输出 · bin 与词典的依赖关系")
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor.from_string("595959")
    set_east_asian(run)

    meta = doc.add_paragraph()
    run = meta.add_run("整理自近期讨论 ｜ 示例仓库 europelee/diy-llm ｜ 2026-12-10")
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor.from_string("808080")
    set_east_asian(run)

    # ---------- 0 结论 ----------
    doc.add_heading("一、三条结论", level=1)
    bullet(doc, "。语料提供内容，词典决定切法与编号，缺一不可。", "bin = f(语料, 词典)")
    bullet(doc, "：词典、bin、模型。任何一环版本不一致，都会静默出错。", "全流程的交接物只有三样")
    bullet(doc, "；训练环节只读 bin 里的整数，不使用词典。", "词典出现在生产与推理两端")

    # ---------- 1 五场景 ----------
    doc.add_heading("二、五个场景的输入与输出", level=1)
    para(doc, "下面每个场景都标注“喂进去什么、吐出来什么”，并给出同一段样例文本的具体数字。")

    doc.add_heading("2.1 总览", level=2)
    add_table(
        doc,
        ["场景", "输入", "输出"],
        [
            ["① 训练分词器", "语料文本 + 目标词表大小", "vocab + merges（或 tokenizer.json）"],
            ["② 批量分词语料", "语料文本 + vocab + merges", "train.bin / val.bin（两字节整数流）"],
            ["③ 训练模型", "train.bin + 两字节与结束符约定", "模型权重"],
            ["④ 线上推理", "用户文本 + tokenizer.json + 模型", "回复文本"],
            ["⑤ 质检回读", "bin 文件 + vocab 反向表", "还原文本 + 指标报表"],
        ],
        widths=[3.4, 6.0, 6.1],
    )

    doc.add_heading("2.2 场景①：训练分词器", level=2)
    para(doc, "几 GB 清洗后的纯文本，加上一个目标词表大小（例如 50257）。", "输入：")
    para(doc, "vocab.json 共 50257 条（token → id）；merges.json 共 50074 条（合并规则，顺序即优先级）。"
              "工程版把两者合并为一个 tokenizer.json，约 3.8 MB。", "输出：")
    para(doc, "这一步是“造词典”，所以输入里没有词典，输出里也没有任何模型数据。")

    doc.add_heading("2.3 场景②：批量分词语料", level=2)
    para(doc, "语料文本 ＋ vocab.json（查号） ＋ merges.json（合并）。", "输入：")
    para(doc, "train.bin，一串两字节整数，文档之间用结束符（id 4）分隔。", "输出：")
    para(doc, "以样例「分词器」为例：", "实际产出：")
    add_table(
        doc,
        ["环节", "结果"],
        [
            ["原文", "3 个字符 / 9 个 UTF-8 字节"],
            ["合并", "仅 1 条规则命中（rank 49109），其余相邻对无规则，立即停止"],
            ["token", "9 个：Ġ åĪ Ĩ è ¯ į å Ļ ¨"],
            ["id", "149, 49292, 156, 142, 111, 163, 139, 174, 105"],
            ["落盘", "9 × 2 字节 = 18 字节"],
        ],
        widths=[3.2, 12.3],
    )
    para(doc, "同样流程处理英文 Hello：6 个字符触发 5 次合并，压成 1 个 token（id 8431），仅占 2 字节。"
              "中文在此词表下不仅没有压缩，反而膨胀——这是成本结构的关键事实。")
    para(doc, "输出文件没有任何自描述信息，交接时必须补充三个约定：数值类型为两字节、"
              "文档间以 id 4 分隔、训练集与验证集各一个文件。", "注意：")

    doc.add_heading("2.4 场景③：训练模型", level=2)
    para(doc, "train.bin，以及三个约定：两字节、结束符 id 为 4、按窗口随机取样。", "输入：")
    para(doc, "模型权重文件。", "输出：")
    para(doc, "模型看到的世界只有整数序列，它不知道 149 代表空格，也不需要知道。"
              "因此换词典后无需改训练代码，但语料必须整批重新分词。", "关键点：")

    doc.add_heading("2.5 场景④：线上推理", level=2)
    para(doc, "用户消息（如「分词器是什么」）＋ tokenizer.json（一个文件包含全部配置）＋ 模型权重。", "输入：")
    para(doc, "模型的回复文本。", "输出：")
    add_table(
        doc,
        ["阶段", "输入", "输出"],
        [
            ["编码", "「分词器是什么」", "18 个整数 id"],
            ["模型", "18 个 id", "逐步生成新的 id"],
            ["解码", "新的 id", "自然语言回复"],
        ],
        widths=[2.6, 6.5, 6.4],
    )
    para(doc, "推理端三张表全部需要：规则表负责切分、正向表负责编号（编码），反向表负责还原（解码）。")
    para(doc, "流式输出时不能每拿到一个 id 就解码：汉字常被切成两三个 token，未凑齐的字节必须缓存，"
              "否则界面会出现替换符。合并与拼接的分工见第五节。")

    doc.add_heading("2.6 场景⑤：质检回读", level=2)
    para(doc, "任意 bin 文件 ＋ vocab 的反向表（id → 字符串）。", "输入：")
    para(doc, "还原出的文本，以及 token/字符比、未知符占比、特殊符号位置等指标。", "输出：")
    para(doc, "抽到 id 49290 → 反查得 ä¸Ģ → 还原字节 E4 B8 80 → 汉字「一」；"
              "抽到 id 1 → 是未知符，说明原文有字被丢弃。此环节不需要 merges。")

    # ---------- 2 流动 ----------
    doc.add_heading("三、数据如何在场景之间流动", level=1)
    add_box(doc, [
        "          语料 A",
        "            │  ① 学规则（统计高频相邻字节对）",
        "            ▼",
        "        词典（vocab + merges）",
        "            │",
        "  语料 B ───┴───► ② 查表切分 + 编号 ───► train.bin",
        "                                             │  ③ 训练",
        "                                             ▼",
        "                                          模型权重",
        "                                             │",
        "用户文本 ──④ 编码──► ids ──模型──► ids ──解码──► 回复文本",
    ])
    para(doc, "两条必须守住的边界：", "边界：")
    bullet(doc, "只对训练有意义。线上推理不读 bin，也不读语料，只读分词器文件与模型权重。", "bin 的输出")
    bullet(doc, "是两个独立资产：模型权重 ＋ 分词器文件。二者必须版本配套，单独替换任何一个都会让整条链路失效。", "推理的输入")

    # ---------- 3 澄清 ----------
    doc.add_heading("四、澄清：“仅凭语料生成 bin”并不成立", level=1)
    para(doc, "这是讨论中出现过的一处误读，也有流程图绘制不严谨的原因，此处逐条更正。")

    doc.add_heading("4.1 反证：删掉一条规则，id 立刻改变", level=2)
    add_table(
        doc,
        ["条件", "「一」的 token", "「一」的 id"],
        [
            ["保留规则 ä + ¸Ģ（rank 49107）", "2 个 token", "149, 49290"],
            ["删掉该规则", "3 个 token", "149, 138, 49285"],
        ],
        widths=[6.5, 4.5, 4.5],
    )
    para(doc, "语料一个字都没变，bin 的内容却完全不同。反过来说，bin 里的 49290 到底是哪个字，"
              "只有对照词典才能解释。所以没有词典，bin 只是一串无意义的整数。")

    doc.add_heading("4.2 两份语料、两种角色", level=2)
    add_table(
        doc,
        ["角色", "用途", "典型规模"],
        [
            ["语料 A：训练词表用", "统计哪些字节组合高频，学出 50074 条规则", "几 GB 至几十 GB"],
            ["语料 B：被分词的语料", "真正送入训练的内容", "可达 TB 级"],
        ],
        widths=[4.3, 7.2, 4.0],
    )
    para(doc, "两者可以是同一批（小项目常见，看起来就像“语料自己生成 bin”），也可以完全不同。"
              "大项目的通常做法是：先用一批通用语料训好词表，再用它处理各业务线的全部数据；"
              "后续新增数据直接复用同一份词表，不再重训。")

    doc.add_heading("4.3 唯一的例外：字节级编码", level=2)
    para(doc, "若完全不做合并，每个字节直接映射为一个 id（0–255），则词典固定为 256 项、无需学习，"
              "切分结果唯一且可逆。代价是序列极长，一句中文就要几十个 token。"
              "即便如此，它仍然存在一份隐式的固定词典，只是不需要训练而已。")

    doc.add_heading("4.4 更正后的依赖关系", level=2)
    add_table(
        doc,
        ["环节", "输入", "输出", "是否依赖词典"],
        [
            ["训练词表", "语料 A", "vocab + merges", "—（此步在造词典）"],
            ["分词落盘", "语料 B + 词典", "bin", "是"],
            ["训练模型", "bin", "模型权重", "否"],
            ["线上推理", "文本 + 词典 + 模型", "文本", "是"],
        ],
        widths=[3.4, 5.4, 3.9, 3.8],
    )
    para(doc, "准确的表述是：词典出现在生产端与推理端，在训练环节缺席；而不是“bin 只由语料生成”。")

    # ---------- 4 解码 ----------
    doc.add_heading("五、编码与解码：合并与拼接的分工", level=1)
    para(doc, "一个常见误解是：解码时也要“把 token 合并起来”，因此关心合并何时结束。"
              "实际上解码阶段没有任何合并，只有拼接；合并是编码独有的动作，在编码结束那一刻就已经终止。")

    doc.add_heading("5.1 三个动作，别混在一起", level=2)
    add_table(
        doc,
        ["动作", "发生在", "是否循环", "结束条件"],
        [
            ["合并 merge", "编码", "是，反复寻找 rank 最小的相邻对", "候选对为空（没有任何规则命中）"],
            ["拼接 concat", "解码", "否，线性扫一遍", "无中途条件，序列多长就拼多长"],
            ["组字 UTF-8", "解码", "按字节首部判定长度", "凑够 1–4 字节输出一个字"],
        ],
        widths=[3.2, 2.4, 6.2, 3.7],
    )
    para(doc, "关键点：token 的边界是词典里写死的。id 49292 永远代表字节 E5 88，"
              "解码器不再判断这两个字节“该不该在一起”；编码时做的那些决策早已固化在 vocab 里。")

    doc.add_heading("5.2 走一遍真实数据", level=2)
    add_table(
        doc,
        ["id", "片段", "字节"],
        [
            ["149", "Ġ", "20"],
            ["49292", "åĪ", "E5 88"],
            ["156", "Ĩ", "86"],
        ],
        widths=[3.0, 4.0, 8.5],
    )
    para(doc, "拼接结果为 20 E5 88 86，还原成“空格 + 分”。E5 88 与 86 在字节层属于同一个汉字，"
              "在 token 层却是两个 token——解码器不关心这件事，只按顺序接字节，再交给 UTF-8 判断是否凑成一个字。")

    doc.add_heading("5.3 解码侧的“停”指什么", level=2)
    bullet(doc, "序列结束即停，没有中途终止条件，不会因为“不合规则”而停。", "拼接的停：")
    bullet(doc, "输出结束符（id 4）、达到长度上限、命中停止词、请求超时。", "生成的停：")
    bullet(doc, "字节凑够一个完整字符就输出；未凑齐的缓存到下一批，否则会出现替换符。", "输出的停：")

    doc.add_heading("5.4 推论：解码不做校验", level=2)
    para(doc, "拼接是无条件、无校验的，所以任何 id 序列都能“解码”出字符：用错数值类型读出的假 id、"
              "被截断的序列、损坏的模型输出，都会显示成乱码，而程序不会报错。")
    para(doc, "这也划出了校验的分界线：编码有规则可查，出错表现为切分结果不同；解码无规则可查，出错只表现为乱码。"
              "因此校验应当前置到编码侧和数据落盘处。")

    doc.add_heading("5.5 小结", level=2)
    para(doc, "合并只发生在编码，反复进行直到没有规则可用为止；解码只是纯拼接——按 id 取字节、"
              "接起来、凑够字就输出，一路拼到序列结束。")

    # ---------- 5 交接清单 ----------
    doc.add_heading("六、交接清单", level=1)
    add_table(
        doc,
        ["交付物", "必须写清的内容"],
        [
            ["分词器", "tokenizer.json ＋ 版本号；与模型权重绑定"],
            ["训练数据", "数值类型（两字节）、结束符 id、训练/验证划分方式"],
            ["模型", "训练时所用的分词器版本"],
        ],
        widths=[3.6, 11.9],
    )

    doc.add_heading("附录：本说明引用的关键数字", level=1)
    add_table(
        doc,
        ["指标", "数值"],
        [
            ["词表大小 / 合并规则条数", "50257 / 50074"],
            ["样例「分词器」", "3 字符 → 9 token → 18 字节"],
            ["样例 Hello", "6 字符 → 1 token → 2 字节"],
            ["中文消耗", "约 2.47 token / 字符"],
            ["英文消耗", "约 0.27 token / 字符"],
            ["结束符 id", "4"],
        ],
        widths=[7.0, 8.5],
    )

    doc.core_properties.title = "分词数据流说明"
    doc.core_properties.subject = "五个场景的输入输出与 bin—词典依赖关系"
    doc.core_properties.author = "diy-llm 讨论整理"

    doc.save(OUT)
    print("saved:", OUT)

    # 落盘后立刻自检（DSH 会在若干秒后把 .docx 封装成受保护容器，需抢占这个窗口）
    from docx import Document as Reopen
    check = Reopen(OUT)
    heads = [p.text for p in check.paragraphs if p.style.name.startswith("Heading") and p.text.strip()]
    body = "\n".join(p.text for p in check.paragraphs)
    body += "\n".join(c.text for t in check.tables for r in t.rows for c in r.cells)
    must = ["一、三条结论", "二、五个场景的输入与输出", "四、澄清", "五、编码与解码", "六、交接清单",
            "bin = f(语料, 词典)", "49285", "拼接 concat", "解码不做校验"]
    missing = [m for m in must if m not in body]
    print(f"自检: 标题 {len(heads)} 个, 表格 {len(check.tables)} 个, 缺失 {missing or '无'}")
    if missing:
        raise SystemExit("文档内容缺失，构建失败")


if __name__ == "__main__":
    build()
