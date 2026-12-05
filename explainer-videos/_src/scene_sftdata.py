import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np

# =====================================================================================
#  SFT 数据怎么喂进模型：chat template · 多模态占位符 · labels 与 loss mask · padding · packing
#  Facts checked against Qwen2.5-Omni-7B / Qwen3-Omni-30B-A3B tokenizer + config files and
#  transformers 5.x source (processing_qwen2_5_omni, modeling masked_scatter, ForCausalLMLoss,
#  DataCollatorWithFlattening, masking_utils packed sequences).
# =====================================================================================

CODE = "Noto Sans Mono CJK SC"
SPC = PURPLE          # special tokens
AUD = VC              # audio
IMGC = CYAN           # image
USR = QC              # user text
ANS = OC              # assistant answer
SYS = XC              # system text

# ---------------------------------------------------------------- checked numbers
ID = {"<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645, "<|AUDIO|>": 151646,
      "<|audio_bos|>": 151647, "<|audio_eos|>": 151648, "<|vision_bos|>": 151652, "<|vision_eos|>": 151653,
      "<|IMAGE|>": 151655, "<|VIDEO|>": 151656}
HIDDEN = 3584


def audio_tokens_25(n_frames):                 # Qwen2.5-Omni processor formula
    x = (n_frames - 1) // 2 + 1
    return x, (x - 2) // 2 + 1


SEC = 2
FRAMES = 100 * SEC
A1, A2 = audio_tokens_25(FRAMES)
assert (FRAMES, A1, A2) == (200, 100, 50) and A2 / SEC == 25
assert audio_tokens_25(3000)[1] == 750          # 30 s


def audio_tokens_3(n_frames, n_window=50):     # Qwen3-Omni formula
    cl = n_window * 2
    lv = n_frames % cl
    f = (lv - 1) // 2 + 1
    return ((f - 1) // 2 + 1 - 1) // 2 + 1 + (n_frames // cl) * 13


assert audio_tokens_3(100) == 13 and audio_tokens_3(200) == 26
IMG = 224; PATCH = 14; MERGE = 2
GRID = IMG // PATCH
assert GRID == 16 and GRID * GRID == 256 and (GRID // MERGE) ** 2 == 64 and PATCH * MERGE == 28
assert 16 * 2 == 32                              # Qwen3-Omni: patch 16, merge 2

# loss example: 5 labelled positions
PROBS = [0.62, 0.35, 0.81, 0.47, 0.90]
NLL = [-np.log(p) for p in PROBS]
LOSS = sum(NLL) / len(NLL)
assert [f"{x:.2f}" for x in NLL] == ["0.48", "1.05", "0.21", "0.76", "0.11"]
assert f"{sum(NLL):.2f}" == "2.60" and f"{LOSS:.2f}" == "0.52"

# padding / packing toy batch
LENS = [9, 6, 4]
L_MAX = max(LENS)
assert L_MAX * 3 == 27 and sum(LENS) == 19 and 27 - 19 == 8 and round(8 / 27 * 100) == 30
CU = [0, 9, 15, 19]
assert CU == list(np.cumsum([0] + LENS))

# ---------------------------------------------------------------- narration registry
REG = {}
SAYFIX = {"labels": "label", "endoftext": "end of text", "seqlens": "seq lens"}
_OK = re.compile(r"^[一-鿿A-Za-z0-9，。；：、！？“”‘’「」 ]+$")


def N(*chunks):
    """chunks: (zh, en) or (zh, en, say). Returns the caption text used by self.say."""
    cs = []
    for c in chunks:
        zh, en = c[0], c[1]
        say = c[2] if len(c) > 2 else zh
        for k, v in SAYFIX.items():
            say = say.replace(k, v)
        assert _OK.match(say), f"say needs rewriting: {say}"
        assert len(en) <= 90 and not re.search(r"[一-鿿]", en), en
        cs.append({"zh": zh, "en": en, "say": say})
    key = "".join(c["zh"] for c in cs)
    REG[key] = cs
    return key


# ---------------------------------------------------------------- drawing helpers
def lab(text, size=26, color=INK, **kw):
    assert size >= 20, text
    return T(text, size=size, color=color, **kw)


def code(text, size=22, color=INK):
    t = Text(text, font=CODE, font_size=size, color=color)
    t.src = text
    return t


def seg(t, s, occ=0):
    """submobjects of code-Text t that spell substring s (Text drops whitespace glyphs)"""
    i = -1
    for _ in range(occ + 1):
        i = t.src.index(s, i + 1)
    a = len("".join(t.src[:i].split()))
    return t[a:a + len("".join(s.split()))]


def pill(text, color, size=20, h=0.46, pad=0.12, fo=0.22, mono=True, w=None):
    t = (M(text, size=size, color=INK) if mono else T(text, size=size, color=INK))
    ww = max(w or 0, t.width + 2 * pad)
    r = RoundedRectangle(corner_radius=0.09, width=ww, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    t.move_to(r)
    return VGroup(r, t)


def plain(text, color=INK, size=24):
    """a piece of ordinary text in a template line (no box)"""
    return T(text, size=size, color=color)


def nl(color=MUTED):
    return M("↵", size=22, color=color)


def line_of(*parts, buff=0.1):
    return VGroup(*parts).arrange(RIGHT, buff=buff)


def card(head, lines, color, size=26, width=12.0):
    h = T(head, size=28, color=color, weight=BOLD)
    body = [T(l, size=size, color=INK) for l in lines]
    g = VGroup(h, *body).arrange(DOWN, buff=0.24, aligned_edge=LEFT)
    if g.width > width:
        g.scale_to_fit_width(width)
    fr = SurroundingRectangle(g, color=color, buff=0.32, corner_radius=0.12, stroke_width=2.5)
    fr.set_fill(PANEL, opacity=0.97)
    return VGroup(fr, g)


def interview(*lines):
    return card("面试这样说", list(lines), OC).move_to([0, 0.3, 0])


def sq(w, h, color, fo=0.85, sw=0, stroke=None):
    return Rectangle(width=w, height=h, fill_color=color, fill_opacity=fo,
                     stroke_width=sw, stroke_color=stroke or color)


def vec_bar(color, h=1.5, w=0.16, seed=0, n=8):
    """a tall thin vector drawn as n shaded segments"""
    rng = np.random.default_rng(seed)
    segs = VGroup(*[sq(w, h / n, heat(color, v, 0, 1), fo=1) for v in rng.uniform(0.25, 1.0, n)])
    segs.arrange(DOWN, buff=0)
    return segs


def wave(x0, x1, y, amp, color, seed=3, n=240):
    rng = np.random.default_rng(seed)
    xs = np.linspace(x0, x1, n)
    env = 0.25 + 0.75 * np.abs(np.sin(np.linspace(0, 3.3 * np.pi, n))) * rng.uniform(0.5, 1.0, n)
    ys = y + amp * env * np.sin(np.linspace(0, 70 * np.pi, n))
    return VMobject(stroke_color=color, stroke_width=2.2).set_points_as_corners(
        [np.array([a, b, 0]) for a, b in zip(xs, ys)])


# role-coloured cell for the long-sequence views
def tcell(label, color, w=0.5, h=0.5, size=20, fo=0.28, mono=True, text_color=INK):
    r = RoundedRectangle(corner_radius=0.07, width=w, height=h, stroke_color=color, stroke_width=1.8,
                         fill_color=color, fill_opacity=fo)
    if label == "":
        return VGroup(r)
    t = (M(label, size=size, color=text_color) if mono else T(label, size=size, color=text_color))
    if t.width > w * 0.9:
        t.scale_to_fit_width(w * 0.9)
    return VGroup(r, t.move_to(r))


class SFTData(Explainer):

    def tear_down(self):
        super().tear_down()
        if os.environ.get("NARR_MODE") == "collect" and os.environ.get("REG_OUT"):
            json.dump(REG, open(os.environ["REG_OUT"], "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def construct(self):
        only = os.environ.get("SFT_ONLY")
        pick = set(only.split(",")) if only else None
        if pick is None or "title" in pick:
            self.title_card(*self._title_args())
        secs = [self.s_overview, self.s_template, self.s_placeholder, self.s_labels, self.s_padding,
                self.s_packing, self.s_journey]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                t_s = self.renderer.time
                fn()
                self.wipe()
                print(f"SECTION_TIME {i} {self.renderer.time - t_s:.1f}")
        if pick is not None and "end" not in pick:
            return
        pts = [
            "对话模板把多轮对话铺成一行字，训练和推理必须用同一个",
            "图片和音频先占位，再按编码器输出的个数展开",
            "前向时编码器的向量按顺序填进占位符的位置",
            "labels 里非回答的位置设成 -100，不算损失但照样能被看见",
            "padding 靠 attention_mask 遮住，packing 要切断跨样本注意力",
        ]
        N(("记住这几点", "Remember these", "记住这几点"))
        N(("对话模板把多轮对话铺成一行字，训练和推理必须用同一个",
           "A chat template lays a conversation out as one line; train and infer with the same one."))
        N(("图片和音频先占位，再按编码器输出的个数展开",
           "Images and audio get a placeholder, expanded to the encoder's output count."))
        N(("前向时编码器的向量按顺序填进占位符的位置",
           "In the forward pass, encoder vectors fill the placeholder slots in order."))
        N(("labels 里非回答的位置设成 -100，不算损失但照样能被看见",
           "Label non-answer positions -100: no loss, but still visible as context.",
           "labels 里非回答的位置设成负一百，不算损失，但照样能被看见"))
        N(("padding 靠 attention_mask 遮住，packing 要切断跨样本注意力",
           "Padding is hidden by attention_mask; packing must block attention across samples.",
           "padding 靠 attention mask 遮住，packing 要切断跨样本注意力"))
        self.end_card(pts)

    def _title_args(self):
        t, s = "SFT 数据怎么喂进模型", "chat template · 多模态占位符 · loss mask · padding · packing"
        REG[t + "｜" + s] = [
            {"zh": "SFT 数据怎么喂进模型", "en": "How SFT data gets fed into a model", "say": "SFT 数据怎么喂进模型"},
            {"zh": "模板、占位符、loss mask、padding 和 packing",
             "en": "Templates, placeholders, loss masks, padding and packing",
             "say": "对话模板，占位符，loss mask，padding 和 packing"}]
        return t, s

    # ================================================================ 1  overview
    def s_overview(self):
        self.section("全貌：从一条对话到一串整数", "1")
        js = VGroup(
            code('[{"role": "user",'),
            code('  "content": "用一句话介绍北京。"},'),
            code(' {"role": "assistant",'),
            code('  "content": "北京是中国的首都。"}]'),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        seg(js[0], '"user"').set_color(USR); seg(js[2], '"assistant"').set_color(ANS)
        jbox = SurroundingRectangle(js, color=LINE, buff=0.3, corner_radius=0.12, stroke_width=2).set_fill(PANEL, 0.9)
        jg = VGroup(jbox, js).move_to([-3.4, 0.9, 0])
        jt = lab("一条训练样本", 26, INK2).next_to(jg, UP, buff=0.2)
        self.say(N(("微调一个模型，你手里的数据大多长这样：",
                    "When you fine-tune a model, your data mostly looks like this:")),
                 FadeIn(jg, shift=UP * 0.2), FadeIn(jt))
        self.say(N(("一条条对话，每句话都标着是谁说的。", "conversations, each line tagged with who said it.")),
                 Indicate(seg(js[0], '"user"'), color=USR), Indicate(seg(js[2], '"assistant"'), color=ANS), run_time=1.6)

        ids = VGroup(*[tcell(s, QC, w=0.62, h=0.5, size=20) for s in ["?"] * 8]).arrange(RIGHT, buff=0.06)
        ids.move_to([3.4, 0.9, 0])
        it = lab("模型能吃的东西", 26, INK2).next_to(ids, UP, buff=0.35)
        self.say(N(("可模型的输入只有一种东西：一串整数。", "But a model takes only one kind of input: a row of integers.")),
                 FadeIn(ids, lag_ratio=0.1), FadeIn(it))
        q = lab("？", 60, OC).move_to([0, 0.9, 0])
        a = arrow([-0.75, 0.9, 0], [0.75, 0.9, 0], color=OC, sw=5)
        self.say(N(("从对话到整数，中间到底发生了什么？", "What happens between the conversation and the integers?")),
                 GrowArrow(a), FadeIn(q, scale=0.5))

        steps = VGroup(
            pill("① 套对话模板", USR, size=24, mono=False, h=0.6),
            pill("② 切 token、展开占位符", AUD, size=24, mono=False, h=0.6),
            pill("③ 标出算损失的位置", ANS, size=24, mono=False, h=0.6),
            pill("④ 拼成一个批次", SC, size=24, mono=False, h=0.6),
        ).arrange(RIGHT, buff=0.3).move_to([0, -1.2, 0])
        if steps.width > 13:
            steps.scale_to_fit_width(13)
        arrs = VGroup(*[arrow(steps[i].get_right(), steps[i + 1].get_left(), color=INK2, buff=0.03, sw=2.5, tip=0.12)
                        for i in range(3)])
        self.say(N(("一共四步。", "It takes four steps.")), FadeOut(q), FadeIn(steps[0], shift=UP * 0.2))
        self.say(N(("第一步，用对话模板把它铺成一行字。", "One: a chat template lays it out as a single line of text.")),
                 Indicate(steps[0], color=USR))
        self.say(N(("第二步，切成 token，把图片和声音的占位符展开。",
                    "Two: cut it into tokens and expand the image and audio placeholders.")),
                 GrowArrow(arrs[0]), FadeIn(steps[1], shift=UP * 0.2))
        self.say(N(("第三步，标出哪些位置要算损失。", "Three: mark which positions count toward the loss.")),
                 GrowArrow(arrs[1]), FadeIn(steps[2], shift=UP * 0.2))
        self.say(N(("第四步，把很多条样本拼成一个批次，送进 GPU。",
                    "Four: put many samples together into one batch for the GPU.")),
                 GrowArrow(arrs[2]), FadeIn(steps[3], shift=UP * 0.2))

        self.play_more(FadeOut(VGroup(jg, jt, it, a, steps, arrs)), ids.animate.move_to([0, 1.9, 0]), run_time=0.8)
        rows = VGroup()
        for name, col, vals in [("input_ids", QC, ["?"] * 8), ("labels", OC, ["?"] * 8),
                                ("attention_mask", VC, ["1"] * 8)]:
            nm = M(name, size=24, color=col)
            cells = VGroup(*[tcell(v, col, w=0.62, h=0.5, size=20) for v in vals]).arrange(RIGHT, buff=0.06)
            rows.add(VGroup(nm, cells))
        for r in rows:
            r[1].move_to([1.3, 0, 0])
            r[0].next_to(r[1], LEFT, buff=0.4)
        rows.arrange(DOWN, buff=0.35, aligned_edge=RIGHT).move_to([0, 0.6, 0])
        self.say(N(("最后模型拿到的是三样东西：", "In the end the model receives three things:")),
                 ReplacementTransform(ids, rows[0][1]), FadeIn(rows[0][0]))
        self.say(N(("input_ids、labels 和 attention_mask。", "input_ids, labels and attention_mask.",
                    "input ids，labels，和 attention mask。")),
                 FadeIn(rows[1], shift=DOWN * 0.2), FadeIn(rows[2], shift=DOWN * 0.2))
        extra = VGroup(pill("图片像素 pixel_values", IMGC, size=22, mono=False, h=0.56),
                       pill("音频特征 input_features", AUD, size=22, mono=False, h=0.56)).arrange(RIGHT, buff=0.5)
        extra.move_to([0, -1.4, 0])
        self.say(N(("多模态模型还会多拿到图片像素和音频特征。",
                    "A multimodal model also receives image pixels and audio features.")),
                 FadeIn(extra, shift=UP * 0.2))
        self.say(N(("这一集把四步挨个走一遍，最后落到 Qwen Omni 上。",
                    "This video walks through all four steps and ends on Qwen Omni.",
                    "这一集把四步挨个走一遍，最后落到千问 Omni 上。")),
                 Circumscribe(rows, color=OC, run_time=1.5))

    # ================================================================ 2  chat template
    def tmpl_line(self, role, content, ccol, size=24):
        return line_of(pill("<|im_start|>", SPC), plain(role, ccol, size), nl(), plain(content, INK, size),
                       pill("<|im_end|>", SPC), nl())

    def s_template(self):
        self.section("对话模板：把对话铺成一行字", "2")
        msgs = [("system", "你是一个乐于助人的助手。", SYS), ("user", "用一句话介绍北京。", USR),
                ("assistant", "北京是中国的首都。", ANS)]
        js = VGroup(*[code(f'{{"role": "{r}", "content": "{c}"}}', 22) for r, c, _ in msgs]).arrange(
            DOWN, buff=0.22, aligned_edge=LEFT)
        for line, (r, c, col) in zip(js, msgs):
            seg(line, f'"{r}"').set_color(col)
        js.move_to([0, 1.9, 0])
        self.say(N(("先看一条最简单的纯文字样本。", "Start with the simplest text-only sample.")),
                 FadeIn(js, shift=DOWN * 0.2))
        self.say(N(("三条消息：系统提示、用户提问、助手回答。",
                    "Three messages: a system prompt, a user question, an assistant answer.")),
                 LaggedStart(*[Indicate(seg(l, f'"{r}"'), color=col) for l, (r, c, col) in zip(js, msgs)],
                             lag_ratio=0.4), run_time=2.0)

        lines = VGroup(*[self.tmpl_line(r, c, col) for r, c, col in msgs]).arrange(DOWN, buff=0.28, aligned_edge=LEFT)
        lines.move_to([0, -0.9, 0])
        L0 = lines[0]
        self.say(N(("模板对每条消息做同一件事：", "The template does the same thing to every message:")),
                 TransformFromCopy(seg(js[0], msgs[0][0]), L0[1]),
                 TransformFromCopy(seg(js[0], msgs[0][1]), L0[3]))
        self.say(N(("前面加上 <|im_start|> 和角色名，再换一行，",
                    "put <|im_start|> and the role name in front, then a line break,",
                    "前面加上 i m start 和角色名，再换一行，")),
                 FadeIn(L0[0], shift=RIGHT * 0.3), FadeIn(L0[2]))
        self.say(N(("后面加上 <|im_end|> 和一个换行。", "and <|im_end|> plus a line break at the end.",
                    "后面加上 i m end 和一个换行。")),
                 FadeIn(L0[4], shift=LEFT * 0.3), FadeIn(L0[5]))
        for k in (1, 2):
            r, c, col = msgs[k]
            Lk = lines[k]
            self.play_more(TransformFromCopy(seg(js[k], r), Lk[1]),
                           TransformFromCopy(seg(js[k], c), Lk[3]),
                           FadeIn(VGroup(Lk[0], Lk[2], Lk[4], Lk[5])), run_time=1.0)
        self.say(N(("三条消息首尾相接，就是一整行字。", "Join the three messages end to end and you get one line of text.")),
                 FadeOut(js), lines.animate.move_to([0, 1.2, 0]))
        # one long ribbon that scrolls past
        rib = VGroup(*[l.copy() for l in lines]).arrange(RIGHT, buff=0.1)
        rib.move_to([rib.width / 2 - 6.4, -1.0, 0])
        self.say(N(("模型看到的，就是这样一条从头到尾的长串。", "What the model sees is one long string from start to end.")),
                 TransformFromCopy(lines, rib))
        self.play_more(rib.animate.shift(LEFT * (rib.width - 12.8)), run_time=4.0)
        self.play_more(FadeOut(rib), run_time=0.5)

        # special tokens and their ids
        p = lines[0][0]
        e = lines[0][4]
        self.say(N(("注意，这里的 <|im_start|> 不是普通文字。", "Note: this <|im_start|> is not ordinary text.",
                    "注意，这里的 i m start 不是普通文字。")),
                 Circumscribe(p, color=SPC, run_time=1.5))
        id1 = line_of(pill("<|im_start|>", SPC, size=24, h=0.56), M("=  151644", size=30, color=SPC), buff=0.25)
        id2 = line_of(pill("<|im_end|>", SPC, size=24, h=0.56), M("=  151645", size=30, color=SPC), buff=0.25)
        VGroup(id1, id2).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([0, -1.25, 0])
        self.say(N(("它是一个特殊 token，整个只占一个位置，", "It is one special token that takes a single position,")),
                 Indicate(p, color=SPC, scale_factor=1.25))
        self.say(N(("在 Qwen 的词表里，编号是 151644。", "with id 151644 in Qwen's vocabulary.",
                    "在千问的词表里，编号是十五万一千六百四十四。")),
                 FadeIn(id1, shift=UP * 0.2))
        self.say(N(("<|im_end|> 是 151645，它也是模型的结束符。",
                    "<|im_end|> is 151645, and it is also the model's end-of-sequence token.",
                    "i m end 是十五万一千六百四十五，它也是模型的结束符。")),
                 FadeIn(id2, shift=UP * 0.2))
        txt = lines[1][3]
        br = SurroundingRectangle(txt, color=USR, buff=0.08, corner_radius=0.06, stroke_width=3)
        bt = line_of(lab("「用一句话介绍北京。」", 26, INK), lab("→  若干个普通 token", 26, USR), buff=0.3).move_to([0, -1.1, 0])
        self.say(N(("普通文字会被分词器切成若干个 token，", "Ordinary text is cut into several tokens by the tokenizer;")),
                 FadeOut(id1), FadeOut(id2), Create(br), FadeIn(bt, shift=UP * 0.2))
        self.say(N(("具体怎么切，分词器那一集专门讲。", "exactly how is the subject of the tokenizer episode.")),
                 Indicate(txt, color=USR))
        self.play_more(FadeOut(br), FadeOut(bt), run_time=0.4)

        # inference: generation prompt
        inf = VGroup(lines[0].copy(), lines[1].copy()).arrange(DOWN, buff=0.28, aligned_edge=LEFT)
        gp = line_of(pill("<|im_start|>", SPC), plain("assistant", ANS), nl())
        inf.add(gp)
        inf.arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([0, 0.5, 0])
        tag = lab("推理时", 28, OC, weight=BOLD).next_to(inf, UP, buff=0.35).align_to(inf, LEFT)
        self.say(N(("推理的时候还没有回答，", "At inference time there is no answer yet,")),
                 FadeOut(lines[2]), ReplacementTransform(VGroup(lines[0], lines[1]), VGroup(inf[0], inf[1])),
                 FadeIn(tag))
        self.say(N(("模板会在最后补上 <|im_start|>assistant 和换行，",
                    "so the template ends with <|im_start|>assistant and a line break,",
                    "模板会在最后补上 i m start assistant 和换行，")),
                 FadeIn(gp, shift=RIGHT * 0.3))
        cur = Rectangle(width=0.06, height=0.4, fill_color=INK, fill_opacity=1, stroke_width=0).next_to(gp, RIGHT, buff=0.15)
        self.say(N(("让模型从这里接着往下写。", "so the model carries on writing from there.")),
                 FadeIn(cur), Blink(cur) if False else Indicate(cur), run_time=1.2)
        ans = plain("北京是中国的首都。", INK).next_to(gp, DOWN, buff=0.28).align_to(gp, LEFT)
        stop = pill("<|im_end|>", RED, fo=0.3).next_to(ans, RIGHT, buff=0.1)
        self.say(N(("回答写完，模型会自己吐出 <|im_end|>，生成就停了。",
                    "When the answer is done the model emits <|im_end|> itself, and generation stops.",
                    "回答写完，模型会自己吐出 i m end，生成就停了。")),
                 FadeOut(cur), AddTextLetterByLetter(ans), run_time=1.8)
        self.play_more(FadeIn(stop, scale=1.3), run_time=0.6)
        self.say(N(("它会停，正是因为训练时每个回答后面都跟着 <|im_end|>。",
                    "It stops because in training every answer was followed by <|im_end|>.",
                    "它会停，正是因为训练时，每个回答后面都跟着 i m end。")),
                 Circumscribe(stop, color=RED))
        self.wipe()

        # mismatch
        good = card("训练", ["<|im_start|>user ↵ …", "<|im_start|>assistant ↵ …"], VC, size=24, width=5.6)
        bad = card("推理", ["### 问题： …", "### 回答： …"], RED, size=24, width=5.6)
        VGroup(good, bad).arrange(RIGHT, buff=0.8).move_to([0, 0.6, 0])
        self.say(N(("所以训练和推理必须用同一个模板。", "So training and inference must use the same template.")),
                 FadeIn(good, shift=RIGHT * 0.2))
        x = Cross(bad, stroke_color=RED, stroke_width=6)
        self.say(N(("换一个格式，模型看到的就是陌生的写法，效果往往变差。",
                    "Change the format and the model sees something unfamiliar; quality usually drops.")),
                 FadeIn(bad, shift=LEFT * 0.2))
        self.play_more(Create(x), run_time=0.6)
        omni = card("Qwen2.5-Omni 要输出语音时", ["系统提示必须用官方给定的那一句"], OC, size=26, width=11)
        omni.move_to([0, 0.6, 0])
        self.say(N(("Omni 还有一条：要它说话，官方要求系统提示用固定的那一句。",
                    "Omni adds one more: to make it speak, the docs require one fixed system prompt.",
                    "Omni 还有一条：要它说话，官方要求系统提示用固定的那一句。")),
                 FadeOut(VGroup(good, bad, x)), FadeIn(omni, shift=UP * 0.2))
        self.say(N(("微调 Omni 时，这句系统提示也要照搬进训练数据。",
                    "When you fine-tune Omni, copy that system prompt into the training data too.")),
                 Indicate(omni[1][1], color=OC))
        self.play_more(FadeOut(omni), run_time=0.4)

        # multi-turn
        mt = VGroup(
            self.tmpl_line("user", "用一句话介绍北京。", USR, 22),
            self.tmpl_line("assistant", "北京是中国的首都。", ANS, 22),
            self.tmpl_line("user", "那上海呢？", USR, 22),
            self.tmpl_line("assistant", "上海是中国最大的城市之一。", ANS, 22),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([0, 0.5, 0])
        self.say(N(("多轮对话也是一样，一轮一轮往后接，", "Multi-turn chats work the same way, one turn after another,")),
                 LaggedStart(*[FadeIn(l, shift=DOWN * 0.15) for l in mt], lag_ratio=0.35), run_time=2.2)
        self.say(N(("整段对话仍然是一行字，一个样本。", "and the whole chat is still one line, one sample.")),
                 Circumscribe(mt, color=QC, run_time=1.5))
        self.wipe()
        iv = interview("模板决定模型看到的格式。", "特殊 token 各占一个位置，<|im_end|> 教会模型停下。",
                       "训练和推理必须用同一个模板。")
        self.say(N(("面试一句话：模板决定格式，训练和推理要一致。",
                    "Interview line: the template sets the format; training and inference must match.")),
                 FadeIn(iv, shift=UP * 0.2), extra=1.0)

    # ================================================================ 3  placeholders
    def s_placeholder(self):
        self.section("多模态占位符：先占位，再展开，再替换", "3")
        js = VGroup(
            code('{"role": "user", "content": ['),
            code('   {"type": "audio", "audio": "meeting.wav"},'),
            code('   {"type": "text",  "text": "这段录音里说了什么？"}]}'),
        ).arrange(DOWN, buff=0.16, aligned_edge=LEFT).move_to([0, 2.0, 0])
        seg(js[1], '"audio"').set_color(AUD); seg(js[2], '"text"').set_color(USR)
        self.say(N(("换成 Omni 的样本：用户发来一段 2 秒的录音。",
                    "Now an Omni sample: the user sends a 2-second recording.",
                    "换成 Omni 的样本：用户发来一段两秒的录音。")),
                 FadeIn(js[0]), FadeIn(js[1]), FadeIn(js[2]))
        self.say(N(("content 不再是一句话，而是一个列表：", "content is no longer one string but a list:",
                    "content 不再是一句话，而是一个列表：")),
                 Indicate(seg(js[0], '"content"'), color=QC))
        self.say(N(("先是一段音频，再是一句问题。", "first an audio clip, then a question.")),
                 Indicate(js[1], color=AUD), Indicate(js[2], color=USR), run_time=1.6)

        ln = line_of(pill("<|im_start|>", SPC), plain("user", USR), nl(),
                     pill("<|audio_bos|>", AUD), pill("<|AUDIO|>", AUD, fo=0.5), pill("<|audio_eos|>", AUD),
                     plain("这段录音里说了什么？", INK), pill("<|im_end|>", SPC), nl())
        if ln.width > 13.2:
            ln.scale_to_fit_width(13.2)
        ln.move_to([0, 0.35, 0])
        self.say(N(("模板把音频这一项换成三个特殊 token：", "The template turns the audio item into three special tokens:")),
                 FadeIn(VGroup(ln[0], ln[1], ln[2])), FadeTransform(js[1].copy(), VGroup(ln[3], ln[4], ln[5])),
                 TransformFromCopy(seg(js[2], "这段录音里说了什么？"), ln[6]), FadeIn(VGroup(ln[7], ln[8])), run_time=1.5)
        self.say(N(("<|audio_bos|>、<|AUDIO|>、<|audio_eos|>。", "<|audio_bos|>, <|AUDIO|>, <|audio_eos|>.",
                    "audio b o s，audio，audio e o s。")),
                 LaggedStart(Indicate(ln[3], color=AUD), Indicate(ln[4], color=AUD), Indicate(ln[5], color=AUD),
                             lag_ratio=0.5), run_time=1.8)
        self.say(N(("两头是开始和结束的记号，中间那个是占位符。",
                    "The two ends mark start and end; the one in the middle is a placeholder.")),
                 Circumscribe(ln[4], color=OC, run_time=1.5))
        img_ln = line_of(pill("<|vision_bos|>", IMGC), pill("<|IMAGE|>", IMGC, fo=0.5), pill("<|vision_eos|>", IMGC))
        img_ln.next_to(ln, DOWN, buff=0.6)
        self.say(N(("图片也一样，变成 <|vision_bos|>、<|IMAGE|>、<|vision_eos|>。",
                    "An image becomes <|vision_bos|>, <|IMAGE|>, <|vision_eos|> in the same way.",
                    "图片也一样，变成 vision b o s，image，vision e o s。")),
                 FadeIn(img_ln, shift=UP * 0.2))
        self.say(N(("可问题来了：一段声音进了编码器，出来的不是一个向量。",
                    "Here is the catch: audio comes out of the encoder as more than one vector.")),
                 FadeOut(img_ln), FadeOut(js), ln.animate.move_to([0, 2.4, 0]))

        # ---- counting audio tokens: 200 -> 100 -> 50
        w = wave(-6.0, -2.4, 0.9, 0.55, AUD)
        wl = lab("2 秒 · 16 kHz", 24, AUD).next_to(w, DOWN, buff=0.15)
        x0, x1 = -1.6, 6.2
        def strip(n, y, h, col):
            ww = (x1 - x0) / n
            return VGroup(*[sq(ww * (0.8 if n <= 50 else 0.7), h, col, fo=0.85).move_to([x0 + ww * (i + 0.5), y, 0])
                            for i in range(n)])
        s200 = strip(200, 0.9, 0.9, heat(AUD, 0.55))
        for i, b in enumerate(s200):
            b.set_fill(heat(AUD, 0.35 + 0.6 * abs(np.sin(i * 0.17)) * (0.6 + 0.4 * np.sin(i * 0.05))))
        n200 = lab("200 帧", 26, INK).next_to(s200, DOWN, buff=0.2)
        self.say(N(("2 秒的 16 kHz 录音，先变成每秒 100 帧的梅尔频谱，",
                    "Two seconds at 16 kHz first becomes a mel spectrogram, 100 frames per second,",
                    "两秒的十六千赫录音，先变成每秒一百帧的梅尔频谱，")),
                 Create(w), FadeIn(wl))
        self.say(N(("一共 200 帧。", "200 frames in all.", "一共两百帧。")),
                 TransformFromCopy(w, s200), FadeIn(n200))
        s100 = strip(100, 0.9, 0.9, AUD)
        s50 = strip(50, 0.9, 0.9, AUD)
        for i, b in enumerate(s100):
            b.set_fill(heat(AUD, 0.45 + 0.5 * abs(np.sin(i * 0.33))))
        n100 = lab("100", 26, INK).next_to(s100, DOWN, buff=0.2)
        n50 = lab("50 个向量", 26, AUD, weight=BOLD).next_to(s50, DOWN, buff=0.2)
        self.say(N(("编码器里有两次步长为 2 的降采样，", "Inside the encoder it is downsampled twice with stride 2:",
                    "编码器里有两次步长为二的降采样，")),
                 Indicate(s200, color=AUD, scale_factor=1.03))
        g200 = VGroup(*[VGroup(s200[2 * i], s200[2 * i + 1]) for i in range(100)])
        self.say(N(("200 帧变成 100，", "200 frames become 100,", "两百帧变成一百，")),
                 ReplacementTransform(g200, s100), ReplacementTransform(n200, n100), run_time=1.5)
        g100 = VGroup(*[VGroup(s100[2 * i], s100[2 * i + 1]) for i in range(50)])
        self.say(N(("再变成 50。", "then 50.", "再变成五十。")),
                 ReplacementTransform(g100, s50), ReplacementTransform(n100, n50), run_time=1.5)
        self.say(N(("这段录音最后就是 50 个向量，每秒 25 个。",
                    "So the recording ends up as 50 vectors, 25 per second.",
                    "这段录音最后就是五十个向量，每秒二十五个。")),
                 Indicate(n50, color=AUD))
        # expand the placeholder
        exp = VGroup(*[tcell("", AUD, w=0.13, h=0.46, fo=0.55) for _ in range(A2)]).arrange(RIGHT, buff=0.03)
        expl = line_of(pill("<|audio_bos|>", AUD), exp, pill("<|audio_eos|>", AUD), buff=0.08)
        if expl.width > 13.0:
            expl.scale_to_fit_width(13.0)
        expl.move_to([0, -1.25, 0])
        cnt = lab("× 50", 28, OC, weight=BOLD).next_to(exp, DOWN, buff=0.15)
        self.say(N(("处理器提前算好这个数，把 <|AUDIO|> 复制成 50 份。",
                    "The processor works out this number up front and copies <|AUDIO|> 50 times.",
                    "处理器提前算好这个数，把 audio 占位符复制成五十份。")),
                 TransformFromCopy(ln[4], exp), TransformFromCopy(ln[3], expl[0]), TransformFromCopy(ln[5], expl[2]),
                 run_time=1.6)
        self.play_more(FadeIn(cnt, shift=UP * 0.2), run_time=0.5)
        self.say(N(("一个占位对一个向量，一个萝卜一个坑。", "One placeholder per vector: one slot for each.")),
                 LaggedStart(*[Indicate(VGroup(s50[i], exp[i]), color=OC, scale_factor=1.3) for i in range(0, 50, 7)],
                             lag_ratio=0.15), run_time=2.0)
        self.wipe()

        # ---- image: 224 -> 16x16 patches -> 8x8 tokens
        S = 3.6
        pic = VGroup(sq(S, S, "#1b2a4a", fo=1),
                     Circle(radius=0.45, fill_color=OC, fill_opacity=1, stroke_width=0).move_to([0.8, 0.9, 0]),
                     Polygon([-1.8, -1.8, 0], [-0.4, 0.3, 0], [1.0, -1.8, 0], fill_color="#2f7a5c", fill_opacity=1, stroke_width=0),
                     Polygon([-0.2, -1.8, 0], [1.0, -0.4, 0], [1.8, -1.8, 0], fill_color="#3fa07a", fill_opacity=1, stroke_width=0))
        pic.move_to([-3.2, 0.25, 0])
        pl = lab("224 × 224 像素", 26, INK).next_to(pic, DOWN, buff=0.2)
        self.say(N(("图片同理。拿一张 224×224 的图来算一下。", "Images work the same way. Take a 224 by 224 image.",
                    "图片同理。拿一张二百二十四乘二百二十四的图来算一下。")),
                 FadeIn(pic), FadeIn(pl))
        grid = VGroup(*[Line(pic[0].get_corner(DL) + RIGHT * S * k / GRID, pic[0].get_corner(UL) + RIGHT * S * k / GRID,
                             stroke_width=1.2, color=INK) for k in range(1, GRID)],
                      *[Line(pic[0].get_corner(DL) + UP * S * k / GRID, pic[0].get_corner(DR) + UP * S * k / GRID,
                             stroke_width=1.2, color=INK) for k in range(1, GRID)])
        gl = lab("16 × 16 = 256 块", 28, IMGC, weight=BOLD).move_to([3.0, 1.2, 0])
        self.say(N(("视觉编码器把它切成 14×14 像素的小块，", "The vision encoder cuts it into 14 by 14 pixel patches,",
                    "视觉编码器把它切成十四乘十四像素的小块，")),
                 Create(grid, lag_ratio=0.02), run_time=1.6)
        self.say(N(("横竖各 16 块，一共 256 块。", "16 across and 16 down: 256 patches.",
                    "横竖各十六块，一共二百五十六块。")),
                 FadeIn(gl, shift=LEFT * 0.2))
        grid2 = VGroup(*[Line(pic[0].get_corner(DL) + RIGHT * S * k / 8, pic[0].get_corner(UL) + RIGHT * S * k / 8,
                              stroke_width=3.5, color=OC) for k in range(1, 8)],
                       *[Line(pic[0].get_corner(DL) + UP * S * k / 8, pic[0].get_corner(DR) + UP * S * k / 8,
                              stroke_width=3.5, color=OC) for k in range(1, 8)])
        gl2 = lab("2 × 2 合一 → 64 个", 28, OC, weight=BOLD).next_to(gl, DOWN, buff=0.5)
        self.say(N(("进大模型之前，相邻 2×2 块再合成一个，剩下 64 个。",
                    "Before reaching the language model, each 2 by 2 group merges into one: 64 left.",
                    "进大模型之前，相邻二乘二块再合成一个，剩下六十四个。")),
                 Create(grid2, lag_ratio=0.05), FadeIn(gl2, shift=LEFT * 0.2), run_time=1.6)
        gl3 = lab("<|IMAGE|> × 64", 30, IMGC, weight=BOLD).next_to(gl2, DOWN, buff=0.5)
        gl4 = lab("每份管 28 × 28 像素", 26, INK).next_to(gl3, DOWN, buff=0.3)
        self.say(N(("所以 <|IMAGE|> 被复制成 64 份，每份管 28×28 个像素。",
                    "So <|IMAGE|> is copied 64 times, each covering 28 by 28 pixels.",
                    "所以 image 占位符被复制成六十四份，每份管二十八乘二十八个像素。")),
                 FadeIn(gl3, shift=UP * 0.2), FadeIn(gl4))
        self.say(N(("图越大，占位符越多：图片的 token 数跟着分辨率走。",
                    "Bigger images get more placeholders: the token count follows the resolution.")),
                 Indicate(gl3, color=IMGC))
        self.wipe()

        # ---- forward pass: embedding + masked_scatter
        seq = [("▶", SPC), ("user", USR), ("↵", MUTED), ("[", AUD)] + [("", AUD)] * 12 + [("]", AUD), ("这", USR),
                                                                             ("段", USR), ("…", USR), ("■", SPC)]
        cells = VGroup()
        for s, col in seq:
            wdt = 0.72 if s == "user" else (0.24 if s == "" else 0.46)
            cells.add(tcell(s, col, w=wdt, h=0.46, size=20, fo=0.55 if s == "" else 0.28))
        cells.arrange(RIGHT, buff=0.06).move_to([0, -1.55, 0])
        dots = lab("…", 28, AUD).move_to(cells[4:16].get_center() + DOWN * 0.5)
        leg = VGroup(line_of(M("▶", 22, SPC), M("= <|im_start|>", 22, INK)),
                     line_of(M("■", 22, SPC), M("= <|im_end|>", 22, INK)),
                     line_of(M("[ ]", 22, AUD), M("= 音频开始 / 结束", 22, INK) if False else T("= 音频开始和结束", size=22))
                     ).arrange(RIGHT, buff=0.6).move_to([0, -2.35, 0])
        self.say(N(("进到模型里：先拿每个编号去查词嵌入表，", "Inside the model, each id is first looked up in the embedding table,")),
                 FadeIn(cells, lag_ratio=0.05), FadeIn(leg))
        bars = VGroup(*[vec_bar(QC if seq[i][0] != "" else MUTED, h=1.9, w=min(0.18, c.width * 0.8), seed=i)
                        .next_to(c, UP, buff=0.18) for i, c in enumerate(cells)])
        self.say(N(("每个 token 变成一个向量。", "and every token becomes a vector.")),
                 LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.04), run_time=1.6)
        dim = lab("每个 3584 维", 26, QC).move_to([0, 2.6, 0])
        self.say(N(("在 Qwen2.5-Omni-7B 里，每个向量有 3584 维。", "In Qwen2.5-Omni-7B each vector has 3584 dimensions.",
                    "在千问二点五 Omni 七 B 里，每个向量有三千五百八十四维。")),
                 FadeIn(dim))
        ph = VGroup(*bars[4:16])
        self.say(N(("占位符查出来的向量没有意义，马上会被换掉。",
                    "The vectors looked up for placeholders mean nothing; they are about to be replaced.")),
                 ph.animate.set_opacity(0.25))
        enc = box(2.6, 0.7, AUD, label="音频编码器", size=24).move_to([-4.6, 2.1, 0])
        outs = VGroup(*[vec_bar(AUD, h=1.9, w=0.16, seed=100 + i) for i in range(12)])
        outs.arrange(RIGHT, buff=0.1).next_to(enc, RIGHT, buff=0.35)
        outs.set_y(2.1)
        self.say(N(("音频编码器吐出的 50 个向量，", "The 50 vectors from the audio encoder", "音频编码器吐出的五十个向量，")),
                 FadeOut(dim), FadeIn(enc), LaggedStart(*[FadeIn(o, shift=RIGHT * 0.2) for o in outs], lag_ratio=0.08))
        mask = VGroup(*[M("1" if seq[i][0] == "" else "0", 20, OC if seq[i][0] == "" else MUTED).next_to(c, DOWN, buff=0.12)
                        for i, c in enumerate(cells)])
        self.say(N(("按顺序填进这 50 个位置。", "are written into those 50 slots in order.", "按顺序填进这五十个位置。")),
                 FadeOut(leg), FadeIn(mask),
                 *[ReplacementTransform(outs[k], bars[4 + k].copy().set_opacity(1).set_color(AUD)) for k in range(12)],
                 FadeOut(ph), run_time=2.0)
        ms = M("inputs_embeds.masked_scatter(mask, audio_features)", 24, OC).move_to([0, 2.65, 0])
        self.say(N(("代码里就一句 masked_scatter：掩码为 1 的地方依次填入。",
                    "In code it is one masked_scatter: fill in order wherever the mask is 1.",
                    "代码里就一句 masked scatter：掩码为一的地方，依次填入。")),
                 FadeOut(enc), FadeIn(ms, shift=DOWN * 0.2))
        self.say(N(("所以占位符的个数，必须和编码器输出的向量数一模一样。",
                    "So the number of placeholders must exactly equal the number of encoder vectors.")),
                 Indicate(mask, color=OC))
        self.wipe()

        # ---- pitfall: truncation cuts placeholders
        row = VGroup(*[tcell("", USR, w=0.17, h=0.5, fo=0.5) for _ in range(6)],
                     *[tcell("", AUD, w=0.17, h=0.5, fo=0.6) for _ in range(A2)]).arrange(RIGHT, buff=0.03)
        row.move_to([0, 0.8, 0])
        cut_x = row[6 + 31].get_left()[0] - 0.015
        cut = DashedLine([cut_x, 1.8, 0], [cut_x, -0.2, 0], color=RED, stroke_width=4)
        ct = lab("max_length 截断", 24, RED).next_to(cut, UP, buff=0.1)
        self.say(N(("常见的坑：截断长度设得太短，", "A common trap: the truncation length is too short,")),
                 FadeIn(row, lag_ratio=0.02))
        self.say(N(("把一串占位符拦腰切断。", "and it cuts a run of placeholders in half.")),
                 Create(cut), FadeIn(ct))
        self.play_more(row[6 + 31:].animate.set_opacity(0.12), run_time=0.6)
        err = card("报错", ["序列里只剩 31 个占位符，编码器却给出 50 个向量"], RED, size=26, width=11).move_to([0, -1.3, 0])
        self.say(N(("31 个坑装 50 个萝卜，数对不上，前向直接报错。",
                    "31 slots for 50 vectors: the counts don't match and the forward pass errors out.",
                    "三十一个坑，装五十个萝卜，数对不上，前向直接报错。")),
                 FadeIn(err, shift=UP * 0.2))
        self.say(N(("截断前先算好多模态的长度，要么整条丢掉，要么调大长度。",
                    "Count the multimodal length before truncating: drop the sample or raise the limit.")),
                 Indicate(err, color=RED))
        self.wipe()

        # ---- Qwen3-Omni names
        hdr = VGroup(lab("", 24), lab("Qwen2.5-Omni", 28, INK, weight=BOLD), lab("Qwen3-Omni", 28, INK, weight=BOLD))
        tbl = [
            ("音频", "<|audio_bos|> <|AUDIO|> <|audio_eos|>", "<|audio_start|> <|audio_pad|> <|audio_end|>"),
            ("图片", "<|vision_bos|> <|IMAGE|> <|vision_eos|>", "<|vision_start|> <|image_pad|> <|vision_end|>"),
            ("音频个数", "每秒 25 个", "每秒 13 个"),
            ("图片每份", "28 × 28 像素", "32 × 32 像素"),
        ]
        rows = VGroup()
        for a, b, c in tbl:
            ra = lab(a, 26, INK2)
            tc = AUD if a == "音频" else IMGC
            rb = (VGroup(*[M(x, 22, tc) for x in b.split()]).arrange(DOWN, buff=0.1) if "<|" in b else lab(b, 26, INK))
            rc = (VGroup(*[M(x, 22, tc) for x in c.split()]).arrange(DOWN, buff=0.1) if "<|" in c else lab(c, 26, INK))
            rows.add(VGroup(ra, rb, rc))
        xs = [-4.9, -1.0, 3.3]
        hdr[1].move_to([xs[1], 2.6, 0]); hdr[2].move_to([xs[2], 2.6, 0])
        for k, r in enumerate(rows):
            y = [1.6, 0.25, -0.75, -1.5][k]
            r[0].move_to([xs[0], y, 0]); r[1].move_to([xs[1], y, 0]); r[2].move_to([xs[2], y, 0])
        self.say(N(("Qwen3-Omni 换了名字，音频是 audio_start、audio_pad、audio_end，",
                    "Qwen3-Omni renames them: audio_start, audio_pad, audio_end for audio,",
                    "千问三 Omni 换了名字，音频是 audio start，audio pad，audio end，")),
                 FadeIn(hdr), FadeIn(rows[0]))
        self.say(N(("图片是 vision_start、image_pad、vision_end。",
                    "and vision_start, image_pad, vision_end for images.",
                    "图片是 vision start，image pad，vision end。")),
                 FadeIn(rows[1]))
        self.say(N(("个数也不一样：音频每秒 13 个，图片每份管 32×32 像素。",
                    "The counts differ too: 13 audio tokens per second, 32 by 32 pixels per image token.",
                    "个数也不一样：音频每秒十三个，图片每份管三十二乘三十二像素。")),
                 FadeIn(rows[2]), FadeIn(rows[3]))
        self.say(N(("但套路一模一样：先占位，再展开，前向时替换。",
                    "But the recipe is identical: hold a place, expand it, replace it in the forward pass.")),
                 Circumscribe(VGroup(hdr, rows), color=OC, run_time=1.6), extra=0.8)

    # ================================================================ 4  labels & loss mask
    SEQ = [("▶", SPC, "p"), ("user", USR, "p"), ("↵", MUTED, "p"), ("[", AUD, "p"), ("音频×50", AUD, "p"),
           ("]", AUD, "p"), ("问", USR, "p"), ("问", USR, "p"), ("问", USR, "p"), ("■", SPC, "p"), ("↵", MUTED, "p"),
           ("▶", SPC, "p"), ("assistant", ANS, "p"), ("↵", MUTED, "p"),
           ("答", ANS, "a"), ("答", ANS, "a"), ("答", ANS, "a"), ("答", ANS, "a"), ("■", SPC, "a"), ("↵", MUTED, "p")]

    def seq_row(self, y=0.0, h=0.5):
        cells = VGroup()
        for s, col, k in self.SEQ:
            w = {"user": 0.72, "assistant": 1.35, "音频×50": 1.35}.get(s, 0.46)
            cells.add(tcell(s, col, w=w, h=h, size=20, mono=s not in ("问", "答", "音频×50")))
        cells.arrange(RIGHT, buff=0.06).move_to([0, y, 0])
        return cells

    def s_labels(self):
        self.section("labels 与 loss mask：只在回答上算损失", "4")
        cells = self.seq_row(y=1.0)
        lead = lab("把刚才那条样本画成一排方块", 26, INK2).move_to([0, 2.3, 0])
        self.say(N(("把刚才的样本画成一排方块，系统提示先省略。",
                    "Draw that sample as a row of boxes, leaving out the system prompt for now.")),
                 FadeIn(cells, lag_ratio=0.05))
        bq = Brace(cells[6:9], DOWN, color=USR); bqt = lab("问题的 token", 22, USR).next_to(bq, DOWN, buff=0.08)
        ba = Brace(cells[14:18], DOWN, color=ANS); bat = lab("回答的 token", 22, ANS).next_to(ba, DOWN, buff=0.08)
        self.say(N(("假设问题切成 3 个 token，回答切成 4 个。",
                    "Suppose the question is 3 tokens and the answer 4.",
                    "假设问题切成三个 token，回答切成四个。")),
                 GrowFromCenter(bq), FadeIn(bqt), GrowFromCenter(ba), FadeIn(bat))
        self.play_more(FadeOut(VGroup(bq, bqt, ba, bat)), run_time=0.4)

        # next-token prediction
        arcs = VGroup(*[CurvedArrow(cells[i].get_top() + UP * 0.05, cells[i + 1].get_top() + UP * 0.05,
                                    angle=-PI / 2.2, color=INK2, stroke_width=2, tip_length=0.12)
                        for i in range(len(cells) - 1)])
        self.say(N(("语言模型的训练目标是：每个位置猜下一个 token。",
                    "A language model is trained so that each position predicts the next token.")),
                 LaggedStart(*[Create(a) for a in arcs], lag_ratio=0.06), run_time=2.2)
        self.say(N(("labels 和 input_ids 一样长，一一对齐，", "labels is as long as input_ids and lined up with it,",
                    "labels 和 input ids 一样长，一一对齐，")),
                 Indicate(cells, color=OC, scale_factor=1.02))
        self.say(N(("模型内部会错开一位：第 i 个位置的输出，去对第 i+1 个 label。",
                    "the model shifts it by one inside: output i is scored against label i+1.",
                    "模型内部会错开一位：第 i 个位置的输出，去对第 i 加一个 label。")),
                 LaggedStart(*[Indicate(a, color=OC) for a in arcs[11:]], lag_ratio=0.2), run_time=2.0)
        bad = VGroup(*[arcs[i] for i in range(0, 13)])
        self.say(N(("如果每个位置都算损失，模型还得学着猜用户的问题，",
                    "If every position counted, the model would also learn to guess the user's question,")),
                 *[a.animate.set_color(RED) for a in arcs[4:9]])
        self.say(N(("甚至去猜一串毫无意义的占位符。", "and even a run of meaningless placeholders.")),
                 Indicate(cells[4], color=RED))
        self.say(N(("这些不是我们要它学的，还会稀释回答部分的梯度。",
                    "That's not what we want it to learn, and it dilutes the gradient on the answer.")),
                 bad.animate.set_opacity(0.3))
        self.play_more(FadeOut(arcs), run_time=0.5)

        # labels row with -100
        lbl = VGroup()
        for i, (s, col, k) in enumerate(self.SEQ):
            c = cells[i]
            if k == "a":
                t = tcell("✓", ANS, w=c.width, h=0.5, size=22, fo=0.45)
            else:
                t = tcell("✕", MUTED, w=c.width, h=0.5, size=22, fo=0.15, text_color=INK2)
            lbl.add(t.next_to(c, DOWN, buff=0.55))
        nm1 = M("input_ids", 22, QC).next_to(cells, UP, buff=0.25).align_to(cells, LEFT)
        nm2 = M("labels", 22, OC).next_to(lbl, DOWN, buff=0.2).align_to(lbl, LEFT)
        self.say(N(("办法很简单：labels 先复制一份 input_ids，", "The fix is simple: labels starts as a copy of input_ids,",
                    "办法很简单：labels 先复制一份 input ids，")),
                 FadeIn(nm1), TransformFromCopy(cells, lbl), FadeIn(nm2))
        neg = lab("-100", 34, OC, weight=BOLD).move_to([0, -2.1, 0])
        self.say(N(("再把不是回答的位置全改成 -100。", "then every position that isn't the answer is set to -100.",
                    "再把不是回答的位置，全改成负一百。")),
                 FadeIn(neg, scale=1.3), *[Indicate(l, color=MUTED) for l, (_, _, k) in zip(lbl, self.SEQ) if k != "a"])
        self.say(N(("交叉熵的 ignore_index 默认就是 -100，这些位置直接跳过。",
                    "Cross-entropy's default ignore_index is -100, so those positions are skipped.",
                    "交叉熵的 ignore index 默认就是负一百，这些位置直接跳过。")),
                 Indicate(neg, color=OC))
        self.say(N(("留下的只有回答的 4 个 token，加上结尾的 <|im_end|>。",
                    "What remains: the 4 answer tokens plus the <|im_end|> at the end.",
                    "留下的只有回答的四个 token，加上结尾的 i m end。")),
                 FadeOut(neg), *[Indicate(lbl[i], color=ANS) for i in range(14, 19)])
        self.say(N(("<|im_end|> 必须算进去，模型就是从这里学会什么时候停。",
                    "<|im_end|> must be included: that is where the model learns when to stop.",
                    "i m end 必须算进去，模型就是从这里学会什么时候停。")),
                 Circumscribe(VGroup(cells[18], lbl[18]), color=SPC))
        self.say(N(("而 <|im_start|>assistant 这几个，推理时是模板给的，不用学。",
                    "But <|im_start|>assistant is given by the template at inference, so it isn't learned.",
                    "而 i m start assistant 这几个，推理时是模板给的，不用学。")),
                 Circumscribe(VGroup(cells[11:14], lbl[11:14]), color=MUTED))
        keep = VGroup(cells, lbl, nm1, nm2)
        self.play_more(keep.animate.scale(0.82).move_to([0, 1.6, 0]), run_time=0.8)

        # loss arithmetic
        ps = VGroup(*[M(f"{p:.2f}", 24, INK) for p in PROBS]).arrange(RIGHT, buff=0.55)
        ns = VGroup(*[M(f"{x:.2f}", 24, ANS) for x in NLL])
        ps.move_to([0.6, -0.1, 0])
        for n_, p_ in zip(ns, ps):
            n_.next_to(p_, DOWN, buff=0.45)
        pl = lab("猜对的概率 p", 24, INK2).next_to(ps, LEFT, buff=0.5)
        nl_ = lab("−ln p", 24, ANS).next_to(ns, LEFT, buff=0.5).align_to(pl, RIGHT)
        self.say(N(("看这 5 个位置。假设模型给正确答案的概率是这几个数，",
                    "Look at those 5 positions. Say the model gives the right token these probabilities,",
                    "看这五个位置。假设模型给正确答案的概率，是这几个数，")),
                 FadeIn(pl), LaggedStart(*[TransformFromCopy(lbl[14 + i], ps[i]) for i in range(5)], lag_ratio=0.15))
        self.say(N(("每个位置的损失是负对数，概率越低损失越大。",
                    "each position's loss is the negative log: lower probability, bigger loss.")),
                 FadeIn(nl_), LaggedStart(*[TransformFromCopy(ps[i], ns[i]) for i in range(5)], lag_ratio=0.15))
        tot = M(f"( {' + '.join(f'{x:.2f}' for x in NLL)} ) / 5 = {LOSS:.2f}", 26, OC).move_to([0, -1.85, 0])
        self.say(N(("加起来除以 5，这条样本的损失是 0.52。", "Add them and divide by 5: this sample's loss is 0.52.",
                    "加起来除以五，这条样本的损失是零点五二。")),
                 TransformFromCopy(ns, tot))
        self.say(N(("分母只数算损失的位置，不是整条序列的长度。",
                    "The denominator counts only labelled positions, not the whole sequence length.")),
                 Indicate(tot[-9:], color=OC))
        self.wipe()

        # misconception: -100 vs attention mask
        cells2 = self.seq_row(y=-0.6)
        att = VGroup(*[CurvedArrow(cells2[16].get_top() + UP * 0.05, cells2[i].get_top() + UP * 0.05, angle=PI / 2.6,
                                   color=VC, stroke_width=2.5, tip_length=0.14) for i in (4, 7, 15)])
        wrong = card("常见误解", ["-100 的位置模型就看不见了？"], RED, size=28, width=8).move_to([0, 2.0, 0])
        self.say(N(("常见误解：设成 -100 的位置，模型就看不见了？",
                    "A common misconception: does the model stop seeing the -100 positions?",
                    "常见误解：设成负一百的位置，模型就看不见了？")),
                 FadeIn(wrong, shift=DOWN * 0.2), FadeIn(cells2))
        self.say(N(("不是。回答时，模型照样在注意力里看问题和音频。",
                    "No. While answering, the model still attends to the question and the audio.")),
                 FadeOut(wrong), LaggedStart(*[Create(a) for a in att], lag_ratio=0.3), run_time=1.8)
        rule = VGroup(
            line_of(M("labels = -100", 26, OC), T("→ 只是不算损失", size=26)),
            line_of(M("attention_mask = 0", 26, VC), T("→ 才是真的看不见", size=26)),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([0, -1.6, 0])
        self.say(N(("-100 只管损失，看不看得见归 attention_mask 管。",
                    "-100 only affects the loss; what is visible is attention_mask's job.",
                    "负一百只管损失，看不看得见，归 attention mask 管。")),
                 FadeIn(rule, shift=UP * 0.2))
        self.wipe()

        # multi-turn
        mt = VGroup(*[tcell(s, c, w=0.42, h=0.46, size=18, mono=True) for s, c in
                      [("▶", SPC), ("U", USR), ("U", USR), ("■", SPC), ("▶", SPC), ("A", ANS), ("A", ANS), ("■", SPC),
                       ("▶", SPC), ("U", USR), ("U", USR), ("■", SPC), ("▶", SPC), ("A", ANS), ("A", ANS), ("A", ANS),
                       ("■", SPC)]]).arrange(RIGHT, buff=0.06).move_to([0, 0.9, 0])
        trained = [5, 6, 7, 13, 14, 15, 16]
        lb = VGroup(*[tcell("✓" if i in trained else "✕", ANS if i in trained else MUTED, w=0.42, h=0.46, size=20,
                            fo=0.45 if i in trained else 0.15).next_to(mt[i], DOWN, buff=0.35) for i in range(len(mt))])
        r1 = lab("第一轮", 24, INK2).next_to(mt[0:8], UP, buff=0.25)
        r2 = lab("第二轮", 24, INK2).next_to(mt[8:], UP, buff=0.25)
        self.say(N(("多轮对话里，常见做法是每一轮的回答都算损失，",
                    "In multi-turn data the usual choice is to train on every turn's answer,")),
                 FadeIn(mt), FadeIn(r1), FadeIn(r2), FadeIn(lb))
        self.say(N(("也可以只算最后一轮，前面的当作上下文。", "or only the last turn, treating earlier ones as context.")),
                 *[lb[i].animate.set_opacity(0.25) for i in (5, 6, 7)])
        self.play_more(*[lb[i].animate.set_opacity(1) for i in (5, 6, 7)], run_time=0.5)
        self.wipe()
        iv = interview("labels 和 input_ids 等长，模型内部错开一位。", "非回答位置设成 -100，交叉熵跳过它们。",
                       "回答和结尾的 <|im_end|> 算损失；-100 不影响注意力。")
        self.say(N(("面试一句话：只在回答上算损失，-100 不等于看不见。",
                    "Interview line: compute loss only on the answer; -100 does not mean invisible.",
                    "面试一句话：只在回答上算损失，负一百不等于看不见。")),
                 FadeIn(iv, shift=UP * 0.2), extra=1.0)

    # ================================================================ 5  padding
    def batch_rows(self, y0=1.6, w=0.5, pad_lab="pad"):
        rows = VGroup()
        cols = [QC, VC, SC]
        for r, L in enumerate(LENS):
            row = VGroup()
            for j in range(L_MAX):
                if j < L:
                    row.add(tcell("", cols[r], w=w, h=w, fo=0.55))
                else:
                    row.add(tcell(pad_lab, MUTED, w=w, h=w, size=16 if False else 18, fo=0.12, text_color=INK2))
            row.arrange(RIGHT, buff=0.06)
            rows.add(row)
        rows.arrange(DOWN, buff=0.14).move_to([0, y0, 0])
        return rows

    def s_padding(self):
        self.section("padding 与 attention_mask", "5")
        cols = [QC, VC, SC]
        loose = VGroup()
        for r, L in enumerate(LENS):
            loose.add(VGroup(*[tcell("", cols[r], w=0.5, h=0.5, fo=0.55) for _ in range(L)]).arrange(RIGHT, buff=0.06))
        loose.arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([-1.2, 0.9, 0])
        lens = VGroup(*[lab(f"{L} 个 token", 24, cols[i]).next_to(loose[i], RIGHT, buff=0.3) for i, L in enumerate(LENS)])
        self.say(N(("一次训练不只喂一条，而是一批。看三条样本：",
                    "Training feeds a batch, not one sample at a time. Take three samples:")),
                 FadeIn(loose, lag_ratio=0.2))
        self.say(N(("长度分别是 9、6、4。", "lengths 9, 6 and 4.", "长度分别是九，六，四。")), FadeIn(lens))
        rows = self.batch_rows(y0=0.9)
        rows.align_to(loose, LEFT)
        fr5 = SurroundingRectangle(rows, color=INK2, buff=0.12, stroke_width=2)
        self.say(N(("可 GPU 上的张量必须是规整的长方形，", "But a tensor on the GPU must be a neat rectangle,")),
                 FadeOut(lens), Create(fr5))
        pads = [c for r, L in zip(rows, LENS) for c in r[L:]]
        self.say(N(("短的只能在后面补齐，这叫 padding。", "so the short ones are filled up at the end: padding.")),
                 *[FadeIn(c, shift=LEFT * 0.2) for c in pads])
        self.remove(loose)
        self.add(*[r[:L] for r, L in zip(rows, LENS)])
        self.play_more(FadeOut(loose), run_time=0.01)
        pid = lab("填的是 <|endoftext|>，编号 151643", 24, INK).move_to([0, -0.8, 0])
        self.say(N(("Qwen 用来补位的是 <|endoftext|>，编号 151643。",
                    "Qwen pads with <|endoftext|>, id 151643.",
                    "千问用来补位的是 endoftext，编号十五万一千六百四十三。")),
                 FadeIn(pid))
        am = VGroup()
        for r, L in zip(rows, LENS):
            am.add(VGroup(*[M("1" if j < L else "0", 24, VC if j < L else RED).move_to(c) for j, c in enumerate(r)]))
        self.say(N(("同时配一张 attention_mask：真 token 是 1，补的是 0。",
                    "Alongside goes an attention_mask: 1 for real tokens, 0 for padding.",
                    "同时配一张 attention mask：真 token 是一，补的是零。")),
                 FadeOut(pid), FadeIn(am), *[c[1].animate.set_opacity(0) for c in pads])
        self.say(N(("labels 里补的位置也是 -100，不算损失。", "In labels the padded positions are -100 too: no loss.",
                    "labels 里补的位置，也是负一百，不算损失。")),
                 *[Indicate(c, color=OC) for c in pads])
        self.play_more(FadeOut(am), *[c[1].animate.set_opacity(1) for c in pads], run_time=0.4)

        # attention matrix for sample 3
        g = VGroup()
        cs = 0.3
        for i in range(L_MAX):
            for j in range(L_MAX):
                ok = j <= i and j < LENS[2] and i < LENS[2]
                g.add(sq(cs - 0.03, cs - 0.03, SC if ok else PANEL2, fo=0.85 if ok else 0.6).move_to(
                    [j * cs, -i * cs, 0]))
        g.move_to([3.6, -0.55, 0])
        gt = lab("第三条的注意力矩阵", 24, SC).next_to(g, UP, buff=0.15)
        self.say(N(("看第三条的注意力：本来就是下三角，只能看前面。",
                    "Look at the third sample's attention: lower-triangular, only looking back.")),
                 VGroup(rows, fr5).animate.scale(0.8).move_to([-3.0, 0.6, 0]))
        self.play_more(FadeIn(gt), FadeIn(g, lag_ratio=0.005), run_time=1.2)
        self.say(N(("再加上 mask，后面 5 个补位的格子整行整列都被遮掉。",
                    "With the mask, the 5 padded positions are blanked out in whole rows and columns.",
                    "再加上 mask，后面五个补位的格子，整行整列都被遮掉。")),
                 Indicate(g, color=SC, scale_factor=1.03))
        waste = lab("27 格里有 8 格是白算的，约 30%", 26, RED).move_to([-3.0, -1.4, 0])
        self.say(N(("这一批 27 格里有 8 格在白算，大约 30%。",
                    "Here 8 of 27 cells are wasted work: about 30 percent.",
                    "这一批二十七格里，有八格在白算，大约百分之三十。")),
                 FadeIn(waste))
        self.wipe()

        # left vs right padding
        rr = VGroup(*[tcell("", SC, w=0.5, h=0.5, fo=0.55) for _ in range(4)],
                    *[tcell("pad", MUTED, w=0.5, h=0.5, size=18, fo=0.12, text_color=INK2) for _ in range(5)]).arrange(RIGHT, buff=0.06)
        ll = VGroup(*[tcell("pad", MUTED, w=0.5, h=0.5, size=18, fo=0.12, text_color=INK2) for _ in range(5)],
                    *[tcell("", SC, w=0.5, h=0.5, fo=0.55) for _ in range(4)]).arrange(RIGHT, buff=0.06)
        rr.move_to([0.6, 1.4, 0]); ll.move_to([0.6, -0.2, 0])
        rl = lab("训练：补在右边", 26, INK).next_to(rr, LEFT, buff=0.4)
        lt = lab("批量生成：补在左边", 26, INK).next_to(ll, LEFT, buff=0.4)
        new = tcell("新", OC, w=0.5, h=0.5, fo=0.6, mono=False).next_to(ll, RIGHT, buff=0.06)
        self.say(N(("训练时一般补在右边。", "In training, padding usually goes on the right.")), FadeIn(rr), FadeIn(rl))
        self.say(N(("批量生成时要补在左边，新 token 才能紧接着真内容往后写。",
                    "For batched generation it goes on the left, so new tokens follow the real text directly.")),
                 FadeIn(ll), FadeIn(lt))
        self.play_more(FadeIn(new, shift=LEFT * 0.3), run_time=0.6)
        self.wipe()

        # multimodal lengths vary hugely
        a = VGroup(*[tcell("", AUD, w=0.012 * 1, h=0.5, fo=0.8) for _ in range(1)])
        bar_a = sq(12.0, 0.5, AUD, fo=0.6).move_to([0, 1.2, 0])
        bar_t = sq(12.0 * 40 / 760, 0.5, USR, fo=0.7).align_to(bar_a, LEFT).shift(DOWN * 1.2)
        la = lab("30 秒音频 + 问答：光音频占位符就有 750 个", 24, AUD).next_to(bar_a, UP, buff=0.15)
        lt2 = lab("一句纯文字问答：几十个", 24, USR).next_to(bar_t, UP, buff=0.15).align_to(bar_t, LEFT)
        padr = sq(12.0 - bar_t.width, 0.5, MUTED, fo=0.15).next_to(bar_t, RIGHT, buff=0)
        self.say(N(("多模态数据更麻烦：长度差得非常多。", "Multimodal data makes it worse: lengths vary enormously.")),
                 FadeIn(bar_a), FadeIn(la))
        self.say(N(("一段 30 秒的音频，光占位符就有 750 个；",
                    "A 30-second clip alone brings 750 placeholders;",
                    "一段三十秒的音频，光占位符就有七百五十个；")),
                 Indicate(la, color=AUD))
        self.say(N(("一句纯文字问答，可能只有几十个。", "a plain text Q and A may be only a few dozen tokens.")),
                 FadeIn(bar_t), FadeIn(lt2))
        self.say(N(("两条放进同一批，短的那条几乎全是补位。", "Put both in one batch and the short one is almost all padding.")),
                 FadeIn(padr, shift=LEFT * 0.3))
        self.say(N(("能不能别补了，直接把样本首尾相接？这就是 packing。",
                    "Could we skip padding and just join samples end to end? That is packing.")),
                 Indicate(padr, color=RED), extra=0.6)

    # ================================================================ 6  packing
    def s_packing(self):
        self.section("packing：多条拼成一条，但互不偷看", "6")
        cols = [QC, VC, SC]
        rows = self.batch_rows(y0=1.3, w=0.46)
        self.say(N(("还是那三条：9、6、4。", "Same three samples: 9, 6 and 4.", "还是那三条：九，六，四。")),
                 FadeIn(rows))
        flat = VGroup(*[tcell("", cols[r], w=0.46, h=0.46, fo=0.55) for r, L in enumerate(LENS) for _ in range(L)])
        flat.arrange(RIGHT, buff=0.06).move_to([0, -0.2, 0])
        real = [c for r, L in zip(rows, LENS) for c in r[:L]]
        pads = [c for r, L in zip(rows, LENS) for c in r[L:]]
        self.say(N(("把补位全扔掉，三条首尾相接，拼成一行 19 个。",
                    "Drop the padding and join the three end to end: one row of 19.",
                    "把补位全扔掉，三条首尾相接，拼成一行十九个。")),
                 *[FadeOut(c) for c in pads], *[ReplacementTransform(a, b) for a, b in zip(real, flat)], run_time=1.6)
        zero = lab("没有一格白算", 26, VC).next_to(flat, DOWN, buff=0.35)
        self.say(N(("一格都不浪费。", "Not one cell is wasted.")), FadeIn(zero))
        self.say(N(("但直接这么拼有三个问题，一个一个看。", "But naive joining has three problems. One at a time.")),
                 FadeOut(zero), flat.animate.move_to([0, 2.5, 0]))

        # problem 1: attention leaks across samples
        cs = 0.215
        n = sum(LENS)
        owner = [r for r, L in enumerate(LENS) for _ in range(L)]
        grid = VGroup()
        for i in range(n):
            for j in range(n):
                if j <= i:
                    same = owner[i] == owner[j]
                    grid.add(sq(cs - 0.025, cs - 0.025, cols[owner[i]] if same else RED, fo=0.8 if same else 0.75)
                             .move_to([j * cs, -i * cs, 0]))
                else:
                    grid.add(sq(cs - 0.025, cs - 0.025, PANEL2, fo=0.5).move_to([j * cs, -i * cs, 0]))
        grid.move_to([-2.6, -0.5, 0])
        cross = VGroup(*[grid[i * n + j] for i in range(n) for j in range(n) if j <= i and owner[i] != owner[j]])
        for c in cross:
            c.set_fill(heat(INK2, 0.5), opacity=0.8)
        p1 = lab("问题一：注意力跨了样本", 28, RED, weight=BOLD).move_to([3.3, 1.4, 0])
        self.say(N(("问题一：普通的因果掩码是一个大三角。", "Problem one: an ordinary causal mask is one big triangle.")),
                 FadeIn(p1), FadeIn(grid, lag_ratio=0.002), run_time=1.6)
        t1 = lab("第二条的 token", 24, VC).move_to([3.3, 0.5, 0])
        t2 = lab("能看到第一条的内容", 24, RED).next_to(t1, DOWN, buff=0.2)
        self.say(N(("第二条的 token 会看到第一条的内容，", "so tokens of sample two can see sample one,")),
                 *[c.animate.set_fill(RED, opacity=0.8) for c in cross], FadeIn(t1), FadeIn(t2))
        self.say(N(("两条毫不相干的对话串了味。", "and two unrelated conversations bleed into each other.")),
                 Indicate(cross, color=RED, scale_factor=1.02))
        t3 = lab("改成块对角：各看各的", 26, VC).next_to(t2, DOWN, buff=0.45)
        self.say(N(("正确做法是块对角掩码：每条只在自己的块里看。",
                    "The fix is a block-diagonal mask: each sample looks only inside its own block.")),
                 *[c.animate.set_fill(PANEL2, opacity=0.5) for c in cross], FadeIn(t3))
        self.say(N(("这样每条样本算出来的结果，和单独喂进去一模一样。",
                    "Then every sample's result is exactly what it would be on its own.")),
                 Circumscribe(grid, color=VC, run_time=1.5))
        self.play_more(FadeOut(VGroup(p1, t1, t2, t3)), grid.animate.scale(0.8).move_to([-4.0, -0.5, 0]), run_time=0.8)

        # problem 2: positions restart
        pos = VGroup(*[M(str(k), 20, cols[r]).next_to(flat[idx], DOWN, buff=0.15)
                       for idx, (r, k) in enumerate([(r, k) for r, L in enumerate(LENS) for k in range(L)])])
        posn = M("position_ids", 22, INK2).next_to(pos, LEFT, buff=0.3)
        if posn.get_left()[0] < -6.9:
            posn.next_to(pos, DOWN, buff=0.15).align_to(pos, LEFT)
        p2 = lab("问题二：位置编号", 28, OC, weight=BOLD).move_to([2.0, 1.0, 0])
        self.say(N(("问题二：位置编号要每条从 0 重新数。", "Problem two: position ids must restart from 0 for each sample.",
                    "问题二：位置编号要每条从零重新数。")),
                 FadeIn(p2), LaggedStart(*[FadeIn(p) for p in pos], lag_ratio=0.05), run_time=1.6)
        self.say(N(("否则第三条会以为自己从第 15 个位置开始，位置编码全错了。",
                    "Otherwise sample three thinks it starts at position 15, and its positions are all wrong.",
                    "否则第三条会以为自己从第十五个位置开始，位置编码全错了。")),
                 Indicate(pos[15:], color=SC))
        cu = M("cu_seqlens = [0, 9, 15, 19]", 26, OC).move_to([2.0, 0.0, 0])
        self.say(N(("而且框架正是靠编号归零来找到每条的边界，", "And the framework finds each sample's boundary exactly where the ids reset,")),
                 *[Indicate(pos[k], color=OC, scale_factor=1.6) for k in (0, 9, 15)])
        self.say(N(("FlashAttention 把边界写成 cu_seqlens，按变长序列分别算。",
                    "FlashAttention writes the boundaries as cu_seqlens and handles each variable-length piece.",
                    "flash attention 把边界写成 cu seqlens，按变长序列分别算。")),
                 FadeIn(cu, shift=UP * 0.2))
        sd = lab("不用 FlashAttention 时，就照这些边界画出块对角掩码", 24, INK).next_to(cu, DOWN, buff=0.35)
        if sd.width > 8.6:
            sd.scale_to_fit_width(8.6)
        sd.set_x(2.0)
        self.say(N(("不用 FlashAttention 时，就照这些边界画出块对角掩码。",
                    "Without FlashAttention, these boundaries are used to build the block-diagonal mask.",
                    "不用 flash attention 时，就照这些边界画出块对角掩码。")),
                 FadeIn(sd))
        om = VGroup(lab("Omni 的位置是按时间对齐的多维编号，", 24, OC),
                    lab("所以每条先单独算好位置，再拼起来", 24, OC)).arrange(DOWN, buff=0.12)
        om.next_to(sd, DOWN, buff=0.35).set_x(2.0)
        self.say(N(("Omni 的位置是按时间对齐的多维编号，要每条先单独算好再拼。",
                    "Omni's positions are multi-dimensional and time-aligned: compute per sample, then join.")),
                 FadeIn(om))
        self.play_more(FadeOut(VGroup(p2, cu, sd, om, grid)), run_time=0.5)

        # problem 3: label across the boundary
        p3 = lab("问题三：边界上的那一次预测", 28, SC, weight=BOLD).move_to([0, 0.9, 0])
        arc = CurvedArrow(flat[8].get_bottom() + DOWN * 0.45, flat[9].get_bottom() + DOWN * 0.45, angle=PI / 1.6,
                          color=RED, stroke_width=4, tip_length=0.16)
        self.say(N(("问题三：第一条最后一个位置，会去预测第二条的第一个 token。",
                    "Problem three: the last position of sample one would predict sample two's first token.")),
                 FadeIn(p3), Create(arc))
        self.say(N(("这是两段对话的接缝，根本没有道理可学。", "That's the seam between two chats; there is nothing to learn there.")),
                 Indicate(arc, color=RED))
        lrow = VGroup()
        for idx in range(n):
            first = idx in (0, 9, 15)
            lrow.add(tcell("✕" if first else "", MUTED if first else cols[owner[idx]], w=0.46, h=0.46, size=20,
                           fo=0.15 if first else 0.35, text_color=INK2).next_to(flat[idx], DOWN, buff=1.25))
        ln = M("labels", 22, OC).next_to(lrow, LEFT, buff=0.25)
        if ln.get_left()[0] < -6.9:
            ln.next_to(lrow, DOWN, buff=0.12).align_to(lrow, LEFT)
        self.say(N(("做法是把每条第一个 token 的 label 设成 -100，这一刀就切断了。",
                    "The fix: set the label of each sample's first token to -100, and that link is cut.",
                    "做法是把每条第一个 token 的 label 设成负一百，这一刀就切断了。")),
                 FadeOut(pos), FadeIn(lrow), FadeIn(ln), FadeOut(arc, run_time=1.0), p3.animate.move_to([0, -0.6, 0]))
        dc = M("DataCollatorWithFlattening", 26, OC).move_to([0, -2.1, 0])
        self.say(N(("transformers 的 DataCollatorWithFlattening 就是这么做的：",
                    "transformers' DataCollatorWithFlattening does exactly this:",
                    "transformers 的 data collator with flattening 就是这么做的：")),
                 FadeIn(dc, shift=UP * 0.2))
        self.say(N(("拼成一行、位置每条归零、每条开头的 label 填 -100。",
                    "one row, positions restarting per sample, and -100 at the start of each sample's labels.",
                    "拼成一行，位置每条归零，每条开头的 label 填负一百。")),
                 *[Indicate(lrow[k], color=OC, scale_factor=1.4) for k in (0, 9, 15)])
        self.wipe()

        # pretraining vs SFT + greedy fixed-length bins
        a = card("预训练", ["文档之间常常只隔一个结束符，", "互相看见也问题不大"], INK2, size=24, width=5.6)
        b = card("SFT", ["每条是独立的一段对话，", "通常要求各看各的"], VC, size=24, width=5.6)
        VGroup(a, b).arrange(RIGHT, buff=0.7).move_to([0, 1.0, 0])
        self.say(N(("对比一下：预训练拼文档时，常常只隔一个结束符，",
                    "Compare: pretraining often joins documents with only an end token between them,"),
                   ("互相看见也问题不大；", "and seeing across them does little harm;")),
                 FadeIn(a, shift=RIGHT * 0.2))
        self.say(N(("SFT 每条是独立的对话，一般要求严格隔开。",
                    "in SFT each sample is its own conversation, so they are usually kept strictly apart.")),
                 FadeIn(b, shift=LEFT * 0.2))
        bins = VGroup()
        lens_demo = [[5, 3, 2], [6, 4], [4, 3, 2, 1]]
        for r, ls in enumerate(lens_demo):
            row = VGroup(*[sq(0.42 * L - 0.05, 0.42, [QC, VC, SC, OC][k % 4], fo=0.6) for k, L in enumerate(ls)]).arrange(RIGHT, buff=0.05)
            if sum(ls) < 10:
                row.add(sq(0.42 * (10 - sum(ls)) - 0.05, 0.42, MUTED, fo=0.15))
                row.arrange(RIGHT, buff=0.05)
            bins.add(row)
        bins.arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to([2.2, -1.05, 0])
        bl = lab("装箱到固定长度", 26, INK).next_to(bins, LEFT, buff=0.5)
        self.say(N(("还有一种常见做法：把样本装进固定长度的箱子，装不下的放下一行。",
                    "Another common way: pack samples into fixed-length bins, overflow goes to the next row.")),
                 FadeIn(bl), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in bins], lag_ratio=0.3), run_time=1.8)
        self.wipe()
        iv = interview("packing 省掉补位的浪费。", "要配块对角注意力、每条位置归零、", "每条开头的 label 设成 -100。")
        self.say(N(("面试一句话：packing 提速，但必须切断样本之间的注意力和预测。",
                    "Interview line: packing saves compute, but cut attention and prediction across samples.")),
                 FadeIn(iv, shift=UP * 0.2), extra=1.0)

    # ================================================================ 7  journey
    def s_journey(self):
        self.section("串起来：一条 Omni 样本的完整旅程", "7")
        stages = ["对话 JSON", "套模板", "展开占位符", "标 labels", "打包成批", "前向：嵌入 + 替换", "只在回答上算损失"]
        colsx = [INK2, USR, AUD, ANS, SC, QC, OC]
        nodes = VGroup(*[pill(s, c, size=24, mono=False, h=0.62, fo=0.2) for s, c in zip(stages, colsx)])
        top = VGroup(*nodes[:4]).arrange(RIGHT, buff=0.55)
        bot = VGroup(nodes[6], nodes[5], nodes[4]).arrange(RIGHT, buff=0.55)
        top.move_to([0, 1.6, 0])
        bot.set_y(-0.2).shift(RIGHT * (nodes[3].get_x() - nodes[4].get_x()))
        if bot.get_left()[0] < -6.8:
            VGroup(top, bot).shift(RIGHT * (-6.8 - bot.get_left()[0]))
        arrs = VGroup()
        for i in range(3):
            arrs.add(arrow(nodes[i].get_right(), nodes[i + 1].get_left(), color=INK2, buff=0.05, sw=2.5, tip=0.13))
        arrs.add(arrow(nodes[3].get_bottom(), nodes[4].get_top(), color=INK2, buff=0.08, sw=2.5, tip=0.13))
        for i in (4, 5):
            arrs.add(arrow(nodes[i].get_left(), nodes[i + 1].get_right(), color=INK2, buff=0.05, sw=2.5, tip=0.13))
        texts = [
            ("最后把整条路串一遍。一条 Omni 样本，从对话 JSON 出发，", "Let's run the whole path once. An Omni sample starts as conversation JSON,"),
            ("套上模板，变成一行带特殊 token 的字；", "the template turns it into one line with special tokens;"),
            ("处理器按音频长度和图片大小，把占位符展开成对应的个数；", "the processor expands placeholders to match audio length and image size;"),
            ("labels 只在回答和结尾的 <|im_end|> 上保留，其余是 -100；",
             "labels keep only the answer and the closing <|im_end|>; the rest is -100;",
             "labels 只在回答和结尾的 i m end 上保留，其余是负一百；"),
            ("多条样本打包成一批，注意力和位置各自隔开；", "samples are packed into a batch, with attention and positions kept apart;"),
            ("前向时查嵌入，再把编码器的向量填进占位符；", "the forward pass embeds tokens, then fills encoder vectors into the placeholders;"),
            ("最后只在回答上算交叉熵。", "and cross-entropy is computed only on the answer."),
        ]
        for i, t in enumerate(texts):
            anims = [FadeIn(nodes[i], shift=UP * 0.15)]
            if i > 0:
                anims.insert(0, GrowArrow(arrs[i - 1]) if not isinstance(arrs[i - 1], CurvedArrow) else Create(arrs[i - 1]))
            self.say(N(t), *anims)
        self.wipe()
        chk = card("自己微调 Omni 前，检查这四件事", [
            "1. 用官方的 processor 和对话模板，不要手拼",
            "2. 打印一条样本，把 input_ids 和 labels 解码出来对照看",
            "3. 截断不能切断占位符，个数要和编码器输出对上",
            "4. 打包时确认注意力和位置都按样本隔开了",
        ], OC, size=26, width=12.4).move_to([0, 0.4, 0])
        self.say(N(("自己动手微调 Omni 之前，有四件事值得先检查。",
                    "Before fine-tuning Omni yourself, check four things first.")),
                 FadeIn(chk[0]), FadeIn(chk[1][0]))
        self.say(N(("第一，用官方的 processor 和模板，别自己手拼字符串。",
                    "One: use the official processor and template; don't hand-build strings.",
                    "第一，用官方的 processor 和模板，别自己手拼字符串。")),
                 FadeIn(chk[1][1], shift=RIGHT * 0.2))
        self.say(N(("第二，打印一条样本，把 input_ids 和 labels 解码出来对照着看。",
                    "Two: print one sample and decode input_ids and labels side by side.",
                    "第二，打印一条样本，把 input ids 和 labels 解码出来，对照着看。")),
                 FadeIn(chk[1][2], shift=RIGHT * 0.2))
        self.say(N(("哪些字在算损失，一眼就能看出来对不对。", "You'll see at a glance whether the right text is in the loss.")),
                 Indicate(chk[1][2], color=OC))
        self.say(N(("第三，截断不能切断占位符。", "Three: truncation must not cut through placeholders.")),
                 FadeIn(chk[1][3], shift=RIGHT * 0.2))
        self.say(N(("第四，打包时确认注意力和位置都按样本隔开了。",
                    "Four: when packing, confirm attention and positions are separated per sample.")),
                 FadeIn(chk[1][4], shift=RIGHT * 0.2), extra=0.8)
