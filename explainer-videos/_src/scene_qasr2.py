import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
import math

# ================================================================ running example (real data)
ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets") + "/"
WAV = ASSET + "qasr_sample_24k.wav"
_D = np.load(ASSET + "qasr_sample.npz")
WAVE = _D["wave"].astype(float)
LOGMEL = _D["logmel"].astype(float)
SENT = "今天下午三点开会，记得带上电脑。"

SR, SECS, HOP, N_MEL = 16000, 5, 160, 128
N_SAMP = SR * SECS
N_FR = N_SAMP // HOP
assert WAVE.shape == (N_SAMP,) and N_SAMP == 80000
assert LOGMEL.shape == (N_MEL, N_FR) == (128, 500)
TOK_PER_S = 13
N_AUD = TOK_PER_S * (N_FR // 100)
assert N_AUD == 65
D_ENC, D_LLM = 1024, 2048

# ================================================================ Qwen3-1.7B
N_LAYER, NQ, NKV, HD, VOCAB = 28, 16, 8, 128, 151936
assert NQ * HD == D_LLM and NQ // NKV == 2
EMB_PARAMS = VOCAB * D_LLM
assert EMB_PARAMS == 311_164_928 and round(EMB_PARAMS / 1e8, 1) == 3.1

# ================================================================ prompt template
ID_IM_START, ID_IM_END, ID_EOT = 151644, 151645, 151643
ID_A_START, ID_A_END, ID_A_PAD, ID_ASR = 151669, 151670, 151676, 151704
ID_SYS, ID_USER, ID_ASSIST, ID_NL = 8948, 872, 77091, 198
PREFIX = [ID_IM_START, ID_SYS, ID_NL, ID_IM_END, ID_NL, ID_IM_START, ID_USER, ID_NL, ID_A_START]
SUFFIX = [ID_A_END, ID_IM_END, ID_NL, ID_IM_START, ID_ASSIST, ID_NL]
PROMPT = PREFIX + [ID_A_PAD] * N_AUD + SUFFIX
assert PREFIX == [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
assert SUFFIX == [151670, 151645, 198, 151644, 77091, 198]
assert len(PREFIX) == 9 and len(SUFFIX) == 6 and len(PROMPT) == 80 == 9 + 65 + 6
PAD_ROWS = [i for i, t in enumerate(PROMPT) if t == ID_A_PAD]
assert PAD_ROWS == list(range(9, 74))

# ================================================================ KV cache arithmetic (bf16)
KV_NUM = NKV * HD * 2
KV_B = KV_NUM * 2
KV_TOK = KV_B * N_LAYER
KV_80 = KV_TOK * len(PROMPT)
KV_MHA = NQ * HD * 2 * 2 * N_LAYER * len(PROMPT)
assert NKV * HD == 1024 and KV_NUM == 2048 and KV_B == 4096
assert KV_TOK == 114_688 and KV_TOK / 1024 == 112
assert KV_80 == 9_175_040 and KV_80 / 2 ** 20 == 8.75
assert KV_MHA == 2 * KV_80 and KV_MHA / 2 ** 20 == 17.5

# ================================================================ generation (drawn one character per chip)
OUT_HEAD = ["language", " Chinese", "<asr_text>"]
CHARS = list(SENT)
assert len(CHARS) == 16 and "".join(CHARS) == SENT
# illustrative probabilities (caption says so); each set sums to 1
P_LANG = [("Chinese", 0.93), ("English", 0.03), ("None", 0.02), ("其他", 0.02)]
P_JIN = [("今", 0.90), ("金", 0.05), ("进", 0.03), ("其他", 0.02)]
for _ps in (P_LANG, P_JIN):
    assert abs(sum(p for _, p in _ps) - 1) < 1e-9 and _ps[0][1] == max(p for _, p in _ps)

# ================================================================ streaming
STREAM_CHUNK = 2
ERR_OFF, ERR_STR = 2.69, 3.33
TTFT_MS = 102

# ================================================================ forced aligner
FA_MS, FA_CLASSES = 80, 3750
assert FA_CLASSES * FA_MS == 300_000
# speech in the sample runs 0.60–2.60 s (今天下午三点开会) and 2.90–4.40 s (记得带上电脑): read off the energy
_e = np.sqrt((WAVE.reshape(100, 800) ** 2).mean(1))
_on = np.where(_e > 0.02)[0]
assert abs(_on[0] * 0.05 - 0.60) < 0.051 and abs((_on[-1] + 1) * 0.05 - 4.40) < 0.051
FA_CH = list("今天下午三点开会")
FA_END_S = [0.60 + 0.25 * (k + 1) for k in range(8)]
FA_IDX = [int(t * 1000 / FA_MS + 0.5) for t in FA_END_S]
assert FA_IDX == [11, 14, 17, 20, 23, 26, 29, 33]
assert abs(FA_IDX[-1] * FA_MS / 1000 - 2.64) < 1e-9
AAS = [("Qwen3-ForcedAligner", 42.9), ("NFA", 129.8), ("WhisperX", 133.2)]
assert round(1 - 42.9 / 133.2, 2) == 0.68

# ================================================================ results
RES = [("LibriSpeech clean", "WER", "1.63"), ("LibriSpeech other", "WER", "3.38"),
       ("AISHELL-2", "CER", "2.71"), ("WenetSpeech 会议", "CER", "5.88"), ("语种识别准确率", "", "97.9%")]


# ================================================================ drawing helpers
def n2(x, nd=2):
    return f"{x:.{nd}f}"


def lab(text, size=24, color=INK, **kw):
    assert size >= 22, text
    return T(text, size=size, color=color, **kw)


def mlab(text, size=24, color=INK, **kw):
    assert size >= 20, text
    return M(text, size=size, color=color, **kw)


def chip(text, color=QC, size=22, mono=True, pad=0.2, h=0.56, fo=0.16):
    t = (M if mono else T)(text, size, INK)
    r = RoundedRectangle(corner_radius=0.08, width=t.width + 2 * pad, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    t.move_to(r)
    return VGroup(r, t)


def tok(text, tid=None, color=QC, size=22, mono=True, h=None, pad=0.16, minw=0.5):
    """token chip: token text on top, its id below (optional)."""
    t = (M if mono else T)(text, size, INK)
    parts = [t]
    if tid is not None:
        parts.append(M(str(tid), 22, color))
    g = VGroup(*parts).arrange(DOWN, buff=0.12)
    w = max(minw, g.width + 2 * pad)
    hh = h if h is not None else g.height + 0.26
    r = RoundedRectangle(corner_radius=0.08, width=w, height=hh, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=0.14)
    g.move_to(r)
    if tid is not None:
        t.move_to([r.get_center()[0], r.get_top()[1] - 0.25, 0])
        parts[1].move_to([r.get_center()[0], r.get_bottom()[1] + 0.22, 0])
    return VGroup(r, *parts)


def mbox(label, w, h, color, size=24, fill=0.18, mono=False):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fill)
    t = (M if mono else T)(label, size=size, color=INK)
    assert t.width <= w * 0.95, label
    return VGroup(r, t.move_to(r))


def mbox2(l1, l2, w, h, color, s1=24, s2=22):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=0.16)
    g = VGroup(T(l1, s1, INK, weight=BOLD), T(l2, s2, INK)).arrange(DOWN, buff=0.14)
    assert g.width <= w * 0.95, l1
    return VGroup(r, g.move_to(r))


def hbar(w, color, h=0.42, op=0.85):
    return Rectangle(width=max(0.04, w), height=h, stroke_width=0, fill_color=color, fill_opacity=op)


def tint(c, t):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), t)


def card(head, lines, color, size=26, width=12.0):
    h = T(head, size=28, color=color, weight=BOLD)
    body = [T(l, size=size, color=c) for l, c in lines]
    g = VGroup(h, *body).arrange(DOWN, buff=0.24, aligned_edge=LEFT)
    if g.width > width:
        assert width / g.width >= 22 / size, head
        g.scale_to_fit_width(width)
    fr = SurroundingRectangle(g, color=color, buff=0.3, corner_radius=0.12, stroke_width=2.5)
    fr.set_fill(PANEL, opacity=0.97)
    return VGroup(fr, g)


def misc(wrong, rights):
    return card("常见误解", [("✗  " + wrong, INK)] + [(("✓  " if i == 0 else "    ") + r, VC) for i, r in enumerate(rights)], RED)


def interview(*lines):
    return card("面试这样说", [(l, INK) for l in lines], OC)


def recap(*lines):
    return card("小结", [("· " + l, INK) for l in lines], VC)


def envelope(y, x0, x1, yc, ys, color, nb=400):
    b = np.asarray(y).reshape(nb, -1)
    hi, lo = b.max(1), b.min(1)
    xs = np.linspace(x0, x1, nb)
    pts = [[xs[i], yc + ys * hi[i], 0] for i in range(nb)] + [[xs[i], yc + ys * lo[i], 0] for i in range(nb - 1, -1, -1)]
    return Polygon(*pts, stroke_width=0, fill_color=color, fill_opacity=0.85)


_CM = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in
                ["#151830", "#272c78", "#4f58cc", "#8b96ff", "#f2b84b", "#fff1c9"]], float)
_CG = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in
                ["#10241f", "#145c47", "#2a9c76", "#3fd3a0", "#bff5df"]], float)


def cmap(v, tab=_CM):
    v = np.clip(np.asarray(v, float), 0, 1) * (len(tab) - 1)
    i = np.minimum(v.astype(int), len(tab) - 2)
    f = (v - i)[..., None]
    return (tab[i] * (1 - f) + tab[i + 1] * f).astype(np.uint8)


def img(arr, w, h):
    m = ImageMobject(arr)
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    m.stretch_to_fit_width(w); m.stretch_to_fit_height(h)
    return m


_MLO, _MHI = LOGMEL.min(), LOGMEL.max()
MEL_IMG = cmap((LOGMEL[::-1] - _MLO) / (_MHI - _MLO))

# illustrative embedding rows (80 tokens x 64 shown columns); equal ids give equal rows
_rng = np.random.default_rng(7)
_EMB = {t: _rng.standard_normal(64) for t in sorted(set(PROMPT))}
EMB_ROWS = np.stack([_EMB[t] for t in PROMPT])
assert np.allclose(EMB_ROWS[9], EMB_ROWS[73]) and np.allclose(EMB_ROWS[0], EMB_ROWS[5])
_pj = _rng.standard_normal((N_AUD, 64))
_pj = (_pj + np.roll(_pj, 1, 0) + np.roll(_pj, -1, 0)) / 1.6
PROJ_ROWS = _pj


def emb_img(rows, tab=_CM):
    return cmap((np.asarray(rows) + 2.4) / 4.8, tab)


EMB_IMG = emb_img(EMB_ROWS)
PROJ_IMG = emb_img(PROJ_ROWS, _CG)
FULL_ROWS = EMB_ROWS.copy()
FULL_IMG = np.concatenate([emb_img(EMB_ROWS[:9]), PROJ_IMG, emb_img(EMB_ROWS[74:])], 0)
assert FULL_IMG.shape[:2] == (80, 64)


def strip(n, w, h, color, op=0.75, w_frac=0.72):
    bw = w / n
    return VGroup(*[Rectangle(width=bw * w_frac, height=h, stroke_width=0, fill_color=color, fill_opacity=op)
                    .move_to([i * bw, 0, 0]) for i in range(n)])


def layer_stack(n, w, lh, gap, color=QC):
    return VGroup(*[Rectangle(width=w, height=lh, stroke_color=color, stroke_width=1.2, fill_color=color,
                              fill_opacity=0.28) for _ in range(n)]).arrange(UP, buff=gap)


EXTRA_CUT = 0.0


class QwenASR2(Explainer):
    VIDEO_NAME = "qasr2"

    def say(self, text, *anims, card=False, **kw):
        assert len(text) <= 52, (len(text), text)
        super().say(text, *anims, **kw)
        self._check(text)

    def sayq(self, text, first, *rest, extra=0.0):
        """One caption, several animation phases in sequence."""
        t0 = self.renderer.time
        anims, rt = first
        self.say(text, *anims, run_time=rt, hold=0.01)
        for anims, rt in rest:
            self.play_more(*anims, run_time=rt)
        left = reading_time(text) + extra - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        s0, e0, txt = self.caps[-1]
        self.caps[-1] = (s0, self.renderer.time, txt)

    def _check(self, text):
        for m in self.mobjects:
            if m is self.cap or m is self.sec:
                continue
            l, r, b, t = m.get_left()[0], m.get_right()[0], m.get_bottom()[1], m.get_top()[1]
            if l < -6.7 or r > 6.7 or b < -2.6 or t > 3.05:
                print(f"BOUNDS [{text[:16]}] {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")

    def show_card(self, text, cd, extra=1.0):
        self.say(text, FadeIn(cd, shift=UP * 0.15), run_time=0.8, extra=extra)

    def end_recap(self, rtext, rc, itext=None, iv=None):
        self.wipe()
        if iv is None:
            rc.move_to([0, 0.3, 0])
            self.show_card(rtext, rc, extra=0.8)
            return
        g = VGroup(rc, iv).arrange(DOWN, buff=0.35)
        if g.height > 5.0:
            g.scale_to_fit_height(5.0)
        g.move_to([0, 0.4, 0])
        self.show_card(rtext, rc, extra=0.4)
        self.show_card(itext, iv, extra=0.8)

    def tear_down(self):
        print(f"TOTAL_TIME {self.renderer.time:.1f}  SAYS {len([c for c in self.caps if c[2]])}")
        super().tear_down()

    def construct(self):
        only = os.environ.get("QASR2_ONLY")          # draft helper: QASR2_ONLY=1,3,end renders only those parts
        pick = set(only.split(",")) if only else None
        if pick is None or "title" in pick:
            self.title_card("Qwen3-ASR 语音转文字（下）：大模型怎么把 65 个向量写成文字",
                            "提示模板 · 占位符替换 · 预填充 · 逐字生成 · 上下文 · 流式 · 时间戳 · 训练")
        secs = [self.s1, self.s2, self.s3, self.s4, self.s5, self.s6, self.s7, self.s8, self.s9]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "65 个声音向量按占位符位置换进 80 个 token 的聊天模板",
            "预填充一次算完提示，KV cache 每 token 约 112 KiB（GQA 省一半）",
            "自回归 + 贪心：先写语种，再写 asr_text 和正文，遇 im_end 停",
            "system 段放人名、术语做上下文偏置，模型不听其中的指令",
            "流式：每 2 秒重跑，最近 4 块可改；时间戳交给 ForcedAligner",
            "四阶段训练，最后 GSPO 强化学习；大模型当解码器是关键区别",
        ])

    # ================================================================ 1
    def s1(self):
        self.section("上集回顾 · 认识 Qwen3-1.7B", "1")
        yc = 0.75
        sent = VGroup(lab("例句：", 28, INK2), lab(SENT, 30, INK, weight=BOLD)).arrange(RIGHT, buff=0.2).move_to([0, 2.6, 0])
        X = [-5.2, -1.85, 1.5, 4.85]
        wv = envelope(WAVE / 0.8, X[0] - 1.2, X[0] + 1.2, yc, 0.8, QC)
        base = Line([X[0] - 1.2, yc, 0], [X[0] + 1.2, yc, 0], color=LINE, stroke_width=2)
        mel = img(MEL_IMG, 2.2, 1.7).move_to([X[1], yc, 0])
        s1 = strip(65, 2.2, 0.85, VC, w_frac=0.5).move_to([X[2], yc, 0])
        s2 = strip(65, 2.2, 1.7, OC, w_frac=0.5).move_to([X[3], yc, 0])
        labs = []
        for x, a, b, c in ((X[0], "80000 个样本", "16 kHz × 5 秒", QC), (X[1], "128 × 500", "log-mel 图", INK),
                           (X[2], "65 × 1024", "编码器输出", VC), (X[3], "65 × 2048", "投影器输出", OC)):
            labs.append(VGroup(lab(a, 24, c, weight=BOLD), lab(b, 22, INK)).arrange(DOWN, buff=0.12).move_to([x, yc - 1.45, 0]))
        arrs, alabs = [], []
        for i, t in enumerate(["切帧", "编码器", "投影器"]):
            a = arrow([X[i] + (1.25 if i == 0 else 1.15), yc, 0], [X[i + 1] - 1.15, yc, 0], color=INK2)
            arrs.append(a)
            alabs.append(lab(t, 22, INK).next_to(a, UP, buff=0.12))
        head = Line([X[0] - 1.2, yc - 0.85, 0], [X[0] - 1.2, yc + 0.85, 0], color=OC, stroke_width=4)
        self.say("上集我们把这句 5 秒的话变成了一串向量。先听一遍原声。",
                 FadeIn(sent), FadeIn(wv), Create(base), run_time=1.0)
        self.add(head)
        self.play_clip(WAV, 5.0, head.animate.shift(RIGHT * 2.4))
        self.remove(head)
        self.say("5 秒共 80000 个样本；每 10 毫秒一帧，得到 128 乘 500 的 log-mel。",
                 FadeIn(labs[0], shift=UP * 0.1), GrowArrow(arrs[0]), FadeIn(alabs[0]), FadeIn(mel),
                 FadeIn(labs[1], shift=UP * 0.1), run_time=1.2)
        self.say("编码器每秒压出 13 个向量，共 65 个；投影器再拉宽到 2048 维。",
                 GrowArrow(arrs[1]), FadeIn(alabs[1]), FadeIn(s1), FadeIn(labs[2], shift=UP * 0.1), run_time=1.0)
        self.play_more(GrowArrow(arrs[2]), FadeIn(alabs[2]), FadeIn(s2), FadeIn(labs[3], shift=UP * 0.1), run_time=1.0)
        goal = VGroup(chip("65 × 2048", OC, 24, h=0.62), arrow(ORIGIN, RIGHT * 0.9, color=INK2),
                      mbox("大模型", 1.8, 0.62, QC, 24), arrow(ORIGIN, RIGHT * 0.9, color=INK2),
                      lab("一行文字", 26, OC, weight=BOLD)).arrange(RIGHT, buff=0.2).move_to([0, -2.1, 0])
        self.say("这一集讲：大模型怎样把这 65 个向量写成一行字。",
                 FadeIn(goal, shift=UP * 0.1), run_time=0.9, extra=0.5)
        self.wipe()

        # ---- token, vocabulary, embedding
        exs = [("今", False, "汉字"), ("会", False, "汉字"), ("language", True, "英文词"),
               ("<|im_start|>", True, "特殊记号"), ("\\n", True, "换行符")]
        chips = VGroup(*[tok(t, None, OC if not m else QC, size=26 if not m else 24, mono=m, h=0.7, minw=0.8)
                         for t, m, _ in exs]).arrange(RIGHT, buff=0.55).move_to([0, 2.45, 0])
        clabs = VGroup(*[lab(d, 22, INK).next_to(c, DOWN, buff=0.15) for c, (_, _, d) in zip(chips, exs)])
        self.say("token 是大模型读写的最小单位：汉字、英文词、特殊记号都可以。",
                 FadeIn(chips, lag_ratio=0.15), FadeIn(clabs), run_time=1.0)
        rows_def = [("…", "…"), ("198", "\\n"), ("872", "user"), ("8948", "system"),
                    ("151644", "<|im_start|>"), ("151676", "<|audio_pad|>"), ("…", "…")]
        rh, y0 = 0.44, 0.62
        hdr = VGroup(lab("id", 22, INK2).move_to([-5.45, y0 + 0.5, 0]), lab("token", 22, INK2).move_to([-3.2, y0 + 0.5, 0]))
        vt = VGroup()
        for k, (i_, t_) in enumerate(rows_def):
            y = y0 - k * rh
            bg = Rectangle(width=4.6, height=rh - 0.05, stroke_width=0, fill_color=PANEL2, fill_opacity=1).move_to([-4.2, y, 0])
            vt.add(VGroup(bg, M(i_, 22, QC).move_to([-5.45, y, 0]), M(t_, 22, INK).move_to([-3.2, y, 0])))
        vtitle = lab("词表：151936 个 token", 26, QC, weight=BOLD).move_to([-4.2, 1.62, 0])
        hl = SurroundingRectangle(vt[2], color=OC, buff=0.04, stroke_width=3)
        self.say("所有 token 列成词表，共 151936 个；每个有编号 id，user 是 872。",
                 FadeOut(clabs), chips.animate.scale(0.8).move_to([0, 2.55, 0]),
                 FadeIn(vtitle), FadeIn(hdr), FadeIn(vt, lag_ratio=0.1), run_time=1.0)
        self.play_more(Create(hl), run_time=0.5)
        emb = VGroup()
        e_rng = np.random.default_rng(3)
        for k in range(len(rows_def)):
            y = y0 - k * rh
            vals = e_rng.uniform(0.1, 1.0, 10) if rows_def[k][0] != "…" else None
            for j in range(10):
                c = tint(OC, vals[j]) if vals is not None else PANEL2
                emb.add(Rectangle(width=0.36, height=rh - 0.08, stroke_width=0, fill_color=c, fill_opacity=1)
                        .move_to([-1.45 + j * 0.42, y, 0]))
        etitle = lab("每行 2048 个数", 26, OC, weight=BOLD).move_to([0.44, 1.62, 0])
        rowhl = SurroundingRectangle(VGroup(vt[2], emb[20:30]), color=VC, buff=0.04, stroke_width=3)
        note = VGroup(lab("id = 872", 26, VC, weight=BOLD), lab("取出第 872 行", 26, INK),
                      lab("得到 2048 个数", 26, INK), lab("这就是嵌入", 26, OC, weight=BOLD)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([4.6, 0.0, 0])
        self.say("嵌入就是查表：每个 token 一行 2048 个数，训练学出来的；id 是几就取第几行。",
                 FadeOut(hl), FadeIn(emb, lag_ratio=0.01), FadeIn(etitle), run_time=1.2)
        self.play_more(Create(rowhl), FadeIn(note, shift=LEFT * 0.15), run_time=1.0)
        self.wait(2.2)
        self.wipe()

        # ---- model overview
        stack = layer_stack(N_LAYER, 3.0, 0.1, 0.035).move_to([-3.9, 0.15, 0])
        stl = lab("Qwen3-1.7B", 28, QC, weight=BOLD).next_to(stack, UP, buff=0.2)
        nl = lab("28 层", 26, INK).next_to(stack, LEFT, buff=0.15)
        specs = [("28 层，每层宽 2048", INK), ("16 个查询头，每头 128 维", INK), ("8 组 K V 共享（GQA）", QC),
                 ("词表 151936", INK), ("输入嵌入和输出层共用一张表", OC), ("因果注意力：只能看前面", VC)]
        sp = VGroup(*[lab(t, 28, c) for t, c in specs]).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([2.2, 0.2, 0])
        self.say("写字的是 Qwen3-1.7B：28 层，每个 token 在每层都是 2048 个数。",
                 FadeIn(stack, lag_ratio=0.03), FadeIn(stl), FadeIn(nl), FadeIn(sp[0], shift=LEFT * 0.1), run_time=1.2)
        self.say("16 个查询头，每头 128 维，正好 2048。剩下几条逐个看。",
                 FadeIn(sp[1:], shift=LEFT * 0.1, lag_ratio=0.2), run_time=1.2, extra=0.3)
        self.wipe()

        # ---- GQA
        qb = VGroup(*[mbox(str(i + 1), 0.64, 0.6, QC, 22, mono=True) for i in range(NQ)]).arrange(RIGHT, buff=0.12)
        qb.move_to([0, 1.5, 0])
        ql = lab("16 个查询头 Q", 26, QC, weight=BOLD).next_to(qb, UP, buff=0.25)
        kvb = VGroup()
        for g in range(NKV):
            b = mbox(f"K V {g + 1}", 1.4, 0.7, KC, 22, mono=True)
            b.move_to([(qb[2 * g].get_center()[0] + qb[2 * g + 1].get_center()[0]) / 2, -0.55, 0])
            kvb.add(b)
        kvl = lab("8 组 K 和 V：每组给两个查询头共用", 26, KC, weight=BOLD).next_to(kvb, DOWN, buff=0.3)
        links = VGroup(*[Line(qb[i].get_bottom(), kvb[i // 2].get_top(), color=INK2, stroke_width=2) for i in range(NQ)])
        self.say("GQA：普通多头注意力每头配一组 K V；这里只有 8 组，两头共用一组。",
                 FadeIn(qb, lag_ratio=0.05), FadeIn(ql), FadeIn(kvb, lag_ratio=0.05), Create(links), FadeIn(kvl), run_time=1.4)
        half = lab("要存的 K 和 V 少一半", 28, OC, weight=BOLD).move_to([0, -2.15, 0])
        self.say("查询头还是 16 个，但要存的 K V 少了一半。",
                 Indicate(kvb, color=OC, scale_factor=1.05), FadeIn(half, shift=UP * 0.1), run_time=1.2, extra=0.3)
        self.wipe()

        # ---- tied embeddings
        E = Rectangle(width=2.6, height=3.6, stroke_color=OC, stroke_width=2.5, fill_color=OC, fill_opacity=0.12).move_to([0, 0.35, 0])
        Et = VGroup(lab("嵌入表", 26, OC, weight=BOLD), lab("151936 行", 24, INK), lab("× 2048 列", 24, INK)
                    ).arrange(DOWN, buff=0.15).move_to(E)
        rowE = Rectangle(width=2.6, height=0.14, stroke_width=0, fill_color=VC, fill_opacity=0.9).move_to([0, 1.55, 0])
        inp = VGroup(lab("输入", 28, VC, weight=BOLD), lab("id → 取出一行", 24, INK)).arrange(DOWN, buff=0.15).move_to([-4.3, 1.55, 0])
        ia = arrow(inp.get_right() + RIGHT * 0.1, rowE.get_left(), color=VC)
        outp = VGroup(lab("输出", 28, KC, weight=BOLD), lab("h 和每一行做点积", 24, INK),
                      lab("→ 151936 个分数", 24, INK)).arrange(DOWN, buff=0.15).move_to([4.3, -0.4, 0])
        oa = arrow(E.get_right() + DOWN * 0.75, outp.get_left() + LEFT * 0.1, color=KC)
        self.say("输入按 id 取一行；输出时拿最后的向量 h，和同一张表每行做点积。",
                 FadeIn(E), FadeIn(Et), FadeIn(inp), GrowArrow(ia), FadeIn(rowE), GrowArrow(oa), FadeIn(outp), run_time=1.4)
        save = lab("151936 × 2048 ≈ 3.1 亿个数，只存一份", 28, OC, weight=BOLD).move_to([0, -2.15, 0])
        self.say("得到 151936 个分数。共用一张表叫 tied embeddings，省约 3.1 亿个数。",
                 FadeIn(save, shift=UP * 0.1), run_time=0.8, extra=0.3)
        self.wipe()

        # ---- causal attention
        n = 6
        cs = list("今天下午三点")
        cw = 0.62
        grid = VGroup()
        for i in range(n):
            for j in range(n):
                ok = j <= i
                grid.add(Square(cw - 0.06, stroke_color=LINE, stroke_width=1.5, fill_color=VC if ok else PANEL,
                                fill_opacity=0.6 if ok else 1).move_to([-3.2 + j * cw, 1.6 - i * cw, 0]))
        rl = VGroup(*[T(c, 24, INK).move_to([-3.2 - 0.6, 1.6 - i * cw, 0]) for i, c in enumerate(cs)])
        cl = VGroup(*[T(c, 24, INK).move_to([-3.2 + j * cw, 1.6 + 0.58, 0]) for j, c in enumerate(cs)])
        tq = lab("谁在看 ↓", 24, INK2).next_to(rl, LEFT, buff=0.2)
        tk = lab("被看 →", 24, INK2).next_to(cl, UP, buff=0.12)
        expl = VGroup(lab("绿色：可以看", 26, VC), lab("暗色：看不到（在后面）", 26, INK),
                      lab("第 4 行“午”只看", 26, INK), lab("今、天、下、午", 26, OC, weight=BOLD)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([3.2, 0.3, 0])
        r4 = SurroundingRectangle(VGroup(*grid[18:24]), color=OC, buff=0.04, stroke_width=3)
        self.say("因果注意力：每个 token 只看自己和前面的。后面的字本来还没写。",
                 FadeIn(grid, lag_ratio=0.01), FadeIn(rl), FadeIn(cl), FadeIn(tq), FadeIn(tk), FadeIn(expl[:2]), run_time=1.2)
        self.play_more(Create(r4), FadeIn(expl[2:]), run_time=0.8)
        self.end_recap("小结：这 65 个向量，接下来交给 28 层、宽 2048 的 Qwen3-1.7B。",
                       recap("token 是最小单位；嵌入 = 按 id 取一行 2048 个数",
                             "Qwen3-1.7B：28 层，16 个查询头共享 8 组 K V（GQA）",
                             "输入嵌入和输出层共用一张表；注意力只看前面"))

    # ================================================================ 2
    def s2(self):
        self.section("提示模板：把音频包进一段对话", "2")
        H = 0.86
        x0 = -6.35

        def line(items, y):
            g = VGroup(*[tok(t, i, c, h=H, minw=0.62) for t, i, c in items]).arrange(RIGHT, buff=0.1)
            g.move_to([0, y, 0]).align_to([x0, 0, 0], LEFT)
            return g
        P, Q, G, X_ = PURPLE, QC, VC, XC
        L1 = line([("<|im_start|>", ID_IM_START, P), ("system", ID_SYS, Q), ("\\n", ID_NL, X_),
                   ("<|im_end|>", ID_IM_END, P), ("\\n", ID_NL, X_)], 2.5)
        L2 = line([("<|im_start|>", ID_IM_START, P), ("user", ID_USER, Q), ("\\n", ID_NL, X_),
                   ("<|audio_start|>", ID_A_START, G)], 1.58)
        pads = VGroup(*[Rectangle(width=0.095, height=0.42, stroke_width=0, fill_color=SC, fill_opacity=0.8)
                        for _ in range(N_AUD)]).arrange(RIGHT, buff=0.03)
        pads.move_to([0, 0.9, 0]).align_to([x0 + 0.05, 0, 0], LEFT)
        padl = VGroup(M("<|audio_pad|>", 22, INK), M("151676", 22, SC), lab("× 65", 24, SC, weight=BOLD)
                      ).arrange(RIGHT, buff=0.25).next_to(pads, DOWN, buff=0.12).align_to(pads, LEFT)
        L4 = line([("<|audio_end|>", ID_A_END, G), ("<|im_end|>", ID_IM_END, P), ("\\n", ID_NL, X_)], -0.3)
        L5 = line([("<|im_start|>", ID_IM_START, P), ("assistant", ID_ASSIST, Q), ("\\n", ID_NL, X_)], -1.2)
        assert len(L1) + len(L2) == 9 and len(L4) + len(L5) == 6

        def seg(top, bot, text, color):
            x = 3.0
            ln = Line([x, top, 0], [x, bot, 0], color=color, stroke_width=5)
            t = lab(text, 26, color, weight=BOLD).next_to(ln, RIGHT, buff=0.2)
            return VGroup(ln, t)
        sg1 = seg(L1.get_top()[1], L1.get_bottom()[1], "system 段", QC)
        sg2 = seg(L2.get_top()[1], L4.get_bottom()[1], "user 段", VC)
        sg3 = seg(L5.get_top()[1], L5.get_bottom()[1], "assistant 段", OC)
        self.say("大模型按聊天格式训练，输入要包成对话：system、user、assistant 三段。",
                 FadeIn(sg1), FadeIn(sg2), FadeIn(sg3), run_time=1.0)
        hs = VGroup(SurroundingRectangle(L1[0], color=OC, buff=0.05), SurroundingRectangle(L1[3], color=OC, buff=0.05))
        self.say("格子上是 token，下是 id。每段以 im_start 开头、im_end 结尾。",
                 FadeIn(L1, lag_ratio=0.15), run_time=1.0)
        self.play_more(Create(hs), run_time=0.6)
        self.say("system 段这次是空的，马上就结束。以后它能放上下文。",
                 FadeOut(hs), Indicate(L1[1], color=QC), run_time=0.9)
        self.say("user 段放音频：先由 audio_start 标出声音开始。",
                 FadeIn(L2, lag_ratio=0.15), run_time=1.0)
        self.say("再放 65 个 audio_pad 占位，id 151676：大模型只认 token，先占座再填声音。",
                 FadeIn(pads, lag_ratio=0.02), FadeIn(padl), run_time=1.4)
        self.say("audio_end 结束声音；最后是 assistant 加换行，模型从这里开始写。",
                 FadeIn(L4, lag_ratio=0.15), run_time=1.0)
        self.play_more(FadeIn(L5, lag_ratio=0.15), run_time=1.0)
        pre = VGroup(*[SurroundingRectangle(c, color=QC, buff=0.03, stroke_width=3) for c in [*L1, *L2]])
        suf = VGroup(*[SurroundingRectangle(c, color=OC, buff=0.03, stroke_width=3) for c in [*L4, *L5]])
        cnt = VGroup(lab("前缀", 26, QC, weight=BOLD), M("9", 30, QC), M("+", 30, INK), lab("占位", 26, SC, weight=BOLD),
                     M("65", 30, SC), M("+", 30, INK), lab("后缀", 26, OC, weight=BOLD), M("6", 30, OC), M("=", 30, INK),
                     M("80", 34, INK), lab("个 token", 26, INK)).arrange(RIGHT, buff=0.16).move_to([-1.6, -2.15, 0])
        self.sayq("数一数：前缀 9 个，占位 65 个，后缀 6 个，一共 80 个 token。",
                  ([Create(pre)], 0.7), ([Create(suf)], 0.7), ([FadeIn(cnt, shift=UP * 0.1)], 0.6), extra=0.8)
        self.end_recap("小结：提示是聊天格式，80 个 token 里有 65 个是留给声音的座位。",
                       recap("system / user / assistant 三段，用 im_start、im_end 分隔",
                             "音频位置：audio_start + 65 个 audio_pad + audio_end",
                             "9 + 65 + 6 = 80 个 token；system 段可放上下文"))

    # ================================================================ 3
    def s3(self):
        self.section("占位符替换：把声音放进座位", "3")
        ids = M("[151644, 8948, 198, …, 151669, 151676 × 65, 151670, …, 77091, 198]", 22, INK).move_to([0, 2.65, 0])
        cx, w, top, bot = -0.2, 4.0, 2.0, -2.45
        rh = (top - bot) / 80
        mat = img(EMB_IMG, w, top - bot).move_to([cx, (top + bot) / 2, 0])
        ya = lambda r: top - (r + 0.5) * rh
        da = arrow([cx, 2.45, 0], [cx, top + 0.05, 0], color=INK2, buff=0.02)
        dal = lab("查嵌入表", 22, INK).next_to(da, RIGHT, buff=0.15)
        lx = cx - w / 2 - 0.15

        def side(r0, r1, text, color):
            ln = Line([lx, top - r0 * rh, 0], [lx, top - r1 * rh, 0], color=color, stroke_width=5)
            t = lab(text, 24, color, weight=BOLD).next_to(ln, LEFT, buff=0.15)
            return VGroup(ln, t)
        sp = side(0, 9, "前缀 9 行", QC)
        sa = side(9, 74, "65 行 audio_pad", SC)
        ss = side(74, 80, "后缀 6 行", OC)
        shp = VGroup(M("80 × 2048", 26, INK), lab("每个 token 一行", 24, INK)).arrange(DOWN, buff=0.12).move_to([4.6, -1.3, 0])
        self.say("第一步，80 个 id 都去嵌入表查一行，得到 80 乘 2048 的矩阵。",
                 FadeIn(ids), GrowArrow(da), FadeIn(dal), run_time=0.8)
        self.play_more(FadeIn(mat), FadeIn(shp), FadeIn(sp), FadeIn(ss), run_time=0.8)
        padbox = Rectangle(width=w + 0.06, height=65 * rh, stroke_color=SC, stroke_width=3).move_to([cx, top - 41.5 * rh, 0])
        self.say("中间 65 行一模一样：都是占位符的嵌入，没有这段声音的信息。",
                 FadeIn(sa), Create(padbox), run_time=0.9, extra=0.3)
        pj = img(PROJ_IMG, 1.6, 65 * rh).move_to([5.3, top - 41.5 * rh + 0.0, 0])
        pjl = VGroup(lab("投影器输出", 24, VC, weight=BOLD), M("65 × 2048", 24, VC)).arrange(DOWN, buff=0.1).next_to(pj, UP, buff=0.15)
        self.say("拿来投影器输出的 65 个声音向量，正好 65 乘 2048。",
                 FadeOut(shp), FadeIn(pj, shift=LEFT * 0.2), FadeIn(pjl), run_time=1.0)
        tgt = img(PROJ_IMG, w, 65 * rh).move_to(padbox)
        shp2 = VGroup(M("80 × 2048", 26, INK), lab("形状不变", 24, INK), lab("中间 65 行是声音", 24, VC)
                      ).arrange(DOWN, buff=0.12).move_to([4.6, 0.3, 0])
        self.say("把 id 等于 151676 的 65 行整行覆盖成声音向量，形状还是 80 乘 2048。",
                 Transform(pj, tgt), FadeOut(pjl), run_time=1.6)
        sa2 = lab("65 行声音向量", 24, VC, weight=BOLD).next_to(sa[0], LEFT, buff=0.15)
        self.play_more(FadeIn(shp2), padbox.animate.set_stroke(VC), sa[0].animate.set_color(VC),
                       Transform(sa[1], sa2), run_time=0.7)
        bs = Rectangle(width=w + 0.06, height=rh * 1.4, stroke_color=OC, stroke_width=3).move_to([cx, ya(8), 0])
        be = Rectangle(width=w + 0.06, height=rh * 1.4, stroke_color=OC, stroke_width=3).move_to([cx, ya(74), 0])
        bsl = M("<|audio_start|>", 22, OC).next_to(bs, RIGHT, buff=0.2)
        bel = M("<|audio_end|>", 22, OC).next_to(be, RIGHT, buff=0.2)
        self.say("audio_start 和 audio_end 像一对括号，标出声音的起点和终点。",
                 FadeOut(shp2), Create(bs), Create(be), FadeIn(bsl), FadeIn(bel), run_time=1.0, extra=0.3)
        self.wipe()
        cd = misc("声音先被识别成文字 token，再交给大模型", ["声音以向量的形式直接坐进序列",
                                                    "大模型读到的是 65 个连续向量，不是 65 个字"]).move_to([0, 0.3, 0])
        self.show_card("常见误解：声音不是先变成文字，而是以向量形式直接坐进序列。", cd, extra=0.8)
        self.end_recap("小结：查表得到 80 行，再把 65 个占位行整行换成声音向量。",
                       recap("80 个 id 查嵌入表 → 80 × 2048",
                             "id = 151676 的 65 行被投影器输出整行覆盖",
                             "audio_start / audio_end 标出声音的边界"))

    # ================================================================ 4
    def s4(self):
        self.section("预填充和 KV cache", "4")
        m_in = img(FULL_IMG, 1.6, 3.2).move_to([-5.1, 0.2, 0])
        l_in = M("80 × 2048", 24, INK).next_to(m_in, DOWN, buff=0.15)
        stack = layer_stack(N_LAYER, 2.8, 0.085, 0.03).move_to([-1.0, 0.2, 0])
        sl = lab("28 层", 26, QC, weight=BOLD).next_to(stack, UP, buff=0.15)
        m_out = img(emb_img(np.random.default_rng(11).standard_normal((80, 64))), 1.6, 3.2).move_to([3.0, 0.2, 0])
        l_out = M("80 × 2048", 24, INK).next_to(m_out, DOWN, buff=0.15)
        a1 = arrow(m_in.get_right(), stack.get_left(), color=INK2)
        a2 = arrow(stack.get_right(), m_out.get_left(), color=INK2)
        self.say("现在把这 80 行一起送进 28 层，这一步叫预填充，英文 prefill。",
                 FadeIn(m_in), FadeIn(l_in), GrowArrow(a1), FadeIn(stack, lag_ratio=0.03), FadeIn(sl), run_time=1.2)
        band = Rectangle(width=2.9, height=0.35, stroke_width=0, fill_color=OC, fill_opacity=0.45).move_to(stack.get_bottom() + UP * 0.17)
        self.add(band)
        self.say("这 80 个 token 早就全知道了，所以能一次并行算完，不用一个个来。",
                 band.animate.move_to(stack.get_top() + DOWN * 0.17), run_time=2.0)
        self.remove(band)
        lastr = Rectangle(width=1.66, height=3.2 / 80 * 1.6, stroke_color=OC, stroke_width=3).move_to(m_out.get_bottom() + UP * 0.02)
        pl = VGroup(lab("最后一行", 24, OC, weight=BOLD), lab("→ 预测第一个", 24, INK), lab("要写的 token", 24, INK)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(m_out, RIGHT, buff=0.35)
        self.say("出了第 28 层，最后一个位置的输出，用来预测第一个 token。",
                 GrowArrow(a2), FadeIn(m_out), FadeIn(l_out), run_time=1.0)
        self.play_more(Create(lastr), FadeIn(pl, shift=LEFT * 0.1), run_time=0.8)
        self.wipe()

        # ---- KV cache idea
        xs = [-5.4 + i * 1.15 for i in range(7)]
        names = ["1", "2", "3", "…", "78", "79", "80"]
        tks = VGroup(*[mbox(n, 0.9, 0.55, XC, 22, mono=True).move_to([x, 2.3, 0]) for n, x in zip(names, xs)])
        ks = VGroup(*[mbox("K", 0.9, 0.5, KC, 22, mono=True).move_to([x, 0.6, 0]) for x in xs])
        vs = VGroup(*[mbox("V", 0.9, 0.5, VC, 22, mono=True).move_to([x, -0.05, 0]) for x in xs])
        ks.submobjects[3] = M("…", 24, KC).move_to(ks[3]); vs.submobjects[3] = M("…", 24, VC).move_to(vs[3])
        newx = 3.4
        nt = mbox("81", 0.9, 0.55, OC, 22, mono=True).move_to([newx, 2.3, 0])
        nq = mbox("Q", 0.9, 0.5, QC, 22, mono=True).move_to([newx, 1.45, 0])
        qa = VGroup(*[Arrow(nq.get_left() + DOWN * 0.1, k.get_top(), color=QC, stroke_width=2.5, buff=0.08, tip_length=0.14,
                            max_tip_length_to_length_ratio=0.1) for k in (ks[6], ks[5], ks[4])])
        ttl = lab("提示里的 80 个 token", 24, INK).next_to(tks, UP, buff=0.15).align_to(tks, LEFT)
        ntl = lab("新 token", 24, OC).next_to(nt, UP, buff=0.15)
        self.say("生成新 token 时，它的 Q 要和前面每个 K 做点积，再按权重取 V。",
                 FadeIn(tks), FadeIn(ttl), FadeIn(ks), FadeIn(vs), FadeIn(nt), FadeIn(ntl), FadeIn(nq), Create(qa), run_time=1.2)
        cache = SurroundingRectangle(VGroup(ks, vs), color=OC, buff=0.15, stroke_width=3)
        cl = lab("KV cache：每层一份", 26, OC, weight=BOLD).next_to(cache, DOWN, buff=0.2).align_to(cache, LEFT)
        noc = lab("不存的话：每写一个字，前面全部重算一遍", 26, RED).move_to([0, -1.95, 0])
        self.say("前面的 K V 算出就不变，存起来直接用；不存就得每步全部重算。",
                 Create(cache), FadeIn(cl), FadeIn(noc), run_time=1.0)
        nk = mbox("K", 0.9, 0.5, KC, 22, mono=True).move_to([newx, 0.6, 0])
        nv = mbox("V", 0.9, 0.5, VC, 22, mono=True).move_to([newx, -0.05, 0])
        cache2 = SurroundingRectangle(VGroup(ks, vs, nk, nv), color=OC, buff=0.15, stroke_width=3)
        self.say("这就是 KV cache。新 token 的 K V 也追加进去，缓存越来越长。",
                 FadeIn(nk, shift=DOWN * 0.2), FadeIn(nv, shift=DOWN * 0.2), Transform(cache, cache2), run_time=1.0, extra=0.3)
        self.wipe()

        # ---- arithmetic
        rows = [("每个 token、每一层要存：", INK, 26),
                ("K：8 组 × 128 维 = 1024 个数", KC, 28),
                ("V：8 组 × 128 维 = 1024 个数", VC, 28),
                ("共 2048 个数 × 2 字节（bf16）= 4096 字节", INK, 28),
                ("× 28 层 = 114,688 字节 ≈ 112 KiB（每个 token）", OC, 28),
                ("× 80 个 token = 9,175,040 字节 ≈ 8.75 MiB", OC, 28)]
        ar = VGroup(*[lab(t, s, c, weight=BOLD if i >= 4 else NORMAL) for i, (t, c, s) in enumerate(rows)]
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.26).move_to([-0.6, 1.05, 0]).align_to([-6.2, 0, 0], LEFT)
        self.say("算一算：每个 token 每层，K 和 V 各是 8 组乘 128，共 2048 个数。",
                 FadeIn(ar[0]), FadeIn(ar[1:3], shift=RIGHT * 0.1, lag_ratio=0.3), run_time=1.0)
        self.say("bf16 是 16 位小数格式，每个数 2 字节，共 4096 字节。",
                 FadeIn(ar[3], shift=RIGHT * 0.1), run_time=0.8)
        self.say("乘 28 层，每个 token 112 KiB；80 个 token 的提示约 8.75 MiB。",
                 FadeIn(ar[4], shift=RIGHT * 0.1), run_time=0.8)
        self.play_more(FadeIn(ar[5], shift=RIGHT * 0.1), run_time=0.8)
        self.wait(1.0)
        scale = 5.0 / 17.5
        b1 = hbar(8.75 * scale, OC, h=0.45).move_to([-2.4, -1.2, 0], aligned_edge=LEFT)
        b2 = hbar(17.5 * scale, RED, h=0.45).move_to([-2.4, -1.85, 0], aligned_edge=LEFT)
        bl1 = lab("GQA 8 组", 24, OC).next_to(b1, LEFT, buff=0.25)
        bl2 = lab("16 组 K V", 24, RED).next_to(b2, LEFT, buff=0.25).align_to(bl1, RIGHT)
        bv1 = M("8.75 MiB", 24, INK).next_to(b1, RIGHT, buff=0.2)
        bv2 = M("17.5 MiB", 24, INK).next_to(b2, RIGHT, buff=0.2)
        self.say("要是 16 个头各配一组 K V，全都翻倍，约 17.5 MiB。",
                 FadeIn(b1), FadeIn(bl1), FadeIn(bv1), GrowFromEdge(b2, LEFT), FadeIn(bl2), FadeIn(bv2), run_time=1.2, extra=0.3)
        self.end_recap("小结：预填充一次算完提示，把每层每个 token 的 K 和 V 存进缓存。",
                       recap("prefill：80 个 token 一次并行过 28 层",
                             "KV cache：每 token 每层 2048 个数，共约 112 KiB",
                             "80 个 token 约 8.75 MiB；GQA 让它减半"),
                       "面试这样说：prefill 并行算完提示、建好缓存，之后每步只算新 token。",
                       interview("prefill 一次性并行处理整段提示，缓存每层 K V；",
                                 "decode 每步只算新 token，读缓存做注意力"))

    # ================================================================ 5
    def s5(self):
        self.section("逐字生成：自回归 + 贪心", "5")
        rowA_y, rowB_y = 2.5, 1.68
        pch = tok("提示 80 个 token", None, XC, size=22, mono=False, h=0.62)
        pch.move_to([0, rowA_y, 0]).align_to([-6.35, 0, 0], LEFT)
        heads = [tok(t, None, QC if i < 2 else PURPLE, size=22, h=0.62) for i, t in enumerate(["language", "Chinese", "<asr_text>"])]
        x = pch.get_right()[0] + 0.12
        for h_ in heads:
            h_.move_to([x + h_.width / 2, rowA_y, 0]); x += h_.width + 0.12
        chs = []
        x = -6.35
        for c in CHARS:
            m = tok(c, None, OC, size=24, mono=False, h=0.62, minw=0.5, pad=0.1)
            m.move_to([x + m.width / 2, rowB_y, 0]); x += m.width + 0.06
            chs.append(m)
        endt = tok("<|im_end|>", None, RED, size=22, h=0.62)
        endt.move_to([x + 0.08 + endt.width / 2, rowB_y, 0])
        assert endt.get_right()[0] < 6.6

        pipe = VGroup(lab("h：最后位置的输出，2048 维", 24, INK),
                      lab("× 嵌入表的每一行（点积）", 24, OC),
                      lab("= 151936 个分数", 24, INK),
                      lab("softmax → 概率，加起来是 1", 24, SC),
                      lab("贪心：挑概率最大的", 24, VC, weight=BOLD)).arrange(DOWN, aligned_edge=LEFT, buff=0.24)
        pipe.move_to([0, -0.45, 0]).align_to([-6.3, 0, 0], LEFT)
        loop = VGroup(lab("生成 1 个 token", 26, OC, weight=BOLD), lab("↓ 接到末尾", 26, INK),
                      lab("再生成下一个", 26, OC, weight=BOLD)).arrange(DOWN, buff=0.2).move_to([0, -0.4, 0])
        self.say("自回归：每次只生成一个 token，接到末尾，再生成下一个。",
                 FadeIn(pch), FadeIn(loop, lag_ratio=0.3), run_time=1.2)
        self.say("每步拿最后位置的输出 h，和嵌入表每行做点积，得到 151936 个分数。",
                 FadeOut(loop), FadeIn(pipe[:3], shift=DOWN * 0.1, lag_ratio=0.3), run_time=1.2)
        self.say("softmax 变成概率；贪心解码就是每步挑最大的，官方评测就用贪心。",
                 FadeIn(pipe[3:], shift=DOWN * 0.1, lag_ratio=0.3), run_time=1.0)

        def bars(ps, title):
            g = VGroup()
            for i, (t, p) in enumerate(ps):
                y = 0.25 - i * 0.58
                b = hbar(3.0 * p, OC if i == 0 else XC, h=0.42).move_to([2.6, y, 0], aligned_edge=LEFT)
                nm = (M(t, 22, INK) if t.isascii() else T(t, 24, INK))
                nm.move_to([0, y, 0]).align_to([2.4, 0, 0], RIGHT)
                g.add(VGroup(nm, b, M(n2(p), 22, INK).next_to(b, RIGHT, buff=0.15)))
            hd = lab(title, 24, INK, weight=BOLD).move_to([3.7, 0.95, 0])
            return VGroup(hd, g)
        bl = bars(P_LANG, "下一个 token 的概率（示意）")
        self.say("第一步写出 language，第二步挑 Chinese：模型先判断这段话是中文。",
                 FadeIn(heads[0]), FadeIn(bl), run_time=1.0)
        self.play_more(FadeIn(heads[1], shift=DOWN * 0.1), run_time=0.5)
        self.say("这里的概率只是示意，真实数值要跑模型才知道。",
                 Indicate(bl[0], color=SC, scale_factor=1.05), run_time=0.8)
        self.say("接着写 asr_text，表示正文开始。语种识别和转写是一次生成里的两步。",
                 FadeIn(heads[2], shift=DOWN * 0.1), run_time=0.8, extra=0.3)
        bj = bars(P_JIN, "下一个 token 的概率（示意）")
        cache = VGroup(lab("KV cache：", 24, OC), M("83", 26, OC), lab("个 token", 24, OC)).arrange(RIGHT, buff=0.12)
        cache.move_to([0, -2.3, 0]).align_to([2.4, 0, 0], LEFT)
        self.say("正文第一个字：今。同音的金、进也有可能，声音向量让今最高。",
                 ReplacementTransform(bl, bj), FadeIn(chs[0], shift=DOWN * 0.1), FadeIn(cache), run_time=1.0, extra=0.3)
        txt = "然后一个字一个字往下写；每步只算新 token，K V 追加进缓存。"
        self.say(txt, FadeOut(bj), run_time=0.5, hold=0.01)
        t0 = self.renderer.time
        self.play_more(Transform(cache[1], M("84", 26, OC).move_to(cache[1])), run_time=0.3)
        for k in range(1, len(chs)):
            self.play_more(FadeIn(chs[k], shift=DOWN * 0.1),
                           Transform(cache[1], M(str(84 + k), 26, OC).move_to(cache[1])), run_time=0.32)
        left = reading_time(txt) - (self.renderer.time - t0) - 0.5
        if left > 0.05:
            self.wait(left)
        s0_, e0_, tx_ = self.caps[-1]
        self.caps[-1] = (s0_, self.renderer.time, tx_)
        self.say("中文怎么切 token 取决于分词器，常用字大多一字一个，这里只是大概。",
                 Indicate(VGroup(*chs), color=OC, scale_factor=1.04), run_time=1.0)
        self.say("写完句号，模型生成 im_end，这就是停止信号，生成结束。",
                 FadeIn(endt, shift=DOWN * 0.1), run_time=0.8, extra=0.3)
        self.wipe()

        r1 = VGroup(lab("没有人声", 28, INK, weight=BOLD), M("language None<asr_text><|im_end|>", 26, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        r1.move_to([0, 1.6, 0]).align_to([-5.8, 0, 0], LEFT)
        self.say("没人说话时，输出 language None 加 asr_text，正文为空。",
                 FadeIn(r1, shift=RIGHT * 0.1), run_time=0.9, extra=0.3)
        r2 = VGroup(lab("强制写中文", 28, INK, weight=BOLD),
                    VGroup(M("…assistant\\n", 26, XC), M("language Chinese<asr_text>", 26, QC)).arrange(RIGHT, buff=0.15),
                    VGroup(lab("模型只写：", 26, INK), lab(SENT, 26, OC), M("<|im_end|>", 26, RED)).arrange(RIGHT, buff=0.15)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        r2.move_to([0, -0.8, 0]).align_to([-5.8, 0, 0], LEFT)
        bx = SurroundingRectangle(r2[1][1], color=QC, buff=0.06)
        bxl = lab("调用方写进提示", 24, QC).next_to(bx, DOWN, buff=0.1).align_to(bx, LEFT)
        r2[2].shift(DOWN * 0.35)
        self.say("也能强制语种：把 language Chinese 加 asr_text 写进提示末尾，模型只写正文。",
                 FadeIn(r2[:2], shift=RIGHT * 0.1), Create(bx), FadeIn(bxl), run_time=0.9)
        self.play_more(FadeIn(r2[2], shift=RIGHT * 0.1), run_time=0.6)
        self.end_recap("小结：先写语种，再写正文；每步挑最可能的 token，写到 im_end 停。",
                       recap("自回归：一次一个 token，接到末尾再算下一个",
                             "贪心：每步取概率最大；KV cache 每步追加一个",
                             "language Chinese → asr_text → 正文 → im_end"),
                       "面试这样说：自回归解码，先写语种标签再写转写，遇到 im_end 停。",
                       interview("LLM 逐 token 自回归生成：先语种标签，再 asr_text 和转写，",
                                 "贪心解码，生成 im_end 即停；语种可在提示里强制指定"))

    # ================================================================ 6
    def s6(self):
        self.section("上下文偏置：在 system 段放提示词", "6")

        def panel(x, title, sys_txt, sys_col, out_parts):
            fr = RoundedRectangle(corner_radius=0.12, width=6.2, height=4.0, stroke_color=LINE, stroke_width=2,
                                  fill_color=PANEL, fill_opacity=0.6).move_to([x, 0.6, 0])
            tt = lab(title, 26, INK, weight=BOLD).move_to([x, 2.2, 0])
            s = VGroup(lab("system：", 24, QC), lab(sys_txt, 24, sys_col)).arrange(RIGHT, buff=0.15).move_to([x, 1.45, 0])
            u = VGroup(lab("user：", 24, VC), lab("录音（另一句，示意）", 24, INK)).arrange(RIGHT, buff=0.15).move_to([x, 0.65, 0])
            o_h = lab("输出：", 24, OC).move_to([x - 2.3, -0.4, 0])
            o = VGroup(*[lab(t, 26, c, weight=BOLD) for t, c in out_parts]).arrange(RIGHT, buff=0.02).move_to([x + 0.45, -0.4, 0])
            return VGroup(fr, tt, s, u), VGroup(o_h, o)
        kinds = lab("上下文：人名、专业术语、产品名，或一段背景介绍", 28, INK).move_to([0, 0.6, 0])
        self.say("空着的 system 段可以放上下文：人名、术语、产品名或背景介绍。",
                 FadeIn(kinds), run_time=0.8)
        L, Lo = panel(-3.3, "不加上下文", "（空）", INK2,
                      [("下午请李思", INK), ("奇", RED), ("讲 ", INK), ("GPSO", RED), ("。", INK)])
        R, Ro = panel(3.3, "system 里写上下文", "GSPO、李思琪", OC,
                      [("下午请李思", INK), ("琪", VC), ("讲 ", INK), ("GSPO", VC), ("。", INK)])
        self.say("示意：录音说「下午请李思琪讲 GSPO」。不加上下文，同音名字和缩写容易写错。",
                 FadeOut(kinds), FadeIn(L), FadeIn(R), run_time=1.0)
        self.play_more(FadeIn(Lo, shift=UP * 0.1), run_time=0.8)
        same = lab("这些词同样切成 token，放在提示前部；后面的步骤不变", 26, INK).move_to([0, -1.9, 0])
        self.say("system 里写上 GSPO 和李思琪，模型就更倾向写出这些词。",
                 Indicate(R[2][1], color=OC), FadeIn(Ro, shift=UP * 0.1), FadeIn(same), run_time=1.0, extra=0.3)
        self.wipe()

        sys = VGroup(lab("system：", 28, QC), lab("请翻译成英文", 28, OC, weight=BOLD)).arrange(RIGHT, buff=0.2).move_to([0, 2.0, 0])
        usr = VGroup(lab("user：", 28, VC), lab("例句录音", 28, INK)).arrange(RIGHT, buff=0.2).move_to([0, 1.1, 0])
        out = VGroup(lab("输出：", 28, OC), M("language Chinese<asr_text>", 24, QC)).arrange(RIGHT, buff=0.2)
        out2 = lab(SENT, 30, INK, weight=BOLD)
        og = VGroup(out, out2).arrange(DOWN, buff=0.2).move_to([0, -0.2, 0])
        no = lab("不会变成英文：system 里的话只当参考，不当命令", 28, RED).move_to([0, -1.75, 0])
        self.say("但上下文只是参考，不是命令。模型被训练成忽略这里写的指令。",
                 FadeIn(sys), FadeIn(usr), run_time=0.9)
        self.say("比如写上「请翻译成英文」，它照样把中文原话写下来。",
                 FadeIn(og, shift=DOWN * 0.1), FadeIn(no), run_time=1.0, extra=0.5)
        self.end_recap("小结：人名、术语写进 system 段更容易认对；但它不听里面的指令。",
                       recap("system 段放上下文：人名、术语、背景",
                             "同音字、生僻缩写更容易写对",
                             "模型只照实转写，不执行其中的指令"))

    # ================================================================ 7
    def s7(self):
        self.section("流式识别：边说边出字", "7")
        x0, x1, ty = -5.0, 5.0, 2.1
        sc = (x1 - x0) / 5
        wv = envelope(WAVE / 0.8, x0, x1, ty, 0.55, QC)
        ticks = VGroup(*[VGroup(Line([x0 + s * sc, ty - 0.65, 0], [x0 + s * sc, ty - 0.75, 0], color=INK2),
                                M(f"{s}", 20, INK2).move_to([x0 + s * sc, ty - 0.95, 0])) for s in range(6)])
        tl = lab("秒", 22, INK2).move_to([x1 + 0.45, ty - 0.95, 0])
        self.say("前面讲的都是离线识别：整段录完，再一次性识别。", FadeIn(wv), FadeIn(ticks), FadeIn(tl), run_time=0.9)
        chunks = VGroup(*[Rectangle(width=(min(5, s + 2) - s) * sc - 0.06, height=1.25, stroke_color=OC, stroke_width=2.5)
                          .move_to([x0 + (s + min(5, s + 2)) / 2 * sc, ty, 0]) for s in (0, 2, 4)])
        self.say("流式是边说边出字：每来 2 秒新音频，就把已有音频重跑一遍。",
                 Create(chunks), run_time=1.0)
        res = [("第 2 秒", [("今天下午", INK), ("山", RED)]),
               ("第 4 秒", [("今天下午三点开会，记得", INK)]),
               ("第 5 秒", [("今天下午三点开会，记得带上电脑。", INK)])]
        rows = VGroup()
        for i, (t, parts) in enumerate(res):
            r = VGroup(lab(t, 26, OC, weight=BOLD), VGroup(*[lab(p, 28, c) for p, c in parts]).arrange(RIGHT, buff=0.02)
                       ).arrange(RIGHT, buff=0.4)
            r.move_to([0, 0.35 - i * 0.85, 0]).align_to([-5.0, 0, 0], LEFT)
            rows.add(r)
        self.say("第 2 秒只听到开头，可能先写成「今天下午山」。这几行字都是示意。",
                 FadeIn(rows[0], shift=RIGHT * 0.1), Indicate(chunks[0], color=OC), run_time=0.9, extra=0.3)
        fix = lab("“山”改成了“三”", 24, VC).next_to(rows[1], RIGHT, buff=0.4)
        self.say("第 4 秒重跑，听到后文，「山」改成了「三」；第 5 秒整句写完。",
                 FadeIn(rows[1], shift=RIGHT * 0.1), FadeIn(fix), Indicate(chunks[1], color=OC), run_time=0.9)
        self.play_more(FadeIn(rows[2], shift=RIGHT * 0.1), Indicate(chunks[2], color=OC), run_time=0.8)
        self.wipe()

        n = 7
        cw = 1.65
        bx = VGroup()
        for i in range(n):
            fixed = i < n - 4
            c = VC if fixed else OC
            b = VGroup(RoundedRectangle(corner_radius=0.08, width=cw - 0.1, height=0.8, stroke_color=c, stroke_width=2.5,
                                        fill_color=c, fill_opacity=0.3),
                       lab(f"块 {i + 1}", 24, INK))
            b[1].move_to(b[0])
            b.move_to([-5.0 + i * cw, 1.3, 0])
            bx.add(b)
        ttl = lab("一段 14 秒的录音，每块 2 秒，刚收到第 7 块", 26, INK).move_to([0, 2.4, 0])
        fl = lab("已固定，不再改", 26, VC, weight=BOLD).next_to(VGroup(*bx[:3]), DOWN, buff=0.3)
        ul = lab("最近 4 块：还能改", 26, OC, weight=BOLD).next_to(VGroup(*bx[3:]), DOWN, buff=0.3)
        self.say("哪些字还能改？最近 4 块音频对应的文字还没定，下一次可能改。",
                 FadeIn(ttl), FadeIn(bx, lag_ratio=0.1), FadeIn(ul), run_time=1.2)
        why = lab("更早的字固定下来，屏幕上的字幕就不会一直跳", 26, INK).move_to([0, -1.2, 0])
        self.say("更早的文字就固定下来，不再变动，屏幕上的字幕就不会一直跳。",
                 FadeIn(fl), FadeIn(why), run_time=0.9, extra=0.3)
        self.wipe()

        wins = VGroup()
        for i, (s, c, t) in enumerate(((1, OC, "1 秒窗口：来一点算一点，适合流式"), (8, QC, "8 秒窗口：看得更全，适合离线"))):
            b = Rectangle(width=s * 1.05, height=0.6, stroke_color=c, stroke_width=2.5, fill_color=c, fill_opacity=0.3)
            b.move_to([-5.6 + s * 1.05 / 2, 1.5 - i * 1.4, 0])
            wins.add(VGroup(b, lab(t, 26, INK).next_to(b, DOWN, buff=0.15).align_to(b, LEFT)))
        wt = lab("编码器训练时：注意力窗口在 1 到 8 秒之间变化", 26, VC, weight=BOLD).move_to([0, 2.55, 0])
        self.say("一个模型两种都行，是因为编码器训练时窗口在 1 到 8 秒间变：短的流式，长的离线。",
                 FadeIn(wt), FadeIn(wins[0]), run_time=1.0)
        self.play_more(FadeIn(wins[1]), run_time=0.8)
        self.wipe()

        sc2 = 1.4
        bo = hbar(ERR_OFF * sc2, QC, h=0.55).move_to([-2.0, 1.2, 0], aligned_edge=LEFT)
        bs = hbar(ERR_STR * sc2, OC, h=0.55).move_to([-2.0, 0.3, 0], aligned_edge=LEFT)
        lo = lab("离线", 26, QC, weight=BOLD).next_to(bo, LEFT, buff=0.3)
        ls = lab("流式", 26, OC, weight=BOLD).next_to(bs, LEFT, buff=0.3)
        vo = M("2.69", 26, INK).next_to(bo, RIGHT, buff=0.2)
        vs = M("3.33", 26, INK).next_to(bs, RIGHT, buff=0.2)
        bt = lab("1.7B 平均错误率（三个测试集，越低越好）", 26, INK).move_to([0, 2.3, 0])
        self.say("代价是准确率：三个测试集平均错误率，离线 2.69，流式 3.33。",
                 FadeIn(bt), GrowFromEdge(bo, LEFT), GrowFromEdge(bs, LEFT), FadeIn(lo), FadeIn(ls), FadeIn(vo), FadeIn(vs),
                 run_time=1.2, extra=0.5)
        np_ = lab("更细的流式实现细节：官方没有公开", 26, INK).move_to([0, -1.2, 0])
        self.say("更细的流式实现细节，官方没有公开，这里只讲到这一层。",
                 FadeIn(np_, shift=UP * 0.1), run_time=0.8)
        self.end_recap("小结：流式就是每 2 秒重跑一遍，最近 4 块可改，更早的固定。",
                       recap("每来 2 秒音频重新识别一次",
                             "最近 4 块的文字可改，更早的固定",
                             "1 到 8 秒动态窗口：一个模型两用；错误率 2.69 → 3.33"))

    # ================================================================ 8
    def s8(self):
        self.section("时间戳：Qwen3-ForcedAligner-0.6B", "8")
        need = VGroup(lab("转写只给文字", 28, INK), lab("每个字在第几秒？", 28, OC, weight=BOLD),
                      lab("字幕、剪辑都要用", 28, INK)).arrange(DOWN, buff=0.3).move_to([0, 1.0, 0])
        self.say("转写只给出文字，没说每个字在第几秒。做字幕、剪视频都要时间戳。",
                 FadeIn(need, lag_ratio=0.2), run_time=1.0)
        self.wipe()
        b1 = mbox2("AuT 编码器", "听声音", 2.8, 1.2, VC).move_to([-4.2, 1.3, 0])
        b2 = mbox2("Qwen3-0.6B", "读文字和槽", 2.8, 1.2, QC).move_to([0, 1.3, 0])
        b3 = mbox2("线性层", "每槽一个编号", 2.8, 1.2, OC).move_to([4.2, 1.3, 0])
        ar = VGroup(arrow(b1.get_right(), b2.get_left()), arrow(b2.get_right(), b3.get_left()))
        nm = lab("Qwen3-ForcedAligner-0.6B", 30, INK, weight=BOLD).move_to([0, 2.55, 0])
        self.say("Qwen 另发布了对齐模型：AuT 编码器加 Qwen3-0.6B，再加线性层。",
                 FadeIn(nm), FadeIn(b1), FadeIn(b2), FadeIn(b3), GrowArrow(ar[0]), GrowArrow(ar[1]), run_time=1.2)
        self.wipe()

        x0, x1, ty = -6.0, 6.0, 1.95
        sc = (x1 - x0) / 5
        wv = envelope(WAVE / 0.8, x0, x1, ty, 0.5, QC)
        ticks = VGroup(*[VGroup(Line([x0 + s * sc, ty + 0.55, 0], [x0 + s * sc, ty + 0.65, 0], color=INK2),
                                M(f"{s} 秒", 20, INK2).move_to([x0 + s * sc, ty + 0.85, 0])) for s in range(6)])
        cells = VGroup()
        slots = VGroup()
        x = -6.2
        for c in FA_CH:
            a = tok(c, None, OC, size=26, mono=False, h=0.62, minw=0.56).move_to([x + 0.28, 0.55, 0]); x += 0.62
            s = tok("[t]", None, SC, size=22, h=0.62, minw=0.66).move_to([x + 0.33, 0.55, 0]); x += 0.74
            cells.add(a); slots.add(s)
        more = lab("…", 28, INK).move_to([x + 0.2, 0.55, 0])
        self.say("输入是音频，加上已知的文字。每个字后面插一个时间槽。",
                 FadeIn(wv), FadeIn(ticks), FadeIn(cells), FadeIn(slots), FadeIn(more), run_time=1.1)
        self.say("非自回归：不是一个接一个往后写，而是所有槽一次性同时预测。",
                 *[Indicate(s, color=SC, scale_factor=1.15) for s in slots], run_time=1.0)
        idx = VGroup(*[M(str(k), 24, SC).move_to([s.get_center()[0], -0.25, 0]) for s, k in zip(slots, FA_IDX)])
        guides = VGroup(*[DashedLine([s.get_center()[0], 0.9, 0], [x0 + k * FA_MS / 1000 * sc, ty - 0.55, 0],
                                     color=SC, stroke_width=2) for s, k in zip(slots, FA_IDX)])
        ex = VGroup(lab("例：“会”后面的槽 = 33", 26, INK), M("33 × 80 毫秒 = 2.64 秒", 26, SC)
                    ).arrange(RIGHT, buff=0.4).move_to([0, -1.15, 0])
        self.say("每个槽预测一个格子编号，每格 80 毫秒，乘一下就是时间。",
                 FadeIn(idx), Create(guides), run_time=1.0)
        self.say("图上的编号是示意：“会”后面是 33，乘 80 毫秒就是 2.64 秒。",
                 FadeIn(ex), run_time=0.8, extra=0.3)
        rng = VGroup(M("3750 种编号 × 80 毫秒 = 300 秒", 28, OC), lab("最长对齐 5 分钟", 26, INK)).arrange(RIGHT, buff=0.4).move_to([0, -2.0, 0])
        self.say("编号一共 3750 种，乘 80 毫秒是 300 秒，所以最长能对齐 5 分钟。",
                 FadeIn(rng, shift=UP * 0.1), run_time=0.8, extra=0.3)
        self.wipe()

        lb = lab("训练答案：传统对齐工具 Montreal Forced Aligner 的结果", 26, INK).move_to([0, 2.45, 0])
        bt = lab("平均时间误差（毫秒，越低越好）", 26, INK).move_to([0, 1.65, 0])
        sc3 = 3.6 / 133.2
        bars = VGroup()
        for i, (nm_, v) in enumerate(AAS):
            b = hbar(v * sc3, OC if i == 0 else XC, h=0.5).move_to([-0.6, 0.85 - i * 0.8, 0], aligned_edge=LEFT)
            bars.add(VGroup(M(nm_, 22, INK).next_to(b, LEFT, buff=0.25), b, M(f"{v}", 24, INK).next_to(b, RIGHT, buff=0.2)))
        self.play(FadeIn(lb), run_time=0.6)
        self.say("训练答案来自传统对齐工具。平均误差它是 42.9 毫秒，WhisperX 是 133.2。",
                 FadeIn(bt), *[GrowFromEdge(b[1], LEFT) for b in bars], *[FadeIn(b[0]) for b in bars],
                 *[FadeIn(b[2]) for b in bars], run_time=1.2, extra=0.3)
        cmp_ = lab("比 WhisperX 少约三分之二，平均差半个格子左右", 26, OC).move_to([0, -1.75, 0])
        self.play_more(FadeIn(cmp_, shift=UP * 0.1), run_time=0.6)
        self.end_recap("小结：对齐模型一次预测所有时间槽的格子编号，乘 80 毫秒就是时间。",
                       recap("音频 + 文字，每个字后插一个时间槽",
                             "非自回归，所有槽一起预测；每格 80 毫秒，最长 300 秒",
                             "平均误差 42.9 毫秒，WhisperX 是 133.2"))

    # ================================================================ 9
    def s9(self):
        self.section("怎么训练出来的 · 效果 · 和经典方案比", "9")
        st = [("1  AuT 预训练", "约 4000 万小时", VC), ("2  Omni 预训练", "3 万亿 token", QC),
              ("3  ASR 监督微调", "多语言 + 专门数据", OC), ("4  GSPO 强化学习", "约 5 万条", SC)]
        bs = VGroup(*[mbox2(a, b, 3.0, 1.3, c, 24, 24) for a, b, c in st]).arrange(RIGHT, buff=0.22).move_to([0, 2.05, 0])
        ars = VGroup(*[arrow(bs[i].get_right(), bs[i + 1].get_left(), buff=0.02, tip=0.12) for i in range(3)])
        d1 = VGroup(lab("伪标注", 26, VC, weight=BOLD), lab("用已有的识别模型自动给录音写出文字当答案", 26, INK)).arrange(RIGHT, buff=0.3)
        d1.move_to([0, 0.75, 0]).align_to([-6.2, 0, 0], LEFT)
        self.say("训练分四阶段。第一阶段，AuT 编码器用约 4000 万小时伪标注数据预训练。",
                 FadeIn(bs[0]), run_time=0.8)
        self.say("伪标注：用已有的识别模型自动给录音写出文字当答案，不是人工标的。",
                 FadeIn(d1, shift=UP * 0.1), run_time=0.8, extra=0.3)
        self.say("第二阶段：照 Qwen3-Omni 的做法，用 3 万亿 token 预训练。",
                 GrowArrow(ars[0]), FadeIn(bs[1]), run_time=0.9)
        d2 = VGroup(lab("监督微调", 26, OC, weight=BOLD), lab("给标准答案，让模型照着学", 26, INK)).arrange(RIGHT, buff=0.3)
        d2.move_to([0, 0.0, 0]).align_to([-6.2, 0, 0], LEFT)
        d2b = lab("数据：多语言 + 无人声 + 流式 + 上下文偏置", 26, INK).move_to([0, -0.75, 0]).align_to([-6.2, 0, 0], LEFT)
        self.say("第三阶段监督微调：给标准答案照着学，还加了无人声、流式、上下文数据。",
                 GrowArrow(ars[1]), FadeIn(bs[2]), FadeIn(d2, shift=UP * 0.1), FadeIn(d2b, shift=UP * 0.1), run_time=0.9)
        d3 = VGroup(lab("强化学习", 26, SC, weight=BOLD), lab("模型自己写，按好坏打分，往高分方向调", 26, INK)).arrange(RIGHT, buff=0.3)
        d3.move_to([0, -1.5, 0]).align_to([-6.2, 0, 0], LEFT)
        self.say("第四阶段 GSPO 强化学习，约 5 万条：模型自己写，打分，往高分方向调。",
                 GrowArrow(ars[2]), FadeIn(bs[3]), FadeIn(d3, shift=UP * 0.1), run_time=0.9, extra=0.3)
        self.wipe()

        xs = [-3.2, 1.2, 3.6]
        tab = VGroup()
        for i, r in enumerate([("测试集", "指标", "1.7B")] + RES):
            y = 1.85 - i * 0.62
            bg = Rectangle(width=10.2, height=0.54, stroke_width=0, fill_color=PANEL2 if i else PANEL, fill_opacity=1).move_to([0.2, y, 0])
            cs = [lab(r[0], 24, INK2 if i == 0 else INK), lab(r[1], 24, INK2) if i == 0 else M(r[1], 24, INK),
                  lab(r[2], 24, INK2) if i == 0 else M(r[2], 26, OC)]
            for c, x in zip(cs, xs):
                c.move_to([x, y, 0])
            tab.add(VGroup(bg, *cs))
        wer = VGroup(lab("WER 词错误率：按英文单词数", 26, INK), lab("CER 字错误率：按汉字数", 26, INK)
                     ).arrange(RIGHT, buff=0.6).move_to([0, 2.65, 0])
        low = lab("替换、漏掉、多出的个数 ÷ 总数，越低越好", 26, OC).move_to([0, -2.15, 0])
        self.say("看效果：WER 按英文单词、CER 按汉字，都是错的个数除以总数。",
                 FadeIn(wer), FadeIn(tab[0]), FadeIn(low), run_time=0.9)
        self.say("英文 LibriSpeech 干净集 1.63，较难的 other 集 3.38。",
                 FadeIn(tab[1], shift=UP * 0.1), FadeIn(tab[2], shift=UP * 0.1), run_time=0.9)
        self.say("中文 AISHELL-2 是 2.71，会议录音 5.88；语种识别准确率 97.9%。",
                 FadeIn(tab[3], shift=UP * 0.1), FadeIn(tab[4], shift=UP * 0.1), FadeIn(tab[5], shift=UP * 0.1), run_time=0.9, extra=0.3)
        self.wipe()

        cols = [("CTC", KC, ["编码器", "每帧输出一个字或空白", "各帧各自出字"]),
                ("Whisper", QC, ["编码器 + 小解码器", "解码器逐个写 token", "专为识别训练"]),
                ("Qwen3-ASR", OC, ["编码器 + 完整大模型", "大模型当解码器", "能接上下文、认语种"])]
        cg = VGroup()
        for i, (nm, c, ls) in enumerate(cols):
            fr = RoundedRectangle(corner_radius=0.12, width=4.1, height=4.0, stroke_color=c, stroke_width=2.5,
                                  fill_color=c, fill_opacity=0.08).move_to([-4.3 + i * 4.3, 0.55, 0])
            t = lab(nm, 30, c, weight=BOLD).move_to([fr.get_center()[0], 2.1, 0])
            body = VGroup(*[lab(l, 24, INK) for l in ls]).arrange(DOWN, buff=0.3).move_to([fr.get_center()[0], 0.25, 0])
            for b in body:
                assert b.width < 3.9, b.text
            cg.add(VGroup(fr, t, body))
        self.say("和经典方案比一比。CTC：编码器每一帧直接输出一个字或空白。",
                 FadeIn(cg[0]), run_time=0.9)
        self.say("Whisper：编码器加一个小解码器，解码器逐个写 token。", FadeIn(cg[1]), run_time=0.9)
        key = lab("所以它能读上下文、先认语种、处理多种语言", 28, OC, weight=BOLD).move_to([0, -2.1, 0])
        self.say("Qwen3-ASR：完整的大模型当解码器，所以能读上下文、认语种、多语言。",
                 FadeIn(cg[2]), FadeIn(key, shift=UP * 0.1), run_time=1.0, extra=0.3)
        self.end_recap("小结：四个阶段训练，最后用 GSPO；关键区别是大模型当解码器。",
                       recap("AuT 预训练 → Omni 预训练 → ASR 监督微调 → GSPO",
                             "LibriSpeech 1.63 / 3.38，AISHELL-2 2.71",
                             "CTC 逐帧出字；Whisper 小解码器；Qwen3-ASR 大模型解码"),
                       "面试这样说：AuT 编码器加投影接 Qwen3，四阶段训练，最后用 GSPO。",
                       interview("Qwen3-ASR = AuT 编码器 + 投影 + Qwen3 LLM；",
                                 "预训练 → SFT → GSPO；LLM 解码带来上下文偏置和语种识别"))
