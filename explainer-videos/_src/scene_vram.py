import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
import re as _re

_CJK = _re.compile(r"[　-鿿＀-￯]")
_M0 = M


def M(text, size=24, color=INK, **kw):
    """Mono for numbers/formulas; anything with CJK uses the CJK font."""
    if _CJK.search(text):
        return Text(text, font=FONT, font_size=size, color=color, **kw)
    return _M0(text, size, color, **kw)


if os.environ.get("VRAM_DRAFT"):            # fast layout drafts
    config.pixel_width, config.pixel_height, config.frame_rate = 854, 480, 10

# =====================================================================================
# Numbers. 1 GB = 1e9 bytes. Every number drawn on screen is computed and asserted here.
# Configs: Qwen2.5-Omni-7B and Qwen3-Omni-30B-A3B-Instruct config.json (thinker / talker),
# encoder sizes from the two technical reports. GPU: H20, 96 GB HBM3.
# =====================================================================================
GB = 1e9
CARD = 96.0
NCARD = 8
USABLE = CARD * 0.9                       # leave a tenth for CUDA context, comm buffers, fragmentation
assert abs(USABLE - 86.4) < 1e-9


def r1(x):
    return f"{x:.1f}"


def r2(x):
    return f"{x:.2f}"


# ---------- Qwen2.5-Omni-7B thinker LLM (dense, GQA, qkv bias, untied embeddings)
H7, L7, NH7, NKV7, HD7, I7, V = 3584, 28, 28, 4, 128, 18944, 152064
KV7 = NKV7 * HD7
ATT7 = H7 * H7 * 2 + H7 * KV7 * 2 + (H7 + 2 * KV7)          # q,o + k,v + biases
MLP7 = 3 * H7 * I7
PER7 = ATT7 + MLP7 + 2 * H7
EMB7 = V * H7
P7_LLM = PER7 * L7 + 2 * EMB7 + H7
assert round(ATT7 / 1e4) == 2936 and round(MLP7 / 1e6) == 204 and round(PER7 / 1e6) == 233
assert round(PER7 * L7 / 1e8) == 65 and round(EMB7 / 1e6) == 545
assert round(P7_LLM / 1e8, 1) == 76.2
# encoders: audio counted from config (Whisper-large-v3 style, 32 x d1280, +proj to 3584); vision ViT ~675M
_d, _ff = 1280, 5120
_lay = 4 * _d * _d + 3 * _d + 4 * _d + _d * _ff + _ff + _ff * _d + _d
P7_AUD = 128 * _d * 3 + _d + _d * _d * 3 + _d + 32 * _lay + 2 * _d + _d * 3584 + 3584
_h, _i = 1280, 3420
_blk = _h * 3 * _h + 3 * _h + _h * _h + _h + 3 * (_h * _i + _i) + 2 * _h
P7_VIS = 3 * 2 * 14 * 14 * _h + 32 * _blk + _h + 16 * _h * _h + 4 * _h + 4 * _h * 3584 + 3584
assert round(P7_AUD / 1e8, 1) == 6.4 and round(P7_VIS / 1e8, 1) == 6.8
P7_FRZ = P7_AUD + P7_VIS
P7_THK = P7_LLM + P7_FRZ
assert round(P7_THK / 1e8, 1) == 89.3

# ---------- Qwen3-Omni-30B-A3B thinker LLM (MoE 128 experts, top-8, qk-norm, untied)
H3, L3, NH3, NKV3, HD3, E3, K3, IE3 = 2048, 48, 32, 4, 128, 128, 8, 768
Q3 = NH3 * HD3
KV3 = NKV3 * HD3
ATT3 = H3 * Q3 + 2 * H3 * KV3 + Q3 * H3 + 2 * HD3
EXP3 = 3 * H3 * IE3
ROUT3 = H3 * E3
PER3_TOT = ATT3 + E3 * EXP3 + ROUT3 + 2 * H3
PER3_ACT = ATT3 + K3 * EXP3 + ROUT3 + 2 * H3
EMB3 = V * H3
P3_LLM = PER3_TOT * L3 + 2 * EMB3 + H3
A3_LLM = PER3_ACT * L3 + 2 * EMB3 + H3
assert round(EXP3 / 1e4) == 472 and round(E3 * EXP3 / 1e6) == 604
assert round(P3_LLM / 1e8, 1) == 305.3 and round(A3_LLM / 1e8, 1) == 33.5
P3_FRZ = 0.65e9 + 0.54e9                      # AuT 650M + vision 540M (technical report table)
P3_THK = P3_LLM + P3_FRZ
assert round(P3_THK / 1e8, 1) == 317.2
ROUTES = 13150 * K3                            # one 1-minute sample: token-expert assignments
assert ROUTES == 105200 and round(ROUTES / E3) == 822

# ---------- model states (mixed precision AdamW: 16 B per trainable, 2 B per frozen)
S7_TR = 16 * P7_LLM / GB
S7_FZ = 2 * P7_FRZ / GB
S7 = S7_TR + S7_FZ
assert (r2(S7_TR), r2(S7_FZ), r2(S7), r1(S7)) == ("121.85", "2.63", "124.48", "124.5")
Z2_7_W = 2 * P7_THK / GB
Z2_7_GO = 14 * P7_LLM / NCARD / GB
Z2_7 = Z2_7_W + Z2_7_GO
assert (r1(Z2_7_W), r1(Z2_7_GO), r1(Z2_7)) == ("17.9", "13.3", "31.2")
Z3_7 = S7 / NCARD
assert r1(Z3_7) == "15.6"

S3_TR = 16 * P3_LLM / GB
S3_FZ = 2 * P3_FRZ / GB
S3 = S3_TR + S3_FZ
assert (r1(S3_TR), r1(S3_FZ), r1(S3)) == ("488.5", "2.4", "490.9")
S3_WRONG = 16 * A3_LLM / GB
assert r1(S3_WRONG) == "53.7"
Z2_3_W = 2 * P3_THK / GB
Z2_3_GO = 14 * P3_LLM / NCARD / GB
Z2_3 = Z2_3_W + Z2_3_GO
assert (r1(Z2_3_W), r1(Z2_3_GO), r1(Z2_3)) == ("63.4", "53.4", "116.9")
Z3_3 = S3 / NCARD
assert r1(Z3_3) == "61.4"
BUF3 = 2 * 2 * PER3_TOT / GB                   # ZeRO-3 gathers: current layer + prefetched next, bf16
assert r2(2 * PER3_TOT / GB) == "1.25" and r1(BUF3) == "2.5"
BUF7 = 2 * 2 * PER7 / GB
assert r2(BUF7) == "0.93"

# ---------- LoRA, rank 16
R = 16
LORA7_LAYER = R * ((H7 + H7) + (H7 + KV7) * 2 + (H7 + H7) + (H7 + I7) * 2 + (I7 + H7))
LORA7 = LORA7_LAYER * L7
assert round(LORA7_LAYER / 1e4) == 144 and round(LORA7 / 1e4) == 4037
assert r1(100 * LORA7 / P7_LLM) == "0.5"
L7_STATE = 2 * P7_THK / GB + 16 * LORA7 / GB
assert r2(16 * LORA7 / GB) == "0.65" and r1(L7_STATE) == "18.5"
LORA3_ATT_LAYER = R * ((H3 + Q3) + 2 * (H3 + KV3) + (Q3 + H3))
LORA3_EXP_LAYER = R * E3 * ((H3 + IE3) * 2 + (IE3 + H3))
LORA3_ATT = LORA3_ATT_LAYER * L3
LORA3_EXP = LORA3_EXP_LAYER * L3
assert round(LORA3_ATT_LAYER / 1e3) == 279 and round(LORA3_ATT / 1e4) == 1337
assert round(LORA3_EXP_LAYER / 1e4) == 1730 and round(LORA3_EXP / 1e6) == 830
assert r2(16 * LORA3_ATT / GB) == "0.21" and r1(16 * LORA3_EXP / GB) == "13.3"
assert round(LORA3_EXP / LORA3_ATT) == 62
L3_BASE = 2 * P3_THK / GB
assert r1(L3_BASE) == "63.4" and r1(L3_BASE / NCARD) == "7.9"

# ---------- activations, elements per token per layer (bf16 = 2 B), fused kernels + FlashAttention
A7_ATT = 4 * H7 + 2 * KV7
A7_MLP = 2 * H7 + 4 * I7
A7 = A7_ATT + A7_MLP
assert (A7_ATT, A7_MLP, A7) == (15360, 82944, 98304)
A7B = 2 * A7
assert A7B == 196608
A7_TOK = A7B * L7
assert r1(A7_TOK / 1e6) == "5.5"
assert round(100 * A7_MLP / A7) == 84
A3_ATT = 2 * H3 + 3 * Q3 + 3 * KV3
A3_MOE = 2 * H3 + K3 * (2 * H3 + 4 * IE3)
A3 = A3_ATT + A3_MOE
assert (A3_ATT, A3_MOE, A3) == (17920, 61440, 79360)
A3B = 2 * A3
assert A3B == 158720
A3_TOK = A3B * L3
assert r1(A3_TOK / 1e6) == "7.6"
assert round(A3_TOK / A7_TOK, 2) == 1.38

# ---------- tokens of a 1-minute video (2 fps, 448x448) + its audio + 640 text tokens
SEC, FPS, PX, TXT, ANS = 60, 2, 448, 640, 500
p7 = PX // 14
tok7_s = (p7 * p7 // 4) * FPS // 2
assert (p7, p7 * p7, p7 * p7 // 4, tok7_s) == (32, 1024, 256, 256)
V7 = tok7_s * SEC
AU7 = 25 * SEC
S7LEN = V7 + AU7 + TXT
assert (V7, AU7, S7LEN) == (15360, 1500, 17500)
p3 = PX // 16
tok3_s = (p3 * p3 // 4) * FPS // 2
assert (p3, p3 * p3, tok3_s) == (28, 784, 196)
V3 = tok3_s * SEC
AU3 = int(12.5 * SEC)
S3LEN = V3 + AU3 + TXT
assert (V3, AU3, S3LEN) == (11760, 750, 13150)

ACT7 = A7_TOK * S7LEN / GB
ACT3 = A3_TOK * S3LEN / GB
assert (r1(ACT7), r1(ACT3)) == ("96.3", "100.2")
SCORES7 = NH7 * S7LEN ** 2 * 2 / GB
assert round(SCORES7) == 17

# ---------- activation checkpointing (keep each layer's input, recompute one layer at a time)
CK7_IN = L7 * H7 * 2 * S7LEN / GB
CK7_RE = A7B * S7LEN / GB
CK7 = CK7_IN + CK7_RE
assert (L7 * H7 * 2, r2(CK7_IN), r2(CK7_RE), r2(CK7)) == (200704, "3.51", "3.44", "6.95")
CK3_IN = L3 * H3 * 2 * S3LEN / GB
CK3_RE = A3B * S3LEN / GB
CK3 = CK3_IN + CK3_RE
assert (r2(CK3_IN), r2(CK3_RE), r1(CK3)) == ("2.59", "2.09", "4.7")
assert round(100 * (1 - CK7 / ACT7)) == 93 and round(100 * (1 - CK3 / ACT3)) == 95

# ---------- logits: bf16 logits + an fp32 copy for the loss = 6 B per vocab entry per position
LOGIT_TOK = 6 * V
assert r2(LOGIT_TOK / 1e6) == "0.91"
LOG7_ALL = LOGIT_TOK * S7LEN / GB
LOG_ANS = LOGIT_TOK * ANS / GB
assert (r1(LOG7_ALL), r2(LOG_ANS)) == ("16.0", "0.46")

# ---------- per-card totals (b = 1 per card, the 1-minute sample)
T_7FULL = Z2_7 + CK7 + LOG_ANS
T_3FULL = Z3_3 + BUF3 + CK3 + LOG_ANS
T_3LORA = L3_BASE / NCARD + 16 * LORA3_ATT / GB / NCARD + BUF3 + CK3 + LOG_ANS
T_7LORA = L7_STATE + CK7 + LOG_ANS
assert (r1(T_7FULL), r1(T_3FULL), r1(T_3LORA), r1(T_7LORA)) == ("38.6", "69.0", "15.6", "25.9")
assert all(t < USABLE for t in (T_7FULL, T_3FULL, T_3LORA, T_7LORA))

# ---------- how long a video fits: 30B full FT, ZeRO-3
LEFT3 = USABLE - Z3_3 - BUF3 - LOG_ANS
CKTOK3 = L3 * H3 * 2 + A3B
assert CKTOK3 == 355328 and r1(LEFT3) == "22.1"
TPS3 = tok3_s + 12.5
SMAX3 = LEFT3 * GB / CKTOK3
TMAX3 = (SMAX3 - TXT) / TPS3
TNO3 = (LEFT3 * GB / A3_TOK - TXT) / TPS3
assert round(SMAX3 / 100) * 100 == 62200 and round(TMAX3) == 295 and round(TNO3) == 11
assert SMAX3 < 65536
TPS7 = tok7_s + 25
T7CTX = (32768 - TXT) / TPS7
assert round(T7CTX) == 114
LEFT7 = USABLE - Z2_7 - LOG_ANS
T7MEM = (LEFT7 * GB / (L7 * H7 * 2 + A7B) - TXT) / TPS7
assert round(T7MEM) > 400


# =====================================================================================
WC, GC, OCc, AC, LC, FC, BC = QC, KC, VC, SC, OC, PURPLE, XC     # weights grads optim acts logits frozen buf
TRIM = 0.0


def cn(x):
    """Group digits with commas for big integers."""
    return f"{x:,}"


class Card(VGroup):
    """One GPU drawn as a tall outline; stack(items) fills it bottom-up, 1 GB = H/cap units."""

    def __init__(self, x=0.0, H=4.3, W=1.45, y0=-2.35, cap=CARD, title="H20 · 96 GB", tsize=24, show_usable=False):
        super().__init__()
        self.H, self.W, self.y0, self.cap, self.x = H, W, y0, cap, x
        self.u = H / cap
        self.frame = RoundedRectangle(corner_radius=0.08, width=W, height=H, stroke_color=INK2, stroke_width=2.5,
                                      fill_color=PANEL, fill_opacity=0.5).move_to([x, y0 + H / 2, 0])
        self.title = T(title, size=tsize, color=INK).next_to(self.frame, UP, buff=0.12)
        self.add(self.frame, self.title)
        if show_usable:
            yy = y0 + USABLE * self.u
            self.usable = DashedLine([x - W / 2, yy, 0], [x + W / 2, yy, 0], color=OC, stroke_width=2.5, dash_length=0.09)
            self.add(self.usable)

    def stack(self, items, labels=True, side=RIGHT, lsize=20, inner=True):
        g = VGroup()
        y = self.y0
        for name, gb, col in items:
            h = max(gb * self.u, 0.012)
            r = Rectangle(width=self.W - 0.16, height=h, stroke_width=0, fill_color=col, fill_opacity=0.85)
            r.move_to([self.x, y + h / 2, 0])
            y += h
            g.add(r)
        g.labels = VGroup()
        return g

    def top_of(self, total_gb):
        return self.y0 + total_gb * self.u


def chip(text, color, size=26):
    sq = RoundedRectangle(corner_radius=0.05, width=0.32, height=0.32, stroke_width=0, fill_color=color, fill_opacity=0.9)
    t = T(text, size=size, color=INK)
    return VGroup(sq, t).arrange(RIGHT, buff=0.15)


def hbar(gb, color, unit, h=0.42, label=None, lsize=22, lcolor=INK):
    r = Rectangle(width=max(gb * unit, 0.02), height=h, stroke_width=0, fill_color=color, fill_opacity=0.88)
    if label is None:
        return r
    t = M(label, size=lsize, color=lcolor).next_to(r, RIGHT, buff=0.15)
    return VGroup(r, t)


def eqline(*parts, size=28, buff=0.12):
    """parts: (text, color) pairs, laid out left to right."""
    return VGroup(*[M(t, size=size, color=c) for t, c in parts]).arrange(RIGHT, buff=buff)


class VramVideo(Explainer):
    VIDEO_NAME = "vram"

    def construct(self):
        only = os.environ.get("VRAM_ONLY")
        secs = [self.s1, self.s2, self.s3, self.s4, self.s5, self.s6, self.s7, self.s8]
        parts = only.split(",") if only else []
        if not only or "T" in parts:
            self.title_card("微调显存账怎么算", "用 8 张 H20，算清 7B 和 30B Omni 微调时每张卡装了什么", tag="动手微调 · 显存")
        for i, f in enumerate(secs, 1):
            if only and str(i) not in parts:
                continue
            f()
            self.wipe()
        if not only or "E" in parts:
            self.end_card([
                "账本四行：权重、梯度、优化器状态跟参数走，激活跟数据走",
                "模型状态 = 16 × 可训练参数 + 2 × 冻结参数，再按 ZeRO 切",
                "MoE 的模型状态按总参数算，激活按激活参数算",
                "激活 = b × s × 层数 × 每层每 token 字节；一分钟视频就过 90 GB",
                "长序列靠重算和 FlashAttention，logits 只算回答部分",
                "30B Omni 全参：ZeRO-3 加重算，每卡约 69 GB，装得下",
            ])

    # ------------------------------------------------------------------ 1
    def s1(self):
        self.section("账本和这台机器", "1")
        cards = VGroup(*[Card(x=-5.25 + i * 1.5, H=2.6, W=1.05, y0=-1.0, title="96 GB", tsize=22) for i in range(8)])
        tot = T("8 × 96 GB = 768 GB", size=34, color=INK).move_to([0, 2.35, 0])
        self.say("想在 8 张 H20 上微调 Omni，第一个问题不是学习率，而是每张卡装不装得下。",
                 LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cards], lag_ratio=0.08), run_time=1.6)
        self.say("每张 H20 有 96 GB 显存，8 张一共 768 GB。", Write(tot), run_time=1.0)
        self.say("这一集 1 GB 都按 10 亿字节算，数字好心算。")
        one = Card(x=-3.2, H=4.3, W=1.6, y0=-2.35, show_usable=True)
        self.say("但训练时每张卡只能用自己那 96 GB，所以账要按单卡来算。",
                 FadeOut(tot), *[c.animate.set_opacity(0.15) for c in cards[1:]],
                 ReplacementTransform(cards[0], one), run_time=1.4)
        self.play_more(*[FadeOut(c) for c in cards[1:]], run_time=0.4)
        ulab = T("放心用 ≈ 86 GB", size=24, color=OC).next_to(one.usable, RIGHT, buff=0.2)
        self.say("运行时自己也要占地方：CUDA 上下文、通信缓冲、碎片，经验上留一成。",
                 Create(one.usable), FadeIn(ulab), run_time=1.0)
        self.say("所以每张卡真正能放心分配的，大约 86 GB。", Indicate(ulab, color=OC), run_time=1.0)
        legend = VGroup(chip("权重", WC), chip("梯度", GC), chip("优化器状态", OCc), chip("激活", AC)) \
            .arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([2.4, 0.9, 0])
        self.say("显存账本只有四行：权重、梯度、优化器状态、激活。",
                 LaggedStart(*[FadeIn(l, shift=LEFT * 0.2) for l in legend], lag_ratio=0.2), run_time=1.4)
        br1 = Brace(legend[:3], RIGHT, color=INK2)
        bt1 = T("跟参数个数走", size=24, color=INK).next_to(br1, RIGHT, buff=0.15)
        br2 = Brace(legend[3], RIGHT, color=INK2)
        bt2 = T("跟数据走", size=24, color=AC).next_to(br2, RIGHT, buff=0.15)
        self.say("前三行只跟参数个数有关，合起来叫模型状态。", GrowFromCenter(br1), FadeIn(bt1), run_time=1.0)
        self.say("第四行跟数据走：batch 多大、序列多长、模型几层。", GrowFromCenter(br2), FadeIn(bt2), run_time=1.0)
        self.wipe(keep=())
        # 16 bytes strip
        parts = [("bf16\n权重", 2, WC), ("bf16\n梯度", 2, GC), ("fp32\n主权重", 4, OCc), ("Adam m", 4, OCc), ("Adam v", 4, OCc)]
        u = 0.62
        strip = VGroup()
        for name, b, col in parts:
            r = Rectangle(width=b * u, height=0.75, stroke_color=BG, stroke_width=3, fill_color=col, fill_opacity=0.85)
            n = M(str(b), size=30, color=BG).move_to(r)
            strip.add(VGroup(r, n))
        strip.arrange(RIGHT, buff=0).move_to([0, 1.2, 0])
        names = VGroup()
        for (name, b, col), s in zip(parts, strip):
            names.add(T(name, size=24, color=INK, line_spacing=0.8).next_to(s, DOWN, buff=0.18))
        tot16 = M("合计 16 字节 / 参数", size=34, color=INK).next_to(names, DOWN, buff=0.35)
        grp = VGroup(strip, names, tot16)
        grp.move_to([0, 1.3, 0])
        self.say("前面 ZeRO 那集推过：混合精度加 AdamW，每个可训练参数占 16 字节。",
                 LaggedStart(*[FadeIn(s, shift=UP * 0.2) for s in strip], lag_ratio=0.15), FadeIn(names), run_time=1.6)
        self.play_more(Write(tot16), run_time=0.8)
        self.say("这集不再推它，而是拿两个真实的 Omni 配置，把每一行都填上数。")
        f1 = T("每卡显存 = 模型状态 ÷ 切分份数 + 激活 + 缓冲", size=32, color=INK).move_to([0, -0.9, 0])
        self.say("最后要算的就是这一行：模型状态按卡切分，再加上激活和一点缓冲。", Write(f1), run_time=1.6)
        cases = VGroup(
            T("Qwen2.5-Omni-7B", size=28, color=QC), T("Qwen3-Omni-30B-A3B", size=28, color=KC)
        ).arrange(RIGHT, buff=1.6).move_to([0, -1.8, 0])
        self.say("两个例子：一个 7B 的稠密 Omni，一个 30B 的 MoE Omni。", FadeIn(cases, shift=UP * 0.2), run_time=1.0)

    # ------------------------------------------------------------------ 2
    def s2(self):
        self.section("先数参数：Omni 不只是一个大模型", "2")
        aud = box(2.4, 0.9, color=CYAN, label="音频编码器", size=24).move_to([-4.3, 1.6, 0])
        vis = box(2.4, 0.9, color=LIME, label="视觉编码器", size=24).move_to([-4.3, -0.4, 0])
        thk = box(2.6, 2.9, color=QC, label="Thinker", size=30).move_to([-0.6, 0.6, 0])
        tlk = box(2.2, 0.9, color=SC, label="Talker", size=26).move_to([3.0, 0.6, 0])
        wav = box(1.8, 0.9, color=OC, label="语音解码", size=24).move_to([5.4, 0.6, 0])
        arrs = VGroup(arrow(aud.get_right(), thk.get_left() + UP * 0.6), arrow(vis.get_right(), thk.get_left() + DOWN * 0.6),
                      arrow(thk.get_right(), tlk.get_left()), arrow(tlk.get_right(), wav.get_left()))
        self.say("Omni 拆开是几块：听声音的音频编码器、看画面的视觉编码器、",
                 FadeIn(aud, shift=RIGHT * 0.2), FadeIn(vis, shift=RIGHT * 0.2), run_time=1.0)
        self.say("负责思考和写字的 Thinker，还有负责说话的 Talker。",
                 FadeIn(thk), Create(arrs[0]), Create(arrs[1]), run_time=1.0)
        self.play_more(FadeIn(tlk), FadeIn(wav), Create(arrs[2]), Create(arrs[3]), run_time=0.8)
        nm = T("Qwen2.5-Omni-7B：名字 7B，模型卡写 11B", size=28, color=INK).move_to([0, -1.9, 0])
        self.say("Qwen2.5-Omni-7B 名字叫 7B，模型卡上写的却是 11B：多出来的是编码器和说话那一半。",
                 FadeIn(nm), run_time=1.0)
        cross = VGroup(Line(tlk.get_corner(UL), tlk.get_corner(DR), color=RED, stroke_width=5),
                       Line(wav.get_corner(UL), wav.get_corner(DR), color=RED, stroke_width=5))
        self.say("微调只想让它答得更好时，只加载 Thinker 这一侧，Talker 根本不用进显存。",
                 Create(cross), VGroup(tlk, wav, arrs[2], arrs[3]).animate.set_opacity(0.3), run_time=1.0)
        self.wipe()
        # config card + arithmetic for the 7B thinker LLM
        cfg = VGroup(
            M("hidden   3584", size=26), M("layers   28", size=26), M("heads    28 / kv 4", size=26),
            M("ffn      18944", size=26), M("vocab    152064", size=26)
        ).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        cfgbox = SurroundingRectangle(cfg, color=QC, buff=0.25, corner_radius=0.1)
        cfgt = T("Thinker 的语言模型", size=24, color=QC).next_to(cfgbox, UP, buff=0.12)
        CF = VGroup(cfgbox, cfg, cfgt).move_to([-4.3, 0.5, 0])
        self.say("先算 Thinker 里的语言模型：隐藏维 3584，28 层，FFN 18944，词表 152064。", FadeIn(CF), run_time=1.0)
        ln = [
            eqline(("注意力", INK2), ("3584²×2 + 3584×512×2", INK), ("≈ 2936 万", QC), size=26),
            eqline(("MLP", INK2), ("3 × 3584 × 18944", INK), ("≈ 2.04 亿", QC), size=26),
            eqline(("× 28 层", INK2), ("2.33 亿 × 28", INK), ("≈ 65.3 亿", QC), size=26),
            eqline(("词表", INK2), ("152064 × 3584 × 2", INK), ("≈ 10.9 亿", QC), size=26),
        ]
        assert round(2 * EMB7 / 1e8, 1) == 10.9
        col = VGroup(*ln).arrange(DOWN, buff=0.38, aligned_edge=LEFT).move_to([1.9, 0.9, 0])
        self.say("一层里，注意力约 2936 万个参数，MLP 是三个大矩阵，约 2.04 亿。",
                 FadeIn(ln[0], shift=LEFT * 0.2), run_time=0.8)
        self.play_more(FadeIn(ln[1], shift=LEFT * 0.2), run_time=0.8)
        self.say("一层 2.33 亿，乘 28 层是 65.3 亿。", FadeIn(ln[2], shift=LEFT * 0.2), run_time=0.8)
        self.say("输入 embedding 和输出头不共享，各 5.45 亿，加起来 10.9 亿。", FadeIn(ln[3], shift=LEFT * 0.2), run_time=0.8)
        res = eqline(("语言模型合计", INK), ("76.2 亿", QC), size=32).move_to([1.9, -1.2, 0])
        self.say("语言模型一共 76.2 亿。注意 MLP 占了大头，这一点后面算激活还会再见到。", Write(res), run_time=1.0)
        self.wipe()
        # stacked bar for the 7B thinker
        u = 1.25
        segs = [(P7_LLM / 1e9, QC, "语言模型 76.2 亿"), (P7_AUD / 1e9, CYAN, "音频 6.4 亿"), (P7_VIS / 1e9, LIME, "视觉 6.8 亿")]
        bar = VGroup(*[Rectangle(width=v * u, height=0.7, stroke_color=BG, stroke_width=2, fill_color=c, fill_opacity=0.85)
                       for v, c, _ in segs]).arrange(RIGHT, buff=0).move_to([-0.3, 1.6, 0])
        labs = VGroup(T(segs[0][2], size=24, color=BG).move_to(bar[0]),
                      T("音频 6.4 亿", size=24, color=CYAN).next_to(bar[1], UP, buff=0.15).shift(LEFT * 0.4),
                      T("视觉 6.8 亿", size=24, color=LIME).next_to(bar[2], DOWN, buff=0.15).shift(RIGHT * 0.2))
        tt = eqline(("Thinker 合计", INK), ("89.3 亿", INK), size=30).next_to(bar, DOWN, buff=0.85)
        self.say("再加上音频编码器 6.4 亿、视觉编码器 6.8 亿，Thinker 一共 89.3 亿。",
                 GrowFromEdge(bar, LEFT), FadeIn(labs), run_time=1.4)
        self.play_more(FadeIn(tt), run_time=0.6)
        frz = SurroundingRectangle(bar[1:], color=PURPLE, buff=0.08)
        frzt = T("通常冻结", size=24, color=PURPLE).next_to(frz, RIGHT, buff=0.2)
        self.say("微调 Omni 时，两个编码器通常冻结，只训语言模型。这会让账便宜很多。", Create(frz), FadeIn(frzt), run_time=1.0)
        self.wipe()
        # ---- the 30B MoE
        h30 = T("Qwen3-Omni-30B-A3B：Thinker 是 MoE", size=30, color=KC).move_to([0, 2.5, 0])
        grid = VGroup(*[Square(0.3, stroke_color=LINE, stroke_width=1.5, fill_color=PANEL2, fill_opacity=1) for _ in range(128)])
        grid.arrange_in_grid(rows=8, cols=16, buff=0.06).move_to([-2.4, 0.2, 0])
        lit = [3, 17, 38, 52, 71, 90, 101, 125]
        self.say("再看 Qwen3-Omni-30B-A3B：它的 Thinker 是 MoE，48 层，每层 128 个专家。",
                 FadeIn(h30), LaggedStart(*[FadeIn(s) for s in grid], lag_ratio=0.004), run_time=1.6)
        self.say("每个 token 由路由器挑 8 个专家来算，其余 120 个这次不参与。",
                 *[grid[i].animate.set_fill(KC, opacity=1) for i in lit], run_time=1.0)
        e1 = eqline(("一个专家", INK2), ("3 × 2048 × 768", INK), ("= 472 万", KC), size=26)
        e2 = eqline(("128 个专家", INK2), ("472 万 × 128", INK), ("≈ 6.04 亿 / 层", KC), size=26)
        ec = VGroup(e1, e2).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([3.6, 0.6, 0])
        if ec.width > 6.0:
            ec.scale_to_fit_width(6.0).move_to([3.6, 0.6, 0])
        self.say("一个专家是三个 2048 乘 768 的矩阵，472 万参数；一层 128 个，就是 6.04 亿。",
                 FadeIn(e1, shift=LEFT * 0.2), run_time=0.8)
        self.play_more(FadeIn(e2, shift=LEFT * 0.2), run_time=0.8)
        self.wipe(keep=(h30,))
        u = 0.19
        bt = hbar(P3_LLM / 1e9, KC, u, h=0.6)
        ba = hbar(A3_LLM / 1e9, OC, u, h=0.6)
        rows = VGroup(VGroup(T("总参数", size=26, color=INK).set_width(1.3), bt),
                      VGroup(T("激活参数", size=26, color=INK).set_width(1.3), ba))
        for r_ in rows:
            r_.arrange(RIGHT, buff=0.3)
        rows.arrange(DOWN, buff=0.5, aligned_edge=LEFT).move_to([-0.6, 0.9, 0]).to_edge(LEFT, buff=0.7)
        nt = M("305.3 亿", size=28, color=KC).next_to(bt, RIGHT, buff=0.2)
        na = M("33.5 亿", size=28, color=OC).next_to(ba, RIGHT, buff=0.2)
        self.say("全部加起来，语言模型总共 305.3 亿参数，每个 token 真正用到的只有 33.5 亿。",
                 GrowFromEdge(bt, LEFT), GrowFromEdge(ba, LEFT), FadeIn(nt), FadeIn(na), run_time=1.4)
        q = T("显存该按哪个算？", size=34, color=INK).move_to([0, -1.0, 0])
        self.say("这里有个关键问题：算显存，该按 305 亿，还是按 33.5 亿？", Write(q), run_time=1.0)
        a1 = T("模型状态 → 按总参数", size=30, color=KC)
        a2 = T("激活 → 按激活参数", size=30, color=OC)
        ans = VGroup(a1, a2).arrange(RIGHT, buff=1.0).move_to([0, -1.0, 0])
        self.say("答案是两个都用：所有专家的权重都得在显存里，所以模型状态按总参数算。",
                 ReplacementTransform(q, a1), run_time=1.0)
        self.say("一条一分钟的视频样本有一万多个 token，每个走 8 个专家，平均每个专家能分到 800 多个。")
        self.say("所以一步下来，128 个专家几乎全都有梯度，全都要优化器状态。")
        self.say("而激活只留每个 token 真正走过的那 8 个专家的中间结果，所以按激活参数算。",
                 FadeIn(a2, shift=LEFT * 0.2), run_time=0.8)
        wrong = T("误解：A3B 就按 3B 算显存", size=30, color=RED).move_to([0, -2.05, 0])
        self.say("常见误解：A3B 就按 3B 算显存。这么算，模型状态只有 53.7 GB，真实是 488.5 GB，差了九倍。",
                 FadeIn(wrong), run_time=0.8)
        self.say("面试：MoE 省的是算力，不省模型状态的显存。")

    # ------------------------------------------------------------------ 3
    def s3(self):
        self.section("模型状态：16 字节乘上去，再切 8 份", "3")
        f = VGroup(
            eqline(("16 × 76.2 亿", INK), ("= 121.85 GB", WC), size=30),
            eqline(("2 × 13.2 亿", INK), ("= 2.63 GB", PURPLE), size=30),
            eqline(("合计", INK2), ("124.48 GB", INK), size=34),
        ).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([3.3, 1.2, 0])
        assert round(P7_FRZ / 1e8, 1) == 13.2
        tag = VGroup(T("可训练", size=28, color=WC).next_to(f[0], LEFT, buff=0.3),
                     T("冻结", size=28, color=PURPLE).next_to(f[1], LEFT, buff=0.3))
        self.say("先算 7B 全参微调：可训练的是语言模型 76.2 亿，每个 16 字节，就是 121.85 GB。",
                 FadeIn(f[0], shift=LEFT * 0.2), FadeIn(tag[0]), run_time=1.0)
        self.say("冻结的两个编码器没有梯度、没有优化器状态，只要 bf16 权重 2 字节：2.63 GB。",
                 FadeIn(f[1], shift=LEFT * 0.2), FadeIn(tag[1]), run_time=1.0)
        self.say("合计约 124.5 GB。冻结一个参数的开销，只有训练它的八分之一。", Write(f[2]), run_time=1.0)
        card = Card(x=-4.2, show_usable=True)
        card.title.next_to(card.frame, RIGHT, buff=0.25).align_to(card.frame, UP)
        w = card.stack([("w", 2 * P7_THK / GB, WC), ("g", 2 * P7_LLM / GB, GC), ("o", 12 * P7_LLM / GB, OCc)])
        lim = DashedLine([card.x - 1.0, card.top_of(96), 0], [card.x + 1.0, card.top_of(96), 0], color=RED, stroke_width=3)
        self.say("一张 H20 放进去试试：权重、梯度、优化器状态一层层摞上去，直接冲出卡顶。",
                 FadeIn(card), LaggedStart(*[GrowFromEdge(b, DOWN) for b in w], lag_ratio=0.5), run_time=2.4)
        self.play_more(Create(lim), Indicate(w[2], color=RED), run_time=0.8)
        self.wipe(keep=(f,))
        fsum = eqline(("7B 模型状态", INK2), ("124.48 GB", INK), size=30).move_to([1.6, 2.3, 0])
        self.play_more(ReplacementTransform(f, fsum), run_time=0.7)
        # ZeRO-2 and ZeRO-3 cards for 7B
        cA = Card(x=-4.6, show_usable=True, title="ZeRO-2")
        cB = Card(x=-1.6, show_usable=True, title="ZeRO-3")
        sA = cA.stack([("w", Z2_7_W, WC), ("go", Z2_7_GO, GC)])
        sB = cB.stack([("all", Z3_7, OCc)])
        lA = VGroup(M("权重整份 17.9", size=28, color=WC), M("梯度+优化器 ÷8：13.3", size=28, color=GC),
                    M("= 31.2 GB", size=32, color=INK)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        lA.next_to(cB, RIGHT, buff=0.7).shift(UP * 0.9)
        self.say("8 张卡开 ZeRO-2：每卡留一整份 bf16 权重 17.9 GB，梯度和优化器状态切成 8 份，13.3 GB。",
                 FadeIn(cA), GrowFromEdge(sA, DOWN), FadeIn(lA[:2]), run_time=1.4)
        self.say("每卡 31.2 GB，离 86 还很远。", FadeIn(lA[2]), run_time=0.6)
        lB = M("ZeRO-3：124.5 ÷ 8 = 15.6 GB", size=30, color=OCc).next_to(lA, DOWN, buff=0.7, aligned_edge=LEFT)
        self.say("ZeRO-3 连权重也切，每卡只剩 124.5 除以 8，15.6 GB。", FadeIn(cB), GrowFromEdge(sB, DOWN), FadeIn(lB), run_time=1.2)
        self.say("7B 的模型状态，在这台机器上怎么都装得下。真正的压力在后面的激活。")
        self.wipe()
        # 30B
        g = VGroup(
            eqline(("16 × 305.3 亿", INK), ("= 488.5 GB", WC), size=30),
            eqline(("2 × 11.9 亿", INK), ("= 2.4 GB", PURPLE), size=30),
            eqline(("合计", INK2), ("490.9 GB", INK), size=34),
        ).arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([2.8, 1.6, 0])
        assert round(P3_FRZ / 1e8, 1) == 11.9
        self.say("换成 30B：16 乘 305.3 亿是 488.5 GB，冻结的编码器再加 2.4 GB，合计 490.9 GB。",
                 LaggedStart(*[FadeIn(x, shift=LEFT * 0.2) for x in g], lag_ratio=0.3), run_time=1.6)
        c2 = Card(x=-4.9, show_usable=True, title="ZeRO-2")
        c2.title.next_to(c2.frame, RIGHT, buff=0.25).align_to(c2.frame, UP)
        s2 = c2.stack([("w", Z2_3_W, WC), ("go", Z2_3_GO, GC)])
        lim = DashedLine([c2.x - 1.0, c2.top_of(96), 0], [c2.x + 1.0, c2.top_of(96), 0], color=RED, stroke_width=3)
        l2 = VGroup(M("权重整份 63.4", size=28, color=WC), M("+ 53.4", size=28, color=GC),
                    M("= 116.9 GB > 96", size=30, color=RED)).arrange(DOWN, buff=0.16, aligned_edge=LEFT).next_to(c2.frame, RIGHT, buff=0.35)
        l2.shift(DOWN * 0.6)
        self.say("ZeRO-2 每卡要放一整份 bf16 权重，光这一项就 63.4 GB，再加切开的 53.4，116.9 GB，超了。",
                 FadeIn(c2), GrowFromEdge(s2, DOWN), FadeIn(l2), run_time=1.6)
        self.play_more(Create(lim), Indicate(s2[1], color=RED), run_time=0.8)
        c3 = Card(x=0.9, show_usable=True, title="ZeRO-3")
        s3 = c3.stack([("all", Z3_3, OCc)])
        l3 = M("490.9 ÷ 8 = 61.4 GB", size=28, color=OCc).next_to(c3.frame, RIGHT, buff=0.3).shift(DOWN * 0.8)
        self.play_more(g.animate.set_opacity(0), run_time=0.4)
        self.say("30B 全参只能 ZeRO-3：490.9 除以 8，每卡 61.4 GB。", FadeIn(c3), GrowFromEdge(s3, DOWN), FadeIn(l3), run_time=1.4)
        b3 = c3.stack([("all", Z3_3, OCc), ("buf", BUF3, BC)])[1]
        bl = T("拼层缓冲 2.5", size=26, color=BC).next_to(c3.frame, RIGHT, buff=0.3).match_y(b3)
        self.say("ZeRO-3 算每一层前要把这层拼完整：MoE 一层 6.2 亿参数，bf16 是 1.25 GB。",
                 GrowFromEdge(b3, DOWN), run_time=0.8)
        assert round(PER3_TOT / 1e8, 1) == 6.2
        self.say("再预取下一层，同时就有两层，约 2.5 GB。这样还剩 20 多 GB 给激活。", FadeIn(bl), run_time=0.6)
        rule = T("模型状态 = 16 × 可训练 + 2 × 冻结，再看 ZeRO 哪一级装得下", size=28, color=INK).move_to([0, -2.1, 0])
        self.wipe(keep=())
        self.say("面试：先算 16 乘可训练参数，加 2 乘冻结参数，再看 ZeRO 哪一级装得下。", Write(rule), run_time=1.4)
        z = VGroup(M("ZeRO-2：2P + 14Pₜ ÷ N", size=32, color=GC), M("ZeRO-3：(2P + 14Pₜ) ÷ N", size=32, color=OCc)) \
            .arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([0, 0.8, 0])
        self.say("这里 P 是装进显存的全部参数，Pₜ 是可训练的那部分，N 是卡数。", FadeIn(z, shift=UP * 0.2), run_time=1.0)

    # ------------------------------------------------------------------ 4
    def s4(self):
        self.section("LoRA：只训小矩阵，冻结的大头只占 2 字节", "4")
        self.say("LoRA 的原理下一集细讲，这里只算账：底座冻结，只训挂在旁边的低秩小矩阵。")
        W = Rectangle(width=2.6, height=2.6, stroke_color=PURPLE, stroke_width=2, fill_color=PURPLE, fill_opacity=0.3).move_to([-4.0, 0.5, 0])
        Wt = T("W 冻结", size=26, color=INK).move_to(W)
        A = Rectangle(width=0.35, height=2.6, stroke_color=WC, stroke_width=2, fill_color=WC, fill_opacity=0.7).next_to(W, RIGHT, buff=0.5)
        B = Rectangle(width=2.6, height=0.35, stroke_color=WC, stroke_width=2, fill_color=WC, fill_opacity=0.7).next_to(A, RIGHT, buff=0.3).align_to(W, UP)
        At = T("A", size=24, color=INK).next_to(A, DOWN, buff=0.1)
        Bt = T("B", size=24, color=INK).next_to(B, DOWN, buff=0.1)
        self.play_more(FadeIn(W), FadeIn(Wt), run_time=0.6)
        rr = eqline(("一对 A、B：", INK), ("r × (in + out)", WC), size=28).move_to([2.2, -1.0, 0])
        self.say("一个 in 乘 out 的矩阵，挂一对秩为 r 的 A 和 B，新增 r 乘 in 加 out 个参数。",
                 FadeIn(A), FadeIn(B), FadeIn(At), FadeIn(Bt), FadeIn(rr), run_time=1.2)
        self.wipe()
        L = VGroup()
        for i, (lab, ex) in enumerate([("q、o", "16 × (3584 + 3584) × 2"), ("k、v", "16 × (3584 + 512) × 2"),
                                       ("gate、up、down", "16 × (3584 + 18944) × 3")]):
            y = 2.3 - 0.55 * i
            lt = M(lab, size=28, color=INK2)
            lt.move_to([-2.2, y, 0], aligned_edge=RIGHT)
            et = M(ex, size=28, color=INK).move_to([-1.8, y, 0], aligned_edge=LEFT)
            L.add(VGroup(lt, et))
        L.add(eqline(("每层", INK2), ("≈ 144 万", WC), ("× 28 层 ≈ 4037 万", WC), size=28)
              .move_to([-1.8, 2.3 - 0.55 * 3, 0], aligned_edge=LEFT))
        self.say("7B，rank 取 16，七个线性层都挂：每层约 144 万，28 层共 4037 万，只占语言模型的 0.5%。",
                 LaggedStart(*[FadeIn(x, shift=LEFT * 0.2) for x in L], lag_ratio=0.3), run_time=1.8)
        u = 0.075
        base = hbar(2 * P7_THK / GB, PURPLE, u, h=0.55)
        lor = hbar(16 * LORA7 / GB, WC, u, h=0.55)
        row = VGroup(base, lor).arrange(RIGHT, buff=0).move_to([-3.2, -1.2, 0]).align_to(L, LEFT)
        bl = T("冻结底座 89.3 亿 × 2 = 17.9", size=28, color=PURPLE).next_to(row, UP, buff=0.15).align_to(row, LEFT)
        ll = M("LoRA 4037 万 × 16 = 0.65", size=28, color=WC).next_to(row, RIGHT, buff=0.25)
        tot = M("= 18.5 GB", size=30, color=INK).next_to(row, DOWN, buff=0.35).align_to(row, LEFT)
        self.say("这 4037 万参数照样每个 16 字节，0.65 GB；冻结底座 89.3 亿乘 2，17.9 GB。",
                 GrowFromEdge(row, LEFT), FadeIn(bl), FadeIn(ll), run_time=1.2)
        self.say("合计 18.5 GB，一张 H20 就装下了；8 张卡各跑一份数据也行。", Write(tot), run_time=0.8)
        self.wipe()
        h = T("30B MoE：LoRA 挂在哪，差别很大", size=30, color=KC).move_to([0, 2.5, 0])
        u = 0.32
        a = hbar(16 * LORA3_ATT / GB, WC, u, h=0.6)
        e = hbar(16 * LORA3_EXP / GB, KC, u, h=0.6)
        ra = VGroup(T("只挂注意力", size=26, color=INK).set_width(2.2), a, M("1337 万 → 0.21 GB", size=28, color=WC)).arrange(RIGHT, buff=0.3)
        re_ = VGroup(T("挂全部专家", size=26, color=INK).set_width(2.2), e, M("8.30 亿 → 13.3 GB", size=28, color=KC)).arrange(RIGHT, buff=0.3)
        rows = VGroup(ra, re_).arrange(DOWN, buff=0.6, aligned_edge=LEFT).move_to([0, 0.8, 0])
        self.say("30B 的 MoE 上，LoRA 只挂注意力：每层 27.9 万，48 层 1337 万，0.21 GB。",
                 FadeIn(h), FadeIn(ra[0]), GrowFromEdge(a, LEFT), FadeIn(ra[2]), run_time=1.2)
        self.say("要是挂到全部 128 个专家，每个专家三对 A、B：每层 1730 万，48 层 8.30 亿，13.3 GB。",
                 FadeIn(re_[0]), GrowFromEdge(e, LEFT), FadeIn(re_[2]), run_time=1.4)
        self.say("差了 60 多倍。专家越多，挂在专家上的 LoRA 就越不像小矩阵。")
        bb = VGroup(M("底座 317.2 亿 × 2 = 63.4 GB", size=28, color=PURPLE),
                    M("ZeRO-3 切 8 份 → 7.9 GB / 卡", size=28, color=PURPLE)).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([0, -1.4, 0])
        self.say("底座 317.2 亿冻结在 bf16 里是 63.4 GB，单卡装得下；用 ZeRO-3 切开，每卡只要 7.9 GB。",
                 FadeIn(bb[0]), run_time=0.8)
        self.play_more(FadeIn(bb[1], shift=UP * 0.1), run_time=0.6)
        self.wipe(keep=())
        w = T("误解：LoRA 显存很小", size=32, color=RED).move_to([0, 1.4, 0])
        w2 = T("LoRA 省的是模型状态，激活基本照付", size=32, color=INK).move_to([0, 0.2, 0])
        self.say("常见误解：LoRA 显存很小。它省的是模型状态，激活基本照付。", FadeIn(w), FadeIn(w2, shift=UP * 0.1), run_time=1.0)

    # ------------------------------------------------------------------ 5
    def s5(self):
        self.section("激活：一个 token 在一层里留下多少个数", "5")
        self.say("前向时，凡是反向要用到的中间结果都得留着，这些就是激活。")
        self.say("混合精度那集用过一个粗估公式；Qwen 用的是 SwiGLU 和分组注意力，这次我们直接数。")
        # block diagram of one layer, each saved tensor drawn with width ∝ its size
        unit = 10.8 / A7_MLP * 1.0
        rows = [
            ("RMSNorm 输入", H7, "h", WC),
            ("归一化输出", H7, "h", WC),
            ("Q", H7, "h", QC),
            ("K、V", 2 * KV7, "2 × 512", QC),
            ("注意力输出", H7, "h", QC),
        ]
        mlp = [
            ("RMSNorm 输入", H7, "h", VC),
            ("归一化输出", H7, "h", VC),
            ("gate 输出", I7, "I", OC),
            ("SiLU 输出", I7, "I", OC),
            ("up 输出", I7, "I", OC),
            ("相乘结果", I7, "I", OC),
        ]

        def tensor_rows(spec, x0, y0, u):
            g = VGroup()
            for i, (nm, n, sym, c) in enumerate(spec):
                lab = T(nm, size=24, color=INK).move_to([x0, y0 - i * 0.48, 0], aligned_edge=RIGHT)
                bar = Rectangle(width=max(n * u, 0.05), height=0.34, stroke_width=0, fill_color=c, fill_opacity=0.85)
                bar.move_to([x0 + 0.25, lab.get_center()[1], 0], aligned_edge=LEFT)
                sy = M(sym, size=24, color=c).next_to(bar, RIGHT, buff=0.15)
                g.add(VGroup(lab, bar, sy))
            return g

        u = 3.6 / I7
        att = tensor_rows(rows, -2.2, 2.7, u)
        at = T("注意力块", size=28, color=QC).move_to([-5.4, att.get_center()[1], 0])
        self.say("先看注意力块：RMSNorm 的输入和输出各 h 个，", FadeIn(at), FadeIn(att[0]), FadeIn(att[1]), run_time=0.8)
        self.say("FlashAttention 反向要用的 Q、K、V 和输出：Q 和输出各 h，K、V 因为分组只有 512。",
                 FadeIn(att[2]), FadeIn(att[3]), FadeIn(att[4]), run_time=1.0)
        s1 = M("4h + 2×512 = 15,360", size=30, color=QC).move_to([4.0, att.get_center()[1], 0])
        self.say("注意力块每个 token 留 4h 加 1024，一共 15,360 个数。", Write(s1), run_time=0.8)
        mb = tensor_rows(mlp, -2.2, 0.3, u)
        mt = T("MLP 块", size=28, color=OC).move_to([-5.4, mb.get_center()[1], 0])
        self.say("MLP 块：又一个 RMSNorm，输入输出 2h；然后 gate、SiLU、up、相乘，四个都是 I 维。",
                 FadeIn(mt), LaggedStart(*[FadeIn(r) for r in mb], lag_ratio=0.15), run_time=1.6)
        s2 = M("2h + 4I = 82,944", size=30, color=OC).move_to([4.4, mb.get_center()[1], 0])
        self.say("I 是 18944，所以 MLP 块留 2h 加 4I，82,944 个数，占一层的 84%。", Write(s2), run_time=0.8)
        self.wipe()
        sumg = VGroup(
            M("15,360 + 82,944 = 98,304 个数", size=32, color=INK),
            M("× 2 字节 = 196,608 字节 ≈ 0.2 MB", size=32, color=AC),
            M("× 28 层 ≈ 5.5 MB / token", size=36, color=AC),
        ).arrange(DOWN, buff=0.4).move_to([0, 1.3, 0])
        self.say("一层合计 98,304 个数，bf16 每个 2 字节，每 token 每层约 0.2 MB。",
                 FadeIn(sumg[0], shift=UP * 0.2), run_time=0.8)
        self.play_more(FadeIn(sumg[1], shift=UP * 0.2), run_time=0.6)
        self.say("乘 28 层，一个 token 要留 5.5 MB。", FadeIn(sumg[2], shift=UP * 0.2), run_time=0.8)
        note = T("融合算子下的理想下限，默认实现更大", size=32, color=OC).move_to([0, -0.9, 0])
        self.say("这是用融合算子时的理想下限；HF 默认的 RMSNorm 会多存几份 fp32，真实跑起来更大。", FadeIn(note), run_time=0.8)
        self.wipe()
        F = T("激活 = b × s × 层数 × 每层每 token 字节", size=36, color=INK).move_to([0, 1.8, 0])
        self.say("于是激活的公式很简单：batch 乘序列长度乘层数，再乘每层每 token 的字节数。", Write(F), run_time=1.4)
        dots = VGroup(*[M(t, size=30, color=c) for t, c in (("b ×2 → ×2", AC), ("s ×2 → ×2", AC), ("层数 ×2 → ×2", AC))]) \
            .arrange(RIGHT, buff=0.9).move_to([0, 0.6, 0])
        self.say("三个因子都是线性的：任何一个翻倍，激活就翻倍。", FadeIn(dots, shift=UP * 0.1), run_time=0.8)
        self.wipe(keep=())
        m3 = VGroup()
        for i, (lab, lc, ex, ec, sz) in enumerate([
                ("注意力", QC, "2h + 3×4096 + 3×512 = 17,920", INK, 30),
                ("MoE", KC, "2h + 8 × (2h + 4×768) = 61,440", INK, 30),
                ("合计", INK2, "79,360 × 2 = 158,720 字节", INK, 30),
                ("× 48 层", INK2, "≈ 7.6 MB / token", AC, 34)]):
            y = 2.3 - 0.65 * i
            lt = M(lab, size=30, color=lc).move_to([-3.0, y, 0], aligned_edge=RIGHT)
            et = M(ex, size=sz, color=ec).move_to([-2.6, y, 0], aligned_edge=LEFT)
            m3.add(VGroup(lt, et))
        self.say("30B 的 MoE：注意力的 Q 是 4096 维，还多了 Q、K 归一化要存的输入，一层 17,920 个。",
                 FadeIn(m3[0], shift=LEFT * 0.2), run_time=0.8)
        self.say("MoE 部分：每个被选中的专家，各留一份输入拷贝、一份输出，和 4 个 768 维的中间量；8 个专家共 61,440 个。",
                 FadeIn(m3[1], shift=LEFT * 0.2), run_time=0.8)
        self.say("一层合计 158,720 字节，48 层，每个 token 7.6 MB。", FadeIn(m3[2]), FadeIn(m3[3]), run_time=0.8)
        cmp = T("参数多 4 倍，每 token 激活只多 4 成", size=32, color=OC).move_to([0, -0.9, 0])
        self.say("参数是 7B 的 4 倍，每 token 激活只多四成：没被选中的 120 个专家不留任何东西。", FadeIn(cmp), run_time=0.8)
        self.say("面试：MoE 的激活跟着激活参数走，模型状态跟着总参数走。")

    # ------------------------------------------------------------------ 6
    def s6(self):
        self.section("多模态：一分钟视频是多少个 token", "6")
        self.say("一句文字几十个 token；Omni 微调真正的大头，是音频和视频变出来的 token。")
        fr = Square(2.4, stroke_color=LIME, stroke_width=2.5, fill_color=PANEL2, fill_opacity=1).move_to([-4.5, 0.6, 0])
        ft = M("448 × 448", size=24, color=LIME).next_to(fr, UP, buff=0.12)
        gl = VGroup(*[Line(fr.get_left() + RIGHT * 2.4 * k / 32, fr.get_left() + RIGHT * 2.4 * k / 32, stroke_width=0) for k in range(1)])
        grid = VGroup()
        for k in range(1, 32):
            xx = fr.get_left()[0] + 2.4 * k / 32
            yy = fr.get_bottom()[1] + 2.4 * k / 32
            grid.add(Line([xx, fr.get_bottom()[1], 0], [xx, fr.get_top()[1], 0], stroke_width=0.8, color=LINE))
            grid.add(Line([fr.get_left()[0], yy, 0], [fr.get_right()[0], yy, 0], stroke_width=0.8, color=LINE))
        self.say("Qwen2.5-Omni 看一帧 448 乘 448 的画面，先切成 14 像素的小块：每边 32 块，共 1024 块。",
                 FadeIn(fr), FadeIn(ft), Create(grid), run_time=1.4)
        steps = VGroup(
            M("448 ÷ 14 = 32 → 32² = 1024 块", size=30, color=INK),
            M("2×2 合并 → 256", size=30, color=LIME),
            M("两帧合一，2 fps → 256 token / 秒", size=30, color=LIME),
            M("60 秒 → 15,360", size=34, color=LIME),
        ).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([1.6, 1.0, 0])
        self.play_more(FadeIn(steps[0], shift=LEFT * 0.2), run_time=0.6)
        merge = VGroup()
        for k in range(1, 16):
            xx = fr.get_left()[0] + 2.4 * k / 16
            yy = fr.get_bottom()[1] + 2.4 * k / 16
            merge.add(Line([xx, fr.get_bottom()[1], 0], [xx, fr.get_top()[1], 0], stroke_width=2, color=LIME))
            merge.add(Line([fr.get_left()[0], yy, 0], [fr.get_right()[0], yy, 0], stroke_width=2, color=LIME))
        self.say("相邻 2 乘 2 合成一个 token，剩 256 个。", Create(merge), FadeIn(steps[1], shift=LEFT * 0.2), run_time=1.0)
        fr2 = fr.copy().set_fill(opacity=0.6).shift(RIGHT * 0.25 + DOWN * 0.25)
        self.say("时间上相邻两帧再合成一组；按每秒 2 帧采样，每秒正好 256 个 token。",
                 FadeIn(fr2), FadeIn(steps[2], shift=LEFT * 0.2), run_time=1.0)
        self.say("一分钟视频，15,360 个视觉 token。", FadeIn(steps[3], shift=LEFT * 0.2), run_time=0.8)
        self.wipe()
        tbl = VGroup()
        hdr = VGroup(T("", size=24), T("7B", size=28, color=QC), T("30B", size=28, color=KC))
        rws = [
            ("视频 60 秒", "15,360", "11,760"),
            ("音频 60 秒", "1,500", "750"),
            ("文字", "640", "640"),
            ("合计 s", "17,500", "13,150"),
        ]
        grid = VGroup(*[T(a, size=30, color=INK) for a in ["token 数", "7B", "30B"]])
        for a, b, c in rws:
            grid.add(T(a, size=30, color=INK), M(b, size=32, color=QC), M(c, size=32, color=KC))
        grid[1].set_color(QC); grid[2].set_color(KC)
        grid.arrange_in_grid(rows=5, cols=3, buff=(1.6, 0.45), col_alignments="lrr").move_to([0, 0.9, 0])
        why = T("30B：视觉 16 像素一块，音频 80 毫秒一个", size=30, color=KC).next_to(grid, DOWN, buff=0.6)
        self.say("音频：Qwen2.5-Omni 每 40 毫秒一个 token，一分钟 1,500 个；再加 640 个文字 token。",
                 FadeIn(grid[:3]), FadeIn(grid[3:9]), FadeIn(grid[9:12]), run_time=1.2)
        self.say("合计 s 等于 17,500。", FadeIn(grid[12:]), run_time=0.6)
        self.say("Qwen3-Omni 的视觉块是 16 像素，每秒 196 个；音频每 80 毫秒一个，一分钟只有 750。",
                 FadeIn(why), Indicate(VGroup(*[grid[k] for k in range(2, 15, 3)]), color=KC, scale_factor=1.08), run_time=1.0)
        self.say("同一分钟视频，30B 的序列是 13,150。分辨率减半 token 变四分之一，帧率减半 token 减半。")
        self.wipe()
        card = Card(x=-4.3, show_usable=True)
        act = card.stack([("a", ACT7, AC)])
        lab = VGroup(M("5.5 MB × 17,500", size=28, color=INK), M("= 96.3 GB", size=36, color=AC)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        lab.move_to([0.6, 0.8, 0])
        self.say("现在代进公式：7B，一条一分钟视频，5.5 MB 乘 17,500，激活 96.3 GB。",
                 FadeIn(card), FadeIn(lab[0]), run_time=0.8)
        self.play_more(GrowFromEdge(act, DOWN), FadeIn(lab[1]), run_time=1.4)
        self.say("一条样本的激活，就比一整张卡还大，模型状态还没往里放。", Indicate(act, color=RED), run_time=1.0)
        l3 = M("30B：7.6 MB × 13,150 = 100.2 GB", size=28, color=KC).move_to([1.4, -0.6, 0])
        self.say("30B 也一样：7.6 MB 乘 13,150，100.2 GB。", FadeIn(l3), run_time=0.8)
        self.wipe()
        sc = VGroup(M("28 头 × 17,500² × 2 字节", size=30, color=INK), M("≈ 17 GB / 层", size=36, color=RED)) \
            .arrange(DOWN, buff=0.3).move_to([0, 1.2, 0])
        self.say("这还是开着 FlashAttention 的账。不开它，每层要存 s 乘 s 的注意力矩阵：",
                 FadeIn(sc[0]), run_time=0.8)
        self.say("28 个头乘 17,500 的平方乘 2 字节，一层一份就约 17 GB。长视频微调，FlashAttention 是必选。",
                 FadeIn(sc[1]), run_time=0.8)
        fz = T("冻结的编码器：算完就扔，不留激活", size=30, color=PURPLE).move_to([0, -1.0, 0])
        self.say("那冻结的编码器呢？它前面没有要训练的参数，激活算完就能扔，不进账本。", FadeIn(fz), run_time=0.8)

    # ------------------------------------------------------------------ 7
    def s7(self):
        self.section("重算：用三分之一的算力换九成显存", "7")
        n = 7
        layers = VGroup(*[RoundedRectangle(corner_radius=0.06, width=2.2, height=0.48, stroke_color=LINE,
                                           fill_color=PANEL2, fill_opacity=1, stroke_width=1.5) for _ in range(n)])
        layers.arrange(UP, buff=0.12).move_to([-5.2, 0.35, 0])
        fulls = VGroup(*[Rectangle(width=1.7, height=0.3, stroke_width=0, fill_color=AC, fill_opacity=0.85).move_to(l) for l in layers])
        ins = VGroup(*[Rectangle(width=0.22, height=0.3, stroke_width=0, fill_color=WC, fill_opacity=0.95)
                     .move_to(l.get_left() + RIGHT * 0.25) for l in layers])
        self.say("不开重算，每一层的完整激活都留到反向。", FadeIn(layers), LaggedStart(*[FadeIn(f) for f in fulls], lag_ratio=0.1), run_time=1.2)
        self.say("开了激活检查点，每层只留输入那 h 个数，其余全扔。",
                 *[ReplacementTransform(f, i) for f, i in zip(fulls, ins)], run_time=1.2)
        cur = Rectangle(width=1.7, height=0.3, stroke_width=0, fill_color=AC, fill_opacity=0.85).move_to(layers[4])
        self.say("反向走到哪一层，就用存下的输入把这一层重算一遍，算完梯度再扔掉。", FadeIn(cur), run_time=0.8)
        self.play_more(cur.animate.move_to(layers[3]), run_time=0.6)
        self.play_more(cur.animate.move_to(layers[2]), run_time=0.6)
        c = VGroup()
        for i, (lab, lc, ex, ec) in enumerate([("存的输入", WC, "28 × 3584 × 2 × 17,500 = 3.51 GB", INK),
                                               ("重算一层", AC, "196,608 × 17,500 = 3.44 GB", INK),
                                               ("7B 合计", INK2, "6.95 GB，原来 96.3", AC)]):
            y = 2.2 - 0.7 * i
            lt = M(lab, size=28, color=lc).move_to([-2.4, y, 0], aligned_edge=RIGHT)
            et = M(ex, size=28 if i < 2 else 32, color=ec).move_to([-2.0, y, 0], aligned_edge=LEFT)
            c.add(VGroup(lt, et))
        assert c.get_right()[0] < 6.7, c.get_right()
        self.say("7B：存下的输入 3.51 GB，加上同一时刻只重算的那一层 3.44 GB，合计 6.95 GB。",
                 LaggedStart(*[FadeIn(x, shift=LEFT * 0.2) for x in c], lag_ratio=0.3), run_time=1.4)
        c30 = VGroup(M("30B 合计", size=28, color=KC).move_to([-2.4, 2.2 - 0.7 * 3, 0], aligned_edge=RIGHT),
                     M("2.59 + 2.09 ≈ 4.7 GB，原来 100.2", size=28, color=KC).move_to([-2.0, 2.2 - 0.7 * 3, 0], aligned_edge=LEFT))
        self.say("30B：2.59 加 2.09，约 4.7 GB。两边都省了九成以上。", FadeIn(c30), run_time=0.8)
        cost = T("代价：反向前多做一次前向，算力约多 33%", size=30, color=OC).move_to([1.6, -1.2, 0])
        self.say("代价是每层多做一次前向：前向 1 份、反向 2 份，变成 4 份，算力约多三分之一。", FadeIn(cost), run_time=0.8)
        self.wipe()
        # graph: activations of the 30B vs video length
        ax = Axes(x_range=[0, 330, 60], y_range=[0, 40, 10], x_length=8.4, y_length=4.3,
                  axis_config={"color": INK2, "include_numbers": False, "stroke_width": 2},
                  tips=False).move_to([0.4, 0.15, 0])
        xl = VGroup(*[M(str(v), size=24, color=INK2).next_to(ax.c2p(v, 0), DOWN, buff=0.15) for v in (0, 60, 120, 180, 240, 300)])
        yl = VGroup(*[M(str(v), size=24, color=INK2).next_to(ax.c2p(0, v), LEFT, buff=0.15) for v in (0, 10, 20, 30, 40)])
        xt = T("视频秒数", size=26, color=INK).next_to(ax.x_axis.get_right(), RIGHT, buff=0.25)
        yt = T("激活 GB", size=26, color=INK).next_to(ax.y_axis.get_top(), UP, buff=0.4)
        self.say("拿 30B 全参来画：ZeRO-3 之后每卡还剩 22.1 GB 给激活和 logits，横轴是视频秒数。",
                 Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(xt), FadeIn(yt), run_time=1.4)
        bud = DashedLine(ax.c2p(0, LEFT3), ax.c2p(330, LEFT3), color=OC, stroke_width=3)
        bt = M("22.1 GB", size=26, color=OC).next_to(ax.c2p(45, LEFT3), UP, buff=0.1, aligned_edge=LEFT)
        self.play_more(Create(bud), FadeIn(bt), run_time=0.6)
        f_no = lambda t: A3_TOK * (TPS3 * t + TXT) / GB + LOG_ANS
        f_ck = lambda t: CKTOK3 * (TPS3 * t + TXT) / GB + LOG_ANS
        tcap = (40 - LOG_ANS) * GB / A3_TOK
        tcap = (tcap - TXT) / TPS3
        g_no = ax.plot(f_no, x_range=[0, tcap], color=AC, stroke_width=4)
        g_ck = ax.plot(f_ck, x_range=[0, 330], color=WC, stroke_width=4)
        self.say("不开重算，激活随时长陡涨，11 秒左右就撞线。", Create(g_no), run_time=1.4)
        d1 = Dot(ax.c2p(TNO3, LEFT3), color=AC, radius=0.08)
        self.play_more(FadeIn(d1), run_time=0.4)
        self.say("开了重算，斜率小了二十倍，一直到 295 秒，差不多 5 分钟才撞线。", Create(g_ck), run_time=1.6)
        assert round(A3_TOK / CKTOK3) == 21
        d2 = Dot(ax.c2p(TMAX3, LEFT3), color=WC, radius=0.08)
        lab2 = M("≈ 295 秒", size=28, color=WC).next_to(d2, DOWN, buff=0.2)
        self.play_more(FadeIn(d2), FadeIn(lab2), run_time=0.5)
        self.say("这时序列约 6.2 万个 token，还在 Qwen3-Omni 的 65,536 上下文以内。")
        self.wipe()
        lg = VGroup(
            M("152,064 × 6 字节 ≈ 0.91 MB / 位置", size=30, color=LC),
            M("× 17,500 ≈ 16.0 GB", size=34, color=RED),
            M("只算回答 500 个位置 → 0.46 GB", size=34, color=VC),
        ).arrange(DOWN, buff=0.4).move_to([0, 1.0, 0])
        self.say("还有一个隐藏大户：输出头的 logits。词表 152,064，bf16 一份再加算 loss 的 fp32 一份，每个位置 0.91 MB。",
                 FadeIn(lg[0]), run_time=0.8)
        self.say("整条 17,500 都算，16 GB，比开了重算的全部激活还大。", FadeIn(lg[1]), run_time=0.8)
        self.say("SFT 只对回答部分算 loss，先挑出那 500 个位置再过输出头，只要 0.46 GB。", FadeIn(lg[2]), run_time=0.8)
        self.say("面试：长序列微调三件套，重算、FlashAttention、只算回答部分的 logits。")

    # ------------------------------------------------------------------ 8
    def s8(self):
        self.section("把账合起来：每张卡装了什么", "8")
        xs = [-5.7, -3.3, -0.9, 1.5]
        titles = ["7B 全参", "30B 全参", "30B LoRA", "7B LoRA"]
        subs = ["ZeRO-2", "ZeRO-3", "ZeRO-3", "单卡"]
        stacks = [
            [("w", Z2_7_W, WC), ("go", Z2_7_GO, GC), ("a", CK7, AC), ("l", LOG_ANS, LC)],
            [("s", Z3_3, OCc), ("b", BUF3, BC), ("a", CK3, AC), ("l", LOG_ANS, LC)],
            [("s", L3_BASE / NCARD + 16 * LORA3_ATT / GB / NCARD, PURPLE), ("b", BUF3, BC), ("a", CK3, AC), ("l", LOG_ANS, LC)],
            [("s", L7_STATE, PURPLE), ("a", CK7, AC), ("l", LOG_ANS, LC)],
        ]
        tots = [T_7FULL, T_3FULL, T_3LORA, T_7LORA]
        cards, fills, tl = VGroup(), VGroup(), VGroup()
        for x, t, s, st, tot in zip(xs, titles, subs, stacks, tots):
            c = Card(x=x, H=4.0, W=1.35, y0=-2.3, title=t, tsize=24, show_usable=True)
            sub = T(s, size=24, color=INK).next_to(c.title, UP, buff=0.08)
            f = c.stack(st)
            tt = M(f"{r1(tot)}", size=28, color=INK).next_to(f, UP, buff=0.1)
            if tt.get_top()[1] > c.top_of(USABLE) - 0.05 and tt.get_bottom()[1] < c.top_of(USABLE) + 0.05:
                tt.next_to(c.frame, RIGHT, buff=0.05).align_to(f, UP)
            cards.add(VGroup(c, sub)); fills.add(f); tl.add(tt)
        leg = VGroup(chip("bf16 权重", WC, 24), chip("梯度和优化器", GC, 24), chip("切开的模型状态", OCc, 24),
                     chip("冻结底座", PURPLE, 24), chip("拼层缓冲", BC, 24), chip("激活", AC, 24), chip("logits", LC, 24)) \
            .arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([4.9, -0.1, 0])
        self.say("最后把四种方案摆在一起，每张卡都按一条一分钟视频、每卡 batch 为 1 来算。",
                 LaggedStart(*[FadeIn(c) for c in cards], lag_ratio=0.15), FadeIn(leg), run_time=1.4)
        self.say("7B 全参，ZeRO-2：模型状态 31.2，激活 6.95，logits 0.46，合计 38.6 GB。",
                 GrowFromEdge(fills[0], DOWN), FadeIn(tl[0]), run_time=1.2)
        self.say("30B 全参，ZeRO-3：模型状态 61.4，拼层缓冲 2.5，激活 4.7，合计 69 GB，在 86 以内。",
                 GrowFromEdge(fills[1], DOWN), FadeIn(tl[1]), run_time=1.2)
        self.say("30B 只在注意力上挂 LoRA，底座也用 ZeRO-3 切开：每卡只要 15.6 GB。",
                 GrowFromEdge(fills[2], DOWN), FadeIn(tl[2]), run_time=1.2)
        self.say("7B LoRA 不用切分，一张卡 25.9 GB；8 张卡就各跑各的数据。",
                 GrowFromEdge(fills[3], DOWN), FadeIn(tl[3]), run_time=1.2)
        self.say("四种都装得下。但要记住，这几个数都建立在重算、FlashAttention 和只算回答 logits 之上。")
        self.wipe()
        q = VGroup(
            M("30B 全参：剩 22.1 GB ÷ 每 token 0.36 MB", size=28, color=KC),
            M("→ 约 6.2 万 token ≈ 5 分钟视频", size=30, color=KC),
            M("7B 全参：显存够放 7 分钟以上", size=28, color=QC),
            M("但上下文只有 32,768 → 不到 2 分钟", size=30, color=QC),
        ).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([0, 1.0, 0])
        assert round(CKTOK3 / 1e6, 2) == 0.36 and T7MEM > 420
        self.say("反过来问：一条样本最长能喂多长的视频？30B 全参每 token 重算后约 0.36 MB，剩下的 22.1 GB 够 6.2 万个 token，约 5 分钟。",
                 FadeIn(q[0]), FadeIn(q[1]), run_time=1.2)
        self.say("7B 的显存够放 7 分钟以上，但它的上下文只有 32,768，先撞上的是长度上限，不到 2 分钟。",
                 FadeIn(q[2]), FadeIn(q[3]), run_time=1.2)
        ga = T("想要更大的 batch：梯度累积，显存不变", size=30, color=INK).move_to([0, -1.6, 0])
        self.say("想要更大的 batch，就用梯度累积：每卡还是一次一条，攒够几步再更新，显存一点不涨。", FadeIn(ga), run_time=0.8)
        self.wipe()
        fin = VGroup(
            T("每卡 = 模型状态 ÷ 切分份数 + 激活 + 缓冲", size=34, color=INK),
            M("模型状态 = 16 × 可训练 + 2 × 冻结", size=30, color=OCc),
            M("激活 = b × s × 层数 × 每层每 token 字节", size=30, color=AC),
        ).arrange(DOWN, buff=0.45).move_to([0, 0.9, 0])
        self.say("面试时一句话：模型状态等于 16 乘可训练加 2 乘冻结，按 ZeRO 切；",
                 FadeIn(fin[0]), FadeIn(fin[1]), run_time=1.0)
        self.say("激活等于 b 乘 s 乘层数乘每层字节，用重算压到每层一份输入。", FadeIn(fin[2]), run_time=0.8)
