import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
import json

if os.environ.get("LDRAFT"):          # fast drafts: common.py pins 1280x720/30 at import
    config.pixel_width, config.pixel_height, config.frame_rate = 854, 480, 15

# ================================================================ numbers
# (a) published: LoRA paper (BA, B=0 init, alpha/r, GPT-3 350 GB -> 35 MB, 1.2 TB -> 350 GB, r=1 enough for Wq+Wv),
#     QLoRA paper (NF4, block 64, double quant 0.127 bit, saves 0.373 bit ~3 GB on 65B, paged optimizers,
#     >780 GB -> <48 GB, r=64 alpha=16, lr 2e-4 at 7B, LoRA on all linear layers, 7B: 26 MB params vs 567 MB
#     input grads), rsLoRA (alpha/sqrt(r)), PEFT LoraConfig, LLaMA-Factory / ms-swift multimodal defaults,
#     Qwen2.5-Omni-7B config.json. See lora_FACTS.md.
# (b) computed here: every count and toy below.
# (c) real data: assets/lora_dw_sv.json = singular values of (GRPO - SFT) weights of layer 1 v_proj in the
#     study site's tiny Qwen2 (agent post-training tutorial), plus a random matrix of the same size and norm.
# (d) illustrative: the 2x2 planes, the outer-product vectors, the 6-dim bar example, the 8x8 toy LoRA fit,
#     the 8 weights of the NF4 block.

GB = 1e9
# ---- Qwen2.5-Omni-7B thinker LLM
HID, INTER, NL, NH, NKV, VOC = 3584, 18944, 28, 28, 4, 152064
HD = HID // NH
KVD = NKV * HD
assert HD == 128 and KVD == 512
SHAPES = [("q", HID, HID), ("k", HID, KVD), ("v", HID, KVD), ("o", HID, HID),
          ("gate", HID, INTER), ("up", HID, INTER), ("down", INTER, HID)]
LIN_W = sum(i * o for _, i, o in SHAPES)
BIAS = HID + KVD + KVD
LAYER = LIN_W + BIAS + 2 * HID
N_LLM = NL * LAYER + 2 * VOC * HID + HID
assert LAYER == 233057792 and N_LLM == 7615616512 and f"{N_LLM / 1e9:.2f}" == "7.62"
R16 = 16
PER_MOD = {n: R16 * (i + o) for n, i, o in SHAPES}
assert PER_MOD == {"q": 114688, "k": 65536, "v": 65536, "o": 114688, "gate": 360448, "up": 360448, "down": 360448}
PER_LAYER = sum(PER_MOD.values())
LORA_N = PER_LAYER * NL
assert PER_LAYER == 1441792 and LORA_N == 40370176 and LORA_N == R16 * 90112 * NL
assert f"{LORA_N / N_LLM * 100:.2f}" == "0.53"
FULL_GB = N_LLM * 16 / GB
BASE_GB = N_LLM * 2 / GB
LORA_GB = LORA_N * 16 / GB
assert f"{FULL_GB:.0f}" == "122" and f"{BASE_GB:.1f}" == "15.2" and f"{LORA_GB:.2f}" == "0.65"
assert f"{BASE_GB + LORA_GB:.1f}" == "15.9"
LEDGER = [("BF16 权重", 2), ("梯度", 2), ("FP32 主权重", 4), ("Adam m", 4), ("Adam v", 4)]
assert sum(b for _, b in LEDGER) == 16
LED_GB = [N_LLM * b / GB for _, b in LEDGER]
assert [f"{x:.1f}" for x in LED_GB] == ["15.2", "15.2", "30.5", "30.5", "30.5"]
H20 = 96
# QLoRA: transformer-block linear weights in NF4 + double quant; embeddings and lm_head stay 16-bit
DQ_BITS = 8 / 64 + 32 / (64 * 256)
assert f"{DQ_BITS:.3f}" == "0.127" and 32 / 64 == 0.5 and f"{0.5 - DQ_BITS:.3f}" == "0.373"
assert f"{65e9 * (0.5 - DQ_BITS) / 8 / GB:.1f}" == "3.0"
LIN_N = NL * LIN_W
REST_N = N_LLM - LIN_N
Q_LIN_GB = LIN_N * (4 + DQ_BITS) / 8 / GB
Q_REST_GB = REST_N * 2 / GB
Q_BASE_GB = Q_LIN_GB + Q_REST_GB
assert f"{Q_LIN_GB:.1f}" == "3.4" and f"{Q_REST_GB:.1f}" == "2.2" and f"{Q_BASE_GB:.1f}" == "5.5"

# ---- outer products (section 2)
VB = [1.0, 0.5, -1.0, 2.0, -0.5, 1.5]
VA = [0.5, -1.0, 1.0, 0.0, 2.0, -0.5, 1.0, 0.5]
OUT1 = np.outer(VB, VA)
assert OUT1.shape == (6, 8) and np.linalg.matrix_rank(OUT1) == 1 and 6 + 8 == 14 and 6 * 8 == 48
VB2 = [0.5, -1.0, 1.0, 0.0, 1.5, -0.5]
VA2 = [-1.0, 0.5, 0.0, 1.0, -0.5, 1.0, 0.5, -1.0]
OUT2 = np.outer(VB2, VA2)
assert np.linalg.matrix_rank(OUT1 + OUT2) == 2
FULLP = 4096 * 4096
LORAP = 8 * (4096 + 4096)
assert FULLP == 16777216 and LORAP == 65536 and FULLP // LORAP == 256 and f"{LORAP / FULLP * 100:.2f}" == "0.39"

# ---- planes (sections 2, 3)
M_R2 = np.array([[1.2, 0.4], [0.2, 0.9]])
PB = np.array([1.0, 0.5]); PA = np.array([0.5, 1.0])
M_R1 = np.outer(PB, PA)
assert np.linalg.matrix_rank(M_R2) == 2 and np.linalg.matrix_rank(M_R1) == 1
assert np.allclose(M_R1, [[0.5, 1.0], [0.25, 0.5]])
GB_ = np.array([0.8, 0.4]); GA_ = np.array([0.5, 0.25])
M_UPD = np.eye(2) + np.outer(GB_, GA_)
assert np.allclose(M_UPD, [[1.4, 0.2], [0.2, 1.1]])

# ---- compress / expand bars (section 3)
BX = np.array([1.0, -0.5, 2.0, 0.5, -1.0, 1.5])
BAm = np.array([[0.5, 0, 0.5, 0, -0.5, 0], [0, 0.5, 0, 1, 0, -0.5]])
BBm = np.array([[1, 0], [0.5, 0.5], [0, 1], [-0.5, 0], [0, -0.5], [0.25, 0.25]])
BZ = BAm @ BX
BH = BBm @ BZ
assert np.allclose(BZ, [2.0, -0.5]) and np.allclose(BH, [2.0, 0.75, -0.5, -1.0, 0.25, 0.375])

# ---- real singular values (section 3)
_sv = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "lora_dw_sv.json")))
SV = np.array(_sv["sv_dw"]); SVR = np.array(_sv["sv_rand"])
assert _sv["shape"] == [128, 256] and len(SV) == 128 and len(SVR) == 128
EN = np.cumsum(SV ** 2) / np.sum(SV ** 2)
ENR = np.cumsum(SVR ** 2) / np.sum(SVR ** 2)
assert f"{EN[7] * 100:.0f}" == "85" and f"{EN[15] * 100:.0f}" == "94" and f"{ENR[7] * 100:.0f}" == "16"
assert f"{ENR[15] * 100:.0f}" == "30"


# ---- toy LoRA fit with three inits (section 4)
def toy_runs(seed=6, lr=0.03, T=150):
    rng = np.random.default_rng(seed)
    d = k = 8; r = 2
    U = rng.normal(size=(d, r)); V = rng.normal(size=(r, k)); Dt = U @ V / np.sqrt(k)
    X = rng.normal(size=(k, 256))

    def loss(B, A):
        E = (Dt - B @ A) @ X
        return np.mean(np.sum(E ** 2, 0))
    L0 = loss(np.zeros((d, r)), np.zeros((r, k)))

    def run(B, A):
        out, gA0 = [], None
        for t in range(T + 1):
            out.append(loss(B, A) / L0)
            E = (B @ A - Dt) @ X; G = 2 * E @ X.T / X.shape[1]
            gB, gA = G @ A.T, B.T @ G
            if t == 0:
                gA0 = (np.abs(gB).max(), np.abs(gA).max())
            B, A = B - lr * gB, A - lr * gA
        return np.array(out), gA0
    A0 = rng.normal(size=(r, k)) * 0.5; B0 = rng.normal(size=(d, r)) * 0.5
    return (run(np.zeros((d, r)), A0.copy()), run(np.zeros((d, r)), np.zeros((r, k))), run(B0, A0.copy()))


(TOY_OK, G_OK), (TOY_ZERO, G_ZERO), (TOY_RAND, G_RAND) = toy_runs()
assert TOY_OK[0] == 1.0 and TOY_OK[-1] < 0.005 and G_OK[0] > 0 and G_OK[1] == 0.0
assert np.allclose(TOY_ZERO, 1.0) and G_ZERO == (0.0, 0.0)
assert f"{TOY_RAND[0]:.2f}" == "1.97" and TOY_RAND[-1] < 0.005

# ---- alpha scaling (section 5)
RS = [4, 8, 16, 32, 64, 128]
ALPHA = 16
S_R = [ALPHA / r for r in RS]
S_SQ = [ALPHA / np.sqrt(r) for r in RS]
assert S_R == [4, 2, 1, 0.5, 0.25, 0.125] and [f"{s:.2f}" for s in S_SQ] == ["8.00", "5.66", "4.00", "2.83", "2.00", "1.41"]
assert 16 / 64 == 0.25

# ---- NF4 block (section 7)
NF4 = [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.091, 0.0,
       0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.723, 1.0]
assert len(NF4) == 16 and sum(v < 0 for v in NF4) == 7 and sum(v > 0 for v in NF4) == 8
WBLK = np.array([0.12, -0.31, 0.05, 0.47, -0.08, -0.22, 0.29, 0.01])
AMAX = np.abs(WBLK).max()
WN = WBLK / AMAX
WIDX = [int(np.argmin([abs(v - c) for c in NF4])) for v in WN]
WDQ = np.array([NF4[i] for i in WIDX]) * AMAX
assert AMAX == 0.47 and WIDX == [10, 1, 8, 15, 5, 2, 13, 7]
assert np.abs(WDQ - WBLK).max() < 0.03


def n2(v, nd=2):
    s = f"{v:.{nd}f}"
    if float(s) == 0:
        s = f"{0:.{nd}f}"
    return s.replace("-", "−")


# ================================================================ helpers
MATH = "FreeSerif"
AC, BC, WC, DC, SCL = QC, VC, XC, OC, PURPLE     # A blue, B green, W0 grey, ΔW amber, scale purple


def F(parts, size=40, italic=True):
    """A formula in a LaTeX-like serif, one Text so the baseline stays right. parts: [(text, colour or None)]."""
    s, t2c = "", {}
    for txt, col in parts:
        if col is not None:
            t2c[f"[{len(s)}:{len(s) + len(txt)}]"] = col
        s += txt
    kw = {"slant": ITALIC} if italic else {}
    out = Text(s, font=MATH, font_size=size, color=INK, t2c=t2c, **kw)
    # out.parts[i] = glyphs of parts[i] (Text drops whitespace glyphs, so count non-space chars)
    out.parts, n = [], 0
    for txt, _ in parts:
        m = len(re.sub(r"\s", "", txt))
        out.parts.append(out[n:n + m])
        n += m
    assert n == len(out), (s, n, len(out))
    return out


def seq(*anims):
    return AnimationGroup(*anims, lag_ratio=1.0)


def lock(color=XC, s=1.0):
    body = RoundedRectangle(corner_radius=0.04, width=0.30, height=0.24, stroke_width=0, fill_color=color,
                            fill_opacity=1)
    arc = Arc(radius=0.10, start_angle=0, angle=PI, color=color, stroke_width=4).next_to(body, UP, buff=-0.02)
    return VGroup(arc, body).scale(s)


def panel(title, lines, color=OC, size=28):
    head = T(title, size=30, color=color, weight=BOLD)
    body = VGroup(*[T(t, size=size, color=c) for t, c in lines]).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
    g = VGroup(head, body).arrange(DOWN, buff=0.42, aligned_edge=LEFT)
    bg = RoundedRectangle(corner_radius=0.18, width=max(g.width + 1.0, 7.0), height=g.height + 0.8,
                          stroke_color=color, stroke_width=2.5, fill_color=PANEL, fill_opacity=1)
    g.move_to(bg)
    out = VGroup(bg, g)
    out.move_to([0, 0.3, 0])
    assert out.width <= 13.2 and out.height <= 5.4, (title, out.width, out.height)
    return out


def sgn_col(v, pos=QC, neg=KC, vmax=2.0):
    c = pos if v >= 0 else neg
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), min(1.0, abs(v) / vmax))


def heat_grid(M_, w=0.36, h=0.36, gap=0.04, vmax=2.0, numbers=False, size=16):
    rows = VGroup()
    for row in M_:
        r = VGroup()
        for v in row:
            sq = RoundedRectangle(corner_radius=0.04, width=w, height=h, stroke_width=1, stroke_color=LINE,
                                  fill_color=sgn_col(v, vmax=vmax), fill_opacity=1)
            if numbers:
                t = M(n2(v, 1), size=size, color=INK)
                if t.width > w * 0.88:
                    t.scale_to_fit_width(w * 0.88)
                r.add(VGroup(sq, t.move_to(sq)))
            else:
                r.add(sq)
        r.arrange(RIGHT, buff=gap)
        rows.add(r)
    rows.arrange(DOWN, buff=gap)
    return rows


def vbars(vals, x0, y0, w=0.42, k=0.55, color=INK, gap=0.12, nd=1, size=20, labels=True):
    """Vertical bars around baseline y0, left edge x0. Positive up, negative down; value label outside the bar."""
    g = VGroup()
    for i, v in enumerate(vals):
        x = x0 + i * (w + gap) + w / 2
        hgt = max(abs(v) * k, 0.03)
        c = color if v >= 0 else KC
        b = Rectangle(width=w, height=hgt, stroke_width=0, fill_color=c, fill_opacity=0.9)
        b.move_to([x, y0 + (hgt / 2 if v >= 0 else -hgt / 2), 0])
        item = VGroup(b)
        if labels:
            t = M(n2(v, nd), size=size, color=c)
            if v >= 0:
                t.next_to(b, UP, buff=0.08)
            else:
                t.next_to(b, DOWN, buff=0.08)
            item.add(t)
        g.add(item)
    base = Line([x0 - 0.1, y0, 0], [x0 + len(vals) * (w + gap) - gap + 0.1, y0, 0], color=LINE, stroke_width=2)
    return VGroup(base, g)


def mini_plane(center, unit=0.7, rng_=3, color=QC):
    p = NumberPlane(x_range=[-rng_, rng_, 1], y_range=[-rng_, rng_, 1], x_length=2 * rng_ * unit,
                    y_length=2 * rng_ * unit,
                    background_line_style={"stroke_color": color, "stroke_width": 2, "stroke_opacity": 0.55},
                    axis_config={"stroke_color": INK2, "stroke_width": 2.5})
    p.move_to(center)
    return p


def plane_vec(plane, v, color):
    return Arrow(plane.c2p(0, 0), plane.c2p(*v), buff=0, color=color, stroke_width=6,
                 max_tip_length_to_length_ratio=0.2, tip_length=0.2)


def apply_mat_about(mob, mat, center):
    """ApplyMatrix about a point (manim's about_point)."""
    return ApplyMatrix(mat, mob, about_point=center)


class LoRAVideo(Explainer):
    VIDEO_NAME = "lora"

    def _chk(self):
        for m in self.mobjects:
            if m is self.cap or m is self.sec or getattr(m, "free", False):
                continue
            if m.get_left()[0] < -6.7 or m.get_right()[0] > 6.7 or m.get_bottom()[1] < -2.62 or m.get_top()[1] > 3.08:
                print(f"[layout] out of bounds at t={self.renderer.time:.1f}: {type(m).__name__} "
                      f"x[{m.get_left()[0]:.2f},{m.get_right()[0]:.2f}] y[{m.get_bottom()[1]:.2f},{m.get_top()[1]:.2f}]")

    def say(self, text, *anims, **kw):
        super().say(text, *anims, **kw)
        self._chk()

    def card(self, caption, title, lines, color=OC):
        self.wipe()
        c = panel(title, lines, color=color)
        n = sum(len(re.sub(r"\s", "", t)) for t, _ in lines)
        hold = max(reading_time(caption) + 0.2, 0.6 + n / 10.0)
        self.say(caption, FadeIn(c, shift=UP * 0.15), run_time=0.8, hold=hold)
        return c

    def construct(self):
        only = os.environ.get("LORA_ONLY")
        want = set(only.split(",")) if only else None

        def on(k):
            return want is None or k in want
        if on("0"):
            self.title_card("LoRA 与 QLoRA",
                            "只训练一小块，就能微调大模型", tag="微调 Omni 之前")
        for k, f in [("1", self.sec_full), ("2", self.sec_rank), ("3", self.sec_forward), ("4", self.sec_init),
                     ("5", self.sec_alpha), ("6", self.sec_mem), ("7", self.sec_qlora), ("8", self.sec_omni)]:
            if on(k):
                f()
                self.wipe()
        if on("9"):
            self.end_card([
                "ΔW = BA：参数从 d×k 个变成 r×(d+k) 个",
                "B 从 0 开始：起点就是原模型；A 随机，才学得动",
                "缩放 α/r：换 r 时保持比例，常用 α = r 或 2r",
                "挂满所有线性层，比一味加大 r 更重要",
                "QLoRA：NF4 底座 + 双重量化 + 分页优化器，LoRA 仍是 BF16",
                "微调 Omni：冻住编码器和投影层，LoRA 挂在语言模型上",
            ])

    # ------------------------------------------------------------ 1
    def sec_full(self):
        self.section("全量微调要付多少显存", "1")
        # a weight matrix as a grid of cells, all of which light up
        g = VGroup(*[Square(0.24, stroke_width=1, stroke_color=LINE, fill_color=PANEL2, fill_opacity=1)
                     for _ in range(14 * 10)]).arrange_in_grid(10, 14, buff=0.05).move_to([-4.3, 0.35, 0])
        wl = F([("W", WC)], 44).next_to(g, UP, buff=0.2)
        self.say("全量微调：模型里的每一个权重，都要跟着训练一起改。",
                 seq(FadeIn(g, lag_ratio=0.01), FadeIn(wl),
                     LaggedStart(*[sq.animate.set_fill(OC, opacity=0.85) for sq in g], lag_ratio=0.006)),
                 run_time=2.6)
        big = VGroup(T("Qwen2.5-Omni-7B 的语言模型", 26, INK2), M("76 亿个参数", 44, OC)).arrange(DOWN, buff=0.25)
        big.move_to([2.6, 1.7, 0])
        self.say("以 Qwen2.5-Omni-7B 为例，它的语言模型部分约有 76 亿个参数。", FadeIn(big, shift=UP * 0.2),
                 run_time=0.9)
        # 16 bytes per parameter
        cols = [OC, OC, PURPLE, QC, VC]
        stack = VGroup()
        for (name, b), c in zip(LEDGER, cols):
            r = Rectangle(width=0.4 * b, height=0.5, stroke_width=1.5, stroke_color=BG, fill_color=c, fill_opacity=0.85)
            stack.add(r)
        stack.arrange(RIGHT, buff=0)
        stack.move_to([2.6, 0.0, 0])
        labs = VGroup()
        for (name, b), r, c in zip(LEDGER, stack, cols):
            t = T(name, 22, c)
            labs.add(t)
        for i, (t, r) in enumerate(zip(labs, stack)):
            t.next_to(r, UP if i % 2 == 0 else DOWN, buff=0.12)
        bytes_ = VGroup(*[M(f"{b}", 22, BG).move_to(r) for (_, b), r in zip(LEDGER, stack)])
        self.say("用 Adam 训练，每个参数要带上梯度、FP32 主权重和两个动量。",
                 seq(FadeIn(stack, lag_ratio=0.3), FadeIn(labs), FadeIn(bytes_)), run_time=1.8)
        tot = M("2 + 2 + 4 + 4 + 4 = 16 字节 / 参数", 26, INK).move_to([2.6, -1.15, 0])
        tot2 = M(f"76 亿 × 16 ≈ {FULL_GB:.0f} GB", 32, RED).move_to([2.6, -1.9, 0])
        self.say("加起来每个参数 16 字节，76 亿乘以 16，约 122 GB。", seq(Write(tot), FadeIn(tot2, shift=UP * 0.1)),
                 run_time=1.6, extra=0.3)
        self.wipe()

        k = 0.045
        bar = Rectangle(width=FULL_GB * k, height=0.6, stroke_width=0, fill_color=RED, fill_opacity=0.85)
        bar.move_to([-5.6, 1.0, 0], aligned_edge=LEFT)
        bl = T(f"全量微调 {FULL_GB:.0f} GB（还没算激活）", 24, RED).next_to(bar, UP, buff=0.15, aligned_edge=LEFT)
        h20 = DashedLine([-5.6 + H20 * k, 2.0, 0], [-5.6 + H20 * k, -0.1, 0], color=VC, stroke_width=4)
        hl = T("一张 H20：96 GB", 24, VC).next_to(h20, DOWN, buff=0.15)
        self.say("这还没算激活，一张 96 GB 的 H20 已经装不下了。",
                 seq(GrowFromEdge(bar, LEFT), FadeIn(bl), Create(h20), FadeIn(hl)), run_time=1.8)
        copies = VGroup(*[box(2.2, 0.9, color=OC, label=f"任务 {i + 1}：15 GB") for i in range(3)])
        copies.arrange(RIGHT, buff=0.35).move_to([0.0, -1.7, 0])
        self.say("而且每微调一个任务，就要另存一份 15 GB 的完整模型。",
                 LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in copies], lag_ratio=0.3), run_time=1.4)
        self.wipe()

        f1 = F([("W", None), (" = ", None), ("W₀", WC), (" + ", None), ("ΔW", DC)], 64).move_to([0, 1.5, 0])
        lk = lock().next_to(f1.parts[2], UP, buff=0.15)
        fr = T("冻住不动", 26, WC).next_to(f1.parts[2], DOWN, buff=0.35)
        lr_ = T("只学这个", 26, DC).next_to(f1.parts[4], DOWN, buff=0.35)
        lr_.match_y(fr)
        self.say("LoRA 的想法：原来的权重 W₀ 冻住不动，只学一个改动量 ΔW。",
                 seq(Write(f1), AnimationGroup(FadeIn(lk, shift=DOWN * 0.1), FadeIn(fr), FadeIn(lr_))),
                 run_time=2.2)
        sq1 = Square(2.0, stroke_color=WC, fill_color=WC, fill_opacity=0.2).move_to([-1.6, -1.3, 0])
        sq2 = Square(2.0, stroke_color=DC, fill_color=DC, fill_opacity=0.2).move_to([1.6, -1.3, 0])
        eq = T("一样大", 28, RED).move_to([0, -1.3, 0])
        self.say("可 ΔW 和 W₀ 一样大，直接学它，一点都不省。",
                 seq(FadeIn(sq1), FadeIn(sq2), FadeIn(eq)), run_time=1.4)
        key = T("ΔW 可以是「低秩」的", 40, OC, weight=BOLD).move_to([0, -1.3, 0])
        self.say("关键在于：ΔW 不必是任意的矩阵，它可以是「低秩」的。",
                 FadeOut(VGroup(sq1, sq2, eq)), FadeIn(key, scale=1.1), run_time=1.0, extra=0.3)
        self.say("下面先用图形，把「秩」这个词讲明白。")

    # ------------------------------------------------------------ 2
    def sec_rank(self):
        self.section("秩：矩阵把空间压成几维", "2")
        C = np.array([-3.2, 0.2, 0])
        pl = mini_plane(C, unit=0.62, rng_=3)
        iv = plane_vec(pl, (1, 0), VC); jv = plane_vec(pl, (0, 1), RED)
        dots = VGroup(*[Dot(pl.c2p(x, y), radius=0.05, color=OC) for x in range(-2, 3) for y in range(-2, 3)])
        self.say("矩阵就是一个变换：它把平面上的每个点，搬到另一个位置。",
                 seq(Create(pl), AnimationGroup(GrowArrow(iv), GrowArrow(jv), FadeIn(dots))), run_time=2.0)
        mt = F([("M = [ 1.2  0.4 ;  0.2  0.9 ]", None)], 36, italic=False).move_to([3.3, 1.9, 0])
        grp = VGroup(pl, iv, jv, dots)
        self.say("这个矩阵把网格拉斜了，但平面还是平面。", FadeIn(mt), apply_mat_about(grp, M_R2, C), run_time=2.0)
        r2 = T("输出铺满二维：秩 = 2", 30, VC).move_to([3.3, 0.9, 0])
        self.say("输出仍然铺满整个二维平面，所以它的秩是 2。", FadeIn(r2), run_time=0.8)
        # reset and collapse
        inv = np.linalg.inv(M_R2)
        mt2 = F([("M = [ 0.5  1 ;  0.25  0.5 ]", None)], 36, italic=False).move_to([3.3, 1.9, 0])
        self.play(apply_mat_about(grp, inv, C), FadeOut(r2), FadeOut(mt), run_time=1.0)
        self.say("再看这个矩阵：整张平面，被压扁到了一条直线上。", FadeIn(mt2), apply_mat_about(grp, M_R1, C),
                 run_time=2.2)
        r1 = T("输出只剩一个方向：秩 = 1", 30, OC).move_to([3.3, 0.9, 0])
        self.say("输出只剩一个方向可以动，它的秩就是 1。", FadeIn(r1), run_time=0.8)
        fac = F([("[ 0.5  1 ; 0.25  0.5 ] = ", None), ("[1 ; 0.5]", VC), (" · ", None), ("[0.5  1]", QC)], 30,
                italic=False).move_to([3.0, -0.2, 0])
        self.say("秩为 1 的矩阵，总能写成一列乘一行。", Write(fac), run_time=1.4)
        lb = VGroup(F([("b", VC)], 34), T("决定往哪个方向输出", 24, VC)).arrange(RIGHT, buff=0.2).move_to([3.0, -1.2, 0])
        la = VGroup(F([("aᵀ", QC)], 34), T("决定看输入的哪个方向", 24, QC)).arrange(RIGHT, buff=0.2).move_to([3.0, -1.9, 0])
        self.say("这一列叫 b，决定输出往哪个方向走；这一行叫 aᵀ，决定看输入的哪个方向。",
                 seq(FadeIn(lb), FadeIn(la)), run_time=1.4)
        self.wipe()

        # outer product grid
        colb = heat_grid([[v] for v in VB], w=0.78, h=0.5, numbers=True, size=22)
        rowa = heat_grid([VA], w=0.78, h=0.5, numbers=True, size=22)
        grid = heat_grid(OUT1, w=0.78, h=0.5, numbers=True, size=22)
        grid.move_to([0.4, -0.05, 0])
        rowa.next_to(grid, UP, buff=0.3)
        colb.next_to(grid, LEFT, buff=0.45)
        tb = F([("b", VC)], 36).next_to(colb, LEFT, buff=0.3)
        ta = F([("aᵀ", QC)], 36).next_to(rowa, LEFT, buff=0.3)
        self.say("放大到 6 行 8 列：左边一列 b，上面一行 aᵀ。", seq(FadeIn(colb), FadeIn(rowa), FadeIn(tb), FadeIn(ta)),
                 run_time=1.4)
        self.say("每个格子等于对应的 bᵢ 乘 aⱼ，一行一行地填出来。",
                 LaggedStart(*[AnimationGroup(Indicate(colb[i], color=OC, scale_factor=1.15), FadeIn(grid[i], shift=RIGHT * 0.2))
                               for i in range(6)], lag_ratio=0.5), run_time=3.0)
        hl = SurroundingRectangle(grid[3], color=OC, buff=0.04)
        note = VGroup(T("每一行都是 aᵀ 的倍数：", 26, OC), T("48 个数只由 6 + 8 = 14 个数决定", 26, INK)).arrange(
            RIGHT, buff=0.1).next_to(grid, DOWN, buff=0.3)
        self.say("每一行都是 aᵀ 的倍数，48 个数其实只由 6 加 8，14 个数决定。",
                 seq(Create(hl), FadeIn(note)), run_time=1.4, extra=0.4)
        self.wipe()

        g1 = heat_grid(OUT1, w=0.34, h=0.34, gap=0.03)
        g2 = heat_grid(OUT2, w=0.34, h=0.34, gap=0.03)
        g3 = heat_grid(OUT1 + OUT2, w=0.34, h=0.34, gap=0.03, vmax=2.5)
        row = VGroup(g1, F([("+", None)], 48, italic=False), g2, F([("=", None)], 48, italic=False), g3).arrange(RIGHT, buff=0.35)
        row.move_to([0, 0.9, 0])
        cap = VGroup(T("秩 1", 26, INK2).next_to(g1, DOWN, buff=0.2), T("秩 1", 26, INK2).next_to(g2, DOWN, buff=0.2),
                     T("秩 2", 26, OC).next_to(g3, DOWN, buff=0.2))
        self.say("两个这样的外积加起来，秩就是 2；r 个加起来，秩最多是 r。",
                 seq(FadeIn(g1), FadeIn(row[1]), FadeIn(g2), FadeIn(row[3]), FadeIn(g3), FadeIn(cap)), run_time=2.2)
        self.wipe()

        # shapes B (d x r) times A (r x k)
        sc = 0.62
        Bm = Rectangle(width=0.5, height=4.0 * sc, stroke_color=BC, fill_color=BC, fill_opacity=0.3)
        Am = Rectangle(width=4.0 * sc, height=0.5, stroke_color=AC, fill_color=AC, fill_opacity=0.3)
        Wm = Square(4.0 * sc, stroke_color=DC, fill_color=DC, fill_opacity=0.18)
        eqs = F([("=", None)], 48, italic=False)
        Bm.move_to([0.4, 0.3, 0]); Am.move_to([2.95, 0.3 + 2.0 * sc - 0.25, 0])
        Wm.move_to([-2.9, 0.3, 0]); eqs.move_to([-0.9, 0.3, 0])
        tW = F([("ΔW", DC), ("   d × k", None)], 32).next_to(Wm, DOWN, buff=0.2)
        tB = F([("B", BC), ("  d × r", None)], 32).next_to(Bm, DOWN, buff=0.2)
        tA = F([("A", AC), ("  r × k", None)], 32).next_to(Am, DOWN, buff=0.2)
        self.say("写成矩阵就是 ΔW 等于 BA：B 是 d 行 r 列，A 是 r 行 k 列。",
                 seq(FadeIn(Wm), FadeIn(tW), FadeIn(eqs), AnimationGroup(FadeIn(Bm), FadeIn(tB)),
                     AnimationGroup(FadeIn(Am), FadeIn(tA))), run_time=2.4)
        cnt = F([("d·k", DC), ("   →   ", None), ("r·(d + k)", OC)], 40).move_to([0.2, -1.95, 0])
        self.say("要学的参数，从 d 乘 k 个，变成 r 乘 d 加 k 个。", Write(cnt), run_time=1.4, extra=0.3)
        self.wipe()

        ex1 = VGroup(T("4096 × 4096 的投影矩阵", 28, INK2), M("全量：16,777,216 个", 34, DC)).arrange(DOWN, buff=0.25)
        ex2 = VGroup(T("LoRA，r = 8", 28, INK2), M("8 × (4096 + 4096) = 65,536 个", 34, OC)).arrange(DOWN, buff=0.25)
        ex = VGroup(ex1, ex2).arrange(DOWN, buff=0.6).move_to([0, 1.0, 0])
        self.say("比如一个 4096 乘 4096 的投影矩阵：全量要学 1677 万个参数。", FadeIn(ex1, shift=UP * 0.2), run_time=1.0)
        res = T("少 256 倍，只占 0.39%", 36, VC, weight=BOLD).move_to([0, -1.5, 0])
        self.say("取 r 等于 8，只要 65536 个，少了 256 倍，只占 0.39%。",
                 seq(FadeIn(ex2, shift=UP * 0.2), FadeIn(res, scale=1.1)), run_time=1.6, extra=0.5)

    # ------------------------------------------------------------ 3
    def sec_forward(self):
        self.section("LoRA 的前向：一条旁路", "3")
        xin = box(1.1, 0.8, color=XC, label="x", size=30).move_to([-5.6, 0.4, 0])
        w0 = box(2.4, 1.0, color=WC, label="W₀  d×k", size=26).move_to([-1.6, 1.55, 0])
        lk = lock().next_to(w0, UP, buff=0.08)
        ab = box(1.7, 0.85, color=AC, label="A  r×k", size=26).move_to([-3.0, -0.85, 0])
        bb = box(1.7, 0.85, color=BC, label="B  d×r", size=26).move_to([-0.6, -0.85, 0])
        plus = Circle(radius=0.32, color=INK, stroke_width=3).move_to([1.6, 0.4, 0])
        pt = T("+", 34, INK).move_to(plus)
        hout = box(1.1, 0.8, color=OC, label="h", size=30).move_to([3.3, 0.4, 0])
        a1 = arrow(xin.get_right(), w0.get_left() + DOWN * 0.1)
        a2 = arrow(w0.get_right(), plus.get_top() + LEFT * 0.05)
        a3 = arrow(xin.get_right(), ab.get_left() + UP * 0.1)
        a4 = arrow(ab.get_right(), bb.get_left())
        a5 = arrow(bb.get_right(), plus.get_bottom() + LEFT * 0.05)
        a6 = arrow(plus.get_right(), hout.get_left())
        main = VGroup(xin, w0, lk, a1, a2, plus, pt, a6, hout)
        VGroup(main, a3, ab, a4, bb, a5).shift(RIGHT * 1.2 + UP * 0.2)
        self.say("LoRA 在原来的线性层旁边，加了一条旁路。", FadeIn(main, lag_ratio=0.1), run_time=1.6)
        side = VGroup(a3, ab, a4, bb, a5)
        f = F([("h", OC), (" = ", None), ("W₀", WC), ("x", None), (" + ", None), ("B", BC), ("A", AC), ("x", None)], 48)
        f.move_to([0, -1.95, 0])
        self.say("主路是冻住的 W₀；旁路先过 A，再过 B，两路相加。",
                 seq(FadeIn(side, lag_ratio=0.2), Write(f)), run_time=2.2, extra=0.3)
        self.wipe()

        # compress / expand bars
        xb = vbars(BX, -6.4, 0.2, w=0.42, k=0.6, color=INK, gap=0.16, size=22)
        zb = vbars(BZ, -1.1, 0.2, w=0.55, k=0.6, color=AC, gap=0.3, size=22)
        hb = vbars(BH, 2.3, 0.2, w=0.42, k=0.6, color=BC, gap=0.16, labels=False)
        tx = F([("x", None), ("  k = 6", None)], 34).move_to([-4.7, 2.5, 0])
        tz = F([("Ax", AC), ("  r = 2", None)], 34).move_to([-0.4, 2.5, 0])
        th = F([("BAx", BC), ("  d = 6", None)], 34).move_to([4.0, 2.5, 0])
        ar1 = arrow([-2.8, 0.2, 0], [-1.3, 0.2, 0], color=AC); la1 = F([("A", AC)], 34).next_to(ar1, UP, buff=0.08)
        ar2 = arrow([0.5, 0.2, 0], [2.0, 0.2, 0], color=BC); la2 = F([("B", BC)], 34).next_to(ar2, UP, buff=0.08)
        self.say("A 把 k 维的输入压成 r 维，好比先挑出几个最要紧的方向。",
                 seq(AnimationGroup(FadeIn(xb), FadeIn(tx)), AnimationGroup(GrowArrow(ar1), FadeIn(la1)),
                     AnimationGroup(FadeIn(zb), FadeIn(tz))), run_time=2.2)
        self.say("举个例子：6 维的输入，被 A 压成 2 个数，2.0 和负 0.5。",
                 Indicate(zb[1], color=OC, scale_factor=1.1), run_time=1.0, extra=0.3)
        self.say("B 再把这 2 个数展开回 6 维，这就是旁路给输出加上的改动。",
                 seq(AnimationGroup(GrowArrow(ar2), FadeIn(la2)), AnimationGroup(FadeIn(hb), FadeIn(th))), run_time=1.8)
        nb = T("改动只能落在 B 的 2 列张成的平面里", 28, BC).move_to([0, -2.1, 0])
        self.say("不管输入是什么，改动都只能落在 B 的两列张成的平面里：这就是「低秩」。", FadeIn(nb), run_time=0.9,
                 extra=0.4)
        self.wipe()

        # rank-1 update on the plane
        C = np.array([-3.0, 0.15, 0])
        pl = mini_plane(C, unit=0.6, rng_=3)
        fixed = Line(pl.c2p(1.25, -2.5), pl.c2p(-1.25, 2.5), color=OC, stroke_width=5)
        pts = [(2, 1), (-2, -1), (1, 2), (-1, 0.5), (2, -2), (0.5, -1)]
        dots = VGroup(*[Dot(pl.c2p(*p), radius=0.07, color=INK) for p in pts])
        f2 = F([("W₀", WC), (" + ", None), ("b", BC), ("aᵀ", AC)], 46).move_to([3.4, 2.0, 0])
        f3 = F([("W₀ = I,  ", WC), ("b = (0.8, 0.4),  ", BC), ("a = (0.5, 0.25)", AC)], 26, italic=False).move_to([3.4, 1.3, 0])
        self.say("回到平面上，看一个秩 1 的改动：W₀ 加上 b 乘 aᵀ。",
                 seq(Create(pl), AnimationGroup(Write(f2), FadeIn(f3), FadeIn(dots))), run_time=2.2)
        fl = T("a·x = 0：这条线上的点不动", 26, OC).move_to([3.4, 0.4, 0])
        self.say("aᵀx 等于 0 的这条线上，点一个都不动。", seq(Create(fixed), FadeIn(fl)), run_time=1.2)
        moves = VGroup()
        for p in pts:
            q = M_UPD @ np.array(p)
            moves.add(Arrow(pl.c2p(*p), pl.c2p(*q), buff=0, color=BC, stroke_width=4,
                            max_tip_length_to_length_ratio=0.35, tip_length=0.15))
        ml = T("其他点都沿 b 的方向平移", 26, BC).move_to([3.4, -0.3, 0])
        self.say("其他点都沿着 b 的方向平移，离这条线越远，挪得越多。",
                 seq(AnimationGroup(*[GrowArrow(m) for m in moves]), FadeIn(ml)), run_time=1.6)
        grp = VGroup(pl, dots)
        mm = T("改动只有一个方向，却作用在每个输入上", 26, INK).move_to([3.4, -1.0, 0])
        self.say("把整张网格一起变换：改动只有一个方向，却作用在每一个输入上。",
                 apply_mat_about(grp, M_UPD, C), FadeOut(moves), FadeIn(mm), run_time=2.2, extra=0.3)
        self.wipe()

        # real singular values
        q1 = T("为什么改动可以是低秩的？", 34, INK, weight=BOLD).move_to([0, 1.6, 0])
        q2 = T("LoRA 论文的假设：微调时权重的变化，「内在秩」很低", 28, OC).move_to([0, 0.6, 0])
        self.say("可为什么改动可以是低秩的？", FadeIn(q1, shift=UP * 0.2), run_time=0.8)
        self.say("LoRA 论文的假设是：微调时权重的变化，「内在秩」很低。", FadeIn(q2), run_time=0.8, extra=0.3)
        self.wipe()
        ax = Axes(x_range=[0, 128, 16], y_range=[0, 1.0, 0.5], x_length=11.0, y_length=3.6,
                  axis_config={"stroke_color": INK2, "stroke_width": 2, "include_ticks": True},
                  tips=False).move_to([0.3, 0.1, 0])
        xt = VGroup(*[M(str(v), 22, INK2).next_to(ax.c2p(v, 0), DOWN, buff=0.15) for v in (1, 8, 16, 32, 64, 128)])
        xl = T("第几个方向（奇异值从大到小）", 22, INK2).next_to(ax, DOWN, buff=0.55)
        bw = ax.c2p(1, 0)[0] - ax.c2p(0, 0)[0]
        bars = VGroup(*[Rectangle(width=bw * 0.8, height=max(ax.c2p(0, v / SV[0])[1] - ax.c2p(0, 0)[1], 0.01),
                                  stroke_width=0, fill_color=OC, fill_opacity=0.9)
                        .move_to(ax.c2p(i + 0.5, 0), aligned_edge=DOWN) for i, v in enumerate(SV)])
        title = T("小模型 GRPO 训练前后，v_proj 权重的变化 ΔW（128×256）", 26, INK).move_to([0, 2.6, 0])
        self.say("我们拿学习站里那个小模型实测：GRPO 全量训练前后，v_proj 权重的变化。",
                 seq(FadeIn(title), Create(ax), FadeIn(xt), FadeIn(xl)), run_time=2.0)
        self.say("把这个变化做奇异值分解，柱子是每个方向的强度，从大到小排。",
                 LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.02), run_time=2.4)
        hl = SurroundingRectangle(VGroup(*bars[:8]), color=VC, buff=0.06)
        e1 = T(f"前 8 个方向：{EN[7] * 100:.0f}% 的能量", 28, VC).move_to([3.0, 1.75, 0])
        self.say("前 8 个方向，就占了 85% 的能量；前 16 个，占 94%。", seq(Create(hl), FadeIn(e1)), run_time=1.2, extra=0.3)
        rpts = [ax.c2p(i + 0.5, v / SV[0]) for i, v in enumerate(SVR)]
        rl = VMobject(color=QC, stroke_width=4).set_points_as_corners(rpts)
        e2 = T(f"同样大小的随机矩阵：前 8 个只占 {ENR[7] * 100:.0f}%", 28, QC).move_to([3.0, 1.15, 0])
        self.say("换成同样大小、同样总强度的随机矩阵，前 8 个方向只占 16%。", seq(Create(rl), FadeIn(e2)), run_time=1.8,
                 extra=0.3)
        self.say("所以用 r 等于 8 或 16 的 BA 去逼近这个变化，丢掉的东西不多。", Indicate(e1, color=VC), run_time=1.0)
        self.wipe()

        # merge and adapters
        w0b = box(2.6, 1.2, color=WC, label="W₀", size=34).move_to([-2.8, 0.9, 0])
        bab = box(1.6, 1.2, color=DC, label="BA", size=34).move_to([0.6, 0.9, 0])
        pl_ = T("+", 40, INK).move_to([-0.9, 0.9, 0])
        self.say("训练完，可以把 BA 直接加回 W₀，推理和原模型一样快，不多一点延迟。",
                 seq(FadeIn(VGroup(w0b, pl_, bab)), AnimationGroup(bab.animate.move_to(w0b.get_center()).scale(0.6),
                                                                   FadeOut(pl_)),
                     AnimationGroup(FadeOut(bab), w0b[0].animate.set_stroke(OC).set_fill(OC, opacity=0.2))),
                 run_time=2.4)
        mg = F([("W = W₀ + BA", None)], 34).next_to(w0b, DOWN, buff=0.3)
        self.play(FadeIn(mg), run_time=0.4)
        base = box(3.0, 1.0, color=WC, label="一个底座", size=26).move_to([3.5, 1.9, 0])
        ads = VGroup(*[box(1.6, 0.7, color=c, label=t, size=22) for c, t in
                       ((VC, "客服 LoRA"), (QC, "代码 LoRA"), (PURPLE, "医疗 LoRA"))]).arrange(RIGHT, buff=0.2)
        ads.next_to(base, DOWN, buff=0.5)
        links = VGroup(*[Line(base.get_bottom(), a.get_top(), color=INK2, stroke_width=2) for a in ads])
        self.say("也可以不合并：一个底座，挂好几个几十 MB 的适配器，按任务切换。",
                 seq(FadeIn(base), Create(links), FadeIn(ads, lag_ratio=0.3)), run_time=1.8)
        gp = VGroup(T("GPT-3 175B，只在 Wq、Wv 上挂 r = 4：", 26, INK),
                    M("检查点 350 GB → 35 MB", 30, VC), M("训练显存 1.2 TB → 350 GB", 30, OC)).arrange(
            DOWN, buff=0.22, aligned_edge=LEFT).move_to([0, -1.65, 0])
        self.say("论文里的 GPT-3：只在 Wq 和 Wv 上挂 r 等于 4，检查点从 350 GB 降到 35 MB。",
                 seq(FadeIn(gp[0]), FadeIn(gp[1])), run_time=1.4)
        self.say("训练时的显存，也从 1.2 TB 降到了 350 GB。", FadeIn(gp[2]), run_time=0.8, extra=0.3)

    # ------------------------------------------------------------ 4
    def sec_init(self):
        self.section("初始化：为什么 B 从 0 开始", "4")
        rng = np.random.default_rng(5)
        Av = rng.normal(0, 0.8, (2, 8))
        Ag = heat_grid(Av, w=0.4, h=0.4, vmax=1.6)
        Bg = heat_grid(np.zeros((8, 2)), w=0.4, h=0.4)
        for row in Bg:
            for sq in row:
                sq.add(M("0", 22, INK2).move_to(sq))
        Pg = heat_grid(np.zeros((8, 8)), w=0.4, h=0.4)
        Bg.move_to([-4.9, -0.1, 0]); Ag.move_to([-1.6, 2.1, 0]); Pg.move_to([3.0, -0.1, 0])
        tB = F([("B = 0", BC)], 34).next_to(Bg, DOWN, buff=0.25)
        tA = F([("A ~ 随机", AC)], 34).next_to(Ag, DOWN, buff=0.2)
        tP = F([("BA = 0", DC)], 34).next_to(Pg, DOWN, buff=0.25)
        self.say("LoRA 的初始化：A 随机，B 全是 0。", seq(AnimationGroup(FadeIn(Ag), FadeIn(tA)),
                                                    AnimationGroup(FadeIn(Bg), FadeIn(tB))), run_time=1.6)
        self.say("这样第一步时 BA 等于 0，模型和预训练的一模一样。", seq(FadeIn(Pg), FadeIn(tP)), run_time=1.2)
        self.say("训练从原模型出发，不会一上来就被一条随机的旁路搅乱。", Indicate(tP, color=OC), run_time=1.0, extra=0.3)
        self.wipe()

        q = T("那为什么不把 A 也设成 0？看梯度", 30, INK, weight=BOLD).move_to([0, 2.5, 0])
        self.say("那为什么不把 A 也设成 0？看梯度。", FadeIn(q), run_time=0.8)
        fg = F([("记 g = ∂L/∂h", None)], 32).move_to([0, 1.6, 0])
        f1 = F([("∂L/∂", None), ("B", BC), (" = g · (", None), ("A", AC), ("x)ᵀ", None)], 42).move_to([-3.2, 0.5, 0])
        f2 = F([("∂L/∂", None), ("A", AC), (" = ", None), ("B", BC), ("ᵀ", BC), (" g · xᵀ", None)], 42).move_to([3.2, 0.5, 0])
        self.say("对 h 的梯度记作 g，链式法则给出 B 和 A 各自的梯度。", seq(FadeIn(fg), Write(f1), Write(f2)), run_time=2.2)
        u1 = Underline(VGroup(f1.parts[3], f1.parts[4][0]), color=AC)
        u2 = Underline(VGroup(f2.parts[3], f2.parts[4]), color=BC)
        self.say("B 的梯度里乘着 Ax；A 的梯度里乘着 B。", seq(Create(u1), Create(u2)), run_time=1.2, extra=0.3)
        c1 = VGroup(T("A 随机，B = 0", 28, VC, weight=BOLD), T("第 1 步：B 有梯度，A 的梯度是 0", 26, INK),
                    T("B 一动，A 也有了梯度", 26, VC)).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([-3.2, -1.35, 0])
        c2 = VGroup(T("A = 0，B = 0", 28, RED, weight=BOLD), T("Ax = 0，B = 0", 26, INK),
                    T("两个梯度都是 0，永远不动", 26, RED)).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([3.2, -1.35, 0])
        self.say("A 随机、B 为 0：第一步 B 有梯度，A 的梯度暂时是 0。", seq(FadeIn(c1[0]), FadeIn(c1[1])), run_time=1.2)
        self.say("B 一动起来，A 的梯度也就有了，两个一起学。", FadeIn(c1[2]), run_time=0.8)
        self.say("两个都是 0：Ax 是 0，B 也是 0，两个梯度都是 0，永远学不动。", FadeIn(c2, lag_ratio=0.3), run_time=1.4,
                 extra=0.4)
        self.wipe()

        # toy fit
        ax = Axes(x_range=[0, 150, 50], y_range=[0, 2.0, 0.5], x_length=8.0, y_length=4.0,
                  axis_config={"stroke_color": INK2, "stroke_width": 2}, tips=False).move_to([-1.3, 0.25, 0])
        yt = VGroup(*[M(f"{v:.1f}", 22, INK2).next_to(ax.c2p(0, v), LEFT, buff=0.15) for v in (0, 0.5, 1.0, 1.5, 2.0)])
        xt = VGroup(*[M(str(v), 22, INK2).next_to(ax.c2p(v, 0), DOWN, buff=0.15) for v in (0, 50, 100, 150)])
        yl = T("损失（不加 LoRA = 1）", 22, INK2).next_to(ax, UP, buff=0.2).align_to(ax, LEFT)
        xl = T("训练步数", 22, INK2).next_to(xt, DOWN, buff=0.12)
        self.say("做个小实验：用秩 2 的 LoRA，去拟合一个 8 乘 8 的目标改动。",
                 seq(Create(ax), FadeIn(VGroup(yt, xt, yl, xl))), run_time=1.6)

        def curve(ys, col):
            ys = np.minimum(ys, 2.0)
            return VMobject(color=col, stroke_width=5).set_points_as_corners([ax.c2p(t, v) for t, v in enumerate(ys)])
        c_ok = curve(TOY_OK, VC); c_z = curve(TOY_ZERO, RED); c_r = curve(TOY_RAND, KC)
        l_ok = T("A 随机、B = 0", 24, VC).move_to([4.7, 0.9, 0])
        l_z = T("A = B = 0", 24, RED).move_to([4.7, 1.6, 0])
        l_r = T("A、B 都随机", 24, KC).move_to([4.7, 2.3, 0])
        self.say("A 随机、B 为 0：损失从 1 出发，稳稳降到接近 0。", seq(Create(c_ok), FadeIn(l_ok)), run_time=2.0)
        self.say("两个都是 0：损失一直停在 1，一步都没动。", seq(Create(c_z), FadeIn(l_z)), run_time=1.6)
        d0 = Dot(ax.c2p(0, TOY_RAND[0]), color=KC, radius=0.08)
        v0 = M(f"{TOY_RAND[0]:.2f}", 24, KC).next_to(d0, RIGHT, buff=0.15)
        self.say("两个都随机：也学得会，可一开局损失是 1.97，比不加 LoRA 还差。",
                 seq(AnimationGroup(Create(c_r), FadeIn(l_r)), AnimationGroup(FadeIn(d0), FadeIn(v0))), run_time=2.0,
                 extra=0.3)
        self.say("放到大模型上，这等于第一步就把预训练学到的能力搅乱了。", Indicate(v0, color=RED), run_time=1.0)
        self.wipe()
        pe = VGroup(T("PEFT 默认：A 用 Kaiming 均匀分布，B = 0", 28, INK),
                    T("LoRA 论文：A 用高斯分布，B = 0", 28, INK)).arrange(DOWN, buff=0.35).move_to([0, 0.6, 0])
        self.say("PEFT 默认 A 用 Kaiming 均匀分布，论文里 A 用高斯分布，B 都是 0。", FadeIn(pe, lag_ratio=0.3),
                 run_time=1.2)
        self.card("常见误解：A、B 都初始化成 0 最保险。其实这样梯度全是 0，学不动。",
                  "常见误解", [("误解：A、B 都设成 0，最安全", RED),
                               ("其实：两个梯度都是 0，旁路永远不动", VC),
                               ("正确：B = 0 保证起点不变，A 随机保证学得动", INK)], color=RED)

    # ------------------------------------------------------------ 5
    def sec_alpha(self):
        self.section("rank 和 alpha 怎么选", "5")
        f0 = F([("h", OC), (" = ", None), ("W₀", WC), ("x", None), (" + ", None), ("B", BC), ("A", AC), ("x", None)], 52)
        f1 = F([("h", OC), (" = ", None), ("W₀", WC), ("x", None), (" + ", None), ("(α/r)", SCL), ("·", None),
                ("B", BC), ("A", AC), ("x", None)], 52)
        f0.move_to([0, 1.9, 0]); f1.move_to([0, 1.9, 0])
        self.play(FadeIn(f0), run_time=0.5)
        self.say("实际的前向还多一个缩放系数：α 除以 r。", TransformMatchingShapes(f0, f1), run_time=1.4)
        t1 = VGroup(F([("r", None)], 34), T("旁路的宽度，也就是秩", 26, INK)).arrange(RIGHT, buff=0.25)
        t2 = VGroup(F([("α", SCL)], 34), T("一个常数，和 r 一起决定旁路的「音量」", 26, INK)).arrange(RIGHT, buff=0.25)
        tt = VGroup(t1, t2).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([0, 0.5, 0])
        self.say("r 是旁路的宽度，α 是一个常数，两者一除，决定旁路的「音量」。", FadeIn(tt, lag_ratio=0.3), run_time=1.2)
        w1 = T("为什么除以 r：换 r 的时候，不用重新调学习率", 28, VC).move_to([0, -0.8, 0])
        self.say("为什么要除以 r？这样换 r 的时候，不用重新调学习率。", FadeIn(w1), run_time=0.8)
        w2 = T("论文：用 Adam 时，调 α 约等于调学习率；α 设成第一次试的 r，不再调", 26, OC).move_to([0, -1.6, 0])
        self.say("论文发现：用 Adam 时，调 α 基本等于调学习率；他们把 α 设成第一次试的 r，就不再调了。",
                 FadeIn(w2), run_time=0.8, extra=0.3)
        self.wipe(keep=[f1])
        p1 = VGroup(T("常见：固定 α 和 r 的比例", 28, INK), M("α = r  或  α = 2r", 32, SCL)).arrange(DOWN, buff=0.2)
        p2 = VGroup(T("QLoRA 论文：", 28, INK), M("r = 64，α = 16  →  α/r = 0.25", 32, OC)).arrange(DOWN, buff=0.2)
        pp = VGroup(p1, p2).arrange(RIGHT, buff=1.2).move_to([0, 0.2, 0])
        self.say("所以常见做法是固定 α 和 r 的比例：α 等于 r，或者 α 等于 2r。", FadeIn(p1), run_time=1.0)
        self.say("QLoRA 的论文用的是 r 等于 64、α 等于 16，缩放系数只有 0.25。", FadeIn(p2), run_time=1.0, extra=0.3)
        self.wipe()

        # bar chart alpha/r vs alpha/sqrt r
        ax = Axes(x_range=[0, 6, 1], y_range=[0, 8, 2], x_length=9.6, y_length=3.7,
                  axis_config={"stroke_color": INK2, "stroke_width": 2}, tips=False).move_to([-0.6, 0.05, 0])
        yt = VGroup(*[M(str(v), 22, INK2).next_to(ax.c2p(0, v), LEFT, buff=0.15) for v in (0, 2, 4, 6, 8)])
        xt = VGroup(*[M(f"r = {r}", 22, INK2).next_to(ax.c2p(i + 0.5, 0), DOWN, buff=0.15) for i, r in enumerate(RS)])
        ttl = T("缩放系数，α 固定为 16", 26, INK).move_to([0, 2.6, 0])

        def bars(vals, col, dx):
            g = VGroup()
            for i, v in enumerate(vals):
                hgt = ax.c2p(0, v)[1] - ax.c2p(0, 0)[1]
                b = Rectangle(width=0.5, height=max(hgt, 0.02), stroke_width=0, fill_color=col, fill_opacity=0.9)
                b.move_to(ax.c2p(i + 0.5, 0) + RIGHT * dx, aligned_edge=DOWN)
                lab = M(n2(v, 2) if v < 1 or v != int(v) else str(int(v)), 22, col).next_to(b, UP, buff=0.06)
                g.add(VGroup(b, lab))
            return g
        b1 = bars(S_R, SCL, -0.28); b2 = bars(S_SQ, VC, 0.28)
        l1 = F([("α/r", SCL)], 32).move_to([5.5, 1.6, 0])
        l2 = F([("α/√r", VC)], 32).move_to([5.5, 0.9, 0])
        self.say("把缩放系数画出来：α 固定为 16，r 从 4 加到 128。", seq(FadeIn(ttl), Create(ax), FadeIn(VGroup(yt, xt))),
                 run_time=1.4)
        self.say("α 除以 r 掉得很快：r 一大，旁路就被压得很小。", seq(FadeIn(b1, lag_ratio=0.2), FadeIn(l1)), run_time=1.6)
        self.say("rsLoRA 的论文发现，这会让大 rank 的 LoRA 学得慢、效果上不去；改成除以根号 r 更稳。",
                 seq(FadeIn(b2, lag_ratio=0.2), FadeIn(l2)), run_time=1.8, extra=0.3)
        ps = M("PEFT：use_rslora=True", 26, VC).move_to([5.0, -0.6, 0])
        ps = T("PEFT 里打开 use_rslora", 24, VC).move_to([4.9, -0.2, 0])
        self.say("在 PEFT 里打开 use_rslora，缩放就从 α/r 变成 α/√r。", FadeIn(ps), run_time=0.8)
        self.wipe()

        k1 = VGroup(T("LoRA 论文", 26, OC, weight=BOLD), T("只改 Wq、Wv 时，r = 1 就已经够用", 26, INK)).arrange(
            DOWN, buff=0.15, aligned_edge=LEFT)
        k2 = VGroup(T("QLoRA 论文", 26, OC, weight=BOLD), T("所有线性层都挂上，r 的大小对结果影响不大", 26, INK),
                    T("挂在哪些层，比 r 更关键", 26, VC)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        k3 = VGroup(T("实践", 26, OC, weight=BOLD), T("框架默认 r = 8；从 8 或 16 开始，不够再加，盯着验证集", 26, INK)).arrange(
            DOWN, buff=0.15, aligned_edge=LEFT)
        kk = VGroup(k1, k2, k3).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([0, 0.25, 0])
        self.say("r 选多大？LoRA 论文里，只改 Wq 和 Wv 时，r 等于 1 就已经够用。", FadeIn(k1), run_time=0.9)
        self.say("QLoRA 发现：所有线性层都挂上以后，r 的大小对结果影响不大，关键是挂在哪些层。", FadeIn(k2), run_time=0.9,
                 extra=0.3)
        self.say("框架默认 r 等于 8；可以从 8 或 16 开始，效果不够再加，同时盯着验证集。", FadeIn(k3), run_time=0.9)
        self.card("常见误解：r 越大越接近全量微调，就越好。其实挂对位置更重要。",
                  "常见误解", [("误解：r 越大越好，越接近全量微调", RED),
                               ("其实：挂满线性层后，r 对结果影响不大", VC),
                               ("换 r 时按比例调 α，学习率就不用大改", INK)], color=RED)
        self.card("要点回顾：α/r 是缩放，换 r 时保持比例；挂满线性层比加大 r 更有效。",
                  "要点回顾", [("h = W₀x + (α/r)·BAx，B 初始化为 0", INK),
                                 ("α 和 r 保持比例；大 r 可用 rsLoRA 的 α/√r", OC),
                                 ("挂满所有线性层，比一味加大 r 更有效", VC)])

    # ------------------------------------------------------------ 6
    def sec_mem(self):
        self.section("显存省在哪：梯度和优化器状态", "6")
        k = 0.06
        x0 = -3.6
        rows = [("全量微调", [(LED_GB[0], OC, "权重"), (LED_GB[1], OC, "梯度"), (sum(LED_GB[2:]), PURPLE, "主权重 + Adam")]),
                ("LoRA", [(BASE_GB, WC, "冻住的权重"), (LORA_GB, VC, "")]),
                ("QLoRA", [(Q_BASE_GB, KC, ""), (LORA_GB, VC, "")])]
        ys = [1.7, 0.2, -1.3]
        hdr = T("训练一个 Omni-7B 语言模型要多少显存（不算激活）", 26, INK).move_to([0, 2.65, 0])
        self.say("回到显存：LoRA 到底省了什么？", FadeIn(hdr), run_time=0.8)
        made = []
        for (name, segs), y in zip(rows, ys):
            lab = T(name, 26, INK).move_to([x0 - 0.3, y, 0], aligned_edge=RIGHT)
            segs_m = VGroup()
            x = x0
            for v, c, t in segs:
                r = Rectangle(width=max(v * k, 0.04), height=0.7, stroke_width=1, stroke_color=BG, fill_color=c,
                              fill_opacity=0.85)
                r.move_to([x, y, 0], aligned_edge=LEFT)
                x += v * k
                segs_m.add(r)
            made.append((lab, segs_m))
        h20 = DashedLine([x0 + H20 * k, 2.25, 0], [x0 + H20 * k, -1.9, 0], color=VC, stroke_width=3)
        hl = T("H20 96 GB", 22, VC).next_to(h20, DOWN, buff=0.1)
        fulll = M(f"{FULL_GB:.0f} GB", 24, RED).next_to(made[0][1], RIGHT, buff=0.15)
        segl = VGroup(*[T(t, 22, BG, weight=BOLD).move_to(r) for (v, c, t), r in zip(rows[0][1], made[0][1])])
        self.say("全量微调：权重、梯度、主权重和 Adam 状态，一共约 122 GB。",
                 seq(FadeIn(made[0][0]), FadeIn(made[0][1], lag_ratio=0.3), FadeIn(segl), FadeIn(fulll),
                     Create(h20), FadeIn(hl)), run_time=2.0)
        b2 = M(f"{BASE_GB:.1f} GB", 24, WC).next_to(made[1][1][0], UP, buff=0.1).align_to(made[1][1][0], LEFT)
        self.say("LoRA：底座权重还在，BF16 存着，76 亿乘 2 字节，约 15.2 GB，一点没少。",
                 seq(FadeIn(made[1][0]), FadeIn(made[1][1][0]), FadeIn(b2)), run_time=1.4)
        lg = VGroup(T("LoRA 参数 4037 万 × 16 字节", 22, VC), M(f"≈ {LORA_GB:.2f} GB", 24, VC)).arrange(RIGHT, buff=0.2)
        lg.next_to(made[1][1], DOWN, buff=0.3).align_to(made[1][1], LEFT)
        self.say("省掉的是梯度和优化器状态：只有 LoRA 自己的参数才需要它们。", FadeIn(made[1][1][1]), run_time=0.8)
        self.say("r 等于 16 挂满 7 种线性层，LoRA 约 4037 万个参数，乘 16 字节，约 0.65 GB。", FadeIn(lg), run_time=1.0)
        tot = M(f"{FULL_GB:.0f} GB → 约 {BASE_GB + LORA_GB:.0f} GB", 30, VC).move_to([0.6, -1.75, 0])
        self.say("从 122 GB 降到约 16 GB，一张 H20 就装得下。", FadeIn(tot, shift=UP * 0.1), run_time=0.8, extra=0.3)
        self.wipe()

        # activations
        chain = VGroup(*[box(1.8, 0.9, color=c, label=t, size=26) for c, t in
                         ((WC, "层 1"), (WC, "层 2"), (WC, "层 3"), (OC, "loss"))]).arrange(RIGHT, buff=1.3)
        chain.move_to([0, 1.7, 0])
        lks = VGroup(*[lock().next_to(c, UP, buff=0.08) for c in chain[:3]])
        lo = VGroup(*[box(1.2, 0.6, color=VC, label="LoRA", size=22).next_to(c, DOWN, buff=0.35) for c in chain[:3]])
        back = VGroup(*[CurvedArrow(chain[i + 1].get_corner(DL) + RIGHT * 0.25 + DOWN * 0.05,
                                    lo[i].get_right() + RIGHT * 0.08,
                                    angle=-TAU / 8, color=RED, stroke_width=4) for i in range(3)])
        self.say("但激活没有省：反向传播还要穿过冻住的层，才能把梯度传给前面的 LoRA。",
                 seq(FadeIn(chain), FadeIn(lks), FadeIn(lo), LaggedStart(*[Create(b) for b in back[::-1]], lag_ratio=0.5)),
                 run_time=2.6)
        ms = VGroup(T("QLoRA 论文量过 7B（batch 1）：", 26, INK),
                    M("LoRA 参数 26 MB", 30, VC), M("LoRA 输入的梯度 567 MB", 30, RED)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        ms.move_to([0, -1.35, 0])
        self.say("QLoRA 论文量过 7B：LoRA 参数只占 26 MB，传到 LoRA 输入的梯度却有 567 MB。",
                 FadeIn(ms, lag_ratio=0.3), run_time=1.4, extra=0.3)
        self.say("所以序列一长，激活就成了大头，要靠梯度检查点这类办法来省。", Indicate(ms[2], color=RED), run_time=1.0)
        self.say("那么下一步：既然底座冻住不动，能不能把它也压小？这就是 QLoRA。")

    # ------------------------------------------------------------ 7
    def sec_qlora(self):
        self.section("QLoRA：把冻住的底座压到 4 bit", "7")
        b1 = box(4.8, 1.2, color=KC, label="底座：只读不写 → 4 bit", size=28).move_to([-3.0, 0.6, 0])
        b2 = box(4.8, 1.2, color=VC, label="LoRA：照常用 BF16 训练", size=28).move_to([3.0, 0.6, 0])
        self.say("QLoRA 的思路：底座既然只读不写，就用 4 bit 存；LoRA 照常用 BF16 训练。", seq(FadeIn(b1), FadeIn(b2)),
                 run_time=1.4)
        self.wipe()

        # one block
        cells = matrix([[n2(v) for v in WBLK]], w=1.05, h=0.55, size=22)[0].move_to([0.6, 2.0, 0])
        lw = T("一块里的权重", 24, INK2).next_to(cells, LEFT, buff=0.3)
        self.say("量化按块来：每 64 个权重一块，这里只画其中 8 个。", seq(FadeIn(cells, lag_ratio=0.1), FadeIn(lw)), run_time=1.2)
        mx = SurroundingRectangle(cells[3], color=OC, buff=0.04)
        am = M(f"absmax = {AMAX:.2f}", 26, OC).move_to([4.9, 1.45, 0])
        ncell = matrix([[n2(v) for v in WN]], w=1.05, h=0.55, size=22)[0].move_to([0.6, 1.45 - 0.35, 0])
        ncell.move_to([0.6, 1.0, 0])
        ln = T("÷ absmax", 24, OC).next_to(ncell, LEFT, buff=0.3)
        am.next_to(mx, UP, buff=0.08)
        self.say("找出这块里绝对值最大的数，0.47；每个权重都除以它，缩到负 1 到 1 之间。",
                 seq(Create(mx), FadeIn(am), AnimationGroup(TransformFromCopy(cells, ncell), FadeIn(ln))), run_time=2.0)
        self.play(FadeOut(am), run_time=0.3)
        # NF4 number line
        L, U = -5.6, 5.6
        yn = -0.6

        def xp(v):
            return L + (v + 1) / 2 * (U - L)
        nl = Line([L, yn, 0], [U, yn, 0], color=LINE, stroke_width=2)
        bell = FunctionGraph(lambda t: yn + 0.15 + 0.95 * np.exp(-0.5 * ((t - xp(0)) / 1.9) ** 2),
                             x_range=[L, U], color=KC, stroke_width=2, stroke_opacity=0.7)
        ends = VGroup(M("−1", 22, INK).move_to([L, yn - 0.4, 0]), M("0", 22, INK).move_to([xp(0), yn - 0.4, 0]),
                      M("1", 22, INK).move_to([U, yn - 0.4, 0]))
        self.say("4 bit 只有 16 个格子可放。权重大致是正态分布：中间密，两头稀。",
                 seq(Create(nl), FadeIn(ends), Create(bell)), run_time=1.6)
        ticks = VGroup(*[Line([xp(v), yn - 0.18, 0], [xp(v), yn + 0.18, 0], color=KC, stroke_width=4) for v in NF4])
        self.say("NF4 按正态分布的分位数放这 16 个格子：中间挤得密，两头放得疏。",
                 LaggedStart(*[Create(t) for t in ticks], lag_ratio=0.06), run_time=1.6)
        zb = SurroundingRectangle(ticks[7], color=OC, buff=0.06)
        asy = T("负数 7 个，正数 8 个，外加一个精确的 0", 26, KC).move_to([0, -1.55, 0])
        self.say("它故意不对称：负数 7 个、正数 8 个，再加一个精确的 0。", seq(Create(zb), FadeIn(asy)), run_time=1.2)
        self.play(FadeOut(zb), FadeOut(asy), run_time=0.3)
        dots = VGroup(*[Dot([xp(v), yn + 0.42, 0], radius=0.07, color=INK) for v in WN])
        snaps = VGroup(*[Arrow([xp(v), yn + 0.42, 0], [xp(NF4[i]), yn + 0.12, 0], buff=0, color=OC, stroke_width=3,
                               max_tip_length_to_length_ratio=0.4, tip_length=0.12) for v, i in zip(WN, WIDX)])
        icell = matrix([[str(i) for i in WIDX]], w=1.05, h=0.55, size=22, color=OC)[0].move_to([0.6, -1.75, 0])
        li = T("编号（4 bit）", 24, OC).next_to(icell, LEFT, buff=0.3)
        self.say("每个权重找最近的格子，只存格子的编号：0 到 15，正好 4 bit。",
                 seq(FadeIn(dots), AnimationGroup(*[GrowArrow(s) for s in snaps]), AnimationGroup(FadeIn(icell), FadeIn(li))),
                 run_time=2.2)
        self.wipe()
        dqc = matrix([[n2(v) for v in WDQ]], w=1.05, h=0.55, size=22, color=VC)[0].move_to([0.6, 0.6, 0])
        org = matrix([[n2(v) for v in WBLK]], w=1.05, h=0.55, size=22)[0].move_to([0.6, 1.6, 0])
        idc = matrix([[str(i) for i in WIDX]], w=1.05, h=0.55, size=22, color=OC)[0].move_to([0.6, 2.4, 0])
        lo_ = T("原始", 24, INK2).next_to(org, LEFT, buff=0.3)
        li_ = T("编号", 24, OC).next_to(idc, LEFT, buff=0.3)
        ld = T("还原", 24, VC).next_to(dqc, LEFT, buff=0.3)
        err = T("每个误差都在 0.03 以内", 26, VC).move_to([0.6, -0.35, 0])
        self.say("用的时候反过来：编号查表，再乘回 0.47，就还原出权重，误差很小。",
                 seq(FadeIn(VGroup(idc, li_)), FadeIn(VGroup(org, lo_)), FadeIn(VGroup(dqc, ld)), FadeIn(err)), run_time=2.0,
                 extra=0.3)
        self.wipe()

        # double quantization
        dq1 = VGroup(T("每块还要存一个 absmax：32 位浮点", 28, INK), M("32 / 64 = 0.5 bit / 参数", 32, RED)).arrange(
            DOWN, buff=0.2).move_to([0, 1.8, 0])
        self.say("可每一块还要存一个 absmax：32 位的浮点数，64 个权重分摊，每个权重多出 0.5 bit。", FadeIn(dq1),
                 run_time=1.0)
        dq2 = T("双重量化：absmax 再量化成 8 bit，每 256 个一组，再存一个 32 位系数", 26, OC).move_to([0, 0.55, 0])
        self.say("双重量化：把这些 absmax 再量化成 8 bit，每 256 个一组，每组再存一个 32 位的系数。", FadeIn(dq2),
                 run_time=1.0)
        dq3 = M("8/64 + 32/(64×256) ≈ 0.127 bit", 34, VC).move_to([0, -0.45, 0])
        dq4 = T("每个参数省 0.373 bit，65B 模型约省 3 GB", 28, VC).move_to([0, -1.4, 0])
        self.say("开销变成 8/64 加 32/(64×256)，约 0.127 bit，每个参数省下 0.373 bit。", Write(dq3), run_time=1.4)
        self.say("放到 65B 的模型上，大约能省下 3 GB。", FadeIn(dq4), run_time=0.8, extra=0.3)
        self.wipe()

        # forward
        xin = box(1.1, 0.8, color=XC, label="x", size=28).move_to([-5.7, 0.6, 0])
        bw = box(2.6, 0.95, color=KC, label="NF4 权重（冻住）", size=24).move_to([-2.9, 1.8, 0])
        bd = box(2.4, 0.95, color=OC, label="临时反量化 BF16", size=24).move_to([0.3, 1.8, 0])
        ba = box(1.5, 0.85, color=AC, label="A", size=26).move_to([-3.4, -0.6, 0])
        bb = box(1.5, 0.85, color=BC, label="B", size=26).move_to([-1.2, -0.6, 0])
        plus = T("+", 40, INK).move_to([2.4, 0.6, 0])
        yout = box(1.1, 0.8, color=OC, label="h", size=28).move_to([4.0, 0.6, 0])
        arrs = VGroup(arrow(xin.get_right(), bw.get_left()), arrow(bw.get_right(), bd.get_left()),
                      arrow(bd.get_right(), plus.get_top() + UP * 0.05), arrow(xin.get_right(), ba.get_left()),
                      arrow(ba.get_right(), bb.get_left()), arrow(bb.get_right(), plus.get_bottom() + DOWN * 0.05),
                      arrow(plus.get_right(), yout.get_left()))
        self.say("前向时，每一层临时把 NF4 反量化成 BF16 去做乘法，用完就扔。",
                 seq(AnimationGroup(FadeIn(xin), FadeIn(bw)), GrowArrow(arrs[0]), GrowArrow(arrs[1]), FadeIn(bd),
                     AnimationGroup(FadeIn(ba), FadeIn(bb), *[GrowArrow(a) for a in arrs[2:]], FadeIn(plus), FadeIn(yout))),
                 run_time=2.4)
        gl = VGroup(T("梯度照样穿过这一层，传给 x", 24, RED), T("但 W 本身不算梯度，只更新 A、B", 24, VC)).arrange(
            DOWN, buff=0.18, aligned_edge=LEFT).move_to([3.3, -1.5, 0])
        self.say("梯度照样穿过这一层，传给前面；但 W 本身不算梯度，只更新 LoRA。", FadeIn(gl, lag_ratio=0.3), run_time=1.2)
        self.wipe()

        # paged optimizer
        gpu = box(4.2, 2.2, color=QC).move_to([-3.0, 0.7, 0])
        gl_ = T("GPU 显存", 26, QC).next_to(gpu, UP, buff=0.12)
        cpu = box(4.2, 2.2, color=XC).move_to([3.0, 0.7, 0])
        cl_ = T("CPU 内存", 26, XC).next_to(cpu, UP, buff=0.12)
        opt = box(1.8, 0.7, color=PURPLE, label="优化器状态", size=22).move_to(gpu.get_center() + RIGHT * 0.9 + DOWN * 0.5)
        act = box(1.8, 0.7, color=RED, label="激活突增", size=22).move_to(gpu.get_center() + LEFT * 1.0 + UP * 0.4)
        self.say("第三招是分页优化器：显存突然不够时，把优化器状态挪到 CPU 内存，用到时再搬回来。",
                 seq(FadeIn(VGroup(gpu, gl_, cpu, cl_, opt)), FadeIn(act, scale=1.3),
                     opt.animate.move_to(cpu.get_center()), Wait(0.3), opt.animate.move_to(gpu.get_center() + RIGHT * 0.9 + DOWN * 0.5)),
                 run_time=3.2)
        r65 = VGroup(T("65B 模型的微调", 28, INK), M("780 GB 以上 → 48 GB 以内", 34, VC)).arrange(DOWN, buff=0.2).move_to([0, -1.6, 0])
        self.say("三招合起来，65B 模型的微调从 780 GB 以上降到 48 GB 以内，一张卡就够。", FadeIn(r65), run_time=1.0,
                 extra=0.3)
        self.wipe()
        om = VGroup(T("Omni-7B 语言模型的底座", 28, INK),
                    M(f"BF16 {BASE_GB:.1f} GB  →  约 {Q_BASE_GB:.1f} GB", 34, KC),
                    T(f"Transformer 层压成 NF4 约 {Q_LIN_GB:.1f} GB，词表矩阵保持 16 位约 {Q_REST_GB:.1f} GB", 26, INK)).arrange(
            DOWN, buff=0.25).move_to([0, 1.3, 0])
        self.say("放到 Omni 的语言模型上：Transformer 层压成 NF4，底座从 15.2 GB 降到约 5.5 GB。", FadeIn(om, lag_ratio=0.3),
                 run_time=1.2, extra=0.3)
        mw = T("合并 LoRA：合到 16 位的底座上；直接并进 4 bit 权重，会有舍入误差", 26, RED).move_to([0, -0.8, 0])
        self.say("还要注意：合并 LoRA 时，最好合到 16 位的底座上；直接并进 4 bit 的权重，会带来舍入误差。", FadeIn(mw),
                 run_time=0.9)
        self.card("要点回顾：QLoRA 是 NF4 底座加双重量化加分页优化器，LoRA 本身仍是 BF16。",
                  "要点回顾", [("NF4：按正态分位数放 16 个格子，每 64 个一块", INK),
                                 ("双重量化：absmax 再量化，0.5 → 0.127 bit", OC),
                                 ("分页优化器：显存不够时状态挪到 CPU", INK),
                                 ("底座只存 4 bit，计算时反量化成 BF16", VC)])

    # ------------------------------------------------------------ 8
    def sec_omni(self):
        self.section("微调 Omni：冻住什么，LoRA 挂在哪", "8")
        vit = box(2.8, 1.0, color=QC, label="视觉编码器 32 层", size=26).move_to([-5.1, 1.9, 0])
        aud = box(2.8, 1.0, color=CYAN, label="音频编码器 32 层", size=26).move_to([-5.1, -0.5, 0])
        pv = box(1.3, 0.8, color=PURPLE, label="投影", size=26).move_to([-2.55, 1.9, 0])
        pa = box(1.3, 0.8, color=PURPLE, label="投影", size=26).move_to([-2.55, -0.5, 0])
        llm = box(3.2, 3.4, color=OC, label="语言模型 28 层", size=28).move_to([0.25, 0.7, 0])
        tk = box(2.6, 1.0, color=SC, label="Talker 24 层", size=26).move_to([4.6, 1.9, 0])
        vc = box(2.6, 1.0, color=SC, label="声码器", size=26).move_to([4.6, -0.5, 0])
        th = DashedVMobject(SurroundingRectangle(VGroup(vit, aud, pv, pa, llm), color=INK2, buff=0.15), num_dashes=70)
        thl = T("Thinker：理解", 26, INK2).next_to(th, DOWN, buff=0.12).align_to(th, LEFT)
        tl = T("Talker：说话", 26, SC).next_to(vc, DOWN, buff=0.3)
        ar = VGroup(arrow(vit.get_right(), pv.get_left()), arrow(aud.get_right(), pa.get_left()),
                    arrow(pv.get_right(), llm.get_left() + UP * 1.2), arrow(pa.get_right(), llm.get_left() + DOWN * 1.2),
                    arrow(llm.get_right() + UP * 1.2, tk.get_left()), arrow(tk.get_bottom(), vc.get_top()))
        self.say("最后落到 Omni。以 Qwen2.5-Omni-7B 为例，先看它由哪几块组成。", FadeIn(VGroup(vit, aud, llm, tk, vc)),
                 run_time=1.2)
        d3584 = T("3584 维", 26, PURPLE).move_to([-2.55, 0.7, 0])
        self.say("Thinker 负责理解：视觉和音频编码器各 32 层，各接一个投影层，把特征变成 3584 维。",
                 seq(FadeIn(VGroup(pv, pa)), GrowArrow(ar[0]), GrowArrow(ar[1]), FadeIn(d3584)), run_time=1.6)
        self.say("投影后的特征和文字 token 排在一起，送进 28 层的语言模型。",
                 seq(GrowArrow(ar[2]), GrowArrow(ar[3]), Create(th), FadeIn(thl)), run_time=1.6)
        self.say("Talker 负责说话：一个 24 层的小模型，再加一个把语音 token 变成波形的声码器。",
                 seq(GrowArrow(ar[4]), GrowArrow(ar[5]), FadeIn(tl)), run_time=1.4)
        frz = VGroup(*[lock(s=0.9).move_to(b.get_corner(UR) + LEFT * 0.2 + DOWN * 0.05) for b in (vit, aud)])
        self.say("LLaMA-Factory 和 ms-swift 的默认做法：视觉和音频编码器冻住。",
                 seq(AnimationGroup(vit[0].animate.set_fill(opacity=0.05).set_stroke(opacity=0.5),
                                    aud[0].animate.set_fill(opacity=0.05).set_stroke(opacity=0.5)), FadeIn(frz)),
                 run_time=1.2)
        frz2 = VGroup(*[lock(s=0.7).move_to(b.get_top() + DOWN * 0.02 + UP * 0.2) for b in (pv, pa)])
        self.say("投影层默认也冻住。", seq(AnimationGroup(pv[0].animate.set_fill(opacity=0.05), pa[0].animate.set_fill(opacity=0.05)),
                                     FadeIn(frz2)), run_time=0.9)
        lora_tags = VGroup(*[box(0.85, 0.5, color=VC, label=t, size=22) for t in ("q", "k", "v", "o", "gate", "up", "down")])
        lora_tags.arrange_in_grid(3, 3, buff=0.1).move_to(llm.get_center() + DOWN * 0.45)
        self.say("LoRA 挂在语言模型的全部线性层上：注意力的 q、k、v、o，加上 MLP 的 gate、up、down。",
                 seq(llm[1].animate.shift(UP * 0.95), FadeIn(lora_tags, lag_ratio=0.15)), run_time=1.6)
        frz3 = VGroup(*[lock(s=0.9).move_to(b.get_corner(UR) + LEFT * 0.2 + DOWN * 0.05) for b in (tk, vc)])
        self.say("用 ms-swift 训练 Omni 时，Talker 和声码器不参与训练。",
                 seq(AnimationGroup(tk[0].animate.set_fill(opacity=0.05).set_stroke(opacity=0.5),
                                    vc[0].animate.set_fill(opacity=0.05).set_stroke(opacity=0.5)), FadeIn(frz3)),
                 run_time=1.0)
        why = T("编码器早已预训练好：冻住更省显存，也不容易把感知能力改坏", 26, INK).move_to([0, -2.2, 0])
        if why.width > 12.6:
            why.scale_to_fit_width(12.6)
        self.say("为什么冻编码器？它们已经在大量图像和音频上训好，冻住更省显存，也不容易把感知能力改坏。", FadeIn(why),
                 run_time=0.9, extra=0.3)
        self.wipe()

        o1 = VGroup(T("图像和预训练差得远（比如全是界面截图）", 26, INK),
                    T("ms-swift：freeze_aligner=False 放开投影层；freeze_vit=False 给编码器也挂 LoRA", 24, OC)).arrange(
            DOWN, buff=0.2, aligned_edge=LEFT)
        o2 = VGroup(T("加了新的特殊 token", 26, INK),
                    T("PEFT：modules_to_save 让词嵌入和输出层也参与训练", 24, OC),
                    T("all-linear 不包括输出层，要单独加", 24, OC)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        oo = VGroup(o1, o2).arrange(DOWN, buff=0.6, aligned_edge=LEFT).move_to([0, 0.5, 0])
        self.say("如果你的图像和预训练差得很远，比如全是界面截图，可以放开投影层，或者给视觉编码器也挂 LoRA。",
                 FadeIn(o1, lag_ratio=0.3), run_time=1.2)
        self.say("如果加了新的特殊 token，记得让词嵌入和输出层也参与训练，在 PEFT 里用 modules_to_save。",
                 FadeIn(o2, lag_ratio=0.3), run_time=1.2, extra=0.3)
        self.wipe()

        # parameter table
        names = ["q", "k", "v", "o", "gate", "up", "down"]
        hdr = VGroup(T("线性层", 24, INK2), T("形状（入 × 出）", 24, INK2), T("r = 16 的 LoRA 参数", 24, INK2))
        rows = [hdr]
        for n_, i, o in SHAPES:
            rows.append(VGroup(M(n_, 24, OC), M(f"{i} × {o}", 24, INK), M(f"16 × ({i} + {o}) = {PER_MOD[n_]:,}", 24, VC)))
        tbl = VGroup(*rows)
        xs = [-4.8, -2.0, 2.4]
        for j, r in enumerate(tbl):
            y = 2.55 - j * 0.48
            for c, x in zip(r, xs):
                c.move_to([x, y, 0])
        self.say("算一下 r 等于 16 时，语言模型每一层的 LoRA 参数。", FadeIn(tbl, lag_ratio=0.1), run_time=2.0)
        sm = VGroup(M(f"每层 {PER_LAYER:,}  ×  28 层  =  {LORA_N:,}", 28, OC),
                    T(f"约 4037 万，只占语言模型 76 亿参数的 {LORA_N / N_LLM * 100:.2f}%", 26, VC)).arrange(DOWN, buff=0.2)
        sm.move_to([0, -1.55, 0])
        self.say("每层约 144 万，28 层约 4037 万，只占语言模型 76 亿参数的 0.53%。", FadeIn(sm, lag_ratio=0.3), run_time=1.2,
                 extra=0.4)
        self.wipe()
        rc = VGroup(T("一个起步配置", 30, OC, weight=BOLD),
                    T("视觉、音频编码器和投影层：冻住", 26, INK),
                    T("语言模型：target_modules = all-linear", 26, INK),
                    M("r = 16，α = 32", 28, SCL),
                    T("学习率参考 QLoRA：7B、13B 用 2e-4", 26, INK),
                    T("显存紧就换 QLoRA：底座 4 bit，LoRA 不变", 26, KC)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        rc.move_to([0, 0.3, 0])
        self.say("一个起步配置：编码器和投影层冻住，语言模型 all-linear，r 等于 16，α 等于 32。", FadeIn(rc[:4], lag_ratio=0.2),
                 run_time=1.4)
        self.say("学习率可以参考 QLoRA：7B 和 13B 用的是 2e-4；显存紧，就换成 QLoRA。", FadeIn(rc[4:], lag_ratio=0.3),
                 run_time=1.0, extra=0.3)
        self.card("常见误解：LoRA 只能挂在注意力上。原论文只研究了注意力，QLoRA 发现要挂满线性层才追得上全量。",
                  "常见误解", [("误解：LoRA 只挂 q、v 就够了", RED),
                               ("原论文只研究了注意力层，主实验挂在 Wq、Wv 上", INK),
                               ("QLoRA：挂满所有线性层，才追得上全量微调", VC)], color=RED)
