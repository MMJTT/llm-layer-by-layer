import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math
from PIL import Image

# ================================================================ SmolVLM-256M-Instruct, numbers as the tutorial prints them
RAW_W, RAW_H = 5712, 4284
PIX0 = (51, 18, 1)                       # top-left pixel of the original photo
IMG = 512
P = 16
G = IMG // P                             # 32 patches per side
NP = G * G                               # 1024
PATCH_DIM = P * P * 3                    # 768
D_VIT = 768
VIT_LAYERS, VIT_HEADS = 12, 12
HEAD_DIM = D_VIT // VIT_HEADS            # 64
MLP_HID = 3072
S = 4                                    # pixel-shuffle scale
N_IMG_TOK = NP // (S * S)                # 64
D_SHUF = S * S * D_VIT                   # 12288
D_LLM = 576
LLM_LAYERS, LLM_HEADS, LLM_KV = 30, 9, 3
LLM_HD = D_LLM // LLM_HEADS              # 64
VOCAB = 49280
SEQ = 79
N_TEXT = SEQ - N_IMG_TOK                 # 15
COS_WORD = 0.168                         # mean best cosine of an image token to any word embedding
TOP5 = [("An", 0.58), ("In", 0.14), ("A", 0.12), ("This", 0.07), ("The", 0.04)]
ANSWER = "An overhead shot shows a bowl of food, likely a seafood dish".split(" ")
PM = {"vit": 86.4, "conn": 7.1, "llm": 134.6}   # M params as printed

assert PATCH_DIM == 768 and NP == 1024 and D_SHUF == 12288 and N_TEXT == 15 and HEAD_DIM == 64 and LLM_HD == 64

# ---- preprocessing
NORM = [(p / 255, (p / 255 - 0.5) / 0.5) for p in PIX0]
assert [f"{a:.3f}" for a, _ in NORM] == ["0.200", "0.071", "0.004"]
assert [f"{b:.3f}" for _, b in NORM] == ["-0.600", "-0.859", "-0.992"]
N_PIXVALS = 3 * IMG * IMG
assert N_PIXVALS == 786432
SX, SY = RAW_W / IMG, RAW_H / IMG
assert f"{SX:.1f}" == "11.2" and f"{SY:.1f}" == "8.4" and RAW_W * 3 == RAW_H * 4

# ---- patches & patch embedding
PR, PC = 16, 16
EGG_IDX = PR * G + PC
assert EGG_IDX == 528
CONV_W = D_VIT * 3 * P * P
CONV_PARAMS = CONV_W + D_VIT
assert CONV_W == 589824 and CONV_PARAMS == 590592 and D_VIT * PATCH_DIM == CONV_W
TOY_PATCH = [0.9, 0.8, 0.7, 0.9]
TOY_KA = [0.5, 0.5, 0.5, 0.5]
TOY_KB = [1, -1, 1, -1]
TOY_A = sum(a * b for a, b in zip(TOY_PATCH, TOY_KA))
TOY_B = sum(a * b for a, b in zip(TOY_PATCH, TOY_KB))
assert f"{TOY_A:.2f}" == "1.65" and f"{TOY_B:.2f}" == "-0.10"
POS_PARAMS = NP * D_VIT
assert POS_PARAMS == 786432

# ---- ViT
ATT_L = 4 * (D_VIT * D_VIT + D_VIT)
MLP_L = D_VIT * MLP_HID + MLP_HID + MLP_HID * D_VIT + D_VIT
LN_L = 2 * 2 * D_VIT
LAYER_P = ATT_L + MLP_L + LN_L
VIT_TOTAL = VIT_LAYERS * LAYER_P + CONV_PARAMS + POS_PARAMS + 2 * D_VIT
assert round(ATT_L / 1e4) == 236 and round(MLP_L / 1e4) == 472 and round(LAYER_P / 1e4) == 709
assert round(VIT_LAYERS * LAYER_P / 1e4) == 8505 and round((CONV_PARAMS + POS_PARAMS) / 1e4) == 138
assert round(VIT_TOTAL / 1e4) == 8643 and f"{VIT_TOTAL / 1e6:.1f}" == f"{PM['vit']}"
SCORES_HEAD = NP * NP
SCORES_ALL = SCORES_HEAD * VIT_HEADS * VIT_LAYERS
assert SCORES_HEAD == 1048576 and f"{SCORES_ALL / 1e8:.2f}" == "1.51"
CLIP_G = 336 // 14
assert CLIP_G == 24 and CLIP_G ** 2 + 1 == 577 and CLIP_G ** 2 == 576


# ---- connector
def shuffle_ids(g=G, s=S):
    ids = np.arange(g * g).reshape(g // s, s, g // s, s).transpose(0, 2, 1, 3)
    return ids.reshape((g // s) ** 2, s * s)          # [64, 16]: token t is made of these patches, in this order


OWN = shuffle_ids()
assert list(OWN[0]) == [0, 1, 2, 3, 32, 33, 34, 35, 64, 65, 66, 67, 96, 97, 98, 99]
EGG_TOK = int(np.where(OWN == EGG_IDX)[0][0]); EGG_SLOT = int(np.where(OWN == EGG_IDX)[1][0])
assert EGG_TOK == 36 and EGG_SLOT == 0 and (EGG_SLOT + 1) * D_VIT - 1 == 767
PROJ = D_SHUF * D_LLM
assert PROJ == 7077888 and f"{PROJ / 1e6:.1f}" == f"{PM['conn']}" and round(PROJ / 1e4) == 708
SEQ_NOSHUF = NP + N_TEXT
ATT_RATIO_NOSHUF = (SEQ_NOSHUF / SEQ) ** 2
assert SEQ_NOSHUF == 1039 and round(ATT_RATIO_NOSHUF) == 173
assert NP // N_IMG_TOK == 16

# ---- splice & decode
LMHEAD = D_LLM * VOCAB
assert f"{LMHEAD / 1e6:.1f}" == "28.4"
assert abs(sum(p for _, p in TOP5) - 0.95) < 1e-9
KV_TOK = LLM_LAYERS * 2 * LLM_KV * LLM_HD      # numbers cached per token
assert KV_TOK == 11520

# ---- training
TOT_M = PM["vit"] + PM["conn"] + PM["llm"]
assert f"{TOT_M:.1f}" == "228.1"
ST1 = PM["conn"] / TOT_M
ST2 = (PM["conn"] + PM["llm"]) / TOT_M
assert f"{ST1 * 100:.1f}" == "3.1" and f"{ST2 * 100:.0f}" == "62" and f"{PM['conn'] + PM['llm']:.1f}" == "141.7"
LOSS_AN = -math.log(0.58)
assert f"{LOSS_AN:.2f}" == "0.54"
LLAVA_PT, LLAVA_IT = 558, 665               # LLaVA-1.5 data, thousands of samples

# ---- tiling
LONG = 2048
TW, TH = LONG, round(RAW_H * LONG / RAW_W)
assert (TW, TH) == (2048, 1536)
TCOLS, TROWS = TW // IMG, TH // IMG
TILES = TCOLS * TROWS
assert (TCOLS, TROWS, TILES) == (4, 3, 12)
N_SPLIT_TOK = (TILES + 1) * N_IMG_TOK
SEQ_SPLIT = 874
assert N_SPLIT_TOK == 832 and SEQ_SPLIT - N_SPLIT_TOK == 42
SEQ_R = SEQ_SPLIT / SEQ
ATT_R = SEQ_R ** 2
assert round(SEQ_R) == 11 and round(ATT_R) == 122
assert SEQ * SEQ == 6241 and SEQ_SPLIT * SEQ_SPLIT == 763876
VIT_PATCH_SPLIT = (TILES + 1) * NP
assert VIT_PATCH_SPLIT == 13312
MIB = 2 ** 20
KV_SHORT = SEQ * KV_TOK * 2 / MIB
KV_SPLIT = SEQ_SPLIT * KV_TOK * 2 / MIB
assert f"{KV_SHORT:.2f}" == "1.74" and f"{KV_SPLIT:.1f}" == "19.2"
QW = [(448, 448), (1344, 1008)]
QW_TOK = [(h // 28) * (w // 28) for h, w in QW]
assert QW_TOK == [256, 1728] and all(h % 28 == 0 and w % 28 == 0 for h, w in QW)
assert (448 // 28, 1344 // 28, 1008 // 28) == (16, 48, 36) and 14 * 2 == 28

# ================================================================ pictures from the tutorial (plot areas only)
IMGDIR = "img/"
_fig = Image.open(IMGDIR + "s08_0.webp").convert("RGB")
PHOTO = _fig.crop((12, 36, 436, 354))                     # 4:3, same aspect as 5712×4284
SQUARE = PHOTO.resize((IMG, IMG), Image.LANCZOS)
SQ = np.asarray(SQUARE)
PATCH_PIX = SQ[PR * P:(PR + 1) * P, PC * P:(PC + 1) * P]
_pca = Image.open(IMGDIR + "s22_0.webp").convert("RGB")
_XS = [(10, 209), (248, 446), (484, 683), (722, 920), (959, 1157), (1196, 1394), (1432, 1632)]
_YS = [(106, 304), (383, 581)]


def _panel(row, col):
    (x0, x1), (y0, y1) = _XS[col], _YS[row]
    return _pca.crop((x0 + 3, y0 + 3, x1 - 3, y1 - 3))


PCA_L = {0: _panel(0, 1), 3: _panel(0, 4), 7: _panel(1, 1), 12: _panel(1, 6)}
POSSIM = Image.open(IMGDIR + "s18_0.webp").convert("RGB").crop((488, 97, 681, 290))
TOK8 = Image.open(IMGDIR + "s31_0.webp").convert("RGB").crop((1011, 39, 1406, 434))


def img_mob(arr, h=None, w=None, nearest=False):
    m = ImageMobject(np.asarray(arr))
    if nearest:
        m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    if h is not None:
        m.stretch_to_fit_height(h)
    if w is not None:
        m.stretch_to_fit_width(w)
    return m


# ================================================================ drawing helpers
def n2(x, nd=2):
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


def lab(text, size=24, color=INK, **kw):
    return T(text, size=size, color=color, **kw)


def chip(text, color=QC, size=22, mono=True, pad=0.22, h=0.56, fo=0.16):
    t = (M if mono else T)(text, size, INK)
    r = RoundedRectangle(corner_radius=0.08, width=t.width + 2 * pad, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    t.move_to(r)
    return VGroup(r, t)


def mbox(label, w, h, color, size=24, fill=0.18, mono=False):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fill)
    t = (M if mono else T)(label, size=size, color=INK)
    assert t.width <= w * 0.94, label
    return VGroup(r, t.move_to(r))


def tensor_block(w, h, color, label, size=22):
    r = Rectangle(width=w, height=h, stroke_color=color, stroke_width=2, fill_color=color, fill_opacity=0.22)
    t = M(label, size, INK).next_to(r, DOWN, buff=0.12)
    return VGroup(r, t)


def grid_lines(x0, y0, side, n, color=WHITE, sw=0.8, op=0.55):
    g = VGroup()
    step = side / n
    for i in range(n + 1):
        g.add(Line([x0 + i * step, y0, 0], [x0 + i * step, y0 - side, 0], stroke_width=sw, color=color, stroke_opacity=op))
        g.add(Line([x0, y0 - i * step, 0], [x0 + side, y0 - i * step, 0], stroke_width=sw, color=color, stroke_opacity=op))
    return g


def tint(c, t):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), t)


def hbar(w, color, h=0.42, op=0.85):
    return Rectangle(width=max(0.04, w), height=h, stroke_width=0, fill_color=color, fill_opacity=op)


def card(head, lines, color, size=26, width=12.0):
    h = T(head, size=26, color=color, weight=BOLD)
    body = [T(l, size=size, color=c) for l, c in lines]
    g = VGroup(h, *body).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
    if g.width > width:
        assert width / g.width >= 22 / size, head
        g.scale_to_fit_width(width)
    fr = SurroundingRectangle(g, color=color, buff=0.3, corner_radius=0.12, stroke_width=2.5)
    fr.set_fill(PANEL, opacity=0.97)
    return VGroup(fr, g)


def misc(wrong, rights):
    return card("常见误解", [("✗  " + wrong, INK)] + [(("✓  " if i == 0 else "    ") + r, VC) for i, r in enumerate(rights)], RED)


def interview(*lines):
    return card("面试这样答", [(l, INK) for l in lines], OC)


GROUP_COLS = [QC, KC, VC, SC, OC, CYAN, PURPLE, LIME]


class VLMVideo(Explainer):
    VIDEO_NAME = "vlm"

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

    def show_card(self, text, cd, extra=1.5):
        self.say(text, FadeIn(cd, shift=UP * 0.15), run_time=0.8, extra=extra)

    def construct(self):
        only = os.environ.get("VLM_ONLY")          # draft helper: VLM_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("VLM：一张图怎么变成一句话",
                            "预处理 · Patch Embedding · ViT · 连接器 · 拼接 · 训练 · 切图")
        secs = [self.s_pre, self.s_patch, self.s_vit, self.s_conn, self.s_splice, self.s_train, self.s_tile]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "512×512 → 1024 个 16×16 patch，每块 768 个数",
            "Patch Embedding 就是一个线性层，位置编码可学习",
            "Pixel Shuffle 合 16 块，再学一个 12288 → 576 投影",
            "64 个图片 token 覆盖占位符，按普通 token 读",
            "先只训连接器对齐，再放开 LLM；loss 只算回答",
            "切图 832 个视觉 token：序列 ×11，注意力 ×122",
        ])

    # ================================================================ 1
    def s_pre(self):
        self.section("预处理：缩放与归一化", "1")
        CX, CY = -3.5, 0.15
        w, h = 5.0, 3.75
        photo = img_mob(PHOTO, h=h, w=w).move_to([CX, CY, 0])
        cap0 = M(f"原图 {RAW_W} × {RAW_H} × 3", 24, INK).next_to(photo, UP, buff=0.15)
        self.say(f"起点：一张 {RAW_W}×{RAW_H} 的照片，每个像素 3 个 0~255 的整数。",
                 FadeIn(photo), FadeIn(cap0), run_time=0.8)
        corner = Square(0.3, color=YELLOW, stroke_width=3).move_to(photo.get_corner(UL) + np.array([0.15, -0.15, 0]))
        px = VGroup(*[cell(str(v), 0.9, 0.56, fill=tint(c, 0.5), stroke=c, size=24) for v, c in zip(PIX0, (RED, VC, QC))]
                    ).arrange(RIGHT, buff=0.1)
        pxl = lab("左上角像素（R, G, B）", 24, INK).next_to(px, UP, buff=0.18)
        pxg = VGroup(pxl, px).move_to([3.4, 1.8, 0])
        self.say("比如左上角这个像素是 (51, 18, 1)。",
                 Create(corner), FadeIn(pxg, shift=LEFT * 0.2), run_time=0.9)

        sq = 3.9
        square = img_mob(SQUARE, h=sq, w=sq).move_to([CX, CY - 0.05, 0])
        cap1 = M("512 × 512", 24, INK).next_to(square, UP, buff=0.12)
        sc = VGroup(lab(f"宽 {RAW_W} → 512：缩 {SX:.1f} 倍", 24, INK),
                    lab(f"高 {RAW_H} → 512：缩 {SY:.1f} 倍", 24, INK),
                    lab("4 : 3 被拉成 1 : 1，图被压扁", 24, OC),
                    lab("编码器训练时就是 512，位置表只有 1024 格", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        sc.move_to([3.2, -0.2, 0])
        self.sayq("第一步：直接拉伸到 512×512，不保长宽比，图被压扁。",
                  ([FadeOut(corner), FadeOut(photo), FadeIn(square), ReplacementTransform(cap0, cap1)], 1.0),
                  ([FadeIn(sc[:3], shift=UP * 0.15)], 0.6), ([FadeIn(sc[3], shift=UP * 0.1)], 0.5), extra=1.0)
        self.play_more(FadeOut(VGroup(pxg, sc)), run_time=0.4)

        # ---- normalisation table
        xs = [0.2, 1.5, 3.05, 5.2]
        hd = VGroup(*[lab(t, 24, QC).move_to([x, 2.25, 0]) for t, x in zip(["通道", "原值", "÷ 255", "(x − 0.5) / 0.5"], xs)])
        rows = []
        for k, (ch, c) in enumerate(zip("RGB", (RED, VC, QC))):
            y = 1.5 - 0.65 * k
            a, b = NORM[k]
            rows.append([M(ch, 26, c).move_to([xs[0], y, 0]), M(str(PIX0[k]), 26, INK).move_to([xs[1], y, 0]),
                         M(n2(a, 3), 26, INK).move_to([xs[2], y, 0]), M(n2(b, 3), 26, OC).move_to([xs[3], y, 0])])
        self.say("第二步 rescale：除以 255，0~255 变成 0~1。",
                 FadeIn(hd), *[FadeIn(m) for r in rows for m in r[:3]], run_time=1.0)
        rng_l = lab("0 → −1     255 → +1     和训练时一致", 24, INK).move_to([2.7, -0.55, 0])
        self.say("第三步 normalize：(x − 0.5)/0.5，51 变成 −0.600。",
                 *[FadeIn(r[3], shift=LEFT * 0.15) for r in rows], FadeIn(rng_l), run_time=0.9, extra=1.0)
        ten = VGroup(M("张量 [3, 512, 512]", 26, OC), lab(f"共 {N_PIXVALS:,} 个数", 26, OC)).arrange(DOWN, buff=0.18)
        ten.move_to([2.7, -1.6, 0])
        self.say("得到 3 张 512×512 的数字矩阵，共 786,432 个数。",
                 FadeIn(ten, shift=UP * 0.1), run_time=0.8)
        self.wipe()
        self.show_card("面试先把预处理说全。", interview(
            "resize 到固定 512×512（SmolVLM 直接拉伸，不保比例）",
            "rescale ÷255，再 normalize (x − 0.5)/0.5 → [−1, 1]",
            "必须和训练时一致，否则输入分布就变了"), extra=2.5)

    # ================================================================ 2
    def s_patch(self):
        self.section("切 patch 与 Patch Embedding", "2")
        side = 4.4
        CX, CY = -3.7, 0.2
        square = img_mob(SQUARE, h=side, w=side).move_to([CX, CY, 0])
        x0, y0 = square.get_left()[0], square.get_top()[1]
        lines = grid_lines(x0, y0, side, G)
        RX = 3.2
        cnt = VGroup(M("patch 16 × 16", 26, INK),
                     M("512 / 16 = 32", 26, INK),
                     M("32 × 32 = 1024 个", 26, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([RX, 1.5, 0])
        self.say("按 16×16 切块：每边 32 块，共 1024 个 patch。",
                 FadeIn(square), Create(lines, lag_ratio=0.02), FadeIn(cnt, shift=UP * 0.2), run_time=1.6)
        ps = side / G
        hl = Square(ps, color=YELLOW, stroke_width=3).move_to([x0 + (PC + 0.5) * ps, y0 - (PR + 0.5) * ps, 0])
        idx = VGroup(lab("蛋上这一块：第 16 行、第 16 列", 24, INK),
                     M("序号 16 × 32 + 16 = 528", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([RX, -0.5, 0])
        self.say("蛋上这块在第 16 行第 16 列，按行展平排第 528 个。",
                 Create(hl), FadeIn(idx, shift=UP * 0.15), run_time=1.0)
        big = img_mob(PATCH_PIX, h=1.6, w=1.6, nearest=True).move_to([0.4, 1.2, 0])
        bigf = SurroundingRectangle(big, color=YELLOW, buff=0, stroke_width=3)
        zoom_l = DashedLine(hl.get_right(), bigf.get_left(), color=YELLOW, stroke_width=2)
        strip = VGroup(*[Rectangle(width=0.95, height=0.46, stroke_width=0, fill_color=c, fill_opacity=0.85)
                         for c in (RED, VC, QC)]).arrange(RIGHT, buff=0.05).move_to([0.4, -0.75, 0])
        sl = VGroup(*[M(f"{ch} 256", 22, BG).move_to(r) for ch, r in zip("RGB", strip)])
        st = M("16 × 16 × 3 = 768 个数", 24, INK).next_to(strip, DOWN, buff=0.2).align_to(strip, LEFT)
        assert all(t.width < r.width for t, r in zip(sl, strip))
        ar = arrow(bigf.get_bottom(), strip.get_top(), color=INK2)
        self.say("每块 16×16×3 = 768 个数，拉平成一个 768 维向量。",
                 FadeOut(cnt), idx.animate.move_to([4.35, 1.6, 0]), Create(zoom_l), FadeIn(big), Create(bigf),
                 GrowArrow(ar), FadeIn(strip), FadeIn(sl), FadeIn(st), run_time=1.4)
        self.wipe()

        # ---- conv = template matching
        conv = chip("Conv2d(3 → 768, kernel 16, stride 16)", QC, size=24, h=0.7).move_to([0, 2.4, 0])
        cw = lab("768 个卷积核，每个 3×16×16，和一个 patch 一样大", 24, INK).next_to(conv, DOWN, buff=0.22)
        self.say("Patch Embedding 是卷积：768 个核，每个和 patch 一样大。",
                 FadeIn(conv, shift=UP * 0.2), FadeIn(cw), run_time=1.0)
        toy = lab("玩具：2×2 单通道", 24, OC).move_to([-4.6, 1.05, 0])
        pt = VGroup(*[cell(n2(v, 1), 0.7, 0.55, fill=tint(XC, 0.35), stroke=XC, size=22) for v in TOY_PATCH])
        pg = VGroup(VGroup(pt[0], pt[1]).arrange(RIGHT, buff=0.06), VGroup(pt[2], pt[3]).arrange(RIGHT, buff=0.06)).arrange(DOWN, buff=0.06)
        pg.move_to([-4.6, -0.45, 0])
        pl = lab("patch（亮的蛋白）", 24, INK).next_to(pg, DOWN, buff=0.2)

        def k2(vals, color):
            cs = [cell(n2(v, 1) if isinstance(v, float) else n2(v, 0), 0.7, 0.55, fill=tint(color, 0.35), stroke=color, size=22)
                  for v in vals]
            return VGroup(VGroup(cs[0], cs[1]).arrange(RIGHT, buff=0.06), VGroup(cs[2], cs[3]).arrange(RIGHT, buff=0.06)).arrange(DOWN, buff=0.06)
        ka = k2(TOY_KA, QC).move_to([-1.3, 0.2, 0])
        kb = k2(TOY_KB, KC).move_to([-1.3, -1.6, 0])
        kal = lab("亮度模板", 24, QC).next_to(ka, UP, buff=0.15)
        kbl = lab("竖边模板", 24, KC).next_to(kb, UP, buff=0.15)
        ra = lab(f"逐项相乘再相加 = {n2(TOY_A)}", 26, QC).next_to(ka, RIGHT, buff=0.5)
        rb = lab(f"逐项相乘再相加 = {n2(TOY_B)}", 26, KC).next_to(kb, RIGHT, buff=0.5)
        self.sayq("核和 patch 逐项相乘再相加：亮度模板得 1.65。",
                  ([FadeIn(toy), FadeIn(pg), FadeIn(pl)], 0.6),
                  ([FadeIn(ka), FadeIn(kal), FadeIn(ra, shift=LEFT * 0.15)], 0.8), extra=1.0)
        self.sayq("竖边模板得 −0.10。768 个核，就给出 768 个数。",
                  ([FadeIn(kb), FadeIn(kbl), FadeIn(rb, shift=LEFT * 0.15)], 0.8), extra=0.5)
        self.wipe()

        y = -0.2
        A = tensor_block(1.6, 2.0, XC, "[1024, 768]")
        Wm = tensor_block(1.6, 1.6, QC, "Wᵀ [768, 768]")
        Bv = tensor_block(1.6, 0.18, QC, "b [768]")
        R = tensor_block(1.6, 2.0, VC, "[1024, 768]")
        A.move_to([-5.0, y, 0]); Wm.move_to([-2.4, y, 0]); Bv.move_to([0.0, y + 0.5, 0]); R.move_to([2.6, y, 0])
        ops = VGroup(M("×", 32, INK).move_to([-3.7, y + 0.1, 0]), M("+", 32, INK).move_to([-1.2, y + 0.1, 0]),
                     M("=", 32, INK).move_to([1.3, y + 0.1, 0]))
        alab = lab("1024 个拉平的 patch", 22, INK).next_to(A[0], UP, buff=0.12)
        top = lab("步长 = 核宽 → 块不重叠 → 卷积 = 拉平后乘同一个矩阵", 26, INK).move_to([0, 2.35, 0])
        prm = lab(f"参数：768 × 768 + 768 = {CONV_PARAMS:,}", 26, OC).move_to([0, -2.1, 0])
        self.sayq("块不重叠，卷积就是拉平后乘同一个矩阵：一个 59 万参数的线性层。",
                  ([FadeIn(top), FadeIn(A), FadeIn(alab), FadeIn(Wm), FadeIn(Bv), FadeIn(ops), FadeIn(R)], 1.2),
                  ([FadeIn(prm, shift=UP * 0.1)], 0.5), extra=1.0)
        self.wipe()

        # ---- position embedding
        cols = [QC, KC, VC, SC, OC, CYAN]
        perm = [3, 0, 5, 1, 4, 2]
        r1 = VGroup(*[mbox(str(i + 1), 0.7, 0.7, c, size=26, fill=0.45, mono=True) for i, c in enumerate(cols)]).arrange(RIGHT, buff=0.12)
        r2 = VGroup(*[mbox(str(perm[i] + 1), 0.7, 0.7, cols[perm[i]], size=26, fill=0.45, mono=True) for i in range(6)]).arrange(RIGHT, buff=0.12)
        r1.move_to([-3.4, 1.6, 0]); r2.move_to([-3.4, -0.2, 0])
        l1 = lab("原顺序", 24, INK).next_to(r1, UP, buff=0.15)
        l2 = lab("打乱顺序", 24, INK).next_to(r2, UP, buff=0.15)
        res = lab("注意力输出：同一组向量，只是跟着换位", 24, RED).move_to([-3.4, -1.3, 0])
        self.sayq("但注意力不管顺序：patch 打乱，输出也只是跟着打乱。",
                  ([FadeIn(r1), FadeIn(l1)], 0.6),
                  ([TransformFromCopy(r1, r2, path_arc=0.6), FadeIn(l2)], 0.9),
                  ([FadeIn(res, shift=UP * 0.1)], 0.5), extra=0.5)
        frm = lab("输入 = patch 向量 + pos[序号]", 26, OC).move_to([-3.4, -2.1, 0])
        ptab = tensor_block(2.0, 2.4, OC, "[1024, 768]").move_to([3.5, 0.3, 0])
        ptl = lab("位置编码表（可学习）", 24, OC).next_to(ptab[0], UP, buff=0.18)
        self.say("所以每个位置配一个可学习的 768 维向量，蛋那块加第 528 行。",
                 FadeIn(frm, shift=UP * 0.1), FadeIn(ptab), FadeIn(ptl), run_time=0.9, extra=0.5)
        pimg = img_mob(POSSIM, h=3.0, w=3.0).move_to([3.5, 0.15, 0])
        pcap = lab("位置 528 和其他位置的相似度", 24, INK).next_to(pimg, UP, buff=0.18)
        self.say("学到的编码呈十字形：同行同列最像，模型自己学会了二维。",
                 FadeOut(ptab), FadeOut(ptl), FadeIn(pimg), FadeIn(pcap), run_time=1.0, extra=1.0)
        self.wipe()
        self.show_card("面试这样答 Patch Embedding。", interview(
            "patch 不重叠，卷积 = 每块拉平后乘同一个矩阵，本质是线性层",
            "512 / 16 = 32，共 1024 个 token，每个 768 维",
            "注意力对顺序不敏感，所以要加位置编码（这里是可学习的）"), extra=2.5)

    # ================================================================ 3
    def s_vit(self):
        self.section("视觉编码器：12 层 ViT", "3")
        y = 1.9
        spec = [("LayerNorm", 1.9, XC), ("多头自注意力", 2.3, QC), ("+", 0.6, INK), ("LayerNorm", 1.9, XC),
                ("MLP 768→3072→768", 3.3, VC), ("+", 0.6, INK)]
        bx = VGroup(*[mbox(t, w, 0.7, c, size=22) for t, w, c in spec]).arrange(RIGHT, buff=0.22).move_to([0, y, 0])
        ars = VGroup(*[arrow(bx[i].get_right(), bx[i + 1].get_left(), color=INK2, buff=0.03, tip=0.12) for i in range(5)])
        rep = lab("× 12 层", 28, OC, weight=BOLD).next_to(bx, DOWN, buff=0.3).align_to(bx, RIGHT)
        self.say("每层：自注意力 + MLP，各配 LayerNorm 和残差，叠 12 层。",
                 LaggedStart(*[FadeIn(b) for b in bx], lag_ratio=0.15), FadeIn(ars), FadeIn(rep), run_time=1.6)
        pr = VGroup(lab(f"注意力 4 × (768×768 + 768) ≈ {round(ATT_L / 1e4)} 万", 24, QC),
                    lab(f"MLP 768×3072 + 3072×768 + 偏置 ≈ {round(MLP_L / 1e4)} 万", 24, VC),
                    lab(f"每层 ≈ {round(LAYER_P / 1e4)} 万（含 LayerNorm）", 24, INK),
                    lab(f"12 层 {round(VIT_LAYERS * LAYER_P / 1e4)} 万 + 嵌入 {round((CONV_PARAMS + POS_PARAMS) / 1e4)} 万 ≈ {PM['vit']}M",
                        26, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([0, -0.6, 0])
        self.sayq("每层约 709 万参数，12 层加嵌入共 8640 万。",
                  ([FadeIn(pr[0]), FadeIn(pr[1])], 0.7), ([FadeIn(pr[2]), FadeIn(pr[3])], 0.7), extra=1.5)
        self.wipe()

        side = 4.2
        CX, CY = -3.7, 0.2
        square = img_mob(SQUARE, h=side, w=side).move_to([CX, CY, 0]).set_opacity(0.55)
        x0, y0 = square.get_left()[0], square.get_top()[1]
        lines = grid_lines(x0, y0, side, G, sw=0.6, op=0.4)
        ps = side / G

        def pc(r, c):
            return np.array([x0 + (c + 0.5) * ps, y0 - (r + 0.5) * ps, 0])
        star = Star(5, outer_radius=0.13, inner_radius=0.055, color=YELLOW, fill_opacity=1).move_to(pc(PR, PC))
        rng = np.random.default_rng(3)
        targets = [(int(a), int(b)) for a, b in rng.integers(0, G, size=(22, 2))]
        rays = VGroup(*[Line(pc(PR, PC), pc(r, c), stroke_width=2, color=YELLOW, stroke_opacity=0.55) for r, c in targets])
        RX = 3.0
        info = VGroup(lab("双向注意力，没有因果掩码", 26, INK, weight=BOLD),
                      M("12 头 × 64 维 = 768", 24, INK),
                      M("每头打分 1024 × 1024", 24, INK),
                      M("= 1,048,576 个分数", 24, SC)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([RX, 1.2, 0])
        self.say("注意力是双向的：每块都看全图 1024 块，没有因果掩码。",
                 FadeIn(square), FadeIn(lines), FadeIn(star), LaggedStart(*[Create(r) for r in rays], lag_ratio=0.05),
                 FadeIn(info[0], shift=UP * 0.2), run_time=1.8)
        tot = lab(f"12 层 × 12 头 ≈ {SCORES_ALL / 1e8:.2f} 亿个分数", 26, SC).next_to(info, DOWN, buff=0.35, aligned_edge=LEFT)
        self.sayq("每头每层 1024×1024 个分数，12 层 12 头共约 1.51 亿。",
                  ([FadeIn(info[1:], shift=UP * 0.15)], 0.8), ([FadeIn(tot, shift=UP * 0.1)], 0.5), extra=0.5)
        self.wipe()

        # ---- PCA strip
        xs = [-4.8, -1.6, 1.6, 4.8]
        ims = Group()
        labs_ = VGroup()
        for (L, im), x in zip(PCA_L.items(), xs):
            m = img_mob(im, h=2.7, w=2.7).move_to([x, 0.55, 0])
            ims.add(m)
            labs_.add(lab("卷积 + 位置编码" if L == 0 else f"第 {L} 层后", 24, INK).next_to(m, UP, buff=0.18))
        expl = lab("PCA 把 768 维压成 3 维当颜色：颜色相近 = 模型认为相似", 24, OC).move_to([0, -1.6, 0])
        self.say("用 PCA 给每层特征染色：进 ViT 前，颜色只跟像素走。",
                 FadeIn(ims[0]), FadeIn(labs_[0]), FadeIn(expl), run_time=1.0, extra=0.5)
        self.say("第 3 层还像原图；到第 7 层，碗、蛋、桌面各成一色。",
                 FadeIn(ims[1]), FadeIn(labs_[1]), FadeIn(ims[2]), FadeIn(labs_[2]), run_time=1.0, extra=1.0)
        self.say("末层又变花：SigLIP 为全局图文匹配训练，偏全局语义。",
                 FadeIn(ims[3]), FadeIn(labs_[3]), run_time=0.9, extra=0.5)
        self.wipe()

        # ---- CLS or not
        c1 = card("SigLIP（SmolVLM）", [("没有 [CLS] token", INK), ("输出 32 × 32 = 1024 个", INK),
                                        ("全部交给连接器", VC)], QC, width=5.6)
        c2 = card("CLIP ViT-L/14，336 输入（LLaVA）", [("24 × 24 + 1 个 [CLS] = 577 个", INK), ("扔掉 [CLS]，只用 576 个 patch", INK),
                                                 ("取倒数第二层的输出", VC)], KC, width=5.6)
        VGroup(c1, c2).arrange(RIGHT, buff=0.45, aligned_edge=UP).move_to([0, 0.6, 0])
        outl = lab("VLM 要 patch 级特征，不要一个池化向量", 26, OC).move_to([0, -1.85, 0])
        self.say("SigLIP 没有 [CLS]：1024 个 patch 输出全部交给连接器。",
                 FadeIn(c1, shift=UP * 0.15), run_time=0.9)
        self.sayq("CLIP 多一个 [CLS]，共 577 个；LLaVA 扔掉它，只用 576 个 patch。",
                  ([FadeIn(c2, shift=UP * 0.15)], 0.9), ([FadeIn(outl, shift=UP * 0.1)], 0.5), extra=1.0)
        self.wipe()
        self.show_card("面试这样答视觉编码器。", interview(
            "ViT 双向注意力，12 层后每个 patch 都带着全图上下文",
            "VLM 取 patch 级输出（SigLIP 1024 个），不是一个 [CLS] 向量",
            "LLaVA 用 CLIP 倒数第二层、去掉 [CLS] 的 576 个 patch"), extra=2.5)

    # ================================================================ 4
    def s_conn(self):
        self.section("连接器：对齐维度、压缩 token", "4")
        b1 = mbox("ViT 输出 [1024, 768]", 4.6, 0.8, QC, size=26).move_to([-3.4, 2.0, 0])
        b2 = mbox("LLM 词向量 576 维", 4.6, 0.8, OC, size=26).move_to([3.4, 2.0, 0])
        neq = M("≠", 40, RED).move_to([0, 2.0, 0])
        self.say("ViT 输出 768 维，LLM 词向量 576 维：对不上。",
                 FadeIn(b1), FadeIn(b2), FadeIn(neq), run_time=0.9)
        sp = lab(f"视觉特征和最近的词向量，余弦相似度平均只有 {COS_WORD}", 26, INK).move_to([0, 0.95, 0])
        self.say("空间也不同：和最近的词向量，余弦平均只有 0.168。",
                 FadeIn(sp, shift=UP * 0.1), run_time=0.8, extra=0.5)
        bw = 9.0
        bar_a = hbar(bw * SEQ / SEQ_NOSHUF, VC).move_to([-4.2, -0.35, 0], aligned_edge=LEFT)
        bar_b = hbar(bw, RED).move_to([-4.2, -1.0, 0], aligned_edge=LEFT)
        la = lab(f"合并后 {SEQ}", 24, VC).next_to(bar_a, RIGHT, buff=0.15)
        lb = lab(f"不合并 1024 + 15 = {SEQ_NOSHUF}", 24, RED).next_to(bar_b, DOWN, buff=0.12).align_to(bar_b, RIGHT)
        sl = lab("序列长度", 24, INK).next_to(bar_a, LEFT, buff=0.2)
        rr = lab(f"注意力分数多 ({SEQ_NOSHUF} / {SEQ})² ≈ {round(ATT_RATIO_NOSHUF)} 倍", 26, RED).move_to([0, -2.15, 0])
        self.sayq("1024 个直接进 LLM：序列 1039，注意力分数多约 173 倍。",
                  ([FadeIn(sl), GrowFromEdge(bar_a, LEFT), FadeIn(la)], 0.6),
                  ([GrowFromEdge(bar_b, LEFT), FadeIn(lb)], 0.7), ([FadeIn(rr, shift=UP * 0.1)], 0.5), extra=1.0)
        self.wipe()

        # ---- pixel shuffle
        cell_s, gap = 0.1, 0.02
        step = cell_s + gap
        gx0, gy0 = -6.3, 1.9
        small = {}
        allsq = VGroup()
        for r in range(G):
            for c in range(G):
                col = GROUP_COLS[((r // S) * 3 + (c // S)) % 8]
                sq = Square(cell_s, stroke_width=0, fill_color=col, fill_opacity=0.85)
                sq.move_to([gx0 + c * step + cell_s / 2, gy0 - r * step - cell_s / 2, 0])
                small.setdefault((r // S, c // S), VGroup()).add(sq)
                allsq.add(sq)
        lab1 = M("[1024, 768]", 24, INK).next_to(allsq, DOWN, buff=0.15)
        big_s, bgap = 0.42, 0.06
        bstep = big_s + bgap
        bx0, by0 = -1.85, 1.9
        bigs = VGroup()
        anims = []
        for (gr, gc), grp in small.items():
            col = GROUP_COLS[(gr * 3 + gc) % 8]
            b = Square(big_s, stroke_width=0, fill_color=col, fill_opacity=0.85)
            b.move_to([bx0 + gc * bstep + big_s / 2, by0 - gr * bstep - big_s / 2, 0])
            bigs.add(b)
            anims.append(ReplacementTransform(grp.copy(), b))
        lab2 = M("[64, 12288]", 24, INK).next_to(bigs, DOWN, buff=0.15)
        self.say("Pixel Shuffle：每 4×4 个相邻 patch 拼成一个，1024 变 64。",
                 FadeIn(allsq), FadeIn(lab1), *anims, FadeIn(lab2), run_time=2.2, extra=0.5)
        RX = 4.4
        hl0 = SurroundingRectangle(small[(0, 0)], color=WHITE, buff=0.03, stroke_width=2)
        hl0b = SurroundingRectangle(bigs[0], color=WHITE, buff=0.03, stroke_width=2)
        t0 = VGroup(lab("token 0 拼的是 patch", 24, INK),
                    M("0–3, 32–35,", 24, INK), M("64–67, 96–99", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([RX, 1.45, 0])
        self.say("token 0 由 patch 0~3、32~35、64~67、96~99 拼成。",
                 Create(hl0), Create(hl0b), FadeIn(t0, shift=UP * 0.1), run_time=1.0, extra=1.0)
        ep = small[(4, 4)]
        hl1 = SurroundingRectangle(ep, color=YELLOW, buff=0.03, stroke_width=2)
        hl1b = SurroundingRectangle(bigs[EGG_TOK], color=YELLOW, buff=0.03, stroke_width=2)
        t1 = VGroup(lab("蛋那块 patch 528", 24, OC), lab("→ token 36 的第 0 段", 24, OC),
                    M("（第 0~767 维）", 22, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([RX, -0.6, 0])
        self.say("蛋那块 patch 528，落在 token 36 的第 0~767 维。",
                 Create(hl1), Create(hl1b), FadeIn(t1, shift=UP * 0.1), run_time=1.0, extra=0.5)
        self.wipe()

        sh = VGroup(M("[1024, 768]", 26, INK),
                    M("view     → [8, 4, 8, 4, 768]", 26, INK),
                    M("permute  → [8, 8, 4, 4, 768]", 26, INK),
                    M("reshape  → [64, 12288]", 26, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([-2.4, 1.3, 0])
        self.sayq("这只是 reshape：16 × 768 = 12288 维，token 少 16 倍，数一个不丢。",
                  ([FadeIn(sh[0]), FadeIn(sh[1])], 0.6), ([FadeIn(sh[2]), FadeIn(sh[3])], 0.6), extra=1.0)
        proj = chip("Linear 12288 → 576", VC, size=26, h=0.72).move_to([-2.4, -0.75, 0])
        pp = lab(f"12288 × 576 = {PROJ:,} 个参数", 24, VC).next_to(proj, DOWN, buff=0.18)
        res = chip("[64, 576]  图片 token", OC, size=24, h=0.66).move_to([-2.4, -2.15, 0])
        a1 = arrow(sh.get_bottom() + DOWN * 0.05, proj.get_top(), color=INK2)
        tok = img_mob(TOK8, h=2.7, w=2.7, nearest=True).move_to([3.8, 0.2, 0])
        tl = lab("64 个视觉 token（8×8）", 24, INK).next_to(tok, UP, buff=0.15)
        self.sayq("再学一个线性层 12288 → 576：708 万参数，投进词向量空间。",
                  ([GrowArrow(a1), FadeIn(proj, shift=UP * 0.2), FadeIn(pp)], 1.0),
                  ([FadeIn(res), FadeIn(tok), FadeIn(tl)], 0.8), extra=1.0)
        self.wipe()

        # ---- connector families
        xs = [-6.2, -1.3, 3.3]
        hd = VGroup(*[lab(t, 24, QC).move_to([x, 2.3, 0], aligned_edge=LEFT) for t, x in zip(["连接器", "代表", "进 LLM 的 token"], xs)])
        rows = [("MLP 投影", "LLaVA-1.5", "576 → 576 不减"),
                ("Q-Former / Resampler", "BLIP-2 / Flamingo", "固定 32 / 64 个"),
                ("合并相邻 token + 投影", "SmolVLM / Qwen2-VL", "÷16 / ÷4")]
        R = []
        for k, (a, b, c) in enumerate(rows):
            yy = 1.45 - 0.85 * k
            R.append(VGroup(lab(a, 26, OC, weight=BOLD).move_to([xs[0], yy, 0], aligned_edge=LEFT),
                            lab(b, 24, INK).move_to([xs[1], yy, 0], aligned_edge=LEFT),
                            lab(c, 24, INK).move_to([xs[2], yy, 0], aligned_edge=LEFT)))
        tr = lab("取舍：token 越少越省，但细节和空间位置损失越多", 26, RED).move_to([0, -1.5, 0])
        self.say("MLP 类：LLaVA 用两层 MLP，576 个 token 一个不减。",
                 FadeIn(hd), FadeIn(R[0], shift=UP * 0.1), run_time=0.9)
        self.say("Q-Former、Resampler：用固定 32 或 64 个 query 去读图。",
                 FadeIn(R[1], shift=UP * 0.1), run_time=0.9, extra=0.5)
        self.sayq("合并类：SmolVLM 合 16 个，Qwen2-VL 合 4 个，再投影。",
                  ([FadeIn(R[2], shift=UP * 0.1)], 0.9), ([FadeIn(tr, shift=UP * 0.1)], 0.5), extra=1.0)
        self.wipe()
        mc = misc("连接器就是把形状 reshape 一下", ["Pixel Shuffle 是 reshape，但投影是学出来的",
                                                  "708 万参数，负责把视觉特征翻译进词向量空间"]).move_to([0, 0.4, 0])
        self.show_card("常见误解：连接器只是改个形状。", mc, extra=2.0)
        self.wipe()
        self.show_card("面试这样答连接器。", interview(
            "两件事：对齐维度和空间（768 → 576），压缩 token 数",
            "SmolVLM：4×4 Pixel Shuffle 得 [64, 12288]，再线性投影到 576",
            "MLP 不减 token；Q-Former 固定数量；合并类按比例减"), extra=2.5)

    # ================================================================ 5
    def s_splice(self):
        self.section("拼进文本序列，逐词生成", "5")
        r1 = VGroup(chip("<|im_start|>User:", XC), chip("<fake_token_around_image>", XC), chip("<global-img>", XC)).arrange(RIGHT, buff=0.15)
        boxes = VGroup(*[Square(0.15, stroke_width=1, stroke_color=INK2, fill_color=MUTED, fill_opacity=0.5) for _ in range(N_IMG_TOK)])
        boxes.arrange(RIGHT, buff=0.035)
        r3 = VGroup(chip("<fake_token_around_image>", XC), chip("Describe this image.", QC, mono=False)).arrange(RIGHT, buff=0.15)
        r4 = VGroup(chip("<end_of_utterance>", XC), chip("Assistant:", XC)).arrange(RIGHT, buff=0.15)
        seq = VGroup(r1, boxes, r3, r4).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([0, 1.65, 0])
        cnt = lab(f"共 {SEQ} 个 = 64 个 <image> 占位符 + {N_TEXT} 个文字和特殊 token", 24, INK).next_to(seq, DOWN, buff=0.3).set_x(0)
        self.say(f"提示词里有 64 个 <image> 占位符，加 {N_TEXT} 个其他 token，共 {SEQ} 个。",
                 LaggedStart(*[FadeIn(m, shift=RIGHT * 0.1) for m in (r1, boxes, r3, r4)], lag_ratio=0.25),
                 FadeIn(cnt), run_time=1.6, extra=0.5)
        newb = VGroup(*[Square(0.15, stroke_width=0, fill_color=GROUP_COLS[(i // 8 * 3 + i % 8) % 8], fill_opacity=0.95)
                        .move_to(b) for i, b in enumerate(boxes)])
        cnt2 = lab(f"查词表 → [{SEQ}, 576]，再把 64 个位置换成图片 token", 24, OC).move_to(cnt)
        self.say("先查词表得到 [79, 576]，再把 64 个占位位置换成图片 token。",
                 LaggedStart(*[ReplacementTransform(b, n) for b, n in zip(boxes, newb)], lag_ratio=0.02),
                 ReplacementTransform(cnt, cnt2), run_time=1.6)
        code = M("inputs_embeds[is_img] = image_tokens", 26, VC).move_to([0, -1.0, 0])
        cl = lab("占位符自己的词向量被整个覆盖，根本用不上", 24, INK).next_to(code, DOWN, buff=0.22)
        self.say("代码就一行：按布尔掩码覆盖，占位符的词向量用不上。",
                 FadeIn(code, shift=UP * 0.1), FadeIn(cl), run_time=0.9, extra=0.5)
        self.wipe()

        # ---- position ids, mask
        n = SEQ
        bw = 12.4 / n
        strip = VGroup()
        img_start = 5
        for i in range(n):
            is_img = img_start <= i < img_start + N_IMG_TOK
            c = GROUP_COLS[((i - img_start) // 8 * 3 + (i - img_start) % 8) % 8] if is_img else XC
            strip.add(Rectangle(width=bw * 0.86, height=0.55, stroke_width=0, fill_color=c, fill_opacity=0.9 if is_img else 0.55))
        strip.arrange(RIGHT, buff=bw * 0.14).move_to([0, 2.2, 0])
        p0 = M("0", 24, INK).next_to(strip[0], DOWN, buff=0.15)
        p1 = M("78", 24, INK).next_to(strip[-1], DOWN, buff=0.15)
        pl = lab("位置 id：0, 1, 2, …, 78 连续编号，图片 token 和文字一视同仁", 24, INK).move_to([0, 1.2, 0])
        self.say("位置 id 照常 0 到 78 连续编号，图片和文字一视同仁。",
                 FadeIn(strip, lag_ratio=0.01), FadeIn(p0), FadeIn(p1), FadeIn(pl), run_time=1.2)
        # schematic causal mask: 3 text, 6 image, 3 text
        k = 12
        cs = 0.24
        kinds = ["t"] * 3 + ["i"] * 6 + ["t"] * 3
        mask = VGroup()
        for r in range(k):
            for c in range(k):
                on = c <= r
                col = (OC if kinds[c] == "i" else QC) if on else PANEL2
                sq = Square(cs, stroke_width=1, stroke_color=BG, fill_color=col, fill_opacity=0.8 if on else 0.6)
                sq.move_to([-5.6 + c * cs, 0.45 - r * cs, 0])
                mask.add(sq)
        ml = VGroup(lab("因果掩码（示意）", 24, INK), lab("橙 = 看图片 token", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        ml.next_to(mask, RIGHT, buff=0.35).align_to(mask, UP)
        am = lab(f"attention_mask：{SEQ} 个 1，没有填充", 24, INK).next_to(ml, DOWN, buff=0.3, aligned_edge=LEFT)
        self.say("mask 是 79 个 1；LLM 是因果的，图片 token 也只能往前看。",
                 FadeIn(mask, lag_ratio=0.005), FadeIn(ml), FadeIn(am), run_time=1.4, extra=0.5)
        mr = VGroup(lab("Qwen2-VL：图片 token 用三维位置 (t, h, w)", 24, PURPLE),
                    lab("M-RoPE 保留行、列结构", 24, PURPLE)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        mr.next_to(am, DOWN, buff=0.4, aligned_edge=LEFT)
        self.say("Qwen2-VL 改用三维位置 (t, h, w)，叫 M-RoPE。",
                 FadeIn(mr, shift=UP * 0.1), run_time=0.9)
        self.wipe()

        # ---- decode
        llm = mbox(f"SmolLM2 × {LLM_LAYERS} 层", 3.6, 0.8, PURPLE, size=26).move_to([-4.3, 2.1, 0])
        inn = M("[79, 576]", 24, INK).next_to(llm, DOWN, buff=0.18)
        head = mbox(f"lm_head 576 → {VOCAB}", 4.2, 0.8, PURPLE, size=24).move_to([2.3, 2.1, 0])
        a1 = arrow(llm.get_right(), head.get_left(), color=INK2)
        hl = lab("取最后一个位置", 22, INK).next_to(a1, UP, buff=0.1)
        self.say("30 层读完；最后一个位置经 lm_head 出 49280 个分数。",
                 FadeIn(llm), FadeIn(inn), GrowArrow(a1), FadeIn(hl), FadeIn(head), run_time=1.2)
        bx0, bwm = -2.2, 6.5
        bars = VGroup()
        for i, (w_, p_) in enumerate(TOP5):
            yy = 0.75 - 0.52 * i
            b = hbar(bwm * p_, OC if i == 0 else QC, h=0.38).move_to([bx0, yy, 0], aligned_edge=LEFT)
            nm = M(w_, 24, INK).move_to([bx0 - 0.2, yy, 0], aligned_edge=RIGHT)
            v = M(f"{p_:.2f}", 22, INK).next_to(b, RIGHT, buff=0.15)
            bars.add(VGroup(b, nm, v))
        self.say("最高的是 An，概率 0.58；其次 In 0.14、A 0.12。",
                 LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in bars], lag_ratio=0.15), run_time=1.2, extra=0.5)
        sent = M(" ".join(ANSWER), 24, INK, t2c={ANSWER[0]: OC}).move_to([0, -2.1, 0])
        assert sent.width < 12.6 and len(sent) == sum(len(w) for w in ANSWER)
        words, k = VGroup(), 0
        for w in ANSWER:
            words.add(VGroup(*sent[k:k + len(w)]))
            k += len(w)
        self.say("贪心选出 An，接到末尾再算下一个词；图片的 KV 一直留在缓存里。",
                 LaggedStart(*[FadeIn(w, shift=UP * 0.1) for w in words], lag_ratio=0.2), run_time=2.0)
        self.wipe()
        mc = misc("LLM 直接看到了像素，或者把图片读成了文字",
                  ["它看到的是 64 个 576 维向量，不是像素",
                   f"和最近的词余弦只有 {COS_WORD}：不是哪个现成的词"]).move_to([0, 0.4, 0])
        self.show_card("常见误解：LLM 在看图片。", mc, extra=2.0)
        self.wipe()
        self.show_card("面试这样答拼接。", interview(
            "提示词预留 64 个 <image> 占位符，查词表后用图片 token 覆盖",
            "位置 id 连续编号，attention mask 照常，LLM 因果地读",
            "之后就是普通的逐词解码：lm_head → softmax → 选词"), extra=2.5)

    # ================================================================ 6
    def s_train(self):
        self.section("两阶段训练与 loss mask", "6")
        xs = [-4.2, 0.0, 4.2]
        names = [("ViT", f"{PM['vit']}M", QC), ("连接器", f"{PM['conn']}M", VC), ("LLM", f"{PM['llm']}M", PURPLE)]
        blocks = VGroup(*[mbox(f"{a}  {b}", 3.4, 0.85, c, size=26) for a, b, c in names])
        for b, x in zip(blocks, xs):
            b.move_to([x, 2.35, 0])
        ars = VGroup(arrow(blocks[0].get_right(), blocks[1].get_left(), color=INK2, buff=0.05),
                     arrow(blocks[1].get_right(), blocks[2].get_left(), color=INK2, buff=0.05))
        self.say("三部件：ViT 8640 万、连接器 708 万、LLM 1.35 亿参数。",
                 FadeIn(blocks), FadeIn(ars), run_time=1.0)

        def state(word, color, x, y):
            return lab(word, 26, color, weight=BOLD).move_to([x, y, 0])
        y1 = 0.95
        s1t = lab("阶段一 预对齐", 26, OC, weight=BOLD).move_to([-6.3, y1 + 0.5, 0], aligned_edge=LEFT)
        st1 = VGroup(state("冻结", QC, xs[0], y1), state("训练", OC, xs[1], y1), state("冻结", QC, xs[2], y1))
        d1 = lab(f"图文描述对（LLaVA-1.5 用 {LLAVA_PT}K 条）；可训 {PM['conn']} / {TOT_M:.1f} = {ST1 * 100:.1f}%", 24, INK).move_to([0, y1 - 0.5, 0])
        self.say("阶段一 预对齐：冻结 ViT 和 LLM，只训连接器，只占 3.1%。",
                 FadeIn(s1t), FadeIn(st1), FadeIn(d1, shift=UP * 0.1), run_time=0.9, extra=1.0)
        why = lab("连接器初始是随机的：此时放开 LLM，噪声梯度会冲坏语言能力", 24, RED).move_to([0, -0.15, 0])
        self.say("为什么？连接器起初是随机的，这时放开 LLM 会被噪声带坏。",
                 FadeIn(why, shift=UP * 0.1), run_time=0.8, extra=0.8)
        y2 = -1.3
        s2t = lab("阶段二 指令微调", 26, OC, weight=BOLD).move_to([-6.3, y2 + 0.5, 0], aligned_edge=LEFT)
        st2 = VGroup(state("冻结", QC, xs[0], y2), state("训练", OC, xs[1], y2), state("训练", OC, xs[2], y2))
        d2 = lab(f"指令对话（LLaVA-1.5 用 {LLAVA_IT}K 条）；可训 {PM['conn'] + PM['llm']:.1f}M，约 {ST2 * 100:.0f}%", 24, INK).move_to([0, y2 - 0.5, 0])
        self.say("阶段二 指令微调：放开 LLM 和连接器，可训约 62%，ViT 常冻结。",
                 FadeIn(s2t), FadeIn(st2), FadeIn(d2, shift=UP * 0.1), run_time=0.9, extra=1.0)
        self.wipe()

        # ---- loss mask
        n_ans = 4
        ans = VGroup(*[chip(w, VC, size=22, pad=0.1, h=0.52) for w in ANSWER[:n_ans]]).arrange(RIGHT, buff=0.06)
        sw_ = 12.6 - ans.width - 0.15
        bwid = sw_ / SEQ
        strip = VGroup()
        for i in range(SEQ):
            is_img = 5 <= i < 5 + N_IMG_TOK
            strip.add(Rectangle(width=bwid * 0.85, height=0.52, stroke_width=0,
                                fill_color=(OC if is_img else XC), fill_opacity=0.55 if is_img else 0.45))
        strip.arrange(RIGHT, buff=bwid * 0.15)
        line = VGroup(strip, ans).arrange(RIGHT, buff=0.15)
        assert line.width <= 12.7
        line.move_to([0, 1.9, 0])
        top = lab("输入序列", 24, INK).next_to(line, UP, buff=0.15).align_to(line, LEFT)
        tl = Line(strip.get_corner(DL) + DOWN * 0.15, strip.get_corner(DR) + DOWN * 0.15, color=RED, stroke_width=3)
        tlab = lab(f"标签全设 −100：这 {SEQ} 个位置不算 loss（含 64 个图片 token）", 24, RED).next_to(tl, DOWN, buff=0.15)
        tlab.set_x(max(strip.get_x(), -6.5 + tlab.width / 2))
        al = Line(ans.get_corner(DL) + DOWN * 0.15, ans.get_corner(DR) + DOWN * 0.15, color=VC, stroke_width=3)
        alab = lab("算 loss", 24, VC).next_to(al, DOWN, buff=0.15)
        self.sayq("loss 只算回答 token：提示的 79 个位置，标签都是 −100。",
                  ([FadeIn(top), FadeIn(strip, lag_ratio=0.01), FadeIn(ans)], 1.0),
                  ([Create(tl), FadeIn(tlab), Create(al), FadeIn(alab)], 0.8), extra=1.0)
        ex = VGroup(lab("最后一个提示位置要预测 An", 26, INK),
                    lab(f"p(An) = 0.58  →  loss = −ln 0.58 = {LOSS_AN:.2f}", 28, OC)).arrange(DOWN, buff=0.25).move_to([0, -0.5, 0])
        self.say("最后一个提示位置预测 An：loss = −ln 0.58 = 0.54。",
                 FadeIn(ex, shift=UP * 0.1), run_time=0.9, extra=1.0)
        why2 = lab("图片 token 是连续向量，没有词表 id，本来就没东西可预测", 24, INK).move_to([0, -1.95, 0])
        self.say("图片 token 是连续向量，没有词表 id，本来就没法预测。",
                 FadeIn(why2, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()
        mc = misc("VLM 训练时也在学着预测图片 token", ["只预测回答的文字 token",
                                                   "图片和问题只当条件，标签全是 −100"]).move_to([0, 0.4, 0])
        self.show_card("常见误解：VLM 也在生成图片 token。", mc, extra=2.0)
        self.wipe()
        self.show_card("面试这样答训练流程。", interview(
            "阶段一：冻结 ViT 和 LLM，只训连接器，把视觉特征对齐到词向量空间",
            "阶段二：放开 LLM（和连接器）做指令微调，ViT 常冻结",
            "loss 只算回答 token，提示和图片位置标签为 −100"), extra=2.5)

    # ================================================================ 7
    def s_tile(self):
        self.section("动态分辨率：切图的代价", "7")
        w, h = 5.6, 4.2
        CX, CY = -3.5, 0.2
        photo = img_mob(PHOTO, h=h, w=w).move_to([CX, CY, 0])
        x0, y0 = photo.get_left()[0], photo.get_top()[1]
        tw, th = w / TCOLS, h / TROWS
        tl = VGroup()
        nums = VGroup()
        for i in range(1, TCOLS):
            tl.add(Line([x0 + i * tw, y0, 0], [x0 + i * tw, y0 - h, 0], color=YELLOW, stroke_width=3))
        for j in range(1, TROWS):
            tl.add(Line([x0, y0 - j * th, 0], [x0 + w, y0 - j * th, 0], color=YELLOW, stroke_width=3))
        for j in range(TROWS):
            for i in range(TCOLS):
                n = M(str(j * TCOLS + i + 1), 22, BG)
                bg = Circle(radius=0.2, stroke_width=0, fill_color=YELLOW, fill_opacity=0.9)
                nums.add(VGroup(bg, n.move_to(bg)).move_to([x0 + i * tw + 0.3, y0 - j * th - 0.3, 0]))
        cap = M(f"{TW} × {TH}", 24, INK).next_to(photo, UP, buff=0.12)
        RX = 3.3
        st = VGroup(lab("长边缩到 2048，保持 4 : 3", 24, INK),
                    M(f"{RAW_W}×{RAW_H} → {TW}×{TH}", 24, INK),
                    M(f"{TW}/512 = {TCOLS}   {TH}/512 = {TROWS}", 24, INK),
                    M(f"{TCOLS} × {TROWS} = {TILES} 块", 26, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([RX, 1.4, 0])
        self.say("固定 512 会丢细节。切图：先等比缩到长边 2048，即 2048×1536。",
                 FadeIn(photo), FadeIn(cap), FadeIn(st[:2]), run_time=1.0, extra=0.5)
        self.say("4 列 × 3 行，切成 12 块 512×512。",
                 Create(tl), LaggedStart(*[FadeIn(n) for n in nums], lag_ratio=0.05), FadeIn(st[2:]), run_time=1.4, extra=0.5)
        each = VGroup(lab("+ 1 张全局缩略图，各走一遍 ViT 和连接器", 24, INK),
                      M(f"{TILES + 1} 张 × 64 = {N_SPLIT_TOK} 个视觉 token", 24, OC),
                      lab(f"序列 {SEQ_SPLIT} = {N_SPLIT_TOK} + 42 个标记和文字", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        each.move_to([RX, -1.3, 0])
        self.sayq(f"再加一张全局缩略图：13 × 64 = {N_SPLIT_TOK} 个视觉 token，序列 {SEQ_SPLIT}。",
                  ([FadeIn(each[0], shift=UP * 0.1)], 0.6), ([FadeIn(each[1:], shift=UP * 0.1)], 0.7), extra=1.0)
        self.wipe()

        # ---- cost table
        xs = [-6.2, -0.6, 2.6, 5.6]
        hd = VGroup(lab("代价", 24, QC).move_to([xs[0], 2.3, 0], aligned_edge=LEFT),
                    lab("不切图", 24, VC).move_to([xs[1], 2.3, 0]),
                    lab("切图", 24, KC).move_to([xs[2], 2.3, 0]),
                    lab("倍数", 24, OC).move_to([xs[3], 2.3, 0]))
        spec = [("LLM 序列长度", f"{SEQ}", f"{SEQ_SPLIT}", f"≈ {round(SEQ_R)}×"),
                ("注意力分数（∝ 长度²）", f"{SEQ * SEQ:,}", f"{SEQ_SPLIT * SEQ_SPLIT:,}", f"≈ {round(ATT_R)}×"),
                ("ViT 要处理的 patch", f"{NP:,}", f"{VIT_PATCH_SPLIT:,}", f"{TILES + 1}×"),
                ("KV cache（bf16）", f"{KV_SHORT:.2f} MiB", f"{KV_SPLIT:.1f} MiB", f"≈ {round(SEQ_R)}×")]
        rows = []
        for k, (a, b, c, d) in enumerate(spec):
            yy = 1.5 - 0.72 * k
            rows.append(VGroup(lab(a, 24, INK).move_to([xs[0], yy, 0], aligned_edge=LEFT),
                               M(b, 24, INK).move_to([xs[1], yy, 0]), M(c, 24, INK).move_to([xs[2], yy, 0]),
                               M(d, 26, OC).move_to([xs[3], yy, 0])))
        self.sayq("序列从 79 涨到 874，约 11 倍；注意力分数随长度平方，涨约 122 倍。",
                  ([FadeIn(hd), FadeIn(rows[0], shift=UP * 0.1)], 0.8), ([FadeIn(rows[1], shift=UP * 0.1)], 0.7), extra=1.0)
        kv = lab(f"每个 token：30 层 × 2 × 3 个 KV 头 × 64 维 = {KV_TOK:,} 个数", 24, INK).move_to([0, -1.55, 0])
        self.say("ViT 要跑 13 遍；每个 token 缓存 11520 个数，KV cache 也涨 11 倍。",
                 FadeIn(rows[2], shift=UP * 0.1), FadeIn(rows[3], shift=UP * 0.1), FadeIn(kv), run_time=1.0, extra=1.0)
        self.wipe()

        q1 = card("Qwen2-VL：原生动态分辨率", [("不切块，按原图比例出 token", INK),
                                         ("每个 token 管 28 × 28 像素（14 像素 patch，2×2 合并）", INK),
                                         ("448 × 448 → 16 × 16 = 256 个", OC),
                                         ("1344 × 1008 → 48 × 36 = 1728 个", OC)], PURPLE, width=11.5).move_to([0, 0.45, 0])
        self.say("Qwen2-VL 不切块：每 28×28 像素一个 token，分辨率直接换成 token 数。",
                 FadeIn(q1, shift=UP * 0.15), run_time=0.9, extra=2.0)
        self.wipe()
        mc = misc("视觉 token 越多越好，反正不花钱", ["切图让序列 ×11、注意力 ×122、ViT 跑 13 遍",
                                                 "按任务取舍：读小字、看图表才值得切"]).move_to([0, 0.4, 0])
        self.show_card("常见误解：视觉 token 多多益善。", mc, extra=2.0)
        self.wipe()
        self.show_card("面试这样答高分辨率。", interview(
            "固定 512 会丢细节：切图（AnyRes）或原生动态分辨率",
            "SmolVLM：2048×1536 切 12 块 + 全局图，13 × 64 = 832 个 token",
            "代价随 token 数涨：序列 ×11，注意力约 ×122，用算力换细节"), extra=2.5)
