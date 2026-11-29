import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math
from PIL import Image

# ---------------------------------------------------------------- SmolVLM-256M-Instruct, numbers as the tutorial prints them
RAW_W, RAW_H = 5712, 4284
IMG = 512            # vision input
P = 16               # patch size
G = IMG // P         # 32 patches per side
NP = G * G           # 1024 patches
PATCH_DIM = P * P * 3          # 768 numbers per patch
D_VIT = 768          # SigLIP hidden size
VIT_LAYERS, VIT_HEADS = 12, 12
S = 4                # pixel-shuffle scale
N_IMG_TOK = NP // (S * S)      # 64
D_SHUF = S * S * D_VIT         # 12288
D_LLM = 576
LLM_LAYERS = 30
VOCAB = 49280
SEQ = 79             # prompt length with one 512×512 image
N_TEXT = SEQ - N_IMG_TOK       # 15
TILES = 12           # 4 × 3 tiles of 512 after resizing to 2048 × 1536
N_SPLIT_TOK = (TILES + 1) * N_IMG_TOK   # 832
SEQ_SPLIT = 874
ANSWER = "An overhead shot shows a bowl of food, likely a seafood dish, with a poached egg".split(" ")

assert PATCH_DIM == 768 and NP == 1024 and D_SHUF == 12288 and N_SPLIT_TOK == 832

# the tutorial's input photo, cut out of its own figure (axes area only)
_fig = Image.open("img/s08_0.webp").convert("RGB")
PHOTO = _fig.crop((12, 36, 436, 354))                     # 4:3, same aspect as 5712×4284
SQUARE = PHOTO.resize((IMG, IMG), Image.LANCZOS)          # stretched to 512×512, like the processor
SQ = np.asarray(SQUARE)
PR, PC = 16, 16                                            # the patch on the egg
PATCH_PIX = SQ[PR * P:(PR + 1) * P, PC * P:(PC + 1) * P]


def img_mob(arr, h=None, w=None, nearest=False):
    m = ImageMobject(np.asarray(arr))
    if nearest:
        m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    if h is not None:
        m.stretch_to_fit_height(h)
    if w is not None:
        m.stretch_to_fit_width(w)
    return m


def chip(text, color=QC, size=22, mono=True, pad=0.22, h=0.56, fo=0.16):
    t = (M if mono else T)(text, size, INK)
    r = RoundedRectangle(corner_radius=0.08, width=t.width + 2 * pad, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    t.move_to(r)
    return VGroup(r, t)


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


GROUP_COLS = [QC, KC, VC, SC, OC, CYAN, PURPLE, LIME]


class VLMVideo(Explainer):
    VIDEO_NAME = "vlm"

    def construct(self):
        self.title_card("VLM：一张图怎么变成语言模型能读的 token",
                        "SmolVLM-256M：SigLIP ViT 12 层 + Pixel Shuffle 连接器 + SmolLM2 30 层")
        self.part_patches()
        self.part_vit()
        self.part_connector()
        self.part_splice()
        self.part_tiling()
        self.end_card([
            "512×512 切成 1024 个 16×16 patch",
            "Patch Embedding = 每个 patch 乘一个矩阵",
            "连接器：4×4 合并 + 投影，得到 64 个 token",
            "切图：13 块 × 64 = 832 个视觉 token",
        ])

    # ------------------------------------------------------------ 1. resize, normalise, patches
    def part_patches(self):
        self.section("预处理：缩放、归一化、切 patch", "1")
        side = 4.6
        CX, CY = -3.6, 0.2
        photo = img_mob(PHOTO, h=side * 0.75, w=side).move_to([CX, CY, 0])
        cap0 = M(f"原图 {RAW_W}×{RAW_H}", 24, INK).next_to(photo, UP, buff=0.15)
        self.say(f"输入是一张 {RAW_W}×{RAW_H} 的照片。", FadeIn(photo), FadeIn(cap0), run_time=0.8)

        sq_side = 4.6
        square = img_mob(SQUARE, h=sq_side, w=sq_side).move_to([CX, CY - 0.05, 0])
        cap1 = M("512×512（被拉伸）", 24, INK).next_to(square, UP, buff=0.12)
        RX = 3.4
        norm = VGroup(M("x / 255        → [0, 1]", 24, INK),
                      M("(x − 0.5) / 0.5 → [−1, 1]", 24, INK),
                      M("张量 [3, 512, 512]", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([RX, 1.6, 0])
        self.say("拉伸到 512×512，像素归一化到 −1~1。",
                 FadeOut(photo), FadeIn(square), ReplacementTransform(cap0, cap1), FadeIn(norm, shift=UP * 0.2), run_time=1.2)

        x0, y0 = square.get_left()[0], square.get_top()[1]
        lines = grid_lines(x0, y0, sq_side, G)
        cnt = VGroup(M("patch 16×16", 26, INK),
                     M("512 / 16 = 32", 26, INK),
                     M("32 × 32 = 1024 个", 26, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([RX, -0.6, 0])
        self.say("按 16×16 切块：32×32 = 1024 个 patch。",
                 Create(lines, lag_ratio=0.02), FadeIn(cnt, shift=UP * 0.2), run_time=1.6)

        ps = sq_side / G
        hl = Square(ps, color=YELLOW, stroke_width=3).move_to([x0 + (PC + 0.5) * ps, y0 - (PR + 0.5) * ps, 0])
        big = img_mob(PATCH_PIX, h=1.5, w=1.5, nearest=True).move_to([0.75, 1.2, 0])
        bigf = SurroundingRectangle(big, color=YELLOW, buff=0, stroke_width=3)
        zoom_l = DashedLine(hl.get_right(), bigf.get_left(), color=YELLOW, stroke_width=2)
        strip = VGroup(*[Rectangle(width=0.9, height=0.42, stroke_width=0, fill_color=c, fill_opacity=0.85)
                         for c in (RED, VC, QC)]).arrange(RIGHT, buff=0.04).move_to([0.75, -0.65, 0])
        sl = VGroup(*[M(f"{ch} 256", 20, BG).move_to(r) for ch, r in zip("RGB", strip)])
        st = M("16×16×3 = 768 个数", 24, INK).next_to(strip, DOWN, buff=0.18)
        ar = arrow(bigf.get_bottom(), strip.get_top(), color=INK2)
        self.say("每块 16×16×3 = 768 个数，拉平成一个向量。",
                 FadeOut(norm), cnt.animate.move_to([RX + 0.3, 1.6, 0]), Create(hl), Create(zoom_l), FadeIn(big), Create(bigf),
                 GrowArrow(ar), FadeIn(strip), FadeIn(sl), FadeIn(st), run_time=1.4)
        self.keep_img = (square, lines, hl)
        self.wipe()

    # ------------------------------------------------------------ 2. patch embedding, position, ViT
    def part_vit(self):
        self.section("Patch Embedding 与 ViT 自注意力", "2")
        conv = chip("Conv2d(3 → 768, kernel 16, stride 16)", QC, size=24, h=0.7)
        conv.move_to([0, 2.35, 0])
        cw = M("权重 W：[768, 3, 16, 16]", 24, INK).next_to(conv, DOWN, buff=0.25)
        self.say("Patch Embedding 是卷积：768 个核，核宽和步长都是 16。",
                 FadeIn(conv, shift=UP * 0.2), FadeIn(cw), run_time=1.0)

        y = -0.35
        A = tensor_block(1.6, 2.0, XC, "[1024, 768]")
        Wm = tensor_block(1.6, 1.6, QC, "Wᵀ [768, 768]")
        Bv = tensor_block(1.6, 0.18, QC, "b [768]")
        R = tensor_block(1.6, 2.0, VC, "[1024, 768]")
        A.move_to([-5.0, y, 0]); Wm.move_to([-2.4, y, 0]); Bv.move_to([0.0, y + 0.5, 0]); R.move_to([2.6, y, 0])
        ops = VGroup(M("×", 32, INK).move_to([-3.7, y + 0.1, 0]), M("+", 32, INK).move_to([-1.2, y + 0.1, 0]),
                     M("=", 32, INK).move_to([1.3, y + 0.1, 0]))
        alab = T("1024 个拉平的 patch", 22, INK).next_to(A[0], UP, buff=0.12)
        self.say("块不重叠，所以等于每个 patch 乘同一个 768×768 矩阵。",
                 FadeIn(A), FadeIn(alab), FadeIn(Wm), FadeIn(Bv), FadeIn(ops), FadeIn(R), run_time=1.2)

        pos = tensor_block(1.6, 2.0, OC, "[1024, 768]")
        pos.move_to([5.2, y, 0])
        pl = M("+", 32, INK).move_to([3.9, y + 0.1, 0])
        pt = T("位置编码（可学习）", 22, OC).next_to(pos[0], UP, buff=0.12)
        self.say("再加一张可学习的位置编码，标记每块的行和列。",
                 FadeIn(pl), FadeIn(pos), FadeIn(pt), run_time=1.0)
        self.wipe()

        # ViT attention over the patch grid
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
        info = VGroup(T(f"SigLIP ViT × {VIT_LAYERS} 层", 26, INK, weight=BOLD),
                      M(f"{VIT_HEADS} 头 × 64 维 = 768", 24, INK),
                      M("每头打分矩阵 1024 × 1024", 24, INK),
                      M("= 1,048,576 个分数", 24, SC)).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([RX, 1.3, 0])
        self.say("12 层 ViT：1024 个 patch 两两打分，每块都看得到全图。",
                 FadeIn(square), FadeIn(lines), FadeIn(star), LaggedStart(*[Create(r) for r in rays], lag_ratio=0.05),
                 FadeIn(info, shift=UP * 0.2), run_time=1.8)
        out = VGroup(M("输入  [1024, 768]", 24, INK), M("输出  [1024, 768]", 24, VC)).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        out.next_to(info, DOWN, buff=0.5, aligned_edge=LEFT)
        self.say("输出仍是 1024 个 768 维向量，但混进了全图上下文。",
                 FadeIn(out, shift=UP * 0.2), rays.animate.set_stroke(opacity=0.25), run_time=1.0)
        self.wipe()

    # ------------------------------------------------------------ 3. connector
    def part_connector(self):
        self.section("连接器：Pixel Shuffle + 线性投影", "3")
        cell_s, gap = 0.1, 0.02
        step = cell_s + gap
        gx0, gy0 = -6.3, 1.9                              # top-left of the 32×32 grid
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
        need = VGroup(T("ViT 输出 1024 个 768 维向量", 24, INK),
                      T("LLM 的隐藏维度是 576", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.3, 1.6, 0])
        self.say("ViT 输出 [1024, 768]，但 LLM 只认 576 维，序列也太长。",
                 FadeIn(allsq), FadeIn(lab1), FadeIn(need), run_time=1.0)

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
        lab2 = M("[64, 12288]", 24, INK).next_to(VGroup(*[Square(big_s).move_to([bx0 + i * bstep + big_s / 2, by0 - j * bstep - big_s / 2, 0])
                                                           for i in (0, 7) for j in (0, 7)]), DOWN, buff=0.15)
        hlg = SurroundingRectangle(small[(0, 0)], color=WHITE, buff=0.03, stroke_width=2)
        self.say("Pixel Shuffle：4×4 个相邻 patch 拼成一个，32×32 变 8×8 = 64。",
                 FadeOut(need), Create(hlg), *anims, FadeIn(lab2), run_time=2.2)

        RX = 4.4
        shp = VGroup(M("16 × 768 = 12288 维", 24, INK),
                     M("1024 / 16 = 64 个 token", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([RX, 1.5, 0])
        self.say("拼后每个 16 × 768 = 12288 维：token 少 16 倍，信息不丢。",
                 FadeIn(shp, shift=UP * 0.2), run_time=1.0)

        proj = chip("Linear 12288 → 576", VC, size=24, h=0.66).move_to([RX, 0.05, 0])
        pp = M("12288 × 576 ≈ 7.1M 参数", 22, VC).next_to(proj, DOWN, buff=0.15)
        res = chip("[64, 576]  图片 token", OC, size=24, h=0.66).move_to([RX, -1.6, 0])
        a1 = arrow(proj.get_bottom() + DOWN * 0.45, res.get_top(), color=INK2)
        self.say("再用线性层 12288 → 576，投到 LLM 的词向量空间。",
                 FadeIn(proj, shift=UP * 0.2), FadeIn(pp), GrowArrow(a1), FadeIn(res), run_time=1.2)
        self.say("面试答：连接器对齐视觉和 LLM 的维度，顺手压缩 token 数。")
        self.wipe()

    # ------------------------------------------------------------ 4. splice into the text and decode
    def part_splice(self):
        self.section("拼进文本，按普通 token 生成", "4")
        r1 = VGroup(chip("<|im_start|>User:", XC), chip("<fake_token_around_image>", XC), chip("<global-img>", XC)).arrange(RIGHT, buff=0.15)
        boxes = VGroup(*[Square(0.15, stroke_width=1, stroke_color=INK2, fill_color=MUTED, fill_opacity=0.5) for _ in range(N_IMG_TOK)])
        boxes.arrange(RIGHT, buff=0.035)
        r3 = VGroup(chip("<fake_token_around_image>", XC), chip("Describe this image.", QC, mono=False)).arrange(RIGHT, buff=0.15)
        r4 = VGroup(chip("<end_of_utterance>", XC), chip("Assistant:", XC)).arrange(RIGHT, buff=0.15)
        seq = VGroup(r1, boxes, r3, r4).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([0, 1.6, 0])
        imgl = M("<image> × 64", 22, INK).next_to(boxes, RIGHT, buff=0.15)
        if imgl.get_right()[0] > 6.6:
            imgl.next_to(boxes, DOWN, buff=0.05).align_to(boxes, RIGHT)
        cnt = M(f"共 {SEQ} 个 = 64 个占位符 + {N_TEXT} 个文字和特殊 token", 24, INK).next_to(seq, DOWN, buff=0.3).set_x(0)
        self.say(f"提示词预留 64 个 <image> 占位符，加 {N_TEXT} 个其他 token，共 {SEQ} 个。",
                 LaggedStart(*[FadeIn(m, shift=RIGHT * 0.1) for m in (r1, boxes, r3, r4)], lag_ratio=0.25),
                 FadeIn(cnt), run_time=1.6)

        newb = VGroup(*[Square(0.15, stroke_width=0, fill_color=GROUP_COLS[(i // 8 * 3 + i % 8) % 8], fill_opacity=0.95)
                        .move_to(b) for i, b in enumerate(boxes)])
        cnt2 = M(f"查词表 → [{SEQ}, 576]，再换入 64 个图片 token", 24, OC).move_to(cnt)
        self.say("查词表得到 [79, 576]，再把这 64 个位置换成图片 token。",
                 LaggedStart(*[ReplacementTransform(b, n) for b, n in zip(boxes, newb)], lag_ratio=0.02),
                 ReplacementTransform(cnt, cnt2), run_time=1.6)

        llm = chip(f"SmolLM2 × {LLM_LAYERS} 层（因果注意力）", PURPLE, size=24, mono=False, h=0.66).move_to([-3.3, -1.25, 0])
        a1 = arrow(cnt2.get_bottom() + LEFT * 3.3, llm.get_top(), color=INK2)
        self.say("30 层 SmolLM2 因果地读这 79 个向量，图片 token 就像 64 个新词。",
                 GrowArrow(a1), FadeIn(llm, shift=UP * 0.2), run_time=1.0)

        head = chip(f"lm_head → {VOCAB} 个词", PURPLE, size=22, h=0.6).next_to(llm, RIGHT, buff=0.5)
        a2 = arrow(llm.get_right(), head.get_left(), color=INK2, buff=0.05)
        words = VGroup(*[M(w, 24, OC if i == 0 else INK) for i, w in enumerate(ANSWER[:9])])
        words.arrange(RIGHT, buff=0.16).move_to([0, -2.05, 0])
        words.set_x(0)
        self.say("然后普通逐词解码：先选出 An，接到末尾再算下一个。",
                 GrowArrow(a2), FadeIn(head), LaggedStart(*[FadeIn(w, shift=UP * 0.1) for w in words], lag_ratio=0.25), run_time=2.4)
        self.wipe()

    # ------------------------------------------------------------ 5. high-resolution tiling
    def part_tiling(self):
        self.section("高分辨率切图：用 token 换细节", "5")
        w, h = 5.6, 4.2
        CX, CY = -3.5, 0.2
        photo = img_mob(PHOTO, h=h, w=w).move_to([CX, CY, 0])
        x0, y0 = photo.get_left()[0], photo.get_top()[1]
        tw, th = w / 4, h / 3
        tl = VGroup()
        nums = VGroup()
        for i in range(1, 4):
            tl.add(Line([x0 + i * tw, y0, 0], [x0 + i * tw, y0 - h, 0], color=YELLOW, stroke_width=3))
        for j in range(1, 3):
            tl.add(Line([x0, y0 - j * th, 0], [x0 + w, y0 - j * th, 0], color=YELLOW, stroke_width=3))
        for j in range(3):
            for i in range(4):
                n = M(str(j * 4 + i + 1), 22, BG)
                bg = Circle(radius=0.2, stroke_width=0, fill_color=YELLOW, fill_opacity=0.9)
                nums.add(VGroup(bg, n.move_to(bg)).move_to([x0 + i * tw + 0.3, y0 - j * th - 0.3, 0]))
        cap = M("2048×1536 → 4×3 = 12 块 512×512", 24, INK).next_to(photo, UP, buff=0.12)
        self.say("整图压到 512 会丢细节：先缩到 2048×1536，切成 12 块 512×512。",
                 FadeIn(photo), FadeIn(cap), Create(tl), LaggedStart(*[FadeIn(n) for n in nums], lag_ratio=0.05), run_time=1.6)

        thumb = img_mob(SQUARE, h=1.7, w=1.7).move_to([1.8, 1.65, 0])
        tf = SurroundingRectangle(thumb, color=YELLOW, buff=0, stroke_width=3)
        tcap = T("+ 全局缩略图", 24, INK).next_to(thumb, RIGHT, buff=0.2)
        each = M("每块：ViT + 连接器 → 64 个 token", 24, INK).move_to([3.1, 0.35, 0])
        self.say("再加一张全局缩略图，13 张图各走一遍 ViT 和连接器。",
                 FadeIn(thumb), Create(tf), FadeIn(tcap), FadeIn(each), run_time=1.2)

        tot = M(f"13 × 64 = {N_SPLIT_TOK} 个视觉 token", 26, OC).move_to([3.1, -0.28, 0])
        BX, BW = 0.9, 4.4
        b1 = Rectangle(width=BW * SEQ / SEQ_SPLIT, height=0.42, stroke_width=0, fill_color=VC, fill_opacity=0.85).move_to([BX, -1.3, 0], aligned_edge=LEFT)
        b2 = Rectangle(width=BW, height=0.42, stroke_width=0, fill_color=KC, fill_opacity=0.85).move_to([BX, -1.95, 0], aligned_edge=LEFT)
        t1 = M(f"不切图 {SEQ}", 22, VC).next_to(b1, RIGHT, buff=0.12)
        t2 = M(f"切图 {SEQ_SPLIT}", 22, KC).next_to(b2, RIGHT, buff=0.12)
        sl = T("序列长度", 22, INK).next_to(b1, UP, buff=0.12).align_to(b1, LEFT)
        self.say(f"共 {N_SPLIT_TOK} 个视觉 token，序列从 {SEQ} 涨到 {SEQ_SPLIT}，约 {SEQ_SPLIT / SEQ:.0f} 倍。",
                 FadeIn(tot, shift=UP * 0.2), FadeIn(sl), GrowFromEdge(b1, LEFT), FadeIn(t1), GrowFromEdge(b2, LEFT), FadeIn(t2), run_time=1.4)
        self.say("面试答：图片 token 数 = 图块数 × 每块 token；切图用算力换细节。")
        self.wipe()
