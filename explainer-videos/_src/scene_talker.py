import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np

# =====================================================================================
#  Omni 模型怎么开口说话：Talker、音频 codec、RVQ、流式合成。Numbers from talker_FACTS.md.
# =====================================================================================
if os.environ.get("TALKER_DRAFT"):
    config.pixel_width, config.pixel_height, config.frame_rate = 854, 480, 15

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets") + "/"
CLIP = SRC + "talker_sample_24k.wav"
_D = np.load(SRC + "talker_sample.npz")
WAVE, MEL = _D["wave"].astype(float), _D["mel"].astype(float)

# ---------------------------------------------------------------- facts (see talker_FACTS.md)
SR_OUT = 24000
CLIP_S = len(WAVE) / SR_OUT
assert abs(CLIP_S - 2.29) < 0.01 and 54000 < len(WAVE) < 56000
FRAME_MS = 80
assert SR_OUT * FRAME_MS // 1000 == 1920 and 1000 / FRAME_MS == 12.5
Q3_LAYERS, Q3_CB = 16, 2048
assert Q3_CB == 2 ** 11
BITS_FRAME = Q3_LAYERS * 11
assert BITS_FRAME == 176 and BITS_FRAME * 12.5 == 2200
RAW_BPS = SR_OUT * 16
assert RAW_BPS == 384000 and round(RAW_BPS / 2200) == 175
assert Q3_LAYERS * Q3_CB == 32768
UPS = [2, 2, 8, 5, 4, 3]
assert int(np.prod(UPS)) == 1920
assert 72 * 0.08 == 5.76
LAT = [("处理输入", 72, XC), ("Thinker 首字", 88, QC), ("Talker 首帧", 57, OC), ("MTP", 14, SC), ("Code2Wav", 3, VC)]
assert sum(v for _, v, _ in LAT) == 234
assert 100 * 240 == 24000 and int(np.prod([5, 3, 2, 2, 2, 2])) == 240
assert 50 * 2 == 100 and 50 / 12.5 == 4

# ---------------------------------------------------------------- RVQ toy (2-D)
X = np.array([0.85, 0.40])
CB1 = np.array([[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]])
CB2 = CB1 * 0.5
CB3 = CB1 * 0.2
D1 = np.linalg.norm(CB1 - X, axis=1)
i1 = int(np.argmin(D1)); R1 = X - CB1[i1]
D2 = np.linalg.norm(CB2 - R1, axis=1)
i2 = int(np.argmin(D2)); R2 = R1 - CB2[i2]
D3 = np.linalg.norm(CB3 - R2, axis=1)
i3 = int(np.argmin(D3)); R3 = R2 - CB3[i3]
REC = CB1[i1] + CB2[i2] + CB3[i3]
assert (i1, i2, i3) == (0, 3, 0)
assert np.allclose(np.round(D1, 2), [0.36, 1.35, 1.62, 0.97])
assert np.allclose(R1, [0.35, -0.10]) and np.allclose(R2, [0.10, 0.15]) and np.allclose(R3, [0.0, 0.05])
assert round(np.linalg.norm(R1), 2) == 0.36 and round(np.linalg.norm(R2), 2) == 0.18 and round(np.linalg.norm(R3), 2) == 0.05
assert np.allclose(REC, [0.85, 0.35])

# flow-matching toy: straight path noise -> data in 10 steps
FM_X0 = np.array([-1.6, -0.9]); FM_X1 = np.array([1.3, 0.8])


def lab(text, size=26, color=INK, weight=NORMAL):
    return T(text, size=size, color=color, weight=weight)


def chip(text, color, size=24, w=None, h=0.6, fo=0.18):
    t = T(text, size=size, color=INK)
    ww = w if w is not None else t.width + 0.5
    r = RoundedRectangle(corner_radius=0.12, width=ww, height=h, stroke_color=color, stroke_width=2.2,
                         fill_color=color, fill_opacity=fo)
    if t.width > ww * 0.92:
        t.scale_to_fit_width(ww * 0.92)
    t.move_to(r)
    return VGroup(r, t)


def wave_line(x, width, height, color=VC, n=700, sw=2.0):
    """Min/max envelope polyline of a waveform, centred at origin."""
    seg = np.array_split(x, n)
    pts = []
    for k, s in enumerate(seg):
        xx = -width / 2 + width * k / (n - 1)
        a, b = float(s.min()), float(s.max())
        pts.append([xx, a * height / 2, 0]); pts.append([xx, b * height / 2, 0])
    m = VMobject(stroke_color=color, stroke_width=sw)
    m.set_points_as_corners(pts)
    return m


def mel_image(M, height):
    lo, hi = np.percentile(M, 5), M.max()
    z = np.clip((M - lo) / (hi - lo), 0, 1)[::-1]
    c0 = np.array([0x15, 0x18, 0x30]); c1 = np.array([0xb6, 0x9c, 0xff]); c2 = np.array([0xf2, 0xb8, 0x4b])
    img = np.zeros(z.shape + (3,))
    a = np.clip(z * 2, 0, 1)[..., None]; b = np.clip(z * 2 - 1, 0, 1)[..., None]
    img = c0 * (1 - a) + c1 * a
    img = img * (1 - b) + c2 * b
    im = ImageMobject(np.repeat(np.repeat(img.astype(np.uint8), 3, axis=0), 3, axis=1))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.height = height
    return im


def vec(vals, color, w=0.5, h=0.42, size=16, gap=0.04):
    g = VGroup(*[cell(v, w=w, h=h, fill=heat(color, 0.55), size=size) for v in vals]).arrange(RIGHT, buff=gap)
    return g


def code_cell(txt, color, w=0.62, h=0.42, size=18, fo=0.35):
    r = RoundedRectangle(corner_radius=0.06, width=w, height=h, stroke_color=color, stroke_width=1.8,
                         fill_color=color, fill_opacity=fo)
    t = M(str(txt), size=size, color=INK)
    if t.width > w * 0.85:
        t.scale_to_fit_width(w * 0.85)
    return VGroup(r, t.move_to(r))


class Talker(Explainer):
    def construct(self):
        only = os.environ.get("TALKER_ONLY")        # draft helper: TALKER_ONLY=1,3,end renders only those parts
        pick = set(only.split(",")) if only else None
        if pick is None or "title" in pick:
            self.title_card("Omni 模型怎么开口说话",
                            "Talker · 音频 codec · 残差向量量化 · 流式语音合成")
        secs = [self.s_overview, self.s_vq, self.s_rvq, self.s_talker25, self.s_talker3,
                self.s_dit, self.s_code2wav, self.s_stream, self.s_train]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                t_s = self.renderer.time
                self.carry = []
                fn()
                self.wipe(keep=self.carry)
                print(f"SECTION_TIME {i} {self.renderer.time - t_s:.1f}")
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "波形一秒 24000 个数，太长：先用 codec 压成整数编号",
            "RVQ：多层小码本逐层量化残差；Qwen3-Omni 是 16 层 × 2048",
            "Qwen2.5-Omni 双轨：隐状态 + 字 + 上一个码，相加后出下一个码",
            "Qwen3-Omni：主干每 80 毫秒出第 0 层码，MTP 补齐 15 层",
            "还原波形：上一代 DiT + BigVGAN；这一代只看左边的卷积",
            "首包 234 毫秒 = 72 + 88 + 57 + 14 + 3",
        ])

    # ================================================================ 1
    def s_overview(self):
        self.section("从文字到声音：难在哪", "1")
        th = chip("Thinker", QC, 32, w=3.0, h=1.1)
        tk = chip("Talker", OC, 32, w=3.0, h=1.1)
        VGroup(th, tk).arrange(RIGHT, buff=2.2).move_to([0, 1.3, 0])
        a = arrow(th.get_right(), tk.get_left(), color=INK2)
        self.say("前两集讲了 Omni 怎么看、怎么听。这一集讲另一半：它怎么开口说话。")
        b1 = lab("大脑：读懂输入，写出文字", 24, QC).next_to(th, DOWN, buff=0.3)
        self.say("先回顾分工：Thinker 是大脑，读懂输入，一个字一个字写出回答。",
                 FadeIn(th, shift=RIGHT * 0.2), FadeIn(b1), run_time=1.0)
        b2 = lab("嘴巴：把回答变成声音", 24, OC).next_to(tk, DOWN, buff=0.3)
        self.say("Talker 是嘴巴：它接过 Thinker 给的信息，把回答变成声音。",
                 GrowArrow(a), FadeIn(tk, shift=LEFT * 0.2), FadeIn(b2), run_time=1.0)
        wl = wave_line(WAVE, 11.0, 1.6).move_to([0, -1.4, 0])
        self.say("先听一段示例语音：", Create(wl), run_time=1.2)
        self.play_clip(CLIP, CLIP_S + 0.3)
        self.play_more(FadeOut(VGroup(th, tk, a, b1, b2)), wl.animate.move_to([0, 0.9, 0]).stretch(1.4, 1), run_time=0.8)
        axis = Line([-5.5, 0.9, 0], [5.5, 0.9, 0], color=LINE, stroke_width=1.5)
        self.add(axis); self.bring_to_front(wl)
        hi = lab("气压高", 22, INK2).move_to([-6.1, 1.9, 0]); lo = lab("气压低", 22, INK2).move_to([-6.1, -0.1, 0])
        self.say("这段声音在电脑里是一串数，叫波形：每个数是某一刻气压的高低。", FadeIn(hi), FadeIn(lo), run_time=0.8)
        # zoom on 2 ms of samples
        seg = WAVE[30000:30048]
        dots = VGroup(*[Dot([-5 + 10 * k / 47, -1.75 + seg[k] / np.abs(seg).max() * 0.6, 0], radius=0.05, color=VC)
                        for k in range(48)])
        stems = VGroup(*[Line([d.get_x(), -1.75, 0], d.get_center(), color=VC, stroke_width=1.5) for d in dots])
        zl = lab("放大 2 毫秒：48 个采样点", 24, VC).move_to([0, -0.7, 0])
        self.say("Omni 输出的是 24 kHz 的声音：每秒 24000 个数，叫采样点。",
                 FadeIn(zl), LaggedStart(*[GrowFromPoint(s, s.get_start()) for s in stems], lag_ratio=0.02),
                 FadeIn(dots), run_time=1.4)
        n = lab(f"2.3 秒 × 24000 ≈ 5.5 万个数", 30, OC, weight=BOLD).move_to([0, 2.65, 0])
        self.say("这句 2.3 秒的话，就有大约 5 万 5 千个数。", FadeIn(n, shift=DOWN * 0.15), run_time=0.8)
        self.wipe()
        # one token per step
        steps = lab("语言模型：一步吐一个 token", 30, INK).move_to([0, 2.4, 0])
        bar_t = VGroup(*[Square(0.34, stroke_color=QC, fill_color=QC, fill_opacity=0.5, stroke_width=1.5) for _ in range(12)]
                       ).arrange(RIGHT, buff=0.08).move_to([-1.2, 1.3, 0])
        tl = lab("Thinker 写字：一秒几十个", 24, QC).next_to(bar_t, RIGHT, buff=0.35)
        self.say("问题来了：语言模型一步只吐一个 token。", FadeIn(steps), LaggedStartMap(FadeIn, bar_t, lag_ratio=0.08),
                 FadeIn(tl), run_time=1.2)
        many = VGroup(*[Line([-6 + 12 * k / 399, -0.6, 0], [-6 + 12 * k / 399, -0.6 + 0.9 * abs(np.sin(k * 0.37)) + 0.1, 0],
                             color=VC, stroke_width=1.2) for k in range(400)])
        ml = lab("要是一步吐一个采样点：1 秒 = 24000 步", 26, VC, weight=BOLD).move_to([0, -1.5, 0])
        self.say("要是一步吐一个采样点，1 秒的声音就要走 24000 步。",
                 LaggedStart(*[Create(m) for m in many], lag_ratio=0.004), FadeIn(ml), run_time=1.6)
        self.say("而 Thinker 一秒才写几十个 token。照这样生成，根本跟不上实时说话。")
        q = lab("采样点 = 连续的小数    语言模型 = 从词表里挑编号", 26, KC).move_to([0, -2.2, 0])
        self.say("还有一个难处：采样点是连续的小数，语言模型擅长的是从词表里挑一个编号。", FadeIn(q), run_time=0.8)
        self.wipe()
        # pipeline
        p1 = chip("Talker", OC, 28, w=2.4, h=1.0)
        p2 = VGroup(*[code_cell(c, SC) for c in (417, 88, 1290, 5)]).arrange(RIGHT, buff=0.08)
        p3 = chip("解码器", VC, 28, w=2.4, h=1.0)
        p4 = wave_line(WAVE, 2.6, 0.9, n=200)
        row = VGroup(p1, p2, p3, p4).arrange(RIGHT, buff=0.75).move_to([0, 0.9, 0])
        ar = VGroup(*[arrow(row[k].get_right(), row[k + 1].get_left()) for k in range(3)])
        l2 = lab("语音 token（codec 码）", 24, SC).next_to(p2, DOWN, buff=0.35)
        self.say("所以要先想办法：把声音压成很少、而且是整数编号的 token。",
                 FadeIn(p2, shift=UP * 0.2), FadeIn(l2), run_time=1.0)
        self.say("干这件事的叫音频 codec。压出来的编号，叫语音 token，或者 codec 码。",
                 Indicate(p2, color=SC), run_time=1.0)
        n1 = lab("① 写码", 26, OC).next_to(p1, DOWN, buff=0.35); n3 = lab("② 还原波形", 26, VC).next_to(p3, DOWN, buff=0.35)
        n4 = lab("③ 播放", 26, INK).next_to(p4, DOWN, buff=0.35)
        self.say("整条路分三步：Talker 写出语音 token；解码器把它还原成波形；喇叭放出来。",
                 FadeIn(p1), FadeIn(n1), GrowArrow(ar[0]), GrowArrow(ar[1]), FadeIn(p3), FadeIn(n3),
                 GrowArrow(ar[2]), Create(p4), FadeIn(n4), run_time=1.6)
        g1 = lab("Qwen2.5-Omni", 28, PURPLE, weight=BOLD); g2 = lab("Qwen3-Omni", 28, CYAN, weight=BOLD)
        gg = VGroup(g1, lab("vs", 26, INK2), g2).arrange(RIGHT, buff=0.5).move_to([0, -1.5, 0])
        self.say("这一集先讲 codec，再按这三步走，并且分清 Qwen2.5-Omni 和 Qwen3-Omni 两代哪里不同。",
                 FadeIn(gg, shift=UP * 0.2), run_time=0.8)

    # ================================================================ 2
    def s_vq(self):
        self.section("向量量化：一小段声音变成一个编号", "2")
        wl = wave_line(WAVE, 12.0, 1.0, n=500).move_to([0, 2.3, 0])
        self.say("先看 codec 的编码器：它把每一小段声音变成一个向量，这一小段叫一帧。", Create(wl), run_time=1.0)
        nf = int(CLIP_S / 0.08)
        fw = 12.0 / (CLIP_S / 0.08)
        frames = VGroup(*[Rectangle(width=fw * 0.92, height=1.2, stroke_color=OC, stroke_width=1.2,
                                    fill_color=OC, fill_opacity=0.08).move_to([-6 + fw * (k + 0.5), 2.3, 0])
                          for k in range(nf)])
        fl = lab("每 80 毫秒一帧：一秒 12.5 帧", 26, OC).move_to([0, 1.25, 0])
        self.say("Qwen3-Omni 的输出 codec 每 80 毫秒切一帧，一秒 12.5 帧。",
                 LaggedStartMap(Create, frames, lag_ratio=0.03), FadeIn(fl), run_time=1.2)
        k0 = 14
        hl = frames[k0].copy().set_fill(OC, 0.45).set_stroke(OC, 3)
        v = vec(["0.85", "0.40", "…"], OC, w=0.8).move_to([frames[k0].get_x(), 0.2, 0])
        ar = arrow(hl.get_bottom(), v.get_top(), color=OC)
        vl = lab("1920 个采样点 → 一个向量", 24, OC).next_to(v, RIGHT, buff=0.4)
        self.say("80 毫秒在 24 kHz 下是 1920 个采样点，它们被压成一个向量。",
                 FadeIn(hl), GrowArrow(ar), FadeIn(v), FadeIn(vl), run_time=1.2)
        self.say("可向量还是一串小数。要变成整数编号，靠的是码本。", Indicate(v, color=KC), run_time=0.8)
        self.wipe()
        # codebook table on the left, plane on the right
        rows = VGroup()
        for k, c in enumerate(CB1):
            rows.add(VGroup(code_cell(k, QC, w=0.6), vec([f"{c[0]:.1f}", f"{c[1]:.1f}"], QC, w=0.7)).arrange(RIGHT, buff=0.2))
        rows.arrange(DOWN, buff=0.14).move_to([-4.6, 0.5, 0])
        th = VGroup(lab("编号", 22, INK2), lab("码字", 22, INK2)).arrange(RIGHT, buff=0.75).next_to(rows, UP, buff=0.25)
        title = lab("码本：一张学好的向量表", 26, QC, weight=BOLD).next_to(th, UP, buff=0.3)
        self.say("码本就是一张事先学好的向量表：每一行叫一个码字，行号就是它的编号。",
                 FadeIn(title), FadeIn(th), LaggedStartMap(FadeIn, rows, lag_ratio=0.15), run_time=1.2)
        pl = NumberPlane(x_range=[-1, 1, 0.5], y_range=[-1, 1, 0.5], x_length=4.6, y_length=4.6,
                         background_line_style={"stroke_color": LINE, "stroke_width": 1},
                         axis_config={"stroke_color": INK2, "stroke_width": 1.5}).move_to([2.6, 0.25, 0])
        self.pl = pl
        P = lambda p: pl.c2p(p[0], p[1])
        cws = VGroup(*[Dot(P(c), radius=0.09, color=QC) for c in CB1])
        cwl = VGroup(*[M(str(k), 20, QC).next_to(cws[k], (UL if k == 0 else UR) if c[1] > 0 else DR, buff=0.06) for k, c in enumerate(CB1)])
        self.say("玩具例子：向量只有 2 维，就是平面上的一个点。码本 4 个码字，编号 0 到 3。",
                 Create(pl), FadeIn(cws), FadeIn(cwl), run_time=1.4)
        xd = Dot(P(X), radius=0.1, color=OC)
        xl = M("(0.85, 0.40)", 20, OC).next_to(xd, RIGHT, buff=0.15).shift(UP * 0.15)
        self.say("现在来了一帧，它的向量是 (0.85, 0.40)。", GrowFromCenter(xd), FadeIn(xl), run_time=0.8)
        ls = VGroup(*[DashedLine(P(X), P(c), color=INK2, stroke_width=2) for c in CB1])
        dl = VGroup(*[M(f"{d:.2f}", 18, INK).move_to(rows[k].get_right() + RIGHT * 0.55) for k, d in enumerate(D1)])
        self.say("量化就是找离它最近的码字。四个距离里，到 0 号的 0.36 最近。",
                 LaggedStartMap(Create, ls, lag_ratio=0.15), LaggedStartMap(FadeIn, dl, lag_ratio=0.15), run_time=1.4)
        self.play_more(ls[0].animate.set_color(OC).set_stroke(width=3.5), FadeOut(ls[1:]),
                       rows[0].animate.set_opacity(1), dl[0].animate.set_color(OC), run_time=0.6)
        box0 = SurroundingRectangle(rows[0], color=OC, buff=0.07)
        store = VGroup(lab("这一帧只存：", 26), code_cell(0, OC, w=0.7, h=0.5, size=22)).arrange(RIGHT, buff=0.25
                                                                                                 ).move_to([-4.3, -1.9, 0])
        self.say("于是这一帧只用存一个整数：0。解码时查表，取回码字 (0.5, 0.5)。",
                 Create(box0), FadeIn(store, shift=UP * 0.2), run_time=1.0)
        err = Arrow(P(CB1[0]), P(X), buff=0, color=SC, stroke_width=4, max_tip_length_to_length_ratio=0.3)
        el = M("误差 (0.35, −0.10)", 20, SC).next_to(err, DOWN, buff=0.15)
        self.say("代价是误差：原来的点和取回的点差了 (0.35, −0.10)，长度 0.36。",
                 GrowArrow(err), FadeIn(el), run_time=1.0)
        self.rvq_keep = VGroup(pl, cws, cwl, xd, xl, err, el)
        self.carry = list(self.rvq_keep)
        self.say("想更准，就把码本做大、码字排得更密。可每多记 1 个比特，码本就要翻一倍。")
        self.say("精度要求一高，一张码本会大到存不下，也学不动。")
        mis = lab("常见误解：codec 码 = 音素或拼音", 28, RED, weight=BOLD).move_to([-3.6, -1.9, 0])
        self.say("常见误解：codec 码就是音素或拼音。不是，码字是训练出来的，没人给它们起名字。",
                 FadeOut(store), FadeIn(mis, shift=UP * 0.2), run_time=0.8)
        self.play_more(FadeOut(VGroup(rows, th, title, box0, dl, mis, ls[0])), run_time=0.5)

    # ================================================================ 3
    def s_rvq(self):
        self.section("残差向量量化 RVQ：一层一层补误差", "3")
        pl = self.pl
        P = lambda p: pl.c2p(p[0], p[1])
        keep = self.rvq_keep
        self.add(*[m for m in keep if m not in self.mobjects])
        xd, xl = keep[3], keep[4]
        lay = VGroup()
        self.say("解决办法：不指望一张表一步到位，而是用好几张小表，一层一层补。")
        r1t = lab("第 1 层的残差", 26, SC).move_to([-4.0, 2.3, 0])
        r1v = M("(0.35, −0.10)", 24, SC).next_to(r1t, DOWN, buff=0.2)
        self.say("第 1 层量化后剩下的误差 (0.35, −0.10)，叫残差。", FadeIn(r1t), FadeIn(r1v), run_time=0.8)
        # zoom: second plane for the residual, finer codebook
        pl2 = NumberPlane(x_range=[-0.5, 0.5, 0.25], y_range=[-0.5, 0.5, 0.25], x_length=3.6, y_length=3.6,
                          background_line_style={"stroke_color": LINE, "stroke_width": 1},
                          axis_config={"stroke_color": INK2, "stroke_width": 1.5}).move_to([-3.6, -0.35, 0])
        P2 = lambda p: pl2.c2p(p[0], p[1])
        c2 = VGroup(*[Dot(P2(c), radius=0.08, color=PURPLE) for c in CB2])
        c2l = VGroup(*[M(str(k), 18, PURPLE).next_to(c2[k], UR if c[1] > 0 else DR, buff=0.05) for k, c in enumerate(CB2)])
        rv = Arrow(P2([0, 0]), P2(R1), buff=0, color=SC, stroke_width=4, max_tip_length_to_length_ratio=0.3)
        self.say("第 2 层的码本更细、更小，专门量化这个残差。", Create(pl2), TransformFromCopy(keep[5], rv),
                 FadeIn(c2), FadeIn(c2l), run_time=1.4)
        l2 = DashedLine(P2(R1), P2(CB2[i2]), color=PURPLE, stroke_width=3)
        self.say("离它最近的是 3 号：(0.25, −0.25)。", Create(l2), Indicate(c2[i2], color=PURPLE, scale_factor=1.6), run_time=1.0)
        r2a = Arrow(P2(CB2[i2]), P2(R1), buff=0, color=SC, stroke_width=4, max_tip_length_to_length_ratio=0.35)
        r2l = M("新残差 (0.10, 0.15)", 20, SC).move_to([-3.6, -2.4, 0])
        self.say("新残差是 (0.10, 0.15)，长度从 0.36 降到 0.18。", ReplacementTransform(l2, r2a), FadeIn(r2l), run_time=1.0)
        r3l = M("第 3 层：取 0 号 (0.1, 0.1)，剩 (0.00, 0.05)", 20, CYAN).move_to([-3.4, 1.6, 0])
        self.say("第 3 层的码本再小一圈，取 0 号 (0.1, 0.1)，剩下 (0.00, 0.05)，长度只有 0.05。",
                 FadeOut(r1t), FadeOut(r1v), FadeIn(r3l), run_time=0.8)
        self.wipe(keep=[pl, xd, xl])
        # reconstruct: tip to tail on main plane
        a1 = Arrow(P([0, 0]), P(CB1[i1]), buff=0, color=QC, stroke_width=5, max_tip_length_to_length_ratio=0.15)
        a2 = Arrow(P(CB1[i1]), P(CB1[i1] + CB2[i2]), buff=0, color=PURPLE, stroke_width=5, max_tip_length_to_length_ratio=0.3)
        a3 = Arrow(P(CB1[i1] + CB2[i2]), P(REC), buff=0, color=CYAN, stroke_width=5, max_tip_length_to_length_ratio=0.4)
        eq = VGroup(M("(0.5, 0.5)", 24, QC), M("+ (0.25, −0.25)", 24, PURPLE), M("+ (0.1, 0.1)", 24, CYAN),
                    M("= (0.85, 0.35)", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([-3.6, 1.0, 0])
        self.say("解码时，把每层取回的码字首尾相接加起来。", GrowArrow(a1), FadeIn(eq[0]), run_time=1.0)
        self.play_more(GrowArrow(a2), FadeIn(eq[1]), run_time=0.8)
        self.play_more(GrowArrow(a3), FadeIn(eq[2]), run_time=0.8)
        self.say("得到 (0.85, 0.35)，和原来的 (0.85, 0.40) 只差 0.05。", FadeIn(eq[3]), Indicate(xd, color=OC), run_time=1.0)
        ids = VGroup(lab("这一帧存 3 个编号：", 26), code_cell(0, QC, w=0.6, h=0.5, size=22),
                     code_cell(3, PURPLE, w=0.6, h=0.5, size=22), code_cell(0, CYAN, w=0.6, h=0.5, size=22)
                     ).arrange(RIGHT, buff=0.2).move_to([-3.4, -1.0, 0])
        self.say("这一帧现在存 3 个编号：0、3、0。", FadeIn(ids, shift=UP * 0.2), run_time=0.8)
        cmb = lab("3 张表 × 4 行 = 12 个码字    能拼出 4 × 4 × 4 = 64 种", 24, OC).move_to([-2.0, -2.1, 0])
        self.say("三张表各 4 行，一共只存 12 个码字，却能拼出 4 × 4 × 4 = 64 种组合。", FadeIn(cmb), run_time=0.8)
        self.say("这就叫残差向量量化，缩写 RVQ。前面的层粗，管大轮廓；后面的层细，补细节。")
        self.wipe()
        # real Qwen3-Omni numbers
        grid = VGroup()
        cols = [QC, PURPLE, CYAN, VC, LIME, OC, KC, SC]
        for li in range(Q3_LAYERS):
            grid.add(VGroup(M(f"{li:>2}", 16, INK2),
                            Rectangle(width=4.6, height=0.2, stroke_width=0,
                                      fill_color=cols[li % 8], fill_opacity=max(0.2, 0.9 - li * 0.045))).arrange(RIGHT, buff=0.15))
        grid.arrange(DOWN, buff=0.06).move_to([-3.4, 0.25, 0])
        gl = lab("16 层码本，每层 2048 行", 24, INK).next_to(grid, UP, buff=0.2)
        self.say("真实的 Qwen3-Omni：16 层，每层码本 2048 行。", LaggedStartMap(FadeIn, grid, lag_ratio=0.06), FadeIn(gl),
                 run_time=1.4)
        b1 = lab("2048 = 2¹¹ → 一个编号 11 比特", 26, INK).move_to([2.9, 2.0, 0])
        b2 = lab("16 × 11 = 176 比特 / 帧", 26, OC, weight=BOLD).move_to([2.9, 1.25, 0])
        self.say("2048 是 2 的 11 次方，一个编号 11 比特。一帧 16 个编号，就是 176 比特。", FadeIn(b1), FadeIn(b2), run_time=1.0)
        b3 = lab("一张表：2¹⁷⁶ 行    RVQ：16 × 2048 = 32768 行", 24, CYAN).move_to([2.9, 0.4, 0])
        self.say("要是只用一张表，得有 2 的 176 次方行；RVQ 只要 16 × 2048 = 32768 行。", FadeIn(b3), run_time=0.8)
        b4 = lab("12.5 帧 × 176 = 2200 比特/秒", 26, VC).move_to([2.9, -0.5, 0])
        self.say("算压缩率：每秒 12.5 帧，乘 176 比特，是每秒 2200 比特。", FadeIn(b4), run_time=0.8)
        b5 = lab("原始波形：24000 × 16 = 384000 比特/秒", 24, INK2).move_to([2.9, -1.25, 0])
        b6 = lab("约 175 倍", 34, OC, weight=BOLD).move_to([2.9, -2.05, 0])
        self.say("原始波形每秒 24000 个点，每个 16 比特，是 384000 比特：差了约 175 倍。",
                 FadeIn(b5), FadeIn(b6, scale=1.2), run_time=1.0)
        self.wipe()
        o1 = chip("Qwen2.5-Omni codec", PURPLE, 28, w=5.6, h=0.9).move_to([-3.3, 1.6, 0])
        o2 = chip("Qwen3-Omni codec", CYAN, 28, w=5.6, h=0.9).move_to([3.3, 1.6, 0])
        f1 = VGroup(lab("1 层码本，约 8 千个码字", 24), lab("每 20 毫秒 1 个码", 24), lab("一秒 50 个", 24, OC)
                    ).arrange(DOWN, buff=0.3).next_to(o1, DOWN, buff=0.45)
        f2 = VGroup(lab("16 层码本，每层 2048", 24), lab("每 80 毫秒 1 帧 = 16 个码", 24), lab("一秒 12.5 帧", 24, OC)
                    ).arrange(DOWN, buff=0.3).next_to(o2, DOWN, buff=0.45)
        self.say("上一代 Qwen2.5-Omni 的 codec 不一样：只有一层码本，大约 8 千个码字。",
                 FadeIn(o1), FadeIn(f1[0]), FadeIn(o2), FadeIn(f2[0]), run_time=1.0)
        self.say("它每 20 毫秒出一个码，一秒 50 个；Qwen3-Omni 一秒 12.5 帧，每帧 16 个码。",
                 FadeIn(f1[1:]), FadeIn(f2[1:]), run_time=1.0)
        self.say("一层码本装下的细节有限，所以上一代后面要靠一个更重的模型把声音补全，第 6 节讲。")
        il = lab("面试一句话：codec 把波形压成离散编号；RVQ 用多层小码本逐层量化残差", 24, OC, weight=BOLD
                 ).move_to([0, -1.9, 0])
        if il.width > 12.6:
            il.scale_to_fit_width(12.6)
        self.say("面试这样说：codec 把波形压成离散编号；RVQ 用多层小码本逐层量化残差。", FadeIn(il, shift=UP * 0.2), run_time=0.8)

    # ================================================================ 4
    def s_talker25(self):
        self.section("Qwen2.5-Omni 的 Talker：双轨输入", "4")
        tk = chip("Talker  24 层 · 宽 896", OC, 26, w=4.6, h=0.9).move_to([3.4, 1.9, 0])
        th = chip("Thinker  28 层 · 宽 3584", QC, 26, w=4.6, h=0.9).move_to([-3.4, 1.9, 0])
        self.say("现在看第一步：Talker 怎么写出码。它也是一个只看左边的 Transformer，一步生成一个。",
                 FadeIn(tk), run_time=0.8)
        self.say("Qwen2.5-Omni 的 Talker 有 24 层，宽 896；比 Thinker 的 28 层、宽 3584 小得多。",
                 FadeIn(th), run_time=0.8)
        self.play_more(FadeOut(th), FadeOut(tk),
                       run_time=0.6)
        # two tracks
        tx = lab("文字轨", 26, QC, weight=BOLD).move_to([-5.6, 1.2, 0])
        cx = lab("语音轨", 26, OC, weight=BOLD).move_to([-5.6, -0.6, 0])
        self.say("它叫双轨：每一步同时吃两条轨道的信息。", FadeIn(tx), FadeIn(cx), run_time=0.8)
        h = vec(["0.3", "−1.2", "…", "0.7"], PURPLE).move_to([-2.3, 1.55, 0])
        e = vec(["0.1", "0.4", "…", "−0.2"], QC).move_to([-2.3, 0.85, 0])
        hl = lab("隐状态（最后一层）", 22, PURPLE).next_to(h, RIGHT, buff=0.3)
        el = lab("字的词向量", 22, QC).next_to(e, RIGHT, buff=0.3)
        word = lab("下一个字：「好」", 26, INK).move_to([-2.3, 2.3, 0])
        self.say("文字轨：Thinker 写出的下一个字，带两样东西：最后一层的隐状态，和这个字自己的词向量。",
                 FadeIn(word), FadeIn(h, shift=RIGHT * 0.2), FadeIn(hl), FadeIn(e, shift=RIGHT * 0.2), FadeIn(el),
                 run_time=1.2)
        c = vec(["−0.5", "0.2", "…", "0.9"], OC).move_to([-2.3, -0.6, 0])
        cl = lab("上一步的码 417 查表", 22, OC).next_to(c, RIGHT, buff=0.3)
        self.say("语音轨：Talker 上一步刚生成的码，比如 417，查表变成一个向量。",
                 FadeIn(c, shift=RIGHT * 0.2), FadeIn(cl), run_time=1.0)
        s = vec(["−0.1", "−0.6", "…", "1.4"], INK2).move_to([-2.3, -1.65, 0])
        sl = lab("相加：3584 维", 22, INK).next_to(s, RIGHT, buff=0.3)
        self.say("三个向量都是 3584 维，直接相加。", TransformFromCopy(VGroup(h, e, c), s), FadeIn(sl), run_time=1.4)
        pj = chip("线性层 3584 → 896", INK2, 22, w=3.4, h=0.6).move_to([3.7, -1.65, 0])
        a1 = arrow(sl.get_right(), pj.get_left())
        tkb = chip("Talker", OC, 26, w=2.2, h=0.8).move_to([3.7, -0.4, 0])
        a2 = arrow(pj.get_top(), tkb.get_bottom())
        self.say("再用一个线性层压到 896 维，送进 Talker。", GrowArrow(a1), FadeIn(pj), GrowArrow(a2), FadeIn(tkb), run_time=1.0)
        out = VGroup(*[Rectangle(width=0.12, height=0.1 + 0.9 * v, stroke_width=0, fill_color=OC, fill_opacity=0.8)
                       for v in np.abs(np.sin(np.arange(24) * 1.7)) ** 3]).arrange(RIGHT, buff=0.03, aligned_edge=DOWN
                                                                                    ).move_to([3.7, 0.95, 0])
        out[9].set_fill(KC, 1).stretch_to_fit_height(1.1, about_edge=DOWN)
        a3 = arrow(tkb.get_top(), out.get_bottom())
        ol = lab("8448 个候选里挑下一个码", 22, OC).next_to(out, UP, buff=0.2)
        self.say("Talker 输出一张分数表，从 8448 个候选里挑出下一个码。", GrowArrow(a3), FadeIn(out), FadeIn(ol), run_time=1.0)
        self.wipe()
        # why hidden states / why token
        q1 = lab("为什么要隐状态？", 30, PURPLE, weight=BOLD).move_to([-3.4, 2.4, 0])
        q1a = VGroup(lab("说话要提前知道语气", 24), lab("文字还没写完", 24), lab("隐状态里已经有态度", 24)
                     ).arrange(DOWN, buff=0.25).next_to(q1, DOWN, buff=0.35)
        self.say("为什么要隐状态？说话得提前定下语气，而文字是一个字一个字出来的。", FadeIn(q1), FadeIn(q1a[:2]), run_time=0.8)
        self.say("隐状态里带着整句话的态度，文字还没写完，Talker 就能用上。", FadeIn(q1a[2]), run_time=0.6)
        q2 = lab("为什么还要字本身？", 30, QC, weight=BOLD).move_to([3.4, 2.4, 0])
        sp = Axes(x_range=[0, 1], y_range=[0, 1], x_length=3.2, y_length=2.2, tips=False,
                  axis_config={"stroke_color": LINE}).move_to([3.4, 0.3, 0])
        d1 = Dot(sp.c2p(0.62, 0.6), color=QC); d2 = Dot(sp.c2p(0.7, 0.68), color=QC)
        w1 = lab("高兴", 22, QC).next_to(d1, LEFT, buff=0.12); w2 = lab("开心", 22, QC).next_to(d2, RIGHT, buff=0.12)
        sl2 = lab("意思近 → 隐状态近", 22, INK).next_to(sp, DOWN, buff=0.15)
        self.say("还要字本身，是因为隐状态按意思排，不按读音排。", FadeIn(q2), Create(sp), run_time=0.8)
        self.say("比如「高兴」和「开心」意思很近，隐状态可能挨在一起，可读音完全不同。",
                 FadeIn(d1), FadeIn(d2), FadeIn(w1), FadeIn(w2), FadeIn(sl2), run_time=1.0)
        self.say("给它确切的字，读音才不会念错。这两条理由都写在技术报告里。")
        self.wipe()
        # rhythm: one text token per step, then pad
        txt = ["你", "好", "，", "很", "高兴", "结束", "空", "空", "空"]
        tcol = [QC] * 5 + [KC] + [MUTED] * 3
        cols = VGroup()
        for k in range(9):
            a = chip(txt[k], tcol[k], 20, w=0.95, h=0.5, fo=0.25)
            b = code_cell(["417", "88", "1290", "5", "730", "61", "902", "33", "…"][k], OC, w=0.95, h=0.5, size=18)
            cols.add(VGroup(a, b).arrange(DOWN, buff=0.18))
        cols.arrange(RIGHT, buff=0.18).move_to([0.6, 0.9, 0])
        rl = VGroup(lab("文字轨", 22, QC), lab("语音轨", 22, OC)).arrange(DOWN, buff=0.48).next_to(cols, LEFT, buff=0.3)
        self.say("节奏是这样的：每一步读进一个文字位置，同时吐出一个码。", FadeIn(rl),
                 LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cols[:5]], lag_ratio=0.2), run_time=1.4)
        self.say("字读完了，先放一个结束标记，之后文字轨一直填占位的空白，Talker 接着说。",
                 LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cols[5:]], lag_ratio=0.2), run_time=1.2)
        eos = lab("直到 Talker 自己输出结束码", 24, OC).move_to([0.6, -0.4, 0])
        self.say("一直说到 Talker 自己输出结束码为止。", FadeIn(eos), run_time=0.6)
        al = lab("不需要字和声音逐字对齐的标注", 26, VC, weight=BOLD).move_to([0.6, -1.3, 0])
        self.say("一个字往往要念好几个码。报告说，这样训练不需要字和声音逐字对齐的标注，数据好准备得多。",
                 FadeIn(al, shift=UP * 0.2), run_time=0.8)
        vo = lab("音色：还原波形时由说话人向量 + 参考声音决定", 24, PURPLE).move_to([0.6, -2.1, 0])
        self.say("那音色由谁定？Talker 管说什么、怎么说；具体是谁的声音，在还原波形时用说话人向量和一段参考声音来定。",
                 FadeIn(vo), run_time=0.8)

    # ================================================================ 5
    def s_talker3(self):
        self.section("Qwen3-Omni 的 Talker：多码本 + MTP", "5")
        moe = chip("Talker  MoE  3B 总参数 · 每 token 激活 0.3B", CYAN, 26, w=8.4, h=0.9).move_to([0, 2.3, 0])
        self.say("Qwen3-Omni 的 Talker 改了很多。先看大小：它是 MoE，总参数 3B，每个 token 只激活 0.3B。",
                 FadeIn(moe, shift=DOWN * 0.2), run_time=0.8)
        ex = VGroup(*[Square(0.2, stroke_width=1, stroke_color=LINE, fill_color=CYAN, fill_opacity=0.12) for _ in range(128)]
                    ).arrange_in_grid(rows=4, cols=32, buff=0.05).move_to([0, 0.9, 0])
        on = [3, 17, 40, 77, 101, 122]
        el = lab("20 层 · 宽 1024 · 每层 128 个专家，每次选 6 个", 24).next_to(ex, DOWN, buff=0.3)
        self.say("20 层，宽 1024；每层 128 个专家，每个 token 只用其中 6 个。",
                 FadeIn(ex), FadeIn(el), run_time=1.0)
        self.play_more(*[ex[k].animate.set_fill(OC, 0.9) for k in on], run_time=0.6)
        self.wipe(keep=[moe])
        # change 1: text track
        c1 = lab("变化一：文字轨只用字的词向量", 28, QC, weight=BOLD).move_to([0, 1.4, 0])
        old = VGroup(vec(["0.3", "…"], PURPLE), lab("隐状态", 22, PURPLE)).arrange(RIGHT, buff=0.2)
        new = VGroup(vec(["0.1", "…"], QC), lab("词向量", 22, QC)).arrange(RIGHT, buff=0.2)
        VGroup(old, new).arrange(RIGHT, buff=1.6).move_to([0, 0.4, 0])
        cross = Cross(old, stroke_color=RED, stroke_width=4)
        self.say("第一个变化：文字轨不再用 Thinker 的隐状态，只用字的词向量。",
                 FadeIn(c1), FadeIn(old), FadeIn(new), Create(cross), run_time=1.0)
        r1 = lab("对文字来说，编号和词向量信息等价", 24).move_to([0, -0.6, 0])
        self.say("报告给的理由：对文字来说，编号和词向量的信息是等价的，隐状态没多给什么。", FadeIn(r1), run_time=0.6)
        self.wipe(keep=[moe])
        th = chip("Thinker", QC, 26, w=2.2, h=0.8).move_to([-5.0, 0.8, 0])
        mods = VGroup(*[chip(t, c, 22, w=2.2, h=0.6) for t, c in (("检索", LIME), ("函数调用", PURPLE), ("安全过滤", RED))]
                      ).arrange(DOWN, buff=0.18).move_to([-1.3, 0.8, 0])
        tk = chip("Talker", CYAN, 26, w=2.2, h=0.8).move_to([2.4, 0.8, 0])
        a1 = arrow(th.get_right(), mods.get_left()); a2 = arrow(mods.get_right(), tk.get_left())
        self.say("好处是解耦：Thinker 写出的字，可以先经过检索、函数调用、安全过滤，再交给 Talker 念。",
                 FadeIn(th), GrowArrow(a1), LaggedStartMap(FadeIn, mods, lag_ratio=0.2), GrowArrow(a2), FadeIn(tk),
                 run_time=1.4)
        sp1 = lab("系统提示 A：说什么", 22, QC).next_to(th, DOWN, buff=0.9)
        sp2 = lab("系统提示 B：用什么声音、腔调", 22, CYAN).next_to(tk, DOWN, buff=0.9)
        self.say("Thinker 和 Talker 还能用各自的系统提示：一个管说什么，一个管用什么声音、什么腔调说。",
                 FadeIn(sp1), FadeIn(sp2), run_time=0.8)
        mm = lab("输入里的声音、画面：仍读 Thinker 中间一层的隐状态", 24, PURPLE).move_to([0, -1.9, 0])
        self.say("但对输入里的声音和画面，Talker 仍然读 Thinker 中间一层的隐状态，比如做语音翻译时保住原说话人的语气。",
                 FadeIn(mm, shift=UP * 0.2), run_time=0.8)
        self.wipe()
        # change 2: multi-codebook frame + MTP
        self.play(FadeOut(moe), run_time=0.3)
        c2 = lab("变化二：每一步出一整帧，16 个码", 28, OC, weight=BOLD).move_to([2.9, 2.65, 0])
        bb = chip("Talker 主干", CYAN, 24, w=2.6, h=0.9).move_to([-4.6, 0.6, 0])
        col = VGroup(*[code_cell("", OC if k == 0 else PURPLE, w=1.0, h=0.25, fo=0.08) for k in range(16)]
                     ).arrange(DOWN, buff=0.04).move_to([-1.4, 0.35, 0])
        self.say("第二个变化：每一步要出一整帧，16 个码。", FadeIn(c2), FadeIn(bb), FadeIn(col), run_time=0.8)
        vals = [417, 1033, 12, 1877, 640, 205, 1500, 9, 722, 1311, 56, 2001, 380, 947, 1600, 118]
        assert all(0 <= v < 2048 for v in vals)
        c0 = code_cell(vals[0], OC, w=1.0, h=0.25, size=14, fo=0.6).move_to(col[0])
        a0 = arrow(bb.get_right(), col[0].get_left(), color=OC)
        l0 = lab("第 0 层：3072 个候选（2048 个码字 + 特殊标记）", 22, OC).move_to([3.4, 2.0, 0])
        self.say("主干每步只预测第 0 层的码：从 3072 个候选里挑，其中 2048 个是码字，其余是特殊标记。",
                 GrowArrow(a0), FadeIn(c0), FadeIn(l0), run_time=1.0)
        mtp = chip("MTP  5 层 · 8000 万参数", PURPLE, 22, w=3.6, h=0.8).move_to([2.6, 0.5, 0])
        self.say("剩下 15 层交给一个小模块，叫 MTP，多 token 预测。它只有 5 层，8000 万参数。", FadeIn(mtp), run_time=0.8)
        ain = arrow(c0.get_right(), mtp.get_left(), color=PURPLE)
        self.say("MTP 拿主干最后一层的输出和第 0 层的码，一层一层往下猜：第 1 层、第 2 层，一直到第 15 层。",
                 GrowArrow(ain), run_time=0.6)
        cs = [code_cell(vals[k], PURPLE, w=1.0, h=0.25, size=14, fo=0.5).move_to(col[k]) for k in range(1, 16)]
        self.play_more(LaggedStart(*[FadeIn(c, shift=LEFT * 0.3) for c in cs], lag_ratio=0.25), run_time=2.4)
        hd = lab("15 个输出头 · 固定 15 步", 24, PURPLE).next_to(mtp, DOWN, buff=0.35)
        self.say("每一层有自己的输出头，一共 15 个。步数固定是 15 步，显存好预先分好，跑得快。", FadeIn(hd), run_time=0.6)
        frame = VGroup(c0, *cs)
        self.wipe(keep=[c2, frame, col])
        # next input = sum of 16 embeddings + next text embedding
        self.play(VGroup(col, frame).animate.move_to([-5.0, 0.2, 0]), run_time=0.6)
        embs = VGroup(*[Rectangle(width=1.6, height=0.12, stroke_width=0, fill_color=OC if k == 0 else PURPLE,
                                  fill_opacity=0.7) for k in range(16)]).arrange(DOWN, buff=0.05).move_to([-2.6, 0.2, 0])
        sm = Rectangle(width=1.6, height=0.4, stroke_width=0, fill_color=OC, fill_opacity=0.85).move_to([-0.2, 0.2, 0])
        sl = lab("16 个向量相加", 22, OC).next_to(sm, UP, buff=0.2)
        self.say("下一步的输入：把这一帧 16 个码各自查表，得到 16 个向量，加在一起。",
                 TransformFromCopy(frame, embs), run_time=1.0)
        self.play_more(ReplacementTransform(embs, sm), FadeIn(sl), run_time=0.8)
        tw = Rectangle(width=1.6, height=0.4, stroke_width=0, fill_color=QC, fill_opacity=0.85).move_to([-0.2, -0.8, 0])
        twl = lab("+ 下一个字的词向量", 22, QC).next_to(tw, DOWN, buff=0.15)
        nx = chip("下一步输入", CYAN, 22, w=2.4, h=0.7).move_to([3.0, -0.3, 0])
        self.say("再加上下一个字的词向量，就是主干下一步的输入。", FadeIn(tw), FadeIn(twl), run_time=0.6)
        self.play_more(GrowArrow(arrow(VGroup(sm, tw).get_right() + RIGHT * 0.1, nx.get_left())), FadeIn(nx), run_time=0.5)
        self.wipe()
        # step rate
        bar25 = VGroup(*[Rectangle(width=0.2, height=0.5, stroke_width=0, fill_color=PURPLE, fill_opacity=0.85)
                         for _ in range(50)]).arrange(RIGHT, buff=0.03).move_to([0.6, 1.4, 0])
        bar3 = VGroup(*[Rectangle(width=0.2 * 4 + 0.03 * 3, height=0.5, stroke_width=0, fill_color=CYAN, fill_opacity=0.85)
                        for _ in range(12)]).arrange(RIGHT, buff=0.03)
        half = Rectangle(width=(0.2 * 4 + 0.03 * 3) / 2, height=0.5, stroke_width=0, fill_color=CYAN, fill_opacity=0.85)
        bar3 = VGroup(*bar3, half).arrange(RIGHT, buff=0.03).move_to([0.6, 0.2, 0]).align_to(bar25, LEFT)
        VGroup(bar25, bar3).scale_to_fit_width(9.2).move_to([1.7, 0.8, 0])
        l25 = lab("2.5：50 步/秒", 24, PURPLE).next_to(bar25, LEFT, buff=0.3)
        l3 = lab("3：12.5 步/秒", 24, CYAN).next_to(bar3, LEFT, buff=0.3).align_to(l25, RIGHT)
        self.say("算一下 1 秒声音要走几步：上一代 Talker 要走 50 步，这一代的大模型只走 12.5 步。",
                 FadeIn(l25), LaggedStartMap(FadeIn, bar25, lag_ratio=0.02), FadeIn(l3),
                 LaggedStartMap(FadeIn, bar3, lag_ratio=0.05), run_time=1.6)
        k4 = lab("大模型少走 4 倍的步，细节交给又小又快的 MTP", 26, OC, weight=BOLD).move_to([0, -0.9, 0])
        self.say("大模型少走 4 倍的步，细节交给又小又快的 MTP。", FadeIn(k4, shift=UP * 0.2), run_time=0.8)
        spk = lab("声音：开头放一个说话人编号（Chelsie、Ethan、Aiden）", 24, PURPLE).move_to([0, -1.8, 0])
        self.say("用谁的声音，由开头的一个说话人编号决定，比如 Chelsie、Ethan、Aiden。", FadeIn(spk), run_time=0.8)
        self.wipe()
        il = VGroup(lab("面试一句话", 28, OC, weight=BOLD),
                    lab("Qwen3-Omni 的 Talker：MoE 主干每 80 毫秒预测第 0 层码", 26),
                    lab("MTP 补齐剩下 15 层残差码；文字只读词向量", 26)).arrange(DOWN, buff=0.35).move_to([0, 0.6, 0])
        self.say("面试这样说：主干每 80 毫秒预测第 0 层码，MTP 补齐剩下 15 层；文字只读词向量。",
                 FadeIn(il, shift=UP * 0.2), run_time=0.8)

    # ================================================================ 6
    def s_dit(self):
        self.section("码怎么变回声音：Qwen2.5-Omni 用扩散", "6")
        st = VGroup(chip("码 50/秒", SC, 24, w=2.4, h=0.8), chip("mel 图 100 列/秒", PURPLE, 24, w=3.2, h=0.8),
                    chip("波形 24000/秒", VC, 24, w=3.0, h=0.8)).arrange(RIGHT, buff=1.6).move_to([0, 2.3, 0])
        aa = VGroup(arrow(st[0].get_right(), st[1].get_left()), arrow(st[1].get_right(), st[2].get_left()))
        al = VGroup(lab("DiT", 22, INK2).next_to(aa[0], UP, buff=0.08), lab("BigVGAN", 22, INK2).next_to(aa[1], UP, buff=0.08))
        self.say("第二步：把码还原成波形。先看上一代，分两段：码先变 mel 图，mel 图再变波形。",
                 LaggedStart(FadeIn(st[0]), GrowArrow(aa[0]), FadeIn(st[1]), GrowArrow(aa[1]), FadeIn(st[2]), lag_ratio=0.3),
                 FadeIn(al), run_time=1.6)
        im = mel_image(MEL, 2.6).move_to([0, 0.15, 0])
        im.stretch_to_fit_width(9.0)
        tl = lab("时间 →", 22, INK2).next_to(im, DOWN, buff=0.12)
        fl = lab("频率", 22, INK2).next_to(im, LEFT, buff=0.15)
        self.say("mel 图前两集见过：横轴时间，纵轴频率，颜色越亮能量越大。", FadeIn(im), FadeIn(tl), FadeIn(fl), run_time=1.0)
        self.say("这里每 10 毫秒一列，每列 80 个数。")
        rep = lab("每个码复制一遍，对上两列：50 × 2 = 100", 24, SC).move_to([0, -1.9, 0])
        self.say("码一秒 50 个，mel 一秒 100 列：所以每个码先复制一遍，正好对上两列。", FadeIn(rep), run_time=0.8)
        self.wipe()
        # DiT + flow matching toy
        dit = chip("DiT：做扩散生成的 Transformer · 22 层", PURPLE, 24, w=7.0, h=0.8).move_to([0, 2.4, 0])
        self.say("码变 mel 用的是 DiT，一个专门做扩散生成的 Transformer；训练方法叫流匹配。", FadeIn(dit), run_time=0.8)
        ax = NumberPlane(x_range=[-2, 2, 1], y_range=[-1.3, 1.3, 1], x_length=7.2, y_length=4.0,
                         background_line_style={"stroke_color": LINE, "stroke_width": 1},
                         axis_config={"stroke_color": LINE}).move_to([0, -0.1, 0])
        rng = np.random.default_rng(3)
        x0s = np.clip(rng.normal(0, 0.55, size=(40, 2)) + np.array([-0.9, -0.3]), [-1.9, -1.2], [1.9, 1.0])
        x1s = np.stack([np.linspace(0.6, 1.7, 40), 0.25 * np.sin(np.linspace(0, 6, 40)) + 0.55], axis=1)
        dots = VGroup(*[Dot(ax.c2p(*p), radius=0.05, color=INK2) for p in x0s])
        self.say("流匹配的想法：从一团纯噪声出发，模型告诉每个点该往哪走、走多快。", Create(ax), FadeIn(dots), run_time=1.2)
        tgt = VGroup(*[Dot(ax.c2p(*p), radius=0.05, color=OC, fill_opacity=0.35) for p in x1s])
        self.play_more(FadeIn(tgt), run_time=0.5)
        field = VGroup()
        for gx in np.linspace(-1.8, 1.8, 7):
            for gy in np.linspace(-1.0, 1.0, 4):
                v = (np.array([1.15, 0.55]) - np.array([gx, gy])) * 0.22
                field.add(Arrow(ax.c2p(gx, gy), ax.c2p(gx + v[0], gy + v[1]), buff=0, color=PURPLE, stroke_width=2,
                                max_tip_length_to_length_ratio=0.35))
        self.say("在玩具平面上看：每个位置都有一个速度箭头，指向数据该在的地方。", LaggedStartMap(GrowArrow, field, lag_ratio=0.02),
                 run_time=1.2)
        traj = []
        for s in range(1, 11):
            t = s / 10
            traj.append(AnimationGroup(*[d.animate.move_to(ax.c2p(*((1 - t) * a + t * b))) for d, a, b in zip(dots, x0s, x1s)]))
        stp = M("第 0 步", 24, OC).move_to([4.9, 1.6, 0])
        self.say("沿着箭头走 10 小步，噪声就变成了数据。", FadeIn(stp), run_time=0.4)
        for s, tr in enumerate(traj, 1):
            self.play_more(tr, Transform(stp, M(f"第 {s} 步", 24, OC).move_to([4.9, 1.6, 0])), run_time=0.32)
        self.play_more(dots.animate.set_color(OC), run_time=0.3)
        self.say("真实里，每个点是一整张 mel 图。码在这里当条件：它告诉 DiT，这一段该念什么。")
        self.wipe()
        # BigVGAN
        v1 = mel_image(MEL[:, 100:110], 2.0).move_to([-4.2, 0.6, 0]); v1.stretch_to_fit_width(2.0)
        v1l = lab("10 列 mel", 22, PURPLE).next_to(v1, DOWN, buff=0.15)
        bg = chip("BigVGAN 声码器", VC, 24, w=3.0, h=0.8).move_to([-0.6, 0.6, 0])
        wv = wave_line(WAVE[100 * 240:110 * 240], 3.6, 1.6, n=300).move_to([3.8, 0.6, 0])
        wvl = lab("2400 个采样点", 22, VC).next_to(wv, DOWN, buff=0.15)
        self.say("接着 BigVGAN 声码器把 mel 变成波形：每一列 mel 变成 240 个采样点。",
                 FadeIn(v1), FadeIn(v1l), FadeIn(bg), Create(wv), FadeIn(wvl),
                 GrowArrow(arrow(v1.get_right(), bg.get_left())), GrowArrow(arrow(bg.get_right(), wv.get_left())), run_time=1.4)
        ck = lab("100 列 × 240 = 24000：正好 1 秒", 26, OC, weight=BOLD).move_to([0, -1.5, 0])
        self.say("一秒 100 列，乘 240，正好 24000 个点。", FadeIn(ck), run_time=0.6)
        self.wipe()
        # sliding window block attention
        ttl = lab("流式：分块，每块只看前 2 块和后 1 块", 28, PURPLE, weight=BOLD).move_to([0, 2.4, 0])
        blocks = VGroup(*[Rectangle(width=1.15, height=0.8, stroke_color=SC, stroke_width=2, fill_color=SC, fill_opacity=0.12)
                          for _ in range(8)]).arrange(RIGHT, buff=0.12).move_to([0, 1.0, 0])
        bl = VGroup(*[M(str(k), 20, INK).move_to(b) for k, b in enumerate(blocks)])
        self.say("怎么做到边说边放？把码分成一块一块，每块只看前 2 块和后 1 块，一共 4 块。",
                 FadeIn(ttl), LaggedStartMap(FadeIn, blocks, lag_ratio=0.08), FadeIn(bl), run_time=1.2)
        cur = 3
        win = SurroundingRectangle(VGroup(blocks[cur - 2], blocks[cur + 1]), color=PURPLE, buff=0.08, stroke_width=3)
        self.play_more(blocks[cur].animate.set_fill(OC, 0.6), Create(win), run_time=0.6)
        la = blocks[cur + 1].copy().set_fill(RED, 0.5).set_stroke(RED, 3)
        wl = lab("要合成第 3 块，得先等第 4 块的码生成出来", 24, RED).move_to([0, -0.3, 0])
        self.say("后 1 块就是麻烦所在：要合成当前这块，得先等下一块的码生成出来。", FadeIn(la), FadeIn(wl), run_time=0.8)
        ml = lab("扩散走 10 步：每一步都要把 DiT 跑一遍", 24, KC).move_to([0, -1.2, 0])
        self.say("而且扩散要走 10 步，每一步都要把 DiT 完整跑一遍，计算量不小。", FadeIn(ml), run_time=0.6)

    # ================================================================ 7
    def s_code2wav(self):
        self.section("Qwen3-Omni：只看左边的 Code2Wav", "7")
        hd = chip("Code2Wav：因果卷积网络 · 约 2 亿参数", CYAN, 26, w=7.6, h=0.9).move_to([0, 2.4, 0])
        self.say("Qwen3-Omni 把这一套换成一个轻量的因果卷积网络，叫 Code2Wav，大约 2 亿参数。", FadeIn(hd), run_time=0.8)
        fr = VGroup(*[Rectangle(width=0.9, height=0.7, stroke_color=OC, stroke_width=2, fill_color=OC, fill_opacity=0.15)
                      for _ in range(8)]).arrange(RIGHT, buff=0.12).move_to([0, 1.0, 0])
        k = 5
        fr[k].set_fill(OC, 0.6)
        left = SurroundingRectangle(VGroup(fr[0], fr[k]), color=CYAN, buff=0.08, stroke_width=3)
        rx = VGroup(*[Cross(fr[j], stroke_color=RED, stroke_width=3) for j in (6, 7)])
        self.say("因果的意思：只看左边已经出现的帧，从不等右边。",
                 FadeIn(fr), Create(left), Create(rx), run_time=1.0)
        why = lab("16 层码已经记全细节 → 不用扩散再补", 26, OC, weight=BOLD).move_to([0, -0.2, 0])
        self.say("为什么能这么简单？16 层码已经把细节记全了，用不着扩散再去补。", FadeIn(why), run_time=0.6)
        self.wipe()
        # pipeline
        col = VGroup(*[code_cell("", OC if j == 0 else PURPLE, w=0.6, h=0.16, fo=0.6) for j in range(16)]
                     ).arrange(DOWN, buff=0.03).move_to([-5.6, 0.6, 0])
        avg = Rectangle(width=0.6, height=0.6, stroke_width=0, fill_color=OC, fill_opacity=0.85).move_to([-3.9, 0.6, 0])
        al = lab("查表取平均", 22, OC).next_to(avg, DOWN, buff=0.2)
        self.say("先把一帧的 16 个码各自查表，取平均，得到一个向量。", FadeIn(col), run_time=0.6)
        self.play_more(TransformFromCopy(col, avg), FadeIn(al), run_time=0.8)
        tr = chip("8 层 Transformer · 只看左边 72 帧", INK2, 24, w=5.8, h=0.8).move_to([0.6, 0.6, 0])
        self.say("再过 8 层只看左边的 Transformer，最多往回看 72 帧，大约 5.8 秒。",
                 GrowArrow(arrow(avg.get_right(), tr.get_left())), FadeIn(tr), run_time=0.8)
        self.wipe(keep=[hd])
        # upsample chain
        widths = [1]
        for u in UPS:
            widths.append(widths[-1] * u)
        assert widths == [1, 2, 4, 32, 160, 640, 1920]
        bars = VGroup()
        for j, wv in enumerate(widths):
            w = 0.25 + 10.0 * np.log(wv) / np.log(1920) if wv > 1 else 0.25
            bars.add(Rectangle(width=w, height=0.32, stroke_width=0, fill_color=interpolate_color(ManimColor(OC), ManimColor(VC), j / 6),
                               fill_opacity=0.85))
        bars.arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to([-0.3, 0.1, 0]).align_to([-5.6, 0, 0], LEFT)
        nums = VGroup(*[M(str(wv), 20, INK).next_to(bars[j], RIGHT, buff=0.15) for j, wv in enumerate(widths)])
        ups = VGroup(*[M(f"×{u}", 20, CYAN).next_to(bars[j + 1], LEFT, buff=0.15) for j, u in enumerate(UPS)])
        self.say("然后一路上采样：一帧变 2 个、4 个，再乘 8、乘 5、乘 4、乘 3。", FadeIn(bars[0]), FadeIn(nums[0]), run_time=0.5)
        for j in range(1, 7):
            self.play_more(TransformFromCopy(bars[j - 1], bars[j]), FadeIn(nums[j]), FadeIn(ups[j - 1]), run_time=0.45)
        eq = lab("2 × 2 × 8 × 5 × 4 × 3 = 1920 个采样点 = 80 毫秒", 26, OC, weight=BOLD).move_to([0, -2.15, 0])
        self.say("2×2×8×5×4×3 等于 1920：一帧正好变成 1920 个采样点，也就是 80 毫秒。", FadeIn(eq), run_time=0.8)
        self.wipe()
        # frame-by-frame streaming
        tk = chip("Talker + MTP", CYAN, 24, w=2.8, h=0.8).move_to([-4.6, 1.0, 0])
        c2w = chip("Code2Wav", VC, 24, w=2.4, h=0.8).move_to([-0.8, 1.0, 0])
        a1 = arrow(tk.get_right(), c2w.get_left()); a2 = arrow(c2w.get_right(), [1.6, 1.0, 0])
        self.add(tk, c2w, a1, a2)
        segs = VGroup()
        for j in range(5):
            s = wave_line(WAVE[(6 + j) * 1920:(7 + j) * 1920], 0.95, 1.1, n=80).move_to([2.2 + j * 0.98, 1.0, 0])
            segs.add(s)
        fl = lab("每吐出一帧，马上变成 80 毫秒的声音", 26, VC, weight=BOLD).move_to([0, -0.4, 0])
        self.say("所以 Talker 每吐出一帧，马上就能变成 80 毫秒的声音，不用等后面。", FadeIn(fl), run_time=0.5)
        for s in segs:
            self.play_more(Indicate(tk, color=CYAN, scale_factor=1.05), Create(s), run_time=0.45)
        q = lab("报告：算得更少，音质还比基于 DiT 的声码器好", 24, OC).move_to([0, -1.4, 0])
        self.say("报告说，这样计算量少得多，音质反而比基于 DiT 的方案还好。", FadeIn(q), run_time=0.6)
        self.wipe()
        # comparison table
        hdr = ["", "Qwen2.5-Omni", "Qwen3-Omni"]
        rowsd = [["codec", "1 层码本 · 50 码/秒", "16 层 RVQ · 12.5 帧/秒"],
                 ["Talker 文字输入", "隐状态 + 词向量", "只用词向量"],
                 ["每步输出", "1 个码", "第 0 层码 + MTP 补 15 层"],
                 ["还原波形", "DiT 扩散 + BigVGAN", "因果卷积 Code2Wav"],
                 ["流式", "要等后 1 块", "只看左边，逐帧出声"]]
        tab = VGroup()
        for r, row in enumerate([hdr] + rowsd):
            cells = VGroup()
            for cidx, txt in enumerate(row):
                w = [3.0, 4.4, 4.9][cidx]
                col = [INK2, PURPLE, CYAN][cidx] if r == 0 else (INK2 if cidx == 0 else INK)
                rr = Rectangle(width=w, height=0.62, stroke_color=LINE, stroke_width=1,
                               fill_color=PANEL if r % 2 else PANEL2, fill_opacity=0.9)
                t = T(txt, size=22, color=col, weight=BOLD if r == 0 else NORMAL)
                if t.width > w * 0.92:
                    t.scale_to_fit_width(w * 0.92)
                cells.add(VGroup(rr, t.move_to(rr)))
            cells.arrange(RIGHT, buff=0)
            tab.add(cells)
        tab.arrange(DOWN, buff=0).move_to([0, 0.35, 0])
        self.say("把两代放在一起对比一下。", FadeIn(tab[0]), run_time=0.6)
        self.play_more(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in tab[1:]], lag_ratio=0.3), run_time=2.0)
        self.say("一句话：上一代靠后面的扩散补细节；这一代把细节都放进码里，后面就能又轻又快。",
                 Create(SurroundingRectangle(tab[4], color=CYAN, buff=0.03, stroke_width=3)), run_time=1.0)

    # ================================================================ 8
    def s_stream(self):
        self.section("流式与首包延迟", "8")
        t = lab("首包延迟：你说完话，多久听到第一声", 28, OC, weight=BOLD).move_to([0, 2.4, 0])
        self.say("真实对话里，最在乎的是首包延迟：你说完话，多久能听到第一声。", FadeIn(t), run_time=0.6)
        tot = lab("Qwen3-Omni 理论值：234 毫秒（单路，纯音频）", 26).move_to([0, 1.6, 0])
        self.say("Qwen3-Omni 报告给的理论值是 234 毫秒。拆开看，时间花在哪。", FadeIn(tot), run_time=0.6)
        scale = 11.5 / 234
        x = -5.75
        segs, labs = VGroup(), VGroup()
        texts = ["72 毫秒：处理最后一段输入，过音频和画面编码器。",
                 "88 毫秒：Thinker 写出第一个字。",
                 "57 毫秒：Talker 拿到它，出第一帧的第 0 层码。",
                 "14 毫秒：MTP 补齐剩下 15 层；3 毫秒：Code2Wav 把这一帧变成声音。"]
        for j, (name, ms, colr) in enumerate(LAT):
            r = Rectangle(width=ms * scale, height=0.8, stroke_width=1, stroke_color=BG, fill_color=colr, fill_opacity=0.85)
            r.move_to([x + ms * scale / 2, 0.4, 0])
            x += ms * scale
            segs.add(r)
            n = M(str(ms), 20, BG if ms > 20 else INK).move_to(r) if ms > 20 else M(str(ms), 20, colr).next_to(r, UP, buff=0.12)
            if j == 4:
                n.shift(RIGHT * 0.25)
            ln = lab(name, 20, colr).next_to(r, DOWN, buff=0.2)
            if j == 3:
                ln.shift(LEFT * 0.6 + DOWN * 0.35)
            if j == 4:
                ln.shift(RIGHT * 0.2 + DOWN * 0.75)
            labs.add(VGroup(n, ln))
        self.say(texts[0], GrowFromEdge(segs[0], LEFT), FadeIn(labs[0]), run_time=0.8)
        self.say(texts[1], GrowFromEdge(segs[1], LEFT), FadeIn(labs[1]), run_time=0.8)
        self.say(texts[2], GrowFromEdge(segs[2], LEFT), FadeIn(labs[2]), run_time=0.8)
        self.say(texts[3], GrowFromEdge(segs[3], LEFT), FadeIn(labs[3]), GrowFromEdge(segs[4], LEFT), FadeIn(labs[4]),
                 run_time=0.8)
        sm = lab("72 + 88 + 57 + 14 + 3 = 234 毫秒", 30, OC, weight=BOLD).move_to([0, -1.9, 0])
        self.say("加起来 72 + 88 + 57 + 14 + 3 = 234 毫秒。输入里有视频时是 547 毫秒。", FadeIn(sm, shift=UP * 0.2), run_time=0.8)
        self.wipe()
        # async prefill pipeline
        tt = lab("异步预填：Thinker 和 Talker 流水线", 28, QC, weight=BOLD).move_to([0, 2.4, 0])
        rows = VGroup(lab("Thinker", 24, QC), lab("Talker", 24, CYAN)).arrange(DOWN, buff=0.7).move_to([-5.9, 0.9, 0])
        tb = VGroup(*[Rectangle(width=1.9, height=0.5, stroke_width=1, stroke_color=BG, fill_color=QC, fill_opacity=0.8)
                      for _ in range(4)]).arrange(RIGHT, buff=0.08).move_to([-0.9, rows[0].get_y(), 0])
        kb = VGroup(*[Rectangle(width=1.9, height=0.5, stroke_width=1, stroke_color=BG, fill_color=CYAN, fill_opacity=0.8)
                      for _ in range(4)]).arrange(RIGHT, buff=0.08)
        for j in range(4):
            kb[j].move_to([tb[j].get_x() + 1.98, rows[1].get_y(), 0])
        bl = VGroup(*[T(f"块 {j + 1}", size=22, color=BG, weight=BOLD).move_to(tb[j]) for j in range(4)] +
                    [T(f"块 {j + 1}", size=22, color=BG, weight=BOLD).move_to(kb[j]) for j in range(4)])
        self.say("能这么快，还靠一个流水线技巧：Thinker 预填完一段输入，Talker 立刻拿去预填，Thinker 同时处理下一段。",
                 FadeIn(tt), FadeIn(rows),
                 LaggedStart(*[AnimationGroup(*([FadeIn(tb[j]), FadeIn(bl[j])] if j < 4 else []),
                                              *([FadeIn(kb[j - 1]), FadeIn(bl[4 + j - 1])] if j else []))
                               for j in range(5)], lag_ratio=0.7), run_time=3.6)
        self.play_more(Wait(), run_time=1.2)
        self.wipe()
        # RTF
        tl = NumberLine(x_range=[0, 400, 80], length=10, color=INK2, include_numbers=False).move_to([0, 1.2, 0])
        tln = VGroup(*[M(f"{v}", 18, INK2).next_to(tl.n2p(v), DOWN, buff=0.15) for v in range(0, 401, 80)])
        tlt = lab("毫秒", 20, INK2).next_to(tl, RIGHT, buff=0.2)
        play = VGroup(*[Rectangle(width=tl.n2p(80)[0] - tl.n2p(0)[0] - 0.04, height=0.35, stroke_width=0, fill_color=VC,
                                  fill_opacity=0.8).move_to([(tl.n2p(80 * j)[0] + tl.n2p(80 * j + 80)[0]) / 2, 1.75, 0])
                        for j in range(5)])
        gen = VGroup(*[Rectangle(width=(tl.n2p(80)[0] - tl.n2p(0)[0]) * 0.47, height=0.35, stroke_width=0, fill_color=OC,
                                 fill_opacity=0.8).move_to([tl.n2p(80 * j)[0], 0.4, 0], aligned_edge=LEFT) for j in range(5)])
        pl_ = lab("播放：每帧 80 毫秒", 22, VC).next_to(play, UP, buff=0.15)
        gl_ = lab("生成：每帧只要 0.47 × 80 ≈ 38 毫秒", 22, OC).next_to(gen, DOWN, buff=0.2)
        self.say("开口之后还得跟得上：每 80 毫秒的声音，生成必须在 80 毫秒内做完。",
                 Create(tl), FadeIn(tln), FadeIn(tlt), LaggedStartMap(FadeIn, play, lag_ratio=0.2), FadeIn(pl_), run_time=1.2)
        self.say("生成用时除以播放时长，叫实时率 RTF。报告里单路是 0.47，小于 1 就不会卡顿。",
                 LaggedStartMap(FadeIn, gen, lag_ratio=0.2), FadeIn(gl_), run_time=1.0)
        old = lab("上一代：要等后 1 块的码 + 10 步扩散，第一声来得更晚", 24, PURPLE).move_to([0, -1.2, 0])
        self.say("上一代为什么慢一截：DiT 要等后一块的码，还要走 10 步扩散，第一声出来得晚。", FadeIn(old), run_time=0.6)
        il = lab("面试一句话：首包 = 编码 + Thinker 首字 + Talker 首帧 + MTP + 解码", 24, OC, weight=BOLD).move_to([0, -2.05, 0])
        if il.width > 12.6:
            il.scale_to_fit_width(12.6)
        self.say("面试这样说：首包延迟是一条串行的链：编码、Thinker 首字、Talker 首帧、MTP、解码，一项都省不掉。",
                 FadeIn(il, shift=UP * 0.2), run_time=0.8)

    # ================================================================ 9
    def s_train(self):
        self.section("Talker 怎么训，微调时动哪块", "9")
        st = [("① 数亿条带多模态上下文的语音：学会从表示到语音的对应", QC),
              ("② 高质量数据继续预训练，减少幻觉；同时练长上下文", PURPLE),
              ("③ 多语言好坏语音配对，做 DPO：更稳", OC),
              ("④ 说话人微调：学会特定声音，更自然、更好控制", VC)]
        items = VGroup(*[lab(s, 24, c) for s, c in st]).arrange(DOWN, buff=0.38, aligned_edge=LEFT).move_to([0, 0.9, 0])
        hd = lab("Qwen3-Omni 训练 Talker 的四步", 28, INK, weight=BOLD).next_to(items, UP, buff=0.3)
        self.say("Talker 怎么训？Qwen3-Omni 分四步。", FadeIn(hd), run_time=0.6)
        self.say("第一步：用数亿条带多模态上下文的语音数据，让它学会从表示到语音的单调对应。", FadeIn(items[0], shift=RIGHT * 0.2), run_time=0.6)
        self.say("第二步：用高质量数据继续预训练，减少第一步噪声数据带来的幻觉，同时练长上下文。", FadeIn(items[1], shift=RIGHT * 0.2), run_time=0.6)
        self.say("第三步：用多语言的好坏语音配对做 DPO，让生成更稳定。", FadeIn(items[2], shift=RIGHT * 0.2), run_time=0.6)
        self.say("第四步：说话人微调，学会特定的声音，更自然，也更好控制。", FadeIn(items[3], shift=RIGHT * 0.2), run_time=0.6)
        old = lab("Qwen2.5-Omni：续写 → DPO（按字错率和停顿错误打分）→ 说话人微调", 24, PURPLE).move_to([0, -1.9, 0])
        if old.width > 12.6:
            old.scale_to_fit_width(12.6)
        self.say("上一代是三步：续写、DPO、说话人微调；DPO 的打分看字错率和停顿错误。", FadeIn(old), run_time=0.6)
        self.wipe()
        # what to fine-tune
        hd2 = lab("将来微调 Omni：先分清要改哪一块", 28, OC, weight=BOLD).move_to([0, 2.4, 0])
        b = VGroup(chip("Thinker", QC, 26, w=3.2, h=1.0), chip("Talker + MTP", CYAN, 26, w=3.2, h=1.0),
                   chip("codec 编解码器", VC, 26, w=3.2, h=1.0)).arrange(RIGHT, buff=0.8).move_to([0, 1.1, 0])
        self.say("这对你将来微调 Omni 有什么用？先分清要改的是哪一块。", FadeIn(hd2), LaggedStartMap(FadeIn, b, lag_ratio=0.2), run_time=1.0)
        n1 = VGroup(lab("改回答内容、风格", 22), lab("最常见", 22, QC)).arrange(DOWN, buff=0.15).next_to(b[0], DOWN, buff=0.4)
        self.say("只想改回答的内容和风格，通常只动 Thinker。Qwen3-Omni 的 Talker 读的是字的词向量，新回答照样能念出来。",
                 FadeIn(n1), run_time=0.6)
        n2 = VGroup(lab("换声音、换腔调", 22), lab("像说话人微调那样", 22, CYAN)).arrange(DOWN, buff=0.15).next_to(b[1], DOWN, buff=0.4)
        self.say("想换声音、换腔调，才需要动 Talker，就像报告里的说话人微调。", FadeIn(n2), run_time=0.6)
        n3 = VGroup(lab("一般冻住不动", 22), lab("它定义了每个码的含义", 22, VC)).arrange(DOWN, buff=0.15).next_to(b[2], DOWN, buff=0.4)
        self.say("codec 的编解码器一般冻住：它定义了每个码是什么意思，一改，Talker 学过的码就对不上了。", FadeIn(n3), run_time=0.6)
        il = lab("面试一句话：Thinker 定说什么，Talker 定怎么说，codec 定码的含义", 26, OC, weight=BOLD).move_to([0, -1.9, 0])
        if il.width > 12.6:
            il.scale_to_fit_width(12.6)
        self.say("面试这样说：Thinker 定说什么，Talker 定怎么说，codec 定每个码代表什么声音。", FadeIn(il, shift=UP * 0.2), run_time=0.8)
