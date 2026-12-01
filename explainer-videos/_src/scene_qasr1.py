import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np

# =====================================================================================
#  Qwen3-ASR (上): from a 5-second sentence to 65 vectors.  Numbers from qasr_FACTS.md.
# =====================================================================================
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets") + "/"
CLIP = SRC + "qasr_sample_24k.wav"
_D = np.load(SRC + "qasr_sample.npz")
WAVE, LOGMEL, FRAME0, SPEC0 = _D["wave"].astype(float), _D["logmel"].astype(float), _D["frame0"].astype(float), _D["spec0"].astype(float)
SENT = "今天下午三点开会，记得带上电脑。"

# ---------------------------------------------------------------- front end settings
SR, DUR = 16000, 5
N_SAMP = SR * DUR
WIN, HOP, NFFT, N_MELS = 400, 160, 400, 128
NBIN = NFFT // 2 + 1
BIN_HZ = SR // NFFT
assert N_SAMP == 80000 and WAVE.shape == (N_SAMP,)
assert WIN / SR * 1000 == 25 and HOP / SR * 1000 == 10 and WIN - HOP == 240
assert NBIN == 201 and BIN_HZ == 40 and (NBIN - 1) * BIN_HZ == 8000 == SR // 2
assert 1000 / SR == 0.0625
N_FR_PAD = 1 + N_SAMP // HOP
N_FR = N_FR_PAD - 1
assert N_FR_PAD == 501 and N_FR == 500 and N_FR // DUR == 100
assert LOGMEL.shape == (N_MELS, N_FR) and FRAME0.shape == (WIN,) and SPEC0.shape == (NBIN,)


def hann(n):
    k = np.arange(n)
    return 0.5 - 0.5 * np.cos(2 * np.pi * k / n)


HANN = hann(WIN)
FI = 100                                   # the frame we look at: centred on 1.00 s
F0S = FI * HOP - NFFT // 2                 # its first sample in the unpadded wave
assert F0S == 15800
RAWF = WAVE[F0S:F0S + WIN]
assert np.allclose(RAWF * HANN, FRAME0, atol=1e-6)
assert np.allclose(np.abs(np.fft.rfft(FRAME0)) ** 2, SPEC0, rtol=1e-3)

# full pipeline, recomputed here and checked against the stored log-mel
_P = np.pad(WAVE, NFFT // 2, mode="reflect")
FRAMES = np.stack([_P[i * HOP:i * HOP + NFFT] * HANN for i in range(N_FR_PAD)])
POW = (np.abs(np.fft.rfft(FRAMES, axis=1)) ** 2)[:-1]          # [500, 201]
assert POW.shape == (N_FR, NBIN) and np.allclose(POW[FI], SPEC0, rtol=1e-3)


def hz2mel(f):
    f = np.atleast_1d(np.asarray(f, float)); m = 3.0 * f / 200.0
    lo = f >= 1000.0
    m[lo] = 15.0 + np.log(f[lo] / 1000.0) / (np.log(6.4) / 27.0)
    return m


def mel2hz(m):
    m = np.atleast_1d(np.asarray(m, float)); f = 200.0 * m / 3.0
    lo = m >= 15.0
    f[lo] = 1000.0 * np.exp((np.log(6.4) / 27.0) * (m[lo] - 15.0))
    return f


FFT_F = np.linspace(0, 8000, NBIN)
MPTS = mel2hz(np.linspace(hz2mel(0.0)[0], hz2mel(8000.0)[0], N_MELS + 2))
FB = np.zeros((N_MELS, NBIN))
for _i in range(N_MELS):
    _l, _c, _r = MPTS[_i], MPTS[_i + 1], MPTS[_i + 2]
    FB[_i] = np.maximum(0, np.minimum((FFT_F - _l) / (_c - _l), (_r - FFT_F) / (_r - _c))) * 2.0 / (_r - _l)
MEL = FB @ POW.T                                                # [128, 500]
LG = np.log10(np.maximum(MEL, 1e-10))
LMAX = LG.max()
LFLOOR = LMAX - 8
LGC = np.maximum(LG, LFLOOR)
LGN = (LGC + 4) / 4
assert np.allclose(LGN, LOGMEL, atol=1e-4)
W_LO, W_HI = MPTS[2] - MPTS[0], MPTS[-1] - MPTS[-3]
assert round(W_LO) == 47 and round(W_HI) == 377
N_BELOW_1K = int((MPTS[1:-1] < 1000).sum())
assert N_BELOW_1K == 42
assert f"{LMAX:.2f}" == "1.27" and f"{LFLOOR:.2f}" == "-6.73"
assert f"{LOGMEL.min():.2f}" == "-0.68" and f"{LOGMEL.max():.2f}" == "1.32"
# one speech cell (frame 100, filter centred at 281 Hz) and one silent cell (frame 10)
KA = 11
assert round(MPTS[KA + 1]) == 281
EA, LA, NA = MEL[KA, FI], LG[KA, FI], LGN[KA, FI]
assert (f"{EA:.2f}", f"{LA:.2f}", f"{NA:.2f}") == ("3.57", "0.55", "1.14") and LA > LFLOOR
FB_SIL = 280                               # 2.8 s: the short pause between the two halves of the sentence
_nz = np.where(MEL[:, FB_SIL] > 1e-10)[0]
KB = int(_nz[np.argmin(LG[_nz, FB_SIL])])
EB, LB = MEL[KB, FB_SIL], LG[KB, FB_SIL]
assert EB > 1e-10 and LB < LFLOOR and f"{LGN[KB, FB_SIL]:.2f}" == "-0.68"


def sci(x):
    e = int(np.floor(np.log10(x)))
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{x / 10 ** e:.1f}×10" + str(e).translate(sup)
assert np.isclose(np.log10(10000), 4)

# harmonics in frame 100
_db = 10 * np.log10(SPEC0 + 1e-12)
for _f in (280, 560, 840):
    _b = _f // BIN_HZ
    assert _db[_b] == _db[_b - 2:_b + 3].max(), _f          # local peaks
assert _db[0] > _db[2] + 30                                    # the slow offset at 0 Hz

# ---------------------------------------------------------------- toy signals (computed)
# aliasing: 700 Hz sampled 800 times per second looks like 100 Hz
_n = np.arange(9)
AL_PTS = np.sin(2 * np.pi * 700 * _n / 800)
assert np.allclose(AL_PTS, -np.sin(2 * np.pi * 100 * _n / 800)) and 800 < 2 * 700
# 200 Hz + 600 Hz over 10 ms
assert 0.010 * 200 == 2 and 0.010 * 600 == 6
# leakage: a 1020 Hz tone, 400 samples, hard cut vs Hann
_tone = np.sin(2 * np.pi * 1020 * np.arange(WIN) / SR)
LK_RECT = np.abs(np.fft.rfft(_tone)) ** 2
LK_HANN = np.abs(np.fft.rfft(_tone * HANN)) ** 2


def _rel_db(p):
    return 10 * np.log10(p / p.max() + 1e-12)


LKR, LKH = _rel_db(LK_RECT)[:51], _rel_db(LK_HANN)[:51]
assert (LKR > -40).sum() > 3 * (LKH > -40).sum()

# conv toy: 6 x 6 input, 3 x 3 weights, padding 1, stride 2
_rng = np.random.default_rng(3)
CV_X = _rng.integers(0, 4, size=(6, 6))
CV_K = np.array([[1, 0, 1], [0, 2, 0], [1, 0, 1]])
CV_XP = np.pad(CV_X, 1)
CV_Y = np.array([[(CV_XP[r:r + 3, c:c + 3] * CV_K).sum() for c in range(0, 6, 2)] for r in range(0, 6, 2)])
assert CV_Y.shape == (3, 3)


def conv_len(L):
    return (L + 2 * 1 - 3) // 2 + 1


assert conv_len(6) == 3
T_STEPS = [100, conv_len(100), conv_len(conv_len(100)), conv_len(conv_len(conv_len(100)))]
F_STEPS = [128, conv_len(128), conv_len(conv_len(128)), conv_len(conv_len(conv_len(128)))]
assert T_STEPS == [100, 50, 25, 13] and F_STEPS == [128, 64, 32, 16]
CH = 480
FLAT = CH * F_STEPS[-1]
D_ENC, D_LLM = 1024, 2048
assert FLAT == 7680


def n_tokens(L):                            # official qwen-asr length formula
    leave = L % 100
    f = (leave - 1) // 2 + 1
    return ((f - 1) // 2 + 1 - 1) // 2 + 1 + (L // 100) * 13


N_TOK = n_tokens(N_FR)
assert N_TOK == 65 == 5 * 13 and n_tokens(3000) == 390 == 30 * 13 and n_tokens(100) == 13
assert 100 / 8 == 12.5 and 1000 / 12.5 == 80
ATT_A, ATT_B = N_FR ** 2, N_TOK ** 2
assert ATT_A == 250000 and ATT_B == 4225 and round(ATT_A / ATT_B) == 59

# AuT encoder (1.7B)
ENC_L, HEADS, HD, FFN = 24, 16, 64, 4096
assert HEADS * HD == D_ENC
WIN_FR = 800
WIN_TOK = n_tokens(WIN_FR)
assert WIN_FR / 100 == 8 and WIN_TOK == 104 == 13 * 8 and N_TOK <= WIN_TOK
EX20 = n_tokens(2000)
WINS20 = [WIN_TOK, WIN_TOK, EX20 - 2 * WIN_TOK]
assert EX20 == 260 and WINS20 == [104, 104, 52]
P_ATT, P_FFN = 4 * D_ENC * D_ENC, 2 * D_ENC * FFN
assert P_ATT == 4194304 and P_FFN == 8388608 and round(P_ATT / 1e4) == 419 and round(P_FFN / 1e4) == 839
P_ENC = ENC_L * (P_ATT + P_FFN)
assert P_ENC == 301989888 and round(P_ENC / 1e8) == 3
assert 18 * (4 * 896 * 896 + 2 * 896 * 3584) == 173408256      # ≈ 1.7 亿 by this count; facts say ≈180M overall


# ================================================================ drawing helpers
def lab(text, size=26, color=INK, **kw):
    assert size >= 22, text
    return T(text, size=size, color=color, **kw)


def num(text, size=24, color=INK):
    assert size >= 20, text
    return M(text, size=size, color=color)


def chip(text, color=QC, size=24, mono=True, pad=0.2, h=0.56, fo=0.16):
    t = (M if mono else T)(text, size, INK) if mono else T(text, size, INK)
    r = RoundedRectangle(corner_radius=0.08, width=t.width + 2 * pad, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    t.move_to(r)
    return VGroup(r, t)


def mbox(label, w, h, color, size=24, fill=0.18, mono=False):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fill)
    t = (M if mono else T)(label, size=size, color=INK)
    assert t.width <= w * 0.95, label
    return VGroup(r, t.move_to(r))


def card(head, lines, color, size=26, width=12.0):
    h = T(head, size=28, color=color, weight=BOLD)
    body = [T(l, size=size, color=c) for l, c in lines]
    g = VGroup(h, *body).arrange(DOWN, buff=0.24, aligned_edge=LEFT)
    if g.width > width:
        assert width / g.width >= 22 / size, head
        g.scale_to_fit_width(width)
    fr = SurroundingRectangle(g, color=color, buff=0.32, corner_radius=0.12, stroke_width=2.5)
    fr.set_fill(PANEL, opacity=0.97)
    return VGroup(fr, g)


def recap(*lines):
    return card("小结", [("·  " + l, INK) for l in lines], VC).move_to([0, 0.3, 0])


def interview(*lines):
    return card("面试这样说", [(l, INK) for l in lines], OC).move_to([0, 0.3, 0])


def wave_line(y, x0, x1, yc, ys, color, sw=2.5):
    xs = np.linspace(x0, x1, len(y))
    pts = [np.array([xs[i], yc + ys * y[i], 0.0]) for i in range(len(y))]
    return VMobject(stroke_color=color, stroke_width=sw).set_points_as_corners(pts)


def env_bars(x0, x1, yc, ys, color, nb=500, sw=2.2):
    b = WAVE.reshape(nb, -1)
    hi, lo = b.max(1), b.min(1)
    xs = np.linspace(x0, x1, nb)
    return VGroup(*[Line([xs[i], yc + ys * min(lo[i], -0.004), 0], [xs[i], yc + ys * max(hi[i], 0.004), 0],
                         stroke_width=sw, color=color) for i in range(nb)])


def tx(t, x0, x1):                          # seconds -> x on a 5-second axis
    return x0 + (x1 - x0) * t / DUR


def time_ticks(x0, x1, y, step=1, size=22):
    g = VGroup()
    for s in range(0, DUR + 1, step):
        x = tx(s, x0, x1)
        g.add(Line([x, y, 0], [x, y - 0.1, 0], color=INK2, stroke_width=2),
              num(f"{s} 秒" if False else f"{s}s", size, INK).move_to([x, y - 0.32, 0]))
    return g


def bracket(x0, x1, y, color, sw=3, tick=0.15, down=True):
    d = -tick if down else tick
    return VGroup(Line([x0, y + d, 0], [x0, y, 0], color=color, stroke_width=sw),
                  Line([x0, y, 0], [x1, y, 0], color=color, stroke_width=sw),
                  Line([x1, y, 0], [x1, y + d, 0], color=color, stroke_width=sw))


def bars(heights, x0, x1, base, color, wfrac=0.75, op=0.9):
    n = len(heights)
    step = (x1 - x0) / n
    g = VGroup()
    for i, h in enumerate(heights):
        r = Rectangle(width=step * wfrac, height=max(0.015, h), stroke_width=0, fill_color=color, fill_opacity=op)
        r.move_to([x0 + step * (i + 0.5), base + max(0.015, h) / 2, 0])
        g.add(r)
    return g


def plus_node(p, color=INK2, r=0.2):
    c = Circle(radius=r, color=color, stroke_width=2.5).move_to(p)
    return VGroup(c, Line(p + LEFT * r * 0.6, p + RIGHT * r * 0.6, color=color, stroke_width=2.5),
                  Line(p + DOWN * r * 0.6, p + UP * r * 0.6, color=color, stroke_width=2.5))


_CM = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in
                ["#151830", "#272c78", "#4f58cc", "#8b96ff", "#f2b84b", "#fff1c9"]], float)


def cmap(v):
    v = np.clip(np.asarray(v, float), 0, 1) * (len(_CM) - 1)
    i = np.minimum(v.astype(int), len(_CM) - 2)
    f = (v - i)[..., None]
    return (_CM[i] * (1 - f) + _CM[i + 1] * f).astype(np.uint8)


def img(arr, w, h):
    m = ImageMobject(arr)
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    m.stretch_to_fit_width(w); m.stretch_to_fit_height(h)
    return m


MEL_IMG = cmap((LOGMEL[::-1] - LOGMEL.min()) / (LOGMEL.max() - LOGMEL.min()))            # [128, 500], high mel on top
_LP = np.log10(POW.T + 1e-10)
SPEC_IMG = cmap((_LP[::-1] - (_LP.max() - 8)) / 8)                                       # [201, 500]


def mask_img(n, wins, on="#8b96ff", off="#1d2140"):
    a = np.zeros((n, n, 3), np.uint8)
    a[:] = [int(off[i:i + 2], 16) for i in (1, 3, 5)]
    c = [int(on[i:i + 2], 16) for i in (1, 3, 5)]
    s = 0
    for w in wins:
        a[s:s + w, s:s + w] = c
        s += w
    assert s == n
    return a


class QwenASR1(Explainer):
    VIDEO_NAME = "qasr1"

    # ---------------------------------------------------------------- caption helpers
    def say(self, text, *anims, **kw):
        assert len(text) <= 54, (len(text), text)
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
        self._check(text)

    def _check(self, text):
        for m in self.mobjects:
            if m is self.cap or m is self.sec or isinstance(m, ValueTracker):
                continue
            l, r, b, t = m.get_left()[0], m.get_right()[0], m.get_bottom()[1], m.get_top()[1]
            if l < -6.7 or r > 6.7 or b < -2.6 or t > 3.05:
                print(f"BOUNDS [{text[:16]}] {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")

    def show_card(self, text, cd, extra=0.8):
        self.say(text, FadeIn(cd, shift=UP * 0.15), run_time=0.8, extra=extra)

    def tear_down(self):
        print(f"TOTAL_TIME {self.renderer.time:.1f}")
        super().tear_down()

    def construct(self):
        only = os.environ.get("QASR1_ONLY")        # draft helper: QASR1_ONLY=1,3,end renders only those parts
        pick = set(only.split(",")) if only else None
        if pick is None or "title" in pick:
            self.title_card("Qwen3-ASR 语音转文字（上）：一句话怎么变成 65 个向量",
                            "采样 · 分帧 · 频谱 · log-mel · 卷积降采样 · AuT 编码器 · 投影")
        secs = [self.s_overview, self.s_sample, self.s_frame, self.s_fft, self.s_mel,
                self.s_conv, self.s_encoder, self.s_proj]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                t_s = self.renderer.time
                fn()
                self.wipe()
                print(f"SECTION_TIME {i} {self.renderer.time - t_s:.1f}")
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "16 kHz 采样：5 秒的句子 = 80000 个数",
            "25 毫秒一帧、10 毫秒帧移、汉宁窗：5 秒 = 500 帧",
            "傅里叶变换得 201 个频率格，128 个 mel 滤波器再取对数",
            "每 1 秒一块，3 层步长 2 的卷积：100 帧变 13 个 token",
            "AuT 编码器：24 层双向注意力，只在 8 秒窗口里互相看",
            "投影器把 1024 维换成 2048 维：65 个向量交给大模型",
        ])

    # ================================================================ 1
    def s_overview(self):
        self.section("全貌：Qwen3-ASR 是什么", "1")
        name = T("Qwen3-ASR", 60, INK, weight=BOLD).move_to([0, 2.2, 0])
        sub = lab("语音识别 = ASR：把说话的声音变成文字", 28, INK2 if False else INK).move_to([0, 1.25, 0])
        self.say("这个视频拿 Qwen 团队开源的语音识别模型 Qwen3-ASR，一步步看语音怎么变成文字。",
                 FadeIn(name, shift=DOWN * 0.2), FadeIn(sub), run_time=1.0)
        c1, c2 = chip("Qwen3-ASR-1.7B", QC, 28, h=0.66), chip("Qwen3-ASR-0.6B", VC, 28, h=0.66)
        cs = VGroup(c1, c2).arrange(RIGHT, buff=0.7).move_to([0, 0.2, 0])
        f1 = lab("2026 年 1 月开源 · 基于 Qwen3-Omni", 28).move_to([0, -0.75, 0])
        self.say("有 1.7B 和 0.6B 两个大小，B 是十亿参数；2026 年 1 月开源，基于 Qwen3-Omni。",
                 FadeIn(cs, shift=UP * 0.15), FadeIn(f1), run_time=1.0)
        f2 = lab("30 种语言 + 22 种中文方言 = 52 种", 28, OC, weight=BOLD).move_to([0, -1.6, 0])
        self.say("它能听 30 种语言和 22 种中文方言，一共 52 种，还会先判断说的是哪种语言。",
                 FadeIn(f2, shift=UP * 0.15), run_time=0.8)
        self.wipe()

        # ---- the example sentence
        st = lab("「" + SENT + "」", 34, INK, weight=BOLD).move_to([0, 2.55, 0])
        x0, x1, yc, ys = -6.0, 6.0, 0.55, 1.75
        ev = env_bars(x0, x1, yc, ys, QC)
        axis = Line([x0, yc - 1.55, 0], [x1, yc - 1.55, 0], color=LINE, stroke_width=2)
        tk = time_ticks(x0, x1, yc - 1.55)
        info = lab("用 1.7B 版本 · 例子是一句 5 秒的中文", 26, OC).move_to([0, -1.95, 0])
        self.say("后面都用 1.7B 版本。例子是这句 5 秒的中文，先听一遍。",
                 FadeIn(st, shift=DOWN * 0.15), Create(axis), FadeIn(tk), FadeIn(info), run_time=0.9)
        head = Line([x0, yc - 1.4, 0], [x0, yc + 1.5, 0], color=OC, stroke_width=3)
        self.add(head)
        self.play_clip(CLIP, 5.0, ShowIncreasingSubsets(ev, rate_func=linear),
                       head.animate(rate_func=linear).move_to([x1, yc + 0.05, 0]))
        self.play(FadeOut(head), run_time=0.3)
        self.wipe()

        # ---- pipeline
        names = ["波形", "log-mel 图", "AuT 编码器", "投影器", "Qwen3-1.7B"]
        cols = [XC, VC, QC, PURPLE, OC]
        shapes = ["80000 个数", "128 × 500", "65 × 1024", "65 × 2048", ""]
        bw, gap, y = 2.2, 0.42, 1.25
        xs = [-(2 * (bw + gap)) + k * (bw + gap) for k in range(5)]
        boxes = [mbox(n, bw, 1.0, c, 26) .move_to([x, y, 0]) for n, c, x in zip(names, cols, xs)]
        arrs = [arrow(boxes[k].get_right(), boxes[k + 1].get_left(), color=INK2, buff=0.05) for k in range(4)]
        shp = [num(s, 22, c).move_to([x, y - 0.8, 0]) if s else VMobject() for s, c, x in zip(shapes, cols, xs)]
        self.sayq("整条流水线：波形先变成一张 log-mel 图，再经过 AuT 编码器和投影器，变成一排向量。",
                  ([FadeIn(boxes[0]), FadeIn(shp[0]), GrowArrow(arrs[0]), FadeIn(boxes[1]), FadeIn(shp[1])], 1.0),
                  ([GrowArrow(arrs[1]), FadeIn(boxes[2]), FadeIn(shp[2]), GrowArrow(arrs[2]), FadeIn(boxes[3]), FadeIn(shp[3])], 1.0))
        out = VGroup(M("language Chinese", 26, OC), M("<asr_text>", 26, SC), T(SENT, 26, INK)).arrange(RIGHT, buff=0.08)
        out.move_to([0, -1.05, 0])
        oa = arrow(boxes[4].get_bottom(), [xs[4], out.get_top()[1] + 0.05, 0], color=OC, buff=0.08)
        u1 = Underline(out[0], color=OC, buff=0.08); u2 = Underline(out[1], color=SC, buff=0.08)
        l1 = lab("语种", 24, OC).next_to(out[0], DOWN, buff=0.28)
        l2 = lab("标记", 24, SC).next_to(out[1], DOWN, buff=0.28)
        l3 = lab("识别出的文字", 24, INK).next_to(out[2], DOWN, buff=0.28)
        self.sayq("最后 Qwen3 大模型写出文字：先写语种 Chinese，再写 asr_text 标记，后面才是这句话。",
                  ([GrowArrow(arrs[3]), FadeIn(boxes[4]), GrowArrow(oa), FadeIn(out, shift=DOWN * 0.1)], 1.2),
                  ([Create(u1), Create(u2), FadeIn(l1), FadeIn(l2), FadeIn(l3)], 0.9), extra=0.5)
        tokl = lab("token = 模型一次读的一个单位，进模型前是一串数（向量）", 26, INK).move_to([0, -2.25, 0])
        self.say("大模型读的单位叫 token；送进模型之前，每个 token 都是一串数，叫向量。",
                 FadeIn(tokl, shift=UP * 0.1), run_time=0.8)
        b1 = bracket(xs[0] - bw / 2, xs[3] + bw / 2, 2.05, VC, down=True)
        b2 = bracket(xs[4] - bw / 2, xs[4] + bw / 2, 2.05, OC, down=True)
        t1 = lab("上集：声音 → 65 个向量", 26, VC, weight=BOLD).next_to(b1, UP, buff=0.12)
        t2 = lab("下集：写出文字", 26, OC, weight=BOLD).next_to(b2, UP, buff=0.12)
        self.sayq("上集讲到这 65 个向量为止；下集讲大模型怎么把它们一个字一个字写成文字。",
                  ([Create(b1), FadeIn(t1), Indicate(shp[3], color=PURPLE)], 1.0), ([Create(b2), FadeIn(t2)], 0.8))
        self.wipe()
        self.show_card("小结：Qwen3-ASR 是音频编码器接大模型；上集先看声音怎么变成 65 个向量。", recap(
            "Qwen3-ASR = 音频编码器 + 投影器 + Qwen3 大模型",
            "上集：5 秒的声音 → 65 个向量",
            "下集：大模型把向量写成文字"))

    # ================================================================ 2
    def s_sample(self):
        self.section("采样：声音变成一串数", "2")
        x0, x1, yc, ys = -6.2, 1.4, 0.15, 1.3
        tt = np.linspace(0, 2.5, 600)
        curve = wave_line(np.sin(2 * np.pi * tt), x0, x1, yc, ys, QC, sw=3.5)
        axis = Line([x0, yc, 0], [x1, yc, 0], color=LINE, stroke_width=2)
        xp = x0 + (x1 - x0) * 0.25 / 2.5; xt = x0 + (x1 - x0) * 0.75 / 2.5
        hi = lab("气压高：挤紧", 24, QC).move_to([xp, yc + ys + 0.4, 0])
        lo = lab("气压低：放松", 24, QC).move_to([xt, yc - ys - 0.4, 0])
        tl = lab("时间 →", 24, INK).next_to(axis, RIGHT, buff=0.15)
        self.say("声音是空气在振动：空气一会儿挤紧、一会儿放松，压力忽高忽低。",
                 Create(axis), Create(curve), FadeIn(hi), FadeIn(lo), FadeIn(tl), run_time=1.4)
        chain = VGroup(chip("空气振动", QC, 24, mono=False), chip("麦克风", OC, 24, mono=False),
                       chip("电压曲线", VC, 24, mono=False)).arrange(RIGHT, buff=0.7).move_to([4.3, 2.4, 0])
        chain[1].shift(UP * 0)
        ca = VGroup(arrow(chain[0].get_right(), chain[1].get_left(), buff=0.06), arrow(chain[1].get_right(), chain[2].get_left(), buff=0.06))
        chain_g = VGroup(chain, ca)
        chain_g.move_to([-1.2, 2.65, 0])
        self.say("麦克风再把压力的高低变成电压的高低，得到一条连续的曲线。", FadeIn(chain_g, shift=LEFT * 0.2), run_time=1.0)
        npt = 26
        sx = np.linspace(x0, x1, npt)
        sv = np.sin(2 * np.pi * np.linspace(0, 2.5, npt))
        stems = VGroup(*[Line([x, yc, 0], [x, yc + ys * v, 0], color=OC, stroke_width=2) for x, v in zip(sx, sv)])
        dots = VGroup(*[Dot([x, yc + ys * v, 0], radius=0.06, color=OC) for x, v in zip(sx, sv)])
        dl = lab("每个点 = 一个样本", 26, OC, weight=BOLD).move_to([4.4, 1.3, 0])
        info = VGroup(lab("采样率 16000 Hz", 28, OC, weight=BOLD), lab("= 每秒量 16000 次", 26, INK),
                      lab("相邻两点隔 0.0625 毫秒", 26, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([4.5, -0.95, 0])
        self.sayq("每隔一小段时间量一次电压，这叫采样；每秒量多少次叫采样率，Qwen3-ASR 用 16000。",
                  ([curve.animate.set_stroke(opacity=0.3)], 0.5),
                  ([LaggedStart(*[FadeIn(d, scale=1.6) for d in dots], lag_ratio=0.05), FadeIn(stems), FadeIn(dl)], 1.4),
                  ([FadeIn(info, shift=LEFT * 0.2)], 0.8), extra=0.5)
        self.wipe()

        # ---- why 16000: aliasing
        ax0, ax1, ay, ays = -6.2, 2.0, 0.8, 1.25
        t10 = np.linspace(0, 0.010, 1400)
        fast = wave_line(np.sin(2 * np.pi * 700 * t10), ax0, ax1, ay, ays, QC, sw=2.5)
        aax = Line([ax0, ay, 0], [ax1, ay, 0], color=LINE, stroke_width=2)
        tlab = VGroup(num("0", 22).move_to([ax0, ay - ays - 0.35, 0]), num("10 毫秒" if False else "10 ms", 22).move_to([ax1, ay - ays - 0.35, 0]))
        fl = lab("700 Hz：每秒振动 700 次", 26, QC, weight=BOLD).move_to([4.4, 2.3, 0])
        self.say("振动的快慢叫频率，单位是赫兹，就是每秒振动多少次。比如这条 700 赫兹的波。",
                 Create(aax), Create(fast), FadeIn(tlab), FadeIn(fl), run_time=1.4)
        axx = np.linspace(ax0, ax1, 9)
        adots = VGroup(*[Dot([x, ay + ays * v, 0], radius=0.11, color=OC) for x, v in zip(axx, AL_PTS)])
        slow = DashedVMobject(wave_line(-np.sin(2 * np.pi * 100 * t10), ax0, ax1, ay, ays, KC, sw=4), num_dashes=50)
        sl1 = lab("每秒只量 800 次", 26, OC, weight=BOLD).move_to([4.4, 1.5, 0])
        sl2 = lab("点却落在 100 Hz 的慢波上", 26, KC, weight=BOLD).move_to([4.4, 0.7, 0])
        self.sayq("如果每秒只量 800 次，量到的点连起来，却像一条 100 赫兹的慢波。",
                  ([LaggedStart(*[FadeIn(d, scale=1.5) for d in adots], lag_ratio=0.12), FadeIn(sl1)], 1.2),
                  ([fast.animate.set_stroke(opacity=0.25), Create(slow), FadeIn(sl2)], 1.2), extra=0.5)
        rule = VGroup(lab("采样率 ≥ 2 × 最高频率", 30, INK, weight=BOLD),
                      lab("人声主要在 8000 Hz 以下 → 2 × 8000 = 16000", 26, OC)).arrange(DOWN, buff=0.22).move_to([0, -1.75, 0])
        self.say("规律：采样率至少是最高频率的 2 倍。人声主要在 8000 赫兹以下，所以用 16000。",
                 FadeIn(rule, shift=UP * 0.1), run_time=0.9, extra=0.5)
        self.wipe()

        # ---- the real sentence
        x0, x1 = -6.0, 6.0
        ev = env_bars(x0, x1, 0.9, 1.75, QC)
        base = Line([x0, -0.75, 0], [x1, -0.75, 0], color=LINE, stroke_width=2)
        tk = time_ticks(x0, x1, -0.75)
        cnt = lab("5 秒 × 16000 = 80000 个数", 30, OC, weight=BOLD).move_to([0, -1.95, 0])
        self.say("回到我们的句子：5 秒乘以 16000，一共是 80000 个数。",
                 FadeIn(ev), Create(base), FadeIn(tk), FadeIn(cnt, shift=UP * 0.1), run_time=1.2)
        # zoom 1: 25 ms around 1.0 s
        top = VGroup(ev, base)
        self.play_more(FadeOut(cnt), FadeOut(tk), top.animate.scale(0.55).move_to([0, 2.15, 0]), run_time=0.8)
        xr = tx(1.0, -3.3, 3.3)
        zr = Rectangle(width=0.16, height=1.05, stroke_color=OC, stroke_width=3).move_to([xr, 2.38, 0])
        seg = WAVE[F0S:F0S + WIN]
        zs = 0.95 / np.abs(seg).max()
        zl = wave_line(seg, -6.0, 6.0, 0.0, zs, VC, sw=2.5)
        za = Line([-6.0, 0, 0], [6.0, 0, 0], color=LINE, stroke_width=1.5)
        cl = VGroup(DashedLine(zr.get_corner(DL), [-6.0, 1.0, 0], color=OC, stroke_width=2),
                    DashedLine(zr.get_corner(DR), [6.0, 1.0, 0], color=OC, stroke_width=2))
        zt = lab("第 1 秒附近的 25 毫秒 = 400 个点", 26, VC, weight=BOLD).move_to([0, -1.6, 0])
        self.say("放大第 1 秒附近的 25 毫秒，也就是 400 个点，能看到波形的起伏。",
                 Create(zr), Create(cl), Create(za), Create(zl), FadeIn(zt), run_time=1.2)
        # zoom 2: 40 samples
        seg2 = WAVE[16000:16040]
        self.play_more(FadeOut(VGroup(top, zr, cl, zt)), VGroup(zl, za).animate.scale(0.5).move_to([0, 2.2, 0]), run_time=0.8)
        k0 = (16000 - F0S) / (WIN - 1)
        k1 = (16039 - F0S) / (WIN - 1)
        zx0, zx1 = -3.0 + 6.0 * k0, -3.0 + 6.0 * k1
        zr2 = Rectangle(width=zx1 - zx0 + 0.06, height=1.1, stroke_color=OC, stroke_width=3).move_to([(zx0 + zx1) / 2, 2.2, 0])
        ss = 1.15 / np.abs(seg2).max()
        sx2 = np.linspace(-6.0, 6.0, 40)
        yb = 0.15
        st2 = VGroup(*[Line([x, yb, 0], [x, yb + ss * v, 0], color=OC, stroke_width=2) for x, v in zip(sx2, seg2)])
        dt2 = VGroup(*[Dot([x, yb + ss * v, 0], radius=0.06, color=OC) for x, v in zip(sx2, seg2)])
        ba = Line([-6.1, yb, 0], [6.1, yb, 0], color=LINE, stroke_width=1.5)
        vals = [f"{v:.3f}" for v in seg2[:6]]
        row = VGroup(*[mbox(s_.replace("-", "−"), 1.3, 0.55, OC, 24, mono=True) for s_ in vals]).arrange(RIGHT, buff=0.12)
        row.add(lab("…", 26)).arrange(RIGHT, buff=0.12).move_to([0, -1.75, 0])
        hl = VGroup(*[SurroundingRectangle(dt2[i], color=INK, buff=0.05) for i in range(6)])
        self.sayq("再放大到 40 个点，也就是 2.5 毫秒：每个点是一个样本，一个负 1 到 1 之间的小数。",
                  ([Create(zr2), Create(ba), FadeIn(st2), FadeIn(dt2)], 1.0), ([FadeIn(row, shift=UP * 0.1), Create(hl)], 0.8), extra=0.5)
        self.wipe()
        self.show_card("小结：每秒量 16000 次，5 秒的句子就是 80000 个数。", recap(
            "采样：每隔固定时间量一次，每个数叫一个样本",
            "16000 Hz 采样，能表示到 8000 Hz，够人声用",
            "5 秒 = 80000 个数"))

    # ================================================================ 3
    def s_frame(self):
        self.section("分帧和加窗", "3")
        x0, x1 = -6.0, 6.0
        ev = env_bars(x0, x1, 1.95, 0.95, QC)
        tk = time_ticks(x0, x1, 0.95)
        base = Line([x0, 0.95, 0], [x1, 0.95, 0], color=LINE, stroke_width=2)
        picks = [1.0, 2.2, 3.4]
        snips = VGroup()
        links = VGroup()
        for k, t in enumerate(picks):
            s0 = int(t * SR)
            seg = WAVE[s0:s0 + 320]
            cx = -4.2 + 4.2 * k
            sl = wave_line(seg / np.abs(seg).max(), cx - 1.8, cx + 1.8, -0.9, 0.7, [VC, OC, SC][k], sw=2.5)
            fr = RoundedRectangle(corner_radius=0.1, width=3.9, height=1.9, stroke_color=[VC, OC, SC][k], stroke_width=2).move_to([cx, -0.9, 0])
            tl = lab(f"{t:.1f} 秒处的 20 毫秒", 24, [VC, OC, SC][k]).move_to([cx, -2.15, 0])
            mx = tx(t, x0, x1)
            links.add(DashedLine([mx, 1.0, 0], fr.get_top(), color=[VC, OC, SC][k], stroke_width=2))
            snips.add(VGroup(fr, sl, tl))
        self.sayq("80000 个数看不出说了什么，要看每个时刻有哪些频率；而频率一直在变，这 3 处就完全不同。",
                  ([FadeIn(ev), Create(base), FadeIn(tk)], 1.0),
                  ([LaggedStart(*[FadeIn(s) for s in snips], lag_ratio=0.25), Create(links)], 1.4), extra=0.5)
        self.wipe()

        # ---- frames on the real wave
        S_A, S_B = F0S, F0S + 720
        seg = WAVE[S_A:S_B]
        yw = 0.15
        ws = 0.8 / np.abs(seg).max()
        wl = wave_line(seg, -6.0, 6.0, yw, ws, QC, sw=2)
        wa = Line([-6.0, yw, 0], [6.0, yw, 0], color=LINE, stroke_width=1.5)

        def sx(s):
            return -6.0 + 12.0 * (s - S_A) / (S_B - S_A)
        fcols = [VC, OC, SC]
        frs, labs, guides = [], [], []
        for j in range(3):
            a = (FI + j) * HOP - NFFT // 2
            b = a + WIN
            y = 2.6 - 0.6 * j
            frs.append(bracket(sx(a), sx(b), y, fcols[j]))
            labs.append(lab(f"第 {FI + j} 帧", 24, fcols[j], weight=BOLD).move_to([[-2.67, -1.5, 1.5][j], y + 0.24, 0]))
            guides.append(VGroup(DashedLine([sx(a), y - 0.15, 0], [sx(a), yw - 0.85, 0], color=fcols[j], stroke_width=1.5),
                                 DashedLine([sx(b), y - 0.15, 0], [sx(b), yw - 0.85, 0], color=fcols[j], stroke_width=1.5)))
        i1 = lab("每帧 400 个点 = 25 毫秒", 26, VC, weight=BOLD).move_to([-3.4, -1.25, 0])
        self.say("所以切成很短的帧：每帧 400 个点，也就是 25 毫秒，这么短的时间里频率基本不变。",
                 Create(wa), Create(wl), Create(frs[0]), FadeIn(labs[0]), Create(guides[0]), FadeIn(i1), run_time=1.2)
        i2 = lab("帧移 160 个点 = 10 毫秒", 26, OC, weight=BOLD).move_to([3.4, -1.25, 0])
        self.say("下一帧往后挪 160 个点，也就是 10 毫秒，这一步叫帧移。",
                 Create(frs[1]), FadeIn(labs[1]), Create(guides[1]), FadeIn(i2), run_time=1.0)
        ov = Rectangle(width=sx(F0S + WIN) - sx(F0S + HOP), height=1.7, stroke_width=0, fill_color=OC, fill_opacity=0.16)
        ov.move_to([(sx(F0S + HOP) + sx(F0S + WIN)) / 2, yw, 0])
        i3 = lab("相邻两帧重叠 400 − 160 = 240 个点", 26, INK).move_to([0, -1.85, 0])
        self.say("相邻两帧有 240 个点是重叠的，交界处的声音不会被切断丢掉。",
                 Create(frs[2]), FadeIn(labs[2]), Create(guides[2]), FadeIn(ov), FadeIn(i3), run_time=1.0, extra=0.3)
        self.wipe()
        f1 = lab("两头各补 200 个点，每 160 个点起一帧：", 28, INK).move_to([0, 1.7, 0])
        f2 = num("1 + 80000 ÷ 160 = 501 帧", 32, OC).move_to([0, 0.8, 0])
        f3 = num("501 − 1 = 500 帧", 32, VC).move_to([0, -0.2, 0])
        f4 = lab("每秒 100 帧：5 秒 = 500 帧", 30, INK, weight=BOLD).move_to([0, -1.3, 0])
        self.sayq("两头各补 200 个点，每 160 点起一帧，得到 501 帧；丢掉最后一帧，正好 500 帧。",
                  ([FadeIn(f1), FadeIn(f2, shift=UP * 0.1)], 1.0), ([FadeIn(f3, shift=UP * 0.1), FadeIn(f4)], 0.9), extra=0.6)
        self.wipe()

        # ---- Hann window on frame 100
        rx0, rx1 = -5.8, 2.6
        rs = 0.62 / np.abs(RAWF).max()
        r1 = wave_line(RAWF, rx0, rx1, 2.1, rs, QC, sw=2.2)
        a1 = Line([rx0, 2.1, 0], [rx1, 2.1, 0], color=LINE, stroke_width=1.5)
        ends = VGroup(Dot([rx0, 2.1 + rs * RAWF[0], 0], radius=0.1, color=RED), Dot([rx1, 2.1 + rs * RAWF[-1], 0], radius=0.1, color=RED))
        L1 = lab("硬切下来的第 100 帧", 26, QC, weight=BOLD).move_to([4.75, 2.1, 0])
        self.say("直接把一帧硬切下来，它的两头不是 0，会突然断掉。",
                 Create(a1), Create(r1), FadeIn(L1), run_time=1.0)
        self.play_more(FadeIn(ends, scale=1.5), Flash(ends[0], color=RED), Flash(ends[1], color=RED), run_time=0.8)
        hc = wave_line(HANN, rx0, rx1, 0.0, 1.0, OC, sw=3)
        a2 = Line([rx0, 0.0, 0], [rx1, 0.0, 0], color=LINE, stroke_width=1.5)
        L2 = VGroup(lab("汉宁窗", 26, OC, weight=BOLD), lab("中间 1，两头 0", 24, INK)).arrange(DOWN, buff=0.12).move_to([4.75, 0.45, 0])
        self.say("所以先乘一个汉宁窗：中间是 1，往两头平滑地降到 0。",
                 Create(a2), Create(hc), FadeIn(L2), run_time=1.0)
        w1 = wave_line(FRAME0, rx0, rx1, -1.6, rs, VC, sw=2.2)
        a3 = Line([rx0, -1.6, 0], [rx1, -1.6, 0], color=LINE, stroke_width=1.5)
        L3 = lab("逐点相乘", 26, VC, weight=BOLD).move_to([4.75, -1.6, 0])
        self.say("两者逐点相乘：帧的两头被压到 0，中间基本不变。这就是第 100 帧加窗后的真实数据。",
                 Create(a3), Create(w1), FadeIn(L3), run_time=1.3)
        self.wipe()

        # ---- leakage demo
        def chart(db, xa, xb, color, title):
            hts = np.clip((db + 80) / 80, 0, 1) * 3.3
            b = bars(hts, xa, xb, -1.2, color, wfrac=0.8)
            ax = Line([xa, -1.2, 0], [xb, -1.2, 0], color=INK2, stroke_width=2)
            tks = VGroup()
            for f in (0, 1000, 2000):
                x = xa + (xb - xa) * (f / 40 + 0.5) / 51
                tks.add(num(f"{f}", 20).move_to([x, -1.5, 0]))
            tt = lab(title, 26, color, weight=BOLD).move_to([(xa + xb) / 2, 2.6, 0])
            return VGroup(b, ax, tks, tt)
        cL = chart(LKR, -6.2, -0.6, RED, "硬切")
        cR = chart(LKH, 0.6, 6.2, VC, "乘汉宁窗")
        hz = lab("横轴：频率（Hz）　竖轴：能量（按数量级）", 24).move_to([0, -2.1, 0])
        self.sayq("拿 1020 赫兹的纯音试试：硬切的能量散向两边，叫频谱泄漏；加窗后集中多了。",
                  ([FadeIn(cL[1:]), FadeIn(cR[1:]), FadeIn(hz)], 0.6),
                  ([LaggedStart(*[GrowFromEdge(b, DOWN) for b in cL[0]], lag_ratio=0.02),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in cR[0]], lag_ratio=0.02)], 1.6), extra=0.7)
        self.wipe()
        self.show_card("小结：25 毫秒一帧，每 10 毫秒起一帧，5 秒共 500 帧；每帧先乘汉宁窗。", recap(
            "每帧 400 点 = 25 毫秒；帧移 160 点 = 10 毫秒",
            "5 秒 → 500 帧，每秒 100 帧",
            "乘汉宁窗，避免两头断崖带来的假频率"))

    # ================================================================ 4
    def s_fft(self):
        self.section("傅里叶变换：一帧变成频谱", "4")
        x0, x1 = -6.2, 0.6
        t10 = np.linspace(0, 0.010, 1200)
        a = np.sin(2 * np.pi * 200 * t10); b = 0.5 * np.sin(2 * np.pi * 600 * t10)
        ra = wave_line(a, x0, x1, 2.2, 0.45, QC, sw=3)
        rb = wave_line(b, x0, x1, 0.9, 0.45, OC, sw=3)
        rc = wave_line(a + b, x0, x1, -0.75, 0.55, VC, sw=3)
        la = lab("200 Hz", 24, QC, weight=BOLD).next_to(ra, LEFT, buff=0.15)
        lb = lab("600 Hz，弱一半", 24, OC, weight=BOLD).move_to([x0 + 1.0, 1.55, 0])
        lc = lab("两者相加", 24, VC, weight=BOLD).move_to([x0 + 0.8, 0.15, 0])
        la.move_to([x0 + 0.6, 2.85, 0])
        pl = VGroup(lab("+", 30, INK).move_to([x1 + 0.3, 1.55, 0]))
        self.say("下一步是傅里叶变换。它说的是：任何一段起伏，都能拆成很多正弦波的叠加。",
                 Create(ra), FadeIn(la), run_time=1.0)
        self.say("比如 200 赫兹加上一个弱一半的 600 赫兹，叠起来就是下面这条线。",
                 Create(rb), FadeIn(lb), Create(rc), FadeIn(lc), run_time=1.4)
        sx0, sx1, sb = 1.9, 6.3, -1.1

        def fx(f):
            return sx0 + (sx1 - sx0) * f / 1000
        sax = Line([sx0, sb, 0], [sx1, sb, 0], color=INK2, stroke_width=2)
        stk = VGroup(*[num(str(f), 20).move_to([fx(f), sb - 0.3, 0]) for f in (0, 200, 400, 600, 800, 1000)])
        b1 = Rectangle(width=0.32, height=2.4, stroke_width=0, fill_color=QC, fill_opacity=0.9).move_to([fx(200), sb + 1.2, 0])
        b2 = Rectangle(width=0.32, height=1.2, stroke_width=0, fill_color=OC, fill_opacity=0.9).move_to([fx(600), sb + 0.6, 0])
        st = lab("频谱：每个频率有多强", 26, INK, weight=BOLD).move_to([(sx0 + sx1) / 2, 2.6, 0])
        ar = arrow([x1 + 0.1, -0.75, 0], [sx0 - 0.1, -0.2, 0], color=VC)
        fm = VGroup(lab("强度：拿 f 赫兹的正弦、余弦和信号逐点相乘再相加", 24, INK),
                    num("Σ 信号[n] × sin(2π·f·n / 16000)", 24, OC)).arrange(DOWN, buff=0.15).move_to([0, -2.05, 0])
        self.sayq("傅里叶变换反过来，告诉你每个频率多强：拿正弦、余弦和信号逐点相乘再相加。",
                  ([GrowArrow(ar), Create(sax), FadeIn(stk), FadeIn(st), GrowFromEdge(b1, DOWN), GrowFromEdge(b2, DOWN)], 1.2),
                  ([FadeIn(fm, shift=UP * 0.1)], 0.7), extra=0.6)
        self.wipe()

        # ---- real frame
        fl = wave_line(FRAME0, -6.2, -2.4, 0.9, 1.0 / np.abs(FRAME0).max(), VC, sw=2)
        flab = lab("第 100 帧：400 个点", 24, VC, weight=BOLD).move_to([-4.3, 2.3, 0])
        fbx = mbox("傅里叶变换", 2.0, 0.8, QC, 26).move_to([-0.9, 0.9, 0])
        aa = arrow([-2.3, 0.9, 0], fbx.get_left(), color=INK2)
        info = VGroup(lab("201 个频率格", 30, OC, weight=BOLD), num("400 ÷ 2 + 1 = 201", 26, INK),
                      num("16000 ÷ 400 = 40 Hz 一格", 26, INK), num("0, 40, 80, … , 8000 Hz", 26, INK)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.7, 1.1, 0])
        ab = arrow(fbx.get_right(), [info.get_left()[0] - 0.1, 0.9, 0], color=INK2)
        self.sayq("对真实的第 100 帧做傅里叶变换：400 个点进，201 个频率格出，0 到 8000 赫兹，每格 40。",
                  ([Create(fl), FadeIn(flab), GrowArrow(aa), FadeIn(fbx)], 1.0),
                  ([GrowArrow(ab), FadeIn(info, shift=LEFT * 0.2)], 1.0), extra=0.5)
        en = VGroup(lab("每格算出两个数：余弦部分 a、正弦部分 b", 26, INK),
                    num("能量 = a² + b²", 30, OC)).arrange(DOWN, buff=0.2).move_to([0, -1.55, 0])
        self.say("每格算出余弦和正弦两部分，各自平方再相加，就是这个频率的能量。",
                 FadeIn(en, shift=UP * 0.1), run_time=0.9, extra=0.3)
        self.wipe()

        # ---- the real spectrum
        db = 10 * np.log10(SPEC0 + 1e-12)
        H = np.clip((db + 40) / 60, 0, 1) * 3.3
        base = -1.25
        full = bars(H, -6.0, 6.0, base, QC, wfrac=0.7)
        fax = Line([-6.0, base, 0], [6.0, base, 0], color=INK2, stroke_width=2)
        ftk = VGroup(*[num(f"{f}", 20).move_to([-6.0 + 12.0 * (f / 40 + 0.5) / 201, base - 0.3, 0]) for f in (0, 2000, 4000, 6000, 8000)])
        yl = lab("竖轴：能量（按数量级）", 24).move_to([3.7, 2.7, 0])
        xl = lab("横轴：频率（Hz）", 24).move_to([0, -2.05, 0])
        self.say("这就是第 100 帧的频谱。能量大小差了上万倍，所以竖轴按数量级来画。",
                 FadeIn(fax), FadeIn(ftk), FadeIn(yl), FadeIn(xl),
                 LaggedStart(*[GrowFromEdge(b, DOWN) for b in full], lag_ratio=0.005), run_time=1.6)
        nz = 26
        zb = bars(H[:nz], -6.0, 6.0, base, QC, wfrac=0.7)
        ztk = VGroup(*[num(f"{f}", 20).move_to([-6.0 + 12.0 * (f / 40 + 0.5) / nz, base - 0.3, 0]) for f in (0, 200, 400, 600, 800, 1000)])
        for f in (280, 560, 840):
            zb[f // 40].set_fill(OC)
        self.play_more(ReplacementTransform(VGroup(*full[:nz]), zb), FadeOut(VGroup(*full[nz:])), ReplacementTransform(ftk, ztk), run_time=1.2)
        pk = VGroup()
        for f, t, c in ((280, "基频 280", OC), (560, "2 倍 560", OC), (840, "3 倍 840", OC)):
            i = f // 40
            x = -6.0 + 12.0 * (i + 0.5) / nz
            pk.add(lab(t, 22, c, weight=BOLD).move_to([x, base + H[i] + 0.3, 0]))
        self.say("放大 0 到 1000 赫兹：280、560、840 附近等间距的尖峰，是声带振动的谐波。",
                 FadeIn(pk), run_time=1.0, extra=0.5)
        dc = lab("缓慢偏移", 24, KC, weight=BOLD).move_to([-4.15, 0.6, 0])
        dca = arrow(dc.get_left() + LEFT * 0.03, [-5.12, 0.6, 0], color=KC, buff=0.02)
        self.say("最左边那两根，是录音整体的缓慢偏移，和说的内容关系不大。",
                 FadeIn(dc), GrowArrow(dca), zb[0].animate.set_fill(KC), zb[1].animate.set_fill(KC), run_time=0.9)
        self.wipe()

        # ---- spectrogram
        sp = img(SPEC_IMG, 11.0, 3.9).move_to([0.3, 0.3, 0])
        xi = sp.get_left()[0] + 11.0 * (FI + 0.5) / N_FR
        col = Rectangle(width=0.08, height=4.0, stroke_color=OC, stroke_width=3).move_to([xi, 0.3, 0])
        cl = lab("第 100 帧", 24, OC, weight=BOLD).move_to([xi + 0.2, 2.6, 0])
        yl = lab("竖轴：201 个频率格，0～8000 Hz，低频在下", 24).move_to([0.3, -1.95, 0])
        xl = lab("横轴：500 帧 = 5 秒", 24).move_to([0.3, -2.4, 0])
        self.say("每一帧都这样做，500 个频谱竖着并排，就是一张 201 乘 500 的频谱图。",
                 FadeIn(sp), FadeIn(yl), FadeIn(xl), run_time=1.2)
        self.play_more(Create(col), FadeIn(cl), run_time=0.6)
        self.wipe()
        self.show_card("小结：傅里叶变换把一帧拆成各频率的能量；每帧 201 个数，500 帧拼成频谱图。", recap(
            "傅里叶变换：一帧拆成各个频率有多强",
            "400 点 → 201 格，0～8000 Hz，每格 40 Hz",
            "取平方得能量；500 帧 → 201 × 500 的频谱图"))

    # ================================================================ 5
    def s_mel(self):
        self.section("Mel 滤波器和取对数", "5")
        X0, X1 = -6.0, 6.0
        mmax = hz2mel(8000)[0]

        def hx(f):
            return X0 + (X1 - X0) * f / 8000

        def mx(f):
            return X0 + (X1 - X0) * hz2mel(f)[0] / mmax
        y1, y2 = 1.55, -0.85
        a1 = Line([X0, y1, 0], [X1, y1, 0], color=INK2, stroke_width=3)
        a2 = Line([X0, y2, 0], [X1, y2, 0], color=VC, stroke_width=3)
        t1 = lab("赫兹：等间距", 26, INK, weight=BOLD).move_to([-4.6, y1 + 0.95, 0])
        t2 = lab("mel：按人耳的感觉", 26, VC, weight=BOLD).move_to([1.6, y2 + 0.6, 0])
        k1 = VGroup(*[num(str(f), 20).move_to([hx(f), y1 + 0.35, 0]) for f in (0, 4000, 8000)])
        pts = [(300, QC, -1), (600, QC, 1), (6000, OC, -1), (6300, OC, 1)]
        d1, d2, lk = VGroup(), VGroup(), VGroup()
        for f, c, s in pts:
            d1.add(Dot([hx(f), y1, 0], radius=0.09, color=c), num(str(f), 22, c).move_to([hx(f) + 0.0, y1 - 0.4 if s < 0 else y1 + 0.35 + 0.0, 0]))
            d2.add(Dot([mx(f), y2, 0], radius=0.09, color=c), num(str(f), 22, c).move_to([mx(f), y2 + 0.38 if s > 0 else y2 - 0.38, 0]))
            lk.add(DashedLine([hx(f), y1 - 0.1, 0], [mx(f), y2 + 0.1, 0], color=c, stroke_width=2))
        for m in d1:
            if isinstance(m, Text) and m.text == "600":
                m.shift(RIGHT * 0.25)
            if isinstance(m, Text) and m.text == "300":
                m.shift(LEFT * 0.2)
        self.say("201 个格子是等间距的，人耳不是：300 和 600 赫兹差很多，6000 和 6300 就差得少。",
                 Create(a1), FadeIn(t1), FadeIn(k1), FadeIn(d1), run_time=1.0)
        n1 = lab("低频：拉开", 26, QC, weight=BOLD).move_to([-3.3, -1.95, 0])
        n2 = lab("高频：挤紧", 26, OC, weight=BOLD).move_to([3.9, -1.95, 0])
        self.say("mel 刻度按人耳的感觉重新排列频率：低频拉开，高频挤紧。",
                 Create(a2), FadeIn(t2), Create(lk), FadeIn(d2), FadeIn(n1), FadeIn(n2), run_time=1.4, extra=0.5)
        self.wipe()

        # ---- triangles
        base, hgt = -1.2, 2.2
        tri = VGroup()
        for i in range(N_MELS):
            l, c, r = MPTS[i], MPTS[i + 1], MPTS[i + 2]
            col = [QC, VC][i % 2]
            tri.add(VMobject(stroke_color=col, stroke_width=1.6).set_points_as_corners(
                [[hx(l), base, 0], [hx(c), base + hgt, 0], [hx(r), base, 0]]))
        ax = Line([X0, base, 0], [X1, base, 0], color=INK2, stroke_width=2)
        tk = VGroup(*[num(str(f), 20).move_to([hx(f), base - 0.3, 0]) for f in range(0, 8001, 2000)])
        hz = VMobject()
        tl = lab("128 个三角形滤波器 · 横轴：频率（Hz）", 28, INK, weight=BOLD).move_to([0, 2.6, 0])
        self.say("Qwen3-ASR 用 128 个三角形滤波器，每个三角只收一小段频率的能量。",
                 Create(ax), FadeIn(tk), FadeIn(hz), FadeIn(tl), LaggedStart(*[Create(t) for t in tri], lag_ratio=0.01), run_time=2.0)
        tri[0].set_stroke(OC, width=4); tri[-1].set_stroke(OC, width=4)
        lo = VGroup(lab("最窄 ≈ 47 Hz", 26, OC, weight=BOLD), lab(f"1000 Hz 以下就有 {N_BELOW_1K} 个", 24, INK)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([-3.6, 1.7, 0])
        hi = lab("最宽 ≈ 377 Hz", 26, OC, weight=BOLD).move_to([4.4, 1.55, 0])
        la = arrow(lo.get_left() + DOWN * 0.05 + LEFT * 0.05, [hx(30), base + hgt + 0.05, 0], color=OC)
        ha = arrow(hi.get_bottom(), [hx(MPTS[-2]), base + hgt + 0.05, 0], color=OC)
        self.say("低频的三角很窄，最窄约 47 赫兹；高频的很宽，最宽约 377 赫兹。",
                 FadeIn(lo), GrowArrow(la), FadeIn(hi), GrowArrow(ha), run_time=1.0, extra=0.5)
        self.wipe()

        # ---- matrix product
        fbm = Rectangle(width=2.9, height=1.85, stroke_color=VC, stroke_width=2.5, fill_color=VC, fill_opacity=0.2)
        fbl = num("128 × 201", 24, INK).move_to(fbm)
        vec = Rectangle(width=0.4, height=2.9, stroke_color=QC, stroke_width=2.5, fill_color=QC, fill_opacity=0.25)
        out = Rectangle(width=0.4, height=1.85, stroke_color=OC, stroke_width=2.5, fill_color=OC, fill_opacity=0.3)
        dot_ = lab("·", 40)
        eq = lab("=", 34)
        grp = VGroup(VGroup(fbm, fbl), dot_, vec, eq, out).arrange(RIGHT, buff=0.4).move_to([0, 0.6, 0])
        lbs = VGroup(lab("滤波器", 24, VC).next_to(fbm, DOWN, buff=0.2),
                     lab("201 个能量", 24, QC).next_to(vec, DOWN, buff=0.2),
                     lab("128 个数", 24, OC).next_to(out, DOWN, buff=0.2))
        self.say("每个三角把盖住的能量加权求和，得到 1 个数。201 个能量就变成 128 个数。",
                 FadeIn(grp), FadeIn(lbs), run_time=1.2, extra=0.5)
        self.wipe()

        # ---- logs: two real cells
        xs = [-4.9, -2.3, 0.4, 3.3]
        heads = ["能量", "取 log10", "截断", "加 4 再除以 4"]
        hd = VGroup(*[lab(h, 24, INK2 if False else QC, weight=BOLD).move_to([x + 0.9 if k else x + 0.9, 1.75, 0]) for k, (h, x) in enumerate(zip(heads, xs))])
        cols = [-4.0, -1.4, 1.4, 4.3]
        for k in range(4):
            hd[k].move_to([cols[k], 1.75, 0])
        rl = VGroup(lab("说话处", 24, VC, weight=BOLD).move_to([-6.0, 0.85, 0]), lab("停顿处", 24, KC, weight=BOLD).move_to([-6.0, -0.35, 0]))

        def cl(s, k, y, c):
            return mbox(s, 2.3, 0.6, c, 24, mono=True).move_to([cols[k], y, 0])
        eb_s = sci(EB)
        A = [cl(f"{EA:.2f}", 0, 0.85, VC), cl(f"{LA:.2f}", 1, 0.85, VC), cl(f"{LA:.2f}", 2, 0.85, VC), cl(f"{NA:.2f}", 3, 0.85, VC)]
        B = [cl(eb_s, 0, -0.35, KC), cl(f"{LB:.2f}".replace("-", "−"), 1, -0.35, KC), cl(f"{LFLOOR:.2f}".replace("-", "−"), 2, -0.35, KC),
             cl(f"{LGN[KB, FB_SIL]:.2f}".replace("-", "−"), 3, -0.35, KC)]
        top = lab("log10：10000 → 4，差一万倍只剩差 4", 26, OC, weight=BOLD).move_to([0, 2.6, 0])
        self.say("再取以 10 为底的对数：差一万倍只剩差 4，也更接近人耳对响度的感觉。",
                 FadeIn(top), FadeIn(hd[0]), FadeIn(hd[1]), FadeIn(rl), FadeIn(A[0]), FadeIn(B[0]), FadeIn(A[1]), FadeIn(B[1]), run_time=1.2)
        ex = lab(f"说话处：第 100 帧、中心 {round(MPTS[KA + 1])} Hz 的滤波器", 24, VC).move_to([0, -1.25, 0])
        self.say("看一个真实的格子：第 100 帧里，中心在 281 赫兹的那个滤波器。",
                 FadeIn(ex), Indicate(A[0], color=VC), run_time=0.9)
        lim = lab("全图最大 1.27 → 下限 1.27 − 8 = −6.73", 26, OC, weight=BOLD).move_to([0, -1.95, 0])
        self.say("再截掉太小的值：只保留全图最大值往下 8 个数量级，更小的都抬到这个下限。",
                 FadeIn(hd[2]), FadeIn(A[2]), FadeIn(B[2]), FadeIn(lim), ex.animate.set_opacity(0), run_time=1.0, extra=0.5)
        rng = lab("整张图的范围：−0.68 ～ 1.32", 26, VC, weight=BOLD).move_to([0, -1.95, 0])
        self.say("最后加 4 再除以 4，整张图的数就落在大约负 0.7 到 1.3 之间。",
                 FadeIn(hd[3]), FadeIn(A[3]), FadeIn(B[3]), ReplacementTransform(lim, rng), run_time=1.0, extra=0.5)
        self.wipe()

        # ---- the log-mel image
        IW, IH = 11.0, 3.7
        im = img(MEL_IMG, IW, IH).move_to([0.35, 0.65, 0])
        il, ir, ib, it = im.get_left()[0], im.get_right()[0], im.get_bottom()[1], im.get_top()[1]
        xt = VGroup()
        for f in range(0, 501, 100):
            x = il + IW * f / N_FR
            xt.add(Line([x, ib, 0], [x, ib - 0.1, 0], color=INK2, stroke_width=2), num(str(f), 20).move_to([x, ib - 0.3, 0]))
        yt = VGroup()
        for m in (0, 64, 128):
            y = ib + IH * m / N_MELS
            yt.add(num(str(m), 20).move_to([il - 0.35, y, 0]))
        xlab = lab("横轴：时间，500 帧（5 秒）", 24).move_to([0.35, -2.15, 0])
        ylab = lab("128 个 mel 格", 24).rotate(PI / 2).move_to([il - 0.85, (ib + it) / 2, 0])
        self.say("每帧 128 个数排成一列，500 帧排起来，就是这张 128 乘 500 的 log-mel 图。",
                 FadeIn(im), FadeIn(xt), FadeIn(yt), FadeIn(xlab), FadeIn(ylab), run_time=1.2, extra=0.5)
        sil = VGroup(Rectangle(width=IW * 0.6 / 5, height=IH, stroke_color=KC, stroke_width=3).move_to([il + IW * 0.3 / 5, (ib + it) / 2, 0]),
                     Rectangle(width=IW * 0.6 / 5, height=IH, stroke_color=KC, stroke_width=3).move_to([ir - IW * 0.3 / 5, (ib + it) / 2, 0]))
        hb = Rectangle(width=IW * 0.8 / 5, height=IH * 0.3, stroke_color=OC, stroke_width=3).move_to([il + IW * 1.0 / 5, ib + IH * 0.15, 0])
        self.sayq("越亮能量越大：两头暗的是没说话的静音，底部一道道横向亮纹就是谐波。",
                  ([Create(sil)], 0.8), ([Create(hb)], 0.8), extra=0.5)
        self.wipe()
        self.show_card("小结：80000 个数切成 500 帧，每帧 128 个数，拼成 128 乘 500 的图。", recap(
            "80000 个数 → 500 帧 → 128 × 500",
            "mel：128 个三角，低频窄、高频宽",
            "log10，留 8 个数量级，再 (x + 4) ÷ 4"), extra=0.6)

    # ================================================================ 6
    def s_conv(self):
        self.section("切块和卷积降采样", "6")
        IW, IH = 12.0, 3.0
        im = img(MEL_IMG, IW, IH).move_to([0, 1.0, 0])
        il, ib, it = im.get_left()[0], im.get_bottom()[1], im.get_top()[1]
        tl = lab("log-mel 图：128 × 500", 26, VC, weight=BOLD).move_to([0, 2.8, 0])
        divs = VGroup(*[DashedLine([il + IW * k / 5, ib - 0.1, 0], [il + IW * k / 5, it + 0.1, 0], color=OC, stroke_width=3) for k in range(1, 5)])
        bl = VGroup(*[lab(f"第 {k + 1} 块", 24, OC, weight=BOLD).move_to([il + IW * (k + 0.5) / 5, ib - 0.35, 0]) for k in range(5)])
        bt = lab("每块 100 帧 = 1 秒；5 秒正好 5 块，每块单独处理", 26, INK).move_to([0, -1.4, 0])
        self.sayq("500 帧太长，先切块：每 100 帧也就是 1 秒一块，5 秒正好 5 块，各自处理。",
                  ([FadeIn(im), FadeIn(tl)], 0.8), ([Create(divs), FadeIn(bl), FadeIn(bt)], 1.0), extra=0.3)
        self.wipe()

        # ---- toy convolution
        cs = 0.46; g = 0.04; st = cs + g
        ox, oy = -3.75, 0.4                 # centre of padded 8x8 grid

        def ip(r, c):                        # padded coordinates -> point
            return np.array([ox + (c - 3.5) * st, oy + (3.5 - r) * st, 0])
        cells = VGroup()
        pads = VGroup()
        for r in range(8):
            for c in range(8):
                v = CV_XP[r, c]
                pad = r in (0, 7) or c in (0, 7)
                m = mbox(str(v), cs, cs, XC if pad else QC, 22, fill=0.06 if pad else 0.22, mono=True).move_to(ip(r, c))
                if pad:
                    m[0].set_stroke(opacity=0.5); m[1].set_opacity(0.6)
                    pads.add(m)
                else:
                    cells.add(m)
        il_ = lab("输入 6 × 6", 24, QC, weight=BOLD).move_to([ox, 2.75, 0])
        kc = VGroup(*[mbox(str(CV_K[r, c]), 0.5, 0.5, OC, 24, fill=0.25, mono=True).move_to([0.6 + (c - 1) * 0.56, 1.75 - (r - 1) * 0.56, 0])
                      for r in range(3) for c in range(3)])
        kl = lab("3 × 3 权重", 24, OC, weight=BOLD).move_to([0.6, 2.75, 0])
        pl = lab("外圈补 0 = 填充", 24, XC, weight=BOLD).move_to([ox, -1.95, 0])
        self.sayq("先说卷积：3 乘 3 的小窗口在图上一格格滑；边上不够的地方补一圈 0，叫填充。",
                  ([FadeIn(cells), FadeIn(il_), FadeIn(kc), FadeIn(kl)], 1.0), ([FadeIn(pads), FadeIn(pl)], 0.7))
        win = Square(side_length=3 * st, stroke_color=OC, stroke_width=4).move_to(ip(1, 1))
        rows = []
        for r in range(3):
            terms = [f"{CV_XP[r, c]}×{CV_K[r, c]}" for c in range(3)]
            rows.append(num(" + ".join(terms), 22))
        calc = VGroup(*rows, num(f"= {CV_Y[0, 0]}", 26, OC)).arrange(DOWN, buff=0.12).move_to([0.6, -0.55, 0])
        ocx, ocy = 4.6, 0.4

        def op(r, c):
            return np.array([ocx + (c - 1) * 0.68, ocy + (1 - r) * 0.68, 0])
        outs = VGroup(*[mbox(str(CV_Y[r, c]), 0.62, 0.62, VC, 24, fill=0.25, mono=True).move_to(op(r, c)) for r in range(3) for c in range(3)])
        ol = lab("输出 3 × 3", 24, VC, weight=BOLD).move_to([ocx, 1.75, 0])
        self.say("每到一处，窗口里 9 个数分别乘以 9 个权重再相加，得到输出的 1 个数。",
                 Create(win), FadeIn(calc), FadeIn(ol), FadeIn(outs[0]), run_time=1.2, extra=0.5)
        t0 = self.renderer.time
        text = "步长 2 就是每次跳 2 格。输出的长和宽都减半：6 乘 6 变成 3 乘 3。"
        self.say(text, win.animate.move_to(ip(1, 3)), FadeIn(outs[1]), run_time=0.55, hold=0.01)
        order = [(0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
        for (r, c) in order:
            self.play_more(win.animate.move_to(ip(1 + 2 * r, 1 + 2 * c)), FadeIn(outs[3 * r + c]), run_time=0.45)
        left = reading_time(text) + 0.3 - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        s0, e0, tx_ = self.caps[-1]; self.caps[-1] = (s0, self.renderer.time, tx_)
        fm = num("输出长度 = ⌊(输入 + 2 − 3) ÷ 2⌋ + 1", 24, OC).move_to([1.9, -2.05, 0])
        fm2 = num("⌊(6 + 2 − 3) ÷ 2⌋ + 1 = 3", 24, INK).move_to([1.9, -2.05, 0])
        self.sayq("长度的算法：输入加 2 减 3，除以 2 向下取整，再加 1。6 就变成 3。",
                  ([FadeOut(pl), FadeOut(calc), FadeIn(fm)], 0.7), ([fm.animate.shift(UP * 0.45), FadeIn(fm2)], 0.6), extra=0.5)
        ch = lab("480 套不同的权重 → 480 张输出图 = 480 个通道", 26, PURPLE, weight=BOLD).move_to([0, -2.1, 0])
        stack = VGroup(RoundedRectangle(corner_radius=0.12, width=outs.width + 0.2, height=outs.height + 0.2, stroke_color=VC,
                                        stroke_width=2, fill_color=BG, fill_opacity=1).move_to(outs).set_z_index(-0.5))
        for k in range(3):
            d = 0.16 * (k + 1)
            sh = RoundedRectangle(corner_radius=0.12, width=outs.width + 0.2, height=outs.height + 0.2, stroke_color=VC,
                                  stroke_width=2, stroke_opacity=0.8 - 0.2 * k, fill_color=BG, fill_opacity=1)
            stack.add(sh.move_to(outs.get_center() + RIGHT * d + DOWN * d).set_z_index(-1 - k))
        self.say("真实权重是训练学出来的；用 480 套不同的权重，就得到 480 张图，叫 480 个通道。",
                 FadeOut(fm), FadeOut(fm2), FadeIn(ch), FadeIn(stack), run_time=0.9, extra=0.3)
        self.wipe()

        # ---- the real three layers
        sc = 0.02
        xs = [-5.0, -1.7, 1.25, 4.4]
        yc = 0.85
        stages = VGroup()
        for k, (tt, ff) in enumerate(zip(T_STEPS, F_STEPS)):
            w, h = tt * sc, ff * sc
            col = VC if k == 0 else PURPLE
            n = 1 if k == 0 else 3
            grp = VGroup(*[Rectangle(width=w, height=h, stroke_color=col, stroke_width=2, fill_color=col,
                                     fill_opacity=0.3).shift(RIGHT * 0.1 * j + UP * 0.1 * j) for j in range(n)[::-1]])
            grp.move_to([xs[k], yc, 0])
            stages.add(grp)
        lbls = [("1 × 128 × 100", VC), ("480 × 64 × 50", PURPLE), ("480 × 32 × 25", PURPLE), ("480 × 16 × 13", PURPLE)]
        sl = VGroup(*[num(s, 22, c).move_to([xs[k], -1.0, 0]) for k, (s, c) in enumerate(lbls)])
        leg = lab("通道 × 频率 × 时间", 24, INK).move_to([0, -1.65, 0])
        arr = VGroup(*[arrow([xs[k] + T_STEPS[k] * sc / 2 + 0.25, yc, 0], [xs[k + 1] - T_STEPS[k + 1] * sc / 2 - 0.1, yc, 0], color=INK2)
                       for k in range(3)])
        al = VGroup(*[lab(f"第 {k + 1} 层", 22, INK).next_to(arr[k], UP, buff=0.1) for k in range(3)])
        tt_ = lab("每一层：3 × 3 卷积、步长 2、补 0，再过 GELU", 26, OC, weight=BOLD).move_to([0, 2.7, 0])
        self.say("现在是真实的一块：1 张 128 乘 100 的图，第 1 层后变成 480 张 64 乘 50。",
                 FadeIn(tt_), FadeIn(stages[0]), FadeIn(sl[0]), FadeIn(leg), GrowArrow(arr[0]), FadeIn(al[0]), FadeIn(stages[1]), FadeIn(sl[1]),
                 run_time=1.4, extra=0.5)
        rd = num("⌊(25 + 2 − 3) ÷ 2⌋ + 1 = 13", 26, OC).move_to([0, -2.2, 0])
        self.sayq("第 2、3 层继续减半：时间 50、25，再到 13；25 的一半按公式算是 13，不是 12。",
                  ([GrowArrow(arr[1]), FadeIn(al[1]), FadeIn(stages[2]), FadeIn(sl[2]),
                    GrowArrow(arr[2]), FadeIn(al[2]), FadeIn(stages[3]), FadeIn(sl[3])], 1.4),
                  ([FadeIn(rd, shift=UP * 0.1), Indicate(sl[3], color=OC)], 0.8), extra=0.5)
        self.wipe()

        # ---- flatten + linear
        s3 = VGroup(*[Rectangle(width=0.9, height=1.1, stroke_color=PURPLE, stroke_width=2, fill_color=PURPLE, fill_opacity=0.3)
                      .shift(RIGHT * 0.12 * j + UP * 0.12 * j) for j in range(3)[::-1]]).move_to([-5.0, 0.6, 0])
        s3l = num("480 × 16 × 13", 22, PURPLE).move_to([-5.0, -0.6, 0])
        colh = Rectangle(width=0.14, height=1.1, stroke_color=OC, stroke_width=3).move_to([s3[0].get_left()[0] + 0.2, s3[0].get_center()[1], 0])
        flat = Rectangle(width=0.42, height=4.0, stroke_color=OC, stroke_width=2.5, fill_color=OC, fill_opacity=0.3).move_to([-2.4, 0.5, 0])
        fl = VGroup(num("480 × 16", 22, OC), num("= 7680", 22, OC)).arrange(DOWN, buff=0.08).next_to(flat, RIGHT, buff=0.15)
        a1 = arrow(colh.get_right(), flat.get_left(), color=OC)
        lin = mbox("线性层", 1.7, 0.75, QC, 26).move_to([1.0, 0.5, 0])
        a2 = arrow([fl.get_right()[0] + 0.1, 0.5, 0], lin.get_left(), color=INK2)
        v1 = Rectangle(width=0.42, height=1.6, stroke_color=QC, stroke_width=2.5, fill_color=QC, fill_opacity=0.35).move_to([2.7, 0.5, 0])
        v1l = num("1024", 22, QC).next_to(v1, DOWN, buff=0.15)
        a3 = arrow(lin.get_right(), v1.get_left(), color=INK2)
        row = VGroup(*[Rectangle(width=0.14, height=1.6, stroke_color=QC, stroke_width=1.5, fill_color=QC, fill_opacity=0.35) for _ in range(13)]
                     ).arrange(RIGHT, buff=0.05).move_to([5.0, 0.5, 0])
        rl = num("13 × 1024", 22, QC).next_to(row, DOWN, buff=0.15)
        nt = lab("1 秒 → 13 个 1024 维向量", 28, QC, weight=BOLD).move_to([0.8, -1.9, 0])
        self.sayq("每个时间位置的 480 乘 16 共 7680 个数拉平，线性层压到 1024：1 秒变成 13 个向量。",
                  ([FadeIn(s3), FadeIn(s3l), Create(colh), GrowArrow(a1), FadeIn(flat), FadeIn(fl)], 1.0),
                  ([GrowArrow(a2), FadeIn(lin), GrowArrow(a3), FadeIn(v1), FadeIn(v1l)], 1.0),
                  ([FadeIn(row), FadeIn(rl), FadeIn(nt)], 0.8), extra=0.6)
        self.wipe()

        # ---- 65 tokens, positions
        sq, sg, gg = 0.16, 0.026, 0.17
        groups = VGroup()
        for k in range(5):
            groups.add(VGroup(*[Square(side_length=sq, stroke_color=QC, stroke_width=1.2, fill_color=QC, fill_opacity=0.55)
                                for _ in range(13)]).arrange(RIGHT, buff=sg))
        groups.arrange(RIGHT, buff=gg).move_to([0, 1.95, 0])
        gl = VGroup(*[lab(f"第 {k + 1} 秒", 22, INK).next_to(groups[k], UP, buff=0.15) for k in range(5)])
        c65 = lab("5 块 × 13 = 65 个音频 token", 30, QC, weight=BOLD).move_to([0, 0.75, 0])
        self.say("每个向量就是一个音频 token。5 块各出 13 个，一共 65 个。",
                 LaggedStart(*[FadeIn(g_) for g_ in groups], lag_ratio=0.2), FadeIn(gl), FadeIn(c65), run_time=1.3, extra=0.3)
        r1 = lab("技术报告：8 倍降采样，每秒 12.5 个，一个约 80 毫秒", 26, INK).move_to([0, -0.1, 0])
        r2 = lab("代码：每整秒 13 个；30 秒 = 30 × 13 = 390 个", 26, OC).move_to([0, -0.8, 0])
        self.say("报告里写每秒 12.5 个，也就是 8 倍降采样；代码按整秒算 13 个，30 秒就是 390 个。",
                 FadeIn(r1), FadeIn(r2), run_time=1.0, extra=0.5)
        pos = VGroup(*[num("0 … 12", 22, OC).next_to(groups[k], DOWN, buff=0.15) for k in range(5)])
        pe = lab("位置编码：每块都从 0 重新数", 26, OC, weight=BOLD).move_to([0, -1.75, 0])
        self.say("卷积后还要加上位置编码，告诉模型每个 token 排第几；每块都从 0 重新数。",
                 FadeIn(pos), FadeIn(pe), run_time=1.0, extra=0.3)
        self.wipe()

        # ---- why downsample
        big = Square(side_length=3.6, stroke_color=KC, stroke_width=2.5, fill_color=KC, fill_opacity=0.25).move_to([-3.2, 0.55, 0])
        small = Square(side_length=3.6 * N_TOK / N_FR, stroke_color=QC, stroke_width=2.5, fill_color=QC, fill_opacity=0.6)
        small.align_to(big, DL).shift(RIGHT * 4.6)
        bl_ = num("500 × 500 = 250,000", 24, KC).next_to(big, DOWN, buff=0.2)
        sl_ = num("65 × 65 = 4,225", 24, QC).next_to(small, DOWN, buff=0.2).align_to(small, LEFT)
        rr = lab("约 59 倍", 40, OC, weight=BOLD).move_to([3.9, 1.6, 0])
        why = lab("注意力：每个 token 和每个 token 都算一次", 26, INK).move_to([0.3, 2.75, 0])
        self.sayq("为什么压短？注意力每对 token 都要算，计算量随长度平方涨：500 和 65 差约 59 倍。",
                  ([FadeIn(why), FadeIn(big), FadeIn(bl_)], 1.0), ([FadeIn(small), FadeIn(sl_), FadeIn(rr, scale=1.2)], 0.9), extra=0.6)
        self.wipe()
        self.show_card("小结：每 1 秒一块，三层步长 2 的卷积压成 13 个 token；5 秒共 65 个。", recap(
            "切块：每 100 帧 = 1 秒一块，块内位置从 0 数",
            "3 层 3 × 3、步长 2 卷积：时间 100 → 50 → 25 → 13",
            "480 × 16 = 7680 → 线性层 → 1024；5 秒 = 65 个 token"))

    # ================================================================ 7
    def s_encoder(self):
        self.section("AuT 编码器", "7")
        sx = -4.7
        slabs = VGroup(*[RoundedRectangle(corner_radius=0.03, width=2.6, height=0.12, stroke_width=0, fill_color=QC,
                                          fill_opacity=0.35 + 0.5 * (k % 2)) for k in range(ENC_L)]).arrange(UP, buff=0.05)
        slabs.move_to([sx, 0.3, 0])
        sl = lab("24 层", 28, QC, weight=BOLD).move_to([sx, slabs.get_top()[1] + 0.35, 0])
        sin = num("65 × 1024", 24, INK).move_to([sx, slabs.get_bottom()[1] - 0.35, 0])
        # one layer
        lx, bw = 1.9, 5.7
        ys = [2.65, 1.95, 1.2, 0.45, -0.25, -1.0, -1.75, -2.3]
        inn = num("输入 65 × 1024", 22, INK).move_to([lx, ys[0], 0])
        ln1 = mbox("LayerNorm", 2.4, 0.5, XC, 22, mono=True).move_to([lx, ys[1], 0])
        att = mbox("自注意力：16 个头 × 64 维", bw, 0.58, QC, 24).move_to([lx, ys[2], 0])
        p1 = plus_node(np.array([lx, ys[3], 0]))
        ln2 = mbox("LayerNorm", 2.4, 0.5, XC, 22, mono=True).move_to([lx, ys[4], 0])
        ffn = mbox("前馈：1024 → 4096 → 1024，GELU", bw, 0.58, OC, 24).move_to([lx, ys[5], 0])
        p2 = plus_node(np.array([lx, ys[6], 0]))
        hl = slabs[12].copy().set_fill(OC, opacity=0.9)
        zl = VGroup(DashedLine(slabs[12].get_right(), [lx - bw / 2 - 0.1, ys[0] + 0.1, 0], color=OC, stroke_width=1.5),
                    DashedLine(slabs[12].get_right(), [lx - bw / 2 - 0.1, ys[6] - 0.1, 0], color=OC, stroke_width=1.5))
        self.sayq("接着进入 AuT 编码器：24 层 Transformer，每层宽 1024，16 个头乘 64 维。",
                  ([LaggedStart(*[FadeIn(s) for s in slabs], lag_ratio=0.05), FadeIn(sl), FadeIn(sin)], 1.2),
                  ([FadeIn(hl), Create(zl), FadeIn(inn), FadeIn(att)], 1.0), extra=0.5)
        a_ = VGroup(arrow([lx, ys[0] - 0.18, 0], ln1.get_top(), buff=0.03), arrow(ln1.get_bottom(), att.get_top(), buff=0.03),
                    arrow(att.get_bottom(), p1.get_top(), buff=0.03), arrow(p1.get_bottom(), ln2.get_top(), buff=0.03),
                    arrow(ln2.get_bottom(), ffn.get_top(), buff=0.03), arrow(ffn.get_bottom(), p2.get_top(), buff=0.03))
        self.sayq("每层两步：先自注意力，让 token 互相交换信息；再过前馈，1024 放大到 4096 再压回。",
                  ([FadeIn(ffn), Create(a_[2]), Create(a_[5]), FadeIn(p1), FadeIn(p2)], 1.0),
                  ([Indicate(ffn, color=OC, scale_factor=1.05)], 0.8), extra=0.5)
        rx = lx + bw / 2 + 0.35
        r1 = VMobject(stroke_color=INK2, stroke_width=2.5).set_points_as_corners(
            [[lx + 0.9, ys[0] - 0.22, 0], [rx, ys[0] - 0.22, 0], [rx, ys[3], 0], [lx + 0.22, ys[3], 0]])
        r2 = VMobject(stroke_color=INK2, stroke_width=2.5).set_points_as_corners(
            [[lx, (ys[3] + ys[4]) / 2 + 0.05, 0], [rx, (ys[3] + ys[4]) / 2 + 0.05, 0], [rx, ys[6], 0], [lx + 0.22, ys[6], 0]])
        rl = lab("残差", 22, INK).move_to([rx + 0.45, 1.1, 0])
        self.say("每步之前先做 LayerNorm，把数值拉回稳定范围；之后把输入原样加回来，叫残差。",
                 FadeIn(ln1), FadeIn(ln2), Create(a_[0]), Create(a_[1]), Create(a_[3]), Create(a_[4]), Create(r1), Create(r2), FadeIn(rl),
                 run_time=1.3, extra=0.5)
        self.wipe()

        # ---- attention masks
        S = 2.5
        m1 = img(mask_img(N_TOK, [N_TOK]), S, S).move_to([-3.3, 0.75, 0])
        m1t = lab("我们的句子：65 个 token", 24, QC, weight=BOLD).next_to(m1, UP, buff=0.2)
        m1b = lab("全部互相看得见", 24, INK).next_to(m1, DOWN, buff=0.2)
        wt = lab("窗口 = 800 帧 = 8 秒 = 104 个 token", 26, OC, weight=BOLD).move_to([0, -1.75, 0])
        self.sayq("注意力是双向的，前后都能看；但只在窗口里看：800 帧，也就是 8 秒，104 个 token。",
                  ([FadeIn(m1), FadeIn(m1t), FadeIn(m1b)], 1.0), ([FadeIn(wt, shift=UP * 0.1)], 0.7), extra=0.5)
        m2 = img(mask_img(EX20, WINS20), S, S).move_to([3.3, 0.75, 0])
        m2t = lab("20 秒的音频：260 个 token", 24, OC, weight=BOLD).next_to(m2, UP, buff=0.2)
        m2b = lab("窗口 104 + 104 + 52", 24, INK).next_to(m2, DOWN, buff=0.2)
        self.say("比如 20 秒的音频有 260 个 token，分成 104、104、52 三个窗口，彼此看不到。",
                 FadeIn(m2), FadeIn(m2t), FadeIn(m2b), run_time=1.0, extra=0.5)
        w2 = lab("计算量随长度线性增长 · 方便边说边出字", 26, INK).move_to([0, -1.75, 0])
        self.say("为什么用窗口？计算量随长度线性增长，长音频也算得动；也方便边说边出字的流式识别。",
                 ReplacementTransform(wt, w2), run_time=0.8, extra=0.3)
        w3 = lab("训练时窗口在 1～8 秒之间随机变", 26, OC, weight=BOLD).move_to([0, -1.75, 0])
        self.say("训练时窗口在 1 到 8 秒之间随机变，所以同一个编码器，流式和离线都能用。",
                 ReplacementTransform(w2, w3), run_time=0.8)
        w4 = lab("我们的 65 个 token 都在一个窗口里 · 输出仍是 65 × 1024", 26, QC, weight=BOLD).move_to([0, -1.75, 0])
        self.say("我们的句子只有 65 个 token，都在一个窗口里，彼此都看得见。输出还是 65 乘 1024。",
                 ReplacementTransform(w3, w4), Indicate(m1, scale_factor=1.04), run_time=0.9, extra=0.3)
        self.wipe()

        # ---- size and pretraining
        rows = VGroup(
            lab("注意力：Q、K、V、输出 4 个矩阵  4 × 1024 × 1024 ≈ 420 万", 26, QC),
            lab("前馈：放大、压回 2 个矩阵  2 × 1024 × 4096 ≈ 840 万", 26, OC),
            lab("每层约 1260 万 × 24 层 ≈ 3 亿参数", 28, INK, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([0, 1.7, 0])
        self.say("编码器大约 3 亿参数：每层注意力的 4 个矩阵约 420 万，前馈约 840 万，乘以 24 层。",
                 LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows], lag_ratio=0.3), run_time=1.5, extra=0.5)
        pt = VGroup(lab("预训练：约 4000 万小时伪标注语音，主要是中文和英文", 26, VC, weight=BOLD),
                    lab("伪标注 = 机器自动打的文字标签", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([0, -0.4, 0])
        self.say("AuT 事先单独预训练过：用约 4000 万小时伪标注语音，伪标注就是机器自动打的标签。",
                 FadeIn(pt, shift=UP * 0.1), run_time=0.9, extra=0.5)
        self.wipe()
        self.show_card("小结：AuT 是 24 层双向 Transformer，只在 8 秒窗口里互相看，65 进 65 出。", recap(
            "24 层，宽 1024，16 头 × 64 维，前馈 4096",
            "双向注意力，只在 8 秒（104 个 token）窗口内",
            "输入输出都是 65 × 1024"))

    # ================================================================ 8
    def s_proj(self):
        self.section("投影器：接上大模型", "8")
        v1 = Rectangle(width=0.5, height=1.6, stroke_color=QC, stroke_width=2.5, fill_color=QC, fill_opacity=0.35).move_to([-4.2, 0.9, 0])
        v1l = VGroup(lab("编码器输出", 24, QC, weight=BOLD), num("每个 1024 维", 22, QC)).arrange(DOWN, buff=0.1).next_to(v1, DOWN, buff=0.2)
        v2 = Rectangle(width=0.5, height=3.2, stroke_color=OC, stroke_width=2.5, fill_color=OC, fill_opacity=0.35).move_to([4.2, 0.9, 0])
        v2l = VGroup(lab("Qwen3-1.7B", 24, OC, weight=BOLD), num("每个 2048 维", 22, OC)).arrange(DOWN, buff=0.1).next_to(v2, DOWN, buff=0.2)
        ne = num("1024 ≠ 2048", 32, RED).move_to([0, 0.9, 0])
        self.sayq("编码器给 1024 维，Qwen3-1.7B 要 2048 维；中间加个小网络换宽度，叫投影器。",
                  ([FadeIn(v1), FadeIn(v1l), FadeIn(v2), FadeIn(v2l), FadeIn(ne)], 1.0), ([Wiggle(ne)], 0.8), extra=0.5)
        self.wipe()
        items = [("1024", QC, 1.0, True), ("LayerNorm", XC, 1.9, True), ("线性 1024→1024", PURPLE, 2.55, False),
                 ("GELU", PURPLE, 1.15, True), ("线性 1024→2048", PURPLE, 2.55, False), ("2048", OC, 1.0, True)]
        bxs = VGroup(*[mbox(t, w, 0.7, c, 22, mono=m) for t, c, w, m in items]).arrange(RIGHT, buff=0.36).move_to([0, 1.5, 0])
        ars = VGroup(*[arrow(bxs[k].get_right(), bxs[k + 1].get_left(), buff=0.04, tip=0.14) for k in range(5)])
        self.say("投影器四步：LayerNorm，线性层 1024 到 1024，GELU，线性层 1024 到 2048。",
                 LaggedStart(*[FadeIn(b) for b in bxs], lag_ratio=0.25), LaggedStart(*[GrowArrow(a) for a in ars], lag_ratio=0.25),
                 run_time=1.6, extra=0.5)
        mm = num("[1 × 1024] · [1024 × 2048] = [1 × 2048]", 26, INK).move_to([0, 0.1, 0])
        ml = lab("线性层 = 乘一个矩阵", 26, PURPLE, weight=BOLD).move_to([0, 0.75, 0])
        self.say("线性层就是乘一个矩阵：1024 个数乘以 1024 乘 2048 的矩阵，得到 2048 个数。",
                 FadeIn(ml), FadeIn(mm), Indicate(bxs[4], color=PURPLE), run_time=1.0, extra=0.3)
        res = num("65 × 1024  →  65 × 2048", 30, OC).move_to([0, -1.0, 0])
        sm = lab("0.6B 版：896 → 896 → 1024，对上 Qwen3-0.6B 的宽度 1024", 26, INK).move_to([0, -1.9, 0])
        self.sayq("65 个 token 各自过一遍，得到 65 乘 2048；0.6B 版则从 896 换到 1024。",
                  ([FadeIn(res, shift=UP * 0.1)], 0.8), ([FadeIn(sm)], 0.7), extra=0.3)
        self.wipe()

        # ---- whole chain
        hd = lab("小结：一句话的变形记", 30, VC, weight=BOLD).move_to([0, 2.6, 0])
        st = [("80000 个数", XC, "波形"), ("128 × 500", VC, "log-mel 图"), ("65 × 1024", QC, "AuT 编码器输出"), ("65 × 2048", OC, "投影器输出")]
        bw = 2.45
        xs = [-4.6, -1.55, 1.5, 4.55]
        bx = VGroup(*[mbox(s, bw, 0.85, c, 26, mono=True).move_to([x, 1.1, 0]) for (s, c, _), x in zip(st, xs)])
        nl = VGroup(*[lab(n, 22, c).next_to(bx[k], DOWN, buff=0.2) for k, (_, c, n) in enumerate(st)])
        steps = ["分帧 · 傅里叶\nmel · 取对数", "卷积降采样\n24 层编码器", "投影器"]
        ar = VGroup(*[arrow(bx[k].get_right(), bx[k + 1].get_left(), buff=0.04, tip=0.14) for k in range(3)])
        sl = VGroup(*[T(s, 22, INK2 if False else INK).move_to([(xs[k] + xs[k + 1]) / 2, -0.35, 0]) for k, s in enumerate(steps)])
        self.say("回顾一下：80000 个数，经过分帧、傅里叶、mel 和取对数，变成 128 乘 500 的图。",
                 FadeIn(hd), FadeIn(bx[0]), FadeIn(nl[0]), GrowArrow(ar[0]), FadeIn(sl[0]), FadeIn(bx[1]), FadeIn(nl[1]), run_time=1.3, extra=0.3)
        self.say("每秒一块做卷积降采样，再过 24 层 AuT 编码器，变成 65 乘 1024。",
                 GrowArrow(ar[1]), FadeIn(sl[1]), FadeIn(bx[2]), FadeIn(nl[2]), run_time=1.0)
        self.say("投影器换成 2048 维，得到 65 乘 2048：这就是大模型眼里的这句话。",
                 GrowArrow(ar[2]), FadeIn(sl[2]), FadeIn(bx[3]), FadeIn(nl[3]), run_time=1.1, extra=0.5)
        nx = lab("下集：65 个向量怎么放进大模型 · 大模型怎么一个字一个字写出来", 26, OC, weight=BOLD).move_to([0, -1.6, 0])
        self.say("下集讲：这 65 个向量怎么放进大模型的输入，大模型又怎么一个字一个字写出文字。",
                 FadeIn(nx, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()
        self.show_card("面试可以这样概括：先提特征，再每秒一块压成 13 个 token，过编码器后投影到大模型的宽度。", interview(
            "16 kHz → 128 维 log-mel（每秒 100 帧）",
            "每 1 秒一块，3 层步长 2 卷积 → 每秒约 12.5 个 token",
            "AuT：24 层窗口注意力编码器（8 秒窗口），输出 1024 维",
            "投影器 1024 → 2048，接 Qwen3-1.7B"), extra=2.0)
