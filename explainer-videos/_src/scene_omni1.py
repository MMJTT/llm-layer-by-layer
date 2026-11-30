import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math

if os.environ.get("OMNI1_DRAFT"):          # fast drafts: smaller frames, 15 fps
    config.pixel_width = 854
    config.pixel_height = 480
    config.frame_rate = 15

# ================================================================ numbers
# (a) published configs: Qwen2-VL / Qwen2.5-VL / Qwen2.5-Omni vision (patch 14, temporal patch 2, 2x2 merge,
#     ViT width 1280, 32 layers, merger MLP 5120 -> 3584), Qwen2.5-Omni-7B LLM width 3584, context 32768,
#     Qwen2-VL cap of 16384 tokens per video, Whisper-large-v3 front end (16 kHz, 25 ms / 10 ms, 128 mel,
#     2 convs with the second at stride 2, 32 layers, width 1280), Omni pooling (stride 2 -> 40 ms per token).
# (b) computed here: every count, product and toy example below.
# (c) illustrative: 60 s 30 fps 720p clip, 2 fps sampling, 448x252 frames, 32-frame alternative, 0.3 s event,
#     the 4x3 toy image, the 28x28 toy image, the token split of a sentence, the vector values, the toy matrix,
#     the 200 Hz + 600 Hz toy sound, the 2 s toy spectrogram sound.

# ---- 1. the raw clip
DUR, FPS0, W0, H0 = 60, 30, 1280, 720
NF0 = DUR * FPS0
PIX_FRAME = W0 * H0 * 3
PIX_ALL = PIX_FRAME * NF0
assert NF0 == 1800 and W0 * H0 == 921600 and PIX_FRAME == 2764800 and PIX_FRAME // 10000 == 276
assert PIX_ALL == 4976640000 and f"{PIX_ALL / 1e8:.1f}" == "49.8"
assert round(1000 / FPS0) == 33

TOY_PIX = np.array([
    [[70, 110, 200], [70, 110, 200], [70, 110, 200], [242, 184, 75]],
    [[90, 130, 210], [255, 129, 87], [90, 130, 210], [90, 130, 210]],
    [[47, 90, 69], [47, 90, 69], [47, 90, 69], [47, 90, 69]]], dtype=np.uint8)
TOY_H, TOY_W = TOY_PIX.shape[:2]
assert (TOY_W, TOY_H) == (4, 3) and TOY_PIX.size == 36 and TOY_W * TOY_H == 12
TOY_SEL = (1, 1)
assert tuple(int(v) for v in TOY_PIX[TOY_SEL]) == (255, 129, 87)

# ---- 2. tokens
D_LLM = 3584
CTX = 32768
_vec = np.random.default_rng(3).normal(0, 0.5, 3)
VEC_S = ", ".join(f"{v:.2f}".replace("-", "−") for v in _vec)
assert VEC_S == "1.02, −1.28, 0.21", VEC_S
assert 4 * 4 == 16 and 8 * 8 == 64 and 64 // 16 == 4
P, TP, MRG = 14, 2, 2                     # patch, temporal patch, spatial merge
FAC = P * MRG                             # 28
assert FAC == 28 and (56 // FAC) ** 2 == 4


def snap(x, f=FAC):
    return round(x / f) * f


H1, W1 = snap(H0), snap(W0)
assert (H1, W1) == (728, 1288)
assert f"{H0 / FAC:.1f}" == "25.7" and f"{W0 / FAC:.1f}" == "45.7" and H1 // FAC == 26 and W1 // FAC == 46
TOK1 = (H1 // FAC) * (W1 // FAC)
assert TOK1 == 1196
TOK1_ALL = NF0 // TP * TOK1
assert NF0 // TP == 900 and TOK1_ALL == 1076400 and round(TOK1_ALL / CTX) == 33

# ---- 3. sampling
FPS = 2
NF = DUR * FPS
NG = NF // TP
assert NF == 120 and NG == 60 and NF0 // NF == 15 and FPS0 // FPS == 15
NFIX = 32
GAP1, GAP10 = 60 / NFIX, 600 / NFIX
assert f"{GAP1:.3f}" == "1.875" and f"{GAP10:.2f}" == "18.75"
EV = 0.3
P_CATCH = [min(1.0, EV / g) for g in (0.5, GAP1, GAP10)]
assert [f"{p * 100:.1f}" for p in P_CATCH] == ["60.0", "16.0", "1.6"]
VID_CAP = 16384

# ---- 4. patches
W2, H2 = 448, 252
GW, GH = W2 // P, H2 // P
NPAT = GW * GH
MW, MH = W2 // FAC, H2 // FAC
NTOK_G = MW * MH
assert (GW, GH, NPAT) == (32, 18, 576) and (MW, MH, NTOK_G) == (16, 9, 144) and W2 * 9 == H2 * 16
assert W2 == 16 * FAC and H2 == 9 * FAC
AREA_R = (H1 * W1) / (H2 * W2)
assert f"{AREA_R:.1f}" == "8.3" and f"{TOK1 / NTOK_G:.1f}" == "8.3"
TOY28 = 28
assert (TOY28 // P) ** 2 == 4 and P * P == 196 and P * P * 3 == 588
PDIM = 3 * TP * P * P
assert PDIM == 1176 == 2 * 588
NPAT_ALL = NG * NPAT
assert NPAT_ALL == 34560

# ---- 5. patch embedding
D_VIT = 1280
PE_PARAMS = PDIM * D_VIT
assert PE_PARAMS == 1505280 and round(PE_PARAMS / 1e4) == 151
LX = np.array([1, 2, 3])
LW = np.array([[1, 0], [0, 1], [1, -1]])
LY = LX @ LW
assert LY.tolist() == [4, -1]
assert (4 // 2) ** 2 == 4                 # 4x4 toy grid, 2x2 window, stride 2 -> 4 positions

# ---- 6. ViT attention
VIT_L = 32
assert 6 * 6 == 36 and 2 * 3 * 3 == 18 and 36 // 18 == 2
ATT_BLK = NG * NPAT ** 2
ATT_FULL = NPAT_ALL ** 2
assert ATT_BLK == 19906560 and round(ATT_BLK / 1e4) == 1991
assert ATT_FULL == 1194393600 and f"{ATT_FULL / 1e8:.1f}" == "11.9" and ATT_FULL // ATT_BLK == NG == 60

# ---- 7. merge
D_MRG = MRG * MRG * D_VIT
assert D_MRG == 5120
MV = [[1, 2], [3, 4], [5, 6], [7, 8]]
assert sum(MV, []) == [1, 2, 3, 4, 5, 6, 7, 8]
NV = NG * NTOK_G
assert NV == 8640
VPS = NTOK_G * NG // DUR
assert VPS == 144
assert round(TOK1_ALL / NV) == 125

# ---- 8. sound
SR = 16000
assert SR // 1000 == 16 and SR // 2 == 8000 and SR // 200 == 80 and 1000 // 200 == 5
WIN, HOP = 400, 160                     # 25 ms, 10 ms
assert WIN * 1000 // SR == 25 and HOP * 1000 // SR == 10 and (WIN - HOP) * 1000 // SR == 15
NSAMP = SR * DUR
assert NSAMP == 960000
NBIN = WIN // 2 + 1
assert NBIN == 201 and SR // WIN == 40 and 1000 // 10 == 100
_t = np.arange(WIN) / SR
TOYF = np.sin(2 * np.pi * 200 * _t) + 0.6 * np.sin(2 * np.pi * 600 * _t)
TOY_SPEC = np.abs(np.fft.rfft(TOYF))
assert len(TOY_SPEC) == NBIN
assert sorted(np.argsort(TOY_SPEC)[-2:].tolist()) == [5, 15] and 5 * 40 == 200 and 15 * 40 == 600
assert abs(TOY_SPEC[15] / TOY_SPEC[5] - 0.6) < 1e-6
NSHOW = 25                                # bins 0..24 drawn

# ---- 9. mel + encoder
NMEL = 128
MEL30 = 30 * SR // HOP
ENC30 = MEL30 // 2
TOK30 = ENC30 // 2
assert MEL30 == 3000 and ENC30 == 1500 and TOK30 == 750
APS = TOK30 // 30
NA = APS * DUR
assert APS == 25 and NA == 1500 and 1000 // APS == 40 and 1000 // (ENC30 // 30) == 20
NAV = NV + NA
assert NAV == 10140 and NAV < CTX


def hz2mel(f):                           # Slaney mel scale (librosa default, as Whisper uses)
    f = np.asarray(f, float)
    return np.where(f >= 1000, 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27), 3 * f / 200)


def mel2hz(m):
    m = np.asarray(m, float)
    return np.where(m >= 15, 1000 * np.exp((m - 15) * np.log(6.4) / 27), 200 * m / 3)


MEL_PTS = mel2hz(np.linspace(0, float(hz2mel(8000)), NMEL + 2))
MEL_CEN = MEL_PTS[1:-1]
N_LO, N_HI = int((MEL_CEN < 1000).sum()), int((MEL_CEN >= 4000).sum())
assert len(MEL_CEN) == 128 and N_LO == 42 and N_HI == 28


def melbank():
    freqs = np.linspace(0, SR / 2, NBIN)
    fb = np.zeros((NMEL, NBIN))
    for i in range(NMEL):
        lo, c, hi = MEL_PTS[i], MEL_PTS[i + 1], MEL_PTS[i + 2]
        up = (freqs - lo) / (c - lo)
        dn = (hi - freqs) / (hi - c)
        fb[i] = np.maximum(0, np.minimum(up, dn)) * 2 / (hi - lo)
    return fb


def toy_audio(sec=2.0):
    t = np.arange(int(SR * sec)) / SR
    x = np.zeros_like(t)
    a = t < 0.8                                         # a voiced "vowel": 200 Hz with harmonics
    for k in range(1, 12):
        x[a] += np.sin(2 * np.pi * 200 * k * t[a]) / k
    x[a] *= np.sin(np.pi * t[a] / 0.8)
    b = (t >= 1.0) & (t < 1.8)                          # a rising whistle 400 -> 3000 Hz
    tb = t[b] - 1.0
    x[b] += 0.8 * np.sin(2 * np.pi * (400 * tb + 0.5 * 3250 * tb ** 2)) * np.sin(np.pi * tb / 0.8)
    c = (t >= 0.85) & (t < 0.95)                        # a short click of noise
    x[c] += np.random.default_rng(1).normal(0, 0.6, c.sum())
    return x


def log_mel(x):
    xp = np.pad(x, WIN // 2, mode="reflect")
    n = 1 + (len(xp) - WIN) // HOP
    win = np.hanning(WIN + 1)[:-1]
    fr = np.stack([xp[i * HOP:i * HOP + WIN] * win for i in range(n)])
    spec = np.abs(np.fft.rfft(fr, n=WIN, axis=1)) ** 2
    assert spec.shape[1] == NBIN
    mel = spec @ melbank().T
    lm = np.log10(np.maximum(mel, 1e-10))[:-1]          # drop the last frame, as Whisper does
    lm = np.maximum(lm, lm.max() - 8.0)
    return (lm + 4.0) / 4.0


LM = log_mel(toy_audio())
assert LM.shape == (200, 128)
assert np.log10(10) == 1 and np.log10(1000) == 3


def toy28():
    """28x28 toy picture: sky, sun, ground, ball."""
    a = np.zeros((28, 28, 3), np.uint8)
    for r in range(28):
        a[r, :] = (60 + r * 2, 100 + r * 2, 190 + r)
    a[19:, :] = (47, 90, 69)
    yy, xx = np.mgrid[0:28, 0:28]
    a[(yy - 5) ** 2 + (xx - 22) ** 2 <= 9] = (242, 184, 75)
    a[(yy - 15.5) ** 2 + (xx - 8.5) ** 2 <= 16] = (255, 129, 87)
    return a


TOY28_ARR = toy28()


# ================================================================ drawing helpers
def lab(text, size=24, color=INK, **kw):
    return T(text, size=size, color=color, **kw)


def chip(text, color=QC, size=22, mono=True, pad=0.22, h=0.56, fo=0.16):
    t = (M if mono else T)(text, size, INK)
    r = RoundedRectangle(corner_radius=0.08, width=t.width + 2 * pad, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    t.move_to(r)
    return VGroup(r, t)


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


def recap(*lines):
    return card("小结", [("·  " + l, INK) for l in lines], VC, size=28)


def rows(items, buff=0.24, size=26):
    """items: list of (text, color); left-aligned column of labels."""
    return VGroup(*[lab(t, size, c) for t, c in items]).arrange(DOWN, aligned_edge=LEFT, buff=buff)


def frame_mob(w, h, frac, stroke=LINE):
    """A tiny stylised video frame: sky, ground, a ball that moves with frac in [0, 1]."""
    r = Rectangle(width=w, height=h, stroke_color=stroke, stroke_width=2, fill_color="#26305a", fill_opacity=1)
    gr = Rectangle(width=w, height=h * 0.32, stroke_width=0, fill_color="#2f5a45", fill_opacity=1)
    gr.align_to(r, DOWN)
    sun = Circle(radius=h * 0.12, stroke_width=0, fill_color=OC, fill_opacity=0.9)
    sun.move_to(r.get_corner(UR) + np.array([-w * 0.18, -h * 0.25, 0]))
    ball = Circle(radius=h * 0.11, stroke_width=0, fill_color=KC, fill_opacity=1)
    ball.move_to(r.get_corner(DL) + np.array([w * (0.15 + 0.7 * frac), h * 0.32 + h * 0.11, 0]))
    return VGroup(r, gr, sun, ball)


def wave_mob(x0, x1, y, amp, n=700, color=VC, seed=2, sw=2.5):
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 1, n)
    env = 0.35 + 0.65 * np.abs(np.sin(xs * 9.0 + 0.4)) * (0.6 + 0.4 * np.sin(xs * 23.0))
    sig = env * (np.sin(xs * 260) * 0.6 + np.sin(xs * 610 + 1) * 0.3 + rng.normal(0, 0.18, n))
    sig = sig / np.abs(sig).max()
    pts = [np.array([x0 + (x1 - x0) * a, y + amp * s, 0]) for a, s in zip(xs, sig)]
    m = VMobject(stroke_color=color, stroke_width=sw)
    m.set_points_as_corners(pts)
    return m


def sine_mob(x0, x1, y, amp, cycles, color=VC, sw=3, n=400):
    xs = np.linspace(0, 1, n)
    pts = [np.array([x0 + (x1 - x0) * a, y + amp * np.sin(2 * np.pi * cycles * a), 0]) for a in xs]
    m = VMobject(stroke_color=color, stroke_width=sw)
    m.set_points_smoothly(pts)
    return m


def colormap(v):
    """v in [0, 1] -> RGB uint8 along BG -> QC -> SC -> OC."""
    stops = [np.array(ManimColor(c).to_rgb()) for c in (BG, QC, SC, OC)]
    v = np.clip(v, 0, 1) * (len(stops) - 1)
    i = np.minimum(v.astype(int), len(stops) - 2)
    f = (v - i)[..., None]
    out = np.zeros(v.shape + (3,))
    for k in range(len(stops) - 1):
        m = (i == k)[..., None]
        out = np.where(m, stops[k] * (1 - f) + stops[k + 1] * f, out)
    return (out * 255).astype(np.uint8)


def img_mob(arr, h=None, w=None, nearest=False):
    m = ImageMobject(np.asarray(arr))
    if nearest:
        m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    if h is not None:
        m.stretch_to_fit_height(h)
    if w is not None:
        m.stretch_to_fit_width(w)
    return m


def grid_lines(x0, y0, w, h, nx, ny, color=WHITE, sw=0.8, op=0.5):
    g = VGroup()
    for i in range(nx + 1):
        g.add(Line([x0 + i * w / nx, y0, 0], [x0 + i * w / nx, y0 - h, 0], stroke_width=sw, color=color, stroke_opacity=op))
    for j in range(ny + 1):
        g.add(Line([x0, y0 - j * h / ny, 0], [x0 + w, y0 - j * h / ny, 0], stroke_width=sw, color=color, stroke_opacity=op))
    return g


def pair_grid(n, cs, on, x, y, col=QC):
    """n x n grid of squares (top-left at x, y); on(r, c) -> lit."""
    g = VGroup()
    for r in range(n):
        for c in range(n):
            lit = on(r, c)
            g.add(Square(cs, stroke_width=1.2, stroke_color=BG, fill_color=col if lit else PANEL2,
                         fill_opacity=0.9 if lit else 0.7).move_to([x + c * cs + cs / 2, y - r * cs - cs / 2, 0]))
    return g


def rgb_hex(p):
    return "#%02x%02x%02x" % tuple(int(v) for v in p)


def fmt_i(n):
    return f"{n:,}"


class Omni1Video(Explainer):
    VIDEO_NAME = "omni1"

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
        only = os.environ.get("OMNI1_ONLY")         # draft helper: OMNI1_ONLY=1,3,end renders only those parts
        pick = set(only.split(",")) if only else None
        if pick is None or "title" in pick:
            self.title_card("Omni 模型怎么看懂视频（上）",
                            "画面和声音怎么变成 token", tag="从零讲起")
        secs = [self.s_video, self.s_token, self.s_sample, self.s_patch, self.s_embed, self.s_vit, self.s_merge,
                self.s_sound, self.s_audio]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "视频 = 一串帧 + 一条音轨；帧是像素，像素是 3 个数",
            "1 分钟 720p 不砍要约 108 万 token，上下文才 32768",
            "抽帧砍时间：2 fps 时 1800 帧只留 120 帧",
            "切 patch → 两帧叠一起 → 线性层 → 组内注意力",
            "2×2 合并：一个 token 管 28×28 像素 × 2 帧，每秒 144 个",
            "声音：16 kHz → 128 维 log-mel → 每 40 毫秒一个 token",
        ])

    # ================================================================ 1
    def s_video(self):
        self.section("视频文件里装的是什么", "1")
        frames = VGroup(*[frame_mob(1.45, 0.82, i / 6) for i in range(7)]).arrange(RIGHT, buff=0.14).move_to([0, 1.75, 0])
        fl = lab("画面：一串图片", 26, QC).next_to(frames, UP, buff=0.2).align_to(frames, LEFT)
        wv = wave_mob(-5.95, 5.95, -0.5, 0.5)
        wl = lab("声音：一条波形", 26, VC).move_to([-5.95, 0.35, 0], aligned_edge=LEFT)
        self.say("一段视频，在电脑里其实是两样东西：一串画面，加一条声音。",
                 LaggedStart(*[FadeIn(f) for f in frames], lag_ratio=0.12), FadeIn(fl), Create(wv), FadeIn(wl),
                 run_time=1.8)
        nums = VGroup(*[lab(f"第 {i + 1} 帧", 22, INK).next_to(f, DOWN, buff=0.12) for i, f in enumerate(frames)])
        self.say("画面是一张张静止的图片，每一张叫一「帧」。",
                 LaggedStart(*[Indicate(f, color=QC, scale_factor=1.06) for f in frames], lag_ratio=0.15),
                 FadeIn(nums), run_time=1.6, extra=0.3)
        fps = rows([(f"帧率 fps：每秒放几帧", OC), (f"{FPS0} fps：1 秒 {FPS0} 帧，每帧只停约 {round(1000 / FPS0)} 毫秒", INK)],
                   buff=0.2).move_to([0, -1.85, 0])
        self.say(f"每秒放多少帧叫帧率（fps）。{FPS0} fps 就是 1 秒 {FPS0} 帧。",
                 FadeIn(fps, shift=UP * 0.15), run_time=0.8, extra=0.5)
        self.wipe()

        # ---- pixels: a 4 x 3 toy image
        cs = 1.05
        px = VGroup()
        for r in range(TOY_H):
            for c in range(TOY_W):
                px.add(Square(cs, stroke_color=BG, stroke_width=3, fill_color=rgb_hex(TOY_PIX[r, c]), fill_opacity=1)
                       .move_to([-6.0 + cs / 2 + c * cs, 2.3 - cs / 2 - r * cs, 0]))
        pl = lab(f"一张 {TOY_W} × {TOY_H} 的小图", 24, INK).next_to(px, DOWN, buff=0.25).align_to(px, LEFT)
        pdef = lab("每个小方格 = 一个像素", 26, QC).move_to([0.3, 2.2, 0], aligned_edge=LEFT)
        self.say("每一帧是一张由小方格拼成的网格，每个小方格叫一个「像素」。",
                 LaggedStart(*[FadeIn(p) for p in px], lag_ratio=0.06), FadeIn(pl), FadeIn(pdef), run_time=1.4)
        sel = px[TOY_SEL[0] * TOY_W + TOY_SEL[1]]
        hl = SurroundingRectangle(sel, color=YELLOW, buff=0.03, stroke_width=5)
        R, G, B = (int(v) for v in TOY_PIX[TOY_SEL])
        rgb = VGroup(chip(f"红 R = {R}", RED, size=26, mono=False), chip(f"绿 G = {G}", VC, size=26, mono=False),
                     chip(f"蓝 B = {B}", QC, size=26, mono=False)).arrange(RIGHT, buff=0.25)
        rgb.move_to([0.3, 1.2, 0], aligned_edge=LEFT)
        rng_ = lab("每个数在 0 到 255 之间：越大越亮", 24, INK).next_to(rgb, DOWN, buff=0.25).align_to(rgb, LEFT)
        self.say("一个像素的颜色用 3 个数表示：红、绿、蓝各有多亮，0 到 255。",
                 Create(hl), FadeIn(rgb, shift=RIGHT * 0.1), FadeIn(rng_), run_time=1.0, extra=0.8)
        cnt = lab(f"{TOY_W} × {TOY_H} = {TOY_W * TOY_H} 个像素，× 3 = {TOY_PIX.size} 个数", 26, OC)
        cnt.next_to(rng_, DOWN, buff=0.45).align_to(rgb, LEFT)
        self.say(f"所以这张 {TOY_W} × {TOY_H} 的小图：{TOY_W * TOY_H} 个像素 × 3 = {TOY_PIX.size} 个数。",
                 FadeIn(cnt, shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()

        L = [(f"分辨率 = 宽 × 高（多少个像素）", QC),
             (f"720p：{W0} × {H0} = {fmt_i(W0 * H0)} 个像素", INK),
             (f"1 帧：{fmt_i(W0 * H0)} × 3 = {fmt_i(PIX_FRAME)} 个数（约 {PIX_FRAME // 10000} 万）", INK),
             (f"1 分钟：{DUR} × {FPS0} = {NF0} 帧", INK),
             (f"{NF0} 帧 × {fmt_i(PIX_FRAME)} ≈ {PIX_ALL / 1e8:.1f} 亿个数", OC)]
        ch = rows(L, buff=0.32, size=28).move_to([-6.0, 0.6, 0], aligned_edge=LEFT)
        self.say(f"宽 × 高叫分辨率。720p 一帧 {W0} × {H0} × 3 ≈ {PIX_FRAME // 10000} 万个数。",
                 FadeIn(ch[0], shift=UP * 0.1), FadeIn(ch[1], shift=UP * 0.1), FadeIn(ch[2], shift=UP * 0.1),
                 run_time=1.0, extra=1.0)
        self.say(f"1 分钟 {FPS0} fps 就有 {NF0} 帧，一共约 {PIX_ALL / 1e8:.1f} 亿个数。",
                 FadeIn(ch[3], shift=UP * 0.1), FadeIn(ch[4], shift=UP * 0.1), run_time=0.9, extra=1.0)
        self.wipe()
        mc = misc("视频文件才几十 MB，模型的输入也就这么大",
                  ["文件是压缩过的，模型看的是解压出来的每一帧",
                   f"1 分钟 720p 解压后约 {PIX_ALL / 1e8:.1f} 亿个数"]).move_to([0, 0.4, 0])
        self.show_card("常见误解：文件小，输入就小。", mc, extra=1.5)
        self.wipe()
        self.show_card("这一节的小结。", recap("视频 = 一串帧（图片）+ 一条音轨（声音）",
                                          "帧由像素组成，每个像素是红、绿、蓝 3 个数",
                                          "帧率 = 每秒几帧；分辨率 = 宽 × 高").move_to([0, 0.4, 0]), extra=2.0)

    # ================================================================ 2
    def s_token(self):
        self.section("token：大模型一次读一个的单位", "2")
        words = ["小猫", "在", "追", "皮球"]
        sent = lab("小猫在追皮球", 32, INK).move_to([-3.2, 2.35, 0])
        toks = VGroup(*[chip(w, QC, size=28, mono=False, h=0.66) for w in words]).arrange(RIGHT, buff=0.22)
        toks.move_to([-3.2, 1.3, 0])
        ar0 = arrow(sent.get_bottom(), toks.get_top(), color=INK2)
        self.sayq("大模型读的单位叫 token。比如一句话，会先被切成几个小片段。",
                  ([FadeIn(sent)], 0.6), ([GrowArrow(ar0), LaggedStart(*[FadeIn(t, shift=DOWN * 0.1) for t in toks], lag_ratio=0.2)], 1.0))
        vec = chip(f"[{VEC_S}, …]", OC, size=26, h=0.66).move_to([-3.2, -0.35, 0])
        ar1 = arrow(toks[0].get_bottom(), vec.get_top() + LEFT * 0.8, color=INK2)
        vdef = rows([("向量：一串有顺序的数", OC), ("维度：这串数有几个", OC)], buff=0.22).move_to([2.2, 1.6, 0], aligned_edge=LEFT)
        self.say("每个 token 会变成一个向量：一串有顺序的数。数的个数叫维度。",
                 GrowArrow(ar1), FadeIn(vec), FadeIn(vdef, shift=UP * 0.1), run_time=1.0, extra=0.8)
        dim = lab(f"共 {D_LLM} 个数 = {D_LLM} 维", 26, OC).next_to(vec, DOWN, buff=0.25)
        self.say(f"在 Qwen2.5-Omni 的语言模型里，每个 token 是 {D_LLM} 维。",
                 FadeIn(dim, shift=UP * 0.1), run_time=0.7, extra=0.3)
        ctx = chip(f"上下文窗口：最多 {fmt_i(CTX)} 个 token", VC, size=26, mono=False, h=0.7).move_to([0, -1.9, 0])
        self.say(f"模型一次最多能读多少个 token，叫上下文窗口，这里是 {CTX}。",
                 FadeIn(ctx, shift=UP * 0.15), run_time=0.8, extra=0.5)
        self.wipe()

        g4 = pair_grid(4, 0.5, lambda r, c: True, -5.6, 2.3)
        g8 = pair_grid(8, 0.36, lambda r, c: True, 0.6, 2.3, col=KC)
        l4 = lab("4 个 token → 4 × 4 = 16 对", 26, QC).next_to(g4, DOWN, buff=0.3).align_to(g4, LEFT)
        l8 = lab("8 个 token → 8 × 8 = 64 对", 26, KC).next_to(g8, DOWN, buff=0.3).align_to(g8, LEFT)
        self.say("token 越多越贵：注意力要让每两个 token 都比一次，4 个就是 16 对。",
                 FadeIn(g4, lag_ratio=0.03), FadeIn(l4), run_time=1.2, extra=0.5)
        x4 = lab("token 翻倍，计算量 × 4", 28, RED).move_to([0, -1.8, 0])
        self.say("翻倍到 8 个，就要 64 对，计算量涨 4 倍。",
                 FadeIn(g8, lag_ratio=0.01), FadeIn(l8), FadeIn(x4, shift=UP * 0.1), run_time=1.2, extra=0.8)
        self.wipe()

        # ---- the rule we borrow: 1 visual token = 28 x 28 px x 2 frames
        b2 = Square(1.4, stroke_color=KC, stroke_width=3, fill_color=KC, fill_opacity=0.25).move_to([-4.9, 1.75, 0])
        b1 = Square(1.4, stroke_color=QC, stroke_width=3, fill_color=QC, fill_opacity=0.35).move_to([-5.25, 1.4, 0])
        bl = lab("28 × 28 像素 × 连续 2 帧 → 1 个 token", 26, INK).move_to([-3.95, 1.55, 0], aligned_edge=LEFT)
        self.say("先借一个后面会讲的结论：一个视觉 token 管 28 × 28 像素、连续 2 帧。",
                 FadeIn(b2), FadeIn(b1), FadeIn(bl), run_time=1.0, extra=0.5)
        sq = Square(1.4, stroke_color=VC, stroke_width=3, fill_color=VC, fill_opacity=0.15).move_to([-5.25, -0.55, 0])
        sgl = grid_lines(sq.get_left()[0], sq.get_top()[1], 1.4, 1.4, 2, 2, color=VC, sw=2, op=0.9)
        sl = lab("小例子：56 × 56 的画面 → 2 × 2 = 4 个 token", 26, VC).move_to([-3.95, -0.55, 0], aligned_edge=LEFT)
        self.say("小例子：56 × 56 的画面，横竖各能分 2 块，每 2 帧得 2 × 2 = 4 个 token。",
                 FadeIn(sq), Create(sgl), FadeIn(sl), run_time=1.0, extra=0.8)
        self.wipe()
        L = [(f"720 ÷ 28 ≈ {H0 / FAC:.1f} → 取 {H1 // FAC} 块 → {H1} 像素", INK),
             (f"1280 ÷ 28 ≈ {W0 / FAC:.1f} → 取 {W1 // FAC} 块 → {W1} 像素", INK),
             (f"每 2 帧：{W1 // FAC} × {H1 // FAC} = {fmt_i(TOK1)} 个 token", OC)]
        ch = rows(L, buff=0.3, size=28).move_to([-6.0, 1.7, 0], aligned_edge=LEFT)
        self.sayq(f"720p 先凑成 28 的倍数：{H1} × {W1}。每 2 帧就是 {W1 // FAC} × {H1 // FAC} = {TOK1} 个 token。",
                  ([FadeIn(ch[0], shift=UP * 0.1), FadeIn(ch[1], shift=UP * 0.1)], 0.8),
                  ([FadeIn(ch[2], shift=UP * 0.1)], 0.6), extra=1.0)
        bw = 12.4
        b1_ = hbar(bw, RED).move_to([-6.2, -0.75, 0], aligned_edge=LEFT)
        t1 = lab(f"{NF0 // TP} 组 × {fmt_i(TOK1)} = {fmt_i(TOK1_ALL)} 个 token", 24, BG, weight=BOLD).move_to(b1_)
        b2_ = hbar(bw * CTX / TOK1_ALL, VC).move_to([-6.2, -1.45, 0], aligned_edge=LEFT)
        t2 = lab(f"← 上下文窗口 {fmt_i(CTX)}：差约 {round(TOK1_ALL / CTX)} 倍", 26, VC).next_to(b2_, RIGHT, buff=0.15)
        self.sayq(f"{NF0} 帧是 {NF0 // TP} 组：约 108 万个 token，是上下文的约 {round(TOK1_ALL / CTX)} 倍。",
                  ([GrowFromEdge(b1_, LEFT), FadeIn(t1)], 0.8), ([GrowFromEdge(b2_, LEFT), FadeIn(t2)], 0.6), extra=1.0)
        cut = lab("所以必须先砍：砍时间（少留帧），砍空间（缩小画面）", 26, OC).move_to([0, -2.2, 0])
        self.say("所以必须先砍：砍时间，少留几帧；砍空间，把画面缩小。",
                 FadeIn(cut, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()
        self.show_card("这一节的小结。", recap("token 是大模型读的单位，每个 token 是一个向量",
                                          f"上下文窗口 = 一次最多读多少 token（这里 {fmt_i(CTX)}）",
                                          "token 翻倍，注意力的计算量变 4 倍",
                                          "1 分钟 720p 不砍：约 108 万个 token，装不下").move_to([0, 0.4, 0]), extra=2.0)
        self.wipe()
        self.show_card("面试先把这笔账算清楚。", interview(
            "视频 = 帧序列 + 音轨，两路输入",
            f"1 分钟 30 fps 720p：约 108 万个视觉 token，远超 {CTX // 1024}K 上下文",
            "所以先抽帧、降分辨率，再在编码器里压缩").move_to([0, 0.4, 0]), extra=2.0)

    # ================================================================ 3
    def s_sample(self):
        self.section("抽帧：先砍时间", "3")
        X0, X1, Y = -6.0, 6.0, 0.95
        sec = (X1 - X0) / 4
        axis = Line([X0, Y, 0], [X1, Y, 0], color=INK2, stroke_width=2)
        raw = VGroup(*[Line([X0 + i / 30 * sec, Y, 0], [X0 + i / 30 * sec, Y + 0.28, 0], color=XC, stroke_width=1.6,
                            stroke_opacity=0.55) for i in range(121)])
        sl = VGroup(*[lab(f"{s} 秒", 22, INK).move_to([X0 + s * sec, Y - 0.32, 0]) for s in range(5)])
        lg = VGroup(lab(f"灰：原始 {FPS0} fps，1 秒 {FPS0} 帧", 26, XC), lab(f"蓝：每秒只留 {FPS} 帧", 26, QC)).arrange(RIGHT, buff=0.8).move_to([0, 2.65, 0])
        self.say("第一刀砍时间。原视频每秒 30 帧，相邻帧几乎一样，没必要全留。",
                 Create(axis), FadeIn(raw), FadeIn(sl), FadeIn(lg[0]), run_time=1.0, extra=0.3)
        samp = VGroup(*[VGroup(Line([X0 + k * 0.5 * sec, Y, 0], [X0 + k * 0.5 * sec, Y + 0.7, 0], color=QC, stroke_width=4),
                               Dot([X0 + k * 0.5 * sec, Y + 0.7, 0], radius=0.07, color=QC)) for k in range(8)])
        fn = VGroup(*[M(str(k * (FPS0 // FPS)), 22, QC).move_to([X0 + k * 0.5 * sec, Y + 1.0, 0]) for k in range(8)])
        self.sayq(f"抽帧：每秒只留 {FPS} 帧，叫 {FPS} fps；也就是每 {FPS0 // FPS} 帧留 1 帧。",
                  ([FadeIn(lg[1])], 0.4), ([LaggedStart(*[GrowFromEdge(s, DOWN) for s in samp], lag_ratio=0.1), FadeIn(fn)], 1.0),
                  extra=0.5)
        res = rows([(f"1 分钟：{NF0} 帧 → {NF} 帧，少了 {NF0 // NF} 倍", OC),
                    ("留下的相邻两帧隔 0.5 秒", INK)], buff=0.22, size=28).move_to([0, -1.1, 0])
        self.say(f"1 分钟 {NF0} 帧只剩 {NF} 帧，留下的帧之间隔 0.5 秒。",
                 FadeIn(res, shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()

        # ---- fixed frame count
        y10, y1 = 1.3, -0.6
        L10 = Line([X0, y10, 0], [X1, y10, 0], color=INK2, stroke_width=2)
        L1 = Line([X0, y1, 0], [X0 + 1.2, y1, 0], color=INK2, stroke_width=2)
        m10 = VGroup(*[Line([X0 + (k + 0.5) / NFIX * 12, y10, 0], [X0 + (k + 0.5) / NFIX * 12, y10 + 0.45, 0],
                            color=KC, stroke_width=3) for k in range(NFIX)])
        m1 = VGroup(*[Line([X0 + (k + 0.5) / NFIX * 1.2, y1, 0], [X0 + (k + 0.5) / NFIX * 1.2, y1 + 0.45, 0],
                           color=KC, stroke_width=1.5) for k in range(NFIX)])
        l10 = lab(f"10 分钟抽 {NFIX} 帧：600 ÷ {NFIX} = {GAP10:.2f} 秒一帧", 26, INK).next_to(L10, UP, buff=0.6).align_to(L10, LEFT)
        l1 = lab(f"1 分钟抽 {NFIX} 帧：60 ÷ {NFIX} = {GAP1:.3f} 秒一帧", 26, INK).next_to(L1, RIGHT, buff=0.4).shift(UP * 0.2)
        self.sayq(f"另一种做法：不管视频多长，都均匀抽 {NFIX} 帧。",
                  ([Create(L1), FadeIn(m1), FadeIn(l1)], 0.8), ([Create(L10), FadeIn(m10), FadeIn(l10)], 0.8), extra=0.3)
        self.say(f"1 分钟时 {GAP1} 秒一帧；10 分钟就变成 {GAP10} 秒才一帧。",
                 Indicate(l10, color=RED, scale_factor=1.04), run_time=0.8, extra=0.8)
        self.wipe()

        # ---- the 0.3 s event
        Y = 1.7
        axis = Line([X0, Y, 0], [X1, Y, 0], color=INK2, stroke_width=2)
        sl = VGroup(*[lab(f"{s} 秒", 22, INK).move_to([X0 + s * sec, Y - 0.32, 0]) for s in range(5)])
        samp = VGroup(*[VGroup(Line([X0 + k * 0.5 * sec, Y, 0], [X0 + k * 0.5 * sec, Y + 0.7, 0], color=QC, stroke_width=4),
                               Dot([X0 + k * 0.5 * sec, Y + 0.7, 0], radius=0.07, color=QC)) for k in range(9)])
        ev = Rectangle(width=EV * sec, height=0.5, stroke_width=0, fill_color=RED, fill_opacity=0.8)
        ev.move_to([X0 + 1.15 * sec + EV * sec / 2, Y + 0.3, 0])
        evl = lab("0.3 秒的动作", 26, RED).next_to(ev, UP, buff=0.45)
        self.say("假如有个动作只持续 0.3 秒，它可能正好落在两次采样之间，完全没被看到。",
                 Create(axis), FadeIn(sl), FadeIn(samp), FadeIn(ev), FadeIn(evl), run_time=1.1, extra=0.8)
        xs = [-6.0, 0.9]
        hd = VGroup(lab("采样间隔", 26, QC).move_to([xs[0], 0.25, 0], aligned_edge=LEFT),
                    lab("抓到它的机会", 26, QC).move_to([xs[1], 0.25, 0], aligned_edge=LEFT))
        spec = [("0.5 秒（2 fps）", "0.3 ÷ 0.5 = 60%", VC),
                (f"{GAP1} 秒（1 分钟抽 {NFIX} 帧）", f"0.3 ÷ {GAP1} = 16%", OC),
                (f"{GAP10} 秒（10 分钟抽 {NFIX} 帧）", f"0.3 ÷ {GAP10} = 1.6%", RED)]
        rr = VGroup()
        for k, (a, b, c) in enumerate(spec):
            yy = -0.42 - 0.66 * k
            rr.add(VGroup(lab(a, 26, INK).move_to([xs[0], yy, 0], aligned_edge=LEFT),
                          M(b, 26, c).move_to([xs[1], yy, 0], aligned_edge=LEFT)))
        self.sayq("抓到它的机会 = 0.3 ÷ 采样间隔。间隔 0.5 秒时，是 60%。",
                  ([FadeIn(hd)], 0.4), ([FadeIn(rr[0], shift=UP * 0.1)], 0.6), extra=0.8)
        self.say(f"间隔 {GAP1} 秒只有 16%；间隔 {GAP10} 秒，只剩 1.6%。",
                 LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rr[1:]], lag_ratio=0.4), run_time=1.0, extra=1.0)
        self.wipe()
        c1 = card("固定 fps", [("时间上看得细：永远 0.5 秒一帧", INK), ("token 随视频变长一起涨", INK),
                               ("要设上限：最多几帧、几个 token", VC), (f"Qwen2-VL：每段视频 ≤ {VID_CAP} 个 token", VC)],
                  QC, size=26, width=5.9)
        c2 = card("固定帧数", [("token 数不变，好控制", INK), ("视频越长，帧之间空得越多", INK),
                               (f"10 分钟：{GAP10} 秒才一帧", RED), ("快动作会漏掉", RED)], KC, size=26, width=5.9)
        VGroup(c1, c2).arrange(RIGHT, buff=0.4, aligned_edge=UP).move_to([0, 0.4, 0])
        self.sayq("两种做法各有代价：固定 fps 看得细但 token 会涨；固定帧数省 token 但会漏。",
                  ([FadeIn(c1, shift=UP * 0.15)], 0.7), ([FadeIn(c2, shift=UP * 0.15)], 0.7), extra=2.0)
        self.wipe()
        mc = misc("模型像人一样连续地看视频", ["它只看到抽出来的那些帧：2 fps 时帧之间 0.5 秒是空白",
                                         "比采样间隔还短的事件，可能根本没进模型"]).move_to([0, 0.4, 0])
        self.show_card("常见误解：模型在连续地看。", mc, extra=1.5)
        self.wipe()
        self.show_card("这一节的小结。", recap(f"抽帧 = 每隔一段时间留一帧；{FPS} fps 时 1 分钟留 {NF} 帧",
                                          "固定 fps：看得细，token 随时长涨，要设上限",
                                          "固定帧数：token 稳，长视频帧太稀，短动作会漏").move_to([0, 0.4, 0]), extra=2.0)

    # ================================================================ 4
    def s_patch(self):
        self.section("缩小画面，切成 patch", "4")
        s = 0.0048
        big = Rectangle(width=W1 * s, height=H1 * s, stroke_color=RED, stroke_width=3, fill_color=RED, fill_opacity=0.08)
        sm = Rectangle(width=W2 * s, height=H2 * s, stroke_color=VC, stroke_width=3, fill_color=VC, fill_opacity=0.25)
        big.move_to([-6.2, 2.45, 0], aligned_edge=UL)
        sm.move_to(big.get_corner(UL), aligned_edge=UL)
        bl = M(f"{W1} × {H1}", 26, RED).next_to(big, DOWN, buff=0.12).align_to(big, RIGHT)
        sml = M(f"{W2} × {H2}", 26, VC).next_to(sm, DOWN, buff=0.12).align_to(sm, LEFT)
        info = rows([("仍是 16 : 9", INK), (f"{W2} = 16 × 28，{H2} = 9 × 28", INK),
                     (f"面积小约 {AREA_R:.1f} 倍", OC)], buff=0.3, size=28).move_to([0.9, 1.0, 0], aligned_edge=LEFT)
        self.sayq(f"第二刀砍空间：每帧缩到 {W2} × {H2}，仍是 16:9，面积小约 {AREA_R:.1f} 倍。",
                  ([FadeIn(big), FadeIn(bl)], 0.5), ([TransformFromCopy(big, sm), FadeIn(sml), FadeIn(info, shift=UP * 0.1)], 1.0),
                  extra=1.0)
        self.wipe()

        # ---- toy 28 x 28 picture -> 4 patches
        S = 3.6
        im = img_mob(TOY28_ARR, h=S, w=S, nearest=True).move_to([-4.4, 0.55, 0])
        x0, y0 = im.get_left()[0], im.get_top()[1]
        fine = grid_lines(x0, y0, S, S, 28, 28, sw=0.5, op=0.25)
        thick = grid_lines(x0, y0, S, S, 2, 2, color=YELLOW, sw=4, op=1)
        iml = lab("28 × 28 像素的小图", 24, INK).next_to(im, DOWN, buff=0.2)
        pdef = lab("patch：切出来的一个小方块", 28, OC).move_to([-1.6, 2.2, 0], aligned_edge=LEFT)
        self.say("要把图变成 token，第一步是切成小方块，每一块叫一个 patch。",
                 FadeIn(im), FadeIn(fine), FadeIn(iml), FadeIn(pdef), run_time=1.0, extra=0.3)
        r1 = lab("按 14 × 14 切：横 2 块、竖 2 块 = 4 个 patch", 26, INK).move_to([-1.6, 1.2, 0], aligned_edge=LEFT)
        self.say("小例子：28 × 28 的图按 14 × 14 切，横竖各 2 块，一共 4 个 patch。",
                 Create(thick), FadeIn(r1, shift=UP * 0.1), run_time=1.0, extra=0.5)
        hl = Square(S / 2, stroke_color=OC, stroke_width=6, fill_opacity=0).move_to([x0 + S / 4, y0 - S / 4, 0])
        r2 = rows([("一个 patch：14 × 14 = 196 个像素", INK), ("每个像素 3 个数：196 × 3 = 588 个数", OC)],
                  buff=0.25, size=26).move_to([-1.6, 0.0, 0], aligned_edge=LEFT)
        self.say("每个 patch：14 × 14 = 196 个像素，每个像素 3 个数，共 588 个数。",
                 Create(hl), FadeIn(r2, shift=UP * 0.1), run_time=0.9, extra=0.8)
        self.wipe()

        fw, fh = 6.4, 6.4 * H2 / W2
        front = frame_mob(fw, fh, 0.40, stroke=QC).move_to([-3.1, 0.75, 0])
        fx0, fy0 = front[0].get_left()[0], front[0].get_top()[1]
        gl = grid_lines(fx0, fy0, fw, fh, GW, GH, sw=0.7, op=0.55)
        cnt = VGroup(M(f"{W2} ÷ 14 = {GW}", 28, INK), M(f"{H2} ÷ 14 = {GH}", 28, INK),
                     lab(f"{GW} × {GH} = {NPAT} 个 patch", 28, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([0.6, 1.75, 0], aligned_edge=LEFT)
        self.say(f"真实大小：{W2} ÷ 14 = {GW}，{H2} ÷ 14 = {GH}，每帧 {GW} × {GH} = {NPAT} 个 patch。",
                 FadeIn(front), Create(gl, lag_ratio=0.01), FadeIn(cnt, shift=UP * 0.15), run_time=1.4, extra=0.5)
        why = rows([("为什么边长要是 28 的倍数？", OC), ("14：patch 的边长", INK), ("× 2：留给后面的 2×2 合并", INK)],
                   buff=0.22, size=26).move_to([0.6, -0.35, 0], aligned_edge=LEFT)
        self.say("为什么边长要是 28 的倍数？14 是 patch 边长，再 × 2 是留给后面的 2×2 合并。",
                 FadeIn(why, shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()

        # ---- temporal patch: two frames stacked
        b2 = Square(1.9, stroke_color=KC, stroke_width=3, fill_color=KC, fill_opacity=0.25).move_to([-4.6, 1.35, 0])
        b1 = Square(1.9, stroke_color=QC, stroke_width=3, fill_color=QC, fill_opacity=0.35).move_to([-5.05, 0.9, 0])
        bl = VGroup(lab("第 t 帧的 patch", 24, QC).next_to(b1, DOWN, buff=0.15),
                    lab("第 t+1 帧", 24, KC).next_to(b2, RIGHT, buff=0.15).shift(UP * 0.5))
        f3 = lab(f"2 帧 × 588 = {PDIM} 个数", 30, OC).move_to([0.4, 1.7, 0], aligned_edge=LEFT)
        f3l = lab("这叫一个 3D patch（高 × 宽 × 时间）", 26, INK).next_to(f3, DOWN, buff=0.25, aligned_edge=LEFT)
        self.say(f"Qwen 的视觉编码器还把相邻两帧叠在一起切：一块是 2 × 588 = {PDIM} 个数。",
                 FadeIn(b1), FadeIn(b2), FadeIn(bl), FadeIn(f3), FadeIn(f3l), run_time=1.0, extra=0.8)
        why2 = rows([(f"相邻两帧差不多 → 叠起来 token 直接减半", INK),
                     ("单张图片：复制成两帧，和视频共用一套权重", VC)], buff=0.24, size=26).move_to([-6.0, -1.2, 0], aligned_edge=LEFT)
        self.sayq("为什么叠两帧？相邻帧差不多，叠起来 token 直接减半。单张图就复制成两帧。",
                  ([FadeIn(why2[0], shift=UP * 0.1)], 0.6), ([FadeIn(why2[1], shift=UP * 0.1)], 0.6), extra=1.0)
        self.wipe()
        sh = rows([(f"{NF} 帧，每帧 3 × {H2} × {W2}", INK),
                   (f"→ 两帧一组：{NG} 组", INK),
                   (f"→ 每组 {NPAT} 个 3D patch：{NG} × {NPAT} = {fmt_i(NPAT_ALL)} 个", INK),
                   (f"→ 形状 [{NPAT_ALL}, {PDIM}]", OC)], buff=0.3, size=28).move_to([-6.0, 1.3, 0], aligned_edge=LEFT)
        shp = lab(f"形状 [行, 列]：{NPAT_ALL} 行，每行 {PDIM} 个数", 26, OC).move_to([-6.0, -1.3, 0], aligned_edge=LEFT)
        self.sayq(f"{NF} 帧 → {NG} 组 × {NPAT} = {NPAT_ALL} 个 3D patch，排成 [{NPAT_ALL}, {PDIM}] 的表。",
                  ([LaggedStart(*[FadeIn(t, shift=UP * 0.1) for t in sh], lag_ratio=0.3)], 1.4),
                  ([FadeIn(shp, shift=UP * 0.1)], 0.5), extra=1.2)
        self.wipe()
        self.show_card("这一节的小结。", recap(f"先把每帧缩到 {W2} × {H2}（都是 28 的倍数）",
                                          "patch = 14 × 14 的小方块，每帧 576 个",
                                          f"两帧叠一起 = 3D patch，每块 {PDIM} 个数",
                                          f"1 分钟：{fmt_i(NPAT_ALL)} 个 3D patch").move_to([0, 0.4, 0]), extra=2.0)

    # ================================================================ 5
    def s_embed(self):
        self.section("Patch Embedding：一块变成一个向量", "5")
        c0 = chip(f"一个 3D patch：{PDIM} 个像素值", XC, size=26, mono=False, h=0.7)
        c1 = chip("线性层", QC, size=26, mono=False, h=0.7)
        c2 = chip(f"{D_VIT} 维向量", OC, size=26, mono=False, h=0.7)
        flow = VGroup(c0, c1, c2).arrange(RIGHT, buff=1.0).move_to([0, 2.3, 0])
        fa = VGroup(arrow(c0.get_right(), c1.get_left()), arrow(c1.get_right(), c2.get_left()))
        self.say("每个 3D patch 还只是一串像素值。用一个线性层，把它变成模型用的向量。",
                 FadeIn(c0), GrowArrow(fa[0]), FadeIn(c1), GrowArrow(fa[1]), FadeIn(c2), run_time=1.2, extra=0.3)
        ldef = lab("线性层 = 输入向量 × 权重矩阵（矩阵里的数是训练学出来的）", 26, INK).move_to([0, 1.3, 0])
        self.say("线性层就是：输入向量乘一个权重矩阵。矩阵里的数，是训练时学出来的。",
                 FadeIn(ldef, shift=UP * 0.1), run_time=0.8, extra=0.5)
        # toy: [1, 2, 3] x W(3x2)
        xv = matrix([[str(v) for v in LX]], w=0.62, h=0.55, size=26)
        Wm = matrix([[str(v).replace("-", "−") for v in row] for row in LW], w=0.62, h=0.55, size=26)
        yv = matrix([[str(v).replace("-", "−") for v in LY]], w=0.62, h=0.55, size=26, fill=tint(OC, 0.5))
        times = M("×", 32, INK)
        eq = M("=", 32, INK)
        grp = VGroup(xv, times, Wm, eq, yv).arrange(RIGHT, buff=0.35).move_to([-3.3, -0.55, 0])
        xl = lab("输入（3 个数）", 22, INK).next_to(xv, UP, buff=0.18)
        wl = lab("3 × 2 矩阵", 22, INK).next_to(Wm, UP, buff=0.18)
        yl = lab("输出", 22, OC).next_to(yv, UP, buff=0.18)
        self.say("小例子：输入 [1, 2, 3]，乘一个 3 × 2 的矩阵，得到 2 个数。",
                 FadeIn(xv), FadeIn(times), FadeIn(Wm), FadeIn(eq), FadeIn(xl), FadeIn(wl), run_time=0.9, extra=0.3)
        col0 = SurroundingRectangle(VGroup(*[Wm[r][0] for r in range(3)]), color=OC, buff=0.05, stroke_width=3)
        e1 = M("1×1 + 2×0 + 3×1 = 4", 26, OC).move_to([3.4, -0.2, 0])
        self.say("第 1 个输出用矩阵第 1 列：1×1 + 2×0 + 3×1 = 4。",
                 Create(col0), FadeIn(e1), FadeIn(yv[0][0]), FadeIn(yl), run_time=0.9, extra=0.8)
        col1 = SurroundingRectangle(VGroup(*[Wm[r][1] for r in range(3)]), color=KC, buff=0.05, stroke_width=3)
        e2 = M("1×0 + 2×1 + 3×(−1) = −1", 26, KC).move_to([3.4, -0.9, 0])
        self.say("第 2 个输出用第 2 列：1×0 + 2×1 + 3×(−1) = −1。结果是 [4, −1]。",
                 ReplacementTransform(col0, col1), FadeIn(e2), FadeIn(yv[0][1]), run_time=0.9, extra=0.8)
        self.wipe()
        real = rows([(f"真实大小：{PDIM} 个数进，{D_VIT} 个数出", INK),
                     (f"矩阵 {PDIM} × {D_VIT} = {fmt_i(PE_PARAMS)} 个参数（约 151 万）", INK),
                     (f"所有 patch 共用这一个矩阵", VC),
                     (f"[{NPAT_ALL}, {PDIM}] → [{NPAT_ALL}, {D_VIT}]", OC)], buff=0.32, size=28).move_to([-6.0, 1.0, 0], aligned_edge=LEFT)
        self.sayq(f"真实大小：{PDIM} 个数进，{D_VIT} 个数出，矩阵有约 151 万个数。",
                  ([FadeIn(real[0], shift=UP * 0.1)], 0.5), ([FadeIn(real[1], shift=UP * 0.1)], 0.5), extra=0.8)
        self.say(f"{NPAT_ALL} 个 patch 共用这一个矩阵：形状从 [{NPAT_ALL}, {PDIM}] 变成 [{NPAT_ALL}, {D_VIT}]。",
                 FadeIn(real[2], shift=UP * 0.1), FadeIn(real[3], shift=UP * 0.1), run_time=0.8, extra=1.0)
        self.wipe()

        # ---- convolution with stride = kernel
        cs = 0.7
        gx, gy = -6.0, 2.35
        gridm = VGroup(*[Square(cs, stroke_color=LINE, stroke_width=2, fill_color=PANEL2, fill_opacity=0.9)
                         .move_to([gx + c * cs + cs / 2, gy - r * cs - cs / 2, 0]) for r in range(4) for c in range(4)])
        win = Square(2 * cs, stroke_color=OC, stroke_width=6, fill_color=OC, fill_opacity=0.25)
        pos = [(0, 0), (0, 2), (2, 0), (2, 2)]

        def wpos(rc):
            r, c = rc
            return [gx + c * cs + cs, gy - r * cs - cs, 0]
        win.move_to(wpos(pos[0]))
        cdef = rows([("卷积：一个小窗口在数据上滑动", QC), ("每到一处，做同样的乘加", QC)], buff=0.22, size=28).move_to([-2.4, 2.0, 0], aligned_edge=LEFT)
        self.say("代码里它写成 3D 卷积。卷积：一个小窗口在数据上滑动，每到一处做同样的乘加。",
                 FadeIn(gridm), FadeIn(win), FadeIn(cdef), run_time=1.0, extra=0.3)
        marks = VGroup()
        for k, rc in enumerate(pos):
            marks.add(M(str(k + 1), 26, OC).move_to(wpos(rc)))
        st = lab("窗口 2 × 2、步长 2：一步跳一整块，4 个位置，互不重叠", 26, OC).move_to([-6.0, -0.75, 0], aligned_edge=LEFT)
        self.sayq("步长 = 每次挪几格。窗口 2 × 2、步长 2：一步跳一整块，从不重叠。",
                  ([FadeIn(marks[0])], 0.3),
                  ([win.animate.move_to(wpos(pos[1])), FadeIn(marks[1])], 0.5),
                  ([win.animate.move_to(wpos(pos[2])), FadeIn(marks[2])], 0.5),
                  ([win.animate.move_to(wpos(pos[3])), FadeIn(marks[3]), FadeIn(st)], 0.5), extra=0.5)
        eqv = rows([("这里：窗口 = 步长 = 2 帧 × 14 × 14", INK),
                    ("不重叠的卷积 = 先切块，再每块乘同一个矩阵", VC)], buff=0.24, size=28).move_to([-6.0, -1.7, 0], aligned_edge=LEFT)
        self.say("这里窗口和步长都是 2 帧 × 14 × 14。不重叠的卷积，就等于切块再乘同一个矩阵。",
                 FadeIn(eqv, shift=UP * 0.1), run_time=0.8, extra=1.0)
        self.wipe()
        self.show_card("这一节的小结。", recap("线性层 = 向量乘矩阵，矩阵是训练学出来的",
                                          f"每个 3D patch：{PDIM} 个数 → {D_VIT} 维向量",
                                          "代码里叫 3D 卷积；步长等于窗口，所以就是线性层").move_to([0, 0.4, 0]), extra=2.0)

    # ================================================================ 6
    def s_vit(self):
        self.section("ViT：patch 之间互相看（只在组内）", "6")
        vit = chip(f"ViT：处理图像的 Transformer，{VIT_L} 层，每层 {D_VIT} 维", QC, size=26, mono=False, h=0.7).move_to([0, 2.4, 0])
        self.say(f"这 {NPAT_ALL} 个向量接着送进 ViT：一个专门处理图像的 Transformer。",
                 FadeIn(vit, shift=UP * 0.1), run_time=0.8, extra=0.3)
        pts = [np.array([-4.8 + 1.5 * math.cos(a), 0.3 + 1.1 * math.sin(a), 0]) for a in np.linspace(0, 2 * np.pi, 7)[:-1]]
        dots = VGroup(*[Dot(p, radius=0.16, color=QC) for p in pts])
        ws = [1.0, 0.75, 0.25, 0.15, 0.3, 0.8]
        lines_ = VGroup(*[Line(pts[0], p, color=OC, stroke_width=1 + 7 * w, stroke_opacity=0.3 + 0.7 * w) for p, w in zip(pts[1:], ws[1:])])
        adef = rows([("注意力：每个向量去看其他向量", OC), ("越相关，吸收的信息越多", OC), ("（线越粗 = 越相关）", INK)],
                    buff=0.22, size=28).move_to([-2.0, 0.3, 0], aligned_edge=LEFT)
        self.say("Transformer 的核心是注意力：每个向量去看其他向量，按相关程度吸收信息。",
                 FadeIn(dots), Create(lines_), FadeIn(adef, shift=UP * 0.1), run_time=1.2, extra=0.5)
        self.wipe(keep=[vit])

        cs = 0.48
        full = pair_grid(6, cs, lambda r, c: True, -6.0, 1.7)
        blk = pair_grid(6, cs, lambda r, c: r // 3 == c // 3, 1.0, 1.7, col=VC)
        gl1 = VGroup(lab("2 组 × 3 个 patch = 6 个", 24, INK).next_to(full, UP, buff=0.15).align_to(full, LEFT))
        l1 = lab("全部互看：6 × 6 = 36 对", 26, QC).next_to(full, DOWN, buff=0.25).align_to(full, LEFT)
        l2 = lab("只在组内：2 × 3 × 3 = 18 对", 26, VC).next_to(blk, DOWN, buff=0.25).align_to(blk, LEFT)
        self.say("计算量看要比多少对。小例子：2 组、每组 3 个 patch，全部互看要 6 × 6 = 36 对。",
                 FadeOut(vit), FadeIn(full, lag_ratio=0.02), FadeIn(gl1), FadeIn(l1), run_time=1.2, extra=0.5)
        self.say("只在组内看：每组 3 × 3 = 9 对，2 组 18 对，少了一半。",
                 FadeIn(blk, lag_ratio=0.02), FadeIn(l2), run_time=1.2, extra=0.8)
        self.wipe()
        info = rows([(f"Qwen 的 ViT：每组 {NPAT} 个 patch 只在组内互相看", QC),
                     (f"组内最多：{NG} × {NPAT}² = {fmt_i(ATT_BLK)} 对（约 {round(ATT_BLK / 1e4)} 万）", INK),
                     (f"若全部互看：{fmt_i(NPAT_ALL)}² = {fmt_i(ATT_FULL)} 对（约 {ATT_FULL / 1e8:.1f} 亿）", RED),
                     (f"差 {ATT_FULL // ATT_BLK} 倍，正好是组数", OC)], buff=0.34, size=28).move_to([-6.0, 1.2, 0], aligned_edge=LEFT)
        self.say(f"Qwen 的 ViT 正是这样：每组 {NPAT} 个 patch 只在组内互相看。",
                 FadeIn(info[0], shift=UP * 0.1), run_time=0.7, extra=0.3)
        self.sayq(f"组内最多约 {round(ATT_BLK / 1e4)} 万对；全部互看约 {ATT_FULL / 1e8:.1f} 亿对，差 {NG} 倍。",
                  ([FadeIn(info[1], shift=UP * 0.1)], 0.5), ([FadeIn(info[2], shift=UP * 0.1)], 0.5),
                  ([FadeIn(info[3], shift=UP * 0.1)], 0.5), extra=1.0)
        cross = lab("不同组（不同秒）之间的关系 → 交给后面的大语言模型", 28, VC).move_to([-6.0, -1.6, 0], aligned_edge=LEFT)
        self.say("那不同秒之间的关系谁来看？留给后面的大语言模型。",
                 FadeIn(cross, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()
        mc = misc("视觉编码器已经看懂了整段视频的前因后果",
                  ["ViT 每次只看一组：2 帧，也就是 1 秒", "跨组、跨秒的关系，要到 LLM 里才建立"]).move_to([0, 0.4, 0])
        self.show_card("常见误解：ViT 看懂了整段视频。", mc, extra=1.5)
        self.wipe()
        self.show_card("这一节的小结。", recap("注意力：每个向量按相关程度吸收别的向量的信息",
                                          "计算量 ∝ 对数；只在组内看能省很多",
                                          f"ViT 只在每组 {NPAT} 个 patch 内部做注意力",
                                          "跨时间的理解留给 LLM").move_to([0, 0.4, 0]), extra=2.0)

    # ================================================================ 7
    def s_merge(self):
        self.section("2×2 合并：576 个变 144 个", "7")
        vs = VGroup(*[chip(f"[{a}, {b}]", c, size=28, h=0.66) for (a, b), c in zip(MV, [QC, KC, VC, SC])])
        sqg = VGroup(VGroup(vs[0], vs[1]).arrange(RIGHT, buff=0.15), VGroup(vs[2], vs[3]).arrange(RIGHT, buff=0.15)).arrange(DOWN, buff=0.15)
        sqg.move_to([-4.2, 1.5, 0])
        sql = lab("相邻 2 × 2 的 4 个向量（每个 2 维）", 24, INK).next_to(sqg, UP, buff=0.2)
        self.say("ViT 出来每组还是 576 个向量。再把相邻 2×2 四个拼成一个。",
                 FadeIn(sqg), FadeIn(sql), run_time=0.9, extra=0.3)
        cat = VGroup(*[M(f"{v}", 28, c) for v, c in zip(sum(MV, []), [QC, QC, KC, KC, VC, VC, SC, SC])]).arrange(RIGHT, buff=0.32)
        cbox = SurroundingRectangle(cat, color=OC, buff=0.18, corner_radius=0.08, stroke_width=2.5)
        catg = VGroup(cbox, cat).move_to([2.6, 1.5, 0])
        catl = lab("拼成 1 个 8 维向量", 24, OC).next_to(catg, UP, buff=0.2)
        ar = arrow(sqg.get_right(), catg.get_left(), color=INK2)
        self.say("小例子：[1, 2] [3, 4] [5, 6] [7, 8] 首尾相接，就是一个 8 维向量。",
                 GrowArrow(ar), FadeIn(cbox), *[TransformFromCopy(vs[i // 2][1], cat[i]) for i in range(8)], FadeIn(catl),
                 run_time=1.2, extra=0.8)
        real = lab(f"真实大小：4 × {D_VIT} = {D_MRG} 维", 28, OC).move_to([0, -0.2, 0])
        self.say(f"真实大小：4 个 {D_VIT} 维拼起来，是 {D_MRG} 维。",
                 FadeIn(real, shift=UP * 0.1), run_time=0.7, extra=0.5)
        self.wipe()

        cols = [QC, KC, VC, SC]
        sc_, gap = 0.55, 0.06
        small = VGroup()
        bigs = VGroup()
        anims = []
        for gr in range(2):
            for gc in range(2):
                col = cols[gr * 2 + gc]
                grp = VGroup()
                for dr in range(2):
                    for dc in range(2):
                        r, c = gr * 2 + dr, gc * 2 + dc
                        grp.add(Square(sc_, stroke_width=0, fill_color=col, fill_opacity=0.85)
                                .move_to([-5.6 + c * (sc_ + gap), 2.0 - r * (sc_ + gap), 0]))
                small.add(grp)
                b = Square(2 * sc_ + gap, stroke_width=0, fill_color=col, fill_opacity=0.85)
                b.move_to([-1.6 + gc * (2 * sc_ + 3 * gap), 1.7 - gr * (2 * sc_ + 3 * gap), 0])
                bigs.add(b)
                anims.append(ReplacementTransform(grp.copy(), b))
        s1 = M(f"[{NPAT}, {D_VIT}]", 26, INK).next_to(small, DOWN, buff=0.25)
        s2 = M(f"[{NTOK_G}, {D_MRG}]", 26, INK).next_to(bigs, DOWN, buff=0.25)
        ar = arrow(small.get_right() + RIGHT * 0.1, bigs.get_left() + LEFT * 0.1, color=INK2)
        grid = lab(f"网格 {GW} × {GH} → {MW} × {MH}：每组 {NPAT} → {NTOK_G} 个", 28, OC).move_to([0, -1.15, 0])
        self.sayq(f"网格从 {GW} × {GH} 变成 {MW} × {MH}：每组 {NPAT} 个变 {NTOK_G} 个，少了 4 倍。",
                  ([FadeIn(small), FadeIn(s1)], 0.5), ([GrowArrow(ar), *anims, FadeIn(s2)], 1.2),
                  ([FadeIn(grid, shift=UP * 0.1)], 0.5), extra=0.5)
        mlp = chip(f"MLP {D_MRG} → {D_LLM}", VC, size=26, h=0.7).move_to([3.9, 1.7, 0])
        out = M(f"[{NTOK_G}, {D_LLM}]", 28, OC).next_to(mlp, DOWN, buff=0.3)
        ar2 = arrow(bigs.get_right() + RIGHT * 0.1, mlp.get_left(), color=INK2)
        mdef = lab("MLP：几层线性层叠起来，中间加一点非线性", 26, INK).move_to([0, -1.9, 0])
        self.say(f"再过一个小 MLP，把 {D_MRG} 维压到 {D_LLM} 维，和文字 token 一样宽。",
                 GrowArrow(ar2), FadeIn(mlp), FadeIn(out), FadeIn(mdef), run_time=1.0, extra=0.8)
        self.wipe()
        one = card("一个视频 token 管", [("28 × 28 像素", INK), ("× 连续 2 帧（2 fps 下就是 1 秒）", INK)],
                   PURPLE, size=28, width=6.0).move_to([-3.0, 1.6, 0])
        self.say("所以一个视频 token 管 28 × 28 像素、连续 2 帧，也就是 1 秒画面里的一小块。",
                 FadeIn(one, shift=UP * 0.1), run_time=0.8, extra=0.5)
        tot = rows([(f"1 分钟：{NG} 组 × {NTOK_G} = {fmt_i(NV)} 个视频 token", OC),
                    (f"每秒 {VPS} 个", INK),
                    (f"不砍时约 108 万个 → 现在少了约 {round(TOK1_ALL / NV)} 倍", VC)], buff=0.3, size=28).move_to([-6.0, -0.9, 0], aligned_edge=LEFT)
        self.sayq(f"1 分钟：{NG} 组 × {NTOK_G} = {NV} 个视频 token，比不砍时少约 {round(TOK1_ALL / NV)} 倍。",
                  ([FadeIn(tot[:2], shift=UP * 0.1)], 0.7), ([FadeIn(tot[2], shift=UP * 0.1)], 0.5), extra=1.0)
        self.wipe()
        self.show_card("这一节的小结。", recap("2×2 合并：4 个相邻向量首尾相接，拼成 1 个",
                                          f"每组 {NPAT} → {NTOK_G} 个；MLP 把 {D_MRG} 维压到 {D_LLM} 维",
                                          f"1 分钟画面 = {fmt_i(NV)} 个视频 token").move_to([0, 0.4, 0]), extra=2.0)
        self.wipe()
        self.show_card("面试这样答视觉编码。", interview(
            f"3D patch：3 通道 × 2 帧 × 14 × 14 = {PDIM} 维，3D 卷积等价于线性层",
            f"ViT 只在组内做注意力；出来后 2×2 合并成 {D_MRG} 维，MLP 投到 {D_LLM}",
            f"一个 token 管 28 × 28 像素 × 2 帧；2 fps 时每秒 {VPS} 个").move_to([0, 0.4, 0]), extra=2.0)

    # ================================================================ 8
    def s_sound(self):
        self.section("声音变成数字：采样与分窗", "8")
        wv = wave_mob(-6.0, 6.0, 1.9, 0.55, n=900, seed=4)
        wl = lab("气压：一会儿高、一会儿低", 26, VC).move_to([-6.0, 2.8, 0], aligned_edge=LEFT)
        self.say("再看声音。声音是空气的振动：气压一会儿高、一会儿低。",
                 Create(wv), FadeIn(wl), run_time=1.2)
        sx0, sx1, sy, amp = -6.0, 0.0, -0.4, 0.85
        sw_ = sine_mob(sx0, sx1, sy, amp, 1.5, color=VC)
        nS = 19
        stems = VGroup()
        for i in range(nS):
            a = i / (nS - 1)
            x = sx0 + (sx1 - sx0) * a
            yv = sy + amp * math.sin(2 * np.pi * 1.5 * a)
            stems.add(VGroup(Line([x, sy, 0], [x, yv, 0], color=OC, stroke_width=2.5), Dot([x, yv, 0], radius=0.07, color=OC)))
        base = Line([sx0, sy, 0], [sx1, sy, 0], color=INK2, stroke_width=1.5)
        sdef = rows([("每隔一小段时间量一次", OC), ("记下的一个数 = 一个样本", OC)], buff=0.22, size=28).move_to([0.8, -0.1, 0], aligned_edge=LEFT)
        self.say("麦克风每隔一小段时间量一次气压，记成一个数，叫一个「样本」。",
                 Create(base), Create(sw_), LaggedStart(*[FadeIn(s) for s in stems], lag_ratio=0.05), FadeIn(sdef),
                 run_time=1.4, extra=0.5)
        self.wipe()
        rate = rows([("采样率 = 每秒量多少次", QC),
                     (f"Omni 统一用 16 kHz：每秒 {SR} 个样本", INK),
                     (f"1 毫秒 = {SR // 1000} 个样本", INK),
                     (f"1 分钟 = {SR} × {DUR} = {fmt_i(NSAMP)} 个样本", OC)], buff=0.32, size=28).move_to([-6.0, 1.4, 0], aligned_edge=LEFT)
        self.say(f"每秒量多少次叫采样率。Qwen2.5-Omni 统一用 16 kHz：每秒 {SR} 个样本。",
                 FadeIn(rate[0], shift=UP * 0.1), FadeIn(rate[1], shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.say(f"1 毫秒 {SR // 1000} 个样本；1 分钟就是 {fmt_i(NSAMP)} 个。",
                 FadeIn(rate[2], shift=UP * 0.1), FadeIn(rate[3], shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()
        fdef = rows([("频率 = 每秒振动几次，单位 Hz", QC),
                     ("200 Hz：每秒 200 次，一次 5 毫秒 = 80 个样本", INK),
                     (f"16 kHz 最高能记下 {SR // 2 // 1000} kHz 的声音（采样率的一半）", OC)], buff=0.32, size=28)
        fdef.move_to([-6.0, 0.0, 0], aligned_edge=LEFT)
        sn = sine_mob(-6.0, 0.0, 2.0, 0.5, 2, color=VC)
        per = DoubleArrow([-6.0, 1.25, 0], [-3.0, 1.25, 0], color=OC, buff=0, stroke_width=3, tip_length=0.15)
        pl = lab("一次振动：5 毫秒", 24, OC).next_to(per, RIGHT, buff=0.2)
        self.sayq("频率是每秒振动几次，单位 Hz。200 Hz 一次振动 5 毫秒，正好 80 个样本。",
                  ([Create(sn), FadeIn(fdef[0])], 0.8), ([GrowFromCenter(per), FadeIn(pl), FadeIn(fdef[1])], 0.7), extra=0.8)
        self.say(f"16 kHz 最高能记下 {SR // 2 // 1000} kHz 的声音，说话声的主要信息都在这以下。",
                 FadeIn(fdef[2], shift=UP * 0.1), run_time=0.7, extra=0.5)
        self.wipe()

        # ---- windows
        wv = wave_mob(-6.0, 6.0, 2.0, 0.5, n=900, seed=4)
        ms = 7.0 / 60
        wins = VGroup()
        for k in range(4):
            x = -6.0 + 10 * k * ms
            r = Rectangle(width=25 * ms, height=0.36, stroke_color=OC, stroke_width=2.5, fill_color=OC, fill_opacity=0.12)
            r.move_to([x + 25 * ms / 2, 1.15 - 0.46 * k, 0])
            wins.add(r)
        wtx = VGroup(*[lab(f"{10 * k}–{10 * k + 25} 毫秒", 22, INK).next_to(w, RIGHT, buff=0.15) for k, w in enumerate(wins)])
        self.say("单个样本看不出是什么音，要按小段分析：每段 25 毫秒 = 400 个样本，叫一个窗。",
                 Create(wv), FadeIn(wins[0]), FadeIn(wtx[0]), run_time=1.0, extra=0.5)
        wr = rows([("窗长 25 毫秒 = 400 个样本", INK), ("每次挪 10 毫秒 = 160 个样本", INK), ("相邻两窗重叠 15 毫秒", OC),
                   ("每秒 100 个窗，30 秒 3000 个", OC)], buff=0.22, size=26)
        wr[0].move_to([-6.0, -0.85, 0], aligned_edge=LEFT)
        wr[1].move_to([-6.0, -1.45, 0], aligned_edge=LEFT)
        wr[2].move_to([0.6, -0.85, 0], aligned_edge=LEFT)
        wr[3].move_to([0.6, -1.45, 0], aligned_edge=LEFT)
        self.sayq("窗每次往后挪 10 毫秒，也就是 160 个样本；相邻两窗重叠 15 毫秒。",
                  ([FadeIn(wr[0])], 0.3),
                  ([LaggedStart(*[FadeIn(w, shift=RIGHT * 0.1) for w in wins[1:]], lag_ratio=0.3), FadeIn(wtx[1:]),
                    FadeIn(wr[1:3], shift=UP * 0.1)], 1.2), extra=0.5)
        self.say(f"每 10 毫秒一个窗：1 秒 100 个窗，30 秒 {MEL30} 个。",
                 FadeIn(wr[3], shift=UP * 0.1), run_time=0.6, extra=0.5)
        self.wipe()

        # ---- spectrum of a toy window
        c0 = chip(f"一个窗：{WIN} 个样本", XC, size=26, mono=False, h=0.66)
        c1 = chip("FFT", QC, size=26, h=0.66)
        c2 = chip(f"{NBIN} 个频率格", OC, size=26, mono=False, h=0.66)
        flow = VGroup(c0, c1, c2).arrange(RIGHT, buff=0.9).move_to([0, 2.45, 0])
        fa = VGroup(arrow(c0.get_right(), c1.get_left()), arrow(c1.get_right(), c2.get_left()))
        sdf = lab("频谱：这一小段里，每个频率有多强", 26, INK).move_to([0, 1.6, 0])
        self.say(f"每个窗做一次 FFT，得到频谱：每个频率有多强。{WIN} 个样本变 {NBIN} 个频率格。",
                 FadeIn(c0), GrowArrow(fa[0]), FadeIn(c1), GrowArrow(fa[1]), FadeIn(c2), FadeIn(sdf), run_time=1.2, extra=0.5)
        bx0, by0, bw, bh = -5.6, -1.75, 0.42, 2.0
        mx = TOY_SPEC[:NSHOW].max()
        bars = VGroup()
        for k in range(NSHOW):
            hgt = max(0.03, bh * TOY_SPEC[k] / mx)
            bars.add(Rectangle(width=bw * 0.8, height=hgt, stroke_width=0, fill_color=OC if k in (5, 15) else QC,
                               fill_opacity=0.9).move_to([bx0 + k * bw, by0 + hgt / 2, 0]))
        axis = Line([bx0 - bw / 2, by0, 0], [bx0 + NSHOW * bw - bw / 2, by0, 0], color=INK2, stroke_width=2)
        tk = VGroup(*[M(f"{k}", 20, INK).move_to([bx0 + k * bw, by0 - 0.25, 0]) for k in (0, 5, 10, 15, 20)])
        p1 = lab("第 5 格 = 200 Hz", 24, OC).next_to(bars[5], UP, buff=0.12)
        p2 = lab("第 15 格 = 600 Hz", 24, OC).next_to(bars[15], UP, buff=0.12)
        gap = lab(f"格间距 {SR} ÷ {WIN} = {SR // WIN} Hz", 26, INK).move_to([2.0, 0.95, 0], aligned_edge=LEFT)
        gap2 = lab("第 k 格 = k × 40 Hz", 26, INK).next_to(gap, DOWN, buff=0.25, aligned_edge=LEFT)
        self.say(f"格子间距是 {SR} ÷ {WIN} = {SR // WIN} Hz：第 k 格就是 k × 40 Hz。",
                 Create(axis), FadeIn(tk), FadeIn(gap), FadeIn(gap2), run_time=0.8, extra=0.5)
        self.say("小例子：200 Hz 加 600 Hz 的声音，频谱在第 5 格和第 15 格各有一个尖峰。",
                 LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.03), FadeIn(p1), FadeIn(p2),
                 run_time=1.4, extra=1.0)
        self.wipe()
        self.show_card("这一节的小结。", recap("声音 = 气压的起伏；采样 = 每隔一会儿量一次",
                                          f"16 kHz：每秒 {SR} 个样本，1 分钟 {fmt_i(NSAMP)} 个",
                                          "每 10 毫秒取一个 25 毫秒的窗，每秒 100 个窗",
                                          f"FFT 把一个窗变成频谱：{NBIN} 个频率格").move_to([0, 0.4, 0]), extra=2.0)

    # ================================================================ 9
    def s_audio(self):
        self.section("mel 与音频编码器：每 40 毫秒一个 token", "9")
        AX0, AX1, AY = -6.0, 6.0, 1.3
        fax = Line([AX0, AY, 0], [AX1, AY, 0], color=INK2, stroke_width=2)
        ticks = VGroup(*[Line([AX0 + f / 8000 * 12, AY, 0], [AX0 + f / 8000 * 12, AY + 0.6, 0], color=VC, stroke_width=1.6)
                         for f in MEL_CEN])
        fl = VGroup(*[M(f"{k} kHz", 22, INK).move_to([AX0 + k / 8 * 12, AY - 0.32, 0]) for k in (0, 1, 2, 4, 6, 8)])
        band = lab(f"{NMEL} 个 mel 带的中心频率", 26, VC).move_to([AX0, AY + 1.05, 0], aligned_edge=LEFT)
        self.say("人耳分辨低频更细。mel 刻度照着人耳来：低频分得细，高频分得粗。",
                 Create(fax), FadeIn(fl), FadeIn(band), LaggedStart(*[FadeIn(t) for t in ticks], lag_ratio=0.01),
                 run_time=1.3, extra=0.5)
        cnts = VGroup(lab(f"0–1 kHz：{N_LO} 个带", 28, OC), lab(f"4–8 kHz：只有 {N_HI} 个", 28, OC)).arrange(RIGHT, buff=1.2)
        cnts.move_to([0, 0.05, 0])
        self.say(f"Omni 用 {NMEL} 个 mel 带：0–1 kHz 有 {N_LO} 个，4–8 kHz 只有 {N_HI} 个。",
                 FadeIn(cnts, shift=UP * 0.1), run_time=0.7, extra=0.8)
        chain = VGroup(chip(f"[{NBIN}] 频率格", QC, size=24, mono=False), chip(f"[{NMEL}] mel 带", VC, size=24, mono=False),
                       chip(f"[{NMEL}] 取对数", OC, size=24, mono=False)).arrange(RIGHT, buff=2.2).move_to([0, -0.85, 0])
        ars = VGroup(*[arrow(chain[i].get_right(), chain[i + 1].get_left(), color=INK2, buff=0.08) for i in range(2)])
        opl = VGroup(lab(f"{NMEL} 个滤波器汇总", 22, INK), lab("log", 22, INK))
        for o, a in zip(opl, ars):
            o.next_to(a, DOWN, buff=0.2)
        lg = lab("对数把差距压小：10 → 1，1000 → 3", 26, INK).move_to([0, -1.95, 0])
        self.sayq(f"再取对数，把很响和很轻的差距压小：每个窗最后变成 {NMEL} 个数。",
                  ([FadeIn(chain[0]), GrowArrow(ars[0]), FadeIn(opl[0]), FadeIn(chain[1])], 0.7),
                  ([GrowArrow(ars[1]), FadeIn(opl[1]), FadeIn(chain[2]), FadeIn(lg)], 0.7), extra=0.8)
        self.wipe()

        arr = colormap(LM.T[::-1])
        sp = img_mob(arr, h=3.9, w=7.6).move_to([-2.3, 0.35, 0])
        spf = SurroundingRectangle(sp, color=LINE, buff=0.0, stroke_width=2)
        spl = lab(f"2 秒的玩具声音：{NMEL} 个 mel 带 × 200 个窗", 24, INK).next_to(sp, UP, buff=0.15).align_to(sp, LEFT)
        lbl = VGroup(lab("元音", 22, INK).move_to(sp.get_corner(DL) + np.array([1.5, -0.3, 0])),
                     lab("咔哒", 22, INK).move_to(sp.get_corner(DL) + np.array([3.4, -0.3, 0])),
                     lab("上扬的哨音", 22, INK).move_to(sp.get_corner(DL) + np.array([5.3, -0.3, 0])))
        mm = rows([("横轴：时间（每秒 100 列）", INK), (f"纵轴：{NMEL} 个 mel 带", INK), ("颜色：亮 = 能量大", OC),
                   (f"30 秒 → [{MEL30}, {NMEL}]", OC)], buff=0.28, size=24).move_to([2.1, 0.5, 0], aligned_edge=LEFT)
        self.say(f"一窗一列排起来，就是 log-mel 图：横轴时间，纵轴 {NMEL} 个 mel 带。",
                 FadeIn(sp), Create(spf), FadeIn(spl), FadeIn(lbl), FadeIn(mm, shift=UP * 0.1), run_time=1.0, extra=1.5)
        self.wipe()

        # ---- encoder pipeline (vertical)
        ys = [2.4, 1.1, -0.2, -1.5]
        names = [f"[{MEL30}, {NMEL}]  30 秒的 mel", f"[{ENC30}, 1280]  编码器输出", f"[{TOK30}, 1280]  池化后", f"[{TOK30}, {D_LLM}]  音频 token"]
        cs_ = [XC, QC, VC, OC]
        blk = VGroup(*[chip(n, c, size=24, mono=False, h=0.62) for n, c in zip(names, cs_)])
        for b, y in zip(blk, ys):
            b.move_to([-4.3, y, 0], aligned_edge=LEFT)
        tms = VGroup(*[lab(t, 24, c).next_to(b, LEFT, buff=0.3) for t, c, b in
                       zip(["每 10 毫秒", "每 20 毫秒", "每 40 毫秒", "每 40 毫秒"], cs_, blk)])
        ops = ["两层卷积（第二层步长 2）+ 32 层 Transformer", "步长 2 的平均池化", "线性层投到 LLM 的宽度"]
        arw = VGroup(*[arrow([-3.4, ys[i] - 0.31, 0], [-3.4, ys[i + 1] + 0.31, 0], color=INK2, buff=0.06) for i in range(3)])
        opl = VGroup(*[lab(o, 24, INK).next_to(a, RIGHT, buff=0.3) for o, a in zip(ops, arw)])
        self.sayq(f"编码器来自 Whisper-large-v3：先两层卷积，第二层步长 2，{MEL30} 帧变 {ENC30} 帧。",
                  ([FadeIn(blk[0]), FadeIn(tms[0])], 0.6),
                  ([GrowArrow(arw[0]), FadeIn(opl[0]), FadeIn(blk[1]), FadeIn(tms[1])], 1.0), extra=0.8)
        self.say("再过 32 层 Transformer。然后相邻两个取平均，叫池化：1500 变 750，每个约 40 毫秒。",
                 GrowArrow(arw[1]), FadeIn(opl[1]), FadeIn(blk[2]), FadeIn(tms[2]), run_time=1.0, extra=0.5)
        rate = rows([(f"每秒 {APS} 个音频 token", OC), (f"1 分钟 = {NA} 个", OC)], buff=0.2, size=28).move_to([4.4, -1.5, 0])
        self.say(f"最后线性层投到 {D_LLM} 维：每秒 {APS} 个音频 token，1 分钟 {NA} 个。",
                 GrowArrow(arw[2]), FadeIn(opl[2]), FadeIn(blk[3]), FadeIn(tms[3]), FadeIn(rate), run_time=1.0, extra=0.8)
        self.wipe()
        bv = hbar(10.0, QC).move_to([-4.0, 1.6, 0], aligned_edge=LEFT)
        ba = hbar(10.0 * APS / VPS, VC).move_to([-4.0, 0.8, 0], aligned_edge=LEFT)
        lv = lab("画面", 26, QC).next_to(bv, LEFT, buff=0.25)
        la = lab("声音", 26, VC).next_to(ba, LEFT, buff=0.25)
        tv = lab(f"每秒 {VPS} 个", 24, BG, weight=BOLD).move_to(bv)
        ta = lab(f"每秒 {APS} 个", 26, VC).next_to(ba, RIGHT, buff=0.2)
        note = rows([("声音便宜得多", INK), ("但它和 fps、分辨率无关：降 fps 一个也省不下", RED)], buff=0.24, size=28).move_to([0, -0.7, 0])
        self.sayq(f"对比画面每秒 {VPS} 个，声音便宜得多；但它不随 fps 变，降 fps 省不下。",
                  ([FadeIn(lv), GrowFromEdge(bv, LEFT), FadeIn(tv), FadeIn(la), GrowFromEdge(ba, LEFT), FadeIn(ta)], 0.9),
                  ([FadeIn(note, shift=UP * 0.1)], 0.5), extra=0.8)
        self.wipe()
        mc = misc("加上音频，就是多给一份字幕", ["音频 token 是声音的特征，不是转写出来的文字",
                                         "语气、音乐、环境声、谁在说话都在里面"]).move_to([0, 0.4, 0])
        self.show_card("常见误解：音频 = 字幕。", mc, extra=1.5)
        self.wipe()
        self.show_card("这一节的小结。", recap(f"mel：按人耳把 {NBIN} 个频率格汇成 {NMEL} 个带，再取对数",
                                          "Whisper 编码器：卷积减半 + 32 层 Transformer",
                                          f"池化再减半：每 40 毫秒一个 token，每秒 {APS} 个").move_to([0, 0.4, 0]), extra=2.0)
        self.wipe()
        self.show_card("面试这样答音频通路。", interview(
            "16 kHz → 128 维 log-mel（25 毫秒窗、10 毫秒步）→ 每秒 100 帧",
            "Whisper 编码器卷积步长 2 → 每秒 50 个，再池化 → 每秒 25 个",
            f"1 分钟音频 {NA} 个 token，再投到 LLM 的 {D_LLM} 维").move_to([0, 0.4, 0]), extra=2.0)
        self.wipe()

        # ---- the bill and part 2
        c1 = chip(f"视频 token  {fmt_i(NV)}", QC, size=28, mono=False, h=0.75)
        c2 = chip(f"音频 token  {fmt_i(NA)}", VC, size=28, mono=False, h=0.75)
        c3 = chip(f"合计  {fmt_i(NAV)}", OC, size=28, mono=False, h=0.75)
        pl = M("+", 32, INK)
        eqm = M("=", 32, INK)
        bill = VGroup(c1, pl, c2, eqm, c3).arrange(RIGHT, buff=0.3).move_to([0, 1.75, 0])
        bl = lab(f"1 分钟视频（2 fps，{W2} × {H2}）", 26, INK).next_to(bill, UP, buff=0.25)
        self.say(f"这一集的总账：1 分钟视频 = {NV} 个视频 token + {NA} 个音频 token。",
                 FadeIn(bl), FadeIn(c1), FadeIn(pl), FadeIn(c2), FadeIn(eqm), FadeIn(c3), run_time=1.0, extra=0.8)
        nxt = card("下集讲", [("1. 这些 token 怎么按时间排成一队", INK), ("2. 每个 token 怎么编位置（时间、行、列）", INK),
                             ("3. 长视频怎么塞进 token 预算", INK), ("4. 模型怎么读完它们、说出回答", INK)],
                   QC, size=28, width=9.0).move_to([0, -0.8, 0])
        self.say("下集讲：它们怎么按时间排队、怎么编位置、怎么塞进预算、怎么变成回答。",
                 FadeIn(nxt, shift=UP * 0.15), run_time=0.8, extra=2.0)
