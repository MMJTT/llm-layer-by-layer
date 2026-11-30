import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math

if os.environ.get("OMNI2_DRAFT"):          # fast drafts: smaller frames, 15 fps
    config.pixel_width = 854
    config.pixel_height = 480
    config.frame_rate = 15

# ================================================================ numbers
# (a) published configs: Qwen2-VL / Qwen2.5-VL vision (patch 14, temporal patch 2, 2x2 merge), Whisper-style audio
#     front end (16 kHz, 10 ms hop, conv stride 2, pooling 2 -> 40 ms per token), TMRoPE (1 id = 40 ms, 2 s interleave
#     chunks, video first in each chunk), mrope_section [16, 24, 24], Qwen2.5-7B LLM (28 layers, 28 query heads,
#     4 KV heads, head_dim 128, hidden 3584, rope_theta 1e6), 32768 context, audio encoder block attention of 2 s.
# (b) computed here from those configs and the example clip / toy vectors.
# (c) illustrative choices: 448x252 frames, 2 fps, 20 text tokens before the video, toy 2-D RoPE with 30 degrees per
#     position, toy vectors for the word-order example, toy K/V values, toy pruning features.

# ---- clip and vision (reused from the first version)
DUR = 60
P, TP, MRG = 14, 2, 2
FAC = P * MRG
assert FAC == 28
H1, W1 = 728, 1288                      # 720p snapped to multiples of 28
TOK1 = (H1 // FAC) * (W1 // FAC)
assert TOK1 == 1196
FPS = 2
NF = DUR * FPS
NG = NF // TP
assert NF == 120 and NG == 60
W2, H2 = 448, 252
MW, MH = W2 // FAC, H2 // FAC
NTOK_G = MW * MH
assert (MW, MH, NTOK_G) == (16, 9, 144)
G_SPAN = TP / FPS
assert G_SPAN == 1.0
D_LLM = 3584
NV = NG * NTOK_G
VPS = NTOK_G * NG // DUR
assert NV == 8640 and VPS == 144 and NV == 60 * 144

# ---- audio (reused)
SR, HOP = 16000, 160
MEL30 = 30 * SR // HOP
ENC30 = MEL30 // 2
TOK30 = ENC30 // 2
APS = TOK30 // 30
NA = APS * DUR
assert MEL30 == 3000 and ENC30 == 1500 and TOK30 == 750 and APS == 25 and NA == 1500 and 1000 // APS == 40
assert NA == 60 * 25

# ---- interleaving (reused)
CH_S = 2
CH_V = CH_S * FPS // TP * NTOK_G
CH_A = CH_S * APS
CH = CH_V + CH_A
NCH = DUR // CH_S
NAV = NCH * CH
assert CH_V == 288 == 2 * 144 and CH_A == 50 == 2 * 25 and CH == 338 and NCH == 30 and NAV == 10140 == NV + NA
NAIVE_V30 = 30 * VPS
NAIVE_A30 = NV + 30 * APS
assert NAIVE_V30 == 4320 and NAIVE_A30 == 9390 and NAIVE_A30 - NAIVE_V30 == 5070
CH30 = 30 // CH_S
assert CH30 == 15 and CH30 + 1 == 16

# ---- why positions: toy word vectors (q = k = x, illustrative)
VEC = {"猫": (1, 2), "追": (0, 1), "狗": (2, 1)}


def idot(a, b):
    return sum(x * y for x, y in zip(a, b))


assert idot(VEC["猫"], VEC["追"]) == 2 and idot(VEC["猫"], VEC["狗"]) == 4 and idot(VEC["追"], VEC["狗"]) == 1
assert 1 * 2 + 2 * 1 == 4

# ---- RoPE toy: 2-D vectors, 30 degrees per position
TH = 30


def rot(deg, v=(1.0, 0.0)):
    a = math.radians(deg)
    return (v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a))


def f2(x):
    s = f"{x:.2f}"
    return "0.00" if s == "-0.00" else s


def v2(v):
    return f"({f2(v[0])}, {f2(v[1])})"


Q1, K3 = rot(1 * TH), rot(3 * TH)
Q4, K6 = rot(4 * TH), rot(6 * TH)
assert v2(Q1) == "(0.87, 0.50)" and v2(K3) == "(0.00, 1.00)"
assert v2(Q4) == "(-0.50, 0.87)" and v2(K6) == "(-1.00, 0.00)"
DOT1 = Q1[0] * K3[0] + Q1[1] * K3[1]
DOT2 = Q4[0] * K6[0] + Q4[1] * K6[1]
assert f2(DOT1) == "0.50" and f2(DOT2) == "0.50" and f2(math.cos(math.radians(60))) == "0.50"
assert f2(0.87 * 0.00 + 0.50 * 1.00) == "0.50" and f2((-0.50) * (-1.00) + 0.87 * 0.00) == "0.50"
assert (3 - 1) * TH == 60 and (6 - 4) * TH == 60

# ---- RoPE in the real model: 128 dims per head = 64 pairs, base 1e6 (Qwen2.5-7B)
HD = 128
NPAIR = HD // 2
BASE = 1e6
THETA = [BASE ** (-2 * i / HD) for i in range(NPAIR)]
DEG = [math.degrees(t) for t in THETA]
assert NPAIR == 64 and [round(d) for d in DEG[:3]] == [57, 46, 37]
PERIOD_LAST = 2 * math.pi / THETA[-1]
assert round(PERIOD_LAST / 1e4) == 506

# ---- M-RoPE
MROPE = [16, 24, 24]
assert sum(MROPE) == NPAIR and sum(MROPE) * 2 == HD
TG_R, TG_C = 3, 4                           # toy 3 x 4 picture numbered in 1-D
assert 1 * TG_C + 1 == 5 and 1 * TG_C + 2 - 5 == 1 and 5 - (0 * TG_C + 1) == 4 and TG_R * TG_C - 1 == 11

# ---- positions (TMRoPE, reused)
ST = 20
ID_PER_S = 1000 // 40
assert ID_PER_S == 25


def vid_id(g, r, c, span=G_SPAN):
    return (ST + int(round(g * span * ID_PER_S)), ST + r, ST + c)


def aud_id(k):
    return (ST + k,) * 3


assert (ST, ST + 2, ST + 5) == (20, 22, 25)
assert [ST + g for g in range(3)] == [20, 21, 22]
assert vid_id(0, 0, 0) == (20, 20, 20) and vid_id(0, MH - 1, MW - 1) == (20, 28, 35)
assert vid_id(1, 0, 0) == (45, 20, 20) and vid_id(2, 0, 0)[0] == 70 and vid_id(3, 0, 0)[0] == 95
assert aud_id(0) == (20, 20, 20) and aud_id(25) == (45, 45, 45) and aud_id(49) == (69, 69, 69) and 49 * 40 == 1960
assert aud_id(50)[0] == 70 and aud_id(99)[0] == 119
assert vid_id(1, 0, 0, span=2.0)[0] == 70 and vid_id(2, 0, 0, span=2.0)[0] == 120
MAX_ID = max(aud_id(NA - 1)[0], vid_id(NG - 1, MH - 1, MW - 1)[0])
TXT0 = MAX_ID + 1
assert aud_id(NA - 1)[0] == 1519 and vid_id(NG - 1, 0, 0)[0] == 1495 and TXT0 == 1520
ONE_V1 = ST + NTOK_G
ONE_A25 = ST + CH_V + 25
assert ONE_V1 == 164 and ONE_A25 == 333 and ONE_A25 - ONE_V1 == 169
ONE_V1b = ST + TOK1
ONE_A25b = ST + 2 * TOK1 + 25
assert 2 * TOK1 == 2392 and ONE_V1b == 1216 and ONE_A25b == 2437 and ONE_A25b - ONE_V1b == 1221

# ---- KV cache
NL, NQH, NKVH = 28, 28, 4
N_KV = 2 * NL * NKVH * HD
B_KV = N_KV * 2
assert N_KV == 28672 and B_KV == 57344 and B_KV // 1024 == 56 and B_KV % 1024 == 0
B_MHA = 2 * NL * NQH * HD * 2
assert B_MHA // 1024 == 392 and B_MHA // B_KV == 7 and NQH // NKVH == 7
KV1 = NAV * B_KV / 2 ** 20
assert round(KV1) == 555
KV1_MHA = NAV * B_MHA / 2 ** 30
assert f"{KV1_MHA:.1f}" == "3.8"
TOY_T, TOY_D = 3, 4
assert 2 * TOY_T * TOY_D == 24 and 2 * (TOY_T + 1) * TOY_D == 32 and TOY_T * TOY_D == 12
_rk = np.random.default_rng(3)
TOY_K = np.round(_rk.uniform(-0.9, 0.9, (TOY_T + 1, TOY_D)), 1)
TOY_V = np.round(_rk.uniform(-0.9, 0.9, (TOY_T + 1, TOY_D)), 1)
TOY_K[TOY_K == 0] = 0.1
TOY_V[TOY_V == 0] = 0.1

# ---- budget (reused)
CTX = 32768
D10 = 600


def budget(fps, w, h, dur=D10):
    per_group = (w // FAC) * (h // FAC)
    v = dur * fps // TP * per_group
    return int(v), dur * APS


BUD = [(2, 448, 252), (1, 448, 252), (0.5, 448, 252), (0.5, 336, 196)]
BV = [budget(*b) for b in BUD]
assert BV == [(86400, 15000), (43200, 15000), (21600, 15000), (12600, 15000)]
BT = [v + a for v, a in BV]
assert BT == [101400, 58200, 36600, 27600] and BT[3] < CTX < BT[2]
assert (336 // FAC) * (196 // FAC) == 84 and (336 // FAC, 196 // FAC) == (12, 7)
KV10 = BT[0] * B_KV / 2 ** 30
assert f"{KV10:.1f}" == "5.4" and f"{BT[0] / CTX:.1f}" == "3.1"
TPS = VPS + APS
assert TPS == 169 and round(CTX / TPS) == 194 and 60 * (144 + 25) == NAV

# ---- toy token pruning (reused): 4 groups x (3 x 4) tokens, static background, one object moving right
_rng = np.random.default_rng(7)
PR_R, PR_C, PR_G, PR_D = 3, 4, 4, 8
_base = _rng.normal(size=(PR_R, PR_C, PR_D))
_obj = _rng.normal(size=PR_D) * 1.2
FEAT = np.stack([_base + _rng.normal(0, 0.04, _base.shape) for _ in range(PR_G)])
for g in range(PR_G):
    FEAT[g, 1, g] = _obj + _rng.normal(0, 0.04, PR_D)


def _cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


COS = np.ones((PR_G, PR_R, PR_C)) * np.nan
KEEP = np.ones((PR_G, PR_R, PR_C), bool)
for g in range(1, PR_G):
    for r in range(PR_R):
        for c in range(PR_C):
            COS[g, r, c] = _cos(FEAT[g, r, c], FEAT[g - 1, r, c])
            KEEP[g, r, c] = COS[g, r, c] < 0.95
MOVED = np.zeros_like(KEEP)
for g in range(1, PR_G):
    MOVED[g, 1, g] = MOVED[g, 1, g - 1] = True
assert (KEEP[1:] == MOVED[1:]).all() and KEEP.sum() == 18 and KEEP.size == 48 == PR_G * PR_R * PR_C
BG_MIN = np.nanmin(np.where(MOVED[1:], np.nan, COS[1:]))
MV_MAX = np.nanmax(np.where(MOVED[1:], COS[1:], np.nan))
assert BG_MIN > 0.99 and MV_MAX < 0.6
assert f"{(1 - 18 / 48) * 100:.1f}" == "62.5"
BG_MIN_S, MV_MAX_S = f"{math.floor(BG_MIN * 1000) / 1000:.3f}", f"{MV_MAX:.2f}"

# ---- streaming: audio encoder block attention (2 s blocks at 50 positions per second)
BLK = ENC30 // 15
FULL_PAIRS = ENC30 * ENC30
BLK_PAIRS = 15 * BLK * BLK
assert BLK == 100 and FULL_PAIRS == 2250000 and BLK_PAIRS == 150000 and FULL_PAIRS // BLK_PAIRS == 15
assert 30 // CH_S == 15


# ================================================================ drawing helpers
def lab(text, size=24, color=INK, **kw):
    return T(text, size=size, color=color, **kw)


def chip(text, color=QC, size=22, mono=True, pad=0.22, h=0.56, fo=0.16):
    t = (M if mono else T)(text, size, INK)
    r = RoundedRectangle(corner_radius=0.08, width=t.width + 2 * pad, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    t.move_to(r)
    return VGroup(r, t)


def mbox(label, w, h, color, size=24, fill=0.18, mono=False, tcolor=INK):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fill)
    t = (M if mono else T)(label, size=size, color=tcolor)
    assert t.width <= w * 0.94, label
    return VGroup(r, t.move_to(r))


def hbar(w, color, h=0.42, op=0.85):
    return Rectangle(width=max(0.04, w), height=h, stroke_width=0, fill_color=color, fill_opacity=op)


def card(head, lines, color, size=26, width=12.0):
    h = T(head, size=26, color=color, weight=BOLD)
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
    return card("面试这样答", [(l, INK) for l in lines], OC)


def summary(*lines):
    return card("小结", [(l, INK) for l in lines], QC)


def rows(items, buff=0.24, size=26):
    return VGroup(*[lab(t, size, c) for t, c in items]).arrange(DOWN, aligned_edge=LEFT, buff=buff)


def frame_mob(w, h, frac, stroke=LINE):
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


def grid_lines(x0, y0, w, h, nx, ny, color=WHITE, sw=0.8, op=0.5):
    g = VGroup()
    for i in range(nx + 1):
        g.add(Line([x0 + i * w / nx, y0, 0], [x0 + i * w / nx, y0 - h, 0], stroke_width=sw, color=color, stroke_opacity=op))
    for j in range(ny + 1):
        g.add(Line([x0, y0 - j * h / ny, 0], [x0 + w, y0 - j * h / ny, 0], stroke_width=sw, color=color, stroke_opacity=op))
    return g


def fmt_i(n):
    return f"{n:,}"


def tok_row(n, x0, y, w=0.62, gap=0.08, color=XC, nums=True, start=0):
    sq = VGroup(*[RoundedRectangle(corner_radius=0.06, width=w, height=w, stroke_color=color, stroke_width=2,
                                   fill_color=color, fill_opacity=0.2) for _ in range(n)]).arrange(RIGHT, buff=gap)
    sq.move_to([x0, y, 0], aligned_edge=LEFT)
    nm = VGroup(*[M(str(start + i), 22, INK).next_to(s, DOWN, buff=0.1) for i, s in enumerate(sq)]) if nums else VGroup()
    return sq, nm


class Omni2Video(Explainer):
    VIDEO_NAME = "omni2"

    # ---------------- layout self-check (prints to stderr; QA still looks at frames)
    def _check(self):
        keep = {self.sec, self.cap}
        mobs = [m for m in self.mobjects if m not in keep]
        txt = self.caps[-1][2][:22] if self.caps else "?"
        for m in mobs:
            l, r = m.get_left()[0], m.get_right()[0]
            b, t = m.get_bottom()[1], m.get_top()[1]
            if l < -6.7 or r > 6.7 or b < -2.62 or t > 3.08:
                print(f"[BOUNDS] {txt} :: {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]", file=sys.stderr)
        texts = [x for m in mobs for x in m.get_family() if isinstance(x, Text)]
        for x in texts:
            if x.font_size < 21.5:
                print(f"[SMALL] {txt} :: '{x.text[:20]}' size {x.font_size:.1f}", file=sys.stderr)
        boxes = [(x, x.get_left()[0], x.get_right()[0], x.get_bottom()[1], x.get_top()[1]) for x in texts]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b_ = boxes[i], boxes[j]
                ix = min(a[2], b_[2]) - max(a[1], b_[1])
                iy = min(a[4], b_[4]) - max(a[3], b_[3])
                if ix > 0.03 and iy > 0.03:
                    print(f"[OVERLAP] {txt} :: '{a[0].text[:16]}' x '{b_[0].text[:16]}'", file=sys.stderr)
        # header zone (top-left)
        if self.sec is not None:
            hx, hy = self.sec.get_right()[0] + 0.1, self.sec.get_bottom()[1] - 0.05
            for m in mobs:
                if m.get_left()[0] < hx and m.get_top()[1] > hy:
                    print(f"[HEADER] {txt} :: {type(m).__name__} top {m.get_top()[1]:.2f}", file=sys.stderr)

    def say(self, text, *anims, **kw):
        if "extra" in kw:
            kw["extra"] = round(kw["extra"] * 0.7, 2)
        super().say(text, *anims, **kw)
        self._check()

    def sayq(self, text, first, *rest, extra=0.0):
        """One caption, several animation phases in sequence."""
        t0 = self.renderer.time
        anims, rt = first
        Explainer.say(self, text, *anims, run_time=rt, hold=0.01)
        for anims, rt in rest:
            self.play_more(*anims, run_time=rt)
        left = reading_time(text) + extra * 0.7 - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        s0, e0, txt = self.caps[-1]
        self.caps[-1] = (s0, self.renderer.time, txt)
        self._check()

    def show_card(self, text, cd, extra=0.5):
        n = sum(len(x.text) for x in cd.get_family() if isinstance(x, Text))
        hold = max(reading_time(text), 1.0 + n / 11.0) + extra
        self.say(text, FadeIn(cd, shift=UP * 0.15), run_time=0.8, hold=hold)

    def construct(self):
        only = os.environ.get("OMNI2_ONLY")         # draft helper: OMNI2_ONLY=1,3,end renders only those parts
        pick = set(only.split(",")) if only else None
        if pick is None or "title" in pick:
            self.title_card("Omni 模型怎么看懂视频（下）：按时间排队、位置编码和回答",
                            "上集回顾 · 每 2 秒一块 · RoPE → M-RoPE → TMRoPE · KV cache · Thinker–Talker")
        secs = [self.s_recap, self.s_interleave, self.s_why_pos, self.s_rope, self.s_mrope, self.s_tmrope,
                self.s_kv, self.s_budget, self.s_gen]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "每 2 秒一块，块内先视频后音频：一块 338 个，1 分钟 10140 个",
            "注意力本身不分先后，所以每个 token 都要带位置",
            "RoPE 按位置把向量转个角度：点积只看两者隔了几位",
            "M-RoPE 给 (t, h, w) 三个编号；TMRoPE 的 t 每 40 毫秒加 1",
            "KV cache 每个 token 56 KiB：1 分钟约 555 MiB，靠 fps 和分辨率控预算",
            "Thinker 读完写字，Talker 接着说话；2 秒分块让它边收边答",
        ])

    # ================================================================ 1
    def s_recap(self):
        self.section("上集回顾：一段视频变成多少 token", "1")
        frames = VGroup(*[frame_mob(1.4, 0.79, i / 7) for i in range(8)]).arrange(RIGHT, buff=0.12).move_to([0, 1.75, 0])
        fl = lab("画面：一帧一帧的图片", 24, QC).next_to(frames, UP, buff=0.18).align_to(frames, LEFT)
        wv = wave_mob(-6.0, 6.0, -1.0, 0.45)
        wl = lab("声音：一条波形", 24, VC).move_to([-6.0, -0.2, 0], aligned_edge=LEFT)
        self.say("上集讲到：一段视频，对模型来说是一串画面加一条音轨。",
                 LaggedStart(*[FadeIn(f) for f in frames], lag_ratio=0.12), FadeIn(fl), Create(wv), FadeIn(wl),
                 run_time=1.6)
        grp, gl = VGroup(), VGroup()
        for g in range(4):
            r = SurroundingRectangle(VGroup(frames[2 * g], frames[2 * g + 1]), color=OC, buff=0.05, stroke_width=3)
            grp.add(r)
            gl.add(lab(f"第 {g} 组：{g}–{g + 1} 秒", 22, OC).next_to(r, DOWN, buff=0.12))
        self.say(f"画面每秒抽 {FPS} 帧，缩到 {W2}×{H2}；相邻两帧并成一组，一组正好 1 秒。",
                 *[Create(r) for r in grp], FadeIn(gl), run_time=1.0, extra=0.5)
        self.wipe()

        fw, fh = 6.0, 6.0 * H2 / W2
        fr = frame_mob(fw, fh, 0.4).move_to([-3.4, 0.8, 0])
        x0, y0 = fr[0].get_left()[0], fr[0].get_top()[1]
        gl = grid_lines(x0, y0, fw, fh, MW, MH, sw=1.0, op=0.75)
        t1 = lab(f"每组：{MW} × {MH} = {NTOK_G} 个 token", 26, OC).move_to([0.3, 2.3, 0], aligned_edge=LEFT)
        t2 = lab("一个小方块 → 一个 token", 24, INK).next_to(t1, DOWN, buff=0.25, aligned_edge=LEFT)
        self.say(f"每组切成 {MW} × {MH} = {NTOK_G} 个小方块，每个方块变成一个 token。",
                 FadeIn(fr), Create(gl), FadeIn(t1), FadeIn(t2), run_time=1.2, extra=0.3)
        cw_, ch_ = fw / MW, fh / MH
        hc = Rectangle(width=cw_, height=ch_, stroke_color=OC, stroke_width=4, fill_color=OC, fill_opacity=0.35)
        hc.move_to([x0 + 5.5 * cw_, y0 - 2.5 * ch_, 0])
        vals = np.round(np.random.default_rng(5).uniform(-0.95, 0.95, 5), 2)
        cells = [cell(f"{v:.2f}", w=0.92, h=0.52, size=22) for v in vals[:4]] + [M("…", 26, INK)] + [cell(f"{vals[4]:.2f}", w=0.92, h=0.52, size=22)]
        vec = VGroup(*cells).arrange(RIGHT, buff=0.08).move_to([0.3, 0.55, 0], aligned_edge=LEFT)
        br = VGroup(M("[", 40, OC).next_to(vec, LEFT, buff=0.06), M("]", 40, OC).next_to(vec, RIGHT, buff=0.06))
        vl = lab(f"一共 {D_LLM} 个数：{D_LLM} 维的向量", 24, OC).next_to(vec, DOWN, buff=0.3).align_to(vec, LEFT)
        ar = arrow(hc.get_right(), vec.get_left() + LEFT * 0.15, color=OC)
        self.say(f"token 其实是一串数，叫向量；这里每串 {D_LLM} 个数，叫 {D_LLM} 维。",
                 Create(hc), GrowArrow(ar), FadeIn(vec), FadeIn(br), FadeIn(vl), run_time=1.2, extra=0.8)
        self.wipe()

        wv = wave_mob(-6.0, 6.0, 1.75, 0.5, seed=4)
        wl = lab("1 秒声音", 24, VC).move_to([-6.0, 2.65, 0], aligned_edge=LEFT)
        segw = 12.0 / APS
        boxes = VGroup(*[Rectangle(width=segw * 0.86, height=0.5, stroke_width=0, fill_color=VC, fill_opacity=0.75)
                         .move_to([-6.0 + (i + 0.5) * segw, 0.6, 0]) for i in range(APS)])
        ticks = VGroup(*[DashedLine([-6.0 + i * segw, 1.15, 0], [-6.0 + i * segw, 2.35, 0], color=VC, stroke_width=1.2,
                                    dash_length=0.06) for i in range(APS + 1)])
        bl = lab(f"{APS} 个音频 token，每个管 40 毫秒，也是 {D_LLM} 维", 24, VC).move_to([0, -0.15, 0])
        self.say(f"声音每 40 毫秒变成一个 token：1 秒 {APS} 个，也是 {D_LLM} 维。",
                 Create(wv), FadeIn(wl), FadeIn(ticks), LaggedStart(*[FadeIn(b) for b in boxes], lag_ratio=0.04),
                 FadeIn(bl), run_time=1.4, extra=0.3)
        self.wipe()
        self.show_card(f"上集的账：1 分钟 {NV} 个视频 token、{NA} 个音频 token。", summary(
            f"视频：每秒 {VPS} 个 token，1 分钟 60 × {VPS} = {NV} 个",
            f"音频：每秒 {APS} 个 token，1 分钟 60 × {APS} = {NA} 个",
            f"每个 token 都是一个 {D_LLM} 维的向量"), extra=0.5)
        self.wipe()
        road = VGroup(*[mbox(t, 5.6, 0.95, c, size=26) for t, c in
                        [("1  怎么排成一条队", QC), ("2  怎么标位置", KC), ("3  内存怎么算", VC), ("4  怎么回答", SC)]])
        road.arrange_in_grid(2, 2, buff=(0.5, 0.45)).move_to([0, 0.5, 0])
        self.say("这一集讲：怎么排队、怎么标位置、内存怎么算、怎么回答。",
                 LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in road], lag_ratio=0.25), run_time=1.4, extra=0.5)

    # ================================================================ 2
    def s_interleave(self):
        self.section("按时间排队：每 2 秒一块", "2")
        c1 = chip(f"视频 token  {fmt_i(NV)}", QC, size=26, mono=False, h=0.7)
        c2 = chip(f"音频 token  {fmt_i(NA)}", VC, size=26, mono=False, h=0.7)
        VGroup(c1, c2).arrange(RIGHT, buff=1.0).move_to([0, 0.0, 0])
        qm = lab("怎么排进这一条队？", 26, INK).move_to([0, -1.0, 0])
        sq, nm = tok_row(14, -5.9, 2.2)
        rd = arrow([-5.9, 1.35, 0], [3.0, 1.35, 0], color=OC)
        rdl = lab("从左往右读", 24, OC).next_to(rd, RIGHT, buff=0.2)
        self.say(f"LLM 只能从左往右读一条队，叫序列。{NV} 个视频、{NA} 个音频 token 怎么排？",
                 FadeIn(sq), FadeIn(nm), GrowArrow(rd), FadeIn(rdl), FadeIn(c1), FadeIn(c2), FadeIn(qm), run_time=1.0, extra=0.5)
        self.wipe()

        W, X0 = 12.4, -6.2
        wv = W * NV / NAV
        bv = Rectangle(width=wv, height=0.6, stroke_width=0, fill_color=QC, fill_opacity=0.8).move_to([X0, 2.1, 0], aligned_edge=LEFT)
        ba = Rectangle(width=W - wv, height=0.6, stroke_width=0, fill_color=VC, fill_opacity=0.8).next_to(bv, RIGHT, buff=0)
        tv = lab("全部视频（0–60 秒）", 24, BG, weight=BOLD)
        tv.move_to(bv.get_left() + RIGHT * (tv.width / 2 + 0.3))
        ta = lab("全部音频", 24, VC).next_to(ba, UP, buff=0.12)
        self.say("最简单：全部视频放前面，全部音频接在后面。",
                 FadeIn(bv), FadeIn(ba), FadeIn(tv), FadeIn(ta), run_time=0.8, extra=0.3)
        xa = X0 + W * NAIVE_V30 / NAV
        xb = X0 + W * NAIVE_A30 / NAV
        ma = Line([xa, 1.7, 0], [xa, 2.45, 0], color=YELLOW, stroke_width=5)
        mb = Line([xb, 1.7, 0], [xb, 2.45, 0], color=YELLOW, stroke_width=5)
        la_ = lab(f"第 30 秒的画面：30 × {VPS} = {NAIVE_V30}", 24, YELLOW).move_to([xa, 1.3, 0])
        lb_ = lab(f"第 30 秒的声音：{NV} + 30 × {APS} = {NAIVE_A30}", 24, YELLOW)
        lb_.move_to([6.4, 0.7, 0], aligned_edge=RIGHT)
        gap = lab(f"同一时刻，隔了 {NAIVE_A30 - NAIVE_V30} 个位置", 26, RED).move_to([0, -0.1, 0])
        self.sayq(f"可第 30 秒的画面排第 {NAIVE_V30} 位，声音排第 {NAIVE_A30} 位，隔了 {NAIVE_A30 - NAIVE_V30} 个。",
                  ([Create(ma), FadeIn(la_), Create(mb), FadeIn(lb_)], 0.9), ([FadeIn(gap, shift=UP * 0.1)], 0.5), extra=1.0)
        p1 = lab("问题一：同一时刻的画和声离得太远，很难对上", 24, INK).move_to([-6.2, -0.9, 0], aligned_edge=LEFT)
        p2 = lab("问题二：得等视频全部读完，才轮到声音", 24, INK).move_to([-6.2, -1.6, 0], aligned_edge=LEFT)
        self.say("问题一：同一时刻的画面和声音隔了几千个位置，很难对上。",
                 FadeIn(p1, shift=UP * 0.1), run_time=0.7, extra=0.5)
        self.say("问题二：直播时得等视频全部进完才轮到声音，没法边播边读。",
                 FadeIn(p2, shift=UP * 0.1), run_time=0.7, extra=0.5)
        self.wipe()

        cw = 10.2 / NCH
        over = VGroup()
        for k in range(NCH):
            v = Rectangle(width=cw * CH_V / CH, height=0.55, stroke_width=0, fill_color=QC, fill_opacity=0.85)
            a = Rectangle(width=cw * CH_A / CH, height=0.55, stroke_width=0, fill_color=VC, fill_opacity=0.95)
            over.add(VGroup(v, a).arrange(RIGHT, buff=0))
        over.arrange(RIGHT, buff=0.02).move_to([0, 2.35, 0])
        ew = 5.7
        exp = VGroup()
        for k in range(2):
            g1 = mbox(f"画面 {2 * k}–{2 * k + 1} 秒", ew * NTOK_G / CH, 0.7, QC, size=22, fill=0.3)
            g2 = mbox(f"画面 {2 * k + 1}–{2 * k + 2} 秒", ew * NTOK_G / CH, 0.7, QC, size=22, fill=0.3)
            a = mbox("声音", ew * CH_A / CH, 0.7, VC, size=22, fill=0.45)
            exp.add(VGroup(g1, g2, a).arrange(RIGHT, buff=0.03))
        exp.arrange(RIGHT, buff=0.14).move_to([0, 0.75, 0])
        cnt = VGroup()
        for k in range(2):
            for j, (n_, col) in enumerate([(NTOK_G, QC), (NTOK_G, QC), (CH_A, VC)]):
                cnt.add(M(str(n_), 22, col).next_to(exp[k][j], DOWN, buff=0.1))
        bl = VGroup(*[lab(f"第 {k + 1} 块：{2 * k}–{2 * k + 2} 秒", 24, OC).next_to(exp[k], UP, buff=0.14) for k in range(2)])
        zr = SurroundingRectangle(VGroup(over[0], over[1]), color=OC, buff=0.05, stroke_width=2.5)
        zl = VGroup(DashedLine(zr.get_corner(DL), exp.get_corner(UL) + UP * 0.6, color=OC, stroke_width=1.5),
                    DashedLine(zr.get_corner(DR), exp.get_corner(UR) + UP * 0.6, color=OC, stroke_width=1.5))
        self.sayq("解决：按真实时间每 2 秒切一块，块内先放视频、再放音频。",
                  ([FadeIn(over, lag_ratio=0.02)], 1.0), ([Create(zr), Create(zl), FadeIn(exp), FadeIn(bl)], 0.9), extra=0.8)
        f = rows([(f"一块：2 组画面 × {NTOK_G} = {CH_V}，加 2 秒声音 2 × {APS} = {CH_A}，共 {CH} 个", INK),
                  (f"{NCH} 块 × {CH} = {fmt_i(NAV)} = {NV} + {NA}，一个没少", OC)], buff=0.26).move_to([0, -1.2, 0])
        self.say(f"一块：2 × {NTOK_G} = {CH_V} 个视频，加 2 × {APS} = {CH_A} 个音频，共 {CH} 个。",
                 FadeIn(cnt), FadeIn(f[0], shift=UP * 0.1), run_time=0.8, extra=1.0)
        self.say(f"60 秒共 {NCH} 块：{NCH} × {CH} = {NAV} 个，总数没变，只换了顺序。",
                 FadeIn(f[1], shift=UP * 0.1), run_time=0.7, extra=0.8)
        self.wipe(keep=[over])

        st = VGroup(chip("<|vision_bos|>", XC, size=22), chip("<|audio_bos|>", XC, size=22)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        en = VGroup(chip("<|audio_eos|>", XC, size=22), chip("<|vision_eos|>", XC, size=22)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        mid = chip(f"{NCH} 块音视频", QC, size=24, mono=False, h=0.7)
        q = chip("问题文字", PURPLE, size=24, mono=False, h=0.7)
        line2 = VGroup(st, mid, en, q).arrange(RIGHT, buff=0.35).move_to([0, 1.05, 0])
        assert line2.width < 12.8
        tag = lab("开始标记 + 30 块 + 结束标记 + 文字问题", 24, INK).move_to([0, 0.05, 0])
        self.say("前后各加两个特殊标记：不是内容，只告诉模型从哪开始、到哪结束。",
                 FadeIn(st, shift=RIGHT * 0.1), FadeIn(mid), FadeIn(en, shift=LEFT * 0.1), FadeIn(q), FadeIn(tag), run_time=1.0, extra=0.5)
        hl = SurroundingRectangle(over[CH30], color=YELLOW, buff=0.06, stroke_width=3)
        hll = lab(f"第 30 秒：30 ÷ 2 + 1 = 第 {CH30 + 1} 块", 24, YELLOW).move_to([0, -0.65, 0])
        near = lab(f"同一时刻的画面和声音，相距不到 {CH} 个位置", 24, VC).move_to([0, -1.3, 0])
        self.sayq(f"第 30 秒落在第 {CH30 + 1} 块：画面和声音相距不到 {CH} 个位置。",
                  ([Create(hl), FadeIn(hll)], 0.7), ([FadeIn(near, shift=UP * 0.1)], 0.5), extra=0.8)
        qq = lab("问题放最后：读到问题时，音视频全都读过了", 24, PURPLE).move_to([0, -1.95, 0])
        self.say("问题放在最后：读到问题时，音视频都已经读过、存好了。",
                 FadeIn(qq, shift=UP * 0.1), Indicate(q, color=PURPLE, scale_factor=1.05), run_time=0.9, extra=0.5)
        self.wipe()
        self.show_card("小结：怎么排队。", summary(
            "不能视频全放前面：同一时刻的画和声会隔几千个位置",
            f"每 2 秒一块，块内先视频后音频：{CH_V} + {CH_A} = {CH} 个",
            f"1 分钟 {NCH} 块 = {fmt_i(NAV)} 个；前后加标记，问题放最后"))

    # ================================================================ 3
    def s_why_pos(self):
        self.section("为什么要位置编码", "3")

        def sent(words, x):
            g = VGroup(*[mbox(w, 0.85, 0.75, c, size=30) for w, c in zip(words, [QC, OC, VC] if words[0] == "猫" else [VC, OC, QC])])
            return g.arrange(RIGHT, buff=0.15).move_to([x, 2.15, 0])
        sa, sb = sent(["猫", "追", "狗"], -3.4), sent(["狗", "追", "猫"], 3.4)
        la = lab("句子 A", 24, INK).next_to(sa, LEFT, buff=0.3)
        lb = lab("句子 B", 24, INK).next_to(sb, LEFT, buff=0.3)
        self.say("排好了队，模型自己知道谁在前、谁在后吗？看两句话。",
                 FadeIn(sa), FadeIn(sb), FadeIn(la), FadeIn(lb), run_time=0.9, extra=0.3)
        att = lab("注意力：每个 token 和别的 token 比一比有多像，越像越关注", 24, INK).move_to([0, 1.2, 0])
        self.say("注意力：每个 token 和别的 token 比有多像，越像越关注。",
                 FadeIn(att, shift=UP * 0.1), run_time=0.7, extra=0.3)
        vecs = lab("猫 = (1, 2)     追 = (0, 1)     狗 = (2, 1)", 26, INK).move_to([0, 1.2, 0])
        dl = lab("猫 · 狗 = 1×2 + 2×1 = 4", 26, OC).move_to([0, 0.5, 0])
        self.say("“有多像”用点积算：对应相乘再相加，猫 · 狗 = 1×2 + 2×1 = 4。",
                 FadeOut(att), FadeIn(vecs), FadeIn(dl, shift=UP * 0.1), run_time=0.9, extra=0.8)
        xs = [-3.4, 0.6, 3.6]
        hd = VGroup(lab("哪一对", 24, QC).move_to([xs[0], -0.25, 0]), lab("句子 A", 24, QC).move_to([xs[1], -0.25, 0]),
                    lab("句子 B", 24, QC).move_to([xs[2], -0.25, 0]))
        pairs = [("猫 · 追", "猫", "追"), ("猫 · 狗", "猫", "狗"), ("追 · 狗", "追", "狗")]
        tb = VGroup()
        for k, (nm_, a, b) in enumerate(pairs):
            yy = -0.8 - 0.5 * k
            d = idot(VEC[a], VEC[b])
            tb.add(VGroup(lab(nm_, 24, INK).move_to([xs[0], yy, 0]), M(str(d), 26, INK).move_to([xs[1], yy, 0]),
                          M(str(d), 26, INK).move_to([xs[2], yy, 0])))
        self.say("两句话里三对词的点积完全一样：2、4、1，顺序换了分数不变。",
                 FadeIn(hd), LaggedStart(*[FadeIn(t, shift=UP * 0.1) for t in tb], lag_ratio=0.3), run_time=1.2, extra=1.0)
        blind = lab("意思相反，在注意力眼里却是同一堆词", 26, RED).move_to([0, -2.3, 0])
        self.say("意思相反的两句话，在注意力眼里是同一堆词：它分不清先后。",
                 FadeIn(blind, shift=UP * 0.1), run_time=0.7, extra=0.8)
        self.wipe()

        sa2, sb2 = sent(["猫", "追", "狗"], -3.4), sent(["狗", "追", "猫"], 3.4)
        pa = VGroup(*[M(str(i), 26, OC).next_to(b, DOWN, buff=0.15) for i, b in enumerate(sa2)])
        pb = VGroup(*[M(str(i), 26, OC).next_to(b, DOWN, buff=0.15) for i, b in enumerate(sb2)])
        pl = lab("位置", 24, OC).next_to(pa, LEFT, buff=0.3)
        pl.shift(LEFT * (pl.get_center()[0] - lab("句子 A", 24).next_to(sa2, LEFT, buff=0.3).get_center()[0]))
        self.say("解决：给每个 token 编个号，叫位置。文字按 0、1、2 往后数。",
                 FadeIn(sa2), FadeIn(sb2), FadeIn(pa), FadeIn(pb), FadeIn(pl), run_time=0.9, extra=0.3)
        ad = VGroup(chip("猫的向量", QC, size=24, mono=False, h=0.7), lab("+", 30, INK),
                    chip("「位置 2」的向量", OC, size=24, mono=False, h=0.7), lab("→", 30, INK),
                    chip("带位置的猫", VC, size=24, mono=False, h=0.7)).arrange(RIGHT, buff=0.3).move_to([0, 0.2, 0])
        self.say("最早的做法：把位置号变成一个向量，直接加到 token 上。",
                 FadeIn(ad, shift=UP * 0.1), run_time=0.8, extra=0.3)
        rel = lab("模型更在乎：两个词隔了几位（相对距离）", 26, OC).move_to([0, -1.0, 0])
        rel2 = lab("加法只给了各自的编号，距离要模型自己去学", 24, INK).move_to([0, -1.7, 0])
        self.say("可模型更在乎两个词隔几位；加法只给编号，距离要它自己学。",
                 FadeIn(rel, shift=UP * 0.1), FadeIn(rel2, shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()
        self.show_card("小结：为什么要位置。", summary(
            "注意力只比相似度（点积），本身不看先后",
            "所以每个 token 要带一个位置编号",
            "我们真正想要的，是让分数能反映「隔了几位」"))

    # ================================================================ 4
    def s_rope(self):
        self.section("RoPE：按位置转角度", "4")
        O = np.array([-3.6, 0.2, 0])
        R = 1.9
        ax = VGroup(Line(O + LEFT * 2.35, O + RIGHT * 2.35, color=INK2, stroke_width=2),
                    Line(O + DOWN * 2.3, O + UP * 2.4, color=INK2, stroke_width=2))
        circ = DashedVMobject(Circle(radius=R, color=INK2, stroke_width=1.5).move_to(O), num_dashes=48)

        def vec(deg, color):
            d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0])
            return Arrow(O, O + R * d, buff=0, color=color, stroke_width=6, max_tip_length_to_length_ratio=0.14)

        def tip_lab(text, deg, color, rr=R + 0.38):
            d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0])
            return M(text, 28, color).move_to(O + rr * d)

        v0 = vec(0, INK)
        v0l = M("(1, 0)", 24, INK).next_to(v0.get_end(), DOWN, buff=0.18)
        PX = -0.8
        rule = lab("规则：每往后 1 位，多转 30°", 26, OC).move_to([PX, 2.45, 0], aligned_edge=LEFT)
        self.say("RoPE 的想法：不加东西，而是按位置把向量转一个角度。",
                 Create(ax), Create(circ), GrowArrow(v0), FadeIn(v0l), run_time=1.0, extra=0.3)
        self.say("先看 2 维：(1, 0) 是指向右边的箭头。规定每往后一位多转 30°。",
                 FadeIn(rule, shift=UP * 0.1), Indicate(v0, color=OC), run_time=0.8, extra=0.5)
        qv, kv = vec(1 * TH, QC), vec(3 * TH, KC)
        ql, kl = tip_lab("q", 1 * TH, QC), tip_lab("k", 3 * TH, KC)
        r1 = lab(f"q 在第 1 位：转 30°  →  {v2(Q1)}", 24, QC).move_to([PX, 1.7, 0], aligned_edge=LEFT)
        r2 = lab(f"k 在第 3 位：转 90°  →  {v2(K3)}", 24, KC).move_to([PX, 1.15, 0], aligned_edge=LEFT)
        self.say("q 在第 1 位转 30°，k 在第 3 位转 90°，坐标用 cos、sin 算。",
                 FadeOut(v0), FadeOut(v0l), GrowArrow(qv), GrowArrow(kv), FadeIn(ql), FadeIn(kl), FadeIn(r1), FadeIn(r2),
                 run_time=1.0, extra=0.8)
        arc = Arc(radius=0.75, start_angle=math.radians(30), angle=math.radians(60), color=OC, stroke_width=4).shift(O)
        arl = M("60°", 24, OC).move_to(O + 1.15 * np.array([math.cos(math.radians(60)), math.sin(math.radians(60)), 0]))
        d1 = M("q·k = 0.87×0.00 + 0.50×1.00", 24, INK).move_to([PX, 0.3, 0], aligned_edge=LEFT)
        d1b = M("    = 0.50 = cos 60°", 24, OC).move_to([PX, -0.25, 0], aligned_edge=LEFT)
        self.say(f"点积 = 0.87 × 0.00 + 0.50 × 1.00 = {f2(DOT1)}，正是 cos 60°。",
                 Create(arc), FadeIn(arl), FadeIn(d1), FadeIn(d1b), run_time=0.9, extra=1.0)
        r1b = lab(f"q 在第 4 位：转 120°  →  {v2(Q4)}", 24, QC).move_to([PX, 1.7, 0], aligned_edge=LEFT)
        r2b = lab(f"k 在第 6 位：转 180°  →  {v2(K6)}", 24, KC).move_to([PX, 1.15, 0], aligned_edge=LEFT)
        arc2 = Arc(radius=0.75, start_angle=math.radians(120), angle=math.radians(60), color=OC, stroke_width=4).shift(O)
        arl2 = M("60°", 24, OC).move_to(O + 1.15 * np.array([math.cos(math.radians(150)), math.sin(math.radians(150)), 0]))
        qv2, kv2 = vec(4 * TH, QC), vec(6 * TH, KC)
        ql2, kl2 = tip_lab("q", 4 * TH, QC), tip_lab("k", 6 * TH, KC)
        self.say("两个都往后挪 3 位：q 到第 4 位转 120°，k 到第 6 位转 180°。",
                 Transform(qv, qv2), Transform(kv, kv2), Transform(ql, ql2), Transform(kl, kl2),
                 Transform(r1, r1b), Transform(r2, r2b), Transform(arc, arc2), Transform(arl, arl2),
                 FadeOut(d1), FadeOut(d1b), run_time=1.4, extra=0.5)
        d2 = M("q·k = (-0.50)×(-1.00) + 0.87×0.00", 24, INK).move_to([PX, 0.3, 0], aligned_edge=LEFT)
        d2b = VGroup(M(f"    = {f2(DOT2)}", 24, OC), lab("，一点没变", 24, OC)).arrange(RIGHT, buff=0.05)
        d2b.move_to([PX, -0.25, 0], aligned_edge=LEFT)
        self.say(f"点积 = (-0.50) × (-1.00) + 0.87 × 0.00 = {f2(DOT2)}，一点没变。",
                 FadeIn(d2), FadeIn(d2b), run_time=0.8, extra=0.8)
        why = rows([("夹角 = 位置差 × 30°", OC), ("(3 − 1) × 30° = (6 − 4) × 30° = 60°", OC),
                    ("分数只看隔了几位，不看绝对位置", VC)], buff=0.2, size=24).move_to([PX, -1.5, 0], aligned_edge=LEFT)
        self.say("夹角 = 位置差 × 30°，两次都是 60°：分数只看隔了几位。",
                 FadeIn(why, shift=UP * 0.1), run_time=0.8, extra=1.2)
        self.wipe()

        n = NPAIR
        cw = 0.17
        cells = VGroup(*[Rectangle(width=cw * 0.88, height=0.5, stroke_width=0, fill_color=(QC if i % 2 == 0 else PURPLE),
                                   fill_opacity=0.85) for i in range(n)]).arrange(RIGHT, buff=cw * 0.12).move_to([0, 2.15, 0])
        hl = lab(f"每个头的 q、k：{HD} 维 = {NPAIR} 对，每对是一根小箭头", 24, INK).next_to(cells, DOWN, buff=0.2)
        self.say(f"真实的 q、k 每头 {HD} 维：两两一对共 {NPAIR} 对，每对都是一根小箭头。",
                 LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.01), FadeIn(hl), run_time=1.2, extra=0.3)

        def clock(x, deg, color, title, sub):
            c = Circle(radius=0.62, color=color, stroke_width=2.5).move_to([x, -0.15, 0])
            hand = Arrow(c.get_center(), c.get_center() + 0.58 * np.array([math.cos(math.radians(90 - deg)), math.sin(math.radians(90 - deg)), 0]),
                         buff=0, color=color, stroke_width=5, max_tip_length_to_length_ratio=0.3)
            ref = DashedLine(c.get_center(), c.get_center() + UP * 0.6, color=INK2, stroke_width=1.5, dash_length=0.06)
            t = lab(title, 24, color).next_to(c, UP, buff=0.2)
            s = lab(sub, 24, INK).next_to(c, DOWN, buff=0.2)
            return VGroup(c, ref, hand, t, s)
        ck = VGroup(clock(-4.8, DEG[0], OC, "第 1 对", f"每位约 {round(DEG[0])}°"),
                    clock(-1.9, DEG[1], OC, "第 2 对", f"每位约 {round(DEG[1])}°"),
                    clock(1.0, DEG[2], OC, "第 3 对", f"每位约 {round(DEG[2])}°"),
                    clock(4.6, 2.0, VC, f"第 {NPAIR} 对", f"约 {round(PERIOD_LAST / 1e4)} 万位转一圈"))
        dots = M("……", 26, INK).move_to([2.75, -0.15, 0])
        self.say(f"每对转速不同，这叫频率：第 1 对每位转约 {round(DEG[0])}°，越往后越慢。",
                 LaggedStart(*[FadeIn(c) for c in ck[:3]], lag_ratio=0.3), run_time=1.2, extra=0.5)
        anal = lab("像钟表：秒针分辨近处，时针分辨远处", 26, VC).move_to([0, -2.1, 0])
        self.say(f"最后一对约 {round(PERIOD_LAST / 1e4)} 万位才转一圈。像钟表：快针看近，慢针看远。",
                 FadeIn(dots), FadeIn(ck[3]), FadeIn(anal, shift=UP * 0.1), run_time=1.0, extra=0.8)
        self.wipe()
        self.show_card("小结：RoPE。", summary(
            "RoPE：按位置把 q、k 的每一对数转一个角度",
            "两者的点积只取决于位置差：挪到哪儿都一样",
            f"{NPAIR} 对转速不同：快的管近处，慢的管远处"))

    # ================================================================ 5
    def s_mrope(self):
        self.section("M-RoPE：画面要三个坐标", "5")
        cs = 0.85
        GX, GY = -5.4, 2.0
        cells, nums = VGroup(), VGroup()
        for r in range(TG_R):
            for c in range(TG_C):
                sq = Square(cs, stroke_color=LINE, stroke_width=2, fill_color=PANEL2, fill_opacity=1).move_to([GX + c * cs, GY - r * cs, 0])
                cells.add(sq)
                nums.add(M(str(r * TG_C + c), 26, INK).move_to(sq))
        gt = lab("一张 3 行 4 列的小图", 24, INK).next_to(cells, DOWN, buff=0.2)
        PX = -1.3
        p0 = lab("拉成一条编号：0, 1, 2, …, 11", 26, INK).move_to([PX, 2.3, 0], aligned_edge=LEFT)
        self.say("文字只有前后，图片还有上下、左右。先把一张小图拉成一条来编号。",
                 FadeIn(cells), FadeIn(nums), FadeIn(gt), FadeIn(p0), run_time=1.0, extra=0.3)
        c5, c6, c1 = cells[5], cells[6], cells[1]
        h5 = c5.copy().set_fill(OC, 0.45).set_stroke(OC, 4)
        h6 = c6.copy().set_fill(VC, 0.35).set_stroke(VC, 4)
        h1 = c1.copy().set_fill(RED, 0.35).set_stroke(RED, 4)
        p1 = lab("5 号右边的邻居：6 − 5 = 1", 26, VC).move_to([PX, 1.6, 0], aligned_edge=LEFT)
        p2 = lab("5 号正上方的邻居：5 − 1 = 4", 26, RED).move_to([PX, 0.95, 0], aligned_edge=LEFT)
        p3 = lab(f"真实一组 {MW} 列：正上方要差 {MW}", 26, RED).move_to([PX, 0.3, 0], aligned_edge=LEFT)
        self.say(f"5 号右边的邻居差 1，正上方却差 4；真实一组 {MW} 列，就差 {MW}。",
                 FadeIn(h5), FadeIn(h6), FadeIn(h1), FadeIn(p1), FadeIn(p2), FadeIn(p3), run_time=1.0, extra=1.0)
        self.bring_to_front(nums)
        rc = VGroup(*[M(f"{r},{c}", 24, INK).move_to(cells[r * TG_C + c]) for r in range(TG_R) for c in range(TG_C)])
        p4 = lab("改成 (行, 列)：上下差 1 行，左右差 1 列", 26, OC).move_to([PX, -0.45, 0], aligned_edge=LEFT)
        mr = lab("M-RoPE：每个 token 三个编号 (t, h, w) = (时刻, 行, 列)", 26, OC).move_to([0, -1.6, 0])
        self.say("M-RoPE：每个 token 三个编号 (t, h, w)，即时刻、行、列。",
                 ReplacementTransform(nums, rc), FadeIn(p4), FadeIn(mr, shift=UP * 0.1), run_time=1.0, extra=1.0)
        self.wipe()

        n = NPAIR
        cw = 0.17
        bars = VGroup()
        for i in range(n):
            col = QC if i < MROPE[0] else (KC if i < MROPE[0] + MROPE[1] else VC)
            bars.add(Rectangle(width=cw * 0.88, height=0.5, stroke_width=0, fill_color=col, fill_opacity=0.85))
        bars.arrange(RIGHT, buff=cw * 0.12).move_to([0, 2.3, 0])
        segs = [(0, MROPE[0], "t：16 对", QC), (MROPE[0], MROPE[0] + MROPE[1], "h：24 对", KC),
                (MROPE[0] + MROPE[1], n, "w：24 对", VC)]
        sl = VGroup(*[lab(t, 24, c).next_to(VGroup(*bars[a:b]), DOWN, buff=0.15) for a, b, t, c in segs])
        mean = lab("点积里：t 那份只剩时间差，h 只剩行差，w 只剩列差", 24, OC).move_to([0, 1.0, 0])
        self.say("64 对分三份：16 对按 t 转，24 对按 h，24 对按 w，各看各的差。",
                 LaggedStart(*[FadeIn(c) for c in bars], lag_ratio=0.01), FadeIn(sl), FadeIn(mean), run_time=1.4, extra=1.0)
        xs = [-6.2, 1.0]
        trs = [("图片：从 20 开始，第 2 行第 5 列", f"({ST}, {ST + 2}, {ST + 5})", QC),
               ("文字：第 7 个字", "(7, 7, 7)  →  就是普通 RoPE", PURPLE),
               ("Qwen2-VL 视频：第 0 / 1 / 2 组", f"t = {ST} / {ST + 1} / {ST + 2}", KC)]
        tr = VGroup()
        for k, (a, b, c) in enumerate(trs):
            yy = 0.15 - 0.68 * k
            tr.add(VGroup(lab(a, 24, c).move_to([xs[0], yy, 0], aligned_edge=LEFT),
                          (lab if "普通" in b else M)(b, 24, INK).move_to([xs[1], yy, 0], aligned_edge=LEFT)))
        self.say(f"例：一张图从 20 开始编，第 2 行第 5 列的 patch 是 ({ST}, {ST + 2}, {ST + 5})。",
                 FadeIn(tr[0], shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.say("文字三个编号相同，如 (7, 7, 7)：三份转得一样，就是普通 RoPE。",
                 FadeIn(tr[1], shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.say(f"Qwen2-VL 的视频：t 是第几组帧，第 0、1、2 组是 {ST}、{ST + 1}、{ST + 2}。",
                 FadeIn(tr[2], shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()
        self.show_card("小结：M-RoPE。", summary(
            "图片拉成一条编号，上下邻居会离得很远",
            "M-RoPE：每个 token 给 (t, h, w) 三个编号",
            "64 对分成 16 / 24 / 24，各转各的；文字三个编号相同"))

    # ================================================================ 6
    def s_tmrope(self):
        self.section("TMRoPE：用真实时间编号", "6")
        xs = [-6.2, -2.0, 2.1]
        hd = VGroup(lab("1D 序号", 24, QC).move_to([xs[0], 2.4, 0], aligned_edge=LEFT),
                    M(f"{W2}×{H2}", 24, QC).move_to([xs[1], 2.4, 0], aligned_edge=LEFT),
                    M(f"{W1}×{H1}", 24, QC).move_to([xs[2], 2.4, 0], aligned_edge=LEFT))
        spec = [("1.0 秒的画面", f"20 + {NTOK_G} = {ONE_V1}", f"20 + {TOK1} = {ONE_V1b}"),
                ("1.0 秒的声音", f"20 + {CH_V} + 25 = {ONE_A25}", f"20 + {2 * TOK1} + 25 = {ONE_A25b}")]
        rr = VGroup()
        for k, (a, b, c) in enumerate(spec):
            yy = 1.65 - 0.65 * k
            rr.add(VGroup(lab(a, 24, INK).move_to([xs[0], yy, 0], aligned_edge=LEFT),
                          M(b, 24, INK).move_to([xs[1], yy, 0], aligned_edge=LEFT),
                          M(c, 24, INK).move_to([xs[2], yy, 0], aligned_edge=LEFT)))
        dd = VGroup(lab("两者相差", 24, OC).move_to([xs[0], 0.25, 0], aligned_edge=LEFT),
                    M(str(ONE_A25 - ONE_V1), 26, OC).move_to([xs[1], 0.25, 0], aligned_edge=LEFT),
                    M(str(ONE_A25b - ONE_V1b), 26, RED).move_to([xs[2], 0.25, 0], aligned_edge=LEFT))
        pre = lab("前面有 20 个文字 token", 24, INK).move_to([0, -0.6, 0])
        self.say(f"只用 1D 序号：1.0 秒的画面排 {ONE_V1}，同一时刻的声音排 {ONE_A25}。",
                 FadeIn(hd[:2]), FadeIn(rr[0][:2]), FadeIn(rr[1][:2]), FadeIn(dd[:2]), FadeIn(pre), run_time=1.0, extra=1.0)
        bad = lab("同一时刻，距离却随分辨率变：序号 ≠ 时间", 26, RED).move_to([0, -1.5, 0])
        self.sayq(f"换成 {W1}×{H1}，同样两个差 {ONE_A25b - ONE_V1b}：距离跟着分辨率变，和时间无关。",
                  ([FadeIn(hd[2]), FadeIn(rr[0][2]), FadeIn(rr[1][2])], 0.8),
                  ([FadeIn(dd[2]), FadeIn(bad, shift=UP * 0.1)], 0.6), extra=1.0)
        self.wipe()

        X0, sec = -2.6, 2.1
        ax = Line([X0, 2.45, 0], [X0 + 4 * sec, 2.45, 0], color=INK2, stroke_width=2)
        axl = VGroup(*[M(f"{s} s", 22, INK).move_to([X0 + s * sec, 2.78, 0]) for s in range(5)])

        def row(y, starts, labels, color, name):
            g = VGroup(lab(name, 24, color).move_to([-6.4, y, 0], aligned_edge=LEFT))
            for s0, t in zip(starts, labels):
                d = Dot([X0 + s0 * sec, y, 0], radius=0.09, color=color)
                g.add(d, M(t, 24, color).next_to(d, UP, buff=0.08))
            return g
        r1 = row(1.5, [0, 1, 2, 3], ["0", "1", "2", "3"], KC, "2 fps，用组号")
        r2 = row(0.65, [0, 2], ["0", "1"], KC, "1 fps，用组号")
        self.sayq("Qwen2-VL 用组号当 t：fps 一变，t 差 1 可能是 1 秒，也可能是 2 秒。",
                  ([Create(ax), FadeIn(axl), FadeIn(r1)], 0.8), ([FadeIn(r2)], 0.6), extra=1.0)
        tm = lab("TMRoPE：t 每 40 毫秒加 1，1 秒 = 25（正好一个音频 token 的长度）", 24, OC).move_to([0, -0.15, 0])
        self.say("TMRoPE 用真实时间：t 每 40 毫秒加 1，正好一个音频 token 长。",
                 FadeIn(tm, shift=UP * 0.1), run_time=0.8, extra=0.8)
        r3 = row(-1.0, [0, 1, 2, 3], ["20", "45", "70", "95"], VC, "2 fps，TMRoPE")
        r4 = row(-1.85, [0, 2], ["20", "70"], VC, "1 fps，TMRoPE")
        self.sayq("视频从 20 开始：2 fps 时 t 是 20、45、70，1 fps 时是 20、70。",
                  ([FadeIn(r3)], 0.7), ([FadeIn(r4)], 0.6), extra=1.0)
        self.wipe()

        xs = [-6.2, -0.9, 2.9]
        hd = VGroup(lab("哪个 token", 24, QC).move_to([xs[0], 2.45, 0], aligned_edge=LEFT),
                    lab("时刻", 24, QC).move_to([xs[1], 2.45, 0]),
                    M("(t, h, w)", 24, QC).move_to([xs[2], 2.45, 0]))
        spec = [("视频 第 0 组 左上角", "0.0 s", vid_id(0, 0, 0), QC),
                ("视频 第 0 组 右下角", "0.0 s", vid_id(0, MH - 1, MW - 1), QC),
                ("视频 第 1 组 左上角", "1.0 s", vid_id(1, 0, 0), QC),
                ("音频 第 0 个", "0.00 s", aud_id(0), VC),
                ("音频 第 25 个", "1.00 s", aud_id(25), VC),
                ("音频 第 49 个", "1.96 s", aud_id(49), VC)]
        tb = VGroup()
        for k, (a, b, c, col) in enumerate(spec):
            yy = 1.8 - 0.6 * k
            tb.add(VGroup(lab(a, 24, col).move_to([xs[0], yy, 0], aligned_edge=LEFT), M(b, 24, INK).move_to([xs[1], yy, 0]),
                          M(f"({c[0]}, {c[1]}, {c[2]})", 24, INK).move_to([xs[2], yy, 0])))
        self.say(f"视频 token：t 看时刻，h、w 是 {MH} × {MW} 网格里的行列，也从 20 起。",
                 FadeIn(hd), LaggedStart(*[FadeIn(t, shift=UP * 0.1) for t in tb[:3]], lag_ratio=0.3), run_time=1.2, extra=1.0)
        self.say("音频没有行列：第 k 个音频 token 的三个编号都是 20 + k。",
                 LaggedStart(*[FadeIn(t, shift=UP * 0.1) for t in tb[3:6]], lag_ratio=0.3), run_time=1.0, extra=0.8)
        h1 = SurroundingRectangle(tb[2][2], color=YELLOW, buff=0.08, stroke_width=3)
        h2 = SurroundingRectangle(tb[4][2], color=YELLOW, buff=0.08, stroke_width=3)
        same = lab("同一时刻 1.0 秒：t 都是 45，时间差为 0", 26, YELLOW).move_to([0, -2.1, 0])
        self.say("1.0 秒的画面 t = 45，第 25 个音频也是 45：一看就是同一时刻。",
                 Create(h1), Create(h2), FadeIn(same), run_time=0.8, extra=1.0)
        self.wipe()

        bw = [2.15, 2.15, 1.25]
        strip = VGroup()
        tl = VGroup()
        for k in range(2):
            gs = [mbox(f"画面 组 {2 * k}", bw[0], 0.75, QC, size=22, fill=0.3),
                  mbox(f"画面 组 {2 * k + 1}", bw[1], 0.75, QC, size=22, fill=0.3),
                  mbox("音频", bw[2], 0.75, VC, size=22, fill=0.45)]
            strip.add(VGroup(*gs).arrange(RIGHT, buff=0.04))
        strip.arrange(RIGHT, buff=0.3).move_to([0, 1.5, 0])
        tvals = [[f"t={vid_id(0, 0, 0)[0]}", f"t={vid_id(1, 0, 0)[0]}", f"{aud_id(0)[0]}…{aud_id(49)[0]}"],
                 [f"t={vid_id(2, 0, 0)[0]}", f"t={vid_id(3, 0, 0)[0]}", f"{aud_id(50)[0]}…{aud_id(99)[0]}"]]
        for k in range(2):
            for j in range(3):
                tl.add(M(tvals[k][j], 24, OC).next_to(strip[k][j], DOWN, buff=0.14))
        bl = VGroup(*[lab(f"第 {k + 1} 块：{2 * k}–{2 * k + 2} 秒", 24, INK).next_to(strip[k], UP, buff=0.16) for k in range(2)])
        ra = arrow([-5.9, -0.15, 0], [5.9, -0.15, 0], color=INK2)
        ral = lab("排队方向", 24, INK).next_to(ra, DOWN, buff=0.12)
        self.say("放回队伍里：t 先到 45，又跳回 20 放音频。排队顺序和时间是两回事。",
                 FadeIn(strip), FadeIn(bl), FadeIn(tl), GrowArrow(ra), FadeIn(ral), run_time=1.2, extra=1.0)
        qx = lab(f"问题文字接在最大编号后：第 1 个字是 ({TXT0}, {TXT0}, {TXT0})", 24, PURPLE).move_to([0, -1.35, 0])
        qy = lab(f"1 万多个 token，位置编号只用到 {TXT0}：位置跟时长走", 24, OC).move_to([0, -2.0, 0])
        self.sayq(f"音频最后是 {TXT0 - 1}，问题从 {TXT0} 开始：编号跟时长走，不跟分辨率。",
                  ([FadeIn(qx, shift=UP * 0.1)], 0.6), ([FadeIn(qy, shift=UP * 0.1)], 0.5), extra=1.0)
        self.wipe()
        self.show_card("小结：TMRoPE。", summary(
            "1D 序号和组号都不等于时间",
            "TMRoPE：t 每 40 毫秒加 1；音频三个编号都是时间",
            "同一时刻的画面和声音 t 相同；文字从最大编号 + 1 接着编"))
        self.wipe()
        self.show_card("面试这样答位置编码。", interview(
            "RoPE 把 q、k 每两维转 m·θ，点积只依赖位置差 m − n",
            "M-RoPE 把 64 对分成 t / h / w 三段（16 / 24 / 24），各用各的编号",
            "TMRoPE：t 用绝对时间，每 40 ms 一个编号，画面和声音按时间对齐"))

    # ================================================================ 7
    def s_kv(self):
        self.section("KV cache：生成时要记住什么", "7")
        prev = [chip(f"音视频 {fmt_i(NAV)} 个", QC, size=24, mono=False, h=0.72), chip("问题", PURPLE, size=24, mono=False, h=0.72),
                chip("画", OC, size=24, mono=False, h=0.72), chip("面", OC, size=24, mono=False, h=0.72),
                chip("里", OC, size=24, mono=False, h=0.72)]
        new = chip("有", OC, size=24, mono=False, h=0.72, fo=0.5)
        row_ = VGroup(*prev, new).arrange(RIGHT, buff=0.3).move_to([0, 0.9, 0])
        arcs = VGroup(*[ArcBetweenPoints(new.get_top() + UP * 0.05, p.get_top() + UP * 0.05, angle=PI * 0.4,
                                         color=OC, stroke_width=2.5) for p in prev])
        nl = lab("新 token", 24, OC).next_to(new, DOWN, buff=0.2)
        self.say("模型一个字一个字写回答：每写一个新 token，都要回头看前面所有 token。",
                 FadeIn(VGroup(*prev)), FadeIn(new), FadeIn(nl), *[Create(a) for a in arcs], run_time=1.2, extra=0.5)
        kd = VGroup(chip("K：像标签，让别人找到它", KC, size=24, mono=False, h=0.7),
                    chip("V：像内容，被别人取走", VC, size=24, mono=False, h=0.7)).arrange(RIGHT, buff=0.6).move_to([0, -0.7, 0])
        kq = lab("新 token 用自己的 Q 去和所有 K 比，再按分数取 V", 24, INK).move_to([0, -1.6, 0])
        self.say("回头看要用前面每个 token 的 K 和 V：拿 Q 和所有 K 比，按分数取 V。",
                 FadeIn(kd, shift=UP * 0.1), FadeIn(kq), run_time=0.9, extra=0.8)
        self.wipe()

        names = ["我", "看", "到", "猫"]
        W_, H_ = 0.9, 0.5

        def kmat(vals, color, x):
            m_ = VGroup()
            for i, rowv in enumerate(vals):
                r = VGroup(*[cell(f"{v:.1f}", w=W_, h=H_, size=22, fill=PANEL2) for v in rowv]).arrange(RIGHT, buff=0.06)
                m_.add(r)
            m_.arrange(DOWN, buff=0.06)
            m_.move_to([x, 0, 0]).align_to(np.array([0, 2.25, 0]), UP)
            return m_
        Km, Vm = kmat(TOY_K, KC, -1.5), kmat(TOY_V, VC, 3.6)
        kh = lab("K（每行 4 个数）", 24, KC).next_to(Km, UP, buff=0.15)
        vh = lab("V（每行 4 个数）", 24, VC).next_to(Vm, UP, buff=0.15)
        tn = VGroup(*[lab(n_, 26, OC if i == 3 else INK).move_to([-4.6, Km[i].get_center()[1], 0]) for i, n_ in enumerate(names)])
        self.say("KV cache：算过的 K、V 存起来。玩具：1 层 1 个头，每头 4 维，已有 3 个。",
                 FadeIn(kh), FadeIn(vh), FadeIn(tn[:3]), FadeIn(Km[:3]), FadeIn(Vm[:3]), run_time=1.0, extra=0.5)
        rk = SurroundingRectangle(Km[3], color=OC, buff=0.05, stroke_width=3)
        rv = SurroundingRectangle(Vm[3], color=OC, buff=0.05, stroke_width=3)
        cnt = rows([(f"已存：K {TOY_T} × {TOY_D} + V {TOY_T} × {TOY_D} = {2 * TOY_T * TOY_D} 个数", INK),
                    (f"新来一个：只算自己那一行，接在末尾 → {2 * (TOY_T + 1) * TOY_D} 个", OC),
                    ("像记笔记：前面的不用重算", VC)], buff=0.22, size=24).move_to([-6.2, -1.45, 0], aligned_edge=LEFT)
        self.sayq(f"存了 2 × 3 × 4 = {2 * TOY_T * TOY_D} 个数。新来一个，只算自己那一行，接在末尾。",
                  ([FadeIn(cnt[0])], 0.5), ([FadeIn(tn[3]), FadeIn(Km[3], shift=UP * 0.2), FadeIn(Vm[3], shift=UP * 0.2),
                                             Create(rk), Create(rv), FadeIn(cnt[1:])], 0.9), extra=1.0)
        self.wipe()

        L = rows([(f"Qwen2.5-7B：{NL} 层，每层 {NKVH} 组 K、V 头，每头 {HD} 维", INK),
                  (f"每个 token 要存：2 × {NL} × {NKVH} × {HD} = {fmt_i(N_KV)} 个数", INK),
                  (f"bf16 每个数 2 字节：{fmt_i(N_KV)} × 2 = {fmt_i(B_KV)} 字节", INK),
                  (f"{fmt_i(B_KV)} ÷ 1024 = {B_KV // 1024} KiB", OC),
                  (f"{NQH} 个查询头共用这 {NKVH} 组（GQA）；各用各的要 {B_MHA // 1024} KiB，{B_MHA // B_KV} 倍", RED)],
                 buff=0.3).move_to([-6.2, 0.4, 0], aligned_edge=LEFT)
        L.align_to(np.array([0, 2.5, 0]), UP)
        self.sayq(f"Qwen2.5-7B 有 {NL} 层，每层 {NKVH} 组 K、V 头、每头 {HD} 维：一个 token 存 {N_KV} 个数。",
                  ([FadeIn(L[0], shift=UP * 0.1)], 0.6), ([FadeIn(L[1], shift=UP * 0.1)], 0.6), extra=0.8)
        self.sayq(f"bf16 每个数 2 字节：{N_KV} × 2 = {B_KV} 字节 = {B_KV // 1024} KiB。",
                  ([FadeIn(L[2], shift=UP * 0.1)], 0.6), ([FadeIn(L[3], shift=UP * 0.1)], 0.5), extra=0.8)
        self.say(f"为什么才 {NKVH} 组？{NQH} 个查询头共用它们，这叫 GQA；各用各的要大 {B_MHA // B_KV} 倍。",
                 FadeIn(L[4], shift=UP * 0.1), run_time=0.7, extra=1.0)
        self.wipe()

        BX, BW = -6.2, 12.0
        s_ = BW / BT[0]
        b1 = hbar(NAV * s_, OC, h=0.6).move_to([BX, 1.7, 0], aligned_edge=LEFT)
        l1 = lab(f"1 分钟：{fmt_i(NAV)} × {B_KV // 1024} KiB ≈ {round(KV1)} MiB", 26, OC).next_to(b1, RIGHT, buff=0.25)
        b2 = hbar(BW, RED, h=0.6).move_to([BX, 0.4, 0], aligned_edge=LEFT)
        cx = BX + CTX * s_
        l2 = lab(f"10 分钟：{fmt_i(BT[0])} 个 token，约 {KV10:.1f} GiB", 26, BG, weight=BOLD)
        l2.move_to([cx + 0.35, 0.4, 0], aligned_edge=LEFT)
        cl = DashedLine([cx, 1.05, 0], [cx, -0.3, 0], color=VC, stroke_width=3)
        clab = lab(f"32K 上下文：最多 {fmt_i(CTX)} 个", 24, VC).move_to([cx, -0.65, 0], aligned_edge=LEFT).shift(LEFT * 0.3)
        self.say(f"1 分钟 {NAV} 个 token，每个 56 KiB：约 {round(KV1)} MiB 的 KV cache。",
                 GrowFromEdge(b1, LEFT), FadeIn(l1), run_time=0.8, extra=0.5)
        over_ = lab(f"10 分钟是上下文的 {BT[0] / CTX:.1f} 倍：根本放不下", 26, RED).move_to([0, -1.5, 0])
        self.sayq(f"10 分钟 {BT[0]} 个：约 {KV10:.1f} GiB，是 32K 上下文的 {BT[0] / CTX:.1f} 倍，放不下。",
                  ([GrowFromEdge(b2, LEFT), FadeIn(l2)], 0.8), ([Create(cl), FadeIn(clab), FadeIn(over_, shift=UP * 0.1)], 0.6),
                  extra=1.0)
        self.wipe()
        self.show_card("小结：KV cache。", summary(
            "生成时每个新 token 都要看前面所有 token 的 K、V",
            "算过就存起来，这就是 KV cache：新 token 只算自己",
            f"每个 token 56 KiB：1 分钟约 {round(KV1)} MiB，长视频很快爆掉"))

    # ================================================================ 8
    def s_budget(self):
        self.section("token 预算：三个旋钮", "8")
        fm = lab("token 数 ≈ 秒数 × (每秒视频 token + 25)", 30, INK).move_to([0, 1.8, 0])
        ex = lab(f"1 分钟、2 fps、{W2}×{H2}：60 × ({VPS} + 25) = {fmt_i(NAV)}", 26, OC).move_to([0, 0.9, 0])
        kn = lab("能调的只有视频那一项：fps 和分辨率；音频的 25 动不了", 26, VC).move_to([0, 0.0, 0])
        self.sayq(f"预算 ≈ 秒数 × (每秒视频 token + 25)：1 分钟正好 60 × {TPS} = {NAV}。",
                  ([FadeIn(fm, shift=UP * 0.1)], 0.6), ([FadeIn(ex, shift=UP * 0.1)], 0.5), ([FadeIn(kn, shift=UP * 0.1)], 0.5),
                  extra=1.0)
        self.wipe()

        names = ["2 fps，448×252", "1 fps，448×252", "0.5 fps，448×252", "0.5 fps，336×196"]
        BX, sc = -2.2, 6.6 / BT[0]
        ys = [2.0, 1.15, 0.3, -0.55]
        hd = lab("10 分钟视频", 24, QC).move_to([-6.3, 2.7, 0], aligned_edge=LEFT)
        lg = VGroup(lab("■ 视频", 24, QC), lab("■ 音频", 24, VC)).arrange(RIGHT, buff=0.4).move_to([2.5, 2.7, 0])
        bars = []
        for (v, a), nm, y, tot in zip(BV, names, ys, BT):
            bv = Rectangle(width=v * sc, height=0.5, stroke_width=0, fill_color=QC, fill_opacity=0.85).move_to([BX, y, 0], aligned_edge=LEFT)
            ba = Rectangle(width=a * sc, height=0.5, stroke_width=0, fill_color=VC, fill_opacity=0.9).next_to(bv, RIGHT, buff=0)
            nl = lab(nm, 24, INK).move_to([BX - 0.25, y, 0], aligned_edge=RIGHT)
            tl = M(fmt_i(tot), 24, VC if tot <= CTX else RED).move_to([4.75, y, 0], aligned_edge=LEFT)
            bars.append(VGroup(nl, bv, ba, tl))
        cx = BX + CTX * sc
        cl = DashedLine([cx, 2.4, 0], [cx, -0.95, 0], color=OC, stroke_width=3)
        clab = lab("32K 上下文", 24, OC).move_to([cx, -1.25, 0])
        self.sayq(f"10 分钟视频。旋钮一降 fps：1 fps 时 {BV[1][0]} + {BV[1][1]} = {BT[1]}，还超。",
                  ([FadeIn(hd), FadeIn(lg), FadeIn(bars[0]), Create(cl), FadeIn(clab)], 0.9),
                  ([FadeIn(bars[1], shift=UP * 0.1)], 0.6), extra=1.0)
        self.say(f"0.5 fps：{BT[2]}，仍然超；音频那 {BV[2][1]} 个一个也没少。",
                 FadeIn(bars[2], shift=UP * 0.1), run_time=0.7, extra=0.8)
        self.say("旋钮二降分辨率：336×196 每组 12 × 7 = 84 个，共 27600，装下了。",
                 FadeIn(bars[3], shift=UP * 0.1), run_time=0.7, extra=1.0)
        trunc = lab(f"硬塞 2 fps：每秒 {TPS} 个，32K 只装得下前 {round(CTX / TPS)} 秒", 24, RED).move_to([0, -2.0, 0])
        self.say(f"要是 2 fps 硬塞，32768 ÷ {TPS} ≈ {round(CTX / TPS)}：只装得下前 {round(CTX / TPS)} 秒。",
                 FadeIn(trunc, shift=UP * 0.1), Indicate(bars[0][3], color=RED), run_time=0.8, extra=0.8)
        self.wipe()

        cs, gp = 0.42, 0.05
        gw = PR_C * (cs + gp)
        grids = VGroup()
        cellmap = {}
        for g in range(PR_G):
            gg = VGroup()
            for r in range(PR_R):
                for c in range(PR_C):
                    obj = c == g and r == 1
                    sq = Square(cs, stroke_width=0, fill_color=OC if obj else XC, fill_opacity=0.9 if obj else 0.45)
                    sq.move_to([-5.6 + g * (gw + 0.55) + c * (cs + gp), 1.7 - r * (cs + gp), 0])
                    gg.add(sq)
                    cellmap[(g, r, c)] = sq
            grids.add(gg)
        gl = VGroup(*[lab(f"第 {g} 组", 22, INK).next_to(grids[g], UP, buff=0.15) for g in range(PR_G)])
        self.say("旋钮三删重复 token。玩具：4 组 × 12 个，背景不动，橙色物体每组右移一格。",
                 FadeIn(grids, lag_ratio=0.02), FadeIn(gl), run_time=1.2, extra=0.5)
        cosr = rows([(f"背景格子 ≥ {BG_MIN_S}：几乎一模一样", INK),
                     (f"物体离开或进入的格子 ≤ {MV_MAX_S}：变了", OC)], buff=0.22).move_to([0, -0.35, 0])
        self.say(f"和上一组同一格比余弦（1 = 完全同向）：背景 ≥ {BG_MIN_S}，物体经过的 ≤ {MV_MAX_S}。",
                 FadeIn(cosr, shift=UP * 0.1), run_time=0.8, extra=1.0)
        fades, rings = [], []
        for (g, r, c), sq in cellmap.items():
            if KEEP[g, r, c]:
                rings.append(SurroundingRectangle(sq, color=VC, buff=0.02, stroke_width=3))
            else:
                fades.append(sq.animate.set_fill(opacity=0.08))
        res = lab(f"余弦 > 0.95 的删掉：48 → {int(KEEP.sum())} 个，省 62.5%", 26, VC).move_to([0, -1.3, 0])
        risk = lab("代价：嘴型、表情这类细微变化，也可能被当成重复删掉", 24, RED).move_to([0, -2.0, 0])
        self.sayq(f"余弦 > 0.95 就删：48 个剩 {int(KEEP.sum())} 个，省 62.5%；细微变化也可能被误删。",
                  ([*fades, *[Create(r) for r in rings], FadeIn(res, shift=UP * 0.1)], 1.2), ([FadeIn(risk, shift=UP * 0.1)], 0.5),
                  extra=1.0)
        self.wipe()
        mc = misc("帧越多越好", [f"超出预算就被截断：2 fps 硬塞 10 分钟，只看到前 {round(CTX / TPS)} 秒",
                              "1 fps 看完整段，常常比 2 fps 只看一部分更有用"]).move_to([0, 0.4, 0])
        self.show_card("常见误解：帧越多越好。", mc)
        self.wipe()
        self.show_card("小结：token 预算。", summary(
            "预算 ≈ 秒数 × (每秒视频 token + 25)",
            "降 fps、降分辨率、删重复 token：都只省视频那部分",
            "装不下就被截断，宁可看得稀一点，也要看完整段"))
        self.wipe()
        self.show_card("面试这样答 KV 和预算。", interview(
            f"KV：每 token 2 × 28 × 4 × 128 × 2 字节 = 56 KiB，1 分钟约 {round(KV1)} MiB",
            "GQA 让 28 个查询头共用 4 组 K、V，KV cache 小 7 倍",
            "预算 ≈ 时长 × (每秒视频 token + 25)；旋钮是 fps、分辨率、剪冗余"))

    # ================================================================ 9
    def s_gen(self):
        self.section("Thinker–Talker、流式与训练", "9")
        inp = VGroup(chip("视频 token", QC, size=22, mono=False), chip("音频 token", VC, size=22, mono=False),
                     chip("问题文字", PURPLE, size=22, mono=False)).arrange(DOWN, buff=0.2).move_to([-5.3, 1.3, 0])
        th = mbox("Thinker（7B LLM）", 3.8, 1.0, OC, size=26).move_to([-1.4, 1.3, 0])
        a_in = VGroup(*[arrow(c.get_right(), th.get_left(), color=INK2, buff=0.08) for c in inp])
        txt = chip("文字回答", OC, size=22, mono=False).move_to([3.0, 2.2, 0])
        a_t = arrow(th.get_right(), txt.get_left(), color=INK2)
        self.sayq(f"谁来回答？Thinker：就是那个 7B 的 LLM，一个字一个字写出文字。",
                  ([FadeIn(inp), *[GrowArrow(a) for a in a_in], FadeIn(th)], 1.0), ([GrowArrow(a_t), FadeIn(txt)], 0.7),
                  extra=0.5)
        tk = mbox("Talker", 2.2, 0.9, SC, size=26).move_to([-1.4, -0.85, 0])
        a_h = arrow(th.get_bottom(), tk.get_top(), color=INK2)
        hl = lab("隐藏状态 + 写出的字", 22, INK).next_to(a_h, RIGHT, buff=0.15)
        sp = chip("语音 token", SC, size=22, mono=False).move_to([2.2, -0.85, 0])
        a_s = arrow(tk.get_right(), sp.get_left(), color=INK2)
        self.say("要说出来，交给 Talker：读 Thinker 的隐藏状态和写出的字，输出语音 token。",
                 GrowArrow(a_h), FadeIn(hl), FadeIn(tk), GrowArrow(a_s), FadeIn(sp), run_time=1.0, extra=0.5)
        why = lab("隐藏状态：模型内部的向量，还带着语气和情绪", 24, SC).move_to([-6.3, -2.1, 0], aligned_edge=LEFT)
        self.say("隐藏状态是模型内部每个 token 的向量：比光给文字多了语气和情绪。",
                 FadeIn(why, shift=UP * 0.1), run_time=0.7, extra=0.5)
        wvf = mbox("DiT → mel 谱 → 波形", 3.7, 0.7, SC, size=22).move_to([4.6, 0.55, 0])
        a_w = arrow(sp.get_top() + RIGHT * 0.4, wvf.get_bottom() + LEFT * 0.8, color=INK2)
        self.say("语音 token 由滑动窗口的 DiT 变成 mel 谱，再转成波形：边写边说。",
                 GrowArrow(a_w), FadeIn(wvf), run_time=0.8, extra=0.5)
        self.wipe()

        k, cs = 6, 0.36

        def mk(x0, blocky):
            g = VGroup()
            for r in range(k):
                for c in range(k):
                    on = (r // 2 == c // 2) if blocky else True
                    g.add(Square(cs, stroke_width=1.5, stroke_color=BG, fill_color=VC if on else PANEL2,
                                 fill_opacity=0.85 if on else 0.6).move_to([x0 + c * cs, 2.45 - r * cs, 0]))
            return g
        full = mk(-5.6, False)
        blk = mk(0.6, True)
        fl = lab("原版：整段互相看", 24, INK).next_to(full, DOWN, buff=0.2)
        bl = lab("Omni：每 2 秒一块，块内互相看", 24, VC).next_to(blk, DOWN, buff=0.2)
        unit = lab("每格 = 1 秒音频", 24, INK).next_to(blk, RIGHT, buff=0.4)
        self.say("流式：通话时音视频一段段到来。原版 Whisper 编码器却要整段一起看。",
                 FadeIn(full), FadeIn(fl), run_time=0.9, extra=0.3)
        self.say("Omni 的音频编码器改成每 2 秒一块：块内互相看，块之间不看。",
                 FadeIn(blk), FadeIn(bl), FadeIn(unit), run_time=0.9, extra=0.5)
        pts = rows([(f"30 秒 = {ENC30} 个位置：整段 {ENC30} × {ENC30} = {FULL_PAIRS // 10000} 万对", INK),
                    (f"分块：15 块 × {BLK} × {BLK} = {BLK_PAIRS // 10000} 万对，少 {FULL_PAIRS // BLK_PAIRS} 倍", VC),
                    ("新来 2 秒只编这一块，和 2 秒交错块对齐，编好就送进 LLM", OC)], buff=0.24).move_to([0, -1.2, 0])
        self.sayq(f"30 秒 {ENC30} 个位置：整段要算 {FULL_PAIRS // 10000} 万对，分块只要 {BLK_PAIRS // 10000} 万对。",
                  ([FadeIn(pts[0], shift=UP * 0.1)], 0.5), ([FadeIn(pts[1], shift=UP * 0.1)], 0.5), extra=1.0)
        self.say("新来 2 秒只编这一块，对上 2 秒交错块，编好就读进 LLM 的 KV cache。",
                 FadeIn(pts[2], shift=UP * 0.1), run_time=0.6, extra=0.8)
        self.wipe()

        xs = [-3.0, 0.6, 4.2]
        blocks = VGroup(*[mbox(t, 3.2, 0.8, c, size=24) for t, c in
                          [("视觉编码器", QC), ("音频编码器", VC), ("LLM", PURPLE)]])
        for b, x in zip(blocks, xs):
            b.move_to([x, 2.35, 0])

        def st(word, color, x, y):
            return lab(word, 24, color, weight=BOLD).move_to([x, y, 0])
        y1, y2, y3 = 1.3, 0.05, -1.2
        t1 = lab("阶段一", 24, OC, weight=BOLD).move_to([-6.4, y1, 0], aligned_edge=LEFT)
        s1 = VGroup(st("训练", OC, xs[0], y1), st("训练", OC, xs[1], y1), st("冻结", QC, xs[2], y1))
        d1 = lab("图文对、音频-文本对：把两路编码器对齐到 LLM", 24, INK).move_to([0, y1 - 0.5, 0])
        self.say("训练第一步：冻住 LLM，用图文对、音频-文本对训练两路编码器。",
                 FadeIn(blocks), FadeIn(t1), FadeIn(s1), FadeIn(d1, shift=UP * 0.1), run_time=0.9, extra=0.5)
        t2 = lab("阶段二", 24, OC, weight=BOLD).move_to([-6.4, y2, 0], aligned_edge=LEFT)
        s2 = VGroup(st("训练", OC, xs[0], y2), st("训练", OC, xs[1], y2), st("训练", OC, xs[2], y2))
        d2 = lab("全部解冻：大规模混合多模态数据，含带声音的视频", 24, INK).move_to([0, y2 - 0.5, 0])
        self.say("第二步：全部解冻，用混合的多模态数据一起训，其中有带声音的视频。",
                 FadeIn(t2), FadeIn(s2), FadeIn(d2, shift=UP * 0.1), run_time=0.9, extra=0.5)
        t3 = lab("阶段三", 24, OC, weight=BOLD).move_to([-6.4, y3, 0], aligned_edge=LEFT)
        s3 = VGroup(st("训练", OC, xs[0], y3), st("训练", OC, xs[1], y3), st("训练", OC, xs[2], y3))
        d3 = lab("加长到 32K 序列：读得了长视频；之后再指令微调、训 Talker", 24, INK).move_to([0, y3 - 0.5, 0])
        self.say("第三步：序列加长到 32K，读得了长视频；之后指令微调、训练 Talker。",
                 FadeIn(t3), FadeIn(s3), FadeIn(d3, shift=UP * 0.1), run_time=0.9, extra=0.8)
        self.wipe()
        self.show_card("小结：怎么回答。", summary(
            "Thinker 读完全部 token 写文字，Talker 读它的隐藏状态说话",
            "音频编码器每 2 秒一块，配合 2 秒交错，就能边收边答",
            "训练：先对齐编码器，再全部联合，最后加长到 32K"))
        self.wipe()
        self.show_card("面试这样答整体架构。", interview(
            "Thinker：LLM 读全部音视频和文字 token，输出文字",
            "Talker：读 Thinker 隐藏状态，自回归出语音 token，再解码成波形",
            "编码器块内注意力 + 2 秒交错：支持流式；训练先对齐编码器再联合"))
