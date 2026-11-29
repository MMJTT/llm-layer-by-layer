import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math

if os.environ.get("ROPE_DRAFT"):           # fast drafts: smaller frames, 15 fps
    config.pixel_width = 854
    config.pixel_height = 480
    config.frame_rate = 15


def num(x, nd=2):
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


# ================================================================ data, all computed here
# ---- MiniMind config: head_dim 96, rope_base 1e6, trained to 2048, YaRN to 32768
D, HALF, BASE = 96, 48, 1e6
TH = BASE ** (-np.arange(0, D, 2) / D)              # θ_i, i = 0..47
assert np.allclose(TH, 10.0 ** (-np.arange(HALF) / 8))   # 1e6^(−2i/96) = 10^(−i/8)
TRAIN, LONG, SF = 2048, 32768, 16
PERIOD = 2 * np.pi / TH
N_UNSEEN = int((PERIOD > TRAIN).sum())
FIRST_UNSEEN = int(np.argmax(PERIOD > TRAIN))
assert (N_UNSEEN, FIRST_UNSEEN) == (27, 21)


def rope(x, m, th=TH):
    """rotate_half convention (MiniMind / HF): pair i with i + d/2.  x*cos + rotate_half(x)*sin"""
    h = len(x) // 2
    c, s = np.cos(m * th), np.sin(m * th)
    a, b = x[:h], x[h:]
    return np.concatenate([a * c - b * s, b * c + a * s])


def rope_il(x, m, th=TH):
    """interleaved convention (Meta LLaMA): pair 2i with 2i + 1."""
    c, s = np.cos(m * th), np.sin(m * th)
    a, b = x[0::2], x[1::2]
    out = np.empty_like(x)
    out[0::2], out[1::2] = a * c - b * s, b * c + a * s
    return out


def rot2(v, phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([v[0] * c - v[1] * s, v[1] * c + v[0] * s])


# ---- section 1: one pair, toy θ = 30° per step
TOY_DEG = 30
TOY = math.radians(TOY_DEG)
X2 = np.array([1.0, 0.5])
M2 = 2
PHI = M2 * TOY
X2R = rot2(X2, PHI)
C60, S60 = math.cos(PHI), math.sin(PHI)
assert (f"{C60:.3f}", f"{S60:.3f}") == ("0.500", "0.866")
assert f"{X2[0] * C60:.3f}" == "0.500" and f"{X2[1] * S60:.3f}" == "0.433" and f"{X2R[0]:.3f}" == "0.067"
assert f"{X2[1] * C60:.3f}" == "0.250" and f"{X2[0] * S60:.3f}" == "0.866" and f"{X2R[1]:.3f}" == "1.116"
assert abs(0.500 - 0.433 - 0.067) < 1e-9 and abs(0.250 + 0.866 - 1.116) < 1e-9
NORM2 = float(np.linalg.norm(X2))
assert f"{NORM2:.3f}" == f"{np.linalg.norm(X2R):.3f}" == "1.118"

# ---- section 2: relative position, 2-D toy then full 96 dims
Q2, K2 = np.array([1.0, 0.5]), np.array([0.6, -0.8])
QN2, KN2 = float(np.linalg.norm(Q2)), float(np.linalg.norm(K2))
QANG, KANG = math.atan2(Q2[1], Q2[0]), math.atan2(K2[1], K2[0])


def score2(m, n):
    return float(rot2(Q2, m * TOY) @ rot2(K2, n * TOY))


REL2 = [(2, 5), (10, 13), (100, 103)]
for m_, n_ in REL2:
    assert f"{score2(m_, n_):.3f}" == "1.100"
assert f"{score2(2, 6):.3f}" == "0.853"
GAP2 = math.degrees((KANG + 5 * TOY) - (QANG + 2 * TOY))
assert f"{GAP2:.1f}" == "10.3" and f"{QN2 * KN2 * math.cos(math.radians(GAP2)):.3f}" == "1.100"

_r = np.random.default_rng(5)
QV, KV = _r.standard_normal(D), _r.standard_normal(D)


def full_score(m, n, f=rope):
    return float(f(QV, m) @ f(KV, n))


REL96 = [(3, 10), (103, 110), (1003, 1010), (4003, 4010)]
S96 = f"{full_score(3, 10):.3f}"
assert all(f"{full_score(a, b):.3f}" == S96 for a, b in REL96) and S96 == "-6.909"
S96_FAR = full_score(3, 50)
assert f"{S96_FAR:.3f}" == "-21.855"

# ---- section 3: frequency table
TAB_I = [0, 8, 16, 24, 32, 40, 47]
TAB_TH = ["1", "0.1", "0.01", "0.001", "0.0001", "0.00001", "0.0000013"]
for i, s in zip(TAB_I, TAB_TH):
    assert abs(TH[i] - float(s)) / TH[i] < 0.03
TAB_DEG = ["57.3°", "5.73°", "0.573°", "0.0573°", "0.0057°", "0.00057°", "0.000076°"]
for i, s in zip(TAB_I, TAB_DEG):
    v = float(s[:-1]); assert abs(math.degrees(TH[i]) - v) / v < 0.01
TAB_PER = ["6.3 步", "63 步", "628 步", "6283 步", "6.3 万步", "63 万步", "471 万步"]
assert [f"{PERIOD[0]:.1f}", f"{PERIOD[8]:.0f}", f"{PERIOD[16]:.0f}", f"{PERIOD[24]:.0f}",
        f"{PERIOD[32] / 1e4:.1f}", f"{PERIOD[40] / 1e4:.0f}", f"{PERIOD[47] / 1e4:.0f}"] == \
       ["6.3", "63", "628", "6283", "6.3", "63", "471"]
CLK = [0, 8, 16]
MCLK = 44
assert [f"{math.degrees(MCLK * TH[i]):.0f}" for i in CLK] == ["2521", "252", "25"]
assert int(MCLK * TH[0] // (2 * np.pi)) == 7 and f"{math.degrees(MCLK * TH[0]) - 7 * 360:.0f}" == "1"

# ---- section 4: toy head d = 8, base 1e4, position 1
X8 = np.array([0.5, -1.0, 0.3, 0.8, 1.0, 0.4, -0.6, 0.2])
TH8 = 1e4 ** (-np.arange(0, 8, 2) / 8)
assert np.allclose(TH8, [1, 0.1, 0.01, 0.001])
RH8 = np.concatenate([-X8[4:], X8[:4]])
COS8 = np.tile(np.cos(TH8), 2)
SIN8 = np.tile(np.sin(TH8), 2)
OUT8 = X8 * COS8 + RH8 * SIN8
assert np.allclose(OUT8, rope(X8, 1, TH8))
assert [f"{v:.3f}" for v in COS8[:4]] == ["0.540", "0.995", "1.000", "1.000"]
assert [f"{v:.3f}" for v in SIN8[:4]] == ["0.841", "0.100", "0.010", "0.001"]
assert f"{X8[0] * COS8[0]:.3f}" == "0.270" and f"{RH8[0] * SIN8[0]:.3f}" == "-0.841" and f"{OUT8[0]:.3f}" == "-0.571"
assert abs(0.270 - 0.841 + 0.571) < 1e-9
assert f"{X8[4] * COS8[0]:.3f}" == "0.540" and f"{X8[0] * SIN8[0]:.3f}" == "0.421" and f"{OUT8[4]:.3f}" == "0.961"
assert abs(0.540 + 0.421 - 0.961) < 1e-9
PERM8 = np.r_[0:8:2, 1:8:2]
assert list(PERM8) == [0, 2, 4, 6, 1, 3, 5, 7]
IL8 = rope_il(X8, 1, TH8)
assert np.abs(rope(X8[PERM8], 1, TH8) - IL8[PERM8]).max() < 1e-12
DIFF8 = float(np.abs(OUT8 - IL8).max())
assert f"{DIFF8:.2f}" == "1.68"
S96_IL = full_score(3, 10, rope_il)
assert f"{S96_IL:.3f}" == "-14.033" and f"{full_score(103, 110, rope_il):.3f}" == "-14.033"

# ---- section 5: rotate before projection breaks it; rotating v breaks shift invariance; KV offset
WQ = _r.standard_normal((D, D)) / np.sqrt(D)
WK = _r.standard_normal((D, D)) / np.sqrt(D)
XQ, XK = _r.standard_normal(D), _r.standard_normal(D)
PRE = [float((WQ @ rope(XQ, a)) @ (WK @ rope(XK, b))) for a, b in [(3, 10), (103, 110)]]
POST = [float(rope(WQ @ XQ, a) @ rope(WK @ XK, b)) for a, b in [(3, 10), (103, 110)]]
assert [f"{v:.2f}" for v in PRE] == ["-5.24", "-2.45"]
assert f"{POST[0]:.2f}" == f"{POST[1]:.2f}" == "-6.63"
QS, KS, VS = _r.standard_normal((4, D)), _r.standard_normal((4, D)), _r.standard_normal((4, D))


def attn_out(p0, rot_v):
    pos = np.arange(4) + p0
    q = rope(QS[3], pos[3])
    ks = np.array([rope(KS[j], pos[j]) for j in range(4)])
    sc = ks @ q / np.sqrt(D)
    a = np.exp(sc - sc.max()); a /= a.sum()
    vs = np.array([rope(VS[j], pos[j]) for j in range(4)]) if rot_v else VS
    return a @ vs


DV0 = float(np.abs(attn_out(0, False) - attn_out(100, False)).max())
DV1 = float(np.abs(attn_out(0, True) - attn_out(100, True)).max())
assert DV0 < 1e-9 and f"{DV1:.2f}" == "2.40"
KV_OK, KV_BAD = full_score(30, 5), full_score(0, 5)
assert f"{KV_OK:.2f}" == "-23.43" and f"{KV_BAD:.2f}" == "-9.99"


# ---- section 6: long-range decay and unseen angles
def decay(delta, base):
    th = base ** (-np.arange(0, D, 2) / D)
    return float(np.cos(delta * th).mean())        # ⟨1, R_Δ 1⟩ / d


DEC6, DEC4 = decay(1000, 1e6), decay(1000, 1e4)
assert (f"{DEC6:.2f}", f"{DEC4:.2f}") == ("0.52", "0.19")
TURNS0 = (TRAIN - 1) * TH[0] / (2 * np.pi)
assert f"{TURNS0:.0f}" == "326"
I30 = 30
A_TRAIN, A_LONG = (TRAIN - 1) * TH[I30], (LONG - 1) * TH[I30]
assert (f"{math.degrees(A_TRAIN):.0f}", f"{math.degrees(A_LONG):.0f}") == ("21", "334")
LL_UNSEEN = int((2 * np.pi / 1e4 ** (-np.arange(0, 128, 2) / 128) > 4096).sum())
assert LL_UNSEEN == 18

# ---- section 7: PI, NTK, YaRN for 2048 → 32768 (s = 16)
assert f"{(LONG - 1) / SF:.1f}" == "2047.9" and f"{math.degrees(TH[0] / SF):.1f}" == "3.6"
NTK_BASE = BASE * SF ** (D / (D - 2))
assert f"{NTK_BASE:.2e}" == "1.70e+07"
TH_NTK = NTK_BASE ** (-np.arange(0, D, 2) / D)
NTK_F = TH_NTK / TH
assert np.allclose(NTK_F, SF ** (-2 * np.arange(HALF) / (D - 2)))
NTK_SHOW = [0, 16, 32, 47]
assert [f"{NTK_F[i]:.3f}" for i in NTK_SHOW] == ["1.000", "0.389", "0.151", "0.063"] and abs(NTK_F[47] - 1 / 16) < 1e-12
_inv = lambda b: (D * math.log(TRAIN / (b * 2 * math.pi))) / (2 * math.log(BASE))
Y_LOW, Y_HIGH = max(math.floor(_inv(32)), 0), min(math.ceil(_inv(1)), HALF - 1)
assert (Y_LOW, Y_HIGH) == (8, 21) and Y_HIGH == FIRST_UNSEEN
RAMP = np.clip((np.arange(HALF) - Y_LOW) / max(Y_HIGH - Y_LOW, 0.001), 0, 1)
YSCALE = 1 - RAMP + RAMP / SF
assert TRAIN / PERIOD[8] >= 32 and TRAIN / PERIOD[21] < 1
RATIO = (LONG - 1) / (TRAIN - 1)
R_ORIG = np.full(HALF, RATIO)
R_PI = R_ORIG / SF
R_NTK = R_ORIG * NTK_F
R_YARN = R_ORIG * YSCALE
assert f"{RATIO:.0f}" == "16" and np.allclose(R_PI, 1, atol=1e-3)
assert f"{R_NTK[21]:.1f}" == "4.6" and f"{R_NTK[40]:.1f}" == "1.5" and np.allclose(R_YARN[21:], R_PI[21:])
assert np.all(R_NTK[FIRST_UNSEEN:-1] > 1.0)


# ================================================================ drawing helpers
def tint(c, t):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), t)


def lab(text, size=26, color=INK, **kw):
    return T(text, size=size, color=color, **kw)


def vrow(vals, color, w=1.12, h=0.5, size=22, t=0.3):
    return VGroup(*[cell(v, w, h, fill=tint(color, t), stroke=color, size=size) for v in vals]).arrange(RIGHT, buff=0.06)


def mbox(label, w, h, color, size=24, fill=0.18, mono=True):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fill)
    t = (M if mono else T)(label, size=size, color=INK)
    assert t.width <= w * 0.94, label
    return VGroup(r, t.move_to(r))


def card(head, lines, color, size=26, width=12.0):
    h = T(head, size=26, color=color, weight=BOLD)
    body = [T(l, size=size, color=c) for l, c in lines]
    g = VGroup(h, *body).arrange(DOWN, buff=0.24, aligned_edge=LEFT)
    if g.width > width:
        assert width / g.width >= 24 / size, head
        g.scale_to_fit_width(width)
    fr = SurroundingRectangle(g, color=color, buff=0.3, corner_radius=0.12, stroke_width=2.5)
    fr.set_fill(PANEL, opacity=0.97)
    return VGroup(fr, g)


def misc(wrong, rights):
    return card("常见误解", [("✗  " + wrong, INK)] + [(("✓  " if i == 0 else "    ") + r, VC) for i, r in enumerate(rights)], RED)


def interview(*lines):
    return card("面试这样答", [(l, INK) for l in lines], OC)


def unit(a):
    return np.array([math.cos(a), math.sin(a), 0.0])


def hand(center, length, ang, color, sw=6):
    c = np.array(center, dtype=float)
    return Arrow(c, c + length * unit(ang), buff=0, color=color, stroke_width=sw,
                 max_tip_length_to_length_ratio=0.18, tip_length=0.22)


def dial(center, R, color=LINE):
    c = Circle(radius=R, color=color, stroke_width=2).move_to(center)
    dot = Dot(center, radius=0.05, color=INK)
    tick = Line(np.array(center) + RIGHT * (R - 0.12), np.array(center) + RIGHT * (R + 0.06), color=INK, stroke_width=2)
    return VGroup(c, tick, dot)


def pair_row(names, color, y, x=0.0, w=0.82):
    return VGroup(*[cell(n, w, 0.5, fill=tint(color, 0.25), stroke=color, size=22) for n in names]
                  ).arrange(RIGHT, buff=0.1).move_to([x, y, 0])


class RopeVideo(Explainer):
    VIDEO_NAME = "rope"

    def sayq(self, text, first, *rest, extra=0.0):
        """One caption, several animation phases in sequence; time = max(reading time + extra, animations)."""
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

    def show_card(self, text, cd, extra=2.0):
        self.say(text, FadeIn(cd, shift=UP * 0.15), run_time=0.8, extra=extra)

    def construct(self):
        only = os.environ.get("ROPE_ONLY")     # draft helper: ROPE_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("RoPE：用旋转写进位置", "一对数的旋转 · 只看相对距离 · 频率 · 配对约定 · 外推")
        secs = [self.s_pair, self.s_relative, self.s_freq, self.s_head, self.s_where, self.s_extrap, self.s_scale]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "每对维度在位置 m 转 m·θᵢ，θᵢ = base^(−2i/d)",
            "R_mᵀ R_n = R_(n−m)：绝对位置的旋转，得到相对位置的打分",
            "投影、拆头之后只转 q 和 k：不加在 embedding 上，也不碰 v",
            "interleaved 和 rotate_half 只差一次排列，权重和代码必须一致",
            "慢维度训练时没转满一圈，所以原版 RoPE 外推很差",
            "PI 压位置，NTK 改 base，YaRN 按维度分段插值",
        ])

    # ================================================================ 1
    def s_pair(self):
        self.section("为什么用旋转：先转一对数", "1")
        f0 = M("score(m, n) = q_m · k_n", 32, INK).move_to([0, 2.3, 0])
        goal = lab("希望：分数只取决于两个词隔多远，n − m", 28, OC).move_to([0, 1.5, 0])
        self.sayq("注意力只用 q·k 打分。理想：分数只看两个词隔多远。",
                  ([FadeIn(f0, shift=DOWN * 0.15)], 0.6), ([FadeIn(goal)], 0.5))
        f1 = M("(q + p_m) · (k + p_n)", 30, INK).move_to([0, 0.45, 0])
        parts = VGroup(M("= q·k", 30, INK), M("+ q·p_n", 30, RED), M("+ p_m·k", 30, RED), M("+ p_m·p_n", 30, RED)
                       ).arrange(RIGHT, buff=0.3).move_to([0, -0.4, 0])
        self.say("老办法：把位置向量 p 加到输入上。", FadeIn(f1, shift=UP * 0.1), run_time=0.8)
        bad = lab("后三项含 p_m、p_n 本身：绝对位置混进了打分", 28, RED).move_to([0, -1.3, 0])
        self.sayq("展开后有三项含 p_m、p_n：绝对位置混进来了。",
                  ([FadeIn(parts[0])], 0.4), ([LaggedStart(*[FadeIn(p) for p in parts[1:]], lag_ratio=0.3)], 0.9),
                  ([FadeIn(bad)], 0.4), extra=0.5)
        new = lab("RoPE：不加，而是转    q → R_m q     k → R_n k", 30, QC).move_to([0, -2.05, 0])
        self.say("RoPE 不加，而是按位置把 q、k 转一个角度。", FadeIn(new, shift=UP * 0.1))
        self.wipe()

        # ---- worked rotation of one pair
        C = np.array([-3.6, -0.15, 0])
        sc = 1.75
        ax = VGroup(Line(C + LEFT * 2.2, C + RIGHT * 2.2, color=LINE, stroke_width=2),
                    Line(C + DOWN * 1.9, C + UP * 2.2, color=LINE, stroke_width=2))
        axl = VGroup(M("x0", 22, INK).next_to(C + RIGHT * 2.2, DOWN, buff=0.1),
                     M("x1", 22, INK).next_to(C + UP * 2.2, LEFT, buff=0.1))
        a0 = math.atan2(X2[1], X2[0])
        ang = ValueTracker(0.0)
        vec = always_redraw(lambda: hand(C, NORM2 * sc, a0 + ang.get_value(), QC))
        ghost = hand(C, NORM2 * sc, a0, QC).set_opacity(0.35)
        arc = always_redraw(lambda: Arc(radius=0.75, start_angle=a0, angle=max(ang.get_value(), 1e-3), arc_center=C,
                                        color=OC, stroke_width=4))
        xr = 0.4
        r0 = lab(f"玩具：这一对每走一步转 θ = {TOY_DEG}°", 26, OC).move_to([xr, 2.5, 0], aligned_edge=LEFT)
        r1 = M("x = (1.0, 0.5)    位置 m = 2", 26, QC).move_to([xr, 1.85, 0], aligned_edge=LEFT)
        self.say(f"看一对数 x = (1.0, 0.5)，在位置 2，每步转 {TOY_DEG}°。",
                 FadeIn(ax), FadeIn(axl), FadeIn(vec), FadeIn(r0), FadeIn(r1), run_time=1.0)
        r2 = M(f"φ = m·θ = 2 × {TOY_DEG}° = 60°", 26, INK).move_to([xr, 1.2, 0], aligned_edge=LEFT)
        r3 = M(f"cos φ = {C60:.3f}    sin φ = {S60:.3f}", 26, INK).move_to([xr, 0.6, 0], aligned_edge=LEFT)
        self.add(ghost)
        self.sayq("位置 2 转 60°：cos = 0.500，sin = 0.866。",
                  ([FadeIn(r2)], 0.5), ([ang.animate.set_value(PHI), FadeIn(arc), FadeIn(r3)], 1.4))
        r4 = M("x0′ = x0·cos φ − x1·sin φ", 26, INK).move_to([xr, -0.15, 0], aligned_edge=LEFT)
        r4b = M(f"= {X2[0] * C60:.3f} − {X2[1] * S60:.3f} = {X2R[0]:.3f}", 26, QC).move_to([xr + 0.86, -0.7, 0], aligned_edge=LEFT)
        r5 = M("x1′ = x1·cos φ + x0·sin φ", 26, INK).move_to([xr, -1.4, 0], aligned_edge=LEFT)
        r5b = M(f"= {X2[1] * C60:.3f} + {X2[0] * S60:.3f} = {X2R[1]:.3f}", 26, QC).move_to([xr + 0.86, -1.95, 0], aligned_edge=LEFT)
        self.sayq("新的 x0′ 算出来是 0.067。",
                  ([FadeIn(r4)], 0.5), ([FadeIn(r4b, shift=RIGHT * 0.1)], 0.5), extra=0.8)
        self.sayq("新的 x1′ 算出来是 1.116。",
                  ([FadeIn(r5)], 0.5), ([FadeIn(r5b, shift=RIGHT * 0.1)], 0.5), extra=0.8)
        tip = Dot(C + np.array([X2R[0], X2R[1], 0]) * sc, radius=0.07, color=OC)
        tipl = M(f"({X2R[0]:.3f}, {X2R[1]:.3f})", 24, OC).next_to(tip, RIGHT, buff=0.15)
        ln = lab(f"长度：转前 {NORM2:.3f}，转后 {NORM2:.3f}", 26, VC).move_to([C[0], -2.5, 0])
        self.say(f"长度转前转后都是 {NORM2:.3f}：旋转只改方向，不改大小。",
                 FadeIn(tip), FadeIn(tipl), FadeIn(ln), run_time=0.8, extra=0.5)
        for mob in (vec, arc):
            mob.clear_updaters()
        self.wipe()
        self.show_card("面试先讲清它和加法位置编码的区别。", interview(
            "加法位置编码：q·k 展开后有含绝对位置的交叉项",
            "RoPE：按位置 m 把 q、k 的每对维度转 m·θ 角",
            "旋转是乘法、不改长度，也不增加任何参数"))

    # ================================================================ 2
    def s_relative(self):
        self.section("推导：打分只看 n − m", "2")
        x0, xn = -6.2, 0.9
        L = [M("score = (R_m q)ᵀ (R_n k)", 30, INK),
             M("      = qᵀ R_mᵀ R_n k", 30, INK),
             M("      = qᵀ R_(−m) R_n k", 30, INK),
             M("      = qᵀ R_(n−m) k", 30, QC)]
        N = [lab("q 转 m·θ，k 转 n·θ，再点积", 26, INK), lab("转置拆开，顺序反过来", 26, INK),
             lab("旋转矩阵的转置 = 反着转", 26, INK), lab("两次旋转，角度相加", 26, QC)]
        for i, (l, n) in enumerate(zip(L, N)):
            l.move_to([x0, 2.4 - 0.8 * i, 0], aligned_edge=LEFT)
            n.move_to([xn, 2.4 - 0.8 * i, 0], aligned_edge=LEFT)
        eqx = L[0][5].get_left()[0]           # glyph 5 of "score = ..." is the "="
        for l in L[1:]:
            l.shift(RIGHT * (eqx - l[0].get_left()[0]))
        self.say("推导：q 转 R_m，k 转 R_n，再点积。",
                 FadeIn(L[0]), FadeIn(N[0]), run_time=0.8)
        self.say("第二步：转置拆开，顺序反过来。",
                 FadeIn(L[1], shift=DOWN * 0.1), FadeIn(N[1]), run_time=0.8, extra=0.5)
        rm = M("R(φ) =", 26, INK)
        rg = matrix([["cos φ", "−sin φ"], ["sin φ", "cos φ"]], w=1.35, h=0.5, size=22, fill=tint(QC, 0.2))
        rt = M("R(φ)ᵀ =", 26, INK)
        rtg = matrix([["cos φ", "sin φ"], ["−sin φ", "cos φ"]], w=1.35, h=0.5, size=22, fill=tint(OC, 0.25))
        req = M("= R(−φ)", 26, OC)
        mats = VGroup(rm, rg, rt, rtg, req).arrange(RIGHT, buff=0.25).move_to([0, -1.1, 0])
        self.sayq("第三步：转置只是 sin 变号，等于反着转。",
                  ([FadeIn(L[2], shift=DOWN * 0.1), FadeIn(N[2])], 0.6), ([FadeIn(mats, shift=UP * 0.1)], 0.7), extra=1.0)
        self.say("第四步：倒转 m 步再正转 n 步，合起来转 n − m 步。",
                 FadeIn(L[3], shift=DOWN * 0.1), FadeIn(N[3]), FadeOut(mats), run_time=0.8, extra=0.5)
        concl = lab("m、n 只以 n − m 的形式出现：这就是相对位置编码", 28, OC).move_to([0, -1.2, 0])
        self.say("m、n 只以 n − m 出现：位置是绝对的，打分是相对的。",
                 FadeIn(concl, shift=UP * 0.1), Indicate(L[3], color=QC, scale_factor=1.05), run_time=0.9, extra=1.0)
        self.wipe()

        # ---- 2-D check on a dial
        C = np.array([-3.6, -0.1, 0])
        R = 2.1
        sc = 1.7
        s = ValueTracker(0)
        circ = dial(C, R)
        qh = always_redraw(lambda: hand(C, QN2 * sc, QANG + (2 + s.get_value()) * TOY, QC))
        kh = always_redraw(lambda: hand(C, KN2 * sc, KANG + (5 + s.get_value()) * TOY, KC))

        def arc_mob():
            a0 = QANG + (2 + s.get_value()) * TOY
            return Arc(radius=0.6, start_angle=a0, angle=math.radians(GAP2), arc_center=C, color=OC, stroke_width=4)
        arc = always_redraw(arc_mob)
        xr = 0.6
        ql = always_redraw(lambda: M(f"q = (1.0, 0.5)   在 m = {2 + int(round(s.get_value()))}", 26, QC)
                           .move_to([xr, 2.45, 0], aligned_edge=LEFT))
        kl = always_redraw(lambda: M(f"k = (0.6, −0.8)  在 n = {5 + int(round(s.get_value()))}", 26, KC)
                           .move_to([xr, 1.85, 0], aligned_edge=LEFT))
        gl = VGroup(M(f"夹角 = {GAP2:.1f}°", 26, OC), M(f"点积 = {score2(2, 5):.3f}", 26, OC)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([xr, 1.0, 0], aligned_edge=LEFT)
        self.say("验证：θ = 30°，q 在位置 2，k 在位置 5。",
                 FadeIn(circ), FadeIn(qh), FadeIn(kh), FadeIn(arc), FadeIn(ql), FadeIn(kl), FadeIn(gl), run_time=1.0)
        self.say("两个一起往后挪 8 步：夹角一直是 10.3°。",
                 s.animate(rate_func=linear).set_value(8), run_time=4.0)
        tab = VGroup()
        for a, b in REL2:
            tab.add(M(f"({a}, {b})".ljust(11) + f"→ {score2(a, b):.3f}", 26, INK))
        tab.add(M("(2, 6)".ljust(11) + f"→ {score2(2, 6):.3f}", 26, RED))
        tab.arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([xr, -0.95, 0], aligned_edge=LEFT)
        self.say("距离都是 3，点积都是 1.100；距离 4 就变成 0.853。",
                 LaggedStart(*[FadeIn(t, shift=LEFT * 0.2) for t in tab], lag_ratio=0.3), run_time=1.6, extra=0.5)
        for mob in (qh, kh, arc, ql, kl):
            mob.clear_updaters()
        self.wipe()

        # ---- full 96-dim head
        hd = lab("MiniMind 一个头：96 维 = 48 对，随机 q、k", 28, INK).move_to([0, 2.45, 0])
        rows = VGroup()
        for a, b in REL96:
            rows.add(M(f"(m, n) = ({a}, {b})".ljust(23) + f"距离 7   打分 {num(full_score(a, b), 3)}", 26, INK))
        rows.add(M("(m, n) = (3, 50)".ljust(23) + f"距离 47  打分 {num(S96_FAR, 3)}", 26, RED))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([0, 0.2, 0])
        self.say("真实的头：96 维、48 对，随机 q 和 k。", FadeIn(hd), run_time=0.7)
        self.say(f"距离都是 7，打分都是 {num(full_score(3, 10), 3)}；距离 47 就变了。",
                 LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.25), run_time=1.8, extra=0.8)
        self.wipe()
        self.show_card("面试必问：证明它是相对位置编码。", interview(
            "⟨R_m q, R_n k⟩ = qᵀ R_mᵀ R_n k = qᵀ R_(n−m) k",
            "关键：旋转矩阵正交，R_mᵀ = R_(−m)，旋转可以合并",
            "所以用绝对位置的旋转，实现了相对位置的打分"))

    # ================================================================ 3
    def s_freq(self):
        self.section("频率 θᵢ：快针和慢针", "3")
        f = M("θᵢ = base^(−2i/d)     i = 0, 1, …, d/2 − 1", 30, OC).move_to([0, 2.4, 0])
        f2 = M("MiniMind：d = 96，base = 1e6  →  θᵢ = 10^(−i/8)", 28, INK).move_to([0, 1.55, 0])
        self.say("第 i 对的频率：θᵢ = base^(−2i/d)。", FadeIn(f, shift=DOWN * 0.1), run_time=0.8)
        self.say("MiniMind：d = 96，base = 1e6，化简成 10^(−i/8)。", FadeIn(f2), run_time=0.8, extra=0.5)
        self.wipe()

        cx = [-5.2, -2.6, 0.6, 3.9]
        heads = ["第 i 对", "θᵢ（弧度 / 步）", "每步转", "转一圈要"]
        hdr = VGroup(*[lab(h, 26, QC, weight=BOLD).move_to([x, 2.55, 0]) for h, x in zip(heads, cx)])
        rows = VGroup()
        for k_, i in enumerate(TAB_I):
            y = 1.9 - 0.6 * k_
            c = VC if PERIOD[i] < TRAIN else RED
            rows.add(VGroup(M(str(i), 26, INK).move_to([cx[0], y, 0]), M(TAB_TH[k_], 26, INK).move_to([cx[1], y, 0]),
                            M(TAB_DEG[k_], 26, INK).move_to([cx[2], y, 0]), T(TAB_PER[k_], 26, c).move_to([cx[3], y, 0])))
        self.say("第 0 对每步转 1 弧度，57.3°，6.3 步一圈。",
                 FadeIn(hdr), FadeIn(rows[0], shift=RIGHT * 0.2), run_time=0.9, extra=0.5)
        self.say("每往后 8 对，频率降 10 倍。",
                 LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows[1:4]], lag_ratio=0.3), run_time=1.4)
        self.say("最后一对转一圈要 471 万步。",
                 LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows[4:]], lag_ratio=0.3), run_time=1.2, extra=0.5)
        self.say("绿色在 2048 步内转得满一圈，红色转不满。",
                 *[Indicate(r[3], color=(VC if PERIOD[i] < TRAIN else RED), scale_factor=1.08) for r, i in zip(rows, TAB_I)],
                 run_time=1.2, extra=0.5)
        self.wipe()

        # ---- three clocks
        m = ValueTracker(0)
        xs = [-4.3, 0, 4.3]
        cols = [QC, KC, VC]
        cy, R = -0.55, 1.2
        clocks = VGroup(*[dial([x, cy, 0], R) for x in xs])
        labels = VGroup(*[M(f"第 {i} 对  θ = {TAB_TH[k_]}", 24, cols[k_]).move_to([xs[k_], cy + R + 0.38, 0])
                          for k_, i in enumerate(CLK)])
        hands = VGroup(*[always_redraw(lambda k_=k_, i=i: hand([xs[k_], cy, 0], R * 0.9, PI / 2 + m.get_value() * TH[i], cols[k_]))
                         for k_, i in enumerate(CLK)])
        degs = VGroup(*[always_redraw(lambda k_=k_, i=i: M(f"累计 {math.degrees(m.get_value() * TH[i]):.0f}°", 24, INK)
                                      .move_to([xs[k_], cy - R - 0.38, 0])) for k_, i in enumerate(CLK)])
        mlab = always_redraw(lambda: M(f"位置 m = {int(round(m.get_value()))}", 30, OC).move_to([0, 2.5, 0]))
        self.say("画成三根指针：第 0、8、16 对。",
                 FadeIn(clocks), FadeIn(labels), FadeIn(hands), FadeIn(degs), FadeIn(mlab), run_time=1.0)
        self.say(f"m 走到 {MCLK}：快针转了 7 圈多，慢针才 25°。",
                 m.animate(rate_func=linear).set_value(MCLK), run_time=5.0)
        for mob in (hands, degs, mlab):
            mob.clear_updaters()
        w0 = lab("7 圈 + 1°：和 m = 0 几乎重合", 24, RED).move_to([xs[0], 1.55, 0])
        w2 = lab("25°：和 m = 0 明显不同", 24, VC).move_to([xs[2], 1.55, 0])
        self.say("快针几乎回到原点：单看它，分不清 0 和 44。",
                 FadeOut(mlab), FadeIn(w0), Indicate(clocks[0], color=RED, scale_factor=1.05), run_time=0.9, extra=0.5)
        self.say("慢针一眼分开：近处靠快针，远处靠慢针。", FadeIn(w2), run_time=0.8, extra=0.5)
        self.wipe()
        self.show_card("面试这样答频率设计。", interview(
            "θᵢ = base^(−2i/d)：i 小转得快管近处，i 大转得慢管远处",
            "只用一个频率会绕圈重合，多频率合起来才分得清远近",
            "周期几何级数排开：6.3 步到 471 万步，每个尺度都有人管"))

    # ================================================================ 4
    def s_head(self):
        self.section("放进一个头：配对约定与 cos/sin 缓存", "4")
        names = [f"x{i}" for i in range(8)]
        xr = 1.1
        r1 = pair_row(names, KC, 1.75, x=xr)
        r2 = pair_row(names, QC, -0.55, x=xr)
        a1 = VGroup(*[ArcBetweenPoints(r1[2 * i].get_top() + UP * 0.03, r1[2 * i + 1].get_top() + UP * 0.03, angle=-PI / 1.6,
                                       color=KC, stroke_width=3) for i in range(4)])
        a2 = VGroup(*[ArcBetweenPoints(r2[i].get_bottom() + DOWN * 0.03, r2[i + 4].get_bottom() + DOWN * 0.03, angle=PI / 3.2,
                                       color=[QC, KC, VC, OC][i], stroke_width=3) for i in range(4)])
        l1 = lab("interleaved", 28, KC, weight=BOLD).move_to([-4.1, 1.75, 0], aligned_edge=RIGHT)
        l2 = lab("rotate_half", 28, QC, weight=BOLD).move_to([-4.1, -0.55, 0], aligned_edge=RIGHT)
        d1 = lab("相邻两维一对：Meta 原版 LLaMA，复数乘法写法", 26, INK).move_to([xr, 0.95, 0])
        d2 = lab("第 i 维配第 i + d/2 维：HF、Qwen、MiniMind", 26, INK).move_to([xr, -2.2, 0])
        self.say("代码里哪两维配成一对？有两种约定。", FadeIn(r1), FadeIn(r2), run_time=0.8)
        self.say("interleaved：相邻两维一对，Meta 原版 LLaMA。",
                 FadeIn(l1), LaggedStart(*[Create(a) for a in a1], lag_ratio=0.25), FadeIn(d1), run_time=1.2)
        self.say("rotate_half：前一半配后一半，HF、MiniMind 用它。",
                 FadeIn(l2), LaggedStart(*[Create(a) for a in a2], lag_ratio=0.25), FadeIn(d2), run_time=1.2)
        self.wipe()

        # ---- toy head, rotate_half, worked numbers
        xl = -3.6
        top = lab("玩具：d = 8，base = 1e4，θ = 1、0.1、0.01、0.001，位置 m = 1", 26, OC).move_to([0.6, 2.75, 0])

        def row(vals, color, y, name, t=0.3):
            r = vrow(vals, color, t=t).move_to([xl + 0.15, y, 0], aligned_edge=LEFT)
            l = M(name, 24, color).move_to([xl, y, 0], aligned_edge=RIGHT)
            return VGroup(l, r)
        rx = row([num(v, 1) for v in X8], QC, 2.05, "x")
        rr = row([num(v, 1) for v in RH8], PURPLE, 1.4, "rotate_half(x)")
        rc = row([f"{v:.3f}" for v in COS8], CYAN, 0.75, "cos", t=0.22)
        rs = row([f"{v:.3f}" for v in SIN8], LIME, 0.1, "sin", t=0.22)
        self.say("玩具：d = 8，四对 θ = 1、0.1、0.01、0.001，位置 1。",
                 FadeIn(top), FadeIn(rx), run_time=0.8, extra=0.5)
        self.say("rotate_half：后一半取负挪到前面。",
                 TransformFromCopy(rx[1], rr[1]), FadeIn(rr[0]), run_time=1.2, extra=0.5)
        bx = SurroundingRectangle(VGroup(rc[1][0], rc[1][4]), color=OC, buff=0.04)
        self.sayq("cos、sin 前后两半相同：第 0、4 维是同一对。",
                  ([FadeIn(rc), FadeIn(rs)], 0.8),
                  ([Create(SurroundingRectangle(rc[1][0], color=OC, buff=0.04)),
                    Create(SurroundingRectangle(rc[1][4], color=OC, buff=0.04))], 0.6), extra=0.5)
        calc = M(f"x′[0] = 0.5 × {COS8[0]:.3f} + (−1.0) × {SIN8[0]:.3f} = 0.270 − 0.841 = {num(OUT8[0], 3)}", 24, INK
                 ).move_to([0.3, -0.62, 0])
        ro = row([num(v, 3) for v in OUT8], OC, -1.35, "x′", t=0.4)
        self.say("x′ = x⊙cos + rotate_half(x)⊙sin：第 0 维 −0.571。",
                 FadeIn(calc, shift=UP * 0.1), run_time=0.8, extra=1.0)
        self.say("8 维都这样算，得到 x′。",
                 FadeIn(ro[0]), LaggedStart(*[FadeIn(c) for c in ro[1]], lag_ratio=0.1), run_time=1.2)
        chk = lab(f"第 0 对 (x0, x4) 转 1 弧度：x′[4] = 1.0 × 0.540 + 0.5 × 0.841 = {OUT8[4]:.3f}", 26, VC
                  ).move_to([0.3, -2.1, 0])
        self.say("这正是 (x0, x4) 这一对转了 1 弧度。",
                 FadeIn(chk), Indicate(ro[1][0], color=VC), Indicate(ro[1][4], color=VC), run_time=0.9, extra=0.8)
        self.wipe()

        # ---- cache shapes
        b1 = mbox("cos、sin 表  [32768, 96]", 5.0, 0.8, CYAN, size=26, mono=False).move_to([-3.4, 2.1, 0])
        b2 = mbox("按位置切  [T, 96]", 3.8, 0.8, CYAN, size=26, mono=False).move_to([3.0, 2.1, 0])
        b3 = mbox("q  [B, T, 8 头, 96]", 4.6, 0.8, QC, size=26, mono=False).move_to([-3.4, 0.1, 0])
        b4 = mbox("k  [B, T, 4 头, 96]", 4.6, 0.8, KC, size=26, mono=False).move_to([3.0, 0.1, 0])
        ar = arrow(b1.get_right(), b2.get_left(), color=CYAN)
        ar3 = arrow(b2.get_bottom(), b3.get_top() + RIGHT * 1.2, color=CYAN)
        ar4 = arrow(b2.get_bottom(), b4.get_top(), color=CYAN)
        n1 = lab("cos、sin 只和位置有关：初始化时预计算一次，存成 buffer", 26, INK).move_to([0, -1.2, 0])
        n2 = lab("[T, 96] 插一维变 [T, 1, 96]，广播到每个 batch、每个头", 26, INK).move_to([0, -1.9, 0])
        self.sayq("cos、sin 只看位置：预计算一张表，按位置切出 [T, 96]。",
                  ([FadeIn(b1), FadeIn(n1)], 0.6), ([GrowArrow(ar), FadeIn(b2)], 0.6))
        self.say("广播到每个 batch、每个头：q 的 8 头、k 的 4 头共用一张。",
                 GrowArrow(ar3), GrowArrow(ar4), FadeIn(b3), FadeIn(b4), FadeIn(n2), run_time=1.0)
        self.wipe()

        # ---- conventions are a permutation apart
        e1 = M("rotate_half(x)  对比  interleaved(x)", 28, INK).move_to([0, 2.4, 0])
        e1b = lab(f"同一个 x、同一个位置，直接比：最大差 {DIFF8:.2f}", 28, RED).move_to([0, 1.7, 0])
        e2 = M("perm = [0, 2, 4, 6, 1, 3, 5, 7]", 28, OC).move_to([0, 0.75, 0])
        e3 = M("rotate_half(x[perm]) = interleaved(x)[perm]", 28, VC).move_to([0, 0.05, 0])
        e3b = lab("先把维度排一下，两种结果完全相同：差 0.000", 28, VC).move_to([0, -0.65, 0])
        self.say(f"两种约定直接比：结果不同，最大差 {DIFF8:.2f}。", FadeIn(e1), FadeIn(e1b), run_time=0.8)
        e4 = lab("所以两种都对：W_Q、W_K 按哪种约定训练，学到的就是哪种排布", 26, INK).move_to([0, -1.6, 0])
        self.sayq("先排一下维度，两者完全相同：只差一次排列。",
                  ([FadeIn(e2)], 0.5), ([FadeIn(e3), FadeIn(e3b)], 0.6), ([FadeIn(e4)], 0.5), extra=1.5)
        self.wipe()
        mc = misc("配对方式随便选，反正数学上等价",
                  ["checkpoint 和代码必须用同一种约定",
                   "Meta 权重转 HF 时要重排 W_Q、W_K 的行",
                   f"混用不报错、形状全对：打分 {num(full_score(3, 10), 3)} 变成 {num(S96_IL, 3)}"]).move_to([0, 0.35, 0])
        self.show_card("常见误解：混用约定不报错，打分却悄悄变了。", mc, extra=2.5)
        self.wipe()
        self.show_card("面试这样答实现细节。", interview(
            "x′ = x⊙cos + rotate_half(x)⊙sin，cos、sin 前后两半相同",
            "cos、sin 预计算成 [max_len, d]，按位置切片，广播到 batch 和头",
            "两种配对只差一次排列；加载别家权重时必须对齐"))

    # ================================================================ 5
    def s_where(self):
        self.section("只转 q、k：在投影之后、按头", "5")
        ys = [2.2, 1.25, 0.3]
        xb = mbox("x", 0.9, 0.7, XC, size=28).move_to([-6.0, ys[1], 0])
        ws = [mbox(n, 1.2, 0.62, c, size=24) for n, c in (("W_Q", QC), ("W_K", KC), ("W_V", VC))]
        hs = [mbox("拆成头", 1.6, 0.62, c, size=24, mono=False) for c in (QC, KC, VC)]
        rs = [mbox("RoPE", 1.5, 0.62, OC, size=24), mbox("RoPE", 1.5, 0.62, OC, size=24)]
        for i, y in enumerate(ys):
            ws[i].move_to([-4.4, y, 0]); hs[i].move_to([-2.4, y, 0])
        rs[0].move_to([-0.3, ys[0], 0]); rs[1].move_to([-0.3, ys[1], 0])
        nv = lab("不转", 26, VC, weight=BOLD).move_to([-0.3, ys[2], 0])
        scb = mbox("q·k → softmax", 3.0, 1.5, SC, size=24).move_to([2.75, (ys[0] + ys[1]) / 2, 0])
        ob = mbox("× v", 1.2, 0.62, VC, size=26).move_to([5.3, ys[2], 0])
        arws = [arrow(xb.get_right(), ws[i].get_left(), sw=2.5) for i in range(3)]
        arws += [arrow(ws[i].get_right(), hs[i].get_left(), sw=2.5) for i in range(3)]
        arws += [arrow(hs[0].get_right(), rs[0].get_left(), sw=2.5), arrow(hs[1].get_right(), rs[1].get_left(), sw=2.5),
                 arrow(rs[0].get_right(), scb.get_left() + UP * 0.45, sw=2.5), arrow(rs[1].get_right(), scb.get_left() + DOWN * 0.45, sw=2.5),
                 arrow(hs[2].get_right(), nv.get_left(), sw=2.5), arrow(nv.get_right(), ob.get_left(), sw=2.5),
                 arrow(scb.get_bottom(), ob.get_top() + LEFT * 0.3, sw=2.5)]
        self.sayq("RoPE 加在哪？先投影，再拆成头，然后才转。",
                  ([FadeIn(xb), *[GrowArrow(a) for a in arws[:3]], *[FadeIn(w) for w in ws]], 0.7),
                  ([*[GrowArrow(a) for a in arws[3:6]], *[FadeIn(h) for h in hs]], 0.6),
                  ([GrowArrow(arws[6]), GrowArrow(arws[7]), *[FadeIn(r) for r in rs]], 0.6))
        nl = lab("每一层都转；每个头用同一张 cos、sin，各转自己的 96 维", 26, INK).move_to([0, -0.9, 0])
        self.sayq("只转 q 和 k，v 不动；每层都转，每个头各转各的。",
                  ([GrowArrow(arws[8]), GrowArrow(arws[9]), FadeIn(scb), GrowArrow(arws[10]), FadeIn(nv)], 0.7),
                  ([GrowArrow(arws[11]), GrowArrow(arws[12]), FadeIn(ob), FadeIn(nl)], 0.6), extra=0.5)
        self.wipe()

        # ---- why not before the projection
        p1 = M("(W_Q R_m x)ᵀ (W_K R_n x) = xᵀ R_mᵀ (W_Qᵀ W_K) R_n x", 28, INK).move_to([0, 2.35, 0])
        p2 = lab("W_Qᵀ W_K 夹在两个旋转中间，R_mᵀ 和 R_n 碰不到一起", 28, RED).move_to([0, 1.55, 0])
        self.say("为什么不先转 x 再投影？W_Q、W_K 会夹在旋转中间。", FadeIn(p1), run_time=0.8, extra=0.5)
        self.say("矩阵和旋转不能交换：R_m、R_n 合不到一起。", FadeIn(p2), run_time=0.7)
        t1 = VGroup(lab("先转 x，再投影", 26, RED),
                    M(f"(3, 10) → {num(PRE[0])}", 26, INK), M(f"(103, 110) → {num(PRE[1])}", 26, INK)
                    ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([-3.0, -0.4, 0])
        t2 = VGroup(lab("先投影，再转 q、k", 26, VC),
                    M(f"(3, 10) → {num(POST[0])}", 26, INK), M(f"(103, 110) → {num(POST[1])}", 26, INK)
                    ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([3.0, -0.4, 0])
        self.say(f"距离同为 7：先转再投影，分数 {num(PRE[0])} 对 {num(PRE[1])}，不再相等。",
                 FadeIn(t1, shift=UP * 0.1), FadeIn(t2, shift=UP * 0.1), run_time=1.0, extra=1.0)
        self.wipe()

        # ---- why not v
        v1 = M("o = Σ a_j v_j", 30, VC).move_to([-3.2, 2.35, 0])
        v1b = lab("位置信息已经在权重 aⱼ 里", 26, INK).move_to([2.4, 2.35, 0])
        v2 = M("若 v 也转：o = Σ a_j R_j v_j", 30, RED).move_to([-2.4, 1.45, 0])
        v2b = lab("R_j 带着绝对位置 j", 26, RED).move_to([3.6, 1.45, 0])
        self.say("为什么不转 v？位置信息已经在权重 a 里了。", FadeIn(v1), FadeIn(v1b), run_time=0.8)
        self.say("v 也转的话，每个 vⱼ 带着绝对位置 j 进输出。", FadeIn(v2), FadeIn(v2b), run_time=0.8)
        u1 = lab("4 个 token 整体往后平移 100 个位置：", 26, INK).move_to([0, 0.4, 0])
        u2 = VGroup(lab("v 不转：输出差", 28, VC), M(f"{DV0:.3f}", 30, VC)).arrange(RIGHT, buff=0.3).move_to([-3.0, -0.45, 0])
        u3 = VGroup(lab("v 也转：输出差", 28, RED), M(f"{DV1:.2f}", 30, RED)).arrange(RIGHT, buff=0.3).move_to([3.0, -0.45, 0])
        self.say(f"整句平移 100 位：v 不转输出不变，v 也转差 {DV1:.2f}。",
                 FadeIn(u1), FadeIn(u2), FadeIn(u3), run_time=0.9, extra=1.0)
        self.wipe()

        # ---- KV cache offset
        c1 = lab("KV cache 里存的是已经转好的 k", 28, KC).move_to([0, 2.3, 0])
        c2 = lab("新 token 的位置 = past_len，不是 0", 28, OC).move_to([0, 1.55, 0])
        self.say("KV cache 存转好的 k；新 token 按 past_len 转。",
                 FadeIn(c1), FadeIn(c2), run_time=0.8)
        c3 = VGroup(lab("q 在位置 30、k 在位置 5", 26, INK), M(f"→ {num(KV_OK)}", 28, VC)).arrange(RIGHT, buff=0.4).move_to([0, 0.4, 0])
        c4 = VGroup(lab("忘了偏移，q 按位置 0 转", 26, INK), M(f"→ {num(KV_BAD)}", 28, RED)).arrange(RIGHT, buff=0.4).move_to([0, -0.35, 0])
        c4.align_to(c3, LEFT)
        c5 = lab("头几个 token 还正常，后面越来越乱", 26, RED).move_to([0, -1.2, 0])
        self.say(f"忘了偏移：打分从 {num(KV_OK)} 变成 {num(KV_BAD)}。",
                 FadeIn(c3), FadeIn(c4), FadeIn(c5), run_time=0.9, extra=0.8)
        self.wipe()
        mc = misc("RoPE 和 sinusoidal 一样，加在 embedding 上",
                  ["在每一层、投影之后，把 q、k 乘上旋转", "不加参数，也不碰 v"]).move_to([0, 0.35, 0])
        self.show_card("常见误解：RoPE 不加在 embedding 上，也不碰 v。", mc, extra=1.5)
        self.wipe()
        self.show_card("面试追问：为什么只加在 q、k？", interview(
            "相对位置性质只在 q·k 这个内积里成立",
            "v 若也转，输出会混进绝对位置，平移整句结果就变了",
            "位置投影、拆头之后转；KV cache 时按 past_len 偏移"))

    # ================================================================ 6
    def s_extrap(self):
        self.section("远程衰减，以及外推为什么会坏", "6")
        x0, x1, y0, y1 = -5.0, 5.8, -2.0, 2.0
        vlo, vhi = -0.3, 1.0
        lmax = math.log10(LONG)

        def P(delta, v):
            return np.array([x0 + (x1 - x0) * math.log10(delta) / lmax, y0 + (y1 - y0) * (v - vlo) / (vhi - vlo), 0])
        ax = VGroup(Line([x0, y0, 0], [x1, y0, 0], color=LINE, stroke_width=2), Line([x0, y0, 0], [x0, y1, 0], color=LINE, stroke_width=2))
        zero = DashedLine(P(1, 0), P(LONG, 0), color=LINE, stroke_width=2)
        ticks = VGroup()
        for dlt, tl in [(1, "1"), (10, "10"), (100, "100"), (1000, "1K"), (10000, "10K"), (LONG, "32K")]:
            p = P(dlt, vlo)
            ticks.add(Line(p, p + DOWN * 0.1, color=LINE), M(tl, 20, INK).move_to(p + DOWN * 0.32))
        for v in [0, 0.5, 1.0]:
            ticks.add(M(f"{v:g}", 20, INK).next_to(P(1, v), LEFT, buff=0.15))
        ttl = lab("q = k = 全 1 时，打分随距离 Δ 的变化", 26, INK).move_to([0.4, 2.65, 0])
        self.say("令 q = k = 全 1，看打分随距离 Δ 怎么变。",
                 FadeIn(ax), FadeIn(zero), FadeIn(ticks), FadeIn(ttl), run_time=1.0)
        xs = sorted(set(int(round(10 ** (lmax * k / 400))) for k in range(401)))

        def curve(base, color):
            return VMobject(color=color, stroke_width=3).set_points_as_corners([P(dl, decay(dl, base)) for dl in xs])
        c6, c4 = curve(1e6, QC), curve(1e4, KC)
        l6 = lab("base = 1e6（MiniMind）", 24, QC).move_to([2.4, 1.6, 0], aligned_edge=LEFT)
        l4 = lab("base = 1e4（LLaMA-1）", 24, KC).next_to(l6, DOWN, buff=0.2, aligned_edge=LEFT)
        d6 = Dot(P(1000, DEC6), color=QC, radius=0.08)
        d4 = Dot(P(1000, DEC4), color=KC, radius=0.08)
        self.say(f"震荡下降：Δ = 1000 时只剩 {DEC6:.2f}，远处天然得分低。",
                 Create(c6), FadeIn(l6), FadeIn(d6), run_time=2.5)
        self.say(f"base = 1e4 掉得更快，只剩 {DEC4:.2f}：长上下文因此调大 base。",
                 Create(c4), FadeIn(l4), FadeIn(d4), run_time=2.0, extra=0.5)
        self.wipe()

        # ---- unseen angles
        R = 1.15
        cA, cB = np.array([-4.3, -0.35, 0]), np.array([-0.6, -0.35, 0])
        dA, dB = dial(cA, R), dial(cB, R)
        seenA = Circle(radius=R, stroke_width=0, fill_color=VC, fill_opacity=0.3).move_to(cA)
        tA = lab("第 0 对", 26, VC).move_to(cA + UP * (R + 0.35))
        bA = lab(f"训练时转了 {TURNS0:.0f} 圈", 24, INK).move_to(cA + DOWN * (R + 0.35))
        hA = hand(cA, R * 0.9, 0.6, VC)
        self.say(f"训练只到 2048：第 0 对转了 {TURNS0:.0f} 圈，角度全见过。",
                 FadeIn(dA), FadeIn(seenA), FadeIn(tA), FadeIn(bA), FadeIn(hA), run_time=1.0)
        seenB = AnnularSector(inner_radius=0, outer_radius=R, angle=A_TRAIN, start_angle=0, fill_color=VC, fill_opacity=0.45,
                              stroke_width=0).move_arc_center_to(cB)
        newB = AnnularSector(inner_radius=0, outer_radius=R, angle=A_LONG - A_TRAIN, start_angle=A_TRAIN, fill_color=RED,
                             fill_opacity=0.3, stroke_width=0).move_arc_center_to(cB)
        tB = lab(f"第 {I30} 对", 26, RED).move_to(cB + UP * (R + 0.35))
        bB = lab(f"训练只见过 0°～{math.degrees(A_TRAIN):.0f}°", 24, INK).move_to(cB + DOWN * (R + 0.35))
        ang = ValueTracker(A_TRAIN)
        hB = always_redraw(lambda: hand(cB, R * 0.9, ang.get_value(), RED if ang.get_value() > A_TRAIN + 1e-3 else VC))
        self.sayq(f"第 {I30} 对训练只转到 {math.degrees(A_TRAIN):.0f}°，推到 32K 要转到 {math.degrees(A_LONG):.0f}°。",
                  ([FadeIn(dB), FadeIn(seenB), FadeIn(tB), FadeIn(bB), FadeIn(hB)], 0.8),
                  ([ang.animate.set_value(A_LONG), FadeIn(newB)], 2.5), extra=0.3)
        hB.clear_updaters()
        rt = VGroup(lab("红色这一大片角度", 26, RED), lab("训练时从没出现过", 26, RED)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        rt.move_to([2.0, -0.35, 0], aligned_edge=LEFT)
        self.say("红色这片角度，训练时从没出现过。", FadeIn(rt), run_time=0.7)
        sq = VGroup(*[Square(0.2, stroke_width=0, fill_color=(VC if i < FIRST_UNSEEN else RED), fill_opacity=0.9) for i in range(HALF)])
        sq.arrange(RIGHT, buff=0.04).move_to([0.3, 2.5, 0])
        sl = M("i = 0", 22, INK).next_to(sq, LEFT, buff=0.15)
        sr = M("47", 22, INK).next_to(sq, RIGHT, buff=0.15)
        leg = lab(f"从第 {FIRST_UNSEEN} 对起共 {N_UNSEEN} 对：周期超过 2048，没转满一圈", 26, RED).move_to([0.3, 1.9, 0])
        self.say(f"周期超过 2048 的：从第 {FIRST_UNSEEN} 对起共 {N_UNSEEN} 对。",
                 LaggedStart(*[FadeIn(q) for q in sq], lag_ratio=0.02), FadeIn(sl), FadeIn(sr), FadeIn(leg), run_time=1.5, extra=0.5)
        self.wipe()
        mc = misc("RoPE 是相对位置编码，所以天生能外推",
                  ["原版 RoPE 外推很差：超过训练长度，困惑度迅速上升",
                   "能外推的是 PI、NTK、YaRN 这些改进"]).move_to([0, 0.35, 0])
        self.show_card("常见误解：「RoPE 天生能外推」。", mc, extra=2.5)
        self.wipe()
        self.show_card("面试这样答外推问题。", interview(
            "第 i 对的周期是 2π/θᵢ；周期超过训练长度的低频对没转满一圈",
            "推理更长时它们给出没见过的角度，这才是外推坏的原因",
            "高频对早就转满很多圈，更长也没问题"))

    # ================================================================ 7
    def s_scale(self):
        self.section("PI、NTK、YaRN：把慢针压回见过的角度", "7")
        g = lab("目标：训练 2048，推理 32768，放大 s = 16 倍", 30, OC).move_to([0, 2.45, 0])
        self.say("目标：训练 2048，推理 32768，放大 16 倍。", FadeIn(g, shift=DOWN * 0.1), run_time=0.7)
        pi1 = VGroup(lab("PI", 30, QC, weight=BOLD), M("m → m / 16", 30, INK)).arrange(RIGHT, buff=0.5).move_to([-3.3, 1.45, 0])
        pi2 = M(f"32767 / 16 = {(LONG - 1) / SF:.1f}  < 2048", 28, VC).move_to([2.6, 1.45, 0])
        self.say("PI：位置除以 16，32767 变成 2047.9，回到训练范围。",
                 FadeIn(pi1), FadeIn(pi2), run_time=0.8, extra=0.5)
        pi3 = lab(f"代价：第 0 对相邻两词只差 {math.degrees(TH[0] / SF):.1f}°，原来是 57.3°", 28, RED).move_to([0, 0.55, 0])
        pi4 = lab("近处被挤在一起，分辨率变粗，需要再微调", 28, RED).move_to([0, -0.15, 0])
        self.say(f"代价：第 0 对相邻两词只差 {math.degrees(TH[0] / SF):.1f}°，近处挤在一起。",
                 FadeIn(pi3), FadeIn(pi4), run_time=0.8, extra=0.5)
        self.wipe()

        n1 = VGroup(lab("NTK", 30, KC, weight=BOLD), M("base′ = base · s^(d/(d−2))", 30, INK)).arrange(RIGHT, buff=0.5).move_to([0, 2.45, 0])
        n2 = M(f"= 1e6 × 16^(96/94) ≈ {NTK_BASE / 1e7:.2f}e7", 30, KC).move_to([0, 1.7, 0])
        self.sayq(f"NTK：位置不动，base 放大到约 {NTK_BASE / 1e7:.2f}e7。",
                  ([FadeIn(n1)], 0.6), ([FadeIn(n2)], 0.6), extra=0.5)
        n3 = M("θᵢ′ = θᵢ · 16^(−2i/94)", 30, INK).move_to([0, 0.85, 0])
        fx = [-4.5, -1.5, 1.5, 4.5]
        frow = VGroup(*[VGroup(M(f"第 {i} 对", 24, INK), cell("× 1/16" if i == 47 else f"× {NTK_F[i]:.3f}", 1.6, 0.55, fill=tint(KC, 0.15 + 0.6 * k_ / 3),
                                                              stroke=KC, size=24)).arrange(DOWN, buff=0.15).move_to([x, -0.35, 0])
                        for k_, (i, x) in enumerate(zip(NTK_SHOW, fx))])
        self.sayq("第 0 对 ×1 不动，第 47 对 ×1/16，等于 PI。",
                  ([FadeIn(n3)], 0.5), ([LaggedStart(*[FadeIn(f_, shift=UP * 0.1) for f_ in frow], lag_ratio=0.25)], 1.0), extra=0.8)
        n4 = lab(f"高频几乎不动，最低频被插值；但第 40 对仍超出训练角度 {R_NTK[40]:.1f} 倍", 26, OC).move_to([0, -1.7, 0])
        self.say(f"但中间偏慢的没压够：第 40 对仍超出 {R_NTK[40]:.1f} 倍。", FadeIn(n4), run_time=0.7, extra=0.5)
        self.wipe()

        # ---- YaRN scale factors
        gx0, gx1, gy0, gy1 = -4.6, 5.8, -1.9, 1.3

        def G(i, v):
            return np.array([gx0 + (gx1 - gx0) * (i + 0.5) / HALF, gy0 + (gy1 - gy0) * v, 0])
        axes = VGroup(Line([gx0, gy0, 0], [gx1, gy0, 0], color=LINE, stroke_width=2), Line([gx0, gy0, 0], [gx0, gy1, 0], color=LINE, stroke_width=2))
        dots = VGroup(*[Dot(G(i, YSCALE[i]), radius=0.06, color=OC) for i in range(HALF)])
        yl = VGroup(M("× 1", 22, INK).next_to(G(-0.5, 1), LEFT, buff=0.15), M("× 1/16", 22, INK).next_to(G(-0.5, 1 / 16), LEFT, buff=0.15))
        xl = VGroup(M(f"i = {Y_LOW}", 22, VC).move_to(G(Y_LOW, 0) + DOWN * 0.35), M(f"i = {Y_HIGH}", 22, RED).move_to(G(Y_HIGH, 0) + DOWN * 0.35),
                    M("47", 22, INK).move_to(G(47, 0) + DOWN * 0.35), M("0", 22, INK).move_to(G(0, 0) + DOWN * 0.35))
        yt = lab("YaRN：每对频率的缩放系数", 28, OC).move_to([0.6, 2.5, 0])
        self.say(f"YaRN 分三段：前 {Y_LOW} 对不动，第 {Y_HIGH} 对起除以 16。",
                 FadeIn(axes), FadeIn(yl), FadeIn(xl), FadeIn(yt), LaggedStart(*[FadeIn(d_) for d_ in dots], lag_ratio=0.02), run_time=1.8, extra=0.5)
        z1 = lab("2048 步内转满 32 圈以上：不动", 24, VC).move_to(G(Y_LOW, 1) + UP * 0.45 + RIGHT * 0.6)
        z2 = lab("一圈都转不满：按 PI 插值", 24, RED).move_to(G(34, 1 / 16) + UP * 0.55)
        self.say("分界看圈数：转满 32 圈不动，一圈都不满的全插值。",
                 FadeIn(z1), FadeIn(z2), run_time=0.8, extra=0.8)
        self.wipe()

        # ---- ratio chart: max angle at 32K / max angle seen in training
        hx0, hx1, hy0, hy1 = -4.4, 3.2, -2.05, 2.0
        lmin, lmax = math.log2(0.5), math.log2(24)

        def H(i, v):
            return np.array([hx0 + (hx1 - hx0) * (i + 0.5) / HALF, hy0 + (hy1 - hy0) * (math.log2(v) - lmin) / (lmax - lmin), 0])
        danger = Rectangle(width=H(47.5, 1)[0] - H(FIRST_UNSEEN - 0.5, 1)[0], height=hy1 - hy0, stroke_width=0,
                           fill_color=RED, fill_opacity=0.12).move_to([(H(47.5, 1)[0] + H(FIRST_UNSEEN - 0.5, 1)[0]) / 2, (hy0 + hy1) / 2, 0])
        hax = VGroup(Line([hx0, hy0, 0], [hx1, hy0, 0], color=LINE, stroke_width=2), Line([hx0, hy0, 0], [hx0, hy1, 0], color=LINE, stroke_width=2))
        one = DashedLine(H(-0.5, 1), H(47.5, 1), color=INK, stroke_width=2)
        yt2 = VGroup(*[M(f"{v}", 20, INK).next_to(H(-0.5, v), LEFT, buff=0.12) for v in (1, 4, 16)])
        ttl = lab("推理最大角度 ÷ 训练最大角度", 26, INK).move_to([-0.6, 2.6, 0])
        dl = lab("危险区：没转满一圈的对", 24, RED).move_to(danger.get_bottom() + UP * 0.3)

        def line(vals, color):
            return VMobject(color=color, stroke_width=4).set_points_as_corners([H(i, v) for i, v in enumerate(vals)])
        lo, lp, ln, ly = line(R_ORIG, INK), line(R_PI * 1.0, QC), line(R_NTK, KC), line(R_YARN, OC)
        lp.shift(DOWN * 0.04)
        ly.shift(UP * 0.04)
        legx = 3.7
        leg = VGroup(lab("原版", 26, INK), lab("PI", 26, QC), lab("NTK", 26, KC), lab("YaRN", 26, OC)
                     ).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([legx, 0.3, 0], aligned_edge=LEFT)
        self.say("汇总：推理最大角度 ÷ 训练最大角度，大于 1 就没见过。",
                 FadeIn(hax), FadeIn(one), FadeIn(yt2), FadeIn(ttl), FadeIn(danger), FadeIn(dl), run_time=1.0, extra=0.5)
        self.say("原版全是 16 倍；PI 全压到 1，连高频也压了。",
                 Create(lo), FadeIn(leg[0]), Create(lp), FadeIn(leg[1]), run_time=1.6)
        self.say(f"NTK 平滑下降，危险区里还在 {R_NTK[-1]:.0f} 到 {R_NTK[FIRST_UNSEEN]:.1f} 倍。",
                 Create(ln), FadeIn(leg[2]), run_time=1.4)
        self.say("YaRN 高频不动，危险区正好压到 1。",
                 Create(ly), FadeIn(leg[3]), run_time=1.4, extra=0.8)
        self.wipe()
        self.show_card("面试这样答三种扩展方法。", interview(
            "PI：位置除以 s，全部插值，近处分辨率下降，需要微调",
            "NTK：base 乘 s^(d/(d−2))，高频不动、最低频等于 PI",
            "YaRN：按每对转了几圈分三段：不动、线性过渡、按 PI 插值",
            "长上下文还会调大 base 续训：LLaMA-3 5e5，Qwen2.5 1e6"), extra=3.0)
