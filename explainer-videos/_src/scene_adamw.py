import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math

# =====================================================================================
# data. Toy loss f = ½(x² + 25y²) from (−8, 2.5), the same as the chapter and its animation.
# Every number drawn on screen is computed (and asserted) below.
# =====================================================================================
LAM = np.array([1.0, 25.0])
P0 = np.array([-8.0, 2.5])


def fq(p):
    return float(0.5 * (LAM * p ** 2).sum())


def run_sgd(lr, n, mu=0.0, nesterov=False):
    """θ ← θ − lr·d,  b = μ b + g (PyTorch: b₁ = g₁);  Nesterov d = g + μ b"""
    p, b, P, G, B = P0.copy(), None, [P0.copy()], [], []
    for _ in range(n):
        g = LAM * p
        if mu:
            b = g.copy() if b is None else mu * b + g
            d = g + mu * b if nesterov else b
        else:
            d = g
        p = p - lr * d
        P.append(p.copy()); G.append(g); B.append(None if b is None else b.copy())
    return np.array(P), np.array(G), (np.array(B) if mu else None)


def run_adam(lr, n, b1=0.9, b2=0.999, eps=1e-8, gscale=1.0):
    p, m, v = P0.copy(), np.zeros(2), np.zeros(2)
    P, rec = [P0.copy()], []
    for t in range(1, n + 1):
        g = gscale * LAM * p
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        u = -lr * mh / (np.sqrt(vh) + eps)
        p = p + u
        P.append(p.copy()); rec.append(dict(g=g, m=m.copy(), v=v.copy(), mh=mh, vh=vh, u=u))
    return np.array(P), rec


def num(x, nd=2):
    s = f"{x:.{nd}f}"
    return ("−" + s[1:]) if s.startswith("-") else s


def sgn(x, nd=2):
    s = num(x, nd)
    return s if s.startswith("−") else "+" + s


# ---- section 1: SGD on the valley (notebook cells 3, 5)
GD07, _, _ = run_sgd(0.07, 60)
GD01, _, _ = run_sgd(0.01, 60)
GD081, _, _ = run_sgd(0.081, 30)
assert np.allclose(GD07[1], [-7.44, -1.875]) and np.allclose(GD07[2, 1], 1.40625)
assert f"{fq(P0):.0f}" == "110" and f"{fq(GD081[30]):.0f}" == "344"
assert f"{fq(GD01[60]):.2f}" == "9.58"
assert f"{1 - 0.07:.2f}" == "0.93" and f"{1 - 0.07 * 25:.2f}" == "-0.75"
assert f"{abs(1 - 0.081 * 25):.3f}" == "1.025" and f"{1 - 0.01:.2f}" == "0.99" and 2 / 25 == 0.08


def steps_to_tol(lam2, tol=1e-6):
    lam = np.array([1.0, lam2]); p = np.array([1.0, 1.0]); lr = 2 / (1 + lam2)
    f0 = 0.5 * (lam * p * p).sum()
    for t in range(1, 200000):
        p = p - lr * lam * p
        if 0.5 * (lam * p * p).sum() < tol * f0:
            return t


KAPPA = [(10, steps_to_tol(10)), (25, steps_to_tol(25)), (100, steps_to_tol(100)), (1000, steps_to_tol(1000))]
assert [s for _, s in KAPPA] == [35, 87, 346, 3454]

# ---- section 2: momentum (notebook cells 9, 11)
MOM, MG, MB = run_sgd(0.01, 80, 0.9)
NES, _, _ = run_sgd(0.01, 80, 0.9, nesterov=True)
assert np.allclose(MOM[1] - MOM[0], [0.08, -0.625])
assert np.allclose(MG[1], [-7.92, 46.875]) and np.allclose(MB[1], [-15.12, 103.125])
assert f"{-0.01 * MB[1][0]:.3f}" == "0.151"
assert f"{fq(GD01[40]):.1f}" == "14.3" and f"{fq(MOM[40]):.2f}" == "0.78"
GY_ABS = float(np.abs(MG[:10, 1]).mean()); EMAY = float(np.abs(0.1 * MB[:10, 1]).mean())
assert f"{GY_ABS:.1f}" == "31.6" and f"{EMAY:.1f}" == "7.0"
KMAX = int(np.argmax(MOM[:, 0]))
assert KMAX == 35 and f"{MOM[KMAX, 0]:.2f}" == "1.23"
assert f"{fq(MOM[80]):.3f}" == "0.020" and f"{fq(NES[80]):.4f}" == "0.0039" and round(fq(MOM[80]) / fq(NES[80])) == 5
assert f"{0.01 / (1 - 0.9):.1f}" == "0.1" and f"{0.9 ** 10:.2f}" == "0.35"

# ---- section 3: RMSProp and Adam, first step (notebook cells 13, 19)
G1 = LAM * P0
assert list(G1) == [-8.0, 62.5] and f"{62.5 / 8:.1f}" == "7.8"
V_RMS = 0.01 * G1 ** 2
assert np.allclose(V_RMS, [0.64, 39.0625]) and np.allclose(np.sqrt(V_RMS), [0.8, 6.25])
assert np.allclose(G1 / np.sqrt(V_RMS), [-10.0, 10.0]) and math.sqrt(0.01) == 0.1
ADAM, AREC = run_adam(0.3, 60)
r0 = AREC[0]
assert np.allclose(r0["m"], [-0.8, 6.25]) and np.allclose(r0["v"], [0.064, 3.90625])
assert f"{r0['v'][1]:.3f}" == "3.906"
assert np.allclose(r0["mh"], G1) and np.allclose(np.sqrt(r0["vh"]), [8.0, 62.5])
assert np.allclose(r0["u"], [0.3, -0.3], atol=1e-6)
_, AREC100 = run_adam(0.3, 1, gscale=100.0)
assert np.allclose(AREC100[0]["u"], [0.3, -0.3], atol=1e-6)
assert f"{ADAM[60, 0]:.2f}" == "0.33" and f"{ADAM[60, 1]:.2f}" == "0.02"
assert [tuple(round(float(v), 3) for v in (ADAM[i + 1] - ADAM[i])) for i in range(2)] == [(0.3, -0.3), (0.3, -0.298)]

# ---- section 4: bias correction (notebook cell 15), ε (cell 17), β2 spike (cell 31)
B1, B2 = 0.9, 0.999
MT = {t: 1 - B1 ** t for t in (1, 2, 10)}
VT = {t: 1 - B2 ** t for t in (1, 2, 10)}
assert [f"{MT[t]:.3f}" for t in (1, 2, 10)] == ["0.100", "0.190", "0.651"]
assert [f"{VT[t]:.5f}" for t in (1, 2, 10)] == ["0.00100", "0.00200", "0.00996"] and VT[10] < 0.01


def nobc_mult(t):
    return (1 - B1 ** t) / math.sqrt(1 - B2 ** t)


assert f"{nobc_mult(1):.2f}" == "3.16" and f"{nobc_mult(10):.2f}" == "6.53" and f"{nobc_mult(1000):.2f}" == "1.26"
assert max(range(1, 200), key=nobc_mult) == 12 and nobc_mult(12) < 6.6


def eps_step(g, eps):
    return g / (g + eps)


EPS_ROWS = [("1e-3", "1e-8", eps_step(1e-3, 1e-8)), ("1e-6", "1e-8", eps_step(1e-6, 1e-8)), ("1e-6", "1e-5", eps_step(1e-6, 1e-5))]
assert [f"{r[2]:.3f}" for r in EPS_ROWS] == ["1.000", "0.990", "0.091"]


def b2sim(b2, steps=1000, n=200, seed=2, t0=400, t1=450, big=10.0):
    rng = np.random.default_rng(seed)
    m = np.zeros(n); v = np.zeros(n); R = []
    for t in range(1, steps + 1):
        s = big if t0 <= t - 1 < t1 else 1.0
        g = s * (0.3 + rng.standard_normal(n))
        m = 0.9 * m + 0.1 * g
        v = b2 * v + (1 - b2) * g * g
        u = (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + 1e-8)
        R.append(float(np.sqrt((u ** 2).mean())))
    return np.array(R)


R999, R95 = b2sim(0.999), b2sim(0.95)
PRE = R999[300:400].mean()
JUMP999 = R999[400:450].max() / PRE
JUMP95 = R95[400:450].max() / R95[300:400].mean()
assert f"{PRE:.2f}" == "0.37" and f"{JUMP999:.1f}" == "3.8" and f"{JUMP95:.1f}" == "1.3"
assert round(1 / (1 - 0.999)) == 1000 and round(1 / (1 - 0.95)) == 20
assert R999.max() < 1.6 and R95.max() < 1.6


# ---- section 5: AdamW vs Adam + L2 with pure-noise gradients (notebook cell 27)
def decay_demo(decoupled, steps=3000, n=50, seed=2, lr=1e-3, wd=1.0):
    rng = np.random.default_rng(seed)
    scale = np.array([10.0, 0.01])[:, None]
    p = np.ones((2, n)); m = np.zeros_like(p); v = np.zeros_like(p); H = [p.mean(1)]
    for t in range(1, steps + 1):
        g = scale * rng.standard_normal((2, n))
        if decoupled:
            p = p * (1 - lr * wd)                 # AdamW: θ ← θ − lr·λ·θ, outside m and v
        else:
            g = g + wd * p                        # Adam + L2: λθ goes into the gradient
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        p = p - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        H.append(p.mean(1))
    return np.array(H)


DW, DL = decay_demo(True), decay_demo(False)
assert f"{DL[1000, 0]:.2f}" == "0.91" and f"{DL[1000, 1]:.2f}" == "0.26"
assert f"{DW[1000, 0]:.2f}" == "0.37" and f"{DW[1000, 1]:.2f}" == "0.37" and f"{(1 - 1e-3) ** 1000:.2f}" == "0.37"
assert round(math.sqrt(101)) == 10 and f"{1e-3 / 10:.0e}" == "1e-04"
assert f"{3e-4 * 0.1:.0e}" == "3e-05" and f"{(1 - 3e-5) ** 10000:.2f}" == "0.74" and round((1 - (1 - 3e-5) ** 10000) * 100) == 26
assert DL.min() > -0.05 and DW.min() > -0.05 and DL.max() <= 1.0001

# ---- section 6: param groups (notebook cell 29) and optimizer memory (cell 42 / section 7.3)
GROUPS = [("decay 组", 28, "0.885M"), ("no_decay 组", 18, "0.821M")]
BYTES = [("参数", 2), ("梯度", 2), ("主权重", 4), ("m", 4), ("v", 4)]
assert sum(b for _, b in BYTES) == 16 and BYTES[3][1] + BYTES[4][1] == 8
assert 7e9 * 8 / 1e9 == 56 and 7e9 * 16 / 1e9 == 112 and 7e9 * 4 / 1e9 == 28


# ---- section 7: schedules (notebook cells 33, 36)
def get_lr(s, T, lr, warmup_ratio=0.0):          # MiniMind get_lr
    warm = max(1, int(warmup_ratio * T)) if warmup_ratio > 0 else 0
    if warm > 0 and s <= warm:
        return lr * s / warm
    ang = math.pi * (s - warm) / max(1, T - warm)
    return lr * (0.1 + 0.45 * (1 + math.cos(ang)))


def lr_wsd(s, T, peak, warm=0.05, decay=0.2, final=0.1):
    w, d0 = int(warm * T), int((1 - decay) * T)
    if s <= w:
        return peak * s / w
    if s <= d0:
        return peak
    return peak * (1 - (1 - final) * (s - d0) / (T - d0))


T6 = 1000
assert {s: round(get_lr(s, T6, 1.0, 0.05), 4) for s in [1, 25, 50, 525, 1000]} == {1: 0.02, 25: 0.5, 50: 1.0, 525: 0.55, 1000: 0.1}
assert round(lr_wsd(900, T6, 1.0), 4) == 0.55 and lr_wsd(800, T6, 1.0) == 1.0 and round(lr_wsd(1000, T6, 1.0), 4) == 0.1
assert round(0.1 + 0.45 * (1 + math.cos(math.pi * 0.5)), 4) == 0.55 and round(0.1 + 0.45 * (1 + math.cos(math.pi)), 4) == 0.1
assert f"{0.03 / 0.02:.1f}" == "1.5" and f"{1.497:.2f}" == "1.50"
VALS = [("constant 3e-3", 0.770, XC), ("cosine，不 warmup", 0.826, RED), ("warmup + cosine", 0.716, VC), ("WSD", 0.749, OC)]
assert min(VALS, key=lambda r: r[1])[0] == "warmup + cosine" and f"{0.826 - 0.716:.2f}" == "0.11"
assert int(0.2 * 200) == 40
assert f"{math.sqrt(4):.0f}" == "2" and f"{math.sqrt(8):.2f}" == "2.83"


# =====================================================================================
# drawing helpers
# =====================================================================================
class Frame2D:
    """maps data (x, y) into a screen rectangle"""

    def __init__(self, x0, x1, y0, y1, xr, yr):
        self.x0, self.x1, self.y0, self.y1, self.xr, self.yr = x0, x1, y0, y1, xr, yr

    def __call__(self, x, y):
        return np.array([self.x0 + (self.x1 - self.x0) * (x - self.xr[0]) / (self.xr[1] - self.xr[0]),
                         self.y0 + (self.y1 - self.y0) * (y - self.yr[0]) / (self.yr[1] - self.yr[0]), 0.0])

    def inside(self, x, y):
        return self.xr[0] <= x <= self.xr[1] and self.yr[0] <= y <= self.yr[1]


def contours(F, levels, color=LINE):
    g = VGroup()
    ts = np.linspace(0, 2 * np.pi, 600)
    for c in levels:
        a, b = math.sqrt(2 * c), math.sqrt(2 * c / 25)
        pts = [(a * math.cos(t), b * math.sin(t)) for t in ts]
        run = []
        for xy in pts + [None]:
            if xy is not None and F.inside(*xy):
                run.append(F(*xy))
            else:
                if len(run) > 2:
                    g.add(VMobject().set_points_as_corners(run).set_stroke(color, 2))
                run = []
    return g


def path_mob(F, P, color, sw=3.5, r=0.05):
    line = VMobject().set_points_as_corners([F(*p) for p in P]).set_stroke(color, sw).set_fill(opacity=0)
    dots = VGroup(*[Dot(F(*p), radius=r, color=color) for p in P])
    return line, dots


def polyline(pts, color, sw=3.5):
    return VMobject().set_points_as_corners(pts).set_stroke(color, sw).set_fill(opacity=0)


def axes_box(C, xr, yr):
    return VGroup(Line(C(xr[0], yr[0]), C(xr[1], yr[0]), color=LINE, stroke_width=2),
                  Line(C(xr[0], yr[0]), C(xr[0], yr[1]), color=LINE, stroke_width=2))


def at_left(m, x, y):
    return m.move_to([x, y, 0], aligned_edge=LEFT)


def callout(kind, text, y=-1.98, size=25):
    col = {"面试": QC, "误解": RED}[kind]
    tag = VGroup(RoundedRectangle(corner_radius=0.1, width=1.05, height=0.5, fill_color=col, fill_opacity=1, stroke_width=0),
                 T(kind, 24, BG, weight=BOLD))
    tag[1].move_to(tag[0])
    txt = T(text, size, INK)
    assert txt.width <= 11.0 * size / 22, text  # never shrink below size 22
    if txt.width > 11.0:
        txt.scale_to_fit_width(11.0)
    row = VGroup(tag, txt).arrange(RIGHT, buff=0.3)
    bg = RoundedRectangle(corner_radius=0.14, width=row.width + 0.6, height=0.78, fill_color=PANEL, fill_opacity=0.95,
                          stroke_color=col, stroke_width=2)
    row.move_to(bg)
    return VGroup(bg, row).move_to([0, y, 0])


def legend_line(col, text, dashed=False, size=24):
    ln = (DashedLine(ORIGIN, RIGHT * 0.5, color=col, stroke_width=4, dash_length=0.1) if dashed
          else Line(ORIGIN, RIGHT * 0.5, color=col, stroke_width=4))
    return VGroup(ln, T(text, size, col)).arrange(RIGHT, buff=0.15)


class AdamWVideo(Explainer):
    VIDEO_NAME = "adamw"

    def sayq(self, text, first, *rest, extra=0.0):
        """One caption, several animation phases in sequence; total time = max(reading time, animations)."""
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

    def construct(self):
        only = os.environ.get("ADAMW_ONLY")      # draft helper: ADAMW_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("从 SGD 到 AdamW，再到学习率调度", "动量 · Adam 的两个矩与偏差修正 · 解耦衰减 · warmup、cosine、WSD")
        secs = [self.sec_sgd, self.sec_momentum, self.sec_adam, self.sec_bias, self.sec_adamw,
                self.sec_groups, self.sec_sched]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "SGD：η 的上限看最陡方向，收敛速度看最平方向",
            "动量抵消震荡方向；Adam 用 √v 给每个坐标定尺度",
            "1 − βᵗ 抵消 0 初始化；ε 决定多小的梯度算噪声",
            "AdamW 把衰减移出梯度：每步乘 1 − lr·wd",
            "bias、norm 的 γ、embedding 通常不衰减；m、v 两份 fp32",
            "warmup 防早期满步长；cosine 定死总步数，WSD 可延长",
        ])

    # ------------------------------------------------------------------ valley panel
    def valley(self):
        F = Frame2D(-6.5, 0.5, -2.45, 2.9, (-9.0, 2.2), (-3.2, 3.2))
        panel = RoundedRectangle(corner_radius=0.1, width=7.2, height=5.55, stroke_color=LINE, stroke_width=1.5,
                                 fill_color=PANEL, fill_opacity=0.6).move_to([(F.x0 + F.x1) / 2, (F.y0 + F.y1) / 2, 0])
        cs = contours(F, [0.5, 2, 5, 10, 20, 35, 55, 80, 110])
        star = Star(5, outer_radius=0.16, inner_radius=0.07, color=OC, fill_opacity=1).move_to(F(0, 0))
        start = Dot(F(*P0), radius=0.08, color=INK)
        sl = M("起点 (−8, 2.5)", 22, INK).next_to(start, RIGHT, buff=0.15).shift(UP * 0.22)
        xl = T("x：平缓", 22, INK).move_to(F(0.6, -2.8))
        yl = T("y：陡 25 倍", 22, INK).move_to(F(-7.3, -2.8))
        return VGroup(panel, cs, star, start, sl, xl, yl), F

    # ------------------------------------------------------------------ 1
    def sec_sgd(self):
        self.section("病态山谷：SGD 为什么之字形", "1")
        base, F = self.valley()
        L = 1.05
        f1 = at_left(M("f = ½(x² + 25y²)", 26), L, 2.6)
        self.say("病态损失 f = ½(x² + 25y²)：y 方向比 x 陡 25 倍。", FadeIn(base), FadeIn(f1))
        g1 = at_left(M("g = (x, 25y)", 24), L, 2.1)
        g2 = at_left(M("起点 g = (−8, 62.5)", 24, OC), L, 1.65)
        self.say("梯度 g = (x, 25y)，起点处是 (−8, 62.5)。", FadeIn(g1), FadeIn(g2))

        hdr = at_left(M("SGD  η = 0.07", 24, QC), L, 0.95)
        sx = at_left(M("x ← (1 − η)·x   = 0.93·x", 24), L, 0.5)
        sy = at_left(M("y ← (1 − 25η)·y = −0.75·y", 24), L, 0.05)
        st = at_left(M("(−8, 2.5) → (−7.44, −1.875)", 24, OC), L, -0.4)
        l1, d1 = path_mob(F, GD07[:2], QC, sw=4, r=0.06)
        self.say("η = 0.07 走一步：x 乘 0.93，y 乘 −0.75，直接冲过谷底。",
                 FadeIn(hdr), FadeIn(sx), FadeIn(sy), FadeIn(st), Create(l1), FadeIn(d1), run_time=1.2, extra=0.8)

        line, dots = path_mob(F, GD07[:31], QC)
        seq = at_left(M("y：2.5 → −1.88 → 1.41 → …", 24), L, -0.4)
        self.say("y 的因子是负的，每步变号，在两壁间来回跳：这就是之字形。",
                 FadeOut(l1), FadeOut(d1), Create(line, rate_func=linear),
                 LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.1), ReplacementTransform(st, seq), run_time=2.6)
        lim = at_left(M("|1−25η| < 1  →  η < 0.08", 24, OC), L, -1.1)
        self.say("要稳定得 |1 − 25η| < 1，即 η < 0.08：上限由最陡方向定。", FadeIn(lim, shift=UP * 0.2), extra=0.6)

        bad = VGroup(at_left(M("η = 0.081：y ← −1.025·y", 24, RED), L, 0.95),
                     at_left(M("30 步：f 从 110 → 344", 24, RED), L, 0.5))
        self.say("η = 0.081 只超一点，y 每步放大 2.5%，30 步后 f 涨到 344。",
                 FadeOut(VGroup(hdr, sx, sy, seq)), line.animate.set_stroke(opacity=0.3), dots.animate.set_fill(opacity=0.3),
                 FadeIn(bad), run_time=1.0)
        gl, gd = path_mob(F, GD01, XC, sw=3, r=0.04)
        small = VGroup(at_left(M("η = 0.01：x ← 0.99·x", 24, XC), L, 0.95),
                       at_left(M("60 步：f 还有 9.58", 24, XC), L, 0.5))
        self.say("η 取 0.01 不跳了，可 x 每步只乘 0.99，60 步后 f 还有 9.58。",
                 FadeOut(bad), FadeIn(small), Create(gl, rate_func=linear), FadeIn(gd), run_time=1.6)
        self.wipe()

        ttl = T("用最优固定 η = 2/(1+κ)，把 f 降到初值的 1e-6", 26, INK).move_to([0, 2.55, 0])
        th = VGroup(T("条件数 κ", 24, XC).move_to([-2.6, 1.9, 0]), T("需要的步数", 24, XC).move_to([0.6, 1.9, 0]),
                    T("步数 / κ", 24, XC).move_to([3.6, 1.9, 0]))
        rows = VGroup()
        for i, (k, s) in enumerate(KAPPA):
            y = 1.3 - 0.55 * i
            col = OC if k == 25 else INK
            rows.add(VGroup(M(str(k), 26, col).move_to([-2.6, y, 0]), M(str(s), 26, col).move_to([0.6, y, 0]),
                            M(f"{s / k:.2f}", 26, col).move_to([3.6, y, 0])))
        self.say("两个方向的曲率之比叫条件数 κ：最优 η 下，步数和 κ 成正比。",
                 FadeIn(ttl), FadeIn(th), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.2),
                 run_time=1.6, extra=0.6)
        self.say("面试：上限看最陡方向，速度看最平方向，步数正比于 κ。",
                 FadeIn(callout("面试", "η 上限由最陡方向定（η < 2/λmax），收敛速度由最平方向定"), shift=UP * 0.2))

    # ------------------------------------------------------------------ 2
    def sec_momentum(self):
        self.section("动量：一致的方向累积，震荡的方向抵消", "2")
        base, F = self.valley()
        L = 1.05
        fm = VGroup(at_left(M("b ← μ·b + g", 26, KC), L, 2.6), at_left(M("θ ← θ − η·b", 26, INK), L, 2.1),
                    at_left(M("η = 0.01,  μ = 0.9", 24, INK), L, 1.6))
        self.say("动量：给参数一个速度 b，每步 b ← μ·b + g，再沿 b 走。", FadeIn(base), FadeIn(fm))
        s1 = VGroup(at_left(M("第 1 步  b = g = (−8, 62.5)", 24), L, 0.95),
                    at_left(M("Δθ = (+0.08, −0.625)", 24, OC), L, 0.5))
        self.say("η = 0.01、μ = 0.9：第 1 步 b 就是 g，和 SGD 一样。", FadeIn(s1))
        s2 = VGroup(at_left(M("第 2 步  g = (−7.92, 46.88)", 24), L, 0.95),
                    at_left(M("b = 0.9·b + g", 24), L, 0.5),
                    at_left(M("= (−15.12, 103.1)", 24), L + 0.9, 0.05),
                    at_left(M("x 的步子：0.08 → 0.151", 24, OC), L, -0.4))
        ss = at_left(M("稳态 b ≈ g/(1−μ) → 有效 η = 0.1", 24, KC), L, -0.95)
        self.sayq("第 2 步 b 叠上旧速度，x 的步子涨到 0.151：稳态有效 η 放大 10 倍。",
                  ([FadeOut(s1), FadeIn(s2)], 1.0), ([FadeIn(ss, shift=UP * 0.2)], 0.6), extra=0.8)

        ml, md = path_mob(F, MOM[:41], KC)
        gl, gd = path_mob(F, GD01[:41], XC, sw=3, r=0.04)
        res = VGroup(at_left(T("同样 η = 0.01，40 步后", 24, INK), L, 0.95),
                     at_left(M("不加动量  f = 14.3", 24, XC), L, 0.5),
                     at_left(M("加动量    f = 0.78", 24, KC), L, 0.05))
        self.say("同样 η = 0.01，40 步后的 f：不加动量 14.3，加了 0.78。",
                 FadeOut(s2), FadeOut(ss), Create(gl, rate_func=linear), FadeIn(gd), Create(ml, rate_func=linear),
                 LaggedStart(*[FadeIn(d) for d in md], lag_ratio=0.06), FadeIn(res), run_time=2.6)
        cancel = VGroup(at_left(T("前 10 步，y 方向平均幅度", 24, INK), L, -0.6),
                        at_left(M(f"梯度 |g_y|      {GY_ABS:.1f}", 24, INK), L, -1.05),
                        at_left(M(f"滑动平均        {EMAY:.1f}", 24, KC), L, -1.5))
        self.say(f"y 的梯度忽正忽负，平均后从 {GY_ABS:.1f} 压到 {EMAY:.1f}：抖动被抵消。",
                 FadeIn(cancel, shift=UP * 0.2), extra=0.6)
        ov = Dot(F(*MOM[KMAX]), radius=0.1, color=RED)
        ovl = at_left(M("红点：x 冲过 0，到 +1.23", 24, RED), L, -2.0)
        nes = VGroup(at_left(T("80 步后", 24, INK), L, 0.95),
                     at_left(M("动量      f = 0.020", 24, KC), L, 0.5),
                     at_left(M("Nesterov  f = 0.0039", 24, VC), L, 0.05))
        self.say("代价是冲过头再折回；Nesterov 提前刹车，80 步后 f 再低 5 倍。",
                 FadeIn(ov), FadeIn(ovl), FadeOut(res), FadeIn(nes), run_time=1.0, extra=0.5)
        self.wipe()
        self.say("面试：动量是梯度的滑动平均，同号方向加速，震荡方向抵消。",
                 FadeIn(callout("面试", "动量 = 梯度的滑动平均：一致方向累积，震荡方向抵消", y=0.3), shift=UP * 0.2))

    # ------------------------------------------------------------------ 3
    def sec_adam(self):
        self.section("RMSProp → Adam：每个坐标自己的步长", "3")
        gx0, sc = -5.2, 4.0 / 62.5
        rl = VGroup(M("x", 26, INK).move_to([-5.7, 1.9, 0]), M("y", 26, INK).move_to([-5.7, 1.1, 0]))
        bx = Rectangle(width=8 * sc, height=0.45, stroke_width=0, fill_color=QC, fill_opacity=0.85).move_to([gx0, 1.9, 0], aligned_edge=LEFT)
        by = Rectangle(width=62.5 * sc, height=0.45, stroke_width=0, fill_color=KC, fill_opacity=0.85).move_to([gx0, 1.1, 0], aligned_edge=LEFT)
        tx = M("|g| = 8", 24, QC).next_to(bx, RIGHT, buff=0.15)
        ty = M("62.5", 24, KC).next_to(by, RIGHT, buff=0.15)
        gt = T("起点的梯度大小", 24, INK).move_to([-3.3, 2.65, 0])
        self.say("动量没改变一件事：x、y 共用一个 η，可 y 的梯度大 7.8 倍。",
                 FadeIn(gt), FadeIn(rl), GrowFromEdge(bx, LEFT), GrowFromEdge(by, LEFT), FadeIn(tx), FadeIn(ty), run_time=1.2)
        L = 1.0
        rf = VGroup(at_left(M("v ← α·v + (1−α)·g²", 26, VC), L, 2.6), at_left(M("Δθ = −η·g / √v", 26, INK), L, 2.1))
        self.say("RMSProp：再记一个 v，是 g² 的滑动平均，更新时除以 √v。", FadeIn(rf, shift=UP * 0.2))
        rt = VGroup(at_left(T("α = 0.99，第 1 步：", 24, INK), L, 1.35),
                    at_left(M("v = 0.01·g² = (0.64, 39.06)", 24), L, 0.9),
                    at_left(M("√v = (0.8, 6.25)", 24, VC), L, 0.45))
        self.say("第 1 步：v = 0.01·g²，开方得 (0.8, 6.25)。", FadeIn(rt), extra=0.5)
        eq = 10 * sc * 2.2
        bx2 = Rectangle(width=eq, height=0.45, stroke_width=0, fill_color=QC, fill_opacity=0.85).move_to([gx0, 1.9, 0], aligned_edge=LEFT)
        by2 = Rectangle(width=eq, height=0.45, stroke_width=0, fill_color=KC, fill_opacity=0.85).move_to([gx0, 1.1, 0], aligned_edge=LEFT)
        tx2 = M("|g/√v| = 10", 24, QC).next_to(bx2, RIGHT, buff=0.15)
        ty2 = M("10", 24, KC).next_to(by2, RIGHT, buff=0.15)
        gt2 = T("除以 √v 之后", 24, INK).move_to(gt)
        res = at_left(M("g / √v = (−10, 10)", 24, OC), L, 0.0)
        warn = VGroup(T("v 从 0 起步被低估：√0.01 = 0.1", 26, RED), T("第一步走了 10η，不是 η", 26, RED)) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([0, -1.0, 0])
        self.sayq("g/√v = (−10, 10)：尺度拉平了。可都是 10 不是 1，v 被低估了。",
                  ([Transform(bx, bx2), Transform(by, by2), FadeOut(tx), FadeIn(tx2), FadeOut(ty), FadeIn(ty2), FadeOut(gt), FadeIn(gt2), FadeIn(res)], 1.2),
                  ([FadeIn(warn, shift=UP * 0.2)], 0.6), extra=0.8)
        self.wipe()

        fm = VGroup(M("m ← β1·m + (1−β1)·g", 26, KC), M("v ← β2·v + (1−β2)·g²", 26, VC),
                    M("m̂ = m/(1−β1ᵗ),  v̂ = v/(1−β2ᵗ)", 26, INK), M("Δθ = −η·m̂ / (√v̂ + ε)", 26, OC)) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([-3.1, 1.4, 0])
        self.say("Adam = 动量的分子 + RMSProp 的分母，再修正偏差。",
                 LaggedStart(*[FadeIn(f, shift=RIGHT * 0.2) for f in fm], lag_ratio=0.25), run_time=1.6)
        hx, X1, X2 = 1.4, 3.6, 5.4
        hdr = VGroup(T("第 1 步", 24, XC).move_to([hx, 2.6, 0]), M("x", 24, XC).move_to([X1, 2.6, 0]), M("y", 24, XC).move_to([X2, 2.6, 0]))
        rows_d = [("g", r0["g"], INK, 2), ("m", r0["m"], KC, 3), ("v", r0["v"], VC, 3), ("m̂", r0["mh"], KC, 2),
                  ("√v̂", np.sqrt(r0["vh"]), VC, 2), ("Δθ", r0["u"], OC, 2)]
        tab = VGroup()
        for i, (nm, vals, col, nd) in enumerate(rows_d):
            y = 2.05 - 0.5 * i
            fmt_ = sgn if nm == "Δθ" else num
            tab.add(VGroup(M(nm, 24, col).move_to([hx, y, 0]), M(fmt_(vals[0], nd), 24, col).move_to([X1, y, 0]),
                           M(fmt_(vals[1], nd), 24, col).move_to([X2, y, 0])))
        sg = at_left(T("第 1 步 = sign 下降：每个坐标都挪 ±η", 26, OC), -6.2, -0.95)
        self.sayq("η = 0.3：修正后 m = g、√v = |g|，两个坐标都恰好挪 0.3：sign 下降。",
                  ([FadeIn(hdr), LaggedStart(*[FadeIn(r) for r in tab[:5]], lag_ratio=0.2)], 1.4),
                  ([FadeIn(tab[5], shift=UP * 0.15)], 0.5), ([FadeIn(sg, shift=UP * 0.2)], 0.5), extra=1.0)
        self.wipe()

        base, F = self.valley()
        al, ad = path_mob(F, ADAM, VC, sw=4, r=0.05)
        L = 1.05
        ttl = at_left(M("Adam  η = 0.3", 26, VC), L, 2.6)
        st = at_left(M("前几步每步 ≈ (+0.3, −0.3)", 24, INK), L, 2.1)
        self.say("先沿对角线走，再平滑地弯向原点，不再每步来回跳。",
                 FadeIn(base), FadeIn(ttl), FadeIn(st), Create(al, rate_func=linear),
                 LaggedStart(*[FadeIn(d) for d in ad], lag_ratio=0.04), run_time=3.0)
        inv = VGroup(at_left(M("g × 100：m̂、√v̂ 都 × 100", 24, INK), L, 1.35),
                     at_left(M("Δθ 仍是 (+0.3, −0.3)", 24, OC), L, 0.9))
        self.say("梯度整体乘 100，分子分母同乘 100，步长不变：只看 η。", FadeIn(inv, shift=UP * 0.2))
        nz = VGroup(at_left(M("梯度带噪声时 |m̂| < √v̂", 24, INK), L, 0.15),
                    at_left(M(f"实测每步 ≈ {PRE:.2f}·η", 24, OC), L, -0.3))
        self.say(f"所以 η 就是每个参数每步挪多远；带噪声时更小，约 {PRE:.2f}η。", FadeIn(nz, shift=UP * 0.2))
        endd = Dot(F(*ADAM[60]), radius=0.1, color=RED)
        endl = VGroup(at_left(T("60 步后还在原点附近来回", 24, RED), L, -1.05),
                      at_left(M("θ ≈ (0.33, 0.02)", 24, RED), L, -1.5))
        self.say("到了原点附近步子也不缩，会小幅来回：要靠学习率衰减收尾。",
                 FadeIn(endd), FadeIn(endl), run_time=0.8)
        self.wipe()
        self.say("面试：Adam 的更新无量纲，学习率≈每个参数每步挪多少。",
                 FadeIn(callout("面试", "Adam 的更新无量纲：η ≈ 每个参数每步挪多远，与梯度尺度无关", y=0.3), shift=UP * 0.2))

    # ------------------------------------------------------------------ 4
    def sec_bias(self):
        self.section("偏差修正、ε 与 β2", "4")
        cols = [-4.6, -2.4, 0.2, 2.8, 5.0]
        hdr = VGroup(*[M(h, 26, XC).move_to([x, 2.55, 0]) for h, x in zip(["t", "m", "v", "m̂", "v̂"], cols)])
        rows = VGroup()
        for i, t in enumerate((1, 2, 10)):
            y = 1.9 - 0.6 * i
            rows.add(VGroup(M(str(t), 26, INK).move_to([cols[0], y, 0]), M(f"{MT[t]:.3f}", 26, KC).move_to([cols[1], y, 0]),
                            M(f"{VT[t]:.5f}", 26, VC).move_to([cols[2], y, 0]),
                            M("1.000", 26, OC).move_to([cols[3], y, 0]), M("1.000", 26, OC).move_to([cols[4], y, 0])))
        self.say("m、v 从 0 起步。设梯度恒为 1：第 1 步 m 只有 0.1。",
                 FadeIn(hdr[:3]), FadeIn(VGroup(rows[0][0], rows[0][1], rows[0][2])), run_time=1.0)
        self.say("第 10 步 m 才 0.65；v 的 β2 = 0.999，还不到 1%。",
                 *[FadeIn(VGroup(r[0], r[1], r[2])) for r in rows[1:]], run_time=1.0)
        why = VGroup(M("m_t = (1 − β1ᵗ)·g", 28, KC), M("v_t = (1 − β2ᵗ)·g²", 28, VC)).arrange(RIGHT, buff=1.0).move_to([0, -0.35, 0])
        fix = M("m̂ = m / (1 − β1ᵗ)     v̂ = v / (1 − β2ᵗ)", 28, OC).move_to([0, -1.1, 0])
        self.sayq("因为 m = (1 − β1ᵗ)·g；除掉这个系数，修正后的 m、v 每步都回到真值 1。",
                  ([FadeIn(why, shift=UP * 0.2)], 0.8),
                  ([FadeIn(hdr[3:]), *[FadeIn(VGroup(r[3], r[4])) for r in rows], FadeIn(fix)], 1.2), extra=1.0)
        self.wipe()

        X0, Y0, BW, SC = -4.8, -1.6, 0.62, 0.55
        bars, labs = VGroup(), VGroup()
        for t in range(1, 11):
            mlt = nobc_mult(t)
            b = Rectangle(width=BW, height=mlt * SC, stroke_width=0, fill_color=RED, fill_opacity=0.8)
            b.move_to([X0 + (t - 1) * 0.8, Y0, 0], aligned_edge=DOWN)
            bars.add(b)
            labs.add(M(str(t), 22, INK).next_to(b, DOWN, buff=0.1))
        v1 = M(f"{nobc_mult(1):.2f}", 24, RED).next_to(bars[0], UP, buff=0.1)
        v10 = M(f"{nobc_mult(10):.2f}", 24, RED).next_to(bars[9], UP, buff=0.1)
        one = DashedLine([X0 - 0.45, Y0 + SC, 0], [X0 + 7.7, Y0 + SC, 0], color=VC, stroke_width=3)
        onel = T("修正后恒为 1", 24, VC).next_to(one, RIGHT, buff=0.15)
        ttl = T("都不修正：每步步长是 η 的 (1 − β1ᵗ) / √(1 − β2ᵗ) 倍", 26, INK).move_to([0, 2.6, 0])
        tl = T("步数 t", 22, INK).next_to(labs, LEFT, buff=0.35)
        self.say(f"不修正，步长就被放大：第 1 步 {nobc_mult(1):.2f} 倍，第 10 步 {nobc_mult(10):.2f} 倍。",
                 FadeIn(ttl), LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.1), FadeIn(labs), FadeIn(tl),
                 FadeIn(v1), FadeIn(v10), Create(one), FadeIn(onel), run_time=2.0, extra=0.6)
        far = VGroup(T("第 1000 步", 26, RED), T(f"还有 {nobc_mult(1000):.2f} 倍", 26, RED)).arrange(DOWN, buff=0.15).move_to([4.7, 0.7, 0])
        self.say(f"v 被低估得更多，分母偏小；第 1000 步还放大 {nobc_mult(1000):.2f} 倍。",
                 FadeIn(far, shift=UP * 0.2))
        self.wipe()

        e1 = M("步长 ≈ η · |g| / (|g| + ε)", 30, INK).move_to([0, 2.5, 0])
        ex = [-3.0, 0.2, 3.4]
        eh = VGroup(T("梯度 |g|", 24, XC).move_to([ex[0], 1.7, 0]), M("ε", 26, XC).move_to([ex[1], 1.7, 0]),
                    T("步长 / η", 24, XC).move_to([ex[2], 1.7, 0]))
        er = VGroup()
        for i, (g, e, s) in enumerate(EPS_ROWS):
            y = 1.1 - 0.55 * i
            col = RED if s < 0.5 else INK
            er.add(VGroup(M(g, 26, INK).move_to([ex[0], y, 0]), M(e, 26, INK).move_to([ex[1], y, 0]), M(f"{s:.3f}", 26, col).move_to([ex[2], y, 0])))
        enote = T("|g| ≪ ε 时退化成 SGD：更新正比于 |g|", 26, OC).move_to([0, -0.75, 0])
        self.sayq("ε：步长 ≈ η·|g|/(|g| + ε)，|g| 小于 ε 就退化成 SGD；Llama 2 用 1e-5。",
                  ([FadeIn(e1, shift=DOWN * 0.2)], 0.6), ([FadeIn(eh), LaggedStart(*[FadeIn(r) for r in er], lag_ratio=0.2)], 1.2),
                  ([FadeIn(enote)], 0.5), extra=1.2)
        self.wipe()

        C = Frame2D(-5.6, 0.9, -0.95, 2.45, (300, 1000), (0, 1.6))
        shade = Rectangle(width=C(450, 0)[0] - C(400, 0)[0], height=C(0, 1.6)[1] - C(0, 0)[1], stroke_width=0,
                          fill_color=RED, fill_opacity=0.15).move_to((C(400, 0) + C(450, 1.6)) / 2)
        ax = axes_box(C, (300, 1000), (0, 1.6))
        ticks = VGroup()
        for s_ in [400, 450, 700, 1000]:
            ticks.add(M(str(s_), 20, INK2).next_to(C(s_, 0), DOWN, buff=0.12))
        ticks[0].shift(LEFT * 0.12); ticks[1].shift(RIGHT * 0.12)
        for v in [0.5, 1.0, 1.5]:
            ticks.add(M(f"{v:g}", 20, INK2).next_to(C(300, v), LEFT, buff=0.12))
        ylab = T("每步更新 RMS / η", 22, INK).next_to(C(300, 1.6), RIGHT, buff=0.2).shift(DOWN * 0.05)
        sp = T("梯度 ×10", 22, RED).next_to(shade, RIGHT, buff=0.12).align_to(shade, UP).shift(DOWN * 0.5)
        S = np.arange(300, 1000)
        c999 = polyline([C(s_, R999[s_]) for s_ in S], KC, sw=3)
        c95 = polyline([C(s_, R95[s_]) for s_ in S], QC, sw=3)
        L = 1.6
        mem = VGroup(at_left(T("v 的记忆 ≈ 1/(1−β2) 步", 24, INK), L, 2.4),
                     at_left(M("β2 = 0.999 → 1000 步", 24, KC), L, 1.95),
                     at_left(M("β2 = 0.95  →   20 步", 24, QC), L, 1.5))
        self.say("β2 决定 v 记多久：0.999 大约记 1000 步，0.95 只记 20 步。",
                 FadeIn(ax), FadeIn(ticks), FadeIn(ylab), FadeIn(mem), run_time=1.0)
        jump = VGroup(at_left(T("梯度突增时更新放大", 24, INK), L, 0.75),
                      at_left(M(f"β2 = 0.999   {JUMP999:.1f}×", 24, KC), L, 0.3),
                      at_left(M(f"β2 = 0.95    {JUMP95:.1f}×", 24, QC), L, -0.15))
        self.sayq(f"第 400 步梯度突增 10 倍：0.999 的 v 跟不上，更新冲到 {JUMP999:.1f} 倍。",
                  ([FadeIn(shade), FadeIn(sp), Create(c999, rate_func=linear)], 2.0), ([FadeIn(jump[:2])], 0.5), extra=0.5)
        self.say(f"0.95 的 v 几步就跟上，只放大 {JUMP95:.1f} 倍：大模型普遍用 0.95。",
                 Create(c95, rate_func=linear), FadeIn(jump[2]), run_time=2.0)
        self.say("面试：偏差修正抵消 0 初值，ε 定多小算噪声，β2 取 0.95。",
                 FadeIn(callout("面试", "1 − βᵗ 修 0 初始化；ε 定「多小算噪声」；β2 = 0.95 快速跟上突变"), shift=UP * 0.2))

    # ------------------------------------------------------------------ 5
    def sec_adamw(self):
        self.section("AdamW：把衰减从梯度里拿出来", "5")
        x = -6.0
        d1 = at_left(M("L2：loss + ½λ‖θ‖²  →  梯度变成 g + λθ", 26, INK), x, 2.55)
        self.say("L2 正则：loss 加上 ½λ‖θ‖²，梯度就多出一项 λθ。", FadeIn(d1, shift=DOWN * 0.2))
        d2 = at_left(M("SGD：θ − η(g + λθ) = (1 − ηλ)·θ − η·g", 26, INK), x, 1.8)
        d2b = at_left(T("等于每步先把 θ 缩一点：两者等价", 24, VC), x + 0.9, 1.3)
        self.say("对 SGD，加 λθ 正好等于每步把 θ 缩成 (1 − ηλ) 倍。",
                 FadeIn(d2), FadeIn(d2b), extra=0.6)
        d3 = at_left(M("Adam：g + λθ 先进 m、v，再一起 ÷ √v̂", 26, INK), x, 0.55)
        self.say("对 Adam：λθ 先混进 m 和 v，再和梯度一起被 √v 除掉。", FadeIn(d3))
        d4 = at_left(M("衰减那一份 ≈ η · λθ / √v̂", 30, RED), x, -0.25)
        d4b = at_left(T("强弱取决于这个坐标的梯度有多大", 24, RED), x + 0.9, -0.85)
        self.say("于是衰减约是 η·λθ/√v：强弱跟着这个坐标的梯度走。", FadeIn(d4), FadeIn(d4b), extra=0.8)
        self.wipe()

        C = Frame2D(-5.8, 0.6, -2.1, 1.5, (0, 3000), (0, 1.05))
        ax = axes_box(C, (0, 3000), (0, 1.05))
        ticks = VGroup()
        for s_ in [1000, 2000, 3000]:
            ticks.add(M(str(s_), 20, INK2).next_to(C(s_, 0), DOWN, buff=0.12))
        for v in [0, 0.5, 1.0]:
            ticks.add(M(f"{v:g}", 20, INK2).next_to(C(0, v), LEFT, buff=0.12))
        ylab = T("参数均值", 22, INK).next_to(C(0, 1.05), RIGHT, buff=0.2)
        xlab = T("步数", 22, INK).next_to(C(3000, 0), RIGHT, buff=0.5).shift(UP * 0.12)
        L = 1.4
        setup = VGroup(at_left(M("θ = 1,  λ = 1,  η = 1e-3", 24, INK), L, 2.55),
                       at_left(T("梯度只有噪声（均值 0）", 24, INK), L, 2.1),
                       at_left(T("A 组：标准差 10", 24, INK), L, 1.65),
                       at_left(T("B 组：标准差 0.01", 24, INK), L, 1.2))
        self.say("代一对数：θ = 1、λ = 1、η = 1e-3，梯度只有噪声。",
                 FadeIn(ax), FadeIn(ticks), FadeIn(ylab), FadeIn(xlab), FadeIn(setup), run_time=1.0, extra=0.5)
        wk = VGroup(at_left(M("A：√v̂ ≈ √101 ≈ 10", 24, KC), L, 0.5),
                    at_left(M("   每步衰减 ≈ 1e-3/10 = 1e-4", 24, KC), L, 0.05),
                    at_left(M("B：λθ 主导，m̂/√v̂ ≈ 1", 24, KC), L, -0.5),
                    at_left(M("   每步挪满 η = 1e-3", 24, KC), L, -0.95))
        self.say("A 组噪声大，√v ≈ 10，衰减弱 10 倍；B 组噪声小，每步挪满 η。", FadeIn(wk), extra=0.8)

        S = np.arange(0, 3001, 10)

        def crv(H, k, col, dashed=False):
            m = polyline([C(s_, H[s_, k]) for s_ in S], col, sw=4)
            return DashedVMobject(m, num_dashes=60) if dashed else m
        la, lb = crv(DL, 0, KC), crv(DL, 1, KC, True)
        wa, wb = crv(DW, 0, QC), crv(DW, 1, QC, True)
        v1 = DashedLine(C(1000, 0), C(1000, 1.0), color=XC, stroke_width=2)
        legL = VGroup(legend_line(KC, "Adam + L2：A 组"), legend_line(KC, "Adam + L2：B 组", True),
                      M(f"1000 步：A {DL[1000, 0]:.2f}  B {DL[1000, 1]:.2f}", 24, KC)).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        at_left(legL, L, 1.0)
        self.say(f"Adam + L2 跑到 1000 步：A 还剩 {DL[1000, 0]:.2f}，B 只剩 {DL[1000, 1]:.2f}。",
                 FadeOut(setup), FadeOut(wk), Create(la, rate_func=linear), Create(lb, rate_func=linear), Create(v1),
                 FadeIn(legL), run_time=2.5)
        fw = M("AdamW：θ ← θ − η·(m̂/(√v̂+ε) + λθ)", 26, QC).move_to([0, 2.6, 0])
        self.say("AdamW 把衰减拿到外面，直接减 η·λθ，不经过 m、v。", FadeIn(fw, shift=DOWN * 0.2), extra=0.6)
        legW = VGroup(legend_line(QC, "AdamW：A 组"), legend_line(QC, "AdamW：B 组", True),
                      M(f"1000 步：A {DW[1000, 0]:.2f}  B {DW[1000, 1]:.2f}", 24, QC)).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        at_left(legW, L, -0.9)
        self.say(f"两组都按 (1 − ηλ)ᵗ 缩，1000 步都约 {(1 - 1e-3) ** 1000:.2f}，与梯度无关。",
                 Create(wa, rate_func=linear), Create(wb, rate_func=linear), FadeIn(legW), run_time=2.5)
        self.wipe()

        m1 = callout("误解", "AdamW ≠ Adam + L2：Adam(weight_decay) 其实是 L2", y=2.3)
        self.say("误解：AdamW 就是 Adam 加 L2。PyTorch 的 Adam 带 wd 恰恰是 L2。", FadeIn(m1, shift=UP * 0.2))
        m2 = callout("误解", "wd = 0.1 不是每步缩 10%：每步乘 1 − lr·wd", y=1.15)
        w1 = M("lr = 3e-4：1 − 3e-4 × 0.1 = 1 − 3e-5", 26, INK).move_to([0, 0.3, 0])
        w2 = M("常数 lr 下 1 万步：(1 − 3e-5)^10000 ≈ 0.74", 26, OC).move_to([0, -0.35, 0])
        self.sayq("误解：wd = 0.1 是每步缩 10%。实际只乘 1 − lr·wd，1 万步才缩约 26%。",
                  ([FadeIn(m2, shift=UP * 0.2), FadeIn(w1)], 1.0), ([FadeIn(w2, shift=UP * 0.2)], 0.8), extra=1.0)
        self.say("面试：L2 被 √v 扭曲；AdamW 解耦，所有参数同比例缩。",
                 FadeIn(callout("面试", "Adam+L2 的衰减被 √v 扭曲；AdamW 解耦，所有参数按 lr·wd 同比例缩"), shift=UP * 0.2))

    # ------------------------------------------------------------------ 6
    def sec_groups(self):
        self.section("哪些参数不做衰减，优化器状态多大", "6")
        cx = [-3.4, 0.9, 4.0]
        hdr = VGroup(T("参数", 24, XC).move_to([cx[0], 2.6, 0]), M("ndim", 24, XC).move_to([cx[1], 2.6, 0]),
                     T("weight decay", 24, XC).move_to([cx[2], 2.6, 0]))
        data = [("注意力 / FFN 的矩阵 W", "2", "衰减 0.1", QC), ("bias b", "1", "不衰减", VC),
                ("RMSNorm 的 γ", "1", "不衰减", VC), ("embedding（= lm_head）", "2", "通常不衰减", OC)]
        rows = VGroup()
        for i, (n, d, w, col) in enumerate(data):
            y = 2.0 - 0.6 * i
            rows.add(VGroup(T(n, 26, INK).move_to([cx[0], y, 0]), M(d, 26, INK).move_to([cx[1], y, 0]), T(w, 26, col).move_to([cx[2], y, 0])))
        why0 = T("decay 的本意：限制乘在输入上的矩阵的尺度", 26, INK).move_to([0, -0.6, 0])
        self.say("weight decay 管的是矩阵的尺度，不是所有参数都该往 0 拉。",
                 FadeIn(hdr), FadeIn(rows[0]), FadeIn(why0), run_time=1.0)
        hl = SurroundingRectangle(rows[1], color=VC, buff=0.08, stroke_width=2)
        why1 = T("bias 只是平移：没有「尺度过大」的问题", 26, VC).move_to([0, -0.6, 0])
        self.say("bias 只是平移，没有尺度过大的问题，往 0 拉没有好处。",
                 FadeIn(rows[1]), Create(hl), FadeOut(why0), FadeIn(why1), run_time=1.0)
        hl2 = SurroundingRectangle(rows[2], color=VC, buff=0.08, stroke_width=2)
        why2 = T("γ 的中性值是 1：拉向 0 = 把整层输出压小", 26, VC).move_to([0, -0.6, 0])
        self.say("norm 的 γ 中性值是 1：往 0 拉，就是把整层输出往下压。",
                 FadeIn(rows[2]), ReplacementTransform(hl, hl2), FadeOut(why1), FadeIn(why2), run_time=1.0)
        hl3 = SurroundingRectangle(rows[3], color=OC, buff=0.08, stroke_width=2)
        why3 = T("稀有 token 很少有梯度，却每步都被缩", 26, OC).move_to([0, -0.6, 0])
        self.say("embedding：稀有 token 少有梯度，却每步被缩，常不衰减。",
                 FadeIn(rows[3]), ReplacementTransform(hl2, hl3), FadeOut(why2), FadeIn(why3), run_time=1.0)
        self.wipe()

        code = VGroup(M("for name, p in model.named_parameters():", 24, INK),
                      M("if p.ndim < 2 or 'embed' in name:", 24, VC),
                      M("no_decay.append(p)", 24, VC),
                      M("else:", 24, INK),
                      M("decay.append(p)", 24, QC),
                      M("AdamW([{decay, wd=0.1}, {no_decay, wd=0}])", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        for ln, ind in zip(code, (0, 4, 8, 4, 8, 0)):
            ln.shift(RIGHT * ind * 0.0082 * 24)
        code.move_to([0, 1.5, 0])
        self.say("规则：ndim < 2 或名字带 embed 的不衰减，分两组给 AdamW。",
                 FadeIn(code, lag_ratio=0.1), run_time=1.4)
        cnt = VGroup(*[M(f"{g:<12s}{n} 个张量   {p}", 26, col) for (g, n, p), col in zip(GROUPS, (QC, VC))]) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([0, -0.75, 0])
        tie = T("embedding 和 lm_head 是同一个张量：决定同时作用于输出层", 26, OC).move_to([0, -2.0, 0])
        self.say("玩具 MiniMind：28 个张量衰减，18 个不衰减；embedding 和 lm_head 共享。",
                 FadeIn(cnt, shift=UP * 0.2), FadeIn(tie, shift=UP * 0.2), extra=0.6)
        self.wipe()

        x0, U = -5.5, 0.6875
        segs = VGroup()
        cols = [XC, XC, KC, OC, VC]
        xa = x0
        for (nm, b), col in zip(BYTES, cols):
            r = Rectangle(width=b * U, height=0.9, stroke_color=BG, stroke_width=2, fill_color=col, fill_opacity=0.88)
            r.move_to([xa + b * U / 2, 1.3, 0])
            segs.add(VGroup(r, T(f"{nm} {b}", 24, BG).move_to(r)))
            xa += b * U
        bl = VGroup(T("bf16", 24, XC).move_to([x0 + 2 * U, 2.1, 0]), T("fp32", 24, OC).move_to([x0 + 10 * U, 2.1, 0]))
        tl = T("混合精度 AdamW：每个参数 16 字节", 26, INK).move_to([0, 2.7, 0])
        mv = Brace(VGroup(segs[3], segs[4]), DOWN, color=OC)
        mvl = T("m、v：多出的 8 字节", 24, OC).next_to(mv, DOWN, buff=0.12)
        self.say("AdamW 每个参数多存 m、v 两份 fp32，混合精度共 16 字节。",
                 FadeIn(tl), LaggedStart(*[FadeIn(s, shift=RIGHT * 0.2) for s in segs], lag_ratio=0.15), FadeIn(bl),
                 FadeIn(mv), FadeIn(mvl), run_time=1.6, extra=0.6)
        mem = VGroup(M("7B × 8 字节  = 56 GB   （m、v）", 26, OC), M("7B × 16 字节 = 112 GB  （合计）", 26, INK),
                     M("Lion / Muon：7B × 4 字节 = 28 GB", 26, VC)).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([0, -0.85, 0])
        self.say("7B 模型光 m、v 就 56 GB；Lion、Muon 只存一份，28 GB。", FadeIn(mem, shift=UP * 0.2), extra=0.5)
        self.wipe()
        self.say("面试：bias、γ、embedding 通常不衰减；AdamW 多两份 fp32。",
                 FadeIn(callout("面试", "bias、norm 的 γ、embedding 通常不 decay；AdamW 状态 = 2 份 fp32", y=0.3), shift=UP * 0.2))

    # ------------------------------------------------------------------ 7
    def sec_sched(self):
        self.section("学习率调度：warmup，再 cosine 或 WSD", "7")
        w1 = VGroup(M("第 1 步：每个权重 |Δw| = η = 0.03", 26, INK), M("初始化：std(w) = 0.02", 26, INK),
                    M("→ 一步改动 ≈ 1.5 倍权重", 26, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([0, 2.0, 0])
        self.say("Adam 第 1 步每个权重挪满 η：峰值 0.03，初始化标准差才 0.02。", FadeIn(w1, shift=UP * 0.2), extra=0.5)
        BX, BW = -1.6, 6.0
        r1 = T("玩具 MiniMind 第 1 步 ‖Δθ‖ / ‖θ‖", 24, INK).move_to([0, 0.35, 0])
        b_no = Rectangle(width=BW, height=0.45, stroke_width=0, fill_color=RED, fill_opacity=0.85).move_to([BX, -0.3, 0], aligned_edge=LEFT)
        b_wu = Rectangle(width=BW * 0.075 / 1.497, height=0.45, stroke_width=0, fill_color=VC, fill_opacity=0.85).move_to([BX, -0.95, 0], aligned_edge=LEFT)
        l_no = T("不 warmup", 24, RED).next_to(b_no, LEFT, buff=0.2)
        l_wu = T("10% warmup", 24, VC).next_to(b_wu, LEFT, buff=0.2)
        l_wu.align_to(l_no, RIGHT)
        t_no = M("1.50", 24, INK).move_to(b_no.get_right() + LEFT * 0.45)
        t_wu = M("0.075", 24, VC).next_to(b_wu, RIGHT, buff=0.15)
        self.say("实测第 1 步改动：不 warmup 是权重的 1.5 倍，warmup 后 0.075。",
                 FadeIn(r1), GrowFromEdge(b_no, LEFT), GrowFromEdge(b_wu, LEFT), FadeIn(l_no), FadeIn(l_wu),
                 FadeIn(t_no), FadeIn(t_wu), run_time=1.4, extra=0.5)
        wn = T("warmup：v 先攒够样本，网络先走出初始化附近的陡区", 26, OC).move_to([0, -1.9, 0])
        self.say("warmup 让 lr 从 0 爬升：v 先攒够样本，网络先离开陡区。", FadeIn(wn, shift=UP * 0.2))
        self.wipe()

        C = Frame2D(-5.7, 0.6, -1.75, 2.1, (0, T6), (0, 1.05))
        ax = axes_box(C, (0, T6), (0, 1.05))
        ticks = VGroup()
        for s_ in [0, 250, 500, 750, 1000]:
            ticks.add(M(str(s_), 20, INK2).next_to(C(s_, 0), DOWN, buff=0.12))
        for v in [0.1, 0.5, 1.0]:
            ticks.add(M(f"{v:g}", 20, INK2).next_to(C(0, v), LEFT, buff=0.12))
        ylab = T("lr / 峰值", 22, INK).next_to(C(0, 1.05), RIGHT, buff=0.2)
        xlab = T("步数（共 1000 步）", 22, INK).next_to(C(500, 0), DOWN, buff=0.5)
        cos_w = polyline([C(s_, get_lr(s_, T6, 1.0, 0.05)) for s_ in range(1, 51)], QC, sw=4)
        cos_r = polyline([C(s_, get_lr(s_, T6, 1.0, 0.05)) for s_ in range(50, T6 + 1)], QC, sw=4)
        wsd_c = polyline([C(s_, lr_wsd(s_, T6, 1.0)) for s_ in range(50, T6 + 1)], KC, sw=4)
        cur = ValueTracker(1)
        dot = always_redraw(lambda: Dot(C(cur.get_value(), get_lr(int(cur.get_value()), T6, 1.0, 0.05)), radius=0.08, color=OC))
        L = 1.4
        rd = always_redraw(lambda: at_left(M(f"第 {int(cur.get_value()):4d} 步  {get_lr(int(cur.get_value()), T6, 1.0, 0.05):.2f}",
                                             24, OC), L, 2.6))
        self.add(dot, rd)
        quick = lambda t: min(1.0, t * 6)
        pts = at_left(M("第   25 步  0.50", 24, INK), L, 2.1)
        p50 = at_left(M("第   50 步  1.00", 24, INK), L, 1.65)
        self.sayq("MiniMind 的 get_lr：前 5% 线性升到峰值。",
                  ([FadeIn(ax, rate_func=quick), FadeIn(ticks, rate_func=quick), FadeIn(ylab, rate_func=quick),
                    FadeIn(xlab, rate_func=quick), Create(cos_w, rate_func=linear), cur.animate(rate_func=linear).set_value(50)], 2.4),
                  ([FadeIn(pts)], 0.5))
        cf = VGroup(at_left(M("0.1 + 0.45·(1 + cos πp)", 22, QC), L, 1.0),
                    at_left(M("p = 0.5：cos = 0  → 0.55", 22, QC), L, 0.55),
                    at_left(M("p = 1：  cos = −1 → 0.10", 22, QC), L, 0.1))
        self.say("之后 cosine 降到 10%：进度一半时 cos = 0，正好 0.55。",
                 Create(cos_r, rate_func=linear), cur.animate(rate_func=linear).set_value(1000), FadeIn(cf), FadeIn(p50), run_time=3.0, extra=0.5)
        dot.clear_updaters(); rd.clear_updaters()
        cpr = at_left(T("cosine：曲线由总步数定死", 24, RED), L, -0.6)
        self.say("cosine 由总步数定死：训到一半想加训，lr 已经降下去了。", FadeIn(cpr, shift=UP * 0.2))
        wl = VGroup(at_left(M("WSD：峰值保持到第 800 步", 22, KC), L, -1.15), at_left(M("900 步 0.55，1000 步 0.10", 22, KC), L, -1.55))
        self.say("WSD 保持峰值到最后 20% 才降：常数段能延长，衰减能从任意存档分叉。",
                 FadeOut(dot), FadeOut(rd), Create(wsd_c, rate_func=linear), FadeIn(wl), run_time=1.6, extra=0.5)
        self.wipe()

        BX, BW = -1.0, 6.0
        lo = 0.65
        ttl = T("玩具 MiniMind，3 个种子平均的验证 loss（峰值 3e-2）", 26, INK).move_to([0, 2.6, 0])
        bars = VGroup()
        for i, (nm, v, col) in enumerate(VALS):
            y = 1.75 - 0.7 * i
            w = BW * (v - lo) / (0.85 - lo)
            b = Rectangle(width=w, height=0.48, stroke_width=0, fill_color=col, fill_opacity=0.85).move_to([BX, y, 0], aligned_edge=LEFT)
            bars.add(VGroup(b, T(nm, 24, col).next_to(b, LEFT, buff=0.2), M(f"{v:.3f}", 24, INK).next_to(b, RIGHT, buff=0.15)))
        self.say("玩具 MiniMind 验证 loss：warmup + cosine 最低，0.716。",
                 FadeIn(ttl), LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in bars], lag_ratio=0.2), run_time=1.6)
        nt = T("同一个峰值，只差 10% warmup，loss 差 0.11", 26, OC).move_to([0, -1.25, 0])
        nw = T("WSD 的衰减段只有 40 步，还没追上 cosine：要等衰减结束再比", 24, INK).move_to([0, -1.95, 0])
        self.sayq("不 warmup 是 0.826，比小学习率常数还差；WSD 衰减太短没追上。",
                  ([FadeIn(nt, shift=UP * 0.2)], 0.8), ([FadeIn(nw, shift=UP * 0.2)], 0.8), extra=1.0)
        self.wipe()

        mb = callout("误解", "batch 翻 4 倍，Adam 的 lr 也翻 4 倍？", y=2.4)
        bl = VGroup(M("经验规则（√ 缩放）：batch ×4 → lr 先试 ×√4 = ×2", 26, INK),
                    M("8 卡数据并行 batch ×8 → lr 先试 ×2.83", 26, INK),
                    T("只是扫描的起点，不是结论", 26, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([0, 0.95, 0])
        self.say("误解：batch 翻 4 倍，lr 也翻 4 倍。Adam 经验上按 √ 放大。",
                 FadeIn(mb, shift=UP * 0.2), FadeIn(bl), run_time=1.0, extra=0.5)
        keys = [("β1, β2", "0.9, 0.95"), ("ε", "1e-5"), ("λ", "0.1"), ("梯度裁剪", "1.0"), ("warmup", "2000 步"), ("峰值 lr", "3e-4")]
        cards = VGroup()
        for k, v in keys:
            r = RoundedRectangle(corner_radius=0.1, width=3.9, height=0.62, stroke_color=LINE, stroke_width=1.5,
                                 fill_color=PANEL2, fill_opacity=1)
            kt = T(k, 24, INK).move_to(r.get_left() + RIGHT * 1.0)
            vt = M(v, 24, OC).move_to(r.get_right() + LEFT * 1.0)
            cards.add(VGroup(r, kt, vt))
        cards.arrange_in_grid(rows=2, cols=3, buff=(0.3, 0.18)).move_to([0, 0.9, 0])
        ctl = T("Llama 2 7B 的 AdamW 配置", 26, INK, weight=BOLD).next_to(cards, UP, buff=0.3)
        self.say("Llama 2 7B：β = (0.9, 0.95)、ε = 1e-5、λ = 0.1，峰值 3e-4。",
                 FadeOut(bl), FadeOut(mb), FadeIn(ctl), LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards], lag_ratio=0.12),
                 run_time=1.4, extra=0.5)
        self.say("面试：warmup 防早期满步长；WSD 比 cosine 多了能延长、能分叉。",
                 FadeIn(callout("面试", "warmup 防早期满步长；cosine 定死总步数，WSD 可延长、可分叉"), shift=UP * 0.2))
