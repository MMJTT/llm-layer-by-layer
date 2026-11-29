import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math

# ---------------------------------------------------------------- data: f = ½(x² + 25y²), start (−8, 2.5)
LAM = np.array([1.0, 25.0])
P0 = np.array([-8.0, 2.5])


def fq(p):
    return float(0.5 * (LAM * p ** 2).sum())


def run_sgd(lr, n, mu=0.0):
    """θ ← θ − lr·b,  b = μ b + g (PyTorch: b₁ = g₁)"""
    p, b, P, G, B = P0.copy(), None, [P0.copy()], [], []
    for _ in range(n):
        g = LAM * p
        if mu:
            b = g.copy() if b is None else mu * b + g
            d = b
        else:
            d = g
        p = p - lr * d
        P.append(p.copy()); G.append(g); B.append(None if b is None else b.copy())
    return np.array(P), np.array(G), (np.array(B) if mu else None)


def run_adam(lr, n, b1=0.9, b2=0.999, eps=1e-8):
    p, m, v = P0.copy(), np.zeros(2), np.zeros(2)
    P, rec = [P0.copy()], []
    for t in range(1, n + 1):
        g = LAM * p
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        u = -lr * mh / (np.sqrt(vh) + eps)
        p = p + u
        P.append(p.copy()); rec.append(dict(g=g, m=m.copy(), mh=mh, vh=vh, u=u))
    return np.array(P), rec


GD07, _, _ = run_sgd(0.07, 40)
GD01, _, _ = run_sgd(0.01, 40)
MOM, MG, MB = run_sgd(0.01, 40, 0.9)
GY_ABS = float(np.abs(MG[:10, 1]).mean())
EMAY_ABS = float(np.abs(0.1 * MB[:10, 1]).mean())
ADAM, AREC = run_adam(0.3, 60)


def nobc_mult(t, b1=0.9, b2=0.999):
    """constant gradient, no bias correction: |Δθ| / lr"""
    return (1 - b1 ** t) / math.sqrt(1 - b2 ** t)


# ---------------------------------------------------------------- AdamW vs Adam+L2 with pure-noise gradients
def decay_demo(decoupled, steps=3000, n=50, seed=0, lr=1e-3, wd=1.0):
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


DW = decay_demo(True)
DL = decay_demo(False)


# ---------------------------------------------------------------- schedules (T = 1000 steps)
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


# ---------------------------------------------------------------- β2 spike simulation
def b2sim(b2, steps=1000, n=200, seed=0, t0=400, t1=450, big=10.0):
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
JUMP999 = R999[400:450].max() / R999[300:400].mean()
JUMP95 = R95[400:450].max() / R95[300:400].mean()


def num(x, nd=2):
    s = f"{x:.{nd}f}"
    return ("−" + s[1:]) if s.startswith("-") else s


def sgn(x, nd=2):
    s = num(x, nd)
    return s if s.startswith("−") else "+" + s


# ---------------------------------------------------------------- drawing helpers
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
                x, y = xy
                run.append(F(x, y))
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


def hbar(val, vmax, width, color, h=0.4):
    w = max(0.05, width * val / vmax)
    return Rectangle(width=w, height=h, stroke_width=0, fill_color=color, fill_opacity=0.85)


def axes_box(C, xr, yr):
    return VGroup(Line(C(xr[0], yr[0]), C(xr[1], yr[0]), color=LINE, stroke_width=2),
                  Line(C(xr[0], yr[0]), C(xr[0], yr[1]), color=LINE, stroke_width=2))


class AdamWVideo(Explainer):
    VIDEO_NAME = "adamw"

    def construct(self):
        self.title_card("从 SGD 到 AdamW，再到学习率调度", "病态山谷上的真实轨迹 · Adam 的两个矩 · 解耦衰减 · warmup 与 cosine")
        self.part_valley()
        self.part_adam()
        self.part_adamw()
        self.part_sched()
        self.part_hparams()
        self.end_card([
            "动量：震荡方向抵消，一致方向累积",
            "Adam：每个坐标步长都约为 η",
            "AdamW：直接减 η·λ·θ",
            "先 warmup，再 cosine 或 WSD",
        ])

    # ------------------------------------------------------------ 1. ill-conditioned valley
    def part_valley(self):
        self.section("病态山谷：SGD 之字形，动量抵消", "1")
        F = Frame2D(-6.5, 1.5, -2.45, 2.9, (-9.0, 2.2), (-3.2, 3.2))
        panel = RoundedRectangle(corner_radius=0.1, width=8.2, height=5.55, stroke_color=LINE, stroke_width=1.5,
                                 fill_color=PANEL, fill_opacity=0.6).move_to([(F.x0 + F.x1) / 2, (F.y0 + F.y1) / 2, 0])
        cs = contours(F, [0.5, 2, 5, 10, 20, 35, 55, 80, 110])
        star = Star(5, outer_radius=0.16, inner_radius=0.07, color=OC, fill_opacity=1).move_to(F(0, 0))
        start = Dot(F(*P0), radius=0.08, color=INK)
        sl = M("起点 (−8, 2.5)", 22, INK).next_to(start, RIGHT, buff=0.15).shift(UP * 0.2)
        xl = T("x：平缓", 22, INK).move_to(F(1.0, -2.85))
        yl = T("y：陡 25 倍", 22, INK).move_to(F(-7.4, -2.85))
        base = VGroup(panel, cs, star, start, sl, xl, yl)
        self.F, self.base = F, base
        RX = 4.25
        f1 = M("f = ½(x² + 25y²)", 26, INK).move_to([RX, 2.55, 0])
        lim = M("η < 2/λmax = 2/25 = 0.08", 24, OC).move_to([RX, 1.98, 0])
        self.say("y 比 x 陡 25 倍，学习率上限由它定：η < 0.08。",
                 FadeIn(base), FadeIn(f1), FadeIn(lim, shift=UP * 0.2), run_time=1.2)

        line, dots = path_mob(F, GD07[:31], QC)
        gl = M("SGD  η = 0.07", 24, QC).move_to([RX, 1.25, 0])
        ys = " → ".join(num(v) for v in GD07[:4, 1])
        ys = " → ".join(num(v) for v in GD07[:3, 1]) + " …"
        yv = VGroup(M("y ← (1 − 0.07×25)·y", 22, INK), M("  = −0.75·y", 22, INK),
                    M(ys, 22, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.14).next_to(gl, DOWN, buff=0.22)
        yv.set_x(RX)
        self.say("η = 0.07：y 每步乘 −0.75，在两壁间来回跳成之字形。",
                 Create(line, rate_func=linear), LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.1),
                 FadeIn(gl), FadeIn(yv), run_time=3.0)

        self.play_more(line.animate.set_stroke(opacity=0.25), dots.animate.set_fill(opacity=0.25), FadeOut(yv), FadeOut(lim),
                       gl.animate.move_to([RX, 1.98, 0]).set_opacity(0.6), run_time=0.5)
        ml, md = path_mob(F, MOM, KC)
        mlab = M("动量  η = 0.01, μ = 0.9", 24, KC).move_to([RX, 1.25, 0])
        mf = M("b ← μ·b + g,  θ ← θ − η·b", 22, INK).next_to(mlab, DOWN, buff=0.22).set_x(RX)
        self.say("加动量 μ = 0.9：沿梯度的滑动累积 b 走。",
                 Create(ml, rate_func=linear), LaggedStart(*[FadeIn(d) for d in md], lag_ratio=0.08),
                 FadeIn(mlab), FadeIn(mf), run_time=3.2)

        cancel = VGroup(T("前 10 步，y 方向平均幅度", 22, INK),
                        M(f"梯度 |g_y|          {GY_ABS:.1f}", 24, INK),
                        M(f"滑动平均 (1−μ)|b_y|  {EMAY_ABS:.1f}", 24, KC)).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        cancel.next_to(mf, DOWN, buff=0.4).set_x(RX)
        self.say(f"y 的梯度忽正忽负，平均后从 {GY_ABS:.1f} 压到 {EMAY_ABS:.1f}，之字被抵消。",
                 FadeIn(cancel, shift=UP * 0.2))

        gl2, gd2 = path_mob(F, GD01, XC, sw=3, r=0.04)
        cmp = VGroup(T("同样 η = 0.01，第 40 步", 22, INK),
                     M(f"不加动量  f = {fq(GD01[40]):.1f}", 24, XC),
                     M(f"加动量    f = {fq(MOM[40]):.2f}", 24, KC)).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        cmp.move_to(cancel, aligned_edge=UL)
        self.say(f"同样 η = 0.01，40 步后：不加动量 f = {fq(GD01[40]):.1f}，加了 {fq(MOM[40]):.2f}。",
                 FadeOut(cancel), FadeIn(cmp), Create(gl2), FadeIn(gd2), run_time=1.4)
        self.wipe(keep=[base])

    # ------------------------------------------------------------ 2. Adam
    def part_adam(self):
        self.section("Adam：m 管方向，v 管尺度", "2")
        F = self.F
        RX = 4.25
        fm = VGroup(M("m ← β1·m + (1−β1)·g", 24, KC),
                    M("v ← β2·v + (1−β2)·g²", 24, VC),
                    M("Δθ = −η·m̂ / (√v̂ + ε)", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        fm.move_to([RX, 2.25, 0])
        self.say("Adam：m 是 g 的滑动平均，v 是 g² 的滑动平均。", FadeIn(fm, shift=UP * 0.2), run_time=1.0)

        r0 = AREC[0]
        tab = VGroup(
            M("第 1 步     x       y", 24, INK),
            M(f"g       {num(r0['g'][0], 1):>6}  {num(r0['g'][1], 1):>6}", 24, INK),
            M(f"√v̂      {math.sqrt(r0['vh'][0]):>6.1f}  {math.sqrt(r0['vh'][1]):>6.1f}", 24, VC),
            M(f"Δθ      {sgn(r0['u'][0]):>6}  {sgn(r0['u'][1]):>6}", 24, OC),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([RX, 0.05, 0])
        al, ad = path_mob(F, ADAM[:2], VC, sw=4, r=0.06)
        self.say(f"第 1 步 y 的梯度是 x 的 {r0['g'][1] / -r0['g'][0]:.0f} 倍，除以根号 v 后都只挪 0.3。",
                 FadeIn(tab), Create(al), FadeIn(ad), run_time=1.2)

        bl, bd = path_mob(F, ADAM[1:], VC, sw=4, r=0.05)
        self.say("于是先走对角线，再沿 x 轴直奔原点，没有之字形。",
                 Create(bl, rate_func=linear), LaggedStart(*[FadeIn(d) for d in bd], lag_ratio=0.05), run_time=3.0)
        self.wipe()

        # bias correction
        hdr = M("t   g_y    m_y     1−β1ᵗ   m̂_y", 26, INK)
        rows = VGroup(hdr)
        for t in range(3):
            r = AREC[t]
            rows.add(M(f"{t + 1}   {r['g'][1]:<5.1f}  {r['m'][1]:<6.2f}  {1 - 0.9 ** (t + 1):<6.3f}  {r['mh'][1]:.2f}", 26, INK))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([-3.0, 1.45, 0])
        hl = SurroundingRectangle(rows[1], color=RED, buff=0.08, stroke_width=2)
        fix = M("m̂ = m / (1 − β1ᵗ)", 28, KC).next_to(rows, DOWN, buff=0.45).align_to(rows, LEFT)
        self.say(f"m 从 0 起步，第 1 步只有 {AREC[0]['m'][1]:.2f}；除以 1−β1ᵗ = 0.1 才回到 62.5。",
                 FadeIn(rows, shift=UP * 0.2), Create(hl), FadeIn(fix, shift=UP * 0.2), run_time=1.2)

        X0, Y0, BW = 1.3, -2.15, 0.42
        bars = VGroup(); labs = VGroup(); vals = VGroup()
        for t in range(1, 11):
            mlt = nobc_mult(t)
            b = Rectangle(width=BW, height=mlt * 0.55, stroke_width=0, fill_color=RED, fill_opacity=0.8)
            b.move_to([X0 + (t - 1) * 0.5, Y0, 0], aligned_edge=DOWN)
            bars.add(b)
            labs.add(M(str(t), 20, INK2).next_to(b, DOWN, buff=0.1))
        vals.add(M(f"{nobc_mult(1):.2f}", 22, RED).next_to(bars[0], LEFT, buff=0.08).align_to(bars[0], UP))
        vals.add(M(f"{nobc_mult(10):.2f}", 22, RED).next_to(bars[9], UP, buff=0.08))
        one = DashedLine([X0 - 0.3, Y0 + 0.55, 0], [X0 + 4.8, Y0 + 0.55, 0], color=VC, stroke_width=2.5)
        onel = T("修正后恒为 1", 22, VC).next_to(one, LEFT, buff=0.15)
        btitle = T("都不修正：每步步长是 η 的几倍", 24, INK).move_to([X0 + 2.25, 2.25, 0])
        self.say(f"都不修正时，第 1 步步长放大 {nobc_mult(1):.2f} 倍，第 10 步 {nobc_mult(10):.1f} 倍。",
                 FadeIn(btitle), LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.1), FadeIn(labs),
                 FadeIn(vals), Create(one), FadeIn(onel), FadeOut(hl), run_time=2.0)
        self.wipe()

    # ------------------------------------------------------------ 3. AdamW
    def part_adamw(self):
        self.section("AdamW：把衰减从梯度里拿出来", "3")
        l2 = VGroup(T("Adam + L2", 26, KC, weight=BOLD), M("g ← g + λθ → 进 m、v，再 ÷ √v̂", 24, INK))
        aw = VGroup(T("AdamW", 26, QC, weight=BOLD), M("θ ← θ − η·λ·θ，不经过 m、v", 24, INK))
        for g_ in (l2, aw):
            g_[1].next_to(g_[0], RIGHT, buff=0.35)
        aw.next_to(l2, DOWN, buff=0.2, aligned_edge=LEFT)
        aw[1].align_to(l2[1], LEFT)
        hdr = VGroup(l2, aw).move_to([-0.6, 2.4, 0])
        self.say("L2 的 λθ 进了梯度，会被根号 v 除掉；AdamW 直接减 η·λ·θ。",
                 FadeIn(l2, shift=UP * 0.2), FadeIn(aw, shift=UP * 0.2), run_time=1.0)

        C = Frame2D(-5.8, 1.6, -2.15, 1.3, (0, 3000), (0, 1.05))
        ax = axes_box(C, (0, 3000), (0, 1.05))
        ticks = VGroup()
        for s_ in [1000, 2000, 3000]:
            ticks.add(M(str(s_), 20, INK2).next_to(C(s_, 0), DOWN, buff=0.12))
        for v in [0, 0.5, 1.0]:
            ticks.add(M(f"{v:g}", 20, INK2).next_to(C(0, v), LEFT, buff=0.12))
        xlab = T("步数", 22, INK).next_to(ticks[2], RIGHT, buff=0.15)
        ticks[2].shift(LEFT * 0.1)
        ylab = T("参数均值", 22, INK).next_to(C(0, 1.05), UP, buff=0.12).shift(RIGHT * 0.3)
        setup = VGroup(T("初值都是 1，梯度只有噪声", 24, INK),
                       T("A 组：噪声标准差 10", 24, INK), T("B 组：噪声标准差 0.01", 24, INK),
                       M("η = 1e-3,  λ = 1", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([4.4, 0.0, 0])
        self.say("梯度只有噪声：A 组标准差 10，B 组 0.01。",
                 FadeIn(ax), FadeIn(ticks), FadeIn(xlab), FadeIn(ylab), FadeIn(setup), run_time=1.0)

        S = np.arange(0, 3001, 10)

        def crv(H, k, col, dashed=False):
            m = polyline([C(s_, H[s_, k]) for s_ in S], col, sw=4)
            return DashedVMobject(m, num_dashes=60) if dashed else m
        la, lb = crv(DL, 0, KC), crv(DL, 1, KC, True)
        wa, wb = crv(DW, 0, QC), crv(DW, 1, QC, True)
        v1 = DashedLine(C(1000, 0), C(1000, 1.0), color=MUTED, stroke_width=2)

        def legend(col, name, a, b):
            return VGroup(
                VGroup(Line(ORIGIN, RIGHT * 0.5, color=col, stroke_width=4), T(f"{name}：A 组", 24, col)).arrange(RIGHT, buff=0.15),
                VGroup(DashedLine(ORIGIN, RIGHT * 0.5, color=col, stroke_width=4, dash_length=0.1), T(f"{name}：B 组", 24, col)).arrange(RIGHT, buff=0.15),
                M(f"1000 步：A {a:.2f}  B {b:.2f}", 24, col)).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        legL = legend(KC, "Adam + L2", DL[1000, 0], DL[1000, 1]).move_to([4.5, 0.75, 0])
        self.say(f"Adam + L2：A 组 1000 步还剩 {DL[1000, 0]:.2f}，B 组已降到 {DL[1000, 1]:.2f}。",
                 FadeOut(setup), Create(la, rate_func=linear), Create(lb, rate_func=linear), Create(v1), FadeIn(legL), run_time=2.5)
        legW = legend(QC, "AdamW", DW[1000, 0], DW[1000, 1]).next_to(legL, DOWN, buff=0.4, aligned_edge=LEFT)
        self.say(f"AdamW：两组都按 (1−ηλ)ᵗ 缩，1000 步都约 {(1 - 1e-3) ** 1000:.2f}。",
                 Create(wa, rate_func=linear), Create(wb, rate_func=linear), FadeIn(legW), run_time=2.5)
        self.say("面试答：L2 被根号 v 扭曲；AdamW 解耦，一视同仁。")
        self.wipe()

    # ------------------------------------------------------------ 4. schedules
    def part_sched(self):
        self.section("学习率调度：warmup，再 cosine 或 WSD", "4")
        C = Frame2D(-5.7, 0.6, -1.75, 2.0, (0, T6), (0, 1.05))
        ax = axes_box(C, (0, T6), (0, 1.05))
        ticks = VGroup()
        for s_ in [0, 250, 500, 750, 1000]:
            ticks.add(M(str(s_), 20, INK2).next_to(C(s_, 0), DOWN, buff=0.12))
        for v in [0.1, 0.5, 1.0]:
            ticks.add(M(f"{v:g}", 20, INK2).next_to(C(0, v), LEFT, buff=0.12))
        ylab = T("lr / 峰值", 22, INK).next_to(C(0, 1.05), RIGHT, buff=0.2)
        xlab = T("步数（共 1000 步）", 22, INK).next_to(C(500, 0), DOWN, buff=0.5)
        S = np.arange(1, T6 + 1)
        cos_c = polyline([C(s_, get_lr(s_, T6, 1.0, 0.05)) for s_ in S], QC, sw=4)
        wsd_c = polyline([C(s_, lr_wsd(s_, T6, 1.0)) for s_ in S], KC, sw=4)
        cur = ValueTracker(1)
        dot = always_redraw(lambda: Dot(C(cur.get_value(), get_lr(int(cur.get_value()), T6, 1.0, 0.05)), radius=0.08, color=OC))
        rd = always_redraw(lambda: M(f"第 {int(cur.get_value()):4d} 步  lr = {get_lr(int(cur.get_value()), T6, 1.0, 0.05):.2f} × 峰值",
                                     24, OC).move_to([-2.0, 2.55, 0]))
        self.add(dot, rd)
        quick = lambda t: min(1.0, t * 8)
        self.say("get_lr：前 50 步线性升到峰值，再 cosine 降到 10%。",
                 FadeIn(ax, rate_func=quick), FadeIn(ticks, rate_func=quick), FadeIn(ylab, rate_func=quick),
                 FadeIn(xlab, rate_func=quick), Create(cos_c, rate_func=linear),
                 cur.animate(rate_func=linear).set_value(1000), run_time=5.0)
        dot.clear_updaters(); rd.clear_updaters()

        RX = 4.3
        why = VGroup(T("Adam 第 1 步 = sign 步", 24, INK, weight=BOLD),
                     T("每个权重都挪 ±η", 24, INK),
                     T("v 只由 1 个样本估计", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([RX, 2.05, 0])
        self.say("为什么 warmup：Adam 第 1 步每个权重都挪满 η，v 只见过一个样本。",
                 FadeIn(why, shift=UP * 0.2), FadeOut(rd), run_time=1.0)

        BX, BW = 1.75, 2.2
        r1 = T("第 1 步改动 / 权重（峰值 3e-2）", 22, INK).move_to([RX, 0.75, 0])
        b_no = hbar(1.497, 1.5, BW, RED).move_to([BX, 0.25, 0], aligned_edge=LEFT)
        b_wu = hbar(0.075, 1.5, BW, VC).move_to([BX, -0.25, 0], aligned_edge=LEFT)
        t_no = M("不 warmup 1.50", 22, RED).next_to(b_no, RIGHT, buff=0.12)
        t_wu = M("warmup 0.075", 22, VC).next_to(b_wu, RIGHT, buff=0.12)
        r2 = T("验证 loss", 22, INK).move_to([RX, -0.85, 0])
        v_no = hbar(0.826, 0.85, BW, RED).move_to([BX, -1.35, 0], aligned_edge=LEFT)
        v_wu = hbar(0.716, 0.85, BW, VC).move_to([BX, -1.85, 0], aligned_edge=LEFT)
        tv_no = M("0.826", 22, RED).next_to(v_no, RIGHT, buff=0.12)
        tv_wu = M("0.716", 22, VC).next_to(v_wu, RIGHT, buff=0.12)
        self.say("不 warmup 第 1 步改动达权重的 1.50 倍，warmup 后 0.075。",
                 FadeIn(r1), GrowFromEdge(b_no, LEFT), FadeIn(t_no), GrowFromEdge(b_wu, LEFT), FadeIn(t_wu),
                 FadeIn(r2), GrowFromEdge(v_no, LEFT), GrowFromEdge(v_wu, LEFT), FadeIn(tv_no), FadeIn(tv_wu), run_time=1.6)

        right = VGroup(why, r1, b_no, b_wu, t_no, t_wu, r2, v_no, v_wu, tv_no, tv_wu)
        leg = VGroup(VGroup(Line(ORIGIN, RIGHT * 0.5, color=QC, stroke_width=4), T("warmup + cosine", 24, QC)).arrange(RIGHT, buff=0.15),
                     VGroup(Line(ORIGIN, RIGHT * 0.5, color=KC, stroke_width=4), T("WSD", 24, KC)).arrange(RIGHT, buff=0.15)) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        wsdtxt = VGroup(T("WSD 常数段可随时延长", 24, INK), T("衰减段可从任意存档分叉", 24, INK),
                        T("cosine 要先定总步数", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        rg = VGroup(leg, wsdtxt).arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to([RX - 0.1, 0.6, 0])
        self.say("WSD：峰值保持到最后 200 步才衰减，常数段能随时延长。",
                 FadeOut(right), FadeOut(dot), Create(wsd_c), FadeIn(leg), FadeIn(wsdtxt, shift=LEFT * 0.2), run_time=1.6)
        self.wipe()

    # ------------------------------------------------------------ 5. hyper-parameters
    def part_hparams(self):
        self.section("面试常问：β2 = 0.95 与常用配置", "5")
        C = Frame2D(-5.6, 0.9, -1.85, 2.2, (300, 1000), (0, 1.6))
        shade = Rectangle(width=C(450, 0)[0] - C(400, 0)[0], height=C(0, 1.6)[1] - C(0, 0)[1], stroke_width=0,
                          fill_color=RED, fill_opacity=0.15).move_to((C(400, 0) + C(450, 1.6)) / 2)
        ax = axes_box(C, (300, 1000), (0, 1.6))
        ticks = VGroup()
        for s_ in [400, 450, 700, 1000]:
            ticks.add(M(str(s_), 20, INK2).next_to(C(s_, 0), DOWN, buff=0.12))
        ticks[0].shift(LEFT * 0.12); ticks[1].shift(RIGHT * 0.12)
        for v in [0.5, 1.0, 1.5]:
            ticks.add(M(f"{v:g}", 20, INK2).next_to(C(300, v), LEFT, buff=0.12))
        xlab = T("步数", 22, INK).next_to(C(1000, 0), DOWN, buff=0.45).shift(LEFT * 0.2)
        ylab = T("每步更新 RMS / η", 22, INK).next_to(C(300, 1.6), UP, buff=0.15).shift(RIGHT * 0.6)
        sp = T("梯度 ×10", 22, RED).next_to(shade, RIGHT, buff=0.12).align_to(shade, UP).shift(DOWN * 0.1)
        S = np.arange(300, 1000)
        c999 = polyline([C(s_, R999[s_]) for s_ in S], KC, sw=3)
        c95 = polyline([C(s_, R95[s_]) for s_ in S], QC, sw=3)
        RX = 4.2
        mem = VGroup(T("v 的记忆 ≈ 1/(1−β2) 步", 24, INK),
                     M("β2 = 0.999 → 1000 步", 24, KC),
                     M("β2 = 0.95  →   20 步", 24, QC)).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([RX, 1.6, 0])
        self.say("β2 决定 v 记多久：0.999 约 1000 步，0.95 约 20 步。",
                 FadeIn(ax), FadeIn(ticks), FadeIn(xlab), FadeIn(ylab), FadeIn(mem), run_time=1.0)
        jump = VGroup(T("梯度突增时更新放大", 24, INK),
                      M(f"β2 = 0.999   {JUMP999:.1f}×", 24, KC),
                      M(f"β2 = 0.95    {JUMP95:.1f}×", 24, QC)).arrange(DOWN, aligned_edge=LEFT, buff=0.16).next_to(mem, DOWN, buff=0.5, aligned_edge=LEFT)
        self.say(f"梯度突增 10 倍：0.999 的更新放大 {JUMP999:.1f} 倍，0.95 只有 {JUMP95:.1f} 倍。",
                 FadeIn(shade), FadeIn(sp), Create(c999, rate_func=linear), Create(c95, rate_func=linear), FadeIn(jump), run_time=2.5)
        self.wipe()

        keys = [("β1", "0.9"), ("β2", "0.95"), ("ε", "1e-5"), ("λ", "0.1"), ("梯度裁剪", "1.0"), ("峰值 lr（7B）", "3e-4")]
        cards = VGroup()
        for k, v in keys:
            r = RoundedRectangle(corner_radius=0.1, width=3.9, height=0.9, stroke_color=LINE, stroke_width=1.5,
                                 fill_color=PANEL2, fill_opacity=1)
            kt = T(k, 24, INK).move_to(r.get_left() + RIGHT * 1.05)
            vt = M(v, 28, OC).move_to(r.get_right() + LEFT * 0.85)
            cards.add(VGroup(r, kt, vt))
        cards.arrange_in_grid(rows=2, cols=3, buff=(0.3, 0.25)).move_to([0, 0.95, 0])
        ttl = T("LLM 预训练常用的 AdamW（Llama 2）", 26, INK, weight=BOLD).next_to(cards, UP, buff=0.3)
        self.say("LLM 常用 β=(0.9, 0.95)、ε=1e-5、λ=0.1。",
                 FadeIn(ttl), LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards], lag_ratio=0.12), run_time=1.5)
        lion = VGroup(T("Lion", 26, VC, weight=BOLD),
                      M("更新 = sign(β1·m + (1−β1)·g)", 22, INK),
                      T("一份状态；lr 小约 10 倍，λ 大约 10 倍", 22, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        muon = VGroup(T("Muon", 26, PURPLE, weight=BOLD),
                      T("动量矩阵做 Newton–Schulz 正交化", 22, INK),
                      T("奇异值比 298.7 → 都落在 0.68~1.20", 22, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        two = VGroup(lion, muon).arrange(RIGHT, buff=0.9, aligned_edge=UP).move_to([0, -1.55, 0])
        self.say("Lion 只取符号、省一份状态；Muon 把矩阵更新的奇异值拉平。",
                 FadeIn(two, shift=UP * 0.2), run_time=1.0)
        self.wipe()
