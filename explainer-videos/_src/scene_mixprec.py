import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- numbers (all computed here)


def bf16(x):
    """round-to-nearest-even fp32 -> bf16 -> fp32"""
    x = np.asarray(x, dtype=np.float32)
    b = x.view(np.uint32).astype(np.uint64)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return b.view(np.float32)


def bitstr(x, kind):
    if kind == "fp32":
        u = int(np.float32(x).view(np.uint32)); return format(u, "032b")
    if kind == "fp16":
        u = int(np.float16(x).view(np.uint16)); return format(u, "016b")
    u = int(bf16(np.float32(x)).view(np.uint32)) >> 16
    return format(u, "016b")


THIRD = 1.0 / 3.0
BITS = {k: bitstr(THIRD, k) for k in ("fp32", "fp16", "bf16")}
assert BITS["bf16"] == "0011111010101011"          # 0|01111101|0101011
assert BITS["fp32"][:9] == BITS["bf16"][:9]          # same sign + exponent
V_FP16 = float(np.float16(THIRD))                    # 0.33325195
V_BF16 = float(bf16(THIRD))                          # 0.33398438
V_FP32 = float(np.float32(THIRD))
FP16_MAX = float(np.finfo(np.float16).max)           # 65504
LN_MAX = float(np.log(FP16_MAX))                     # 11.09
EXPS = [(z, float(np.exp(z)), float(np.float16(np.exp(z)))) for z in (10, 11, 12)]
assert np.isfinite(EXPS[1][2]) and np.isinf(EXPS[2][2])

# a gradient sample: main mode + a spike of tiny gradients (rare-token rows of the output layer)
_rng = np.random.default_rng(0)
_n, _k = 20000, 3000
LG = np.concatenate([_rng.normal(-12.5, 2.3, _n - _k), _rng.normal(-24.5, 1.0, _k)])   # log2 |g|
G = 2.0 ** LG


def fates(log2S):
    h = (G * 2.0 ** log2S).astype(np.float16)
    zero = float((h == 0).mean())
    sub = float(((h != 0) & (np.abs(h) < 2.0 ** -14)).mean())
    inf = float(np.isinf(h).mean())
    return zero, sub, 1 - zero - sub - inf, inf


FATE = {s: fates(s) for s in (0, 16, 24)}
assert FATE[16][0] == 0 and FATE[16][3] == 0 and FATE[24][3] > 0 and FATE[0][0] > 0.03

# dynamic loss scaling: init 1024, growth every 3 good steps, inf injected at steps 4 and 5
SCALES, SKIP = [], []
_s, _good = 1024.0, 0
for _i in range(12):
    SCALES.append(_s)
    bad = _i in (4, 5)
    SKIP.append(bad)
    if bad:
        _s *= 0.5; _good = 0
    else:
        _good += 1
        if _good == 3:
            _s *= 2; _good = 0
assert SCALES == [1024, 1024, 1024, 2048, 2048, 1024, 512, 512, 512, 1024, 1024, 1024]

# 1 + 1e-3 in each format, and 1000 updates of +1e-4
ADD16 = float(np.float16(1) + np.float16(1e-3))      # 1.000977
ADDBF = float(bf16(np.float32(1) + bf16(np.float32(1e-3))))   # 1.0
assert ADDBF == 1.0
W32, WBF, MASTER = [1.0], [1.0], [1.0]
w32 = np.float32(1); wbf = bf16(np.float32(1))
for _ in range(1000):
    w32 = np.float32(w32 + np.float32(1e-4))
    wbf = bf16(wbf + bf16(np.float32(1e-4)))
    W32.append(float(w32)); WBF.append(float(wbf)); MASTER.append(float(bf16(w32)))
assert WBF[-1] == 1.0 and abs(W32[-1] - 1.10002) < 1e-5 and MASTER[-1] == 1.1015625


def pc(x):
    return f"{100 * x:.1f}%"


def tint(c, a=0.3):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), a)


BITC = {"s": SC, "e": KC, "m": QC}
NE = {"fp32": 8, "fp16": 5, "bf16": 8}


def strip(kind, cw=0.28, ch=0.46, gap=0.025, size=20):
    bits = BITS[kind]
    ne = NE[kind]
    g = VGroup()
    for i, b in enumerate(bits):
        part = "s" if i == 0 else ("e" if i <= ne else "m")
        c = BITC[part]
        r = RoundedRectangle(corner_radius=0.04, width=cw, height=ch, stroke_color=c, stroke_width=1.4,
                             fill_color=tint(c, 0.32), fill_opacity=1)
        t = M(b, size, INK).move_to(r)
        g.add(VGroup(r, t))
    g.arrange(RIGHT, buff=gap)
    return g


# histogram geometry (log2 axis)
VMIN, VMAX = -30, 22
HX0, HX1 = -6.2, 6.2
HU = (HX1 - HX0) / (VMAX - VMIN)
HBASE = -1.5
HTOP = 1.65
_edges = np.arange(VMIN, VMAX + 1)
HCOUNT = np.histogram(LG, bins=np.arange(-32, 1))[0]          # bins of width 1 on log2|g|
HBIN = np.arange(-32, 0)                                       # left edges
HSCALE = (HTOP - HBASE) / HCOUNT.max()


def hx(v):
    return HX0 + (v - VMIN) * HU


def fate_col(v):
    if v < -25: return RED
    if v < -14: return OC
    if v < 16: return VC
    return PURPLE


def hist(log2S):
    bars = VGroup()
    for left, c in zip(HBIN, HCOUNT):
        v = left + log2S
        h = max(c * HSCALE, 0.001)
        r = Rectangle(width=HU * 0.86, height=h, stroke_width=0, fill_color=fate_col(v + 0.5),
                      fill_opacity=0.9 if c > 0 else 0)
        r.move_to([hx(v + 0.5), HBASE + h / 2, 0])
        bars.add(r)
    return bars


def legend(fr):
    names = [("变成 0", RED), ("次正规", OC), ("正常", VC), ("inf", PURPLE)]
    items = VGroup()
    for (nm, c), v in zip(names, fr):
        sq = Square(0.24, stroke_width=0, fill_color=c, fill_opacity=0.9)
        items.add(VGroup(sq, T(nm, 22, c), M(pc(v), 22, INK)).arrange(RIGHT, buff=0.14))
    items.arrange(RIGHT, buff=0.55).move_to([0, 2.72, 0])
    return items


class MixPrecVideo(Explainer):
    VIDEO_NAME = "mixprec"

    def construct(self):
        self.title_card("浮点格式、混合精度与 NaN", "fp16 和 bf16 各坏在哪，loss scaling 和 fp32 主权重各救什么")
        self.part_bits()
        self.part_fp16()
        self.part_scaling()
        self.part_bf16()
        self.part_nan()
        self.end_card([
            "fp16 范围窄，bf16 精度粗",
            "loss scaling 救 fp16 下溢，遇 inf 跳步减半",
            "主权重和 m、v 留 fp32",
            "NaN：数据 → loss → 梯度 → 激活",
        ])

    # ------------------------------------------------------------ 1. bit layouts
    def part_bits(self):
        self.section("位分配：指数管范围，尾数管精度", "1")
        x0 = -5.25
        ys = {"fp32": 2.45, "fp16": 1.6, "bf16": 0.75}
        strips, labs, cnts = {}, VGroup(), VGroup()
        for k, y in ys.items():
            s = strip(k)
            s.move_to([x0 + s.width / 2, y, 0])
            strips[k] = s
            labs.add(M(k, 26, INK).next_to(s, LEFT, buff=0.25))
            ne, nm = NE[k], len(BITS[k]) - 1 - NE[k]
            cnts.add(M(f"1+{ne}+{nm}", 22, INK).next_to(s, RIGHT, buff=0.25))
        leg = VGroup()
        for nm, c in [("符号 1 位", SC), ("指数：决定范围", KC), ("尾数：决定精度", QC)]:
            sq = Square(0.26, stroke_width=0, fill_color=c, fill_opacity=0.85)
            leg.add(VGroup(sq, T(nm, 24, c)).arrange(RIGHT, buff=0.18))
        leg.arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([4.4, 1.15, 0])
        self.say("三种格式都是 符号 + 指数 + 尾数，只差在位数怎么分。",
                 *[FadeIn(strips[k], shift=RIGHT * 0.2) for k in ys], FadeIn(labs), FadeIn(cnts), FadeIn(leg),
                 run_time=1.5)

        top = VGroup(*strips["fp32"][:16])
        h1 = SurroundingRectangle(top, color=OC, buff=0.06, stroke_width=3)
        h2 = SurroundingRectangle(strips["bf16"], color=OC, buff=0.06, stroke_width=3)
        link = arrow(h1.get_bottom() + LEFT * 1.6, h2.get_top() + LEFT * 1.6, color=OC, buff=0.05)
        self.say("bf16 就是 fp32 的高 16 位：指数照搬 8 位，尾数砍到 7 位。",
                 Succession(Create(h1), AnimationGroup(TransformFromCopy(h1, h2), GrowArrow(link))), run_time=1.6)

        # table
        cols = [-5.55, -3.25, -0.55, 2.25, 5.0]
        heads = [("格式", INK), ("最大值", KC), ("最小正规数", KC), ("1 附近的间隔", QC), ("1/3 存成", QC)]
        hy, ry = -0.2, [-0.78, -1.36, -1.94]
        H = VGroup(*[T(t, 22, c, weight=BOLD).move_to([x, hy, 0]) for (t, c), x in zip(heads, cols)])
        rule = Line([-6.5, hy - 0.27, 0], [6.5, hy - 0.27, 0], color=LINE, stroke_width=2)
        data = [("fp32", "3.4e38", "1.2e−38", "1.2e−7", f"{V_FP32:.7f}"),
                ("fp16", "65504", "6.1e−5", "9.8e−4", f"{V_FP16:.7f}"),
                ("bf16", "3.4e38", "1.2e−38", "7.8e−3", f"{V_BF16:.7f}")]
        emph = {(1, 1): RED, (1, 2): RED, (2, 3): RED}
        cells = [[M(v, 24, emph.get((i, j), INK)).move_to([cols[j], ry[i], 0]) for j, v in enumerate(r)]
                 for i, r in enumerate(data)]
        rng_cells = VGroup(*[cells[i][j] for i in range(3) for j in (0, 1, 2)])
        exp_hl = VGroup(*[SurroundingRectangle(VGroup(*strips[k][1:1 + NE[k]]), color=KC, buff=0.04, stroke_width=2.5)
                          for k in ys])
        self.say(f"指数位管范围：fp16 只有 5 位，最大 {FP16_MAX:.0f}，最小正规数 6.1e−5。",
                 FadeOut(h1), FadeOut(h2), FadeOut(link), Create(exp_hl),
                 FadeIn(VGroup(*H[:3])), Create(rule), FadeIn(rng_cells), run_time=1.3)

        man_hl = VGroup(*[SurroundingRectangle(VGroup(*strips[k][1 + NE[k]:]), color=QC, buff=0.04, stroke_width=2.5)
                          for k in ys])
        prec = VGroup(*[cells[i][j] for i in range(3) for j in (3, 4)])
        self.say("尾数位管精度：1 附近 bf16 的间隔 0.0078，比 fp16 粗 8 倍。",
                 FadeOut(exp_hl), Create(man_hl), FadeIn(VGroup(*H[3:])), FadeIn(prec), run_time=1.2)

        self.play_more(Indicate(VGroup(cells[1][1], cells[2][3]), color=RED, scale_factor=1.15), run_time=1.0)
        self.wipe()

    # ------------------------------------------------------------ 2. fp16 failure modes
    def part_fp16(self):
        self.section("fp16 的两种死法：上溢成 inf、下溢成 0", "2")
        x0, U = -4.4, 6.9 / 165000
        rows = VGroup()
        line_x = x0 + FP16_MAX * U
        for i, (z, e, h) in enumerate(EXPS):
            y = 2.0 - i * 0.85
            lab = M(f"exp({z})", 24, INK).move_to([x0 - 0.9, y, 0])
            ok = np.isfinite(h)
            b = Rectangle(width=e * U, height=0.5, stroke_width=0, fill_color=VC if ok else RED, fill_opacity=0.8)
            b.move_to([x0 + e * U / 2, y, 0])
            val = M(f"{e:,.0f}".replace(",", " ") + ("" if ok else "  → inf"), 24, INK if ok else RED)
            val.move_to([max(b.get_right()[0], line_x) + 0.2, y, 0], aligned_edge=LEFT)
            rows.add(VGroup(lab, b, val))
        lim = DashedLine([line_x, 2.55, 0], [line_x, 0.0, 0], color=RED, dash_length=0.1, stroke_width=3)
        limt = T(f"fp16 上限 {FP16_MAX:.0f}", 24, RED).next_to(lim, UP, buff=0.08)
        rule1 = M(f"z > ln {FP16_MAX:.0f} ≈ {LN_MAX:.2f}  ⇒  exp(z) = inf", 28, OC).move_to([0, -0.85, 0])
        rule2 = T("fp32 / bf16 要到 z ≈ 88.7 才溢出", 26, INK).move_to([0, -1.6, 0])
        self.say(f"上溢：logit 超过 {LN_MAX:.2f}，exp 就超过 {FP16_MAX:.0f}，fp16 存成 inf。",
                 Succession(AnimationGroup(Create(lim), FadeIn(limt), *[FadeIn(r[0]) for r in rows],
                                           *[GrowFromEdge(r[1], LEFT) for r in rows]),
                            AnimationGroup(*[FadeIn(r[2]) for r in rows], FadeIn(rule1), FadeIn(rule2))),
                 run_time=2.2)
        self.wipe()

        # histogram of gradients
        axis = Line([HX0 - 0.1, HBASE, 0], [HX1 + 0.1, HBASE, 0], color=INK2, stroke_width=2)
        ticks = VGroup()
        for v in range(-28, 21, 8):
            ticks.add(Line([hx(v), HBASE, 0], [hx(v), HBASE - 0.08, 0], color=INK2, stroke_width=2))
            ticks.add(M(str(v).replace("-", "−"), 20, INK).move_to([hx(v), HBASE - 0.3, 0]))
        xl = T("log₂ |梯度 × S|", 22, INK).move_to([HX1 - 1.0, HBASE - 0.7, 0])
        marks = VGroup()
        for v, txt, c, side in [(-25, "此线以左 → 0", RED, LEFT), (-14, "最小正规 6.1e−5", OC, RIGHT),
                                (np.log2(FP16_MAX), "上限 65504", PURPLE, LEFT)]:
            ln = DashedLine([hx(v), HBASE, 0], [hx(v), 2.05, 0], color=c, dash_length=0.08, stroke_width=2.5)
            t = T(txt, 22, c)
            if side is LEFT:
                t.move_to([hx(v) - 0.1 - t.width / 2, 2.2, 0])
            else:
                t.move_to([hx(v) + 0.1 + t.width / 2, 2.2, 0])
            marks.add(VGroup(ln, t))
        self.hist = hist(0)
        self.hframe = VGroup(axis, ticks, xl, marks)
        self.slab = T("S = 1", 30, OC).move_to([-5.4, 1.2, 0])
        self.say("下溢：这是一次反向里 2 万个梯度，横轴是 log₂|g|。",
                 FadeIn(self.hframe), LaggedStart(*[GrowFromEdge(b, DOWN) for b in self.hist], lag_ratio=0.02),
                 FadeIn(self.slab), run_time=1.6)
        self.leg = legend(FATE[0])
        self.say(f"直接存成 fp16：{pc(FATE[0][0])} 变成 0，{pc(FATE[0][1])} 掉进次正规区。",
                 FadeIn(self.leg), Indicate(VGroup(*[b for b, l in zip(self.hist, HBIN) if l < -14]), color=OC,
                                            scale_factor=1.05))

    # ------------------------------------------------------------ 3. loss scaling
    def part_scaling(self):
        self.section("loss scaling：把直方图整体右移", "3")
        h16 = hist(16)
        s16 = T("S = 2¹⁶ = 65536", 30, OC).move_to([-4.3, 1.2, 0])
        sh = Arrow([hx(-12), 0.55, 0], [hx(4), 0.55, 0], color=OC, buff=0, stroke_width=4,
                   max_tip_length_to_length_ratio=0.12)
        sht = M("× S：右移 16 格", 24, OC).next_to(sh, UP, buff=0.08)
        self.say("loss 乘 S = 65536，每个梯度也乘 S，直方图右移 16 格。",
                 Succession(AnimationGroup(Transform(self.hist, h16), Transform(self.slab, s16),
                                           Transform(self.leg, legend(FATE[16])), run_time=2.0),
                            AnimationGroup(GrowArrow(sh), FadeIn(sht), run_time=0.6)), run_time=2.6)

        un = VGroup(M("step 前：g ← g / S", 26, INK), T("在 fp32 里做，数值不变", 24, INK)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.15).next_to(self.slab, DOWN, buff=0.35, aligned_edge=LEFT)
        self.say("没有 0 也没有 inf 了；step 前再除回 S，结果不变。",
                 FadeOut(sh), FadeOut(sht), FadeIn(un, shift=UP * 0.15))

        h24 = hist(24)
        s24 = T("S = 2²⁴", 30, OC).move_to(self.slab, aligned_edge=LEFT)
        self.say(f"S 太大也不行：2²⁴ 时，{pc(FATE[24][3])} 的梯度越过 65504 变 inf。",
                 FadeOut(un), Transform(self.hist, h24), Transform(self.slab, s24), Transform(self.leg, legend(FATE[24])),
                 run_time=1.6)
        self.wipe()

        # dynamic scaling trajectory
        xs = [-4.6 + i * 0.85 for i in range(12)]
        def yy(s):
            return -1.05 + (np.log2(s) - 9) * 1.15
        ylabs = VGroup(*[M(str(s), 22, INK).move_to([-5.75, yy(s), 0]) for s in (512, 1024, 2048)])
        grid = VGroup(*[DashedLine([-5.1, yy(s), 0], [6.0, yy(s), 0], color=LINE, dash_length=0.08, stroke_width=1.5)
                        for s in (512, 1024, 2048)])
        xax = VGroup(*[M(str(i), 20, INK).move_to([xs[i], -1.65, 0]) for i in range(12)])
        xn = T("训练步", 22, INK).move_to([5.85, -1.65, 0])
        segs, dots, marks = VGroup(), VGroup(), VGroup()
        for i, s in enumerate(SCALES):
            dots.add(Dot([xs[i], yy(s), 0], radius=0.09, color=RED if SKIP[i] else VC))
            if i:
                segs.add(Line([xs[i - 1], yy(SCALES[i - 1]), 0], [xs[i], yy(SCALES[i - 1]), 0], color=OC, stroke_width=3))
                if SCALES[i] != SCALES[i - 1]:
                    segs.add(Line([xs[i], yy(SCALES[i - 1]), 0], [xs[i], yy(s), 0], color=OC, stroke_width=3))
            if SKIP[i]:
                marks.add(T("跳过", 22, RED).next_to(dots[-1], UP, buff=0.14))
        r1 = T("梯度出现 inf/NaN → 跳过这一步，S × 0.5", 24, RED)
        r2 = T("连续 N = 3 步正常 → S × 2", 24, VC)
        rules = VGroup(r1, r2).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([0, 2.45, 0])
        title = T("每步用的 S", 22, OC).move_to([-5.75, yy(2048) + 0.5, 0])
        self.say("动态调 S：遇 inf 跳过这一步、S 减半；连续 N 步正常就翻倍。",
                 Succession(AnimationGroup(FadeIn(rules), FadeIn(ylabs), FadeIn(grid), FadeIn(xax), FadeIn(xn),
                                           FadeIn(title), run_time=1.0),
                            AnimationGroup(Create(segs), LaggedStart(*[FadeIn(d, scale=0.5) for d in dots], lag_ratio=0.1),
                                           run_time=1.8)), run_time=2.8)
        dflt = T("PyTorch GradScaler 默认：S 从 65536 起，2000 步正常才翻倍", 22, OC).move_to([0, -2.25, 0])
        self.say("第 4、5 步有 inf：都不更新，S 降到 512，再每 3 步翻倍。",
                 FadeIn(marks), Indicate(VGroup(dots[4], dots[5]), color=RED, scale_factor=1.6), FadeIn(dflt),
                 run_time=1.2)
        self.wipe()

    # ------------------------------------------------------------ 4. bf16
    def part_bf16(self):
        self.section("bf16：不用 scaler，但小更新会被吞", "4")
        L0, L1 = -45, 40
        X0, X1 = -5.3, 6.0
        def lx(v):
            return X0 + (v - L0) / (L1 - L0) * (X1 - X0)
        rows = [("fp16", 1.9, np.log10(5.96e-8), np.log10(6.1e-5), np.log10(65504), KC),
                ("bf16", 0.95, np.log10(9.2e-41), np.log10(1.18e-38), np.log10(3.39e38), VC)]
        g = VGroup()
        for nm, y, lsub, lnorm, lmax, c in rows:
            sub = Rectangle(width=lx(lnorm) - lx(lsub), height=0.42, stroke_width=0, fill_color=c, fill_opacity=0.3)
            sub.move_to([(lx(lnorm) + lx(lsub)) / 2, y, 0])
            nor = Rectangle(width=lx(lmax) - lx(lnorm), height=0.42, stroke_width=0, fill_color=c, fill_opacity=0.85)
            nor.move_to([(lx(lmax) + lx(lnorm)) / 2, y, 0])
            g.add(VGroup(M(nm, 24, INK).move_to([-6.15, y, 0]), sub, nor))
        lo, hi = np.log10(G.min()), np.log10(G.max())
        gb = Rectangle(width=lx(hi) - lx(lo), height=0.42, stroke_width=0, fill_color=OC, fill_opacity=0.9)
        gb.move_to([(lx(lo) + lx(hi)) / 2, 0.0, 0])
        gl = T("梯度", 24, OC).move_to([-6.15, 0.0, 0])
        guide = VGroup(DashedLine([lx(lo), 0.2, 0], [lx(lo), 2.2, 0], color=OC, dash_length=0.07, stroke_width=2),
                       DashedLine([lx(hi), 0.2, 0], [lx(hi), 2.2, 0], color=OC, dash_length=0.07, stroke_width=2))
        ax = Line([X0, -0.6, 0], [X1, -0.6, 0], color=INK2, stroke_width=2)
        tk = VGroup()
        for v, s in [(-40, "1e−40"), (-20, "1e−20"), (0, "1"), (20, "1e20"), (38.5, "3e38")]:
            tk.add(Line([lx(v), -0.6, 0], [lx(v), -0.68, 0], color=INK2, stroke_width=2))
            tk.add(M(s, 20, INK).move_to([lx(v), -0.92, 0]))
        cap = T("浅色段是次正规数：能表示，但有效位越来越少", 22, INK).move_to([0.3, -1.6, 0])
        self.say("bf16 指数和 fp32 一样 8 位：梯度落不到下溢区，一般不用 scaler。",
                 FadeIn(g), FadeIn(ax), FadeIn(tk), FadeIn(gl), GrowFromEdge(gb, LEFT), Create(guide), FadeIn(cap),
                 run_time=1.5)
        self.wipe()

        # number lines near 1
        A, B = 0.9925, 1.0185
        NX0, NX1 = -5.6, 5.6
        def nx(v):
            return NX0 + (v - A) / (B - A) * (NX1 - NX0)
        def numline(y, step_lo, step_hi, c):
            ln = Line([NX0, y, 0], [NX1, y, 0], color=INK2, stroke_width=2)
            tks = VGroup()
            v = 1.0
            while v > A:
                tks.add(Line([nx(v), y - 0.13, 0], [nx(v), y + 0.13, 0], color=c, stroke_width=2.5)); v -= step_lo
            v = 1.0 + step_hi
            while v < B:
                tks.add(Line([nx(v), y - 0.13, 0], [nx(v), y + 0.13, 0], color=c, stroke_width=2.5)); v += step_hi
            return VGroup(ln, tks)
        y16, yb = 1.85, -0.05
        n16 = numline(y16, 2 ** -11, 2 ** -10, KC)
        nb = numline(yb, 2 ** -8, 2 ** -7, VC)
        l16 = M("fp16", 24, KC).move_to([-6.2, y16, 0])
        lb = M("bf16", 24, VC).move_to([-6.2, yb, 0])
        one16 = M("1", 22, INK).move_to([nx(1.0), y16 + 0.42, 0])
        btk = VGroup(*[M(s, 20, INK).move_to([nx(v), yb + 0.42, 0])
                       for v, s in [(1 - 2 ** -8, "0.99609"), (1.0, "1"), (1 + 2 ** -7, "1.00781"), (1 + 2 ** -6, "1.01563")]])
        gap16 = M("间隔 2⁻¹⁰ ≈ 0.00098", 22, KC).move_to([3.4, y16 + 0.45, 0])
        self.say("代价是精度：1 附近 bf16 的间隔，是 fp16 的 8 倍。",
                 FadeIn(n16), FadeIn(nb), FadeIn(l16), FadeIn(lb), FadeIn(one16), FadeIn(btk), FadeIn(gap16),
                 run_time=1.3)

        p = 1.001
        d16 = Dot([nx(p), y16, 0], radius=0.09, color=OC)
        db = Dot([nx(p), yb, 0], radius=0.09, color=RED)
        r16 = M(f"1 + 0.001 → {ADD16:.6f}", 24, OC).move_to([nx(p) + 0.2, y16 - 0.55, 0], aligned_edge=LEFT)
        rb = M("1 + 0.001 → 1.000000", 24, RED).move_to([nx(p) + 0.2, yb - 0.55, 0], aligned_edge=LEFT)
        snap = Arrow([nx(p), yb - 0.25, 0], [nx(1.0), yb - 0.25, 0], color=RED, buff=0, stroke_width=3,
                     max_tip_length_to_length_ratio=0.5, tip_length=0.14)
        eat = T("增量不到间隔的一半，被舍入吞掉", 24, RED).move_to([0, -1.35, 0])
        self.say("1 + 0.001：fp16 还存得下，bf16 舍入回 1，更新被吞掉。",
                 Succession(AnimationGroup(FadeIn(d16), FadeIn(db), FadeIn(r16), FadeIn(rb)),
                            AnimationGroup(GrowArrow(snap), FadeIn(eat))), run_time=1.8)
        self.wipe()

        # 1000 small updates
        CX0, CX1 = -5.0, 2.9
        def cx(s):
            return CX0 + s / 1000 * (CX1 - CX0)
        def cy(v):
            return -1.45 + (v - 1.0) / 0.11 * 3.6
        frame = VGroup(Line([CX0, cy(1.0), 0], [CX1 + 0.1, cy(1.0), 0], color=INK2, stroke_width=2),
                       Line([CX0, cy(1.0), 0], [CX0, cy(1.11), 0], color=INK2, stroke_width=2))
        yt = VGroup(*[M(f"{v:.2f}", 20, INK).move_to([CX0 - 0.5, cy(v), 0]) for v in (1.0, 1.05, 1.10)])
        xt = VGroup(*[M(str(s), 20, INK).move_to([cx(s), cy(1.0) - 0.3, 0]) for s in (0, 500, 1000)])
        xn = T("更新步数（每步 +1e−4）", 22, INK).move_to([-0.7, cy(1.0) - 0.75, 0])
        steps = np.arange(0, 1001, 5)
        def curve(vals, c, sw=4):
            m = VMobject().set_points_as_corners([[cx(s), cy(vals[s]), 0] for s in steps])
            return m.set_stroke(c, sw)
        c32, cbf, cms = curve(W32, VC, 5), curve(WBF, RED), curve(MASTER, OC, 3.5)
        t32 = M(f"fp32  {W32[-1]:.5f}", 22, VC).move_to([CX1 + 0.2, cy(W32[-1]) - 0.32, 0], aligned_edge=LEFT)
        tbf = M(f"bf16 直接加  {WBF[-1]:.5f}", 22, RED).move_to([CX1 + 0.2, cy(1.0) + 0.3, 0], aligned_edge=LEFT)
        tms = VGroup(T("fp32 主权重 → bf16", 22, OC), M(f"{MASTER[-1]:.5f}", 22, OC)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.08).move_to([CX1 + 0.2, cy(MASTER[-1]) + 0.55, 0], aligned_edge=LEFT)
        self.say("每步加 1e−4 共 1000 步：fp32 到 1.1，bf16 直接加一直是 1。",
                 Succession(AnimationGroup(FadeIn(frame), FadeIn(yt), FadeIn(xt), FadeIn(xn), run_time=0.7),
                            AnimationGroup(Create(c32), Create(cbf), run_time=1.6),
                            AnimationGroup(FadeIn(t32), FadeIn(tbf), run_time=0.5)), run_time=2.8)
        self.say("所以主权重、Adam 的 m 和 v 都留 fp32，更新在 fp32 里累加。",
                 Create(cms), FadeIn(tms), run_time=1.6)
        self.wipe()

    # ------------------------------------------------------------ 5. NaN
    def part_nan(self):
        self.section("NaN 从哪来，按什么顺序查", "5")
        cards_spec = [("inf − inf = NaN", "fp16 里 exp 溢出后再相减"),
                      ("0 × inf = NaN", "梯度裁剪系数为 0，乘上 inf 梯度"),
                      ("log(0) = −∞", "交叉熵里概率下溢成 0"),
                      ("softmax(全 −∞) = 0/0", "整行被 mask 掉的 pad 查询")]
        cards = VGroup()
        for i, (f, w) in enumerate(cards_spec):
            r = RoundedRectangle(corner_radius=0.12, width=6.1, height=1.35, stroke_color=RED, stroke_width=2,
                                 fill_color=RED, fill_opacity=0.1)
            t = VGroup(M(f, 28, RED), T(w, 24, INK)).arrange(DOWN, buff=0.17).move_to(r)
            cards.add(VGroup(r, t))
        cards.arrange_in_grid(2, 2, buff=(0.4, 0.3)).move_to([0, 1.55, 0])
        self.say("NaN 常见来源：inf − inf、0 × inf、log(0)、全 −∞ 行的 softmax。",
                 LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards], lag_ratio=0.25), run_time=1.6)

        labels = ["前向激活", "反向梯度", "step 后参数", "下一个干净 batch"]
        vals = ["12.5%", "100%", "100%", "100%"]
        chain = VGroup()
        for lab, v in zip(labels, vals):
            b = RoundedRectangle(corner_radius=0.1, width=2.55, height=0.95, stroke_color=SC, stroke_width=2,
                                 fill_color=SC, fill_opacity=0.12 + (0.5 if v == "100%" else 0.05))
            t = VGroup(T(lab, 22, INK), M(v + " NaN", 24, INK)).arrange(DOWN, buff=0.08).move_to(b)
            chain.add(VGroup(b, t))
        chain.arrange(RIGHT, buff=0.42).move_to([0, -1.55, 0])
        arrs = VGroup(*[arrow(chain[i].get_right(), chain[i + 1].get_left(), color=SC, buff=0.05) for i in range(3)])
        self.say("NaN 只进不出：8 条样本坏 1 条，反向一求和，梯度 100% 是 NaN。",
                 LaggedStart(*[FadeIn(c) for c in chain], lag_ratio=0.3), Create(arrs), run_time=1.6)
        self.wipe()

        steps = [("① 数据", "有效 label 数 = 0？", "输入里有 NaN？", QC),
                 ("② loss", "坏 batch 单独前向", "loss 是否有限", KC),
                 ("③ 每层梯度范数", "‖∂L/∂W‖ 逐层看", "哪一层先变大", OC),
                 ("④ 激活", "forward hook", "第一个非有限输出", SC)]
        flow = VGroup()
        for t, a, b, c in steps:
            bx = RoundedRectangle(corner_radius=0.12, width=2.85, height=0.85, stroke_color=c, stroke_width=2.5,
                                  fill_color=c, fill_opacity=0.18)
            tt = T(t, 26, INK, weight=BOLD).move_to(bx)
            if tt.width > 2.6:
                tt.scale_to_fit_width(2.6)
            det = VGroup(T(a, 22, c) if not a.startswith("‖") and not a.startswith("forward") else M(a, 22, c),
                         T(b, 22, c)).arrange(DOWN, buff=0.14)
            det.next_to(bx, DOWN, buff=0.3)
            flow.add(VGroup(VGroup(bx, tt), det))
        flow.arrange(RIGHT, buff=0.38, aligned_edge=UP).move_to([0, 1.55, 0])
        farr = VGroup(*[arrow(flow[i][0].get_right(), flow[i + 1][0].get_left(), color=INK2, buff=0.05)
                        for i in range(3)])
        self.say("排查顺序：数据、loss、每层梯度范数，最后是第一个非有限激活。",
                 Succession(AnimationGroup(LaggedStart(*[FadeIn(f[0], shift=RIGHT * 0.15) for f in flow], lag_ratio=0.3),
                                           Create(farr), run_time=1.6),
                            LaggedStart(*[FadeIn(f[1]) for f in flow], lag_ratio=0.2, run_time=0.9)), run_time=2.5)

        ex = VGroup(M("loss = sum(ce × mask) / mask.sum()", 24, INK),
                    M("     = 0 / 0 = NaN", 24, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0, -1.35, 0])
        hl = SurroundingRectangle(VGroup(flow[0], flow[1]), color=RED, buff=0.12, stroke_width=3)
        self.say("比如回复全被截掉，有效 label 为 0，masked loss 就是 0/0。",
                 Create(hl), FadeIn(ex, shift=UP * 0.15), run_time=1.0)

        hl2 = SurroundingRectangle(VGroup(flow[2], flow[3]), color=OC, buff=0.12, stroke_width=3)
        ex2 = T("按调用顺序记录每层输出：第一个“输入有限、输出非有限”的模块就是元凶", 22, OC).move_to([0, -1.35, 0])
        if ex2.width > 12.6:
            ex2.scale_to_fit_width(12.6)
        self.say("数据没问题，就看哪层梯度先炸，再用 forward hook 找坏模块。",
                 ReplacementTransform(hl, hl2), FadeOut(ex), FadeIn(ex2), run_time=1.0)
        self.wipe()
