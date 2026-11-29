import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

# ---------------------------------------------------------------- numbers
EPS = 1e-5

# 1. one token row: LayerNorm vs RMSNorm (gamma = 1, beta = 0)
ROW = np.round(np.random.default_rng(4).normal(0.8, 1.0, 8), 1)
MU = ROW.mean()
SD = np.sqrt(ROW.var() + EPS)
RMS = np.sqrt((ROW ** 2).mean() + 1e-6)
LNROW = (ROW - MU) / SD
RMSROW = ROW / RMS
assert abs(LNROW.mean()) < 1e-9 and RMSROW.mean() > 0.5
GRID = np.random.default_rng(11).normal(0.3, 1.0, (6, 8))
GRID[2] = ROW
SEL = 2


# 2. 50-layer ReLU MLP without norm / residual: RMS of the activations per layer
def deep_relu(std, L=50, d=256, B=256, seed=0):
    g = np.random.default_rng(seed)
    h = g.normal(0, 1, (B, d))
    out = [float(np.sqrt((h ** 2).mean()))]
    for _ in range(L):
        W = g.normal(0, std, (d, d))
        h = np.maximum(h @ W.T, 0)
        out.append(float(np.sqrt((h ** 2).mean())))
    return np.array(out)


INITS = [(1 / 16, "σ = 1/√n", "每层 ×0.5", RED), (np.sqrt(2 / 256), "Kaiming √(2/n)", "每层 ×1", VC),
         (0.12, "σ = 0.12", "每层 ×1.84", KC)]
CURVES = [deep_relu(s) for s, *_ in INITS]
assert CURVES[0][-1] < 1e-6 and 0.2 < CURVES[1][-1] < 2 and CURVES[2][-1] > 1e5


# 4./5. toy residual net (FFN sub-layers, d = 64, 12 layers) at init: Post-LN vs Pre-LN
def _lnf(x):
    mu = x.mean(-1, keepdims=True)
    sd = np.sqrt(x.var(-1, keepdims=True) + EPS)
    xh = (x - mu) / sd
    return xh, (xh, sd)


def _lnb(c, g):
    xh, sd = c
    return (g - g.mean(-1, keepdims=True) - xh * (g * xh).mean(-1, keepdims=True)) / sd


def toy(pre, L=12, d=64, B=256, seed=0, V=64):
    r = np.random.default_rng(seed)
    W1 = [r.normal(0, np.sqrt(2 / (5 * d)), (d, 4 * d)) for _ in range(L)]
    W2 = [r.normal(0, np.sqrt(2 / (5 * d)), (4 * d, d)) for _ in range(L)]
    Wo = r.normal(0, np.sqrt(1 / d), (d, V))
    x = r.normal(0, 1, (B, d)); y = r.integers(0, V, B)
    cache, norms = [], [float(np.sqrt((x ** 2).sum(-1)).mean())]
    for l in range(L):
        if pre:
            xh, c = _lnf(x); z = xh @ W1[l]; a = np.maximum(z, 0); cache.append((c, z, a)); x = x + a @ W2[l]
        else:
            z = x @ W1[l]; a = np.maximum(z, 0); xh, c = _lnf(x + a @ W2[l]); cache.append((c, z, a)); x = xh
        norms.append(float(np.sqrt((x ** 2).sum(-1)).mean()))
    if pre:
        hf, cf = _lnf(x)
    else:
        hf = x
    lg = hf @ Wo
    p = np.exp(lg - lg.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    p[np.arange(B), y] -= 1
    g = (p / B) @ Wo.T
    if pre:
        g = _lnb(cf, g)
    gW2 = [0.0] * L
    for l in range(L - 1, -1, -1):
        c, z, a = cache[l]
        if pre:
            gW2[l] = float(np.linalg.norm(a.T @ g))
            g = g + _lnb(c, ((g @ W2[l].T) * (z > 0)) @ W1[l].T)
        else:
            gs = _lnb(c, g)
            gW2[l] = float(np.linalg.norm(a.T @ gs))
            g = gs + ((gs @ W2[l].T) * (z > 0)) @ W1[l].T
    return np.array(gW2), np.array(norms)


NSEED = 8
G_POST = np.mean([toy(False, seed=s)[0] for s in range(NSEED)], 0)
G_PRE = np.mean([toy(True, seed=s)[0] for s in range(NSEED)], 0)
N_POST = np.mean([toy(False, seed=s)[1] for s in range(NSEED)], 0)
N_PRE = np.mean([toy(True, seed=s)[1] for s in range(NSEED)], 0)
assert G_POST[-1] / G_POST[0] > 1.3 and G_PRE[-1] / G_PRE[0] < 0.8 and N_PRE[-1] > 2 * N_PRE[0]

# tutorial runs (12-layer Transformer, lr = 1e-2, 100 steps; last-10-step loss) and 24-layer MiniMind init
LR_RES = [("Post-LN", "无 warmup", 3.201, KC), ("Post-LN", "warmup 50 步", 1.396, OC), ("Pre-LN", "无 warmup", 0.988, VC)]
UNIGRAM = 3.406
RES_PLAIN = [(1, "0（下溢）"), (25, "3.6e−19"), (50, "5.5e−3")]
RES_PRELN = [(1, "0.32"), (25, "0.24"), (50, "0.22")]
MM_RAW = [(0, 0.160), (12, 0.594), (24, 0.894)]
MM_SCL = [(0, 0.160), (12, 0.168), (24, 0.179)]


def tint(c, a=0.3):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), a)


def f2(x):
    s = f"{x:.2f}"
    if s.startswith("-"):
        s = "−" + s[1:]
    if s == "−0.00":
        s = "0.00"
    return s


def pbox(w, h, c, label, size=24, mono=False):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=c, stroke_width=2.5,
                         fill_color=c, fill_opacity=0.18)
    t = (M(label, size, INK) if mono else T(label, size, INK)).move_to(r)
    if t.width > w * 0.9:
        t.scale_to_fit_width(w * 0.9)
    return VGroup(r, t)


def plus(c=INK):
    circ = Circle(radius=0.2, stroke_color=c, stroke_width=2.5, fill_color=BG, fill_opacity=1)
    return VGroup(circ, M("+", 26, c).move_to(circ))


class PreNormVideo(Explainer):
    VIDEO_NAME = "prenorm"

    def construct(self):
        self.title_card("残差流：Pre-LN、Post-LN 与初始化", "归一化沿哪个轴，方差怎么逐层传，梯度走哪条路")
        self.part_axes()
        self.part_init()
        self.part_residual()
        self.part_prepost()
        self.part_cost()
        self.end_card([
            "BN 沿 batch 统计；LN、RMSNorm 每个 token 自己算",
            "方差逐层相乘：Kaiming 让每层 ×1",
            "Pre-LN 主干是恒等路径，Post-LN 要 warmup",
            "残差流越加越大：final norm + 1/√(2L) 缩放",
        ])

    # ------------------------------------------------------------ 1. axes
    def part_axes(self):
        self.section("BN、LN、RMSNorm：在哪个轴上求均值", "1")
        cw, ch, gap = 0.6, 0.38, 0.05
        lo, hi = GRID.min(), GRID.max()
        grid = VGroup()
        for i in range(6):
            r = VGroup()
            for j in range(8):
                v = GRID[i, j]
                col = interpolate_color(ManimColor(PANEL2), ManimColor(QC), (v - lo) / (hi - lo) * 0.85 + 0.1)
                r.add(RoundedRectangle(corner_radius=0.05, width=cw, height=ch, stroke_color=LINE, stroke_width=1.2,
                                       fill_color=col, fill_opacity=1))
            r.arrange(RIGHT, buff=gap)
            grid.add(r)
        grid.arrange(DOWN, buff=gap).move_to([-2.9, 1.15, 0])
        rl = VGroup(*[M(f"token {i + 1}", 20, INK).next_to(grid[i], LEFT, buff=0.2) for i in range(6)])
        dl = M("D = 8 个特征维 →", 22, INK).next_to(grid, UP, buff=0.15)
        self.say("把 [B, T, D] 摊平：每行是一个 token，每列是一个特征维。",
                 FadeIn(grid), FadeIn(rl), FadeIn(dl), run_time=1.2)

        col = VGroup(*[grid[i][3] for i in range(6)])
        hc = SurroundingRectangle(col, color=KC, buff=0.05, stroke_width=3.5)
        bn = VGroup(T("BatchNorm：每列一组 μ、σ", 26, KC),
                    T("跨整个 batch 的 token 统计", 24, INK),
                    T("训练、推理两套行为", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([3.7, 1.9, 0])
        self.say("BatchNorm 沿列统计：每个特征维跨整个 batch 求，别的句子也掺进来。",
                 Create(hc), FadeIn(bn, shift=LEFT * 0.2), run_time=1.0)

        hr = SurroundingRectangle(grid[SEL], color=VC, buff=0.05, stroke_width=3.5)
        lnl = VGroup(T("LayerNorm：每行一组 μ、σ", 26, VC),
                     T("只看这个 token 自己的 D 维", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        lnl.next_to(bn, DOWN, buff=0.35, aligned_edge=LEFT)
        self.say("LayerNorm 沿行统计：每个 token 只用自己的 D 个数，和 batch 无关。",
                 ReplacementTransform(hc, hr), bn.animate.set_opacity(0.35), FadeIn(lnl, shift=LEFT * 0.2), run_time=1.0)

        # the selected row, LN vs RMSNorm
        cw2, ch2 = 0.86, 0.42
        def vrow(vals, c, nd_fmt):
            return VGroup(*[cell(nd_fmt(v), cw2, ch2, fill=tint(c, 0.35), size=22) for v in vals]).arrange(RIGHT, buff=0.06)
        r0 = vrow(ROW, QC, lambda v: f"{v:.1f}".replace("-", "−"))
        r1 = vrow(LNROW, VC, f2)
        r2 = vrow(RMSROW, OC, f2)
        rows = VGroup(r0, r1, r2).arrange(DOWN, buff=0.12).move_to([-0.9, -1.4, 0])
        labs = VGroup(M("x", 24, QC), T("LN", 24, VC), T("RMSNorm", 24, OC))
        for lb, rr in zip(labs, rows):
            lb.next_to(rr, LEFT, buff=0.25)
        means = VGroup(T(f"均值 {MU:.2f}", 24, INK), T(f"均值 {abs(LNROW.mean()):.2f}", 24, VC),
                       T(f"均值 {RMSROW.mean():.2f}", 24, OC))
        for mm, rr in zip(means, rows):
            mm.next_to(rr, RIGHT, buff=0.3)
        lnl_to = lnl.copy().move_to(bn.get_corner(UL), aligned_edge=UL)
        frm = VGroup(M("LN  = (x − μ) / σ", 24, VC), M("RMS = x / √mean(x²)", 24, OC)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.12).next_to(lnl_to, DOWN, buff=0.3, aligned_edge=LEFT)
        self.say(f"RMSNorm 不减均值，只除以 RMS：这一行的均值 {MU:.2f} 没被移走。",
                 Succession(AnimationGroup(FadeOut(bn), Transform(lnl, lnl_to), TransformFromCopy(grid[SEL], r0),
                                           FadeIn(labs[0]), FadeIn(means[0]), run_time=0.9),
                            AnimationGroup(FadeIn(frm), FadeIn(r1), FadeIn(r2), FadeIn(labs[1:]), FadeIn(means[1:]),
                                           run_time=0.9)), run_time=1.8)
        self.wipe()

    # ------------------------------------------------------------ 2. init
    def part_init(self):
        self.section("初始化：方差每过一层乘一次", "2")
        f1 = M("Var(y) = n_in · σ² · Var(x)", 30, INK)
        f2_ = T("ReLU 再砍掉一半：每层乘 n_in·σ²/2", 26, OC)
        top = VGroup(f1, f2_).arrange(RIGHT, buff=0.8).move_to([0, 2.55, 0])
        if top.width > 12.8:
            top.scale_to_fit_width(12.8)
        X0, X1 = -5.0, 2.9
        def px(l):
            return X0 + l / 50 * (X1 - X0)
        def py(v):
            return -1.5 + (np.log10(v) + 9) / 16 * 3.4
        frame = VGroup(Line([X0, -1.5, 0], [X1 + 0.1, -1.5, 0], color=INK2, stroke_width=2),
                       Line([X0, -1.5, 0], [X0, 1.95, 0], color=INK2, stroke_width=2))
        yt = VGroup(*[M(s, 20, INK).move_to([X0 - 0.55, py(v), 0]) for v, s in
                      [(1e-8, "1e−8"), (1e-4, "1e−4"), (1, "1"), (1e4, "1e4")]])
        grid1 = DashedLine([X0, py(1), 0], [X1, py(1), 0], color=LINE, dash_length=0.08, stroke_width=1.5)
        xt = VGroup(*[M(str(l), 20, INK).move_to([px(l), -1.8, 0]) for l in (0, 10, 20, 30, 40, 50)])
        xn = T("层数", 22, INK).move_to([px(25), -2.2, 0])
        yn = T("激活的 RMS", 22, INK).move_to([X0 + 0.9, 2.05, 0])
        self.say("每过一层线性层方差乘 n_in·σ²，ReLU 再砍一半；50 层就连乘 50 次。",
                 FadeIn(top), FadeIn(frame), FadeIn(yt), FadeIn(xt), FadeIn(xn), FadeIn(yn), Create(grid1), run_time=1.2)

        def curve(vals, c):
            pts = [[px(l), py(max(v, 1e-9)), 0] for l, v in enumerate(vals)]
            return VMobject().set_points_as_corners(pts).set_stroke(c, 4)
        def endlab(k):
            s, nm, fac, c = INITS[k]
            v = CURVES[k][-1]
            e = int(np.floor(np.log10(v)))
            val = f"{v / 10 ** e:.1f}e{e}".replace("-", "−") if abs(e) >= 2 else f"{v:.2f}"
            g = VGroup(M(nm, 22, c), T(f"{fac}，第 50 层 {val}", 22, c)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
            g.move_to([X1 + 0.25, py(v), 0], aligned_edge=LEFT)
            return g
        cs = [curve(v, INITS[k][3]) for k, v in enumerate(CURVES)]
        ls = [endlab(k) for k in range(3)]
        ls[1].shift(UP * 0.15)
        self.say(f"σ = 1/√n 对 ReLU 偏小：每层 ×0.5，50 层后 RMS 只剩 {CURVES[0][-1]:.1e}。".replace("e-0", "e−"),
                 Create(cs[0]), FadeIn(ls[0]), run_time=1.6)
        self.say("σ = 0.12 每层 ×1.84，指数级爆炸到百万量级。",
                 Create(cs[2]), FadeIn(ls[2]), run_time=1.6)
        self.say("Kaiming 取 σ = √(2/n_in)，每层恰好 ×1，50 层后还在 1 附近。",
                 Create(cs[1]), FadeIn(ls[1]), run_time=1.6)
        self.wipe()

    # ------------------------------------------------------------ 3. residual highway
    def part_residual(self):
        self.section("残差流：给梯度修一条高速公路", "3")
        y0 = 1.25
        xs = [-3.6, -1.2, 1.2, 3.6]
        nodes = VGroup()
        x0 = M("x₀", 26, INK).move_to([-5.6, y0, 0])
        xL = M("x_L", 26, INK).move_to([5.6, y0, 0])
        hw = Line([-5.25, y0, 0], [5.2, y0, 0], color=VC, stroke_width=6)
        pl = VGroup(*[plus(INK).move_to([x, y0, 0]) for x in xs])
        fb = VGroup()
        for k, x in enumerate(xs):
            b = pbox(1.1, 0.6, QC, f"F{k + 1}", 24, mono=True).move_to([x - 0.75, y0 + 1.05, 0])
            a1 = Line([x - 1.5, y0, 0], [x - 1.5, y0 + 1.05, 0], color=QC, stroke_width=2.5)
            a1b = Line([x - 1.5, y0 + 1.05, 0], b.get_left(), color=QC, stroke_width=2.5)
            a2 = arrow(b.get_right(), [x, y0 + 1.05, 0] + RIGHT * 0.001, color=QC, buff=0.02)
            a3 = arrow([x, y0 + 1.05, 0], pl[k].get_top(), color=QC, buff=0.02)
            fb.add(VGroup(a1, a1b, b, a2, a3))
        lab = T("主干：只有加法", 24, VC).move_to([0, y0 - 0.45, 0])
        eq = M("x_{l+1} = x_l + F(x_l)", 28, INK).move_to([0, -0.05, 0])
        self.say("残差块 x_{l+1} = x_l + F(x_l)：分支算出一个增量，主干只做加法。",
                 FadeIn(x0), FadeIn(xL), Create(hw), FadeIn(pl), FadeIn(fb), FadeIn(lab), FadeIn(eq), run_time=1.5)

        eq2 = M("∂x_L/∂x_l = Π (I + ∂F/∂x) = I + …", 28, OC).move_to([0, -0.05, 0])
        glow = hw.copy().set_stroke(OC, 9, opacity=0.6)
        self.say("反传时 ∂x_L/∂x_l 是一串 (I + ∂F/∂x) 相乘，展开后总有一项 I。",
                 Transform(eq, eq2), Create(glow), run_time=1.3)

        cols = [-2.1, 0.6, 3.3]
        hy = -0.85
        heads = VGroup(*[T(f"第 {l} 层", 24, INK, weight=BOLD).move_to([x, hy, 0]) for x, (l, _) in zip(cols, RES_PLAIN)])
        n1 = T("50 层平铺、无残差", 24, RED).move_to([-5.0, hy - 0.6, 0])
        n2 = T("50 层 Pre-LN 残差", 24, VC).move_to([-5.0, hy - 1.2, 0])
        v1 = VGroup(*[M(v, 26, RED).move_to([x, hy - 0.6, 0]) for x, (_, v) in zip(cols, RES_PLAIN)])
        v1[0] = T(RES_PLAIN[0][1], 26, RED).move_to([cols[0], hy - 0.6, 0])
        v2 = VGroup(*[M(v, 26, VC).move_to([x, hy - 1.2, 0]) for x, (_, v) in zip(cols, RES_PRELN)])
        tl = T("各层权重梯度的范数", 24, OC).move_to([-5.0, hy, 0])
        self.say("50 层网络：平铺时第 1 层梯度下溢成 0，有残差时每层都在 0.2～0.3。",
                 FadeIn(tl), FadeIn(heads), FadeIn(n1), FadeIn(n2), FadeIn(v1), FadeIn(v2), run_time=1.2)
        self.wipe()

    # ------------------------------------------------------------ 4. Post-LN vs Pre-LN
    def part_prepost(self):
        self.section("Post-LN vs Pre-LN：LN 放在主干上还是分支上", "4")

        def block(cx, pre):
            g = VGroup()
            yb, yt = -1.85, 2.35
            xin = M("x_l", 24, INK).move_to([cx, yb, 0])
            xout = M("x_{l+1}", 24, INK).move_to([cx, yt, 0])
            bx = cx + 1.45
            if pre:
                yp = 1.3
                p = plus().move_to([cx, yp, 0])
                main = VGroup(Line([cx, yb + 0.22, 0], p.get_bottom(), color=VC, stroke_width=5),
                              arrow(p.get_top(), xout.get_bottom(), color=VC, buff=0.05, sw=5))
                ln = pbox(1.3, 0.55, KC, "LN").move_to([bx, -0.65, 0])
                ff = pbox(1.3, 0.55, QC, "F").move_to([bx, 0.4, 0])
                br = VGroup(Line([cx, -1.45, 0], [bx, -1.45, 0], color=QC, stroke_width=2.5),
                            arrow([bx, -1.45, 0], ln.get_bottom(), color=QC, buff=0.02),
                            arrow(ln.get_top(), ff.get_bottom(), color=QC, buff=0.02),
                            Line(ff.get_top(), [bx, yp, 0], color=QC, stroke_width=2.5),
                            arrow([bx, yp, 0], p.get_right(), color=QC, buff=0.02))
                g.add(main, br, ln, ff, p, xin, xout)
                hl = main
            else:
                yp = 0.55
                p = plus().move_to([cx, yp, 0])
                ln = pbox(1.3, 0.55, KC, "LN").move_to([cx, 1.45, 0])
                ff = pbox(1.3, 0.55, QC, "F").move_to([bx, -0.45, 0])
                main = VGroup(Line([cx, yb + 0.22, 0], p.get_bottom(), color=INK2, stroke_width=4),
                              arrow(p.get_top(), ln.get_bottom(), color=INK2, buff=0.02, sw=4),
                              arrow(ln.get_top(), xout.get_bottom(), color=INK2, buff=0.05, sw=4))
                br = VGroup(Line([cx, -1.45, 0], [bx, -1.45, 0], color=QC, stroke_width=2.5),
                            arrow([bx, -1.45, 0], ff.get_bottom(), color=QC, buff=0.02),
                            Line(ff.get_top(), [bx, yp, 0], color=QC, stroke_width=2.5),
                            arrow([bx, yp, 0], p.get_right(), color=QC, buff=0.02))
                g.add(main, br, ln, ff, p, xin, xout)
                hl = ln
            return g, hl

        post, post_ln = block(-4.3, False)
        pre, pre_main = block(1.9, True)
        tp = T("Post-LN（原版 Transformer、BERT）", 24, KC).move_to([-3.6, 2.85, 0])
        tq = T("Pre-LN（GPT-2 以后、Llama、Qwen）", 24, VC).move_to([2.6, 2.85, 0])
        fp = M("x_{l+1} = LN(x_l + F(x_l))", 24, INK).move_to([-3.4, -2.3, 0])
        fq = M("x_{l+1} = x_l + F(LN(x_l))", 24, INK).move_to([2.7, -2.3, 0])
        xin_p = post[5]; xout_p = post[6]
        xin_q = pre[5]; xout_q = pre[6]
        # move bottom labels sideways so the formula row fits
        self.say("Post-LN 把 LN 放在相加之后：主干上每层一个 LN，梯度要逐个穿过。",
                 Succession(AnimationGroup(FadeIn(post), FadeIn(tp), FadeIn(fp), run_time=1.2),
                            Indicate(post_ln, color=RED, scale_factor=1.15, run_time=0.8)), run_time=2.0)
        self.say("Pre-LN 只归一化分支的输入：主干是一条不过 LN 的直通路。",
                 Succession(AnimationGroup(FadeIn(pre), FadeIn(tq), FadeIn(fq), run_time=1.2),
                            Indicate(pre_main, color=VC, scale_factor=1.05, run_time=0.8)), run_time=2.0)
        self.wipe()

        # per-layer gradient norms (bar chart)
        L = len(G_POST)
        X0 = -5.6
        bw = 0.2
        step = 0.48
        def gy(v):
            return -1.7 + v / 0.75 * 3.6
        base = Line([X0 - 0.1, -1.7, 0], [X0 + L * step + 0.05, -1.7, 0], color=INK2, stroke_width=2)
        bars_post, bars_pre = VGroup(), VGroup()
        for l in range(L):
            xc = X0 + 0.28 + l * step
            for v, c, grp, off in [(G_POST[l], KC, bars_post, -bw / 2 - 0.01), (G_PRE[l], VC, bars_pre, bw / 2 + 0.01)]:
                h = gy(v) + 1.7
                r = Rectangle(width=bw, height=h, stroke_width=0, fill_color=c, fill_opacity=0.9)
                r.move_to([xc + off, -1.7 + h / 2, 0])
                grp.add(r)
        xt = VGroup(*[M(str(l + 1), 20, INK).move_to([X0 + 0.28 + l * step, -1.95, 0]) for l in (0, 3, 7, 11)])
        xn = T("第几层", 22, INK).move_to([X0 + 0.28 + 5.5 * step, -2.3, 0])
        ttl = T("初始化时各层 W₂ 的梯度范数（12 层）", 24, INK).move_to([X0 + L * step / 2, 2.6, 0])
        lp = T(f"Post-LN：{G_POST[0]:.2f} → {G_POST[-1]:.2f}", 24, KC)
        lq = T(f"Pre-LN：{G_PRE[0]:.2f} → {G_PRE[-1]:.2f}", 24, VC)
        leg = VGroup(lp, lq).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([X0 + 0.1, 1.85, 0], aligned_edge=LEFT)
        self.say("初始化时各层梯度：Post-LN 越靠近输出越大，Pre-LN 平稳且更小。",
                 FadeIn(base), FadeIn(xt), FadeIn(xn), FadeIn(ttl),
                 LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars_post], lag_ratio=0.06),
                 LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars_pre], lag_ratio=0.06), FadeIn(leg), run_time=1.8)

        # lr = 1e-2 results
        RX0, RX1 = 0.6, 6.6
        def ly(v):
            return -1.7 + v / 3.6 * 3.5
        rbase = Line([RX0, -1.7, 0], [RX1, -1.7, 0], color=INK2, stroke_width=2)
        uni = DashedLine([RX0, ly(UNIGRAM), 0], [RX1, ly(UNIGRAM), 0], color=RED, dash_length=0.1, stroke_width=2.5)
        unit = T(f"只学字频的 loss {UNIGRAM:.2f}", 22, RED).next_to(uni, UP, buff=0.08)
        rbars = VGroup()
        for k, (a, b, v, c) in enumerate(LR_RES):
            xc = RX0 + 1.0 + k * 2.0
            h = ly(v) + 1.7
            r = Rectangle(width=1.0, height=h, stroke_width=0, fill_color=c, fill_opacity=0.85).move_to([xc, -1.7 + h / 2, 0])
            vt = M(f"{v:.2f}", 22, INK).next_to(r, UP, buff=0.08)
            if k == 0:
                vt.next_to(r, DOWN, buff=-0.4)
            lb = VGroup(T(a, 22, c), T(b, 22, c)).arrange(DOWN, buff=0.04).move_to([xc, -2.15, 0])
            if lb.width > 1.95:
                lb.scale_to_fit_width(1.95)
            rbars.add(VGroup(r, vt, lb))
        rt = T("lr = 1e−2 训练 100 步后的 loss", 24, INK).move_to([(RX0 + RX1) / 2, 2.6, 0])
        self.say("所以 Post-LN 怕大学习率：lr = 1e−2 不加 warmup，loss 卡在 3.20。",
                 FadeIn(rt), FadeIn(rbase), Create(uni), FadeIn(unit), FadeIn(rbars[0]), run_time=1.2)
        self.say("加 50 步 warmup 才降到 1.40；Pre-LN 不要 warmup 直接 0.99。",
                 FadeIn(rbars[1]), FadeIn(rbars[2]), run_time=1.0)
        self.wipe()

    # ------------------------------------------------------------ 5. cost of Pre-LN
    def part_cost(self):
        self.section("Pre-LN 的代价：残差流越加越大", "5")
        L = len(N_PRE) - 1
        X0, X1 = -5.0, 2.6
        def px(l):
            return X0 + l / L * (X1 - X0)
        def py(v):
            return -1.6 + v / 20 * 3.9
        frame = VGroup(Line([X0, -1.6, 0], [X1 + 0.1, -1.6, 0], color=INK2, stroke_width=2),
                       Line([X0, -1.6, 0], [X0, 2.4, 0], color=INK2, stroke_width=2))
        yt = VGroup(*[M(str(v), 20, INK).move_to([X0 - 0.4, py(v), 0]) for v in (0, 5, 10, 15, 20)])
        xt = VGroup(*[M(str(l), 20, INK).move_to([px(l), -1.9, 0]) for l in (0, 4, 8, 12)])
        xn = T("第几层之后", 22, INK).move_to([px(6), -2.3, 0])
        yn = T("残差流的范数 ‖x_l‖", 22, INK).move_to([X0 + 1.4, 2.7, 0])
        cpre = VMobject().set_points_as_corners([[px(l), py(v), 0] for l, v in enumerate(N_PRE)]).set_stroke(VC, 4)
        cpost = VMobject().set_points_as_corners([[px(l), py(v), 0] for l, v in enumerate(N_POST)]).set_stroke(KC, 4)
        dpre = VGroup(*[Dot([px(l), py(v), 0], radius=0.05, color=VC) for l, v in enumerate(N_PRE)])
        lpre = VGroup(T("Pre-LN", 24, VC), M(f"{N_PRE[0]:.1f} → {N_PRE[-1]:.1f}", 24, VC)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.06).move_to([X1 + 0.35, py(N_PRE[-1]), 0], aligned_edge=LEFT)
        lpost = VGroup(T("Post-LN", 24, KC), M(f"恒为 {N_POST[-1]:.1f} = √64", 24, KC)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.06).move_to([X1 + 0.35, py(N_POST[-1]) - 0.3, 0], aligned_edge=LEFT)
        self.say(f"代价：Pre-LN 的主干只加不减，12 层后残差流从 {N_PRE[0]:.1f} 涨到 {N_PRE[-1]:.1f}。",
                 Succession(AnimationGroup(FadeIn(frame), FadeIn(yt), FadeIn(xt), FadeIn(xn), FadeIn(yn), run_time=0.7),
                            AnimationGroup(Create(cpre), FadeIn(dpre), Create(cpost), run_time=1.4),
                            AnimationGroup(FadeIn(lpre), FadeIn(lpost), run_time=0.5)), run_time=2.6)
        self.wipe()

        # final norm chain
        y = 2.15
        chain = VGroup(pbox(2.7, 0.7, VC, "x_L（越来越大）", 24),
                       pbox(2.1, 0.7, KC, "final norm", 24),
                       pbox(1.8, 0.7, QC, "lm_head", 24),
                       pbox(1.5, 0.7, SC, "logits", 24)).arrange(RIGHT, buff=0.6).move_to([0, y, 0])
        carr = VGroup(*[arrow(chain[i].get_right(), chain[i + 1].get_left(), color=INK2, buff=0.06) for i in range(3)])
        note = T("logits 的尺度只由 γ 和 lm_head 决定，不跟着深度漂", 24, INK).move_to([0, y - 0.8, 0])
        self.say("所以 Pre-LN 末尾要加一个 final norm，把尺度拉回来再进 lm_head。",
                 LaggedStart(*[FadeIn(c, shift=RIGHT * 0.15) for c in chain], lag_ratio=0.25), Create(carr),
                 FadeIn(note), run_time=1.5)

        # residual scaling: tutorial's 24-layer MiniMind at init
        X0, X1 = -4.6, 1.6
        def qx(l):
            return X0 + l / 24 * (X1 - X0)
        def qy(v):
            return -2.15 + v / 1.0 * 1.95
        fr = VGroup(Line([X0, -2.15, 0], [X1 + 0.1, -2.15, 0], color=INK2, stroke_width=2),
                    Line([X0, -2.15, 0], [X0, -0.1, 0], color=INK2, stroke_width=2))
        xt = VGroup(*[M(str(l), 20, INK).move_to([qx(l), -2.4, 0]) for l in (0, 12, 24)])
        yt = VGroup(*[M(f"{v:.1f}", 20, INK).move_to([X0 - 0.4, qy(v), 0]) for v in (0.0, 0.5, 1.0)])
        def poly(pts, c):
            ln = VMobject().set_points_as_corners([[qx(l), qy(v), 0] for l, v in pts]).set_stroke(c, 4)
            ds = VGroup(*[Dot([qx(l), qy(v), 0], radius=0.07, color=c) for l, v in pts])
            return VGroup(ln, ds)
        craw, cscl = poly(MM_RAW, RED), poly(MM_SCL, VC)
        lraw = T(f"全部 N(0, 0.02)：涨 {MM_RAW[-1][1] / MM_RAW[0][1]:.1f} 倍", 24, RED).move_to([X1 + 0.35, qy(MM_RAW[-1][1]), 0], aligned_edge=LEFT)
        lscl = T(f"输出投影 × 1/√(2L)：涨 {MM_SCL[-1][1] / MM_SCL[0][1]:.2f} 倍", 24, VC).move_to([X1 + 0.35, qy(MM_SCL[-1][1]) + 0.1, 0], aligned_edge=LEFT)
        ttl = T("24 层 MiniMind 初始化时的 ‖x_l‖", 22, INK).move_to([X0 + 1.9, 0.15, 0])
        self.say("GPT-2 把写回主干的投影乘 1/√(2L)：24 层只涨 1.12 倍，不缩放是 5.6 倍。",
                 FadeIn(fr), FadeIn(xt), FadeIn(yt), FadeIn(ttl), Create(craw), Create(cscl), FadeIn(lraw), FadeIn(lscl),
                 run_time=1.6)
        self.wipe()
