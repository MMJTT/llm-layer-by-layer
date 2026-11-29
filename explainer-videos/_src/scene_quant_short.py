import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np


def n2(v, nd=2):
    """Fixed decimals with a real minus sign and no '−0.00'."""
    s = f"{v:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


def ni(v):
    v = int(round(v))
    return str(v).replace("-", "−")


# ---------------------------------------------------------------- 1. linear quantization on one row
XR = np.array([-0.9, -0.2, 0.0, 0.1, 0.3, 0.5, 1.2, 2.4])
S8 = 2.4 / 127
Q8 = np.round(XR / S8)
E8 = np.abs(Q8 * S8 - XR).max()
assert list(Q8) == [-48, -11, 0, 5, 16, 26, 64, 127] and abs(E8 - S8 / 2) < 1e-9 and f"{E8:.4f}" == "0.0094"
S4 = 2.4 / 7
Q4 = np.round(XR / S4)
D4 = Q4 * S4
E4 = np.abs(D4 - XR)
assert list(Q4) == [-3, -1, 0, 0, 1, 1, 4, 7] and f"{S4:.3f}" == "0.343" and f"{E4.max():.2f}" == "0.17"
SA = (2.4 + 0.9) / 15
ZA = int(np.round(0.9 / SA))
QA = np.clip(np.round(XR / SA) + ZA, 0, 15)
DA = (QA - ZA) * SA
EA = np.abs(DA - XR)
assert abs(SA - 0.22) < 1e-12 and ZA == 4 and list(QA) == [0, 3, 4, 4, 5, 6, 9, 15] and f"{EA.max():.2f}" == "0.10"

# granularity: heavy-tailed weight matrix with uneven row scales, INT4 symmetric
_rng = np.random.default_rng(0)
_R, _C = 256, 4096
WG = _rng.standard_t(8, (_R, _C)) * np.exp(_rng.normal(0, 0.5, (_R, 1))) * 0.02


def _symq(w):
    s = np.abs(w).max(axis=-1, keepdims=True) / 7
    return np.clip(np.round(w / s), -7, 7) * s


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


GR = [_rel(_symq(WG.reshape(1, -1)).reshape(_R, _C), WG),
      _rel(_symq(WG), WG),
      _rel(_symq(WG.reshape(_R, _C // 128, 128)).reshape(_R, _C), WG)]
assert [f"{v:.2f}" for v in GR] == ["0.56", "0.25", "0.15"]
assert 4 + 16 / 128 == 4.125

# ---------------------------------------------------------------- 2. outliers
XO = np.array([0.9, -0.6, 0.3, 90.0, -0.8, 0.2, 0.5, -0.3])
SO = 90 / 127
QO = np.round(XO / SO)
assert f"{SO:.2f}" == "0.71" and set(np.delete(QO, 3)) == {-1.0, 0.0, 1.0} and QO[3] == 127
assert int((np.delete(QO, 3) == 0).sum()) == 3
# SmoothQuant toy: alpha = 0.5, s_j = sqrt(max|x_j| / max|W_j|)
XS = np.array([0.8, -1.2, 120.0, 0.6])
WS = np.array([[0.8, -0.4], [-1.2, 0.5], [0.3, -0.2], [0.2, 0.6]])
SS = np.sqrt(np.abs(XS) / np.abs(WS).max(axis=1))
assert np.allclose(SS, [1, 1, 20, 1])
YS = XS @ WS
YS2 = (XS / SS) @ (SS[:, None] * WS)
assert np.allclose(YS, [38.2, -24.56]) and np.allclose(YS, YS2)
assert np.abs(XS / SS).max() == 6 and np.abs(SS[:, None] * WS).max() == 6

# ---------------------------------------------------------------- 3. GPTQ on a 3x4 weight, grid step 0.5
STEP = 0.5


def _q(w):
    return np.round(w / STEP) * STEP


def gptq_steps(W, H):
    W = W.copy(); hist = [W.copy()]
    for i in range(W.shape[1]):
        Hi = np.linalg.inv(H[i:, i:])
        q = _q(W[:, i]); e = (W[:, i] - q) / Hi[0, 0]
        W[:, i:] -= np.outer(e, Hi[0, :]); W[:, i] = q
        hist.append(W.copy())
    return hist


_rng = np.random.default_rng(216)
_z = _rng.normal(size=(2, 256)); _A = _rng.normal(size=(4, 2))
XG = _A @ _z + 0.3 * _rng.normal(size=(4, 256))
HG = 2 * XG @ XG.T / 256
W0 = np.round(_rng.uniform(-1.4, 1.4, (3, 4)), 2)
HIST = gptq_steps(W0, HG)
WR = _q(W0)
OUT_RTN = _rel(WR @ XG, W0 @ XG)
OUT_GPTQ = _rel(HIST[-1] @ XG, W0 @ XG)
W_RTN = _rel(WR, W0)
W_GPTQ = _rel(HIST[-1], W0)
assert f"{OUT_RTN:.3f}" == "0.236" and f"{OUT_GPTQ:.3f}" == "0.062"
assert f"{W_RTN:.2f}" == "0.16" and f"{W_GPTQ:.2f}" == "0.31"
# no value sits near a rounding tie when its column is quantized
for _i in range(4):
    _f = np.abs((HIST[_i][:, _i] / STEP) % 1 - 0.5)
    assert _f.min() > 0.08

# ---------------------------------------------------------------- 5. NF4 codebook (bitsandbytes table)
NF4 = [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.091, 0.0,
       0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.723, 1.0]
assert len(NF4) == 16 and sum(v < 0 for v in NF4) == 7 and sum(v > 0 for v in NF4) == 8
assert abs(8 / 64 + 32 / (64 * 256) - 0.127) < 0.0005 and 32 / 64 == 0.5
assert f"{14e9 / 2e12 * 1e3:.1f}" == "7.0"
assert f"{3.6e9 / 2e12 * 1e3:.1f}" == "1.8"


def seq(*anims):
    """Play anims one after another, but begin them all up front so late copies don't show early."""
    return AnimationGroup(*anims, lag_ratio=1.0)


def vrow(strs, y, x=0.55, w=0.95, h=0.5, fills=None, size=20, color=INK, gap=0.08):
    m = matrix([strs], w=w, h=h, size=size, color=color, gap=gap,
               fills=[fills] if fills else None)
    return m[0].move_to([x, y, 0])


def rlabel(text, row, color=INK, size=24):
    t = T(text, size=size, color=color)
    t.next_to(row, LEFT, buff=0.3)
    return t


class QuantVideo(Explainer):
    VIDEO_NAME = "quant"

    def say(self, text, *anims, run_time=None, extra=0.0, hold=None):
        """Same as Explainer.say, but the caption swap keeps its own 0.3 s fade
        instead of being stretched to the full run_time of the drawing animations."""
        dur = reading_time(text) + extra if hold is None else hold
        new = self._cap_mob(text)
        t0 = self.renderer.time
        swap = [FadeIn(new, run_time=0.3)]
        if self.cap is not None:
            swap.append(FadeOut(self.cap, run_time=0.25))
        if anims:
            rt = run_time if run_time is not None else 1.2
            for an in anims:
                an.run_time = rt
            self.play(AnimationGroup(*swap, Wait(run_time=rt)), *anims)
        else:
            self.play(*swap, run_time=0.3)
        self.cap = new
        left = dur - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        self.caps.append((t0, self.renderer.time, text))

    def construct(self):
        self.title_card("量化：离群值、GPTQ 与 AWQ",
                        "从一行数的 scale 讲起，到 INT4 权重怎样几乎不掉点")
        self.sec_linear()
        self.sec_outlier()
        self.sec_gptq()
        self.sec_awq()
        self.sec_nf4()
        self.end_card([
            "量化：除以 scale 取整，分组越细误差越小",
            "离群值让激活难量化：拆出去，或搬给权重",
            "GPTQ 逐列补偿误差，AWQ 放大显著通道",
            "W4A16：decode 少读 4 倍字节，所以快",
        ])

    # ------------------------------------------------------------ 1
    def sec_linear(self):
        self.section("线性量化：scale、取整、误差", "1")
        form = M("INT8   scale = max|x| / 127 = 2.4 / 127 = 0.0189", size=26, color=OC).move_to([0.3, 2.62, 0])
        rx = vrow([n2(v, 1) for v in XR], 1.7)
        lx = rlabel("x", rx, XC)
        rq = vrow([ni(v) for v in Q8], 0.8, fills=[heat(QC, 0.6)] * 8)
        lq = rlabel("q", rq, QC)
        note = T("反量化 q × scale：最大误差 0.0094 = scale / 2", size=26, color=INK).move_to([0.3, -0.25, 0])
        self.say("INT8：除以 scale 取整，乘回去误差最多 scale/2",
                 seq(AnimationGroup(FadeIn(rx), FadeIn(lx), Write(form), run_time=1.2),
                            AnimationGroup(TransformFromCopy(rx, rq), FadeIn(lq), run_time=1.1),
                            AnimationGroup(FadeIn(note, shift=UP * 0.1), run_time=0.7)), run_time=3.0)

        form4 = M("INT4   scale = 2.4 / 7 = 0.343", size=26, color=OC).move_to(form)
        rq4 = vrow([ni(v) for v in Q4], 0.8, fills=[heat(QC, 0.6)] * 8)
        rd4 = vrow([n2(v) for v in D4], -0.1)
        ld4 = rlabel("反量化", rd4, INK)
        emax = int(np.argmax(E4))
        re4 = vrow([n2(v) for v in E4], -1.0,
                   fills=[heat(RED, 0.9) if i == emax else heat(RED, 0.25) for i in range(8)])
        le4 = rlabel("误差", re4, RED)
        self.say("换成 INT4 只剩 −7…7，最大误差 0.17",
                 Succession(AnimationGroup(FadeOut(note), ReplacementTransform(form, form4),
                                           ReplacementTransform(rq, rq4), run_time=1.0),
                            AnimationGroup(FadeIn(rd4), FadeIn(ld4), FadeIn(re4), FadeIn(le4), run_time=0.8)),
                 run_time=1.8)

        forma = T("非对称   scale = 3.3 / 15 = 0.22，零点 z = 4", size=26, color=PURPLE).move_to(form4)
        rqa = vrow([ni(v) for v in QA], 0.8, fills=[heat(PURPLE, 0.6)] * 8)
        rda = vrow([n2(v) for v in DA], -0.1)
        rea = vrow([n2(v) for v in EA], -1.0,
                   fills=[heat(RED, 0.9) if abs(EA[i] - EA.max()) < 1e-9 else heat(RED, 0.25) for i in range(8)])
        self.say("非对称：min…max 映射到 0…15，误差降到 0.10",
                 ReplacementTransform(form4, forma), ReplacementTransform(rq4, rqa),
                 ReplacementTransform(rd4, rda), ReplacementTransform(re4, rea), run_time=1.4)
        self.wipe()

        # granularity
        xs = [-3.5, 0.5, 4.5]
        names = ["per-tensor", "per-channel", "per-group g128"]
        cols = [RED, OC, VC]
        icons = VGroup()
        for k, xc in enumerate(xs):
            frame = Rectangle(width=2.6, height=1.2, stroke_color=INK, stroke_width=2,
                              fill_color=PANEL2, fill_opacity=1).move_to([xc, 2.15, 0])
            g = VGroup(frame)
            if k >= 1:
                for j in range(1, 4):
                    yy = 2.15 + 0.6 - 0.3 * j
                    g.add(Line([xc - 1.3, yy, 0], [xc + 1.3, yy, 0], color=cols[k], stroke_width=2))
            if k == 2:
                for j in range(1, 6):
                    xx = xc - 1.3 + 2.6 / 6 * j
                    g.add(Line([xx, 1.55, 0], [xx, 2.75, 0], color=cols[k], stroke_width=2))
            icons.add(g)
        labs = VGroup(*[T(n, size=24, color=cols[k]).move_to([xs[k], 1.2, 0]) for k, n in enumerate(names)])
        base = -2.3
        bars, vals = VGroup(), VGroup()
        for k, v in enumerate(GR):
            b = Rectangle(width=1.3, height=v * 4.4, stroke_width=0, fill_color=cols[k], fill_opacity=0.85)
            b.move_to([xs[k], base + v * 2.2, 0])
            bars.add(b)
            vals.add(M(n2(v), size=26, color=cols[k]).next_to(b, UP, buff=0.12))
        axis = Line([-6.0, base, 0], [6.0, base, 0], color=INK, stroke_width=2)
        ylab = T("INT4 相对误差", size=22, color=INK).move_to([-5.6, -0.4, 0])
        self.say("每组只看自己的 max：整张、每行、每 128 个，误差 0.56→0.15",
                 Succession(LaggedStart(*[FadeIn(VGroup(icons[k], labs[k])) for k in range(3)], lag_ratio=0.3,
                                        run_time=1.2),
                            AnimationGroup(Create(axis), FadeIn(ylab), run_time=0.4),
                            LaggedStart(*[AnimationGroup(GrowFromEdge(bars[k], DOWN), FadeIn(vals[k]))
                                          for k in range(3)], lag_ratio=0.35, run_time=1.6)), run_time=3.2)
        self.wipe()

    # ------------------------------------------------------------ 2
    def sec_outlier(self):
        self.section("离群值：LLM.int8() 与 SmoothQuant", "2")
        fills = [heat(RED, 0.9) if i == 3 else heat(XC, 0.35) for i in range(8)]
        rx = vrow([n2(v, 1) for v in XO], 1.85, fills=fills)
        lx = rlabel("激活 x", rx, XC)
        form = T("per-tensor   scale = 90 / 127 = 0.71", size=26, color=OC).move_to([0.55, 1.0, 0])
        qf = [heat(RED, 0.9) if i == 3 else (heat(RED, 0.45) if QO[i] == 0 else heat(QC, 0.5)) for i in range(8)]
        rq = vrow([ni(v) for v in QO], 0.15, fills=qf)
        lq = rlabel("INT8 q", rq, QC)
        self.say("离群通道 90 把 scale 拉大，其余数只剩 −1、0、1",
                 Succession(AnimationGroup(FadeIn(rx), FadeIn(lx), run_time=0.8),
                            AnimationGroup(Write(form), run_time=0.7),
                            AnimationGroup(FadeIn(rq, shift=DOWN * 0.25), FadeIn(lq), run_time=1.0)), run_time=2.5)
        kl = VGroup(T("玩具模型注入 ×100 离群通道，W8A8 per-tensor", size=24, color=INK),
                    M("KL 0.0010 → 0.140    acc 63% → 30%", size=26, color=RED)).arrange(DOWN, buff=0.22)
        kl.move_to([0.3, -1.45, 0])
        self.say("注入 100 倍离群通道，KL 从 0.0010 涨到 0.140",
                 FadeIn(kl, shift=UP * 0.15), run_time=1.0)
        self.wipe()

        # LLM.int8(): mixed decomposition
        nt, nc = 4, 6
        oc = 2
        Xg = VGroup(*[VGroup(*[Square(0.42, stroke_color=LINE, stroke_width=1.5,
                                      fill_color=(heat(RED, 0.9) if j == oc else heat(XC, 0.35)), fill_opacity=1)
                               for j in range(nc)]).arrange(RIGHT, buff=0.04) for _ in range(nt)]).arrange(DOWN, buff=0.04)
        Wg = VGroup(*[VGroup(*[Square(0.42, stroke_color=LINE, stroke_width=1.5,
                                      fill_color=(heat(RED, 0.9) if i == oc else heat(QC, 0.45)), fill_opacity=1)
                               for _ in range(3)]).arrange(RIGHT, buff=0.04) for i in range(nc)]).arrange(DOWN, buff=0.04)
        Xg.move_to([-4.6, 0.45, 0]); Wg.move_to([-1.9, 0.45, 0])
        dot = T("·", size=40).move_to([-3.05, 0.45, 0])
        lX = T("X", size=26, color=XC).next_to(Xg, UP, buff=0.2)
        lW = T("W", size=26, color=QC).next_to(Wg, UP, buff=0.2)
        ttl = T("LLM.int8()", size=28, color=INK, weight=BOLD).move_to([-3.25, 2.62, 0])
        xcol = VGroup(*[r[oc] for r in Xg]); wrow = Wg[oc]
        fpx = xcol.copy(); fpw = wrow.copy()
        fp = VGroup(fpx, T("·", size=36), fpw).arrange(RIGHT, buff=0.2).move_to([2.6, 1.55, 0])
        restX = VGroup(*[VGroup(*[r[j] for j in range(nc) if j != oc]) for r in Xg])
        restW = VGroup(*[Wg[i] for i in range(nc) if i != oc])
        i8x = restX.copy(); i8w = restW.copy()
        for r in i8x:
            r.arrange(RIGHT, buff=0.04)
        i8x.arrange(DOWN, buff=0.04)
        i8w.arrange(DOWN, buff=0.04)
        i8 = VGroup(i8x, T("·", size=36), i8w).arrange(RIGHT, buff=0.2).scale(0.8).move_to([2.6, -0.85, 0])
        lfp = T("FP16", size=24, color=RED, weight=BOLD).next_to(fp, RIGHT, buff=0.35)
        li8 = T("INT8", size=24, color=QC, weight=BOLD).next_to(i8, RIGHT, buff=0.35)
        plus = T("+", size=36, color=INK).move_to([2.6, 0.45, 0])
        r1 = T("KL 0.00012", size=26, color=VC).move_to([-3.25, -1.75, 0])
        self.say("LLM.int8()：离群列走 FP16，其余走 INT8，再相加",
                 seq(AnimationGroup(FadeIn(ttl), FadeIn(Xg), FadeIn(Wg), FadeIn(dot), FadeIn(lX), FadeIn(lW),
                                           run_time=0.8),
                            AnimationGroup(TransformFromCopy(xcol, fpx), TransformFromCopy(wrow, fpw),
                                           FadeIn(fp[1]), FadeIn(lfp), run_time=1.0),
                            AnimationGroup(TransformFromCopy(restX, i8x), TransformFromCopy(restW, i8w),
                                           FadeIn(i8[1]), FadeIn(li8), FadeIn(plus), run_time=1.0),
                            AnimationGroup(FadeIn(r1, shift=UP * 0.1), run_time=0.6)), run_time=3.4)
        self.wipe()

        # SmoothQuant
        eqn = M("X·W = (X·diag(s)⁻¹) · (diag(s)·W)", size=28, color=INK).move_to([0.3, 2.62, 0])
        XL, WL, YL = -4.0, 0.9, 4.6
        rxs = matrix([[n2(v, 1) for v in XS]], w=0.95, size=20,
                     fills=[[heat(RED, 0.9) if i == 2 else heat(XC, 0.35) for i in range(4)]])[0]
        rxs.arrange(DOWN, buff=0.08).move_to([XL, 0.45, 0])
        mws = matrix([[n2(v, 1) for v in row] for row in WS], w=0.95, size=20,
                     fills=[[heat(QC, 0.45)] * 2 for _ in range(4)]).move_to([WL, 0.45, 0])
        mys = matrix([[n2(v) for v in YS]], w=1.15, size=20, fills=[[heat(OC, 0.55)] * 2])[0].move_to([YL, 0.45, 0])
        lxs = T("x", size=26, color=XC).next_to(rxs, UP, buff=0.25)
        lws = T("W", size=26, color=QC).next_to(mws, UP, buff=0.25)
        lys = T("y = x·W", size=24, color=OC).next_to(mys, UP, buff=0.25)
        d1 = T("·", size=40).move_to([(XL + WL) / 2 - 0.35, 0.45, 0])
        e1 = T("=", size=32).move_to([(WL + YL) / 2 + 0.25, 0.45, 0])
        self.say("SmoothQuant：x 除以 s，W 对应行乘以 s，乘积不变",
                 FadeIn(eqn), FadeIn(rxs), FadeIn(mws), FadeIn(mys), FadeIn(lxs), FadeIn(lws), FadeIn(lys),
                 FadeIn(d1), FadeIn(e1), run_time=1.5)
        sl = T("α = 0.5：s = √(max|x| / max|W|) = 1, 1, 20, 1", size=24, color=PURPLE).move_to([0.3, -1.3, 0])
        rxs2 = matrix([[n2(v, 1) for v in XS / SS]], w=0.95, size=20,
                      fills=[[heat(PURPLE, 0.6) if i == 2 else heat(XC, 0.35) for i in range(4)]])[0]
        rxs2.arrange(DOWN, buff=0.08).move_to(rxs)
        WS2 = SS[:, None] * WS
        mws2 = matrix([[n2(v, 1) for v in row] for row in WS2], w=0.95, size=20,
                      fills=[[heat(PURPLE, 0.6) if i == 2 else heat(QC, 0.45)] * 2 for i in range(4)]).move_to(mws)
        res = T("激活最大 120 → 6，权重最大 1.2 → 6，y 不变", size=24, color=INK).move_to([0.3, -2.0, 0])
        self.say("s = 20：120 变成 6，那行权重变成 6，y 仍是 38.20",
                 Succession(AnimationGroup(FadeIn(sl), run_time=0.6),
                            AnimationGroup(ReplacementTransform(rxs, rxs2), ReplacementTransform(mws, mws2),
                                           run_time=1.2),
                            AnimationGroup(FadeIn(res), Indicate(mys, color=OC, scale_factor=1.08), run_time=0.8)),
                 run_time=2.6)
        self.say("面试：激活的离群值固定在少数通道、随输入变；权重平坦可离线",
                 Indicate(rxs2[2], color=PURPLE, scale_factor=1.12), run_time=1.0)
        self.wipe()

    # ------------------------------------------------------------ 3
    def sec_gptq(self):
        self.section("GPTQ：逐列量化，误差推给后面的列", "3")
        CW, CH = 1.0, 0.56
        X0, Y0 = -2.3, 0.75

        def wmat(Wv, done):
            fills = [[heat(VC, 0.7) if j < done else heat(QC, 0.35) for j in range(4)] for _ in range(3)]
            return matrix([[n2(v) for v in row] for row in Wv], w=CW, h=CH, size=20, fills=fills,
                          gap=0.08).move_to([X0, Y0, 0])
        hd = VGroup(*[T(f"列 {j + 1}", size=22, color=INK) for j in range(4)])
        mw = wmat(HIST[0], 0)
        for j in range(4):
            hd[j].next_to(mw[0][j], UP, buff=0.18)
        lw = T("W：3 行 × 4 列，量化格子 0.5", size=24, color=INK).move_to([X0, 2.62, 0])
        hb = VGroup(M("H = 2·X·Xᵀ", size=26, color=PURPLE),
                    T("输入通道的相关性", size=22, color=PURPLE)).arrange(DOWN, buff=0.15).move_to([4.25, 1.7, 0])
        self.say("GPTQ 一列一列量化，H = 2XXᵀ 记下通道间的相关性",
                 FadeIn(mw), FadeIn(hd), FadeIn(lw), FadeIn(hb, shift=LEFT * 0.2), run_time=1.4)
        cur = mw
        new = wmat(HIST[1], 1)
        colbox = SurroundingRectangle(VGroup(*[r[0] for r in cur]), color=OC, buff=0.06)
        rest = VGroup(*[r[j] for r in cur for j in range(1, 4)])
        self.say("第 1 列取整，误差按 H⁻¹ 推给后面的列",
                 Succession(AnimationGroup(Create(colbox), run_time=0.5),
                            AnimationGroup(*[Transform(cur[i][0], new[i][0]) for i in range(3)], run_time=0.6),
                            AnimationGroup(Indicate(rest, color=OC, scale_factor=1.04), run_time=0.7),
                            AnimationGroup(*[Transform(cur[i][j], new[i][j]) for i in range(3) for j in range(1, 4)],
                                           FadeOut(colbox), run_time=0.7)), run_time=2.5)
        anims = []
        for step in (1, 2, 3):
            nxt = wmat(HIST[step + 1], step + 1)
            anims.append(AnimationGroup(*[Transform(cur[i][step], nxt[i][step]) for i in range(3)], run_time=0.5))
            if step < 3:
                anims.append(AnimationGroup(*[Transform(cur[i][j], nxt[i][j]) for i in range(3)
                                              for j in range(step + 1, 4)], run_time=0.5))
        self.say("后面每一列都在补偿后的值上再取整",
                 Succession(*anims), run_time=2.5)
        tb = VGroup(
            VGroup(T(" ", size=22), T("RTN", size=24, color=RED), T("GPTQ", size=24, color=VC)),
            VGroup(T("权重误差", size=24), M(n2(W_RTN), size=26, color=RED), M(n2(W_GPTQ), size=26, color=VC)),
            VGroup(T("输出误差", size=24), M(n2(OUT_RTN, 3), size=26, color=RED), M(n2(OUT_GPTQ, 3), size=26, color=VC)),
        )
        for r in tb:
            r[0].move_to([2.95, 0, 0]); r[1].move_to([4.45, 0, 0]); r[2].move_to([5.75, 0, 0])
        for k, r in enumerate(tb):
            r.shift(UP * (0.55 - 0.7 * k))
        self.say("权重离原值更远，但输出误差 0.236 → 0.062",
                 FadeOut(hb), FadeIn(tb, shift=LEFT * 0.2), run_time=1.0)
        self.wipe()

        rows = [("INT4 g32", "0.046", "0.009", "1.583", "1.580"),
                ("INT3 g32", "0.106", "0.021", "1.614", "1.584"),
                ("INT2 g32", "0.321", "0.081", "1.999", "1.596")]
        xs = [-4.6, -1.7, 0.5, 3.0, 5.2]
        head = VGroup(T("玩具模型", size=24, color=INK),
                      T("层输出误差 RTN", size=22, color=RED), T("GPTQ", size=22, color=VC),
                      T("ppl RTN", size=22, color=RED), T("GPTQ", size=22, color=VC))
        for k, h in enumerate(head):
            h.move_to([xs[k], 1.95, 0])
        body = VGroup()
        for i, r in enumerate(rows):
            y = 1.05 - 0.85 * i
            g = VGroup(T(r[0], size=24, color=INK).move_to([xs[0], y, 0]))
            for k in range(1, 5):
                g.add(M(r[k], size=26, color=(RED if k in (1, 3) else VC)).move_to([xs[k], y, 0]))
            body.add(g)
        sep = Line([-6.0, 1.55, 0], [6.4, 1.55, 0], color=LINE, stroke_width=2)
        fp = T("FP32 的 ppl：1.580", size=24, color=INK).move_to([0.3, -1.85, 0])
        self.say("整模型：INT2 时 ppl 1.999 → 1.596，几乎追平 FP32",
                 Succession(AnimationGroup(FadeIn(head), Create(sep), run_time=0.5),
                            LaggedStart(*[FadeIn(b) for b in body], lag_ratio=0.3, run_time=1.2),
                            AnimationGroup(FadeIn(fp), Create(SurroundingRectangle(body[2], color=OC, buff=0.15)),
                                           run_time=1.0)),
                 run_time=2.7)
        self.wipe()

    # ------------------------------------------------------------ 4
    def sec_awq(self):
        self.section("AWQ：保护和大激活相乘的权重", "4")
        f1 = M("y = Σ w·x = Σ (s·w)·(x / s)", size=28, color=INK).move_to([0.3, 2.62, 0])
        f2 = T("这一项的舍入误差 ≈ (Δ/2)·|x| / s", size=26, color=OC).move_to([0.3, 1.95, 0])
        self.say("AWQ：显著通道权重乘 s、激活除以 s，误差约小 s 倍",
                 Succession(AnimationGroup(Write(f1), run_time=1.0),
                            AnimationGroup(FadeIn(f2, shift=DOWN * 0.1), run_time=0.7)), run_time=1.7)
        items = [("RTN", 0.2692, RED), ("保留 1% FP：按激活", 0.1213, LIME),
                 ("保留 1% FP：按权重大小", 0.2689, INK), ("保留 1% FP：随机", 0.2689, INK),
                 ("AWQ（α = 0.30）", 0.1699, VC)]
        x0 = -1.75
        rowsg = VGroup()
        for i, (lab, v, c) in enumerate(items):
            y = 0.85 - 0.7 * i
            t = T(lab, size=24, color=c)
            t.move_to([x0 - 0.25, y, 0], aligned_edge=RIGHT)
            b = Rectangle(width=v * 18, height=0.42, stroke_width=0, fill_color=c, fill_opacity=0.8)
            b.move_to([x0, y, 0], aligned_edge=LEFT)
            n = M(f"{v:.3f}", size=24, color=c).next_to(b, RIGHT, buff=0.15)
            rowsg.add(VGroup(t, b, n))
        cap = T("合成层：1% 通道激活 ×20，INT3 g128，层输出相对误差", size=22, color=INK).move_to([0.3, 1.42, 0])

        def grow(r):
            return AnimationGroup(FadeIn(r[0]), GrowFromEdge(r[1], LEFT), FadeIn(r[2]))
        self.say("合成层 INT3：直接取整误差 0.269",
                 FadeIn(cap), grow(rowsg[0]), run_time=1.2)
        self.say("按激活留 1% 为 FP 降到 0.121，按权重挑没用",
                 LaggedStart(grow(rowsg[1]), grow(rowsg[2]), grow(rowsg[3]), lag_ratio=0.4), run_time=1.8)
        self.say("AWQ 只缩放、全是 INT3：0.170",
                 grow(rowsg[4]), run_time=1.0)
        self.say("面试：GPTQ 用 H⁻¹ 逐列补偿误差；AWQ 按激活放大显著通道",
                 Indicate(rowsg[4], color=VC, scale_factor=1.04), run_time=1.0)
        self.wipe()

    # ------------------------------------------------------------ 5
    def sec_nf4(self):
        self.section("NF4 与 W4A16", "5")
        L, U = -5.2, 5.2

        def xp(v):
            return L + (v + 1) / 2 * (U - L)
        yi, yn = 1.95, 0.55
        li = Line([L, yi, 0], [U, yi, 0], color=LINE, stroke_width=2)
        ln = Line([L, yn, 0], [U, yn, 0], color=LINE, stroke_width=2)
        ti = VGroup(*[Line([xp(k / 7), yi - 0.2, 0], [xp(k / 7), yi + 0.2, 0], color=QC, stroke_width=4)
                      for k in range(-7, 8)])
        tn = VGroup(*[Line([xp(v), yn - 0.2, 0], [xp(v), yn + 0.2, 0], color=KC, stroke_width=4) for v in NF4])
        lab_i = T("INT4", size=24, color=QC, weight=BOLD).next_to(li, LEFT, buff=0.2)
        lab_n = T("NF4", size=24, color=KC, weight=BOLD).next_to(ln, LEFT, buff=0.2)
        ends = VGroup(M("−1", size=20, color=INK).move_to([L, yn - 0.45, 0]),
                      M("0", size=20, color=INK).move_to([xp(0), yn - 0.45, 0]),
                      M("1", size=20, color=INK).move_to([U, yn - 0.45, 0]))
        bell = FunctionGraph(lambda t: yn + 0.25 + 0.95 * np.exp(-0.5 * ((t - xp(0)) / 1.6) ** 2),
                             x_range=[L, U], color=KC, stroke_width=2, stroke_opacity=0.55)
        er = T("正态数据：NF4 误差 0.092，INT4 对称 0.108", size=24, color=INK).move_to([0.3, -0.55, 0])
        self.say("NF4 按正态分位数放 16 个码，中间密两边稀，误差更小",
                 Succession(AnimationGroup(Create(li), Create(ln), FadeIn(lab_i), FadeIn(lab_n), FadeIn(ends),
                                           LaggedStart(*[Create(t) for t in ti], lag_ratio=0.05),
                                           LaggedStart(*[Create(t) for t in tn], lag_ratio=0.05), Create(bell),
                                           run_time=1.8),
                            AnimationGroup(FadeIn(er), run_time=0.6)), run_time=2.4)
        dq = VGroup(T("双重量化：每 64 个数的 absmax 再存成 FP8", size=24, color=OC),
                    M("32/64 = 0.5 bit  →  8/64 + 32/(64·256) ≈ 0.127 bit", size=24, color=OC)).arrange(DOWN, buff=0.18)
        dq.move_to([0.3, -1.7, 0])
        self.say("双重量化：absmax 再存成 FP8，0.5 → 0.127 bit",
                 FadeIn(dq, shift=UP * 0.1), run_time=1.0)
        self.wipe()

        hd = T("W4A16：权重存 4 bit，激活和乘法仍是 16 bit", size=26, color=INK).move_to([0.3, 2.62, 0])
        x0 = -2.6
        b1 = Rectangle(width=14.0 * 0.6, height=0.6, stroke_width=0, fill_color=RED, fill_opacity=0.8)
        b2 = Rectangle(width=3.6 * 0.6, height=0.6, stroke_width=0, fill_color=VC, fill_opacity=0.8)
        b1.move_to([x0, 1.35, 0], aligned_edge=LEFT); b2.move_to([x0, -0.15, 0], aligned_edge=LEFT)
        t1 = T("7B FP16", size=24, color=RED).next_to(b1, LEFT, buff=0.25)
        t2 = T("7B INT4 g128", size=24, color=VC).next_to(b2, LEFT, buff=0.25)
        v1 = M("14 GB", size=24, color=BG).move_to(b1)
        v2 = M("3.6 GB", size=24, color=INK).next_to(b2, RIGHT, buff=0.2)
        m1 = M("7.0 ms / token", size=26, color=RED).next_to(b1, DOWN, buff=0.15).align_to(b1, RIGHT)
        m2 = M("1.8 ms / token", size=26, color=VC).next_to(v2, RIGHT, buff=0.5)
        self.say("W4A16：decode 每个 token 都要读一遍全部权重",
                 FadeIn(hd), FadeIn(t1), GrowFromEdge(b1, LEFT), FadeIn(v1), run_time=1.4)
        self.say("7B 从 14 GB 变 3.6 GB，7.0 ms 降到 1.8 ms",
                 FadeIn(m1), FadeIn(t2), GrowFromEdge(b2, LEFT), FadeIn(v2), FadeIn(m2), run_time=1.4)
        iv = T("batch 小时算力闲着，带宽才是瓶颈", size=24, color=OC).move_to([0.3, -1.5, 0])
        self.say("面试：W4A16 权重少读 4 倍，decode 受带宽限制，所以快",
                 FadeIn(iv, shift=UP * 0.1), run_time=1.0)
