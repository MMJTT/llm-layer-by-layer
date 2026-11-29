import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import re as _re

# ---------------- numbers: the 3+4 preference pair of the site's DPO animation, beta = 0.15
BETA = 0.15
LPC = [-0.04, -0.02, -0.09, -0.01, -0.51, -0.03, -0.01]          # per-token log p of "3+4=7" (answer tokens)
LPR = [v if i != 4 else -1.39 for i, v in enumerate(LPC)]          # "3+4=8": only the result token differs
REF_C, REF_R = round(sum(LPC), 2), round(sum(LPR), 2)
assert (REF_C, REF_R) == (-0.71, -1.59)
POL_C, POL_R = round(REF_C + 0.45, 2), round(REF_R - 9.5, 2)      # after some training (healthy run)
assert (POL_C, POL_R) == (-0.26, -11.09)


def sig(x):
    return 1 / (1 + np.exp(-x))


RW = BETA * (POL_C - REF_C)
RL = BETA * (POL_R - REF_R)
MARGIN = RW - RL
LOSS = -np.log(sig(MARGIN))
WGT = sig(-MARGIN)
LOSS0 = np.log(2)
assert abs(RW - 0.0675) < 1e-9 and abs(RL + 1.425) < 1e-9 and abs(MARGIN - 1.4925) < 1e-9
assert f"{LOSS:.3f}" == "0.203" and f"{WGT:.3f}" == "0.184"
W_BAD = sig(MARGIN)            # same pair ranked the wrong way round: margin = -1.4925
assert f"{W_BAD:.3f}" == "0.816"

# too-large learning rate: both log-probs fall, the difference still grows
BAD_C, BAD_R = round(REF_C - 5.0, 2), round(REF_R - 15.0, 2)
H_OK = (POL_C - REF_C) - (POL_R - REF_R)
H_BAD = (BAD_C - REF_C) - (BAD_R - REF_R)
LOSS_BAD = -np.log(sig(BETA * H_BAD))
assert (BAD_C, BAD_R) == (-5.71, -16.59) and f"{LOSS_BAD:.3f}" == "0.201"

# toy distribution for the closed-form optimum pi* = pi_ref * exp(r / beta) / Z
PREF = np.array([0.40, 0.30, 0.20, 0.10])
RWD = np.array([0.0, 1.0, 0.5, -1.0])


def pstar(b):
    p = PREF * np.exp(RWD / b)
    return p / p.sum(), p.sum()


PS1, Z1 = pstar(1.0)
assert abs(PS1.sum() - 1) < 1e-12 and f"{Z1:.2f}" == "1.58"


def kl(p, q):
    return float(np.sum(p * np.log(p / q)))


BETAS = [0.25, 1.0, 4.0]

# on-policy / offline DPO on the toy addition task (strict accuracy)
ACC = [("SFT 起点", 66, XC), ("离线 DPO\nlr 1e-6", 68, QC), ("on-policy\nlr 1e-6", 84, VC),
       ("on-policy\nlr 1e-5", 2, RED), ("on-policy lr 1e-5\n+ SFT 项", 79, OC)]


def MT(s, size=30, color=INK):
    """Formula text with sub/superscripts via Pango markup (no LaTeX)."""
    s = s.replace("_ref", "<sub>ref</sub>").replace("_θ", "<sub>θ</sub>").replace("_π", "<sub>π</sub>")
    s = _re.sub(r"_([wl])\b", r"<sub>\1</sub>", s)
    s = s.replace("^*", "<sup>*</sup>").replace("_DPO", "<sub>DPO</sub>").replace("_y", "<sub>y</sub>")
    return MarkupText(s, font=FONT, font_size=size, color=color)


def fx(x, nd=4, sign=True):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−")


class DPOVideo(Explainer):
    VIDEO_NAME = "dpo"

    def sayq(self, text, first, *rest):
        t0 = self.renderer.time
        anims, rt = first
        self.say(text, *anims, run_time=rt, hold=0.01)
        for anims, rt in rest:
            self.play_more(*anims, run_time=rt)
        left = reading_time(text) - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        s0, e0, txt = self.caps[-1]
        self.caps[-1] = (s0, self.renderer.time, txt)

    def construct(self):
        self.title_card("DPO：从 RLHF 目标到一行 loss",
                        "不训奖励模型、不在线采样，只用偏好对做分类")
        self.sec_rlhf()
        self.sec_cancel()
        self.sec_numbers()
        self.sec_beta()
        self.sec_pitfall()
        self.end_card([
            "RLHF 最优解 = 参考模型 × exp(r/β) / Z，反解出奖励",
            "Bradley–Terry 只看奖励差，β log Z(x) 相减抵消",
            "梯度权重 σ(−margin)：已经排对的样本推得很轻",
            "β 大更保守；当心 chosen 和 rejected 一起掉",
        ])

    # ------------------------------------------------------------ 1
    def sec_rlhf(self):
        self.section("RLHF 的目标有闭式解", "1")
        p1 = MT("max_π", 34)
        p2 = MT("E[ r(x,y) ]", 34, VC)
        p3 = MT("− β KL( π ‖ π_ref )", 34, KC)
        obj = VGroup(p1, p2, p3).arrange(RIGHT, buff=0.25).move_to([0, 1.9, 0])
        l2 = T("奖励尽量高", size=24, color=VC).next_to(p2, DOWN, buff=0.3)
        l3 = T("别离参考模型太远", size=24, color=KC).next_to(p3, DOWN, buff=0.3)
        self.sayq("RLHF 要的是：奖励尽量高，同时别离参考模型太远",
                  ([FadeIn(obj, shift=DOWN * 0.15)], 0.8),
                  ([FadeIn(l2), FadeIn(l3)], 0.6))
        cf = MT("π^*(y|x) = π_ref(y|x) exp( r(x,y) / β ) / Z(x)", 34, INK).move_to([0, 0.0, 0])
        self.sayq("它有闭式最优解：参考分布按 exp(r/β) 重新加权",
                  ([FadeIn(cf, shift=UP * 0.15)], 0.8))
        self.play(FadeOut(VGroup(obj, l2, l3)), cf.animate.scale(0.85).move_to([0, 2.5, 0]), run_time=0.6)

        base, sc = -1.75, 3.4
        xs = [-1.95, -0.65, 0.65, 1.95]
        bw = 0.8
        bars, vals, labs = VGroup(), VGroup(), VGroup()
        for i, x in enumerate(xs):
            r = Rectangle(width=bw, height=PREF[i] * sc, stroke_width=0, fill_color=XC, fill_opacity=0.7)
            r.move_to([x, base + PREF[i] * sc / 2, 0])
            bars.add(r)
            vals.add(M(f"{PREF[i]:.2f}", size=22, color=INK).next_to(r, UP, buff=0.08))
            labs.add(T(("r = 0", "r = +1", "r = +0.5", "r = −1")[i], size=22, color=INK).move_to([x, base - 0.3, 0]))
        axis = Line([-2.6, base, 0], [2.6, base, 0], color=INK2, stroke_width=2)
        leg = MT("参考模型 π_ref", 24, XC).move_to([-4.6, 0.4, 0])
        leg2 = MT("最优 π^*（β = 1）", 24, VC).move_to([-4.6, -0.2, 0])
        self.sayq("4 个候选回答：奖励高的被放大，奖励低的被压小",
                  ([Create(axis), FadeIn(bars), FadeIn(vals), FadeIn(labs), FadeIn(leg)], 0.8),
                  ([*[bars[i].animate.stretch_to_fit_height(PS1[i] * sc).move_to([xs[i], base + PS1[i] * sc / 2, 0])
                      .set_fill(VC) for i in range(4)],
                    *[Transform(vals[i], M(f"{PS1[i]:.2f}", size=22, color=INK)
                                .move_to([xs[i], base + PS1[i] * sc + 0.22, 0])) for i in range(4)],
                    FadeIn(leg2)], 1.4))
        zf = MT("Z(x) = Σ_y π_ref(y|x) exp( r(x,y) / β )", 28, SC).move_to([0, 1.55, 0])
        zn = T(f"这里只有 4 个回答，Z = {Z1:.2f}；真实场景要遍历所有句子", size=24, color=RED).next_to(zf, DOWN, buff=0.22)
        self.sayq("难点是 Z(x)：要对所有回答求和，根本算不出来",
                  ([FadeIn(zf)], 0.7), ([FadeIn(zn)], 0.6))
        self.wipe()
        inv = VGroup(MT("r(x,y) = β log", 34), MT("π^*(y|x) / π_ref(y|x)", 34),
                     MT("+ β log Z(x)", 34, SC)).arrange(RIGHT, buff=0.2).move_to([0, 1.0, 0])
        nt = T("奖励 = 策略相对参考模型的对数比 + 只和 x 有关的常数", size=24, color=OC).move_to([0, -0.2, 0])
        self.sayq("反解出奖励：策略的对数比，再加一个 β log Z(x)",
                  ([FadeIn(inv, shift=UP * 0.15)], 0.9), ([FadeIn(nt)], 0.6))
        self.wipe()

    # ------------------------------------------------------------ 2
    def sec_cancel(self):
        self.section("Z(x) 被消掉：得到 DPO loss", "2")
        bt = MT("P( y_w ≻ y_l | x ) = σ( r(x,y_w) − r(x,y_l) )", 32).move_to([0, 2.45, 0])
        btl = T("Bradley–Terry：只看两个奖励的差", size=24, color=OC).next_to(bt, DOWN, buff=0.2)
        self.sayq("Bradley–Terry 偏好模型：胜率 = σ(奖励差)",
                  ([FadeIn(bt, shift=DOWN * 0.15)], 0.8), ([FadeIn(btl)], 0.5))

        def rline(w):
            a = MT(f"r(x,y_{w}) =", 30)
            b = MT(f"β log π^*(y_{w}) / π_ref(y_{w})", 30, VC if w == "w" else KC)
            c = MT("+ β log Z(x)", 30, SC)
            return VGroup(a, b, c).arrange(RIGHT, buff=0.2)
        L1 = rline("w").move_to([0.3, 1.0, 0])
        L2 = rline("l").move_to([0.3, 0.2, 0])
        L2.align_to(L1, LEFT)
        L1[2].align_to(L1, RIGHT); L2[2].move_to([L1[2].get_center()[0], L2[2].get_center()[1], 0])
        minus = M("−", size=40, color=INK).next_to(L2, LEFT, buff=0.3)
        hline = Line(L2.get_corner(DL) + DOWN * 0.22 + LEFT * 0.5, L2.get_corner(DR) + DOWN * 0.22, color=INK2, stroke_width=2)
        cr1 = Line(L1[2].get_corner(DL), L1[2].get_corner(UR), color=RED, stroke_width=5)
        cr2 = Line(L2[2].get_corner(DL), L2[2].get_corner(UR), color=RED, stroke_width=5)
        res = VGroup(MT("r(y_w) − r(y_l) =", 30), MT("β log π^*(y_w)/π_ref(y_w)", 30, VC),
                     MT("− β log π^*(y_l)/π_ref(y_l)", 30, KC)).arrange(RIGHT, buff=0.18).move_to([0, -0.75, 0])
        if res.width > 12.8:
            res.scale_to_fit_width(12.8)
        zz = MT("Z(x) − Z(x) = 0", 28, SC).move_to([4.3, -1.65, 0])
        self.sayq("代入两个奖励再相减：同一个 prompt，Z(x) 正好抵消",
                  ([FadeIn(L1, shift=RIGHT * 0.2), FadeIn(L2, shift=RIGHT * 0.2)], 0.9),
                  ([FadeIn(minus), Create(hline)], 0.5),
                  ([Indicate(L1[2], color=SC, scale_factor=1.15), Indicate(L2[2], color=SC, scale_factor=1.15)], 0.8),
                  ([Create(cr1), Create(cr2)], 0.5),
                  ([VGroup(L1[2], cr1).animate.set_opacity(0.25), VGroup(L2[2], cr2).animate.set_opacity(0.25),
                    FadeIn(res, shift=DOWN * 0.15)], 0.9))
        self.wipe()

        loss = VGroup(MT("L_DPO = −log σ( β [ ( log π_θ(y_w) − log π_ref(y_w) )", 32),
                      MT("− ( log π_θ(y_l) − log π_ref(y_l) ) ] )", 32)).arrange(DOWN, buff=0.3, aligned_edge=RIGHT)
        frame = SurroundingRectangle(loss, color=OC, buff=0.3, corner_radius=0.12)
        lg = VGroup(loss, frame).move_to([0, 1.3, 0])
        self.sayq("π* 换成待训练的 πθ，取负对数似然：这就是 DPO loss",
                  ([FadeIn(loss, shift=UP * 0.15)], 0.9), ([Create(frame)], 0.6))
        imp = MT("隐式奖励  β log π_θ(y) / π_ref(y)", 30, VC).move_to([0, -0.5, 0])
        nog = T("没有奖励模型，也不用在线采样：两个模型各前向一次", size=24, color=OC).move_to([0, -1.3, 0])
        self.sayq("面试：奖励就藏在两个模型的对数比里，所以不用奖励模型",
                  ([FadeIn(imp)], 0.7), ([FadeIn(nog)], 0.6))
        self.wipe()

    # ------------------------------------------------------------ 3
    def sec_numbers(self):
        self.section("一个偏好对，算一遍", "3")
        q = box(2.6, 0.62, color=XC, fill_opacity=0.12, label="3+4等于多少？", size=24).move_to([-4.3, 2.45, 0])
        c = box(1.7, 0.62, color=VC, fill_opacity=0.18, label="3+4=7", size=24).move_to([-1.4, 2.45, 0])
        r = box(1.7, 0.62, color=KC, fill_opacity=0.18, label="3+4=8", size=24).move_to([0.6, 2.45, 0])
        cl = T("chosen", size=22, color=VC).next_to(c, RIGHT, buff=0.1)
        cl.next_to(c, UP, buff=0.08)
        rlb = T("rejected", size=22, color=KC).next_to(r, UP, buff=0.08)
        bl = T(f"β = {BETA}", size=26, color=OC, weight=BOLD).move_to([3.4, 2.45, 0])
        q.shift(DOWN * 0.15); c.shift(DOWN * 0.15); r.shift(DOWN * 0.15); bl.shift(DOWN * 0.15)
        cl.next_to(c, UP, buff=0.06); rlb.next_to(r, UP, buff=0.06)
        self.say("例子：3+4 等于几？好回答是 7，坏回答是 8，β = 0.15",
                 FadeIn(q), FadeIn(c), FadeIn(r), FadeIn(cl), FadeIn(rlb), FadeIn(bl), run_time=1.0)

        cw, ch = 2.0, 0.6
        X = [-1.3, 1.0, 3.75]
        heads = [MT("log π_ref", 26, XC), MT("log π_θ", 26, QC), MT("β ×（θ − ref）", 26, OC)]
        for h, x in zip(heads, X):
            h.move_to([x, 1.2, 0])
        rows_y = [0.5, -0.2]
        rl = [T("chosen", size=24, color=VC).move_to([-4.1, rows_y[0], 0]),
              T("rejected", size=24, color=KC).move_to([-4.1, rows_y[1], 0])]

        def cellv(txt, x, y, col):
            return cell(txt, w=cw, h=ch, fill=heat(col, 0.4), size=24).move_to([x, y, 0])
        refc = [cellv(fx(REF_C, 2, False), X[0], rows_y[0], XC), cellv(fx(REF_R, 2, False), X[0], rows_y[1], XC)]
        polc = [cellv(fx(POL_C, 2, False), X[1], rows_y[0], QC), cellv(fx(POL_R, 2, False), X[1], rows_y[1], QC)]
        rwc = [cellv(fx(RW), X[2], rows_y[0], VC), cellv(fx(RL), X[2], rows_y[1], KC)]
        self.sayq("参考模型打分 −0.71、−1.59；训练后 −0.26、−11.09",
                  ([FadeIn(heads[0]), *[FadeIn(m) for m in rl], *[FadeIn(m) for m in refc]], 0.7),
                  ([FadeIn(heads[1]), *[FadeIn(m, shift=RIGHT * 0.2) for m in polc]], 0.8))
        self.sayq(f"隐式奖励 = β × 两列之差：{fx(RW)} 和 {fx(RL)}",
                  ([FadeIn(heads[2]), FadeIn(rwc[0], shift=RIGHT * 0.2)], 0.7),
                  ([FadeIn(rwc[1], shift=RIGHT * 0.2)], 0.6))
        mg = MT(f"margin = {fx(RW)} − ({fx(RL)}) = {fx(MARGIN, 4, False)}", 30, OC).move_to([0, -1.05, 0])
        ls = MT(f"loss = −log σ({fx(MARGIN, 4, False)}) = {LOSS:.3f}", 30, SC).move_to([0, -1.7, 0])
        st = MT(f"训练起点 π_θ = π_ref：margin = 0，loss = log 2 = {LOSS0:.3f}", 24, INK).move_to([0, -2.25, 0])
        self.sayq(f"margin {MARGIN:.4f}，loss {LOSS:.3f}；起点的 loss 是 log 2",
                  ([FadeIn(mg)], 0.6), ([FadeIn(ls)], 0.6), ([FadeIn(st)], 0.5))
        self.wipe()

        gr = MT("∇L = −β σ(−margin) [ ∇log π_θ(y_w) − ∇log π_θ(y_l) ]", 30, INK).move_to([0, 2.3, 0])
        up = T("推高 chosen、压低 rejected；力度 = σ(−margin)", size=24, color=OC).move_to([0, 1.6, 0])
        data = [("排反了：margin = −1.49", W_BAD, RED), ("起点：margin = 0", 0.5, INK2),
                ("这一对：margin = +1.49", WGT, VC)]
        x0, sc = -0.6, 6.0
        bars = VGroup()
        for i, (nm, v, col) in enumerate(data):
            y = 0.6 - i * 0.85
            lab = T(nm, size=24, color=INK).move_to([x0 - 0.3, y, 0], aligned_edge=RIGHT)
            rr = Rectangle(width=v * sc, height=0.5, stroke_width=0, fill_color=col, fill_opacity=0.85)
            rr.move_to([x0 + v * sc / 2, y, 0])
            vv = M(f"{v:.3f}", size=24, color=INK).next_to(rr, RIGHT, buff=0.15)
            bars.add(VGroup(lab, rr, vv))
        self.sayq(f"梯度权重 σ(−margin) = {WGT:.3f}：排对的样本只轻推一下",
                  ([FadeIn(gr)], 0.7), ([FadeIn(up)], 0.5),
                  ([*[GrowFromEdge(b[1], LEFT) for b in bars], *[FadeIn(b[0]) for b in bars],
                    *[FadeIn(b[2]) for b in bars]], 1.0))
        self.wipe()

    # ------------------------------------------------------------ 4
    def sec_beta(self):
        self.section("β 管的是：能离参考模型多远", "4")
        base, sc, bw = -1.45, 2.6, 0.62
        groups = VGroup()
        for gi, b in enumerate(BETAS):
            ps, _ = pstar(b)
            cx = [-4.3, 0.0, 4.3][gi]
            g = VGroup()
            for i in range(4):
                x = cx + (i - 1.5) * 0.78
                ghost = Rectangle(width=bw, height=PREF[i] * sc, stroke_color=XC, stroke_width=2, fill_opacity=0)
                ghost.move_to([x, base + PREF[i] * sc / 2, 0])
                bar = Rectangle(width=bw, height=max(ps[i] * sc, 0.01), stroke_width=0, fill_color=VC, fill_opacity=0.8)
                bar.move_to([x, base + max(ps[i] * sc, 0.01) / 2, 0])
                g.add(VGroup(bar, ghost))
            ax = Line([cx - 1.65, base, 0], [cx + 1.65, base, 0], color=INK2, stroke_width=2)
            ttl = T(f"β = {b:g}", size=26, color=OC, weight=BOLD).move_to([cx, 1.55, 0])
            klt = T(f"KL = {kl(ps, PREF):.2f}", size=24, color=INK).move_to([cx, base - 0.4, 0])
            groups.add(VGroup(ax, g, ttl, klt))
        leg = VGroup(T("实线：π*", size=24, color=VC), T("框线：参考模型", size=24, color=XC)).arrange(RIGHT, buff=0.6)
        leg.move_to([0, 2.35, 0])
        self.sayq("β 是 KL 的权重：β 小能走远，β 大就贴着参考模型",
                  ([FadeIn(leg)], 0.5),
                  *[([FadeIn(gp, shift=UP * 0.15)], 0.7) for gp in groups])
        self.wipe()

        ox, oy, W, H = -5.4, -1.9, 6.6, 4.0
        hx, ymax = 30.0, 5.0
        xa = Line([ox, oy, 0], [ox + W, oy, 0], color=INK2, stroke_width=2)
        ya = Line([ox + W / 2, oy, 0], [ox + W / 2, oy + H, 0], color=INK2, stroke_width=2)

        def P(h, v):
            return np.array([ox + W * (h + hx) / (2 * hx), oy + H * v / ymax, 0])
        ticks = VGroup()
        for h in (-30, -15, 0, 15, 30):
            ticks.add(M(str(h).replace("-", "−"), size=20, color=INK2).next_to(P(h, 0), DOWN, buff=0.12))
        for v in (1, 2, 3, 4):
            ticks.add(M(str(v), size=20, color=INK2).next_to(P(0, v), LEFT, buff=0.1))
        xl = MT("log 比值差 h", 22).next_to(xa, RIGHT, buff=0.2)
        yl = T("loss", size=22, color=INK).next_to(P(0, ymax), RIGHT, buff=0.15)
        cols = {0.05: KC, 0.15: OC, 0.5: QC}
        curves, labs = VGroup(), VGroup()
        for b, col in cols.items():
            pts = [P(h, -np.log(sig(b * h))) for h in np.linspace(-hx, hx, 121) if -np.log(sig(b * h)) <= ymax]
            hs = [h for h in np.linspace(-hx, hx, 121) if -np.log(sig(b * h)) <= ymax]
            m = VMobject(stroke_color=col, stroke_width=5).set_points_smoothly(pts)
            curves.add(m)
        lab = VGroup(T("β = 0.05：曲线平缓，h 要很大才饱和", size=24, color=KC),
                     T("β = 0.15：MiniMind 默认", size=24, color=OC),
                     T("β = 0.5：h 稍大就饱和", size=24, color=QC)).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        lab.move_to([4.25, 0.9, 0])
        self.sayq("从 loss 看：β 越小，对数比要拉得越开才饱和",
                  ([Create(xa), Create(ya), FadeIn(ticks), FadeIn(xl), FadeIn(yl)], 0.7),
                  ([Create(curves[0]), FadeIn(lab[0])], 0.9),
                  ([Create(curves[1]), FadeIn(lab[1])], 0.7),
                  ([Create(curves[2]), FadeIn(lab[2])], 0.7))
        self.say("面试：β 大更保守、β 小更激进，常用 0.1～0.5",
                 Indicate(lab, color=OC, scale_factor=1.04), run_time=1.0)
        self.wipe()

    # ------------------------------------------------------------ 5
    def sec_pitfall(self):
        self.section("实践里的坑：两个一起掉", "5")
        top, bot = 1.8, -1.7
        lo, hi = -18.0, 0.0

        def Y(v):
            return bot + (v - lo) / (hi - lo) * (top - bot)
        cols_x = [-3.2, 2.2]
        titles = ["正常训练", "学习率太大"]
        targets = [(POL_C, POL_R, H_OK, LOSS), (BAD_C, BAD_R, H_BAD, LOSS_BAD)]
        objs = VGroup()
        anims, labs2 = [], []
        for k, cx in enumerate(cols_x):
            ax = Line([cx, Y(hi), 0], [cx, Y(lo), 0], color=INK2, stroke_width=2)
            tk = VGroup(*[M(str(v).replace("-", "−"), size=20, color=INK2).next_to([cx, Y(v), 0], LEFT, buff=0.3)
                          for v in (0, -6, -12, -18)])
            tt = T(titles[k], size=26, color=OC, weight=BOLD).next_to(ax, UP, buff=0.4)
            dc = Dot([cx, Y(REF_C), 0], radius=0.13, color=VC)
            dr = Dot([cx, Y(REF_R), 0], radius=0.13, color=KC)
            lc = T(f"chosen {REF_C:.2f}".replace("-", "−"), size=24, color=VC).next_to(dc, RIGHT, buff=0.2).shift(UP * 0.18)
            lr = T(f"rejected {REF_R:.2f}".replace("-", "−"), size=24, color=KC).next_to(dr, RIGHT, buff=0.2).shift(DOWN * 0.18)
            objs.add(VGroup(ax, tk, tt, dc, dr, lc, lr))
            c1, r1, h, l = targets[k]
            nlc = T(f"chosen {c1:.2f}".replace("-", "−"), size=24, color=VC).next_to([cx, Y(c1), 0], RIGHT, buff=0.33).shift(UP * 0.18)
            nlr = T(f"rejected {r1:.2f}".replace("-", "−"), size=24, color=KC).next_to([cx, Y(r1), 0], RIGHT, buff=0.33).shift(DOWN * 0.18)
            anims += [dc.animate.move_to([cx, Y(c1), 0]), dr.animate.move_to([cx, Y(r1), 0]),
                      Transform(lc, nlc), Transform(lr, nlr)]
            res = T(f"差值 {h:.2f}，loss {l:.3f}", size=24, color=INK).move_to([cx + 1.7, Y(-8.5), 0])
            labs2.append(res)
        yl = MT("log π_θ(y)", 24, INK).move_to([-5.6, 2.3, 0])
        self.sayq("loss 只看差值：学习率太大，两个对数概率一起往下掉",
                  ([FadeIn(objs), FadeIn(yl)], 0.8),
                  (anims, 1.8),
                  ([FadeIn(labs2[0]), FadeIn(labs2[1])], 0.6))
        warn = T("两边差值几乎一样，loss 也一样低：只看 loss 发现不了", size=24, color=RED).move_to([0, -2.3, 0])
        self.sayq("两边差值都约 10，loss 都约 0.20，但 chosen 被挤掉了",
                  ([FadeIn(warn), Indicate(objs[1][3], color=RED, scale_factor=1.6)], 1.0))
        self.wipe()

        base, sc, bw = -1.7, 0.042, 1.35
        xs = [-4.8, -2.4, 0.0, 2.4, 4.8]
        bars = VGroup()
        for i, (nm, v, col) in enumerate(ACC):
            r = Rectangle(width=bw, height=max(v * sc, 0.03), stroke_width=0, fill_color=col, fill_opacity=0.85)
            r.move_to([xs[i], base + max(v * sc, 0.03) / 2, 0])
            vt = M(f"{v}%", size=24, color=INK).next_to(r, UP, buff=0.1)
            lab = VGroup(*[T(s, size=22, color=INK) for s in nm.split("\n")]).arrange(DOWN, buff=0.06)
            lab.next_to([xs[i], base, 0], DOWN, buff=0.15)
            bars.add(VGroup(r, vt, lab))
        ax = Line([-5.8, base, 0], [5.8, base, 0], color=INK2, stroke_width=2)
        ttl = T("加法题严格正确率", size=26, color=INK, weight=BOLD).move_to([0, 2.55, 0])
        self.sayq("实测：on-policy 小学习率从 66% 提到 84%，大学习率崩到 2%",
                  ([Create(ax), FadeIn(ttl), FadeIn(bars[0])], 0.7),
                  ([FadeIn(bars[2]), FadeIn(bars[3])], 0.9))
        self.sayq("离线偏好对只到 68%：rejected 得是模型真会犯的错",
                  ([FadeIn(bars[1]), Indicate(bars[2][0], color=VC, scale_factor=1.05)], 0.9))
        self.sayq("面试：再加一项 chosen 的 SFT 损失能稳住，大学习率也有 79%",
                  ([FadeIn(bars[4])], 0.9))
