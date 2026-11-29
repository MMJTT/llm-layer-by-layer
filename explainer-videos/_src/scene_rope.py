import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math

# ---------------------------------------------------------------- data (MiniMind: head_dim 96, rope_base 1e6)
D = 96
HALF = D // 2
BASE = 1e6
TH = BASE ** (-np.arange(0, D, 2) / D)            # θ_i, i = 0..47
TRAIN = 2048                                       # YaRN original_max_position_embeddings
LONG = 32768                                       # max_position_embeddings
PERIOD = 2 * np.pi / TH
N_UNSEEN = int((PERIOD > TRAIN).sum())             # pairs that never finish a turn in training
FIRST_UNSEEN = int(np.argmax(PERIOD > TRAIN))

# YaRN ramp exactly as precompute_freqs_cis (beta_fast 32, beta_slow 1, factor 16)
_inv = lambda b: (D * math.log(TRAIN / (b * 2 * math.pi))) / (2 * math.log(BASE))
Y_LOW, Y_HIGH = max(math.floor(_inv(32)), 0), min(math.ceil(_inv(1)), HALF - 1)
RAMP = np.clip((np.arange(HALF) - Y_LOW) / max(Y_HIGH - Y_LOW, 0.001), 0, 1)
YSCALE = 1 - RAMP + RAMP / 16


def rope(x, m, th=TH):
    """x*cos + rotate_half(x)*sin  (pairs i and i + d/2, as in MiniMind)"""
    c, s = np.cos(m * th), np.sin(m * th)
    x1, x2 = x[:HALF], x[HALF:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s])


_r = np.random.default_rng(5)
QV, KV = _r.standard_normal(D), _r.standard_normal(D)


def full_score(m, n):
    return float(rope(QV, m) @ rope(KV, n))


PI_ = 4                                            # the pair used for the 2-D picture
QA = np.array([QV[PI_], QV[PI_ + HALF]])
KA = np.array([KV[PI_], KV[PI_ + HALF]])
QANG, KANG = math.atan2(QA[1], QA[0]), math.atan2(KA[1], KA[0])
QN, KN = float(np.linalg.norm(QA)), float(np.linalg.norm(KA))


def decay(delta, base):
    th = base ** (-np.arange(0, D, 2) / D)
    return float(np.cos(delta * th).mean())        # <R_0 1, R_Δ 1> / <1, 1>


def num(x, nd=2):
    s = f"{x:.{nd}f}"
    return ("−" + s[1:]) if s.startswith("-") else s


def unit(a):
    return np.array([math.cos(a), math.sin(a), 0.0])


def hand(center, length, ang, color, sw=6):
    c = np.array(center, dtype=float)
    return Arrow(c, c + length * unit(ang), buff=0, color=color, stroke_width=sw,
                 max_tip_length_to_length_ratio=0.22, tip_length=0.2)


def dial(center, R, color=LINE):
    c = Circle(radius=R, color=color, stroke_width=2).move_to(center)
    dot = Dot(center, radius=0.05, color=INK2)
    tick = Line(np.array(center) + RIGHT * (R - 0.12), np.array(center) + RIGHT * (R + 0.05), color=INK2, stroke_width=2)
    return VGroup(c, tick, dot)


class RopeVideo(Explainer):
    VIDEO_NAME = "rope"

    def construct(self):
        self.title_card("RoPE：用旋转写进位置", "MiniMind：head_dim = 96，rope_base = 1e6，所有数字都由 numpy 现算")
        self.part_pairs()
        self.part_relative()
        self.part_decay()
        self.part_extrap()
        self.part_interview()
        self.end_card([
            "每对维度按 m·θᵢ 旋转，θᵢ = base^(−2i/d)，快慢像钟表指针",
            "⟨R_m q, R_n k⟩ 只依赖 n−m：用绝对旋转实现相对位置",
            "慢的维度训练时没转满一圈，外推就遇到没见过的角度",
            "PI 压位置、NTK 调 base、YaRN 分维度插值",
        ])

    # ------------------------------------------------------------ 1. pairs as clock hands
    def part_pairs(self):
        self.section("两两配对，按位置旋转", "1")
        names = ["x0", "x1", "x2", "…", "x47", "x48", "x49", "x50", "…", "x95"]
        cells = VGroup(*[cell(n, 0.78, 0.48, fill=PANEL2 if n == "…" else interpolate_color(ManimColor(PANEL2), ManimColor(QC), 0.25),
                              size=19) for n in names]).arrange(RIGHT, buff=0.08)
        cells[5:].shift(RIGHT * 0.35)
        cells.move_to([0, 2.15, 0])
        cols = [QC, KC, VC]
        arcs = VGroup(*[ArcBetweenPoints(cells[i].get_top() + UP * 0.03, cells[i + 5].get_top() + UP * 0.03, angle=-PI / 2.6,
                                         color=cols[i], stroke_width=3) for i in range(3)])
        cap = T("q 的一个头：96 维 = 48 对，第 i 维和第 i+48 维配成一对（rotate_half）", 20, INK2).next_to(cells, DOWN, buff=0.22)
        self.say("RoPE 只转 q、k：96 维拆成 48 对，每对是平面上一支箭头。",
                 FadeIn(cells), FadeIn(cap), run_time=1.0)
        self.play_more(LaggedStart(*[Create(a) for a in arcs], lag_ratio=0.3), run_time=1.0)

        f1 = M("位置 m：第 i 对旋转 m·θᵢ     θᵢ = 1e6^(−2i/96)", 24, OC).move_to([0, 0.85, 0])
        self.say("位置 m 处第 i 对转 m·θᵢ；i 越大，θᵢ 越小，转得越慢。", FadeIn(f1, shift=UP * 0.2))

        # three clocks
        m = ValueTracker(0)
        idx = [0, 8, 16]
        xs = [-4.3, 0, 4.3]
        cy, R = -1.05, 1.0
        clocks = VGroup()
        labels = VGroup()
        for k_, i in enumerate(idx):
            clocks.add(dial([xs[k_], cy, 0], R))
            labels.add(M(f"第 {i} 对  θ{'₀' if i == 0 else ('₈' if i == 8 else '₁₆')} = {TH[i]:g}", 20, cols[k_]).move_to([xs[k_], cy + R + 0.3, 0]))
        hands = VGroup(*[always_redraw(lambda k_=k_, i=i: hand([xs[k_], cy, 0], R * 0.92, PI / 2 + m.get_value() * TH[i], cols[k_]))
                         for k_, i in enumerate(idx)])
        degs = VGroup(*[always_redraw(lambda k_=k_, i=i: M(f"累计 {math.degrees(m.get_value() * TH[i]):.0f}°", 20, INK)
                                      .move_to([xs[k_], cy - R - 0.3, 0])) for k_, i in enumerate(idx)])
        mlab = always_redraw(lambda: M(f"位置 m = {int(round(m.get_value()))}", 26, INK).move_to([0, 0.85, 0]))
        self.say("看三对：θ = 1、0.1、0.01，像快慢不同的三根指针。",
                 FadeOut(f1), FadeOut(arcs), FadeOut(cells), FadeOut(cap),
                 FadeIn(clocks), FadeIn(labels), FadeIn(hands), FadeIn(degs), FadeIn(mlab), run_time=1.2)
        turns0 = 30 * TH[0] / (2 * np.pi)
        self.say(f"m 从 0 走到 30：第 0 对转了 {turns0:.1f} 圈，第 16 对才 {math.degrees(30 * TH[16]):.0f}°。",
                 m.animate(rate_func=linear).set_value(30), run_time=4.0)
        self.say(f"快针分辨近处，慢针分辨远处；第 47 对转一圈要 {PERIOD[47] / 1e6:.1f} 百万步。")
        for mob in (hands, degs, mlab):
            mob.clear_updaters()
        self.wipe()

    # ------------------------------------------------------------ 2. only m − n matters
    def part_relative(self):
        self.section("打分只看相对距离 n − m", "2")
        C = np.array([-3.6, -0.05, 0])
        R = 2.05
        s = ValueTracker(0)
        th = TH[PI_]
        sc = R / 1.45
        circ = dial(C, R)
        head = T(f"第 {PI_} 对：每个位置转 θ₄ ≈ {math.degrees(th):.1f}°", 20, INK2).move_to([C[0], 2.75, 0])
        qh = always_redraw(lambda: hand(C, QN * sc, QANG + (3 + s.get_value()) * th, QC))
        kh = always_redraw(lambda: hand(C, KN * sc, KANG + (10 + s.get_value()) * th, KC))

        def arc_mob():
            a0 = QANG + (3 + s.get_value()) * th
            a1 = KANG + (10 + s.get_value()) * th
            diff = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
            return Arc(radius=0.55, start_angle=a0, angle=diff, arc_center=C, color=OC, stroke_width=4)
        arc = always_redraw(arc_mob)
        ql = always_redraw(lambda: M(f"q 在 m = {3 + int(round(s.get_value()))}", 22, QC).move_to([1.6, 2.4, 0], aligned_edge=LEFT))
        kl = always_redraw(lambda: M(f"k 在 n = {10 + int(round(s.get_value()))}", 22, KC).move_to([1.6, 1.95, 0], aligned_edge=LEFT))

        def pair_dot():
            a0 = QANG + (3 + s.get_value()) * th
            a1 = KANG + (10 + s.get_value()) * th
            v = QN * KN * math.cos(a1 - a0)
            ang = abs(math.degrees((a1 - a0 + np.pi) % (2 * np.pi) - np.pi))
            return VGroup(M(f"夹角 = {ang:.1f}°", 22, OC), M(f"这一对的点积 = {num(v)}", 22, OC)) \
                .arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([1.6, 1.1, 0], aligned_edge=LEFT)
        pd = always_redraw(pair_dot)
        self.say("q 在位置 m 转 m·θ，k 在 n 转 n·θ，打分只看夹角。",
                 FadeIn(circ), FadeIn(head), FadeIn(qh), FadeIn(kh), FadeIn(arc), FadeIn(ql), FadeIn(kl), FadeIn(pd), run_time=1.2)
        self.say("m、n 一起往后挪：箭头都在转，夹角和点积不变。",
                 s.animate(rate_func=linear).set_value(40), run_time=5.0)

        rows = [(3, 10), (103, 110), (1003, 1010)]
        tab = VGroup(T("(m, n) 处 96 维完整打分 ⟨R_m q, R_n k⟩", 20, INK2))
        for (a, b) in rows:
            tab.add(M(f"({a}, {b})".ljust(13) + f"→ {num(full_score(a, b), 3)}", 21, INK))
        tab.arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([1.6, -0.75, 0], aligned_edge=LEFT)
        self.say(f"48 对加总也一样：三组位置的打分都是 {num(full_score(3, 10), 3)}。",
                 LaggedStart(*[FadeIn(t, shift=LEFT * 0.2) for t in tab], lag_ratio=0.25), run_time=1.6)
        bad = M("(3, 50)".ljust(13) + f"→ {num(full_score(3, 50), 3)}", 21, RED).next_to(tab, DOWN, buff=0.16, aligned_edge=LEFT)
        self.say(f"距离一变，分数就变：(3, 50) 得到 {num(full_score(3, 50), 3)}。", FadeIn(bad, shift=LEFT * 0.2))
        why = M("R_mᵀ R_n = R_(n−m)", 26, OC).next_to(bad, DOWN, buff=0.4, aligned_edge=LEFT)
        for mob in (qh, kh, arc, ql, kl, pd):
            mob.clear_updaters()
        self.say("面试答：R_mᵀR_n = R_(n−m)，内积只依赖 n − m。", FadeIn(why, shift=UP * 0.2))
        self.wipe()

    # ------------------------------------------------------------ 3. long-range decay
    def part_decay(self):
        self.section("远程衰减", "3")
        x0, x1, y0, y1 = -5.2, 5.6, -2.0, 2.2
        vlo, vhi = -0.3, 1.0
        lmax = math.log10(LONG)

        def P(delta, v):
            return np.array([x0 + (x1 - x0) * math.log10(delta) / lmax, y0 + (y1 - y0) * (v - vlo) / (vhi - vlo), 0])
        ax = VGroup(Line([x0, y0, 0], [x1, y0, 0], color=LINE, stroke_width=2), Line([x0, y0, 0], [x0, y1, 0], color=LINE, stroke_width=2))
        zero = DashedLine(P(1, 0), P(LONG, 0), color=MUTED, stroke_width=1.5)
        ticks = VGroup()
        for dlt, lab in [(1, "1"), (10, "10"), (100, "100"), (1000, "1K"), (10000, "10K"), (LONG, "32K")]:
            p = P(dlt, vlo)
            ticks.add(Line(p, p + DOWN * 0.1, color=LINE), M(lab, 18, INK2).move_to(p + DOWN * 0.3))
        for v in [0, 0.5, 1.0]:
            p = P(1, v)
            ticks.add(M(f"{v:g}", 18, INK2).next_to(p, LEFT, buff=0.15))
        title = T("横轴：相对距离 Δ（对数轴）；纵轴：⟨q, R_Δ k⟩ / ⟨q, k⟩，q = k = 全 1，d = 96", 20, INK2).move_to([0.3, 2.65, 0])
        self.say("令 q = k = 全 1，看打分随距离 Δ 怎么变（对数轴）。",
                 FadeIn(ax), FadeIn(zero), FadeIn(ticks), FadeIn(title), run_time=1.0)

        xs = sorted(set(int(round(10 ** (lmax * k / 400))) for k in range(401)))

        def curve(base, color):
            pts = [P(dl, decay(dl, base)) for dl in xs]
            return VMobject(color=color, stroke_width=3).set_points_as_corners(pts)
        c6 = curve(1e6, QC)
        c4 = curve(1e4, KC)
        l6 = M("base = 1e6（MiniMind）", 20, QC).move_to([2.9, 1.75, 0], aligned_edge=LEFT)
        l4 = M("base = 1e4（LLaMA-1）", 20, KC).next_to(l6, DOWN, buff=0.15, aligned_edge=LEFT)
        self.say(f"震荡下降：Δ = 1000 时只剩 {decay(1000, 1e6):.2f}，越远天然越低。",
                 Create(c6), FadeIn(l6), run_time=2.5)
        self.say(f"base = 1e4 衰减更快，只剩 {decay(1000, 1e4):.2f}；长上下文因此调大 base。",
                 Create(c4), FadeIn(l4), run_time=2.0)
        self.wipe()

    # ------------------------------------------------------------ 4. extrapolation
    def part_extrap(self):
        self.section("为什么外推会坏：慢指针遇到没见过的角度", "4")
        # strip of 48 pairs
        sq = VGroup(*[Square(0.2, stroke_width=0, fill_color=(VC if i < FIRST_UNSEEN else RED), fill_opacity=0.85) for i in range(HALF)])
        sq.arrange(RIGHT, buff=0.04).move_to([0, 2.55, 0])
        sl = M("i = 0", 18, INK2).next_to(sq, LEFT, buff=0.15)
        sr = M("47", 18, INK2).next_to(sq, RIGHT, buff=0.15)
        leg = T(f"绿：训练 2048 步内转满过一圈    红：{N_UNSEEN} 对从没转满一圈", 18, INK2).next_to(sq, DOWN, buff=0.15)

        R = 1.05
        cA, cB = np.array([-4.6, -0.75, 0]), np.array([-1.5, -0.75, 0])
        dA, dB = dial(cA, R), dial(cB, R)
        seenA = Circle(radius=R, stroke_width=0, fill_color=VC, fill_opacity=0.3).move_to(cA)
        tA = T("第 0 对", 20, VC).move_to(cA + UP * (R + 0.3))
        bA = T(f"训练时转了 {(TRAIN - 1) * TH[0] / (2 * np.pi):.0f} 圈", 18, INK).move_to(cA + DOWN * (R + 0.3))
        hA = hand(cA, R * 0.92, 0.6, VC)
        self.say(f"MiniMind 只训练到 2048 位置，第 0 对转了 {(TRAIN - 1) * TH[0] / (2 * np.pi):.0f} 圈，角度全见过。",
                 FadeIn(dA), FadeIn(seenA), FadeIn(tA), FadeIn(bA), FadeIn(hA), run_time=1.0)

        i30 = 30
        a_train = (TRAIN - 1) * TH[i30]
        a_long = (LONG - 1) * TH[i30]
        seenB = AnnularSector(inner_radius=0, outer_radius=R, angle=a_train, start_angle=0, fill_color=VC, fill_opacity=0.45, stroke_width=0).move_arc_center_to(cB)
        newB = AnnularSector(inner_radius=0, outer_radius=R, angle=a_long - a_train, start_angle=a_train, fill_color=RED, fill_opacity=0.3, stroke_width=0).move_arc_center_to(cB)
        tB = T(f"第 {i30} 对", 20, RED).move_to(cB + UP * (R + 0.3))
        bB = T(f"训练只见过 0°~{math.degrees(a_train):.0f}°", 18, INK).move_to(cB + DOWN * (R + 0.3))
        ang = ValueTracker(a_train)
        hB = always_redraw(lambda: hand(cB, R * 0.92, ang.get_value(), RED if ang.get_value() > a_train + 1e-3 else VC))
        self.add(dB)
        self.say(f"第 {i30} 对训练只到 {math.degrees(a_train):.0f}°，推到 32K 要转到 {math.degrees(a_long):.0f}°：没见过。",
                 FadeIn(dB), FadeIn(seenB), FadeIn(tB), FadeIn(bB), FadeIn(hB), run_time=0.8)
        self.play_more(ang.animate.set_value(a_long), FadeIn(newB), run_time=2.5)
        hB.clear_updaters()

        self.say(f"从第 {FIRST_UNSEEN} 对起共 {N_UNSEEN} 对没转满一圈，外推坏在它们。",
                 LaggedStart(*[FadeIn(q) for q in sq], lag_ratio=0.02), FadeIn(sl), FadeIn(sr), FadeIn(leg), run_time=1.5)

        # methods
        px = 0.7
        meth = VGroup(
            T("PI：位置整体除以 16，所有角度压回训练范围", 19, INK),
            T("NTK：调大 base，高频几乎不动、低频被插值", 19, INK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([px, 1.35, 0], aligned_edge=LEFT)
        self.say("PI 位置除以 16，NTK 调大 base：都把慢针压回见过的角度。",
                 FadeIn(meth, shift=LEFT * 0.2))

        # YaRN chart
        gx0, gx1, gy0, gy1 = px + 0.55, 6.3, -2.2, 0.35
        axes = VGroup(Line([gx0, gy0, 0], [gx1, gy0, 0], color=LINE, stroke_width=2), Line([gx0, gy0, 0], [gx0, gy1, 0], color=LINE, stroke_width=2))

        def G(i, v):
            return np.array([gx0 + (gx1 - gx0) * (i + 0.5) / HALF, gy0 + (gy1 - gy0) * v, 0])
        dots = VGroup(*[Dot(G(i, YSCALE[i]), radius=0.045, color=OC) for i in range(HALF)])
        yl = VGroup(M("1", 18, INK2).next_to(G(-0.5, 1), LEFT, buff=0.12), M("1/16", 18, INK2).next_to(G(-0.5, 1 / 16), LEFT, buff=0.12))
        xl = VGroup(M(f"i={Y_LOW}", 18, INK2).move_to(G(Y_LOW, 0) + DOWN * 0.28), M(f"i={Y_HIGH}", 18, INK2).move_to(G(Y_HIGH, 0) + DOWN * 0.28))
        yt = T("YaRN：每对频率的缩放系数", 19, OC).move_to([(gx0 + gx1) / 2, gy1 + 0.3, 0])
        self.say(f"YaRN 分对处理：i ≤ {Y_LOW} 不动，i ≥ {Y_HIGH} 除以 16，中间线性过渡。",
                 FadeIn(axes), FadeIn(yl), FadeIn(xl), FadeIn(yt), LaggedStart(*[FadeIn(d_) for d_ in dots], lag_ratio=0.02), run_time=1.6)
        self.wipe()

    # ------------------------------------------------------------ 5. interview follow-ups
    def part_interview(self):
        self.section("面试追问", "5")
        qb = box(1.3, 0.7, QC, label="q", size=26)
        kb = box(1.3, 0.7, KC, label="k", size=26)
        vb = box(1.3, 0.7, VC, label="v", size=26)
        row = VGroup(qb, kb, vb).arrange(RIGHT, buff=1.4).move_to([-2.6, 1.7, 0])
        rq = M("× R_m", 22, QC).next_to(qb, DOWN, buff=0.15)
        rk = M("× R_n", 22, KC).next_to(kb, DOWN, buff=0.15)
        rv = T("不转", 22, VC).next_to(vb, DOWN, buff=0.15)
        expl = VGroup(T("打分 (R_m q)·(R_n k) 只依赖 n−m", 20, INK),
                      T("输出 Σ aⱼ vⱼ 若也旋转，会混进绝对位置", 20, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        expl.move_to([3.5, 1.5, 0])
        self.say("为什么不转 v？位置只影响谁和谁相关，相对性只在 q·k 里。",
                 FadeIn(row), FadeIn(rq), FadeIn(rk), FadeIn(rv), FadeIn(expl), run_time=1.2)

        def pairing(pairs, color, label, y):
            cs = VGroup(*[cell(f"x{i}", 0.62, 0.42, fill=interpolate_color(ManimColor(PANEL2), ManimColor(color), 0.2), size=18)
                          for i in range(8)]).arrange(RIGHT, buff=0.07).move_to([-2.6, y, 0])
            arcs = VGroup(*[ArcBetweenPoints(cs[a].get_bottom() + DOWN * 0.03, cs[b].get_bottom() + DOWN * 0.03, angle=PI / 2.2,
                                             color=color, stroke_width=2.5) for a, b in pairs])
            lab = T(label, 19, color).next_to(cs, RIGHT, buff=0.45)
            return VGroup(cs, arcs, lab)
        p1 = pairing([(0, 4), (1, 5), (2, 6), (3, 7)], QC, "rotate_half：i 配 i+d/2（HF、Qwen、MiniMind）", -0.3)
        p2 = pairing([(0, 1), (2, 3), (4, 5), (6, 7)], KC, "interleaved：2i 配 2i+1（Meta 原版 LLaMA）", -1.75)
        self.say("两种配对数学等价，但加载权重时排布必须一致。",
                 FadeIn(p1), FadeIn(p2), run_time=1.4)
        self.wipe()
