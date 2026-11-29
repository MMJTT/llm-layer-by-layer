import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

# Real numbers: minimind-tutorial 06 (6.2 / 6.4) — SFT model, prompt "3+4等于多少？", G = 6, torch.manual_seed(3)
ANS = ["3+4=7", "3+4=6", "3+4=6", "4+3=7", "4+3=7", "4+3=8"]
RW = np.array([1, 0, 0, 0, 0, 0], dtype=float)
MU = RW.mean()                       # 1/6
SD = RW.std()                        # unbiased=False -> 0.3727
ADV = (RW - MU) / (SD + 1e-4)        # +2.24 / -0.45
EPS = 0.2
# illustrative token probabilities (llm-animations grpo.js: token "4" of "3+4=7")
P_OLD, P_NEW = 0.55, 0.74


def frame_map(cx, cy, w, h, xr, yr):
    x0, y0 = cx - w / 2, cy - h / 2
    X = lambda v: x0 + (v - xr[0]) / (xr[1] - xr[0]) * w
    Y = lambda v: y0 + (v - yr[0]) / (yr[1] - yr[0]) * h
    P = lambda a, b: np.array([X(a), Y(b), 0.0])
    return X, Y, P


def curve(f, a, b, P, color, sw=5, n=240, dash=False):
    pts = [P(v, f(v)) for v in np.linspace(a, b, n)]
    m = VMobject().set_points_as_corners(pts).set_stroke(color, sw)
    if dash:
        m = DashedVMobject(m, num_dashes=36, dashed_ratio=0.55)
    return m


def chip(text, w=1.7, h=0.7, color=QC, size=24, fo=0.15):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    t = M(text, size=size).move_to(r)
    return VGroup(r, t)


class GRPOVideo(Explainer):
    def construct(self):
        self.title_card("GRPO：组内比较的优势、裁剪与 KL", "一题多答、互相比较：不要 Critic 的策略优化")

        # ============ 1. sample a group, score it
        self.section("一组回答，逐条打分", "1")
        prompt = box(3.4, 0.72, color=XC, label="3+4等于多少？", size=26).move_to([0, 2.4, 0])
        side = T("策略 π_θ 采样 G = 6 次", 22, INK2).next_to(prompt, RIGHT, buff=0.45)
        xs = [-5.0, -3.0, -1.0, 1.0, 3.0, 5.0]
        chips = VGroup(*[chip(a).move_to([x, 0.95, 0]) for a, x in zip(ANS, xs)])
        arrs = VGroup(*[arrow(prompt.get_bottom(), c.get_top(), color=MUTED, sw=2, tip=0.14) for c in chips])
        self.say("同一个问题「3+4等于多少？」，让策略模型采样 G = 6 个回答。",
                 FadeIn(prompt), FadeIn(side), LaggedStart(*[GrowArrow(a) for a in arrs], lag_ratio=0.1),
                 LaggedStart(*[FadeIn(c, shift=DOWN * 0.3) for c in chips], lag_ratio=0.12), run_time=2.0)
        rule = T("规则奖励：回答恰好是「3+4=7」→ 1，否则 → 0", 24, OC).move_to([0, -1.55, 0])
        rws = VGroup(*[M(f"r = {int(v)}", 26, VC if v else INK2).move_to([x, 0.05, 0]) for v, x in zip(RW, xs)])
        good = SurroundingRectangle(VGroup(chips[0], rws[0]), color=VC, buff=0.12, corner_radius=0.1)
        bad = SurroundingRectangle(VGroup(chips[3], chips[4], rws[3], rws[4]), color=KC, buff=0.12, corner_radius=0.1)
        note = T("结果对，但没照抄题目", 22, KC).next_to(bad, DOWN, buff=0.15)
        self.say("规则打分（也可用奖励模型）：只有第一条照抄且答对，得 1，其余 0。",
                 FadeIn(rule, shift=UP * 0.2), LaggedStart(*[FadeIn(r, shift=DOWN * 0.2) for r in rws], lag_ratio=0.1), Create(good),
                 Create(bad), FadeIn(note), run_time=1.6)
        self.wipe()

        # ============ 2. group-relative advantage
        self.section("组内优势：和同组的平均比", "2")
        formula = M("A_i = (r_i − mean(r)) / (std(r) + ε)", 26, QC).move_to([0.6, 2.55, 0])
        cx = [-2.6 + 1.35 * i for i in range(6)]
        lab = lambda s, y: T(s, 22, INK2).move_to([-4.7, y, 0])
        l_ans, l_r, l_a = lab("回答", 1.85), lab("奖励 r", 1.25), lab("优势 A", -1.55)
        anst = VGroup(*[M(a, 22).move_to([x, 1.85, 0]) for a, x in zip(ANS, cx)])
        rcells = VGroup(*[cell(f"{int(v)}", w=0.9, h=0.5, size=22, fill=(heat(VC, 0.8) if v else PANEL2)).move_to([x, 1.25, 0])
                          for v, x in zip(RW, cx)])
        mean_t = M("mean = 1/6 ≈ 0.167", 24, OC).move_to([-2.4, 0.55, 0])
        self.say("均值 1/6 ≈ 0.167 就是基线，不用 Critic 来估。",
                 FadeIn(formula), FadeIn(l_ans), FadeIn(l_r), FadeIn(anst), FadeIn(rcells), FadeIn(mean_t))
        std_t = M("std = 0.3727", 24, OC).move_to([2.9, 0.55, 0])
        base_y, sc = -1.55, 0.42
        zero = Line([cx[0] - 0.6, base_y, 0], [cx[-1] + 0.6, base_y, 0], color=LINE, stroke_width=2)
        bars, vals = VGroup(), VGroup()
        for a, x in zip(ADV, cx):
            h = abs(a) * sc
            b = Rectangle(width=0.62, height=h, stroke_width=0, fill_color=(VC if a > 0 else KC), fill_opacity=0.85)
            b.move_to([x, base_y + (h / 2 if a > 0 else -h / 2), 0])
            bars.add(b)
            v = M(f"{a:+.2f}".replace("-", "−"), 20, VC if a > 0 else KC)
            v.next_to(b, UP if a > 0 else DOWN, buff=0.08)
            vals.add(v)
        calc1 = M("A = (1 − 1/6) / 0.3727 = +2.24", 24, VC).move_to([0.6, 0.0, 0])
        self.say("std = 0.3727，答对那条 A = (1 − 1/6)/0.3727 = +2.24。",
                 FadeIn(std_t), FadeIn(l_a), Create(zero), FadeIn(calc1), GrowFromEdge(bars[0], DOWN), FadeIn(vals[0]))
        calc2 = M("A = (0 − 1/6) / 0.3727 = −0.45      ΣA = 0", 24, KC).move_to([0.6, 0.0, 0])
        self.say("答错的各 −0.45：高于均值推高、低于均值压低，总和为 0。",
                 ReplacementTransform(calc1, calc2),
                 LaggedStart(*[GrowFromEdge(b, UP) for b in bars[1:]], lag_ratio=0.1), FadeIn(vals[1:]))
        self.wipe(keep=[formula])

        # tokens share the advantage
        toks = ["3", "+", "4", "=", "7", "<eos>"]
        toks2 = ["3", "+", "4", "=", "6", "<eos>"]
        tx = [-2.2 + 1.1 * i for i in range(6)]

        def tok_row(tk, a, y, col):
            g = VGroup()
            for t, x in zip(tk, tx):
                tl = M(t, 22, INK).move_to([x, y + 0.5, 0])
                c = cell(f"{a:+.2f}".replace("-", "−"), w=0.95, h=0.48, size=20, fill=heat(col, 0.55)).move_to([x, y, 0])
                g.add(VGroup(tl, c))
            lbl = VGroup(M("".join(tk[:5]), 22, col), M(f"A = {a:+.2f}".replace("-", "−"), 20, col)).arrange(DOWN, buff=0.1)
            lbl.move_to([-4.7, y + 0.25, 0])
            return lbl, g

        l1, g1 = tok_row(toks, ADV[0], 1.25, VC)
        l2, g2 = tok_row(toks2, ADV[1], -0.05, KC)
        self.say("同一条回答的每个 token 共享这个 A。",
                 FadeIn(l1), FadeIn(l2), LaggedStart(*[FadeIn(c, shift=RIGHT * 0.2) for c in [*g1, *g2]], lag_ratio=0.06),
                 run_time=1.8)
        allr = VGroup(T("全对组", 22, INK2), M("r = [1 1 1 1 1 1]  →  std = 0  →  A = [0 0 0 0 0 0]", 22, INK2)).arrange(RIGHT, buff=0.35)
        allr.move_to([0, -1.55, 0])
        nograd = T("没有梯度", 22, RED).next_to(allr, DOWN, buff=0.2)
        self.say("全对或全错时 std = 0，A 全是 0：这题没有梯度。", FadeIn(allr, shift=UP * 0.2), FadeIn(nograd))
        self.wipe(keep=[formula])

        # group size trade-off: P(all rewards equal) = p^G + (1-p)^G with p = 0.2
        ttl = T("单条答对率 p = 0.2 时，一组奖励全相同的概率 p^G + (1−p)^G", 22, INK).move_to([0, 1.75, 0])
        Gs = [2, 6, 16]
        gx = [-3.0, 0.0, 3.0]
        by, bsc = -1.45, 3.0
        gbars, gl = VGroup(), VGroup()
        for G, x in zip(Gs, gx):
            p = 0.2 ** G + 0.8 ** G
            h = max(p * bsc, 0.04)
            b = Rectangle(width=1.1, height=h, stroke_width=0, fill_color=SC, fill_opacity=0.85).move_to([x, by + h / 2, 0])
            v = M(f"{p * 100:.0f}%", 24, SC).next_to(b, UP, buff=0.1)
            g = M(f"G = {G}", 24, INK).move_to([x, by - 0.35, 0])
            gbars.add(b); gl.add(VGroup(v, g))
        gline = Line([-4.2, by, 0], [4.2, by, 0], color=LINE, stroke_width=2)
        self.say("答对率 20% 时全同组概率：G=2 是 68%，G=6 是 26%，G=16 是 3%。",
                 FadeIn(ttl), Create(gline), LaggedStart(*[GrowFromEdge(b, DOWN) for b in gbars], lag_ratio=0.25),
                 FadeIn(gl), run_time=1.8)
        cost = VGroup(*[T(f"每题生成 {G} 条", 20, OC).move_to([x, by - 0.8, 0]) for G, x in zip(Gs, gx)])
        self.say("G 越大信号越多、基线越准，但生成成本也乘以 G。",
                 LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cost], lag_ratio=0.2))
        self.wipe()

        # ============ 3. ratio + clip
        self.section("重要性比 ρ 与 clip", "3")
        cap3 = T("回答「3+4=7」里的 token「4」（示意概率）", 22, INK2).move_to([0, 2.4, 0])
        bsc3, bb = 3.0, -1.45
        b_old = Rectangle(width=1.1, height=P_OLD * bsc3, stroke_width=0, fill_color=XC, fill_opacity=0.55).move_to([-5.0, bb + P_OLD * bsc3 / 2, 0])
        b_new = Rectangle(width=1.1, height=P_NEW * bsc3, stroke_width=0, fill_color=QC, fill_opacity=0.85).move_to([-3.4, bb + P_NEW * bsc3 / 2, 0])
        bl = Line([-5.9, bb, 0], [-2.5, bb, 0], color=LINE, stroke_width=2)
        v_old = M("0.55", 24, XC).next_to(b_old, UP, buff=0.1)
        v_new = M("0.74", 24, QC).next_to(b_new, UP, buff=0.1)
        n_old = M("π_old", 24, XC).move_to([-5.0, bb - 0.35, 0])
        n_new = M("π_θ", 24, QC).move_to([-3.4, bb - 0.35, 0])
        rho_t = M("ρ = π_θ / π_old = 0.74 / 0.55 = 1.35", 24, INK).move_to([2.0, 0.4, 0])
        rho_n = T("采样时的旧策略 → 更新后的新策略", 20, INK2).next_to(rho_t, DOWN, buff=0.25)
        self.say("同批数据多次更新时用 ρ = π_θ/π_old 修正，这里 ρ = 1.35。",
                 FadeIn(cap3), Create(bl), GrowFromEdge(b_old, DOWN), FadeIn(v_old), FadeIn(n_old),
                 GrowFromEdge(b_new, DOWN), FadeIn(v_new), FadeIn(n_new), FadeIn(rho_t), FadeIn(rho_n), run_time=1.6)
        self.wipe()

        clipf = lambda r: min(max(r, 1 - EPS), 1 + EPS)
        obj = VGroup()
        maps = []
        ftop = M("L = min(ρ·A, clip(ρ, 1−ε, 1+ε)·A)     ε = 0.2", 24, INK).move_to([0, 2.6, 0])
        for k, (A, col, cxp, ttl) in enumerate([(1, VC, -3.3, "A = +1（好回答）"), (-1, KC, 3.3, "A = −1（坏回答）")]):
            yr = (0, 2) if A > 0 else (-2, 0)
            X, Y, P = frame_map(cxp, 0.1, 5.4, 3.2, (0.3, 1.8), yr)
            maps.append((X, Y, P, A))
            band = Rectangle(width=X(1.2) - X(0.8), height=3.2, stroke_width=0, fill_color=QC, fill_opacity=0.12)
            band.move_to([(X(0.8) + X(1.2)) / 2, 0.1, 0])
            xa = Line(P(0.3, 0), P(1.8, 0), color=INK2, stroke_width=2)
            ya = Line(P(0.3, yr[0]), P(0.3, yr[1]), color=INK2, stroke_width=2)
            ticks = VGroup(*[M(f"{v:.1f}", 18, INK2).move_to([X(v), -1.78, 0]) for v in [0.5, 0.8, 1.0, 1.2, 1.5]])
            rl = M("ρ", 22, INK2).move_to([X(1.8) + 0.25, -1.78, 0])
            yt = VGroup(*[M(s, 18, INK2).move_to([X(0.3) - 0.25, Y(v), 0]) for v, s in
                          ([(0, "0"), (1, "1"), (2, "2")] if A > 0 else [(0, "0"), (-1, "−1"), (-2, "−2")])])
            raw = DashedLine(P(0.3, 0.3 * A), P(1.8, 1.8 * A), color=MUTED, stroke_width=3, dash_length=0.12)
            cl = curve(lambda r: min(r * A, clipf(r) * A), 0.3, 1.8, P, col, sw=6)
            tt = T(ttl, 22, col).move_to([cxp, 2.05, 0])
            obj.add(VGroup(band, xa, ya, ticks, rl, yt, raw, cl, tt))
        leg = VGroup(VGroup(DashedLine(ORIGIN, RIGHT * 0.5, color=MUTED), M("ρ·A", 18, INK2)).arrange(RIGHT, buff=0.12))
        leg.move_to([maps[0][0](0.55), maps[0][1](1.75), 0])
        self.say("目标取 min(ρA, clip(ρ)·A)：左边 A>0，右边 A<0。",
                 FadeIn(ftop), *[FadeIn(g[:6]) for g in obj], *[Create(g[6]) for g in obj], *[Create(g[7]) for g in obj],
                 *[FadeIn(g[8]) for g in obj], FadeIn(leg), run_time=1.8)

        tL, tR = ValueTracker(0.5), ValueTracker(1.6)

        def mkdot(tr, idx, col):
            X, Y, P, A = maps[idx]
            return always_redraw(lambda: Dot(P(tr.get_value(), min(tr.get_value() * A, clipf(tr.get_value()) * A)),
                                             radius=0.11, color=col).set_stroke(WHITE, 2))

        dL = mkdot(tL, 0, VC)
        XL, YL, PL, _ = maps[0]
        noteL = T("ρ > 1.2：目标恒为 1.2·A，梯度 = 0", 20, VC).move_to([-3.3, -2.25, 0])
        mark4 = VGroup(DashedLine(PL(1.345, 0), PL(1.345, 1.2), color=QC, stroke_width=2),
                       M("「4」ρ=1.35", 18, QC).move_to(PL(1.345, 1.55)))
        self.add(dL)
        self.say("A>0：ρ 过了 1.2 就变平、梯度为 0，不会一步推太远。",
                 tL.animate.set_value(1.7), FadeIn(mark4), FadeIn(noteL), run_time=2.4)
        dR = mkdot(tR, 1, KC)
        noteR = T("ρ < 0.8：目标恒为 −0.8，梯度 = 0", 20, KC).move_to([3.3, -2.25, 0])
        self.add(dR)
        self.say("A<0：ρ 低于 0.8 就变平，也不会一步压太狠。",
                 tR.animate.set_value(0.4), FadeIn(noteR), run_time=2.4)
        XR, YR, PR, _ = maps[1]
        hl = VGroup(Line(PL(0.3, 0.3), PL(0.8, 0.8), color=OC, stroke_width=9),
                    Line(PR(1.2, -1.2), PR(1.8, -1.8), color=OC, stroke_width=9))
        hlt = VGroup(T("不裁剪", 20, OC).move_to(PL(0.62, 1.1)), T("不裁剪", 20, OC).move_to(PR(1.5, -0.75)))
        self.say("取 min 是悲观估计：对自己不利的一侧不裁剪，梯度照常。",
                 Create(hl), FadeIn(hlt), tL.animate.set_value(0.6), tR.animate.set_value(1.5), run_time=1.6)
        mini = T("MiniMind：每批 rollout 只更新 1 次 → π_θ = π_old → ρ ≡ 1（实测偏离 0）", 20, INK)
        mini.move_to([0, -2.25, 0])
        self.say("MiniMind 每批只更新一次：ρ ≡ 1，clip 从不触发。",
                 tL.animate.set_value(1.0), tR.animate.set_value(1.0), FadeOut(noteL), FadeOut(noteR),
                 FadeIn(mini), run_time=1.6)
        dL.clear_updaters(); dR.clear_updaters()
        self.wipe()

        # ============ 4. KL with k3
        self.section("KL 惩罚：k3 估计器", "4")
        pol = box(2.9, 0.8, color=QC, label="π_θ（训练中）", size=22).move_to([-4.7, 1.45, 0])
        ref = box(2.9, 0.8, color=XC, label="π_ref（冻结的 SFT）", size=22).move_to([-4.7, -0.45, 0])
        zz = [np.array([-4.7, 1.03, 0])]
        for i in range(1, 8):
            zz.append(np.array([-4.7 + (0.18 if i % 2 else -0.18), 1.03 - i * 0.075 * 1.6, 0]))
        zz.append(np.array([-4.7, -0.03, 0]))
        spring = VMobject().set_points_as_corners(zz).set_stroke(SC, 3)
        bkl = M("β · KL", 22, SC).move_to([-3.75, 0.5, 0])
        self.say("loss 再加 β·KL（β = 0.1），把 π_θ 拴在冻结的 SFT 参考模型附近。",
                 FadeIn(pol), FadeIn(ref), Create(spring), FadeIn(bkl))
        X, Y, P = frame_map(2.15, 0.1, 7.5, 3.2, (-2, 1.5), (-1.6, 2.2))
        k3 = lambda u: np.exp(u) - u - 1
        xa = Line(P(-2, 0), P(1.5, 0), color=INK2, stroke_width=2)
        ya = Line(P(0, -1.6), P(0, 2.2), color=INK2, stroke_width=2)
        xt = VGroup(*[M(s, 18, INK2).move_to([X(v), Y(0) - 0.25, 0]) for v, s in [(-2, "−2"), (-1, "−1"), (1, "1")]])
        xn = M("log r", 20, INK2).move_to([X(1.5) - 0.35, Y(0) - 0.27, 0])
        yt = VGroup(*[M(s, 18, INK2).move_to([X(-2) - 0.25, Y(v), 0]) for v, s in [(2, "2"), (1, "1"), (0, "0"), (-1, "−1")]])
        c3 = curve(k3, -2, 1.5, P, SC, sw=6)
        c1 = DashedLine(P(-2, 2), P(1.5, -1.5), color=MUTED, stroke_width=3, dash_length=0.12)
        f4 = M("r = π_ref / π_θ     k3 = r − log r − 1", 24, SC).move_to([2.15, 2.35, 0])
        leg = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=SC, stroke_width=5), M("k3  恒 ≥ 0", 18, SC)).arrange(RIGHT, buff=0.15),
            VGroup(DashedLine(ORIGIN, RIGHT * 0.5, color=MUTED), M("k1 = −log r", 18, INK2)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([X(-1.3), Y(-1.0), 0])
        self.say("逐 token 用 k3 = r − log r − 1，r = π_ref/π_θ，恒 ≥ 0。",
                 FadeIn(f4), Create(xa), Create(ya), FadeIn(xt), FadeIn(xn), FadeIn(yt), Create(c1), Create(c3),
                 FadeIn(leg), run_time=1.8)
        u0 = float(np.log(P_OLD / P_NEW))
        dot = Dot(P(u0, k3(u0)), radius=0.11, color=SC).set_stroke(WHITE, 2)
        ex = T("「4」：r = 0.55 / 0.74 = 0.743，log r = −0.297，k3 = 0.040", 20, INK).move_to([2.15, -2.1, 0])
        self.say("例：「4」r = 0.55/0.74 = 0.743，k3 = 0.040。", FadeIn(dot, scale=2), FadeIn(ex))
        # stats from the notebook (20000 samples)
        rows = [("", "均值", "标准差", "最小值"), ("k1", "0.0475", "0.310", "−0.41"), ("k3", "0.0506", "0.032", "0.000")]
        colx = [-6.15, -5.0, -3.8, -2.6]
        tbl = VGroup()
        for i, row in enumerate(rows):
            for j, s in enumerate(row):
                if not s:
                    continue
                col = INK2 if i == 0 else (SC if row[0] == "k3" else INK)
                m = (T(s, 20, INK2) if i == 0 else M(s, 20, col)).move_to([colx[j], 0.9 - 0.55 * i, 0])
                tbl.add(m)
        tk = VGroup(T("2 万个样本，真实 KL = 0.0504", 20, INK), ).move_to([-4.4, 1.6, 0])
        hl1 = SurroundingRectangle(tbl[-1], color=SC, buff=0.08)
        self.say("2 万样本：k1 会为负、标准差 0.31；k3 恒 ≥ 0，标准差 0.032。",
                 FadeOut(pol), FadeOut(ref), FadeOut(spring), FadeOut(bkl), FadeIn(tk), FadeIn(tbl), Create(hl1))
        lossk = M("loss += β · k3，β = 0.1", 22, SC).move_to([-4.4, -1.0, 0])
        self.play_more(FadeIn(lossk, shift=UP * 0.2), run_time=0.6)
        self.wipe()

        # ============ 5. why no critic + aggregation
        self.section("为什么不要 Critic", "5")
        specs = [("Actor", "训练", QC), ("Critic", "训练", OC), ("Reference", "冻结", XC), ("奖励模型", "冻结", SC)]
        mods = VGroup()
        for (n, s, c), x in zip(specs, [-4.5, -1.5, 1.5, 4.5]):
            r = RoundedRectangle(corner_radius=0.12, width=2.6, height=0.95, stroke_color=c, stroke_width=2,
                                 fill_color=c, fill_opacity=0.15)
            g = VGroup(r, VGroup(T(n, 24, INK), T(s, 18, INK2)).arrange(DOWN, buff=0.06).move_to(r)).move_to([x, 2.0, 0])
            mods.add(g)
        u = 9.0 / 252
        x0 = -5.0

        def stack(parts, y):
            g = VGroup(); x = x0
            for name, gb, c in parts:
                w = gb * u
                r = Rectangle(width=w, height=0.62, stroke_color=BG, stroke_width=2, fill_color=c, fill_opacity=0.8)
                r.move_to([x + w / 2, y, 0])
                t = M(f"{name}{gb}" if name else f"{gb}", 18 if not name else 20, BG if name else BG).move_to(r)
                g.add(VGroup(r, t)); x += w
            return g, x

        ppo, xe1 = stack([("Actor ", 112, QC), ("Critic ", 112, OC), ("", 14, XC), ("", 14, SC)], 0.6)
        lp = T("PPO", 24, INK).move_to([-5.75, 0.6, 0])
        tp = M("252 GB", 24, INK).next_to(ppo, RIGHT, buff=0.25)
        est = T("估算：7B 模型，训练中 16 字节/参数（权重+梯度+Adam 状态），冻结 2 字节/参数，不含激活", 18, INK2).move_to([0, -2.2, 0])
        self.say("PPO 要训练 Actor、Critic，另加冻结的参考和奖励模型：7B 约 252 GB。",
                 LaggedStart(*[FadeIn(m, shift=DOWN * 0.2) for m in mods], lag_ratio=0.15), FadeIn(lp), LaggedStart(*[GrowFromEdge(p, LEFT) for p in ppo], lag_ratio=0.2), FadeIn(tp), FadeIn(est), run_time=1.8)
        grpo, xe2 = stack([("Policy ", 112, QC), ("", 14, XC), ("", 14, SC)], -0.75)
        lg = T("GRPO", 24, INK).move_to([-5.75, -0.75, 0])
        tg = M("140 GB", 24, VC).next_to(grpo, RIGHT, buff=0.25)
        cross = VGroup(Line(mods[1].get_corner(UL), mods[1].get_corner(DR), color=RED, stroke_width=5),
                       Line(mods[1].get_corner(DL), mods[1].get_corner(UR), color=RED, stroke_width=5))
        save = M("−112 GB", 22, RED).move_to([ppo[1].get_center()[0], -1.45, 0])
        self.say("GRPO 删掉 Critic 和它的优化器状态：约 140 GB。",
                 Create(cross), FadeIn(lg), LaggedStart(*[GrowFromEdge(p, LEFT) for p in grpo], lag_ratio=0.2),
                 FadeIn(tg), FadeIn(save), run_time=1.8)
        self.wipe()

        # sequence-level vs token-level averaging
        self.section("追问：loss 按句平均还是按 token 平均", "5")
        ttl5 = T("一组里两条回答：20 token 和 100 token（柱高 = 每个 token 的 loss 权重）", 22, INK).move_to([0, 2.4, 0])
        mode = T("按句平均（原版 GRPO）", 24, OC).move_to([0, 1.75, 0])
        base = -1.0; hs = 60.0
        sx0, sx1, lx0, lx1 = -5.2, -3.6, -2.8, 5.2

        def bars_for(ws, wl, col):
            a = Rectangle(width=sx1 - sx0, height=ws * hs, stroke_width=0, fill_color=col, fill_opacity=0.85)
            a.move_to([(sx0 + sx1) / 2, base + ws * hs / 2, 0])
            b = Rectangle(width=lx1 - lx0, height=wl * hs, stroke_width=0, fill_color=col, fill_opacity=0.85)
            b.move_to([(lx0 + lx1) / 2, base + wl * hs / 2, 0])
            return a, b

        sa, la = bars_for(1 / 40, 1 / 200, OC)
        sv = M("每 token 1/40", 20, OC).next_to(sa, UP, buff=0.1)
        lv = M("每 token 1/200", 20, OC).next_to(la, UP, buff=0.1)
        bl5 = Line([sx0 - 0.2, base, 0], [lx1 + 0.2, base, 0], color=LINE, stroke_width=2)
        n1 = M("20 token", 20, INK2).move_to([(sx0 + sx1) / 2, base - 0.3, 0])
        n2 = M("100 token", 20, INK2).move_to([(lx0 + lx1) / 2, base - 0.3, 0])
        tot1 = T("整条合计 1/2", 20, INK2).move_to([(sx0 + sx1) / 2, base - 0.75, 0])
        tot2 = T("整条合计 1/2：长回答里每个 token 被稀释", 20, INK2).move_to([(lx0 + lx1) / 2, base - 0.75, 0])
        self.say("按句平均：短回答每 token 占 1/40，长回答只占 1/200。",
                 FadeIn(ttl5), FadeIn(mode), Create(bl5), GrowFromEdge(sa, DOWN), GrowFromEdge(la, DOWN),
                 FadeIn(sv), FadeIn(lv), FadeIn(n1), FadeIn(n2), FadeIn(tot1), FadeIn(tot2), run_time=1.6)
        sb, lb = bars_for(1 / 120, 1 / 120, VC)
        mode2 = T("按 token 平均（DAPO / Dr.GRPO）", 24, VC).move_to([0, 1.75, 0])
        sv2 = M("每 token 1/120", 20, VC).next_to(sb, UP, buff=0.1)
        lv2 = M("每 token 1/120", 20, VC).next_to(lb, UP, buff=0.1)
        tot1b = T("整条合计 1/6", 20, INK2).move_to(tot1)
        tot2b = T("整条合计 5/6：每个 token 一样重", 20, INK2).move_to(tot2)
        self.say("按 token 平均（DAPO）都是 1/120，长回答不被稀释。",
                 Transform(mode, mode2), Transform(sa, sb), Transform(la, lb), Transform(sv, sv2), Transform(lv, lv2),
                 Transform(tot1, tot1b), Transform(tot2, tot2b), run_time=1.6)

        self.end_card([
            "组均值当基线，整条回答共享一个 A",
            "奖励全相同 → A = 0；G 大信号多但更贵",
            "clip 限住 ρ，min 只裁对自己有利的一侧",
            "k3 ≥ 0 拴住参考模型；无 Critic 省一个模型",
        ])
