import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

# Numbers: advanced-topics/04_DeepSeek-R1推理强化学习.ipynb (sections 3, 5.3, 5.5, 6, 7) and anim r1.js
# toy R1-Zero, logged every 20 steps (mean reward, max 2)
RW_X = [0, 20, 40, 60, 80, 99]
RW_STRONG = [1.25, 1.91, 1.91, 1.95, 1.94, 1.97]
RW_WEAK = [1.06, 1.44, 1.45, 1.70, 1.62, 1.73]
# 5-step moving average of mean response length, every 5th step
LEN_X = list(range(0, 100, 5))
LEN_STRONG = [8.56, 13.29, 16.44, 17.08, 17.04, 16.38, 16.88, 17.07, 16.42, 16.79, 16.57, 16.43, 17.2, 16.5, 16.69,
              16.97, 17.23, 17.05, 16.73, 17.03]
LEN_WEAK = [7.08, 7.54, 8.37, 9.31, 10.51, 11.34, 13.24, 14.93, 14.53, 15.38, 15.96, 15.45, 16.29, 16.07, 16.1, 16.34,
            16.43, 16.48, 16.25, 16.84]
# R1 v1 table 5 (AIME 2024 pass@1)
DIST = [("Qwen-1.5B", 28.9), ("Qwen-7B", 55.5), ("Llama-8B", 50.4), ("Qwen-14B", 69.7), ("Qwen-32B", 72.6),
        ("Llama-70B", 70.0)]
O1MINI = 63.6


def parity_steps(bits):
    s, out = 0, []
    for b in reversed(bits):
        s ^= b
        out.append(str(s))
    return " ".join(out), str(sum(bits) % 2)


BITS = [1, 0, 1, 1, 0]
STEPS, ANS = parity_steps(BITS)          # "0 1 0 0 1", "1"
assert STEPS == "0 1 0 0 1" and ANS == "1"


def mixed(parts, buff=0.06):
    """[(kind, text, size, color)] kind 'm' = mono, 't' = CJK text, laid out left to right."""
    g = VGroup(*[(M(t, s, c) if k == "m" else T(t, s, c)) for k, t, s, c in parts])
    g.arrange(RIGHT, buff=buff)
    return g


def stage(title, subs, color, w=4.4, h=1.5):
    r = RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=2.5,
                         fill_color=color, fill_opacity=0.14)
    lines = [T(title, 26, INK, weight=BOLD)] + [T(s, 22, color) for s in subs]
    g = VGroup(*lines).arrange(DOWN, buff=0.1)
    if g.width > w * 0.92:
        g.scale_to_fit_width(w * 0.92)
    g.move_to(r)
    return VGroup(r, g)


def struck(label, color=RED, w=3.0, h=0.8):
    b = box(w, h, color=color, label=label, size=24, fill_opacity=0.1)
    s = Line(b.get_left() + RIGHT * 0.15, b.get_right() + LEFT * 0.15, color=color, stroke_width=4)
    return VGroup(b, s)


def frame_map(cx, cy, w, h, xr, yr):
    x0, y0 = cx - w / 2, cy - h / 2
    X = lambda v: x0 + (v - xr[0]) / (xr[1] - xr[0]) * w
    Y = lambda v: y0 + (v - yr[0]) / (yr[1] - yr[0]) * h
    return X, Y, (lambda a, b: np.array([X(a), Y(b), 0.0]))


def polyline(xs, ys, P, color, sw=5, dots=False):
    m = VMobject().set_points_as_corners([P(a, b) for a, b in zip(xs, ys)]).set_stroke(color, sw)
    if not dots:
        return m
    d = VGroup(*[Dot(P(a, b), radius=0.07, color=color) for a, b in zip(xs, ys)])
    return VGroup(m, d)


class R1Video(Explainer):
    def construct(self):
        self.title_card("DeepSeek-R1：纯 RL 怎么长出推理", "规则奖励、长度增长、四阶段流水线、蒸馏与失败的尝试")

        # ================= 1. R1-Zero recipe
        self.section("R1-Zero：模板 + 规则奖励", "1")
        base = VGroup(box(3.1, 1.1, color=XC, fill_opacity=0.15),
                      VGroup(T("DeepSeek-V3-Base", 22, INK, weight=BOLD), T("没做过 SFT", 22, XC)).arrange(DOWN, buff=0.08))
        base[1].move_to(base[0]); base.move_to([-4.75, 1.4, 0])
        tpl_r = RoundedRectangle(corner_radius=0.12, width=7.2, height=1.5, stroke_color=QC, stroke_width=2,
                                 fill_color=PANEL, fill_opacity=1).move_to([2.2, 1.4, 0])
        l1 = mixed([("m", "<think>", 26, QC), ("t", "推理过程", 26, INK), ("m", "</think>", 26, QC)], buff=0.15)
        l2 = mixed([("m", "<answer>", 26, OC), ("t", "最终答案", 26, INK), ("m", "</answer>", 26, OC)], buff=0.15)
        tl = VGroup(l1, l2).arrange(DOWN, buff=0.22).move_to(tpl_r)
        tpl_t = T("固定模板：只约束结构，不约束内容", 24, QC).next_to(tpl_r, UP, buff=0.2)
        a1 = arrow(base.get_right(), tpl_r.get_left(), color=INK2)
        no = T("不用：", 26, INK)
        s1, s2 = struck("人工 SFT 数据"), struck("神经奖励模型")
        nog = VGroup(no, s1, s2).arrange(RIGHT, buff=0.4).move_to([0, -0.55, 0])
        yes = T("只用：规则奖励 + GRPO", 28, VC, weight=BOLD).move_to([0, -1.75, 0])
        self.say("R1-Zero：V3-Base 不做 SFT，套个「先想再答」模板就直接 RL。",
                 FadeIn(base), GrowArrow(a1), FadeIn(tpl_r), FadeIn(tl), FadeIn(tpl_t),
                 FadeIn(nog, shift=UP * 0.2), FadeIn(yes), run_time=2.0)
        self.wipe()

        frm = mixed([("m", "r =", 28, INK), ("t", "准确率奖励", 28, OC), ("m", "+", 28, INK), ("t", "格式奖励", 28, QC)],
                    buff=0.2).move_to([0, 2.45, 0])
        cols = [3.5, 4.7, 5.9]
        hdr = VGroup(T("回答", 24, INK2).move_to([-4.6, 1.7, 0]), T("格式", 24, QC).move_to([cols[0], 1.7, 0]),
                     T("准确", 24, OC).move_to([cols[1], 1.7, 0]), M("r", 26, INK).move_to([cols[2], 1.7, 0]))
        rows_d = [("<think>3+4=7</think><answer>7</answer>", 1, 1),
                  ("<think>3+4=7</think><answer>8</answer>", 1, 0),
                  ("<answer>7</answer>", 0, 1),
                  ("<answer>6</answer><answer>7</answer>", 0, 0),
                  ("<think>x</think><answer>x = 7</answer>", 1, 0)]
        rows = VGroup()
        for i, (s, f, a) in enumerate(rows_d):
            y = 1.0 - 0.7 * i
            resp = M(s, 22, INK).move_to([0, y, 0]); resp.align_to([-6.3, 0, 0], LEFT)
            vf = M(str(f), 24, QC if f else INK2).move_to([cols[0], y, 0])
            va = M(str(a), 24, OC if a else INK2).move_to([cols[1], y, 0])
            vr = M(str(f + a), 26, VC if f + a == 2 else (INK if f + a else RED)).move_to([cols[2], y, 0])
            rows.add(VGroup(resp, vf, va, vr))
        self.say("奖励只有两条规则：答案对不对、格式对不对，等权相加。",
                 FadeIn(frm), FadeIn(hdr), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows[:3]], lag_ratio=0.25),
                 run_time=1.8)
        hl = VGroup(*[SurroundingRectangle(rows[k], color=RED, buff=0.16, corner_radius=0.08) for k in (3, 4)])
        self.say("多写答案碰运气判 0，写成 x = 7 也算错：宁可漏判，不误判。",
                 LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows[3:]], lag_ratio=0.3), Create(hl), run_time=1.6)
        self.wipe()

        q = T("题目 3+4=？ 的一个错误回答", 24, INK).move_to([0, 2.55, 0])
        rtxt = mixed([("m", "<think>", 24, QC), ("t", "写得很长、很像在推理……", 24, INK),
                      ("m", "</think><answer>8</answer>", 24, OC)], buff=0.1)
        resp = VGroup(RoundedRectangle(corner_radius=0.1, width=rtxt.width + 0.6, height=0.8, stroke_color=XC,
                                       stroke_width=2, fill_color=PANEL, fill_opacity=1), rtxt)
        resp[1].move_to(resp[0]); resp.move_to([0, 1.7, 0])
        rm = box(3.6, 0.9, color=KC, label="神经奖励模型", size=26).move_to([-3.2, 0.0, 0])
        rl = box(3.6, 0.9, color=VC, label="规则判分", size=26).move_to([3.2, 0.0, 0])
        ar1 = arrow(resp.get_bottom() + LEFT * 1.5, rm.get_top(), color=INK2)
        ar2 = arrow(resp.get_bottom() + RIGHT * 1.5, rl.get_top(), color=INK2)
        o1 = T("被策略钻空子：打高分", 26, RED).move_to([-3.2, -1.2, 0])
        o2 = T("答案 8 ≠ 7 → 准确率 0", 26, VC).move_to([3.2, -1.2, 0])
        a3, a4 = arrow(rm.get_bottom(), o1.get_top(), color=KC), arrow(rl.get_bottom(), o2.get_top(), color=VC)
        self.say("不用奖励模型：RL 会专挑它的漏洞刷分；规则便宜、确定、骗不了。",
                 FadeIn(q), FadeIn(resp), GrowArrow(ar1), GrowArrow(ar2), FadeIn(rm), FadeIn(rl),
                 GrowArrow(a3), GrowArrow(a4), FadeIn(o1), FadeIn(o2), run_time=2.0)
        self.wipe()

        # ================= 2. what emerges
        self.section("R1-Zero 长出了什么", "2")
        qrow = mixed([("t", "题目：", 26, INK), ("m", "___10110=", 28, XC), ("t", "1 的个数是奇数还是偶数？", 26, INK)],
                     buff=0.2).move_to([-0.6, 2.45, 0])
        ty = [1.2, 0.3, -0.6]
        labs = VGroup(*[T(s, 24, c).move_to([-5.75, y, 0]) for s, c, y in
                        [("裸答案", INK2, ty[0]), ("直接答", KC, ty[1]), ("写步骤", VC, ty[2])]])
        ex = [M(ANS, 22, INK), M(f"<think></think><answer>{ANS}</answer>", 22, INK),
              mixed([("m", "<think>", 22, INK), ("m", STEPS, 22, VC), ("m", f"</think><answer>{ANS}</answer>", 22, INK)],
                    buff=0.0)]
        exs = VGroup()
        for e, y in zip(ex, ty):
            e.move_to([0, y, 0]); e.align_to([-4.95, 0, 0], LEFT); exs.add(e)
        note = T("从右往左，每步 = 上一步 XOR 当前比特，最后一步就是答案", 24, VC).move_to([-1.2, -1.45, 0])
        self.say("玩具实验：奇偶校验。直接答近乎瞎猜，写出中间步骤就很容易。",
                 FadeIn(qrow), FadeIn(labs), LaggedStart(*[FadeIn(e, shift=RIGHT * 0.2) for e in exs], lag_ratio=0.3),
                 FadeIn(note), run_time=1.8)
        cx1, cx2 = 4.0, 5.6
        ch = VGroup(T("语料占比", 24, INK2).move_to([cx1, 1.85, 0]), T("答对率", 24, INK2).move_to([cx2, 1.85, 0]))
        share = VGroup(*[M(s, 26, INK).move_to([cx1, y, 0]) for s, y in zip(["30%", "45%", "25%"], ty)])
        accs = VGroup(T("判 0", 24, RED).move_to([cx2, ty[0], 0]), M("61%", 26, KC).move_to([cx2, ty[1], 0]),
                      M("99%", 26, VC).move_to([cx2, ty[2], 0]))
        hl2 = SurroundingRectangle(VGroup(labs[2], accs[2]), color=VC, buff=0.12, corner_radius=0.1)
        self.say("语料里写步骤只占 25%；强 base 写步骤 99% 答对，直接答 61%。",
                 FadeIn(ch), LaggedStart(*[FadeIn(s) for s in share], lag_ratio=0.2),
                 LaggedStart(*[FadeIn(a) for a in accs], lag_ratio=0.2), FadeOut(note), Create(hl2), run_time=1.8)
        self.wipe()

        # curves
        XL, YL, PL = frame_map(-3.3, -0.05, 4.9, 3.1, (0, 100), (1.0, 2.05))
        XR, YR, PR = frame_map(3.45, -0.05, 4.9, 3.1, (0, 100), (5, 18.5))

        def axes(X, Y, P, xr, yr, yticks, title):
            g = VGroup(Line(P(xr[0], yr[0]), P(xr[1], yr[0]), color=INK2, stroke_width=2),
                       Line(P(xr[0], yr[0]), P(xr[0], yr[1]), color=INK2, stroke_width=2))
            for v in yticks:
                g.add(DashedLine(P(xr[0], v), P(xr[1], v), color=LINE, stroke_width=1.5, dash_length=0.08))
                g.add(M(f"{v:g}", 20, INK2).move_to([X(xr[0]) - 0.35, Y(v), 0]))
            for v in (0, 50, 100):
                g.add(M(str(v), 20, INK2).move_to([X(v), Y(yr[0]) - 0.27, 0]))
            g.add(T("GRPO 步数", 22, INK2).move_to([(X(xr[0]) + X(xr[1])) / 2, Y(yr[0]) - 0.65, 0]))
            g.add(T(title, 24, INK).move_to([(X(xr[0]) + X(xr[1])) / 2, Y(yr[1]) + 0.35, 0]))
            return g

        axL = axes(XL, YL, PL, (0, 100), (1.0, 2.05), [1.0, 1.5, 2.0], "平均奖励（满分 2）")
        axR = axes(XR, YR, PR, (0, 100), (5, 18.5), [5, 10, 15], "平均回答长度（token）")
        leg = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=QC, stroke_width=5), T("强 base（预训练 600 步）", 22, QC)).arrange(RIGHT, buff=0.15),
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=OC, stroke_width=5), T("弱 base（预训练 300 步）", 22, OC)).arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.6).move_to([1.0, 2.75, 0])
        rS = polyline(RW_X, RW_STRONG, PL, QC, dots=True)
        self.say("只用规则奖励做 GRPO：强 base 平均奖励 20 步从 1.25 升到 1.91。",
                 FadeIn(axL), FadeIn(axR), FadeIn(leg[0]), Create(rS[0]), FadeIn(rS[1]), run_time=2.0)
        lS = polyline(LEN_X, LEN_STRONG, PR, QC)
        v8 = mixed([("t", "强 base：", 22, QC), ("m", "8.6 → 17", 22, QC)], buff=0.1).move_to(PR(70, 11.0))

        self.say("长度从约 8 涨到 17 token：没人奖励写长，是写步骤更常答对。",
                 Create(lS), FadeIn(v8), run_time=2.0)
        rW = polyline(RW_X, RW_WEAK, PL, OC, dots=True)
        lW = polyline(LEN_X, LEN_WEAK, PR, OC)
        tst = VGroup(T("测试准确率", 22, INK), M("95%", 24, QC), M("71%", 24, OC)).arrange(RIGHT, buff=0.25)
        tst.move_to([XL(62), YL(1.25), 0])
        self.say("弱 base 慢得多：长度约 60 步才到 16，测试准确率 71% 对 95%。",
                 FadeIn(leg[1]), Create(rW[0]), FadeIn(rW[1]), Create(lW), FadeIn(tst), run_time=2.4)
        self.wipe()

        # aha
        aime = VGroup(T("R1-Zero · AIME 2024 pass@1", 26, INK),
                      mixed([("m", "15.6%", 44, INK2), ("m", "→", 44, INK), ("m", "71.0%", 44, VC)], buff=0.3)
                      ).arrange(DOWN, buff=0.35).move_to([-3.3, 0.9, 0])
        qp = RoundedRectangle(corner_radius=0.12, width=5.6, height=2.3, stroke_color=OC, stroke_width=2,
                              fill_color=OC, fill_opacity=0.08).move_to([3.3, 0.9, 0])
        qt = VGroup(T("「Wait, wait. Wait.", 26, OC), T("That's an aha moment", 26, OC), T("I can flag here.」", 26, OC)
                    ).arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to(qp)
        qlab = T("训练中途的思维链", 24, INK).next_to(qp, UP, buff=0.2)
        lenl = T("回答越来越长，开始自发反思、验证", 26, INK).move_to([0, -1.45, 0])
        self.say("真实 R1-Zero：AIME 15.6% → 71.0%，思维链里冒出「Wait」回头检查。",
                 FadeIn(aime, shift=UP * 0.2), FadeIn(qp), FadeIn(qt), FadeIn(qlab), FadeIn(lenl), run_time=1.8)
        self.wipe()

        # ================= 3. R1 pipeline
        self.section("R1：四阶段流水线", "3")
        cot = VGroup(RoundedRectangle(corner_radius=0.1, width=12.4, height=0.95, stroke_color=XC, stroke_width=2,
                                      fill_color=PANEL, fill_opacity=1),
                     mixed([("m", "<think>", 24, QC), ("t", "先算 3+4=7，", 24, INK), ("t", "wait, let me check", 24, KC),
                            ("t", "这一步……so the answer", 24, INK), ("m", "</think>", 24, QC)], buff=0.12))
        cot[1].move_to(cot[0]); cot.move_to([0, 1.3, 0])
        tags = VGroup(box(2.6, 0.75, color=RED, label="可读性差", size=24), box(2.6, 0.75, color=RED, label="语言混杂", size=24)
                      ).arrange(RIGHT, buff=0.8).move_to([0, -0.2, 0])
        self.say("但 R1-Zero 难读、中英混写，所以正式版 R1 分成四个阶段。",
                 FadeIn(cot), LaggedStart(*[FadeIn(t, shift=UP * 0.2) for t in tags], lag_ratio=0.3), run_time=1.6)
        self.wipe()

        y1, y2 = 1.55, -0.85
        v3 = stage("V3-Base", ["671B MoE"], XC, w=2.1).move_to([-5.5, y1, 0])
        st1 = stage("① 冷启动 SFT", ["数千条可读的长 CoT"], QC).move_to([-1.45, y1, 0])
        st2 = stage("② 推理 RL", ["规则奖励", "+ 语言一致性奖励"], SC).move_to([4.15, y1, 0])
        st3 = stage("③ 拒绝采样", ["60 万推理 + 20 万通用", "≈ 80 万条 SFT 数据"], OC).move_to([4.15, y2, 0])
        st4 = stage("④ SFT + 全场景 RL", ["80 万条从 V3-Base 重新 SFT", "推理用规则，通用用偏好 RM"], PURPLE).move_to([-1.45, y2, 0])
        r1 = stage("DeepSeek-R1", ["AIME 79.8"], VC, w=2.1).move_to([-5.5, y2, 0])
        e1 = arrow(v3.get_right(), st1.get_left(), color=INK2)
        e2 = arrow(st1.get_right(), st2.get_left(), color=INK2)
        e3 = arrow(st2.get_bottom(), st3.get_top(), color=INK2)
        e4 = arrow(st3.get_left(), st4.get_right(), color=INK2)
        e5 = arrow(st4.get_left(), r1.get_right(), color=INK2)
        ed = DashedLine(v3.get_bottom() + RIGHT * 0.5, st4[0].get_corner(UL) + RIGHT * 0.35 + DOWN * 0.02, color=XC,
                        stroke_width=2.5, dash_length=0.1)
        self.say("① 冷启动：数千条可读的长 CoT 做 SFT，让 RL 有个稳定的起点。",
                 FadeIn(v3), GrowArrow(e1), FadeIn(st1, shift=RIGHT * 0.2), run_time=1.4)
        self.say("② 推理 RL：规则奖励再加语言一致性奖励，即目标语言词的占比。",
                 GrowArrow(e2), FadeIn(st2, shift=RIGHT * 0.2), run_time=1.2)
        self.say("③ 拒绝采样：只留答对、好读、不混语言的，60 万推理 + 20 万通用。",
                 GrowArrow(e3), FadeIn(st3, shift=DOWN * 0.2), run_time=1.2)
        self.say("④ 这 80 万条回到 V3-Base 做 SFT，再做一轮全场景 RL。",
                 GrowArrow(e4), Create(ed), FadeIn(st4, shift=LEFT * 0.2), GrowArrow(e5), FadeIn(r1), run_time=1.8)
        self.wipe()

        # ================= 4. distillation
        self.section("小模型：蒸馏 vs 直接 RL", "4")
        base_y, hs = -1.55, 0.034
        gb = VGroup()
        bar_specs = [(-5.3, 47.0, KC), (-4.3, 72.6, VC), (-2.5, 71.0, KC), (-1.5, 92.6, VC)]
        bars, vals = [], []
        for x, v, c in bar_specs:
            h = v * hs
            b = Rectangle(width=0.8, height=h, stroke_width=0, fill_color=c, fill_opacity=0.85).move_to([x, base_y + h / 2, 0])
            t = M(f"{v:.1f}", 24, c).next_to(b, UP, buff=0.1)
            bars.append(b); vals.append(t)
        bl = Line([-6.0, base_y, 0], [-0.8, base_y, 0], color=LINE, stroke_width=2)
        g1 = T("32B · AIME", 22, INK).move_to([-4.8, base_y - 0.35, 0])
        g2 = T("玩具 · 准确率%", 22, INK).move_to([-2.0, base_y - 0.35, 0])
        lg = VGroup(VGroup(Square(0.28, stroke_width=0, fill_color=KC, fill_opacity=0.9), T("直接 RL", 24, KC)).arrange(RIGHT, buff=0.15),
                    VGroup(Square(0.28, stroke_width=0, fill_color=VC, fill_opacity=0.9), T("蒸馏 SFT", 24, VC)).arrange(RIGHT, buff=0.15)
                    ).arrange(RIGHT, buff=0.5).move_to([-3.4, 2.6, 0])
        self.say("同一个 Qwen2.5-32B-Base：直接 RL 一万多步 AIME 47.0，蒸馏 72.6。",
                 FadeIn(lg), Create(bl), FadeIn(g1), GrowFromEdge(bars[0], DOWN), GrowFromEdge(bars[1], DOWN),
                 FadeIn(vals[0]), FadeIn(vals[1]), run_time=1.6)
        self.say("玩具同理：弱 base 直接 RL 71.0%，用老师数据 SFT 92.6%。",
                 FadeIn(g2), GrowFromEdge(bars[2], DOWN), GrowFromEdge(bars[3], DOWN), FadeIn(vals[2]), FadeIn(vals[3]),
                 run_time=1.4)
        # right: distilled series
        x0, ws = 2.25, 0.036
        dt = T("R1-Distill（只做 SFT）AIME pass@1", 24, INK).move_to([3.5, 2.6, 0])
        dbars = VGroup()
        rows_r = DIST + [("o1-mini", O1MINI)]
        for i, (n, v) in enumerate(rows_r):
            y = 1.85 - 0.55 * i - (0.15 if i == len(DIST) else 0)
            c = SC if n == "o1-mini" else VC
            lab = M(n, 20, c if n == "o1-mini" else INK).move_to([0, y, 0]); lab.align_to([x0 - 0.15, 0, 0], RIGHT)
            b = Rectangle(width=v * ws, height=0.38, stroke_width=0, fill_color=c, fill_opacity=0.8)
            b.move_to([x0 + v * ws / 2, y, 0])
            t = M(f"{v:.1f}", 22, c).next_to(b, RIGHT, buff=0.1)
            dbars.add(VGroup(lab, b, t))
        self.say("只 SFT 的蒸馏模型：7B 就有 55.5，14B 起超过 o1-mini 的 63.6。",
                 FadeIn(dt), LaggedStart(*[FadeIn(d, shift=RIGHT * 0.2) for d in dbars], lag_ratio=0.15),
                 run_time=2.0)
        self.say("RL 只能放大自己采得到的好回答；蒸馏直接抄老师探索好的路。",
                 Indicate(bars[1], color=WHITE, scale_factor=1.05), Indicate(bars[3], color=WHITE, scale_factor=1.05),
                 run_time=1.2)
        self.wipe()

        # ================= 5. what failed
        self.section("没走通的路：PRM 与 MCTS", "5")
        pt = T("PRM：给每一步打分", 28, QC, weight=BOLD).move_to([-3.4, 2.45, 0])
        stp = VGroup(*[box(1.25, 0.7, color=QC, label=f"步骤{i + 1}", size=22) for i in range(4)]).arrange(RIGHT, buff=0.22)
        stp.move_to([-3.4, 1.45, 0])
        sc = VGroup(*[M("?", 28, OC).next_to(s, DOWN, buff=0.2) for s in stp])
        pp = VGroup(*[T(s, 24, RED) for s in ["「一步」多大？难定义", "中间步对错难标注", "本身是模型，会被 hack"]]
                    ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([-3.4, -0.75, 0])
        self.say("PRM 逐步打分：「一步」难定义，中间步难标，而且本身会被 hack。",
                 FadeIn(pt), LaggedStart(*[FadeIn(s) for s in stp], lag_ratio=0.15), FadeIn(sc),
                 LaggedStart(*[FadeIn(p, shift=RIGHT * 0.2) for p in pp], lag_ratio=0.3), run_time=2.0)
        mt = T("MCTS：在 token 上搜索", 28, OC, weight=BOLD).move_to([3.4, 2.45, 0])
        root = Dot([3.4, 1.9, 0], radius=0.1, color=OC)
        tree = VGroup(root)
        l1x = [1.6, 2.8, 4.0, 5.2]
        lv1 = []
        for x in l1x:
            d = Dot([x, 1.1, 0], radius=0.08, color=OC); lv1.append(d)
            tree.add(Line(root.get_center(), d.get_center(), color=INK2, stroke_width=2), d)
        for d in lv1:
            for k in range(4):
                p = [d.get_center()[0] - 0.39 + 0.26 * k, 0.35, 0]
                tree.add(Line(d.get_center(), p, color=MUTED, stroke_width=1.5), Dot(p, radius=0.05, color=INK2))
        more = M("……", 24, INK2).move_to([3.4, 0.02, 0])
        mp = VGroup(*[T(s, 24, RED) for s in ["搜索空间指数级爆炸", "限宽又陷局部最优", "价值模型难训准"]]
                    ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([3.4, -0.85, 0])
        self.say("MCTS：token 搜索空间比棋盘大得多，价值模型也难训准。",
                 FadeIn(mt), Create(tree), FadeIn(more),
                 LaggedStart(*[FadeIn(p, shift=RIGHT * 0.2) for p in mp], lag_ratio=0.3), run_time=2.0)
        fin = T("R1 的选择：规则判分 + 组内比较", 28, VC, weight=BOLD).move_to([0, -2.05, 0])
        self.say("共同点：都靠一个会被钻空子的评判者；R1 换成规则 + 组内比较。",
                 Indicate(pp[2], color=OC), Indicate(mp[2], color=OC), FadeIn(fin, shift=UP * 0.2), run_time=1.4)

        self.end_card([
            "规则奖励：准确 + 格式，难被 hack",
            "长度与反思是为了答对而长出来的",
            "冷启动 → 推理 RL → 拒绝采样 → 全场景",
            "小模型：蒸馏胜过直接 RL",
        ])
