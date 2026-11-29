import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import re as _re


def sig(x):
    return 1 / (1 + np.exp(-x))


# =====================================================================================
# numbers
# =====================================================================================
BETA = 0.15

# ---- toy 4-answer example for the closed form, beta = 1
PREF = np.array([0.40, 0.30, 0.20, 0.10])
RWD = np.array([0.0, 1.0, 0.5, -1.0])
NAMES = ["A", "B", "C", "D"]


def pstar(b):
    p = PREF * np.exp(RWD / b)
    return p / p.sum(), p.sum()


def kl(p, q):
    return float(np.sum(p * np.log(p / q)))


EXPW = np.exp(RWD / 1.0)
PROD = PREF * EXPW
PS1, Z1 = pstar(1.0)
assert [f"{v:.3f}" for v in EXPW] == ["1.000", "2.718", "1.649", "0.368"]
assert [f"{v:.3f}" for v in PROD] == ["0.400", "0.815", "0.330", "0.037"]
assert f"{Z1:.3f}" == "1.582" and abs(sum(round(v, 3) for v in PROD) - 1.582) < 1e-9
assert [f"{v:.2f}" for v in PS1] == ["0.25", "0.52", "0.21", "0.02"]
assert abs(sum(round(v, 2) for v in PS1) - 1.0) < 1e-9
assert f"{PS1[1]:.3f}" == "0.515" and f"{PS1[0]:.3f}" == "0.253"
# objective J = E[r] - beta KL at three policies (beta = 1)
J_REF = float(PREF @ RWD)
KL_B = float(np.log(1 / PREF[1]))
J_B = 1.0 - KL_B
ER_S = float(PS1 @ RWD)
KL_S = kl(PS1, PREF)
J_S = ER_S - KL_S
assert f"{J_REF:.2f}" == "0.30" and f"{KL_B:.2f}" == "1.20" and f"{J_B:.2f}" == "-0.20"
assert f"{ER_S:.2f}" == "0.60" and f"{KL_S:.2f}" == "0.14" and f"{J_S:.2f}" == "0.46"
assert abs(J_S - np.log(Z1)) < 1e-12 and J_S > J_REF and J_S > J_B
# solve back for r of answer B, and the B-vs-A difference without Z
LR_B = float(np.log(PS1[1] / PREF[1]))
LR_A = float(np.log(PS1[0] / PREF[0]))
LOGZ = float(np.log(Z1))
assert f"{LR_B:.2f}" == "0.54" and f"{LOGZ:.2f}" == "0.46" and abs(LR_B + LOGZ - 1.0) < 1e-12
assert f"{LR_A:.2f}" == "-0.46" and abs((LR_B - LR_A) - (RWD[1] - RWD[0])) < 1e-12
# how many 20-token answers with a 6400-token vocabulary
assert int(20 * np.log10(6400)) == 76
# Bradley-Terry
assert f"{sig(1.0):.2f}" == "0.73" and abs(sig(6 - 5) - sig(1 - 0)) < 1e-12

# beta sweep of the closed form
BETAS = [0.25, 1.0, 4.0]
PSB = {b: pstar(b)[0] for b in BETAS}
assert [f"{PSB[b][1]:.2f}" for b in BETAS] == ["0.90", "0.52", "0.35"]
assert [f"{kl(PSB[b], PREF):.2f}" for b in BETAS] == ["0.85", "0.14", "0.01"]

# ---- the 3+4 preference pair (beta = 0.15); per-token log-probs are illustrative
TOK = ["3", "+", "4", "=", "7", "</s>", "\\n"]
TOKR = ["3", "+", "4", "=", "8", "</s>", "\\n"]
LPC = [-0.04, -0.02, -0.09, -0.01, -0.51, -0.03, -0.01]
LPR = [v if i != 4 else -1.39 for i, v in enumerate(LPC)]
REF_C, REF_R = round(sum(LPC), 2), round(sum(LPR), 2)
assert (REF_C, REF_R) == (-0.71, -1.59) and round(REF_C - REF_R, 2) == 0.88 == round(LPC[4] - LPR[4], 2)
POL_C, POL_R = round(REF_C + 0.45, 2), round(REF_R - 9.5, 2)       # after some (healthy) training
assert (POL_C, POL_R) == (-0.26, -11.09)
RW = BETA * (POL_C - REF_C)
RL = BETA * (POL_R - REF_R)
MARGIN = RW - RL
LOSS = -np.log(sig(MARGIN))
WGT = sig(-MARGIN)
LOSS0 = np.log(2)
assert abs(RW - 0.0675) < 1e-9 and abs(RL + 1.425) < 1e-9 and abs(MARGIN - 1.4925) < 1e-9
assert f"{LOSS:.3f}" == "0.203" and f"{WGT:.3f}" == "0.184" and f"{BETA * WGT:.3f}" == "0.028"
assert f"{sig(MARGIN):.3f}" == "0.816" and f"{LOSS0:.3f}" == "0.693"
# too-large learning rate: both fall, the difference still grows
BAD_C, BAD_R = round(REF_C - 5.0, 2), round(REF_R - 15.0, 2)
H_OK = (POL_C - REF_C) - (POL_R - REF_R)
H_BAD = (BAD_C - REF_C) - (BAD_R - REF_R)
LOSS_BAD = -np.log(sig(BETA * H_BAD))
assert (BAD_C, BAD_R) == (-5.71, -16.59) and f"{H_OK:.2f}" == "9.95" and f"{H_BAD:.2f}" == "10.00"
assert f"{LOSS_BAD:.3f}" == "0.201"
# loss at h = 10 for three betas
assert [f"{-np.log(sig(b * 10)):.3f}" for b in (0.05, 0.15, 0.5)] == ["0.474", "0.201", "0.007"]

# ---- measured in the toy addition experiments (strict accuracy, %)
ACC = [("SFT\n起点", 66, XC), ("离线\n1e-6", 68, QC), ("on-policy\n1e-6", 84, VC),
       ("离线\n1e-5", 52, QC), ("on-policy\n3e-6", 33, RED), ("on-policy\n1e-5", 2, RED),
       ("+SFT 项\n1e-5", 79, OC), ("继续 SFT\n1e-5", 88, PURPLE)]
N_WRONG, N_COPY = 34, 18
assert ACC[0][1] == 66 and ACC[2][1] - ACC[0][1] == 18


# =====================================================================================
# helpers
# =====================================================================================
def MK(s, size=30, color=INK):
    """Unicode formula with sub/superscripts via Pango markup (no LaTeX)."""
    s = _re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", s)
    s = _re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", s)
    s = s.replace("_ref", "<sub>ref</sub>").replace("_θ", "<sub>θ</sub>")
    s = _re.sub(r"_([wly])(?![A-Za-z])", r"<sub>\1</sub>", s)
    s = s.replace("^*", "<sup>*</sup>").replace("_DPO", "<sub>DPO</sub>")
    return MarkupText(s, font=FONT, font_size=size, color=color)


def fit(m, w=12.8):
    if m.width > w:
        m.scale_to_fit_width(w)
    return m


def neg(s):
    return s.replace("-", "−")


def fx(x, nd=4, sign=True):
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return neg(s)


def card(first, second, color, w, h, size=22):
    """Rounded card: a bold coloured first line (str or mobject) and a plain second line."""
    r = RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=2.2,
                         fill_color=color, fill_opacity=0.15)
    a = T(first, size + 2, color, weight=BOLD) if isinstance(first, str) else first
    t = VGroup(a, T(second, size, INK)).arrange(DOWN, buff=0.12)
    fit(t, w * 0.9)
    t.move_to(r)
    return VGroup(r, t)


def myth(wrong, *rights):
    head = T("常见误解", 24, RED, weight=BOLD)
    w = T("「" + wrong + "」", 30, INK, weight=BOLD)
    row1 = VGroup(head, w).arrange(RIGHT, buff=0.35)
    rows = [row1] + [T(r, 26, VC) if isinstance(r, str) else r for r in rights]
    g = VGroup(*rows).arrange(DOWN, buff=0.28, aligned_edge=LEFT)
    fit(g, 11.8)
    frame = SurroundingRectangle(g, color=RED, buff=0.3, corner_radius=0.14, stroke_width=2.5)
    return VGroup(frame, g)


def tag(text, color, y, x_right=-4.95):
    t = T(text, 22, color, weight=BOLD)
    t.move_to([x_right - t.width / 2, y, 0])
    return t


def left_at(m, x, y):
    m.move_to([x + m.width / 2, y, 0])
    return m


class DPOVideo(Explainer):
    VIDEO_NAME = "dpo"

    def sq(self, text, *steps, extra=0.0):
        """One caption with several animation steps [(anims, run_time), ...]."""
        t0 = self.renderer.time
        if steps:
            anims, rt = steps[0]
            self.say(text, *anims, run_time=rt, hold=0.01)
            for anims, rt in steps[1:]:
                self.play_more(*anims, run_time=rt)
        else:
            self.say(text, hold=0.01)
        left = reading_time(text) + extra - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        s0, e0, txt = self.caps[-1]
        self.caps[-1] = (s0, self.renderer.time, txt)

    def construct(self):
        secs = os.environ.get("DPO_SECS")
        todo = [int(s) for s in secs.split(",")] if secs else list(range(1, 9))
        if not secs:
            self.title_card("DPO：从 RLHF 目标推到一行 loss",
                            "闭式解、Z(x) 相消、梯度权重、β 和实践里的坑，一步一步算")
        fns = [None, self.s1, self.s2, self.s3, self.s4, self.s5, self.s6, self.s7, self.s8]
        for k in todo:
            fns[k]()
        if secs:
            return
        self.end_card([
            "KL 约束目标的最优解：π* = 参考模型 × exp(r/β) / Z",
            "反解出 r = β log(π*/参考) + β log Z，Z(x) 只和 prompt 有关",
            "Bradley–Terry 只看奖励差，两个 β log Z(x) 相减抵消",
            "梯度权重 σ(−margin)：排错的样本推得重，排对的推得轻",
            "β 是 KL 系数，不是学习率：β 大更贴近参考模型",
            "偏好对尽量 on-policy，学习率要小，效果看生成不看 loss",
        ])

    # ================================================================ 1
    def s1(self):
        self.section("RLHF 为什么贵", "1")
        stages = [("① SFT", "照着标准答案学", XC), ("② 奖励模型", "学会给回答打分", OC),
                  ("③ PPO", "在线采样 + 强化学习", SC)]
        boxes = VGroup()
        for i, (a, b, c) in enumerate(stages):
            boxes.add(card(a, b, c, 3.5, 1.25).move_to([-4.4 + 4.4 * i, 2.15, 0]))
        arrs = VGroup(arrow(boxes[0].get_right(), boxes[1].get_left()),
                      arrow(boxes[1].get_right(), boxes[2].get_left()))
        self.sq("RLHF 分三步：SFT、训练奖励模型、再用 PPO 做强化学习",
                ([LaggedStart(*[FadeIn(b, shift=DOWN * 0.15) for b in boxes], lag_ratio=0.3), Create(arrs)], 1.4))

        pair = card("偏好对", "同一问题的好、坏回答", VC, 3.4, 1.05).move_to([-4.0, 0.25, 0])
        rm = card("奖励模型", "输出一个分数", OC, 2.8, 1.05).move_to([0.0, 0.25, 0])
        sc = MK("r_w ,  r_l", 30, OC).move_to([3.6, 0.25, 0])
        a1 = arrow(pair.get_right(), rm.get_left())
        a2 = arrow(rm.get_right(), sc.get_left())
        rml = MK("训练目标：  −log σ( r_w − r_l )", 28, INK).move_to([0, -1.0, 0])
        rmn = T("让好回答的分数高于坏回答", 24, OC).move_to([0, -1.7, 0])
        det = VGroup(pair, rm, sc, a1, a2, rml, rmn)
        self.sq("第二步：用人类标的偏好对，训一个给回答打分的奖励模型",
                ([Indicate(boxes[1], color=OC, scale_factor=1.05), FadeIn(pair), FadeIn(rm), Create(a1)], 0.9),
                ([Create(a2), FadeIn(sc)], 0.5), ([FadeIn(rml), FadeIn(rmn)], 0.6))

        names = [("策略生成回答", QC), ("奖励模型打分", OC), ("价值模型估优势", SC), ("更新策略", QC)]
        nodes = VGroup(*[box(2.7, 0.8, color=c, fill_opacity=0.18, label=n, size=24).move_to([-4.8 + 3.2 * i, 0.35, 0])
                         for i, (n, c) in enumerate(names)])
        la = VGroup(*[arrow(nodes[i].get_right(), nodes[i + 1].get_left(), buff=0.05) for i in range(3)])
        back = CurvedArrow(nodes[3].get_bottom() + DOWN * 0.05, nodes[0].get_bottom() + DOWN * 0.05, angle=-0.6,
                           color=INK2, stroke_width=3, tip_length=0.18)
        bl = T("每一轮都要重新生成一批回答", 24, RED).move_to([0, -1.4, 0])
        self.sq("第三步 PPO：策略现场生成、奖励模型打分、估优势再更新，循环往复",
                ([FadeOut(det), Indicate(boxes[2], color=SC, scale_factor=1.05)], 0.6),
                ([LaggedStart(*[FadeIn(n) for n in nodes], lag_ratio=0.3), Create(la)], 1.2),
                ([Create(back), FadeIn(bl)], 0.7))

        mods = [("策略 π_θ", "训练", QC), ("参考 π_ref", "冻结", XC), ("奖励模型", "冻结", OC), ("价值模型", "训练", SC)]
        mb = VGroup()
        for i, (a, b, c) in enumerate(mods):
            mb.add(card(MK(a, 26, c), b, c, 2.7, 1.15).move_to([-4.8 + 3.2 * i, 0.15, 0]))
        mt = T("PPO 训练时，显存里同时有 4 个模型", 26, INK, weight=BOLD).move_to([0, 1.12, 0])
        self.sq("PPO 训练时显存里同时有四个模型：两个训练，两个冻结",
                ([FadeOut(VGroup(nodes, la, back, bl)), FadeIn(mt)], 0.6),
                ([LaggedStart(*[FadeIn(m, shift=UP * 0.15) for m in mb], lag_ratio=0.25)], 1.0))

        pains = [("显存", "4 个模型"), ("速度", "逐 token 采样"), ("稳定", "超参多、易发散"), ("奖励", "会被钻空子")]
        pg = VGroup()
        for i, (a, b) in enumerate(pains):
            pg.add(VGroup(T(a, 26, RED, weight=BOLD), T(b, 24, INK)).arrange(DOWN, buff=0.12)
                   .move_to([-4.8 + 3.2 * i, -1.55, 0]))
        self.sq("贵在四处：显存、逐 token 采样、难调的超参，奖励模型还会被钻空子",
                ([LaggedStart(*[FadeIn(p, shift=UP * 0.1) for p in pg], lag_ratio=0.3)], 1.4))

        crosses = VGroup()
        for m in (mb[2], mb[3], boxes[1], boxes[2]):
            crosses.add(VGroup(Line(m.get_corner(UL), m.get_corner(DR), color=RED, stroke_width=4),
                               Line(m.get_corner(DL), m.get_corner(UR), color=RED, stroke_width=4)))
        dpo = T("DPO：只留策略和参考两个模型，直接用偏好对训练", 28, OC, weight=BOLD).move_to([0, -1.6, 0])
        self.sq("DPO 想做的：同一个目标，不训奖励模型、不采样，直接训策略",
                ([FadeOut(pg)], 0.4),
                ([Create(crosses), VGroup(mb[2], mb[3], boxes[1], boxes[2]).animate.fade(0.6)], 0.9),
                ([FadeIn(dpo, shift=UP * 0.1)], 0.6))
        self.sq("面试：DPO 和 RLHF 优化同一个目标，只是解法不同",
                ([Indicate(dpo, color=OC, scale_factor=1.04)], 0.8))
        self.wipe()

    # ================================================================ 2
    def s2(self):
        self.section("推导闭式解：KL 约束下的最优策略", "2")
        ys = [2.35, 1.2, 0.05, -1.1]
        x0 = -4.75
        E0 = VGroup(MK("J(π) =", 30), MK("E_{y~π}[ r(y) ]", 30, VC), MK("− β KL( π ‖ π_ref )", 30, KC)).arrange(RIGHT, buff=0.2)
        left_at(E0, x0, ys[0])
        l1 = T("奖励尽量高", 24, VC).next_to(E0[1], DOWN, buff=0.25)
        l2 = T("别离参考模型太远", 24, KC).next_to(E0[2], DOWN, buff=0.25)
        t0 = tag("目标", OC, ys[0])
        self.sq("RLHF 的目标：奖励期望尽量高，减去 β 倍 KL，别离参考模型太远",
                ([FadeIn(t0), FadeIn(E0, shift=DOWN * 0.1)], 0.8), ([FadeIn(l1), FadeIn(l2)], 0.5))

        E1 = left_at(MK("= Σ_y π(y) [ r(y) − β log π(y) / π_ref(y) ]", 30), x0, ys[1])
        t1 = tag("展开", OC, ys[1])
        self.sq("对单个 prompt 看，省掉 x：期望和 KL 都是对 y 求和，合成一个 Σ",
                ([FadeOut(l1), FadeOut(l2), E0.animate.set_opacity(0.55)], 0.4),
                ([FadeIn(t1), FadeIn(E1, shift=DOWN * 0.1)], 0.8))

        E2 = left_at(MK("= −β Σ_y π(y) [ log π(y) / π_ref(y) − r(y) / β ]", 30), x0, ys[2])
        t2 = tag("提 −β", OC, ys[2])
        self.sq("把 −β 提到外面：方括号里变成「对数比 − r/β」",
                ([E1.animate.set_opacity(0.55), FadeIn(t2), FadeIn(E2, shift=DOWN * 0.1)], 0.8))

        E3 = VGroup(MK("= −β Σ_y π(y) log", 30), MK("π(y) /", 30),
                    MK("( π_ref(y) exp( r(y)/β ) )", 30, SC)).arrange(RIGHT, buff=0.18)
        left_at(E3, x0, ys[3])
        t3 = tag("合并", OC, ys[3])
        n3 = T("分母加起来不等于 1：它还不是概率分布", 24, SC).next_to(E3[2], DOWN, buff=0.3)
        n3.align_to(E3[2], RIGHT)
        self.sq("r/β 写成 log exp(r/β)，合成一个 log。注意分母加起来不等于 1",
                ([E2.animate.set_opacity(0.55), FadeIn(t3), FadeIn(E3, shift=DOWN * 0.1)], 0.8),
                ([Indicate(E3[2], color=SC, scale_factor=1.08)], 0.8), ([FadeIn(n3)], 0.5))

        self.play(FadeOut(VGroup(E0, E1, E2, t0, t1, t2, n3)), run_time=0.5)
        self.play(VGroup(E3, t3).animate.shift(UP * (ys[0] - ys[3])), run_time=0.6)
        D1 = left_at(MK("π^*(y) = π_ref(y) exp( r(y)/β ) / Z", 30, SC), x0, 1.4)
        D2 = left_at(MK("Z = Σ_y π_ref(y) exp( r(y)/β )", 30, SC), x0, 0.75)
        td = tag("定义", SC, 1.07)
        self.sq("除以它的总和 Z，归一化成真正的分布，记作 π*",
                ([FadeIn(td), FadeIn(D1, shift=DOWN * 0.1)], 0.7), ([FadeIn(D2, shift=DOWN * 0.1)], 0.6))
        E4 = left_at(MK("= −β Σ_y π(y) log π(y) / ( Z · π^*(y) )", 30), x0, -0.2)
        E5 = VGroup(MK("= −β KL( π ‖ π^* )", 30, KC), MK("+ β log Z", 30, SC)).arrange(RIGHT, buff=0.25)
        left_at(E5, x0, -1.0)
        t4 = tag("代回", OC, -0.2)
        self.sq("分母换成 Z·π*，log 拆开：得到 −β KL(π‖π*) 加常数 β log Z",
                ([FadeIn(t4), FadeIn(E4, shift=DOWN * 0.1)], 0.8), ([FadeIn(E5, shift=DOWN * 0.1)], 0.8), extra=1.0)
        con = T("Z 与 π 无关；KL ≥ 0，π = π* 时取到 0  ⇒  最优解就是 π*", 26, OC, weight=BOLD)
        con.move_to([0, -1.85, 0])
        fit(con, 12.6)
        self.sq("Z 与 π 无关，KL ≥ 0 且仅在 π = π* 时为 0：π* 就是最优解",
                ([Indicate(E5[0], color=KC, scale_factor=1.08)], 0.7), ([FadeIn(con, shift=UP * 0.1)], 0.6), extra=1.0)
        self.wipe()

        g1 = MK("π^*(y)  ∝  π_ref(y) · exp( r(y) / β )", 34).move_to([0, 2.2, 0])
        g2 = MK("玻尔兹曼分布：  p(y)  ∝  exp( −E(y) / T )", 30, INK).move_to([0, 1.2, 0])
        maps = VGroup(T("能量 E = −r", 28, VC), T("温度 T = β", 28, OC), MK("先验 = π_ref", 28, XC)).arrange(RIGHT, buff=1.0)
        maps.move_to([0, 0.3, 0])
        g3 = MK("π^*(y) = softmax( log π_ref(y) + r(y)/β )", 32, QC).move_to([0, -0.9, 0])
        g3n = T("把奖励当作加在 logit 上的分数", 26, QC).move_to([0, -1.7, 0])
        self.sq("这正是玻尔兹曼分布：能量是 −r，温度是 β，参考模型是先验",
                ([FadeIn(g1, shift=DOWN * 0.1)], 0.7), ([FadeIn(g2)], 0.5),
                ([LaggedStart(*[FadeIn(m, shift=UP * 0.1) for m in maps], lag_ratio=0.3)], 0.9))
        self.sq("换个写法：π* 就是参考模型的 logit 加上 r/β 再做 softmax",
                ([FadeIn(g3, shift=UP * 0.1)], 0.7), ([FadeIn(g3n)], 0.5))
        self.wipe()

    # ================================================================ 3
    def s3(self):
        self.section("4 个回答算一遍，再反解出奖励", "3")
        cw, chh = 1.55, 0.56
        X = [-1.7, 0.05, 1.8, 3.55]
        Y = [2.45, 1.7, 1.0, 0.3, -0.4, -1.1]
        lx = -3.0

        def row_label(txt, y, col, mk=False):
            t = MK(txt, 26, col) if mk else T(txt, 26, col)
            t.move_to([lx - t.width / 2, y, 0])
            return t

        def row(vals, y, col, nd):
            return VGroup(*[cell(v if isinstance(v, str) else neg(f"{v:.{nd}f}"), w=cw, h=chh,
                                 fill=heat(col, 0.35), size=24).move_to([X[i], y, 0]) for i, v in enumerate(vals)])
        hdr = VGroup(*[T(n, 28, INK, weight=BOLD).move_to([X[i], Y[0], 0]) for i, n in enumerate(NAMES)])
        bt = T("β = 1", 28, OC, weight=BOLD).move_to([5.45, Y[0], 0])
        rr = row(["0", "+1", "+0.5", "−1"], Y[1], VC, 0)
        pr = row(PREF, Y[2], XC, 2)
        lab = [row_label("奖励 r", Y[1], VC), row_label("π_ref", Y[2], XC, True),
               row_label("exp(r/β)", Y[3], OC, True), row_label("乘积", Y[4], SC), row_label("π^*", Y[5], VC, True)]
        self.sq("4 个候选回答，β = 1：每个有奖励和参考概率",
                ([FadeIn(hdr), FadeIn(bt)], 0.5),
                ([FadeIn(lab[0]), FadeIn(rr), FadeIn(lab[1]), FadeIn(pr)], 0.8))
        er = row(EXPW, Y[3], OC, 3)
        pd = row(PROD, Y[4], SC, 3)
        self.sq("各乘 exp(r/β)：奖励 +1 放大 2.718 倍，−1 缩成 0.368 倍",
                ([FadeIn(lab[2]), LaggedStart(*[FadeIn(c, shift=RIGHT * 0.1) for c in er], lag_ratio=0.2)], 0.9),
                ([FadeIn(lab[3]), LaggedStart(*[FadeIn(c, shift=RIGHT * 0.1) for c in pd], lag_ratio=0.2)], 0.9))
        zt = MK(f"Z = {Z1:.3f}", 28, SC).move_to([5.45, Y[4], 0])
        ps = row(PS1, Y[5], VC, 2)
        self.sq("乘积相加 Z = 1.582，各除以 Z 得到 π*，总和正好是 1",
                ([FadeIn(zt, shift=LEFT * 0.2)], 0.6),
                ([FadeIn(lab[4]), LaggedStart(*[FadeIn(c, shift=RIGHT * 0.1) for c in ps], lag_ratio=0.2)], 0.9))
        self.wipe()

        base, scl, bw = -1.9, 5.2, 1.0
        xs = [-5.4, -4.05, -2.7, -1.35]
        bars, vals, labs, ghosts = VGroup(), VGroup(), VGroup(), VGroup()
        for i, x in enumerate(xs):
            g = Rectangle(width=bw, height=PREF[i] * scl, stroke_color=XC, stroke_width=2, fill_opacity=0)
            g.move_to([x, base + PREF[i] * scl / 2, 0])
            r = Rectangle(width=bw, height=PREF[i] * scl, stroke_width=0, fill_color=XC, fill_opacity=0.6)
            r.move_to(g)
            ghosts.add(g); bars.add(r)
            vals.add(M(f"{PREF[i]:.2f}", size=24, color=INK).next_to(r, UP, buff=0.08))
            labs.add(T(NAMES[i], 26, INK, weight=BOLD).move_to([x, base - 0.3, 0]))
        axis = Line([-6.1, base, 0], [-0.65, base, 0], color=INK2, stroke_width=2)
        leg = VGroup(MK("框线：π_ref", 24, XC), MK("实心：π^*", 24, VC)).arrange(RIGHT, buff=0.5).move_to([-3.2, 2.6, 0])
        new_vals = [M(f"{PS1[i]:.2f}", size=24, color=VC).move_to([xs[i], base + max(PS1[i], PREF[i]) * scl + 0.22, 0])
                    for i in range(4)]
        self.sq("B 从 0.30 涨到 0.52，D 从 0.10 降到 0.02，但没有归零",
                ([FadeIn(axis), FadeIn(bars), FadeIn(vals), FadeIn(labs)], 0.5),
                ([FadeIn(leg), FadeIn(ghosts)], 0.4),
                ([*[bars[i].animate.stretch_to_fit_height(PS1[i] * scl).move_to([xs[i], base + PS1[i] * scl / 2, 0])
                    .set_fill(VC, opacity=0.85) for i in range(4)],
                  *[Transform(vals[i], new_vals[i]) for i in range(4)]], 1.4))
        jh = MK("J = E[ r ] − β · KL", 28, OC).move_to([3.4, 2.1, 0])
        jl = VGroup(
            VGroup(MK("保持 π_ref", 26, XC), M(f"{J_REF:.2f} − 0.00 = {J_REF:.2f}", 26, INK)),
            VGroup(T("全押 B", 26, KC), M(neg(f"1.00 − {KL_B:.2f} = {J_B:.2f}"), 26, INK)),
            VGroup(MK("π^*", 26, VC), M(f"{ER_S:.2f} − {KL_S:.2f} = {J_S:.2f}", 26, INK)),
        )
        for i, g in enumerate(jl):
            left_at(g[0], 0.2, 1.15 - 0.85 * i)
            left_at(g[1], 2.6, 1.15 - 0.85 * i)
        jz = MK(f"= β log Z = log {Z1:.3f}", 26, SC).next_to(jl[2][1], DOWN, buff=0.3).align_to(jl[2][1], LEFT)
        self.sq("验算目标：保持参考 0.30，全押 B −0.20，π* 最高 0.46",
                ([FadeIn(jh)], 0.5), ([LaggedStart(*[FadeIn(g, shift=LEFT * 0.15) for g in jl], lag_ratio=0.4)], 1.4),
                ([FadeIn(jz), Indicate(jl[2], color=VC, scale_factor=1.06)], 0.7))
        self.wipe()

        A1 = MK("log π^*(y) = log π_ref(y) + r(y)/β − log Z", 32).move_to([0, 2.25, 0])
        A2 = VGroup(MK("r(y) = β log π^*(y) / π_ref(y)", 34, VC), MK("+ β log Z", 34, SC)).arrange(RIGHT, buff=0.25)
        A2.move_to([0, 1.05, 0])
        fr = SurroundingRectangle(A2, color=OC, buff=0.22, corner_radius=0.12)
        self.sq("反过来，闭式解两边取 log，把 r 单独留出来",
                ([FadeIn(A1, shift=DOWN * 0.1)], 0.8))
        self.sq("移项再乘 β：奖励等于 β 倍对数比，再加上 β log Z",
                ([FadeIn(A2, shift=DOWN * 0.1)], 0.8), ([Create(fr)], 0.5))
        chk = MK(f"β = 1，B：  log( {PS1[1]:.3f} / {PREF[1]:.2f} ) + log {Z1:.3f} = {LR_B:.2f} + {LOGZ:.2f} = 1.00", 30, INK)
        chk.move_to([0, -0.2, 0])
        fit(chk, 12.6)
        ok = T("正好是 B 的奖励 +1", 26, VC).move_to([0, -0.85, 0])
        self.sq("代回 B 验算（β = 1）：0.54 + 0.46，正好是 B 的奖励 1",
                ([FadeIn(chk)], 0.7), ([FadeIn(ok)], 0.4))
        self.wipe()

    # ================================================================ 4
    def s4(self):
        self.section("Z(x) 算不出，Bradley–Terry 把它消掉", "4")
        zf = MK("Z(x) = Σ_y π_ref(y|x) exp( r(x,y)/β )", 32, SC).move_to([0, 2.3, 0])
        small = VGroup(T("4 个回答", 26, VC), M("0.400 + 0.815 + 0.330 + 0.037 = 1.582", 26, INK)).arrange(RIGHT, buff=0.5)
        small.move_to([0, 1.2, 0])
        big = VGroup(T("真实回答", 26, RED), MarkupText("6400<sup>20</sup> ≈ 10<sup>76</sup> 种", font=FONT, font_size=30, color=INK)
                     ).arrange(RIGHT, buff=0.5).move_to([0, 0.2, 0])
        bign = T("词表 6400、长 20 个 token：没法遍历", 26, RED).move_to([0, -0.6, 0])
        self.sq("Z(x) 要对所有回答求和：4 个回答一下就加完",
                ([FadeIn(zf)], 0.6), ([FadeIn(small, shift=DOWN * 0.1)], 0.7))
        hint = T("好在 Z(x) 只和 prompt 有关，和回答 y 无关", 28, OC, weight=BOLD).move_to([0, -1.6, 0])
        self.sq("真实回答是 token 序列，有 10 的 76 次方种：Z 根本算不出",
                ([FadeIn(big, shift=DOWN * 0.1)], 0.7), ([FadeIn(bign)], 0.5), ([FadeIn(hint, shift=UP * 0.1)], 0.6),
                extra=1.0)
        self.wipe()

        B1 = MK("P( y_w ≻ y_l ) = exp(r_w) / ( exp(r_w) + exp(r_l) )", 32).move_to([0, 2.3, 0])
        B2 = MK("= 1 / ( 1 + exp( −(r_w − r_l) ) ) = σ( r_w − r_l )", 32).move_to([0, 1.35, 0])
        self.sq("Bradley–Terry 偏好模型：奖励高的回答更可能赢",
                ([FadeIn(B1, shift=DOWN * 0.1)], 0.8))
        self.sq("分子分母同除以赢家的 exp(r)，变成 σ(奖励差)：只看差值",
                ([FadeIn(B2, shift=DOWN * 0.1)], 0.8))
        n1 = MK("r_w = 1 ,  r_l = 0     →     σ(1) = 0.73", 30, INK).move_to([0, 0.2, 0])
        n2 = MK("r_w = 6 ,  r_l = 5     →     σ(1) = 0.73", 30, INK).move_to([0, -0.5, 0])
        n3 = T("两边加同一个常数，胜率不变", 28, OC, weight=BOLD).move_to([0, -1.4, 0])
        self.sq("例：奖励 1 对 0，胜率 0.73；都加 5 变成 6 对 5，还是 0.73",
                ([FadeIn(n1)], 0.6), ([FadeIn(n2)], 0.6), ([FadeIn(n3)], 0.5))
        self.wipe()

        bt = MK("P( y_w ≻ y_l ) = σ( r(y_w) − r(y_l) )", 30).move_to([0, 2.5, 0])

        def rline(w):
            a = MK(f"r(y_{w}) =", 30)
            b = MK(f"β log π^*(y_{w}) / π_ref(y_{w})", 30, VC if w == "w" else KC)
            c = MK("+ β log Z(x)", 30, SC)
            return VGroup(a, b, c).arrange(RIGHT, buff=0.2)
        L1 = rline("w").move_to([0.3, 1.45, 0])
        L2 = rline("l").move_to([0.3, 0.65, 0])
        L2.align_to(L1, LEFT)
        L2[2].move_to([L1[2].get_center()[0], L2[2].get_center()[1], 0])
        minus = M("−", size=40, color=INK).next_to(L2, LEFT, buff=0.3)
        hline = Line(L2.get_corner(DL) + DOWN * 0.22 + LEFT * 0.5, L2.get_corner(DR) + DOWN * 0.22, color=INK2, stroke_width=2)
        cr1 = Line(L1[2].get_corner(DL), L1[2].get_corner(UR), color=RED, stroke_width=5)
        cr2 = Line(L2[2].get_corner(DL), L2[2].get_corner(UR), color=RED, stroke_width=5)
        res = VGroup(MK("r(y_w) − r(y_l) =", 30), MK("β log π^*(y_w)/π_ref(y_w)", 30, VC),
                     MK("− β log π^*(y_l)/π_ref(y_l)", 30, KC)).arrange(RIGHT, buff=0.18).move_to([0, -0.35, 0])
        fit(res, 12.8)
        self.sq("把反解的奖励代进去：两个回答各写一行，相减",
                ([FadeIn(bt)], 0.5),
                ([FadeIn(L1, shift=RIGHT * 0.2), FadeIn(L2, shift=RIGHT * 0.2)], 0.9),
                ([FadeIn(minus), Create(hline)], 0.5))
        self.sq("同一个 prompt，两行的 β log Z(x) 一模一样，相减抵消",
                ([Indicate(L1[2], color=SC, scale_factor=1.15), Indicate(L2[2], color=SC, scale_factor=1.15)], 0.8),
                ([Create(cr1), Create(cr2)], 0.5),
                ([VGroup(L1[2], cr1).animate.set_opacity(0.3), VGroup(L2[2], cr2).animate.set_opacity(0.3),
                  FadeIn(res, shift=DOWN * 0.15)], 0.9), extra=1.0)
        chk = MK(f"B 对 A：  {LR_B:.2f} − ( {neg(f'{LR_A:.2f}')} ) = 1.00 = r_{{B}} − r_{{A}}", 30, INK).move_to([0, -1.3, 0])
        chk2 = T("不用知道 Z 也算对了", 26, VC).move_to([0, -2.0, 0])
        self.sq("验证：B 对 A 的对数比差 = 1.00，正是奖励差，没用到 Z",
                ([FadeIn(chk)], 0.7), ([FadeIn(chk2)], 0.4))
        self.wipe()

        loss = VGroup(MK("L_DPO = −log σ( β log π_θ(y_w) / π_ref(y_w)", 32),
                      MK("− β log π_θ(y_l) / π_ref(y_l) )", 32)).arrange(DOWN, buff=0.3, aligned_edge=RIGHT)
        frame = SurroundingRectangle(loss, color=OC, buff=0.3, corner_radius=0.12)
        VGroup(loss, frame).move_to([0, 1.4, 0])
        sw = MK("π^*  →  π_θ（待训练的模型）", 28, QC).move_to([0, -0.4, 0])
        ml = T("对偏好数据做最大似然，取负 log", 28, INK).move_to([0, -1.2, 0])
        self.sq("π* 换成要训练的策略，做最大似然再取负 log：这就是 DPO loss",
                ([FadeIn(loss, shift=UP * 0.15)], 0.9), ([Create(frame)], 0.6), ([FadeIn(sw), FadeIn(ml)], 0.6), extra=1.0)
        self.sq("面试一句话：用策略对数比表示奖励，代入 BT，Z 相消",
                ([Indicate(frame, color=OC, scale_factor=1.03)], 0.8))
        self.wipe()

    # ================================================================ 5
    def s5(self):
        self.section("DPO loss 的每一项", "5")
        p1 = MK("L = −log σ( β · [", 30)
        p2 = MK("( log π_θ(y_w) − log π_θ(y_l) )", 30, QC)
        p3 = MK("− ( log π_ref(y_w) − log π_ref(y_l) )", 30, XC)
        p4 = MK("] )", 30)
        ln1 = VGroup(p1, p2).arrange(RIGHT, buff=0.2)
        ln2 = VGroup(p3, p4).arrange(RIGHT, buff=0.2)
        lo = VGroup(ln1, ln2).arrange(DOWN, buff=0.75, aligned_edge=RIGHT).move_to([0, 1.75, 0])
        c1 = M("pi_logratios", 22, QC).next_to(p2, DOWN, buff=0.15)
        c2 = M("ref_logratios", 22, XC).next_to(p3, DOWN, buff=0.15)
        self.sq("代码写法：方括号里是 pi_logratios 减 ref_logratios",
                ([FadeIn(lo)], 0.8), ([FadeIn(c1), FadeIn(c2)], 0.6))
        g = MK("= −log σ( r_θ(y_w) − r_θ(y_l) )", 30).move_to([0, -0.5, 0])
        gi = MK("隐式奖励  r_θ(y) = β log π_θ(y) / π_ref(y)", 30, VC).move_to([0, -1.35, 0])
        self.sq("按回答分组：差的是两个隐式奖励，即 log 概率变化量乘 β",
                ([FadeIn(g)], 0.7), ([FadeIn(gi)], 0.7), ([Indicate(gi, color=VC, scale_factor=1.05)], 0.8))
        self.wipe()

        cw = 1.05
        xs = [-1.9 + i * (cw + 0.12) for i in range(7)]
        pm = box(2.3, 0.62, color=XC, fill_opacity=0.08, label="问题部分", size=24).move_to([-4.45, 1.6, 0])
        pml = M("mask = 0", 22, INK).next_to(pm, DOWN, buff=0.15)
        toks = VGroup(*[cell(t, w=cw, h=0.62, fill=heat(VC, 0.3), size=24).move_to([xs[i], 1.6, 0]) for i, t in enumerate(TOK)])
        lps = VGroup(*[M(neg(f"{v:.2f}"), 22, INK).move_to([xs[i], 0.95, 0]) for i, v in enumerate(LPC)])
        ml = M("mask = 1", 22, VC).move_to([xs[3], 2.2, 0])
        sm = MK(f"log π(y|x) = Σ = {neg(f'{REF_C:.2f}')}", 30, VC).move_to([1.6, -0.1, 0])
        self.sq("log π(y|x)：回答每个 token 的 log 概率相加，问题部分 mask 掉",
                ([FadeIn(pm), FadeIn(pml)], 0.5),
                ([LaggedStart(*[FadeIn(t) for t in toks], lag_ratio=0.12), FadeIn(ml)], 0.9),
                ([LaggedStart(*[FadeIn(v, shift=DOWN * 0.1) for v in lps], lag_ratio=0.12)], 0.8),
                ([FadeIn(sm)], 0.5))
        lb = T("求和不是平均：回答越长，log 概率越小 → 长度偏置", 26, RED).move_to([0, -1.1, 0])
        self.sq("是求和不是平均：回答越长 log 概率越低，会带来长度偏置",
                ([FadeIn(lb)], 0.6))
        self.wipe()

        bars = VGroup()
        for i in range(8):
            c = VC if i < 4 else KC
            nm = f"chosen {i + 1}" if i < 4 else f"rejected {i - 3}"
            bars.add(box(2.3, 0.36, color=c, fill_opacity=0.25, label=nm, size=22, radius=0.06)
                     .move_to([-4.6, 2.2 - i * 0.44, 0]))
        brace = Brace(bars, RIGHT, color=INK2)
        pol = card(MK("策略 π_θ", 24, QC), "要梯度", QC, 2.6, 1.05).move_to([-0.2, 1.35, 0])
        ref = card(MK("参考 π_ref", 24, XC), "冻结，no_grad", XC, 2.6, 1.05).move_to([-0.2, -0.25, 0])
        a1 = arrow(brace.get_right(), pol.get_left())
        a2 = arrow(brace.get_right(), ref.get_left())
        o1 = MK("8 个 log π_θ(y)", 26, QC).move_to([4.0, 1.35, 0])
        o2 = MK("8 个 log π_ref(y)", 26, XC).move_to([4.0, -0.25, 0])
        b1 = arrow(pol.get_right(), o1.get_left()); b2 = arrow(ref.get_right(), o2.get_left())
        half = T("前一半是 chosen，后一半是 rejected", 24, OC).move_to([2.6, -1.4, 0])
        self.sq("chosen、rejected 拼成一个 batch 前向；参考模型冻结，也可离线预算",
                ([LaggedStart(*[FadeIn(b) for b in bars], lag_ratio=0.1)], 1.0),
                ([GrowFromCenter(brace), Create(a1), Create(a2), FadeIn(pol), FadeIn(ref)], 0.8),
                ([Create(b1), Create(b2), FadeIn(o1), FadeIn(o2)], 0.6), ([FadeIn(half)], 0.4))
        self.play_more(Indicate(ref, color=XC, scale_factor=1.05), run_time=0.8)
        self.wipe()

        s1 = MK("起点  π_θ = π_ref ：  方括号里 = 0", 30).move_to([0, 2.2, 0])
        s2 = M(f"loss = −log σ(0) = log 2 = {LOSS0:.3f}", 32, SC).move_to([0, 1.35, 0])
        self.sq("起点策略 = 参考模型：方括号为 0，loss = log 2 = 0.693",
                ([FadeIn(s1)], 0.6), ([FadeIn(s2)], 0.6))
        n1 = M("log(sigmoid(−120))  =  −inf", 28, RED).move_to([0, 0.2, 0])
        n2 = M("F.logsigmoid(−120)  =  −120", 28, VC).move_to([0, -0.5, 0])
        self.sq("代码用 F.logsigmoid：log(sigmoid(−120)) 会下溢成 −inf",
                ([FadeIn(n1)], 0.6), ([FadeIn(n2)], 0.6))
        self.wipe()

        my = myth("DPO 没有奖励模型", "它不单独训练奖励模型，但策略本身就是奖励模型：",
                  MK("r_θ(y) = β log π_θ(y) / π_ref(y)，而且离不开参考模型", 26, VC)).move_to([0, 0.6, 0])
        self.sq("常见误解：DPO 没有奖励模型。其实奖励就是策略对参考的对数比",
                ([FadeIn(my, shift=UP * 0.15)], 0.9), extra=1.0)
        self.wipe()

    # ================================================================ 6
    def s6(self):
        self.section("一个偏好对，从头算到梯度", "6")
        q = box(2.8, 0.62, color=XC, fill_opacity=0.12, label="3+4等于多少？", size=24).move_to([-4.4, 2.3, 0])
        c = box(1.7, 0.62, color=VC, fill_opacity=0.18, label="3+4=7", size=24).move_to([-1.5, 2.3, 0])
        r = box(1.7, 0.62, color=KC, fill_opacity=0.18, label="3+4=8", size=24).move_to([0.5, 2.3, 0])
        cl = T("chosen", 22, VC).next_to(c, UP, buff=0.06)
        rl = T("rejected", 22, KC).next_to(r, UP, buff=0.06)
        bl = T(f"β = {BETA}", 28, OC, weight=BOLD).move_to([3.4, 2.3, 0])
        head = VGroup(q, c, r, cl, rl, bl)
        self.sq("例子：3+4 等于几，chosen 答 7，rejected 答 8，β = 0.15",
                ([FadeIn(head)], 0.9))

        cw = 1.0
        xs = [-3.75 + i * 1.2 for i in range(7)]
        lab1 = T("chosen", 24, VC).move_to([-5.45, 1.15, 0])
        lab2 = T("rejected", 24, KC).move_to([-5.45, -0.35, 0])
        t1 = VGroup(*[cell(t, w=cw, h=0.56, fill=heat(VC, 0.3), size=24).move_to([xs[i], 1.15, 0]) for i, t in enumerate(TOK)])
        v1 = VGroup(*[M(neg(f"{v:.2f}"), 22, INK).move_to([xs[i], 0.6, 0]) for i, v in enumerate(LPC)])
        t2 = VGroup(*[cell(t, w=cw, h=0.56, fill=heat(KC, 0.3), size=24).move_to([xs[i], -0.35, 0]) for i, t in enumerate(TOKR)])
        v2 = VGroup(*[M(neg(f"{v:.2f}"), 22, INK).move_to([xs[i], -0.9, 0]) for i, v in enumerate(LPR)])
        hl = SurroundingRectangle(VGroup(t1[4], v2[4]), color=OC, buff=0.1, corner_radius=0.08, stroke_width=3)
        self.sq("两条回答只差结果那个 token：参考模型给 −0.51 和 −1.39",
                ([FadeIn(lab1), FadeIn(t1), FadeIn(v1)], 0.8), ([FadeIn(lab2), FadeIn(t2), FadeIn(v2)], 0.8),
                ([Create(hl)], 0.5))
        s1 = M(f"Σ = {neg(f'{REF_C:.2f}')}", 28, VC).move_to([5.35, 0.85, 0])
        s2 = M(f"Σ = {neg(f'{REF_R:.2f}')}", 28, KC).move_to([5.35, -0.65, 0])
        dn = T("差 0.88 全部来自结果 token：−0.51 对 −1.39", 26, OC).move_to([0.4, -1.75, 0])
        self.sq("求和得 −0.71 和 −1.59，差 0.88 全来自这一格",
                ([FadeIn(s1), FadeIn(s2)], 0.6), ([FadeIn(dn)], 0.5))
        self.play(FadeOut(VGroup(lab1, lab2, t1, t2, v1, v2, hl, s1, s2, dn)), run_time=0.5)

        cwd, chh = 2.0, 0.6
        X = [-1.3, 1.0, 3.75]
        heads = [MK("log π_ref", 26, XC), MK("log π_θ", 26, QC), T("隐式奖励", 26, OC)]
        for h_, x in zip(heads, X):
            h_.move_to([x, 1.2, 0])
        ry = [0.5, -0.2]
        rlab = [T("chosen", 24, VC).move_to([-4.1, ry[0], 0]), T("rejected", 24, KC).move_to([-4.1, ry[1], 0])]

        def cv(txt, x, y, col):
            return cell(txt, w=cwd, h=chh, fill=heat(col, 0.4), size=24).move_to([x, y, 0])
        refc = [cv(fx(REF_C, 2, False), X[0], ry[0], XC), cv(fx(REF_R, 2, False), X[0], ry[1], XC)]
        polc = [cv(fx(POL_C, 2, False), X[1], ry[0], QC), cv(fx(POL_R, 2, False), X[1], ry[1], QC)]
        rwc = [cv(fx(RW), X[2], ry[0], VC), cv(fx(RL), X[2], ry[1], KC)]
        self.sq("训练一段后，策略给出 −0.26 和 −11.09",
                ([FadeIn(heads[0]), *[FadeIn(m) for m in rlab], *[FadeIn(m) for m in refc]], 0.7),
                ([FadeIn(heads[1]), *[FadeIn(m, shift=RIGHT * 0.2) for m in polc]], 0.8))
        self.sq("隐式奖励是 0.15 乘以策略减参考：+0.0675 和 −1.4250",
                ([FadeIn(heads[2]), FadeIn(rwc[0], shift=RIGHT * 0.2)], 0.7),
                ([FadeIn(rwc[1], shift=RIGHT * 0.2)], 0.6))
        mg = M(f"margin = {fx(RW)} − ({fx(RL)}) = {fx(MARGIN, 4, False)}", 28, OC).move_to([0, -1.05, 0])
        ls = M(f"loss = −log σ({fx(MARGIN, 4, False)}) = {LOSS:.3f}", 28, SC).move_to([0, -1.75, 0])
        self.sq("margin = 1.4925，loss = 0.203，起点是 0.693",
                ([FadeIn(mg)], 0.6), ([FadeIn(ls)], 0.6))
        self.wipe()

        G1 = MK("d/dm [ −log σ(m) ] = −( 1 − σ(m) ) = −σ(−m)", 30).move_to([0, 2.35, 0])
        G2 = MK("m = β [ log π_θ(y_w) − log π_θ(y_l) ] − 常数（参考模型那项）", 30).move_to([0, 1.55, 0])
        fit(G2, 12.6)
        G3 = MK("∇_θ L = −β σ(−m) [ ∇log π_θ(y_w) − ∇log π_θ(y_l) ]", 32, OC).move_to([0, 0.65, 0])
        self.sq("求导：−log σ(m) 对 m 的导数是 −σ(−m)，链式法则再乘出 β",
                ([FadeIn(G1, shift=DOWN * 0.1)], 0.7), ([FadeIn(G2, shift=DOWN * 0.1)], 0.7),
                ([FadeIn(G3, shift=DOWN * 0.1)], 0.8), extra=1.5)
        up = T("推高 chosen 的 log 概率，压低 rejected 的；力度 = σ(−m)", 26, INK).move_to([0, -0.2, 0])
        self.sq("方向：推高 chosen、压低 rejected；力度是 σ(−margin)",
                ([FadeIn(up)], 0.6))
        self.play(FadeOut(VGroup(G1, G2)), VGroup(G3, up).animate.shift(UP * 1.6), run_time=0.6)

        data = [("排反了：margin = −1.49", sig(MARGIN), RED), ("起点：margin = 0", 0.5, INK2),
                ("这一对：margin = +1.49", WGT, VC)]
        x0, scl = -0.4, 6.0
        bars = VGroup()
        for i, (nm, v, col) in enumerate(data):
            y = 0.5 - i * 0.75
            lab = T(nm, 24, INK)
            lab.move_to([x0 - 0.3 - lab.width / 2, y, 0])
            rr = Rectangle(width=v * scl, height=0.5, stroke_width=0, fill_color=col, fill_opacity=0.85)
            rr.move_to([x0 + v * scl / 2, y, 0])
            vv = M(f"{v:.3f}", 24, INK).next_to(rr, RIGHT, buff=0.15)
            bars.add(VGroup(lab, rr, vv))
        hm = T("排错的推得重，排对的推得轻：自带难例挖掘", 26, OC, weight=BOLD).move_to([0, -1.75, 0])
        self.sq("这一对权重 0.184，起点 0.5，排反了是 0.816：排错的推得最重",
                ([*[GrowFromEdge(b[1], LEFT) for b in bars], *[FadeIn(b[0]) for b in bars],
                  *[FadeIn(b[2]) for b in bars]], 1.2), ([FadeIn(hm, shift=UP * 0.1)], 0.6))
        self.sq("面试：权重 σ(−margin) 让 DPO 自带难例挖掘",
                ([Indicate(G3, color=OC, scale_factor=1.04)], 0.8))
        self.wipe()

    # ================================================================ 7
    def s7(self):
        self.section("β 管的是：能离参考模型多远", "7")
        i1 = VGroup(T("RLHF 目标里", 26, INK), T("KL 惩罚的系数", 28, KC, weight=BOLD)).arrange(DOWN, buff=0.15).move_to([-3.6, 1.4, 0])
        i2 = VGroup(T("DPO loss 里", 26, INK), T("sigmoid 的温度", 28, OC, weight=BOLD)).arrange(DOWN, buff=0.15).move_to([3.6, 1.4, 0])
        eq = T("是同一个 β", 30, INK, weight=BOLD).move_to([0, 1.4, 0])
        self.sq("β 两个身份：RLHF 里的 KL 系数，loss 里 sigmoid 的温度",
                ([FadeIn(i1), FadeIn(i2)], 0.8), ([FadeIn(eq)], 0.5))
        self.play(FadeOut(VGroup(i1, i2, eq)), run_time=0.4)

        base, scl, bw = -1.25, 2.7, 0.62
        groups = VGroup()
        for gi, b in enumerate(BETAS):
            ps = PSB[b]
            cx = [-4.3, 0.0, 4.3][gi]
            g = VGroup()
            for i in range(4):
                x = cx + (i - 1.5) * 0.78
                ghost = Rectangle(width=bw, height=PREF[i] * scl, stroke_color=XC, stroke_width=2, fill_opacity=0)
                ghost.move_to([x, base + PREF[i] * scl / 2, 0])
                h_ = max(ps[i] * scl, 0.02)
                bar = Rectangle(width=bw, height=h_, stroke_width=0, fill_color=VC, fill_opacity=0.8)
                bar.move_to([x, base + h_ / 2, 0])
                g.add(VGroup(bar, ghost))
            ax = Line([cx - 1.65, base, 0], [cx + 1.65, base, 0], color=INK2, stroke_width=2)
            ttl = T(f"β = {b:g}", 26, OC, weight=BOLD).move_to([cx, 1.75, 0])
            lets = VGroup(*[T(NAMES[i], 22, INK).move_to([cx + (i - 1.5) * 0.78, base - 0.25, 0]) for i in range(4)])
            klt = T(f"B = {ps[1]:.2f}   KL = {kl(ps, PREF):.2f}", 24, INK).move_to([cx, base - 0.7, 0])
            groups.add(VGroup(ax, g, ttl, klt, lets))
        leg = VGroup(MK("实心：π^*", 24, VC), MK("框线：π_ref", 24, XC)).arrange(RIGHT, buff=0.6).move_to([0, 2.55, 0])
        self.sq("同一组奖励：β = 0.25 几乎全押 B，β = 4 几乎就是参考分布",
                ([FadeIn(leg)], 0.4), *[([FadeIn(gp, shift=UP * 0.15)], 0.7) for gp in groups])
        self.sq("β 趋于 0 只剩最高奖励的回答；β 趋于无穷等于没训练",
                ([Indicate(groups[0][1], color=VC, scale_factor=1.05)], 0.6),
                ([Indicate(groups[2][1], color=XC, scale_factor=1.05)], 0.6))
        self.wipe()

        ox, oy, W, H = -5.4, -1.95, 6.8, 4.65
        hx, ymax = 30.0, 5.0
        xa = Line([ox, oy, 0], [ox + W, oy, 0], color=INK2, stroke_width=2)
        ya = Line([ox, oy, 0], [ox, oy + H, 0], color=INK2, stroke_width=2)
        mid = DashedLine([ox + W / 2, oy, 0], [ox + W / 2, oy + H * 0.9, 0], color=LINE, stroke_width=2)

        def P(h, v):
            return np.array([ox + W * (h + hx) / (2 * hx), oy + H * v / ymax, 0])
        ticks = VGroup()
        for h in (-30, -15, 0, 15, 30):
            ticks.add(M(neg(str(h)), size=20, color=INK2).next_to(P(h, 0), DOWN, buff=0.12))
        for v in (1, 2, 3, 4):
            ticks.add(M(str(v), size=20, color=INK2).next_to(P(-hx, v), LEFT, buff=0.12))
        xl = T("对数比差 h", 22, INK).next_to(P(hx, 0), RIGHT, buff=0.3).shift(UP * 0.3)
        yl = T("loss", 22, INK).next_to(P(-hx, ymax), RIGHT, buff=0.15)
        cols = {0.05: KC, 0.15: OC, 0.5: QC}
        curves = VGroup()
        for b, col in cols.items():
            hs = [h for h in np.linspace(-hx, hx, 121) if -np.log(sig(b * h)) <= ymax]
            curves.add(VMobject(stroke_color=col, stroke_width=5).set_points_smoothly([P(h, -np.log(sig(b * h))) for h in hs]))
        lab = VGroup(T("β = 0.05", 26, KC, weight=BOLD), T("β = 0.15（默认）", 26, OC, weight=BOLD),
                     T("β = 0.5", 26, QC, weight=BOLD)).arrange(DOWN, buff=0.75, aligned_edge=LEFT)
        lab.move_to([3.6, 1.0, 0]).align_to([2.6, 0, 0], LEFT)
        self.sq("看 loss：β 越小曲线越平，对数比要拉得更开才饱和",
                ([Create(xa), Create(ya), Create(mid), FadeIn(ticks), FadeIn(xl), FadeIn(yl)], 0.7),
                ([Create(curves[0]), FadeIn(lab[0])], 0.8), ([Create(curves[1]), FadeIn(lab[1])], 0.7),
                ([Create(curves[2]), FadeIn(lab[2])], 0.7))
        vl = DashedLine(P(10, 0), P(10, 4.6), color=INK, stroke_width=2)
        vlt = T("h = 10", 22, INK).next_to(P(10, 4.6), UP, buff=0.08)
        dots = VGroup(*[Dot(P(10, -np.log(sig(b * 10))), radius=0.09, color=col) for b, col in cols.items()])
        nums = VGroup(*[T(f"h = 10 时 loss {-np.log(sig(b * 10)):.3f}", 24, INK).next_to(lab[i], DOWN, buff=0.12).align_to(lab[i], LEFT)
                        for i, b in enumerate(cols)])
        self.sq("同样 h = 10：β = 0.05 时 loss 0.474，0.15 时 0.201，0.5 时 0.007",
                ([Create(vl), FadeIn(vlt)], 0.5), ([FadeIn(dots), LaggedStart(*[FadeIn(n) for n in nums], lag_ratio=0.3)], 1.0),
                extra=0.5)
        self.wipe()

        my = myth("β 就是个学习率", "学习率管每一步走多远；β 管最终能离参考模型多远",
                  "β 改的是最优解本身，学习率只改走到那里的速度").move_to([0, 0.7, 0])
        self.sq("常见误解：β 是学习率。β 定最优解离参考多远，学习率只定步子大小",
                ([FadeIn(my, shift=UP * 0.15)], 0.8), extra=1.0)
        il = T("面试：β 大更保守、β 小更激进，常用 0.1～0.5", 28, OC, weight=BOLD).move_to([0, -1.6, 0])
        self.sq("面试：β 大更保守、β 小更激进，常用 0.1～0.5",
                ([FadeIn(il)], 0.6))
        self.wipe()

    # ================================================================ 8
    def s8(self):
        self.section("数据与失败模式：实验里看到的", "8")
        st = VGroup(T("SFT 模型做加法", 28, INK, weight=BOLD), T("严格正确率 66%", 28, OC, weight=BOLD),
                    T(f"100 题错 {N_WRONG} 题", 28, RED, weight=BOLD)).arrange(RIGHT, buff=0.8).move_to([0, 2.4, 0])

        lc = VGroup(T("离线 rejected：人造的错", 26, QC, weight=BOLD),
                    T("0+0等于多少？", 24, INK), M("→ 0+0=2", 28, KC), T("只把结果改错 1～2", 24, INK)
                    ).arrange(DOWN, buff=0.22).move_to([-3.3, 0.3, 0])
        rc = VGroup(T("模型自己真实的错", 26, VC, weight=BOLD),
                    T("0+1等于多少？", 24, INK), M("→ 0+0=0", 28, KC), T(f"{N_WRONG} 题里 {N_COPY} 题连抄题都错", 24, INK)
                    ).arrange(DOWN, buff=0.22).move_to([3.3, 0.3, 0])
        fl = SurroundingRectangle(lc, color=QC, buff=0.3, corner_radius=0.12)
        fr = SurroundingRectangle(rc, color=VC, buff=0.3, corner_radius=0.12)
        self.sq("SFT 模型做加法 66%；离线偏好对的 rejected 只把结果改错 1～2",
                ([FadeIn(st)], 0.7), ([FadeIn(lc), Create(fl)], 0.8))
        self.sq("可模型真实的错多是抄错题：34 道错题里 18 道等号左边就错",
                ([FadeIn(rc), Create(fr)], 0.8))
        self.wipe()

        base, scl, bw = -1.45, 0.037, 1.2
        xs = [-5.45 + i * 1.557 for i in range(8)]
        bars = VGroup()
        for i, (nm, v, col) in enumerate(ACC):
            h_ = max(v * scl, 0.04)
            r = Rectangle(width=bw, height=h_, stroke_width=0, fill_color=col, fill_opacity=0.85)
            r.move_to([xs[i], base + h_ / 2, 0])
            vt = M(f"{v}%", 24, INK).next_to(r, UP, buff=0.1)
            lb = VGroup(*[T(s, 22, INK) for s in nm.split("\n")]).arrange(DOWN, buff=0.05)
            fit(lb, 1.5)
            lb.next_to([xs[i], base, 0], DOWN, buff=0.15)
            bars.add(VGroup(r, vt, lb))
        ax = Line([-6.3, base, 0], [6.3, base, 0], color=INK2, stroke_width=2)
        ttl = T("加法题严格正确率", 26, INK, weight=BOLD).move_to([0, 2.6, 0])
        self.sq("离线 DPO 只从 66% 到 68%；拿模型自己的错当 rejected，到 84%",
                ([Create(ax), FadeIn(ttl), FadeIn(bars[0])], 0.6), ([FadeIn(bars[1])], 0.5),
                ([FadeIn(bars[2])], 0.6), ([Indicate(bars[2][0], color=VC, scale_factor=1.05)], 0.6))
        self.sq("学习率一大就崩：离线 1e-5 降到 52%，on-policy 3e-6 33%、1e-5 仅 2%",
                ([LaggedStart(*[FadeIn(b) for b in bars[3:6]], lag_ratio=0.35)], 1.2))
        self.sq("加 chosen 的 SFT 项，1e-5 仍有 79%；直接继续 SFT 有 88%",
                ([FadeIn(bars[6])], 0.6), ([FadeIn(bars[7])], 0.6))
        self.sq("加法有标准答案，SFT 最直接；DPO 的主场是只有好坏判断的任务",
                ([Indicate(bars[7][0], color=PURPLE, scale_factor=1.05)], 0.7))
        self.wipe()

        hdr = ["问题", "SFT", "DPO 1e-6", "DPO 1e-5"]
        rows = [("3+4等于多少？", "3+4=7", "3+4=7", "4+4=7"), ("0+1等于多少？", "0+0=0", "0+0=1", "1+1=2"),
                ("请计算5加2", "5+2=7", "5+2=7", "6+1=6")]
        X = [-3.9, -0.9, 1.75, 4.4]
        hrow = VGroup(*[T(h_, 26, [INK, XC, VC, RED][i], weight=BOLD).move_to([X[i], 1.9, 0]) for i, h_ in enumerate(hdr)])
        body = VGroup()
        for j, rw in enumerate(rows):
            y = 1.05 - j * 0.8
            body.add(VGroup(*[(T(s, 26, INK) if i == 0 else M(s, 28, RED if i == 3 else INK)).move_to([X[i], y, 0])
                              for i, s in enumerate(rw)]))
        self.sq("学崩的模型：问 3+4 答 4+4=7，问 0+1 答 1+1=2",
                ([FadeIn(hrow)], 0.5), ([LaggedStart(*[FadeIn(b) for b in body], lag_ratio=0.3)], 1.0))
        self.wipe()

        top, bot = 1.8, -1.45
        lo, hi = -18.0, 0.0

        def Y(v):
            return bot + (v - lo) / (hi - lo) * (top - bot)
        cols_x = [-3.4, 2.0]
        titles = ["正常训练", "学习率太大"]
        targets = [(POL_C, POL_R, H_OK, LOSS), (BAD_C, BAD_R, H_BAD, LOSS_BAD)]
        objs = VGroup()
        anims, labs2 = [], []
        for k, cx in enumerate(cols_x):
            ax = Line([cx, Y(hi), 0], [cx, Y(lo), 0], color=INK2, stroke_width=2)
            tk = VGroup(*[M(neg(str(v)), size=20, color=INK2).next_to([cx, Y(v), 0], LEFT, buff=0.3) for v in (0, -6, -12, -18)])
            tt = T(titles[k], 26, OC, weight=BOLD).next_to(ax, UP, buff=0.3)
            dc = Dot([cx, Y(REF_C), 0], radius=0.13, color=VC)
            dr = Dot([cx, Y(REF_R), 0], radius=0.13, color=KC)
            lc_ = T(neg(f"chosen {REF_C:.2f}"), 24, VC).next_to(dc, RIGHT, buff=0.2).shift(UP * 0.18)
            lr_ = T(neg(f"rejected {REF_R:.2f}"), 24, KC).next_to(dr, RIGHT, buff=0.2).shift(DOWN * 0.18)
            objs.add(VGroup(ax, tk, tt, dc, dr, lc_, lr_))
            c1, r1, h, l = targets[k]
            nlc = T(neg(f"chosen {c1:.2f}"), 24, VC).next_to([cx, Y(c1), 0], RIGHT, buff=0.33).shift(UP * 0.18)
            nlr = T(neg(f"rejected {r1:.2f}"), 24, KC).next_to([cx, Y(r1), 0], RIGHT, buff=0.33).shift(DOWN * 0.18)
            anims += [dc.animate.move_to([cx, Y(c1), 0]), dr.animate.move_to([cx, Y(r1), 0]),
                      Transform(lc_, nlc), Transform(lr_, nlr)]
            lb2 = T(f"差值 {h:.2f}，loss {l:.3f}", 24, INK)
            labs2.append(lb2.move_to([cx + 0.6 + lb2.width / 2, Y(-8.3), 0]))
        yl = MK("log π_θ(y)", 24, INK).move_to([-5.6, 2.3, 0])
        self.sq("原因：loss 只看差值，两个 log 概率一起掉，rejected 掉得多就行",
                ([FadeIn(objs), FadeIn(yl)], 0.8), (anims, 1.8), ([FadeIn(labs2[0]), FadeIn(labs2[1])], 0.6))
        warn = T("两边 loss 几乎一样，可右边 chosen 从 −0.71 掉到了 −5.71", 26, RED).move_to([0, -2.05, 0])
        self.sq("两边差值都约 10、loss 都约 0.20，可右边 chosen 被压掉了",
                ([FadeIn(warn), Indicate(objs[1][3], color=RED, scale_factor=1.6)], 1.0))
        self.wipe()

        mons = VGroup(
            T("① chosen 的 log 概率 / 隐式奖励：不该一路往下掉", 28, VC),
            T("② rejected 的隐式奖励：不该无底线地往下压", 28, KC),
            T("③ 定期评测生成，多存几个 checkpoint 挑最好的", 28, OC),
        ).arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to([0, 0.95, 0])
        mt = T("训练时该盯的", 28, INK, weight=BOLD).next_to(mons, UP, buff=0.35)
        self.sq("要盯：chosen 的 log 概率、rejected 别无底线下压、定期评测、多存 checkpoint",
                ([FadeIn(mt)], 0.4), ([LaggedStart(*[FadeIn(m, shift=RIGHT * 0.15) for m in mons], lag_ratio=0.4)], 1.4))
        fixes = T("对策：学习率要很小（官方默认 4e-8），加 SFT 项，用 on-policy 数据", 26, OC, weight=BOLD).move_to([0, -1.2, 0])
        fit(fixes, 12.6)
        self.sq("对策：学习率要小（官方 4e-8）、加 SFT 项、偏好对用模型自己的回答",
                ([FadeIn(fixes)], 0.6))
        self.wipe()

        my = myth("loss 降了，输出就变好了", "3e-6 和 1e-5 的 loss 降得更快、reward accuracy 更早到 1，",
                  "正确率却掉到 33% 和 2%：效果一定要看生成结果").move_to([0, 1.0, 0])
        self.sq("常见误解：loss 降了输出就变好。大学习率 loss 降更快，正确率却崩了",
                ([FadeIn(my, shift=UP * 0.15)], 0.8), extra=1.0)
        iv = VGroup(T("面试：DPO 和 PPO 比", 26, OC, weight=BOLD),
                    T("优点：不训奖励模型、不采样，稳定，只要两个模型", 26, INK),
                    T("缺点：受偏好数据分布限制，容易把 chosen 一起压坏", 26, INK)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        iv.move_to([0, -1.3, 0])
        self.sq("面试：DPO 省掉奖励模型和采样，但受数据分布限制，易把 chosen 压坏",
                ([FadeIn(iv, shift=UP * 0.1)], 0.8), extra=1.0)
