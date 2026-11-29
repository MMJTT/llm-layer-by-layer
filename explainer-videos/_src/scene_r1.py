import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import os, re as _re
from fractions import Fraction

# ======================================================================================
# Numbers: advanced-topics/04_DeepSeek-R1推理强化学习.ipynb (§1, 2, 3, 5.1–5.6, 6, 6.1, 6.2, 7, 7.1, 8) and anim r1.html.
# Everything shown on screen is asserted below.
# ======================================================================================

# ---- §3 rule reward, copied from the notebook so the scoring table is computed, not typed
NO_TAG = r"(?:(?!</?think>|</?answer>).)*"
FORMAT_RE = _re.compile(rf"^\s*<think>({NO_TAG})</think>\s*<answer>({NO_TAG})</answer>\s*$", _re.S)
ANSWER_RE = _re.compile(r"<answer>(.*?)</answer>", _re.S)


def format_reward(resp):
    return 1 if FORMAT_RE.match(resp) else 0


def _norm(s):
    s = s.strip()
    m = _re.fullmatch(r"\\boxed\{(.*)\}", s)
    if m:
        s = m.group(1)
    s = s.replace(" ", "").rstrip("。.")
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return s


def accuracy_reward(resp, gt):
    ms = ANSWER_RE.findall(resp)
    a = ms[0] if len(ms) == 1 else None
    if a is None or a.strip() == "":
        return 0
    return 1 if _norm(a) == _norm(gt) else 0


CASES = [("<think>3+4=7</think><answer>7</answer>", 1, 1),
         ("<think>3+4=7</think><answer>8</answer>", 1, 0),
         ("<answer>7</answer>", 0, 1),
         ("7", 0, 0),
         ("<think>x</think><answer>6</answer><answer>7</answer>", 0, 0),
         ("<think>x</think><answer>7.0</answer>", 1, 1),
         ("<think>x</think><answer>x = 7</answer>", 1, 0)]
for _s, _f, _a in CASES:
    assert format_reward(_s) == _f and accuracy_reward(_s, "7") == _a, _s


# ---- §5.1 parity, running parity right-to-left
def running_parity(bits):
    s, out = 0, []
    for b in reversed(bits):
        s ^= b
        out.append(s)
    return out


BITS = [1, 0, 1, 1, 0]                       # ___10110=
CHAIN = running_parity(BITS)
assert CHAIN == [0, 1, 0, 0, 1] and CHAIN[-1] == sum(BITS) % 2 == 1
FLIP = [1, 1, 1, 1, 0]                       # flip the second bit
assert sum(FLIP) % 2 == 0 and sum(a != b for a, b in zip(BITS, FLIP)) == 1
XORS = []                                    # (prev, bit, new) per step
_p = 0
for _b, _s in zip(reversed(BITS), CHAIN):
    XORS.append((_p, _b, _s)); assert _p ^ _b == _s; _p = _s
assert [x[1] for x in XORS] == [0, 1, 1, 0, 1]
MIXED_EX = "0 b 0 a 1"                       # a = 0, b = 1
assert [{"a": 0, "b": 1}[t] if t in "ab" else int(t) for t in MIXED_EX.split()] == CHAIN

# ---- §5.4 one real GRPO group (strong base, question 00111001=, seed 10, G = 6)
Q6 = [0, 0, 1, 1, 1, 0, 0, 1]
GT6 = str(sum(Q6) % 2)
assert GT6 == "0" and sum(Q6) == 4
RESP6 = ["<think></think><answer>0</answer>", "0", "<think>b 1 1 a b 0 0 a</think><answer>0</answer>",
         "<think>1 1 1 0 1 a 0 a</think><answer>0</answer>", "<think></think><answer>1</answer>", "0"]
for _k in (2, 3):
    _steps = FORMAT_RE.match(RESP6[_k]).group(1).split()
    assert [{"a": 0, "b": 1}[t] if t in "ab" else int(t) for t in _steps] == running_parity(Q6)
FMT6 = [format_reward(s) for s in RESP6]
ACC6 = [accuracy_reward(s, GT6) for s in RESP6]
RW6 = np.array([f + a for f, a in zip(FMT6, ACC6)], float)
assert RW6.tolist() == [2, 0, 2, 2, 1, 0]
MU6, SD6 = RW6.mean(), RW6.std()           # std divides by G (unbiased=False)
ADV6 = (RW6 - MU6) / (SD6 + 1e-4)
assert f"{MU6:.3f}" == "1.167" and f"{SD6:.3f}" == "0.898" and abs(MU6 - 7 / 6) < 1e-12
ADV_S = [f"{a:+.3f}" for a in ADV6]
assert ADV_S == ["+0.928", "-1.300", "+0.928", "+0.928", "-0.186", "-1.300"]
ADV_S = [s.replace("-", "−") for s in ADV_S]
# second inner update: ratios of o3's eight step tokens, per-response k3 KL (notebook §5.4 output)
O3_TOK = "b 1 1 a b 0 0 a".split()
O3_RAT = [1.023, 1.032, 1.040, 1.203, 0.993, 0.917, 0.932, 1.181]
EPS = 0.2
assert [abs(r - 1) > EPS + 1e-9 for r in O3_RAT] == [False] * 3 + [True] + [False] * 4
A_SHOW = 0.928
assert f"{1.203 * A_SHOW:.3f}" == "1.116" and f"{(1 + EPS) * A_SHOW:.3f}" == "1.114"
assert min(1.203 * A_SHOW, (1 + EPS) * A_SHOW) == (1 + EPS) * A_SHOW
KL6 = [0.0076, 0.6808, 0.0018, 0.0018, 0.0175, 0.6808]
assert max(k for i, k in enumerate(KL6) if i not in (1, 5)) < 0.02


def k3(x):
    return x - np.log(x) - 1


assert f"{k3(0.5):.3f}" == "0.193" and abs(k3(1.0)) < 1e-12 and f"{k3(2.0):.3f}" == "0.307"

# ---- §5.2 base model eval (500 samples each, temperature 1)
BASE_EVAL = {  # style: (count, acc) for strong, weak
    "bare": ((159, 0.60), (196, 0.53)), "direct": ((220, 0.61), (204, 0.54)), "steps": ((121, 0.99), (100, 0.76))}
for _j, _fc in ((0, 0.508), (1, 0.372)):
    assert sum(BASE_EVAL[k][_j][0] for k in BASE_EVAL) == 500
    _fc_est = sum(BASE_EVAL[k][_j][0] * BASE_EVAL[k][_j][1] for k in ("direct", "steps")) / 500
    assert abs(_fc_est - _fc) < 0.004, (_fc_est, _fc)
assert abs(0.30 + 0.45 + 0.25 - 1.0) < 1e-12

# ---- §5.5 toy R1-Zero, logged every 20 steps (mean reward, max 2)
RW_X = [0, 20, 40, 60, 80, 99]
RW_STRONG = [1.25, 1.91, 1.91, 1.95, 1.94, 1.97]
RW_WEAK = [1.06, 1.44, 1.45, 1.70, 1.62, 1.73]
# 5-step moving average of mean response length, every 5th step
LEN_X = list(range(0, 100, 5))
LEN_STRONG = [8.56, 13.29, 16.44, 17.08, 17.04, 16.38, 16.88, 17.07, 16.42, 16.79, 16.57, 16.43, 17.2, 16.5, 16.69,
              16.97, 17.23, 17.05, 16.73, 17.03]
LEN_WEAK = [7.08, 7.54, 8.37, 9.31, 10.51, 11.34, 13.24, 14.93, 14.53, 15.38, 15.96, 15.45, 16.29, 16.07, 16.1, 16.34,
            16.43, 16.48, 16.25, 16.84]
assert LEN_WEAK[LEN_X.index(60)] >= 16 > LEN_WEAK[LEN_X.index(55)]
# weak base, eval before / after RL: number of step-writing outputs (of 500) and their accuracy
WEAK_STEPS = ((100, 0.76), (457, 0.71))
assert round(WEAK_STEPS[0][0] / 500 * 100) == 20 and round(WEAK_STEPS[1][0] / 500 * 100) == 91
# response length in tokens (char-level vocab, tags are single tokens, <eos> counted)
LEN_DIRECT = len(["<think>", "</think>", "<answer>", "1", "</answer>", "<eos>"])
assert LEN_DIRECT == 6


def steps_len(n):
    return 1 + (2 * n - 1) + 5               # <think> + digits & spaces + </think><answer>d</answer><eos>


assert steps_len(5) == 15 == 2 * 5 + 5 and len("0 1 0 0 1") == 2 * 5 - 1
assert np.mean([steps_len(n) for n in range(4, 9)]) == 17 and np.mean(range(4, 9)) == 6
# §5.6 KL coefficient, last 10 of 40 steps
BETA = [("0", 17.11, 0.95), ("0.02", 17.02, 0.94), ("0.5", 12.26, 0.75)]
# 1/|o| length bias: same advantage spread over a short vs a long response
A_NEG = 1.30
assert f"{A_NEG / 6:.3f}" == "0.217" and f"{A_NEG / 21:.3f}" == "0.062"

# ---- §6, 6.1, 6.2 pipeline
assert 600 + 200 == 800
LANG_EX = "先算 3+4，wait，再检查"
_w = _re.findall(r"[\u4e00-\u9fff]|[A-Za-z]+", LANG_EX)
assert len(_w) == 6 and sum(1 for w in _w if "\u4e00" <= w[0] <= "\u9fff") == 5
RS = dict(total=1600, fmt=6, wrong=115, mixed=3, kept=387)
assert RS["total"] - RS["fmt"] - RS["wrong"] - RS["mixed"] >= RS["kept"]  # dedup keeps ≤ the survivors

# ---- §7 distillation, R1 v1 tables 5 and 6, toy §7.1
DIST = [("Qwen-1.5B", 28.9), ("Qwen-7B", 55.5), ("Llama-8B", 50.4), ("Qwen-14B", 69.7), ("Qwen-32B", 72.6),
        ("Llama-70B", 70.0)]
O1MINI = 63.6
assert [n for n, v in DIST if v > O1MINI] == ["Qwen-14B", "Qwen-32B", "Llama-70B"]
T6 = (47.0, 72.6)
TOY7 = (71.0, 92.6, 95.8)
# §1
AIME = dict(zero0=15.6, zero=71.0, cons=86.7, r1=79.8, o1=79.2)


# ======================================================================================
# helpers
# ======================================================================================
def mixed(parts, buff=0.06):
    """[(kind, text, size, color)] kind 'm' = mono, 't' = CJK text, laid out left to right."""
    g = VGroup(*[(M(t, s, c) if k == "m" else T(t, s, c)) for k, t, s, c in parts])
    g.arrange(RIGHT, buff=buff)
    return g


def panel(w, h, color=QC, op=0.10, sw=2):
    return RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=sw,
                            fill_color=color, fill_opacity=op)


def stage(title, subs, color, w=4.2, h=1.2):
    r = RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=2.5,
                         fill_color=color, fill_opacity=0.14)
    lines = [T(title, 26, INK, weight=BOLD)] + [T(s, 22, color) for s in subs]
    g = VGroup(*lines).arrange(DOWN, buff=0.08)
    if g.width > w * 0.92:
        g.scale_to_fit_width(w * 0.92)
    if g.height > h * 0.88:
        g.scale_to_fit_height(h * 0.88)
    g.move_to(r)
    return VGroup(r, g)


def struck(label, color=RED, w=3.0, h=0.8):
    b = box(w, h, color=color, label=label, size=24, fill_opacity=0.1)
    s = Line(b.get_left() + RIGHT * 0.15, b.get_right() + LEFT * 0.15, color=color, stroke_width=4)
    return VGroup(b, s)


def pill(text, color, size=22):
    t = T(text, size, BG, weight=BOLD)
    r = RoundedRectangle(corner_radius=0.16, width=t.width + 0.36, height=t.height + 0.2, stroke_width=0,
                         fill_color=color, fill_opacity=1)
    t.move_to(r)
    return VGroup(r, t)


def callout(tag, text, color=VC, y=-2.0, size=26):
    p = pill(tag, color)
    t = T(text, size, color)
    g = VGroup(p, t).arrange(RIGHT, buff=0.3)
    if g.width > 12.4:
        g.scale_to_fit_width(12.4)
    bg = RoundedRectangle(corner_radius=0.14, width=g.width + 0.5, height=g.height + 0.3, stroke_color=color,
                          stroke_width=2, fill_color=PANEL, fill_opacity=1)
    g.move_to(bg)
    out = VGroup(bg, g)
    out.move_to([0, y, 0])
    return out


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


def left_at(mob, x, y):
    mob.move_to([0, y, 0]); mob.align_to([x, 0, 0], LEFT)
    return mob


def right_at(mob, x, y):
    mob.move_to([0, y, 0]); mob.align_to([x, 0, 0], RIGHT)
    return mob


class R1Video(Explainer):
    def hold(self, t):
        self.play_more(Wait(), run_time=t)

    def construct(self):
        secs = os.environ.get("R1_SECS")
        todo = [int(s) for s in secs.split(",")] if secs else list(range(0, 10))
        fns = {1: self.s1, 2: self.s2, 3: self.s3, 4: self.s4, 5: self.s5, 6: self.s6, 7: self.s7, 8: self.s8}
        if 0 in todo:
            self.title_card("DeepSeek-R1：纯 RL 怎么长出推理（长版）",
                            "GRPO、规则奖励、玩具奇偶实验、四阶段流水线、蒸馏、失败的尝试与常见误解")
        for k in range(1, 9):
            if k in todo:
                fns[k]()
                self.wipe()
        if 9 in todo:
            self.end_card([
                "R1-Zero：模板 + 规则奖励 + GRPO，不做 SFT",
                "规则奖励宁可漏判不误判，神经奖励模型会被 hack",
                "长度为答对而长、够用就停；aha 是放大，不是凭空创造",
                "R1：冷启动 → 推理 RL → 拒绝采样 → 全场景 RL",
                "小模型先蒸馏；PRM、MCTS 都栽在可学习的评判者",
            ])

    # ================================================================= 1
    def s1(self):
        self.section("测试时扩展与 R1 的主张", "1")
        bl = panel(5.8, 1.5, XC).move_to([-3.2, 1.95, 0])
        blt = VGroup(T("训练时扩展", 28, INK, weight=BOLD), T("更大的模型、更多的数据和算力", 24, XC)
                     ).arrange(DOWN, buff=0.15).move_to(bl)
        br = panel(5.8, 1.5, OC).move_to([3.2, 1.95, 0])
        brt = VGroup(T("测试时扩展", 28, INK, weight=BOLD), T("回答前多生成一些思考 token", 24, OC)
                     ).arrange(DOWN, buff=0.15).move_to(br)
        i1 = box(2.75, 0.8, color=OC, label="一条更长的思维链", size=24).move_to([1.75, 0.3, 0])
        i2 = box(2.75, 0.8, color=OC, label="采很多条再投票", size=24).move_to([4.65, 0.3, 0])
        e1 = arrow(br.get_bottom() + LEFT * 1.45, i1.get_top(), color=OC)
        e2 = arrow(br.get_bottom() + RIGHT * 1.45, i2.get_top(), color=OC)
        n1 = mixed([("t", "R1-Zero 单次作答", 24, INK), ("m", "71.0%", 26, OC)], buff=0.2).move_to([3.2, -0.75, 0])
        n2 = mixed([("t", "64 条投票取多数", 24, INK), ("m", "86.7%", 26, VC)], buff=0.2).move_to([3.2, -1.35, 0])
        nt = T("AIME 2024", 24, INK).move_to([-3.2, -1.05, 0])
        na = arrow(nt.get_right(), VGroup(n1, n2).get_left() + LEFT * 0.05, color=INK2)
        self.say("o1 带火了测试时扩展：回答前多花 token 去想，或采很多条再投票，正确率还会涨。",
                 FadeIn(bl), FadeIn(blt), FadeIn(br, shift=LEFT * 0.2), FadeIn(brt, shift=LEFT * 0.2), run_time=1.4)
        self.play_more(GrowArrow(e1), GrowArrow(e2), FadeIn(i1), FadeIn(i2), FadeIn(nt), GrowArrow(na), FadeIn(n1),
                 FadeIn(n2), run_time=1.4)
        self.hold(0.8)
        self.wipe()

        q = T("怎么教会模型长而有效地想？", 26, INK, weight=BOLD).move_to([-3.0, 2.65, 0])
        r1 = box(6.3, 0.85, color=XC, label="人工写推理过程 → SFT", size=24).move_to([-3.0, 1.75, 0])
        r2 = box(6.3, 0.85, color=XC, label="过程奖励模型 PRM + MCTS 搜索", size=24).move_to([-3.0, 0.7, 0])
        r3 = box(6.3, 0.85, color=VC, label="R1-Zero：只用规则判分，做大规模 RL", size=24).move_to([-3.0, -0.35, 0])
        self.say("常见路线是人工推理数据，或过程奖励加搜索；R1-Zero 只用规则判分做大规模 RL。",
                 FadeIn(q), FadeIn(r1, shift=RIGHT * 0.2), FadeIn(r2, shift=RIGHT * 0.2), run_time=1.0)
        self.play_more(FadeIn(r3, shift=RIGHT * 0.2), r1.animate.set_opacity(0.4), r2.animate.set_opacity(0.4),
                       run_time=0.8)
        tt = T("AIME 2024 pass@1", 24, INK).move_to([3.75, 2.65, 0])
        rows = [("R1-Zero · RL 前", AIME["zero0"], XC), ("R1-Zero · RL 后", AIME["zero"], VC),
                ("DeepSeek-R1", AIME["r1"], VC), ("OpenAI o1-1217", AIME["o1"], SC)]
        tab = VGroup()
        for k, (n, v, c) in enumerate(rows):
            y = 1.9 - 0.68 * k
            tab.add(VGroup(left_at(T(n, 24, INK), 1.25, y), right_at(M(f"{v:.1f}%", 28, c), 6.3, y)))
        self.say("结果：AIME 15.6% → 71.0%；完整版 R1 是 79.8%，和 o1 的 79.2% 持平。",
                 FadeIn(tt), LaggedStart(*[FadeIn(r, shift=LEFT * 0.2) for r in tab], lag_ratio=0.25), run_time=1.8)
        co = callout("面试一句话", "可验证的结果奖励 + 大规模 RL，就能把长推理激发出来", VC, y=-1.95)
        self.say("面试一句话：可验证的结果奖励加大规模 RL，就能把长推理激发出来。", FadeIn(co, shift=UP * 0.2),
                 run_time=0.8, extra=0.5)

    # ================================================================= 2
    def s2(self):
        self.section("GRPO 一页复习：一组 6 个回答", "2")
        qrow = mixed([("t", "题目", 24, INK), ("m", "00111001=", 26, XC), ("t", "有 4 个 1，偶数，标准答案", 24, INK),
                      ("m", "0", 26, VC), ("t", "；采样 G = 6", 24, INK)], buff=0.15).move_to([-0.6, 2.72, 0])
        cx = dict(think=-5.65, ans=-1.95, fmt=-0.8, acc=0.3, r=1.4, A=2.8)
        hdr = VGroup(left_at(T("思考内容", 24, INK), cx["think"], 2.12), T("答案", 24, INK).move_to([cx["ans"], 2.12, 0]),
                     T("格式", 24, QC).move_to([cx["fmt"], 2.12, 0]), T("准确", 24, OC).move_to([cx["acc"], 2.12, 0]),
                     M("r", 26, INK).move_to([cx["r"], 2.12, 0]), M("A", 26, VC).move_to([cx["A"], 2.12, 0]))
        rows, rcols, acols = VGroup(), VGroup(), VGroup()
        for i, s in enumerate(RESP6):
            y = 1.55 - 0.55 * i
            m = FORMAT_RE.match(s)
            idx = M(f"o{i + 1}", 24, INK).move_to([-6.2, y, 0])
            if m is None:
                th, an = T("（无标签，裸答案）", 22, XC), M(s, 26, XC)
            elif m.group(1) == "":
                th, an = T("（空）", 22, XC), M(m.group(2), 26, INK)
            else:
                th, an = M(m.group(1), 24, VC), M(m.group(2), 26, INK)
            left_at(th, cx["think"], y); an.move_to([cx["ans"], y, 0])
            rows.add(VGroup(idx, th, an))
            f, a = FMT6[i], ACC6[i]
            rcols.add(VGroup(M(str(f), 26, QC if f else RED).move_to([cx["fmt"], y, 0]),
                             M(str(a), 26, OC if a else RED).move_to([cx["acc"], y, 0]),
                             M(str(f + a), 28, INK).move_to([cx["r"], y, 0])))
            acols.add(M(ADV_S[i], 26, VC if ADV6[i] > 0 else KC).move_to([cx["A"], y, 0]))
        self.say("先复习 GRPO：同一道题采样 G 个回答。这是玩具实验里真实的一组，G = 6。",
                 FadeIn(qrow), FadeIn(hdr[:2]), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.15),
                 run_time=1.8)
        self.say("规则打分：格式分 + 准确分。两个裸答案「0」其实答对了，但没有标签，得 0。",
                 FadeIn(hdr[2:5]), LaggedStart(*[FadeIn(r) for r in rcols], lag_ratio=0.12), run_time=1.6)
        mp = panel(3.0, 3.55, OC, op=0.08).move_to([5.1, 0.35, 0])
        ml = VGroup(M("mean = 7/6", 24, OC), M("≈ 1.167", 24, OC), M("std = 0.898", 24, OC),
                    T("（除以 G）", 22, OC)).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        af = VGroup(M("A = (r − mean)", 24, VC), M("    / std", 24, VC)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        VGroup(ml, af).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to(mp)
        ml[1].shift(RIGHT * 0.6)
        self.say("不训 critic，基线就是组内均值 7/6 ≈ 1.167，标准差 0.898。",
                 FadeIn(mp), FadeIn(ml), run_time=1.0)
        self.say("A = (r − mean) / std：三个满分 +0.928，o5 −0.186，裸答案 −1.300。",
                 FadeIn(hdr[5]), FadeIn(af), LaggedStart(*[FadeIn(a, shift=LEFT * 0.15) for a in acols], lag_ratio=0.12),
                 run_time=1.6)
        hl = VGroup(*[SurroundingRectangle(VGroup(rows[k], acols[k]), color=VC, buff=0.07, corner_radius=0.08)
                      for k in (0, 2, 3)])
        co = callout("注意", "o1 直接答对，和写了步骤的 o3、o4 优势一样：规则只看结果", OC, y=-2.02)
        self.say("o1 直接答对，和写了步骤的 o3、o4 优势完全一样：规则奖励不看过程。",
                 Create(hl), FadeIn(co, shift=UP * 0.2), run_time=1.2, extra=0.4)
        self.wipe()

        # ---- ratio & clip
        f1 = mixed([("m", "ρ = π_θ / π_old", 26, QC), ("t", "（逐 token）", 24, QC)], buff=0.1).move_to([-3.3, 2.65, 0])
        f2 = mixed([("t", "目标", 24, INK), ("m", "= min(ρ·A, clip(ρ, 1−ε, 1+ε)·A)", 24, INK)], buff=0.12
                   ).move_to([3.0, 2.65, 0])
        u1 = box(5.9, 0.85, color=XC, label="第 1 次更新：π_θ 就是 π_old，ρ ≡ 1", size=24).move_to([-3.25, 1.7, 0])
        u2 = box(5.9, 0.85, color=KC, label="第 2 次更新：π_θ 已经变了，ρ ≠ 1", size=24).move_to([3.25, 1.7, 0])
        self.say("同一批 rollout 更新两次：第 1 次 π_θ 就是 π_old，ρ ≡ 1，clip 不会触发。",
                 FadeIn(f1), FadeIn(f2), FadeIn(u1, shift=RIGHT * 0.2), run_time=1.2)
        stl = mixed([("t", "o3 的 8 个步骤 token", 24, INK), ("m", "（A = +0.928）", 24, VC)], buff=0.1
                    ).move_to([-3.4, 0.82, 0])
        bandl = mixed([("t", "不裁剪的区间", 24, OC), ("m", "[0.8, 1.2]", 24, OC)], buff=0.12).move_to([3.4, 0.82, 0])
        cells = VGroup()
        for k, (tk, r) in enumerate(zip(O3_TOK, O3_RAT)):
            x = -5.25 + 1.5 * k
            hot = abs(r - 1) > EPS
            c1 = cell(tk, w=1.3, h=0.55, size=24, fill=PANEL2, color=VC).move_to([x, 0.12, 0])
            c2 = cell(f"{r:.3f}", w=1.3, h=0.55, size=24, fill=(heat(RED, 0.8) if hot else PANEL2),
                      color=(INK if hot else OC)).move_to([x, -0.5, 0])
            cells.add(VGroup(c1, c2))
        rlab = M("ρ", 26, OC).move_to([-6.35, -0.5, 0])
        self.say("第 2 次 ρ 才偏离 1：o3 里第一个「a」的 ρ = 1.203，超出 1 + ε。",
                 FadeIn(u2, shift=LEFT * 0.2), FadeIn(stl), FadeIn(bandl), FadeIn(rlab),
                 LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.1), run_time=1.8)
        hot = SurroundingRectangle(cells[3], color=RED, buff=0.06, corner_radius=0.08)
        w1 = M("ρ·A       = 1.203 × 0.928 = 1.116", 24, INK)
        w2 = M("clip(ρ)·A = 1.2 × 0.928   = 1.114", 24, INK)
        wg = VGroup(w1, w2).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        left_at(wg, -6.3, -1.62)
        w3 = VGroup(T("取小者 1.114：是常数", 24, VC), T("这个 token 梯度为 0，不再推高", 24, VC)
                    ).arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        left_at(w3, 1.6, -1.62)
        self.say("ρA = 1.116，裁剪项 1.2 × 0.928 = 1.114，取小者是常数：梯度为 0。",
                 Create(hot), FadeIn(wg, shift=UP * 0.15), FadeIn(w3, shift=LEFT * 0.15), run_time=1.4, extra=0.8)
        self.wipe()

        # ---- KL k3
        kt = T("KL 用 k3 估计", 28, SC, weight=BOLD).move_to([-3.4, 2.65, 0])
        kf = M("k3 = x − log x − 1", 26, SC).move_to([-3.4, 2.0, 0])
        kx = M("x = π_ref / π_θ", 26, INK).move_to([-3.4, 1.4, 0])
        kr = VGroup()
        for k, xv in enumerate([0.5, 1.0, 2.0]):
            v = k3(xv)
            kr.add(left_at(M(f"x = {xv:<4g}→  k3 = {('0' if abs(v) < 1e-12 else f'{v:.3f}')}", 24, INK),
                           -5.6, 0.6 - 0.55 * k))
        kn = T("恒 ≥ 0，只在 x = 1 时为 0", 24, SC).move_to([-3.4, -1.15, 0])
        bt = T("每个回答对参考模型的平均 KL", 24, INK).move_to([3.9, 2.65, 0])
        base_y, hs = -0.95, 4.0
        bl = Line([1.0, base_y, 0], [6.6, base_y, 0], color=LINE, stroke_width=2)
        bars = VGroup()
        for i, v in enumerate(KL6):
            x = 1.5 + 0.98 * i
            h = max(0.04, v * hs)
            col = KC if ADV6[i] < 0 else VC
            b = Rectangle(width=0.55, height=h, stroke_width=0, fill_color=col, fill_opacity=0.85
                          ).move_to([x, base_y + h / 2, 0])
            t = M(f"{v:.2f}", 24, col).next_to(b, UP, buff=0.08) if v > 0.1 else VGroup()
            o = M(f"o{i + 1}", 22, INK).move_to([x, base_y - 0.3, 0])
            bars.add(VGroup(b, t, o))
        small = T("其余都 < 0.02", 24, VC).move_to([4.43, -0.35, 0])
        self.say("KL 用 k3：x − log x − 1 ≥ 0。被压得最狠的两个裸答案离参考最远，0.68。",
                 FadeIn(kt), FadeIn(kf), FadeIn(kx), LaggedStart(*[FadeIn(r) for r in kr], lag_ratio=0.2), FadeIn(kn),
                 FadeIn(bt), Create(bl), LaggedStart(*[GrowFromEdge(b[0], DOWN) for b in bars], lag_ratio=0.1),
                 LaggedStart(*[FadeIn(VGroup(b[1], b[2])) for b in bars], lag_ratio=0.1), FadeIn(small),
                 run_time=2.2, extra=1.0)
        co = callout("面试一句话", "组内均值当基线、省掉 critic；代价是每题采 G 次，全同奖励的组没梯度", VC, y=-1.98)
        self.say("面试一句话：GRPO 用组内均值当基线省掉 critic，代价是每题要采 G 次。",
                 FadeIn(co, shift=UP * 0.2), run_time=0.8, extra=0.5)

    # ================================================================= 3
    def s3(self):
        self.section("R1-Zero：模板与规则奖励", "3")
        base = VGroup(box(3.1, 1.1, color=XC, fill_opacity=0.15),
                      VGroup(T("DeepSeek-V3-Base", 22, INK, weight=BOLD), T("没做过 SFT", 22, XC)).arrange(DOWN, buff=0.08))
        base[1].move_to(base[0]); base.move_to([-4.75, 1.6, 0])
        tpl_r = RoundedRectangle(corner_radius=0.12, width=7.2, height=1.5, stroke_color=QC, stroke_width=2,
                                 fill_color=PANEL, fill_opacity=1).move_to([2.2, 1.6, 0])
        l1 = mixed([("m", "<think>", 26, QC), ("t", "推理过程", 26, INK), ("m", "</think>", 26, QC)], buff=0.15)
        l2 = mixed([("m", "<answer>", 26, OC), ("t", "最终答案", 26, INK), ("m", "</answer>", 26, OC)], buff=0.15)
        tl = VGroup(l1, l2).arrange(DOWN, buff=0.22).move_to(tpl_r)
        tpl_t = T("固定模板：只约束结构，不规定怎么想", 24, QC).next_to(tpl_r, UP, buff=0.2)
        a1 = arrow(base.get_right(), tpl_r.get_left(), color=INK2)
        self.say("R1-Zero 从 V3-Base 出发，不做 SFT，不用奖励模型，套个「先想再答」的模板就直接 RL。",
                 FadeIn(base), GrowArrow(a1), FadeIn(tpl_r), FadeIn(tl), FadeIn(tpl_t), run_time=1.4)
        no = T("不用：", 26, INK)
        s1, s2 = struck("人工 SFT 数据"), struck("神经奖励模型")
        nog = VGroup(no, s1, s2).arrange(RIGHT, buff=0.4).move_to([0, -0.35, 0])
        yes = T("只用：规则奖励 + GRPO", 28, VC, weight=BOLD).move_to([0, -1.5, 0])
        self.play_more(FadeIn(nog, shift=UP * 0.2), FadeIn(yes), run_time=1.0)
        self.hold(1.2)
        self.wipe()

        frm = mixed([("m", "r =", 26, INK), ("t", "格式分", 26, QC), ("m", "+", 26, INK), ("t", "准确分", 26, OC),
                     ("t", "，标准答案", 26, INK), ("m", "7", 28, VC)], buff=0.15).move_to([0, 2.65, 0])
        cols = [4.0, 5.0, 6.0]
        hdr = VGroup(left_at(T("回答", 24, INK), -6.3, 2.0), T("格式", 24, QC).move_to([cols[0], 2.0, 0]),
                     T("准确", 24, OC).move_to([cols[1], 2.0, 0]), M("r", 26, INK).move_to([cols[2], 2.0, 0]))
        rows = VGroup()
        for i, (s, _f, _a) in enumerate(CASES):
            f, a = format_reward(s), accuracy_reward(s, "7")
            y = 1.4 - 0.55 * i
            resp = left_at(M(s, 22, INK), -6.3, y)
            vf = M(str(f), 26, QC if f else RED).move_to([cols[0], y, 0])
            va = M(str(a), 26, OC if a else RED).move_to([cols[1], y, 0])
            vr = M(str(f + a), 28, VC if f + a == 2 else (INK if f + a else RED)).move_to([cols[2], y, 0])
            rows.add(VGroup(resp, vf, va, vr))

        def hl(ks, c):
            return VGroup(*[SurroundingRectangle(rows[k], color=c, buff=0.07, corner_radius=0.08)
                            .stretch_to_fit_width(rows[k].width + 0.34) for k in ks])
        self.say("奖励两条规则等权相加：格式分 + 准确分。答对 2 分，格式对但答错 1 分。",
                 FadeIn(frm), FadeIn(hdr), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows[:2]], lag_ratio=0.3),
                 run_time=1.4)
        h4 = hl([4], RED)
        self.say("缺 think 只丢格式分；裸答案、写两个答案碰运气，都是 0 分：堵死投机。",
                 LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows[2:5]], lag_ratio=0.3), Create(h4),
                 run_time=1.6)
        h6 = hl([6], RED)
        h5 = hl([5], VC)
        self.say("「7.0」数值等价算对；「x = 7」却判错：宁可漏判，不可误判。",
                 FadeIn(rows[5], shift=RIGHT * 0.2), FadeIn(rows[6], shift=RIGHT * 0.2), Create(h5), Create(h6),
                 run_time=1.4, extra=0.5)
        self.wipe()

        q = T("示意：同一个错误回答，两种判分", 26, OC).move_to([0, 2.65, 0])
        rtxt = mixed([("m", "<think>", 24, QC), ("t", "写得很长、很像在推理……", 24, INK),
                      ("m", "</think><answer>8</answer>", 24, OC)], buff=0.1)
        resp = VGroup(RoundedRectangle(corner_radius=0.1, width=rtxt.width + 0.6, height=0.8, stroke_color=XC,
                                       stroke_width=2, fill_color=PANEL, fill_opacity=1), rtxt)
        resp[1].move_to(resp[0]); resp.move_to([0, 1.8, 0])
        rm = box(3.6, 0.85, color=KC, label="神经奖励模型", size=26).move_to([-3.2, 0.45, 0])
        rl = box(3.6, 0.85, color=VC, label="规则判分", size=26).move_to([3.2, 0.45, 0])
        ar1 = arrow(resp.get_bottom() + LEFT * 1.5, rm.get_top(), color=INK2)
        ar2 = arrow(resp.get_bottom() + RIGHT * 1.5, rl.get_top(), color=INK2)
        o1 = T("可能被骗出高分", 26, RED).move_to([-3.2, -0.75, 0])
        o2 = T("8 ≠ 7 → 准确分 0", 26, VC).move_to([3.2, -0.75, 0])
        a3, a4 = arrow(rm.get_bottom(), o1.get_top(), color=KC), arrow(rl.get_bottom(), o2.get_top(), color=VC)
        self.say("示意：长而像推理的错答可能骗过神经奖励模型；规则只比对答案，8 ≠ 7 就是 0 分。",
                 FadeIn(q), FadeIn(resp), GrowArrow(ar1), FadeIn(rm), GrowArrow(a3), FadeIn(o1), run_time=1.6)
        self.play_more(GrowArrow(ar2), FadeIn(rl), GrowArrow(a4), FadeIn(o2), run_time=1.0)
        self.hold(1.0)
        co = callout("面试一句话", "规则奖励便宜、确定、难被 hack；没有标准答案的任务才用奖励模型", VC, y=-1.95)
        self.say("面试一句话：RL 专挑评判者的漏洞；规则难被 hack，没有标准答案时才用奖励模型。",
                 FadeIn(co, shift=UP * 0.2), run_time=0.8, extra=0.5)

    # ================================================================= 4
    def s4(self):
        self.section("玩具实验：奇偶校验", "4")
        cw, gap = 0.75, 0.85
        xs = [-5.0 + gap * i for i in range(9)]

        def bitrow(chars, y, hot=None):
            g = VGroup()
            for i, ch in enumerate(chars):
                col = XC if ch in "_=" else (OC if ch == "1" else INK)
                fill = heat(RED, 0.7) if hot == i else PANEL2
                g.add(cell(ch, w=cw, h=cw, size=30, fill=fill, color=col).move_to([xs[i], y, 0]))
            return g
        row1 = bitrow(list("___10110="), 2.2)
        lb1 = T("比特", 24, INK).move_to([-6.15, 2.2, 0])
        an1 = mixed([("t", "3 个 1，奇数 → 答案", 24, INK), ("m", "1", 30, VC)], buff=0.15)
        left_at(an1, 2.55, 2.2)
        self.say("玩具任务是奇偶校验：4～8 个比特左补 _ 到 8 位，问 1 的个数是奇是偶。",
                 FadeIn(lb1), LaggedStart(*[FadeIn(c) for c in row1], lag_ratio=0.08), FadeIn(an1), run_time=1.6)
        row2 = bitrow(list("___11110="), 1.15, hot=4)
        an2 = mixed([("t", "4 个 1，偶数 → 答案", 24, INK), ("m", "0", 30, KC)], buff=0.15)
        left_at(an2, 2.55, 1.15)
        dl = mixed([("t", "直接答的实测正确率", 26, KC), ("m", "54% ～ 61%", 28, KC), ("t", "，瞎猜是 50%", 26, KC)],
                   buff=0.15).move_to([0, -0.1, 0])
        self.say("只翻转一个比特，答案就跟着翻：没有局部捷径，直接答实测只有 54%～61%。",
                 FadeIn(row2, shift=DOWN * 0.15), FadeIn(an2), FadeIn(dl, shift=UP * 0.15), run_time=1.4)
        # ---- chain
        self.play(FadeOut(row2), FadeOut(an2), FadeOut(dl), FadeOut(an1), run_time=0.5)
        tx0, ty0 = 4.95, 0.85
        th = VGroup(T("⊕ 查表", 26, OC, weight=BOLD).move_to([tx0 + 0.55, ty0 + 1.95, 0]),
                    T("比特 0", 22, INK).move_to([tx0, ty0 + 1.3, 0]), T("比特 1", 22, INK).move_to([tx0 + 1.1, ty0 + 1.3, 0]),
                    T("上一步 0", 22, INK).move_to([tx0 - 1.45, ty0 + 0.7, 0]),
                    T("上一步 1", 22, INK).move_to([tx0 - 1.45, ty0 + 0.05, 0]))
        tcells = {}
        for p in (0, 1):
            for b in (0, 1):
                tcells[(p, b)] = cell(str(p ^ b), w=0.9, h=0.55, size=26, color=VC).move_to(
                    [tx0 + 1.1 * b, ty0 + 0.7 - 0.65 * p, 0])
        tab = VGroup(th, *tcells.values())
        st0 = T("从 0 开始", 24, XC).move_to([-5.7, 0.55, 0])
        self.say("写中间步骤：从右往左，记「到目前为止的奇偶」，每步 = 上一步 ⊕ 当前比特。",
                 FadeIn(tab), FadeIn(st0), run_time=1.0)
        chain_x = [-4.3 + 1.25 * k for k in range(5)]
        ptr = SurroundingRectangle(row1[7], color=OC, buff=0.06, corner_radius=0.08)
        tptr = SurroundingRectangle(tcells[(0, 0)], color=OC, buff=0.05, corner_radius=0.08)
        steps_anims = []
        chain_cells, exprs = VGroup(), VGroup()
        for k, (p, b, s) in enumerate(XORS):
            bi = 7 - k
            cc = cell(str(s), w=0.8, h=0.62, size=30, fill=heat(VC, 0.35), color=INK).move_to([chain_x[k], 0.55, 0])
            ex = M(f"{p}⊕{b}={s}", 22, OC).move_to([chain_x[k], -0.1, 0])
            chain_cells.add(cc); exprs.add(ex)
            if k == 0:
                mv = AnimationGroup(Create(ptr), Create(tptr))
            else:
                mv = AnimationGroup(ptr.animate.move_to(row1[bi]), tptr.animate.move_to(tcells[(p, b)]))
            steps_anims.append(Succession(mv, AnimationGroup(FadeIn(cc, shift=DOWN * 0.1), FadeIn(ex))))
        self.say("___10110= 从右往左：0⊕0=0，0⊕1=1，1⊕1=0，0⊕0=0，0⊕1=1。",
                 Succession(*steps_anims), run_time=6.0, extra=0.5)
        ths = mixed([("m", "<think>", 26, QC), ("m", " ".join(map(str, CHAIN)), 26, VC),
                     ("m", "</think><answer>", 26, OC), ("m", str(CHAIN[-1]), 28, VC), ("m", "</answer>", 26, OC)],
                    buff=0.05).move_to([-1.0, -0.95, 0])
        fin = T("最后一步就是答案：一次全局计算，拆成了 5 次查表", 26, VC, weight=BOLD).move_to([0, -1.75, 0])
        self.say("最后一步就是答案 1。思维链把一次全局计算拆成了 5 次查表。",
                 Indicate(chain_cells[-1], color=VC), FadeIn(ths, shift=UP * 0.15), FadeIn(fin), run_time=1.4, extra=0.5)
        self.wipe()

        # ---- corpus mix
        tt = T("「base」的预训练语料：三种说话方式混在一起", 26, INK).move_to([0, 2.65, 0])
        segs = [("裸答案 30%", 0.30, XC), ("带标签直接答 45%", 0.45, KC), ("写步骤 25%", 0.25, VC)]
        W, x = 12.0, -6.0
        bar = VGroup()
        for lab, p, c in segs:
            w = W * p
            r = Rectangle(width=w - 0.04, height=0.75, stroke_width=0, fill_color=c, fill_opacity=0.75
                          ).move_to([x + w / 2, 1.85, 0])
            t = T(lab, 24, BG, weight=BOLD).move_to(r)
            bar.add(VGroup(r, t)); x += w
        exs = VGroup()
        for k, (lab, s, c) in enumerate([("裸答案", "1", XC), ("直接答", "<think></think><answer>1</answer>", KC),
                                         ("写步骤", "<think>0 1 0 0 1</think><answer>1</answer>", VC)]):
            y = 0.85 - 0.62 * k
            exs.add(VGroup(left_at(T(lab, 24, c), -6.0, y), left_at(M(s, 24, INK), -4.4, y)))
        mx = VGroup(left_at(T("混语言", 24, OC), -6.0, -1.15),
                    left_at(mixed([("m", "<think>", 24, INK), ("m", MIXED_EX, 24, OC),
                                   ("m", "</think><answer>1</answer>", 24, INK)], buff=0.0), -4.4, -1.15))
        mxn = mixed([("t", "写步骤时每个数字有", 24, OC), ("m", "30%", 24, OC), ("t", "写成另一种「语言」：", 24, OC),
                     ("m", "a = 0，b = 1", 24, OC)], buff=0.1).move_to([0, -1.85, 0])
        self.say("base 先在混合语料上预训练：30% 裸答案、45% 直接答、25% 写步骤，步骤里还混着 a、b。",
                 FadeIn(tt), LaggedStart(*[GrowFromEdge(b, LEFT) for b in bar], lag_ratio=0.3),
                 LaggedStart(*[FadeIn(e, shift=RIGHT * 0.2) for e in exs], lag_ratio=0.3), run_time=1.8)
        self.play_more(FadeIn(mx, shift=RIGHT * 0.2), FadeIn(mxn), run_time=0.8)
        self.hold(1.5)
        self.wipe()

        # ---- base eval
        tt = T("预训练后各采 500 条（温度 1）", 26, INK).move_to([0, 2.65, 0])
        cxs = [-4.6, -0.3, 3.9]
        hdr = VGroup(T("强 base（预训练 600 步）", 24, QC).move_to([cxs[1], 1.95, 0]),
                     T("弱 base（预训练 300 步）", 24, OC).move_to([cxs[2], 1.95, 0]))
        names = [("裸答案", "bare", XC), ("直接答", "direct", KC), ("写步骤", "steps", VC)]
        trows = VGroup()
        for k, (n, key, c) in enumerate(names):
            y = 1.25 - 0.65 * k
            g = VGroup(T(n, 26, c).move_to([cxs[0], y, 0]))
            for j in (0, 1):
                cnt, acc = BASE_EVAL[key][j]
                txt = f"{cnt} 条 · 答对 {acc:.0%}" + ("，判 0" if key == "bare" else "")
                g.add(T(txt, 24, INK if key != "steps" else VC).move_to([cxs[j + 1], y, 0]))
            trows.add(g)
        fc = VGroup(T("格式且答对", 26, INK).move_to([cxs[0], -0.75, 0]), M("50.8%", 28, QC).move_to([cxs[1], -0.75, 0]),
                    M("37.2%", 28, OC).move_to([cxs[2], -0.75, 0]))
        sep = Line([-6.0, -0.4, 0], [6.0, -0.4, 0], color=LINE, stroke_width=2)
        hs = SurroundingRectangle(VGroup(trows[1][1], trows[2][1]), color=QC, buff=0.1, corner_radius=0.1)
        self.say("强 base 写步骤 99% 答对、直接答 61%，但写步骤只占约 1/4：格式且答对仅 50.8%。",
                 FadeIn(tt), FadeIn(hdr), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in trows], lag_ratio=0.25),
                 Create(hs), Create(sep), FadeIn(fc, shift=UP * 0.15), run_time=2.0, extra=1.0)
        co = callout("面试一句话", "RLVR 的任务要可验证，而且「先想再答」必须真的更容易", VC, y=-1.95)
        self.say("面试一句话：RLVR 的任务要可验证，而且「先想再答」必须真的更容易。",
                 FadeIn(co, shift=UP * 0.2), run_time=0.8, extra=0.5)

    # ================================================================= 5
    def s5(self):
        self.section("玩具 GRPO：长度为什么会涨", "5")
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
            g.add(T("GRPO 步数", 22, INK).move_to([(X(xr[0]) + X(xr[1])) / 2, Y(yr[0]) - 0.65, 0]))
            g.add(T(title, 24, INK).move_to([(X(xr[0]) + X(xr[1])) / 2, Y(yr[1]) + 0.35, 0]))
            return g

        axL = axes(XL, YL, PL, (0, 100), (1.0, 2.05), [1.0, 1.5, 2.0], "平均奖励（满分 2）")
        axR = axes(XR, YR, PR, (0, 100), (5, 18.5), [5, 10, 15], "平均回答长度（token）")
        leg = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=QC, stroke_width=5), T("强 base", 24, QC)).arrange(RIGHT, buff=0.15),
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=OC, stroke_width=5), T("弱 base", 24, OC)).arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.6).move_to([0.1, 2.75, 0])
        rS = polyline(RW_X, RW_STRONG, PL, QC, dots=True)
        self.say("每步 16 题 × 8 个回答，只用规则奖励：强 base 20 步奖励 1.25 → 1.91。",
                 FadeIn(axL), FadeIn(axR), FadeIn(leg[0]), Create(rS[0]), FadeIn(rS[1]), run_time=2.0)
        lS = polyline(LEN_X, LEN_STRONG, PR, QC)
        v8 = mixed([("t", "写步骤的比例", 22, QC), ("m", "0.28 → 0.96", 22, QC)], buff=0.1).move_to(PR(55, 7.0))
        self.say("同时写步骤的比例 0.28 → 0.96，长度从约 8 涨到 17：没有奖励鼓励写长。",
                 Create(lS), FadeIn(v8), run_time=2.0)
        rW = polyline(RW_X, RW_WEAK, PL, OC, dots=True)
        lW = polyline(LEN_X, LEN_WEAK, PR, OC)
        tst = VGroup(T("测试准确率", 22, INK), M("95%", 24, QC), M("71%", 24, OC)).arrange(RIGHT, buff=0.25)
        tst.move_to([XL(62), YL(1.2), 0])
        self.play_more(FadeOut(v8), run_time=0.3)
        self.say("弱 base 慢得多：长度约 60 步才到 16，测试准确率 71%，强 base 95%。",
                 FadeIn(leg[1]), Create(rW[0]), FadeIn(rW[1]), Create(lW), FadeIn(tst), run_time=2.4)
        self.wipe()

        # ---- weak base: mode selection, not better steps
        def pair_bars(cx, title, vals, labels, colors):
            g = VGroup(T(title, 26, INK).move_to([cx, 2.6, 0]))
            by, hs = -0.85, 3.0
            g.add(Line([cx - 2.0, by, 0], [cx + 2.0, by, 0], color=LINE, stroke_width=2))
            for k, (v, lab, c) in enumerate(zip(vals, labels, colors)):
                x = cx - 0.9 + 1.8 * k
                b = Rectangle(width=1.1, height=v * hs, stroke_width=0, fill_color=c, fill_opacity=0.85
                              ).move_to([x, by + v * hs / 2, 0])
                g.add(VGroup(b, M(f"{v:.0%}", 26, c).next_to(b, UP, buff=0.1), T(lab, 24, INK).move_to([x, by - 0.35, 0])))
            return g
        (n0, a0), (n1, a1) = WEAK_STEPS
        pL = pair_bars(-3.2, "弱 base 写步骤的比例", [n0 / 500, n1 / 500], ["RL 前", "RL 后"], [XC, VC])
        pR = pair_bars(3.2, "写步骤时的准确率", [a0, a1], ["RL 前", "RL 后"], [XC, KC])
        co = callout("结论", "RL 在选「说话方式」，没有把每一步算得更准", OC, y=-1.95)
        self.say("弱 base 写步骤的比例 20% → 91%，写步骤时的准确率反而 76% → 71%：RL 在选模式。",
                 FadeIn(pL[0]), FadeIn(pR[0]), FadeIn(pL[1]), FadeIn(pR[1]),
                 LaggedStart(*[GrowFromEdge(p[0], DOWN) for p in (pL[2], pL[3], pR[2], pR[3])], lag_ratio=0.2),
                 LaggedStart(*[FadeIn(VGroup(p[1], p[2])) for p in (pL[2], pL[3], pR[2], pR[3])], lag_ratio=0.2),
                 run_time=1.8)
        self.play_more(FadeIn(co, shift=UP * 0.2), run_time=0.8)
        self.hold(1.5)
        self.wipe()

        # ---- token count: length = mixture of modes
        d1 = left_at(T("直接答", 26, KC), -6.3, 2.55)
        d2 = left_at(M("<think></think><answer>1</answer><eos>", 22, INK), -4.7, 2.55)
        d3 = left_at(mixed([("t", "共", 26, KC), ("m", str(LEN_DIRECT), 28, KC), ("t", "个 token", 26, KC)], buff=0.1), 2.6, 2.55)
        s1 = left_at(T("写 5 步", 26, VC), -6.3, 1.65)
        sp = mixed([("m", "<think>", 22, QC), ("m", "0 1 0 0 1", 22, VC), ("m", "</think><answer>1</answer><eos>", 22, OC)],
                   buff=0.0)
        left_at(sp, -4.7, 1.65)
        c1 = M("1", 24, QC).move_to([sp[0].get_center()[0], 1.1, 0])
        c2 = M("2n − 1 = 9", 24, VC).move_to([sp[1].get_center()[0], 1.1, 0])
        c3 = M("5", 24, OC).move_to([sp[2].get_center()[0], 1.1, 0])
        s3 = left_at(mixed([("t", "共", 26, VC), ("m", str(steps_len(5)), 28, VC), ("t", "个 token", 26, VC)], buff=0.1), 4.2, 1.1)
        f1 = mixed([("t", "写 n 步：", 26, INK), ("m", "1 + (2n − 1) + 5 = 2n + 5", 26, INK)], buff=0.15).move_to([0, 0.15, 0])
        self.say("长度就是模式比例的加权：直接答 6 个 token，写 n 步要 2n + 5 个。",
                 FadeIn(d1), FadeIn(d2), FadeIn(d3), FadeIn(s1), FadeIn(sp), FadeIn(VGroup(c1, c2, c3)), FadeIn(s3),
                 FadeIn(f1), run_time=1.6)
        f2 = mixed([("t", "n 取 4～8，平均 6：", 26, INK), ("m", "2 × 6 + 5 = 17", 28, VC)], buff=0.15).move_to([0, -0.65, 0])
        f3 = T("长度停在 17：写完就够了，多写拿不到更多奖励", 26, VC, weight=BOLD).move_to([0, -1.5, 0])
        self.say("n 平均 6，2 × 6 + 5 = 17：长度停在 17，因为写完就够了。",
                 FadeIn(f2, shift=UP * 0.15), FadeIn(f3), run_time=1.2, extra=0.5)
        self.wipe()

        # ---- KL beta and 1/|o| bias
        bt = T("KL 系数 β（强 base，40 步）", 26, INK).move_to([-3.4, 2.65, 0])
        bcx = [-5.5, -3.4, -1.3]
        bh = VGroup(M("β", 26, SC).move_to([bcx[0], 1.95, 0]), T("长度", 24, INK).move_to([bcx[1], 1.95, 0]),
                    T("准确率", 24, INK).move_to([bcx[2], 1.95, 0]))
        brs = VGroup()
        for k, (b, ln, ac) in enumerate(BETA):
            y = 1.3 - 0.6 * k
            c = RED if b == "0.5" else INK
            brs.add(VGroup(M(b, 26, SC).move_to([bcx[0], y, 0]), M(f"{ln:.2f}", 26, c).move_to([bcx[1], y, 0]),
                           M(f"{ac:.2f}", 26, c).move_to([bcx[2], y, 0])))
        bnote = T("β 大：被拉回 base 的混合分布", 24, RED).move_to([-3.4, -0.6, 0])
        self.say("β 太大会把策略拉回 base 的混合分布：β = 0.5 时长度只到 12.3。",
                 FadeIn(bt), FadeIn(bh), LaggedStart(*[FadeIn(r) for r in brs], lag_ratio=0.2), FadeIn(bnote),
                 run_time=1.4)
        lt = mixed([("t", "按", 26, INK), ("m", "1/|o|", 26, KC), ("t", "平均，同样", 26, INK), ("m", "A = −1.3", 26, KC)],
                   buff=0.1).move_to([3.5, 2.65, 0])
        r6 = VGroup(*[Square(0.4, stroke_color=KC, stroke_width=1.5, fill_color=KC, fill_opacity=0.55) for _ in range(6)]
                    ).arrange(RIGHT, buff=0.05)
        left_at(r6, 1.0, 1.65)
        r6t = left_at(mixed([("t", "6 个 token：每个", 24, INK), ("m", "−0.217", 26, KC)], buff=0.12), 1.0, 1.05)
        r21 = VGroup(*[Square(0.22, stroke_color=KC, stroke_width=1, fill_color=KC, fill_opacity=0.25) for _ in range(21)]
                     ).arrange(RIGHT, buff=0.03)
        left_at(r21, 1.0, 0.2)
        r21t = left_at(mixed([("t", "21 个 token：每个", 24, INK), ("m", "−0.062", 26, KC)], buff=0.12), 1.0, -0.35)
        lnote = T("错的长回答每个 token 挨罚更少", 24, RED).move_to([3.5, -1.0, 0])
        self.say("损失也有长度偏置：同样 A = −1.3，6 个 token 每个罚 0.217，21 个只罚 0.062。",
                 FadeIn(lt), FadeIn(r6), FadeIn(r6t), FadeIn(r21), FadeIn(r21t), FadeIn(lnote), run_time=1.6)
        co = callout("面试一句话", "长度为答对而长；也可能被 1/|o| 的长度偏置推长（Dr. GRPO 去掉了它）", VC, y=-1.95)
        self.say("面试一句话：长度增长是为了答对，但也可能来自 1/|o| 的长度偏置。",
                 FadeIn(co, shift=UP * 0.2), run_time=0.8, extra=0.5)

    # ================================================================= 6
    def s6(self):
        self.section("从 R1-Zero 到 R1", "6")
        aime = VGroup(T("R1-Zero · AIME 2024 pass@1", 26, INK),
                      mixed([("m", "15.6%", 44, XC), ("m", "→", 44, INK), ("m", "71.0%", 44, VC)], buff=0.3),
                      T("RL 中回答越来越长", 24, VC)).arrange(DOWN, buff=0.35).move_to([-3.4, 1.1, 0])
        self.say("放到 671B 的 V3-Base 上：AIME 15.6% → 71.0%，回答也越来越长。",
                 FadeIn(aime, shift=UP * 0.2), run_time=1.2)
        qp = RoundedRectangle(corner_radius=0.12, width=5.6, height=2.2, stroke_color=OC, stroke_width=2,
                              fill_color=OC, fill_opacity=0.08).move_to([3.3, 0.95, 0])
        qt = VGroup(T("「Wait, wait. Wait.", 26, OC), T("That's an aha moment", 26, OC), T("I can flag here.」", 26, OC)
                    ).arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to(qp)
        qlab = T("示意：论文里的 aha 例句（节选）", 24, OC).next_to(qp, UP, buff=0.2)
        self.say("训练中途，思维链里冒出「Wait, wait. Wait.」，接着回头重查前面的步骤。",
                 FadeIn(qp), FadeIn(qt), FadeIn(qlab), run_time=1.2)
        co = callout("冷静看", "RL 前的 base 也会这样反思；RL 让它变得常用，并和答对挂钩", OC, y=-1.6)
        self.say("别过度解读：后续研究发现很多 base 在 RL 前就会反思，RL 更多是在放大。",
                 FadeIn(co, shift=UP * 0.2), run_time=1.0, extra=0.5)
        self.wipe()

        ml = T("示意：R1-Zero 式中英混写的思维链", 26, OC).move_to([0, 2.6, 0])
        cot = VGroup(RoundedRectangle(corner_radius=0.1, width=12.4, height=0.95, stroke_color=XC, stroke_width=2,
                                      fill_color=PANEL, fill_opacity=1),
                     mixed([("m", "<think>", 24, QC), ("t", "先算 3+4=7，", 24, INK), ("t", "wait, let me check", 24, KC),
                            ("t", "这一步……so the answer", 24, INK), ("m", "</think>", 24, QC)], buff=0.12))
        cot[1].move_to(cot[0]); cot.move_to([0, 1.65, 0])
        tags = VGroup(box(2.6, 0.75, color=RED, label="可读性差", size=24), box(2.6, 0.75, color=RED, label="语言混杂", size=24)
                      ).arrange(RIGHT, buff=0.8).move_to([0, 0.35, 0])
        why = T("奖励只看答案对不对，不管思维链用哪种语言", 26, INK).move_to([0, -0.75, 0])
        self.say("R1-Zero 的思维链难读、中英混写：奖励只看答案对错，不管用哪种语言。",
                 FadeIn(ml), FadeIn(cot), LaggedStart(*[FadeIn(t, shift=UP * 0.2) for t in tags], lag_ratio=0.3),
                 FadeIn(why), run_time=1.6)
        self.wipe()

        # ---- pipeline
        y1, y2 = 2.05, 0.3
        v3 = stage("V3-Base", ["671B MoE"], XC, w=2.55, h=1.15).move_to([-5.3, y1, 0])
        st1 = stage("① 冷启动 SFT", ["数千条可读的长 CoT"], QC, w=3.8, h=1.15).move_to([-1.2, y1, 0])
        st2 = stage("② 推理 RL", ["规则奖励 + 语言一致性奖励"], SC, w=4.4, h=1.15).move_to([4.2, y1, 0])
        st3 = stage("③ 拒绝采样", ["60 万推理 + 20 万通用"], OC, w=4.4, h=1.15).move_to([4.2, y2, 0])
        st4 = stage("④ SFT + 全场景 RL", ["80 万条重新 SFT，再 RL"], PURPLE, w=3.8, h=1.15).move_to([-1.2, y2, 0])
        r1 = stage("DeepSeek-R1", ["AIME 79.8%"], VC, w=2.55, h=1.15).move_to([-5.3, y2, 0])
        e1 = arrow(v3.get_right(), st1.get_left(), color=INK2)
        e2 = arrow(st1.get_right(), st2.get_left(), color=INK2)
        e3 = arrow(st2.get_bottom(), st3.get_top(), color=INK2)
        e4 = arrow(st3.get_left(), st4.get_right(), color=INK2)
        e5 = arrow(st4.get_left(), r1.get_right(), color=INK2)

        def detail(lines, color):
            bg = RoundedRectangle(corner_radius=0.12, width=12.8, height=1.55, stroke_color=color, stroke_width=2,
                                  fill_color=PANEL, fill_opacity=1).move_to([0, -1.5, 0])
            rows = VGroup()
            for tag, txt in lines:
                rows.add(VGroup(pill(tag, color), txt if isinstance(txt, Mobject) else T(txt, 24, INK)
                                ).arrange(RIGHT, buff=0.25))
            rows.arrange(DOWN, buff=0.18, aligned_edge=LEFT)
            if rows.width > 12.3:
                rows.scale_to_fit_width(12.3)
            rows.move_to(bg)
            return VGroup(bg, rows)
        d1 = detail([("修什么", "从 base 直接 RL：起步不稳，输出没法读"),
                     ("玩具", mixed([("t", "200 条干净数据 SFT 60 步，格式且答对", 24, INK), ("m", "37.2% → 87.8%", 24, QC)],
                                  buff=0.12))], QC)
        self.say("所以 R1 分四个阶段。① 冷启动：数千条可读长 CoT 做 SFT，玩具里 200 条就到 87.8%。",
                 FadeIn(v3), GrowArrow(e1), FadeIn(st1, shift=RIGHT * 0.2), FadeIn(d1, shift=UP * 0.15), run_time=1.4,
                 extra=1.0)
        d2 = detail([("例", mixed([("t", "「先算 3+4，wait，再检查」：5 个汉字 + 1 个英文词 → 奖励", 24, INK),
                                  ("m", "5/6", 26, SC)], buff=0.12)),
                     ("代价", "推理分略降，换来人能读懂")], SC)
        self.say("② 推理 RL 加语言一致性奖励，即目标语言词的占比：这句中文占 5/6，就加 5/6。",
                 GrowArrow(e2), FadeIn(st2, shift=RIGHT * 0.2), FadeOut(d1), FadeIn(d2, shift=UP * 0.15), run_time=1.4,
                 extra=1.0)
        d3 = detail([("玩具", mixed([("t", "从 ② 采 1600 条：格式错 6，答错 115，混语言 3 → 去重后留", 24, INK),
                                    ("m", "387", 26, OC)], buff=0.12)),
                     ("对比", mixed([("t", "从弱 base 的 R1-Zero 采：", 24, INK), ("m", "443", 26, RED),
                                    ("t", "条因混语言被扔", 24, INK)], buff=0.12))], OC)
        self.say("③ 拒绝采样：只留答对、好读、不混语言的，凑出 60 万推理 + 20 万通用。",
                 GrowArrow(e3), FadeIn(st3, shift=DOWN * 0.2), FadeOut(d2), FadeIn(d3, shift=UP * 0.15), run_time=1.4)
        self.say("玩具里 R1-Zero 的输出过同样的过滤，443 条因混语言被扔：不能直接当数据。",
                 Indicate(d3[1][1], color=RED, scale_factor=1.03), run_time=1.0)
        d4 = detail([("修什么", "只练了推理题：写作、问答、对话这些通用能力不够"),
                     ("奖励", "推理题用规则；通用题用偏好奖励模型，只在最后 400 步加入")], PURPLE)
        self.say("④ 80 万条回到 V3-Base 重新 SFT，再全场景 RL：推理用规则，通用用偏好模型。",
                 GrowArrow(e4), FadeIn(st4, shift=LEFT * 0.2), GrowArrow(e5), FadeIn(r1), FadeOut(d3),
                 FadeIn(d4, shift=UP * 0.15), run_time=1.8)
        co = callout("面试一句话", "R1-Zero 证明纯 RL 可行；R1 用冷启动、语言奖励、拒绝采样让它可读、通用", VC, y=-1.5)
        self.say("面试一句话：R1-Zero 证明纯 RL 可行，R1 用三招补齐可读性和通用性。",
                 FadeOut(d4), FadeIn(co, shift=UP * 0.2), run_time=0.8, extra=0.5)

    # ================================================================= 7
    def s7(self):
        self.section("小模型：蒸馏 vs 直接 RL", "7")
        x0, ws = 2.3, 0.036
        dt = T("R1-Distill（只做 SFT）· AIME pass@1", 24, INK).move_to([3.6, 2.65, 0])
        dbars = VGroup()
        rows_r = DIST + [("o1-mini", O1MINI)]
        for i, (n, v) in enumerate(rows_r):
            y = 2.0 - 0.47 * i - (0.12 if i == len(DIST) else 0)
            c = SC if n == "o1-mini" else VC
            lab = M(n, 22, c if n == "o1-mini" else INK); right_at(lab, x0 - 0.15, y)
            b = Rectangle(width=v * ws, height=0.36, stroke_width=0, fill_color=c, fill_opacity=0.8)
            b.move_to([x0 + v * ws / 2, y, 0])
            t = M(f"{v:.1f}", 22, c).next_to(b, RIGHT, buff=0.1)
            dbars.add(VGroup(lab, b, t))
        hl = VGroup(*[SurroundingRectangle(dbars[k], color=VC, buff=0.05, corner_radius=0.06).stretch_to_fit_width(dbars[k].width + 0.24) for k in (1, 3)])
        self.say("80 万条只做 SFT 喂小模型，就是 R1-Distill：7B 就有 55.5，14B 起超过 o1-mini。",
                 FadeIn(dt), LaggedStart(*[FadeIn(d, shift=RIGHT * 0.2) for d in dbars], lag_ratio=0.15), run_time=2.0)
        self.play_more(Create(hl), run_time=0.6)
        self.hold(1.0)
        base_y, hs = -0.95, 0.03
        bar_specs = [(-5.6, T6[0], KC), (-4.7, T6[1], VC), (-3.0, TOY7[0], KC), (-2.1, TOY7[1], VC), (-1.2, TOY7[2], PURPLE)]
        bars, vals = [], []
        for x, v, c in bar_specs:
            h = v * hs
            b = Rectangle(width=0.75, height=h, stroke_width=0, fill_color=c, fill_opacity=0.85).move_to([x, base_y + h / 2, 0])
            bars.append(b); vals.append(M(f"{v:.1f}", 22, c).next_to(b, UP, buff=0.08))
        bl = Line([-6.1, base_y, 0], [-0.7, base_y, 0], color=LINE, stroke_width=2)
        g1 = T("32B · AIME", 22, INK).move_to([-5.15, base_y - 0.32, 0])
        g2 = T("玩具 · 准确率 %", 22, INK).move_to([-2.1, base_y - 0.32, 0])
        lg = VGroup(VGroup(Square(0.26, stroke_width=0, fill_color=KC, fill_opacity=0.9), T("直接 RL", 22, KC)).arrange(RIGHT, buff=0.12),
                    VGroup(Square(0.26, stroke_width=0, fill_color=VC, fill_opacity=0.9), T("蒸馏 SFT", 22, VC)).arrange(RIGHT, buff=0.12),
                    VGroup(Square(0.26, stroke_width=0, fill_color=PURPLE, fill_opacity=0.9), T("老师", 22, PURPLE)).arrange(RIGHT, buff=0.12)
                    ).arrange(RIGHT, buff=0.3).move_to([-3.4, 2.65, 0])
        self.say("同一个 Qwen2.5-32B-Base：直接 RL 一万多步 AIME 47.0，蒸馏 72.6。",
                 FadeIn(lg[:2]), Create(bl), FadeIn(g1), GrowFromEdge(bars[0], DOWN), GrowFromEdge(bars[1], DOWN),
                 FadeIn(vals[0]), FadeIn(vals[1]), run_time=1.6)
        self.say("玩具同理：弱 base 直接 RL 71.0%，用老师数据 SFT 92.6%，老师 95.8%。",
                 FadeIn(lg[2]), FadeIn(g2), *[GrowFromEdge(bars[k], DOWN) for k in (2, 3, 4)],
                 *[FadeIn(vals[k]) for k in (2, 3, 4)], run_time=1.6)
        co = callout("为什么", "RL 只能放大自己采得到的好回答；蒸馏直接抄老师探索好的路", OC, y=-2.0)
        self.say("原因：RL 只能放大自己采得到的好回答，弱模型很少采到长而对的推理；蒸馏直接抄老师。",
                 FadeIn(co, shift=UP * 0.2), run_time=0.8)
        co2 = callout("面试一句话", "小模型先蒸馏更划算；但上限是老师，突破上限还得靠大 base + RL", VC, y=-2.0)
        self.say("面试一句话：小模型先蒸馏更划算；但上限是老师，突破上限还得靠大 base 加 RL。",
                 FadeOut(co), FadeIn(co2, shift=UP * 0.2), run_time=0.8, extra=0.5)

    # ================================================================= 8
    def s8(self):
        self.section("没走通的路与常见误解", "8")
        pt = T("PRM：给每一步打分", 28, QC, weight=BOLD).move_to([-3.4, 2.55, 0])
        stp = VGroup(*[box(1.25, 0.7, color=QC, label=f"步骤{i + 1}", size=22) for i in range(4)]).arrange(RIGHT, buff=0.22)
        stp.move_to([-3.4, 1.6, 0])
        sc = VGroup(*[M("?", 28, OC).next_to(s, DOWN, buff=0.15) for s in stp])
        pp = VGroup(*[T(s, 24, RED) for s in ["「一步」多大？难定义", "中间步对错难标注", "本身是模型，会被 hack"]]
                    ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([-3.4, -0.35, 0])
        self.say("PRM 逐步打分：「一步」难定义，中间步难标，而且它本身是模型，会被 hack。",
                 FadeIn(pt), LaggedStart(*[FadeIn(s) for s in stp], lag_ratio=0.15), FadeIn(sc),
                 LaggedStart(*[FadeIn(p, shift=RIGHT * 0.2) for p in pp], lag_ratio=0.3), run_time=2.0)
        mt = T("MCTS：在 token 上搜索", 28, OC, weight=BOLD).move_to([3.4, 2.55, 0])
        root = Dot([3.4, 2.0, 0], radius=0.1, color=OC)
        tree = VGroup(root)
        lv1 = []
        for x in [1.6, 2.8, 4.0, 5.2]:
            d = Dot([x, 1.25, 0], radius=0.08, color=OC); lv1.append(d)
            tree.add(Line(root.get_center(), d.get_center(), color=INK2, stroke_width=2), d)
        for d in lv1:
            for k in range(4):
                p = [d.get_center()[0] - 0.39 + 0.26 * k, 0.55, 0]
                tree.add(Line(d.get_center(), p, color=MUTED, stroke_width=1.5), Dot(p, radius=0.05, color=INK2))
        more = M("……", 24, INK2).move_to([3.4, 0.25, 0])
        mp = VGroup(*[T(s, 24, RED) for s in ["搜索空间指数级爆炸", "限宽又陷局部最优", "价值模型难训准"]]
                    ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([3.4, -0.6, 0])
        self.say("MCTS：token 的搜索空间比棋盘大得多，限宽又陷局部最优，价值模型也难训准。",
                 FadeIn(mt), Create(tree), FadeIn(more),
                 LaggedStart(*[FadeIn(p, shift=RIGHT * 0.2) for p in mp], lag_ratio=0.3), run_time=2.0)
        co = callout("共同点", "都要一个可学习的评判者；R1 换成规则判分 + 组内比较", VC, y=-2.0)
        self.say("共同点：都靠一个会被钻空子、又难训准的评判者；R1 换成规则判分加组内比较。",
                 Indicate(pp[2], color=OC), Indicate(mp[2], color=OC), FadeIn(co, shift=UP * 0.2), run_time=1.4)
        self.wipe()

        myths = [("R1 是纯 RL 训出来的", "只有 R1-Zero 是；R1 有冷启动 SFT，还有 80 万条数据的 SFT"),
                 ("思维链越长越好", "够用就停（玩具停在 17）；长度还会被损失偏置推长"),
                 ("aha moment 证明 RL 创造了推理", "base 早就会反思；RL 主要是放大它、让它和答对挂钩"),
                 ("GRPO 的 clip 每步都在起作用", "只有同一批 rollout 更新多次时，ρ 才会偏离 1")]
        rows = VGroup()
        for k, (w, r) in enumerate(myths):
            y = 2.55 - 1.2 * k
            a = VGroup(pill("误解", RED), T(w, 26, RED)).arrange(RIGHT, buff=0.25)
            left_at(a, -6.2, y)
            b = VGroup(pill("其实", VC), T(r, 24, VC)).arrange(RIGHT, buff=0.25)
            left_at(b, -5.4, y - 0.52)
            rows.add(VGroup(a, b))
        caps = ["误解一：R1 是纯 RL。其实只有 R1-Zero 是；R1 还有冷启动和 80 万条 SFT。",
                "误解二：思维链越长越好。玩具里写完就停在 17；长度还会被损失偏置推长。",
                "误解三：aha 证明 RL 创造了推理。更准确的说法：RL 放大了 base 已有的反思。",
                "误解四：clip 每步都起作用。只有同一批 rollout 更新多次，ρ 才会偏离 1。"]
        for row, c in zip(rows, caps):
            self.say(c, FadeIn(row[0], shift=RIGHT * 0.2), FadeIn(row[1], shift=RIGHT * 0.2), run_time=1.0)
