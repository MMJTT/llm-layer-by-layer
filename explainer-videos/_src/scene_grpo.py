import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

if os.environ.get("GRPO_DRAFT"):
    config.pixel_width, config.pixel_height, config.frame_rate = 854, 480, 10


# =====================================================================================
# numbers (every number shown on screen is computed or asserted here)
# =====================================================================================
def neg(s):
    return s.replace("-", "−")


def sg(x, nd=2):
    return neg(f"{x:+.{nd}f}")


def f(x, nd=2):
    return neg(f"{x:.{nd}f}")


# ---- 1. policy gradient on a 3-answer toy: logits z, sampled answer, reward
Z = np.array([1.0, 0.5, 0.0])
P = np.exp(Z) / np.exp(Z).sum()
ANS3 = ["7", "6", "8"]
R0 = np.array([1.0, 0.0, 0.0])
R10 = R0 + 10.0
EYE = np.eye(3)


def pg_stats(R, b=0.0):
    g = [(R[y] - b) * (EYE[y] - P) for y in range(3)]
    E = sum(P[y] * g[y] for y in range(3))
    V = sum(P[y] * np.sum((g[y] - E) ** 2) for y in range(3))
    return g, E, V


G0, E0, V0 = pg_stats(R0)
G10, E10, V10 = pg_stats(R10)
B10 = float(P @ R10)
GB, EB, VB = pg_stats(R10, B10)
ADV3 = R10 - B10
assert [f(v) for v in P] == ["0.51", "0.31", "0.19"] and f(P @ R0) == "0.51"
assert [sg(v) for v in G0[0]] == ["+0.49", "−0.31", "−0.19"]
assert [sg(v) for v in G10[1]] == ["−5.06", "+6.93", "−1.86"]
assert [sg(v) for v in E0] == ["+0.25", "−0.16", "−0.09"] and np.allclose(E0, E10) and np.allclose(E0, EB)
assert f"{V10:.1f}" == "65.3" and f"{VB:.3f}" == "0.060" and round(V10 / VB, -2) == 1100
assert f(B10) == "10.51" and [sg(v) for v in ADV3] == ["+0.49", "−0.51", "−0.51"]
assert [sg(v) for v in GB[1]] == ["+0.26", "−0.35", "+0.09"]
assert abs(sum(P[y] * (EYE[y] - P) for y in range(3)).sum()) < 1e-12

# ---- 2. GAE on a 6-token answer (gamma = 1); reward 1 on the last token
VAL = np.array([0.2, 0.3, 0.3, 0.8, 0.9, 0.9])
RTOK = np.array([0, 0, 0, 0, 0, 1.0])


def gae(lam):
    A = np.zeros(6); last = 0.0
    for t in reversed(range(6)):
        nv = VAL[t + 1] if t < 5 else 0.0
        d = RTOK[t] + nv - VAL[t]
        last = d + lam * last
        A[t] = last
    return A


DELTA = gae(0.0)
assert [f(v, 1) for v in DELTA] == ["0.1", "0.0", "0.5", "0.1", "0.0", "0.1"]
assert [f(v, 1) for v in gae(1.0)] == ["0.8", "0.7", "0.7", "0.2", "0.1", "0.1"]
assert np.allclose(gae(1.0), 1 - VAL)
GAE95 = gae(0.95)
assert [f(v, 3) for v in GAE95] == ["0.714", "0.647", "0.681", "0.190", "0.095", "0.100"]
# memory of a 7B model: trained 16 bytes / param, frozen 2 bytes / param
GB_TRAIN, GB_FROZEN = 7 * 16, 7 * 2
assert (GB_TRAIN, GB_FROZEN) == (112, 14)
PPO_GB = 2 * GB_TRAIN + 2 * GB_FROZEN
GRPO_GB = GB_TRAIN + 2 * GB_FROZEN
assert (PPO_GB, GRPO_GB) == (252, 140) and 2 + 2 + 4 + 8 == 16

# ---- 3. GRPO group: G = 6 answers to "3+4等于多少？", rule reward (exact match)
ANS = ["3+4=7", "3+4=6", "3+4=6", "4+3=7", "4+3=7", "4+3=8"]
RW = np.array([1, 0, 0, 0, 0, 0], dtype=float)
MU, SD = RW.mean(), RW.std()                  # population std (unbiased=False)
ADV = (RW - MU) / (SD + 1e-4)
assert f(MU, 3) == "0.167" and f(SD, 4) == "0.3727" and abs(SD - np.sqrt(1 / 6 * 5 / 6)) < 1e-12
assert sg(ADV[0]) == "+2.24" and sg(ADV[1]) == "−0.45" and abs(ADV.sum()) < 1e-9
assert f((1 - 1 / 6) / SD, 3) == "2.236" and f((0 - 1 / 6) / SD, 3) == "−0.447"
RW9 = np.array([0.9, 1.0, 0.9, 1.0, 0.9, 1.0])
ADV9 = (RW9 - RW9.mean()) / (RW9.std() + 1e-4)
assert f(RW9.mean()) == "0.95" and f(RW9.std()) == "0.05" and [sg(v) for v in ADV9[:2]] == ["−1.00", "+1.00"]
DR = RW - MU
assert sg(DR[0]) == "+0.83" and sg(DR[1]) == "−0.17"
PALL = {G: 0.2 ** G + 0.8 ** G for G in (2, 6, 16)}
assert [f"{PALL[G] * 100:.0f}" for G in (2, 6, 16)] == ["68", "26", "3"]

# ---- 4. ratio + clip, eps = 0.2; token "4": pi_old 0.55 (illustrative probabilities)
EPS = 0.2
A_POS, A_NEG = 2.24, -0.45
P_OLD, P_HI, P_LO = 0.55, 0.77, 0.33
RHO_HI, RHO_LO = P_HI / P_OLD, P_LO / P_OLD
assert f(RHO_HI) == "1.40" and f(RHO_LO) == "0.60"


def clip_case(rho, A):
    raw, clp = rho * A, min(max(rho, 1 - EPS), 1 + EPS) * A
    return raw, clp, min(raw, clp), (min(raw, clp) == clp and raw != clp)


CASES = {(A_POS, 1.4): clip_case(1.4, A_POS), (A_POS, 0.6): clip_case(0.6, A_POS),
         (A_NEG, 0.6): clip_case(0.6, A_NEG), (A_NEG, 1.4): clip_case(1.4, A_NEG)}
assert [f(v) for v in CASES[(A_POS, 1.4)][:3]] == ["3.14", "2.69", "2.69"] and CASES[(A_POS, 1.4)][3]
assert [f(v) for v in CASES[(A_POS, 0.6)][:3]] == ["1.34", "1.79", "1.34"] and not CASES[(A_POS, 0.6)][3]
assert [f(v) for v in CASES[(A_NEG, 0.6)][:3]] == ["−0.27", "−0.36", "−0.36"] and CASES[(A_NEG, 0.6)][3]
assert [f(v) for v in CASES[(A_NEG, 1.4)][:3]] == ["−0.63", "−0.54", "−0.63"] and not CASES[(A_NEG, 1.4)][3]

# ---- 5. KL: three tokens (illustrative probabilities), k3 = r - 1 - log r, r = pi_ref / pi_theta
KTOK = [(0.80, 0.60), (0.40, 0.60), (0.50, 0.49)]
KROWS = []
for pt, pr in KTOK:
    r = pr / pt; lr = float(np.log(r)); k3 = r - 1 - lr
    KROWS.append((pt, pr, r, lr, -lr, k3))
    assert f(round(r, 3) - 1 - round(lr, 3), 3).lstrip("−") == f(k3, 3) and k3 >= 0
assert [f(k[5], 3) for k in KROWS] == ["0.038", "0.095", "0.000"] and f(KROWS[1][4], 3) == "−0.405"
# 20 000 samples (minimind notebook 6.1): true KL and estimator stats
K1 = ("0.0475", "0.310", "−0.41")
K3 = ("0.0506", "0.032", "0.000")

# ---- 6. aggregation: two answers, 20 and 100 tokens, A = +1 / -1
NS, NL = 20, 100
W_SEQ_S, W_SEQ_L, W_TOK = 1 / (2 * NS), 1 / (2 * NL), 1 / (NS + NL)
assert (W_SEQ_S, W_SEQ_L) == (1 / 40, 1 / 200) and abs(W_TOK - 1 / 120) < 1e-15
assert f(W_SEQ_S, 3) == "0.025" and f(W_SEQ_L, 3) == "0.005" and round(W_SEQ_S / W_SEQ_L) == 5
assert f(NS * W_TOK) == "0.17" and f(NL * W_TOK) == "0.83"
A2 = (np.array([1.0, 0.0]) - 0.5) / (np.array([1.0, 0.0]).std() + 1e-4)
assert [f(v) for v in A2] == ["1.00", "−1.00"]

# ---- 7. multi-turn trajectory (agent tutorial 3.1): completion 70 tokens, 48 generated, 22 tool
N_COMP, N_GEN, N_TOOL = 70, 48, 22
assert N_GEN + N_TOOL == N_COMP
R8 = np.array([0, 1, 1, 1, 1, 1, 1, 1], dtype=float)
ADV8 = (R8 - R8.mean()) / (R8.std(ddof=1) + 1e-4)          # torch default std is unbiased
assert sg(ADV8[0]) == "−2.47" and sg(ADV8[1]) == "+0.35"

# ---- 8. toy GRPO run (minimind 6.4): steps 50..300
STEPS = [50, 100, 150, 200, 250, 300]
LOG_R = [0.154, 0.187, 0.208, 0.269, 0.270, 0.285]
LOG_VALID = [0.61, 0.69, 0.73, 0.83, 0.82, 0.84]
LOG_KL = [0.0200, 0.0256, 0.0287, 0.0329, 0.0458, 0.0434]


# =====================================================================================
# helpers
# =====================================================================================
def fit(m, w=12.8):
    if m.width > w:
        m.scale_to_fit_width(w)
    return m


def has_cjk(s):
    return any("　" <= ch <= "鿿" or "＀" <= ch <= "￯" for ch in s)


def X(s, size=24, color=INK, **kw):
    """Chinese text if the string has CJK characters, else monospace."""
    return T(s, size, color, **kw) if has_cjk(s) else M(s, size, color)


def left_at(m, x, y):
    m.move_to([x + m.width / 2, y, 0])
    return m


def card(first, second, color, w, h, size=22):
    r = RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=2.2,
                         fill_color=color, fill_opacity=0.15)
    a = T(first, size + 2, color, weight=BOLD)
    t = VGroup(a, X(second, size, INK)).arrange(DOWN, buff=0.14)
    fit(t, w * 0.92)
    t.move_to(r)
    return VGroup(r, t)


def myth(wrong, right, w=11.6):
    head = T("常见误解", 26, RED, weight=BOLD)
    wr = T("「" + wrong + "」", 28, INK, weight=BOLD)
    row1 = VGroup(head, wr).arrange(RIGHT, buff=0.35)
    rows = VGroup(row1, *[T(r, 26, VC) for r in (right if isinstance(right, (list, tuple)) else [right])])
    rows.arrange(DOWN, buff=0.26, aligned_edge=LEFT)
    fit(rows, w)
    frame = SurroundingRectangle(rows, color=RED, buff=0.28, corner_radius=0.14, stroke_width=2.5)
    return VGroup(frame, rows)


def interview(text, y=-2.2, color=OC, w=12.6):
    t = T(text, 26, color, weight=BOLD)
    fit(t, w)
    t.move_to([0, y, 0])
    return t


def bar(x, base, h, w, color, up=True, op=0.85):
    h = max(abs(h), 0.03)
    b = Rectangle(width=w, height=h, stroke_width=0, fill_color=color, fill_opacity=op)
    b.move_to([x, base + (h / 2 if up else -h / 2), 0])
    return b


def frame_map(cx, cy, w, h, xr, yr):
    x0, y0 = cx - w / 2, cy - h / 2
    FX = lambda v: x0 + (v - xr[0]) / (xr[1] - xr[0]) * w
    FY = lambda v: y0 + (v - yr[0]) / (yr[1] - yr[0]) * h
    FP = lambda a, b: np.array([FX(a), FY(b), 0.0])
    return FX, FY, FP


def curve(fn, a, b, FP, color, sw=5, n=240):
    pts = [FP(v, fn(v)) for v in np.linspace(a, b, n)]
    return VMobject().set_points_as_corners(pts).set_stroke(color, sw)


def chip(text, w=1.75, h=0.72, color=QC, size=24, fo=0.15):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    t = X(text, size).move_to(r)
    fit(t, w * 0.9)
    return VGroup(r, t)


def cross(m, color=RED, sw=5):
    return VGroup(Line(m.get_corner(UL), m.get_corner(DR), color=color, stroke_width=sw),
                  Line(m.get_corner(DL), m.get_corner(UR), color=color, stroke_width=sw))


def grid_table(rows, colx, colw, y0, rh, size=22, head_color=INK2, colors=None):
    """rows: list of lists of strings; first row is the header. Returns VGroup of row VGroups."""
    out = VGroup()
    for i, row in enumerate(rows):
        g = VGroup()
        for j, s in enumerate(row):
            y = y0 - i * rh
            r = RoundedRectangle(corner_radius=0.06, width=colw[j], height=rh - 0.07, stroke_color=LINE,
                                 stroke_width=1.5, fill_color=(PANEL if i == 0 else PANEL2), fill_opacity=1).move_to([colx[j], y, 0])
            col = head_color if i == 0 else (colors[i][j] if colors else INK)
            if s:
                t = X(s, size, col)
                fit(t, colw[j] * 0.92)
                t.move_to(r)
                g.add(VGroup(r, t))
            else:
                g.add(VGroup(r))
        out.add(g)
    return out


class GRPOVideo(Explainer):
    VIDEO_NAME = "grpo"

    def sq(self, text, *steps, extra=0.0):
        """One caption with several animation steps [(anims, run_time), ...]."""
        t0 = self.renderer.time
        if steps:
            anims, rt = steps[0]
            self.say(text, *anims, run_time=rt, hold=0.01)
            for st in steps[1:]:
                if callable(st):
                    st()
                    continue
                anims, rt = st
                self.play_more(*anims, run_time=rt)
        else:
            self.say(text, hold=0.01)
        left = reading_time(text) + extra - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        s0, e0, txt = self.caps[-1]
        self.caps[-1] = (s0, self.renderer.time, txt)

    def construct(self):
        secs = os.environ.get("GRPO_SECS")
        todo = [int(s) for s in secs.split(",")] if secs else list(range(1, 9))
        if not secs:
            self.title_card("GRPO：组内比较的优势、裁剪与 KL",
                            "从策略梯度到 PPO 再到 GRPO，每一步都用真实数字算一遍")
        fns = [None, self.s1, self.s2, self.s3, self.s4, self.s5, self.s6, self.s7, self.s8]
        for k in todo:
            fns[k]()
        if secs:
            return
        self.end_card([
            "策略梯度 = 奖励 × ∇log π；基线不改期望，只降方差",
            "PPO 用 Critic + GAE 估优势，四个模型同时占显存",
            "GRPO 用组内均值和 std 当基线；奖励全相同就没有梯度",
            "clip 限的是概率比，被裁的 token 梯度为 0，min 取悲观",
            "k3 = r − 1 − log r 无偏且 ≥ 0；GRPO 把 KL 放进 loss",
            "按 token 平均避免长度偏置；多轮要 mask 掉工具输出",
        ])

    # ================================================================ 1
    def s1(self):
        self.section("策略梯度：奖励 × log 概率的梯度", "1")
        bx = [-5.3, -4.1, -2.9]
        base, hs = -0.95, 2.6
        q = T("模型在三个答案里选一个", 24, INK).move_to([-4.1, 2.45, 0])
        lab = lambda s, y: M(s, 24, INK2).move_to([-6.3, y, 0])
        zl = lab("z", 1.75)
        zv = VGroup(*[M(f"{v:.1f}", 24, INK2).move_to([x, 1.75, 0]) for v, x in zip(Z, bx)])
        bars = VGroup(*[bar(x, base, p * hs, 0.85, QC) for p, x in zip(P, bx)])
        pv = VGroup(*[M(f(p), 24, QC).next_to(b, UP, buff=0.1) for p, b in zip(P, bars)])
        axl = Line([-5.95, base, 0], [-2.25, base, 0], color=LINE, stroke_width=2)
        an = VGroup(*[M(a, 28, INK).move_to([x, -1.3, 0]) for a, x in zip(ANS3, bx)])
        self.sq("三个答案「7」「6」「8」，softmax 后概率是 0.51、0.31、0.19",
                ([FadeIn(q), FadeIn(zl), FadeIn(zv), Create(axl), FadeIn(an)], 0.6),
                ([LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.2), FadeIn(pv)], 1.0))

        rl = lab("r", -1.8)
        rv = VGroup(*[M(f"{int(v)}", 24, VC if v else INK2).move_to([x, -1.8, 0]) for v, x in zip(R0, bx)])
        x0 = -1.5
        L1 = left_at(M("J = Σ_y π(y)·r(y) = 0.51", 26), x0, 2.45)
        self.sq("目标是期望奖励 J = Σ π·r。r 来自打分器，对参数不可导",
                ([FadeIn(rl), FadeIn(rv)], 0.5), ([FadeIn(L1, shift=DOWN * 0.1)], 0.6))
        L2 = left_at(M("∇J = E_y~π[ r(y) · ∇log π(y) ]", 26, QC), x0, 1.65)
        L2n = left_at(T("用 ∇π = π·∇log π 换出来：采样就能估", 22, OC), x0, 1.1)
        L3 = left_at(M("loss = −r(y) · log π(y)", 26), x0, 0.35)
        L3n = left_at(T("就是交叉熵乘上奖励；SFT 相当于 r 恒为 1", 22, OC), x0, -0.2)
        self.sq("用 ∇π = π·∇log π 一换，梯度变成期望，能采样估；loss 就是交叉熵乘奖励",
                ([FadeIn(L2, shift=DOWN * 0.1), FadeIn(L2n)], 0.8), ([FadeIn(L3, shift=DOWN * 0.1), FadeIn(L3n)], 0.8),
                extra=0.5)

        L4 = left_at(M("∇_z log π(y) = onehot(y) − π", 26), x0, -0.95)
        gl = lab("g", -2.3)

        def grow(vals):
            return VGroup(*[M(sg(v), 22, VC if v > 0 else KC).move_to([x, -2.3, 0]) for v, x in zip(vals, bx)])

        gv = grow(G0[0])
        pick = SurroundingRectangle(VGroup(bars[0], an[0], pv[0]), color=VC, buff=0.1, corner_radius=0.08)
        self.sq("对 logit 求导是 onehot − π。采到「7」、r = 1：「7」+0.49，其余被压低",
                ([FadeIn(L4, shift=DOWN * 0.1)], 0.6), ([Create(pick), FadeIn(gl), FadeIn(gv)], 0.8), extra=0.5)

        rv10 = VGroup(*[M(f"{int(v)}", 24, OC).move_to([x, -1.8, 0]) for v, x in zip(R10, bx)])
        gv10 = grow(G10[1])
        pick2 = SurroundingRectangle(VGroup(bars[1], an[1], pv[1]), color=KC, buff=0.1, corner_radius=0.08)
        self.sq("奖励都加 10，变成 11、10、10：采到错的「6」，也被猛推 +6.93",
                ([Transform(rv, rv10)], 0.6), ([ReplacementTransform(pick, pick2), Transform(gv, gv10)], 0.8), extra=0.5)

        right = VGroup(L1, L2, L2n, L3, L3n, L4)
        v1 = left_at(T("单次采样的梯度 g：期望一样，方差差很多", 24), x0, 2.45)
        v2 = left_at(M("E[g] = [+0.25, −0.16, −0.09]", 24, INK), x0, 1.75)
        n1 = left_at(T("不减基线", 24, RED), x0, 0.8)
        n2 = left_at(T("减去基线", 24, VC), x0, -0.2)
        b1 = Rectangle(width=5.2, height=0.5, stroke_width=0, fill_color=RED, fill_opacity=0.85)
        left_at(b1, 0.15, 0.8)
        b2 = Rectangle(width=0.06, height=0.5, stroke_width=0, fill_color=VC, fill_opacity=0.9)
        left_at(b2, 0.15, -0.2)
        t1 = VGroup(T("方差", 22, RED), M(f"{V10:.1f}", 24, RED)).arrange(RIGHT, buff=0.12).next_to(b1, DOWN, buff=0.15).align_to(b1, RIGHT)
        t2 = VGroup(T("方差", 22, VC), M(f"{VB:.3f}", 24, VC)).arrange(RIGHT, buff=0.12).next_to(b2, RIGHT, buff=0.2)
        ratio = left_at(T("差约 1100 倍", 26, OC, weight=BOLD), x0, -1.05)
        self.sq("梯度期望不变，但单次估计的方差是 65.3；减去基线只剩 0.060",
                ([FadeOut(right)], 0.4), ([FadeIn(v1), FadeIn(v2)], 0.6),
                ([FadeIn(n1), GrowFromEdge(b1, LEFT), FadeIn(t1)], 0.8), ([FadeIn(n2), FadeIn(b2), FadeIn(t2)], 0.6),
                ([FadeIn(ratio)], 0.4), extra=0.7)

        al = lab("A", -1.8)
        av = VGroup(*[M(sg(v), 22, VC if v > 0 else KC).move_to([x, -1.8, 0]) for v, x in zip(ADV3, bx)])
        bl = left_at(M("b = E[r] = 10.51", 24, OC), x0, -1.75)
        gvb = grow(GB[1])
        self.sq("基线 b = E[r] = 10.51，A = r − b：「6」的 A = −0.51，反过来被压低",
                ([FadeIn(bl)], 0.5), ([Transform(rl, al), Transform(rv, av)], 0.7), ([Transform(gv, gvb)], 0.7),
                extra=0.5)

        self.play(FadeOut(VGroup(v1, v2, n1, n2, b1, b2, t1, t2, ratio, bl)), run_time=0.4)
        w1 = left_at(M("E[ b · ∇log π ] = b · Σ_y π(y)·∇log π(y)", 24), x0, 2.3)
        w2 = left_at(M("= b · Σ_y ∇π(y) = b · ∇ Σ_y π(y) = b · ∇1 = 0", 24, VC), x0, 1.55)
        w3 = left_at(T("基线项的期望恒为 0：怎么选 b 都不改梯度方向", 24, OC), x0, 0.75)
        for m in (w1, w2, w3):
            fit(m, 7.9)
            left_at(m, x0, m.get_center()[1])
        self.sq("基线项的期望是 b·∇Σπ = b·∇1 = 0：减掉它不改方向，只去噪声",
                ([FadeIn(w1, shift=DOWN * 0.1)], 0.6), ([FadeIn(w2, shift=DOWN * 0.1)], 0.6), ([FadeIn(w3)], 0.5),
                extra=0.5)
        iv = T("PPO 用 Critic 估 b，GRPO 用同一题的组均值", 26, OC, weight=BOLD)
        fit(iv, 7.9)
        left_at(iv, x0, -0.3)
        self.sq("面试：基线不改期望、只降方差。PPO 用 Critic 估，GRPO 用组均值",
                ([FadeIn(iv, shift=UP * 0.1)], 0.6))
        self.wipe()

    # ================================================================ 2
    def s2(self):
        self.section("PPO 的四个零件，和它们的显存账", "2")
        specs = [("① 重要性比 ρ", "一批数据多用几次", QC), ("② clip", "一步别走太远", KC),
                 ("③ Critic + GAE", "估逐 token 优势", OC), ("④ KL 惩罚", "别离 SFT 太远", SC)]
        cards = VGroup(*[card(a, b, c, 3.0, 1.12).move_to([-4.8 + 3.2 * i, 2.15, 0]) for i, (a, b, c) in enumerate(specs)])
        self.sq("PPO 在策略梯度上加了四个零件：ρ 和 clip 留到第 4 节，KL 到第 5 节",
                ([LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in cards], lag_ratio=0.25)], 1.4))

        tx = [-2.15 + 1.2 * i for i in range(6)]
        ys = [1.2, 0.66, 0.12, -0.42, -0.96, -1.5, -2.04]
        names = ["token", "V(s_t)", "r_t", "δ_t", "A：λ = 0", "A：λ = 0.95", "A：λ = 1"]
        lcol = [INK2, OC, VC, INK, QC, PURPLE, SC]
        labs = VGroup(*[X(n, 22, c) for n, c in zip(names, lcol)])
        for l, y in zip(labs, ys):
            l.move_to([-3.2 - l.width / 2, y, 0])

        def row(vals, y, color, nd=1, hl=None, hc=None):
            g = VGroup()
            for j, (v, x) in enumerate(zip(vals, tx)):
                s = v if isinstance(v, str) else f(v, nd)
                fill = heat(hc or color, 0.6) if hl is not None and j in hl else PANEL2
                g.add(cell(s, w=1.05, h=0.44, size=22, fill=fill, color=INK).move_to([x, y, 0]))
            return g

        rtok = row([f"t{i + 1}" for i in range(6)], ys[0], INK2)
        rv = row(VAL, ys[1], OC)
        rr = row(RTOK, ys[2], VC, nd=0, hl=[5])
        self.sq("③ Critic：V(s_t) 预测从第 t 个 token 往后还能拿多少分",
                ([Indicate(cards[2], color=OC, scale_factor=1.05)], 0.6),
                ([FadeIn(labs[:3]), LaggedStart(*[FadeIn(c) for c in [*rtok, *rv, *rr]], lag_ratio=0.03)], 1.2))
        rd = row(DELTA, ys[3], INK, hl=[2], hc=OC)
        self.sq("奖励只在最后给 1。逐 token 算 TD 误差：δ_t = r_t + V(s_t+1) − V(s_t)",
                ([FadeIn(labs[3]), LaggedStart(*[FadeIn(c, shift=DOWN * 0.1) for c in rd], lag_ratio=0.1)], 1.2),
                extra=0.5)
        r0 = row(DELTA, ys[4], QC, hl=[2])
        self.sq("λ = 0 时 A = δ：让 V 从 0.3 跳到 0.8 的第 3 个 token 功劳最大",
                ([FadeIn(labs[4]), LaggedStart(*[FadeIn(c, shift=DOWN * 0.1) for c in r0], lag_ratio=0.08)], 1.0),
                extra=0.3)
        r95 = row(GAE95, ys[5], PURPLE, nd=3)
        r1 = row(gae(1.0), ys[6], SC)
        self.sq("λ = 1 时 A = 1 − V，不靠 Critic 但方差大；λ = 0.95 介于两者",
                ([FadeIn(labs[6]), LaggedStart(*[FadeIn(c) for c in r1], lag_ratio=0.06)], 0.8),
                ([FadeIn(labs[5]), LaggedStart(*[FadeIn(c) for c in r95], lag_ratio=0.06)], 0.8), extra=0.7)
        self.wipe()

        ttl = T("7B 模型的显存（不含激活）", 26, INK, weight=BOLD).move_to([0, 2.45, 0])
        u = 9.4 / 252
        x0 = -4.9

        def stack(parts, y):
            g = VGroup(); x = x0
            for name, gbv, c in parts:
                w = gbv * u
                r = Rectangle(width=w, height=0.66, stroke_color=BG, stroke_width=2, fill_color=c, fill_opacity=0.85)
                r.move_to([x + w / 2, y, 0])
                t = M(f"{name}{gbv}", 22, BG).move_to(r)
                fit(t, w * 0.9)
                g.add(VGroup(r, t)); x += w
            return g

        ppo = stack([("Actor ", GB_TRAIN, QC), ("Critic ", GB_TRAIN, OC), ("", GB_FROZEN, XC), ("", GB_FROZEN, SC)], 1.45)
        lp = T("PPO", 26, INK, weight=BOLD).move_to([-5.75, 1.45, 0])
        tp = M(f"{PPO_GB} GB", 26, INK).next_to(ppo, RIGHT, buff=0.2)
        leg = VGroup(T("灰：参考模型 14 GB（冻结）", 22, XC), T("粉：奖励模型 14 GB（冻结）", 22, SC)).arrange(RIGHT, buff=0.8)
        leg.move_to([0, -0.85, 0])
        by1 = T("训练的模型 16 字节/参数：bf16 权重 2 + 梯度 2 + fp32 主权重 4 + Adam 两个状态 8", 22, INK)
        by2 = T("冻结的模型只存 bf16 权重：2 字节/参数", 22, INK)
        fit(by1, 12.4)
        by1.move_to([0, -1.5, 0]); by2.move_to([0, -2.05, 0])
        self.sq("代价：四个模型同时在显存里。训练的每参数 16 字节，冻结的 2 字节",
                ([FadeIn(ttl), FadeIn(lp), LaggedStart(*[GrowFromEdge(p, LEFT) for p in ppo], lag_ratio=0.2)], 1.2),
                ([FadeIn(tp), FadeIn(leg), FadeIn(by1), FadeIn(by2)], 0.6), extra=0.7)
        grpo = stack([("Policy ", GB_TRAIN, QC), ("", GB_FROZEN, XC), ("", GB_FROZEN, SC)], 0.35)
        lg = T("GRPO", 26, INK, weight=BOLD).move_to([-5.75, 0.35, 0])
        tg = M(f"{GRPO_GB} GB", 26, VC).next_to(grpo, RIGHT, buff=0.2)
        self.sq("7B 的 PPO 共 252 GB；删掉 112 GB 的 Critic，就是 140 GB",
                ([FadeIn(lg), LaggedStart(*[GrowFromEdge(p, LEFT) for p in grpo], lag_ratio=0.2)], 1.0),
                ([FadeIn(tg), Indicate(ppo[1], color=RED, scale_factor=1.04)], 0.7), extra=0.5)
        iv = interview("面试：PPO 贵在 Critic，和策略一样大、要训练要预热，只为估一个基线", y=-1.2)
        self.sq("面试：PPO 贵在 Critic，和策略一样大、要训练要预热，只为估基线",
                ([FadeOut(leg), FadeOut(by1), FadeOut(by2)], 0.3), ([FadeIn(iv, shift=UP * 0.1)], 0.6))
        self.wipe()

    # ================================================================ 3
    def s3(self):
        self.section("GRPO：用同一题的组均值代替 Critic", "3")
        prompt = box(3.4, 0.72, color=XC, label="3+4等于多少？", size=26).move_to([0, 2.4, 0])
        side = T("采样 G = 6 次", 24, INK2).next_to(prompt, RIGHT, buff=0.45)
        xs = [-5.0, -3.0, -1.0, 1.0, 3.0, 5.0]
        chips = VGroup(*[chip(a).move_to([x, 0.95, 0]) for a, x in zip(ANS, xs)])
        arrs = VGroup(*[arrow(prompt.get_bottom(), c.get_top(), color=MUTED, sw=2, tip=0.14) for c in chips])
        self.sq("GRPO：同一道题采 G = 6 条回答，互相比较，Critic 直接删掉",
                ([FadeIn(prompt), FadeIn(side), LaggedStart(*[GrowArrow(a) for a in arrs], lag_ratio=0.1),
                  LaggedStart(*[FadeIn(c, shift=DOWN * 0.3) for c in chips], lag_ratio=0.12)], 1.8))
        rule = T("规则奖励：回答恰好是「3+4=7」→ 1，否则 → 0", 24, OC).move_to([0, -1.45, 0])
        rws = VGroup(*[M(f"r = {int(v)}", 26, VC if v else INK2).move_to([x, 0.05, 0]) for v, x in zip(RW, xs)])
        good = SurroundingRectangle(VGroup(chips[0], rws[0]), color=VC, buff=0.12, corner_radius=0.1)
        bad = SurroundingRectangle(VGroup(chips[3], chips[4], rws[3], rws[4]), color=KC, buff=0.12, corner_radius=0.1)
        note = T("结果对，但没照抄题目", 22, KC).next_to(bad, DOWN, buff=0.12)
        self.sq("规则奖励：恰好输出「3+4=7」得 1。只有第 1 条拿分",
                ([FadeIn(rule, shift=UP * 0.2), LaggedStart(*[FadeIn(r, shift=DOWN * 0.2) for r in rws], lag_ratio=0.1)], 1.0),
                ([Create(good), Create(bad), FadeIn(note)], 0.7))
        self.wipe()

        formula = M("A_i = (r_i − mean(r)) / (std(r) + ε)", 26, QC).move_to([0.6, 2.5, 0])
        cx = [-2.6 + 1.35 * i for i in range(6)]
        lab = lambda s, y: T(s, 22, INK2).move_to([-4.75, y, 0])
        l_ans, l_r, l_a = lab("回答", 1.8), lab("奖励 r", 1.2), lab("优势 A", -1.3)
        anst = VGroup(*[M(a, 22).move_to([x, 1.8, 0]) for a, x in zip(ANS, cx)])
        rcells = VGroup(*[cell(f"{int(v)}", w=0.9, h=0.5, size=22, fill=(heat(VC, 0.8) if v else PANEL2)).move_to([x, 1.2, 0])
                          for v, x in zip(RW, cx)])
        mean_t = M("mean = 1/6 ≈ 0.167", 24, OC).move_to([-2.0, 0.5, 0])
        std_t = M("std = √(1/6 × 5/6) = 0.3727", 24, OC).move_to([3.0, 0.5, 0])
        self.sq("均值 1/6 ≈ 0.167 当基线；总体标准差 √(1/6×5/6) = 0.3727",
                ([FadeIn(formula), FadeIn(l_ans), FadeIn(l_r), FadeIn(anst), FadeIn(rcells)], 0.8),
                ([FadeIn(mean_t)], 0.5), ([FadeIn(std_t)], 0.5), extra=0.5)
        base_y, sc = -1.3, 0.35
        zero = Line([cx[0] - 0.6, base_y, 0], [cx[-1] + 0.6, base_y, 0], color=LINE, stroke_width=2)
        bars, vals = VGroup(), VGroup()
        for a, x in zip(ADV, cx):
            b = bar(x, base_y, abs(a) * sc, 0.62, VC if a > 0 else KC, up=a > 0)
            bars.add(b)
            v = M(sg((1 - 1 / 6) / SD if a > 0 else (0 - 1 / 6) / SD, 3), 20, VC if a > 0 else KC)
            v.next_to(b, UP if a > 0 else DOWN, buff=0.08)
            vals.add(v)
        calc = VGroup(M("(1 − 0.167)/0.3727 = +2.24", 22, VC).move_to([-1.6, 0.0, 0]),
                      M("(0 − 0.167)/0.3727 = −0.45", 22, KC).move_to([3.7, 0.0, 0]))
        sumA = M("ΣA = 0", 24, OC).move_to([5.55, -1.3, 0])
        self.sq("答对的 A = (1 − 0.167)/0.3727 = +2.24，答错的各 −0.45，总和为 0",
                ([FadeIn(l_a), Create(zero), FadeIn(calc)], 0.6),
                ([GrowFromEdge(bars[0], DOWN), FadeIn(vals[0])], 0.6),
                ([LaggedStart(*[GrowFromEdge(b, UP) for b in bars[1:]], lag_ratio=0.1), FadeIn(vals[1:])], 0.8),
                ([FadeIn(sumA)], 0.4), extra=0.7)
        self.wipe(keep=[formula])


        rA = VGroup(T("小差距组", 24, INK), M("r = [0.9 1.0 0.9 1.0 0.9 1.0]", 24),
                    M("→  A = [−1.00 +1.00 −1.00 …]", 24, OC)).arrange(RIGHT, buff=0.35)
        fit(rA, 12.6).move_to([0, 1.55, 0])
        rA_n = T("mean = 0.95，std = 0.05：只差 0.1 的奖励，也被放大成 ±1", 22, OC).move_to([0, 0.95, 0])
        self.sq("除以 std 把每组拉到同一尺度：只差 0.1 的奖励，也被放大成 ±1",
                ([FadeIn(rA, shift=UP * 0.1)], 0.7), ([FadeIn(rA_n)], 0.5), extra=0.3)
        rB = VGroup(T("Dr. GRPO", 24, INK), M("A = r − mean(r)", 24),
                    M("→  +0.83  −0.17 …", 24, VC)).arrange(RIGHT, buff=0.35).move_to([0, 0.05, 0])
        rB_n = T("只减均值不除 std：太易、太难的题不再被放大", 22, VC).move_to([0, -0.55, 0])
        self.sq("Dr. GRPO 认为这会放大太易、太难的题，只减均值：+0.83、−0.17",
                ([FadeIn(rB, shift=UP * 0.1)], 0.7), ([FadeIn(rB_n)], 0.5), extra=0.3)
        allr = VGroup(T("全对组", 24, INK2), M("r = [1 1 1 1 1 1] → std = 0 → A = [0 0 0 0 0 0]", 24, INK)).arrange(RIGHT, buff=0.35)
        fit(allr, 12.6).move_to([0, -1.35, 0])
        nograd = T("ε = 1e-4 只是防止除以 0：这一组没有梯度，生成算力白花", 24, RED).move_to([0, -2.0, 0])
        self.sq("全对或全错：std = 0，A 全是 0，这一组没有梯度，算力白花",
                ([FadeIn(allr, shift=UP * 0.1)], 0.6), ([FadeIn(nograd)], 0.5), extra=0.3)
        self.wipe()

        ttl = T("单条答对率 p = 0.2 时，一组奖励全相同的概率 p^G + (1−p)^G", 24, INK).move_to([0, 2.3, 0])
        Gs = [2, 6, 16]
        gx = [-3.0, 0.0, 3.0]
        by, bsc = -1.2, 3.0
        gbars, gl = VGroup(), VGroup()
        for G, x in zip(Gs, gx):
            pz = PALL[G]
            b = bar(x, by, pz * bsc, 1.1, SC)
            v = M(f"{pz * 100:.0f}%", 26, SC).next_to(b, UP, buff=0.1)
            g = M(f"G = {G}", 24, INK).move_to([x, by - 0.38, 0])
            gbars.add(b); gl.add(VGroup(v, g))
        gline = Line([-4.2, by, 0], [4.2, by, 0], color=LINE, stroke_width=2)
        cost = VGroup(*[T(f"每题生成 {G} 条", 22, OC).move_to([x, by - 0.9, 0]) for G, x in zip(Gs, gx)])
        self.sq("答对率 20% 时一组全相同的概率：G=2 是 68%，G=6 是 26%，G=16 是 3%",
                ([FadeIn(ttl), Create(gline), LaggedStart(*[GrowFromEdge(b, DOWN) for b in gbars], lag_ratio=0.25), FadeIn(gl)], 1.6),
                ([LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cost], lag_ratio=0.2)], 0.6), extra=0.3)
        self.play(FadeOut(VGroup(ttl, gline, gbars, gl, cost)), run_time=0.4)
        i1 = T("面试：GRPO = 组均值当基线 + std 归一化，省掉 Critic", 28, OC, weight=BOLD).move_to([0, 1.0, 0])
        i2 = T("代价：每题采 G 条；全同组没梯度（DAPO 动态采样把它们丢掉补采）", 26, INK).move_to([0, 0.1, 0])
        fit(i1, 12.4); fit(i2, 12.4)
        self.sq("面试：组均值当基线，整条回答共享一个 A，省掉 Critic；代价是每题采 G 条",
                ([FadeIn(i1, shift=UP * 0.1)], 0.6), ([FadeIn(i2)], 0.5))
        self.wipe()

    # ================================================================ 4
    def s4(self):
        self.section("逐 token 的 ρ 与 clip：什么时候梯度被清零", "4")
        bsc3, bb = 2.6, -1.2
        b_old = bar(-5.0, bb, P_OLD * bsc3, 1.0, XC, op=0.55)
        b_new = bar(-3.6, bb, P_HI * bsc3, 1.0, QC)
        bl = Line([-5.8, bb, 0], [-2.8, bb, 0], color=LINE, stroke_width=2)
        v_old = M(f(P_OLD), 24, XC).next_to(b_old, UP, buff=0.1)
        v_new = M(f(P_HI), 24, QC).next_to(b_new, UP, buff=0.1)
        n_old = M("π_old", 24, XC).move_to([-5.0, bb - 0.38, 0])
        n_new = M("π_θ", 24, QC).move_to([-3.6, bb - 0.38, 0])
        ttl = T("回答「3+4=7」里的 token「4」", 24, INK).move_to([-4.3, 2.45, 0])
        f1 = left_at(M("ρ_t = π_θ(y_t) / π_old(y_t)", 26), -1.8, 1.7)
        f2 = left_at(M("= exp(log π_θ − log π_old)", 26), -1.8 + 4 * 0.2168, 1.05)
        f3 = left_at(VGroup(T("「4」：", 26, QC), M("ρ = 0.77 / 0.55 = 1.40", 26, QC)).arrange(RIGHT, buff=0.05), -1.8, 0.2)
        f4 = left_at(T("π_old 是采样那一刻的旧策略，不求梯度", 24, INK2), -1.8, -0.55)
        self.sq("每个 token 一个比值 ρ = π_θ/π_old：「4」从 0.55 涨到 0.77，ρ = 1.40",
                ([FadeIn(ttl), Create(bl), GrowFromEdge(b_old, DOWN), FadeIn(v_old), FadeIn(n_old)], 0.7),
                ([GrowFromEdge(b_new, DOWN), FadeIn(v_new), FadeIn(n_new)], 0.6),
                ([FadeIn(f1), FadeIn(f2)], 0.6), ([FadeIn(f3), FadeIn(f4)], 0.6), extra=0.3)
        self.wipe()

        top = M("L = min( ρ·A ,  clip(ρ, 0.8, 1.2)·A )", 26, INK).move_to([0.9, 2.55, 0])
        cxs, cys = [-1.45, 3.9], [0.85, -1.2]
        cw, chh = 5.25, 1.85
        hdr = VGroup(T("ρ = 1.40（概率涨了）", 24, QC).move_to([cxs[0], 1.98, 0]),
                     T("ρ = 0.60（概率降了）", 24, QC).move_to([cxs[1], 1.98, 0]))
        rlab = VGroup(VGroup(T("好回答", 24, VC), M("A = +2.24", 24, VC)).arrange(DOWN, buff=0.12).move_to([-5.4, cys[0], 0]),
                      VGroup(T("坏回答", 24, KC), M("A = −0.45", 24, KC)).arrange(DOWN, buff=0.12).move_to([-5.4, cys[1], 0]))
        frames = VGroup(*[RoundedRectangle(corner_radius=0.12, width=cw, height=chh, stroke_color=LINE, stroke_width=2,
                                           fill_color=PANEL, fill_opacity=1).move_to([x, y, 0]) for y in cys for x in cxs])
        self.sq("目标 min(ρA, clip(ρ)·A)，ε = 0.2。按 A 正负、ρ 涨跌分四种情况",
                ([FadeIn(top), FadeIn(hdr), FadeIn(rlab), LaggedStart(*[FadeIn(fr) for fr in frames], lag_ratio=0.15)], 1.2))

        def fill_cell(k, l1, l2, res, zeroed, sz=24):
            x, y = [(cxs[0], cys[0]), (cxs[1], cys[0]), (cxs[0], cys[1]), (cxs[1], cys[1])][k]
            a = M(l1, sz, INK).move_to([x, y + 0.55, 0])
            b = M(l2, sz, INK).move_to([x, y + 0.0, 0])
            c = VGroup(M(res, 24, OC), T("→ 梯度 0" if zeroed else "→ 梯度照常", 24, RED if zeroed else VC, weight=BOLD)
                       ).arrange(RIGHT, buff=0.2).move_to([x, y - 0.58, 0])
            for m in (a, b, c):
                fit(m, cw * 0.92)
            return VGroup(a, b, c)

        c11 = fill_cell(0, "ρA = 1.40 × 2.24 = 3.14", "clip·A = 1.2 × 2.24 = 2.69", "min = 2.69", True)
        self.sq("好回答、ρ = 1.40：ρA = 3.14 比裁剪项 2.69 大，min 取到常数 2.69，梯度 0",
                ([FadeIn(c11[0])], 0.5), ([FadeIn(c11[1])], 0.5), ([FadeIn(c11[2][0])], 0.4),
                ([FadeIn(c11[2][1]), Indicate(frames[0], color=RED, scale_factor=1.03)], 0.7), extra=0.3)
        c12 = fill_cell(1, "ρA = 0.60 × 2.24 = 1.34", "clip·A = 0.8 × 2.24 = 1.79", "min = 1.34", False)
        self.sq("好回答、ρ = 0.60：ρA = 1.34 更小，取它，梯度照常，把它拉回来",
                ([FadeIn(c12[0]), FadeIn(c12[1])], 0.6), ([FadeIn(c12[2])], 0.5), extra=0.3)
        c22 = fill_cell(3, "ρA = −0.45×0.60 = −0.27", "clip·A = −0.45×0.8 = −0.36", "min = −0.36", True, sz=22)
        self.sq("坏回答、ρ = 0.60：裁剪项 −0.36 更小，取到常数，梯度 0：已经压够了",
                ([FadeIn(c22[0]), FadeIn(c22[1])], 0.6), ([FadeIn(c22[2])], 0.5), extra=0.3)
        c21 = fill_cell(2, "ρA = −0.45×1.40 = −0.63", "clip·A = −0.45×1.2 = −0.54", "min = −0.63", False, sz=22)
        self.sq("坏回答、ρ = 1.40：ρA = −0.63 更小，取未裁剪项，梯度照常，继续往下压",
                ([FadeIn(c21[0]), FadeIn(c21[1])], 0.6), ([FadeIn(c21[2])], 0.5), extra=0.3)
        self.wipe()

        clipf = lambda r: min(max(r, 1 - EPS), 1 + EPS)
        obj, maps = VGroup(), []
        ftop = M("L = min(ρ·A, clip(ρ, 1−ε, 1+ε)·A)     ε = 0.2", 24, INK).move_to([0, 2.6, 0])
        for A, col, cxp, ttl in [(1, VC, -3.3, "A > 0（好回答）"), (-1, KC, 3.3, "A < 0（坏回答）")]:
            yr = (0, 2) if A > 0 else (-2, 0)
            FX, FY, FP = frame_map(cxp, 0.1, 5.4, 3.2, (0.3, 1.8), yr)
            maps.append((FX, FY, FP, A))
            band = Rectangle(width=FX(1.2) - FX(0.8), height=3.2, stroke_width=0, fill_color=QC, fill_opacity=0.12)
            band.move_to([(FX(0.8) + FX(1.2)) / 2, 0.1, 0])
            xa = Line(FP(0.3, 0), FP(1.8, 0), color=INK2, stroke_width=2)
            ya = Line(FP(0.3, yr[0]), FP(0.3, yr[1]), color=INK2, stroke_width=2)
            ticks = VGroup(*[M(f"{v:.1f}", 20, INK2).move_to([FX(v), -1.8, 0]) for v in [0.5, 0.8, 1.0, 1.2, 1.5]])
            rl = M("ρ", 22, INK2).move_to([FX(1.8) + 0.25, -1.8, 0])
            yt = VGroup(*[M(s, 20, INK2).move_to([FX(0.3) - 0.27, FY(v), 0]) for v, s in
                          ([(0, "0"), (1, "1"), (2, "2")] if A > 0 else [(0, "0"), (-1, "−1"), (-2, "−2")])])
            raw = DashedLine(FP(0.3, 0.3 * A), FP(1.8, 1.8 * A), color=MUTED, stroke_width=3, dash_length=0.12)
            cl = curve(lambda r: min(r * A, clipf(r) * A), 0.3, 1.8, FP, col, sw=6)
            tt = T(ttl, 24, col).move_to([cxp, 2.05, 0])
            obj.add(VGroup(band, xa, ya, ticks, rl, yt, raw, cl, tt))
        tL, tR = ValueTracker(0.5), ValueTracker(1.6)

        def mkdot(tr, idx, col):
            FX, FY, FP, A = maps[idx]
            return always_redraw(lambda: Dot(FP(tr.get_value(), min(tr.get_value() * A, clipf(tr.get_value()) * A)),
                                             radius=0.11, color=col).set_stroke(WHITE, 2))

        dL, dR = mkdot(tL, 0, VC), mkdot(tR, 1, KC)
        noteL = T("ρ > 1.2 变平：梯度 0", 24, VC).move_to([-3.3, -2.3, 0])
        noteR = T("ρ < 0.8 变平：梯度 0", 24, KC).move_to([3.3, -2.3, 0])
        self.sq("画成曲线：A > 0 时 ρ 过 1.2 变平，A < 0 时 ρ 低于 0.8 变平，平处梯度 0",
                ([FadeIn(ftop), *[FadeIn(g[:6]) for g in obj]], 0.6),
                ([*[Create(g[6]) for g in obj], *[Create(g[7]) for g in obj], *[FadeIn(g[8]) for g in obj]], 1.2),
                lambda: self.add(dL, dR),
                ([tL.animate.set_value(1.7), FadeIn(noteL)], 1.6), ([tR.animate.set_value(0.4), FadeIn(noteR)], 1.6))
        FXL, FYL, FPL, _ = maps[0]
        FXR, FYR, FPR, _ = maps[1]
        hl = VGroup(Line(FPL(0.3, 0.3), FPL(0.8, 0.8), color=OC, stroke_width=9),
                    Line(FPR(1.2, -1.2), FPR(1.8, -1.8), color=OC, stroke_width=9))
        hlt = VGroup(T("不裁剪", 22, OC).move_to(FPL(0.6, 1.1)), T("不裁剪", 22, OC).move_to(FPR(1.5, -0.8)))
        self.sq("取 min 是悲观下界：只裁对目标有利的方向，不利的一侧照常惩罚",
                ([Create(hl), FadeIn(hlt), tL.animate.set_value(0.6), tR.animate.set_value(1.5)], 1.6), extra=0.3)
        dL.clear_updaters(); dR.clear_updaters()
        self.wipe()

        my = myth("clip 限制的是奖励", ["clip 限的是这一步概率比 ρ 能走多远", "奖励和优势 A 一点没变，被裁的 token 只是这一步不再更新"])
        my.move_to([0, 1.3, 0])
        self.sq("常见误解：clip 限制的是奖励。其实它限的是这一步概率比能走多远",
                ([FadeIn(my, shift=UP * 0.1)], 0.7), extra=0.3)
        m1 = T("每批 rollout 只更新 1 次：π_θ = π_old → ρ ≡ 1 → clip 从不触发", 26, INK).move_to([0, -0.55, 0])
        m2 = T("同一批更新多次，或推理引擎的权重落后于训练时，clip 才起作用", 26, OC).move_to([0, -1.3, 0])
        fit(m1, 12.4); fit(m2, 12.4)
        self.sq("只更新一次时 π_θ = π_old，ρ ≡ 1，clip 不触发；多次更新或权重落后才起作用",
                ([FadeIn(m1)], 0.6), ([FadeIn(m2)], 0.5), extra=0.3)
        self.wipe()

    # ================================================================ 5
    def s5(self):
        self.section("KL 项：为什么要有，k3 怎么推", "5")
        pol = box(3.0, 0.82, color=QC, label="π_θ（训练中）", size=24).move_to([-4.6, 1.75, 0])
        ref = box(3.0, 0.82, color=XC, label="π_ref（冻结的 SFT）", size=24).move_to([-4.6, -0.35, 0])
        zz = [np.array([-4.6, 1.33, 0])]
        for i in range(1, 8):
            zz.append(np.array([-4.6 + (0.18 if i % 2 else -0.18), 1.33 - i * 0.16, 0]))
        zz.append(np.array([-4.6, 0.07, 0]))
        spring = VMobject().set_points_as_corners(zz).set_stroke(SC, 3)
        bkl = M("β · KL", 24, SC).move_to([-3.55, 0.7, 0])
        why = VGroup(T("奖励只看结果，模型可能为了刷分", 24, INK),
                     T("把语言、格式练坏，或钻奖励模型的空子", 24, INK),
                     T("KL 拉住它：离参考模型越远，罚得越多", 24, SC)).arrange(DOWN, buff=0.28, aligned_edge=LEFT)
        left_at(why, -2.0, 0.7)
        self.sq("KL 项把 π_θ 拴在冻结的 SFT 参考模型附近，防止为刷奖励练坏",
                ([FadeIn(pol), FadeIn(ref), Create(spring), FadeIn(bkl)], 0.9), ([FadeIn(why)], 0.6))
        my = myth("GRPO 没有参考模型", "删掉的是 Critic；参考模型还在，专门用来算 KL", w=11.0)
        my.move_to([0, -1.4, 0])
        self.sq("常见误解：GRPO 没有参考模型。删掉的是 Critic，参考模型还在算 KL",
                ([FadeIn(my, shift=UP * 0.1)], 0.6), extra=0.3)
        self.wipe()

        x0 = -6.3
        D1 = left_at(M("KL(π_θ‖π_ref) = E_y~π_θ[ log π_θ(y)/π_ref(y) ]", 22), x0, 2.45)
        D2 = left_at(VGroup(T("记", 24), M("r = π_ref/π_θ", 24, QC), M("→  k1 = −log r", 24)).arrange(RIGHT, buff=0.2), x0, 1.75)
        D2n = left_at(T("无偏，但单个值可能是负的", 22, KC), x0, 1.2)
        self.sq("记 r = π_ref/π_θ：KL 就是 −log r 在 π_θ 下的期望，k1 直接用它，可能为负",
                ([FadeIn(D1, shift=DOWN * 0.1)], 0.7), ([FadeIn(D2, shift=DOWN * 0.1)], 0.6), ([FadeIn(D2n)], 0.4), extra=0.3)
        D3 = left_at(M("E_π_θ[r − 1] = Σ_y π_θ(y)·π_ref(y)/π_θ(y) − 1", 22, INK), x0, 0.45)
        D3b = left_at(M("= Σ_y π_ref(y) − 1 = 1 − 1 = 0", 22, VC), x0 + 13 * 0.1834, -0.15)
        self.sq("加一项 r − 1：在 π_θ 下约掉分母，剩 Σπ_ref − 1 = 0，期望为 0",
                ([FadeIn(D3, shift=DOWN * 0.1)], 0.7), ([FadeIn(D3b, shift=DOWN * 0.1)], 0.7), extra=0.7)
        D4 = left_at(M("k3 = (r − 1) − log r     E[k3] = KL", 24, SC), x0, -0.9)
        self.sq("所以 k3 = (r − 1) − log r，期望和 k1 一样，仍然无偏",
                ([FadeIn(D4, shift=DOWN * 0.1)], 0.7), extra=0.3)
        FX, FY, FP = frame_map(4.75, -0.3, 3.4, 3.6, (0.2, 2.6), (-1.7, 1.7))
        xa = Line(FP(0.2, 0), FP(2.6, 0), color=INK2, stroke_width=2)
        ya = Line(FP(0.2, -1.7), FP(0.2, 1.7), color=INK2, stroke_width=2)
        xt = VGroup(*[M(s, 20, INK2).move_to([FX(v), FY(0) - 0.27, 0]) for v, s in [(1, "1"), (2, "2")]])
        xn = M("r", 22, INK2).move_to([FX(2.5), FY(0) - 0.27, 0])
        cl = curve(np.log, 0.2, 2.6, FP, QC, sw=5)
        cm = Line(FP(0.2, -0.8), FP(2.6, 1.6), color=SC, stroke_width=5)
        gap = Line(FP(2.2, np.log(2.2)), FP(2.2, 1.2), color=OC, stroke_width=6)
        lab1 = M("r − 1", 22, SC).move_to(FP(1.7, 1.25))
        lab2 = M("log r", 22, QC).move_to(FP(2.3, 0.35))
        lab3 = M("k3", 22, OC).next_to(gap, RIGHT, buff=0.1)
        tdot = Dot(FP(1, 0), radius=0.08, color=WHITE)
        D5 = left_at(M("log r ≤ r − 1   →   k3 ≥ 0", 24, OC), x0, -1.65)
        self.sq("又因为 log r ≤ r − 1，切线永远在曲线上方：k3 每一项都 ≥ 0",
                ([Create(xa), Create(ya), FadeIn(xt), FadeIn(xn), Create(cl)], 0.8),
                ([Create(cm), FadeIn(lab1), FadeIn(lab2), FadeIn(tdot)], 0.7), ([Create(gap), FadeIn(lab3), FadeIn(D5)], 0.6),
                extra=0.7)
        self.wipe()

        rows = [["", "π_θ", "π_ref", "r", "log r", "k1", "k3"]]
        for i, (pt, pr, r, lr, k1, k3) in enumerate(KROWS):
            rows.append([f"token {i + 1}", f(pt), f(pr), f(r, 3), f(lr, 3), f(k1, 3), f(k3, 3)])
        colx = [-5.2 + 1.7 * j for j in range(7)]
        colw = [1.62] * 7
        cols = [[INK] * 7 for _ in rows]
        cols[2][5] = KC
        for i in range(1, 4):
            cols[i][6] = SC
        tbl = grid_table(rows, colx, colw, 2.4, 0.6, size=22, colors=cols)
        hl = SurroundingRectangle(VGroup(tbl[2][5], tbl[2][6]), color=KC, buff=0.05, corner_radius=0.08)
        self.sq("算三个 token：第 2 个 r = 1.5，k1 = −0.405 为负，k3 = 0.095 仍为正",
                ([LaggedStart(*[FadeIn(r) for r in tbl], lag_ratio=0.25)], 1.4), ([Create(hl)], 0.6), extra=0.7)
        st = T("从一对固定分布采 2 万个样本：真实 KL = 0.0504", 24, INK).move_to([0, -0.35, 0])
        srows = [["", "均值", "标准差", "最小值"], ["k1", *K1], ["k3", *K3]]
        scol = [[INK] * 4, [INK] * 4, [SC] * 4]
        stbl = grid_table(srows, [-3.3, -1.2, 0.9, 3.0], [1.9] * 4, -0.95, 0.55, size=22, colors=scol)
        self.sq("两万个样本：k1 标准差 0.31、会为负；k3 均值 0.0506、标准差 0.032",
                ([FadeIn(st)], 0.5), ([LaggedStart(*[FadeIn(r) for r in stbl], lag_ratio=0.25)], 1.0), extra=0.7)
        self.wipe()

        def flow(items, y):
            g = VGroup()
            xs = [-4.95, -1.65, 1.65, 4.95]
            for (s, c), x in zip(items, xs):
                g.add(box(2.7, 0.78, color=c, label=s, size=22).move_to([x, y, 0]))
            ar = VGroup(*[arrow(g[i].get_right(), g[i + 1].get_left(), buff=0.04, tip=0.14) for i in range(3)])
            return VGroup(g, ar)

        hP = T("PPO-RLHF", 24, INK, weight=BOLD).move_to([-5.3, 2.65, 0])
        fP = flow([("r_t − β·KL_t", SC), ("Critic + GAE", OC), ("优势 A_t", QC), ("−min(ρA, …)", INK2)], 2.0)
        hG = T("GRPO", 24, INK, weight=BOLD).move_to([-5.6, 1.15, 0])
        fG = flow([("规则或 RM 奖励 r", VC), ("组内优势 A", QC), ("−min(ρA, …)", INK2), ("+ β·k3（β = 0.1）", SC)], 0.5)
        self.sq("KL 放在哪：PPO-RLHF 扣进奖励再走 GAE；GRPO 直接把 β·k3 加在 loss 上",
                ([FadeIn(hP), FadeIn(fP)], 0.9), ([FadeIn(hG), FadeIn(fG)], 0.9), extra=0.7)
        my = myth("GRPO 的 KL 和 PPO 一样加在奖励里", "在 loss 里：不进优势、不被组内均值减掉，梯度直接作用在每个 token", w=12.0)
        my.move_to([0, -1.45, 0])
        self.sq("常见误解：GRPO 的 KL 也在奖励里。其实在 loss 里，不进组内优势",
                ([FadeIn(my, shift=UP * 0.1)], 0.6), extra=0.5)
        self.wipe()

    # ================================================================ 6
    def s6(self):
        self.section("loss 怎么平均：按句还是按 token", "6")
        fs = left_at(VGroup(T("按句", 24, OC, weight=BOLD), M("L = (1/G)Σ_i (1/|y_i|)Σ_t ℓ_i,t", 24, OC)).arrange(RIGHT, buff=0.3), -6.2, 2.45)
        ft = left_at(VGroup(T("按 token", 24, VC, weight=BOLD), M("L = Σ_i Σ_t ℓ_i,t / Σ_i |y_i|", 24, VC)).arrange(RIGHT, buff=0.3), -6.2, 1.8)
        fs_n = T("原版 GRPO：每条先除以自己的长度", 22, OC)
        fs_n.move_to([6.55 - fs_n.width / 2, 2.45, 0])
        ft_n = T("DAPO：除以全组的 token 总数", 22, VC)
        ft_n.move_to([6.55 - fs_n.width + ft_n.width / 2, 1.8, 0])
        self.sq("一组回答长短不一，逐 token 的 loss 有两种平均法",
                ([FadeIn(fs), FadeIn(fs_n)], 0.7), ([FadeIn(ft), FadeIn(ft_n)], 0.7), extra=0.5)
        base, hs = -1.15, 40.0
        sx0, sx1, lx0, lx1 = -5.6, -4.0, -3.3, 5.6

        def bars_for(ws, wl, cs, cl):
            a = bar((sx0 + sx1) / 2, base, ws * hs, sx1 - sx0, cs)
            b = bar((lx0 + lx1) / 2, base, wl * hs, lx1 - lx0, cl)
            return a, b

        bl = Line([sx0 - 0.2, base, 0], [lx1 + 0.2, base, 0], color=LINE, stroke_width=2)
        n1 = VGroup(M("20 token", 22, INK), T("答对", 22, INK), M("A = +1", 22, VC)).arrange(RIGHT, buff=0.15)
        n1 = VGroup(VGroup(M("20 token", 22, INK), T("答对", 22, INK)).arrange(RIGHT, buff=0.12), M("A = +1", 22, VC)).arrange(DOWN, buff=0.08)
        n1.move_to([(sx0 + sx1) / 2, base - 0.5, 0])
        n2 = VGroup(VGroup(M("100 token", 22, INK), T("答错", 22, INK)).arrange(RIGHT, buff=0.12), M("A = −1", 22, KC)).arrange(DOWN, buff=0.08)
        n2.move_to([(lx0 + lx1) / 2, base - 0.5, 0])
        ex = T("例：G = 2，短的答对、长的答错（柱高 = 每个 token 的权重）", 24, INK).move_to([0, 1.0, 0])
        self.sq("例子：G = 2，短的 20 token 答对 A = +1，长的 100 token 答错 A = −1",
                ([FadeIn(ex), Create(bl), FadeIn(n1), FadeIn(n2)], 0.8), extra=0.3)
        sa, la = bars_for(W_SEQ_S, W_SEQ_L, OC, OC)
        sv = M("1/40", 24, OC).next_to(sa, UP, buff=0.1)
        lv = M("1/200", 24, OC).next_to(la, UP, buff=0.1)
        self.sq("按句平均：先除自己的长度，短的每 token 1/40，长的只有 1/200",
                ([GrowFromEdge(sa, DOWN), GrowFromEdge(la, DOWN), FadeIn(sv), FadeIn(lv)], 1.0), extra=0.3)
        push = T("每 token：短的被推高 0.025，长而错的只被压 0.005，弱 5 倍", 24, OC).move_to([0, -2.3, 0])
        fit(push, 12.4)
        self.sq("乘上 A：短的每 token 推高 0.025，长而错的每 token 只压 0.005",
                ([FadeIn(push)], 0.6), extra=0.3)
        bias = T("错了就写长，惩罚被摊薄 → 回答越来越长：长度偏置", 26, RED, weight=BOLD).move_to([0.6, 0.45, 0])
        self.sq("错了就写长，惩罚被摊薄，模型越写越长：这就是长度偏置",
                ([FadeIn(bias, shift=UP * 0.1)], 0.5), ([Indicate(la, color=RED, scale_factor=1.02)], 0.6), extra=0.3)
        sb, lb = bars_for(W_TOK, W_TOK, VC, VC)
        sv2 = M("1/120", 24, VC).next_to(sb, UP, buff=0.1)
        lv2 = M("1/120", 24, VC).next_to(lb, UP, buff=0.1)
        push2 = T("整条合计：短的 +0.17，长而错的 −0.83；每个 token 一样重", 24, VC).move_to([0, -2.3, 0])
        fit(push2, 12.4)
        self.sq("按 token 平均：每个 token 都是 1/120，长而错的整条被压 −0.83",
                ([FadeOut(bias), Transform(sa, sb), Transform(la, lb), Transform(sv, sv2), Transform(lv, lv2),
                  Transform(push, push2)], 1.2), extra=0.5)
        self.wipe()
        d1 = T("Dr. GRPO：分母换成固定常数，同时去掉除以 std", 28, INK, weight=BOLD).move_to([0, 1.3, 0])
        d2 = T("按句平均 → 长度偏置；除以 std → 难度偏置", 28, OC).move_to([0, 0.4, 0])
        iv = interview("面试：说清两处偏置，以及 DAPO 的按 token 平均怎么修长度偏置", y=-0.7)
        self.sq("Dr. GRPO 再去掉除以 std。面试要说清两处偏置：长度和难度",
                ([FadeIn(d1)], 0.6), ([FadeIn(d2)], 0.5), ([FadeIn(iv)], 0.5), extra=0.3)
        self.wipe()

    # ================================================================ 7
    def s7(self):
        self.section("多轮工具调用：把工具输出 mask 掉", "7")
        segs = [("prompt", XC, 1.9, None), ("模型：tool_call", QC, 2.6, 1), ("工具返回", OC, 2.5, 0), ("模型：回答", QC, 3.0, 1)]
        x = -6.3; y = 1.6
        blocks = VGroup()
        for name, c, w, m in segs:
            b = box(w, 0.85, color=c, label=name, size=22, fill_opacity=0.22).move_to([x + w / 2, y, 0])
            blocks.add(b); x += w + 0.12
        ttl = T("一条轨迹：生成 → 工具返回 → 再生成", 24, INK).move_to([0, 2.55, 0])
        self.sq("多轮 Agent：生成工具调用 → 工具返回结果 → 再生成回答",
                ([FadeIn(ttl), LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in blocks], lag_ratio=0.3)], 1.4))
        mrow = VGroup()
        for b, (name, c, w, m) in zip(blocks, segs):
            if m is None:
                mrow.add(T("不在补全里", 22, INK2).move_to([b.get_center()[0], 0.75, 0]))
                continue
            n = int(w / 0.36)
            g = VGroup(*[M(str(m), 22, VC if m else RED) for _ in range(n)]).arrange(RIGHT, buff=0.12)
            fit(g, w - 0.2).move_to([b.get_center()[0], 0.75, 0])
            mrow.add(g)
        cnt = T("补全 70 个 token：模型生成 48 个 → mask 1；工具返回 22 个 → mask 0", 24, INK).move_to([0, -0.05, 0])
        fit(cnt, 12.4)
        self.sq("补全 70 个 token：模型生成的 48 个 mask 记 1，工具返回的 22 个记 0",
                ([LaggedStart(*[FadeIn(m) for m in mrow], lag_ratio=0.2)], 1.0), ([FadeIn(cnt)], 0.5), extra=0.3)
        crs = cross(blocks[2], RED, 4)
        why = T("工具返回不是策略采样的：训它 = 教模型编造工具结果", 24, RED).move_to([0, -0.85, 0])
        fit(why, 12.4)
        self.sq("工具返回不是策略采样的，训它等于教模型编造结果：不算 loss、不算 KL",
                ([Create(crs)], 0.6), ([FadeIn(why)], 0.5), extra=0.3)
        ctx = CurvedArrow(blocks[2].get_top() + UP * 0.05, blocks[3].get_top() + UP * 0.05, angle=-1.2, color=OC,
                          stroke_width=3, tip_length=0.18)
        ctxl = T("但它留在上下文里：后面的 token 都以它为条件", 24, OC).move_to([0, -1.65, 0])
        self.sq("但它留在上下文里，后面每个 token 都以它为条件",
                ([FadeOut(ttl), Create(ctx)], 0.6), ([FadeIn(ctxl)], 0.5), extra=0.3)
        self.wipe()

        ids = ["a", "b", "c", "d", "e"]
        idx = [-4.0 + 1.6 * i for i in range(5)]
        lt = VGroup(T("token", 24, INK2).move_to([-5.9, 1.9, 0]), T("logits", 24, INK2).move_to([-5.9, 0.1, 0]))
        trow = VGroup(*[cell(s, w=1.1, h=0.56, size=24).move_to([x, 1.9, 0]) for s, x in zip(ids, idx)])
        lrow = VGroup(*[cell(f"t={i}", w=1.3, h=0.56, size=22).move_to([x, 0.1, 0]) for i, x in enumerate(idx)])
        arrs = VGroup(*[arrow(lrow[i].get_top(), trow[i + 1].get_bottom(), color=QC, sw=3, tip=0.16) for i in range(4)])
        sh = T("位置 t 的 logits 预测第 t+1 个 token：mask 也要往前挪一位", 24, OC).move_to([0, -1.0, 0])
        fit(sh, 12.4)
        self.sq("实现时会错一位：位置 t 的 logits，预测的是第 t+1 个 token，所以 mask 要前移",
                ([FadeIn(lt), FadeIn(trow), FadeIn(lrow)], 0.7), ([LaggedStart(*[GrowArrow(a) for a in arrs], lag_ratio=0.15)], 0.8),
                ([FadeIn(sh)], 0.4), extra=0.3)
        self.wipe()

        env = VGroup(*[box(1.36, 0.75, color=PURPLE, label=f"记忆库 {i + 1}", size=22).move_to([-5.25 + 1.5 * i, 1.9, 0]) for i in range(8)])
        r8 = VGroup(*[M(f"r = {int(v)}", 22, VC if v else KC).move_to([-5.25 + 1.5 * i, 1.05, 0]) for i, v in enumerate(R8)])
        a8 = VGroup(*[M(sg(a), 22, VC if a > 0 else KC).move_to([-5.25 + 1.5 * i, 0.45, 0]) for i, a in enumerate(ADV8)])
        al = T("8 条里 7 条答对：A = +0.35，答错的 −2.47（这里 std 用无偏估计，除以 G − 1）", 24, INK).move_to([0, -0.4, 0])
        fit(al, 12.4)
        self.sq("G 条轨迹各带一份环境副本。实测 8 条 7 条对：A = +0.35 和 −2.47",
                ([LaggedStart(*[FadeIn(e) for e in env], lag_ratio=0.08)], 0.8), ([FadeIn(r8), FadeIn(a8)], 0.6),
                ([FadeIn(al)], 0.4), extra=0.5)
        iv = interview("面试：多轮 RL = 工具输出 mask 掉 + 环境可复制可重置 + 按 token 平均", y=-1.55)
        self.sq("面试：多轮 RL 要做三件事，mask 工具输出、环境可复制重置、按 token 平均",
                ([FadeIn(iv, shift=UP * 0.1)], 0.6))
        self.wipe()

    # ================================================================ 8
    def s8(self):
        self.section("训练时盯什么，面试怎么答", "8")
        names = [("奖励", VC), ("KL", SC), ("长度", OC), ("熵", PURPLE), ("有效组比例", QC)]
        chips = VGroup(*[chip(n, w=1.9 if len(n) < 4 else 2.4, color=c, size=24) for n, c in names]).arrange(RIGHT, buff=0.3)
        chips.move_to([0, 2.45, 0])

        def panel(cx, title, vals, yr, color, fmtf):
            FX, FY, FP = frame_map(cx, -0.45, 3.3, 2.1, (50, 300), yr)
            t = T(title, 24, color).move_to([cx, 1.35, 0])
            ax = Line(FP(50, yr[0]), FP(300, yr[0]), color=INK2, stroke_width=2)
            ay = Line(FP(50, yr[0]), FP(50, yr[1]), color=INK2, stroke_width=2)
            pts = [FP(s, v) for s, v in zip(STEPS, vals)]
            ln = VMobject().set_points_as_corners(pts).set_stroke(color, 4)
            dots = VGroup(*[Dot(p, radius=0.06, color=color) for p in pts])
            v0 = M(fmtf(vals[0]), 22, color).next_to(dots[0], DOWN + RIGHT, buff=0.1)
            v1 = M(fmtf(vals[-1]), 22, color).next_to(dots[-1], UP, buff=0.12)
            xt = VGroup(M("50", 20, INK2).move_to([FX(50), FY(yr[0]) - 0.25, 0]), M("300", 20, INK2).move_to([FX(300), FY(yr[0]) - 0.25, 0]))
            st = M("step", 20, INK2).move_to([cx, FY(yr[0]) - 0.25, 0])
            return VGroup(t, ax, ay, ln, dots, v0, v1, xt, st)

        pR = panel(-4.3, "采样奖励", LOG_R, (0.1, 0.33), VC, lambda v: f"{v:.3f}")
        pV = panel(0.0, "有效组比例", LOG_VALID, (0.5, 0.92), QC, lambda v: f"{v * 100:.0f}%")
        pK = panel(4.3, "KL（k3）", LOG_KL, (0.0, 0.055), SC, lambda v: f"{v:.3f}")
        self.sq("训练时盯这几条：奖励、KL、长度、熵、有效组比例。看一次 300 步的实验",
                ([LaggedStart(*[FadeIn(c, shift=DOWN * 0.1) for c in chips], lag_ratio=0.15)], 0.9),
                ([FadeIn(pR[:3]), FadeIn(pV[:3]), FadeIn(pK[:3]), FadeIn(pR[7:]), FadeIn(pV[7:]), FadeIn(pK[7:])], 0.5))
        self.sq("奖励 0.154 → 0.285、有效组 61% → 84% 在升；KL 0.020 → 0.043，小而平稳",
                ([Create(pR[3]), FadeIn(pR[4]), FadeIn(pR[5:7]), Create(pV[3]), FadeIn(pV[4]), FadeIn(pV[5:7])], 1.2),
                ([Create(pK[3]), FadeIn(pK[4]), FadeIn(pK[5:7])], 1.0), extra=0.5)
        bad = T("学习率 ×10：KL 冲到约 1（约 50 倍），开始系统性抄错题，奖励几乎全 0", 24, RED, weight=BOLD)
        fit(bad, 12.4).move_to([0, -2.25, 0])
        self.sq("学习率放大 10 倍：KL 冲到约 1，系统性抄错题，奖励几乎全 0，爬不回来",
                ([FadeIn(bad, shift=UP * 0.1)], 0.5), ([Indicate(pK[0], color=RED)], 0.6), extra=0.3)
        self.wipe(keep=[chips])

        def sym(title, color, lines, cx):
            r = RoundedRectangle(corner_radius=0.14, width=6.0, height=3.3, stroke_color=color, stroke_width=2.2,
                                 fill_color=color, fill_opacity=0.1).move_to([cx, 0.05, 0])
            h = T(title, 28, color, weight=BOLD).move_to([cx, 1.3, 0])
            body = VGroup(*[T(s, 24, INK) for s in lines]).arrange(DOWN, buff=0.28, aligned_edge=LEFT)
            fit(body, 5.6).next_to(h, DOWN, buff=0.35)
            return VGroup(r, h, body)

        cL = sym("长度", OC, ["持续上涨：钻奖励的空子，", "或是按句平均的长度偏置", "突然骤降：学会了提前结束，", "检查 eos 和 mask"], -3.2)
        cE = sym("熵", PURPLE, ["掉到接近 0：熵塌缩", "组内回答都一样 → A 全为 0", "探索停了，奖励不再涨", "缓解：clip-higher（1.28）"], 3.2)
        self.sq("长度持续上涨是钻空子或长度偏置；熵掉到 0 是塌缩，组内答案一样、A 全 0",
                ([FadeIn(cL), Indicate(chips[2], color=OC)], 0.8), ([FadeIn(cE), Indicate(chips[3], color=PURPLE)], 0.8),
                extra=1.0)
        self.wipe()

        rows = [["", "PPO", "GRPO"],
                ["优势怎么估", "Critic + GAE，逐 token", "组内均值 / std，整条共享"],
                ["训练的模型", "Actor + Critic", "只有 Policy"],
                ["冻结的模型", "参考 + 奖励模型", "参考 + 奖励模型（或规则）"],
                ["每题采样", "1 条", "G 条"],
                ["KL 放哪", "扣进奖励，经 GAE", "直接加在 loss 上"]]
        cols = [[INK] * 3 for _ in rows]
        for i in range(1, 6):
            cols[i][0] = INK2; cols[i][1] = OC; cols[i][2] = VC
        tbl = grid_table(rows, [-4.6, -0.6, 4.0], [3.2, 4.4, 4.6], 2.45, 0.78, size=24, colors=cols)
        self.sq("面试问 PPO 和 GRPO 的区别，可以按这张表一行一行答",
                ([LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in tbl], lag_ratio=0.2)], 1.6), extra=0.3)
        h1 = SurroundingRectangle(tbl[1], color=QC, buff=0.04, corner_radius=0.08)
        h2 = SurroundingRectangle(VGroup(tbl[2], tbl[4]), color=OC, buff=0.04, corner_radius=0.08)
        self.sq("核心是优势怎么估；GRPO 省掉 Critic，代价是每题采 G 条",
                ([Create(h1)], 0.6), ([ReplacementTransform(h1, h2)], 0.6), extra=0.5)
        self.wipe()
