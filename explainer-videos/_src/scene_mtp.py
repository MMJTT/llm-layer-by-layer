import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math

if os.environ.get("MTP_DRAFT"):          # fast drafts: common.py pins 1280x720/30 at import
    config.pixel_width, config.pixel_height, config.frame_rate = 854, 480, 15

SUBS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

# =====================================================================================
# numbers
# =====================================================================================
# ---- section 1: the 8-token sentence
SEQ = list("我爱吃苹果和梨。")                     # t1..t8, T = 7
T7 = len(SEQ) - 1
assert T7 == 7
N_D1 = T7 + (T7 - 1)
N_D2 = T7 + (T7 - 1) + (T7 - 2)
assert (N_D1, N_D2) == (13, 18)

# ---- section 2: illustrative branch for the parallel head (made-up probabilities)
P_T1 = {"苹": 0.6, "梨": 0.4}
CE_FLOOR = -sum(p * math.log(p) for p in P_T1.values())
assert f"{CE_FLOOR:.2f}" == "0.67"

# ---- section 3: V3 sizes (d = 7168, pre-training length 4K, vocab 129280)
D_V3, T_V3, V_V3 = 7168, 4096, 129280
assert 2 * D_V3 == 14336
MK = D_V3 * 2 * D_V3
assert MK == 102_760_448 and f"{MK / 1e8:.2f}" == "1.03"
LOGITS = (T_V3 - 1) * V_V3
assert LOGITS == 529_401_600 and f"{LOGITS / 1e8:.2f}" == "5.29"

# ---- section 4: alignment table (t1..t6, T = 5) and the notebook's causality check
TOK = list("我爱吃苹果。")
T5 = len(TOK) - 1
assert [T5 - k for k in range(3)] == [5, 4, 3]
NB_SHAPES = {0: (3, 10, 32), 1: (3, 9, 32), 2: (3, 8, 32)}     # B = 3, T = 10, d = 32
assert all(NB_SHAPES[k][1] == 10 - k for k in range(3))
# change ids[:, 6] (= t7); per-position max |Δlogits| as printed (%.0e, i.e. one significant figure)
CAUSAL = {0: [0, 0, 0, 0, 0, 0, 2, 0.08, 0.06, 0.09],
          1: [0, 0, 0, 0, 0, 1, 0.9, 0.2, 0.1],
          2: [0, 0, 0, 0, 2, 0.9, 0.7, 0.1]}
for k, row in CAUSAL.items():
    assert len(row) == 10 - k
    first = next(p for p, v in enumerate(row) if v > 0)      # 0-based position
    assert first + k == 6                                      # depth k at position p reads t_{p+k}


# ---- section 5: the site animation's toy numbers (same RNG, seed and draw order; d = 4, vocab 6)
def _imul(a, b):
    return (a * b) & 0xffffffff


def _rng(seed):
    st = [seed & 0xffffffff]

    def r():
        st[0] = (st[0] + 0x6D2B79F5) & 0xffffffff
        z = st[0]
        z = _imul(z ^ (z >> 15), z | 1)
        z = (z ^ ((z + _imul(z ^ (z >> 7), z | 61)) & 0xffffffff)) & 0xffffffff
        return ((z ^ (z >> 14)) & 0xffffffff) / 4294967296
    return r


_r = _rng(2024)


def _gauss():
    u = max(1e-9, _r()); v = _r()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


def _randM(n, m, sd):
    return np.array([[float(f"{_gauss() * sd:.2f}") for _ in range(m)] for _ in range(n)])


EMB = _randM(6, 4, 0.8); H0 = _randM(5, 4, 1.4); M1 = _randM(4, 8, 0.45)
WQ, WK, WV, WO = (_randM(4, 4, 0.5) for _ in range(4))
W1 = _randM(4, 8, 0.4); W2 = _randM(8, 4, 0.4); WH = _randM(6, 4, 0.5)
_rms = lambda v: v / np.sqrt((v ** 2).mean(-1, keepdims=True) + 1e-6)


def _softmax(a):
    e = np.exp(a - a.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


_gelu = lambda x: 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
HN = _rms(H0[:4]); EF = EMB[[1, 2, 3, 4]]; EN = _rms(EF)
CAT = np.concatenate([HN, EN], 1)
HP = CAT @ M1.T                                   # h'^1 = M1 [RMSNorm(h); RMSNorm(Emb)]
_AN = _rms(HP)
_SC = (_AN @ WQ) @ (_AN @ WK).T / 2
_SC[np.triu_indices(4, 1)] = -np.inf
_X2 = HP + _softmax(_SC) @ (_AN @ WV) @ WO
H1 = _X2 + _gelu(_rms(_X2) @ W1) @ W2
P1 = _softmax(_rms(H1) @ WH.T)
P0 = _softmax(_rms(H0) @ WH.T)
CE0 = -np.log(P0[range(5), [1, 2, 3, 4, 5]])
CE1 = -np.log(P1[range(4), [2, 3, 4, 5]])
LMAIN = CE0.sum() / 5; L1 = CE1.sum() / 5; LTOT = LMAIN + 0.3 / 1 * L1
# values checked against the animation's own JS run
assert [f"{v:.2f}" for v in H0[0]] == ["0.36", "0.69", "-2.42", "0.66"]
assert [f"{v:.2f}" for v in EMB[1]] == ["-0.29", "0.21", "0.83", "-0.92"]
RMS_H = math.sqrt((H0[0] ** 2).mean()); RMS_E = math.sqrt((EMB[1] ** 2).mean())
assert f"{RMS_H:.2f}" == "1.31" and f"{RMS_E:.2f}" == "0.64"
assert all(abs(math.sqrt((v ** 2).mean()) - 1) < 1e-5 for v in (HN[0], EN[0]))
assert [f"{v:.2f}" for v in HN[0]] == ["0.27", "0.53", "-1.84", "0.50"]
assert [f"{v:.2f}" for v in EN[0]] == ["-0.45", "0.33", "1.29", "-1.43"]
assert [f"{v:.2f}" for v in HP[0]] == ["-0.84", "-0.51", "0.70", "-0.26"]
assert [f"{v:.2f}" for v in H1[0]] == ["1.87", "-0.90", "2.92", "-1.10"]
P11 = [round(v, 3) for v in P1[0]]
assert P11 == [0.137, 0.351, 0.175, 0.159, 0.093, 0.084] and abs(sum(P11) - 1) < 0.002
assert f"{-math.log(P1[0][2]):.2f}" == "1.74" == f"{-math.log(0.175):.2f}"
CE0R = [round(v, 3) for v in CE0]; CE1R = [round(v, 3) for v in CE1]
assert CE0R == [2.228, 1.913, 2.652, 2.711, 3.771] and CE1R == [1.741, 1.241, 2.573, 3.029]
assert f"{sum(CE0R):.3f}" == "13.275" and f"{sum(CE0R) / 5:.3f}" == "2.655" == f"{LMAIN:.3f}"
assert f"{sum(CE1R):.3f}" == "8.584" and f"{sum(CE1R) / 5:.3f}" == "1.717" == f"{L1:.3f}"
assert f"{2.655 + 0.3 * 1.717:.3f}" == "3.170" == f"{LTOT:.3f}"
assert f"{sum(CE1R) / 4:.3f}" == "2.146"
# random init, B = 3, T = 10, V = 32, D = 2
NB_L = (3.6671, 3.2235, 2.7917); LN32 = math.log(32)
assert f"{LN32:.3f}" == "3.466" and NB_L[1] < LN32 and NB_L[2] < LN32
assert f"{NB_L[1] / 0.9:.2f}" == "3.58" and f"{NB_L[2] / 0.8:.2f}" == "3.49"
NAIVE_ERR = ("4.8e-7", "2.4e-7")                 # 4.77e-07, 2.38e-07
# λ schedule (V3 §4.2)
LAM = [(10.0, 0.3), (4.8, 0.1)]
assert f"{sum(n * l for n, l in LAM) / sum(n for n, _ in LAM):.3f}" == "0.235"

# ---- section 6: toy experiment
ACC_D0 = [0.872, 0.945, 0.821]; ACC_D1 = [0.774, 0.929, 0.792]; MTP_ACC = [0.981, 0.940, 0.939]
LM_D0 = [1.882, 1.731, 2.000]; LM_D1 = [2.072, 1.769, 2.089]
assert f"{sum(ACC_D0) / 3:.3f}" == "0.879"          # D = 1 mean printed 0.831 (from unrounded per-seed values)
assert abs(sum(ACC_D1) / 3 - 0.831) < 0.001
assert f"{sum(LM_D0) / 3:.3f}" == "1.871" and f"{sum(LM_D1) / 3:.3f}" == "1.977"
SPREAD = [max(a) - min(a) for a in (ACC_D0, ACC_D1)]
GAP = [a - b for a, b in zip(ACC_D0, ACC_D1)]
assert [f"{v:.3f}" for v in SPREAD] == ["0.124", "0.155"] and [f"{v:.3f}" for v in GAP] == ["0.098", "0.016", "0.029"]
assert all(a > b for a, b in zip(ACC_D0, ACC_D1)) and min(MTP_ACC) > max(ACC_D1)
SAMPLE = [8, 7, 27, 10, 0, "|", 8, 7, 27, 10, 0, ";", 5, 1, 19, "|", 5, 1, 19, ";"]
DET = [False] * 6 + [True] * 6 + [False] * 4 + [True] * 4
assert len(SAMPLE) == len(DET) == 20

# ---- section 7: inference
DEPLOY, DROPPED = 60_528, 32_496
SPEC = [(0.453, 735, 1.415), (0.529, 704, 1.477), (0.570, 691, 1.505)]
N_FW_GREEDY = 40 * 26
assert N_FW_GREEDY == 1040 and 3 * 40 == 120
for p, fw, tpf in SPEC:
    assert f"{1040 / fw:.3f}" == f"{tpf:.3f}" and tpf < 1 + p
RAND_P, RAND_TPF = 0.021, 1.020
assert (1 + 0.85, 1 + 0.90) == (1.85, 1.9)

# ---- section 8: one V3 MTP module (official config)
_c = dict(d=7168, h=128, ql=1536, kvl=512, nope=128, rope=64, vd=128, nr=256, ns=1, inter=2048, topk=8, V=129280)
MLA_P = (_c["d"] * _c["ql"] + _c["ql"] + _c["ql"] * _c["h"] * (_c["nope"] + _c["rope"])
         + _c["d"] * (_c["kvl"] + _c["rope"]) + _c["kvl"] + _c["kvl"] * _c["h"] * (_c["nope"] + _c["vd"])
         + _c["h"] * _c["vd"] * _c["d"])
EXPERT = 3 * _c["d"] * _c["inter"]
MOE_P = (_c["nr"] + _c["ns"]) * EXPERT + _c["nr"] * _c["d"]
NORMS = 5 * _c["d"]
UNIQUE = MLA_P + MOE_P + MK + NORMS
EMB_P = _c["V"] * _c["d"]
ACT = MLA_P + (_c["topk"] + _c["ns"]) * EXPERT + _c["nr"] * _c["d"] + MK + NORMS
assert f"{MLA_P / 1e9:.3f}" == "0.187" and f"{MOE_P / 1e9:.3f}" == "11.320" and f"{EXPERT / 1e6:.1f}" == "44.0"
assert f"{MK / 1e9:.3f}" == "0.103" and f"{UNIQUE / 1e9:.2f}" == "11.61" and f"{EMB_P / 1e9:.3f}" == "0.927"
assert f"{ACT / 1e9:.2f}" == "0.69" and f"{(ACT + EMB_P) / 37e9:.1%}" == "4.4%" and f"{1 / 61:.1%}" == "1.6%"
assert 671 + 14 == 685 and abs(UNIQUE / 11.5e9 - 1) < 0.011


# =====================================================================================
# helpers
# =====================================================================================
def n2(v, nd=2):
    return f"{v:.{nd}f}".replace("-", "−")


def cellb(txt, color=XC, w=0.82, h=0.72, size=28, dashed=False, fill=0.16, tcolor=INK):
    if dashed:
        r = DashedVMobject(RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2.5),
                           num_dashes=22)
    else:
        r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2.5,
                             fill_color=color, fill_opacity=fill)
    t = T(txt, size, tcolor)
    if t.width > w * 0.88:
        t.scale_to_fit_width(w * 0.88)
    t.move_to(r)
    return VGroup(r, t)


def vrow(vals, color, w=0.8, h=0.52, size=22, vmax=2.5, nd=2):
    fills = [[heat(color, abs(v), 0, vmax) for v in vals]]
    return matrix([[n2(v, nd) for v in vals]], w=w, h=h, size=size, fills=fills)[0]


def box2(w, h, color, l1, l2, fo=0.18, size=24):
    r = box(w, h, color=color, fill_opacity=fo)
    g = VGroup(T(l1, size, INK), T(l2, size, INK)).arrange(DOWN, buff=0.08).move_to(r)
    if g.width > w * 0.92:
        g.scale_to_fit_width(w * 0.92)
    return VGroup(r, g)


def card(head, lines, color, head_color=None, size=28, width=None):
    h = T(head, size=26, color=head_color or color, weight=BOLD)
    body = [T(l, size=size, color=c) for l, c in lines]
    g = VGroup(h, *body).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
    if width is not None and g.width > width:
        g.scale_to_fit_width(width)
    fr = SurroundingRectangle(g, color=color, buff=0.28, corner_radius=0.12, stroke_width=2.5)
    fr.set_fill(PANEL, opacity=0.96)
    return VGroup(fr, g)


def misc(wrong, right, width=11.5):
    return card("常见误解", [("错：" + wrong, INK), ("对：" + right, VC)], RED, width=width)


def interview(*lines, width=11.5):
    return card("面试这样答", [(l, INK) for l in lines], OC, width=width)


def frame_map(cx, cy, w, h, xr, yr):
    x0, y0 = cx - w / 2, cy - h / 2
    X = lambda v: x0 + (v - xr[0]) / (xr[1] - xr[0]) * w
    Y = lambda v: y0 + (v - yr[0]) / (yr[1] - yr[0]) * h
    return X, Y, (lambda a, b: np.array([X(a), Y(b), 0.0]))


def struck(label, color=RED, w=2.6, h=0.8, size=24):
    b = box(w, h, color=color, label=label, size=size, fill_opacity=0.1)
    s = Line(b.get_left() + RIGHT * 0.15, b.get_right() + LEFT * 0.15, color=color, stroke_width=4)
    return VGroup(b, s)


def hbar(x0, y, val, scale, color, h=0.42, op=0.85):
    w = max(0.02, val * scale)
    return Rectangle(width=w, height=h, stroke_width=0, fill_color=color, fill_opacity=op).move_to([x0 + w / 2, y, 0])


def ralign(mob, x, y):
    mob.move_to([0, y, 0]); mob.align_to([x, 0, 0], RIGHT)
    return mob


def lalign(mob, x, y):
    mob.move_to([0, y, 0]); mob.align_to([x, 0, 0], LEFT)
    return mob


def xmark(m, color=RED):
    return VGroup(Line(m.get_corner(UL), m.get_corner(DR), color=color, stroke_width=4),
                  Line(m.get_corner(DL), m.get_corner(UR), color=color, stroke_width=4))


# =====================================================================================
class MTPVideo(Explainer):
    VIDEO_NAME = "mtp"

    def sayq(self, text, first, *rest, extra=0.0):
        """One caption, several animation phases in sequence; total time = max(reading time, animations)."""
        t0 = self.renderer.time
        anims, rt = first
        self.say(text, *anims, run_time=rt, hold=0.01)
        for anims, rt in rest:
            self.play_more(*anims, run_time=rt)
        left = reading_time(text) + extra - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        s0, e0, txt = self.caps[-1]
        self.caps[-1] = (s0, self.renderer.time, txt)

    def construct(self):
        only = os.environ.get("MTP_ONLY")      # draft helper: MTP_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("MTP：一次多预测几个 token",
                            "从 next-token 到 V3 的顺序模块：形状、对齐、loss、推理")
        secs = [self.s1, self.s2, self.s3, self.s4, self.s5, self.s6, self.s7, self.s8]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "next-token 每个位置 1 个目标；MTP 再多预测 tᵢ₊₂…",
            "并行头不知道中间 token；V3 顺序模块吃真实 tᵢ₊ₖ",
            "两路 RMSNorm → 拼接 → Mₖ → TRMₖ，共享 Emb 与输出头",
            "深度 k 只有 T − k 个位置；Lₖ 除以 T，再乘 λ/D",
            "小模型上不一定有用：多跑种子，看规模",
            "推理：丢掉，或当草稿头，E = 1 + p，V3 实测 1.8×",
        ])

    # ------------------------------------------------------------------ 1
    def s1(self):
        self.section("next-token 教了什么、没教什么", "1")
        xs = [-5.075 + 1.45 * i for i in range(8)]
        Y0 = 0.75
        toks = VGroup(*[cellb(c, XC, w=0.9, h=0.8).move_to([x, Y0, 0]) for c, x in zip(SEQ, xs)])
        up = VGroup(*[CurvedArrow(toks[i].get_top() + UP * 0.05, toks[i + 1].get_top() + UP * 0.05, angle=-PI / 2,
                                  color=QC, stroke_width=3, tip_length=0.16) for i in range(7)])
        c1 = T("next-token：每个位置 1 个目标，共 7 个", 26, QC)
        lalign(c1, -6.3, 2.65)
        self.say("位置 i 只预测下一个 tᵢ₊₁：8 个 token，7 个目标。",
                 LaggedStart(*[FadeIn(t) for t in toks], lag_ratio=0.08),
                 LaggedStart(*[Create(a) for a in up], lag_ratio=0.1), FadeIn(c1), run_time=2.2)
        loc = T("局部搭配，浅层就能学会", 26, OC)
        lalign(loc, 1.3, 2.65)
        self.say("很多目标靠局部搭配就能猜对，比如「苹」后面是「果」。",
                 FadeIn(loc), up[3].animate.set_color(OC), toks[3][0].animate.set_stroke(OC, width=4),
                 toks[4][0].animate.set_stroke(OC, width=4), run_time=1.0)
        q = DashedVMobject(CurvedArrow(toks[2].get_bottom() + DOWN * 0.05, toks[4].get_bottom() + DOWN * 0.05,
                                       angle=PI / 2.6, color=INK2, stroke_width=3, tip_length=0.16), num_dashes=18)
        ql = T("？loss 从不问这一条", 26, INK).move_to([xs[3], -0.75, 0])
        self.say("可 loss 从不问位置 3：两步之后是什么？",
                 Create(q), FadeIn(ql), run_time=1.0)
        dn = VGroup(*[CurvedArrow(toks[i].get_bottom() + DOWN * 0.05, toks[i + 2].get_bottom() + DOWN * 0.05,
                                  angle=PI / 2.6, color=KC, stroke_width=3, tip_length=0.16) for i in range(6)])
        self.say("MTP 让每个位置再多猜一步 tᵢ₊₂：多出 6 个目标。",
                 FadeOut(q), FadeOut(ql), LaggedStart(*[Create(a) for a in dn], lag_ratio=0.1), run_time=1.8)
        cnt = VGroup(
            box(3.4, 0.8, color=QC, label="next-token：7", size=26),
            box(3.6, 0.8, color=KC, label="D = 1：7 + 6 = 13", size=26),
            box(4.4, 0.8, color=PURPLE, label="D = 2：7 + 6 + 5 = 18", size=26),
        ).arrange(RIGHT, buff=0.3).move_to([0, -1.75, 0])
        self.say("D = 1 共 13 个，D = 2 共 18 个；每多一个深度，序列短一格。",
                 LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cnt], lag_ratio=0.3), run_time=1.6, extra=0.8)
        self.wipe()
        why = card("V3 论文给的理由（原文用的是 may）",
                   [("训练信号更密，可能提高数据效率", INK), ("可能让表示提前规划，更好地预测后面的 token", INK),
                    ("这是动机，不是定理", KC)], QC, width=11.5).move_to([0, 1.35, 0])
        iv = interview("MTP 首先是训练目标：每个位置多预测更远的 token",
                       "推理时当草稿头做加速，是附带的用法").move_to([0, -1.25, 0])
        self.say("V3 的说法：信号更密，可能让表示提前规划；是动机，不是定理。", FadeIn(why, shift=UP * 0.2),
                 run_time=0.8)
        self.say("面试一句话：MTP 首先是训练目标，推理加速是附带用法。", FadeIn(iv, shift=UP * 0.2), run_time=0.8)

    # ------------------------------------------------------------------ 2
    def s2(self):
        self.section("Gloeckle 并行头：只能对 t+1 取平均", "2")
        LX = -3.7
        hx = [LX - 1.6, LX, LX + 1.6]
        trunk = box(4.6, 0.75, color=XC, label="共享主干：t₁…tₜ → zₜ", size=24).move_to([LX, -1.2, 0])
        heads = VGroup(*[box(1.35, 0.75, color=QC, label=f"头 {k + 1}", size=24).move_to([x, 0.2, 0])
                         for k, x in enumerate(hx)])
        unemb = box(4.6, 0.65, color=VC, label="共享 unembedding", size=24).move_to([LX, 1.4, 0])
        outs = VGroup(*[T(f"tₜ₊{s}", 28, INK).move_to([x, 2.5, 0]) for s, x in zip("₁₂₃", hx)])
        note = T("每个头 = 1 层 Transformer", 24, QC).move_to([LX, -2.15, 0])
        a1 = VGroup(*[arrow(trunk.get_top() + RIGHT * (x - LX) * 0.6, h.get_bottom(), color=INK2) for x, h in zip(hx, heads)])
        a2 = VGroup(*[arrow(h.get_top(), [x, unemb.get_bottom()[1], 0], color=INK2) for x, h in zip(hx, heads)])
        a3 = VGroup(*[arrow([x, unemb.get_top()[1], 0], o.get_bottom(), color=INK2) for x, o in zip(hx, outs)])
        self.say("Gloeckle 等人：共享主干算出 zₜ，上面并排挂 n 个独立的头。",
                 FadeIn(trunk), *[GrowArrow(a) for a in a1], FadeIn(heads), FadeIn(note), run_time=1.6)
        self.say("头 i 预测 tₜ₊ᵢ；各头只看 zₜ，互不依赖，能并行。",
                 *[GrowArrow(a) for a in a2], FadeIn(unemb), *[GrowArrow(a) for a in a3], FadeIn(outs), run_time=1.6)
        self.say("问题在头 2：它不知道 tₜ₊₁ 是什么。", heads[1][0].animate.set_stroke(RED, width=5),
                 outs[1].animate.set_color(RED), run_time=0.8)

        root = box(1.6, 0.7, color=XC, label="我爱吃", size=26).move_to([1.2, 1.7, 0])
        b1 = cellb("苹", QC).move_to([3.3, 2.45, 0]); b2 = cellb("梨", QC).move_to([3.3, 0.95, 0])
        c1 = cellb("果", KC).move_to([5.5, 2.45, 0]); c2 = cellb("。", KC).move_to([5.5, 0.95, 0])
        ab = VGroup(arrow(root.get_right(), b1.get_left(), color=QC), arrow(root.get_right(), b2.get_left(), color=QC))
        ac = VGroup(arrow(b1.get_right(), c1.get_left(), color=KC), arrow(b2.get_right(), c2.get_left(), color=KC))
        pl = VGroup(M("0.6", 24, QC).move_to([2.2, 2.45, 0]), M("0.4", 24, QC).move_to([2.2, 0.95, 0]))
        cl = VGroup(M("1.0", 24, KC).move_to([4.4, 2.72, 0]), M("1.0", 24, KC).move_to([4.4, 1.22, 0]))
        hdr = VGroup(T("tₜ₊₁", 26, QC).move_to([3.3, 0.3, 0]), T("tₜ₊₂", 26, KC).move_to([5.5, 0.3, 0]))
        self.sayq("比如「我爱吃」后：60%「苹」、40%「梨」，各自的下一个是确定的。",
                  ([FadeIn(root), GrowArrow(ab[0]), GrowArrow(ab[1]), FadeIn(b1), FadeIn(b2), FadeIn(pl), FadeIn(hdr[0])], 1.2),
                  ([GrowArrow(ac[0]), GrowArrow(ac[1]), FadeIn(c1), FadeIn(c2), FadeIn(cl), FadeIn(hdr[1])], 1.0))
        bt = T("头 2 最好也只能学成：", 24, INK)
        lalign(bt, 1.0, -0.4)
        BX = 2.0
        brs = VGroup()
        for y, ch, p in ((-1.05, "果", 0.6), (-1.7, "。", 0.4)):
            brs.add(cellb(ch, KC, w=0.55, h=0.5, size=24).move_to([BX - 0.45, y, 0]), hbar(BX, y, p, 4.0, KC),
                    M(f"{p:.1f}", 24, KC).move_to([BX + p * 4.0 + 0.4, y, 0]))
        ce = T(f"交叉熵至少 {CE_FLOOR:.2f}；知道 tₜ₊₁ 就能到 0", 24, RED)
        lalign(ce, 1.0, -2.3)
        self.say(f"头 2 只能学成平均：果 0.6、句号 0.4，交叉熵至少 {CE_FLOOR:.2f}。",
                 FadeIn(bt), LaggedStart(*[FadeIn(b) for b in brs], lag_ratio=0.1), FadeIn(ce), run_time=1.4, extra=0.6)
        right = VGroup(root, b1, b2, c1, c2, ab, ac, pl, cl, hdr, bt, brs, ce)
        paper = card("论文报告", [("n = 4：推理最多快 3 倍", INK), ("13B：HumanEval +12%，MBPP +17%", INK),
                                  ("小模型上反而不如 baseline", RED)], QC, width=6.0).move_to([3.4, 0.5, 0])
        self.say("论文：n = 4 推理快到 3 倍，13B 代码题更好；但小模型上更差。",
                 FadeOut(right), FadeIn(paper, shift=UP * 0.2), run_time=0.9, extra=0.5)
        self.wipe()
        iv = interview("并行头：共享 zₜ，各头独立、可以并行", "缺点：头 k 不知道中间的 tₜ₊₁…，只能对它们取平均",
                       "V3 改成顺序模块，把真实的中间 token 喂进去")
        self.say("面试：并行头看不到中间 token，只能学平均。",
                 FadeIn(iv, shift=UP * 0.2), run_time=0.8)

    # ------------------------------------------------------------------ 3
    def s3(self):
        self.section("V3 顺序模块：每个部件和形状", "3")
        YH, YE, YM = 2.3, 0.85, 1.575
        hin = box(2.1, 0.75, color=XC, label="hᵏ⁻¹ᵢ", size=28).move_to([-5.45, YH, 0])
        ein = box(2.1, 0.75, color=VC, label="Emb(tᵢ₊ₖ)", size=26).move_to([-5.45, YE, 0])
        hn = box(1.55, 0.75, color=KC, label="hnorm", size=24).move_to([-3.35, YH, 0])
        en = box(1.55, 0.75, color=KC, label="enorm", size=24).move_to([-3.35, YE, 0])
        cat = box2(1.05, 1.3, INK2, "拼接", "2d", fo=0.1).move_to([-1.7, YM, 0])
        mk = box2(1.05, 1.3, KC, "Mₖ", "2d→d").move_to([-0.3, YM, 0])
        trm = box(1.25, 1.3, color=KC, label="TRMₖ", size=26).move_to([1.2, YM, 0])
        nrm = box(1.0, 1.3, color=KC, label="norm", size=24).move_to([2.7, YM, 0])
        head = box2(1.3, 1.3, VC, "输出", "头").move_to([4.05, YM, 0])
        pred = T("tᵢ₊ₖ₊₁", 30, INK).move_to([5.75, YM, 0])
        nxt = T("hᵏᵢ → 下一深度", 24, INK).move_to([1.2, 2.78, 0])
        A = lambda a, b, c=INK2: arrow(a, b, color=c, buff=0.06)
        ar_in = [A(hin.get_right(), hn.get_left()), A(ein.get_right(), en.get_left(), VC)]
        ar_cat = [A(hn.get_right(), cat.get_left() + UP * 0.35), A(en.get_right(), cat.get_left() + DOWN * 0.35)]
        ar_mk = A(cat.get_right(), mk.get_left()); ar_trm = A(mk.get_right(), trm.get_left())
        ar_up = A(trm.get_top(), nxt.get_bottom())
        ar_out = [A(trm.get_right(), nrm.get_left()), A(nrm.get_right(), head.get_left()), A(head.get_right(), pred.get_left(), VC)]

        ttl = T("V3 尺寸，深度 k = 1：d = 7168，T = 4096，V = 129280", 26, INK)
        lalign(ttl, -6.3, -0.4)
        shp = [None]
        sub = [None]

        def set_shape(txt, color=INK):
            new = M(txt, 26, color)
            if new.width > 12.4:
                new.scale_to_fit_width(12.4)
            lalign(new, -6.3, -1.2)
            an = [FadeIn(new)] if shp[0] is None else [FadeOut(shp[0]), FadeIn(new)]
            shp[0] = new
            return an

        def set_note(txt, color=OC):
            new = lalign(T(txt, 26, color), -6.3, -2.0)
            an = [FadeIn(new)] if sub[0] is None else [FadeOut(sub[0]), FadeIn(new)]
            sub[0] = new
            return an

        self.say("V3 换成顺序模块。第 k 个模块吃两样：hᵏ⁻¹ᵢ 和 Emb(tᵢ₊ₖ)。",
                 FadeIn(hin), FadeIn(ein), FadeIn(ttl),
                 *set_shape("h⁰ 取前 T−1 行：[B, 4095, 7168]    Emb：[B, 4095, 7168]"), run_time=1.2)
        self.say("tᵢ₊ₖ 是真实的未来 token；Emb 表和主模型共享。",
                 Indicate(ein, color=VC), *set_note("Emb 与主模型共享，MTP 不存自己的 embedding", VC), run_time=1.2)
        self.say("两路各过 RMSNorm：深层残差流和查表向量的尺度差很多。",
                 FadeIn(hn), FadeIn(en), *[GrowArrow(a) for a in ar_in],
                 *set_note("官方权重里叫 hnorm、enorm", KC), run_time=1.2)
        self.say("拼成 2d，再乘 Mₖ 投回 d；直接相加只是 Mₖ = [I, I] 的特例。",
                 *[GrowArrow(a) for a in ar_cat], FadeIn(cat), GrowArrow(ar_mk), FadeIn(mk),
                 *set_shape("[B, 4095, 14336] → Mₖ（7168 × 14336）→ [B, 4095, 7168]"),
                 *set_note(f"Mₖ 有 7168 × 14336 ≈ {MK / 1e8:.2f} 亿个参数，官方叫 eh_proj"), run_time=1.4, extra=0.5)
        self.say("再过一个 Transformer 块，和主模型的层同结构：MLA 加 MoE。",
                 GrowArrow(ar_trm), FadeIn(trm), *set_shape("TRMₖ：[B, 4095, 7168] → hᵏ：[B, 4095, 7168]"),
                 *set_note("块内是因果注意力：位置 i 只看位置 ≤ i", KC), run_time=1.2)
        self.say("hᵏ 一路交给下一深度，一路过 norm 和共享输出头，预测 tᵢ₊ₖ₊₁。",
                 GrowArrow(ar_up), FadeIn(nxt), *[GrowArrow(a) for a in ar_out], FadeIn(nrm), FadeIn(head), FadeIn(pred),
                 *set_shape("输出头 7168 → 129280：logits [B, 4095, 129280]"),
                 *set_note("输出头与主模型共享，官方叫 shared_head", VC), run_time=1.4)
        self.say(f"代价：每个深度多一份 logits，每条序列约 {LOGITS / 1e8:.2f} 亿个数。",
                 *set_note(f"每个深度多一份 [T − k, V] 的 logits：≈ {LOGITS / 1e8:.2f} 亿个 / 条", RED), run_time=0.8)
        leg = VGroup(
            VGroup(Square(0.3, color=VC, fill_color=VC, fill_opacity=0.5), T("与主模型共享：Emb、输出头", 26, VC)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.3, color=KC, fill_color=KC, fill_opacity=0.5), T("每个深度自有：3 个 norm、Mₖ、TRMₖ", 26, KC)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, buff=0.35, aligned_edge=LEFT)
        lalign(leg, -6.3, -1.25)
        self.say("绿色与主模型共享；橙色是每个深度自有的参数。",
                 FadeOut(shp[0]), FadeOut(sub[0]), FadeOut(ttl), FadeIn(leg), run_time=1.0)
        self.wipe()
        iv = interview("两路各自 RMSNorm → 拼接 → Mₖ 投影 → 一个 Transformer 块",
                       "Emb 和输出头与主模型共享；Mₖ、TRMₖ、norm 每个深度自有",
                       "预测 tᵢ₊ₖ₊₁ 时已知真实的 tᵢ₊₁…tᵢ₊ₖ：完整因果链")
        self.say("面试：两路 RMSNorm、拼接、Mₖ 投影、一个块、共享输出头。", FadeIn(iv, shift=UP * 0.2), run_time=0.8)

    # ------------------------------------------------------------------ 4
    def s4(self):
        self.section("对齐表：每个深度用哪个标签", "4")
        cx = [-0.85 + 1.05 * i for i in range(5)]
        LABX = -1.5
        CW, CH = 0.86, 0.6

        def rlabel(s, y, c):
            t = T(s, 24, c)
            if t.width > 4.7:
                t.scale_to_fit_width(4.7)
            return ralign(t, LABX, y)

        Y = dict(hdr=2.75, inp=2.05, m=1.25, e1=0.35, l1=-0.35, e2=-1.25, l2=-1.95)
        hdr = VGroup(rlabel("位置 i", Y["hdr"], INK), *[M(str(i + 1), 24, INK).move_to([x, Y["hdr"], 0]) for i, x in enumerate(cx)])
        inp = VGroup(rlabel("输入 tᵢ", Y["inp"], INK), *[cellb(TOK[i], XC, w=CW, h=CH, size=26).move_to([x, Y["inp"], 0]) for i, x in enumerate(cx)])

        def trow(lab, shift, y, col):
            cells = VGroup()
            for i, x in enumerate(cx):
                j = i + shift
                if j < len(TOK):
                    cells.add(cellb(TOK[j], col, w=CW, h=CH, size=26).move_to([x, y, 0]))
                else:
                    cells.add(cellb("t" + str(j + 1).translate(SUBS), MUTED, w=CW, h=CH, size=24, dashed=True,
                                    tcolor=INK).move_to([x, y, 0]))
            return VGroup(rlabel(lab, y, col), cells)

        def erow(lab, shift, y, n):
            cells = VGroup()
            for i, x in enumerate(cx[:n]):
                cells.add(cellb(TOK[i + shift], VC, w=CW, h=CH, size=26, fill=0.08).move_to([x, y, 0]))
            return VGroup(rlabel(lab, y, VC), cells)

        mrow = trow("主模型 标签 tᵢ₊₁", 1, Y["m"], QC)
        e1 = erow("深度 1 输入 Emb(tᵢ₊₁)", 1, Y["e1"], 4)
        l1 = trow("深度 1 标签 tᵢ₊₂", 2, Y["l1"], KC)
        e2 = erow("深度 2 输入 Emb(tᵢ₊₂)", 2, Y["e2"], 3)
        l2 = trow("深度 2 标签 tᵢ₊₃", 3, Y["l2"], PURPLE)
        cn = [T("5 个", 28, QC).move_to([5.0, Y["m"], 0]), T("4 个", 28, KC).move_to([5.0, Y["l1"], 0]),
              T("3 个", 28, PURPLE).move_to([5.0, Y["l2"], 0])]
        self.say("对齐表：t₁…t₆，T = 5。主模型 5 个位置都有标签 tᵢ₊₁。",
                 FadeIn(hdr), FadeIn(inp), FadeIn(mrow[0]),
                 LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in mrow[1]], lag_ratio=0.15), FadeIn(cn[0]), run_time=1.8)
        self.sayq("深度 1：加上 Emb(tᵢ₊₁)，标签错到 tᵢ₊₂；位置 5 的 t₇ 不存在，只剩 4 个。",
                  ([FadeIn(e1[0]), LaggedStart(*[FadeIn(c) for c in e1[1]], lag_ratio=0.15),
                    FadeIn(l1[0]), LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in l1[1]], lag_ratio=0.15)], 1.6),
                  ([Create(xmark(l1[1][4])), FadeIn(cn[1])], 0.6))
        tk = T("深度 k：T − k 个", 26, INK)
        ralign(tk, 6.5, Y["hdr"])
        self.say("深度 2 再错一位，剩 3 个：深度 k 有 T − k 个位置。",
                 FadeIn(e2[0]), LaggedStart(*[FadeIn(c) for c in e2[1]], lag_ratio=0.15),
                 FadeIn(l2[0]), LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in l2[1]], lag_ratio=0.15),
                 FadeIn(cn[2]), FadeIn(tk), run_time=1.6)
        self.play_more(*[Create(xmark(c)) for c in l2[1][3:]], run_time=0.5)
        hl1 = VGroup(SurroundingRectangle(VGroup(e1[1][0], l1[1][0]), color=OC, buff=0.07, corner_radius=0.08),
                     SurroundingRectangle(inp[1][0], color=OC, buff=0.07, corner_radius=0.08))
        self.say("深度 1 第 1 列：h⁰₁ 读过「我」，加 Emb(爱)，预测「吃」。", *[Create(h) for h in hl1], run_time=0.8)
        hl2 = VGroup(SurroundingRectangle(VGroup(inp[1][0], inp[1][1]), color=OC, buff=0.07, corner_radius=0.08),
                     SurroundingRectangle(mrow[1][1], color=OC, buff=0.07, corner_radius=0.08))
        self.say("见过 t₁、t₂，和主模型在位置 2 一样多：这就是完整因果链。",
                 ReplacementTransform(hl1[1], hl2[0]), Create(hl2[1]), run_time=1.0, extra=0.6)
        self.wipe()

        code = VGroup(
            M("h = main.hidden(ids[:, :T])   # h⁰：[B, T, d]", 24, INK),
            M("e = main.emb(ids[:, k:T])     # Emb(tᵢ₊ₖ)：[B, T−k, d]", 24, VC),
            M("h = mtp_k(h[:, :T−k], e)      # hᵏ：[B, T−k, d]", 24, KC),
            M("y = ids[:, k+1:]              # 标签：[B, T−k]", 24, OC),
        ).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        if code.width > 12.4:
            code.scale_to_fit_width(12.4)
        code.move_to([0, 1.7, 0])
        cbg = SurroundingRectangle(code, color=LINE, buff=0.25, corner_radius=0.12).set_fill(PANEL, 0.9)
        tbl = VGroup(
            T("B = 3、T = 10、d = 32 时：", 26, INK),
            M("深度 1：Emb (3, 9, 32) → h¹ (3, 9, 32)，标签 (3, 9)", 26, KC),
            M("深度 2：Emb (3, 8, 32) → h² (3, 8, 32)，标签 (3, 8)", 26, PURPLE),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        if tbl.width > 12.4:
            tbl.scale_to_fit_width(12.4)
        tbl.move_to([0, -1.35, 0])
        self.sayq("代码就是三个切片；T = 10 时，深度 1 长 9，深度 2 长 8。",
                  ([FadeIn(cbg), FadeIn(code)], 1.0), ([FadeIn(tbl, shift=UP * 0.15)], 0.6), extra=0.8)
        self.wipe()

        GX = [-3.0 + 0.92 * i for i in range(10)]
        GY = {0: 1.05, 1: 0.25, 2: -0.55}
        top = VGroup(*[M(str(i + 1), 24, INK).move_to([x, 1.75, 0]) for i, x in enumerate(GX)])
        tl = ralign(T("位置 i", 24, INK), -3.55, 1.75)
        rows = VGroup(); chg = VGroup(); labs = VGroup()
        for k in range(3):
            labs.add(ralign(T(["主模型", "深度 1", "深度 2"][k], 26, [QC, KC, PURPLE][k]), -3.55, GY[k]))
            for p, v in enumerate(CAUSAL[k]):
                c = cell("0" if v == 0 else f"{v:g}", w=0.84, h=0.62, size=22, fill=PANEL2)
                c.move_to([GX[p], GY[k], 0])
                rows.add(c)
                if v > 0:
                    chg.add(c)
        mark = VGroup(T("改这里：t₇", 26, RED), Arrow(UP * 0.2, DOWN * 0.3, color=RED, buff=0, stroke_width=4,
                                                       max_tip_length_to_length_ratio=0.4)).arrange(DOWN, buff=0.05)
        mark.move_to([GX[6], 2.5, 0])
        self.say("因果性检查：把 t₇ 换掉，看每个位置的输出变了多少。",
                 FadeIn(top), FadeIn(tl), FadeIn(labs), FadeIn(mark), LaggedStart(*[FadeIn(c) for c in rows], lag_ratio=0.02),
                 run_time=1.6)
        stair = T("深度 k 在位置 i 已读到 tᵢ₊ₖ：变化提前 k 格", 26, OC).move_to([0, -1.5, 0])
        zero = T("不该变的位置：变化精确为 0", 26, VC).move_to([0, -2.2, 0])
        self.say("主模型从位置 7 变，深度 1 早一格，深度 2 再早一格，其余精确为 0。",
                 *[c[0].animate.set_fill(RED, opacity=0.55) for c in chg], FadeIn(stair), FadeIn(zero), run_time=1.0, extra=0.6)
        self.wipe()
        iv = interview("深度 k 只有 T − k 个位置：位置 i 输入 tᵢ₊ₖ，预测 tᵢ₊ₖ₊₁",
                       "三个切片：h[:, :T−k]、ids[:, k:T]、ids[:, k+1:]",
                       "预测 tᵢ₊ₖ₊₁ 时见过的信息和普通 LM 一样多")
        self.say("面试：深度 k 有 T − k 个位置，输入 tᵢ₊ₖ，预测 tᵢ₊ₖ₊₁。", FadeIn(iv, shift=UP * 0.2), run_time=0.8)

    # ------------------------------------------------------------------ 5
    def s5(self):
        self.section("真实数字走一遍：从输入到 loss", "5")
        LX = -4.5
        CX0 = -4.3
        W = 0.8

        def row(vals, color, y, x0=CX0, vmax=2.5):
            r = vrow(vals, color, w=W, size=22, vmax=vmax)
            lalign(r, x0, y)
            return r

        Yr = [2.45, 1.6, 0.6, -0.4, -1.35]
        lh = ralign(T("h⁰₁", 28, XC), LX, Yr[0]); le = ralign(T("Emb(爱)", 26, VC), LX, Yr[1])
        rh = row(H0[0], XC, Yr[0]); re_ = row(EMB[1], VC, Yr[1])
        mh = lalign(M(f"RMS {RMS_H:.2f}", 24, OC), -0.8, Yr[0]); me = lalign(M(f"RMS {RMS_E:.2f}", 24, OC), -0.8, Yr[1])
        ah = arrow([0.9, Yr[0], 0], [1.35, Yr[0], 0], color=KC); ae = arrow([0.9, Yr[1], 0], [1.35, Yr[1], 0], color=KC)
        nh = row(HN[0], XC, Yr[0], x0=1.45); ne = row(EN[0], VC, Yr[1], x0=1.45)
        oh = lalign(M("RMS 1", 24, VC), 5.05, Yr[0]); oe = lalign(M("RMS 1", 24, VC), 5.05, Yr[1])
        self.sayq(f"代入 d = 4 的真实数字：两路均方根 {RMS_H:.2f} 和 {RMS_E:.2f}，RMSNorm 后都是 1。",
                  ([FadeIn(lh), FadeIn(le), FadeIn(rh), FadeIn(re_), FadeIn(mh), FadeIn(me)], 1.2),
                  ([GrowArrow(ah), GrowArrow(ae), FadeIn(nh), FadeIn(ne), FadeIn(oh), FadeIn(oe)], 1.0), extra=1.0)
        lc = ralign(T("拼接", 26, INK), LX, Yr[2])
        rc = row(np.concatenate([HN[0], EN[0]]), INK2, Yr[2])
        for i in range(4):
            rc[i][0].set_fill(heat(XC, abs(HN[0][i]), 0, 2.5)); rc[i + 4][0].set_fill(heat(VC, abs(EN[0][i]), 0, 2.5))
        dc = lalign(M("8 维", 24, INK), rc.get_right()[0] + 0.25, Yr[2])
        lp = ralign(T("h′¹₁", 28, KC), LX, Yr[3]); rp = row(HP[0], KC, Yr[3])
        dp = lalign(T("= M₁（4×8）× 拼接", 26, KC), rp.get_right()[0] + 0.25, Yr[3])
        l1_ = ralign(T("h¹₁", 28, KC), LX, Yr[4]); r1 = row(H1[0], KC, Yr[4], vmax=3.5)
        d1 = lalign(T("过 TRM₁（注意力 + FFN）", 26, KC), r1.get_right()[0] + 0.25, Yr[4])
        self.sayq("上下拼成 8 维，乘 4×8 的 M₁ 回到 4 维得到 h′¹₁，再过 TRM₁ 得到 h¹₁。",
                  ([TransformFromCopy(VGroup(nh, ne), rc), FadeIn(lc), FadeIn(dc)], 1.0),
                  ([FadeIn(lp), FadeIn(rp), FadeIn(dp)], 0.6), ([FadeIn(l1_), FadeIn(r1), FadeIn(d1)], 0.6), extra=0.5)
        self.wipe()

        XB, YB, PB = frame_map(-2.4, 0.45, 7.0, 3.2, (0, 6), (0, 0.4))
        ax = VGroup(Line(PB(0, 0), PB(6, 0), color=INK2, stroke_width=2))
        for v in (0.1, 0.2, 0.3, 0.4):
            ax.add(DashedLine(PB(0, v), PB(6, v), color=LINE, stroke_width=1.5, dash_length=0.08))
            ax.add(M(f"{v:.1f}", 20, INK2).move_to([XB(0) - 0.4, YB(v), 0]))
        bars = VGroup()
        for i, (ch, p) in enumerate(zip(TOK, P11)):
            col = OC if i == 2 else QC
            bars.add(Rectangle(width=0.75, height=YB(p) - YB(0), stroke_width=0, fill_color=col,
                               fill_opacity=0.9 if i == 2 else 0.45).move_to([XB(i + 0.5), (YB(p) + YB(0)) / 2, 0]))
            bars.add(M(f"{p:.3f}", 22, col).move_to([XB(i + 0.5), YB(p) + 0.22, 0]))
            bars.add(T(ch, 26, INK).move_to([XB(i + 0.5), YB(0) - 0.3, 0]))
        bt = T("P¹ 在位置 1：对 t₃ 的分布", 26, INK)
        lalign(bt, XB(0) - 0.6, 2.6)
        lab = T("标签「吃」", 26, OC).move_to([XB(2.5) + 0.35, YB(0.175) + 0.65, 0])
        self.say("过共享输出头：位置 1 对 t₃ 的分布，答案「吃」只有 0.175。",
                 FadeIn(ax), FadeIn(bt), LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in bars], lag_ratio=0.03),
                 FadeIn(lab), run_time=1.4)
        ce = VGroup(M("CE = −ln 0.175", 30, OC), M("   = 1.74", 30, OC), T("权重是随机的", 26, INK),
                    T("训练要把这一格推高", 26, INK)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        lalign(ce, 2.0, 0.9)
        self.say("这一格交叉熵 1.74；权重随机，训练就是把它推高。", FadeIn(ce), run_time=1.0)
        self.wipe()

        # ---- two loss rows
        CX = [-3.3 + 1.2 * i for i in range(5)]

        def lrow(vals, labs, y, col):
            g = VGroup()
            for v, lb, x in zip(vals, labs, CX):
                g.add(cell(f"{v:.3f}", w=1.08, h=0.6, size=24, fill=heat(col, v, 0, 5)).move_to([x, y, 0]))
                g.add(T(lb, 24, col).move_to([x, y + 0.55, 0]))
            return g

        Y1, Y2 = 2.0, 0.35
        r0 = lrow(CE0R, TOK[1:], Y1, QC)
        r1 = lrow(CE1R, TOK[2:], Y2, KC)
        n0 = ralign(T("主模型", 28, QC), -4.1, Y1); n1 = ralign(T("深度 1", 28, KC), -4.1, Y2)
        s0 = lalign(M("13.275 ÷ 5 = 2.655", 26, QC), 2.4, Y1)
        self.say("主模型 5 格，和 13.275，除以 5：L_main = 2.655。",
                 FadeIn(n0), FadeIn(r0), FadeIn(s0), run_time=1.2)
        s1 = lalign(M("8.584 ÷ 5 = 1.717", 26, KC), s0.get_left()[0], Y2)
        no4 = T("除以 T = 5，不是 4（除以 4 会是 2.146）", 26, RED)
        lalign(no4, -6.3, -0.7)
        self.say("深度 1 只有 4 格，和 8.584，也除以 T = 5，不是 4：L¹ = 1.717。",
                 FadeIn(n1), FadeIn(r1), FadeIn(s1), FadeIn(no4), run_time=1.2, extra=0.6)
        tot = VGroup(T("L = L_main + λ/D · Σ Lₖ", 32, INK), M("= 2.655 + 0.3 / 1 × 1.717 = 3.170", 30, OC)).arrange(RIGHT, buff=0.3)
        if tot.width > 12.6:
            tot.scale_to_fit_width(12.6)
        tot.move_to([0, -1.7, 0])
        self.say("总 loss：2.655 + 0.3 × 1.717 = 3.170。", FadeIn(tot, shift=UP * 0.15), run_time=0.8,
                 extra=0.5)
        self.wipe()

        # ---- random init puzzle: 1/T normalisation
        BX0, SC = -2.2, 1.95
        names = ["L_main", "L¹（9 格）", "L²（8 格）"]
        ys = [2.3, 1.5, 0.7]
        cols = [QC, KC, PURPLE]
        pz = VGroup()
        for nm, v, y, c in zip(names, NB_L, ys, cols):
            b = hbar(BX0, y, v, SC, c, h=0.5)
            pz.add(VGroup(ralign(T(nm, 26, c), BX0 - 0.2, y), b, lalign(M(f"{v:.3f}", 24, BG), BX0 + 0.15, y)))
        lnl = DashedLine([BX0 + LN32 * SC, 2.85, 0], [BX0 + LN32 * SC, 0.3, 0], color=RED, stroke_width=3)
        lnt = M("ln 32 = 3.466", 24, RED).move_to([BX0 + LN32 * SC, 0.05, 0])
        self.say("随机初始化时，L¹、L² 竟比瞎猜的 ln 32 还低？",
                 LaggedStart(*[FadeIn(p) for p in pz], lag_ratio=0.1), Create(lnl), FadeIn(lnt), run_time=1.4)
        gh = VGroup()
        for v, sc_, y, c in ((NB_L[1], 0.9, ys[1], KC), (NB_L[2], 0.8, ys[2], PURPLE)):
            full = v / sc_
            gh.add(DashedVMobject(Rectangle(width=(full - v) * SC, height=0.5, stroke_color=c, stroke_width=2)
                                  .move_to([BX0 + (v + full) / 2 * SC, y, 0]), num_dashes=16))
        fx = VGroup(M(f"3.224 ÷ 0.9 = {NB_L[1] / 0.9:.2f}", 26, KC), M(f"2.792 ÷ 0.8 = {NB_L[2] / 0.8:.2f}", 26, PURPLE)
                    ).arrange(RIGHT, buff=0.8).move_to([0, -0.6, 0])
        self.say("因为 9 格、8 格都除以 10；还原成每格平均，就在 ln 32 附近。",
                 *[Create(g) for g in gh], FadeIn(fx), run_time=1.2, extra=0.5)
        nv = card("和逐位置朴素实现对比（每个位置只喂前缀 t₁…tᵢ₊ₖ，从头算）",
                  [(f"深度 1 最大误差 {NAIVE_ERR[0]}     深度 2 最大误差 {NAIVE_ERR[1]}", INK)], VC, width=12.0)
        nv.move_to([0, -1.62, 0])
        self.say("和逐位置朴素实现比，误差只有 1e-7 量级：切片对齐是对的。",
                 FadeIn(nv, shift=UP * 0.15), run_time=0.8, extra=0.5)
        self.wipe()

        # ---- λ schedule + interview
        X0, X1 = -4.5, 4.5
        xm = X0 + (X1 - X0) * 10 / 14.8
        bar1 = Rectangle(width=xm - X0, height=0.7, stroke_color=OC, fill_color=OC, fill_opacity=0.35).move_to([(X0 + xm) / 2, 2.2, 0])
        bar2 = Rectangle(width=X1 - xm, height=0.7, stroke_color=CYAN, fill_color=CYAN, fill_opacity=0.35).move_to([(xm + X1) / 2, 2.2, 0])
        bl1 = T("前 10T token：λ = 0.3", 26, OC).next_to(bar1, DOWN, buff=0.2)
        bl2 = T("后 4.8T：λ = 0.1", 26, CYAN).next_to(bar2, DOWN, buff=0.2)
        self.say("V3：D = 1，λ 前 10T token 取 0.3，后 4.8T 取 0.1。",
                 FadeIn(bar1), FadeIn(bar2), FadeIn(bl1), FadeIn(bl2), run_time=1.0)
        iv = interview("L = L_main + λ/D · Σ Lₖ，Lₖ 按 1/T 归一化（不是 1/(T − k)）",
                       "V3：D = 1，λ 前 10T token 0.3，后 4.8T token 0.1").move_to([0, -1.0, 0])
        self.say("面试：Lₖ 除以 T 而不是 T − k，再乘 λ/D 加到主 loss 上。",
                 FadeIn(iv, shift=UP * 0.2), run_time=0.8)

    # ------------------------------------------------------------------ 6
    def s6(self):
        self.section("玩具实验：怎么诚实地读结果", "6")
        W = 0.56
        xs = [-5.85 + (W + 0.06) * i for i in range(20)]
        seq = VGroup()
        for v, x, d in zip(SAMPLE, xs, DET):
            c = OC if v in ("|", ";") else (VC if d else XC)
            seq.add(cellb(str(v), c, w=W, h=0.62, size=24, fill=0.14).move_to([x, 2.1, 0]))
        ticks = VGroup(*[T("✓", 26, VC).move_to([x, 1.45, 0]) for x, d in zip(xs, DET) if d])
        self.say("玩具任务：随机片段，接「|」，再原样抄一遍，以「;」结束。",
                 LaggedStart(*[FadeIn(s) for s in seq], lag_ratio=0.04), run_time=1.4)
        self.say("抄写部分由前文唯一确定：打勾的是确定位置。", FadeIn(ticks), run_time=0.8)
        setup = card("设置", [("d = 48、2 层、4 头、T = 40、batch 32、500 步", INK),
                              ("对照：只用 next-token  vs  加 MTP（D = 1，λ = 0.3）", INK),
                              ("每种设置 3 个种子；只比主头在确定位置的准确率", OC)], QC, width=12.0).move_to([0, -0.7, 0])
        self.say("两组各跑 3 个种子，只比主头在确定位置的准确率。", FadeIn(setup, shift=UP * 0.15),
                 run_time=0.8, extra=0.5)
        self.wipe()

        XB, YB, PB = frame_map(-2.55, -0.35, 6.3, 3.5, (0, 4), (0.6, 1.0))

        def yaxis(X, Y, P, xr):
            g = VGroup(Line(P(xr[0], 0.6), P(xr[1], 0.6), color=INK2, stroke_width=2))
            for v in (0.6, 0.8, 1.0):
                g.add(DashedLine(P(xr[0], v), P(xr[1], v), color=LINE, stroke_width=1.5, dash_length=0.08))
                g.add(M(f"{v:.1f}", 20, INK2).move_to([X(xr[0]) - 0.35, Y(v), 0]))
            return g

        axB = yaxis(XB, YB, PB, (0, 4))
        bars = VGroup()
        vals = list(zip(ACC_D0, ACC_D1)) + [(0.879, 0.831)]
        for g, ((a, b), nm) in enumerate(zip(vals, ["种子 1", "种子 2", "种子 3", "均值"])):
            for k, (v, col) in enumerate(((a, XC), (b, KC))):
                bars.add(Rectangle(width=(XB(0.36) - XB(0)), height=YB(v) - YB(0.6), stroke_width=0, fill_color=col,
                                   fill_opacity=0.85).move_to([XB(g + 0.5 + 0.4 * k - 0.2), (YB(v) + YB(0.6)) / 2, 0]))
            bars.add(T(nm, 22, INK).move_to([XB(g + 0.5), YB(0.6) - 0.3, 0]))
        mv = VGroup(M("0.879", 22, XC).move_to([XB(3.3) - 0.12, YB(0.879) + 0.25, 0]),
                    M("0.831", 22, KC).move_to([XB(3.7) + 0.32, YB(0.831) + 0.25, 0]))
        lg = VGroup(VGroup(Square(0.28, color=XC, fill_color=XC, fill_opacity=0.85), T("只用 next-token", 22, XC)).arrange(RIGHT, buff=0.12),
                    VGroup(Square(0.28, color=KC, fill_color=KC, fill_opacity=0.85), T("加 MTP", 22, KC)).arrange(RIGHT, buff=0.12)
                    ).arrange(RIGHT, buff=0.4)
        bt = T("主头准确率", 24, INK)
        lalign(bt, XB(0) - 0.6, 1.95)
        lg.next_to(bt, RIGHT, buff=0.5)
        RX = 1.3
        lm = VGroup(T("验证集 L_main", 26, INK), M("1.871 → 1.977", 28, KC)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        lalign(lm, RX, 1.5)
        self.say("加 MTP 后主头 3 个种子都更差：0.879 → 0.831，L_main 也升了。",
                 FadeIn(axB), FadeIn(lg), FadeIn(bt), LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in bars], lag_ratio=0.05),
                 FadeIn(mv), FadeIn(lm), run_time=2.0, extra=0.5)
        sp = VGroup(T("同组种子之间：差 0.12～0.16", 26, OC), T("同种子两组之间：差 0.02～0.10", 26, INK)
                    ).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        lalign(sp, RX, 0.0)
        self.say("可种子之间差 0.12～0.16，比两组之差还大。", FadeIn(sp, shift=UP * 0.1), run_time=0.8,
                 extra=0.5)
        hon = card("结论只能是", [("这个规模上没看到 MTP 的好处", INK), ("不能说「MTP 有害」", RED)], VC, width=4.6)
        lalign(hon, RX, -1.6)
        self.say("诚实的结论：这个规模没看到好处，不能说 MTP 有害。", FadeIn(hon, shift=UP * 0.1), run_time=0.8)
        self.wipe()

        why = card("为什么没帮上忙（可能的原因）",
                   [("确定位置靠 induction 就能学会，next-token 已经直接监督它", INK),
                    ("2 层小主干要同时服务两个头，λ = 0.3 的梯度在抢容量", INK),
                    ("规模差太远：玩具主模型 6 万参数，V3 消融用 15.7B 和 228.7B", INK),
                    ("Gloeckle 也发现：小模型上不如 baseline，大了才反超", OC)], KC, width=12.2).move_to([0, 0.5, 0])
        self.say("可能的原因：抄写已被 next-token 直接监督；小主干还要分容量给两个头。",
                 FadeIn(why[0]), FadeIn(why[1][0]), FadeIn(why[1][1]), FadeIn(why[1][2]), run_time=1.0, extra=1.0)
        self.say("而且规模差太远；Gloeckle 也发现小模型上不如 baseline，大了才反超。",
                 FadeIn(why[1][3]), FadeIn(why[1][4]), run_time=0.8, extra=1.0)
        self.wipe()

        XC2, YC2, PC2 = frame_map(-2.2, 1.0, 5.0, 2.6, (0, 3), (0.6, 1.0))
        axC = yaxis(XC2, YC2, PC2, (0, 3))
        cb = VGroup()
        for i, v in enumerate(MTP_ACC):
            cb.add(Rectangle(width=0.8, height=YC2(v) - YC2(0.6), stroke_width=0, fill_color=VC, fill_opacity=0.85)
                   .move_to([XC2(i + 0.5), (YC2(v) + YC2(0.6)) / 2, 0]))
            cb.add(M(f"{v:.3f}", 22, VC).move_to([XC2(i + 0.5), YC2(v) + 0.22, 0]))
            cb.add(T(f"种子 {i + 1}", 22, INK).move_to([XC2(i + 0.5), YC2(0.6) - 0.3, 0]))
        ct = T("MTP 头预测 t+2 的准确率", 26, VC)
        lalign(ct, XC2(0) - 0.5, 2.78)
        side = VGroup(T("比主头预测 t+1 还准", 26, INK), T("→ 是个好草稿，第 7 节就用它", 26, OC)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        lalign(side, 1.4, 1.0)
        self.say("MTP 头自己预测 t+2 却有 0.94～0.98：是个好草稿。",
                 FadeIn(axC), FadeIn(ct), LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in cb], lag_ratio=0.05),
                 FadeIn(side), run_time=1.6)
        mc = card("常见误解", [("错：MTP 一定让主模型变强", INK), ("对：收益随规模而变", VC),
                               ("V3 大模型多数基准涨，", VC), ("但 MMLU 67.5 → 66.6", VC)], RED, size=26)
        mc.move_to([3.85, 1.0, 0])
        self.say("常见误解：MTP 一定让主模型变强。V3 上 MMLU 就降了。",
                 FadeOut(side), FadeIn(mc, shift=UP * 0.15), run_time=0.8, extra=0.5)

    # ------------------------------------------------------------------ 7
    def s7(self):
        self.section("推理：丢掉，或当草稿头", "7")
        p1 = T("方案一", 28, INK, weight=BOLD)
        lalign(p1, -6.3, 2.35)
        mm = box(2.0, 0.75, color=QC, label="主模型", size=24).move_to([-3.75, 2.35, 0])
        sx = struck("MTP 模块", w=2.3, h=0.75).move_to([-1.25, 2.35, 0])
        p1t = T("照常逐个解码，成本不变", 26, INK)
        lalign(p1t, 0.3, 2.35)
        nums = VGroup(T(f"部署只存主模型：{DEPLOY:,} 个参数", 26, INK), T(f"丢掉 MTP 模块：{DROPPED:,} 个参数", 26, RED),
                      T("只加载主模型权重，贪心生成逐 token 不变", 26, VC)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        lalign(nums, -6.3, 0.4)
        self.say("方案一：直接丢掉 MTP 模块，推理成本和普通模型一样。",
                 FadeIn(p1), FadeIn(mm), FadeIn(sx), FadeIn(p1t), run_time=1.0)
        self.say("只加载主模型权重，生成逐 token 不变；V3 消融就是这么比的。",
                 FadeIn(nums, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()

        # ---- self-speculative decoding
        R1, R2 = 2.2, 0.35
        l1 = T("第 n 次前向", 26, INK); lalign(l1, -6.3, R1)
        l2 = T("第 n+1 次", 26, INK); lalign(l2, -6.3, R2)
        tx = [-3.75, -2.85, -1.95, -1.05, -0.15]
        ctx1 = VGroup(*[cellb(c, XC, w=0.8, h=0.7).move_to([x, R1, 0]) for c, x in zip("我爱吃", tx)])
        o1 = cellb("苹", QC, w=0.8, h=0.7).move_to([tx[3], R1, 0])
        o1l = T("主模型出", 22, QC).next_to(o1, UP, buff=0.1)
        mtpb = box(3.3, 0.8, color=OC, label="MTP：h⁰₃ + Emb(苹)", size=24).move_to([1.95, R1, 0])
        dr = cellb("果", OC, w=0.8, h=0.7, dashed=True).move_to([4.5, R1, 0])
        drl = T("草稿", 22, OC).next_to(dr, UP, buff=0.1)
        am = arrow(o1.get_right(), mtpb.get_left(), color=OC); ad = arrow(mtpb.get_right(), dr.get_left(), color=OC)
        self.say("方案二，自投机解码：主模型对「我爱吃」给出「苹」。",
                 FadeIn(l1), FadeIn(ctx1), FadeIn(o1), FadeIn(o1l), run_time=1.0)
        cheap = T("只跑 1 个块，很便宜", 22, OC).next_to(mtpb, DOWN, buff=0.12)
        self.say("MTP 拿 h⁰₃ 和 Emb(苹) 过一个块，草拟下一个：「果」。",
                 GrowArrow(am), FadeIn(mtpb), GrowArrow(ad), FadeIn(dr), FadeIn(drl), FadeIn(cheap), run_time=1.2)
        inp2 = VGroup(*[cellb(c, XC, w=0.8, h=0.7).move_to([x, R2, 0]) for c, x in zip("我爱吃苹", tx)])
        dr2 = cellb("果", OC, w=0.8, h=0.7, dashed=True).move_to([tx[4], R2, 0])
        self.say("下一次前向把「我爱吃苹」加草稿「果」一起喂进去。",
                 FadeIn(l2), FadeIn(inp2), TransformFromCopy(dr, dr2), run_time=1.0)
        YO = -0.75
        out_a = cellb("果", QC, w=0.8, h=0.7).move_to([tx[3], YO, 0])
        out_b = cellb("。", QC, w=0.8, h=0.7).move_to([tx[4], YO, 0])
        aa = arrow(inp2[3].get_bottom(), out_a.get_top(), color=QC, buff=0.05)
        ab = arrow(dr2.get_bottom(), out_b.get_top(), color=QC, buff=0.05)
        ol = T("主模型输出", 22, QC); ralign(ol, tx[3] - 0.55, YO)
        acc = VGroup(T("「苹」位置要「果」= 草稿 → 接受", 26, VC), T("「果」位置再白送「。」：出 2 个", 26, VC)
                     ).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        lalign(acc, 0.75, -0.45)
        self.say("「苹」位置要的正是「果」：接受，「果」位置再白送「。」，出 2 个。",
                 GrowArrow(aa), FadeIn(out_a), GrowArrow(ab), FadeIn(out_b), FadeIn(ol), FadeIn(acc), run_time=1.4, extra=0.5)
        dr_r = cellb("。", RED, w=0.8, h=0.7, dashed=True).move_to(dr.get_center())
        dr2_r = cellb("。", RED, w=0.8, h=0.7, dashed=True).move_to(dr2.get_center())
        rej = VGroup(T("「苹」位置要「果」≠ 草稿 → 拒绝", 26, RED), T("用主模型的「果」，这次只出 1 个", 26, RED)
                     ).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        lalign(rej, 0.75, -0.45)
        self.say("若草稿是「。」：主模型要「果」，拒绝，只出 1 个。",
                 ReplacementTransform(dr, dr_r), ReplacementTransform(dr2, dr2_r), Create(xmark(out_b)),
                 FadeOut(acc), FadeIn(rej), run_time=1.2, extra=0.5)
        same = T("留下的每个 token 都是主模型自己的 argmax", 26, INK).move_to([0, -2.0, 0])
        self.say("留下的都是主模型的 argmax：贪心输出逐 token 不变。",
                 FadeIn(same, shift=UP * 0.1), run_time=0.8)
        self.wipe()

        # ---- E = 1 + p and the toy numbers
        fm = VGroup(T("概率 p：接受，出 2 个", 28, VC), T("概率 1 − p：拒绝，出 1 个", 28, RED),
                    M("E = 2p + (1 − p) = 1 + p", 32, OC)).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        lalign(fm, -6.2, 1.6)
        self.say("概率 p 出 2 个，1 − p 出 1 个：平均 E = 1 + p。",
                 FadeIn(fm[0]), FadeIn(fm[1]), FadeIn(fm[2]), run_time=1.0, extra=0.5)
        hdrs = ["种子", "接受率 p", "前向次数", "每次前向"]
        rows = [["1", "0.453", "735", "1.415"], ["2", "0.529", "704", "1.477"], ["3", "0.570", "691", "1.505"],
                ["未训练", "0.021", "—", "1.020"]]
        TXs = [0.9, 2.5, 4.1, 5.6]
        tb = VGroup(*[T(h, 22, INK).move_to([x, 2.6, 0]) for h, x in zip(hdrs, TXs)])
        trs = VGroup()
        for r_, y in zip(rows, [2.0, 1.45, 0.9, 0.35]):
            c = RED if r_[0] == "未训练" else INK
            trs.add(VGroup(*[(T if j == 0 else M)(v, 24, c).move_to([x, y, 0]) for j, (v, x) in enumerate(zip(r_, TXs))]))
        base = T("普通贪心：1040 次前向", 24, INK); lalign(base, 0.3, -0.3)
        self.say("玩具模型 p 约 0.5，前向次数从 1040 降到约 700。",
                 FadeIn(tb), FadeIn(trs[:3]), FadeIn(base), run_time=1.0, extra=1.0)
        self.sayq("略低于 1 + p：第一次前向只出 1 个；草稿头不训练，p 只有 0.021。",
                  ([Indicate(VGroup(*[r_[3] for r_ in trs[:3]]), color=OC)], 1.0), ([FadeIn(trs[3])], 0.6), extra=0.5)
        wl = T("为什么 p 低于 MTP 头准确率 0.94～0.98？", 26, OC); lalign(wl, -6.2, -1.25)
        wl2 = T("接受看的是「和主模型的 argmax 一样」，不是「和正确答案一样」", 26, INK); lalign(wl2, -6.2, -1.9)
        if wl2.width > 12.6:
            wl2.scale_to_fit_width(12.6)
        self.say("p 低于 MTP 头准确率：接受要对上主模型的 argmax，不是正确答案。",
                 FadeIn(wl), FadeIn(wl2), run_time=0.8, extra=0.5)
        self.wipe()

        XE, YE, PE = frame_map(-2.4, 0.3, 6.4, 3.8, (0, 1), (1, 2))
        axE = VGroup(Line(PE(0, 1), PE(1, 1), color=INK2, stroke_width=2), Line(PE(0, 1), PE(0, 2), color=INK2, stroke_width=2))
        for v in (1.0, 1.5, 2.0):
            axE.add(DashedLine(PE(0, v), PE(1, v), color=LINE, stroke_width=1.5, dash_length=0.08))
            axE.add(M(f"{v:.1f}", 20, INK2).move_to([XE(0) - 0.38, YE(v), 0]))
        for v in (0, 0.5, 1.0):
            axE.add(M(f"{v:g}", 20, INK2).move_to([XE(v), YE(1) - 0.28, 0]))
        axE.add(T("接受率 p", 22, INK).move_to([XE(1) + 0.75, YE(1) - 0.28, 0]))
        ft = T("每次前向平均 E = 1 + p 个 token", 26, INK); lalign(ft, XE(0) - 0.3, YE(2) + 0.45)
        line = Line(PE(0, 1), PE(1, 2), color=QC, stroke_width=5)
        dots = VGroup(*[Dot(PE(p, tpf), radius=0.07, color=OC) for p, _, tpf in SPEC],
                      Dot(PE(RAND_P, RAND_TPF), radius=0.07, color=RED))
        dl = T("玩具模型", 22, OC).move_to([XE(0.5), YE(1.5) - 0.55, 0])
        band = Rectangle(width=XE(0.90) - XE(0.85), height=YE(2) - YE(1), stroke_width=0, fill_color=VC,
                         fill_opacity=0.35).move_to([(XE(0.85) + XE(0.90)) / 2, (YE(1) + YE(2)) / 2, 0])
        bl = T("V3：p = 85%～90%", 26, VC); ralign(bl, XE(0.83), YE(1.88))
        self.say("V3 实测接受率 85%～90%，按 1 + p 算，上限 1.85～1.9。",
                 FadeIn(axE), FadeIn(ft), Create(line), FadeIn(dots), FadeIn(dl), FadeIn(band), FadeIn(bl), run_time=1.6)
        RX = 1.7
        sp = VGroup(T("实测解码 TPS", 26, INK), T("× 1.8", 44, OC, weight=BOLD)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        lalign(sp, RX, 1.6)
        ov = VGroup(T("差在：草拟要跑 MTP 块", 24, INK), T("验证多算 1 个 token", 24, INK), T("还有调度开销", 24, INK)
                    ).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        lalign(ov, RX, -0.3)
        self.say("实测 TPS 提升 1.8 倍：草拟、验证和调度都要花时间。",
                 FadeIn(sp, shift=UP * 0.1), FadeIn(ov), run_time=1.0)
        self.wipe()
        mc = misc("MTP 推理时默认一次输出好几个 token", "默认丢掉 MTP 模块；想加速才另做投机解码").move_to([0, 1.3, 0])
        iv = interview("D = 1：每次前向平均出 1 + p 个，贪心输出不变",
                       "采样时要用投机采样的接受规则，分布才不变").move_to([0, -1.2, 0])
        self.say("常见误解：MTP 默认一次出好几个 token。其实默认丢掉。",
                 FadeIn(mc, shift=UP * 0.15), run_time=0.8)
        self.say("面试：每次前向平均 1 + p 个，贪心不变；采样要换接受规则。",
                 FadeIn(iv, shift=UP * 0.15), run_time=0.8)

    # ------------------------------------------------------------------ 8
    def s8(self):
        self.section("真实规模、常见误解、面试", "8")
        BX0, SC = -2.3, 0.6
        rows = [("MLA 注意力", MLA_P / 1e9, KC, "0.187B"), ("MoE（257 专家）", MOE_P / 1e9, KC, "11.320B"),
                ("M₁ 投影", MK / 1e9, KC, "0.103B")]
        ys = [2.5, 1.85, 1.2]
        g = VGroup()
        for (nm, v, c, s), y in zip(rows, ys):
            g.add(ralign(T(nm, 24, c), BX0 - 0.2, y), hbar(BX0, y, v, SC, c, h=0.45),
                  M(s, 24, c).next_to([BX0 + v * SC, y, 0], RIGHT, buff=0.15))
        self.say("V3 的一个 MTP 模块：MoE 的 257 个专家占了绝大部分。",
                 LaggedStart(*[FadeIn(x) for x in g], lag_ratio=0.08), run_time=1.4, extra=0.5)
        tot = VGroup(ralign(T("独有合计", 26, OC), BX0 - 0.2, 0.4), hbar(BX0, 0.4, UNIQUE / 1e9, SC, OC, h=0.5),
                     M(f"{UNIQUE / 1e9:.2f}B", 26, OC).next_to([BX0 + UNIQUE / 1e9 * SC, 0.4, 0], RIGHT, buff=0.15))
        sh = VGroup()
        for nm, y in (("Emb（共享）", -0.45), ("输出头（共享）", -1.1)):
            sh.add(ralign(T(nm, 24, VC), BX0 - 0.2, y), hbar(BX0, y, EMB_P / 1e9, SC, VC, h=0.45, op=0.5),
                   M("0.927B", 24, VC).next_to([BX0 + EMB_P / 1e9 * SC, y, 0], RIGHT, buff=0.15))
        hf = T("发布的权重 685B = 671B 主模型 + 14B MTP 模块", 26, INK); lalign(hf, -6.3, -1.95)
        self.say(f"独有约 {UNIQUE / 1e9:.2f}B，和官方的 11.5B 只差约 1%。",
                 FadeIn(tot), run_time=0.8)
        self.say("Emb 和输出头与主模型共享；发布的 685B = 671B + 14B。",
                 FadeIn(sh), FadeIn(hf), run_time=0.8, extra=0.5)
        self.wipe()
        c1 = VGroup(T("每 token 激活", 26, INK), M(f"≈ {ACT / 1e9:.2f}B", 40, OC), T("加上输出头，相对主模型 37B", 24, INK),
                    M("+4.4%", 40, OC)).arrange(DOWN, buff=0.2)
        c2 = VGroup(T("投机解码时它也要 KV cache", 26, INK), M("61 → 62 层", 40, CYAN), T("cache 只多", 24, INK),
                    M("1/61 ≈ 1.6%", 40, CYAN)).arrange(DOWN, buff=0.2)
        VGroup(c1, c2).arrange(RIGHT, buff=1.6).move_to([0, 0.4, 0])
        self.say("但每 token 只激活约 0.69B，KV cache 只多 1.6%。",
                 FadeIn(c1, shift=UP * 0.1), FadeIn(c2, shift=UP * 0.1), run_time=1.0, extra=0.5)
        self.wipe()

        mc = misc("并行头 ≈ V3 的 MTP 模块", "V3 顺序计算、吃真实 tᵢ₊ₖ；并行头只能对中间 token 取平均").move_to([0, 0.6, 0])
        self.say("最后一个常见误解：并行头和 V3 模块差不多。其实 V3 是顺序的，吃真实 token。",
                 FadeIn(mc, shift=UP * 0.15), run_time=0.8, extra=0.5)
        self.wipe()

        qa = [("MTP 和投机解码什么关系？", "MTP 是训练目标；训练完的模块顺便是草稿头"),
              ("顺序模块比并行头好在哪？", "每个深度有真实前缀，条件完整；代价是顺序算"),
              ("为什么共享 Emb 和输出头？", "各 0.93B 不必重复存；预测落在同一输出空间"),
              ("接受率 85% 为什么不到 1.85×？", "1 + p 只是上限，还要扣草拟、验证和调度开销")]

        def qcard(q, a):
            return VGroup(T("问：" + q, 28, OC), T("答：" + a, 28, INK)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)

        q1 = VGroup(qcard(*qa[0]), qcard(*qa[1])).arrange(DOWN, buff=0.6, aligned_edge=LEFT).move_to([0, 0.3, 0])
        q2 = VGroup(qcard(*qa[2]), qcard(*qa[3])).arrange(DOWN, buff=0.6, aligned_edge=LEFT).move_to([0, 0.3, 0])
        self.say("面试问一：MTP 和投机解码什么关系？MTP 是训练目标，模块顺便当草稿头。",
                 FadeIn(q1[0]), run_time=0.8, extra=0.8)
        self.say("问二：顺序模块好在哪？每个深度条件完整；代价是要顺序算。",
                 FadeIn(q1[1]), run_time=0.8, extra=0.8)
        self.say("问三：为什么共享 Emb 和输出头？各 0.93B 不必重复存，输出空间也一致。",
                 FadeOut(q1), FadeIn(q2[0]), run_time=0.8, extra=0.8)
        self.say("问四：接受率 85% 为何不到 1.85×？1 + p 只是上限，还要扣各种开销。",
                 FadeIn(q2[1]), run_time=0.8, extra=0.8)
