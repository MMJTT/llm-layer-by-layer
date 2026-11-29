import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math

# =====================================================================================
# data: the site's attention animation (seed 20261128): 4 tokens, C = 8, 2 heads × 4 dims.
# Same RNG and draw order as the page; q, k, v rounded to 2 decimals as the page shows them,
# and every number on screen below is recomputed from those.
# =====================================================================================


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


_r = _rng(20261128)


def _gauss():
    u = max(1e-9, _r()); v = _r()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


def _randM(n, m, sd):
    return np.array([[float(f"{_gauss() * sd:.2f}") for _ in range(m)] for _ in range(n)])


def r2(x, nd=2):
    """half-up rounding for display"""
    return float(np.floor(abs(x) * 10 ** nd + 0.5) / 10 ** nd) * (1 if x >= 0 else -1)


R2 = np.vectorize(r2)
R3 = np.vectorize(lambda x: r2(x, 3))


def lr_round(p, nd=3):
    """round probabilities so the shown numbers add up to exactly 1"""
    sc = 10 ** nd
    f = np.floor(p * sc + 1e-9)
    k = int(round(sc - f.sum()))
    idx = np.argsort(-(p * sc - f), kind="stable")[:k]
    f[idx] += 1
    return f / sc


def softmax(x):
    e = np.exp(x - np.max(x, -1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


TOK = ["我", "爱", "吃", "苹果"]
X = _randM(4, 8, 0.8)
WQ, WK, WV = _randM(8, 8, 0.45), _randM(8, 8, 0.45), _randM(8, 8, 0.45)
QF, KF, VF = R2(X @ WQ), R2(X @ WK), R2(X @ WV)                 # [4, 8], as shown
Qh, Kh, Vh = QF[:, :4], KF[:, :4], VF[:, :4]                    # head 1
Q2, K2 = QF[:, 4:], KF[:, 4:]                                    # head 2
assert list(Qh[3]) == [-0.02, 0.89, -1.29, 1.29] and list(Kh[2]) == [1.33, 2.67, -1.77, -1.08]
assert list(Vh[2]) == [-1.70, -0.42, 0.30, 0.61]

# ---- section 1: S = QKᵀ, one dot product by hand
S = R2(Qh @ Kh.T)
TERMS = [r2(Qh[3, c] * Kh[2, c]) for c in range(4)]
assert TERMS == [-0.03, 2.38, 2.28, -1.39] and abs(sum(TERMS) - 3.24) < 1e-9 and S[3, 2] == 3.24
assert list(S[3]) == [-1.90, 2.88, 3.24, -2.11]

# ---- section 2: the row "苹果" by hand
SP = R2(S / 2)                                                   # S / √4
assert np.abs(SP - Qh @ Kh.T / 2).max() < 0.01
ROW = SP[3]
assert list(ROW) == [-0.95, 1.44, 1.62, -1.06] and ROW.max() == 1.62
ZR = R2(ROW - ROW.max())
assert list(ZR) == [-2.57, -0.18, 0.0, -2.68]
ER = R3(np.exp(ZR))
ESUM = r2(ER.sum(), 3)
assert list(ER) == [0.077, 0.835, 1.0, 0.069] and ESUM == 1.981
PR = lr_round(ER / ESUM)                                         # from the shown eˣ and Σ
assert list(PR) == [0.039, 0.421, 0.505, 0.035] and abs(PR.sum() - 1) < 1e-9
assert np.abs(PR - softmax(ROW)).max() < 1.5e-3
assert math.exp(12) > 65504 > math.exp(11)                       # fp16 overflow
PARTS = R3(PR[:, None] * Vh)
O_ROW = R3(PARTS.sum(0))
assert np.abs(O_ROW - (softmax(ROW) @ Vh)).max() < 2e-3

# ---- section 3: why √d (fixed seeds; numpy sampling, d as in the notebook)
_rs = np.random.default_rng(0)
SQ = []
for _d in [8, 32, 128, 512]:
    sds, m0, m1, m2 = [], [], [], []
    for _ in range(4):
        q = _rs.standard_normal((500, 1, _d)); k = _rs.standard_normal((500, 64, _d))
        s = (q * k).sum(-1)
        sds.append(s.std()); m0.append(softmax(s).max(-1).mean())
        m1.append(softmax(s / math.sqrt(_d)).max(-1).mean()); m2.append(softmax(s / _d).max(-1).mean())
    SQ.append((_d, np.mean(sds), np.mean(m0), np.mean(m1), np.mean(m2)))
SQ_STD = [f"{t[1]:.2f}" for t in SQ]
SQ_RT = [f"{math.sqrt(t[0]):.2f}" for t in SQ]
SQ_M0 = [f"{t[2]:.2f}" for t in SQ]
SQ_M1 = [f"{t[3]:.2f}" for t in SQ]
SQ_M2 = [f"{t[4]:.2f}" for t in SQ]
assert SQ_RT == ["2.83", "5.66", "11.31", "22.63"]
assert all(abs(float(a) / float(b) - 1) < 0.015 for a, b in zip(SQ_STD, SQ_RT))
assert SQ_M0[0] < SQ_M0[1] < SQ_M0[2] < SQ_M0[3] and float(SQ_M0[3]) > 0.9
assert len(set(SQ_M1)) <= 2 and all(abs(float(v) - 0.11) <= 0.01 for v in SQ_M1)
assert all(float(v) <= 0.04 for v in SQ_M2) and f"{1 / 64:.3f}" == "0.016"
_r5 = np.random.default_rng(5)
_q5 = _r5.standard_normal(128); _k5 = _r5.standard_normal((5, 128))
S5 = np.round(_k5 @ _q5, 1)
assert list(S5) == [-10.4, 10.7, 4.2, -6.3, 1.7]
P5 = lr_round(softmax(S5))
S5s = R2(S5 / math.sqrt(128)); assert list(S5s) == list(R2(S5 / 11.31))
P5s = lr_round(softmax(S5s), 2)
S5d = R2(S5 / 128)
P5d = lr_round(softmax(S5d), 2)
assert list(P5) == [0.0, 0.998, 0.002, 0.0, 0.0]
assert list(S5s) == [-0.92, 0.95, 0.37, -0.56, 0.15] and list(P5s) == [0.06, 0.42, 0.24, 0.09, 0.19]
assert list(S5d) == [-0.08, 0.08, 0.03, -0.05, 0.01] and list(P5d) == [0.18, 0.22, 0.21, 0.19, 0.20]
G5 = max(p * (1 - p) for p in softmax(S5)); G5s = max(p * (1 - p) for p in softmax(S5s))
assert f"{G5:.3f}" == "0.002" and f"{G5s:.2f}" == "0.24" and r2(0.998 * 0.002, 3) == 0.002
assert abs(math.sqrt(128) - 11.31) < 0.005

# ---- section 4: causal mask on the 4 × 4
A = np.zeros((4, 4))
for i in range(4):
    A[i, :i + 1] = lr_round(softmax(SP[i, :i + 1]))
A[3] = PR                                                        # the row worked by hand in section 2
assert np.abs(A[3] - softmax(SP[3])).max() < 1.5e-3
assert all(abs(A[i].sum() - 1) < 1e-9 for i in range(4)) and list(A[3]) == list(PR)
assert list(A[1, :2]) == [0.134, 0.866] and list(A[2, :3]) == [0.981, 0.005, 0.014]
Z0 = softmax(np.array([SP[0, 0], 0, 0, 0]))
assert SP[0, 0] == 0.77 and r2(Z0[0]) == 0.42 and r2(1 - Z0[0]) == 0.58
FULL2 = lr_round(softmax(SP[2]))
assert list(SP[2]) == [1.81, -3.5, -2.43, 1.6]
assert list(FULL2) == [0.546, 0.003, 0.008, 0.443]
KEEP2 = r2(FULL2[:3].sum(), 3)
assert KEEP2 == 0.557 and r2(1 - KEEP2, 3) == 0.443
# padding: notebook 3.3, B=2, T=6, second sequence has 2 left pads
LEN, TT = 4, 6
PADM = np.array([[1 if (j >= TT - LEN and j <= i) else 0 for j in range(TT)] for i in range(TT)])
assert PADM[:2].sum() == 0 and PADM[2:].sum(1).tolist() == [1, 2, 3, 4]
# KV cache: minimind notebook 1.3, 6 past + 2 new tokens
KVM = np.array([[1] * 6 + [1 if j <= i else 0 for j in range(2)] for i in range(2)])
assert KVM.sum() == 15

# ---- section 5: multi-head split / merge
A2 = np.zeros((4, 4))
for i in range(4):
    A2[i, :i + 1] = lr_round(softmax(R2(R2(Q2 @ K2.T) / 2)[i, :i + 1]))
assert list(A2[1, :2]) == [0.562, 0.438]
assert 4 * 8 * 8 == 256 and 4 * 768 * 768 == 2359296
assert 2 * 4 * 4 * 4 == 1 * 4 * 4 * 8 == 128
ARNG = np.arange(12).reshape(1, 3, 4)
RIGHT0 = ARNG.reshape(1, 3, 2, 2).transpose(0, 2, 1, 3)[0, 0]
WRONG0 = ARNG.reshape(1, 2, 3, 2)[0, 0]
assert RIGHT0.tolist() == [[0, 1], [4, 5], [8, 9]] and WRONG0.tolist() == [[0, 1], [2, 3], [4, 5]]

# ---- section 6: GQA in MiniMind (hidden 768, 8 layers, 8 Q heads, head_dim 96)
HID, NL, NH, HD, CTX = 768, 8, 8, 96, 32768
assert NH * HD == HID and 4 * HD == 384


def attn_params(nkv):
    return HID * NH * HD * 2 + HID * nkv * HD * 2           # q, o  +  k, v (no bias)


PAR = {g: attn_params(g) for g in (8, 4, 1)}
assert PAR == {8: 2359296, 4: 1769472, 1: 1327104}
assert f"{PAR[8] * NL / 1e6:.2f}" == "18.87" and f"{PAR[4] * NL / 1e6:.2f}" == "14.16" and f"{PAR[1] * NL / 1e6:.2f}" == "10.62"
assert f"{1 - PAR[4] / PAR[8]:.0%}" == "25%"


def kv_bytes_tok(nkv):
    return 2 * NL * nkv * HD * 2


KVT = {g: kv_bytes_tok(g) for g in (8, 4, 1)}
assert KVT == {8: 24576, 4: 12288, 1: 3072} and 2 * 4 * 96 == 768
KVMB = {g: KVT[g] * CTX / 2 ** 20 for g in (8, 4, 1)}
assert KVMB == {8: 768.0, 4: 384.0, 1: 96.0}
RK = np.arange(6).reshape(2, 3)
RKV = np.repeat(RK, 4, axis=0)
assert RKV[:4].tolist() == [[0, 1, 2]] * 4 and RKV[4:].tolist() == [[3, 4, 5]] * 4
assert np.tile(RK, (4, 1))[:2].tolist() == [[0, 1, 2], [3, 4, 5]]
assert NH * CTX * CTX * HD == NH * CTX ** 2 * HD                 # Q-side FLOPs don't depend on the KV head count

# ---- section 7: weight ≠ contribution (row 苹果)
VN = R2(np.linalg.norm(Vh, axis=1))
assert list(VN) == [0.77, 2.28, 1.88, 1.35]
CONTR = R3(PR * VN)
assert list(CONTR) == [0.030, 0.960, 0.949, 0.047]
assert PR[2] > PR[1] and CONTR[1] > CONTR[2]
_true = PR * np.linalg.norm(Vh, axis=1)
assert _true[1] > _true[2]


# =====================================================================================
CW, CH, GP = 1.0, 0.48, 0.06


def n(x, nd=2):
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


def tint(c, t=0.3):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), t)


def lab(text, size=24, color=INK, **kw):
    return T(text, size=size, color=color, **kw)


def grid(vals, color=QC, w=CW, h=CH, nd=2, size=22, fills=None, t=0.22, gap=GP, colors=None):
    rows = VGroup()
    for i, row in enumerate(vals):
        r = VGroup()
        for j, v in enumerate(row):
            txt = v if isinstance(v, str) else n(v, nd)
            f = fills[i][j] if fills is not None else tint(color, t)
            c = colors[i][j] if colors is not None else INK
            r.add(cell(txt, w, h, fill=f, color=c, size=size))
        rows.add(r.arrange(RIGHT, buff=gap))
    return rows.arrange(DOWN, buff=gap)


def crow(vals, xs, y, color=QC, w=CW, h=CH, nd=2, size=22, fills=None, t=0.25, colors=None):
    g = VGroup()
    for i, (v, x) in enumerate(zip(vals, xs)):
        txt = v if isinstance(v, str) else n(v, nd)
        f = fills[i] if fills is not None else tint(color, t)
        g.add(cell(txt, w, h, fill=f, color=(colors[i] if colors else INK), size=size).move_to([x, y, 0]))
    return g


def sfill(x, lo=-4, hi=4):
    return heat(SC, x, lo, hi)


def card(head, lines, color, size=26, width=12.0):
    h = T(head, size=26, color=color, weight=BOLD)
    body = [T(l, size=size, color=c) for l, c in lines]
    g = VGroup(h, *body).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
    if g.width > width:
        assert width / g.width >= 22 / size, head
        g.scale_to_fit_width(width)
    fr = SurroundingRectangle(g, color=color, buff=0.3, corner_radius=0.12, stroke_width=2.5)
    fr.set_fill(PANEL, opacity=0.97)
    return VGroup(fr, g)


def misc(wrong, rights):
    return card("常见误解", [("✗  " + wrong, INK)] + [("✓  " + r, VC) for r in rights], RED)


def interview(*lines):
    return card("面试这样答", [(l, INK) for l in lines], OC)


def hbar(w, color, h=0.42, op=0.85):
    return Rectangle(width=max(0.04, w), height=h, stroke_width=0, fill_color=color, fill_opacity=op)


def hbox(label, w, h, color, size=24, fill=0.2, mono=False):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fill)
    t = (M if mono else T)(label, size=size, color=INK)
    assert t.width <= w * 0.94, label
    return VGroup(r, t.move_to(r))


class AttnVideo(Explainer):
    VIDEO_NAME = "attn"

    def sayq(self, text, first, *rest, extra=0.0):
        """One caption, several animation phases in sequence; time = max(reading time + extra, animations)."""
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

    def show_card(self, text, cd, extra=1.5):
        self.say(text, FadeIn(cd, shift=UP * 0.15), run_time=0.8, extra=extra)

    def construct(self):
        only = os.environ.get("ATTN_ONLY")      # draft helper: ATTN_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("注意力：从一行手算到 MHA 与 GQA",
                            "缩放点积 · 为什么除以 √d · 因果掩码 · 拆头合头 · repeat_kv")
        secs = [self.s_scores, self.s_row, self.s_sqrtd, self.s_mask, self.s_heads, self.s_gqa, self.s_myth]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "softmax 沿 key 维，每行和为 1，输出是 V 的加权平均",
            "Var(q·k) = d，除以 √d 防止 softmax 饱和",
            "掩码在 softmax 之前填 −∞；整行全遮会 NaN",
            "拆头 view + transpose，参数和 FLOPs 不变",
            "GQA 共享 K、V：cache 变小，FLOPs 不变",
            "注意力权重是混合系数，不等于重要性",
        ])

    # ================================================================ 1
    def s_scores(self):
        self.section("打分表 S = QKᵀ", "1")
        ys = -0.95
        Qg = grid(Qh, QC).move_to([-3.6, ys, 0])
        ql = VGroup(*[lab(t, 24, QC).next_to(Qg[i], LEFT, buff=0.2) for i, t in enumerate(TOK)])
        qn = M("Q  [4, 4]", 24, QC).next_to(Qg, DOWN, buff=0.22)
        Kg = grid(Kh, KC).move_to([4.4, ys, 0])
        kl = VGroup(*[lab(t, 24, KC).next_to(Kg[i], LEFT, buff=0.2) for i, t in enumerate(TOK)])
        kn = M("K  [4, 4]", 24, KC).next_to(Kg, DOWN, buff=0.22)
        self.say("4 个 token：我、爱、吃、苹果。这个头里，每个 token 有 4 维的 q 和 k。",
                 FadeIn(Qg), FadeIn(ql), FadeIn(qn), FadeIn(Kg), FadeIn(kl), FadeIn(kn), run_time=1.3)

        Se = grid([[""] * 4] * 4, fills=[[PANEL] * 4] * 4).move_to([1.0, ys, 0])
        KT = grid(Kh.T, KC).next_to(Se, UP, buff=0.3)
        moves = [Kg[i][j].animate.move_to(KT[j][i].get_center()) for i in range(4) for j in range(4)]
        ktl = VGroup(*[lab(t, 24, KC).next_to(KT[0][j], UP, buff=0.1) for j, t in enumerate(TOK)])
        ktn = M("Kᵀ", 26, KC).next_to(KT, RIGHT, buff=0.25)
        sn = M("S = QKᵀ  [4, 4]", 24, SC).next_to(Se, DOWN, buff=0.22)
        hq = SurroundingRectangle(Qg[3], color=QC, buff=0.05, stroke_width=3)
        hs = SurroundingRectangle(Se[3][2], color=OC, buff=0.04, stroke_width=3)
        self.sayq("K 转置成 Kᵀ，每列是一个 token。S 的第 i 行第 j 列 = qᵢ·kⱼ。",
                  ([*moves, *[ReplacementTransform(kl[j], ktl[j]) for j in range(4)],
                    ReplacementTransform(kn, ktn), FadeIn(Se), FadeIn(sn)], 1.6), ([Create(hq), Create(hs)], 0.6))
        hk = SurroundingRectangle(VGroup(*[Kg[2][j] for j in range(4)]), color=KC, buff=0.05, stroke_width=3)

        lines = [f"{n(Qh[3, c])} × {n(Kh[2, c])} = {n(TERMS[c])}" for c in range(4)]
        ex = VGroup(lab("q苹果 · k吃", 26, OC),
                    *[M(l, 24, INK) for l in lines],
                    M(f"相加 = {n(S[3, 2])}", 26, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        ex.move_to([-4.0, 1.6, 0])
        assert ex.get_top()[1] < 3.0 and ex.get_left()[0] > -6.6
        S_cells = VGroup(*[VGroup(*[cell(n(S[i, j]), CW, CH, fill=sfill(S[i, j]), size=22).move_to(Se[i][j])
                                    for j in range(4)]) for i in range(4)])
        self.sayq("“苹果”问、“吃”答：逐维相乘再相加，−0.03 + 2.38 + 2.28 − 1.39 = 3.24。",
                  ([Create(hk), LaggedStart(*[FadeIn(m, shift=RIGHT * 0.15) for m in ex[:5]], lag_ratio=0.25)], 1.6),
                  ([FadeIn(ex[5]), FadeIn(S_cells[3][2])], 0.6), extra=0.8)

        rest = [S_cells[i][j] for i in range(4) for j in range(4) if (i, j) != (3, 2)]

        roles = VGroup(lab("行：谁在问", 26, QC), lab("（query）", 24, QC),
                       lab("列：谁来答", 26, KC), lab("（key）", 24, KC)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        roles[2].shift(DOWN * 0.25); roles[3].shift(DOWN * 0.25)
        roles.move_to([4.75, ys, 0])
        rowbox = SurroundingRectangle(S_cells[3], color=SC, buff=0.06, stroke_width=3)
        self.sayq("16 个点积一次算完就是 QKᵀ。行是提问的 query，列是被问的 key，softmax 沿每一行做。",
                  ([FadeOut(ex), FadeOut(hq), FadeOut(hk), FadeOut(hs),
                    LaggedStart(*[FadeIn(c, scale=0.8) for c in rest], lag_ratio=0.08)], 2.0),
                  ([FadeIn(roles, shift=LEFT * 0.2), Create(rowbox)], 0.8), extra=0.5)
        self.wipe()
        self.show_card("面试：T 个 token 就有 T² 个分数，注意力因此是平方复杂度。", interview(
            "打分矩阵形状 [T, T]：每个 query 和每个 key 都要做一次点积",
            "时间 O(T²·d)，朴素实现存打分矩阵要 O(T²) 显存",
            "T = 2048、8 个头、fp32：光打分矩阵就是 128 MB"), extra=1.0)
        assert 8 * 2048 * 2048 * 4 / 2 ** 20 == 128

    # ================================================================ 2
    def s_row(self):
        self.section("一行手算：缩放、softmax、加权平均", "2")
        xs = [-1.4, -0.1, 1.2, 2.5]
        lx = -2.25
        hdr = VGroup(*[lab(t, 24, KC).move_to([x, 2.65, 0]) for x, t in zip(xs, TOK)])
        qtag = lab("query = 苹果", 26, QC).move_to([-4.7, 2.65, 0])
        ys = [2.05, 1.4, 0.75, 0.1, -0.55]

        def rl(text, y, color=INK):
            return lab(text, 24, color).move_to([lx, y, 0], aligned_edge=RIGHT)
        r0 = crow(S[3], xs, ys[0], fills=[sfill(v) for v in S[3]])
        l0 = rl("QKᵀ 这一行", ys[0], SC)
        self.say("把“苹果”这一行单独拿出来，从打分一路算到输出。",
                 FadeIn(hdr), FadeIn(qtag), FadeIn(l0), FadeIn(r0), run_time=1.0)

        r1 = crow(ROW, xs, ys[1], fills=[sfill(v, -2, 2) for v in ROW])
        l1 = rl("÷ √4 = 2", ys[1])
        n1 = M("3.24 ÷ 2 = 1.62", 26, INK).move_to([5.0, ys[1], 0])
        self.say("第一步缩放：d = 4，每个分数除以 √4 = 2。",
                 FadeIn(l1), *[TransformFromCopy(a, b) for a, b in zip(r0, r1)], FadeIn(n1), run_time=1.1)

        r2_ = crow(ZR, xs, ys[2], color=XC)
        l2 = rl("减去最大值 1.62", ys[2])
        mx = SurroundingRectangle(r1[2], color=OC, buff=0.04, stroke_width=3)
        self.say("第二步先减去这一行的最大值 1.62：最大的变成 0，其余都是负数。",
                 Create(mx), FadeIn(l2), *[TransformFromCopy(a, b) for a, b in zip(r1, r2_)], FadeOut(n1), run_time=1.1)

        f1 = lab("e^(xᵢ − c) / Σⱼ e^(xⱼ − c)  =  e^xᵢ / Σⱼ e^xⱼ", 28, VC).move_to([0, -1.45, 0])
        f3 = lab("不减的话：fp16 最大 65504，可 e^12 ≈ 162755，直接溢出成 inf", 26, RED).move_to([0, -2.1, 0])
        assert f"{math.exp(12):.0f}" == "162755"
        self.sayq("减常数不改结果，分子分母同乘 e^(−c) 约掉了；不减的话，fp16 里 e^12 就溢出。",
                  ([FadeOut(mx), FadeIn(f1, shift=UP * 0.1)], 0.8), ([FadeIn(f3, shift=UP * 0.1)], 0.6), extra=0.5)

        r3_ = crow(ER, xs, ys[3], nd=3, color=OC, t=0.3)
        l3 = rl("取指数 eˣ", ys[3])
        sm = M(f"Σ = {ESUM:.3f}", 26, OC).move_to([4.75, ys[3], 0])
        self.sayq("第三步取指数：0.077、0.835、1、0.069，加起来 1.981。",
                  ([FadeOut(f1), FadeOut(f3), FadeIn(l3), *[TransformFromCopy(a, b) for a, b in zip(r2_, r3_)]], 1.0),
                  ([FadeIn(sm, shift=LEFT * 0.1)], 0.5))

        r4 = crow(PR, xs, ys[4], nd=3, fills=[heat(OC, v, 0, 0.6) for v in PR])
        l4 = rl("÷ 1.981", ys[4], OC)
        s4 = M("Σ = 1.000", 26, OC).move_to([4.75, ys[4], 0])
        d4 = M("0.835 ÷ 1.981 ≈ 0.421", 26, INK).move_to([0.55, -1.45, 0])
        self.sayq("第四步除以总和：权重 0.039、0.421、0.505、0.035，和为 1。",
                  ([FadeIn(l4), *[TransformFromCopy(a, b) for a, b in zip(r3_, r4)], FadeIn(d4)], 1.1),
                  ([FadeIn(s4, shift=LEFT * 0.1)], 0.5), extra=0.5)
        self.wipe()

        # ---- weighted sum of V rows
        rys = [1.3, 0.76, 0.22, -0.32]
        Vg = grid(Vh, VC).move_to([-1.6, sum(rys) / 4, 0])
        vl = VGroup(*[lab("v" + t, 24, VC).next_to(Vg[i], LEFT, buff=0.2) for i, t in enumerate(TOK)])
        vn = M("V  [4, 4]", 24, VC).next_to(Vg, UP, buff=0.2)
        wc = VGroup(*[cell(n(PR[j], 3), 1.1, CH, fill=heat(OC, PR[j], 0, 0.6), size=22).move_to([-5.6, rys[j], 0])
                      for j in range(4)])
        wn = lab("权重 a", 24, OC).next_to(wc, UP, buff=0.2)
        P = VGroup()
        for j in range(4):
            r = VGroup(*[cell(n(PARTS[j, c], 3), 1.12, CH, fill=tint(VC, 0.08 + 0.7 * PR[j]), size=22,
                              color=INK if PR[j] > 0.1 else INK2) for c in range(4)]).arrange(RIGHT, buff=GP)
            r.move_to([3.75, rys[j], 0])
            P.add(r)
        arr = VGroup(*[arrow(Vg[j].get_right(), P[j].get_left(), color=INK2, buff=0.1) for j in range(4)])
        pn = lab("aⱼ × vⱼ", 24, OC).next_to(P, UP, buff=0.2)
        self.sayq("最后给 4 个 v 加权：每行乘自己的权重，“吃”留下一半，“我”和“苹果”几乎消失。",
                  ([FadeIn(Vg), FadeIn(vl), FadeIn(vn), FadeIn(wc), FadeIn(wn)], 0.9), ([*[GrowArrow(a) for a in arr], *[TransformFromCopy(Vg[j], P[j]) for j in range(4)], FadeIn(pn)], 1.3),
                  ([Indicate(P[2], color=OC, scale_factor=1.04)], 0.7))
        ln = Line(P.get_corner(DL) + DOWN * 0.12, P.get_corner(DR) + DOWN * 0.12, color=INK2, stroke_width=2)
        O = VGroup(*[cell(n(O_ROW[c], 3), 1.12, CH, fill=tint(OC, 0.45), size=22) for c in range(4)]).arrange(RIGHT, buff=GP)
        O.next_to(ln, DOWN, buff=0.14)
        ol = lab("o苹果 =", 26, OC).next_to(O, LEFT, buff=0.2)
        chk = M(f"{n(PARTS[0, 0], 3)} − {n(-PARTS[1, 0], 3)} − {n(-PARTS[2, 0], 3)} + {n(PARTS[3, 0], 3)} = {n(O_ROW[0], 3)}",
                24, INK).move_to([0.6, -1.75, 0])
        assert PARTS[0, 0] >= 0 and PARTS[1, 0] < 0 and PARTS[2, 0] < 0 and PARTS[3, 0] >= 0
        assert abs(PARTS[:, 0].sum() - O_ROW[0]) < 1e-9
        self.sayq("按列相加，就是“苹果”位置的输出：还是 4 维，是 V 各行的加权平均。",
                  ([Create(ln), *[TransformFromCopy(VGroup(*[P[j][c] for j in range(4)]), O[c]) for c in range(4)],
                    FadeIn(ol)], 1.3), ([FadeIn(chk)], 0.5), extra=0.5)
        fm = M("O = softmax(QKᵀ / √d) · V     [4, 4] × [4, 4] → [4, 4]", 26, OC).move_to([0, -1.75, 0])
        self.say("4 行一起算就是 O = softmax(QKᵀ/√d)·V，输出和输入一样是 [4, 4]。",
                 FadeOut(chk), FadeIn(fm, shift=UP * 0.1))
        self.wipe()
        self.show_card("面试：softmax 沿 key 维，每行和为 1；实现时先减行最大值。", interview(
            "softmax 在最后一维（key 维）上做：每个 query 的权重和为 1",
            "输出 oᵢ = Σⱼ aᵢⱼ vⱼ，是 V 各行的凸组合",
            "先减每行最大值：结果不变，又不会溢出"), extra=1.0)

    # ================================================================ 3
    def s_sqrtd(self):
        self.section("为什么要除以 √d", "3")
        x0 = -6.3
        d1 = lab("q·k = Σᵢ qᵢkᵢ：d 个乘积相加", 28, INK).move_to([x0, 2.3, 0], aligned_edge=LEFT)
        d0 = lab("设每一维独立，均值 0，方差 1", 26, QC).move_to([x0, 1.6, 0], aligned_edge=LEFT)
        d2 = lab("Var(qᵢkᵢ) = E[qᵢ²]·E[kᵢ²] = 1", 28, INK).move_to([x0, 0.75, 0], aligned_edge=LEFT)
        self.sayq("q·k 是 d 个乘积之和。设各维独立、均值 0、方差 1，每一项的方差就是 1 × 1 = 1。",
                  ([FadeIn(d1, shift=RIGHT * 0.1), FadeIn(d0)], 0.9), ([FadeIn(d2, shift=RIGHT * 0.1)], 0.7))
        d3 = M("Var(q·k) = d", 30, OC).move_to([x0, -0.1, 0], aligned_edge=LEFT)
        d3b = M("标准差 = √d", 30, OC).move_to([x0, -0.8, 0], aligned_edge=LEFT)
        self.say("d 项独立相加，方差也相加：Var(q·k) = d，标准差 √d。",
                 FadeIn(d3, shift=RIGHT * 0.1), FadeIn(d3b, shift=RIGHT * 0.1), extra=0.5)

        base, bxs = -1.5, [1.25, 2.6, 3.95, 5.3]
        hmax = 3.4
        axis = Line([0.6, base, 0], [6.0, base, 0], color=LINE, stroke_width=2)
        ctitle = lab("实测 q·k 的标准差", 26, SC).move_to([3.3, 2.65, 0])
        bars, vals, dl, rl_ = VGroup(), VGroup(), VGroup(), VGroup()
        for i, x in enumerate(bxs):
            hgt = float(SQ_STD[i]) / 22.62 * hmax
            b = Rectangle(width=0.75, height=hgt, stroke_width=0, fill_color=SC, fill_opacity=0.85).move_to([x, base + hgt / 2, 0])
            bars.add(b)
            vals.add(M(SQ_STD[i], 24, INK).next_to(b, UP, buff=0.08))
            dl.add(M(f"d={SQ[i][0]}", 22, INK).move_to([x, base - 0.3, 0]))
            rl_.add(M(SQ_RT[i], 22, OC).move_to([x, base - 0.72, 0]))
        rl_.add(lab("√d", 24, OC).move_to([0.25, base - 0.72, 0]))
        d4 = lab("除以 √d 后：Var = d / d = 1", 28, VC).move_to([x0, -1.7, 0], aligned_edge=LEFT)
        self.sayq("实测（2000 个 query × 64 个 key）标准差几乎就是 √d。除以 √d，方差就回到 1。",
                  ([FadeIn(ctitle), Create(axis), FadeIn(dl), *[GrowFromEdge(b, DOWN) for b in bars]], 1.3),
                  ([FadeIn(vals), FadeIn(rl_)], 0.7), ([FadeIn(d4, shift=UP * 0.1)], 0.6), extra=1.0)
        self.wipe()

        # ---- one query, 5 keys, d = 128
        xs = [-1.9, -0.7, 0.5, 1.7, 2.9]
        lx = -2.65
        ys = [2.5, 1.9, 0.95, 0.35, -0.6, -1.2]

        def rl(text, y, color=INK):
            return lab(text, 24, color).move_to([lx, y, 0], aligned_edge=RIGHT)

        def note(text, y, color=INK):
            return lab(text, 24, color).move_to([3.65, y, 0], aligned_edge=LEFT)
        r0 = crow(S5, xs, ys[0], nd=1, fills=[sfill(v, -12, 12) for v in S5])
        l0 = rl("d = 128 的分数", ys[0], SC)
        self.say("d = 128：一个 query 对 5 个 key，分数在 ±10 这个量级。", FadeIn(l0), FadeIn(r0), run_time=0.9)
        p0 = crow(P5, xs, ys[1], nd=3, fills=[heat(OC, v, 0, 1) for v in P5])
        pl0 = rl("softmax", ys[1], OC)
        self.say("直接 softmax：0.998 全压在一个 key 上，几乎就是 one-hot。",
                 FadeIn(pl0), *[TransformFromCopy(a, b) for a, b in zip(r0, p0)], run_time=1.0)
        g0 = note("p(1−p) ≈ 0.002", ys[1], RED)
        gf = lab("∂pᵢ / ∂sᵢ = pᵢ(1 − pᵢ)：饱和后梯度消失", 28, RED).move_to([0.5, -2.0, 0])
        self.sayq("梯度要乘 ∂pᵢ/∂sᵢ = pᵢ(1−pᵢ)：0.998 × 0.002 ≈ 0.002，梯度几乎传不回去。",
                  ([FadeIn(gf, shift=UP * 0.1), FadeIn(g0)], 0.8), ([Indicate(p0[1], color=RED, scale_factor=1.06)], 0.8), extra=0.8)

        r1 = crow(S5s, xs, ys[2], fills=[sfill(v, -1.2, 1.2) for v in S5s])
        l1 = rl("÷ √128 ≈ 11.31", ys[2])
        p1 = crow(P5s, xs, ys[3], fills=[heat(OC, v, 0, 1) for v in P5s])
        pl1 = rl("softmax", ys[3], OC)
        g1 = note("p(1−p) 最大 0.24", ys[3], VC)
        self.sayq("除以 √128 ≈ 11.31：分数回到 ±1，权重分散开，p(1−p) 最大 0.24。",
                  ([FadeOut(gf), FadeIn(l1), *[TransformFromCopy(a, b) for a, b in zip(r0, r1)]], 1.0),
                  ([FadeIn(pl1), *[TransformFromCopy(a, b) for a, b in zip(r1, p1)], FadeIn(g1)], 1.0), extra=0.5)
        r2_ = crow(S5d, xs, ys[4], color=XC)
        l2 = rl("÷ 128", ys[4])
        p2 = crow(P5d, xs, ys[5], fills=[heat(OC, v, 0, 1) for v in P5d])
        pl2 = rl("softmax", ys[5], OC)
        g2 = note("接近均匀 0.2", ys[5], RED)
        self.sayq("那为什么不除以 d？方差变成 1/d，分数挤在 0 附近，权重接近均匀。",
                  ([FadeIn(l2), *[TransformFromCopy(a, b) for a, b in zip(r0, r2_)]], 1.0),
                  ([FadeIn(pl2), *[TransformFromCopy(a, b) for a, b in zip(r2_, p2)], FadeIn(g2)], 1.0), extra=0.5)
        self.wipe()
        self.show_card("常见误解：训练后 q、k 早就不独立了，推导还成立吗？", misc(
            "除以 √d 能让整个训练过程的分数都保持方差 1",
            ["它只保证初始化时尺度合适，让训练能起步",
             "之后 q、k 的范数是学出来的；logit 越涨越大就用 QK-Norm",
             "MiniMind 就在 RoPE 之前对每个头的 q、k 做 RMSNorm"]), extra=1.5)
        self.wipe()
        self.show_card("面试：方差是 d，所以除以 √d；除以 d 又太狠。", interview(
            "q·k 是 d 项之和：方差 d，标准差 √d",
            "不缩放 → softmax 饱和成 one-hot → p(1−p) ≈ 0，梯度消失",
            "除以 √d 方差回到 1；除以 d 方差 1/d，分布趋于均匀"), extra=1.0)

    # ================================================================ 4
    def s_mask(self):
        self.section("因果掩码：−∞ 加在 softmax 之前", "4")
        Sg = grid(SP, fills=[[sfill(v, -2, 2) for v in r] for r in SP]).move_to([-3.2, -0.25, 0])
        rl = VGroup(*[lab(t, 24, QC).next_to(Sg[i], LEFT, buff=0.2) for i, t in enumerate(TOK)])
        cl = VGroup(*[lab(t, 24, KC).next_to(Sg[0][j], UP, buff=0.12) for j, t in enumerate(TOK)])
        nm = M("S / √4", 26, SC).next_to(Sg, DOWN, buff=0.25)
        self.say("训练时整句一次喂进去，第 i 个位置要预测下一个词，不能偷看它后面的 token。",
                 FadeIn(Sg), FadeIn(rl), FadeIn(cl), FadeIn(nm), run_time=1.0)
        upper = [(i, j) for i in range(4) for j in range(4) if j > i]
        minf = {(i, j): cell("−∞", CW, CH, fill=tint(RED, 0.35), color=RED, size=24).move_to(Sg[i][j]) for (i, j) in upper}
        nm2 = M("S / √4 + mask", 26, SC).move_to(nm)
        self.say("所以在 softmax 之前，把右上三角 j > i 的分数全换成 −∞。",
                 LaggedStart(*[FadeTransform(Sg[i][j], minf[(i, j)]) for (i, j) in upper], lag_ratio=0.15),
                 Transform(nm, nm2), run_time=1.6)
        Ag = VGroup()
        for i in range(4):
            r = VGroup()
            for j in range(4):
                if j > i:
                    r.add(cell("0", CW, CH, fill=PANEL, color=INK2, size=22))
                else:
                    r.add(cell(n(A[i, j], 3), CW, CH, fill=heat(OC, A[i, j], 0, 1), size=22))
                r[-1].move_to(Sg[i][j])
            Ag.add(r)
        sums = VGroup(*[M("Σ=1", 24, OC).next_to(Ag[i], RIGHT, buff=0.15) for i in range(4)])
        nm3 = M("A = softmax(S/√4 + mask)", 26, OC).move_to(nm)
        olds = VGroup(*[Sg[i][j] for i in range(4) for j in range(4) if j <= i], *minf.values())
        self.sayq("按行 softmax：e^(−∞) = 0，每行只在自己和前文之间分配，和仍为 1。",
                  ([FadeOut(olds), FadeIn(Ag), Transform(nm, nm3)], 1.2), ([FadeIn(sums, shift=LEFT * 0.1)], 0.5))

        px = 0.95
        w1 = VGroup(lab("错法一：未来位置填 0", 26, RED),
                    M("softmax(0.77, 0, 0, 0)", 24, INK),
                    lab("“我” 0.42，未来三个合计 0.58", 26, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        w1.move_to([px, 2.05, 0], aligned_edge=LEFT)
        hl = SurroundingRectangle(Ag[0], color=RED, buff=0.05, stroke_width=3)
        self.say("错法一：填 0。可 e⁰ = 1，未来照样分走权重，“我”只剩 0.42。",
                 FadeIn(w1, shift=LEFT * 0.2), Create(hl), run_time=1.0, extra=0.5)

        w2 = lab("错法二：先 softmax，再把未来乘 0", 26, RED).move_to([px, 0.55, 0], aligned_edge=LEFT)
        xs = [px + 0.55 + 1.15 * k for k in range(4)]
        fr = crow(FULL2, xs, -0.15, nd=3, fills=[heat(OC, v, 0, 1) for v in FULL2])
        frl = VGroup(*[lab(t, 22, KC).move_to([x, -0.62, 0]) for x, t in zip(xs, TOK)])
        hl2 = SurroundingRectangle(Ag[2], color=RED, buff=0.05, stroke_width=3)
        zr = cell("0", CW, CH, fill=PANEL, color=INK2, size=22).move_to(fr[3])
        k1 = lab("只剩 0.557，不再和为 1", 26, RED).move_to([px, -1.2, 0], aligned_edge=LEFT)
        k2 = lab("正确答案里“我”应是 0.981", 26, VC).move_to([px, -1.8, 0], aligned_edge=LEFT)
        self.sayq("错法二：先 softmax 再把未来乘 0。“吃”这行只剩 0.557，正确答案里“我”是 0.981。",
                  ([FadeOut(hl), Create(hl2), FadeIn(w2), FadeIn(fr), FadeIn(frl)], 0.9),
                  ([FadeTransform(fr[3], zr), FadeIn(k1), FadeIn(k2)], 0.8), extra=0.8)
        k3 = lab("分母含未来的分数：信息泄漏", 26, RED).move_to([px, -1.8, 0], aligned_edge=LEFT)
        self.say("更糟的是，分母里含有“苹果”的分数：改一改未来的词，现在的输出就跟着变。",
                 ReplacementTransform(k2, k3), Indicate(zr, color=RED), extra=0.5)
        self.wipe()

        # ---- padding NaN
        cs = 0.62
        pg = VGroup()
        for i in range(TT):
            r = VGroup()
            for j in range(TT):
                ok = PADM[i, j] == 1
                r.add(cell("1" if ok else "0", cs, 0.44, fill=(tint(VC, 0.45) if ok else PANEL), color=(INK if ok else INK2), size=22))
            pg.add(r.arrange(RIGHT, buff=0.05))
        pg.arrange(DOWN, buff=0.05).move_to([-3.0, 0.15, 0])
        tl = ["pad", "pad", "真", "真", "真", "真"]
        prl = VGroup(*[lab(t, 22, RED if t == "pad" else INK).next_to(pg[i], LEFT, buff=0.18) for i, t in enumerate(tl)])
        pcl = VGroup(*[lab(t, 22, RED if t == "pad" else INK).next_to(pg[0][j], UP, buff=0.1) for j, t in enumerate(tl)])
        pn = lab("因果 与 padding 掩码（1 = 能看）", 24, INK).next_to(pg, DOWN, buff=0.25)
        self.say("batch 里长短不一要补 pad。生成时常用左 padding：这条前面补了 2 个 pad。",
                 FadeIn(pg), FadeIn(prl), FadeIn(pcl), FadeIn(pn), run_time=1.0)
        bad = SurroundingRectangle(VGroup(pg[0], pg[1]), color=RED, buff=0.06, stroke_width=3)
        nan = VGroup(lab("pad 行：能看的全是 pad", 26, INK), lab("每一项都是 e^(−∞) = 0", 26, INK),
                     M("softmax = 0 / 0 = NaN", 28, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        nan.move_to([0.9, 1.7, 0], aligned_edge=LEFT)
        fix = VGroup(lab("NaN 会传到后面所有层", 26, RED),
                     M("masked_fill(~mask, finfo.min)", 24, VC), lab("或者把全遮住的行直接置 0", 26, VC)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([0.9, -0.55, 0], aligned_edge=LEFT)
        self.sayq("pad 行一个都不能看：整行 −∞，softmax 得 0/0 = NaN。改用 dtype 最小值，或把这种行置 0。",
                  ([Create(bad), FadeIn(nan, shift=LEFT * 0.2)], 0.9), ([FadeIn(fix, shift=UP * 0.15)], 0.8), extra=1.0)
        self.wipe()

        self.show_card("常见误解：掩码放在 softmax 前后都一样？", misc(
            "先 softmax，再把未来位置乘 0",
            ["行和不再是 1，未来的分数还留在分母里",
             "要在 softmax 之前把分数改成 −∞（或 dtype 最小值）"]), extra=1.0)
        self.wipe()
        self.show_card("面试：因果掩码填 −∞，加在 softmax 之前。", interview(
            "上三角 j > i 填 −∞，softmax 后正好为 0，行和仍为 1",
            "填 0 会让未来分走权重；softmax 后再遮会泄漏未来",
            "整行全遮住得 NaN：用 finfo.min 或把该行置 0"), extra=1.0)

    # ================================================================ 5
    def s_heads(self):
        self.section("多头：拆头与合头", "5")
        cw = 0.98
        Qg = grid(QF, QC, w=cw, fills=[[tint(QC if j < 4 else PURPLE, 0.25) for j in range(8)] for _ in range(4)])
        Qg.move_to([0.55, 0.45, 0])
        ql = VGroup(*[lab(t, 24, INK).next_to(Qg[i], LEFT, buff=0.2) for i, t in enumerate(TOK)])
        sh = M("q_proj(x)：[B, T, C] = [1, 4, 8]", 26, INK).move_to([0, 2.55, 0])
        self.say("真实代码里 x 是 [B, T, C]：这里 B = 1、T = 4、C = 8，乘 W_Q 得到 Q。",
                 FadeIn(sh), FadeIn(Qg), FadeIn(ql), run_time=1.0)
        h1 = VGroup(*[Qg[i][j] for i in range(4) for j in range(4)])
        h2 = VGroup(*[Qg[i][j] for i in range(4) for j in range(4, 8)])
        sh2 = M("view(1, 4, 2, 4)：最后一维 8 = 2 个头 × 4 维", 26, INK).move_to(sh)
        hl1 = lab("头 1", 26, QC).next_to(h1, UP, buff=0.15)
        hl2 = lab("头 2", 26, PURPLE).next_to(h2, UP, buff=0.15)
        self.sayq("view(1, 4, 2, 4)：把最后一维 8 拆成 2 个头 × 4 维，数据一个都没搬。",
                  ([ReplacementTransform(sh, sh2)], 0.6), ([h2.animate.shift(RIGHT * 0.3), FadeIn(hl1), FadeIn(hl2)], 0.8))

        sh3 = M("transpose(1, 2)：[1, 2, 4, 4]", 26, INK).move_to(sh)
        tgt1 = grid(Qh, QC, w=cw).move_to([-3.05, 0.2, 0])
        tgt2 = grid(Q2, PURPLE, w=cw).move_to([3.35, 0.2, 0])
        l1 = VGroup(*[lab(t, 22, INK).next_to(tgt1[i], LEFT, buff=0.15) for i, t in enumerate(TOK)])
        l2 = VGroup(*[lab(t, 22, INK).next_to(tgt2[i], LEFT, buff=0.15) for i, t in enumerate(TOK)])
        mv = [Qg[i][j].animate.move_to(tgt1[i][j]) for i in range(4) for j in range(4)] + \
             [Qg[i][j].animate.move_to(tgt2[i][j - 4]) for i in range(4) for j in range(4, 8)]
        self.sayq("transpose(1, 2) 把头维换到前面：[1, 2, 4, 4]，每个头一张 4×4 的 Q。",
                  ([ReplacementTransform(sh2, sh3), ReplacementTransform(ql, l1), FadeIn(l2), *mv,
                    hl1.animate.next_to(tgt1, UP, buff=0.15), hl2.animate.next_to(tgt2, UP, buff=0.15)], 1.4))
        same = lab("头 1 就是前面手算用的那张 Q", 26, QC).move_to([-3.05, -1.85, 0])
        bat = lab("@ 把 (B, 头) 当成批维", 26, PURPLE).move_to([3.35, -1.85, 0])
        self.say("K、V 也一样拆。@ 把 (B, 头) 当批维，两个头各算各的注意力。",
                 FadeIn(same), FadeIn(bat), run_time=0.8, extra=0.5)
        self.wipe()

        # ---- what each head buys
        def arow(vals, color, x, y):
            return VGroup(*[cell(n(v, 3), 1.1, CH, fill=heat(color, v, 0, 1), size=22) for v in vals]).arrange(RIGHT, buff=GP).move_to([x, y, 0])
        t0 = lab("同一个 query“爱”，两个头的注意力权重", 28, INK).move_to([0, 2.55, 0])
        hdr = VGroup(lab("我", 26, KC), lab("爱", 26, KC)).arrange(RIGHT, buff=0.35).move_to([1.0, 1.75, 0])
        a1 = arow(A[1, :2], QC, 1.0, 1.15)
        a2 = arow(A2[1, :2], PURPLE, 1.0, 0.45)
        for k in range(2):
            hdr[k].move_to([a1[k].get_x(), 1.75, 0])
        la1 = lab("头 1", 26, QC).next_to(a1, LEFT, buff=0.3)
        la2 = lab("头 2", 26, PURPLE).next_to(a2, LEFT, buff=0.3)
        b1 = lab("单头：每个 token 只能给出一种加权平均", 26, RED).move_to([0, -0.65, 0])
        b2 = lab("多头：h 个子空间、h 种分布，各看各的关系", 26, VC).move_to([0, -1.3, 0])
        self.sayq("同一个“爱”：头 1 把 0.866 给自己，头 2 更多去看“我”。这就是多头买到的：h 种分布。",
                  ([FadeIn(t0), FadeIn(hdr), FadeIn(a1), FadeIn(a2), FadeIn(la1), FadeIn(la2)], 1.0),
                  ([FadeIn(b1), FadeIn(b2)], 0.7), extra=1.0)
        self.wipe()

        # ---- merge
        chain = [("每个头的输出", "[1, 2, 4, 4]", INK), (".transpose(1, 2)", "[1, 4, 2, 4]", INK),
                 (".contiguous().view(1, 4, 8)", "[1, 4, 8]", OC), ("o_proj：C × C 线性层", "[1, 4, 8]", VC)]
        cg = VGroup()
        for k, (a, b, c) in enumerate(chain):
            y = 2.3 - 0.7 * k
            cg.add(VGroup(M(a, 26, c).move_to([-0.5, y, 0], aligned_edge=RIGHT), M(b, 26, c).move_to([0.8, y, 0], aligned_edge=LEFT)))
        why = lab("transpose 后内存不连续，view 前要 contiguous（或直接 reshape）", 26, INK).move_to([0, -0.6, 0])
        self.sayq("合头反过来：transpose 回 [1, 4, 2, 4]，contiguous 后 view 成 [1, 4, 8]，再过 o_proj。",
                  ([LaggedStart(*[FadeIn(r, shift=DOWN * 0.1) for r in cg], lag_ratio=0.3)], 1.6), ([FadeIn(why)], 0.5), extra=0.8)
        self.wipe()

        # ---- the classic bug
        def igrid(vals, color, w=0.62):
            return grid([[str(v) for v in r] for r in vals], color, w=w, h=0.46)
        tg = igrid(ARNG[0], XC).move_to([-4.3, 0.4, 0])
        tgl = lab("3 个 token，C = 4", 24, INK).next_to(tg, UP, buff=0.2)
        rg = igrid(RIGHT0, VC).move_to([0.3, 0.4, 0])
        rgl = lab("正确：头 0", 24, VC).next_to(rg, UP, buff=0.2)
        rgc = M("view(1,3,2,2)", 24, VC).next_to(rg, DOWN, buff=0.2)
        rgc2 = M(".transpose(1,2)", 24, VC).next_to(rgc, DOWN, buff=0.1)
        wg = igrid(WRONG0, RED).move_to([4.4, 0.4, 0])
        wgl = lab("错误：头 0", 24, RED).next_to(wg, UP, buff=0.2)
        wgc = M("view(1,2,3,2)", 24, RED).next_to(wg, DOWN, buff=0.2)
        self.sayq("最容易错的是直接 view(B, h, T, d)。3 个 token、C = 4：正确的头 0 拿到 0 1、4 5、8 9。",
                  ([FadeIn(tg), FadeIn(tgl)], 0.7), ([FadeIn(rg), FadeIn(rgl), FadeIn(rgc), FadeIn(rgc2)], 0.8), extra=0.5)
        bug = lab("形状一样，不报错，但结果全错", 26, RED).move_to([2.35, -1.85, 0])
        self.say("直接 view：头 0 拿到 0 1、2 3、4 5，把两个 token 混进一个头。形状对，不报错。",
                 FadeIn(wg), FadeIn(wgl), FadeIn(wgc), FadeIn(bug), run_time=0.9, extra=0.5)
        self.wipe()

        # ---- parameters and FLOPs
        p1 = lab("W_Q、W_K、W_V、W_O：每个都是 C × C", 28, INK).move_to([0, 2.45, 0])
        rowsp = VGroup(
            VGroup(lab("1 个头 × 8 维", 26, QC), M("4 × 8 × 8 = 256", 26, INK)).arrange(RIGHT, buff=0.6),
            VGroup(lab("2 个头 × 4 维", 26, PURPLE), M("4 × 8 × 8 = 256", 26, INK)).arrange(RIGHT, buff=0.6),
            VGroup(lab("MiniMind，C = 768", 26, OC), M("4 × 768² = 2,359,296", 26, INK)).arrange(RIGHT, buff=0.6),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([0, 1.1, 0])
        f1 = M("打分乘加次数 = h × T² × d = T² × C", 28, OC).move_to([0, -0.55, 0])
        f2 = M("2 × 4² × 4 = 1 × 4² × 8 = 128", 26, INK).move_to([0, -1.2, 0])
        self.sayq("四个投影都是 C × C，参数和头数无关；打分算力 h × T² × d = T² × C，也一样。",
                  ([FadeIn(p1)], 0.5), ([LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in rowsp], lag_ratio=0.3)], 1.2),
                  ([FadeIn(f1, shift=UP * 0.1), FadeIn(f2)], 0.7), extra=1.0)
        self.wipe()
        self.show_card("常见误解：头越多参数越多？", misc(
            "多头注意力比单头多参数、多算力",
            ["总宽度 C 不变，只是切成 h 份，d = C / h",
             "参数 4C²、打分 FLOPs T²·C，都和 h 无关"]), extra=1.0)
        self.wipe()
        self.show_card("面试：拆头 view + transpose，合头 transpose + contiguous + view。", interview(
            "拆头 view(B,T,h,d).transpose(1,2) → [B, h, T, d]",
            "合头 transpose(1,2).contiguous().view(B,T,C)，再 o_proj",
            "多头换来 h 种注意力分布，参数和 FLOPs 不变"), extra=1.0)

    # ================================================================ 6
    def s_gqa(self):
        self.section("GQA / MQA：几个 Q 头共用一组 K、V", "6")
        qb = VGroup(*[hbox(f"Q{i + 1}", 1.0, 0.6, QC, size=24, mono=True) for i in range(8)]).arrange(RIGHT, buff=0.42)
        qb.move_to([0, 2.45, 0])
        kv = VGroup()
        for g in range(4):
            kv.add(VGroup(hbox(f"K{g + 1}", 0.95, 0.6, KC, size=24, mono=True),
                          hbox(f"V{g + 1}", 0.95, 0.6, VC, size=24, mono=True)).arrange(RIGHT, buff=0.08))
        kv.arrange(RIGHT, buff=0.95).move_to([0, 0.95, 0])
        cfg = lab("MiniMind：hidden 768，8 个 Q 头 × 96 维，只有 4 个 KV 头", 26, INK).move_to([0, -0.05, 0])
        links = VGroup(*[Line(qb[i].get_bottom(), kv[i // 2].get_top(), color=OC, stroke_width=3) for i in range(8)])
        pj = VGroup(M("q_proj：768 → 8 × 96 = 768", 26, QC), M("k_proj、v_proj：768 → 4 × 96 = 384", 26, KC)
                    ).arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to([0, -1.15, 0])
        self.sayq("MiniMind：8 个 Q 头、每头 96 维，但只有 4 个 KV 头，k_proj、v_proj 只投到 384 维。",
                  ([FadeIn(qb), FadeIn(kv), FadeIn(cfg)], 1.0), ([FadeIn(pj, shift=UP * 0.1)], 0.7), extra=0.8)
        self.say("算注意力前做 repeat_kv：每个 KV 头复制给相邻的 2 个 Q 头。",
                 LaggedStart(*[Create(l) for l in links], lag_ratio=0.12), run_time=1.2)
        self.wipe()

        # ---- repeat_kv example (minimind notebook): 2 KV heads, head_dim 3, n_rep 4
        src = grid([[str(v) for v in r] for r in RK], KC, w=0.62).move_to([-4.0, 0.6, 0])
        srl = VGroup(*[lab(f"KV 头 {i}", 24, KC).next_to(src[i], LEFT, buff=0.2) for i in range(2)])
        stl = lab("2 个 KV 头", 24, INK).next_to(src, UP, buff=0.2)
        dst = grid([[str(v) for v in r] for r in RKV], KC, w=0.62, h=0.4,
                   fills=[[tint(KC if i < 4 else OC, 0.35) for _ in range(3)] for i in range(8)]).move_to([-0.1, 0.45, 0])
        drl = VGroup(*[lab(f"头 {i}", 22, INK).next_to(dst[i], LEFT, buff=0.2) for i in range(8)])
        dtl = lab("repeat_kv(n_rep = 4)", 24, INK).next_to(dst, UP, buff=0.2)
        ar = arrow(src.get_right() + RIGHT * 0.1, dst.get_left() + LEFT * 0.9, color=INK2)
        self.say("小例子：2 个 KV 头、复制 4 份。头 0 到 3 都是 0 1 2，头 4 到 7 都是 3 4 5。",
                 FadeIn(src), FadeIn(srl), FadeIn(stl), GrowArrow(ar), FadeIn(dst), FadeIn(drl), FadeIn(dtl),
                 run_time=1.3, extra=0.5)
        code = VGroup(M("x[:, :, None]", 24, VC), M(".expand(B, G, n, T, d)", 24, VC), M(".reshape(B, G·n, T, d)", 24, VC),
                      lab("相邻的 Q 头一组", 24, VC)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        code.move_to([1.8, 1.75, 0], aligned_edge=LEFT)
        wrong = VGroup(M("repeat(1, n, 1, 1)", 24, RED), lab("排成 0 1 0 1 交错，组配错", 24, RED)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([1.8, -0.75, 0], aligned_edge=LEFT)
        assert code.get_right()[0] < 6.6 and wrong.get_right()[0] < 6.6
        self.say("expand 再 reshape，等价于 repeat_interleave；用 repeat 会排成 0 1 0 1，组就配错了。",
                 FadeIn(code), FadeIn(wrong), run_time=0.9, extra=0.5)
        self.wipe()

        # ---- what shrinks
        items = [("K、V 投影参数", "变小", VC), ("K、V 张量 / KV cache", "变小", VC), ("解码时读 cache 的带宽", "变小", VC),
                 ("Q 头数、打分矩阵 [B, 8, T, T]", "不变", RED), ("注意力 FLOPs", "不变", RED)]
        tb = VGroup()
        for k, (a, b, c) in enumerate(items):
            y = 2.3 - 0.62 * k
            tb.add(VGroup(lab(a, 26, INK).move_to([-1.0, y, 0], aligned_edge=RIGHT), lab(b, 26, c, weight=BOLD).move_to([0.6, y, 0], aligned_edge=LEFT)))
        self.sayq("变小的是 K、V 的参数、KV cache 和读 cache 的带宽；Q 头一个没少，FLOPs 不变。",
                  ([*[FadeIn(r, shift=RIGHT * 0.1) for r in tb[:3]]], 1.0), ([*[FadeIn(r, shift=RIGHT * 0.1) for r in tb[3:]]], 0.8), extra=1.0)
        self.wipe()

        # ---- parameter and cache bills
        x0, bmax = -1.6, 6.0
        rows = [("MHA  8 组", 8, KC), ("GQA  4 组", 4, OC), ("MQA  1 组", 1, VC)]
        pt = lab("每层注意力参数", 28, INK).move_to([0, 2.65, 0])
        pb = VGroup()
        for k, (nm, g, c) in enumerate(rows):
            y = 1.95 - 0.62 * k
            b = hbar(PAR[g] / PAR[8] * bmax, c).move_to([x0, y, 0], aligned_edge=LEFT)
            pb.add(VGroup(lab(nm, 26, c).move_to([x0 - 0.3, y, 0], aligned_edge=RIGHT), b,
                          M(f"{PAR[g]:,}", 24, BG).move_to(b.get_right() + LEFT * 0.12, aligned_edge=RIGHT)))
        pf = M("q、o：2 × 768 × 768      k、v：2 × 768 × KV头 × 96", 24, INK).move_to([0, 0.05, 0])
        self.sayq("参数账：MHA 每层 2,359,296；GQA 1,769,472，少了 25%；MQA 1,327,104。",
                  ([FadeIn(pt)], 0.4), ([*[FadeIn(r[0]) for r in pb], *[GrowFromEdge(r[1], LEFT) for r in pb]], 1.0),
                  ([*[FadeIn(r[2]) for r in pb], FadeIn(pf)], 0.5), extra=0.8)
        self.wipe()
        kt = lab("KV cache：每 token 每层存 2 × KV头 × 96 个数，bf16 每个 2 字节", 26, INK).move_to([0, 2.6, 0])
        kb = VGroup()
        for k, (nm, g, c) in enumerate(rows):
            y = 1.7 - 0.62 * k
            b = hbar(KVMB[g] / KVMB[8] * bmax, c).move_to([x0, y, 0], aligned_edge=LEFT)
            kb.add(VGroup(lab(nm, 26, c).move_to([x0 - 0.3, y, 0], aligned_edge=RIGHT), b,
                          M(f"{KVMB[g]:.0f} MB", 24, INK).next_to(b, RIGHT, buff=0.15)))
        kf = M("2 × 8 层 × 4 × 96 × 2 字节 = 12 KB / token", 26, OC).move_to([0, -0.4, 0])
        kf2 = M("× 32768 个 token = 384 MB / 条序列", 26, OC).move_to([0, -1.0, 0])
        self.sayq("KV cache 账：8 层、32K 上下文，MHA 768 MB，GQA 384 MB，MQA 只要 96 MB。",
                  ([FadeIn(kt)], 0.4), ([*[FadeIn(r[0]) for r in kb], *[GrowFromEdge(r[1], LEFT) for r in kb], *[FadeIn(r[2]) for r in kb]], 1.0),
                  ([FadeIn(kf), FadeIn(kf2)], 0.6), extra=1.0)
        self.wipe()

        # ---- quality
        qa = VGroup(hbox("MHA", 2.0, 0.75, KC, size=28, mono=True), hbox("GQA", 2.0, 0.75, OC, size=28, mono=True),
                    hbox("MQA", 2.0, 0.75, VC, size=28, mono=True)).arrange(RIGHT, buff=1.6).move_to([0, 1.6, 0])
        qar = VGroup(arrow(qa[0].get_right(), qa[1].get_left(), color=INK2), arrow(qa[1].get_right(), qa[2].get_left(), color=INK2))
        ql = VGroup(lab("效果最好", 24, INK).next_to(qa[0], DOWN, buff=0.2), lab("接近 MHA", 24, OC).next_to(qa[1], DOWN, buff=0.2),
                    lab("掉点明显", 24, RED).next_to(qa[2], DOWN, buff=0.2))
        self.say("代价是表达力：共享越多，K、V 越不够分。MQA 掉点明显，GQA 接近 MHA。",
                 FadeIn(qa), GrowArrow(qar[0]), GrowArrow(qar[1]), FadeIn(ql), run_time=1.0)
        self.wipe()
        self.show_card("常见误解：GQA 是让几个头共用 Q？", misc(
            "GQA 共享 Q，所以注意力的计算量也省了",
            ["共享的是 K、V；Q 头一个不少", "省的是 KV cache 和带宽，FLOPs 不变"]), extra=1.0)
        self.wipe()
        self.show_card("面试：GQA 省 KV cache 和带宽，不省 FLOPs。", interview(
            "K、V 只有 G 个头，repeat_kv 让相邻 h/G 个 Q 头共用",
            "KV cache ∝ KV 头数：MiniMind 8 → 4，768 MB → 384 MB",
            "MQA 是 G = 1，最省但掉点；GQA 是折中"), extra=1.0)

    # ================================================================ 7
    def s_myth(self):
        self.section("注意力权重 ≠ 重要性", "7")
        cols = [-4.2, -1.6, 1.0, 3.8]
        th = VGroup(*[lab(t, 26, c).move_to([x, 2.4, 0]) for t, c, x in
                      zip(["token", "权重 aⱼ", "‖vⱼ‖", "‖aⱼ vⱼ‖"], [INK, OC, VC, SC], cols)])
        rows = VGroup()
        for j in range(4):
            y = 1.7 - 0.6 * j
            rows.add(VGroup(lab(TOK[j], 26, KC).move_to([cols[0], y, 0]), M(n(PR[j], 3), 26, OC).move_to([cols[1], y, 0])))
        nv = VGroup(*[M(n(VN[j]), 26, VC).move_to([cols[2], 1.7 - 0.6 * j, 0]) for j in range(4)])
        fm = lab("oᵢ = Σⱼ aᵢⱼ vⱼ", 30, INK).move_to([0, -1.15, 0])
        self.sayq("权重大就更重要吗？输出是 Σ aⱼvⱼ，贡献要看 aⱼvⱼ 有多长，不只看 aⱼ。",
                  ([FadeIn(th[:2]), *[FadeIn(r) for r in rows]], 0.8), ([FadeIn(th[2]), FadeIn(nv), FadeIn(fm)], 0.8), extra=0.5)
        cv = VGroup(*[M(n(CONTR[j], 3), 26, SC).move_to([cols[3], 1.7 - 0.6 * j, 0]) for j in range(4)])
        hb = VGroup(SurroundingRectangle(VGroup(rows[1][1], rows[2][1]), color=OC, buff=0.1, stroke_width=3),
                    SurroundingRectangle(VGroup(cv[1], cv[2]), color=SC, buff=0.1, stroke_width=3))
        rk = lab("权重：吃 > 爱      贡献：爱 > 吃", 28, RED).move_to([0, -1.85, 0])
        self.sayq("“吃”权重 0.505 最高，可 v爱 更长：乘起来“爱”0.960，反超“吃”的 0.949。",
                  ([FadeIn(th[3]), FadeIn(cv)], 0.8), ([Create(hb), FadeIn(rk)], 0.6), extra=1.0)
        more = lab("后面还有 W_O、残差、其他头、其他层", 26, INK).move_to([0, -1.15, 0])
        self.say("而且后面还有 W_O、残差、其他头和其他层，一张权重图解释不了模型。",
                 ReplacementTransform(fm, more), run_time=0.8)
        self.wipe()
        self.show_card("面试：注意力权重是混合系数，不是解释。", interview(
            "贡献看 ‖aⱼ vⱼ‖：这一行里“爱”0.960 反超“吃”0.949",
            "之后还有 W_O、残差和更多层，单张注意力图说明不了因果",
            "要解释模型，用梯度归因或消融"), extra=1.0)
