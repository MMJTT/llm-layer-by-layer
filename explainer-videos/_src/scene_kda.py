import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math


# ---------------- data: same seed and same draw order as the site's KDA animation (dₖ = dᵥ = 4)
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


_r = _rng(20251030)


def _gauss():
    u = max(1e-9, _r()); v = _r()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


def _rv(n, sd):
    return np.array([_gauss() * sd for _ in range(n)])


def _unit(a):
    return a / np.linalg.norm(a)


KL = [_unit(_rv(4, 1)) for _ in range(3)]
VL = [_rv(4, 0.6) for _ in range(3)]
QL = _unit(_rv(4, 1))
KA = _unit(_rv(4, 1)); KB = _unit(_rv(4, 1))
V1, VM, V2 = _rv(4, 0.6), _rv(4, 0.6), _rv(4, 0.6)
KN = _unit(_rv(4, 1)); VN = _rv(4, 0.6); QN = _unit(_rv(4, 1))

# ---- section 1: the two costs of softmax attention
MB = {T_: T_ * T_ * 4 / 2 ** 20 for T_ in (1024, 2048)}          # fp32 score matrix, one head
assert MB[1024] == 4 and MB[2048] == 16
KV64 = 2 * 4096 * 64
ST64 = 64 * 64
assert KV64 == 524288 and ST64 == 4096 and KV64 // ST64 == 128

# ---- section 2: re-association and the RNN view
T2D = 4096 ** 2 * 128
TD2 = 4096 * 128 ** 2
assert T2D // TD2 == 32 and f"{T2D / 1e8:.1f}" == "21.5" and round(TD2 / 1e4) == 6711
SS = [np.zeros((4, 4))]
for t in range(3):
    SS.append(SS[-1] + np.outer(KL[t], VL[t]))
OL = SS[3].T @ QL
QK = [float(QL @ KL[i]) for i in range(3)]
assert np.allclose(OL, sum(QK[i] * VL[i] for i in range(3)))
assert [f"{x:.2f}" for x in QK] == ["0.33", "-0.74", "0.27"]

# ---- section 3: associative-memory capacity (dₖ = 64, random unit keys, measured mean relative error)
NS = [4, 8, 16, 32, 64, 96, 128, 192, 256]
ERR_R = [0.170, 0.273, 0.463, 0.727, 0.987, 1.232, 1.422, 1.733, 2.024]
TH = [math.sqrt((n - 1) / 64) for n in NS]
assert [f"{x:.3f}" for x in TH] == ["0.217", "0.331", "0.484", "0.696", "0.992", "1.218", "1.409", "1.728", "1.996"]

# integer example: k writes v1, k' writes v', k writes v2
E = np.eye(4)
K0, K1 = E[0], E[1]
W1, WM, W2 = E[0], E[2], E[1]
S_LIN_I = np.outer(K0, W1) + np.outer(K1, WM) + np.outer(K0, W2)
assert (S_LIN_I.T @ K0).tolist() == [1, 1, 0, 0]


def dstep(S, k, v, b=1.0):
    return S + b * np.outer(k, v - S.T @ k)


S_D2 = dstep(dstep(np.zeros((4, 4)), K0, W1), K1, WM)
VOLD_I = S_D2.T @ K0
ERR_I = W2 - VOLD_I
S_D3 = S_D2 + np.outer(K0, ERR_I)
assert VOLD_I.tolist() == [1, 0, 0, 0] and ERR_I.tolist() == [-1, 1, 0, 0]
assert (S_D3.T @ K0).tolist() == [0, 1, 0, 0] and (S_D3.T @ K1).tolist() == [0, 0, 1, 0]
assert np.allclose(S_D3, dstep(S_D2, K0, W2))

# ---- section 4: delta rule
# one SGD step on L = 1/2 ||S^T k - v||^2 equals the delta update (checked numerically on the seeded state)
SD = dstep(dstep(np.zeros((4, 4)), KA, V1), KB, VM)
_g = np.outer(KA, SD.T @ KA - V2)
assert np.allclose(SD - 0.7 * _g, (np.eye(4) - 0.7 * np.outer(KA, KA)) @ SD + 0.7 * np.outer(KA, V2))
EIG_OK = 1 - 0.7 * 1.0 ** 2
EIG_BAD = 1 - 0.7 * 2.0 ** 2
assert round(EIG_OK, 2) == 0.3 and round(EIG_BAD, 2) == -1.8
_ev = np.linalg.eigvalsh(np.eye(4) - 0.7 * np.outer(2 * KA, 2 * KA))
assert abs(_ev.min() - EIG_BAD) < 1e-9 and np.allclose(sorted(_ev)[1:], 1)
# capacity split by write order (N = 128 into dₖ = 64): linear all / delta all / delta newest 8 / delta oldest 8
CAP128 = [("线性注意力：全部", 1.423, KC), ("delta：全部", 0.976, QC), ("delta：最近 8 个", 0.318, VC), ("delta：最早 8 个", 1.333, RED)]
# overwrite recall task accuracy: (32 writes, 64 writes)
RECALL = [("线性注意力", 0.481, 0.306, KC), ("softmax（无位置编码）", 0.480, 0.303, SC), ("DeltaNet", 1.0, 1.0, VC)]

# seeded state used for the gate demos (delta rule wrote (k,v1), (k',v'), (k,v2))
SNEW = dstep(SD, KA, V2)
assert np.allclose(SNEW.T @ KA, V2)

# ---- section 5: gates
AG = 0.6
SG = AG * SNEW
CTX = [("DeltaNet", 0.491, 0.527, QC), ("GDN（边界 α = 0）", -0.022, 0.475, VC)]

# ---- section 6: KDA
AK = np.array([0.95, 0.40, 0.80, 0.15])
SKD = AK[:, None] * SNEW
STEPS = 40
GDN40 = 0.9 ** STEPS
KDA_FACT40 = 1.0 ** STEPS
KDA_OLD40 = 0.85 ** STEPS
assert f"{GDN40:.3f}" == "0.015" and f"{KDA_OLD40:.3f}" == "0.002" and KDA_FACT40 == 1.0
# full KDA step from the animation: beta = 0.7, alpha = [0.9, 0.5, 0.97, 0.3]
BN = 0.7
AN = np.array([0.9, 0.5, 0.97, 0.3])
F1 = AN[:, None] * SNEW
FOLD = F1.T @ KN
FERR = VN - FOLD
FW = BN * np.outer(KN, FERR)
F2 = F1 + FW
FO = F2.T @ QN
assert np.allclose(F2.T @ KN, FOLD + BN * FERR)
assert np.allclose(F2, (np.eye(4) - BN * np.outer(KN, KN)) @ np.diag(AN) @ SNEW + BN * np.outer(KN, VN))

# ---- section 7: chunkwise
TT, CC, DD = 2048, 64, 128
assert TT // CC == 32
CH_COST = TT * CC * DD + TT * DD ** 2
FULL_COST = TT ** 2 * DD
assert CH_COST == 50331648 and FULL_COST == 536870912
assert f"{CH_COST / 1e8:.1f}" == "0.5" and f"{FULL_COST / 1e8:.1f}" == "5.4" and round(FULL_COST / CH_COST) == 11

# ---- section 8: Kimi Linear (27 layers; full attention at 4, 8, 12, 16, 20, 24, 27), bf16, batch 1
FULL_L = [4, 8, 12, 16, 20, 24, 27]
MLA_TOK = 512 + 64
KDA_ST = 32 * 128 * 128 + 3 * 4096 * 3
assert MLA_TOK == 576 and KDA_ST == 561152 and round(KDA_ST / MLA_TOK) == 974


def cache_pair(T_):
    full = 27 * MLA_TOK * T_ * 2
    hyb = (7 * MLA_TOK * T_ + 20 * KDA_ST) * 2
    return full, hyb, 1 - hyb / full


CROWS = []
for T_, nm in [(4096, "4K"), (32768, "32K"), (131072, "128K"), (1048576, "1M")]:
    f_, h_, r_ = cache_pair(T_)
    CROWS.append((nm, f_, h_, r_))
assert [f"{r[3] * 100:.1f}" for r in CROWS] == ["56.5", "71.9", "73.5", "74.0"]
assert f"{CROWS[3][1] / 2 ** 30:.1f}" == "30.4" and f"{CROWS[3][2] / 2 ** 30:.1f}" == "7.9"
assert f"{(1 - 7 / 27) * 100:.1f}" == "74.1"
P_ = 32 * 128
KDA_PAR = 3 * 2304 * P_ + 3 * P_ * 4 + 2 * (2304 * 128 + 128 * P_) + 2304 * 32 + 32 + P_ + 128 + P_ * 2304
MLA_PAR = 2304 * 32 * 192 + 2304 * 576 + 512 + 512 * 32 * 256 + 32 * 128 * 2304
assert KDA_PAR == 39514272 and MLA_PAR == 29114880


def gib(b):
    return f"{b / 2 ** 30:.2f} GiB" if b >= 2 ** 30 else f"{b / 2 ** 20:.0f} MiB"


CW, CH = 0.95, 0.46


def n2(x, nd=2):
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


def G(vals, color, w=CW, h=CH, size=20, vmax=1.2, gap=0.06, nd=2):
    vals = np.atleast_2d(np.asarray(vals, dtype=float))
    fills = [[heat(color, abs(v), 0, vmax) for v in row] for row in vals]
    return matrix([[n2(v, nd) for v in row] for row in vals], w=w, h=h, size=size, fills=fills, gap=gap)


def col(v):
    return np.asarray(v).reshape(-1, 1)


def F(text, size=30, color=INK, **kw):
    """Formula label (unicode sub/superscripts) in the CJK font with fallback."""
    return T(text, size=size, color=color, **kw)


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
    return card("常见误解", [(wrong, INK), (right, VC)], RED, width=width)


def interview(*lines, width=11.5):
    return card("面试这样答", [(l, INK) for l in lines], OC, width=width)


def hbar(val, vmax, width, color, h=0.42):
    return Rectangle(width=max(0.02, width * val / vmax), height=h, stroke_width=0, fill_color=color, fill_opacity=0.85)


class KDAVideo(Explainer):
    VIDEO_NAME = "kda"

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
        only = os.environ.get("KDA_ONLY")      # draft helper: e.g. KDA_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("线性注意力 → DeltaNet → KDA",
                            "把 KV cache 换成一个固定大小、会改写、会遗忘的状态 S")
        secs = [self.sec_cost, self.sec_rnn, self.sec_capacity, self.sec_delta,
                self.sec_gdn, self.sec_kda, self.sec_chunk, self.sec_hybrid]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "softmax 拆不开：训练 O(T²d)，cache 随长度涨",
            "换结合顺序：S = Σ kᵢvᵢᵀ，线性注意力就是 RNN",
            "纯累加：会串扰，也不能覆写",
            "delta rule：读旧值、写误差，一步 SGD",
            "KDA：Diag(α) 逐通道遗忘",
            "分块并行训练；约 3:1 混合 MLA",
        ])

    # ------------------------------------------------------------ 1
    def sec_cost(self):
        self.section("softmax 注意力的两笔账", "1")
        num = F("oₜ = Σᵢ exp(qₜ⋅kᵢ/√d) vᵢ", size=32)
        sl = F("／", size=32)
        den = F("Σⱼ exp(qₜ⋅kⱼ/√d)", size=32, color=SC)
        fm = VGroup(num, sl, den).arrange(RIGHT, buff=0.2).move_to([0, 2.45, 0])
        dbox = SurroundingRectangle(den, color=SC, buff=0.1, corner_radius=0.08)
        dlab = T("分母要对全部 j 求和", size=24, color=SC).next_to(dbox, DOWN, buff=0.15)
        self.sayq("softmax：分母对所有 j 求和，把全部 qₜ⋅kⱼ 绑在一起归一化",
                  ([FadeIn(fm)], 0.8),
                  ([Create(dbox), FadeIn(dlab)], 0.7))

        def sgrid(n):
            sz = (2.3 - (n - 1) * 0.03) / n
            sq = []
            for i in range(n):
                for j in range(n):
                    on = j <= i
                    sq.append(Square(sz, stroke_color=BG, stroke_width=1,
                                     fill_color=SC if on else PANEL2,
                                     fill_opacity=(0.35 + 0.5 * ((i * 7 + j * 3) % 5) / 4) if on else 1))
            return VGroup(*sq).arrange_in_grid(n, n, buff=0.03)

        g4 = sgrid(4).move_to([-4.0, -0.05, 0])
        g8 = sgrid(8).move_to(g4)
        glab = T("分数矩阵 T×T", size=26, color=SC, weight=BOLD).next_to(g4, UP, buff=0.2)
        gcnt = T("T = 4：16 个分数", size=24, color=INK).next_to(g4, DOWN, buff=0.2)
        gcnt8 = T("T = 8：64 个分数", size=24, color=INK).move_to(gcnt)
        self.sayq("训练时只能算满 T×T 的分数矩阵：T 翻倍，分数变 4 倍",
                  ([FadeOut(dlab), FadeIn(g4), FadeIn(glab), FadeIn(gcnt)], 0.8),
                  ([Transform(g4, g8), Transform(gcnt, gcnt8)], 1.0))

        bx0 = -0.6
        rows = VGroup()
        for i, (Tn, mb) in enumerate([(1024, MB[1024]), (2048, MB[2048])]):
            y = 0.95 - i * 0.85
            lab = M(f"T = {Tn}", size=24, color=INK).move_to([bx0, y, 0], aligned_edge=LEFT)
            r = hbar(mb, 16, 3.6, SC).move_to([bx0 + 2.3, y, 0], aligned_edge=LEFT)
            v = T(f"{mb:.0f} MB", size=24, color=INK).next_to(r, RIGHT, buff=0.15)
            rows.add(VGroup(lab, r, v))
        rhead = T("单头 fp32 分数矩阵，计算 O(T²d)", size=24, color=OC, weight=BOLD).move_to([bx0, 1.75, 0], aligned_edge=LEFT)
        self.sayq("单头 fp32：T = 1024 是 4 MB，T = 2048 就是 16 MB",
                  ([FadeIn(rhead), *[FadeIn(r[0]) for r in rows], *[GrowFromEdge(r[1], LEFT) for r in rows],
                    *[FadeIn(r[2]) for r in rows]], 1.0))
        mc = misc("FlashAttention 把 O(T²) 消掉了？", "其实：只是不存整张矩阵，计算量没变", width=6.6)
        mc.move_to([bx0 + 3.3, -1.5, 0])
        self.say("常见误解：FlashAttention 只省显存，计算还是 O(T²d)", FadeIn(mc, shift=UP * 0.1), run_time=0.7)
        self.wipe()

        sz = 0.3

        def cache(c):
            return VGroup(*[Square(sz, stroke_color=BG, stroke_width=1, fill_color=c, fill_opacity=0.75)
                            for _ in range(32)]).arrange_in_grid(4, 8, buff=0.04, flow_order="dr")
        Kc = cache(KC).move_to([-3.2, 1.6, 0])
        Vc = cache(VC).move_to([-3.2, -0.35, 0])
        for g in (Kc, Vc):
            for i, sq in enumerate(g):
                if i >= 4:
                    sq.set_opacity(0)
        Kl = T("K cache", size=24, color=KC, weight=BOLD).next_to(Kc, UP, buff=0.15).align_to(Kc, LEFT)
        Vl = T("V cache", size=24, color=VC, weight=BOLD).next_to(Vc, UP, buff=0.15).align_to(Vc, LEFT)

        def cnt(t):
            return T(f"2 × d × t = 2 × 4 × {t} = {8 * t} 个数", size=24, color=INK).move_to([-3.2, -1.65, 0])
        cc = cnt(1)
        steps = []
        for t in range(2, 9):
            news = list(Kc[(t - 1) * 4:t * 4]) + list(Vc[(t - 1) * 4:t * 4])
            steps.append(([*[sq.animate.set_fill(opacity=0.75).set_stroke(opacity=1) for sq in news],
                           Transform(cc, cnt(t))], 0.3))
        self.sayq("第二笔账在解码：每生成一个 token，K、V cache 各多一列",
                  ([FadeIn(Kl), FadeIn(Vl), FadeIn(Kc), FadeIn(Vc), FadeIn(cc)], 0.6), *steps)
        big = VGroup(T("d = 64、t = 4096：", size=26, color=INK),
                     M(f"2 × 4096 × 64 = {KV64:,}", size=26, color=OC, weight=BOLD)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        big.move_to([2.9, 1.7, 0])
        per = T("每步都要和这 t 个 key 算分数：O(t)", size=24, color=INK).next_to(big, DOWN, buff=0.3).align_to(big, LEFT)
        self.sayq("d = 64、t = 4096 时每头要存 52 万个数，每步还要全读一遍",
                  ([FadeIn(big, shift=LEFT * 0.1)], 0.7), ([FadeIn(per)], 0.5))
        Sg = VGroup(*[Square(sz, stroke_color=BG, stroke_width=1, fill_color=PURPLE, fill_opacity=0.8)
                      for _ in range(16)]).arrange_in_grid(4, 4, buff=0.04).move_to([1.0, -1.15, 0])
        Sl = T("线性注意力：一个 d×d 状态 S", size=24, color=PURPLE, weight=BOLD).next_to(Sg, RIGHT, buff=0.3).shift(UP * 0.35)
        Sn = T(f"64 × 64 = {ST64:,} 个数，与 t 无关", size=24, color=PURPLE).next_to(Sl, DOWN, buff=0.2).align_to(Sl, LEFT)
        self.sayq("线性注意力只存一个 d×d 的状态：4096 个数，小 128 倍且不再增长",
                  ([FadeIn(Sg, scale=0.7), FadeIn(Sl)], 0.8), ([FadeIn(Sn)], 0.5))
        iv = interview("softmax 的归一化拆不开：", "训练 O(T²d)，解码 KV cache 随长度线性增长").move_to([0, 0.3, 0])
        self.say("面试一句话：softmax 拆不开，训练平方、解码 cache 线性涨",
                 FadeOut(VGroup(big, per, Sg, Sl, Sn, Kc, Vc, Kl, Vl, cc)), FadeIn(iv), run_time=0.8, extra=0.8)
        self.wipe()

    # ------------------------------------------------------------ 2
    def sec_rnn(self):
        self.section("去掉 softmax，换个结合顺序就是 RNN", "2")
        L = [F("oₜ = Σᵢ softmax(qₜ⋅kᵢ/√d) vᵢ"),
             VGroup(F("oₜ = Σᵢ φ(qₜ)⋅φ(kᵢ) vᵢ"), F("／"), F("Σⱼ φ(qₜ)⋅φ(kⱼ)")).arrange(RIGHT, buff=0.15),
             F("oₜ = Σᵢ (qₜ⋅kᵢ) vᵢ"),
             F("　 = Σᵢ vᵢ (kᵢᵀqₜ)"),
             F("　 = (Σᵢ kᵢvᵢᵀ)ᵀ qₜ")]
        tags = ["原式", "exp(q⋅k) → φ(q)⋅φ(k)", "φ 并进 q、k，去掉分母", "标量挪到右边", "求和提到外面"]
        lines = VGroup(*L).arrange(DOWN, buff=0.34, aligned_edge=LEFT)
        lines.move_to([0, 1.05, 0]).align_to(np.array([-6.2, 0, 0]), LEFT)
        for l in (L[3], L[4]):
            l.shift(RIGHT * (L[2][2].get_left()[0] - l[0].get_left()[0]))
        tg = VGroup(*[T(t, size=22, color=CYAN).move_to([3.3, l.get_center()[1], 0], aligned_edge=LEFT)
                      for t, l in zip(tags, L)])
        self.sayq("第一步：把 exp(q⋅k) 换成特征映射的内积 φ(q)⋅φ(k)",
                  ([FadeIn(L[0]), FadeIn(tg[0])], 0.6),
                  ([FadeIn(L[1], shift=DOWN * 0.1), FadeIn(tg[1])], 0.8))
        self.say("把 φ 并进 q、k，再去掉分母；现代变体改用 L2 归一化稳住尺度",
                 FadeIn(L[2], shift=DOWN * 0.1), FadeIn(tg[2]), run_time=0.8)
        self.sayq("qₜ⋅kᵢ 是标量，挪到 vᵢ 右边，再把求和提出来",
                  ([FadeIn(L[3], shift=DOWN * 0.1), FadeIn(tg[3])], 0.8),
                  ([FadeIn(L[4], shift=DOWN * 0.1), FadeIn(tg[4])], 0.8), extra=0.5)
        rec = VGroup(F("Sₜ = Sₜ₋₁ + kₜvₜᵀ", color=PURPLE), F("oₜ = Sₜᵀ qₜ", color=OC)).arrange(RIGHT, buff=0.8)
        rf = SurroundingRectangle(rec, color=PURPLE, buff=0.2, corner_radius=0.1)
        rb = VGroup(rf, rec).next_to(lines, DOWN, buff=0.35).align_to(lines, LEFT)
        self.say("括号里记作 Sₜ，和 qₜ 无关，还能递推：每步加一个外积",
                 Indicate(L[4], color=PURPLE, scale_factor=1.03), FadeIn(rb, shift=UP * 0.1), run_time=1.0, extra=0.5)
        self.wipe()

        def blk(w, h, c, lab):
            r = Rectangle(width=w, height=h, stroke_color=c, stroke_width=2, fill_color=c, fill_opacity=0.35)
            t = M(lab, size=20, color=INK).next_to(r, DOWN, buff=0.1)
            return VGroup(r, t)

        Lb, s = 1.3, 0.32
        yA, yB = 2.05, 0.05
        aLab = T("先算 QKᵀ", size=26, color=INK).move_to([-4.9, yA + 0.1, 0])
        aQ = blk(s, Lb, QC, "T×d").move_to([-3.2, yA, 0])
        aX = M("×", size=28).move_to([-2.7, yA + 0.1, 0])
        aK = blk(Lb, s, KC, "d×T").move_to([-1.75, yA + 0.45, 0])
        aEq = M("=", size=30).move_to([-0.7, yA + 0.1, 0])
        aS = blk(Lb, Lb, SC, "T×T").move_to([0.35, yA, 0])
        aC = T("O(T²d)", size=30, color=RED, weight=BOLD).move_to([2.6, yA + 0.1, 0])
        bLab = T("先算 KᵀV", size=26, color=INK).move_to([-4.9, yB + 0.1, 0])
        bK = blk(Lb, s, KC, "d×T").move_to([-2.9, yB + 0.45, 0])
        bX = M("×", size=28).move_to([-2.0, yB + 0.1, 0])
        bV = blk(s, Lb, VC, "T×d").move_to([-1.55, yB, 0])
        bEq = M("=", size=30).move_to([-0.7, yB + 0.1, 0])
        bS = blk(s, s, PURPLE, "d×d").move_to([0.35, yB + 0.3, 0])
        bC = T("O(Td²)", size=30, color=VC, weight=BOLD).move_to([2.6, yB + 0.1, 0])
        self.sayq("矩阵视角：先算 QKᵀ 是 T×T、O(T²d)；先算 KᵀV 只有 d×d、O(Td²)",
                  ([FadeIn(aLab), FadeIn(aQ), FadeIn(aX), FadeIn(aK), FadeIn(aEq), FadeIn(aS), FadeIn(aC)], 1.0),
                  ([FadeIn(bLab), FadeIn(bK), FadeIn(bX), FadeIn(bV), FadeIn(bEq), FadeIn(bS), FadeIn(bC)], 1.0))
        nums = VGroup(M(f"T²d = {T2D:,} ≈ 21.5 亿", size=24, color=RED),
                      M(f"Td² = {TD2:,} ≈ 6711 万", size=24, color=VC),
                      T("相差 T/d = 32 倍；因果时 KᵀV 换成前缀和 Sₜ", size=24, color=OC, weight=BOLD)).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        nums.move_to([-0.6, -1.6, 0])
        self.say("T = 4096、d = 128：21.5 亿对 6711 万，差 T/d = 32 倍",
                 FadeIn(nums, shift=UP * 0.1), run_time=0.9, extra=0.5)
        self.wipe()

        # token-by-token write with real numbers
        Sg = G(SS[0], PURPLE).move_to([3.1, 0.75, 0])
        Sl = F("S₀", size=28, color=PURPLE).next_to(Sg, UP, buff=0.2)
        kc = G(col(KL[0]), KC).move_to([-5.75, 0.75, 0])
        og = G(np.outer(KL[0], VL[0]), PURPLE).move_to([-2.85, 0.75, 0])
        vr = G(VL[0][None, :], VC).next_to(og, UP, buff=0.22)
        kl = F("k₁", size=26, color=KC).next_to(kc, DOWN, buff=0.18)
        vl = F("v₁ᵀ", size=26, color=VC).next_to(vr, RIGHT, buff=0.18)
        ol = F("外积 kₜvₜᵀ", size=24, color=INK).next_to(og, DOWN, buff=0.18)
        plus = M("+", size=40, color=INK).move_to([0.13, 0.75, 0])
        tl = T("token 1", size=24, color=OC, weight=BOLD).move_to([-5.75, 2.7, 0])
        phases = [([LaggedStart(*[FadeIn(c, scale=0.6) for row in og for c in row], lag_ratio=0.05),
                    FadeIn(ol), FadeIn(plus)], 0.9),
                  ([Transform(Sg, G(SS[1], PURPLE).move_to(Sg)),
                    Transform(Sl, F("S₁", size=28, color=PURPLE).move_to(Sl))], 0.7)]
        for t in (1, 2):
            sub = "₁₂₃"[t]
            phases.append(([Transform(kc, G(col(KL[t]), KC).move_to(kc)),
                            Transform(vr, G(VL[t][None, :], VC).move_to(vr)),
                            Transform(og, G(np.outer(KL[t], VL[t]), PURPLE).move_to(og)),
                            Transform(kl, F("k" + sub, size=26, color=KC).move_to(kl)),
                            Transform(vl, F("v" + sub + "ᵀ", size=26, color=VC).move_to(vl)),
                            Transform(tl, T(f"token {t + 1}", size=24, color=OC, weight=BOLD).move_to(tl))], 0.7))
            phases.append(([Transform(Sg, G(SS[t + 1], PURPLE).move_to(Sg)),
                            Transform(Sl, F("S" + sub, size=28, color=PURPLE).move_to(Sl))], 0.7))
        self.sayq("真实数字，d = 4：每来一个 token，S 就加上一个外积 kₜvₜᵀ",
                  ([FadeIn(Sg), FadeIn(Sl), FadeIn(kc), FadeIn(vr), FadeIn(kl), FadeIn(vl), FadeIn(tl)], 0.7),
                  *phases)

        # read with real numbers
        self.play_more(FadeOut(VGroup(kc, vr, og, kl, vl, ol, plus, tl)), run_time=0.4)
        qc = G(col(QL), QC).next_to(Sg, LEFT, buff=0.3)
        ql = F("q", size=28, color=QC).next_to(qc, UP, buff=0.2)
        dots = VGroup(*[VGroup(F(f"q⋅k{'₁₂₃'[i]} =", size=26, color=INK),
                               M(n2(QK[i]), size=26, color=RED if QK[i] < 0 else OC, weight=BOLD)).arrange(RIGHT, buff=0.2)
                        for i in range(3)]).arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([-4.3, 1.65, 0])
        self.sayq("读出 o = Sᵀq：先看 q 和三个 key 的内积",
                  ([FadeIn(qc), FadeIn(ql)], 0.6),
                  ([LaggedStart(*[FadeIn(d, shift=RIGHT * 0.15) for d in dots], lag_ratio=0.3)], 1.0))
        orow = G(OL[None, :], OC).next_to(Sg, DOWN, buff=0.35)
        olab = F("o = Sᵀq", size=28, color=OC).next_to(orow, LEFT, buff=0.3)
        wsum = F(f"o = {n2(QK[0])}⋅v₁ {n2(QK[1]).replace('−', '− ')}⋅v₂ + {n2(QK[2])}⋅v₃", size=26, color=INK)
        wsum.move_to([-3.4, -0.05, 0])
        same = T("和 Sᵀq 逐位相同", size=24, color=VC, weight=BOLD).next_to(wsum, DOWN, buff=0.2)
        self.sayq("按这三个数给 v 加权求和，正好等于 Sᵀq，逐位相同",
                  ([FadeIn(wsum)], 0.7),
                  ([LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in orow[0]], lag_ratio=0.25), FadeIn(olab)], 1.0),
                  ([FadeIn(same)], 0.4))
        mc = misc("线性注意力 = 便宜版 softmax？", "其实：权重不归一化，还能是负的，是另一种模型", width=11)
        mc.move_to([0, -1.5, 0])
        self.say("常见误解：它不是 softmax 的近似；权重没归一化，比如这里的 −0.74",
                 FadeOut(VGroup(wsum, same, orow, olab)), FadeIn(mc, shift=UP * 0.1), Indicate(dots[1], color=RED, scale_factor=1.1), run_time=0.9, extra=0.5)
        iv = interview("线性注意力 = 状态为 d×d 矩阵的线性 RNN：", "训练用并行 / 分块形式，解码每步 O(d²)").move_to([0, -1.5, 0])
        self.say("面试：线性注意力就是状态为 d×d 矩阵的 RNN，解码每步 O(d²)",
                 FadeOut(mc), FadeIn(iv), run_time=0.8, extra=0.8)
        self.wipe()

    # ------------------------------------------------------------ 3
    def sec_capacity(self):
        self.section("关联记忆：纯累加会串扰", "3")
        f1 = F("Sᵀkⱼ = Σᵢ (kᵢ⋅kⱼ) vᵢ", size=32)
        f2a = F("= vⱼ", size=32, color=VC)
        f2b = F("+ Σ(i≠j) (kᵢ⋅kⱼ) vᵢ", size=32, color=RED)
        f2 = VGroup(f2a, f2b).arrange(RIGHT, buff=0.9)
        fm = VGroup(f1, f2).arrange(RIGHT, buff=0.3).move_to([0, 2.35, 0])
        b1 = Brace(f2a, DOWN, color=VC); b1t = T("信号", size=24, color=VC).next_to(b1, DOWN, buff=0.08)
        b2 = Brace(f2b, DOWN, color=RED); b2t = T("串扰：别的值按内积混进来", size=24, color=RED).next_to(b2, DOWN, buff=0.08)
        self.sayq("把 S 当成键→值的表：用 kⱼ 去查，读出 Sᵀkⱼ",
                  ([FadeIn(f1)], 0.8))
        self.say("拆开：i = j 那项就是 vⱼ，其余按内积 kᵢ⋅kⱼ 串进来",
                 FadeIn(f2), GrowFromCenter(b1), FadeIn(b1t), GrowFromCenter(b2), FadeIn(b2t), run_time=1.0, extra=0.5)
        pts = VGroup(T("key 两两正交：串扰为 0，精确取回", size=26, color=VC),
                     T("但 dₖ 维最多 dₖ 个正交方向：硬上限", size=26, color=OC),
                     T("随机单位 key：内积方差约 1/dₖ", size=26, color=INK),
                     F("N 对写入后，误差 ≈ √((N−1)/dₖ)", size=28, color=RED)).arrange(DOWN, buff=0.28, aligned_edge=LEFT)
        pts.move_to([0, -0.55, 0])
        self.sayq("key 两两正交就没有串扰，可 dₖ 维最多只有 dₖ 个正交方向",
                  ([FadeIn(pts[0])], 0.6), ([FadeIn(pts[1])], 0.6))
        self.sayq("随机单位 key 的内积方差约 1/dₖ，叠 N−1 项，误差约 √((N−1)/dₖ)",
                  ([FadeIn(pts[2])], 0.6), ([FadeIn(pts[3])], 0.6), extra=0.5)
        self.wipe()

        # capacity chart
        ox, oy, W, H = -5.2, -1.85, 7.4, 4.3
        xa = Line([ox, oy, 0], [ox + W, oy, 0], color=INK2, stroke_width=2)
        ya = Line([ox, oy, 0], [ox, oy + H, 0], color=INK2, stroke_width=2)

        def P(n, e):
            return np.array([ox + W * n / 256, oy + H * e / 2.1, 0])
        ticks = VGroup()
        for n in (0, 64, 128, 192, 256):
            ticks.add(M(str(n), size=20, color=INK2).next_to(P(n, 0), DOWN, buff=0.12))
        for e in (0, 1.0, 2.0):
            ticks.add(M(f"{e:.1f}", size=20, color=INK2).next_to(P(0, e), LEFT, buff=0.12))
        xl = T("写入对数 N", size=22, color=INK).next_to(P(256, 0), RIGHT, buff=0.2)
        yl = T("检索相对误差（dₖ = 64）", size=22, color=INK).next_to(P(0, 2.1), RIGHT, buff=0.2)
        vline = DashedLine(P(64, 0), P(64, 2.0), color=MUTED, stroke_width=2)
        vlt = T("N = dₖ", size=22, color=INK).next_to(P(64, 1.6), RIGHT, buff=0.1)
        th = VMobject(stroke_color=OC, stroke_width=4).set_points_smoothly(
            [P(n, math.sqrt((n - 1) / 64)) for n in np.linspace(1, 256, 60)])
        th = DashedVMobject(th, num_dashes=40)
        dots = VGroup(*[Dot(P(n, e), radius=0.08, color=QC) for n, e in zip(NS, ERR_R)])
        lg = VGroup(VGroup(Dot(radius=0.08, color=QC), T("实测", size=24, color=QC)).arrange(RIGHT, buff=0.15),
                    VGroup(DashedLine(ORIGIN, RIGHT * 0.5, color=OC, stroke_width=4), F("√((N−1)/dₖ)", size=24, color=OC)).arrange(RIGHT, buff=0.15)
                    ).arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to([3.4, 1.9, 0], aligned_edge=LEFT)
        ann = VGroup(T(f"N = 16：{ERR_R[2]:.2f}", size=26, color=INK),
                     T(f"N = 64：{ERR_R[4]:.2f}", size=26, color=RED, weight=BOLD),
                     T("噪声和信号一样大", size=26, color=RED)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        ann.move_to([3.4, 0.0, 0], aligned_edge=LEFT)
        self.sayq("dₖ = 64 实测：N = 16 误差 0.46，N = 64 就到 0.99",
                  ([Create(xa), Create(ya), FadeIn(ticks), FadeIn(xl), FadeIn(yl), Create(vline), FadeIn(vlt)], 0.7),
                  ([Create(th), LaggedStart(*[FadeIn(d, scale=0.5) for d in dots], lag_ratio=0.15), FadeIn(lg)], 1.4),
                  ([FadeIn(ann), Indicate(dots[4], color=RED, scale_factor=1.8)], 0.7), extra=0.5)
        self.wipe()

        # integer overwrite example
        rows = VGroup(*[T(t, size=26, color=INK) for t in
                        ["① k = [1,0,0,0] 写 v₁ = [1,0,0,0]", "② k′ = [0,1,0,0] 写 v′ = [0,0,1,0]",
                         "③ k 再写新值 v₂ = [0,1,0,0]"]]).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        rows.move_to([-2.4, 2.1, 0])
        Sg = G(S_LIN_I, PURPLE, nd=0, w=0.7).move_to([4.1, 1.55, 0])
        Sl = T("纯累加后的 S", size=24, color=PURPLE).next_to(Sg, UP, buff=0.15)
        self.sayq("更糟的是不能覆写：k 先写 v₁，k′ 写 v′，k 再写新值 v₂",
                  ([FadeIn(rows, lag_ratio=0.3)], 1.0), ([FadeIn(Sg), FadeIn(Sl)], 0.6))
        rd = G((S_LIN_I.T @ K0)[None, :], OC, nd=0, w=0.7).move_to([-1.9, -0.35, 0])
        rdl = T("用 k 查", size=26, color=OC).next_to(rd, LEFT, buff=0.3)
        eq = T("= v₁ + v₂：新旧混在一起", size=26, color=RED, weight=BOLD).next_to(rd, RIGHT, buff=0.3)
        self.sayq("用 k 去查，读出 [1, 1, 0, 0]，是 v₁ + v₂ 的混合",
                  ([FadeIn(rdl), LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in rd[0]], lag_ratio=0.2)], 0.9),
                  ([FadeIn(eq)], 0.5))
        iv = interview("容量由 dₖ×dᵥ 决定；纯累加既串扰，", "又不能改写同一个 key 的值").move_to([0, -1.6, 0])
        self.say("面试：容量由 dₖ×dᵥ 决定；纯累加既串扰，又不能覆写",
                 FadeIn(iv, shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()

    # ------------------------------------------------------------ 4
    def sec_delta(self):
        self.section("delta rule：先读旧值，再写误差", "4")
        st = VGroup(F("① 读旧值　v_old = Sᵀk", size=28, color=OC),
                    F("② 算误差　e = v − v_old", size=28, color=RED),
                    F("③ 写回　　S ← S + β⋅k⋅eᵀ", size=28, color=PURPLE)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        st.move_to([-3.5, 2.05, 0])
        Sg = G(S_D2, PURPLE, nd=0, w=0.7).move_to([4.1, 1.75, 0])
        Sl = T("写完 ①② 两步后的 S", size=24, color=PURPLE).next_to(Sg, UP, buff=0.15)
        self.sayq("DeltaNet 的改法：写之前先用 k 读出旧值，只把差额写进去",
                  ([FadeIn(st, lag_ratio=0.3)], 1.2))
        X0 = -2.6
        vo = G(VOLD_I[None, :], OC, nd=0, w=0.7).move_to([X0, 0.15, 0])
        vol = F("v_old", size=26, color=OC).next_to(vo, LEFT, buff=0.25)
        self.sayq("同一个例子，写第三次之前：先用 k 读出旧值 v₁ = [1, 0, 0, 0]",
                  ([FadeIn(Sg), FadeIn(Sl)], 0.6),
                  ([LaggedStart(*[FadeIn(c, shift=LEFT * 0.2) for c in vo[0]], lag_ratio=0.2), FadeIn(vol),
                    Indicate(st[0], color=OC, scale_factor=1.04)], 0.9))
        er = G(ERR_I[None, :], RED, nd=0, w=0.7).move_to([X0, -0.55, 0])
        erl = F("e = v₂ − v_old", size=26, color=RED).next_to(er, LEFT, buff=0.25)
        Sn = G(S_D3, PURPLE, nd=0, w=0.7).move_to(Sg)
        self.sayq("误差 e = v₂ − v_old = [−1, 1, 0, 0]，沿 k 写回：第 1 行被替换",
                  ([LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in er[0]], lag_ratio=0.2), FadeIn(erl),
                    Indicate(st[1], color=RED, scale_factor=1.04)], 0.9),
                  ([Transform(Sg, Sn), Transform(Sl, T("写完 ③ 的 S（β = 1）", size=24, color=PURPLE).move_to(Sl)),
                    Indicate(st[2], color=PURPLE, scale_factor=1.04)], 0.9))
        r1 = G((S_D3.T @ K0)[None, :], VC, nd=0, w=0.7).move_to([X0, -1.4, 0])
        r1l = T("用 k 查", size=26, color=VC).next_to(r1, LEFT, buff=0.3)
        r1t = T("= v₂，只剩新值", size=26, color=VC, weight=BOLD).next_to(r1, RIGHT, buff=0.3)
        r2 = G((S_D3.T @ K1)[None, :], CYAN, nd=0, w=0.7).move_to([X0, -2.1, 0])
        r2l = T("用 k′ 查", size=26, color=CYAN).next_to(r2, LEFT, buff=0.3)
        r2t = T("= v′，原封不动", size=26, color=CYAN, weight=BOLD).next_to(r2, RIGHT, buff=0.3)
        self.sayq("再用 k 查：只剩 v₂；用 k′ 查：v′ 原封不动",
                  ([FadeIn(r1), FadeIn(r1l), FadeIn(r1t)], 0.7),
                  ([FadeIn(r2), FadeIn(r2l), FadeIn(r2t)], 0.7), extra=0.5)
        self.wipe()

        L = [F("L(S) = ½‖Sᵀk − v‖²"),
             F("∇L = k (Sᵀk − v)ᵀ"),
             F("S ← S − β⋅k (Sᵀk − v)ᵀ"),
             F("　= S + β⋅k (v − Sᵀk)ᵀ = S + β⋅k⋅eᵀ"),
             F("　= (I − β⋅kkᵀ) S + β⋅kvᵀ")]
        tags = [("把 S 当线性回归权重", CYAN), ("梯度是一个外积", CYAN), ("学习率 β 的一步 SGD", CYAN),
                ("就是 ①②③", OC), ("先擦 k 方向，再写新值", OC)]
        lines = VGroup(*L).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        lines.move_to([0, 1.2, 0]).align_to(np.array([-6.2, 0, 0]), LEFT)
        for l in (L[3], L[4]):
            l.shift(RIGHT * (L[2][1].get_left()[0] - l[0].get_left()[0]))
        tg = VGroup(*[T(t, size=22, color=c).move_to([3.4, l.get_center()[1], 0], aligned_edge=LEFT)
                      for (t, c), l in zip(tags, L)])
        self.say("为什么这样写？把 S 当线性回归的权重，损失 L = ½‖Sᵀk − v‖²",
                 FadeIn(L[0]), FadeIn(tg[0]), run_time=0.8)
        self.say("对 S 求梯度：∇L = k (Sᵀk − v)ᵀ，是一个外积",
                 FadeIn(L[1], shift=DOWN * 0.1), FadeIn(tg[1]), run_time=0.8)
        self.sayq("走一步学习率 β 的 SGD，把负号翻进去，正好是 S + β⋅k⋅eᵀ",
                  ([FadeIn(L[2], shift=DOWN * 0.1), FadeIn(tg[2])], 0.8),
                  ([FadeIn(L[3], shift=DOWN * 0.1), FadeIn(tg[3])], 0.8), extra=0.5)
        self.say("再展开：(I − β⋅kkᵀ) 先擦掉 k 方向的旧值，再写入 β⋅kvᵀ",
                 FadeIn(L[4], shift=DOWN * 0.1), FadeIn(tg[4]), run_time=0.8, extra=0.5)
        cmp = VGroup(T("对照线性注意力：L = −⟨Sᵀk, v⟩", size=26, color=KC),
                     F("∇L = −kvᵀ 与 S 无关 → S ← S + β⋅kvᵀ，只会累加", size=26, color=KC)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        cf = SurroundingRectangle(cmp, color=KC, buff=0.2, corner_radius=0.1)
        cb = VGroup(cf, cmp).next_to(lines, DOWN, buff=0.35).align_to(lines, LEFT)
        self.say("对照：线性注意力的损失是 −⟨Sᵀk, v⟩，梯度不看 S，所以只会累加",
                 FadeIn(cb, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()

        # why L2-normalise k
        e0 = VGroup(T("转移矩阵 I − β⋅kkᵀ 的特征值：", size=28, color=INK),
                    F("1（dₖ − 1 个）　和　1 − β‖k‖²", size=30, color=OC)).arrange(DOWN, buff=0.2)
        e0.move_to([0, 2.2, 0])
        okc = card("‖k‖ = 1，β = 0.7", [(f"1 − 0.7 = {EIG_OK:.1f}", VC), ("每步缩小：稳定", VC)], VC, size=28)
        bad = card("‖k‖ = 2，β = 0.7", [(f"1 − 0.7×4 = {EIG_BAD:.1f}".replace("-", "−"), RED), ("绝对值 > 1：越乘越大", RED)], RED, size=28)
        VGroup(okc, bad).arrange(RIGHT, buff=0.8).move_to([0, 0.05, 0])
        self.sayq("为什么 k 要 L2 归一化：I − β⋅kkᵀ 的特征值是 1 和 1 − β‖k‖²",
                  ([FadeIn(e0)], 0.8))
        self.sayq("‖k‖ = 1、β = 0.7 时是 0.3，稳定；‖k‖ = 2 时是 −1.8，递推会爆炸",
                  ([FadeIn(okc, shift=UP * 0.1)], 0.6), ([FadeIn(bad, shift=UP * 0.1)], 0.6), extra=0.5)
        self.wipe()

        # capacity redistribution + recall task
        x0 = -1.3
        hd = T("N = 128 对写进 dₖ = 64：检索误差", size=26, color=INK, weight=BOLD).move_to([0, 2.6, 0])
        bars = VGroup()
        for i, (nm, val, c) in enumerate(CAP128):
            y = 1.95 - i * 0.55
            lab = T(nm, size=24, color=INK).move_to([x0 - 0.25, y, 0], aligned_edge=RIGHT)
            r = hbar(val, 1.5, 5.4, c).move_to([x0, y, 0], aligned_edge=LEFT)
            v = M(f"{val:.2f}", size=24, color=INK).next_to(r, RIGHT, buff=0.15)
            bars.add(VGroup(lab, r, v))
        self.sayq("delta 没加容量，但改了分配：N = 128 时最近 8 个误差 0.32，最早 8 个 1.33",
                  ([FadeIn(hd), *[FadeIn(b[0]) for b in bars], *[GrowFromEdge(b[1], LEFT) for b in bars],
                    *[FadeIn(b[2]) for b in bars]], 1.2), extra=0.5)
        hd2 = T("覆写型回忆：查每个 key 最后一次写入的值", size=26, color=INK, weight=BOLD).move_to([0, -0.5, 0])
        rb = VGroup()
        for i, (nm, a32, a64, c) in enumerate(RECALL):
            y = -1.05 - i * 0.5
            lab = T(nm, size=24, color=INK).move_to([x0 - 0.25, y, 0], aligned_edge=RIGHT)
            r = hbar(a32, 1.0, 4.2, c).move_to([x0, y, 0], aligned_edge=LEFT)
            v = T(f"{a32 * 100:.0f}%　长度翻倍 {a64 * 100:.0f}%", size=24, color=INK).next_to(r, RIGHT, buff=0.15)
            rb.add(VGroup(lab, r, v))
        self.sayq("回忆任务：线性注意力 48%，DeltaNet 100%，长度翻倍仍是 100%",
                  ([FadeIn(hd2), *[FadeIn(b[0]) for b in rb], *[GrowFromEdge(b[1], LEFT) for b in rb],
                    *[FadeIn(b[2]) for b in rb]], 1.2), extra=0.5)
        iv = interview("delta rule = 在 ½‖Sᵀk − v‖² 上做一步在线 SGD：", "先读旧值，按误差改写，新的覆盖旧的").move_to([0, 0.2, 0])
        self.say("面试：delta rule 就是一步在线 SGD，损失是 ½‖Sᵀk − v‖²",
                 FadeOut(VGroup(hd, bars, hd2, rb)), FadeIn(iv), run_time=0.8, extra=0.8)
        self.wipe()

    # ------------------------------------------------------------ 5
    def sec_gdn(self):
        self.section("门控：Mamba2 衰减与 Gated DeltaNet", "5")
        mc = misc("delta rule 就是遗忘门？", "其实：它只改写 k 这一个方向，别的方向原样保留").move_to([0, 1.7, 0])
        rem = T("上一节：写完 (k, v₂) 后，用 k′ 查到的 v′ 原封不动", size=26, color=CYAN).next_to(mc, DOWN, buff=0.45)
        self.say("常见误解：delta rule 不是遗忘门，换话题后旧方向没人去擦",
                 FadeIn(mc, shift=UP * 0.1), FadeIn(rem), run_time=0.8, extra=0.5)
        m2 = VGroup(T("Mamba2 式衰减", size=26, color=CYAN, weight=BOLD),
                    F("Sₜ = αₜ Sₜ₋₁ + kₜvₜᵀ，　α ∈ (0, 1) 每头一个标量", size=28)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        gd = VGroup(T("Gated DeltaNet（GDN）", size=26, color=VC, weight=BOLD),
                    F("Sₜ = αₜ (I − βₜkₜkₜᵀ) Sₜ₋₁ + βₜkₜvₜᵀ", size=30)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        VGroup(m2, gd).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([0, 1.2, 0])
        self.sayq("Mamba2 式衰减：每步先把整张 S 乘一个标量 α",
                  ([FadeOut(mc), FadeOut(rem), FadeIn(m2)], 0.8))
        lims = VGroup(T("α → 0：一步清空", size=26, color=RED), T("α → 1：退回 DeltaNet", size=26, color=QC)).arrange(RIGHT, buff=1.0)
        lims.next_to(gd, DOWN, buff=0.35).align_to(gd, LEFT)
        self.sayq("GDN 两个都要：先整体乘 α，再做 delta 改写；α → 0 清空，α → 1 就是 DeltaNet",
                  ([FadeIn(gd, shift=DOWN * 0.1)], 0.8), ([FadeIn(lims)], 0.6), extra=0.5)
        self.wipe()
        Sg = G(SNEW, PURPLE).move_to([-3.95, 0.5, 0])
        Sl = T("某个状态 S", size=24, color=PURPLE).next_to(Sg, UP, buff=0.2)
        ar = arrow(Sg.get_right() + RIGHT * 0.1, Sg.get_right() + RIGHT * 2.0, color=OC)
        al = T(f"× α = {AG}", size=26, color=OC, weight=BOLD).next_to(ar, UP, buff=0.15)
        Sg2 = G(SNEW, PURPLE).next_to(ar, RIGHT, buff=0.15)
        Sl2 = T("α⋅S：16 格同比例变淡", size=24, color=PURPLE).next_to(Sg2, UP, buff=0.2)
        self.sayq(f"4 维例子：α = {AG}，16 个格子按同一个比例一起变淡",
                  ([FadeIn(Sg), FadeIn(Sl)], 0.6),
                  ([GrowArrow(ar), FadeIn(al), FadeIn(Sg2), FadeIn(Sl2)], 0.6),
                  ([Transform(Sg2, G(SG, PURPLE).move_to(Sg2))], 1.0))
        self.wipe()

        # context switch experiment
        segA = Rectangle(width=4.4, height=0.6, stroke_width=0, fill_color=KC, fill_opacity=0.6).move_to([-2.4, 2.2, 0])
        segB = Rectangle(width=4.4, height=0.6, stroke_width=0, fill_color=QC, fill_opacity=0.6).next_to(segA, RIGHT, buff=0.12)
        ta = T("上下文 A：32 对 (k, v)", size=24, color=INK).move_to(segA)
        tb = T("上下文 B：32 对 (k, v)", size=24, color=INK).move_to(segB)
        bd = Line(segA.get_corner(UR) + RIGHT * 0.06 + UP * 0.15, segA.get_corner(DR) + RIGHT * 0.06 + DOWN * 0.15,
                  color=OC, stroke_width=5)
        bdl = T("边界：GDN 在这里放 α = 0", size=24, color=OC).next_to(bd, DOWN, buff=0.15)
        self.sayq("上下文切换实验：dₖ = 64，先写 A 的 32 对，再写 B 的 32 对",
                  ([FadeIn(segA), FadeIn(ta)], 0.6), ([FadeIn(segB), FadeIn(tb)], 0.6), ([Create(bd), FadeIn(bdl)], 0.5))
        x0 = -0.6
        h1 = T("用 A 的 key 读出，和 A 旧值的余弦", size=24, color=INK, weight=BOLD).move_to([-6.0, 0.55, 0], aligned_edge=LEFT)
        cb = VGroup()
        for i, (nm, cs, eb, c) in enumerate(CTX):
            y = -0.05 - i * 0.6
            lab = T(nm, size=24, color=INK).move_to([x0 - 0.25, y, 0], aligned_edge=RIGHT)
            r = hbar(abs(cs), 0.6, 4.5, c).move_to([x0, y, 0], aligned_edge=LEFT)
            v = M(f"{cs:+.3f}".replace("-", "−"), size=24, color=INK).next_to(r, RIGHT, buff=0.15)
            cb.add(VGroup(lab, r, v))
        self.sayq("DeltaNet：用 A 的 key 读出，和 A 旧值的余弦还有 0.49，旧话题在泄漏",
                  ([FadeIn(h1), FadeIn(cb[0][0]), GrowFromEdge(cb[0][1], LEFT), FadeIn(cb[0][2])], 1.0))
        h2 = T("B 自己的检索误差", size=24, color=INK, weight=BOLD).move_to([-6.0, -1.45, 0], aligned_edge=LEFT)
        eb = VGroup(*[T(f"{nm}：{e:.3f}", size=24, color=c) for nm, _, e, c in CTX]).arrange(RIGHT, buff=0.8)
        eb.next_to(h2, DOWN, buff=0.2).align_to(h2, LEFT)
        self.sayq("GDN 在边界放 α = 0：余弦降到 −0.02；B 自己的误差差不多",
                  ([FadeIn(cb[1][0]), GrowFromEdge(cb[1][1], LEFT), FadeIn(cb[1][2])], 0.8),
                  ([FadeIn(h2), FadeIn(eb)], 0.6), extra=0.5)
        iv = interview("门控负责快速清除过时的整体记忆，", "delta rule 负责某个 key 的精准改写").move_to([0, 0.0, 0])
        self.say("面试：门控负责快速清除，delta rule 负责精准改写，两者分工",
                 FadeOut(VGroup(h1, cb, h2, eb)), FadeIn(iv), run_time=0.8, extra=0.8)
        self.wipe()

    # ------------------------------------------------------------ 6
    def sec_kda(self):
        self.section("KDA：把标量门换成逐通道门", "6")
        cw = 0.9
        Sg = G(SNEW, PURPLE, w=cw).move_to([-4.45, 0.75, 0])
        Sgl = T("GDN：α⋅S", size=26, color=INK, weight=BOLD).next_to(Sg, UP, buff=0.2)
        al = T(f"α = {AG}，一起变淡", size=24, color=OC, weight=BOLD).next_to(Sg, DOWN, buff=0.25)
        self.sayq("GDN 的 α 每头只有一个：整张 S 只能一起变淡",
                  ([FadeIn(Sg), FadeIn(Sgl), FadeIn(al)], 0.7),
                  ([Transform(Sg, G(SG, PURPLE, w=cw).move_to(Sg))], 1.0))
        dv = [[(f"{AK[i]:.2f}" if i == j else "0") for j in range(4)] for i in range(4)]
        dfill = [[(heat(OC, AK[i], 0, 1) if i == j else PANEL) for j in range(4)] for i in range(4)]
        Dg = matrix(dv, w=0.7, h=CH, size=20, fills=dfill).move_to([-0.45, 0.75, 0])
        times = M("×", size=34).move_to([1.6, 0.75, 0])
        Kg = G(SNEW, PURPLE, w=cw).move_to([3.95, 0.75, 0])
        Kgl = T("KDA：Diag(α)⋅S", size=26, color=INK, weight=BOLD).next_to(VGroup(Dg, Kg), UP, buff=0.2)
        Kgl.align_to(Sgl, UP)
        rl = VGroup(*[T(t, size=22, color=c) for t, c in [("长记", VC), ("快忘", KC), ("较长", VC), ("快忘", KC)]])
        for i, r in enumerate(rl):
            r.next_to(Kg[i], RIGHT, buff=0.15)
        lab2 = T("行 = key 通道：每个通道有自己的寿命", size=24, color=OC).next_to(VGroup(Dg, Kg), DOWN, buff=0.25)
        self.sayq("KDA 把 α 换成向量：Diag(α)⋅S，第 i 行乘 α[i]",
                  ([FadeIn(Dg), FadeIn(times), FadeIn(Kg), FadeIn(Kgl)], 0.8),
                  ([Transform(Kg, G(SKD, PURPLE, w=cw).move_to(Kg)),
                    Transform(times, T("⋅S =", size=28, color=INK, weight=BOLD).move_to(times))], 1.2))
        self.say("α = [0.95, 0.40, 0.80, 0.15]：第 1 行几乎不动，第 4 行很快消失",
                 FadeIn(rl, lag_ratio=0.2), FadeIn(lab2), run_time=0.8, extra=0.5)
        self.wipe()

        ox, oy, W, H = -5.9, -1.95, 5.6, 3.9
        xa = Line([ox, oy, 0], [ox + W, oy, 0], color=INK2, stroke_width=2)
        ya = Line([ox, oy, 0], [ox, oy + H, 0], color=INK2, stroke_width=2)

        def P(t, v):
            return np.array([ox + W * t / STEPS, oy + H * v, 0])
        ticks = VGroup()
        for t in (0, 10, 20, 30, 40):
            ticks.add(M(str(t), size=20, color=INK2).next_to(P(t, 0), DOWN, buff=0.12))
        for v in (0, 0.5, 1.0):
            ticks.add(M(f"{v:.1f}", size=20, color=INK2).next_to(P(0, v), LEFT, buff=0.12))
        xl = T("步数", size=22, color=INK).next_to(xa, RIGHT, buff=0.15)
        yl = T("还剩多少", size=22, color=INK).next_to(P(0, 1.0), RIGHT, buff=0.2).shift(UP * 0.35)

        def curve(a, c, dash=False):
            pts = [P(t, a ** t) for t in np.linspace(0, STEPS, 81)]
            m = VMobject(stroke_color=c, stroke_width=5).set_points_smoothly(pts)
            return DashedVMobject(m, num_dashes=40) if dash else m
        cg = curve(0.9, QC, dash=True)
        cf = curve(1.0, VC)
        co = curve(0.85, KC)
        setup = VGroup(T("通道 0–3：长期事实（要留）", size=24, color=VC),
                       T("通道 4–7：过时上下文（该忘）", size=24, color=KC),
                       T("之后 40 步不写入，只衰减", size=24, color=INK)).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        setup.move_to([0.6, 1.9, 0], aligned_edge=LEFT)
        self.sayq("构造例子：0–3 通道存长期事实，4–7 存过时上下文，之后 40 步只衰减",
                  ([Create(xa), Create(ya), FadeIn(ticks), FadeIn(xl), FadeIn(yl)], 0.7),
                  ([FadeIn(setup, lag_ratio=0.3)], 0.9))
        lh = T("40 步后还剩：", size=24, color=INK, weight=BOLD)
        lg = T(f"GDN 标量 α = 0.9：两类都剩 {GDN40:.3f}", size=24, color=QC)
        lf = T(f"KDA 事实通道 α = 1：{KDA_FACT40:.3f}", size=24, color=VC)
        lo = T(f"KDA 旧上下文 α = 0.85：{KDA_OLD40:.3f}", size=24, color=KC)
        legend = VGroup(lh, lg, lf, lo).arrange(DOWN, buff=0.25, aligned_edge=LEFT).move_to([0.6, -0.9, 0], aligned_edge=LEFT)
        self.sayq(f"GDN 取 α = 0.9：40 步后事实和旧上下文都只剩 {GDN40:.3f}，只能二选一",
                  ([Create(cg)], 1.2), ([FadeIn(lh), FadeIn(lg)], 0.5))
        self.sayq(f"KDA：事实通道 α = 1，剩 {KDA_FACT40:.3f}；旧通道 α = 0.85，剩 {KDA_OLD40:.3f}",
                  ([Create(cf), Create(co)], 1.2), ([FadeIn(lf), FadeIn(lo)], 0.5), extra=0.5)
        self.wipe()
        lc = card("回忆任务里训练出来的门控", [("KDA：每头 24～25 个通道 α > 0.9，长期记住", VC),
                                                  ("　　　另有 7～8 个通道 α < 0.5，几乎每步清空", KC),
                                                  ("GDN：标量 α 学成约 1，只能什么都不忘", QC)], PURPLE, size=28)
        lc.move_to([0, 0.3, 0])
        self.say("训练出来也是这样：KDA 每头分出长记和即时两类通道，GDN 只能全记",
                 FadeIn(lc, shift=UP * 0.1), run_time=0.9, extra=0.5)
        self.wipe()

        # full KDA step with real numbers (from the animation): S -> Diag(a)S -> read -> write -> output
        fm = F("Sₜ = (I − βₜkₜkₜᵀ) Diag(αₜ) Sₜ₋₁ + βₜkₜvₜᵀ，　oₜ = Sₜᵀqₜ", size=28).move_to([0, 2.65, 0])
        chips = VGroup(*[T(t, size=24, color=c, weight=BOLD) for t, c in
                         [("① 衰减", OC), ("② 读旧值", KC), ("③ 去旧写新", PURPLE), ("④ 读出", VC)]]).arrange(RIGHT, buff=0.9)
        chips.move_to([0, 2.05, 0])
        cw2 = 0.88
        Sg = G(SNEW, PURPLE, w=cw2, h=0.42, size=19).move_to([3.95, 0.35, 0])
        Sl = T("Sₜ₋₁", size=24, color=PURPLE).next_to(Sg, UP, buff=0.12)
        self.sayq("完整一步 KDA：衰减 → 读旧值 → 去旧写新 → 读出",
                  ([FadeIn(fm)], 0.8), ([FadeIn(chips, lag_ratio=0.25), FadeIn(Sg), FadeIn(Sl)], 0.9))
        ac = G(col(AN), OC, w=0.7, h=0.42, size=19, vmax=1.0).next_to(Sg, LEFT, buff=0.35)
        acl = F("α", size=26, color=OC).next_to(ac, UP, buff=0.12)
        self.sayq("① 衰减：第 i 行乘 α[i]，α = [0.90, 0.50, 0.97, 0.30]",
                  ([FadeIn(ac), FadeIn(acl), Indicate(chips[0], color=OC)], 0.7),
                  ([Transform(Sg, G(F1, PURPLE, w=cw2, h=0.42, size=19).move_to(Sg)),
                    Transform(Sl, T("Diag(α)⋅S", size=24, color=PURPLE).move_to(Sl))], 1.0))
        X1, lx = -1.8, -4.6
        kr = G(KN[None, :], KC, h=0.42, size=19).move_to([X1, 0.95, 0])
        krl = F("k", size=26, color=KC).move_to([lx, 0.95, 0])
        vo = G(FOLD[None, :], KC, h=0.42, size=19).move_to([X1, 0.35, 0])
        vol = F("v_old", size=26, color=KC).move_to([lx, 0.35, 0])
        vv = G(VN[None, :], VC, h=0.42, size=19).move_to([X1, -0.25, 0])
        vvl = F("v", size=26, color=VC).move_to([lx, -0.25, 0])
        ee = G(FERR[None, :], RED, h=0.42, size=19).move_to([X1, -0.85, 0])
        eel = F("e = v − v_old", size=24, color=RED).move_to([lx - 0.45, -0.85, 0])
        self.sayq("② 在衰减后的 S 上用 k 读旧值，算误差 e = v − v_old",
                  ([FadeIn(kr), FadeIn(krl), Indicate(chips[1], color=KC)], 0.6),
                  ([FadeIn(vo), FadeIn(vol)], 0.6), ([FadeIn(vv), FadeIn(vvl), FadeIn(ee), FadeIn(eel)], 0.7))
        rk = G((F2.T @ KN)[None, :], PURPLE, h=0.42, size=19).move_to([X1, -1.55, 0])
        rkl = T("再用 k 读", size=24, color=PURPLE).move_to([lx - 0.2, -1.55, 0])
        rkt = T("= v_old + 0.7e", size=24, color=PURPLE, weight=BOLD).next_to(rk, DOWN, buff=0.18)
        self.sayq("③ 写入 β⋅k⋅eᵀ，β = 0.7：再用 k 读，正好补上 70% 的误差",
                  ([Indicate(chips[2], color=PURPLE),
                    Transform(Sg, G(F2, PURPLE, w=cw2, h=0.42, size=19).move_to(Sg)),
                    Transform(Sl, T("Sₜ", size=24, color=PURPLE).move_to(Sl))], 1.0),
                  ([FadeIn(rk), FadeIn(rkl), FadeIn(rkt)], 0.7), extra=0.8)
        qq = G(QN[None, :], QC, h=0.42, size=19).next_to(Sg, DOWN, buff=0.35)
        qql = F("q", size=26, color=QC).next_to(qq, LEFT, buff=0.2)
        oo = G(FO[None, :], VC, h=0.42, size=19).next_to(qq, DOWN, buff=0.2)
        ool = F("o = Sₜᵀq", size=26, color=VC).next_to(oo, LEFT, buff=0.2)
        self.sayq("④ 用 q 读出：o = Sₜᵀq，这一步就走完了",
                  ([Indicate(chips[3], color=VC), FadeIn(qq), FadeIn(qql)], 0.7),
                  ([LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in oo[0]], lag_ratio=0.2), FadeIn(ool)], 0.9))
        self.wipe()
        sp = VGroup(T("α 的 dₖ 个值都相同 → GDN", size=28, color=QC),
                    T("α ≡ 1 → DeltaNet", size=28, color=VC),
                    T("α、β 都由当前 token 算出：α 每个通道在 (0, 1)，β ∈ (0, 1)", size=28, color=INK)).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        sp.move_to([0, 1.6, 0])
        iv = interview("KDA = GDN 的标量门换成逐通道门 Diag(α)：", "不同 key 通道有不同寿命，α 全相同就退回 GDN").move_to([0, -1.1, 0])
        self.sayq("面试：KDA 就是把 GDN 的标量门换成逐通道门，α 全相同就退回 GDN",
                  ([FadeIn(sp, lag_ratio=0.3)], 1.0), ([FadeIn(iv, shift=UP * 0.1)], 0.6), extra=0.8)
        self.wipe()

    # ------------------------------------------------------------ 7
    def sec_chunk(self):
        self.section("训练：分块并行（chunkwise）", "7")
        sq = VGroup(*[Square(0.2, stroke_color=BG, stroke_width=1, fill_color=QC, fill_opacity=0.6) for _ in range(32)])
        sq.arrange(RIGHT, buff=0.12).move_to([0, 2.45, 0])
        arr = VGroup(*[arrow(sq[i].get_right(), sq[i + 1].get_left(), color=PURPLE, buff=0.0, sw=2, tip=0.06)
                       for i in range(31)])
        ser = T("逐 token 递推：T 步串行，每步只是 d×d 的小运算", size=24, color=RED).next_to(sq, DOWN, buff=0.3)
        par = T("并行形式：又回到 T×T；delta rule 还没有简单的并行形式", size=24, color=RED).next_to(ser, DOWN, buff=0.2)
        self.sayq("训练卡在哪：逐 token 递推要 T 步串行，GPU 吃不饱；并行形式又回到 T×T",
                  ([FadeIn(sq, lag_ratio=0.05), FadeIn(ser)], 1.0), ([FadeIn(arr), FadeIn(par)], 0.7))
        self.play_more(FadeOut(VGroup(sq, arr, ser, par)), run_time=0.4)

        szc, nch = 0.42, 4
        chunks = VGroup()
        for c in range(nch):
            s4 = VGroup(*[Square(szc, stroke_color=BG, stroke_width=1, fill_color=QC, fill_opacity=0.6)
                          for _ in range(4)]).arrange(RIGHT, buff=0.04)
            fr = SurroundingRectangle(s4, color=CYAN, buff=0.08, corner_radius=0.08)
            chunks.add(VGroup(s4, fr))
        chunks.arrange(RIGHT, buff=1.05).move_to([0, 2.3, 0])
        arrs = VGroup()
        for c in range(nch - 1):
            a = arrow(chunks[c].get_right(), chunks[c + 1].get_left(), color=PURPLE, buff=0.06, sw=4)
            arrs.add(VGroup(a, M("S", size=24, color=PURPLE).next_to(a, UP, buff=0.05)))
        cl = T("块长 C", size=24, color=CYAN).next_to(chunks[0], DOWN, buff=0.15)
        self.sayq("分块：切成长度 C 的块，块与块之间只传一个状态 S",
                  ([FadeIn(chunks, lag_ratio=0.2), FadeIn(cl)], 0.9),
                  ([*[GrowArrow(a[0]) for a in arrs], *[FadeIn(a[1]) for a in arrs]], 0.7))
        hl = SurroundingRectangle(chunks[2], color=OC, buff=0.12, corner_radius=0.1, stroke_width=4)
        Sb = box(1.2, 1.2, PURPLE, 0.3, "S₀").move_to([-4.6, -0.3, 0])
        Sbl = T("块起点状态", size=24, color=PURPLE).next_to(Sb, UP, buff=0.15)
        inter = T("块间贡献：Q⋅S₀", size=24, color=PURPLE).next_to(Sb, DOWN, buff=0.2)
        n = 8
        tri = VGroup()
        for i in range(n):
            for j in range(n):
                on = j <= i
                tri.add(Square(0.22, stroke_color=BG, stroke_width=1, fill_color=CYAN if on else PANEL2,
                               fill_opacity=0.75 if on else 1))
        tri.arrange_in_grid(n, n, buff=0.02).move_to([-0.9, -0.3, 0])
        trl = T("C×C 下三角", size=24, color=CYAN).next_to(tri, UP, buff=0.15)
        intra = T("块内贡献：矩阵乘", size=24, color=CYAN).next_to(tri, DOWN, buff=0.2)
        self.sayq("块内：块起点的 S 给出块间贡献，C×C 的矩阵乘算块内贡献",
                  ([Create(hl)], 0.5),
                  ([FadeIn(Sb), FadeIn(Sbl), FadeIn(inter)], 0.7), ([FadeIn(tri), FadeIn(trl), FadeIn(intra)], 0.8))
        ut = VGroup(T("delta 的块内依赖：", size=24, color=INK),
                    T("解一个单位下三角方程", size=26, color=OC, weight=BOLD),
                    T("一次求出整块要写的量 U", size=24, color=INK),
                    T("这一步叫 UT 变换", size=24, color=OC)).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        ut.move_to([1.6, -0.3, 0], aligned_edge=LEFT)
        self.sayq("delta 让块内 token 互相依赖：解一个单位下三角方程，一次求出整块",
                  ([FadeIn(ut, lag_ratio=0.2), Indicate(tri, color=OC, scale_factor=1.04)], 1.0), extra=0.5)
        self.wipe()
        nb = VGroup(T(f"T = {TT}、C = {CC}：串行步数 {TT} → {TT // CC}", size=28, color=OC, weight=BOLD),
                    M(f"TCd + Td² = {CH_COST:,} ≈ {CH_COST / 1e8:.1f} 亿", size=24, color=VC),
                    M(f"T²d = {FULL_COST:,} ≈ {FULL_COST / 1e8:.1f} 亿", size=24, color=RED),
                    T("块内全是矩阵乘，正好喂满 Tensor Core", size=26, color=INK)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        nb.move_to([0, 1.5, 0])
        self.sayq(f"T = 2048、C = 64、d = 128：串行只剩 32 步，计算约 0.5 亿，比 T²d 少约 11 倍",
                  ([FadeIn(nb[0])], 0.6), ([FadeIn(nb[1]), FadeIn(nb[2])], 0.7), ([FadeIn(nb[3])], 0.5), extra=0.5)
        dp = VGroup(F("(I − β⋅kkᵀ) Diag(α) = Diag(α) − β⋅k (k⊙α)ᵀ", size=28, color=INK),
                    T("对角 + 低秩（DPLR）；通用 DPLR 是 Diag(α) − abᵀ", size=24, color=INK),
                    T("KDA 让 a、b 都绑在 k 上：kernel 效率约翻倍", size=26, color=OC, weight=BOLD)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        dp.move_to([0, -1.5, 0])
        self.sayq("KDA 的转移矩阵是对角 + 低秩，两个向量都绑在 k 上，比通用 DPLR 快约一倍",
                  ([FadeIn(dp[0])], 0.7), ([FadeIn(dp[1]), FadeIn(dp[2])], 0.7), extra=0.5)
        self.wipe()
        iv = interview("块内用矩阵乘并行，块间递推传状态 S：", "串行步数 T/C，C 常取 64，复杂度 O(TCd + Td²)").move_to([0, 0.3, 0])
        self.say("面试：块内矩阵乘并行、块间传 S，串行步数 T/C，C 常取 64",
                 FadeIn(iv, shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()

    # ------------------------------------------------------------ 8
    def sec_hybrid(self):
        self.section("Kimi Linear：KDA 与全注意力混合", "8")
        why = T("固定大小的 S 有容量上限：大海捞针式的精确检索还得靠全注意力", size=26, color=INK).move_to([0, 2.65, 0])
        self.say("纯线性不够：固定大小的状态有容量上限，精确检索还得靠全注意力",
                 FadeIn(why), run_time=0.8)
        bw, gap = 0.42, 0.05
        layers = VGroup()
        for l in range(1, 28):
            mla = l in FULL_L
            c = KC if mla else VC
            r = RoundedRectangle(corner_radius=0.06, width=bw, height=1.0, stroke_color=c, stroke_width=1.5,
                                 fill_color=c, fill_opacity=0.6 if mla else 0.28)
            t = M("M" if mla else "K", size=22, color=INK).move_to(r)
            nn = M(str(l), size=20, color=INK2).next_to(r, DOWN, buff=0.08)
            layers.add(VGroup(r, t, nn))
        layers.arrange(RIGHT, buff=gap).move_to([0, 1.45, 0])
        lk = T("K = KDA 层（20 层）", size=24, color=VC).move_to([-3.0, 0.4, 0])
        lm = T("M = 全注意力 MLA（7 层）", size=24, color=KC).move_to([2.6, 0.4, 0])
        self.say("Kimi Linear 27 层：第 4、8、…、24 和 27 层是 MLA，其余 20 层 KDA",
                 LaggedStart(*[FadeIn(L_, shift=UP * 0.15) for L_ in layers], lag_ratio=0.04),
                 FadeIn(lk), FadeIn(lm), run_time=1.6)
        nope = VGroup(T("20 : 7，接近 3 : 1", size=26, color=OC, weight=BOLD),
                      T("MLA 层不加位置编码：先后顺序由 KDA 的递推提供", size=26, color=INK)).arrange(DOWN, buff=0.2)
        nope.move_to([0, -0.85, 0])
        self.say("20 : 7 接近 3 : 1；MLA 层不用位置编码，先后顺序交给 KDA",
                 FadeIn(nope, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()

        per = VGroup(T(f"MLA：每层每 token 缓存 512 + 64 = {MLA_TOK} 个数，随 T 增长", size=26, color=KC),
                     T(f"KDA：每层固定 32×128×128 + 3×4096×3 = {KDA_ST:,} 个数", size=26, color=VC),
                     T(f"≈ 一层 MLA 存 {KDA_ST / MLA_TOK:.0f} 个 token", size=26, color=OC, weight=BOLD)).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        per.move_to([0, 2.25, 0])
        self.sayq("缓存账：MLA 每 token 每层存 576 个数；KDA 每层固定约 56 万，约合 974 个 token",
                  ([FadeIn(per[0])], 0.6), ([FadeIn(per[1])], 0.6), ([FadeIn(per[2])], 0.5), extra=0.5)
        heads = ["上下文", "全 MLA", "Kimi Linear", "省下"]
        xs = [-4.2, -1.6, 1.3, 4.1]
        y0 = 0.9
        tab = VGroup(*[T(h, size=24, color=OC, weight=BOLD).move_to([x, y0, 0]) for x, h in zip(xs, heads)])
        rows = VGroup()
        for i, (nm, f_, h_, r_) in enumerate(CROWS):
            y = y0 - 0.55 * (i + 1)
            cells = [M(nm, size=24, color=INK), M(gib(f_), size=24, color=KC), M(gib(h_), size=24, color=VC),
                     M(f"{r_ * 100:.1f}%", size=24, color=VC, weight=BOLD)]
            rows.add(VGroup(*[c.move_to([x, y, 0]) for c, x in zip(cells, xs)]))
        hl = Line([-5.4, y0 - 0.27, 0], [5.4, y0 - 0.27, 0], color=LINE, stroke_width=2)
        self.sayq("短上下文时固定状态不小：4K 只省 56%；到 1M，30.4 GiB 降到 7.9 GiB",
                  ([FadeIn(tab), Create(hl)], 0.5),
                  ([LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in rows], lag_ratio=0.3)], 1.4), extra=0.5)
        lim = T("越长越接近 1 − 7/27 = 74.1%：“缓存最多省 75%”就是这么来的", size=26, color=VC, weight=BOLD)
        lim.move_to([0, -1.95, 0])
        self.say("越长越接近 1 − 7/27 = 74.1%，这就是“缓存省约 75%”的来历",
                 FadeIn(lim, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()
        m1 = card("两个常见误解", [("Kimi Linear 没有 softmax 注意力了？", INK),
                                   ("其实：27 层里还有 7 层全注意力 MLA", VC),
                                   ("KDA 层参数更少？", INK),
                                   (f"其实：一层 KDA {KDA_PAR / 1e6:.1f}M，比一层 MLA 的 {MLA_PAR / 1e6:.1f}M 还多；省的是缓存", VC)],
                  RED, size=26)
        m1.move_to([0, 1.25, 0])
        self.say("两个常见误解：还剩 7 层全注意力；KDA 层参数反而更多，省的是缓存",
                 FadeIn(m1, shift=UP * 0.1), run_time=0.9, extra=1.0)
        tp = T("“1M 上下文吞吐 6×”：主要靠缓存小、batch 能开大；单条请求约快 2.3×", size=25, color=OC)
        tp.move_to([0, -1.45, 0])
        self.say("吞吐 6× 主要靠缓存变小、batch 开大；单条请求在 1M 上下文约快 2.3×",
                 FadeIn(tp, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()
        iv = interview("约 3:1 逐层混合：KDA 管顺序和压缩记忆，", "MLA 管精确检索；长上下文缓存省约 3/4").move_to([0, 0.3, 0])
        self.say("面试：约 3:1 逐层混合，KDA 管顺序和压缩记忆，MLA 管精确检索",
                 FadeIn(iv, shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()
