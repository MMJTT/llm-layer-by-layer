import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math


# ---------------- data: same seed and same draw order as the site's KDA animation (d_k = d_v = 4)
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

# linear attention: three writes, then a read
SS = [np.zeros((4, 4))]
for t in range(3):
    SS.append(SS[-1] + np.outer(KL[t], VL[t]))
OL = SS[3].T @ QL
assert np.allclose(OL, sum((QL @ KL[i]) * VL[i] for i in range(3)))

# same key twice: (k, v1), (k', v'), (k, v2)
SLIN = np.outer(KA, V1) + np.outer(KB, VM) + np.outer(KA, V2)
RLIN = SLIN.T @ KA
ERR_LIN = np.linalg.norm(RLIN - V2) / np.linalg.norm(V2)
KKB = KA @ KB


def dstep(S, k, v, b=1.0):
    return S + b * np.outer(k, v - S.T @ k)


SD = dstep(dstep(np.zeros((4, 4)), KA, V1), KB, VM)
VOLD = SD.T @ KA
ERR = V2 - VOLD
DOUT = np.outer(KA, ERR)
SNEW = SD + DOUT
RNEW = SNEW.T @ KA
ERR_DEL = np.linalg.norm(RNEW - V2) / np.linalg.norm(V2)
assert ERR_DEL < 1e-12 and abs(ERR_LIN - 3.05) < 0.01

# gates
AG = 0.6
AK = np.array([0.95, 0.40, 0.80, 0.15])
SG = AG * SNEW
SKD = AK[:, None] * SNEW

# 40-step decay example (beta = 0): GDN alpha = 0.9 everywhere; KDA alpha = 1 on "fact" rows, 0.85 on "old" rows
STEPS = 40
GDN40 = 0.9 ** STEPS
KDA_FACT40 = 1.0 ** STEPS
KDA_OLD40 = 0.85 ** STEPS
assert round(GDN40, 3) == 0.015 and round(KDA_OLD40, 3) == 0.002

# Kimi Linear (27 layers; full attention at 4, 8, 12, 16, 20, 24, 27), cache at T = 1M, bf16
FULL_L = [4, 8, 12, 16, 20, 24, 27]
MLA_TOK = 512 + 64
KDA_ST = 32 * 128 * 128 + 3 * 4096 * 3
T1M = 2 ** 20
C_FULL = 27 * MLA_TOK * T1M * 2 / 2 ** 30
C_HYB = (7 * MLA_TOK * T1M + 20 * KDA_ST) * 2 / 2 ** 30
RED_PCT = (1 - C_HYB / C_FULL) * 100
assert f"{C_FULL:.1f}" == "30.4" and f"{C_HYB:.1f}" == "7.9" and round(RED_PCT) == 74

CW, CH = 0.95, 0.46


def n2(x):
    s = f"{x:.2f}"
    if s == "-0.00":
        s = "0.00"
    return s.replace("-", "−")


def G(vals, color, w=CW, h=CH, size=20, vmax=1.2, gap=0.06):
    vals = np.atleast_2d(np.asarray(vals, dtype=float))
    fills = [[heat(color, abs(v), 0, vmax) for v in row] for row in vals]
    return matrix([[n2(v) for v in row] for row in vals], w=w, h=h, size=size, fills=fills, gap=gap)


def col(v):
    return np.asarray(v).reshape(-1, 1)


def F(text, size=26, color=INK, **kw):
    """Formula label (unicode sub/superscripts) in the CJK font with fallback."""
    return T(text, size=size, color=color, **kw)


class KDAVideo(Explainer):
    VIDEO_NAME = "kda"

    def sayq(self, text, first, *rest):
        """One caption, several animation phases in sequence; total time = max(reading time, animations)."""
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
        self.title_card("线性注意力 → DeltaNet → KDA",
                        "把 KV cache 换成一个固定大小、会改写、会遗忘的状态 S")
        self.sec_cost()
        self.sec_rnn()
        self.sec_delta()
        self.sec_gate()
        self.sec_hybrid()
        self.end_card([
            "线性注意力 = RNN：S = Σ kᵢvᵢᵀ，大小与长度无关",
            "纯累加只会加：同一个 key 写两次就串味",
            "delta rule：先读 Sᵀk，再按误差 v − Sᵀk 改写",
            "GDN 整张 S 乘标量 α；KDA 用 Diag(α) 逐通道遗忘",
        ])

    # ------------------------------------------------------------ 1
    def sec_cost(self):
        self.section("softmax 注意力的两笔账", "1")

        def sgrid(n):
            sz = (2.5 - (n - 1) * 0.03) / n
            sq = []
            for i in range(n):
                for j in range(n):
                    on = j <= i
                    sq.append(Square(sz, stroke_color=BG, stroke_width=1,
                                     fill_color=SC if on else PANEL2,
                                     fill_opacity=(0.35 + 0.5 * ((i * 7 + j * 3) % 5) / 4) if on else 1))
            return VGroup(*sq).arrange_in_grid(n, n, buff=0.03)

        g4 = sgrid(4).move_to([-3.7, 0.75, 0])
        g8 = sgrid(8).move_to(g4)
        glab = T("分数矩阵 n×n", size=26, color=SC, weight=BOLD).next_to(g4, UP, buff=0.22)
        gcnt = T("n = 4：16 个分数", size=24, color=INK).next_to(g4, DOWN, buff=0.22)
        gcnt8 = T("n = 8：64 个分数", size=24, color=INK).move_to(gcnt)
        mb = VGroup(T("O(n²)：n 翻倍，分数矩阵 ×4", size=24, color=OC, weight=BOLD),
                    T("n = 1024：4 MB　→　n = 2048：16 MB", size=22, color=OC)).arrange(DOWN, buff=0.15)
        mb.next_to(gcnt, DOWN, buff=0.25)
        self.sayq("softmax 把所有 q·k 绑在一起归一化：必须算满 n×n 个分数",
                  ([FadeIn(g4), FadeIn(glab), FadeIn(gcnt)], 0.8),
                  ([Transform(g4, g8), Transform(gcnt, gcnt8)], 1.0),
                  ([FadeIn(mb, shift=UP * 0.1)], 0.5))

        sz = 0.3

        def cache(c):
            return VGroup(*[Square(sz, stroke_color=BG, stroke_width=1, fill_color=c, fill_opacity=0.75)
                            for _ in range(32)]).arrange_in_grid(4, 8, buff=0.04, flow_order="dr")
        Kc = cache(KC).move_to([2.4, 1.75, 0])
        Vc = cache(VC).move_to([2.4, -0.2, 0])
        for g in (Kc, Vc):
            for i, sq in enumerate(g):
                if i >= 4:
                    sq.set_opacity(0)
        Kl = T("K cache", size=24, color=KC, weight=BOLD).next_to(Kc, UP, buff=0.15).align_to(Kc, LEFT)
        Vl = T("V cache", size=24, color=VC, weight=BOLD).next_to(Vc, UP, buff=0.15).align_to(Vc, LEFT)

        def cnt(t):
            return T(f"2 × 4 × {t} = {8 * t} 个数", size=24, color=INK).move_to([2.4, -1.5, 0])
        cc = cnt(1)
        Sg = VGroup(*[Square(sz, stroke_color=BG, stroke_width=1, fill_color=PURPLE, fill_opacity=0.8)
                      for _ in range(16)]).arrange_in_grid(4, 4, buff=0.04).move_to([5.45, 0.9, 0])
        Sl = T("线性注意力 S", size=24, color=PURPLE, weight=BOLD).next_to(Sg, UP, buff=0.2)
        Sn = T("固定 16 个数", size=24, color=PURPLE).next_to(Sg, DOWN, buff=0.2)
        steps = []
        for t in range(2, 9):
            news = list(Kc[(t - 1) * 4:t * 4]) + list(Vc[(t - 1) * 4:t * 4])
            steps.append(([*[sq.animate.set_fill(opacity=0.75).set_stroke(opacity=1) for sq in news],
                           Transform(cc, cnt(t))], 0.3))
        self.sayq("解码时 K、V cache 每步多一列；线性注意力只存一个 d×d 的 S",
                  ([FadeIn(Kl), FadeIn(Vl), FadeIn(Kc), FadeIn(Vc), FadeIn(cc)], 0.6),
                  *steps,
                  ([FadeIn(Sg, scale=0.7), FadeIn(Sl), FadeIn(Sn)], 0.8))
        self.wipe()

    # ------------------------------------------------------------ 2
    def sec_rnn(self):
        self.section("去掉 softmax：线性注意力就是 RNN", "2")
        e0 = T("softmax(QKᵀ)V", size=34, color=INK).move_to([0, 2.3, 0])
        e1 = T("(φ(Q)φ(K)ᵀ)V", size=34, color=INK).move_to([0, 2.3, 0])

        def blk(w, h, c, lab):
            r = Rectangle(width=w, height=h, stroke_color=c, stroke_width=2, fill_color=c, fill_opacity=0.35)
            t = M(lab, size=20, color=INK).next_to(r, DOWN, buff=0.1)
            return VGroup(r, t)

        L, s = 1.3, 0.32
        yA, yB = 0.65, -1.45
        aQ = blk(s, L, QC, "n×d").move_to([-1.75, yA, 0])
        aX = M("×", size=28).move_to([-1.25, yA + 0.1, 0])
        aK = blk(L, s, KC, "d×n").move_to([-0.3, yA + 0.45, 0])
        aEq = M("=", size=30).move_to([0.75, yA + 0.1, 0])
        aS = blk(L, L, SC, "n×n").move_to([1.8, yA, 0])
        aC = T("O(n²d)", size=28, color=RED, weight=BOLD).move_to([3.95, yA + 0.1, 0])
        aLab = T("先算 φ(Q)φ(K)ᵀ", size=24, color=INK).move_to([-4.6, yA + 0.1, 0])
        bK = blk(L, s, KC, "d×n").move_to([-1.45, yB + 0.45, 0])
        bX = M("×", size=28).move_to([-0.55, yB + 0.1, 0])
        bV = blk(s, L, VC, "n×d").move_to([-0.1, yB, 0])
        bEq = M("=", size=30).move_to([0.75, yB + 0.1, 0])
        bS = blk(s, s, PURPLE, "d×d").move_to([1.8, yB + 0.3, 0])
        bC = T("O(nd²)", size=28, color=VC, weight=BOLD).move_to([3.95, yB + 0.1, 0])
        bLab = T("先算 φ(K)ᵀV", size=24, color=INK).move_to([-4.6, yB + 0.1, 0])
        self.sayq("把 exp(q·k) 换成 φ(q)·φ(k)，再换个结合顺序：先算 φ(K)ᵀV",
                  ([FadeIn(e0)], 0.5),
                  ([ReplacementTransform(e0, e1)], 0.9),
                  ([e1.animate.scale(0.8).move_to([0, 2.55, 0]),
                    FadeIn(aLab), FadeIn(aQ), FadeIn(aX), FadeIn(aK), FadeIn(aEq), FadeIn(aS), FadeIn(aC)], 1.0),
                  ([FadeIn(bLab), FadeIn(bK), FadeIn(bX), FadeIn(bV), FadeIn(bEq), FadeIn(bS), FadeIn(bC)], 0.9))
        sl = F("S = Σ kᵢvᵢᵀ", size=28, color=PURPLE, weight=BOLD).next_to(bS, RIGHT, buff=0.35).shift(UP * 0.12)
        bC.generate_target(); bC.target.next_to(sl, RIGHT, buff=0.5)
        self.say("中间结果从 n×n 缩成 d×d：S = Σ kᵢvᵢᵀ，大小和 n 无关",
                 Indicate(bS, color=PURPLE, scale_factor=1.4), FadeIn(sl), MoveToTarget(bC),
                 Indicate(aS, color=RED, scale_factor=1.05), run_time=1.2)
        self.wipe()

        # token-by-token write
        Sg = G(SS[0], PURPLE).move_to([3.1, 0.15, 0])
        Sl = F("S₀", size=28, color=PURPLE).next_to(Sg, UP, buff=0.2)
        kc = G(col(KL[0]), KC).move_to([-5.75, 0.15, 0])
        og = G(np.outer(KL[0], VL[0]), PURPLE).move_to([-2.85, 0.15, 0])
        vr = G(VL[0][None, :], VC).next_to(og, UP, buff=0.22)
        kl = F("kₜ", size=26, color=KC).next_to(kc, DOWN, buff=0.18)
        vl = F("vₜᵀ", size=26, color=VC).next_to(vr, RIGHT, buff=0.18)
        ol = F("外积 kₜvₜᵀ", size=24, color=INK).next_to(og, DOWN, buff=0.18)
        plus = M("+", size=40, color=INK).move_to([0.13, 0.15, 0])
        tl = T("token 1", size=24, color=OC, weight=BOLD).move_to([-5.75, 2.35, 0])
        phases = [([LaggedStart(*[FadeIn(c, scale=0.6) for row in og for c in row], lag_ratio=0.05),
                    FadeIn(ol), FadeIn(plus)], 0.9),
                  ([Transform(Sg, G(SS[1], PURPLE).move_to(Sg)),
                    Transform(Sl, F("S₁", size=28, color=PURPLE).move_to(Sl))], 0.7)]
        for t in (1, 2):
            phases.append(([Transform(kc, G(col(KL[t]), KC).move_to(kc)),
                            Transform(vr, G(VL[t][None, :], VC).move_to(vr)),
                            Transform(og, G(np.outer(KL[t], VL[t]), PURPLE).move_to(og)),
                            Transform(tl, T(f"token {t + 1}", size=24, color=OC, weight=BOLD).move_to(tl))], 0.7))
            phases.append(([Transform(Sg, G(SS[t + 1], PURPLE).move_to(Sg)),
                            Transform(Sl, F("S" + "₁₂₃"[t], size=28, color=PURPLE).move_to(Sl))], 0.7))
        self.sayq("看真实数字：每来一个 token，S 加上一个外积 kₜvₜᵀ",
                  ([FadeIn(Sg), FadeIn(Sl), FadeIn(kc), FadeIn(vr), FadeIn(kl), FadeIn(vl), FadeIn(tl)], 0.7),
                  *phases)

        # read
        qc = G(col(QL), QC).next_to(Sg, LEFT, buff=0.25)
        ql = F("q", size=28, color=QC).next_to(qc, UP, buff=0.2)
        orow = G(OL[None, :], OC).next_to(Sg, DOWN, buff=0.3)
        olab = F("o = Sᵀq", size=28, color=OC).next_to(orow, LEFT, buff=0.3)
        eq = VGroup(F("o = Σᵢ (q·kᵢ) vᵢ", size=28, color=INK),
                    T("和不带 softmax 的注意力一模一样", size=24, color=INK)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        eq.move_to([-3.9, 1.2, 0])
        self.sayq("读出：q 给 S 的行加权、再按列求和，就是 o = Sᵀq",
                  ([FadeOut(VGroup(kc, vr, og, kl, vl, ol, plus, tl)), FadeIn(qc), FadeIn(ql)], 0.7),
                  ([LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in orow[0]], lag_ratio=0.25), FadeIn(olab)], 1.0),
                  ([FadeIn(eq)], 0.5))
        box1 = VGroup(F("Sₜ = Sₜ₋₁ + kₜvₜᵀ", size=28, color=PURPLE),
                      F("oₜ = Sₜᵀqₜ", size=28, color=OC)).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        frame = SurroundingRectangle(box1, color=OC, buff=0.25, corner_radius=0.1)
        bx = VGroup(frame, box1).move_to([-3.9, -0.9, 0])
        self.say("面试：线性注意力就是状态为 d×d 矩阵的 RNN，每步 O(d²)",
                 FadeIn(bx), run_time=0.8)
        self.wipe()

    # ------------------------------------------------------------ 3
    def sec_delta(self):
        self.section("纯累加会串味，delta rule 按误差改写", "3")
        writes = VGroup(T("① 用 k 写 v₁", size=24, color=INK),
                        T("② 用 k′ 写 v′", size=24, color=INK),
                        T("③ 再用 k 写新值 v₂", size=24, color=INK)).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        writes.move_to([-4.3, 1.85, 0])
        Sg = G(SLIN, PURPLE).move_to([3.5, 1.45, 0])
        Sl = T("纯累加后的 S", size=24, color=PURPLE).next_to(Sg, UP, buff=0.15)
        self.say("同一个 k 先存 v₁，中间写别的 k′，再存新值 v₂",
                 FadeIn(writes, lag_ratio=0.3), FadeIn(Sg), FadeIn(Sl), run_time=1.2)

        X0 = -0.85

        def lrow(vals, color, lab, y, labc=INK):
            r = G(np.asarray(vals)[None, :], color).move_to([X0, y, 0])
            l = T(lab, size=24, color=labc).next_to(r, LEFT, buff=0.3)
            return VGroup(r, l)

        rd = lrow(RLIN, OC, "用 k 读出", -0.45, OC)
        s12 = lrow(V1 + V2, INK2, "v₁ + v₂", -1.15)
        tgt = lrow(V2, VC, "想要的 v₂", -1.85, VC)
        er = VGroup(T("相对误差", size=24, color=RED),
                    M(f"{ERR_LIN:.2f}", size=36, color=RED, weight=BOLD)).arrange(DOWN, buff=0.12)
        er.move_to([4.55, -1.15, 0])
        self.sayq(f"用 k 去查：读出约等于 v₁ + v₂，相对误差 {ERR_LIN:.2f}",
                  ([FadeIn(rd)], 0.7),
                  ([FadeIn(s12), FadeIn(tgt)], 0.7),
                  ([FadeIn(er, scale=0.8), Indicate(rd[0], color=RED, scale_factor=1.04)], 0.8))
        self.wipe()

        Sg = G(SD, PURPLE).move_to([3.5, 1.45, 0])
        Sl = T("delta rule 写完 ①② 的 S", size=24, color=PURPLE).next_to(Sg, UP, buff=0.15)
        top = T("现在写 ③：用 k 写 v₂", size=24, color=INK).move_to([-3.3, 2.65, 0])
        X1 = -2.6
        vo = G(VOLD[None, :], OC).move_to([X1, 1.75, 0])
        vol = F("v_old", size=26, color=OC).next_to(vo, LEFT, buff=0.25)
        self.sayq("delta rule 写之前先用 k 读旧值：v_old = Sᵀk",
                  ([FadeIn(Sg), FadeIn(Sl), FadeIn(top)], 0.7),
                  ([LaggedStart(*[FadeIn(c, shift=LEFT * 0.2) for c in vo[0]], lag_ratio=0.2), FadeIn(vol)], 0.9))
        v2r = G(V2[None, :], VC).move_to([X1, 1.1, 0])
        v2l = F("v₂", size=26, color=VC).next_to(v2r, LEFT, buff=0.25)
        er_ = G(ERR[None, :], RED).move_to([X1, 0.45, 0])
        erl = F("e", size=26, color=RED).next_to(er_, LEFT, buff=0.25)
        self.sayq("误差 e = v₂ − v_old：差多少，就补多少",
                  ([FadeIn(v2r), FadeIn(v2l)], 0.6),
                  ([LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in er_[0]], lag_ratio=0.2), FadeIn(erl)], 0.9))
        og = G(DOUT, PURPLE, h=0.4, gap=0.05)
        og.next_to(er_, DOWN, buff=0.25)
        kc = G(col(KA), KC, h=0.4, gap=0.05).next_to(og, LEFT, buff=0.25)
        kl = F("k", size=26, color=KC).next_to(kc, LEFT, buff=0.15)
        ar = arrow(og.get_right() + RIGHT * 0.05, Sg.get_corner(DL) + DOWN * 0.05 + LEFT * 0.05, color=OC, sw=4)
        al = F("+ β·k·eᵀ", size=26, color=OC).next_to(ar.get_center(), DR, buff=0.12)
        Sn = G(SNEW, PURPLE).move_to(Sg)
        self.sayq("沿 k 写回误差：S 加上 β·k·eᵀ，这里 β = 1",
                  ([FadeIn(kc), FadeIn(kl),
                    LaggedStart(*[FadeIn(c, scale=0.6) for row in og for c in row], lag_ratio=0.04)], 1.0),
                  ([GrowArrow(ar), FadeIn(al)], 0.5),
                  ([Transform(Sg, Sn), Transform(Sl, T("写完 ③ 的 S", size=24, color=PURPLE).move_to(Sl))], 0.8))
        rn = G(RNEW[None, :], VC).move_to([3.5, -0.55, 0])
        rnl = T("再用 k 读出", size=24, color=VC).next_to(rn, UP, buff=0.15)
        ok = T(f"= v₂，相对误差 {ERR_DEL:.2f}（之前 {ERR_LIN:.2f}）", size=24, color=VC, weight=BOLD).next_to(rn, DOWN, buff=0.2)
        self.sayq(f"再用 k 读：正好是 v₂，误差从 {ERR_LIN:.2f} 降到 0",
                  ([FadeOut(al), LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in rn[0]], lag_ratio=0.2),
                    FadeIn(rnl)], 0.9),
                  ([FadeIn(ok), Indicate(v2r, color=VC, scale_factor=1.05)], 0.7))
        self.wipe()

        f1 = F("Sₜ = Sₜ₋₁ − β·∇ ½‖Sᵀk − v‖²", size=30, color=INK)
        f2 = F("= (I − β·k·kᵀ) Sₜ₋₁ + β·k·vᵀ", size=30, color=INK)
        f3 = T("先擦掉 k 方向的旧值，再写新值", size=24, color=OC)
        fg = VGroup(f1, f2, f3).arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([0, 1.75, 0])
        f2.shift(RIGHT * 0.55)
        bars = VGroup()
        for i, (nm, val, c) in enumerate([("线性注意力", 0.481, KC), ("DeltaNet", 1.0, VC)]):
            y = -0.65 - i * 0.75
            lab = T(nm, size=24, color=INK).move_to([-2.2, y, 0], aligned_edge=RIGHT)
            r = Rectangle(width=6.0 * val, height=0.48, stroke_width=0, fill_color=c, fill_opacity=0.85)
            r.move_to([-1.9 + 3.0 * val, y, 0])
            v = M(f"{val * 100:.0f}%", size=24, color=INK).next_to(r, RIGHT, buff=0.15)
            bars.add(VGroup(lab, r, v))
        bt = T("覆写型回忆任务：查某个 key 最后一次写入的值", size=24, color=INK).move_to([0, 0.05, 0])
        self.sayq("面试：delta rule 就是一步 SGD，损失是 ½‖Sᵀk − v‖²",
                  ([FadeIn(f1)], 0.6),
                  ([FadeIn(f2), FadeIn(f3)], 0.7),
                  ([FadeIn(bt), *[GrowFromEdge(b[1], LEFT) for b in bars], *[FadeIn(b[0]) for b in bars],
                    *[FadeIn(b[2]) for b in bars]], 1.0))
        self.wipe()

    # ------------------------------------------------------------ 4
    def sec_gate(self):
        self.section("门控：标量 α（GDN）→ 逐通道 α（KDA）", "4")
        cw = 0.9
        Sg = G(SNEW, PURPLE, w=cw).move_to([-4.45, 0.75, 0])
        Sgl = T("GDN：α · S", size=24, color=INK, weight=BOLD).next_to(Sg, UP, buff=0.2)
        al = T(f"α = {AG}", size=26, color=OC, weight=BOLD).next_to(Sg, DOWN, buff=0.25)
        self.sayq(f"delta rule 清不掉旧话题；GDN 每步把整张 S 乘标量 α = {AG}",
                  ([FadeIn(Sg), FadeIn(Sgl), FadeIn(al)], 0.7),
                  ([Transform(Sg, G(SG, PURPLE, w=cw).move_to(Sg))], 1.2))

        dv = [[(f"{AK[i]:.2f}" if i == j else "0") for j in range(4)] for i in range(4)]
        dfill = [[(heat(OC, AK[i], 0, 1) if i == j else PANEL) for j in range(4)] for i in range(4)]
        Dg = matrix(dv, w=0.7, h=CH, size=20, fills=dfill).move_to([-0.35, 0.75, 0])
        times = M("×", size=34).move_to([1.3, 0.75, 0])
        Kg = G(SNEW, PURPLE, w=cw).move_to([3.95, 0.75, 0])
        Kgl = T("KDA：Diag(α) · S", size=24, color=INK, weight=BOLD).next_to(VGroup(Dg, Kg), UP, buff=0.2)
        Kgl.align_to(Sgl, UP)
        rl = VGroup(*[T(t, size=22, color=c) for t, c in [("长记", VC), ("快忘", KC), ("较长", VC), ("快忘", KC)]])
        for i, r in enumerate(rl):
            r.next_to(Kg[i], RIGHT, buff=0.15)
        lab2 = T("每个 key 通道有自己的遗忘速度", size=24, color=OC).next_to(VGroup(Dg, Kg), DOWN, buff=0.25)
        self.sayq("KDA 把 α 换成向量：Diag(α)·S，第 i 行乘 α[i]",
                  ([FadeIn(Dg), FadeIn(times), FadeIn(Kg), FadeIn(Kgl)], 0.8),
                  ([Transform(Kg, G(SKD, PURPLE, w=cw).move_to(Kg))], 1.2),
                  ([FadeIn(rl, lag_ratio=0.2), FadeIn(lab2)], 0.7))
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
        lf = T(f"KDA 事实通道 α = 1：{KDA_FACT40:.3f}", size=24, color=VC)
        lg = T(f"GDN 标量 α = 0.9：都剩 {GDN40:.3f}", size=24, color=QC)
        lo = T(f"KDA 旧上下文 α = 0.85：{KDA_OLD40:.3f}", size=24, color=KC)
        lh = T("40 步后还剩：", size=24, color=INK, weight=BOLD)
        legend = VGroup(lh, lf, lg, lo).arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([0.6, 0.4, 0], aligned_edge=LEFT)
        self.sayq(f"40 步后：GDN 两类记忆都剩 {GDN40:.3f}；KDA 事实全留、旧上下文清空",
                  ([Create(xa), Create(ya), FadeIn(ticks), FadeIn(xl), FadeIn(yl)], 0.7),
                  ([Create(cg), Create(cf), Create(co)], 1.8),
                  ([FadeIn(legend, lag_ratio=0.3)], 1.0))
        self.say("面试：标量门控只能一起忘，逐通道门控让每个通道各有寿命",
                 Indicate(lf, color=VC, scale_factor=1.08), Indicate(lo, color=KC, scale_factor=1.08), run_time=1.0)
        self.wipe()

    # ------------------------------------------------------------ 5
    def sec_hybrid(self):
        self.section("训练怎么并行，Kimi Linear 怎么混", "5")
        sz, nch = 0.42, 4
        chunks = VGroup()
        for c in range(nch):
            sq = VGroup(*[Square(sz, stroke_color=BG, stroke_width=1, fill_color=QC, fill_opacity=0.6)
                          for _ in range(4)]).arrange(RIGHT, buff=0.04)
            fr = SurroundingRectangle(sq, color=CYAN, buff=0.08, corner_radius=0.08)
            chunks.add(VGroup(sq, fr))
        chunks.arrange(RIGHT, buff=1.05).move_to([0, 1.75, 0])
        arrs = VGroup()
        for c in range(nch - 1):
            a = arrow(chunks[c].get_right(), chunks[c + 1].get_left(), color=PURPLE, buff=0.06, sw=4)
            arrs.add(VGroup(a, M("S", size=24, color=PURPLE).next_to(a, UP, buff=0.05)))
        cl = T("块内：矩阵乘并行", size=24, color=CYAN).next_to(chunks, DOWN, buff=0.25).align_to(chunks, LEFT)
        sl = T("块间：只传状态 S", size=24, color=PURPLE).next_to(chunks, DOWN, buff=0.25).align_to(chunks, RIGHT)
        num = T("T = 2048、块长 C = 64：串行步数 2048 → 32", size=26, color=OC, weight=BOLD).move_to([0, 0.2, 0])
        self.sayq("训练时分块：块内矩阵乘并行，块间只传 S，2048 步串行变 32 步",
                  ([FadeIn(chunks, lag_ratio=0.2), *[GrowArrow(a[0]) for a in arrs], *[FadeIn(a[1]) for a in arrs],
                    FadeIn(cl), FadeIn(sl)], 1.2),
                  ([FadeIn(num, shift=UP * 0.1)], 0.5))
        self.wipe()

        bw, gap = 0.42, 0.05
        layers = VGroup()
        for l in range(1, 28):
            mla = l in FULL_L
            c = KC if mla else VC
            r = RoundedRectangle(corner_radius=0.06, width=bw, height=1.0, stroke_color=c, stroke_width=1.5,
                                 fill_color=c, fill_opacity=0.6 if mla else 0.28)
            t = M("M" if mla else "K", size=22, color=INK).move_to(r)
            n = M(str(l), size=20, color=INK2).next_to(r, DOWN, buff=0.08)
            layers.add(VGroup(r, t, n))
        layers.arrange(RIGHT, buff=gap).move_to([0, 1.85, 0])
        lk = T("K = KDA 层（20 层）", size=24, color=VC).move_to([-3.0, 0.7, 0])
        lm = T("M = 全注意力 MLA（7 层）", size=24, color=KC).move_to([2.6, 0.7, 0])
        self.say("Kimi Linear：每 3 层 KDA 配 1 层全注意力，27 层里 20 : 7",
                 LaggedStart(*[FadeIn(L_, shift=UP * 0.15) for L_ in layers], lag_ratio=0.04),
                 FadeIn(lk), FadeIn(lm), run_time=1.6)
        sc = 7.8 / C_FULL
        x0 = -3.3
        rows = VGroup()
        for i, (nm, val, c) in enumerate([("全 MLA", C_FULL, KC), ("Kimi Linear", C_HYB, VC)]):
            y = -0.45 - i * 0.8
            lab = T(nm, size=24, color=INK).move_to([x0 - 0.25, y, 0], aligned_edge=RIGHT)
            r = Rectangle(width=val * sc, height=0.5, stroke_width=0, fill_color=c, fill_opacity=0.85)
            r.move_to([x0 + val * sc / 2, y, 0])
            v = M(f"{val:.1f} GiB", size=24, color=INK).next_to(r, RIGHT, buff=0.15)
            rows.add(VGroup(lab, r, v))
        red = T(f"1M 上下文的缓存少 {RED_PCT:.0f}%", size=26, color=VC, weight=BOLD).move_to([0, -2.15, 0])
        self.sayq(f"1M 上下文时缓存从 {C_FULL:.1f} GiB 降到 {C_HYB:.1f} GiB，少约 {RED_PCT:.0f}%",
                  ([*[GrowFromEdge(r[1], LEFT) for r in rows], *[FadeIn(r[0]) for r in rows],
                    *[FadeIn(r[2]) for r in rows]], 1.2),
                  ([FadeIn(red, shift=UP * 0.1)], 0.5))
