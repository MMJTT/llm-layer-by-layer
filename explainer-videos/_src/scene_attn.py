import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

# ---------------------------------------------------------------- data
# Head 1 of the site's attention animation (llm-animations/src/pages/attention.js, seed 20261128),
# q, k, v rounded to 2 decimals; every number below is computed from these.
TOK = ["我", "爱", "吃", "苹果"]
Qh = np.array([[-0.23, -0.68, -1.68, 0.21], [-1.15, 0.67, -0.27, 0.66],
               [0.68, -1.62, 2.58, -2.90], [-0.02, 0.89, -1.29, 1.29]])
Kh = np.array([[-0.09, -1.78, -0.24, -0.49], [-0.81, -0.04, -0.03, 2.22],
               [1.33, 2.67, -1.77, -1.08], [-0.77, -1.98, 0.95, 0.67]])
Vh = np.array([[0.25, 0.63, 0.37, 0.01], [-0.34, 0.13, -0.99, -2.02],
               [-1.70, -0.42, 0.30, 0.61], [1.17, -0.54, -0.34, 0.19]])


def r2(x, nd=2):
    """half-up rounding for display"""
    return float(np.floor(abs(x) * 10 ** nd + 0.5) / 10 ** nd) * (1 if x >= 0 else -1)


def lr_round(p, nd=2):
    """round probabilities so the shown numbers add up to exactly 1"""
    sc = 10 ** nd
    f = np.floor(p * sc)
    r = int(round(sc - f.sum()))
    idx = np.argsort(-(p * sc - f))[:r]
    f[idx] += 1
    return f / sc


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


S_true = Qh @ Kh.T
S_show = np.vectorize(r2)(S_true)                 # QKᵀ as shown
Sp_show = np.vectorize(r2)(S_true / 2.0)          # QKᵀ/√4 as shown
A_show = np.zeros((4, 4))
for i in range(4):
    A_show[i, :i + 1] = lr_round(softmax(Sp_show[i, :i + 1]))
for i in range(4):
    assert abs(A_show[i].sum() - 1) < 1e-9
W = A_show[3]                                     # row 苹果
PARTS = np.vectorize(lambda x: r2(x, 3))(W[:, None] * Vh)
O_row = PARTS.sum(0)

# √d experiment
rng = np.random.default_rng(0)
STD = []
for dd in [4, 16, 64, 256]:
    a, b = rng.standard_normal((20000, dd)), rng.standard_normal((20000, dd))
    STD.append((a * b).sum(1).std())
r7 = np.random.default_rng(7)
q4 = r7.standard_normal(4); k4 = r7.standard_normal((6, 4))
q256 = r7.standard_normal(256); k256 = r7.standard_normal((6, 256))
S4 = np.round(k4 @ q4, 1)
S256 = np.round(k256 @ q256, 1)
S256s = np.vectorize(r2)(S256 / 16)
P4, P256, P256s = [lr_round(softmax(s)) for s in (S4, S256, S256s)]
G4 = max(p * (1 - p) for p in softmax(S4))
G256 = max(p * (1 - p) for p in softmax(S256))


def tint(c, a=0.3):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), a)


def num(x, nd=2):
    s = f"{x:.{nd}f}"
    if s.startswith("-"):
        s = "−" + s[1:]
    if s in ("−0.00", "−0.000"):
        s = s[1:]
    return s


def grid(vals, w=0.8, h=0.5, color=QC, nd=2, size=19, fills=None, gap=0.07):
    txt = [[num(v, nd) if not isinstance(v, str) else v for v in row] for row in vals]
    if fills is None:
        fills = [[tint(color, 0.22) for _ in row] for row in vals]
    return matrix(txt, w=w, h=h, size=size, fills=fills, gap=gap)


def sfill(x, lo=-4, hi=4):
    """score heat: negative -> dim, positive -> pink"""
    return heat(SC, x, lo, hi)


class AttnVideo(Explainer):
    VIDEO_NAME = "attn"

    def construct(self):
        self.title_card("注意力：Q·K 打分、除以 √d 与因果掩码", "4 个 token、1 个头，屏幕上每个数都是真算出来的")
        self.part_scores()
        self.part_sqrtd()
        self.part_mask()
        self.part_output()
        self.part_gqa()
        self.end_card([
            "S = QKᵀ：行 = 谁在问，列 = 谁来答",
            "点积标准差 ≈ √d，除以 √d 防止 softmax 饱和",
            "掩码填 −∞ 不填 0；整行全遮住会 NaN",
            "输出是 V 行加权平均；GQA 让 KV cache 变小",
        ])

    # ------------------------------------------------------------ 1. QKᵀ
    def part_scores(self):
        self.section("打分表 S = QKᵀ", "1")
        w, h = 0.8, 0.5
        Q = grid(Qh, w, h, QC).move_to([-3.95, -0.95, 0])
        qlab = VGroup(*[T(t, 22, QC).next_to(Q[i], LEFT, buff=0.22) for i, t in enumerate(TOK)])
        qname = M("Q  [4, 4]", 20, QC).next_to(Q, DOWN, buff=0.2)
        K = grid(Kh, w, h, KC).move_to([4.4, -0.85, 0])
        klab = VGroup(*[T(t, 22, KC).next_to(K[i], LEFT, buff=0.22) for i, t in enumerate(TOK)])
        kname = M("K  [4, 4]", 20, KC).next_to(K, DOWN, buff=0.2)
        self.say("4 个 token：我、爱、吃、苹果，头 1 里每个都有 4 维的 q 和 k。",
                 FadeIn(Q), FadeIn(qlab), FadeIn(qname), FadeIn(K), FadeIn(klab), FadeIn(kname), run_time=1.4)

        # S grid (empty) under Kᵀ
        S_empty = grid([[""] * 4] * 4, w, h, SC, fills=[[PANEL] * 4] * 4).move_to([-0.1, -0.95, 0])
        KT_target = grid(Kh.T, w, h, KC)
        KT_target.next_to(S_empty, UP, buff=0.32)
        moves = []
        for i in range(4):
            for j in range(4):
                moves.append(K[i][j].animate.move_to(KT_target[j][i].get_center()))
        ktlab_t = VGroup(*[T(t, 22, KC).next_to(KT_target[0][j], UP, buff=0.12) for j, t in enumerate(TOK)])
        ktname = M("Kᵀ", 22, KC).next_to(KT_target, RIGHT, buff=0.25)
        sname = M("S = QKᵀ", 22, SC).next_to(S_empty, DOWN, buff=0.2)
        self.say("把 K 转置成 Kᵀ：现在每一列是一个 token。",
                 *moves, *[ReplacementTransform(klab[j], ktlab_t[j]) for j in range(4)],
                 ReplacementTransform(kname, ktname), FadeIn(S_empty), FadeIn(sname), run_time=1.6)

        # one dot product: 苹果 asks, 吃 answers
        hq = SurroundingRectangle(Q[3], color=QC, buff=0.05, stroke_width=3)
        hk = SurroundingRectangle(K[2], color=KC, buff=0.05, stroke_width=3)
        S_cells = VGroup(*[VGroup(*[cell(num(S_show[i, j]), w, h, fill=sfill(S_show[i, j]), size=19)
                                    .move_to(S_empty[i][j]) for j in range(4)]) for i in range(4)])
        hs = SurroundingRectangle(S_empty[3][2], color=OC, buff=0.04, stroke_width=3)
        terms = [f"{num(Qh[3, c]) if (Qh[3, c] >= 0 or c == 0) else '(' + num(Qh[3, c]) + ')'}×{num(Kh[2, c]) if Kh[2, c] >= 0 else '(' + num(Kh[2, c]) + ')'}" for c in range(4)]
        ex = VGroup(T("q苹果 · k吃", 22, INK2),
                    M("  " + terms[0], 20), M("+ " + terms[1], 20), M("+ " + terms[2], 20), M("+ " + terms[3], 20),
                    M("= " + num(S_show[3, 2]), 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        ex.move_to([4.55, -0.55, 0])
        self.say(f"S 的第 i 行第 j 列 = qᵢ·kⱼ。“苹果”问、“吃”答，点积 {num(S_show[3, 2])}。",
                 Create(hq), Create(hk), FadeIn(ex, shift=LEFT * 0.2), run_time=1.3)
        self.play_more(Create(hs), FadeIn(S_cells[3][2]), run_time=0.6)

        rest = [S_cells[i][j] for i in range(4) for j in range(4) if (i, j) != (3, 2)]
        roles = VGroup(T("行 = 这个 token 在问（query）", 22, QC),
                       T("列 = 谁来回答（key）", 22, KC)).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        roles.move_to([4.55, -0.4, 0])
        self.say("16 个点积填满打分表：行是谁在问，列是谁来答。",
                 FadeOut(ex), FadeOut(hq), FadeOut(hk), FadeOut(hs),
                 LaggedStart(*[FadeIn(c, scale=0.8) for c in rest], lag_ratio=0.08), run_time=2.0)
        self.play_more(FadeIn(roles, shift=LEFT * 0.2), run_time=0.6)

        n2 = VGroup(M("n 个 token → n² 个分数", 22, OC), M("计算与显存都是 O(n²)", 22, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        n2.next_to(roles, DOWN, buff=0.45, aligned_edge=LEFT)
        self.say("面试点：n 个 token 有 n² 个分数，注意力因此是 O(n²)。", FadeIn(n2, shift=UP * 0.2))
        self.wipe()

    # ------------------------------------------------------------ 2. √d
    def part_sqrtd(self):
        self.section("为什么要除以 √d", "2")
        # bar chart of std(q·k)
        base_y, x0 = -1.9, -5.9
        chart = VGroup()
        axis = Line([x0 - 0.15, base_y, 0], [x0 + 4.0, base_y, 0], color=LINE, stroke_width=2)
        chart.add(axis)
        bars, labs, vals = VGroup(), VGroup(), VGroup()
        for i, (dd, sd) in enumerate(zip([4, 16, 64, 256], STD)):
            bx = x0 + 0.45 + i * 0.95
            hgt = sd / 16.0 * 3.4
            b = Rectangle(width=0.55, height=hgt, stroke_width=0, fill_color=SC, fill_opacity=0.85)
            b.move_to([bx, base_y + hgt / 2, 0])
            bars.add(b)
            labs.add(M(f"d={dd}", 18, INK2).move_to([bx, base_y - 0.28, 0]))
            vals.add(M(f"{sd:.1f}", 20, INK).next_to(b, UP, buff=0.08))
        ctitle = T("q·k 的标准差（各 2 万次采样）", 20, INK2).move_to([x0 + 1.9, 2.55, 0])
        chart.add(labs, ctitle)
        self.say("点积是 d 项之和：每维方差为 1 时，标准差 ≈ √d。",
                 FadeIn(chart), *[GrowFromEdge(b, DOWN) for b in bars], run_time=1.5)
        self.play_more(FadeIn(vals), run_time=0.5)

        # rows of 6 scores
        cw, ch = 0.78, 0.46
        def row(vals_, color_fn, nd):
            return VGroup(*[cell(num(v, nd), cw, ch, fill=color_fn(v), size=18) for v in vals_]).arrange(RIGHT, buff=0.06)
        rx = 2.75
        r4 = row(S4, lambda v: sfill(v, -3, 3), 1).move_to([rx, 2.3, 0])
        r256 = row(S256, lambda v: sfill(v, -3, 3), 1).move_to([rx, 0.55, 0])
        l4 = M("d=4", 20, INK2).next_to(r4, LEFT, buff=0.2)
        l256 = M("d=256", 20, INK2).next_to(r256, LEFT, buff=0.2)
        head = T("同一个 query 对 6 个 key 的打分", 20, INK2).next_to(r4, UP, buff=0.18)
        self.say("同一个 query 对 6 个 key：d=256 的分数被拉到 ±20。",
                 FadeIn(head), FadeIn(l4), FadeIn(r4), FadeIn(l256), FadeIn(r256), run_time=1.2)

        def prow(p):
            return VGroup(*[cell(num(v), cw, ch, fill=heat(OC, v, 0, 1), size=18) for v in p]).arrange(RIGHT, buff=0.06)
        p4 = prow(P4).next_to(r4, DOWN, buff=0.12)
        p256 = prow(P256).next_to(r256, DOWN, buff=0.12)
        pl4 = T("softmax", 18, OC).next_to(p4, LEFT, buff=0.2)
        pl256 = T("softmax", 18, OC).next_to(p256, LEFT, buff=0.2)
        g4 = M(f"最大 p(1−p) = {G4:.2f}", 18, INK2).next_to(p4, DOWN, buff=0.1)
        g256 = M(f"最大 p(1−p) = {G256:.4f}", 18, RED).next_to(p256, DOWN, buff=0.1)
        self.say("softmax 后 d=256 几乎 one-hot，梯度里的 p(1−p)≈0，训练停住。",
                 TransformFromCopy(r4, p4), TransformFromCopy(r256, p256), FadeIn(pl4), FadeIn(pl256), run_time=1.3)
        self.play_more(FadeIn(g4), FadeIn(g256), run_time=0.6)

        rs = row(S256s, lambda v: sfill(v, -3, 3), 2).move_to([rx, -1.25, 0])
        ls = M("÷16", 20, INK2).next_to(rs, LEFT, buff=0.2)
        ps = prow(P256s).next_to(rs, DOWN, buff=0.12)
        pls = T("softmax", 18, OC).next_to(ps, LEFT, buff=0.2)
        self.say("除以 √256 = 16：分数回到 ±1.3，分布重新平滑。",
                 TransformFromCopy(r256, rs), FadeIn(ls), run_time=1.2)
        self.play_more(TransformFromCopy(rs, ps), FadeIn(pls), run_time=0.8)

        self.say("面试答：除以 √d 让方差回到 1；除以 d 又太小，分布趋于均匀。",
                 Indicate(VGroup(rs, ps), color=OC, scale_factor=1.04))
        self.wipe()

    # ------------------------------------------------------------ 3. causal mask
    def part_mask(self):
        self.section("因果掩码：上三角填 −∞", "3")
        w, h = 0.82, 0.5
        S = grid(S_show, w, h, fills=[[sfill(v, -4, 4) for v in r] for r in S_show]).move_to([-2.3, -0.1, 0])
        rl = VGroup(*[T(t, 22, QC).next_to(S[i], LEFT, buff=0.22) for i, t in enumerate(TOK)])
        cl = VGroup(*[T(t, 22, KC).next_to(S[0][j], UP, buff=0.14) for j, t in enumerate(TOK)])
        name = M("S = QKᵀ", 22, SC).next_to(S, DOWN, buff=0.22)
        self.play(FadeIn(S), FadeIn(rl), FadeIn(cl), FadeIn(name), run_time=0.8)
        Sp = grid(Sp_show, w, h, fills=[[sfill(v, -2, 2) for v in r] for r in Sp_show]).move_to(S)
        name2 = M("S′ = QKᵀ / √4", 22, SC).move_to(name)
        self.say("回到例子：d=4，每个分数除以 √4 = 2，得到 S′。",
                 Transform(S, Sp), Transform(name, name2))

        upper = [(i, j) for i in range(4) for j in range(4) if j > i]
        minf = {}
        for (i, j) in upper:
            minf[(i, j)] = cell("−∞", w, h, fill=tint(RED, 0.35), color=RED, size=20).move_to(S[i][j])
        name3 = M("S′ + mask", 22, SC).move_to(name)
        self.say("因果掩码：不许看后文，右上三角 j > i 全填 −∞。",
                 LaggedStart(*[FadeTransform(S[i][j], minf[(i, j)]) for (i, j) in upper], lag_ratio=0.15),
                 Transform(name, name3), run_time=1.6)

        A = VGroup()
        for i in range(4):
            r = VGroup()
            for j in range(4):
                if j > i:
                    r.add(cell("0", w, h, fill=PANEL, color=MUTED, size=19))
                else:
                    r.add(cell(num(A_show[i, j]), w, h, fill=heat(OC, A_show[i, j], 0, 1), size=19))
                r[-1].move_to(S[i][j])
            A.add(r)
        sums = VGroup(*[M("Σ=1", 20, OC).next_to(A[i], RIGHT, buff=0.2) for i in range(4)])
        name4 = M("A = softmax(S′ + mask)", 22, OC).move_to(name)
        olds = VGroup(*[S[i][j] for i in range(4) for j in range(4) if j <= i], *minf.values())
        self.say("按行 softmax：e^(−∞)=0，每行只分给自己和前文，和仍为 1。",
                 FadeOut(olds), FadeIn(A), Transform(name, name4), run_time=1.3)
        self.play_more(FadeIn(sums, shift=LEFT * 0.1), run_time=0.6)

        # why −∞ and not 0
        px = 3.85
        t1 = T("如果填 0 而不是 −∞：", 22, INK2)
        t2 = M("“我”行 = softmax(0.77, 0, 0, 0)", 19, INK)
        t3 = M("我 → 0.42    未来三个 → 0.58", 21, RED)
        why = VGroup(t1, t2, t3).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([px, 1.6, 0])
        hl = SurroundingRectangle(A[0], color=RED, buff=0.05, stroke_width=3)
        self.say("为什么不填 0？e^0 = 1，未来照样分走权重，“我”只剩 0.42。",
                 FadeIn(why, shift=LEFT * 0.2), Create(hl), run_time=1.2)

        n1 = T("整行都被遮住（左 padding 的 pad 行）：", 20, INK2)
        n2 = VGroup(*[cell("−∞", 0.62, 0.42, fill=tint(RED, 0.35), color=RED, size=17) for _ in range(4)]).arrange(RIGHT, buff=0.05)
        n3 = M("softmax → 0/0 = NaN", 22, RED)
        nan = VGroup(n1, n2, n3).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([px, -0.85, 0])
        self.say("pad 行整行全被遮住时，softmax 得 0/0，结果是 NaN。",
                 FadeIn(nan, shift=LEFT * 0.2), FadeOut(hl), run_time=1.2)

        fix = VGroup(M("masked_fill(~mask, finfo.min)", 18, VC), T("或把全遮住的行直接置 0", 20, VC)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        fix.next_to(nan, DOWN, buff=0.3, aligned_edge=LEFT)
        self.say("工程上用 dtype 最小值代替 −∞，或把这种行直接置 0。",
                 FadeIn(fix, shift=UP * 0.2))
        self.wipe()

    # ------------------------------------------------------------ 4. output = A·V
    def part_output(self):
        self.section("输出 = 概率加权的 V 行", "4")
        w, h = 0.82, 0.5
        V = grid(Vh, w, h, VC).move_to([-1.6, 0.3, 0])
        vl = VGroup(*[T("v" + t, 22, VC).next_to(V[i], LEFT, buff=0.2) for i, t in enumerate(TOK)])
        vname = M("V  [4, 4]", 20, VC).next_to(V, UP, buff=0.18)
        wrow = VGroup(*[cell(num(W[j]), 0.72, 0.42, fill=heat(OC, W[j], 0, 1), size=18) for j in range(4)]).arrange(RIGHT, buff=0.06)
        wlab = T("“苹果”这一行的权重", 20, OC)
        wtop = VGroup(wlab, wrow).arrange(RIGHT, buff=0.3).move_to([-1.6, 2.45, 0])
        self.say("“苹果”这一行的权重，要乘到 4 个 token 的 v 上。",
                 FadeIn(wtop), FadeIn(V), FadeIn(vl), FadeIn(vname), run_time=1.2)

        # weights fly next to the V rows
        wcol = VGroup(*[cell(num(W[j]) + "×", 0.9, h, fill=heat(OC, W[j], 0, 1), size=18).next_to(vl[j], LEFT, buff=0.15)
                        for j in range(4)])
        P = VGroup()
        for j in range(4):
            r = VGroup(*[cell(num(PARTS[j, c], 3), w, h, fill=tint(VC, 0.08 + 0.6 * W[j]), size=17,
                              color=INK if W[j] > 0.1 else MUTED) for c in range(4)]).arrange(RIGHT, buff=0.07)
            r.move_to([3.55, V[j].get_center()[1], 0])
            P.add(r)
        arrows_ = VGroup(*[arrow(V[j].get_right(), P[j].get_left(), color=INK2, buff=0.12) for j in range(4)])
        self.say("权重大的“爱”“吃”留下大半，“我”“苹果”几乎消失。",
                 *[TransformFromCopy(wrow[j], wcol[j]) for j in range(4)], run_time=1.0)
        self.play_more(*[GrowArrow(a) for a in arrows_], *[TransformFromCopy(V[j], P[j]) for j in range(4)], run_time=1.2)

        line = Line(P.get_corner(DL) + DOWN * 0.12, P.get_corner(DR) + DOWN * 0.12, color=INK2, stroke_width=2)
        O = VGroup(*[cell(num(O_row[c], 3), w, h, fill=tint(OC, 0.45), size=17) for c in range(4)]).arrange(RIGHT, buff=0.07)
        O.next_to(line, DOWN, buff=0.14)
        ol = T("o苹果 =", 22, OC).next_to(O, LEFT, buff=0.2)
        self.say("按列相加，得到“苹果”位置的输出，仍是 4 维。",
                 Create(line), *[TransformFromCopy(VGroup(*[P[j][c] for j in range(4)]), O[c]) for c in range(4)],
                 FadeIn(ol), run_time=1.4)

        formula = T("oᵢ = Σⱼ aᵢⱼ · vⱼ", 30, OC).move_to([-2.4, -1.6, 0])
        self.say("oᵢ = Σⱼ aᵢⱼvⱼ：权重非负、和为 1，输出是 V 行的加权平均。",
                 FadeIn(formula, shift=UP * 0.2))
        self.wipe()

    # ------------------------------------------------------------ 5. GQA
    def part_gqa(self):
        self.section("GQA：几个 Q 头共用一组 K/V", "5")
        qb = VGroup(*[box(1.2, 0.55, QC, label=f"Q 头{i + 1}", size=20) for i in range(8)]).arrange(RIGHT, buff=0.3)
        qb.move_to([0, 2.45, 0])
        kv = VGroup()
        for g in range(4):
            pair = VGroup(box(0.95, 0.55, KC, label=f"K{g + 1}", size=20), box(0.95, 0.55, VC, label=f"V{g + 1}", size=20)).arrange(RIGHT, buff=0.08)
            kv.add(pair)
        kv.arrange(RIGHT, buff=1.15).move_to([0, 0.9, 0])
        links = VGroup(*[Line(qb[i].get_bottom(), kv[i // 2].get_top(), color=OC, stroke_width=2.5) for i in range(8)])
        note = M("repeat_kv：算注意力前把 K、V 复制 2 份对齐 Q 头；缓存里只存 4 组", 18, INK2).move_to([0, 0.2, 0])
        self.say("MiniMind 8 个 Q 头只配 4 组 K/V：计算时 repeat_kv 复制对齐，缓存只存 4 组。",
                 FadeIn(qb), FadeIn(kv), run_time=1.0)
        self.play_more(LaggedStart(*[Create(l) for l in links], lag_ratio=0.1), FadeIn(note), run_time=1.0)

        rows = [("MHA  8 组 KV", 768.0, KC), ("GQA  4 组 KV（MiniMind）", 384.0, OC), ("MQA  1 组 KV", 96.0, VC)]
        bars = VGroup()
        for k_, (lab, mb, col) in enumerate(rows):
            y = -0.45 - k_ * 0.56
            t = T(lab, 20, INK).move_to([-6.5, y, 0], aligned_edge=LEFT)
            bw = mb / 768.0 * 6.2
            b = Rectangle(width=bw, height=0.42, stroke_width=0, fill_color=col, fill_opacity=0.8)
            b.move_to([-2.4 + bw / 2, y, 0])
            v = M(f"{mb:.0f} MB", 20, INK).next_to(b, RIGHT, buff=0.15)
            bars.add(VGroup(t, b, v))
        fx = M("KV cache = 2 × 8 层 × KV头数 × 96 × 32768 × 2 字节", 18, INK2).move_to([0, -2.17, 0])
        self.say("32K 上下文的 KV cache：768 → 384 MB，直接减半。",
                 *[FadeIn(b[0]) for b in bars], *[GrowFromEdge(b[1], LEFT) for b in bars], *[FadeIn(b[2]) for b in bars],
                 FadeIn(fx), run_time=1.4)
        self.say("面试点：GQA 省 KV cache 和带宽；Q 头没少，FLOPs 不变。",
                 Indicate(bars[1], color=OC, scale_factor=1.03))
        self.wipe()
