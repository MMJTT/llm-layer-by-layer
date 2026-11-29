import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import math
import numpy as np


# ---------------------------------------------------------------- numbers: TP on a tiny MLP (TP = 2)
def gelu(x):
    return 0.5 * x * (1 + math.erf(x / math.sqrt(2)))


X = np.array([1, 2, -1, 1])
W1 = np.array([[1, 0, 0, 1],
               [0, 0, 1, 0],
               [-1, 1, 1, -1],
               [0, 0, 0, 1]])
H = X @ W1                                           # [2, -1, 1, 3]
G = np.array([round(gelu(v), 2) for v in H])         # [1.95, -0.16, 0.84, 3.00]
W2 = np.array([[1, 0],
               [-1, 2],
               [1, 1],
               [0, -1]])
P0 = np.round(G[:2] @ W2[:2], 2)                     # GPU0 partial sum
P1 = np.round(G[2:] @ W2[2:], 2)                     # GPU1 partial sum
Y = np.round(G @ W2, 2)                              # unsplit result
assert list(H) == [2, -1, 1, 3]
assert np.allclose(P0 + P1, Y)
assert np.allclose(P0, [2.11, -0.32]) and np.allclose(P1, [0.84, -2.16]) and np.allclose(Y, [2.95, -2.48])
# row-split counter-example on column 0: GPU0 sees rows 0-1, GPU1 rows 2-3
A0 = int(X[:2] @ W1[:2, 0]); A1 = int(X[2:] @ W1[2:, 0])
assert (A0, A1) == (1, 1) and A0 + A1 == H[0]
assert f"{2 * gelu(1):.2f}" == "1.68" and f"{gelu(2):.2f}" == "1.95"


def n2(v):
    """2-decimal number with a real minus sign."""
    s = f"{v:.2f}"
    return s.replace("-", "−")


# ---------------------------------------------------------------- TP comm estimate (7B, TP=8, seq 4096, bf16)
MSG = 1 * 4096 * 4096 * 2                            # bytes per all-reduce = 32 MiB
N_AR = 4 * 32                                        # 2 fwd + 2 bwd per layer, 32 layers
PER_GPU = N_AR * 2 * 7 / 8 * MSG                     # ring all-reduce bytes sent per GPU
COMPUTE_MS = 6 * 6.7e9 * 4096 / 8 / (312e12 * 0.5) * 1e3
assert MSG == 32 * 2 ** 20 and N_AR == 128 and abs(PER_GPU / 1e9 - 7.5) < 0.05
LINKS = [("NVLink", 300e9), ("IB NDR", 50e9), ("IB HDR", 25e9)]
COMM_MS = [PER_GPU / bw * 1e3 for _, bw in LINKS]
assert [round(x) for x in COMM_MS] == [25, 150, 301] and round(COMPUTE_MS) == 132


# ---------------------------------------------------------------- pipeline schedule simulator (F = 1, B = 2)
def schedule_ops(kind, p, m):
    ops = []
    for d in range(p):
        if kind == "GPipe":
            o = [("F", i) for i in range(m)] + [("B", i) for i in reversed(range(m))]
        else:  # 1F1B
            warm = min(p - d - 1, m)
            o = [("F", i) for i in range(warm)]
            f, b = warm, 0
            while f < m:
                o += [("F", f), ("B", b)]; f += 1; b += 1
            o += [("B", i) for i in range(b, m)]
        ops.append(o)
    return ops


def simulate(kind, p, m, tf=1.0, tb=2.0):
    ops = schedule_ops(kind, p, m)
    done, t_dev, idx = {}, [0.0] * p, [0] * p
    timeline, live, peak = [[] for _ in range(p)], [0] * p, [0] * p
    remaining = sum(len(o) for o in ops)
    while remaining:
        prog = False
        for d in range(p):
            if idx[d] >= len(ops[d]):
                continue
            k, mb = ops[d][idx[d]]
            if k == "F":
                ready = d == 0 or ("F", mb, d - 1) in done
                dep = done.get(("F", mb, d - 1), 0.0)
            else:
                ready = ("F", mb, d) in done and (d == p - 1 or ("B", mb, d + 1) in done)
                dep = max(done.get(("F", mb, d), 0.0), done.get(("B", mb, d + 1), 0.0))
            if not ready:
                continue
            dur = tf if k == "F" else tb
            st = max(t_dev[d], dep)
            done[(k, mb, d)] = t_dev[d] = st + dur
            timeline[d].append((k, mb, st, dur)); idx[d] += 1; remaining -= 1; prog = True
            live[d] += 1 if k == "F" else -1
            peak[d] = max(peak[d], live[d])
        assert prog
    T = max(t_dev)
    return dict(timeline=timeline, total=T, bubble=1 - m * (tf + tb) / T, peak=peak)


PP = 4
RES = {m: simulate("GPipe", PP, m) for m in (1, 4, 8, 16)}
R1F1B = simulate("1F1B", PP, 8)
for m, r in RES.items():
    assert abs(r["bubble"] - (PP - 1) / (m + PP - 1)) < 1e-12
assert RES[8]["total"] == R1F1B["total"] == 33 and R1F1B["peak"] == [4, 3, 2, 1] and RES[8]["peak"] == [8] * 4


def pct(x):
    return f"{100 * x:.1f}%"


def live_at(res, d, t):
    """micro-batches whose activations GPU d holds at time t (+1 at F start, -1 at B end)."""
    n = 0
    for k, mb, st, dur in res["timeline"][d]:
        if k == "F" and st <= t:
            n += 1
        if k == "B" and st + dur <= t:
            n -= 1
    return n


# ---------------------------------------------------------------- timeline drawing
def timeline_mob(res, u, x0, ys, rowh=0.42, size=18):
    bgs, blocks = VGroup(), []
    W = res["total"] * u
    for d, y in enumerate(ys):
        bg = Rectangle(width=W, height=rowh, stroke_width=0, fill_color=RED, fill_opacity=0.22)
        bg.move_to([x0 + W / 2, y, 0])
        bgs.add(bg)
    for d, ev in enumerate(res["timeline"]):
        for k, mb, st, dur in ev:
            c = QC if k == "F" else KC
            r = Rectangle(width=dur * u - 0.03, height=rowh - 0.04, stroke_color=BG, stroke_width=1,
                          fill_color=c, fill_opacity=0.92)
            r.move_to([x0 + (st + dur / 2) * u, ys[d], 0])
            lab = M(str(mb), size=size, color=BG).move_to(r)
            blocks.append((st, VGroup(r, lab)))
    blocks.sort(key=lambda z: z[0])
    return bgs, VGroup(*[b for _, b in blocks])


def row_labels(ys, x=-5.85, size=22):
    return VGroup(*[M(f"GPU{d}", size=size, color=INK).move_to([x, y, 0]) for d, y in enumerate(ys)])


class TPPPVideo(Explainer):
    VIDEO_NAME = "tppp"

    def say(self, text, *anims, run_time=None, extra=0.0, hold=None):
        """Same as Explainer.say, but the caption swap keeps its own 0.3 s fade
        instead of being stretched to the full run_time of the drawing animations."""
        dur = reading_time(text) + extra if hold is None else hold
        new = self._cap_mob(text)
        t0 = self.renderer.time
        swap = [FadeIn(new, run_time=0.3)]
        if self.cap is not None:
            swap.append(FadeOut(self.cap, run_time=0.25))
        if anims:
            rt = run_time if run_time is not None else 1.2
            for an in anims:
                an.run_time = rt
            self.play(AnimationGroup(*swap, Wait(run_time=rt)), *anims)
        else:
            self.play(*swap, run_time=0.3)
        self.cap = new
        left = dur - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        self.caps.append((t0, self.renderer.time, text))

    def construct(self):
        self.title_card("张量并行与流水线并行",
                        "TP 切开一层里的矩阵，PP 把层分给不同的卡，3D 并行把它们拼起来")
        self.sec_mlp()
        self.sec_attn()
        self.sec_pipe()
        self.sec_1f1b()
        self.sec_3d()
        self.end_card([
            "MLP 先列后行：GeLU 逐元素，中间不通信",
            "每层前向 2 次、反向 2 次 all-reduce：TP 留在机内",
            "bubble = (p−1)/(m+p−1)，m 越大越小",
            "1F1B 与 GPipe bubble 相同，激活从 m 份降到 p 份",
        ])

    # ------------------------------------------------------------ 1
    def sec_mlp(self):
        self.section("MLP：先按列切，再按行切", "1")
        form = T("Y = GeLU(X·W1)·W2      两张卡：TP = 2", size=28, color=INK).move_to([0.6, 2.72, 0])
        Yc = 0.78
        DW = 0.95
        mx = matrix([[str(int(v)) for v in X]], size=20).move_to([-4.65, Yc, 0])
        colf = [[heat(QC, 0.55)] * 2 + [heat(KC, 0.55)] * 2 for _ in range(4)]
        mw = matrix([[str(int(v)) for v in row] for row in W1], size=20, fills=colf).move_to([-0.85, Yc, 0])
        mh = matrix([[str(int(v)) for v in H]], size=20,
                    fills=[[heat(QC, 0.55)] * 2 + [heat(KC, 0.55)] * 2]).move_to([3.35, Yc, 0])
        dot = T("·", size=36).move_to([-2.65, Yc, 0])
        eq = T("=", size=30).move_to([1.35, Yc, 0])
        lx = T("X", size=24, color=XC).next_to(mx, UP, buff=0.3)
        lw = T("W1", size=24, color=INK).next_to(mw, UP, buff=0.2)
        lh = T("h = X·W1", size=24, color=INK).next_to(mh, UP, buff=0.3)
        left = VGroup(*[row[:2] for row in mw]); right = VGroup(*[row[2:] for row in mw])
        cut = DashedLine([-0.85, Yc + 1.2, 0], [-0.85, Yc - 1.2, 0], color=INK, stroke_width=3, dash_length=0.1)
        g0 = T("GPU0", size=24, color=QC, weight=BOLD)
        g1 = T("GPU1", size=24, color=KC, weight=BOLD)
        g0.next_to(left, DOWN, buff=0.25).shift(LEFT * 0.2)
        g1.next_to(right, DOWN, buff=0.25).shift(RIGHT * 0.2)
        self.say("W1 按列切：左两列给 GPU0，右两列给 GPU1",
                 Succession(AnimationGroup(FadeIn(form), FadeIn(mx), FadeIn(lx), FadeIn(mw), FadeIn(lw), FadeIn(dot),
                                           run_time=1.0),
                            AnimationGroup(Create(cut), run_time=0.6),
                            AnimationGroup(left.animate.shift(LEFT * 0.2), right.animate.shift(RIGHT * 0.2), FadeOut(cut),
                                           FadeIn(g0), FadeIn(g1), run_time=0.9)), run_time=2.5)

        hl, hr = mh[0][:2], mh[0][2:]
        self.say("各卡用完整的 X 算出 h 的两列，不用通信",
                 Succession(AnimationGroup(FadeIn(eq), FadeIn(lh), TransformFromCopy(left, hl),
                                           TransformFromCopy(right, hr), run_time=1.4),
                            AnimationGroup(hl.animate.shift(LEFT * 0.12), hr.animate.shift(RIGHT * 0.12), run_time=0.4)),
                 run_time=1.8)

        mg = matrix([[n2(v) for v in G]], w=DW, size=20,
                    fills=[[heat(QC, 0.85)] * 2 + [heat(KC, 0.85)] * 2]).move_to([3.35, Yc - 1.35, 0])
        mg[0][:2].shift(LEFT * 0.12); mg[0][2:].shift(RIGHT * 0.12)
        ga = arrow(mh.get_bottom() + DOWN * 0.02, mg.get_top() + UP * 0.02, color=OC)
        gl = T("GeLU", size=22, color=OC).next_to(ga, RIGHT, buff=0.12)
        self.say("GeLU 逐元素，各卡在自己的列上直接算",
                 GrowArrow(ga), FadeIn(gl), TransformFromCopy(mh, mg), run_time=1.2)

        cx = VGroup(T("若 W1 按行切：h 的第 0 个数 = GPU0 的 1 + GPU1 的 1", size=22, color=INK),
                    T("GeLU(1) + GeLU(1) = 1.68   ≠   GeLU(2) = 1.95", size=24, color=RED)).arrange(
            DOWN, buff=0.16)
        cxb = SurroundingRectangle(cx, color=RED, buff=0.18, corner_radius=0.1, stroke_width=2)
        VGroup(cx, cxb).move_to([-2.3, -1.6, 0])
        self.say("若先按行切，h 只是部分和，进 GeLU 前就得通信",
                 FadeIn(cx), Create(cxb), run_time=1.2, extra=0.8)
        self.wipe()

        # ---- W2 by rows
        Y0, Y1 = 1.55, -0.35
        w2f = [[heat(QC, 0.55)] * 2] * 2 + [[heat(KC, 0.55)] * 2] * 2
        mw2 = matrix([[str(int(v)) for v in row] for row in W2], size=20, fills=w2f).move_to([-2.3, 0.6, 0])
        lw2 = T("W2", size=24, color=INK).next_to(mw2, UP, buff=0.2)
        top, bot = VGroup(*mw2[:2]), VGroup(*mw2[2:])
        ga0 = matrix([[n2(v) for v in G[:2]]], w=DW, size=20, fills=[[heat(QC, 0.85)] * 2]).move_to([-4.55, Y0, 0])
        ga1 = matrix([[n2(v) for v in G[2:]]], w=DW, size=20, fills=[[heat(KC, 0.85)] * 2]).move_to([-4.55, Y1, 0])
        d0 = T("·", size=36).move_to([-3.27, Y0, 0]); d1 = T("·", size=36).move_to([-3.27, Y1, 0])
        lg0 = M("GPU0", size=22, color=QC).move_to([-6.05, Y0, 0])
        lg1 = M("GPU1", size=22, color=KC).move_to([-6.05, Y1, 0])
        self.say("W2 按行切，正好接住按列切开的 h",
                 Succession(AnimationGroup(FadeIn(mw2), FadeIn(lw2), run_time=0.7),
                            AnimationGroup(FadeOut(lw2), top.animate.move_to([-2.3, Y0, 0]), bot.animate.move_to([-2.3, Y1, 0]),
                                           FadeIn(ga0), FadeIn(ga1), FadeIn(d0), FadeIn(d1), FadeIn(lg0), FadeIn(lg1),
                                           run_time=1.2)), run_time=1.9)
        e0 = T("=", size=30).move_to([-1.25, Y0, 0]); e1 = T("=", size=30).move_to([-1.25, Y1, 0])
        mp0 = matrix([[n2(v) for v in P0]], w=DW, size=20, fills=[[heat(QC, 0.85)] * 2]).move_to([0.1, Y0, 0])
        mp1 = matrix([[n2(v) for v in P1]], w=DW, size=20, fills=[[heat(KC, 0.85)] * 2]).move_to([0.1, Y1, 0])
        lp = T("部分和", size=22, color=INK).next_to(mp0, UP, buff=0.2)
        self.say("每张卡乘完，得到一个部分和",
                 FadeIn(e0), FadeIn(e1), FadeIn(mp0), FadeIn(mp1), FadeIn(lp), run_time=1.0)

        my = matrix([[n2(v) for v in Y]], w=DW, size=20, fills=[[heat(OC, 0.8)] * 2]).move_to([4.3, 0.6, 0])
        a0 = arrow(mp0.get_right(), my.get_left() + UP * 0.1, color=OC)
        a1 = arrow(mp1.get_right(), my.get_left() + DOWN * 0.1, color=OC)
        lar = T("all-reduce 求和", size=22, color=OC).next_to(my, UP, buff=0.35)
        sums = VGroup(M("2.11 + 0.84 = 2.95", size=22, color=INK),
                      M("−0.32 − 2.16 = −2.48", size=22, color=INK)).arrange(DOWN, buff=0.14, aligned_edge=RIGHT)
        sums.next_to(my, DOWN, buff=0.35)
        chk = T("不切直接算：[1.95  −0.16  0.84  3.00] · W2 = [2.95  −2.48]   一致", size=22, color=VC)
        chk.move_to([0, -1.55, 0])
        self.say("一次 all-reduce 相加，和不切时完全一样",
                 Succession(AnimationGroup(GrowArrow(a0), GrowArrow(a1), FadeIn(lar), FadeIn(my), FadeIn(sums), run_time=1.4),
                            FadeIn(chk, shift=UP * 0.15, run_time=0.6)), run_time=2.0)
        ans = T("先列后行：中间不通信，前向只要 1 次 all-reduce", size=26, color=OC, weight=BOLD).move_to([0, -2.25, 0])
        self.say("面试答法：先列后行，前向只要 1 次 all-reduce", FadeIn(ans, shift=UP * 0.15), run_time=0.8)
        self.wipe()

    # ------------------------------------------------------------ 2
    def sec_attn(self):
        self.section("注意力按头切；为什么 TP 不出机器", "2")
        xin = box(4.6, 0.6, color=XC, fill_opacity=0.15, label="X：每张卡都有完整的一份", size=22).move_to([0, 2.55, 0])
        pans = VGroup()
        for i, (c, xs) in enumerate([(QC, -3.2), (KC, 3.2)]):
            pnl = RoundedRectangle(corner_radius=0.15, width=5.4, height=2.4, stroke_color=c, stroke_width=2,
                                   fill_color=c, fill_opacity=0.07).move_to([xs, 0.45, 0])
            nm = T(f"GPU{i}", size=24, color=c, weight=BOLD).next_to(pnl, UP, buff=0.08).align_to(pnl, LEFT).shift(RIGHT * 0.15)
            hs = VGroup(box(1.2, 0.55, color=QC, label=f"Q 头 {2 * i}", size=22),
                        box(1.2, 0.55, color=QC, label=f"Q 头 {2 * i + 1}", size=22),
                        box(1.2, 0.55, color=VC, label=f"KV 头 {i}", size=22)).arrange(RIGHT, buff=0.2)
            hs.move_to([xs, 1.15, 0])
            l1 = T("q/k/v 按列切 = 分到自己的头", size=22, color=INK).move_to([xs, 0.35, 0])
            l2 = T("o_proj 按行切 → 部分和", size=22, color=INK).move_to([xs, -0.3, 0])
            pans.add(VGroup(pnl, nm, hs, l1, l2))
        outb = box(4.6, 0.6, color=OC, fill_opacity=0.18, label="all-reduce 求和 → 输出", size=22).move_to([0, -1.75, 0])
        ao = [arrow(pans[i][0].get_bottom(), outb.get_top(), color=OC) for i in range(2)]
        self.say("注意力按头切：q/k/v 列切就是分头，o_proj 行切",
                 Succession(AnimationGroup(FadeIn(xin), FadeIn(pans[0]), FadeIn(pans[1]), run_time=1.4),
                            AnimationGroup(*[GrowArrow(a) for a in ao], FadeIn(outb), run_time=0.8)), run_time=2.2)
        self.wipe()

        names = [("f", PURPLE), ("注意力", QC), ("g", OC), ("f", PURPLE), ("MLP", VC), ("g", OC)]
        flow = VGroup()
        for nme, c in names:
            w = 0.8 if len(nme) == 1 else 1.7
            flow.add(box(w, 0.7, color=c, fill_opacity=0.2, label=nme, size=24))
        flow.arrange(RIGHT, buff=0.42).move_to([0, 2.3, 0])
        fa = VGroup(*[arrow(flow[i].get_right(), flow[i + 1].get_left(), color=INK2, buff=0.05) for i in range(5)])
        lf = T("f：前向不动，反向 all-reduce", size=22, color=PURPLE).move_to([-3.1, 1.45, 0])
        lg = T("g：前向 all-reduce，反向不动", size=22, color=OC).move_to([3.1, 1.45, 0])
        cnt = T("每层：前向 2 次 + 反向 2 次 all-reduce", size=26, color=INK, weight=BOLD).move_to([0, 0.8, 0])
        self.say("每层两块，前向 2 次、反向 2 次 all-reduce",
                 FadeIn(flow), FadeIn(fa), FadeIn(lf), FadeIn(lg), FadeIn(cnt), run_time=1.2)

        x0, sc = -3.0, 7.6 / 301
        ys = [-0.4, -1.05, -1.7]
        bars, labs, vals = VGroup(), VGroup(), VGroup()
        for (nm, _), ms, y, c in zip(LINKS, COMM_MS, ys, [VC, KC, RED]):
            b = Rectangle(width=ms * sc, height=0.42, stroke_width=0, fill_color=c, fill_opacity=0.85)
            b.move_to([x0 + ms * sc / 2, y, 0])
            bars.add(b)
            labs.add(M(nm, size=22, color=INK).move_to([x0 - 1.1, y, 0]))
            vals.add(M(f"{ms:.0f} ms", size=22, color=c).next_to(b, RIGHT, buff=0.12))
        xc = x0 + COMPUTE_MS * sc
        cl = DashedLine([xc, -0.05, 0], [xc, -2.0, 0], color=INK, stroke_width=3, dash_length=0.1)
        clab = T(f"计算 {COMPUTE_MS:.0f} ms", size=22, color=INK).next_to(cl, UP, buff=0.06)
        self.say("7B、TP = 8：每个 micro-batch 每卡要发 7.5 GB",
                 FadeIn(labs), *[GrowFromEdge(b, LEFT) for b in bars], FadeIn(vals), run_time=1.4)
        self.say("NVLink 25 ms；跨机 IB 要 150～301 ms，比计算还长",
                 Create(cl), FadeIn(clab), Indicate(vals[1], color=KC), Indicate(vals[2], color=RED), run_time=1.2)
        rule = T("TP 卡在关键路径上 → TP 组放在一台机器内（≤ 8 卡）", size=26, color=OC, weight=BOLD).move_to([0, -2.32, 0])
        self.say("all-reduce 卡在关键路径上，TP 不出机器", FadeIn(rule, shift=UP * 0.15), run_time=0.8)
        self.wipe()

    # ------------------------------------------------------------ 3
    def sec_pipe(self):
        self.section("流水线并行：bubble 从哪来", "3")
        stg = VGroup()
        for i, (txt, c) in enumerate([("层 0–7", QC), ("层 8–15", KC), ("层 16–23", VC), ("层 24–31", PURPLE)]):
            stg.add(VGroup(box(2.1, 0.6, color=c, fill_opacity=0.2, label=txt, size=22),
                           M(f"GPU{i}", size=22, color=c)).arrange(DOWN, buff=0.1))
        stg.arrange(RIGHT, buff=0.75).move_to([0, 2.2, 0])
        sa = VGroup(*[arrow(stg[i][0].get_right(), stg[i + 1][0].get_left(), color=INK2, buff=0.06) for i in range(3)])
        self.say("PP 按层切：32 层分成 4 段，每张卡一段",
                 Succession(AnimationGroup(LaggedStart(*[FadeIn(s, shift=RIGHT * 0.2) for s in stg], lag_ratio=0.2),
                                           FadeIn(sa), run_time=1.4),
                            Wait(run_time=1.2),
                            AnimationGroup(stg.animate.scale(0.8).move_to([0, 2.45, 0]), FadeOut(sa), run_time=0.6)),
                 run_time=3.2)

        self.u, self.x0 = 0.33, -5.25
        self.ys = [1.25, 0.75, 0.25, -0.25]
        rl = row_labels(self.ys)
        leg = VGroup(
            VGroup(Square(0.3, fill_color=QC, fill_opacity=0.92, stroke_width=0), T("前向 = 1", size=22)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.3, fill_color=KC, fill_opacity=0.92, stroke_width=0), T("反向 = 2", size=22)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.3, fill_color=RED, fill_opacity=0.35, stroke_width=0), T("空等 = bubble", size=22)).arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.6).move_to([0, -0.95, 0])
        bg, blk = timeline_mob(RES[1], self.u, self.x0, self.ys)
        self.say("朴素做法：同一时刻只有一张卡在干活",
                 FadeIn(rl), FadeIn(bg), FadeIn(leg),
                 LaggedStart(*[FadeIn(b) for b in blk], lag_ratio=0.5), run_time=2.2)
        bl = T("m = 1：bubble = 3/4 = 75.0%", size=28, color=OC, weight=BOLD).move_to([0, -1.75, 0])
        self.say("红色是空等：每张卡 3/4 的时间都闲着", FadeIn(bl, shift=UP * 0.15),
                 *[Indicate(b, color=RED, scale_factor=1.02) for b in bg], run_time=1.2)

        for m, txt in [(4, "GPipe 切成 4 个 micro-batch，排队灌进去"),
                       (8, "切成 8 个：bubble 降到 27.3%")]:
            nbg, nblk = timeline_mob(RES[m], self.u, self.x0, self.ys)
            r = RES[m]
            nbl = T(f"m = {m}：bubble = 3/{m + 3} = {pct(r['bubble'])}", size=28, color=OC, weight=BOLD).move_to([0, -1.75, 0])
            self.say(txt, Succession(AnimationGroup(FadeOut(blk), ReplacementTransform(bg, nbg),
                                                    ReplacementTransform(bl, nbl), run_time=0.7),
                                     LaggedStart(*[FadeIn(b) for b in nblk], lag_ratio=0.08, run_time=1.4)),
                     run_time=2.1)
            bg, blk, bl = nbg, nblk, nbl
        f = T("bubble = (p−1) / (m+p−1)", size=28, color=INK, weight=BOLD)
        f2 = T(f"p = 4、m = 16：{pct(RES[16]['bubble'])}", size=24, color=INK)
        fg = VGroup(f, f2).arrange(RIGHT, buff=0.8).move_to([0, -2.35, 0])
        self.say("灌水、排水各占 p−1 格：m 越大占比越小",
                 bl.animate.shift(UP * 0.12), FadeIn(f), FadeIn(f2), run_time=1.0)
        self.wipe(keep=[bg, blk, rl])
        self.bg_gp, self.blk_gp, self.rl_gp = bg, blk, rl

    # ------------------------------------------------------------ 4
    def sec_1f1b(self):
        self.section("1F1B：bubble 不变，激活只存 p 份", "4")
        u, x0 = 0.31, -5.0
        ysA = [2.4, 2.0, 1.6, 1.2]
        ysB = [0.15, -0.25, -0.65, -1.05]
        rowh = 0.36
        bgA, blkA = timeline_mob(RES[8], u, x0, ysA, rowh=rowh)
        bgB, blkB = timeline_mob(R1F1B, u, x0, ysB, rowh=rowh)
        rlA = row_labels(ysA, x=-5.7, size=20)
        rlB = row_labels(ysB, x=-5.7, size=20)
        tA = T("GPipe：全部前向，再全部反向", size=22, color=INK).move_to([x0, 2.85, 0], aligned_edge=LEFT)
        tB = T("1F1B：热身几个前向，之后一前一后交替", size=22, color=INK).move_to([x0, 0.6, 0], aligned_edge=LEFT)
        self.say("1F1B：热身几个前向，之后一前一后交替",
                 ReplacementTransform(self.bg_gp, bgA), ReplacementTransform(self.blk_gp, blkA),
                 ReplacementTransform(self.rl_gp, rlA), FadeIn(tA), FadeIn(tB), FadeIn(rlB), FadeIn(bgB),
                 LaggedStart(*[FadeIn(b) for b in blkB], lag_ratio=0.06), run_time=2.0)
        tot = T("两者总时间都是 33，bubble 都是 27.3%", size=24, color=OC).move_to([0, -1.6, 0])
        self.say("总时间都是 33，bubble 一样是 27.3%", FadeIn(tot, shift=UP * 0.15), run_time=0.8)

        t = ValueTracker(0.0)
        cur = always_redraw(lambda: Line([x0 + t.get_value() * u, 2.65, 0], [x0 + t.get_value() * u, -1.3, 0],
                                         color=WHITE, stroke_width=3))

        def counter(res, y, c):
            return always_redraw(lambda: T(f"GPU0 在存激活：{live_at(res, 0, t.get_value() + 1e-9)}", size=22, color=c)
                                 .move_to([3.2, y, 0], aligned_edge=LEFT))
        cA = counter(RES[8], 2.85, QC)
        cB = counter(R1F1B, 0.6, VC)
        self.say("激活要等反向做完才释放：看 GPU0 存着几份",
                 Succession(AnimationGroup(FadeOut(tot), FadeIn(cur), FadeIn(cA), FadeIn(cB), run_time=0.5),
                            t.animate(rate_func=linear, run_time=4.5).set_value(33.0)), run_time=5.0)

        pkA = VGroup(*[M(str(v), size=22, color=QC).move_to([5.75, y, 0]) for v, y in zip(RES[8]["peak"], ysA)])
        pkB = VGroup(*[M(str(v), size=22, color=VC).move_to([5.75, y, 0]) for v, y in zip(R1F1B["peak"], ysB)])
        hA = T("峰值", size=22, color=INK).move_to([5.75, ysA[0] + 0.45, 0])
        hB = T("峰值", size=22, color=INK).move_to([5.75, ysB[0] + 0.45, 0])
        self.remove(cA, cB)
        fA = T("GPU0 在存激活：最多 8", size=22, color=QC).move_to([3.2, 2.85, 0], aligned_edge=LEFT)
        fB = T("GPU0 在存激活：最多 4", size=22, color=VC).move_to([3.2, 0.6, 0], aligned_edge=LEFT)
        for z in (fA, fB):
            if z.get_right()[0] > 5.25:
                z.shift(LEFT * (z.get_right()[0] - 5.25))
        self.add(fA, fB)
        self.say("GPipe 每卡存 8 份；1F1B 只存 4、3、2、1 份",
                 FadeOut(cur), FadeIn(hA), FadeIn(hB), FadeIn(pkA), FadeIn(pkB), run_time=1.0)
        line = T("峰值从 m 份降到 p 份，所以可以放心加大 m 压 bubble", size=24, color=OC, weight=BOLD).move_to([0, -1.85, 0])
        self.say("峰值与 m 无关，于是能放心加大 m 压 bubble", FadeIn(line, shift=UP * 0.15), run_time=0.8)
        self.wipe()

    # ------------------------------------------------------------ 5
    def sec_3d(self):
        self.section("3D 并行：每张卡一个坐标", "5")
        cw, gap = 1.3, 0.12
        nodes = VGroup()
        gpus = []
        for n in range(2):
            row = VGroup()
            for k in range(8):
                r = n * 8 + k
                sq = RoundedRectangle(corner_radius=0.08, width=cw, height=0.75, stroke_color=[QC, KC][n], stroke_width=2,
                                      fill_color=[QC, KC][n], fill_opacity=0.18)
                lab = M(str(r), size=24, color=INK).move_to(sq)
                row.add(VGroup(sq, lab))
            row.arrange(RIGHT, buff=gap)
            gpus.append(row)
            frame = SurroundingRectangle(row, color=LINE, buff=0.14, corner_radius=0.12, stroke_width=2)
            nodes.add(VGroup(frame, row))
        nodes.arrange(DOWN, buff=1.0).move_to([0.45, 1.0, 0])
        nl = VGroup(*[T(f"机器 {n}", size=22, color=[QC, KC][n]).next_to(nodes[n], LEFT, buff=0.15) for n in range(2)])
        tpb = [SurroundingRectangle(gpus[n], color=OC, buff=0.06, corner_radius=0.1, stroke_width=3) for n in range(2)]
        tpl = T("TP 组 = 一台机器内的 8 卡，走 NVLink", size=22, color=OC).next_to(nodes[0], UP, buff=0.12)
        pa = VGroup(*[arrow(gpus[0][k].get_bottom(), gpus[1][k].get_top(), color=VC, buff=0.2, sw=3) for k in range(8)])
        ppl = T("PP", size=24, color=VC, weight=BOLD).move_to(
            [nl[0].get_center()[0], (nodes[0].get_bottom()[1] + nodes[1].get_top()[1]) / 2, 0])
        self.say("16 卡：TP = 8 放在机内，PP = 2 跨两台机器",
                 Succession(AnimationGroup(FadeIn(nodes), FadeIn(nl), run_time=0.8),
                            AnimationGroup(*[Create(b) for b in tpb], FadeIn(tpl), run_time=0.8),
                            AnimationGroup(LaggedStart(*[GrowArrow(a) for a in pa], lag_ratio=0.08), FadeIn(ppl),
                                           run_time=1.2)), run_time=2.8)

        fml = M("rank = pp·(DP·TP) + dp·TP + tp", size=26, color=INK).move_to([0, -1.35, 0])
        ex = M("13 = 1·8 + 0·8 + 5   →   (pp, dp, tp) = (1, 0, 5)", size=24, color=OC).move_to([0, -2.0, 0])
        hl = SurroundingRectangle(gpus[1][5], color=WHITE, buff=0.06, stroke_width=4, corner_radius=0.08)
        self.say("编号时 TP 变化最快：rank 13 就是 (1, 0, 5)",
                 FadeIn(fml), FadeIn(ex), Create(hl), run_time=1.2)
        self.wipe()

        nb = VGroup()
        for pp in range(2):
            for dp in range(4):
                r0 = pp * 32 + dp * 8
                c = [QC, KC][pp]
                b = RoundedRectangle(corner_radius=0.12, width=2.55, height=1.05, stroke_color=c, stroke_width=2,
                                     fill_color=c, fill_opacity=0.15)
                t1 = M(f"rank {r0}–{r0 + 7}", size=22, color=INK)
                t2 = M(f"pp={pp}  dp={dp}", size=20, color=c)
                VGroup(t1, t2).arrange(DOWN, buff=0.1).move_to(b)
                nb.add(VGroup(b, t1, t2))
        top = VGroup(*nb[:4]).arrange(RIGHT, buff=0.35)
        bot = VGroup(*nb[4:]).arrange(RIGHT, buff=0.35)
        VGroup(top, bot).arrange(DOWN, buff=1.0).move_to([0.3, 0.68, 0])
        rowl = VGroup(T("PP 段 0", size=22, color=QC).next_to(top, LEFT, buff=0.18),
                      T("PP 段 1", size=22, color=KC).next_to(bot, LEFT, buff=0.18))
        ttl = T("64 卡 = TP 8 × PP 2 × DP 4，每个框是一台 8 卡机器", size=24, color=INK).move_to([0.3, 2.82, 0])
        self.say("整条流水线复制 4 份做 DP：一共 64 卡",
                 FadeIn(ttl), LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in nb], lag_ratio=0.08), FadeIn(rowl),
                 run_time=1.6)
        pps = VGroup(*[arrow(top[i].get_bottom(), bot[i].get_top(), color=VC, buff=0.08) for i in range(4)])
        dpb = SurroundingRectangle(top, color=OC, buff=0.1, corner_radius=0.12, stroke_width=3)
        lg = VGroup(T("框内：TP（NVLink）", size=22, color=INK),
                    T("竖箭头：PP 跨机 send/recv", size=22, color=VC),
                    T("横向一排：DP，每步同步梯度", size=22, color=OC)).arrange(RIGHT, buff=0.55).move_to([0, -1.35, 0])
        self.say("框内是 TP，竖着是 PP，横着一排是 DP",
                 LaggedStart(*[GrowArrow(a) for a in pps], lag_ratio=0.1), Create(dpb), FadeIn(lg), run_time=1.4)
        rule = T("面试答法：TP 放机内（≤ 8），PP 跨机，剩下的卡全给 DP", size=26, color=OC, weight=BOLD).move_to([0, -2.05, 0])
        self.say("配法：TP 放机内，PP 跨机，剩下的卡给 DP", FadeIn(rule, shift=UP * 0.15), run_time=0.8)
