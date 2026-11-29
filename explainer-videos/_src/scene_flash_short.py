import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

# ---------------- online-softmax example: one query row, 8 scores in 2 blocks, v = one column of V
S_ROW = np.array([1.2, -0.5, 2.0, 0.3, 3.1, -1.0, 0.8, 2.4])
V_COL = np.array([0.5, -1.2, 0.9, 2.0, -0.3, 1.5, 0.7, -0.8])
B1, B2 = slice(0, 4), slice(4, 8)
M1 = S_ROW[B1].max()
E1 = np.exp(S_ROW[B1] - M1)
L1 = E1.sum()
O1 = E1 @ V_COL[B1]
M2 = max(M1, S_ROW[B2].max())
ALPHA = np.exp(M1 - M2)
E2 = np.exp(S_ROW[B2] - M2)
L2_BLK = E2.sum()
O2_BLK = E2 @ V_COL[B2]
L_FIN = ALPHA * L1 + L2_BLK
O_FIN = ALPHA * O1 + O2_BLK
ONLINE = O_FIN / L_FIN
P_FULL = np.exp(S_ROW - S_ROW.max()); P_FULL /= P_FULL.sum()
FULL = P_FULL @ V_COL
ERR = abs(ONLINE - FULL)
LSE = M2 + np.log(L_FIN)
P5 = np.exp(S_ROW[4] - LSE)
assert ERR < 1e-12 and abs(P5 - P_FULL[4]) < 1e-12
assert abs(round(P_FULL.round(3).sum(), 3) - 1.0) < 1e-9

# ---------------- HBM traffic, notebook 6.1 (bf16, d=128, Br=128, single head), N = 8192
NN, DD, BR = 8192, 128, 128
EAGER = (9 * NN ** 2 + 4 * NN * DD) * 2 / 2 ** 20
IDEAL = (4 * NN ** 2 + 4 * NN * DD) * 2 / 2 ** 20
FA_NC = (NN * DD + (NN / BR) * 2 * NN * DD + NN * DD) * 2 / 2 ** 20
FA_C = (NN * DD + (NN / BR) * (NN / 2 + BR / 2) * 2 * DD + NN * DD) * 2 / 2 ** 20
assert round(EAGER) == 1160 and round(IDEAL) == 520 and round(FA_NC) == 260 and round(FA_C) == 134


def f4(x):
    return f"{x:.4f}".replace("-", "−")


class FlashVideo(Explainer):
    VIDEO_NAME = "flash"

    def construct(self):
        self.title_card("FlashAttention：分块 + online softmax",
                        "不是少算，而是少搬：N×N 的 S、P 永远不落 HBM")
        self.sec_memory()
        self.sec_tiling()
        self.sec_online()
        self.sec_hbm()
        self.sec_backward()
        self.end_card([
            "慢在 HBM 读写而不是 FLOPs：S、P 不写回 HBM",
            "online softmax：维护 m、l、o，最大值变了就乘 e^(m旧−m新)",
            "反向只存每行 L = m + log l，按块重算 P",
            "FA2：最后才除 l、沿序列并行，约快 2 倍",
        ])

    # ------------------------------------------------------------ 1
    def sec_memory(self):
        self.section("慢在搬数据，不在算", "1")
        sram = box(3.3, 1.25, color=CYAN, fill_opacity=0.12).move_to([-4.6, 1.9, 0])
        sram_t = VGroup(T("SRAM（片上）", size=22, color=CYAN, weight=BOLD),
                        T("约 20 MB · 19 TB/s", size=20, color=INK2)).arrange(DOWN, buff=0.08)
        sram_t.next_to(sram, RIGHT, buff=0.2)
        hbm = box(12.8, 2.0, color=QC, fill_opacity=0.10).move_to([0, -1.35, 0])
        hbm_t = VGroup(T("HBM（显存）", size=22, color=QC, weight=BOLD),
                       T("80 GB · 1.5–2 TB/s", size=20, color=INK2)).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        hbm_t.move_to([-4.9, -1.35, 0])

        def strip(lab, c):
            r = Rectangle(width=0.32, height=1.2, stroke_color=c, stroke_width=2, fill_color=c, fill_opacity=0.5)
            t = M(lab, size=20, color=INK).next_to(r, UP, buff=0.06)
            return VGroup(r, t)

        Qs = strip("Q", QC).move_to([-2.9, -1.4, 0])
        Ks = strip("K", KC).move_to([-2.3, -1.4, 0])
        Vs = strip("V", VC).move_to([-1.7, -1.4, 0])

        def grid(c, n=5, sz=0.2):
            g = VGroup(*[Square(sz, stroke_color=BG, stroke_width=1, fill_color=c, fill_opacity=0.85)
                         for _ in range(n * n)]).arrange_in_grid(n, n, buff=0.02)
            return g

        self.say("GPU 两级存储：HBM 大而慢，SRAM 小但快约 10 倍",
                 FadeIn(sram), FadeIn(sram_t), FadeIn(hbm), FadeIn(hbm_t),
                 FadeIn(Qs), FadeIn(Ks), FadeIn(Vs), run_time=1.2)

        steps = VGroup(T("① S = QKᵀ/√d：写 S", size=22, color=INK),
                       T("② P = softmax(S)：读 S、写 P", size=22, color=INK),
                       T("③ O = PV：读 P", size=22, color=INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        steps.move_to([3.6, 1.95, 0])
        cnt_lab = T("N×N 矩阵进出 HBM：", size=22, color=INK2)
        cnt = M("0 次", size=24, color=OC)
        cnt_g = VGroup(cnt_lab, cnt).arrange(RIGHT, buff=0.15).move_to([3.4, 0.55, 0])

        def set_cnt(k):
            new = M(f"{k} 次", size=24, color=OC).move_to(cnt, aligned_edge=LEFT)
            return new

        slotS = [0.6, -1.3, 0]; slotP = [2.4, -1.3, 0]; slotO = [4.4, -1.3, 0]
        labS = M("S", size=20, color=SC).move_to([0.6, -0.55, 0])
        labP = M("P", size=20, color=SC).move_to([2.4, -0.55, 0])
        # step 1
        qc, kc = Qs[0].copy(), Ks[0].copy()
        Sg = grid(SC).move_to([-4.6, 1.9, 0]).scale(0.7)
        self.say("第 1 步：算 S = QKᵀ/√d，把 N×N 的 S 写回 HBM",
                 FadeIn(steps[0]), FadeIn(cnt_g),
                 qc.animate.scale(0.6).move_to([-5.6, 1.9, 0]), kc.animate.scale(0.6).move_to([-5.25, 1.9, 0]),
                 run_time=1.0)
        self.play_more(FadeIn(Sg, scale=0.5), run_time=0.5)
        Sfin = grid(SC).move_to(slotS)
        c1 = set_cnt(1)
        self.play_more(Transform(Sg, Sfin), FadeOut(qc), FadeOut(kc), FadeIn(labS),
                       Transform(cnt, c1), run_time=1.0)
        # step 2
        sup = Sg.copy()
        Pg = grid(SC).set_fill(PURPLE).move_to([-4.6, 1.9, 0]).scale(0.7)
        c2 = set_cnt(2)
        self.say("第 2 步：读回 S 做 softmax，再把 N×N 的 P 写回去",
                 FadeIn(steps[1]), sup.animate.scale(0.7).move_to([-4.6, 1.9, 0]), Transform(cnt, c2), run_time=1.0)
        Pfin = grid(PURPLE).move_to(slotP)
        labP.set_color(PURPLE)
        c3 = set_cnt(3)
        self.play_more(Transform(sup, Pg), run_time=0.4)
        self.play_more(Transform(sup, Pfin), FadeIn(labP), Transform(cnt, c3), run_time=0.9)
        # step 3
        pup = sup.copy()
        vc = Vs[0].copy()
        c4 = set_cnt(4)
        Og = Rectangle(width=0.32, height=1.2, stroke_color=OC, stroke_width=2, fill_color=OC, fill_opacity=0.5)
        Olab = M("O", size=20, color=OC)
        self.say("第 3 步：再读 P 算 O = PV。N² 的矩阵进出 HBM 共 4 次",
                 FadeIn(steps[2]), pup.animate.scale(0.7).move_to([-4.6, 1.9, 0]),
                 vc.animate.scale(0.6).move_to([-5.6, 1.9, 0]), Transform(cnt, c4), run_time=1.2)
        Og.move_to(slotO); Olab.next_to(Og, UP, buff=0.06)
        self.play_more(FadeOut(pup), FadeOut(vc), FadeIn(Og), FadeIn(Olab), run_time=0.6)
        big = VGroup(T("N = 8192：一个头的 S 就有 8192² ≈ 6700 万个元素", size=22, color=OC),
                     T("而 d 只有 64～128；softmax 是逐元素运算，算术强度极低", size=20, color=INK2)).arrange(
            DOWN, buff=0.12).move_to([2.6, 0.5, 0])
        self.say("N=8192：一个头的 S 就有 6700 万个元素",
                 FadeOut(cnt_g), FadeIn(big), run_time=1.0)
        self.wipe()

    # ------------------------------------------------------------ 2
    def sec_tiling(self):
        self.section("分块：S 只活在 SRAM 里", "2")
        nb, sz, gap = 8, 0.4, 0.05
        cur = 5
        cells = VGroup()
        for i in range(nb):
            for j in range(nb):
                c = PANEL2 if j <= i else "#2a2b36"
                cells.add(Square(sz, stroke_color=LINE, stroke_width=1, fill_color=c, fill_opacity=1))
        cells.arrange_in_grid(nb, nb, buff=gap).move_to([-3.4, 0.15, 0])

        def C(i, j):
            return cells[i * nb + j]

        qlab = T("Q 块 i ↓", size=20, color=QC).next_to(cells, LEFT, buff=0.2).align_to(cells, UP)
        klab = T("K/V 块 j →", size=20, color=KC).next_to(cells, UP, buff=0.15)
        sram = box(5.6, 2.4, color=CYAN, fill_opacity=0.10).move_to([3.45, 1.4, 0])
        sram_t = T("SRAM", size=22, color=CYAN, weight=BOLD).next_to(sram, UP, buff=0.08).align_to(sram, LEFT)

        def tile(lab, c, w=1.1):
            r = RoundedRectangle(corner_radius=0.06, width=w, height=0.55, stroke_color=c, stroke_width=2,
                                 fill_color=c, fill_opacity=0.3)
            return VGroup(r, M(lab, size=20, color=INK).move_to(r))

        tQ = tile("Qi", QC).move_to([1.4, 1.95, 0])
        tKV = tile("Kj,Vj", KC, 1.3).move_to([3.1, 1.95, 0])
        tS = tile("Sij", SC).move_to([4.9, 1.95, 0])
        tO = tile("Oi 累加", OC, 1.6)
        tO[1].become(T("Oi 累加", size=20, color=INK).move_to(tO[0]))
        tO.move_to([3.1, 0.85, 0])
        a1 = arrow(tKV.get_right(), tS.get_left(), color=INK2, buff=0.08)
        a2 = arrow(tS.get_bottom(), tO.get_right() + RIGHT * 0.0, color=INK2, buff=0.08)
        self.say("把 Q 切成行块、K/V 切成列块，每次只搬一小块进 SRAM",
                 FadeIn(cells), FadeIn(qlab), FadeIn(klab), FadeIn(sram), FadeIn(sram_t),
                 FadeIn(tQ), FadeIn(tKV), FadeIn(tS), FadeIn(tO), GrowArrow(a1), GrowArrow(a2), run_time=1.4)
        rowbox = SurroundingRectangle(VGroup(*[C(cur, j) for j in range(nb)]), color=QC, buff=0.04, stroke_width=3)
        self.say("固定 Q 块 i，依次扫过 K/V 块 j：小块 Sij 用完即弃",
                 Create(rowbox), run_time=0.6)
        for j in range(cur + 1):
            col = RED if j == cur else KC
            self.play_more(C(cur, j).animate.set_fill(col, opacity=0.9), Indicate(tS, color=SC, scale_factor=1.08),
                           run_time=0.45)
        skip = T("灰色：因果 mask，整块跳过", size=20, color=MUTED).next_to(cells, DOWN, buff=0.2)
        self.play_more(FadeIn(skip), run_time=0.5)
        mem = VGroup(T("N=1024、d=64、块 64×64：", size=20, color=INK2),
                     T("朴素：S + P = 2,097,152 个元素（8 MB）", size=22, color=INK),
                     T("分块：最大中间量 12,288 个元素（48 KB）", size=22, color=VC)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.45, -0.95, 0])
        self.say("N=1024 时，中间量从 8 MB 降到 48 KB，而且与 N 无关",
                 FadeIn(mem), run_time=1.0)
        q = T("难点：softmax 要整行的 max 和 sum，可一次只看到一小段", size=24, color=OC, weight=BOLD)
        q.move_to([0, -2.25, 0])
        self.say("难点：softmax 要整行的 max 和 sum",
                 FadeOut(skip), FadeIn(q, shift=UP * 0.2), run_time=1.0)
        self.wipe()

    # ------------------------------------------------------------ 3
    def sec_online(self):
        self.section("online softmax：一行数的例子", "3")
        w, h, g = 0.95, 0.5, 0.07
        X0 = -3.6

        def xs(k):
            return X0 + k * (w + g) + (0.4 if k >= 4 else 0)

        def row(vals, y, fills, nd=1, color=INK, size=20):
            out = VGroup()
            for k, v in enumerate(vals):
                txt = v if isinstance(v, str) else f"{v:.{nd}f}".replace("-", "−")
                out.add(cell(txt, w=w, h=h, fill=fills[k], color=color, size=size).move_to([xs(k), y, 0]))
            return out

        ys, yv, ye = 2.2, 1.55, 0.9
        srow = row(list(S_ROW), ys, [heat(SC, x, -1.0, 3.1) for x in S_ROW])
        vrow = row(list(V_COL), yv, [PANEL2] * 8)
        ls = M("s", size=22, color=SC).move_to([X0 - 0.95, ys, 0])
        lv = M("v", size=22, color=VC).move_to([X0 - 0.95, yv, 0])
        b1 = T("块 1", size=20, color=INK2).next_to(VGroup(*srow[:4]), UP, buff=0.12)
        b2 = T("块 2", size=20, color=INK2).next_to(VGroup(*srow[4:]), UP, buff=0.12)
        self.say("一个 query 的一行 8 个分数，分成两块；v 取 V 的一列",
                 FadeIn(srow), FadeIn(vrow), FadeIn(ls), FadeIn(lv), FadeIn(b1), FadeIn(b2), run_time=1.2)

        le = M("e^(s−m)", size=18, color=OC).move_to([X0 - 1.2, ye, 0])
        e1 = VGroup(*[cell(f4(x), w=w, h=h, fill=heat(OC, x, 0, 1.3), size=18).move_to([xs(k), ye, 0])
                      for k, x in enumerate(E1)])
        hl1 = SurroundingRectangle(VGroup(*srow[:4], *vrow[:4], *e1), color=QC, buff=0.08)
        PX = -5.4
        st1 = VGroup(T("块 1 后：", size=20, color=INK),
                     M(f"m = {M1:.1f}   l = Σe^(s−m) = {f4(L1)}   o = Σe^(s−m)·v = {f4(O1)}", size=20, color=INK)).arrange(RIGHT, buff=0.1)
        st1.move_to([PX, 0.15, 0], aligned_edge=LEFT)
        self.say(f"块 1：m = 2.0，l = {f4(L1)}，o = {f4(O1)}",
                 Create(hl1), FadeIn(le), FadeIn(e1), FadeIn(st1), run_time=1.4)

        hl2 = SurroundingRectangle(VGroup(*srow[4:], *vrow[4:]), color=KC, buff=0.08)
        mx = SurroundingRectangle(srow[4], color=RED, buff=0.05, stroke_width=4)
        st2 = T(f"块 2 最大值 3.1 > 2.0，m 更新为 {M2:.1f}", size=20, color=RED).move_to([PX, -0.4, 0], aligned_edge=LEFT)
        self.say("块 2 里出现 3.1，比旧最大值 2.0 大：m 涨到 3.1",
                 ReplacementTransform(hl1, hl2), Create(mx), FadeIn(st2), run_time=1.2)
        st3 = T(f"旧 l、o 以 m=2.0 为基准 → 先乘 α = e^(2.0−3.1) = {f4(ALPHA)}", size=20, color=OC)
        st3.move_to([PX, -0.95, 0], aligned_edge=LEFT)
        self.say(f"旧 l、o 按旧最大值算的，要乘 e^(2.0−3.1) = {f4(ALPHA)}",
                 FadeIn(st3), Indicate(st1, color=OC, scale_factor=1.03), run_time=1.2)
        e2 = VGroup(*[cell(f4(x), w=w, h=h, fill=heat(OC, x, 0, 1.3), size=18).move_to([xs(k + 4), ye, 0])
                      for k, x in enumerate(E2)])
        st4 = M(f"l = {f4(ALPHA)}×{f4(L1)} + {f4(L2_BLK)} = {f4(L_FIN)}", size=20, color=INK)
        st5 = M(f"o = {f4(ALPHA)}×{f4(O1)} + ({f4(O2_BLK)}) = {f4(O_FIN)}", size=20, color=INK)
        st4.move_to([PX, -1.5, 0], aligned_edge=LEFT)
        st5.move_to([PX, -2.05, 0], aligned_edge=LEFT)
        self.say(f"加上块 2：l = {f4(L_FIN)}，o = {f4(O_FIN)}",
                 FadeIn(e2), FadeIn(st4), FadeIn(st5), run_time=1.4)
        self.stash = dict(srow=srow, vrow=vrow, ls=ls, lv=lv, b1=b1, b2=b2, xs=xs, w=w, h=h, ye=ye, X0=X0)

        # compare with one-shot softmax
        old = VGroup(e1, e2, le, st1, st2, st3, st4, st5, hl2, mx)
        lp = M("p", size=22, color=SC).move_to([X0 - 0.95, ye, 0])
        prow = VGroup(*[cell(f"{x:.3f}", w=w, h=h, fill=heat(SC, x, 0, 0.5), size=18).move_to([xs(k), ye, 0])
                        for k, x in enumerate(P_FULL)])
        psum = T("Σp = 1.000", size=20, color=INK2).next_to(prow, RIGHT, buff=0.2)
        r1 = M(f"online: o / l = {f4(O_FIN)} / {f4(L_FIN)} = {ONLINE:.5f}".replace("-", "−"), size=22, color=VC)
        r2 = M(f"一次性：softmax(s)·v      = {FULL:.5f}".replace("-", "−"), size=22, color=VC)
        r2 = VGroup(T("一次性 softmax(s)·v", size=22, color=VC),
                    M(f"= {FULL:.5f}".replace("-", "−"), size=22, color=VC)).arrange(RIGHT, buff=0.2)
        r3 = T(f"两者之差 {ERR:.0e}（浮点舍入级）：精确注意力，不是近似", size=22, color=OC)
        res = VGroup(r1, r2, r3).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([PX, -0.9, 0], aligned_edge=LEFT)
        self.say(f"o / l = {ONLINE:.5f}，和一次性 softmax 结果一模一样".replace("-", "−"),
                 FadeOut(old), FadeIn(lp), FadeIn(prow), FadeIn(psum), FadeIn(r1), FadeIn(r2), run_time=1.4)
        self.play_more(FadeIn(r3), run_time=0.6)
        self.wait(1.2)
        self.caps[-1] = (self.caps[-1][0], self.renderer.time, self.caps[-1][2])
        self.p_ref = (prow, lp, psum)
        self.wipe()

    # ------------------------------------------------------------ 4
    def sec_hbm(self):
        self.section("HBM 读写：同样 N²，系数小很多", "4")
        f1 = T("标准实现：HBM 读写 Θ(Nd + N²)", size=26, color=INK).move_to([-2.9, 2.35, 0], aligned_edge=LEFT)
        f2 = T("FlashAttention：Θ(N²d²/M)，M = SRAM 大小", size=26, color=VC).move_to([-2.9, 1.75, 0], aligned_edge=LEFT)
        f3 = T("d = 64、M ≈ 100 KB（约 5 万个 bf16）→ d²/M ≈ 0.08", size=22, color=INK2)
        f3.move_to([-2.9, 1.2, 0], aligned_edge=LEFT)
        fs = VGroup(f1, f2, f3)
        fs.move_to([0, 1.75, 0])
        self.say("标准实现读写 Θ(N²)；FA 是 Θ(N²d²/M)，M 是 SRAM 大小",
                 FadeIn(f1), FadeIn(f2), run_time=1.0)
        self.play_more(FadeIn(f3), run_time=0.5)

        data = [("PyTorch 逐算子", EAGER, RED), ("理想三步实现", IDEAL, KC),
                ("FA 非因果", FA_NC, QC), ("FA 因果", FA_C, VC)]
        sc = 6.4 / EAGER
        x0 = -2.4
        bars = VGroup()
        ys = [0.35, -0.3, -0.95, -1.6]
        for (name, val, c), y in zip(data, ys):
            lab = T(name, size=20, color=INK).move_to([x0 - 0.2, y, 0], aligned_edge=RIGHT)
            r = Rectangle(width=val * sc, height=0.42, stroke_width=0, fill_color=c, fill_opacity=0.85)
            r.move_to([x0 + val * sc / 2, y, 0])
            v = M(f"{val:.0f} MB", size=20, color=INK).next_to(r, RIGHT, buff=0.12)
            bars.add(VGroup(lab, r, v))
        cap = T("N = 8192、d = 128、单头、bf16（第 6.1 节）", size=20, color=MUTED).move_to([2.6, -2.2, 0])
        self.say(f"N=8192：逐算子 {EAGER:.0f} MB，FA 只要 {FA_C:.0f} MB",
                 FadeOut(fs[2]), *[GrowFromEdge(b[1], LEFT) for b in bars], *[FadeIn(b[0]) for b in bars],
                 *[FadeIn(b[2]) for b in bars], FadeIn(cap), run_time=1.6)
        ratio = T(f"少 {EAGER / FA_C:.1f} 倍", size=26, color=VC, weight=BOLD).next_to(bars[3][2], RIGHT, buff=0.35)
        self.play_more(FadeIn(ratio, shift=LEFT * 0.2), run_time=0.6)
        line = T("FLOPs 仍是 O(N²d)，反向还多算一遍；快在少搬 HBM，显存 O(N²) → O(N)", size=22, color=OC)
        line.move_to([0, -2.2, 0])
        self.say("FLOPs 没少反而更多：快，是因为少搬 HBM",
                 FadeOut(cap), FadeIn(line), run_time=1.0)
        self.wipe()

    # ------------------------------------------------------------ 5
    def sec_backward(self):
        self.section("反向：不存 P，重算", "5")
        n = 7
        Pg = VGroup(*[Square(0.24, stroke_color=BG, stroke_width=1, fill_color=PURPLE, fill_opacity=0.8)
                      for _ in range(n * n)]).arrange_in_grid(n, n, buff=0.02).move_to([-4.7, 1.75, 0])
        Pl = VGroup(T("标准：存 N×N 的 P", size=22, color=INK),
                    T("N=512 时 1.6 MB，随 N² 涨", size=20, color=INK2)).arrange(DOWN, buff=0.08).next_to(Pg, DOWN, buff=0.18)
        self.say("训练时，标准实现要把 N×N 的 P 存下来给反向用",
                 FadeIn(Pg), FadeIn(Pl), run_time=1.0)
        Lc = VGroup(*[Square(0.24, stroke_color=BG, stroke_width=1, fill_color=OC, fill_opacity=0.85)
                      for _ in range(n)]).arrange(DOWN, buff=0.02).move_to([-1.2, 1.75, 0])
        Ll = VGroup(T("FA：存 O 和每行一个 L", size=22, color=INK),
                    T("L = m + log l，共 N 个数", size=20, color=INK2)).arrange(DOWN, buff=0.08)
        Ll.next_to(Lc, DOWN, buff=0.18)
        self.say("FlashAttention 只存 O 和每行一个数 L = m + log l",
                 FadeIn(Lc), FadeIn(Ll), run_time=1.0)
        ex = VGroup(M(f"L = 3.1 + log {f4(L_FIN)} = {f4(LSE)}", size=20, color=OC),
                    M(f"e^(3.1 − {f4(LSE)}) = {f4(P5)}", size=20, color=OC),
                    T("= 第 3 节里第 5 个概率 p（0.458）", size=20, color=OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        ex.move_to([1.3, 1.65, 0], aligned_edge=LEFT)
        assert ex.get_right()[0] < 6.5
        self.say(f"例子里 L = {f4(LSE)}，e^(3.1−L) 还原出 {f4(P5)}",
                 FadeIn(ex), run_time=1.0)
        rec = VGroup(T("反向按块重算：Pij = exp(Qi·Kjᵀ/√d − Li)", size=22, color=INK),
                     T("实测 dQ、dK、dV 与 autograd 误差 ≤ 2.5e-06；N=512 时只存 514 KB（标准 1.6 MB）", size=20, color=INK2)).arrange(
            DOWN, buff=0.15).move_to([0, -0.95, 0])
        self.say("反向用 Q、K 和 L 按块重算 P：多算一点，省下 N² 显存",
                 FadeIn(rec), run_time=1.0)
        fa2 = T("FA2 vs FA1：最后才除 l、沿序列长度并行、warp 分工更好 → 约快 2×", size=22, color=VC, weight=BOLD)
        fa2.move_to([0, -2.05, 0])
        self.say("FA2：最后才除 l、沿序列并行，约比 FA1 快 2 倍",
                 FadeIn(fa2), run_time=1.0)
