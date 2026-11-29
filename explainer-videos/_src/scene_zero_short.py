import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

# ---------------- numbers (paper / notebook 3.1: mixed-precision Adam, 1 GB = 1e9 B)
PSI = 7.5e9           # 7.5B parameters (ZeRO paper Figure 1 example)
N = 4                 # GPUs drawn on screen
GB = 1e9
P_GB = 2 * PSI / GB   # bf16 weights   15
G_GB = 2 * PSI / GB   # bf16 grads     15
O_GB = 12 * PSI / GB  # fp32 master + m + v   90


def zero_mem(psi, n, stage, K=12):
    if stage == 0: return (2 + 2 + K) * psi
    if stage == 1: return 4 * psi + K * psi / n
    if stage == 2: return 2 * psi + (2 + K) * psi / n
    return (2 + 2 + K) * psi / n


MEM4 = [zero_mem(PSI, 4, s) / GB for s in range(4)]     # 120, 52.5, 41.25, 30
MEM64 = [zero_mem(PSI, 64, s) / GB for s in range(4)]   # 120, 31.4, 16.6, 1.9
assert abs(MEM4[1] - 52.5) < 1e-9 and abs(MEM4[2] - 41.25) < 1e-9 and abs(MEM4[3] - 30) < 1e-9


def g(x):
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s


# ---------------- bar geometry
U = 0.035          # units per GB
BASE = -2.0
BW = 1.0
XS = [-5.3, -3.8, -2.3, -0.8]
TYPES = [("p", QC), ("g", KC), ("o", VC)]   # stacked bottom -> top
COL = dict(TYPES)


def rect_at(x, y0, gb, color, op=0.85, w=BW):
    h = max(gb * U, 0.02)
    r = Rectangle(width=w, height=h, stroke_color=BG, stroke_width=1.5, fill_color=color, fill_opacity=op)
    r.move_to([x, y0 + h / 2, 0])
    return r


def build_bar(x, amounts):
    """amounts: dict type->GB. returns dict type->Rectangle"""
    y = BASE
    out = {}
    for t, c in TYPES:
        out[t] = rect_at(x, y, amounts[t], c)
        y += amounts[t] * U
    return out


class ZeroVideo(Explainer):
    VIDEO_NAME = "zero"

    def construct(self):
        self.title_card("ZeRO：把每张卡的一整份切成 1/N",
                        "混合精度 Adam 每参数 16 字节，DDP 每卡一整份，ZeRO 逐级切开")
        self.sec_bytes()
        self.sec_stages()
        self.sec_comm()
        self.sec_zero3()
        self.sec_fsdp()
        self.end_card([
            "每参数 2 + 2 + 12 = 16 字节，DDP 每卡一整份",
            "ZeRO-1 切优化器状态，-2 再切梯度，-3 再切参数",
            "ZeRO-1/2 通信 2Ψ；ZeRO-3 反向再 gather，3Ψ",
            "FSDP = PyTorch 的 ZeRO-3；显存不够才 offload",
        ])

    # ------------------------------------------------------------ 1
    def sec_bytes(self):
        self.section("每个参数 16 字节", "1")
        sq = 0.52
        groups = [("bf16 参数", 2, QC), ("bf16 梯度", 2, KC), ("fp32 主权重", 4, VC),
                  ("Adam m", 4, VC), ("Adam v", 4, VC)]
        row = VGroup()
        tops = VGroup()
        bots = VGroup()
        gblocks = []
        for name, nbytes, c in groups:
            blk = VGroup(*[Square(sq, stroke_color=BG, stroke_width=2, fill_color=c, fill_opacity=0.85)
                           for _ in range(nbytes)]).arrange(RIGHT, buff=0.04)
            gblocks.append(blk)
            row.add(blk)
        row.arrange(RIGHT, buff=0.22).move_to([0, 0.9, 0])
        for (name, nbytes, c), blk in zip(groups, gblocks):
            tops.add(T(name, size=20, color=INK).next_to(blk, UP, buff=0.18))
            bots.add(M(f"{nbytes}B", size=20, color=INK2).next_to(blk, DOWN, buff=0.15))
        self.say("每个参数：bf16 权重、bf16 梯度，各 2 字节",
                 LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in gblocks[:2]], lag_ratio=0.3),
                 FadeIn(tops[:2]), FadeIn(bots[:2]), run_time=1.4)
        brace = Brace(VGroup(*gblocks[2:]), DOWN, color=VC, buff=0.55)
        btxt = T("优化器状态 K = 12 字节（全是 fp32）", size=20, color=VC).next_to(brace, DOWN, buff=0.12)
        self.say("Adam 再存 fp32 主权重、m、v，共 12 字节",
                 LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in gblocks[2:]], lag_ratio=0.3),
                 FadeIn(tops[2:]), FadeIn(bots[2:]), GrowFromCenter(brace), FadeIn(btxt), run_time=1.6)
        tot2 = T("2 + 2 + 12 = 16 字节 / 参数   →  16Ψ", size=26, color=OC).move_to([0, -1.3, 0])
        big = T(f"Ψ = 7.5B：  {g(P_GB)} + {g(G_GB)} + {g(O_GB)} = {g(MEM4[0])} GB", size=28, color=INK)
        big.move_to([0, -1.95, 0])
        self.say("合计 16Ψ；论文的 7.5B 模型就是 120 GB", FadeIn(tot2, shift=UP * 0.2), FadeIn(big, shift=UP * 0.2))
        self.wipe()

        # DDP bars
        self.bars = [build_bar(x, {"p": P_GB, "g": G_GB, "o": O_GB}) for x in XS]
        glab = VGroup(*[M(f"GPU{i}", size=20, color=INK2).move_to([x, BASE - 0.28, 0]) for i, x in enumerate(XS)])
        self.glab = glab
        self.toplab = VGroup(*[M(f"{g(MEM4[0])} GB", size=20, color=INK).next_to(self.bars[i]["o"], UP, buff=0.1)
                               for i in range(4)])
        y80 = BASE + 80 * U
        line80 = DashedLine([XS[0] - 0.7, y80, 0], [XS[-1] + 0.7, y80, 0], color=RED, stroke_width=3, dash_length=0.12)
        l80 = T("80 GB 上限", size=20, color=RED).next_to(line80, RIGHT, buff=0.12)
        self.line80 = VGroup(line80, l80)
        # legend (right)
        leg = VGroup()
        for (t, c), name in zip(TYPES, ["bf16 参数  2Ψ", "bf16 梯度  2Ψ", "优化器状态  12Ψ"]):
            sw = Square(0.3, fill_color=c, fill_opacity=0.85, stroke_width=0)
            leg.add(VGroup(sw, T(name, size=22, color=INK)).arrange(RIGHT, buff=0.2))
        leg.arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.9, 2.25, 0])
        self.leg = leg
        allbars = VGroup(*[VGroup(*b.values()) for b in self.bars])
        self.say("DDP 每卡都存一整份 120 GB，80 GB 卡放不下",
                 LaggedStart(*[GrowFromEdge(VGroup(*b.values()), DOWN) for b in self.bars], lag_ratio=0.15),
                 FadeIn(glab), FadeIn(self.toplab), FadeIn(leg), run_time=1.8)
        self.play_more(Create(line80), FadeIn(l80), run_time=0.8)
        note = T("N 份一模一样的优化器状态 = 冗余", size=24, color=OC).move_to([3.9, 0.2, 0])
        self.say("4 份一样的优化器状态：这就是冗余",
                 FadeIn(note), *[Indicate(b["o"], color=OC, scale_factor=1.04) for b in self.bars], run_time=1.6)
        self.note = note

    # ------------------------------------------------------------ 2
    def shard(self, t, new_amounts, label_pieces=False):
        """Cut type-t block on every GPU into 4 pieces, keep piece i on GPU i, rebuild bars."""
        pieces_all, keep, drop = [], [], []
        for i, b in enumerate(self.bars):
            r = b[t]
            h = r.height
            y0 = r.get_bottom()[1]
            ps = VGroup()
            for j in range(4):
                pr = Rectangle(width=BW, height=h / 4, stroke_color=BG, stroke_width=2,
                               fill_color=COL[t], fill_opacity=0.85)
                pr.move_to([XS[i], y0 + h / 8 + j * h / 4, 0])
                if label_pieces:
                    lab = M(str(j), size=18, color=BG).move_to(pr)
                    ps.add(VGroup(pr, lab))
                else:
                    ps.add(pr)
            pieces_all.append(ps)
            for j in range(4):
                (keep if j == i else drop).append(ps[j])
        # swap in pieces instantly
        for i, b in enumerate(self.bars):
            self.remove(b[t])
            self.add(pieces_all[i])
        return pieces_all, keep, drop

    def rebuild(self, pieces_all, t, amounts, stage):
        newbars = [build_bar(x, amounts) for x in XS]
        anims = []
        for i in range(4):
            for tt, _ in TYPES:
                if tt == t:
                    anims.append(ReplacementTransform(pieces_all[i][i], newbars[i][tt]))
                else:
                    anims.append(ReplacementTransform(self.bars[i][tt], newbars[i][tt]))
        newtop = VGroup(*[M(f"{g(MEM4[stage])} GB", size=20, color=INK).next_to(newbars[i]["o"], UP, buff=0.1)
                          for i in range(4)])
        anims.append(ReplacementTransform(self.toplab, newtop))
        self.bars = newbars
        self.toplab = newtop
        return anims

    def stage_panel(self, title, formula, nums):
        t = T(title, size=30, color=INK, weight=BOLD)
        f = M(formula, size=22, color=INK2)
        n = M(nums, size=22, color=OC)
        grp = VGroup(t, f, n).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.8, -0.2, 0])
        return grp

    def sec_stages(self):
        self.section("ZeRO-1 / 2 / 3：逐级切分", "2")
        p0 = self.stage_panel("DDP：不切", "2Ψ + 2Ψ + 12Ψ", f"= 15 + 15 + 90 = {g(MEM4[0])} GB")
        pieces, keep, drop = self.shard("o", None, label_pieces=True)
        self.say("Adam 逐元素更新：优化器状态切 4 段，各留一段",
                 FadeOut(self.note), FadeIn(p0),
                 *[p.animate.set_opacity(0.12) for p in drop],
                 *[Indicate(p, color=WHITE, scale_factor=1.06) for p in keep], run_time=1.4)
        p1 = self.stage_panel("ZeRO-1：切优化器状态", "2Ψ + 2Ψ + 12Ψ/N",
                              f"= 15 + 15 + 22.5 = {g(MEM4[1])} GB")
        self.say("ZeRO-1：每卡从 120 GB 降到 52.5 GB",
                 *[FadeOut(p) for p in drop],
                 *self.rebuild(pieces, "o", {"p": P_GB, "g": G_GB, "o": O_GB / N}, 1),
                 ReplacementTransform(p0, p1), run_time=1.6)

        pieces, keep, drop = self.shard("g", None)
        self.say("梯度同理，每卡只留自己那段：ZeRO-2，41.25 GB",
                 *[p.animate.set_opacity(0.12) for p in drop],
                 *[Indicate(p, color=WHITE, scale_factor=1.06) for p in keep], run_time=1.4)
        p2 = self.stage_panel("ZeRO-2：再切梯度", "2Ψ + (2+12)Ψ/N",
                              f"= 15 + 3.75 + 22.5 = {g(MEM4[2])} GB")
        self.play_more(*[FadeOut(p) for p in drop],
                 *self.rebuild(pieces, "g", {"p": P_GB, "g": G_GB / N, "o": O_GB / N}, 2),
                 ReplacementTransform(p1, p2), run_time=1.6)

        pieces, keep, drop = self.shard("p", None)
        self.say("参数平时也只存 1/N：ZeRO-3，30 GB，正好 1/4",
                 *[p.animate.set_opacity(0.12) for p in drop],
                 *[Indicate(p, color=WHITE, scale_factor=1.06) for p in keep], run_time=1.4)
        p3 = self.stage_panel("ZeRO-3：再切参数", "(2+2+12)Ψ/N = 16Ψ/N",
                              f"= 3.75 + 3.75 + 22.5 = {g(MEM4[3])} GB")
        self.play_more(*[FadeOut(p) for p in drop],
                 *self.rebuild(pieces, "p", {"p": P_GB / N, "g": G_GB / N, "o": O_GB / N}, 3),
                 ReplacementTransform(p2, p3), run_time=1.6)
        self.wipe()

        # table: N=4 vs N=64
        hdr = ["", "切分什么", "每卡显存公式", "N=4", "N=64"]
        rows = [["DDP", "不切", "16Ψ", g(MEM4[0]), g(MEM64[0])],
                ["ZeRO-1", "优化器状态", "4Ψ + 12Ψ/N", g(MEM4[1]), f"{MEM64[1]:.1f}"],
                ["ZeRO-2", "+ 梯度", "2Ψ + 14Ψ/N", g(MEM4[2]), f"{MEM64[2]:.1f}"],
                ["ZeRO-3", "+ 参数", "16Ψ/N", g(MEM4[3]), f"{MEM64[3]:.1f}"]]
        colx = [-5.2, -2.9, 0.4, 3.4, 5.3]
        ys = [2.1, 1.25, 0.45, -0.35, -1.15]
        tab = VGroup()
        for j, h in enumerate(hdr):
            tab.add(T(h, size=22, color=INK2).move_to([colx[j], ys[0], 0]))
        rowg = []
        for i, r in enumerate(rows):
            rg = VGroup()
            for j, v in enumerate(r):
                if j == 1:
                    mob = T(v, size=22, color=INK)
                elif j in (3, 4):
                    mob = M(v + " GB", size=22, color=OC if j == 4 else INK)
                else:
                    mob = M(v, size=22, color=[XC, QC, KC, VC][i] if j == 0 else INK)
                rg.add(mob.move_to([colx[j], ys[i + 1], 0]))
            rowg.append(rg)
        sep = Line([-6.2, 1.7, 0], [6.3, 1.7, 0], color=LINE, stroke_width=2)
        unit = T("Ψ = 7.5B，1 GB = 10⁹ 字节，只算模型状态（不含激活）", size=20, color=MUTED).move_to([0, -2.0, 0])
        hl = SurroundingRectangle(VGroup(*[r[4] for r in rowg]), color=OC, buff=0.15, corner_radius=0.1)
        self.say("64 卡时 120、31.4、16.6、1.9 GB，与论文一致",
                 FadeIn(tab), Create(sep), *[FadeIn(r) for r in rowg], FadeIn(unit), run_time=1.4)
        self.play_more(Create(hl), run_time=0.6)
        floor = T("N → ∞：ZeRO-1 → 4Ψ = 30 GB，ZeRO-2 → 2Ψ = 15 GB，ZeRO-3 → 0", size=22, color=OC).move_to([0, -1.95, 0])
        self.say("ZeRO-1/2 有地板：16 位参数每卡仍是整份",
                 Indicate(rowg[1][2], color=OC), Indicate(rowg[2][2], color=OC),
                 ReplacementTransform(unit, floor), run_time=1.2)
        self.wipe()

    # ------------------------------------------------------------ 3
    def sec_comm(self):
        self.section("通信：all-reduce = reduce-scatter + all-gather", "3")
        base = [[10 * r + k for k in range(4)] for r in range(4)]
        sums = [sum(base[r][k] for r in range(4)) for k in range(4)]   # 60 64 68 72
        assert sums == [60, 64, 68, 72]
        cw, ch = 0.6, 0.46
        rcol = [QC, KC, VC, PURPLE]
        m1 = matrix([[str(v) for v in row] for row in base], w=cw, h=ch, size=18,
                    fills=[[heat(rcol[r], 0.45)] * 4 for r in range(4)])
        m2 = matrix([[str(sums[k]) if k == r else "·" for k in range(4)] for r in range(4)], w=cw, h=ch, size=18,
                    fills=[[heat(OC, 0.7) if k == r else PANEL2 for k in range(4)] for r in range(4)])
        m3 = matrix([[str(s) for s in sums] for r in range(4)], w=cw, h=ch, size=18,
                    fills=[[heat(OC, 0.7)] * 4 for r in range(4)])
        Y = 0.35
        m1.move_to([-3.75, Y, 0]); m2.move_to([0.3, Y, 0]); m3.move_to([4.35, Y, 0])
        rl = VGroup(*[M(f"rank{r}", size=18, color=INK2).next_to(m1[r], LEFT, buff=0.15) for r in range(4)])
        t1 = T("每卡各有一份梯度", size=22, color=INK).next_to(m1, UP, buff=0.25)
        t2 = T("reduce-scatter 后", size=22, color=INK).next_to(m2, UP, buff=0.25)
        t3 = T("all-gather 后", size=22, color=INK).next_to(m3, UP, buff=0.25)
        a1 = arrow(m1.get_right(), m2.get_left(), color=OC)
        a2 = arrow(m2.get_right(), m3.get_left(), color=OC)
        c1 = M("≈Ψ", size=22, color=OC).next_to(a1, UP, buff=0.1)
        c2 = M("≈Ψ", size=22, color=OC).next_to(a2, UP, buff=0.1)
        self.say("reduce-scatter：rank i 只拿到第 i 段的和",
                 FadeIn(m1), FadeIn(rl), FadeIn(t1), GrowArrow(a1), FadeIn(c1), FadeIn(t2),
                 LaggedStart(*[FadeIn(m2[r]) for r in range(4)], lag_ratio=0.2), run_time=1.6)
        self.say("all-gather：各段发给所有人，人人拿到完整的和",
                 GrowArrow(a2), FadeIn(c2), FadeIn(t3),
                 LaggedStart(*[FadeIn(m3[r]) for r in range(4)], lag_ratio=0.2), run_time=1.6)
        eq = M("all-reduce = reduce-scatter + all-gather ≈ Ψ + Ψ = 2Ψ", size=22, color=INK).move_to([0, -1.55, 0])
        sub = T("每段各约 (N−1)/N·Ψ 个元素，DDP 每步就是这 2Ψ", size=20, color=INK2).move_to([0, -2.1, 0])
        self.say("两步各约 Ψ，合计 2Ψ，正是 DDP 的 all-reduce",
                 FadeIn(eq), FadeIn(sub))
        # ZeRO-1/2 interpretation
        t2b = T("RS 梯度 → 只更新自己这段", size=22, color=VC).move_to(t2)
        t3b = T("AG 新参数", size=22, color=VC).move_to(t3)
        eqb2 = T("ZeRO-1/2：RS 梯度 Ψ + AG 参数 Ψ = 2Ψ，和 DDP 一样", size=24, color=VC).move_to(eq)
        diag = VGroup(*[m2[r][r] for r in range(4)])
        self.say("ZeRO-1/2：RS 后只更新自己那段，再 AG 参数，仍是 2Ψ",
                 ReplacementTransform(t2, t2b), Indicate(diag, color=VC, scale_factor=1.15), run_time=1.4)
        self.play_more(ReplacementTransform(t3, t3b), ReplacementTransform(eq, eqb2), FadeOut(sub), run_time=0.8)
        self.wipe()

    # ------------------------------------------------------------ 4
    def sec_zero3(self):
        self.section("ZeRO-3：用前 gather，用完就扔", "4")
        bx = [-5.2, -3.4, -1.6, 0.2]
        rcol = [QC, KC, VC, PURPLE]
        boxes, slots_y = VGroup(), [1.55, 1.08, 0.61, 0.14]
        BWb, PW, PH = 1.55, 0.62, 0.38
        wx_off, gx_off = -0.36, 0.36

        def wpiece(j, i, grad=False):
            c = rcol[j]
            r = RoundedRectangle(corner_radius=0.05, width=PW, height=PH, stroke_color=c, stroke_width=2,
                                 fill_color=c, fill_opacity=0.35 if grad else 0.75)
            lab = M(("g" if grad else "W") + str(j), size=18, color=INK)
            lab.move_to(r)
            grp = VGroup(r, lab)
            grp.move_to([bx[i] + (gx_off if grad else wx_off), slots_y[j], 0])
            return grp

        glabs = VGroup()
        for i in range(4):
            b = RoundedRectangle(corner_radius=0.12, width=BWb, height=2.25, stroke_color=LINE, stroke_width=2,
                                 fill_color=PANEL, fill_opacity=0.6).move_to([bx[i], 0.85, 0])
            boxes.add(b)
            glabs.add(M(f"GPU{i}", size=20, color=INK2).next_to(b, DOWN, buff=0.12))
        colh = VGroup(*[VGroup(M("W", size=18, color=INK2).move_to([bx[i] + wx_off, 2.2, 0]),
                               T("grad", size=18, color=INK2).move_to([bx[i] + gx_off, 2.2, 0])) for i in range(4)])
        own = [wpiece(i, i) for i in range(4)]
        self.say("ZeRO-3：一层的 W 切 4 片，GPU i 平时只存 Wi",
                 FadeIn(boxes), FadeIn(glabs), FadeIn(colh), *[FadeIn(o) for o in own], run_time=1.2)

        # right panel counter
        px = 1.55
        hdrc = T("每步通信（这一层）", size=22, color=INK2).move_to([px, 2.25, 0], aligned_edge=LEFT)
        lines = [T("① 前向前 all-gather W：Ψ", size=22, color=INK),
                 T("② 反向前再 all-gather W：Ψ", size=22, color=INK),
                 T("③ reduce-scatter 梯度：Ψ", size=22, color=INK)]
        for k, l in enumerate(lines):
            l.move_to([px, 1.6 - 0.55 * k, 0], aligned_edge=LEFT)
        phase = T("", size=22)

        def set_phase(txt, color=OC):
            new = T(txt, size=22, color=color).move_to([-2.5, -1.75, 0])
            return new

        def gather_anims():
            copies, anims = [], []
            for i in range(4):
                for j in range(4):
                    if j == i:
                        continue
                    src = wpiece(j, j)
                    dst = wpiece(j, i)
                    copies.append(dst)
                    anims.append(TransformFromCopy(own[j], dst, path_arc=-0.6))
            return copies, anims

        ph1 = set_phase("前向：all-gather 拼出完整 W")
        copies, anims = gather_anims()
        self.say("前向到这层，先 all-gather 拼出完整的 W",
                 FadeIn(ph1), FadeIn(hdrc), *anims, FadeIn(lines[0]), run_time=1.8)
        fulls = [VGroup(*[own[i]] + [c for c in copies if abs(c.get_center()[0] - (bx[i] + wx_off)) < 0.01]) for i in range(4)]
        ph2 = set_phase("计算 y = x·Wᵀ（各卡用自己的数据）")
        self.say("用完整 W 算完前向，立刻释放别人的 3 片",
                 FadeTransform(ph1, ph2), *[Indicate(f, color=OC, scale_factor=1.05) for f in fulls], run_time=1.2)
        ph3 = set_phase("算完立刻释放，只留自己那片", color=INK2)
        self.play_more(FadeTransform(ph2, ph3), *[FadeOut(c) for c in copies], run_time=1.0)

        ph4 = set_phase("反向：算 g·W 还要完整 W → 再 gather 一次")
        copies2, anims2 = gather_anims()
        self.say("反向算 g·W 还要完整 W：再 gather 一次",
                 FadeTransform(ph3, ph4), *anims2, FadeIn(lines[1]), run_time=1.8)
        gpieces = [[wpiece(j, i, grad=True) for j in range(4)] for i in range(4)]
        ph5 = set_phase("每卡得到整层梯度 → reduce-scatter → 各留一片")
        self.say("整层梯度 reduce-scatter，GPU i 只留第 i 片",
                 FadeTransform(ph4, ph5), *[FadeIn(gp) for row in gpieces for gp in row],
                 FadeIn(lines[2]), run_time=1.4)
        keepg = [gpieces[i][i] for i in range(4)]
        dropg = [gpieces[i][j] for i in range(4) for j in range(4) if j != i]
        ph6 = set_phase("释放完整 W 和完整梯度", color=INK2)
        self.play_more(*[FadeOut(c) for c in copies2], *[FadeOut(d) for d in dropg],
                       *[x.animate.set_fill(opacity=0.8) for x in keepg], FadeTransform(ph5, ph6), run_time=1.2)
        tot = T("合计 3Ψ ＝ DDP 的 2Ψ × 1.5", size=26, color=OC, weight=BOLD).move_to([px, -0.3, 0], aligned_edge=LEFT)
        meas = VGroup(T("FSDP2 实测（单位：参数字节）", size=20, color=INK2),
                      T("前向后释放：AG 2.00 + RS 1.00 = 3.00", size=20, color=INK),
                      T("不释放：AG 1.00 + RS 1.00 = 2.00", size=20, color=INK)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.14).move_to([px, -1.35, 0], aligned_edge=LEFT)
        assert meas.get_right()[0] < 6.5, meas.get_right()
        self.say("三次各约 Ψ，共 3Ψ，比 DDP 多一半：1.5 倍",
                 FadeIn(tot, shift=UP * 0.2), FadeIn(meas), extra=1.0)
        self.wipe()

    # ------------------------------------------------------------ 5
    def sec_fsdp(self):
        self.section("FSDP 与 offload", "5")
        rows = [("FSDP FULL_SHARD", "＝", "ZeRO-3", VC), ("FSDP SHARD_GRAD_OP", "≈", "ZeRO-2", KC),
                ("FSDP NO_SHARD", "＝", "DDP", XC)]
        tab = VGroup()
        for k, (a, op, b, c) in enumerate(rows):
            ra = M(a, size=22, color=INK).move_to([-3.2, 2.2 - 0.55 * k, 0])
            ro = T(op, size=24, color=INK2).move_to([-0.6, 2.2 - 0.55 * k, 0])
            rb = M(b, size=22, color=c).move_to([0.5, 2.2 - 0.55 * k, 0])
            tab.add(VGroup(ra, ro, rb))
        one = T("一句话：FSDP 就是 PyTorch 原生的 ZeRO-3", size=26, color=OC, weight=BOLD).move_to([-1.3, 0.55, 0])
        self.say("FSDP 就是 PyTorch 原生的 ZeRO-3",
                 LaggedStart(*[FadeIn(r) for r in tab], lag_ratio=0.25), FadeIn(one), run_time=1.6)
        self.play_more(FadeOut(tab), one.animate.scale(0.85).move_to([0, 2.55, 0]), run_time=0.6)

        gpu = box(3.2, 2.2, color=QC, fill_opacity=0.12)
        gpu.move_to([-3.6, 0.35, 0])
        gpu_t = T("GPU", size=24, color=QC, weight=BOLD).next_to(gpu, UP, buff=0.1)
        gpu_c = VGroup(T("bf16 参数 2Ψ", size=22, color=INK), T("前向 / 反向", size=20, color=INK2)).arrange(
            DOWN, buff=0.15).move_to(gpu)
        cpu = box(3.6, 2.2, color=VC, fill_opacity=0.12)
        cpu.move_to([3.3, 0.35, 0])
        cpu_t = T("CPU 内存", size=24, color=VC, weight=BOLD).next_to(cpu, UP, buff=0.1)
        cpu_c = VGroup(T("fp32 主权重 + m + v", size=22, color=INK), T("12Ψ = 90 GB", size=22, color=OC),
                       T("CPU 上算 Adam", size=20, color=INK2)).arrange(DOWN, buff=0.15).move_to(cpu)
        a_dn = arrow(gpu.get_right() + UP * 0.45, cpu.get_left() + UP * 0.45, color=KC)
        a_up = arrow(cpu.get_left() + DOWN * 0.45, gpu.get_right() + DOWN * 0.45, color=QC)
        l_dn = T("梯度", size=20, color=KC).next_to(a_dn, UP, buff=0.08)
        l_up = T("新参数", size=20, color=QC).next_to(a_up, DOWN, buff=0.08)
        pcie = T("PCIe", size=20, color=INK2).move_to([(a_dn.get_center()[0]), 0.35, 0])
        self.say("Offload：主权重和 Adam 状态放到 CPU 上算",
                 FadeIn(gpu), FadeIn(gpu_t), FadeIn(gpu_c), FadeIn(cpu), FadeIn(cpu_t), FadeIn(cpu_c), run_time=1.4)
        self.play_more(GrowArrow(a_dn), FadeIn(l_dn), GrowArrow(a_up), FadeIn(l_up), FadeIn(pcie), run_time=1.0)
        when = VGroup(T("什么时候 offload？卡少、显存装不下、能接受变慢（如单卡微调）", size=22, color=INK),
                      T("卡够就加卡上 ZeRO-3；7B 在 8×80G 上常用 ZeRO-2（约 26 GB）", size=22, color=INK2)).arrange(
            DOWN, buff=0.2).move_to([0, -1.55, 0])
        self.say("PCIe 来回传很慢：卡少显存不够才 offload",
                 FadeIn(when[0]), run_time=1.0)
        self.say("卡够就加卡上 ZeRO-3；7B 在 8 卡上常用 ZeRO-2", FadeIn(when[1]), run_time=1.0)
