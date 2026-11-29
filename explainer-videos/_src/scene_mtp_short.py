import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

# Numbers: advanced-topics/03_MTP多token预测.ipynb (sections 2, 3.5, 3.6, 4) and anim mtp.js
SEQ = list("我爱吃苹果和梨。")                     # T + 1 = 8 tokens
assert len(SEQ) - 1 == 7 and (len(SEQ) - 1) + (len(SEQ) - 2) == 13
TOK = list("我爱吃苹果。")                         # alignment table: t1..t6, T = 5 positions
ACC_D0 = [0.872, 0.945, 0.821]                    # main-head accuracy on determined positions, D = 0
ACC_D1 = [0.774, 0.929, 0.792]                    # same, D = 1
MTP_ACC = [0.981, 0.940, 0.939]                   # MTP head, t+2 accuracy
assert round(sum(ACC_D0) / 3, 3) == 0.879   # D = 1 mean is 0.831 in the notebook (from unrounded per-seed values)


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


def frame_map(cx, cy, w, h, xr, yr):
    x0, y0 = cx - w / 2, cy - h / 2
    X = lambda v: x0 + (v - xr[0]) / (xr[1] - xr[0]) * w
    Y = lambda v: y0 + (v - yr[0]) / (yr[1] - yr[0]) * h
    return X, Y, (lambda a, b: np.array([X(a), Y(b), 0.0]))


def struck(label, color=RED, w=2.6, h=0.8, size=24):
    b = box(w, h, color=color, label=label, size=size, fill_opacity=0.1)
    s = Line(b.get_left() + RIGHT * 0.15, b.get_right() + LEFT * 0.15, color=color, stroke_width=4)
    return VGroup(b, s)


class MTPVideo(Explainer):
    def construct(self):
        self.title_card("MTP：一次多预测几个 token", "并行头 vs 顺序模块、对齐表、loss、推理时怎么用")

        # ================= 1. motivation
        self.section("为什么要多预测几个", "1")
        xs = [-5.075 + 1.45 * i for i in range(8)]
        toks = VGroup(*[cellb(c, XC, w=0.9, h=0.8).move_to([x, 0.6, 0]) for c, x in zip(SEQ, xs)])
        up = VGroup(*[CurvedArrow(toks[i].get_top() + UP * 0.05, toks[i + 1].get_top() + UP * 0.05, angle=-PI / 2,
                                  color=QC, stroke_width=3, tip_length=0.16) for i in range(7)])
        dn = VGroup(*[CurvedArrow(toks[i].get_bottom() + DOWN * 0.05, toks[i + 2].get_bottom() + DOWN * 0.05,
                                  angle=PI / 2.6, color=KC, stroke_width=3, tip_length=0.16) for i in range(6)])
        c1 = T("预测下一个：7 个目标", 28, QC).move_to([0, 2.45, 0])
        c2 = T("再猜后一个：+6 个，共 13 个目标", 28, KC).move_to([0, -1.55, 0])
        self.say("普通 LM 每个位置只预测下一个 token：8 个 token，7 个目标。",
                 LaggedStart(*[FadeIn(t) for t in toks], lag_ratio=0.08),
                 LaggedStart(*[Create(a) for a in up], lag_ratio=0.1), FadeIn(c1), run_time=2.2)
        self.say("MTP 让每个位置多猜一步：D = 1 时，目标从 7 个变成 13 个。",
                 LaggedStart(*[Create(a) for a in dn], lag_ratio=0.1), FadeIn(c2), run_time=2.0)
        c3 = T("每个位置的表示要同时为 t+1 和 t+2 负责", 26, OC).move_to([0, -2.3, 0])
        self.say("信号更密，也逼着表示提前为后面几步做规划。", FadeIn(c3, shift=UP * 0.2), run_time=1.0)
        self.wipe()

        # ================= 2. parallel heads vs sequential modules
        self.section("并行头 vs 顺序模块", "2")
        LX = -3.6
        lt = T("并行独立头", 28, INK, weight=BOLD).move_to([LX, 2.6, 0])
        trunk = box(3.4, 0.8, color=XC, label="主干（t₁…tᵢ）→ hᵢ", size=24).move_to([LX, -1.3, 0])
        hx = [LX - 1.7, LX, LX + 1.7]
        heads = VGroup(*[box(1.3, 0.75, color=QC, label=f"头 {k + 1}", size=24).move_to([x, 0.35, 0])
                         for k, x in enumerate(hx)])
        outs = VGroup(*[T(f"tᵢ₊{s}", 28, INK).move_to([x, 1.75, 0]) for s, x in zip("₁₂₃", hx)])
        ah = VGroup(*[arrow(trunk.get_top(), h.get_bottom(), color=INK2) for h in heads])
        ao = VGroup(*[arrow(h.get_top(), o.get_bottom(), color=INK2) for h, o in zip(heads, outs)])
        self.say("并行做法：一个隐状态接 n 个独立头，同时预测 t+1、t+2、t+3。",
                 FadeIn(lt), FadeIn(trunk), *[GrowArrow(a) for a in ah], FadeIn(heads), *[GrowArrow(a) for a in ao],
                 FadeIn(outs), run_time=1.8)
        bad = VGroup(SurroundingRectangle(VGroup(heads[1], outs[1]), color=RED, buff=0.12, corner_radius=0.1),
                     T("不知道 tᵢ₊₁ → 只能取平均", 26, RED).move_to([LX, -2.2, 0]))
        self.say("可第 2 个头不知道 t+1 是什么，只能对各种可能取平均。", Create(bad[0]), FadeIn(bad[1]), run_time=1.2)

        RX = 2.9
        rt = T("V3：顺序模块", 28, INK, weight=BOLD).move_to([RX + 0.3, 2.6, 0])
        ys = [-1.3, 0.2, 1.7]
        mods = VGroup(box(2.6, 0.8, color=XC, label="主模型（t₁…tᵢ）", size=24).move_to([RX, ys[0], 0]),
                      box(2.6, 0.8, color=KC, label="MTP 模块 1", size=24).move_to([RX, ys[1], 0]),
                      box(2.6, 0.8, color=KC, label="MTP 模块 2", size=24).move_to([RX, ys[2], 0]))
        hv = VGroup(*[arrow(mods[i].get_top(), mods[i + 1].get_bottom(), color=INK2) for i in range(2)])
        hl = VGroup(T("h⁰ᵢ", 24, INK).next_to(hv[0], LEFT, buff=0.12), T("h¹ᵢ", 24, INK).next_to(hv[1], LEFT, buff=0.12))
        embs = VGroup(T("Emb(tᵢ₊₁)", 24, VC).move_to([0.3, ys[1], 0]), T("Emb(tᵢ₊₂)", 24, VC).move_to([0.3, ys[2], 0]))
        ae = VGroup(*[arrow(e.get_right(), m.get_left(), color=VC) for e, m in zip(embs, mods[1:])])
        rout = VGroup(*[T(f"tᵢ₊{s}", 28, INK).move_to([5.6, y, 0]) for s, y in zip("₁₂₃", ys)])
        ar = VGroup(*[arrow(m.get_right(), o.get_left(), color=INK2) for m, o in zip(mods, rout)])
        self.say("V3 把模块串起来：第 k 个还吃进真实的 tᵢ₊ₖ，因果链完整。",
                 FadeIn(rt), FadeIn(mods), *[GrowArrow(a) for a in hv], FadeIn(hl), FadeIn(embs),
                 *[GrowArrow(a) for a in ae], *[GrowArrow(a) for a in ar], FadeIn(rout), run_time=2.0)
        cost = T("只能顺序算 · V3 只用 D = 1", 26, OC).move_to([RX + 0.3, -2.2, 0])
        self.say("代价是只能顺序算；V3 只用 D = 1，这点代价很小。", FadeIn(cost, shift=UP * 0.2),
                 mods[2].animate.set_opacity(0.35), run_time=1.2)
        self.wipe()

        # ================= 3. module k + alignment table
        self.section("V3 的 MTP 模块", "3")
        def box2(w, color, l1, l2, fo=0.18):
            r = box(w, 1.1, color=color, fill_opacity=fo)
            g = VGroup(T(l1, 24, INK), T(l2, 24, INK)).arrange(DOWN, buff=0.08).move_to(r)
            return VGroup(r, g)
        hin = box(2.3, 0.8, color=XC, label="hᵢ（上一深度）", size=24).move_to([-5.3, 0.9, 0])
        ein = box(2.3, 0.8, color=VC, label="Emb(tᵢ₊ₖ)", size=26).move_to([-5.3, -0.9, 0])
        n1 = box(1.75, 0.8, color=KC, label="RMSNorm", size=24).move_to([-2.725, 0.9, 0])
        n2 = box(1.75, 0.8, color=KC, label="RMSNorm", size=24).move_to([-2.725, -0.9, 0])
        cat = box2(1.0, INK2, "拼接", "2d", fo=0.1).move_to([-0.8, 0.0, 0])
        mk = box2(1.2, KC, "Mₖ", "2d→d").move_to([0.85, 0.0, 0])
        trm = box2(1.4, KC, "块", "TRMₖ").move_to([2.7, 0.0, 0])
        head = box(1.5, 1.1, color=VC, label="输出头", size=26).move_to([4.7, 0.0, 0])
        pred = T("预测 tᵢ₊ₖ₊₁", 28, INK).move_to([4.7, -1.5, 0])
        nxt = T("hᵏᵢ → 下一深度", 24, INK).move_to([2.7, 1.6, 0])
        A = lambda a, b, c=INK2: arrow(a, b, color=c, buff=0.06)
        a_list = [A(hin.get_right(), n1.get_left()), A(ein.get_right(), n2.get_left(), VC),
                  A(n1.get_right(), cat.get_left() + UP * 0.3), A(n2.get_right(), cat.get_left() + DOWN * 0.3)]
        b_list = [A(cat.get_right(), mk.get_left()), A(mk.get_right(), trm.get_left()),
                  A(trm.get_right(), head.get_left()), A(head.get_bottom(), pred.get_top(), VC),
                  A(trm.get_top(), nxt.get_bottom())]
        self.say("模块 k 在位置 i：上一深度的 hᵢ 和 Emb(tᵢ₊ₖ) 各过 RMSNorm 再拼接。",
                 FadeIn(hin), FadeIn(ein), FadeIn(n1), FadeIn(n2), *[GrowArrow(a) for a in a_list], FadeIn(cat),
                 run_time=1.8)
        self.say("Mₖ 把 2d 投回 d，过一个 Transformer 块，再经输出头预测 tᵢ₊ₖ₊₁。",
                 FadeIn(mk), FadeIn(trm), FadeIn(head), FadeIn(pred), FadeIn(nxt), *[GrowArrow(a) for a in b_list],
                 run_time=1.8)
        leg = VGroup(
            VGroup(Square(0.3, color=VC, fill_color=VC, fill_opacity=0.5), T("与主模型共享：Emb、输出头", 24, VC)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.3, color=KC, fill_color=KC, fill_opacity=0.5), T("每个深度自有：RMSNorm、Mₖ、块", 24, KC)).arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.7).move_to([0, -2.25, 0])
        self.say("Emb 和输出头与主模型共享；每个深度自有的只有 Mₖ、块和 norm。",
                 FadeIn(leg), Indicate(ein, color=VC), Indicate(head, color=VC), run_time=1.6)
        self.wipe()

        # alignment table: T = 5 positions, tokens t1..t6
        cx = [-1.5 + 1.0 * i for i in range(5)]
        LABX = -2.2
        def rlabel(s, y, c):
            t = T(s, 24, c)
            if t.width > 4.2:
                t.scale_to_fit_width(4.2)
            t.move_to([0, y, 0]); t.align_to([LABX, 0, 0], RIGHT)
            return t
        Y = [2.55, 1.75, 0.8, -0.15, -1.1]
        hdr = VGroup(rlabel("位置 i", Y[0], INK2), *[M(str(i + 1), 24, INK2).move_to([x, Y[0], 0]) for i, x in enumerate(cx)])
        inp = VGroup(rlabel("输入 tᵢ", Y[1], INK), *[cellb(TOK[i], XC).move_to([x, Y[1], 0]) for i, x in enumerate(cx)])
        def trow(lab, shift, y, col):
            cells = VGroup()
            for i, x in enumerate(cx):
                j = i + shift
                if j < len(TOK):
                    cells.add(cellb(TOK[j], col).move_to([x, y, 0]))
                else:
                    cells.add(cellb("—", MUTED, dashed=True, tcolor=INK2).move_to([x, y, 0]))
            n = sum(1 for i in range(5) if i + shift < len(TOK))
            cnt = T(f"{n} 个标签", 26, col).move_to([4.2, y, 0])
            return VGroup(rlabel(lab, y, col), cells, cnt), n
        main_r, n0 = trow("主模型 → tᵢ₊₁", 1, Y[2], QC)
        d1_r, n1_ = trow("深度 1：h⁰ᵢ + Emb(tᵢ₊₁) → tᵢ₊₂", 2, Y[3], KC)
        d2_r, n2_ = trow("深度 2：h¹ᵢ + Emb(tᵢ₊₂) → tᵢ₊₃", 3, Y[4], PURPLE)
        assert (n0, n1_, n2_) == (5, 4, 3)
        self.say("对齐表：主模型在位置 i 预测 tᵢ₊₁，5 个位置都有标签。",
                 FadeIn(hdr), FadeIn(inp), FadeIn(main_r[0]), LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in main_r[1]],
                                                                         lag_ratio=0.15), FadeIn(main_r[2]), run_time=1.8)
        self.say("深度 1：h⁰ᵢ 配 Emb(tᵢ₊₁) 预测 tᵢ₊₂，最后一格没标签，剩 4 格。",
                 FadeIn(d1_r[0]), LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in d1_r[1]], lag_ratio=0.15),
                 FadeIn(d1_r[2]), run_time=1.8)
        tk = T("深度 k：T − k 个", 26, INK).move_to([4.4, Y[0], 0])
        self.say("深度 2 再短一格：深度 k 只有 T − k 个位置算 loss。",
                 FadeIn(d2_r[0]), LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in d2_r[1]], lag_ratio=0.15),
                 FadeIn(d2_r[2]), FadeIn(tk), run_time=1.8)
        hls = VGroup(SurroundingRectangle(d1_r[1][0], color=OC, buff=0.08, corner_radius=0.08),
                     SurroundingRectangle(VGroup(inp[1], inp[2]), color=OC, buff=0.08, corner_radius=0.08),
                     SurroundingRectangle(main_r[1][1], color=OC, buff=0.08, corner_radius=0.08))
        why = T("深度 1 在位置 1 预测 t₃：看过 t₁、t₂，和主模型在位置 2 一样", 24, OC).move_to([0, -2.05, 0])
        self.say("预测 t₃ 时它见过 t₁、t₂，和主模型一样多，所以能当草稿。",
                 *[Create(h) for h in hls], FadeIn(why), run_time=1.4)
        self.wipe()

        # ================= 4. loss + toy result
        self.section("Loss 与玩具实验", "4")
        frm = T("L = L_main + λ/D · Σₖ Lₖ", 36, INK).move_to([0, 2.3, 0])
        X0, X1 = -4.5, 4.5
        tot = 14.8
        xm = X0 + (X1 - X0) * 10 / tot
        bar1 = Rectangle(width=xm - X0, height=0.7, stroke_color=OC, fill_color=OC, fill_opacity=0.35).move_to([(X0 + xm) / 2, 0.6, 0])
        bar2 = Rectangle(width=X1 - xm, height=0.7, stroke_color=CYAN, fill_color=CYAN, fill_opacity=0.35).move_to([(xm + X1) / 2, 0.6, 0])
        bl1 = T("前 10T token：λ = 0.3", 26, OC).next_to(bar1, DOWN, buff=0.25)
        bl2 = T("后 4.8T：λ = 0.1", 26, CYAN).next_to(bar2, DOWN, buff=0.25)
        dlab = T("V3：D = 1，训练 14.8T token", 26, INK).move_to([0, 1.45, 0])
        self.say("总 loss = L_main + λ/D · Σ Lₖ；V3 用 D = 1，λ 先 0.3 后 0.1。",
                 FadeIn(frm), FadeIn(dlab), FadeIn(bar1), FadeIn(bar2), FadeIn(bl1), FadeIn(bl2), run_time=1.6)
        self.play_more(FadeOut(VGroup(bar1, bar2, bl1, bl2, dlab)), frm.animate.scale(0.8).move_to([0, 2.65, 0]),
                       run_time=0.6)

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
        names = ["种子 1", "种子 2", "种子 3", "均值"]
        for g, ((a, b), nm) in enumerate(zip(vals, names)):
            for k, (v, col) in enumerate(((a, XC), (b, KC))):
                xc = g + 0.3 + 0.4 * k + 0.2
                r = Rectangle(width=(XB(0.36) - XB(0)), height=YB(v) - YB(0.6), stroke_width=0, fill_color=col,
                              fill_opacity=0.85).move_to([XB(xc), (YB(v) + YB(0.6)) / 2, 0])
                bars.add(r)
            bars.add(T(nm, 22, INK).move_to([XB(g + 0.5), YB(0.6) - 0.3, 0]))
        mv = VGroup(M("0.879", 22, XC).move_to([XB(3.4) - 0.12, YB(0.879) + 0.25, 0]),
                    M("0.831", 22, KC).move_to([XB(3.8) + 0.32, YB(0.831) + 0.25, 0]))
        lg = VGroup(VGroup(Square(0.28, color=XC, fill_color=XC, fill_opacity=0.85), T("只预测下一个", 22, XC)).arrange(RIGHT, buff=0.12),
                    VGroup(Square(0.28, color=KC, fill_color=KC, fill_opacity=0.85), T("加 MTP（D = 1）", 22, KC)).arrange(RIGHT, buff=0.12)
                    ).arrange(RIGHT, buff=0.4)
        bt = T("主头准确率", 24, INK); bt.move_to([0, 1.95, 0]).align_to([XB(0) - 0.6, 0, 0], LEFT)
        lg.next_to(bt, RIGHT, buff=0.5)
        self.say("玩具实验 3 个种子：加 MTP 后主头准确率 0.879 → 0.831，没帮上忙。",
                 FadeIn(axB), FadeIn(lg), FadeIn(bt), LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in bars], lag_ratio=0.05),
                 FadeIn(mv), run_time=2.0)

        XC2, YC2, PC2 = frame_map(4.85, -0.35, 3.3, 3.5, (0, 3), (0.6, 1.0))
        axC = yaxis(XC2, YC2, PC2, (0, 3))
        cb = VGroup()
        for i, v in enumerate(MTP_ACC):
            cb.add(Rectangle(width=0.55, height=YC2(v) - YC2(0.6), stroke_width=0, fill_color=VC, fill_opacity=0.85)
                   .move_to([XC2(i + 0.5), (YC2(v) + YC2(0.6)) / 2, 0]))
            cb.add(M(f"{v:.2f}", 22, VC).move_to([XC2(i + 0.5), YC2(v) + 0.22, 0]))
            cb.add(T(f"种子 {i + 1}", 22, INK).move_to([XC2(i + 0.5), YC2(0.6) - 0.3, 0]))
        ct = T("MTP 头预测 t+2", 24, VC).move_to([XC2(1.5), 1.95, 0])
        self.say("但 MTP 头自己预测 t+2 的准确率有 0.94～0.98，是个好草稿。",
                 FadeIn(axC), FadeIn(ct), LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in cb], lag_ratio=0.05), run_time=1.6)
        self.wipe()

        # ================= 5. inference
        self.section("推理：丢掉，或当草稿头", "5")
        p1 = T("方案一", 26, INK, weight=BOLD).move_to([-5.7, 2.35, 0])
        mm = box(2.0, 0.75, color=QC, label="主模型", size=24).move_to([-3.85, 2.35, 0])
        sx = struck("MTP 模块", w=2.3, h=0.75).move_to([-1.35, 2.35, 0])
        p1t = T("→ 照常逐个解码，成本不变", 26, INK).next_to(sx, RIGHT, buff=0.35)
        self.say("推理方案一：直接丢掉 MTP 模块，主模型照常工作，成本不变。",
                 FadeIn(p1), FadeIn(mm), FadeIn(sx), FadeIn(p1t), run_time=1.2)
        p2 = T("方案二：自投机解码", 26, OC, weight=BOLD).move_to([0, 1.25, 0])
        p2.align_to(p1, LEFT)
        txs = [-5.0, -4.0, -3.0, -1.9, -0.2]
        ctx = VGroup(*[cellb(c, XC).move_to([x, 0.3, 0]) for c, x in zip("我爱吃", txs[:3])])
        mtok = cellb("苹", QC).move_to([txs[3], 0.3, 0])
        dtok = cellb("果", OC, dashed=True).move_to([txs[4], 0.3, 0])
        ml = T("主模型出", 22, QC).next_to(mtok, DOWN, buff=0.15)
        dl = T("MTP 草稿", 22, OC).next_to(dtok, DOWN, buff=0.15)
        ver = T("下一次前向顺带检查「果」", 26, INK); ver.move_to([0, 0.3, 0]).align_to([0.75, 0, 0], LEFT)
        vA = arrow(dtok.get_right(), ver.get_left(), color=OC, buff=0.08)
        self.say("方案二：MTP 草拟下一个 token，主模型下一次前向顺带验证。",
                 FadeIn(p2), FadeIn(ctx), FadeIn(mtok), FadeIn(dtok), FadeIn(ml), FadeIn(dl), GrowArrow(vA), FadeIn(ver), run_time=1.6)
        acc = VGroup(box(5.8, 0.9, color=VC, fill_opacity=0.12),
                     T("接受：主模型也选「果」，出 2 个", 24, VC))
        acc[1].move_to(acc[0]); acc.move_to([-3.2, -1.25, 0])
        rej = VGroup(box(5.8, 0.9, color=RED, fill_opacity=0.12),
                     T("拒绝：主模型选了别的，只出 1 个", 24, RED))
        rej[1].move_to(rej[0]); rej.move_to([3.2, -1.25, 0])
        same = T("留下的都是主模型自己的 argmax，贪心输出不变", 24, INK).move_to([0, -2.15, 0])
        self.say("接受就一次出 2 个 token，拒绝出 1 个；贪心输出逐字不变。",
                 FadeIn(acc, shift=UP * 0.2), FadeIn(rej, shift=UP * 0.2), FadeIn(same), run_time=1.4)
        self.wipe()

        XE, YE, PE = frame_map(-2.7, 0.25, 5.6, 3.8, (0, 1), (1, 2))
        axE = VGroup(Line(PE(0, 1), PE(1, 1), color=INK2, stroke_width=2), Line(PE(0, 1), PE(0, 2), color=INK2, stroke_width=2))
        for v in (1.0, 1.5, 2.0):
            axE.add(DashedLine(PE(0, v), PE(1, v), color=LINE, stroke_width=1.5, dash_length=0.08))
            axE.add(M(f"{v:.1f}", 20, INK2).move_to([XE(0) - 0.38, YE(v), 0]))
        for v in (0, 0.5, 1.0):
            axE.add(M(f"{v:g}", 20, INK2).move_to([XE(v), YE(1) - 0.28, 0]))
        axE.add(T("接受率 p", 22, INK).move_to([XE(1) + 0.95, YE(1), 0]))
        ft = T("每次前向出 E = 1 + p 个 token", 26, INK).move_to([XE(0.5), YE(2) + 0.45, 0])
        line = Line(PE(0, 1), PE(1, 2), color=QC, stroke_width=5)
        band = Rectangle(width=XE(0.90) - XE(0.85), height=YE(2) - YE(1), stroke_width=0, fill_color=VC,
                         fill_opacity=0.35).move_to([(XE(0.85) + XE(0.90)) / 2, (YE(1) + YE(2)) / 2, 0])
        bl = T("V3：p = 85%～90%", 26, VC); bl.move_to([0, YE(1.88), 0]).align_to([XE(0.83), 0, 0], RIGHT)
        tps = T("实测 TPS × 1.8", 30, OC, weight=BOLD); tps.move_to([0, YE(1.15), 0]).align_to([XE(0.82), 0, 0], RIGHT)
        self.say("V3 实测第二个 token 接受率 85%～90%，解码 TPS 提升 1.8 倍。",
                 FadeIn(axE), FadeIn(ft), Create(line), FadeIn(band), FadeIn(bl), FadeIn(tps), run_time=1.8)

        SX = 4.6
        stack = VGroup(Rectangle(width=2.6, height=3.0, stroke_color=QC, stroke_width=2, fill_color=QC, fill_opacity=0.12)
                       .move_to([SX, -0.75, 0]))
        for k in range(1, 61):
            yk = -2.25 + 3.0 * k / 61
            stack.add(Line([SX - 1.3, yk, 0], [SX + 1.3, yk, 0], color=QC, stroke_width=0.8, stroke_opacity=0.5))
        sl = VGroup(T("主模型 61 层", 26, INK, weight=BOLD), T("671B", 26, QC)).arrange(DOWN, buff=0.12)
        sl_bg = BackgroundRectangle(sl, color=BG, fill_opacity=0.85, buff=0.12)
        VGroup(sl_bg, sl).move_to(stack[0])
        top = box(2.6, 0.55, color=OC, label="MTP 模块", size=24, fill_opacity=0.3).move_to([SX, 1.08, 0])
        tl = T("+1 层，独有约 11.5B", 26, OC).move_to([SX, 1.8, 0])
        if tl.get_right()[0] > 6.5:
            tl.shift(LEFT * (tl.get_right()[0] - 6.5))
        self.say("一个 MTP 模块独有约 11.5B 参数，相当于 61 层主模型再多一层。",
                 FadeIn(stack), FadeIn(sl_bg), FadeIn(sl), FadeIn(top, shift=DOWN * 0.2), FadeIn(tl), run_time=1.6)

        self.end_card([
            "顺序模块吃真实 tᵢ₊ₖ，因果链完整",
            "Emb、输出头共享；Mₖ 和块各深度自有",
            "深度 k 只剩 T − k 个位置参与 loss",
            "推理：丢掉，或当草稿头，TPS 1.8×",
        ])
