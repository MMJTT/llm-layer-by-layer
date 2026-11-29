import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

# ---- real numbers -------------------------------------------------------------
# advanced-topics/_src/anim/pages/moe.js (seed 20261128): 5 tokens, d=6, 8 experts, top-2
TOK = ["小", "猫", "爱", "吃", "鱼"]
X_CAT = [0.12, 1.75, 0.47, -0.75, 1.08, 0.3]
Z_CAT = [-0.328, 2.359, 0.717, 1.277, -0.859, 0.995, -1.439, 0.446]          # x · W_g
SM_CAT = [0.033, 0.484, 0.094, 0.164, 0.019, 0.124, 0.011, 0.071]            # softmax (sums to 1.000)
IDX = [[2, 7], [1, 3], [2, 4], [1, 5], [1, 5]]                                # 0-based top-2 per token
GS = [[0.501, 0.499], [0.747, 0.253], [0.563, 0.437], [0.762, 0.238], [0.866, 0.134]]   # softmax top-2 renormalised
CNT5 = [0, 3, 2, 1, 1, 2, 0, 1]
# a 64-token batch from the same page (128 slots, mean 16 per expert)
LH = {0: [8, 42, 23, 17, 9, 16, 3, 10], 5: [10, 33, 17, 17, 15, 17, 5, 14], 10: [11, 27, 16, 18, 15, 18, 7, 16],
      20: [16, 18, 17, 16, 17, 15, 14, 15], 30: [16, 17, 17, 16, 16, 14, 16, 16]}
BH = {0: [0, 0, 0, 0, 0, 0, 0, 0], 5: [0.05, -0.05, -0.03, -0.03, 0.04, -0.01, 0.05, 0.05],
      10: [0.10, -0.10, -0.05, -0.03, 0.04, -0.03, 0.10, 0.04], 20: [0.13, -0.20, -0.07, -0.05, 0.04, -0.04, 0.20, 0.02],
      30: [0.13, -0.22, -0.07, -0.06, 0.02, -0.05, 0.22, 0.03]}
F_STR = ["0.063", "0.328", "0.180", "0.133", "0.070", "0.125", "0.023", "0.078"]   # slots / 128
P_I = [0.076, 0.312, 0.136, 0.134, 0.083, 0.113, 0.046, 0.101]                    # mean softmax prob
FP_STR = ["0.005", "0.102", "0.024", "0.018", "0.006", "0.014", "0.001", "0.008"]  # sum 0.178
GRAD = [-0.048, 0.274, 0.016, -0.024, -0.065, -0.047, -0.047, -0.058]
# advanced-topics/01_MoE混合专家.ipynb, toy experiment (seed 0), load / mean per expert
LOAD0 = [0.73, 0.02, 1.45, 1.85, 0.78, 0.41, 1.23, 1.52]
LOADE = [0.456, 0.352, 1.152, 1.040, 1.872, 0.568, 1.288, 1.280]


def ebox(label, w=1.15, h=0.65, color=QC, fo=0.12, size=22):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    return VGroup(r, M(label, size).move_to(r))


def s2(v, nd=3):
    return f"{v:+.{nd}f}".replace("-", "−") if v < 0 else f"{v:.{nd}f}"


class MoEVideo(Explainer):
    def construct(self):
        self.title_card("MoE：路由、Top-K 与负载均衡", "参数变多、每个 token 的算力不变：代价是要管住路由")

        # ============ 1. router
        self.section("路由器：打分 → Top-2 → 加权求和", "1")
        xs8 = [-3.6 + 1.2 * i for i in range(8)]
        xl = T("x（猫）", 22, INK2).move_to([-5.5, 2.4, 0])
        xcells = VGroup(*[cell(f"{v:.2f}", w=0.8, h=0.48, size=18) for v in X_CAT]).arrange(RIGHT, buff=0.08)
        xcells.next_to(xl, RIGHT, buff=0.45)
        wg = M("× W_g [6×8]", 22, QC).next_to(xcells, RIGHT, buff=0.4)
        elab = VGroup(*[M(f"E{i + 1}", 20, INK2).move_to([x, 1.75, 0]) for i, x in enumerate(xs8)])
        zl = T("logit", 22, INK2).move_to([-5.5, 1.2, 0])
        zc = VGroup(*[cell(f"{v:.3f}".replace("-", "−"), w=1.0, h=0.5, size=18).move_to([x, 1.2, 0]) for v, x in zip(Z_CAT, xs8)])
        self.say("「猫」乘门控矩阵 W_g，得到 8 个专家的打分 logit。",
                 FadeIn(xl), FadeIn(xcells), FadeIn(wg), FadeIn(elab), FadeIn(zl),
                 LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in zc], lag_ratio=0.08), run_time=1.6)
        pl = T("softmax", 22, INK2).move_to([-5.5, 0.35, 0])
        pc = VGroup(*[cell(f"{v:.3f}", w=1.0, h=0.5, size=18, fill=heat(SC, v, 0, 0.5)).move_to([x, 0.35, 0])
                      for v, x in zip(SM_CAT, xs8)])
        top = VGroup(SurroundingRectangle(pc[1], color=OC, buff=0.05), SurroundingRectangle(pc[3], color=OC, buff=0.05))
        self.say("softmax 后和为 1：专家 2 最高 0.484，专家 4 次之 0.164。",
                 FadeIn(pl), *[TransformFromCopy(a, b) for a, b in zip(zc, pc)], run_time=1.4)
        self.play_more(Create(top), run_time=0.6)
        gl = T("Top-2 归一化", 22, INK2).move_to([-5.5, -0.5, 0])
        gc = VGroup()
        for i, x in enumerate(xs8):
            if i == 1:
                gc.add(cell("0.747", w=1.0, h=0.5, size=18, fill=heat(OC, 0.8)).move_to([x, -0.5, 0]))
            elif i == 3:
                gc.add(cell("0.253", w=1.0, h=0.5, size=18, fill=heat(OC, 0.4)).move_to([x, -0.5, 0]))
            else:
                gc.add(cell("—", w=1.0, h=0.5, size=18, color=MUTED, opacity=0.4).move_to([x, -0.5, 0]))
        calc = M("0.484 / (0.484 + 0.164) = 0.747      0.164 / 0.648 = 0.253", 22, OC).move_to([0.2, -1.35, 0])
        self.say("只留 Top-2 再归一化：0.747 和 0.253。",
                 FadeIn(gl), FadeIn(gc), FadeIn(calc), *[pc[i].animate.set_opacity(0.35) for i in [0, 2, 4, 5, 6, 7]])
        self.wipe()

        # flow: 5 tokens -> 8 experts
        ex = [-5.25 + 1.5 * i for i in range(8)]
        experts = VGroup(*[ebox(f"E{i + 1}").move_to([x, 2.0, 0]) for i, x in enumerate(ex)])
        tx5 = [-4.0, -2.0, 0.0, 2.0, 4.0]
        toks = VGroup(*[box(1.0, 0.7, color=XC, label=t, size=26).move_to([x, -1.0, 0]) for t, x in zip(TOK, tx5)])
        cat_lines = VGroup()
        for j, w in zip(IDX[1], GS[1]):
            cat_lines.add(Line(toks[1].get_top(), experts[j].get_bottom(), color=OC, stroke_width=2 + 5 * w))
        wl = VGroup(M("0.747", 22, OC).move_to(cat_lines[0].get_center() + LEFT * 0.75),
                    M("0.253", 22, OC).move_to(cat_lines[1].get_center() + RIGHT * 0.55))
        yform = T("y（猫）= 0.747 · FFN₂(x) + 0.253 · FFN₄(x)", 24, INK).move_to([0, -2.05, 0])
        self.say("输出是两个专家的加权和，另外 6 个完全不算。",
                 FadeIn(experts), FadeIn(toks), Create(cat_lines), FadeIn(wl), FadeIn(yform),
                 *[experts[i].animate.set_opacity(0.3) for i in [0, 2, 4, 5, 6, 7]], run_time=1.6)
        cols = [QC, OC, VC, SC, CYAN]
        lines = VGroup()
        for t in range(5):
            if t == 1:
                continue
            for j, w in zip(IDX[t], GS[t]):
                lines.add(Line(toks[t].get_top(), experts[j].get_bottom(), color=cols[t], stroke_width=2 + 5 * w))
        cnts = VGroup(*[M(f"×{c}", 22, RED if c == 3 else (MUTED if c == 0 else INK)).move_to([x, 2.6, 0]) for c, x in zip(CNT5, ex)])
        picks = VGroup(*[M(f"E{IDX[t][0] + 1} {GS[t][0]:.2f}", 18, INK2).move_to([tx5[t], -1.62, 0]) for t in range(5)])
        picks2 = VGroup(*[M(f"E{IDX[t][1] + 1} {GS[t][1]:.2f}", 18, INK2).move_to([tx5[t], -1.95, 0]) for t in range(5)])
        self.say("5 个 token 一起路由：专家 2 被选 3 次，专家 1、7 没人选。",
                 FadeOut(wl), FadeOut(yform), cat_lines.animate.set_color(cols[1]), Create(lines),
                 *[e.animate.set_opacity(1) for e in experts], FadeIn(cnts), FadeIn(picks), FadeIn(picks2), run_time=1.6)
        self.wipe()

        # ============ 2. total vs active
        self.section("总参数涨，单 token 算力不涨", "2")
        big = VGroup(*[ebox(f"E{i + 1}", w=1.2, h=1.0, color=(OC if i in (1, 3) else QC),
                            fo=(0.55 if i in (1, 3) else 0.08)).move_to([-5.25 + 1.5 * i, 1.4, 0]) for i in range(8)])
        tl = T("总参数 = 8 × 一个 FFN", 26, QC).move_to([-3.0, 0.1, 0])
        tr = T("每个 token 只算 2 × FFN", 26, OC).move_to([3.0, 0.1, 0])
        meas = T("notebook 实测：专家 1 → 16 个（top-1），参数 ×16，前向耗时 12.3 → 16.5 ms", 20, INK2).move_to([0, -1.0, 0])
        self.say("8 选 2：参数是 8 个 FFN，每个 token 只算 2 个。",
                 LaggedStart(*[FadeIn(b, shift=DOWN * 0.2) for b in big], lag_ratio=0.08), FadeIn(tl), FadeIn(tr), FadeIn(meas), run_time=1.6)
        self.wipe()

        # DeepSeek-V3 grid
        rng = np.random.default_rng(7)
        lit = set(rng.choice(256, 8, replace=False).tolist())
        grid = VGroup()
        for k in range(256):
            r, c = divmod(k, 16)
            sq = Square(0.17, stroke_width=0, fill_color=(OC if k in lit else QC), fill_opacity=(0.95 if k in lit else 0.28))
            sq.move_to([-6.0 + c * 0.2, 1.55 - r * 0.2, 0])
            grid.add(sq)
        shared = Square(0.34, stroke_width=0, fill_color=VC, fill_opacity=0.95).move_to([-6.0 + 0.07, 2.25, 0])
        shl = T("共享专家（所有 token 都走）", 18, VC).next_to(shared, RIGHT, buff=0.15)
        gcap = T("256 路由，每 token 选 8 个", 20, INK2).move_to([-4.5, -1.75, 0])
        self.say("DeepSeek-V3 每层 1 个共享 + 256 个路由专家，每 token 选 8 个。",
                 FadeIn(grid, lag_ratio=0.002), FadeIn(shared), FadeIn(shl), FadeIn(gcap), run_time=1.6)
        x0, wtot = -2.3, 8.6
        sc = wtot / 671.0
        t1 = T("总参数 671.0B", 22, INK).move_to([x0, 1.95, 0], aligned_edge=LEFT)

        def seg(xa, w, y, col, lab=None, size=18, h=0.5, op=0.85):
            r = Rectangle(width=w, height=h, stroke_color=BG, stroke_width=1.5, fill_color=col, fill_opacity=op)
            r.move_to([xa + w / 2, y, 0])
            if lab:
                return VGroup(r, T(lab, size, BG).move_to(r))
            return VGroup(r)

        tb = VGroup(seg(x0, 653.9 * sc, 1.45, QC, "路由专家 653.9B（97.4%）"),
                    seg(x0 + 653.9 * sc, 11.4 * sc, 1.45, KC), seg(x0 + 665.3 * sc, 5.7 * sc, 1.45, XC))
        tbn = VGroup(T("注意力 11.4B", 18, KC), T("其他 5.7B", 18, XC)).arrange(RIGHT, buff=0.3)
        tbn.move_to([x0 + wtot, 0.98, 0], aligned_edge=RIGHT)
        t2 = T("每 token 激活 37.55B（论文 37B）", 22, INK).move_to([x0, 0.35, 0], aligned_edge=LEFT)
        ab = seg(x0, 37.55 * sc, -0.1, OC, h=0.4)
        za = 8.6 / 37.55
        zb = VGroup(seg(x0, 11.41 * za, -1.05, KC, "注意力 11.41"), seg(x0 + 11.41 * za, 22.99 * za, -1.05, OC, "共享 + 8 个路由专家 22.99"),
                    seg(x0 + 34.40 * za, 3.15 * za, -1.05, XC, "3.15"))
        conn = VGroup(DashedLine(ab.get_corner(DL), zb.get_corner(UL), color=MUTED, stroke_width=1.5),
                      DashedLine(ab.get_corner(DR), zb.get_corner(UR), color=MUTED, stroke_width=1.5))
        mem = T("推理：FP8 权重 671 GB 要全部放进显存；算力只和 37B 稠密模型相当", 20, INK2).move_to([2.0, -1.95, 0])
        self.say("总参 671B，每 token 只算约 37.6B；显存按 671B 算。",
                 FadeIn(t1), GrowFromEdge(tb, LEFT), FadeIn(tbn), FadeIn(t2), GrowFromEdge(ab, LEFT),
                 Create(conn), FadeIn(zb), FadeIn(mem), run_time=1.8)
        self.wipe()

        # ============ 3. imbalance
        self.section("负载不均衡：富者愈富", "3")
        bx = [-5.0 + 1.0 * i for i in range(8)]
        base, bs = -1.5, 1.5
        ttl3 = T("每个专家的负载 / 平均（notebook 玩具实验，8 专家 top-2）", 20, INK2).move_to([-1.5, 2.3, 0])
        axis = Line([-5.6, base, 0], [2.6, base, 0], color=LINE, stroke_width=2)
        meanl = DashedLine([-5.6, base + bs, 0], [2.6, base + bs, 0], color=MUTED, stroke_width=2)
        meant = T("平均 = 1", 18, INK2).next_to(meanl, RIGHT, buff=0.1)
        lbl = VGroup(*[M(f"E{i + 1}", 20, INK2).move_to([x, base - 0.3, 0]) for i, x in enumerate(bx)])

        def bars_for(vals):
            g, v = VGroup(), VGroup()
            for val, x in zip(vals, bx):
                h = max(val * bs, 0.03)
                col = RED if val > 1.5 else (OC if val > 1.0 else QC)
                b = Rectangle(width=0.62, height=h, stroke_width=0, fill_color=col, fill_opacity=0.85).move_to([x, base + h / 2, 0])
                g.add(b)
                v.add(M(f"{val:.2f}", 18, INK).next_to(b, UP, buff=0.08))
            return g, v

        b0, v0 = bars_for(LOAD0)
        self.say("训练前就不均：专家 4 是平均的 1.85 倍，专家 2 只有 0.02。",
                 FadeIn(ttl3), Create(axis), Create(meanl), FadeIn(meant), FadeIn(lbl),
                 LaggedStart(*[GrowFromEdge(b, DOWN) for b in b0], lag_ratio=0.08), FadeIn(v0), run_time=1.6)
        cyc = VGroup(T("多分到 token", 22, OC), T("训练得更多、更好", 22, OC), T("路由器更爱选它", 22, OC)).arrange(DOWN, buff=0.75)
        cyc.move_to([4.6, 0.35, 0])
        carr = VGroup(arrow(cyc[0].get_bottom(), cyc[1].get_top(), color=OC), arrow(cyc[1].get_bottom(), cyc[2].get_top(), color=OC),
                      CurvedArrow(cyc[2].get_right() + RIGHT * 0.1, cyc[0].get_right() + RIGHT * 0.1, angle=TAU / 3, color=OC, stroke_width=3))
        b1, v1 = bars_for(LOADE)
        self.say("只训任务 loss 会富者愈富：600 步后最忙的专家仍是 1.87 倍。",
                 FadeIn(cyc), Create(carr), Transform(b0, b1), Transform(v0, v1), run_time=1.6)
        self.wipe()

        # expert parallel lanes
        lanes = VGroup()
        ys = [2.05 - 0.5 * i for i in range(8)]
        cs = -4.1
        unit = 1.9
        xmax = cs + max(LOADE) * unit
        hdr = VGroup(T("all-to-all 分发", 18, CYAN).move_to([-4.6, 2.5, 0]), T("各卡算自己的专家", 18, INK2).move_to([-2.3, 2.5, 0]),
                     T("all-to-all 收回", 18, CYAN).move_to([xmax + 0.55, 2.5, 0]))
        comps, waits = VGroup(), VGroup()
        for i, (y, v) in enumerate(zip(ys, LOADE)):
            lab = M(f"GPU{i + 1}·E{i + 1}", 18, INK2).move_to([-5.85, y, 0])
            d1 = Rectangle(width=0.8, height=0.36, stroke_width=0, fill_color=CYAN, fill_opacity=0.45).move_to([-4.6, y, 0])
            cw = v * unit
            cb = Rectangle(width=cw, height=0.36, stroke_width=0, fill_color=(RED if v == max(LOADE) else QC), fill_opacity=0.85)
            cb.move_to([cs + cw / 2, y, 0])
            wt = Rectangle(width=max(xmax - cs - cw, 0.001), height=0.36, stroke_width=0, fill_color=MUTED, fill_opacity=0.18)
            wt.move_to([(cs + cw + xmax) / 2, y, 0])
            d2 = Rectangle(width=0.8, height=0.36, stroke_width=0, fill_color=CYAN, fill_opacity=0.45).move_to([xmax + 0.55, y, 0])
            lanes.add(VGroup(lab, d1, d2)); comps.add(cb); waits.add(wt)
        waitlab = T("等待", 18, INK2).move_to(waits[1].get_center() + RIGHT * 0.45)
        vline = DashedLine([xmax, 2.3, 0], [xmax, -1.75, 0], color=RED, stroke_width=2)
        balx = cs + unit
        bline = DashedLine([balx, 2.3, 0], [balx, -1.75, 0], color=VC, stroke_width=2)
        rp = VGroup(T("一步耗时 = 最忙的那张卡", 22, INK), T("不均衡：1.87 ×", 24, RED), T("完全均衡：1.00 ×", 24, VC)).arrange(DOWN, buff=0.35)
        rp.move_to([4.3, 0.6, 0])
        self.say("专家并行时，每张卡都要等最忙的那张：一步慢到 1.87 倍。",
                 FadeIn(hdr), FadeIn(lanes), LaggedStart(*[GrowFromEdge(c, LEFT) for c in comps], lag_ratio=0.05),
                 FadeIn(waits), FadeIn(waitlab), Create(vline), Create(bline), FadeIn(rp), run_time=1.8)
        drops = VGroup()
        for y, v in zip(ys, LOADE):
            if v > 1.0:
                w = (v - 1.0) * unit
                drops.add(Rectangle(width=w, height=0.36, stroke_width=0, fill_color=RED, fill_opacity=0.9).move_to([balx + w / 2, y, 0]))
        caplab = T("容量上限 CF = 1.0", 18, VC).move_to([balx, -2.05, 0])
        rp2 = VGroup(T("超出容量的槽位被丢弃", 22, INK), T("不均衡：丢 20.3%", 24, RED), T("随机路由：丢 1.0%", 24, VC),
                     T("loss 0.137 → 0.257", 24, OC)).arrange(DOWN, buff=0.3).move_to([4.3, 0.5, 0])
        self.say("设容量上限 CF=1.0：丢掉 20.3% 的槽位，loss 0.137→0.257。",
                 FadeIn(drops), FadeIn(caplab), FadeOut(vline), ReplacementTransform(rp, rp2), run_time=1.4)
        self.wipe()

        # ============ 4. aux loss
        self.section("辅助均衡损失 α·N·Σ fᵢ·Pᵢ", "4")
        form = M("L_aux = α · N · Σ fᵢ · Pᵢ", 30, OC).move_to([0, 2.45, 0])
        leg = VGroup(T("fᵢ：专家 i 实际分到的槽位比例（top-k 计数，不可导）", 22, INK),
                     T("Pᵢ：路由器给专家 i 的平均概率（softmax 均值，可导）", 22, INK)).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        leg.move_to([0, 1.2, 0])
        self.say("Switch 的做法：loss 里加一项 α·N·Σ fᵢ·Pᵢ。", FadeIn(form), FadeIn(leg, shift=UP * 0.2))
        cx = [-3.4 + 1.25 * i for i in range(8)]
        rl = lambda s, y: T(s, 22, INK2).move_to([-5.3, y, 0])
        hdr4 = VGroup(*[M(f"E{i + 1}", 20, INK2).move_to([x, 1.75, 0]) for i, x in enumerate(cx)])
        r_cnt = VGroup(*[cell(str(c), w=1.05, h=0.46, size=18, fill=heat(RED, c, 0, 42)).move_to([x, 1.2, 0]) for c, x in zip(LH[0], cx)])
        r_f = VGroup(*[cell(s, w=1.05, h=0.46, size=18).move_to([x, 0.65, 0]) for s, x in zip(F_STR, cx)])
        r_p = VGroup(*[cell(f"{v:.3f}", w=1.05, h=0.46, size=18).move_to([x, 0.1, 0]) for v, x in zip(P_I, cx)])
        r_fp = VGroup(*[cell(s, w=1.05, h=0.46, size=18, fill=heat(OC, float(s), 0, 0.11)).move_to([x, -0.45, 0]) for s, x in zip(FP_STR, cx)])
        labs = VGroup(rl("槽位数", 1.2), rl("fᵢ", 0.65), rl("Pᵢ", 0.1), rl("fᵢ · Pᵢ", -0.45))
        self.say("128 个槽位里专家 2 拿了 42 个：f₂ = 0.328，P₂ = 0.312。",
                 FadeOut(leg), FadeIn(hdr4), FadeIn(labs[:3]), FadeIn(r_cnt), FadeIn(r_f), FadeIn(r_p), run_time=1.4)
        res = M("N · Σ fᵢPᵢ = 8 × 0.178 = 1.42", 26, OC).move_to([0.6, -1.15, 0])
        note = VGroup(T("均匀：fᵢ = Pᵢ = 1/8 → 1（最小）     全挤进 2 个专家：fᵢ = Pᵢ = 1/2 → 4", 20, INK2),
                      T("f ≈ P 时它就是 N·Σfᵢ² ≥ 1，只有完全均匀时取等号", 20, INK2)).arrange(DOWN, buff=0.18).move_to([0.3, -1.95, 0])
        self.say("这里等于 1.42；完全均匀时最小为 1，挤进 2 个专家是 4。",
                 FadeIn(labs[3]), LaggedStart(*[FadeIn(c) for c in r_fp], lag_ratio=0.06), FadeIn(res), FadeIn(note), run_time=1.6)
        gbase, gsc = -1.3, 2.6
        gbars, gv = VGroup(), VGroup()
        for g, x in zip(GRAD, cx):
            h = abs(g) * gsc
            b = Rectangle(width=0.7, height=max(h, 0.02), stroke_width=0, fill_color=(RED if g > 0 else VC), fill_opacity=0.85)
            b.move_to([x, gbase + (h / 2 if g > 0 else -h / 2), 0])
            gbars.add(b)
            gv.add(M(s2(g), 18, RED if g > 0 else VC).next_to(b, UP if g > 0 else DOWN, buff=0.06))
        gz = Line([cx[0] - 0.6, gbase, 0], [cx[-1] + 0.6, gbase, 0], color=LINE, stroke_width=2)
        gl4 = rl("∂L/∂zᵢ", gbase)
        gnote = T("fᵢ 当常数，梯度只经过 Pᵢ：正 = 下一步被压低，负 = 被抬高", 20, INK2).move_to([0.3, -2.2, 0])
        self.say("梯度只经过 P：过载的专家 2 被压低，欠载的被抬高。",
                 FadeOut(res), FadeOut(note), FadeOut(r_fp), FadeOut(labs[3]), Create(gz), FadeIn(gl4),
                 LaggedStart(*[GrowFromEdge(b, DOWN if g > 0 else UP) for b, g in zip(gbars, GRAD)], lag_ratio=0.06),
                 FadeIn(gv), FadeIn(gnote), run_time=1.6)
        self.wipe()

        # ============ 5. DeepSeekMoE + V3 bias
        self.section("DeepSeekMoE 细粒度 + 共享；V3 的 bias", "5")
        coarse = VGroup(*[Rectangle(width=0.5, height=0.9, stroke_width=0, fill_color=(OC if i in (3, 11) else QC),
                                    fill_opacity=(0.9 if i in (3, 11) else 0.3)) for i in range(16)]).arrange(RIGHT, buff=0.1)
        coarse.move_to([0.6, 1.5, 0])
        ct = T("粗粒度：16 个专家选 2，组合 C(16,2) = 120", 22, INK).move_to([0.6, 2.35, 0])
        litf = {12, 14, 15, 45, 46, 47, 13, 44}
        fine = VGroup(*[Rectangle(width=0.1, height=0.9, stroke_width=0, fill_color=(OC if i in litf else QC),
                                  fill_opacity=(0.9 if i in litf else 0.3)) for i in range(64)]).arrange(RIGHT, buff=0.05)
        fine.move_to([0.6, -0.35, 0])
        ft = T("细粒度：每个切成 4 份，64 选 8，组合 C(64,8) = 4,426,165,368", 22, INK).move_to([0.6, 0.5, 0])
        self.say("DeepSeekMoE 把专家切细：16 选 2 变 64 选 8，组合从 120 到 44 亿。",
                 FadeIn(ct), FadeIn(coarse), FadeIn(ft), TransformFromCopy(coarse, fine), run_time=1.6)
        sh = VGroup(*[Rectangle(width=0.3, height=0.9, stroke_width=0, fill_color=VC, fill_opacity=0.95) for _ in range(2)]).arrange(RIGHT, buff=0.08)
        sh.next_to(fine, LEFT, buff=0.35)
        shl = T("共享 ×2", 20, VC).next_to(sh, DOWN, buff=0.15)
        s16 = T("DeepSeekMoE 16B：2 共享 + 64 路由（激活 2 + 6）→ 总参 16.4B，激活 2.8B", 22, INK).move_to([0, -1.75, 0])
        unlit = [fine[i].animate.set_fill(QC, opacity=0.3) for i in (44, 47)]
        self.say("再加所有 token 都走的共享专家：16B 模型只激活 2.8B。",
                 FadeIn(sh), FadeIn(shl), *unlit, FadeIn(s16), run_time=1.4)
        self.wipe()

        # V3 bias
        vx = [-5.7 + 0.85 * i for i in range(8)]
        vb, vs = -1.2, 0.055
        vaxis = Line([-6.2, vb, 0], [0.4, vb, 0], color=LINE, stroke_width=2)
        vmean = DashedLine([-6.2, vb + 16 * vs, 0], [0.4, vb + 16 * vs, 0], color=MUTED, stroke_width=2)
        vtt = T("每个专家的槽位数（平均 16）", 20, INK2).move_to([-2.9, 1.95, 0])
        vlab = VGroup(*[M(f"E{i + 1}", 18, INK2).move_to([x, vb - 0.28, 0]) for i, x in enumerate(vx)])
        blab = M("b", 20, OC).move_to([-6.35, -1.95, 0])

        def vbars(r):
            g, v, bb = VGroup(), VGroup(), VGroup()
            for c, b, x in zip(LH[r], BH[r], vx):
                h = c * vs
                col = RED if c >= 24 else (QC if c >= 12 else CYAN)
                rect = Rectangle(width=0.55, height=h, stroke_width=0, fill_color=col, fill_opacity=0.85).move_to([x, vb + h / 2, 0])
                g.add(rect)
                v.add(M(str(c), 18, INK).next_to(rect, UP, buff=0.06))
                bb.add(M(("+" if b > 0 else ("−" if b < 0 else " ")) + f"{abs(b):.2f}", 18, OC).move_to([x, -1.95, 0]))
            return g, v, bb

        g0, n0, bb0 = vbars(0)
        f1 = T("选谁：TopK(sᵢ + bᵢ)", 24, OC).move_to([3.75, 2.3, 0])
        f2 = T("权重：gᵢ = sᵢ / Σ选中 sⱼ（不含 b）", 22, VC).move_to([3.75, 1.75, 0])
        f3 = T("s = sigmoid(u · eᵢ)，b 不进 loss、不靠梯度学", 20, INK2).move_to([3.75, 1.25, 0])
        anote = T("玩具实验：α=3 时 loss 0.141 → 0.173（+22%）", 20, RED).move_to([3.6, 0.55, 0])
        self.say("α 大了伤任务 loss；V3 改加 bias，只影响「选谁」。",
                 FadeIn(anote), FadeIn(vtt), Create(vaxis), Create(vmean), FadeIn(vlab), FadeIn(blab), FadeIn(g0), FadeIn(n0), FadeIn(bb0),
                 FadeIn(f1), FadeIn(f2), FadeIn(f3), run_time=1.6)
        rule = T("每步之后：过载 b −= γ，欠载 b += γ（演示 γ = 0.01）", 20, INK).move_to([3.55, 0.55, 0])
        rnd = M("第 0 轮", 22, INK2).move_to([-2.9, 1.45, 0])
        self.say("每步过载减 γ、欠载加 γ：30 轮后负载收敛到 14~17。", FadeOut(anote), FadeIn(rule), FadeIn(rnd), run_time=0.6)
        for r in [5, 10, 20, 30]:
            g1, n1, bb1 = vbars(r)
            self.play_more(Transform(g0, g1), Transform(n0, n1), Transform(bb0, bb1),
                           Transform(rnd, M(f"第 {r} 轮", 22, INK2).move_to([-2.9, 1.45, 0])), run_time=0.7)
        ex1 = VGroup(
            T("「小」：s + b 决定选谁", 20, INK2),
            M("E3  0.686 − 0.07 = 0.616  出局", 20, RED),
            M("E8  0.685 + 0.03 = 0.715  保留", 20, INK),
            M("E1  0.661 + 0.13 = 0.791  入选", 20, VC),
            T("权重只用原始 s：", 20, INK2),
            M("0.661 / (0.661 + 0.685) = 0.491", 20, OC),
            M("0.685 / (0.661 + 0.685) = 0.509", 20, OC),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([3.75, -0.95, 0])
        self.say("「小」因 bias 从专家 3 换到专家 1，权重仍用原始分数。",
                 FadeOut(rule), FadeIn(ex1, lag_ratio=0.1), run_time=1.6)

        self.end_card([
            "路由：点积打分 → softmax → Top-K → 重新归一化",
            "总参数定显存，激活参数定算力：671B / 37B",
            "负载不均：慢卡拖住全组，超容量就丢 token",
            "aux loss 会干扰梯度；V3 的 bias 只管选谁",
        ])
