import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

# ---------------------------------------------------------------- toy numbers (1 layer, 1 head, d = 4)
TOKS = ["我", "爱", "吃", "苹果", "，", "你", "呢"]
_rng = np.random.default_rng(4841)
_X = _rng.normal(0, 0.8, (7, 4))
_WQ, _WK, _WV = [_rng.normal(0, 0.7, (4, 4)) for _ in range(3)]
QM, KM, VM = _X @ _WQ, _X @ _WK, _X @ _WV


def dec(n):
    """decode step whose cache holds n rows: the query is token n-1."""
    q = QM[n - 1]
    s = KM[:n] @ q / 2.0                     # / sqrt(4)
    a = np.exp(s - s.max()); a /= a.sum()
    o = a @ VM[:n]
    return q, s, a, o


for _n in (3, 4, 5):
    _, _s, _a, _o = dec(_n)
    assert abs(round(float(np.round(_a, 2).sum()), 2) - 1.0) < 1e-9   # shown weights sum to 1.00

# ---------------------------------------------------------------- real numbers (notebooks)
GiB = 1024 ** 3
PER_TOK = 2 * 32 * 8 * 128 * 2               # Llama-3-8B, bf16  -> 131072 B
assert PER_TOK == 131072 and PER_TOK // 1024 == 128
MHA_TOK = 2 * 32 * 32 * 128 * 2              # Llama-2-7B -> 512 KB
assert MHA_TOK // 1024 == 512
BARS = [("1 条 × 4K", PER_TOK * 4096 / GiB), ("1 条 × 32K", PER_TOK * 32768 / GiB),
        ("32 条 × 4K", PER_TOK * 4096 * 32 / GiB), ("32 条 × 32K", PER_TOK * 32768 * 32 / GiB)]
assert [b for _, b in BARS] == [0.5, 4.0, 16.0, 128.0]
W_GB = 8.03e9 * 2 / GiB                       # 14.96 -> "15 GB"

# paged sequence from the notebook (shuffled free list): 114 tokens, block_size 16
SEQ_LEN, BS = 114, 16
TABLE = [22, 12, 52, 3, 19, 5, 60, 58]
assert len(TABLE) == -(-SEQ_LEN // BS)
EX_TOK = 100
EX_LB, EX_OFF = divmod(EX_TOK, BS)            # 6, 4
assert (EX_LB, EX_OFF) == (6, 4) and TABLE[EX_LB] == 60

CW, CH, GP = 0.72, 0.42, 0.06


def tint(c, t):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), t)


def vrow(vals, x_left, y, color, t=0.30, w=CW, h=CH, size=18):
    g = VGroup(*[cell(float(v), w, h, fill=tint(color, t), stroke=color, size=size) for v in vals])
    g.arrange(RIGHT, buff=GP)
    g.move_to([x_left + g.width / 2, y, 0])
    return g


def col(vals, xc, y0, color, t=0.45):
    return VGroup(*[cell(float(v), CW, CH, fill=tint(color, t), stroke=color, size=18).move_to([xc, y0 - i * (CH + GP), 0])
                    for i, v in enumerate(vals)])


def slot(w, h, color, fill_op, stroke_op=1.0, sw=1.5):
    return Rectangle(width=w, height=h, stroke_color=color, stroke_width=sw, stroke_opacity=stroke_op,
                     fill_color=color, fill_opacity=fill_op)


class KVCacheVideo(Explainer):
    VIDEO_NAME = "kvcache"

    def sayx(self, text, *anims, after=0.0, run_time=None):
        """say() whose caption also stays up through `after` seconds of play_more that follow it."""
        rt = run_time if run_time is not None else (1.2 if anims else 0.3)
        self.say(text, *anims, run_time=run_time, hold=max(rt + 0.1, reading_time(text) - after))

    def construct(self):
        self.title_card("KV cache 与 PagedAttention", "解码只算新的一行；显存按块分页、按引用共享")
        self.part_decode()
        self.part_phases()
        self.part_memory()
        self.part_paged()
        self.part_share()
        self.end_card([
            "只缓存 K、V：每步只算新的一行",
            "prefill 卡算力，decode 卡带宽",
            "每 token：2×层×KV头×维×字节",
            "分页 + block table + 写时复制",
        ])

    # ================================================================ 1
    def part_decode(self):
        self.section("解码：只算新的一行", "1")
        # ---- no-cache triangle
        cw, ch, g = 0.74, 0.40, 0.06
        x0, y0 = -3.7, 2.05
        heads = VGroup(*[T(TOKS[j], size=22, color=INK2).move_to([x0 + cw / 2 + j * (cw + g), 2.6, 0]) for j in range(7)])
        rows, labels = [], VGroup()
        for k in range(6):
            y = y0 - k * (ch + g)
            r = VGroup()
            for j in range(k + 2):
                new = (k == 0) or (j == k + 1)
                c = RoundedRectangle(corner_radius=0.06, width=cw, height=ch, stroke_width=1.5,
                                     stroke_color=QC if new else LINE, fill_color=QC if new else PANEL2,
                                     fill_opacity=0.75 if new else 1.0)
                t = T("首算" if new else "重算", size=18, color=BG if new else MUTED).move_to(c)
                r.add(VGroup(c, t).move_to([x0 + cw / 2 + j * (cw + g), y, 0]))
            rows.append(r)
            labels.add(T(f"第 {k + 1} 次", size=20, color=INK2).move_to([x0 - 0.2, y, 0], aligned_edge=RIGHT))
        tot = T("K、V 一共算了 27 行", size=28, color=INK, weight=BOLD).move_to([4.4, 1.2, 0])
        need = T("真正需要的只有 7 行", size=26, color=QC).next_to(tot, DOWN, buff=0.3)
        assert sum(len(r) for r in rows) == 27 and 2 + 5 == 7
        self.say("不用 cache：每步整段重算，27 行里 20 行是重复的。",
                 FadeIn(heads), Succession(LaggedStart(*[AnimationGroup(FadeIn(labels[k]), FadeIn(rows[k], shift=RIGHT * 0.2))
                                                         for k in range(6)], lag_ratio=0.3),
                                              AnimationGroup(FadeIn(tot), FadeIn(need))), run_time=3.0)
        self.wipe()

        # ---- cached decode
        XK, XS, XA, XV = -5.4, -1.75, -0.85, -0.1
        yK = lambda i: 1.6 - i * (CH + GP)
        hdr = VGroup(
            T("K cache", size=22, color=KC).move_to([XK + 1.53, 2.1, 0]),
            M("s", size=22, color=SC).move_to([XS, 2.1, 0]),
            M("a", size=22, color=SC).move_to([XA, 2.1, 0]),
            T("V cache", size=22, color=VC).move_to([XV + 1.53, 2.1, 0]),
        )
        self.Krows = [vrow(KM[i], XK, yK(i), KC) for i in range(2)]
        self.Vrows = [vrow(VM[i], XV, yK(i), VC) for i in range(2)]
        self.rlab = [T(TOKS[i], size=22, color=INK2).move_to([XK - 0.2, yK(i), 0], aligned_edge=RIGHT) for i in range(2)]
        self.say("因果掩码下，旧 token 的 K 和 V 永远不变，存进 cache。",
                 FadeIn(hdr), *[FadeIn(m) for m in self.Krows + self.Vrows + self.rlab], run_time=1.4)

        # step n = 3 in detail
        n = 3
        q, s, a, o = dec(n)
        qrow = vrow(q, XK, 2.65, QC)
        qlab = T("← 新 token「吃」的 q", size=20, color=QC).next_to(qrow, RIGHT, buff=0.2)
        kn, vn = vrow(KM[2], XK, yK(2), KC, t=0.55), vrow(VM[2], XV, yK(2), VC, t=0.55)
        ln = T(TOKS[2], size=22, color=OC).move_to([XK - 0.2, yK(2), 0], aligned_edge=RIGHT)
        hk = SurroundingRectangle(kn, color=OC, buff=0.05, stroke_width=3)
        hv = SurroundingRectangle(vn, color=OC, buff=0.05, stroke_width=3)
        info = VGroup(T("缓存 3 行", size=24, color=INK), T("本步新算 1 行", size=24, color=OC)).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        info.move_to([4.9, 0.0, 0], aligned_edge=LEFT).shift(LEFT * 0.9)
        self.say("新 token「吃」只算自己的 q、k、v，各追加一行。",
                 FadeIn(qrow, shift=DOWN * 0.2), FadeIn(qlab), FadeIn(kn, shift=DOWN * 0.3), FadeIn(vn, shift=DOWN * 0.3),
                 FadeIn(ln), Create(hk), Create(hv), FadeIn(info), run_time=1.6)
        self.Krows.append(kn); self.Vrows.append(vn); self.rlab.append(ln)

        f1 = M("s = q·k / √d", size=22, color=SC)
        f2 = M("a = softmax(s)", size=22, color=SC)
        fml = VGroup(f1, f2).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([4.0, 1.45, 0], aligned_edge=LEFT)
        scol = col(np.round(s, 2), XS, yK(0), SC, t=0.25)
        sweep = SurroundingRectangle(self.Krows[0], color=QC, buff=0.04, stroke_width=3)
        self.sayx("q 和每一行 k 点积，得到 3 个分数。",
                 FadeIn(f1), Create(sweep), run_time=0.6, after=1.95)
        for i in range(3):
            self.play_more(sweep.animate.move_to(self.Krows[i]), FadeIn(scol[i], shift=RIGHT * 0.2), run_time=0.55)
        self.play_more(FadeOut(sweep), run_time=0.3)

        acol = col(np.round(a, 2), XA, yK(0), SC, t=0.6)
        orow = vrow(np.round(o, 2), XV, -1.35, OC, t=0.4)
        olab = M("o = Σ a·v", size=22, color=OC).next_to(orow, LEFT, buff=0.3)
        onext = T("→ 预测下一个 token", size=20, color=INK2).next_to(orow, RIGHT, buff=0.2)
        self.sayx("softmax 成权重，对 V 加权求和得到 o。",
                 FadeIn(f2), LaggedStart(*[TransformFromCopy(scol[i], acol[i]) for i in range(3)], lag_ratio=0.2),
                 run_time=1.2, after=1.2)
        self.play_more(LaggedStart(*[Indicate(self.Vrows[i], color=VC, scale_factor=1.04) for i in range(3)], lag_ratio=0.15),
                       FadeIn(orow, shift=DOWN * 0.2), FadeIn(olab), FadeIn(onext), run_time=1.2)
        self.qrow, self.qlab, self.scol, self.acol, self.orow = qrow, qlab, scol, acol, orow
        self.hk, self.hv, self.info = hk, hv, info

        def step(n):
            q, s, a, o = dec(n)
            nq = vrow(q, XK, 2.65, QC)
            nql = T(f"← 新 token「{TOKS[n - 1]}」的 q", size=20, color=QC).next_to(nq, RIGHT, buff=0.2)
            kn, vn = vrow(KM[n - 1], XK, yK(n - 1), KC, t=0.55), vrow(VM[n - 1], XV, yK(n - 1), VC, t=0.55)
            ln = T(TOKS[n - 1], size=22, color=OC).move_to([XK - 0.2, yK(n - 1), 0], aligned_edge=RIGHT)
            old_k, old_v = self.Krows[-1], self.Vrows[-1]
            dk, dv = vrow(KM[n - 2], XK, yK(n - 2), KC), vrow(VM[n - 2], XV, yK(n - 2), VC)
            ninfo = VGroup(T(f"缓存 {n} 行", size=24, color=INK), T("本步新算 1 行", size=24, color=OC)).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
            ninfo.move_to(self.info, aligned_edge=LEFT)
            ns, na = col(np.round(s, 2), XS, yK(0), SC, t=0.25), col(np.round(a, 2), XA, yK(0), SC, t=0.6)
            no = vrow(np.round(o, 2), XV, -1.35, OC, t=0.4)
            self.play_more(Transform(self.qrow, nq), Transform(self.qlab, nql),
                           Transform(old_k, dk), Transform(old_v, dv), Transform(self.rlab[-1], self.rlab[-1].copy().set_color(INK2)),
                           FadeIn(kn, shift=DOWN * 0.3), FadeIn(vn, shift=DOWN * 0.3), FadeIn(ln),
                           self.hk.animate.move_to(kn), self.hv.animate.move_to(vn), Transform(self.info, ninfo),
                           run_time=1.0)
            self.Krows.append(kn); self.Vrows.append(vn); self.rlab.append(ln)
            self.play_more(ReplacementTransform(self.scol, ns), run_time=0.7)
            self.play_more(ReplacementTransform(self.acol, na), Transform(self.orow, no), run_time=0.7)
            self.scol, self.acol = ns, na

        self.sayx("之后每步只新算一行，注意力读整张 cache。", after=4.8)
        step(4)
        step(5)
        note = T("只缓存 K、V；Q 用完即弃", size=24, color=OC, weight=BOLD).move_to([4.3, -1.9, 0])
        self.say("面试答法：只缓存 K、V；历史 q 再也用不到，不缓存。",
                 FadeIn(note), self.qrow.animate.set_opacity(1.0), Indicate(self.qrow, color=QC))
        self.wipe()

    # ================================================================ 2
    def part_phases(self):
        self.section("Prefill 与 Decode", "2")

        def tiny(r, c, s, color, op=0.55):
            g = VGroup(*[Square(s, stroke_color=color, stroke_width=1, fill_color=color, fill_opacity=op) for _ in range(r * c)])
            g.arrange_in_grid(r, c, buff=0.03)
            return g

        def panel(xc, title, color, r_in, lines):
            p = RoundedRectangle(corner_radius=0.15, width=6.1, height=4.5, stroke_color=color, stroke_width=2,
                                 fill_color=color, fill_opacity=0.06).move_to([xc, 0.65, 0])
            tt = T(title, size=30, color=color, weight=BOLD).move_to([xc, 2.5, 0])
            xin = tiny(r_in, 4, 0.18, XC, 0.5)
            w = tiny(4, 4, 0.18, PURPLE, 0.5)
            out = tiny(r_in, 4, 0.18, OC, 0.6)
            dia = VGroup(xin, M("×", size=26, color=INK2), w, M("=", size=26, color=INK2), out).arrange(RIGHT, buff=0.25)
            dia.move_to([xc, 1.55, 0])
            txt = VGroup(*[T(s_, size=22, color=c_) for s_, c_ in lines]).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
            txt.move_to([xc, 0.0, 0])
            return p, tt, dia, txt

        L = panel(-3.3, "Prefill（处理 prompt）", QC, 5,
                  [("整段 prompt，T 个 token 一次算", INK), ("矩阵 × 矩阵（GEMM）", INK),
                   ("瓶颈：算力  compute-bound", QC), ("看首 token 延迟 TTFT", INK2)])
        R = panel(3.3, "Decode（逐 token 生成）", KC, 1,
                  [("每步只喂 1 个 token", INK), ("矩阵 × 向量（GEMV）", INK),
                   ("每步把权重 + KV cache 读一遍", INK), ("瓶颈：显存带宽  memory-bound", KC)])
        self.say("Prefill 整段一次算：矩阵乘矩阵，卡在算力。",
                 *[FadeIn(m) for m in L], run_time=1.4)
        self.say("Decode 每步一个 token，却要把权重和 cache 读一遍。",
                 *[FadeIn(m) for m in R], run_time=1.4)
        est = T("7B · bf16 权重 14 GB ÷ A100 带宽 2 TB/s ≈ 7 ms / token → 单请求上限约 146 token/s",
                size=22, color=OC).move_to([0, -2.1, 0])
        if est.width > 13: est.scale_to_fit_width(13)
        assert round(2.039e12 / 14e9) == 146
        self.say("7B 权重 14 GB，读一遍约 7 ms：上限约 146 token/s。", FadeIn(est, shift=UP * 0.2),
                 Indicate(L[3][2], color=QC), Indicate(R[3][3], color=KC), run_time=1.4)
        self.wipe()

    # ================================================================ 3
    def part_memory(self):
        self.section("KV cache 显存账", "3")
        model = T("Llama-3-8B（GQA，bf16）", size=24, color=INK2).move_to([0, 2.78, 0])
        facs = [("2", "K 和 V"), ("32", "层"), ("8", "KV 头"), ("128", "head_dim"), ("2", "字节")]
        boxes = VGroup()
        for i, (a, b) in enumerate(facs):
            r = RoundedRectangle(corner_radius=0.1, width=1.55, height=0.95, stroke_color=KC if i == 2 else QC,
                                 stroke_width=2, fill_color=KC if i == 2 else QC, fill_opacity=0.12)
            va = M(a, size=30, color=INK).move_to(r.get_center() + UP * 0.15)
            vb = T(b, size=18, color=INK2).move_to(r.get_center() + DOWN * 0.27)
            boxes.add(VGroup(r, va, vb))
        boxes.arrange(RIGHT, buff=0.55).move_to([0, 1.95, 0])
        times = VGroup(*[M("×", size=28, color=INK2).move_to((boxes[i].get_right() + boxes[i + 1].get_left()) / 2)
                         for i in range(4)])
        prod = T("= 131,072 字节 = 128 KB / token", size=30, color=OC, weight=BOLD).move_to([0, 1.05, 0])
        mha = T("对照：MHA 的 Llama-2-7B 有 32 个 KV 头 → 512 KB / token", size=20, color=MUTED).move_to([0, 0.55, 0])
        self.say("每个 token、每一层各存一份 k 和 v。",
                 FadeIn(model), LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in boxes], lag_ratio=0.2), FadeIn(times),
                 run_time=1.6)
        self.say("2×32 层×8 头×128 维×2 字节 = 128 KB。",
                 FadeIn(prod, shift=UP * 0.2), FadeIn(mha), run_time=1.2)

        x0, wmax = -3.3, 8.2
        sc = wmax / 128.0
        ys = [-0.05, -0.55, -1.05, -1.55, -2.05]
        items = [(lab, v, KC) for lab, v in BARS] + [("模型权重", W_GB, XC)]
        order = [0, 1, 4, 2, 3]       # weights shown between the 4K/32K single and the batch rows
        bars, labs, vals = [], [], []
        for k, idx in enumerate(order):
            lab, v, c = items[idx]
            y = ys[k]
            b = Rectangle(width=max(0.04, v * sc), height=0.34, stroke_color=c, stroke_width=1.5, fill_color=c,
                          fill_opacity=0.75 if c == KC else 0.3).move_to([x0, y, 0], aligned_edge=LEFT)
            l = T(lab, size=20, color=INK2 if c == KC else XC).move_to([x0 - 0.2, y, 0], aligned_edge=RIGHT)
            vt = M(f"{v:.1f} GB" if v < 1 else f"{v:.0f} GB", size=20, color=INK).next_to(b, RIGHT, buff=0.15)
            bars.append(b); labs.append(l); vals.append(vt)
        card_x = x0 + 80 * sc
        card = DashedLine([card_x, 0.25, 0], [card_x, -2.3, 0], color=RED, dash_length=0.1, stroke_width=2.5)
        card_t = T("一张 80 GB 卡", size=20, color=RED).next_to(card, RIGHT, buff=0.12).align_to(card, UP)
        first = [0, 1, 2]
        self.say("一条 32K 请求 4 GB；32 条 4K 就 16 GB，超过权重。",
                 *[AnimationGroup(FadeIn(labs[k]), GrowFromEdge(bars[k], LEFT), FadeIn(vals[k])) for k in range(4)],
                 run_time=1.8)
        self.say("32 条 32K 要 128 GB：显存大头是 KV cache，不是权重。",
                 FadeIn(labs[4]), GrowFromEdge(bars[4], LEFT), FadeIn(vals[4]), Create(card), FadeIn(card_t),
                 run_time=1.6)
        self.wipe()

    # ================================================================ 4
    def part_paged(self):
        self.section("PagedAttention：按块分页", "4")
        sw_, sh_, g = 0.36, 0.5, 0.04
        xs0 = -3.0
        sx = lambda j: xs0 + sw_ / 2 + j * (sw_ + g)
        ys = [1.95, 0.85, -0.25]
        title = T("每个请求按 max_len = 16 预留一整段连续显存", size=22, color=INK2).move_to([0.2, 2.75, 0])

        def strip(spec, y):
            g_ = VGroup()
            for j, (c, op, sop) in enumerate(spec):
                g_.add(slot(sw_, sh_, c, op, sop).move_to([sx(j), y, 0]))
            return g_
        A = strip([(KC, 0.8, 1)] * 6 + [(KC, 0.1, 0.6)] * 10, ys[0])
        B = strip([(VC, 0.8, 1)] * 9 + [(VC, 0.1, 0.6)] * 7, ys[1])
        C = strip([(LINE, 0.0, 1)] * 5 + [(PURPLE, 0.7, 1)] * 6 + [(LINE, 0.0, 1)] * 5, ys[2])
        la = T("请求 A（生成中）", size=20, color=KC).move_to([xs0 - 0.2, ys[0], 0], aligned_edge=RIGHT)
        lb = T("请求 B（已结束）", size=20, color=VC).move_to([xs0 - 0.2, ys[1], 0], aligned_edge=RIGHT)
        lc = T("剩余显存", size=20, color=INK2).move_to([xs0 - 0.2, ys[2], 0], aligned_edge=RIGHT)
        dD = T("D", size=20, color=INK).move_to(C[5:11])
        xr = sx(15) + 0.45
        wa = T("预留浪费 10 格", size=22, color=KC).move_to([xr, ys[0], 0], aligned_edge=LEFT)
        wb = T("内部碎片 7 格", size=22, color=VC).move_to([xr, ys[1], 0], aligned_edge=LEFT)
        wc = T("外部碎片", size=22, color=RED).move_to([xr, ys[2], 0], aligned_edge=LEFT)
        bra = Brace(A[6:], DOWN, buff=0.04, color=KC)
        brb = Brace(B[9:], DOWN, buff=0.04, color=VC)
        self.say("预分配：每个请求按 max_len 预留一段连续显存。",
                 FadeIn(title), FadeIn(la), FadeIn(lb), FadeIn(A), FadeIn(B), run_time=1.2)
        self.sayx("A 没写到的格子先被占着；B 早早结束，空位永远浪费。",
                 GrowFromCenter(bra), FadeIn(wa), Indicate(A[6:], color=KC, scale_factor=1.05), run_time=1.0, after=1.0)
        self.play_more(GrowFromCenter(brb), FadeIn(wb), Indicate(B[9:], color=VC, scale_factor=1.05), run_time=1.0)
        Cneed = VGroup(*[slot(sw_, sh_, OC, 0.55).move_to([sx(j), ys[2] - 0.95, 0]) for j in range(8)])
        cl = T("请求 C 要连续 8 格", size=20, color=OC).move_to([xs0 - 0.2, ys[2] - 0.95, 0], aligned_edge=RIGHT)
        nofit = T("放不下", size=22, color=RED, weight=BOLD).next_to(Cneed, RIGHT, buff=0.3)
        self.sayx("空闲 10 格被切成两段，C 要连续 8 格放不下：外部碎片。",
                 FadeIn(lc), FadeIn(C), FadeIn(dD), FadeIn(Cneed), FadeIn(cl), run_time=1.0, after=1.1)
        self.play_more(Cneed.animate.shift(UP * 0.35), run_time=0.5)
        self.play_more(Cneed.animate.shift(DOWN * 0.35).set_fill(RED, 0.4).set_stroke(RED), FadeIn(nofit), FadeIn(wc),
                       run_time=0.6)
        self.wipe()

        # ---- paging: logical blocks -> block table -> physical pool
        tw, th, tg = 0.15, 0.30, 0.02
        lx0 = -5.7
        ry = lambda i: 2.25 - i * 0.42
        ltitle = T(f"逻辑块（{SEQ_LEN} 个 token）", size=22, color=INK2).move_to([lx0 + 1.2, 2.78, 0])
        lrows = VGroup()
        for i in range(8):
            used = min(BS, SEQ_LEN - i * BS)
            g_ = VGroup(*[slot(tw, th, QC, 0.8 if j < used else 0.05, 1 if j < used else 0.5, 1).move_to(
                [lx0 + tw / 2 + j * (tw + tg), ry(i), 0]) for j in range(BS)])
            lab = M(f"L{i}", size=18, color=INK2).move_to([lx0 - 0.3, ry(i), 0])
            lrows.add(VGroup(lab, g_))
        tx = -2.25
        ttitle = T("block table", size=22, color=OC).move_to([tx + 0.35, 2.78, 0])
        tents = VGroup(*[M(f"→ {TABLE[i]:>2d}", size=20, color=OC).move_to([tx + 0.35, ry(i), 0]) for i in range(8)])

        pc, ph_, pg = 0.47, 0.36, 0.06
        px0, py0 = 2.0, 2.25
        pos = lambda b: [px0 + pc / 2 + (b % 8) * (pc + pg), py0 - (b // 8) * (ph_ + pg), 0]
        ptitle = T("物理块池（64 块，每块 16 个 token）", size=22, color=INK2).move_to([px0 + 2.1, 2.78, 0])
        pool = VGroup()
        for b in range(64):
            r = RoundedRectangle(corner_radius=0.04, width=pc, height=ph_, stroke_color=LINE, stroke_width=1.2,
                                 fill_color=PANEL2, fill_opacity=1)
            t = M(str(b), size=18, color=MUTED).move_to(r)
            pool.add(VGroup(r, t).move_to(pos(b)))
        hi = [AnimationGroup(FadeIn(tents[i], shift=RIGHT * 0.15),
                             pool[TABLE[i]][0].animate.set_fill(QC, 0.75).set_stroke(QC),
                             pool[TABLE[i]][1].animate.set_color(BG),
                             Indicate(lrows[i][0], color=OC)) for i in range(8)]
        self.sayx("分页：16 个 token 一块，block table 记下每块放在哪。",
                 FadeIn(ltitle), FadeIn(lrows), FadeIn(ptitle), FadeIn(pool), FadeIn(ttitle), run_time=1.0, after=2.6)
        self.play_more(LaggedStart(*hi, lag_ratio=0.35), run_time=2.6)
        tok = lrows[EX_LB][1][EX_OFF]
        ring1 = SurroundingRectangle(tok, color=OC, buff=0.04, stroke_width=3)
        ring2 = SurroundingRectangle(tents[EX_LB], color=OC, buff=0.06, stroke_width=3)
        ring3 = SurroundingRectangle(pool[60], color=OC, buff=0.05, stroke_width=3)
        ex = T("位置 100：100 ÷ 16 = 6 余 4 → L6 偏移 4 → 物理块 60", size=22, color=OC).move_to([0, -1.3, 0])
        self.sayx("位置 100 的 token：100÷16＝6 余 4，查表落在物理块 60。",
                 Create(ring1), FadeIn(ex), run_time=0.8, after=1.2)
        self.play_more(TransformFromCopy(ring1, ring2), run_time=0.6)
        self.play_more(TransformFromCopy(ring2, ring3), run_time=0.6)
        self.wipe()

        # ---- utilisation (notebook experiment: 1000 requests, max_model_len 2048)
        utitle = T("1000 个请求的模拟：KV 槽位里真正存了 token 的比例（分页只浪费每条序列最后一块的空位）", size=22, color=INK2).move_to([0, 2.7, 0])
        U = [("预留 max_model_len = 2048", 23.5, RED), ("预留 prompt + max_tokens", 37.3, KC), ("分页 block_size = 16", 98.5, VC)]
        bx, bw = -1.6, 6.6
        ubars = VGroup(); ulabs = VGroup(); uvals = VGroup()
        for k, (lab, v, c) in enumerate(U):
            y = 1.8 - k * 0.75
            bg = Rectangle(width=bw, height=0.42, stroke_color=LINE, stroke_width=1, fill_color=PANEL2, fill_opacity=1).move_to([bx, y, 0], aligned_edge=LEFT)
            b = Rectangle(width=bw * v / 100, height=0.42, stroke_width=0, fill_color=c, fill_opacity=0.8).move_to([bx, y, 0], aligned_edge=LEFT)
            ulabs.add(T(lab, size=20, color=INK2).move_to([bx - 0.2, y, 0], aligned_edge=RIGHT))
            ubars.add(VGroup(bg, b))
            uvals.add(M(f"{v}%", size=22, color=INK).next_to(bg, RIGHT, buff=0.15))
        conc = T("同一个 40 GB 的 KV 池（Llama-3-8B）：同时能跑 160 → 669 个请求", size=24, color=OC).move_to([0, -0.75, 0])
        assert int(40 * GiB / PER_TOK) == 327680 and 327680 // 2048 == 160
        if utitle.width > 13: utitle.scale_to_fit_width(13)
        self.sayx("只浪费最后一块的空位：利用率从 23.5% 升到 98.5%。",
                 FadeIn(utitle), FadeIn(ulabs), *[GrowFromEdge(b, LEFT) for b in ubars], FadeIn(uvals), run_time=1.6, after=0.6)
        self.play_more(FadeIn(conc, shift=UP * 0.2), run_time=0.6)
        self.wipe()

    # ================================================================ 5
    def part_share(self):
        self.section("共享与写时复制", "5")
        bw, bh, gap = 1.25, 0.62, 0.33
        bx = lambda b: -5.0 + bw / 2 + b * (bw + gap)
        yP, y0, y1 = 0.45, 2.3, -1.45
        used = [16, 16, 16, 16, 16, 13]
        assert sum(used) == 93

        def pblock(b, u, color=QC):
            r = RoundedRectangle(corner_radius=0.08, width=bw, height=bh, stroke_color=color, stroke_width=2,
                                 fill_color=PANEL2, fill_opacity=1)
            f = Rectangle(width=bw * u / 16, height=bh - 0.12, stroke_width=0, fill_color=color, fill_opacity=0.45)
            f.move_to(r.get_left() + RIGHT * 0.0, aligned_edge=LEFT)
            t = T(f"块 {b}", size=20, color=INK).move_to(r)
            return VGroup(r, f, t).move_to([bx(b), yP, 0])

        blocks = [pblock(b, used[b]) for b in range(6)]
        ref = [M("ref 2", size=20, color=OC).move_to([bx(b), yP - 0.6, 0]) for b in range(6)]
        plab = T("物理块", size=20, color=INK2).move_to([bx(0) - bw / 2 - 0.15, yP, 0], aligned_edge=RIGHT)

        def tcell(v, b, y, color):
            r = RoundedRectangle(corner_radius=0.06, width=0.62, height=0.44, stroke_color=color, stroke_width=1.8,
                                 fill_color=color, fill_opacity=0.15)
            return VGroup(r, M(str(v), size=20, color=INK).move_to(r)).move_to([bx(b), y, 0])
        t0 = [tcell(b, b, y0, KC) for b in range(6)]
        t1 = [tcell(b, b, y1, VC) for b in range(6)]
        l0 = T("样本 0", size=20, color=KC).move_to([bx(0) - 0.5, y0, 0], aligned_edge=RIGHT)
        l1 = T("样本 1", size=20, color=VC).move_to([bx(0) - 0.5, y1, 0], aligned_edge=RIGHT)
        e0 = [Line(t0[b].get_bottom(), blocks[b].get_top(), color=KC, stroke_width=2, stroke_opacity=0.7) for b in range(6)]
        e1 = [Line(t1[b].get_top(), blocks[b].get_bottom() + DOWN * 0.0, color=VC, stroke_width=2, stroke_opacity=0.7) for b in range(6)]
        # keep ref labels clear of the sample-1 links: place them just under each block, left of the line
        for b in range(6):
            ref[b].move_to([bx(b) + 0.12, yP - 0.55, 0], aligned_edge=LEFT)
        self.sayx("同一 prompt 采 2 个回答：两张表指向同一批块，引用计数 2。",
                 FadeIn(plab), *[FadeIn(m) for m in blocks], FadeIn(l0), FadeIn(l1),
                 *[FadeIn(m) for m in t0 + t1], *[Create(e) for e in e0 + e1], run_time=1.6, after=0.9)
        self.play_more(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in ref], lag_ratio=0.1), run_time=0.9)

        # copy-on-write
        nb = pblock(6, 13, color=KC).move_to(blocks[5])
        n0 = tcell(6, 5, y0, KC)
        e0n = Line(t0[5].get_bottom(), [bx(6), yP + bh / 2, 0], color=KC, stroke_width=2.5)
        ref6 = M("ref 1", size=20, color=OC).move_to([bx(6) + 0.12, yP - 0.55, 0], aligned_edge=LEFT)
        ref5 = M("ref 1", size=20, color=OC).move_to(ref[5], aligned_edge=LEFT)
        cow = T("写时复制", size=22, color=RED, weight=BOLD)
        cow.move_to([bx(6) - 0.3, yP + 0.9, 0], aligned_edge=LEFT)
        self.sayx("往共享的最后一块写：先复制成块 6，再各写各的。",
                 Indicate(blocks[5], color=RED), run_time=0.8, after=2.5)
        self.play_more(nb.animate.move_to([bx(6), yP, 0]), FadeIn(cow), run_time=0.9)
        self.play_more(Transform(t0[5], n0), Transform(e0[5], e0n), Transform(ref[5], ref5), FadeIn(ref6), run_time=0.9)
        # each branch writes its own 94th token (slot 13 of its last block)
        w0 = Rectangle(width=bw / 16, height=bh - 0.12, stroke_width=0, fill_color=KC, fill_opacity=1).move_to(
            nb[0].get_left() + RIGHT * (bw * 13.5 / 16), aligned_edge=ORIGIN)
        w1 = Rectangle(width=bw / 16, height=bh - 0.12, stroke_width=0, fill_color=VC, fill_opacity=1).move_to(
            blocks[5][0].get_left() + RIGHT * (bw * 13.5 / 16), aligned_edge=ORIGIN)
        self.play_more(FadeIn(w0, scale=1.6), FadeIn(w1, scale=1.6), run_time=0.7)
        pfx = T("前缀缓存同理：两个请求共用系统提示词的 4 个满块，B 的 prefill 只算 29 / 93 个 token",
                size=22, color=OC)
        if pfx.width > 13: pfx.scale_to_fit_width(13)
        pfx.move_to([0, -2.1, 0])
        self.say("前缀缓存同理：B 共用 4 个满块，prefill 只算 29 个 token。",
                 FadeIn(pfx, shift=UP * 0.2))
        self.say("面试答法：引用计数 + 写时复制，像 fork() 一样。",
                 Indicate(cow, color=RED))
