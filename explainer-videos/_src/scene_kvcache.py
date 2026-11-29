import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

if os.environ.get("KV_DRAFT"):             # fast drafts: smaller frames, 15 fps
    config.pixel_width = 854
    config.pixel_height = 480
    config.frame_rate = 15

GiB = 1024 ** 3

# ================================================================ 1. toy decode (1 layer, 1 head, d = 4), computed here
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


def f2(x):
    s = f"{x:.2f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


for _n in (3, 4, 5):
    _, _s, _a, _o = dec(_n)
    assert abs(round(float(np.round(_a, 2).sum()), 2) - 1.0) < 1e-9   # shown weights sum to 1.00
assert [f2(x) for x in dec(3)[2]] == ["0.23", "0.35", "0.42"]

# full recompute of 5 tokens with a causal mask: every row equals the incremental output of that step
NF = 5
_SF = QM[:NF] @ KM[:NF].T / 2.0
_SF[np.triu_indices(NF, 1)] = -np.inf
AF = np.exp(_SF - _SF.max(1, keepdims=True)); AF /= AF.sum(1, keepdims=True)
OF = AF @ VM[:NF]
for _n in (3, 4, 5):
    assert np.allclose(OF[_n - 1], dec(_n)[3]) and [f2(x) for x in OF[_n - 1]] == [f2(x) for x in dec(_n)[3]]
assert np.allclose(np.round(AF, 2).sum(1), 1.0)
assert np.allclose(AF[np.triu_indices(NF, 1)], 0)

# no-cache triangle: prompt of 2 tokens, 6 forward passes
TRI = [k + 2 for k in range(6)]
assert sum(TRI) == 27 and TRI[-1] == 7 and sum(TRI) - TRI[-1] == 20
# MiniMind, 300 generated tokens (notebook)
NB_TOT = (189.41, 1.17)
NB_STEP = (1272.0, 4.05)
assert 160 < NB_TOT[0] / NB_TOT[1] < 170
assert 300 < NB_STEP[0] / NB_STEP[1] < 400
NB_ERR = "2.86e-06"
NB_BUG = ["0.75", "1.02", "0.86"]

# ================================================================ 3. memory bill (Llama-3-8B etc., bf16)
PER_TOK = 2 * 32 * 8 * 128 * 2
PROD = [2 * 32, 2 * 32 * 8, 2 * 32 * 8 * 128, PER_TOK]
assert PROD == [64, 512, 65536, 131072] and PER_TOK // 1024 == 128
BARS = [("1 条 × 4K", PER_TOK * 4096 / GiB), ("1 条 × 32K", PER_TOK * 32768 / GiB),
        ("32 条 × 4K", PER_TOK * 4096 * 32 / GiB), ("32 条 × 32K", PER_TOK * 32768 * 32 / GiB)]
assert [b for _, b in BARS] == [0.5, 4.0, 16.0, 128.0]
W_GB = 8.03e9 * 2 / GiB
assert f"{W_GB:.0f}" == "15" and BARS[2][1] > W_GB and BARS[3][1] > 80
assert PER_TOK * 32 == 4 * 1024 ** 2                    # 32 requests grow 4 MB per decode step
GQA = [("Llama-2-7B（MHA）", "2×32×32×128×2", 2 * 32 * 32 * 128 * 2, KC),
       ("Llama-3-8B（GQA 8 组）", "2×32×8×128×2", 2 * 32 * 8 * 128 * 2, SC),
       ("同结构的 MQA", "2×32×1×128×2", 2 * 32 * 1 * 128 * 2, PURPLE),
       ("Qwen2.5-7B（GQA 4 组）", "2×28×4×128×2", 2 * 28 * 4 * 128 * 2, CYAN)]
assert [g[2] // 1024 for g in GQA] == [512, 128, 16, 56]
assert GQA[0][2] // GQA[1][2] == 4 and GQA[0][2] / GQA[3][2] > 9

# ================================================================ 4. prefill vs decode
def a_int(b, d=4096):
    return 2 * b * d * d / (2 * d * d + 4 * b * d)


AI = [a_int(1), a_int(32), a_int(2048)]
AIS = ["1.0", "31.5", "1024"]
assert [f"{AI[0]:.1f}", f"{AI[1]:.1f}", f"{AI[2]:.0f}"] == AIS
PEAK, BW = 312e12, 2.039e12
KNEE = PEAK / BW
assert f"{KNEE:.0f}" == "153" and f"{BW / 1e12:.2f}" == "2.04"
ACH = [min(PEAK, BW * a) / 1e12 for a in AI]
assert f"{ACH[0]:.2f}" == "2.04" and f"{ACH[0] / 312 * 100:.2f}" == "0.65" and ACH[2] == 312
assert f"{ACH[1]:.0f}" == "64"
MS_TOK = 14e9 / BW * 1e3
assert f"{MS_TOK:.1f}" == "6.9" and round(BW / 14e9) == 146
CPU = [(1, 3.28, 305), (32, 6.69, 4784)]                # notebook, 4096 x 4096 fp32 linear on CPU
assert f"{6.69 / 3.28:.2f}" == "2.04"
ATT_G = 4 * 32 * 32 * 128 * 32768 / 1e9                 # 4·L·S·n_h·d_h FLOPs for one decode token
LIN_G = 2 * 8.03                                         # ≈ 2 × parameters
assert f"{ATT_G:.1f}" == "17.2" and f"{LIN_G:.0f}" == "16"

# ================================================================ 5. paging (notebook: shuffled free list, 114 tokens)
SEQ_LEN, BS = 114, 16
TABLE = [22, 12, 52, 3, 19, 5, 60, 58]
assert len(TABLE) == -(-SEQ_LEN // BS) == 8
EX_LB, EX_OFF = divmod(100, BS)
assert (EX_LB, EX_OFF) == (6, 4) and TABLE[EX_LB] == 60
NX_LB, NX_OFF = divmod(SEQ_LEN, BS)
assert (NX_LB, NX_OFF) == (7, 2) and TABLE[NX_LB] == 58
LAST_USED = SEQ_LEN - 7 * BS
assert LAST_USED == 2 and len(TABLE) * BS - SEQ_LEN == 14
STRIP = dict(maxlen=16, a_used=6, b_used=9, free=(5, 5), c_need=8)
assert 16 - 6 == 10 and 16 - 9 == 7 and sum(STRIP["free"]) == 10 > STRIP["c_need"] > max(STRIP["free"])
UTIL = [("预留 max_model_len = 2048", "23.5", RED), ("预留 prompt + max_tokens", "37.3", KC),
        ("分页 block_size = 16", "98.5", VC)]
POOL_TOK = int(40 * GiB / PER_TOK)
assert POOL_TOK == 327680 and POOL_TOK // 2048 == 160
CONC = (160, 669)
BSZ = [("16", "98.5"), ("64", "93.8"), ("256", "79.2")]
assert [f"{v:.1f}" for v in (98.46, 93.79, 79.21)] == [b for _, b in BSZ]

# ================================================================ 6. sharing (notebook)
USED = [16, 16, 16, 16, 16, 13]
assert sum(USED) == 93 and divmod(93, 16) == (5, 13)
PFX_COMMON, PFX_LEN = 74, 93
assert PFX_COMMON // 16 == 4 and PFX_LEN - 4 * 16 == 29
TAB_A, TAB_B = [0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 7, 8, 9]
assert len(TAB_A) + len(TAB_B) == 14 and len(set(TAB_A) | set(TAB_B)) == 10


# ================================================================ 7. batching toy (illustrative lengths), simulated here
OLEN = [2, 7, 3, 5, 4, 2, 6, 3]


def static_sched(olen, B=4):
    cells, t = [], 0
    for b0 in range(0, len(olen), B):
        batch = list(range(b0, min(b0 + B, len(olen))))
        steps = max(olen[r] for r in batch)
        for s, r in enumerate(batch):
            for k in range(steps):
                cells.append((s, t + k, r, k < olen[r]))
        t += steps
    return cells, t


def cont_sched(olen, B=4):
    slots, left, q, t, cells = [None] * B, [0] * B, list(range(len(olen))), 0, []
    while q or any(s is not None for s in slots):
        for i in range(B):
            if slots[i] is None and q:
                slots[i] = q.pop(0); left[i] = olen[slots[i]]
        for i in range(B):
            if slots[i] is not None:
                cells.append((i, t, slots[i], True)); left[i] -= 1
        for i in range(B):
            if slots[i] is not None and left[i] == 0:
                slots[i] = None
        t += 1
    return cells, t


ST_CELLS, ST_T = static_sched(OLEN)
CT_CELLS, CT_T = cont_sched(OLEN)
USEFUL = sum(OLEN)
assert ST_T == 13 and CT_T == 11 and USEFUL == 32
assert sum(u for *_, u in ST_CELLS) == 32 and len(ST_CELLS) == 52
assert sum(1 for s, t, r, u in ST_CELLS if t < 7 and u) == 17
assert f"{USEFUL / (ST_T * 4) * 100:.0f}" == "62" and f"{USEFUL / (CT_T * 4) * 100:.0f}" == "73"
assert min(t for s, t, r, u in ST_CELLS if r == 4) == 7 and min(t for s, t, r, u in CT_CELLS if r == 4) == 2
SIM = [("吞吐 token/s", "490", "927"), ("平均端到端延迟", "34.82 s", "1.70 s"), ("平均首 token 延迟", "26.60 s", "0.03 s")]
assert f"{927 / 490:.1f}" == "1.9"
STEP = (10 + 0.05 * 1, 10 + 0.05 * 32)
assert f"{STEP[0]:.2f}" == "10.05" and f"{STEP[1]:.1f}" == "11.6"
RATES = [2, 4, 6, 8, 10, 12, 14]
THR_S = [299, 512, 500, 535, 522, 522, 532]
THR_C = [310, 592, 849, 1086, 1302, 1496, 1639]
assert max(THR_S[1:]) < 540 and min(THR_S[1:]) >= 500 and THR_C[-1] == 1639

RCOL = [QC, KC, VC, SC, OC, CYAN, PURPLE, LIME]

# ================================================================ drawing helpers
CW, CH, GP = 1.0, 0.48, 0.06


def tint(c, t):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), t)


def lab(text, size=24, color=INK, maxw=None, **kw):
    t = T(text, size=size, color=color, **kw)
    if maxw is not None and t.width > maxw:
        assert size * maxw / t.width >= 22, text
        t.scale_to_fit_width(maxw)
    return t


def vrow(vals, color, t=0.30, w=CW, size=22):
    return VGroup(*[cell(f2(v), w, CH, fill=tint(color, t), stroke=color, size=size) for v in vals]).arrange(RIGHT, buff=GP)


def vcol(vals, color, t=0.45, w=CW, size=22):
    return VGroup(*[cell(f2(v), w, CH, fill=tint(color, t), stroke=color, size=size) for v in vals]).arrange(DOWN, buff=GP)


def slot(w, h, color, fill_op, stroke_op=1.0, sw=1.5):
    return Rectangle(width=w, height=h, stroke_color=color, stroke_width=sw, stroke_opacity=stroke_op,
                     fill_color=color, fill_opacity=fill_op)


def hbar(w, color, h=0.42, op=0.8):
    return Rectangle(width=max(0.04, w), height=h, stroke_width=0, fill_color=color, fill_opacity=op)


def card(head, lines, color, size=26, width=12.4):
    h = T(head, size=26, color=color, weight=BOLD)
    body = [T(l, size=size, color=c) for l, c in lines]
    g = VGroup(h, *body).arrange(DOWN, buff=0.24, aligned_edge=LEFT)
    if g.width > width:
        assert width / g.width >= 22 / size, head
        g.scale_to_fit_width(width)
    fr = SurroundingRectangle(g, color=color, buff=0.3, corner_radius=0.12, stroke_width=2.5)
    fr.set_fill(PANEL, opacity=0.97)
    return VGroup(fr, g)


def misc(wrong, rights):
    return card("常见误解", [("✗  " + wrong, INK)] + [(("✓  " if i == 0 else "    ") + r, VC) for i, r in enumerate(rights)], RED)


def interview(*lines):
    return card("面试这样答", [(l, INK) for l in lines], OC)


class KVCacheVideo(Explainer):
    VIDEO_NAME = "kvcache"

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

    def show_card(self, text, cd, extra=3.5):
        self.say(text, FadeIn(cd, shift=UP * 0.15), run_time=0.8, extra=extra)

    def construct(self):
        only = os.environ.get("KV_ONLY")       # draft helper: e.g. KV_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("KV cache 与 PagedAttention",
                            "为什么只存 K、V · 显存账 · prefill 与 decode · 分页 · 连续批处理")
        secs = [self.s_waste, self.s_decode, self.s_memory, self.s_phases, self.s_paged, self.s_share, self.s_batch]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "只缓存 K、V：旧 K、V 不变，结果与重算精确相同",
            "每 token 2×层×KV头×维×字节，随长度和 batch 涨",
            "prefill 卡算力；decode 卡带宽，强度约等于 batch",
            "cache 不让历史注意力免费：每步仍读全部 KV",
            "PagedAttention 管显存、不改数学：浪费不到一块",
            "写时复制共享块；连续批处理让 batch 一直满",
        ])

    # ================================================================ 1
    def s_waste(self):
        self.section("不用 cache，浪费在哪", "1")
        cw, ch, g = 0.8, 0.46, 0.06
        x0, y0 = -4.3, 1.95
        heads = VGroup(*[T(TOKS[j], size=24, color=INK).move_to([x0 + cw / 2 + j * (cw + g), 2.55, 0]) for j in range(7)])
        rows, labels = [], VGroup()
        for k in range(6):
            y = y0 - k * (ch + g)
            r = VGroup()
            for j in range(TRI[k]):
                new = (k == 0) or (j == TRI[k] - 1)
                c = RoundedRectangle(corner_radius=0.06, width=cw, height=ch, stroke_width=1.5,
                                     stroke_color=QC if new else RED, fill_color=QC if new else RED,
                                     fill_opacity=0.75 if new else 0.18)
                t = T("新算" if new else "重算", size=22, color=BG if new else INK).move_to(c)
                r.add(VGroup(c, t).move_to([x0 + cw / 2 + j * (cw + g), y, 0]))
            rows.append(r)
            labels.add(T(f"第 {k + 1} 步", size=22, color=INK).move_to([x0 - 0.2, y, 0], aligned_edge=RIGHT))
        tot = lab("K、V 一共算了 27 行", 26, INK, weight=BOLD).move_to([4.3, 1.2, 0])
        need = lab("真正新的只有 7 行", 26, QC).next_to(tot, DOWN, buff=0.3)
        rep = lab("20 行是重复劳动", 26, RED).next_to(need, DOWN, buff=0.3)
        self.say("不用 cache：每生成一个 token，都把整段从头再算一遍。",
                 FadeIn(heads), LaggedStart(*[AnimationGroup(FadeIn(labels[k]), FadeIn(rows[k], shift=RIGHT * 0.2))
                                              for k in range(6)], lag_ratio=0.3), run_time=3.0)
        self.say("6 步算了 27 行 K、V，真正新的只有 7 行。",
                 FadeIn(tot), FadeIn(need), FadeIn(rep), run_time=0.9, extra=0.5)
        self.wipe()

        # ---- measured on MiniMind
        x0b, wmax = -3.6, 7.2
        h1 = lab("MiniMind 生成 300 个 token：总计算量", 26, INK).move_to([0, 2.55, 0])
        h2 = lab("第 300 步这一步", 26, INK).move_to([0, 0.15, 0])

        def brow(y, name, v, vmax, unit, color):
            b = hbar(wmax * v / vmax, color).move_to([x0b, y, 0], aligned_edge=LEFT)
            l = lab(name, 24, color).move_to([x0b - 0.25, y, 0], aligned_edge=RIGHT)
            val = M(f"{v} {unit}", size=24, color=INK).next_to(b, RIGHT, buff=0.2)
            return l, b, val
        r1 = brow(1.75, "无 cache", NB_TOT[0], NB_TOT[0], "GFLOP", RED)
        r2 = brow(1.1, "有 cache", NB_TOT[1], NB_TOT[0], "GFLOP", VC)
        r3 = brow(-0.65, "无 cache", NB_STEP[0], NB_STEP[0], "MFLOPs", RED)
        r4 = brow(-1.3, "有 cache", NB_STEP[1], NB_STEP[0], "MFLOPs", VC)
        grow = lambda r: [FadeIn(r[0]), GrowFromEdge(r[1], LEFT), FadeIn(r[2])]
        self.sayq("MiniMind 实测：总量差 160 多倍，第 300 步单步差 300 多倍。",
                  ([FadeIn(h1), *grow(r1), *grow(r2)], 1.0), ([FadeIn(h2), *grow(r3), *grow(r4)], 1.0), extra=0.8)
        self.wipe()

        # ---- why the old K, V never change: the causal mask
        cw2, ch2 = 0.78, 0.56
        mx0, my0 = -4.4, 1.75
        cpos = lambda i, j: [mx0 + j * (cw2 + 0.06), my0 - i * (ch2 + 0.06), 0]

        def mcell(i, j):
            ok = j <= i
            r = RoundedRectangle(corner_radius=0.06, width=cw2, height=ch2, stroke_width=1.5,
                                 stroke_color=VC if ok else LINE, fill_color=VC if ok else PANEL2,
                                 fill_opacity=0.55 if ok else 1.0)
            g_ = VGroup(r)
            if not ok:
                g_.add(M("×", size=26, color=RED).move_to(r))
            return g_.move_to(cpos(i, j))
        grid = [[mcell(i, j) for j in range(5)] for i in range(5)]
        rl = [T(TOKS[i], size=24, color=INK).move_to(cpos(i, 0) + LEFT * (cw2 / 2 + 0.2), aligned_edge=RIGHT) for i in range(5)]
        cl = [T(TOKS[j], size=24, color=INK).move_to(cpos(0, j) + UP * 0.55) for j in range(5)]
        qlab = lab("行：query 位置", 22, INK).next_to(VGroup(*rl), DOWN, buff=0.45).align_to(rl[0], LEFT)
        klab = lab("列：key 位置", 22, INK).next_to(qlab, RIGHT, buff=0.5)
        old = VGroup(*[grid[i][j] for i in range(4) for j in range(4)])
        tx = 0.9
        t1 = lab("第 i 行只看得到 ≤ i 的列", 26, VC).move_to([tx, 1.75, 0], aligned_edge=LEFT)
        self.say("前提是因果掩码：第 i 个位置只看得到 ≤ i 的 token。",
                 FadeIn(old), *[FadeIn(m) for m in rl[:4] + cl[:4]], FadeIn(qlab), FadeIn(klab), FadeIn(t1), run_time=1.2)
        newc = VGroup(*[grid[i][4] for i in range(4)])
        newr = VGroup(*grid[4])
        ring = SurroundingRectangle(newc, color=RED, buff=0.06, stroke_width=3)
        t2 = lab("新的一列：前 4 行全被遮住", 26, RED).move_to([tx, 0.95, 0], aligned_edge=LEFT)
        self.sayq("第 5 个 token 进来：前 4 行的新一列全被遮住。",
                  ([FadeIn(newc), FadeIn(cl[4]), FadeIn(newr), FadeIn(rl[4])], 0.8),
                  ([Create(ring), FadeIn(t2)], 0.6))
        ring2 = SurroundingRectangle(VGroup(*[grid[i][j] for i in range(4) for j in range(5)]), color=OC, buff=0.1,
                                     stroke_width=3)
        t3 = lab("前 4 个位置：每一层的 h 都不变", 26, OC).move_to([tx, 0.15, 0], aligned_edge=LEFT)
        self.say("所以前 4 个位置，每一层的 h 都不变。",
                 ReplacementTransform(ring, ring2), FadeIn(t3), run_time=0.9)
        fk = M("k_i = W_K · h_i", size=28, color=KC).move_to([tx, -0.75, 0], aligned_edge=LEFT)
        fv = M("v_i = W_V · h_i", size=28, color=VC).next_to(fk, DOWN, buff=0.25, aligned_edge=LEFT)
        t4 = lab("旧 K、V 永远不变 → 存起来复用", 26, OC, weight=BOLD).next_to(fv, DOWN, buff=0.3, aligned_edge=LEFT)
        self.say("k、v 是 h 的线性投影：旧 K、V 也不变，存起来复用。",
                 FadeIn(fk), FadeIn(fv), FadeIn(t4), run_time=0.9, extra=0.5)
        self.wipe()
        self.show_card("面试这样答：为什么能缓存。", interview(
            "因果掩码下，第 i 个位置的 h 只依赖前 i 个 token",
            "k_i、v_i 是 h_i 的线性投影，新 token 来了也不变",
            "所以存下来复用；双向注意力（如 BERT）就不能这样缓存"))
        self.wipe()

    # ================================================================ 2
    def s_decode(self):
        self.section("一步 decode：只算新的一行", "2")
        XK, XS, XA, XV = -5.55, -0.72, 0.42, 1.12
        yK = lambda i: 1.55 - i * (CH + GP)
        hdr = VGroup(
            T("K cache", size=24, color=KC).move_to([XK + 2.09, 2.08, 0]),
            M("s", size=24, color=SC).move_to([XS, 2.08, 0]),
            M("a", size=24, color=SC).move_to([XA, 2.08, 0]),
            T("V cache", size=24, color=VC).move_to([XV + 2.09, 2.08, 0]),
        )

        def krow(i, t=0.30):
            return vrow(KM[i], KC, t=t).move_to([XK, yK(i), 0], aligned_edge=LEFT)

        def vrow_(i, t=0.30):
            return vrow(VM[i], VC, t=t).move_to([XV, yK(i), 0], aligned_edge=LEFT)

        def tl(i, color=INK):
            return T(TOKS[i], size=24, color=color).move_to([XK - 0.18, yK(i), 0], aligned_edge=RIGHT)
        self.Krows = [krow(i) for i in range(2)]
        self.Vrows = [vrow_(i) for i in range(2)]
        self.rlab = [tl(i) for i in range(2)]
        self.say("玩具模型：1 层 1 头、4 维，cache 里已有两行。",
                 FadeIn(hdr), *[FadeIn(m) for m in self.Krows + self.Vrows + self.rlab], run_time=1.2)

        n = 3
        q, s, a, o = dec(n)
        qrow = vrow(q, QC).move_to([XK, 2.65, 0], aligned_edge=LEFT)
        qlab = lab("← 新 token「吃」的 q", 22, QC).next_to(qrow, RIGHT, buff=0.2)
        kn, vn = krow(2, 0.55), vrow_(2, 0.55)
        ln = tl(2, OC)
        hk = SurroundingRectangle(kn, color=OC, buff=0.05, stroke_width=3)
        hv = SurroundingRectangle(vn, color=OC, buff=0.05, stroke_width=3)
        info = lab("缓存 3 行，本步新算 1 行", 24, OC).move_to([XV, -2.2, 0], aligned_edge=LEFT)
        self.say("新 token「吃」：只算它的 q、k、v，K、V 各追加一行。",
                 FadeIn(qrow, shift=DOWN * 0.2), FadeIn(qlab), FadeIn(kn, shift=DOWN * 0.3), FadeIn(vn, shift=DOWN * 0.3),
                 FadeIn(ln), Create(hk), Create(hv), FadeIn(info), run_time=1.4)
        self.Krows.append(kn); self.Vrows.append(vn); self.rlab.append(ln)

        f1 = M("s = q·k / √4", size=24, color=SC).move_to([XK, -1.55, 0], aligned_edge=LEFT)
        f2_ = M("a = softmax(s)", size=24, color=SC).move_to([XK, -2.15, 0], aligned_edge=LEFT)
        scol = vcol(s, SC, t=0.25).move_to([XS, yK(0), 0], aligned_edge=UP).shift(UP * CH / 2)
        acol = vcol(a, SC, t=0.6, w=0.85).move_to([XA, yK(0), 0], aligned_edge=UP).shift(UP * CH / 2)
        sweep = SurroundingRectangle(self.Krows[0], color=QC, buff=0.04, stroke_width=3)
        self.sayq("q 与每行 k 点积、除以 √4，再 softmax 成权重。",
                  ([FadeIn(f1), Create(sweep)], 0.5),
                  *[([sweep.animate.move_to(self.Krows[i]), FadeIn(scol[i], shift=RIGHT * 0.2)], 0.5) for i in range(3)],
                  ([FadeOut(sweep), FadeIn(f2_), LaggedStart(*[TransformFromCopy(scol[i], acol[i]) for i in range(3)], lag_ratio=0.2)], 1.1),
                  extra=0.8)
        orow = vrow(o, OC, t=0.4).move_to([XV, -1.55, 0], aligned_edge=LEFT)
        olab = M("o = Σ a·v", size=24, color=OC).next_to(orow, LEFT, buff=0.25)
        self.sayq("权重给 3 行 v 加权求和，得到输出 o。",
                  ([LaggedStart(*[Indicate(self.Vrows[i], color=VC, scale_factor=1.04) for i in range(3)], lag_ratio=0.15)], 1.0),
                  ([FadeIn(orow, shift=DOWN * 0.2), FadeIn(olab)], 0.6))
        self.qrow, self.qlab, self.scol, self.acol, self.orow, self.info = qrow, qlab, scol, acol, orow, info

        def step(n):
            q, s, a, o = dec(n)
            nq = vrow(q, QC).move_to([XK, 2.65, 0], aligned_edge=LEFT)
            nql = lab(f"← 新 token「{TOKS[n - 1]}」的 q", 22, QC).next_to(nq, RIGHT, buff=0.2)
            kn, vn = krow(n - 1, 0.55), vrow_(n - 1, 0.55)
            ln = tl(n - 1, OC)
            old_k, old_v = self.Krows[-1], self.Vrows[-1]
            dk, dv = krow(n - 2), vrow_(n - 2)
            ninfo = lab(f"缓存 {n} 行，本步新算 1 行", 24, OC).move_to(self.info, aligned_edge=LEFT)
            ns = vcol(s, SC, t=0.25).move_to([XS, yK(0), 0], aligned_edge=UP).shift(UP * CH / 2)
            na = vcol(a, SC, t=0.6, w=0.85).move_to([XA, yK(0), 0], aligned_edge=UP).shift(UP * CH / 2)
            no = vrow(o, OC, t=0.4).move_to([XV, -1.55, 0], aligned_edge=LEFT)
            self.play_more(Transform(self.qrow, nq), Transform(self.qlab, nql),
                           Transform(old_k, dk), Transform(old_v, dv), self.rlab[-1].animate.set_color(INK),
                           FadeIn(kn, shift=DOWN * 0.3), FadeIn(vn, shift=DOWN * 0.3), FadeIn(ln),
                           hk.animate.move_to(kn), hv.animate.move_to(vn), Transform(self.info, ninfo),
                           run_time=1.0)
            self.Krows.append(kn); self.Vrows.append(vn); self.rlab.append(ln)
            self.play_more(ReplacementTransform(self.scol, ns), run_time=0.6)
            self.play_more(ReplacementTransform(self.acol, na), Transform(self.orow, no), run_time=0.6)
            self.scol, self.acol = ns, na

        t0 = self.renderer.time
        txt = "再来「苹果」「，」：每步仍只新算 1 行。"
        self.say(txt, hold=0.01)
        step(4)
        step(5)
        left = reading_time(txt) - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        s0, _, tx_ = self.caps[-1]; self.caps[-1] = (s0, self.renderer.time, tx_)
        ring = SurroundingRectangle(VGroup(self.scol, self.acol), color=RED, buff=0.08, stroke_width=3)
        self.say("但分数列在变长：新 q 要和全部历史 k 打分。",
                 Create(ring), run_time=0.8)
        self.wipe()

        # ---- verify against full recompute
        aw = 0.85
        ax0, ay0 = -5.3, 1.6
        apos = lambda i, j: [ax0 + j * (aw + GP), ay0 - i * (CH + GP), 0]
        acells = VGroup()
        for i in range(NF):
            for j in range(NF):
                if j <= i:
                    c = cell(f2(AF[i, j]), aw, CH, fill=tint(SC, 0.2 + 0.6 * AF[i, j]), stroke=SC, size=22)
                else:
                    c = RoundedRectangle(corner_radius=0.06, width=aw, height=CH, stroke_color=LINE, stroke_width=1.5,
                                         fill_color=PANEL2, fill_opacity=1)
                acells.add(c.move_to(apos(i, j)))
        qls = VGroup(*[M(f"q{i + 1}", size=24, color=QC).move_to([ax0 - 0.75, apos(i, 0)[1], 0]) for i in range(NF)])
        kls = VGroup(*[M(f"k{j + 1}", size=24, color=KC).move_to([apos(0, j)[0], ay0 + 0.5, 0]) for j in range(NF)])
        atitle = lab("不用 cache：5 个 token 整段算注意力", 24, INK).move_to([-3.0, 2.65, 0])
        self.say("验证：不用 cache，5 个 token 整段算一遍。",
                 FadeIn(atitle), FadeIn(acells), FadeIn(qls), FadeIn(kls), run_time=1.2)
        ox0 = 0.9
        times = M("× V", size=28, color=VC).move_to([(apos(0, 4)[0] + aw / 2 + ox0) / 2, apos(2, 0)[1], 0])
        orows = VGroup(*[vrow(OF[i], OC, t=0.35).move_to([ox0, apos(i, 0)[1], 0], aligned_edge=LEFT) for i in range(NF)])
        otitle = lab("5 行输出", 24, OC).next_to(orows, UP, buff=0.32)
        inc = vrow(dec(5)[3], OC, t=0.7).move_to([ox0, -1.75, 0], aligned_edge=LEFT)
        inl = lab("刚才增量算的 o", 24, OC).next_to(inc, LEFT, buff=0.3)
        eq = lab("相同", 26, VC, weight=BOLD).next_to(VGroup(orows[4], inc), RIGHT, buff=0.25)
        ring5 = SurroundingRectangle(VGroup(orows[4], inc), color=VC, buff=0.07, stroke_width=3)
        self.sayq("乘上 V：最后一行和增量算的 o 完全相同。",
                  ([FadeIn(times), FadeIn(orows), FadeIn(otitle)], 0.8),
                  ([FadeIn(inc, shift=UP * 0.2), FadeIn(inl)], 0.6),
                  ([Create(ring5), FadeIn(eq)], 0.5), extra=0.5)
        dim = [qls[i].animate.set_opacity(0.3) for i in range(4)] + \
              [acells[i * NF + j].animate.set_opacity(0.3) for i in range(4) for j in range(NF)] + \
              [orows[i].animate.set_opacity(0.3) for i in range(4)]
        qring = SurroundingRectangle(qls[4], color=QC, buff=0.08, stroke_width=3)
        qnote = lab("只缓存 K、V；Q 用完即弃", 26, OC, weight=BOLD).move_to([ox0 + 2.1, 2.65, 0])
        self.sayq("前 4 行早输出过了；旧 q 再也用不到，所以不缓存 Q。",
                  (dim, 0.8), ([Create(qring)], 0.5),
                  ([FadeOut(otitle), FadeIn(qnote), Indicate(qls[4], color=QC)], 0.9), extra=0.5)
        self.wipe()

        l1 = lab("MiniMind 生成 300 个 token", 28, INK).move_to([0, 1.9, 0])
        l2 = lab("有 cache  =  无 cache  =  model.generate：逐个相同", 28, VC).move_to([0, 1.05, 0])
        l3 = VGroup(lab("逐步 logits 最大误差", 28, INK), M(NB_ERR, size=30, color=OC),
                    lab("：浮点舍入", 28, INK)).arrange(RIGHT, buff=0.2).move_to([0, 0.2, 0])
        self.sayq("MiniMind 实测：300 个 token 逐个相同，误差只是舍入。",
                  ([FadeIn(l1), FadeIn(l2, shift=UP * 0.1)], 0.8), ([FadeIn(l3, shift=UP * 0.1)], 0.7), extra=0.5)
        self.wipe()
        self.show_card("面试这样答：为什么不缓存 Q。", interview(
            "每步只投影 1 个新 token，注意力是 1 × t 而不是 t × t",
            "输出只要新 q 和全部历史 k、v；旧 q 不会再用",
            "KV cache 不是近似：与整段重算精确相同",
            f"易错点：新 token 的 RoPE 位置 = 已缓存长度，写错误差到 {NB_BUG[0]}"), extra=4.0)
        self.wipe()

    # ================================================================ 3
    def s_memory(self):
        self.section("KV cache 有多大", "3")
        model = lab("Llama-3-8B：32 层，32 个 Q 头，8 个 KV 头，head_dim 128，bf16", 24, INK, maxw=12.8).move_to([0, 2.7, 0])
        facs = [("2", "K 和 V"), ("32", "层"), ("8", "KV 头"), ("128", "head_dim"), ("2", "字节")]
        boxes = VGroup()
        for i, (a, b) in enumerate(facs):
            c = KC if i == 2 else QC
            r = RoundedRectangle(corner_radius=0.1, width=1.75, height=1.1, stroke_color=c, stroke_width=2,
                                 fill_color=c, fill_opacity=0.12)
            va = M(a, size=32, color=INK).move_to(r.get_center() + UP * 0.18)
            vb = T(b, size=22, color=INK).move_to(r.get_center() + DOWN * 0.3)
            boxes.add(VGroup(r, va, vb))
        boxes.arrange(RIGHT, buff=0.55).move_to([0, 1.65, 0])
        times = VGroup(*[M("×", size=30, color=INK).move_to((boxes[i].get_right() + boxes[i + 1].get_left()) / 2)
                         for i in range(4)])
        self.say("每个 token、每一层，都存一份 k 和一份 v。",
                 FadeIn(model), LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in boxes], lag_ratio=0.2), FadeIn(times),
                 run_time=1.6)
        py = 0.35
        steps = [M("2 × 32 = 64", size=30, color=INK), M("64 × 8 = 512", size=30, color=INK),
                 M("512 × 128 = 65,536 个数", size=30, color=INK)]
        steps[2] = VGroup(M("512 × 128 = 65,536", size=30, color=INK), lab("个数", 28, INK)).arrange(RIGHT, buff=0.2)
        for m in steps:
            m.move_to([0, py, 0])
        hi = [SurroundingRectangle(VGroup(boxes[0], boxes[1]), color=OC, buff=0.08),
              SurroundingRectangle(VGroup(boxes[0], boxes[2]), color=OC, buff=0.08),
              SurroundingRectangle(VGroup(boxes[0], boxes[3]), color=OC, buff=0.08)]
        self.sayq("一项项乘：2 × 32 × 8 × 128，共 65536 个数。",
                  ([Create(hi[0]), FadeIn(steps[0])], 0.6),
                  ([ReplacementTransform(hi[0], hi[1]), ReplacementTransform(steps[0], steps[1])], 0.7),
                  ([ReplacementTransform(hi[1], hi[2]), ReplacementTransform(steps[1], steps[2])], 0.7), extra=0.3)
        res = VGroup(M("65,536 × 2 字节 = 131,072 字节", size=30, color=INK)).move_to([0, py, 0])
        res = VGroup(M("65,536 × 2 = 131,072", size=30, color=INK), lab("字节", 28, INK)).arrange(RIGHT, buff=0.2).move_to([0, py, 0])
        res2 = lab("= 128 KB / token", 32, OC, weight=BOLD).move_to([0, py - 0.8, 0])
        hi4 = SurroundingRectangle(boxes, color=OC, buff=0.08)
        self.say("bf16 每个数 2 字节：每个 token 128 KB。",
                 ReplacementTransform(hi[2], hi4), ReplacementTransform(steps[2], res), FadeIn(res2, shift=UP * 0.1),
                 run_time=1.0, extra=0.5)
        noq = lab("公式里没有 Q 头数：32 个 Q 头共用 8 组 KV", 26, KC).move_to([0, -1.5, 0])
        self.say("公式里没有 Q 头数：只有 KV 头数进账。",
                 FadeOut(hi4), FadeIn(noq), Indicate(boxes[2], color=KC, scale_factor=1.08), run_time=1.0)
        self.wipe()

        # ---- tokens x batch
        top = lab("每 token 128 KB（Llama-3-8B，bf16）× token 数 × batch", 26, OC).move_to([0, 2.6, 0])
        x0, wmax = -3.0, 8.2
        sc = wmax / 128.0
        ys = [1.6, 1.0, 0.4, -0.2, -0.8]
        items = [(lab_, v, KC) for lab_, v in BARS] + [("模型权重", W_GB, XC)]
        order = [0, 1, 4, 2, 3]
        bars, labs, vals = [], [], []
        for k, idx in enumerate(order):
            name, v, c = items[idx]
            y = ys[k]
            b = Rectangle(width=max(0.04, v * sc), height=0.4, stroke_color=c, stroke_width=1.5, fill_color=c,
                          fill_opacity=0.75 if c == KC else 0.35).move_to([x0, y, 0], aligned_edge=LEFT)
            l = lab(name, 22, INK if c == KC else XC).move_to([x0 - 0.2, y, 0], aligned_edge=RIGHT)
            vt = M(f"{v:.1f} GB" if v < 1 else f"{v:.0f} GB", size=22, color=INK).next_to(b, RIGHT, buff=0.15)
            bars.append(b); labs.append(l); vals.append(vt)
        card_x = x0 + 80 * sc
        cardl = DashedLine([card_x, 2.05, 0], [card_x, -1.15, 0], color=RED, dash_length=0.1, stroke_width=2.5)
        card_t = lab("一张 80 GB 的卡", 22, RED).next_to(cardl, RIGHT, buff=0.12).align_to(cardl, UP)
        grow = lambda k: AnimationGroup(FadeIn(labs[k]), GrowFromEdge(bars[k], LEFT), FadeIn(vals[k]))
        self.sayq("乘长度：4K 一条 0.5 GB；再乘 batch：32 条就 16 GB，超过权重。",
                  ([FadeIn(top), grow(0), grow(1)], 1.0), ([grow(2), grow(3)], 1.0))
        self.say("32 条 32K 要 128 GB：80 GB 的卡装不下。",
                 grow(4), Create(cardl), FadeIn(card_t), run_time=1.2, extra=0.5)
        self.wipe()
        self.show_card("常见误解：cache 是固定大小的。", misc(
            "KV cache 是一块固定大小的显存",
            ["它随 token 数线性增长：每生成 1 个 token 再加 128 KB",
             "还要乘 batch：32 条请求一起生成，每一步涨 4 MB",
             "所以能开多大 batch、多长上下文，基本由它决定"]), extra=3.5)
        self.wipe()

        # ---- GQA / MQA
        hd = VGroup(lab("模型", 24, QC).move_to([-6.3, 2.6, 0], aligned_edge=LEFT),
                    lab("2 × 层 × KV 头 × 维 × 字节", 24, QC).move_to([-2.2, 2.6, 0], aligned_edge=LEFT),
                    lab("每 token", 24, QC).move_to([6.4, 2.6, 0], aligned_edge=RIGHT))
        R = []
        yy = [1.8, 1.05, 0.3, -0.45]
        bx, bmax = 0.8, 4.05
        for (nm, form, v, c), y in zip(GQA, yy):
            a = lab(nm, 24, c, weight=BOLD, maxw=3.75).move_to([-6.3, y, 0], aligned_edge=LEFT)
            f = M(form, size=24, color=INK).move_to([-2.2, y, 0], aligned_edge=LEFT)
            b = hbar(bmax * v / GQA[0][2], c).move_to([bx, y, 0], aligned_edge=LEFT)
            g = M(f"{v // 1024} KB", size=24, color=INK).move_to([6.4, y, 0], aligned_edge=RIGHT)
            R.append((a, f, b, g))
        rin = lambda k: [FadeIn(R[k][0]), FadeIn(R[k][1]), GrowFromEdge(R[k][2], LEFT), FadeIn(R[k][3])]
        self.say("想省只能减 KV 头：MHA 的 Llama-2-7B 每 token 512 KB。",
                 FadeIn(hd), *rin(0), run_time=1.0)
        self.sayq("GQA 分 8 组共用 KV：128 KB；MQA 只留 1 份：16 KB。",
                  (rin(1), 0.8), (rin(2), 0.8), extra=0.3)
        self.say("Qwen2.5-7B：4 个 KV 头、28 层，只要 56 KB。",
                 *rin(3), run_time=0.9, extra=0.5)
        self.wipe()
        self.show_card("面试这样答：先报这笔账。", interview(
            "每 token：2 × 层数 × KV 头数 × head_dim × 字节，再乘长度和 batch",
            "Llama-3-8B：2×32×8×128×2 = 128 KB；4K × 32 条就 16 GB",
            "只和 KV 头数有关：GQA、MQA 按头数比例省"))
        self.wipe()

    # ================================================================ 4
    def s_phases(self):
        self.section("prefill 与 decode", "4")

        def tiny(r, c, s, color, op=0.55):
            g = VGroup(*[Square(s, stroke_color=color, stroke_width=1, fill_color=color, fill_opacity=op) for _ in range(r * c)])
            g.arrange_in_grid(r, c, buff=0.03)
            return g

        def panel(xc, title, color, r_in, lines):
            p = RoundedRectangle(corner_radius=0.15, width=6.1, height=3.7, stroke_color=color, stroke_width=2,
                                 fill_color=color, fill_opacity=0.06).move_to([xc, 0.95, 0])
            tt = T(title, size=28, color=color, weight=BOLD).move_to([xc, 2.4, 0])
            xin = tiny(r_in, 4, 0.16, XC, 0.5)
            w = tiny(4, 4, 0.16, PURPLE, 0.5)
            out = tiny(r_in, 4, 0.16, OC, 0.6)
            dia = VGroup(xin, M("×", size=26, color=INK), w, M("=", size=26, color=INK), out).arrange(RIGHT, buff=0.25)
            dia.move_to([xc, 1.45, 0])
            txt = VGroup(*[T(s_, size=24, color=c_) for s_, c_ in lines]).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
            txt.move_to([xc, 0.05, 0])
            return VGroup(p, tt, dia, txt)

        L = panel(-3.25, "prefill（处理 prompt）", QC, 5,
                  [("整段 T 个 token 一次算", INK), ("矩阵 × 矩阵", INK), ("决定首 token 延迟 TTFT", QC)])
        R = panel(3.25, "decode（逐个生成）", KC, 1,
                  [("每步只喂 1 个 token", INK), ("矩阵 × 向量", INK), ("决定每 token 间隔 TPOT", KC)])
        self.say("prefill：整段 prompt 一次算完，得到全部 K、V。",
                 FadeIn(L), run_time=1.0)
        self.say("decode：每步只喂 1 个 token，矩阵乘变成乘向量。",
                 FadeIn(R), run_time=1.0)
        aiw = lab("算术强度 = 运算次数 ÷ 从显存读写的字节数", 28, OC).move_to([0, -1.55, 0])
        self.say("快慢看算术强度：每搬 1 个字节，做几次运算。",
                 FadeIn(aiw, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()

        # ---- derivation
        x0, xn = -6.1, 0.9
        d0 = lab("线性层 y = x·W，W 是 d × d，一次处理 b 个 token", 26, INK).move_to([x0, 2.55, 0], aligned_edge=LEFT)
        rows = [(M("FLOPs = 2·b·d²", size=28, color=QC), lab("每个权重对每个 token 乘加一次", 24, INK)),
                (M("字节 ≈ 2·d² + 4·b·d", size=28, color=KC), lab("读权重 + 读写激活（bf16）", 24, INK)),
                (M("强度 ≈ 2bd² ÷ (2d² + 4bd)", size=28, color=OC), lab("b 远小于 d 时 ≈ b", 24, OC, weight=BOLD))]
        for i, (a, b) in enumerate(rows):
            a.move_to([x0, 1.75 - 0.72 * i, 0], aligned_edge=LEFT)
            b.move_to([xn, 1.75 - 0.72 * i, 0], aligned_edge=LEFT)
        self.sayq("b 个 token 做 2·b·d² 次运算，主要搬 2·d² 字节权重。",
                  ([FadeIn(d0), FadeIn(rows[0][0]), FadeIn(rows[0][1])], 0.8),
                  ([FadeIn(rows[1][0]), FadeIn(rows[1][1])], 0.8), extra=0.8)
        self.say("相除：b 远小于 d 时，强度约等于 b。",
                 FadeIn(rows[2][0]), FadeIn(rows[2][1]), run_time=0.9, extra=0.5)
        tb = VGroup()
        for name, v, c in [("decode b = 1", AIS[0], KC), ("decode b = 32", AIS[1], KC), ("prefill T = 2048", AIS[2], QC)]:
            r = RoundedRectangle(corner_radius=0.1, width=3.6, height=1.15, stroke_color=c, stroke_width=2,
                                 fill_color=c, fill_opacity=0.12)
            t1 = lab(name, 24, INK).move_to(r.get_center() + UP * 0.25)
            t2 = M(v, size=32, color=c).move_to(r.get_center() + DOWN * 0.25)
            tb.add(VGroup(r, t1, t2))
        tb.arrange(RIGHT, buff=0.4).move_to([0, -1.3, 0])
        dl = lab("代入 d = 4096：", 24, INK).next_to(tb, UP, buff=0.18).align_to(tb, LEFT)
        self.say("代入 d = 4096：decode 约 1，prefill 约 1024。",
                 FadeIn(dl), LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in tb], lag_ratio=0.3), run_time=1.2, extra=0.5)
        self.wipe()

        # ---- roofline
        lx = lambda a: -5.4 + (np.log10(a) + 0.3) / 3.9 * 6.6
        ly = lambda t: -1.55 + np.log10(t) / 2.75 * 3.9
        pt = lambda a, t: np.array([lx(a), ly(t), 0])
        axx = Line(pt(0.5, 1), pt(4000, 1), color=INK2, stroke_width=2)
        axy = Line(pt(0.5, 1), pt(0.5, 560), color=INK2, stroke_width=2)
        xt = VGroup(*[M(s_, size=20, color=INK).move_to(pt(v, 1) + DOWN * 0.27) for v, s_ in [(1, "1"), (10, "10"), (100, "100"), (1000, "1000")]])
        yt = VGroup(*[M(s_, size=20, color=INK).next_to(pt(0.5, v), LEFT, buff=0.12) for v, s_ in [(1, "1"), (10, "10"), (100, "100")]])
        xtitle = lab("算术强度（运算 / 字节）", 22, INK).move_to([lx(30), -2.25, 0])
        ytitle = lab("可达算力 TFLOPS", 22, INK).move_to(pt(0.5, 560) + UP * 0.25 + RIGHT * 0.9)
        roof = VMobject(color=OC, stroke_width=4).set_points_as_corners([pt(0.5, BW * 0.5 / 1e12), pt(KNEE, 312), pt(4000, 312)])
        kd = Dot(pt(KNEE, 312), color=OC, radius=0.07)
        kt = lab("拐点 153", 22, OC).next_to(kd, UP, buff=0.12)
        tx = 1.85
        r1 = lab("A100：峰值 312 TFLOPS", 24, INK).move_to([tx, 2.2, 0], aligned_edge=LEFT)
        r2 = lab("显存带宽 2.04 TB/s", 24, INK).move_to([tx, 1.65, 0], aligned_edge=LEFT)
        r3 = lab("拐点 = 312 ÷ 2.04 ≈ 153", 24, OC).move_to([tx, 1.1, 0], aligned_edge=LEFT)
        self.sayq("A100：312 TFLOPS ÷ 2.04 TB/s，拐点约 153。",
                  ([Create(axx), Create(axy), FadeIn(xt), FadeIn(yt), FadeIn(xtitle), FadeIn(ytitle)], 0.6),
                  ([Create(roof), FadeIn(r1), FadeIn(r2)], 0.9), ([FadeIn(kd), FadeIn(kt), FadeIn(r3)], 0.5), extra=0.5)
        d1 = Dot(pt(AI[0], ACH[0]), color=KC, radius=0.09)
        d1t = lab("b = 1", 22, KC).next_to(d1, DR, buff=0.08)
        d2 = Dot(pt(AI[1], ACH[1]), color=KC, radius=0.09)
        d2t = lab("b = 32", 22, KC).next_to(d2, UL, buff=0.08)
        r4 = lab("b = 1：只有 2.04 TFLOPS", 24, KC).move_to([tx, 0.3, 0], aligned_edge=LEFT)
        r5 = lab("不到峰值 1%：memory-bound", 24, KC, maxw=4.7).move_to([tx, -0.25, 0], aligned_edge=LEFT)
        self.say("decode 只能跑到 2.04 TFLOPS，不到峰值的 1%。",
                 FadeIn(d1), FadeIn(d1t), FadeIn(d2), FadeIn(d2t), FadeIn(r4), FadeIn(r5), run_time=1.0, extra=0.5)
        d3 = Dot(pt(AI[2], ACH[2]), color=QC, radius=0.09)
        d3t = lab("prefill", 22, QC).next_to(d3, DOWN, buff=0.15)
        r6 = lab("prefill：强度 1024，顶满算力", 24, QC, maxw=4.7).move_to([tx, -1.05, 0], aligned_edge=LEFT)
        r7 = lab("compute-bound", 24, QC).move_to([tx, -1.6, 0], aligned_edge=LEFT)
        self.say("prefill 越过拐点，卡的是算力。",
                 FadeIn(d3), FadeIn(d3t), FadeIn(r6), FadeIn(r7), run_time=0.9)
        self.wipe()

        # ---- decode speed limit + batching is nearly free
        s1 = lab("decode 每一步都要把全部权重从显存读一遍", 26, INK).move_to([0, 2.55, 0])
        s2 = VGroup(lab("7B，bf16：", 28, INK), M(f"14 GB ÷ 2.04 TB/s ≈ {MS_TOK:.1f} ms", size=28, color=KC)).arrange(RIGHT, buff=0.2).move_to([0, 1.85, 0])
        s3 = lab("单请求最多约 146 token/s", 28, KC, weight=BOLD).move_to([0, 1.2, 0])
        self.sayq("每步读一遍权重约 6.9 ms：单请求最多约 146 token/s。",
                  ([FadeIn(s1), FadeIn(s2, shift=UP * 0.1)], 0.8), ([FadeIn(s3, shift=UP * 0.1)], 0.6), extra=0.3)
        bw = 3.0
        cap = lab("4096 × 4096 线性层实测（CPU）", 24, INK).move_to([0, 0.5, 0])
        gl = VGroup(lab("每次耗时", 24, OC).move_to([-3.7, -0.05, 0], aligned_edge=LEFT),
                    lab("吞吐 token/s", 24, VC).move_to([2.3, -0.05, 0], aligned_edge=LEFT))
        tbars = []
        for k, (b, ms, thr) in enumerate(CPU):
            y = -0.65 - k * 0.6
            l = lab(f"b = {b}", 24, INK).move_to([-5.6, y, 0], aligned_edge=LEFT)
            b1 = hbar(bw * ms / 6.69, OC, h=0.34).move_to([-3.7, y, 0], aligned_edge=LEFT)
            v1 = M(f"{ms} ms", size=22, color=INK).next_to(b1, RIGHT, buff=0.12)
            b2 = hbar(bw * thr / 4784, VC, h=0.34).move_to([2.3, y, 0], aligned_edge=LEFT)
            v2 = M(f"{thr}", size=22, color=INK).next_to(b2, RIGHT, buff=0.12)
            tbars.append((l, b1, v1, b2, v2))
        self.sayq("读一次权重服务整批：b 到 32，耗时只涨 2.04 倍。",
                  ([FadeIn(cap), FadeIn(gl), *[FadeIn(m) for m in tbars[0]]], 0.8),
                  ([FadeIn(tbars[1][0]), GrowFromEdge(tbars[1][1], LEFT), FadeIn(tbars[1][2]),
                    GrowFromEdge(tbars[1][3], LEFT), FadeIn(tbars[1][4])], 1.0), extra=1.0)
        self.wipe()
        self.show_card("常见误解：有了 cache，历史就不用算了。", misc(
            "有了 KV cache，对历史的注意力就不用算了",
            ["每步新 q 仍要和全部 S 个历史 k 点积，把全部 KV 读一遍",
             "Llama-3-8B、32K：每 token 注意力约 17.2 GFLOPs",
             "和线性层的约 16 GFLOPs 一个量级；加 batch 也摊不薄"]), extra=4.0)
        self.wipe()
        self.show_card("面试这样答：两个阶段。", interview(
            "prefill：整段一起算，强度约等于 token 数，卡算力，决定 TTFT",
            "decode：每步 1 个 token，强度约等于 batch，卡带宽，决定 TPOT",
            "所以 decode 要靠大 batch 摊薄读权重，而 batch 上限被 KV cache 卡住"))
        self.wipe()

    # ================================================================ 5
    def s_paged(self):
        self.section("PagedAttention：显存按块分页", "5")
        sw_, sh_, g = 0.36, 0.5, 0.04
        xs0 = -2.9
        sx = lambda j: xs0 + sw_ / 2 + j * (sw_ + g)
        ys = [1.95, 0.85, -0.25]
        title = lab("每个请求按 max_len = 16 预留一整段连续显存", 24, INK).move_to([0.2, 2.75, 0])

        def strip(spec, y):
            g_ = VGroup()
            for j, (c, op, sop) in enumerate(spec):
                g_.add(slot(sw_, sh_, c, op, sop).move_to([sx(j), y, 0]))
            return g_
        A = strip([(KC, 0.8, 1)] * 6 + [(KC, 0.1, 0.6)] * 10, ys[0])
        B = strip([(VC, 0.8, 1)] * 9 + [(VC, 0.1, 0.6)] * 7, ys[1])
        C = strip([(LINE, 0.0, 1)] * 5 + [(PURPLE, 0.7, 1)] * 6 + [(LINE, 0.0, 1)] * 5, ys[2])
        la = lab("请求 A（生成中）", 22, KC).move_to([xs0 - 0.2, ys[0], 0], aligned_edge=RIGHT)
        lb = lab("请求 B（已结束）", 22, VC).move_to([xs0 - 0.2, ys[1], 0], aligned_edge=RIGHT)
        lc = lab("剩余显存", 22, INK).move_to([xs0 - 0.2, ys[2], 0], aligned_edge=RIGHT)
        dD = T("D", size=22, color=INK).move_to(C[5:11])
        xr = sx(15) + 0.4
        wa = lab("预留浪费 10 格", 22, KC).move_to([xr, ys[0], 0], aligned_edge=LEFT)
        wb = lab("内部碎片 7 格", 22, VC).move_to([xr, ys[1], 0], aligned_edge=LEFT)
        wc = lab("外部碎片", 22, RED).move_to([xr, ys[2], 0], aligned_edge=LEFT)
        bra = Brace(A[6:], DOWN, buff=0.04, color=KC)
        brb = Brace(B[9:], DOWN, buff=0.04, color=VC)
        self.sayq("按 max_len 连续预留：A 才写 6 格，后 10 格别人用不了。",
                  ([FadeIn(title), FadeIn(la), FadeIn(lb), FadeIn(A), FadeIn(B)], 1.0),
                  ([GrowFromCenter(bra), FadeIn(wa)], 0.7), extra=0.3)
        self.say("B 用了 9 格就结束，剩下 7 格白占：内部碎片。",
                 GrowFromCenter(brb), FadeIn(wb), run_time=0.9)
        Cneed = VGroup(*[slot(sw_, sh_, OC, 0.55).move_to([sx(j), ys[2] - 0.95, 0]) for j in range(8)])
        cl = lab("请求 C 要连续 8 格", 22, OC).move_to([xs0 - 0.2, ys[2] - 0.95, 0], aligned_edge=RIGHT)
        nofit = lab("放不下", 24, RED, weight=BOLD).next_to(Cneed, RIGHT, buff=0.3)
        self.sayq("空闲 10 格被切成 5 + 5：C 要连续 8 格放不下。",
                  ([FadeIn(lc), FadeIn(C), FadeIn(dD), FadeIn(Cneed), FadeIn(cl)], 0.9),
                  ([Cneed.animate.shift(UP * 0.35)], 0.5),
                  ([Cneed.animate.shift(DOWN * 0.35).set_fill(RED, 0.4).set_stroke(RED), FadeIn(nofit), FadeIn(wc)], 0.6),
                  extra=0.5)
        self.wipe()

        # ---- paging: logical blocks -> block table -> physical pool
        tw, th, tg = 0.15, 0.30, 0.02
        lx0 = -5.6
        ry = lambda i: 2.2 - i * 0.42
        ltitle = lab(f"逻辑块：{SEQ_LEN} 个 token", 22, INK).move_to([lx0 + 1.25, 2.75, 0])
        lrows = VGroup()
        for i in range(8):
            used = min(BS, SEQ_LEN - i * BS)
            g_ = VGroup(*[slot(tw, th, QC, 0.8 if j < used else 0.05, 1 if j < used else 0.5, 1).move_to(
                [lx0 + tw / 2 + j * (tw + tg), ry(i), 0]) for j in range(BS)])
            lab_ = M(f"L{i}", size=22, color=INK).move_to([lx0 - 0.35, ry(i), 0])
            lrows.add(VGroup(lab_, g_))
        tx = -1.95
        ttitle = lab("block table", 22, OC).move_to([tx + 0.3, 2.75, 0])
        tents = VGroup(*[M(f"→ {TABLE[i]:>2d}", size=22, color=OC).move_to([tx + 0.3, ry(i), 0]) for i in range(8)])
        pc, ph_, pg = 0.47, 0.36, 0.06
        px0, py0 = 2.2, 2.2
        pos = lambda b: [px0 + pc / 2 + (b % 8) * (pc + pg), py0 - (b // 8) * (ph_ + pg), 0]
        ptitle = lab("物理块池：64 块", 22, INK).move_to([px0 + 2.1, 2.75, 0])
        pool = VGroup()
        for b in range(64):
            r = RoundedRectangle(corner_radius=0.04, width=pc, height=ph_, stroke_color=LINE, stroke_width=1.2,
                                 fill_color=PANEL2, fill_opacity=1)
            t = M(str(b), size=22, color=INK).move_to(r)
            pool.add(VGroup(r, t).move_to(pos(b)))
        self.say("分页：KV 显存切成一样大的块，每块 16 个 token。",
                 FadeIn(ptitle), FadeIn(pool), run_time=0.9)
        hi = [AnimationGroup(FadeIn(tents[i], shift=RIGHT * 0.15),
                             pool[TABLE[i]][0].animate.set_fill(QC, 0.75).set_stroke(QC),
                             pool[TABLE[i]][1].animate.set_color(BG)) for i in range(8)]
        self.sayq("114 个 token 占 8 个逻辑块；block table 记下各放在哪，不必连续。",
                  ([FadeIn(ltitle), FadeIn(lrows), FadeIn(ttitle)], 0.7),
                  ([LaggedStart(*hi, lag_ratio=0.35)], 2.4), ([Indicate(tents, color=OC, scale_factor=1.05)], 0.8))
        tok = lrows[EX_LB][1][EX_OFF]
        ring1 = SurroundingRectangle(tok, color=OC, buff=0.04, stroke_width=3)
        ring2 = SurroundingRectangle(tents[EX_LB], color=OC, buff=0.06, stroke_width=3)
        ring3 = SurroundingRectangle(pool[TABLE[EX_LB]], color=OC, buff=0.05, stroke_width=3)
        ex = VGroup(lab("位置 100：", 24, OC), M("100 ÷ 16 = 6 余 4", size=24, color=OC),
                    lab("→ L6 偏移 4 → 物理块 60", 24, OC)).arrange(RIGHT, buff=0.15).move_to([0, -1.35, 0])
        self.sayq("找位置 100：6 余 4，查表落在物理块 60。",
                  ([Create(ring1), FadeIn(ex)], 0.7), ([TransformFromCopy(ring1, ring2)], 0.5),
                  ([TransformFromCopy(ring2, ring3)], 0.5), extra=0.5)
        last = SurroundingRectangle(lrows[7][1], color=RED, buff=0.05, stroke_width=3)
        wl = lab("最后一块只用 2 / 16：这条序列只浪费 14 格", 24, RED).move_to([0, -1.95, 0])
        self.say("只有最后一块没写满：这条序列只浪费 14 格。",
                 FadeOut(ring1), FadeOut(ring2), FadeOut(ring3), Create(last), FadeIn(wl), run_time=0.9)
        newtok = slot(tw, th, OC, 0.95, 1, 1).move_to(lrows[NX_LB][1][NX_OFF])
        ex2 = VGroup(lab("新 token 位置 114：", 24, OC), M("114 ÷ 16 = 7 余 2", size=24, color=OC),
                     lab("→ 还在物理块 58", 24, OC)).arrange(RIGHT, buff=0.15).move_to([0, -1.35, 0])
        ring4 = SurroundingRectangle(pool[TABLE[NX_LB]], color=OC, buff=0.05, stroke_width=3)
        self.say("下一个 token 先填进块 58 的空位，写满再要新块。",
                 FadeOut(last), FadeOut(wl), ReplacementTransform(ex, ex2), FadeIn(newtok, scale=1.5), Create(ring4),
                 run_time=1.0, extra=0.5)
        ext = lab("所有块一样大：任何空闲块都能用，外部碎片没了", 24, VC).move_to([0, -1.95, 0])
        self.say("块都一样大，哪个空闲块都能用：外部碎片也没了。", FadeIn(ext), run_time=0.7)
        self.wipe()

        # ---- utilisation
        utitle = lab("1000 个请求：KV 槽位里真正存了 token 的比例", 24, INK).move_to([0, 2.65, 0])
        bx, bw = -1.0, 6.2
        ug = VGroup()
        for k, (name, v, c) in enumerate(UTIL):
            y = 1.85 - k * 0.7
            bg = Rectangle(width=bw, height=0.44, stroke_color=LINE, stroke_width=1, fill_color=PANEL2, fill_opacity=1).move_to([bx, y, 0], aligned_edge=LEFT)
            b = Rectangle(width=bw * float(v) / 100, height=0.44, stroke_width=0, fill_color=c, fill_opacity=0.8).move_to([bx, y, 0], aligned_edge=LEFT)
            l = lab(name, 22, INK).move_to([bx - 0.2, y, 0], aligned_edge=RIGHT)
            vt = M(f"{v}%", size=24, color=INK).next_to(bg, RIGHT, buff=0.15)
            ug.add(VGroup(l, bg, b, vt))
        conc = VGroup(lab("同一个 40 GB 的 KV 池：同时能跑", 26, OC), M("160 → 669", size=28, color=OC),
                      lab("个请求", 26, OC)).arrange(RIGHT, buff=0.18).move_to([0, -0.35, 0])
        self.sayq("1000 个请求：预留只用上 23.5%，分页 98.5%，能多跑约 4 倍。",
                  ([FadeIn(utitle), *[FadeIn(m[0]) for m in ug], *[FadeIn(m[1]) for m in ug],
                    GrowFromEdge(ug[0][2], LEFT), FadeIn(ug[0][3]), GrowFromEdge(ug[1][2], LEFT), FadeIn(ug[1][3])], 1.0),
                  ([GrowFromEdge(ug[2][2], LEFT), FadeIn(ug[2][3]), FadeIn(conc, shift=UP * 0.1)], 0.9), extra=0.8)
        bs_boxes = VGroup()
        for b, u in BSZ:
            r = RoundedRectangle(corner_radius=0.1, width=2.6, height=1.0, stroke_color=QC, stroke_width=2, fill_color=QC, fill_opacity=0.12)
            t1 = lab(f"块大小 {b}", 24, INK).move_to(r.get_center() + UP * 0.22)
            t2 = M(f"{u}%", size=26, color=QC).move_to(r.get_center() + DOWN * 0.22)
            bs_boxes.add(VGroup(r, t1, t2))
        bs_boxes.arrange(RIGHT, buff=0.4).move_to([0, -1.65, 0])
        self.say("块越大，最后一块浪费越多：256 只剩 79.2%。",
                 LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in bs_boxes], lag_ratio=0.25), run_time=1.0, extra=0.5)
        self.wipe()
        self.show_card("常见误解：PagedAttention 是新的注意力算法。", misc(
            "PagedAttention 改了注意力的计算方式",
            ["它管的是显存：逻辑块到物理块的映射，按需分配",
             "注意力公式一个字没改，kernel 只是按 block table 去取 K、V",
             "实测：分页生成的 100 个 token 与连续 cache 逐个相同"]), extra=4.0)
        self.wipe()
        self.show_card("面试这样答：PagedAttention。", interview(
            "按 max_len 连续预留：预留浪费 + 内部碎片 + 外部碎片",
            "分页：固定大小的块 + 每条序列一张 block table，用多少拿多少",
            "每条序列浪费不到一块，利用率 23.5% → 98.5%，batch 开得更大"))
        self.wipe()

    # ================================================================ 6
    def s_share(self):
        self.section("共享块：并行采样与前缀缓存", "6")
        bw, bh, gap = 1.25, 0.62, 0.33
        bx = lambda b: -5.0 + bw / 2 + b * (bw + gap)
        yP, y0, y1 = 0.45, 2.3, -1.45

        def pblock(b, u, color=QC):
            r = RoundedRectangle(corner_radius=0.08, width=bw, height=bh, stroke_color=color, stroke_width=2,
                                 fill_color=PANEL2, fill_opacity=1)
            f = Rectangle(width=bw * u / 16, height=bh - 0.12, stroke_width=0, fill_color=color, fill_opacity=0.45)
            f.move_to(r.get_left(), aligned_edge=LEFT)
            t = T(f"块 {b}", size=22, color=INK).move_to(r)
            return VGroup(r, f, t).move_to([bx(b), yP, 0])

        blocks = [pblock(b, USED[b]) for b in range(6)]
        plab = lab("物理块", 22, INK).move_to([bx(0) - bw / 2 - 0.15, yP, 0], aligned_edge=RIGHT)
        n13 = lab("装 13 个", 22, QC).next_to(blocks[5], DOWN, buff=0.15)
        self.say("同一 prompt 采 2 个回答：93 个 token 占 6 块。",
                 FadeIn(plab), *[FadeIn(m) for m in blocks], FadeIn(n13), run_time=1.2)

        def tcell(v, b, y, color):
            r = RoundedRectangle(corner_radius=0.06, width=0.62, height=0.46, stroke_color=color, stroke_width=1.8,
                                 fill_color=color, fill_opacity=0.15)
            return VGroup(r, M(str(v), size=22, color=INK).move_to(r)).move_to([bx(b), y, 0])
        t0 = [tcell(b, b, y0, KC) for b in range(6)]
        t1 = [tcell(b, b, y1, VC) for b in range(6)]
        l0 = lab("分支 0", 22, KC).move_to([bx(0) - 0.5, y0, 0], aligned_edge=RIGHT)
        l1 = lab("分支 1", 22, VC).move_to([bx(0) - 0.5, y1, 0], aligned_edge=RIGHT)
        e0 = [Line(t0[b].get_bottom(), blocks[b].get_top(), color=KC, stroke_width=2, stroke_opacity=0.7) for b in range(6)]
        e1 = [Line(t1[b].get_top(), blocks[b].get_bottom(), color=VC, stroke_width=2, stroke_opacity=0.7) for b in range(6)]
        ref = [M("ref 2", size=22, color=OC).move_to([bx(b) + 0.1, yP - 0.6, 0], aligned_edge=LEFT) for b in range(6)]
        self.sayq("fork 出分支 1：两张表指向同一批块，引用计数 2。",
                  ([FadeOut(n13), FadeIn(l0), FadeIn(l1), *[FadeIn(m) for m in t0 + t1], *[Create(e) for e in e0 + e1]], 1.2),
                  ([LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in ref], lag_ratio=0.1)], 0.8))
        slot13 = Rectangle(width=bw / 16, height=bh - 0.12, stroke_width=0, fill_color=RED, fill_opacity=1).move_to(
            blocks[5][0].get_left() + RIGHT * (bw * 13.5 / 16))
        warn = lab("两个分支要写不同的 token", 24, RED).move_to([0.3, -2.15, 0])
        self.sayq("第 94 个 token 落在共享块 5，两个分支要写不同的值。",
                  ([FadeIn(slot13, scale=1.6)], 0.5), ([Indicate(blocks[5], color=RED), FadeIn(warn)], 0.8))
        nb = pblock(6, 13, color=KC).move_to(blocks[5])
        n0 = tcell(6, 5, y0, KC)
        e0n = Line(t0[5].get_bottom(), [bx(6), yP + bh / 2, 0], color=KC, stroke_width=2.5)
        ref6 = M("ref 1", size=22, color=OC).move_to([bx(6) + 0.1, yP - 0.6, 0], aligned_edge=LEFT)
        ref5 = M("ref 1", size=22, color=OC).move_to(ref[5], aligned_edge=LEFT)
        cow = lab("写时复制", 26, RED, weight=BOLD).move_to(warn)
        w0 = Rectangle(width=bw / 16, height=bh - 0.12, stroke_width=0, fill_color=KC, fill_opacity=1)
        w1 = Rectangle(width=bw / 16, height=bh - 0.12, stroke_width=0, fill_color=VC, fill_opacity=1).move_to(slot13)
        self.sayq("写时复制：分支 0 拿到新块 6，分支 1 留在块 5。",
                  ([nb.animate.move_to([bx(6), yP, 0]), ReplacementTransform(warn, cow)], 0.9),
                  ([Transform(t0[5], n0), Transform(e0[5], e0n), Transform(ref[5], ref5), FadeIn(ref6)], 0.9),
                  ([FadeIn(w0.move_to(nb[0].get_left() + RIGHT * (bw * 13.5 / 16)), scale=1.6), Transform(slot13, w1)], 0.6),
                  extra=0.5)
        self.say("前 5 个满块只读不写，一直共享。",
                 *[Indicate(blocks[b], color=QC, scale_factor=1.05) for b in range(5)], run_time=1.0)
        self.wipe()

        # ---- prefix caching
        sw_ = 1.25
        sx = lambda b: -4.0 + sw_ / 2 + b * (sw_ + 0.1)
        ya, yb = 2.05, 1.1

        def preq(y, color, used):
            g_ = VGroup()
            for b in range(6):
                u = USED[b]
                r = RoundedRectangle(corner_radius=0.06, width=sw_, height=0.6, stroke_color=INK2, stroke_width=1.5,
                                     fill_color=PANEL2, fill_opacity=1).move_to([sx(b), y, 0])
                c0 = max(0, min(16, PFX_COMMON - b * 16))
                parts = VGroup(r)
                if c0 > 0:
                    parts.add(Rectangle(width=sw_ * c0 / 16, height=0.48, stroke_width=0, fill_color=VC, fill_opacity=0.6)
                              .move_to(r.get_left(), aligned_edge=LEFT))
                if u > c0:
                    parts.add(Rectangle(width=sw_ * (u - c0) / 16, height=0.48, stroke_width=0, fill_color=color, fill_opacity=0.6)
                              .move_to(r.get_left() + RIGHT * sw_ * c0 / 16, aligned_edge=LEFT))
                g_.add(parts)
            return g_
        RA, RB = preq(ya, KC, USED), preq(yb, OC, USED)
        la = lab("请求 A", 24, KC).move_to([sx(0) - sw_ / 2 - 0.2, ya, 0], aligned_edge=RIGHT)
        lb = lab("请求 B", 24, OC).move_to([sx(0) - sw_ / 2 - 0.2, yb, 0], aligned_edge=RIGHT)
        key = VGroup(Rectangle(width=0.4, height=0.3, stroke_width=0, fill_color=VC, fill_opacity=0.6),
                     lab("公共前缀 74 个 token（系统提示词）", 24, VC)).arrange(RIGHT, buff=0.15).move_to([0, 2.75, 0])
        self.say("前缀缓存：两个请求开头 74 个 token 相同。",
                 FadeIn(key), FadeIn(la), FadeIn(lb), FadeIn(RA), FadeIn(RB), run_time=1.0)
        full4 = SurroundingRectangle(VGroup(RA[:4], RB[:4]), color=VC, buff=0.08, stroke_width=3)
        half = SurroundingRectangle(VGroup(RA[4], RB[4]), color=RED, buff=0.08, stroke_width=3)
        f4t = lab("4 个满块 = 64 个 token：可共享", 24, VC).move_to([-1.9, 0.35, 0])
        hft = lab("后半段不同：不共享", 24, RED).move_to([sx(4) + 0.9, 0.35, 0])
        self.sayq("只有整块相同的满块能共享：前 4 块，64 个 token。",
                  ([Create(full4), FadeIn(f4t)], 0.7), ([Create(half), FadeIn(hft)], 0.6))
        hk = VGroup(lab("块的哈希键 = 从开头到这块末尾的全部 token", 26, OC),
                    lab("同样的字、不同的前文，K、V 也不同", 26, INK)).arrange(DOWN, buff=0.2).move_to([0, -1.4, 0])
        self.say("哈希键含全部前文：前文不同，K、V 也不同。",
                 FadeIn(hk, shift=UP * 0.1), run_time=0.8, extra=1.0)
        self.wipe()
        # tables and pool
        pw = 1.0
        px = lambda b: -5.1 + pw / 2 + b * (pw + 0.15)
        yA, yPl, yB = 2.2, 0.75, -0.7

        def tc(v, i, y, color):
            r = RoundedRectangle(corner_radius=0.06, width=0.62, height=0.46, stroke_color=color, stroke_width=1.8,
                                 fill_color=color, fill_opacity=0.15)
            return VGroup(r, M(str(v), size=22, color=INK).move_to(r)).move_to([px(v), y, 0])
        pool = VGroup()
        for b in range(10):
            c = VC if b < 4 else (KC if b < 7 else OC)
            r = RoundedRectangle(corner_radius=0.06, width=pw, height=0.55, stroke_color=c, stroke_width=2,
                                 fill_color=c, fill_opacity=0.25)
            pool.add(VGroup(r, T(f"块 {b}", size=22, color=INK).move_to(r)).move_to([px(b), yPl, 0]))
        ta = [tc(v, i, yA, KC) for i, v in enumerate(TAB_A)]
        tb = [tc(v, i, yB, OC) for i, v in enumerate(TAB_B)]
        ea = [Line(ta[i].get_bottom(), pool[v].get_top(), color=KC, stroke_width=2) for i, v in enumerate(TAB_A)]
        eb = [Line(tb[i].get_top(), pool[v].get_bottom(), color=OC, stroke_width=2) for i, v in enumerate(TAB_B)]
        la2 = lab("A 的表", 22, KC).move_to([px(0) - 0.65, yA, 0], aligned_edge=RIGHT)
        lb2 = lab("B 的表", 22, OC).move_to([px(0) - 0.65, yB, 0], aligned_edge=RIGHT)
        r3 = lab("块 0–3 引用计数 3：A、B、哈希表各一个", 24, VC).move_to([0, -1.45, 0])
        s29 = lab("B 的 prefill 只算 93 − 64 = 29 个 token；一共 10 块，不共享要 14 块", 24, OC, maxw=12.8).move_to([0, -2.1, 0])
        self.sayq("B 查表命中 4 块：只算 29 个 token，共 10 块而不是 14 块。",
                  ([FadeIn(pool), FadeIn(la2), *[FadeIn(m) for m in ta], *[Create(e) for e in ea],
                    FadeIn(lb2), *[FadeIn(m) for m in tb], *[Create(e) for e in eb], FadeIn(r3)], 1.4),
                  ([FadeIn(s29, shift=UP * 0.1), Indicate(VGroup(*pool[:4]), color=VC, scale_factor=1.04)], 0.9), extra=1.5)
        self.wipe()
        self.show_card("面试这样答：块共享。", interview(
            "物理块带引用计数，多张 block table 可以指向同一块",
            "往共享块写时才复制（copy-on-write），满块永远共享",
            "前缀缓存按满块哈希复用，键含全部前文；省 prefill、降 TTFT"))
        self.wipe()

    # ================================================================ 7
    def s_batch(self):
        self.section("连续批处理：按迭代调度", "7")
        cw, gp = 0.42, 0.05
        gx0 = -4.15
        cx = lambda t: gx0 + cw / 2 + t * (cw + gp)
        ys_s = [2.15, 1.68, 1.21, 0.74]
        ys_c = [-0.4, -0.87, -1.34, -1.81]

        def gcell(t, y, r, useful):
            if useful:
                c = RCOL[r]
                rr = RoundedRectangle(corner_radius=0.05, width=cw, height=cw, stroke_color=c, stroke_width=1.5,
                                      fill_color=c, fill_opacity=0.8)
                return VGroup(rr, M(str(r + 1), size=22, color=BG).move_to(rr)).move_to([cx(t), y, 0])
            rr = RoundedRectangle(corner_radius=0.05, width=cw, height=cw, stroke_color=RED, stroke_width=1.5,
                                  fill_color=RED, fill_opacity=0.12)
            return VGroup(rr).move_to([cx(t), y, 0])
        st = {}
        for s, t, r, u in ST_CELLS:
            st.setdefault(t, VGroup()).add(gcell(t, ys_s[s], r, u))
        ct = {}
        for s, t, r, u in CT_CELLS:
            ct.setdefault(t, VGroup()).add(gcell(t, ys_c[s], r, u))
        empty_c = VGroup(*[RoundedRectangle(corner_radius=0.05, width=cw, height=cw, stroke_color=LINE, stroke_width=1.5,
                                            fill_color=PANEL2, fill_opacity=1).move_to([cx(t), ys_c[s], 0])
                           for t in range(CT_T) for s in range(4)
                           if not any(s2 == s and t2 == t for s2, t2, _, _ in CT_CELLS)])
        tl = lab("静态批处理：4 个槽位，每批等最长的结束", 24, INK).move_to([gx0, 2.72, 0], aligned_edge=LEFT)
        cl = lab("连续批处理：每一步结束就调度一次", 24, INK).move_to([gx0, 0.17, 0], aligned_edge=LEFT)
        lens = lab("8 个请求，各要 2、7、3、5、4、2、6、3 步", 24, OC).move_to([gx0, 2.72, 0], aligned_edge=LEFT)
        idle = VGroup(RoundedRectangle(corner_radius=0.05, width=0.36, height=0.36, stroke_color=RED, stroke_width=1.5,
                                       fill_color=RED, fill_opacity=0.12), lab("空转", 22, RED)).arrange(RIGHT, buff=0.12)
        idle.move_to([cx(13) + 0.35, ys_s[0], 0], aligned_edge=LEFT)
        self.say("8 个请求，长短不一，最多同时跑 4 个。",
                 FadeIn(lens), run_time=0.6, extra=0.5)
        self.sayq("静态批处理：4 个一起跑，等最长的结束。",
                  ([ReplacementTransform(lens, tl)], 0.5),
                  ([LaggedStart(*[FadeIn(st[t]) for t in range(7)], lag_ratio=0.25)], 1.6), ([FadeIn(idle)], 0.4))
        s17 = lab("有用 17 / 28 格", 24, RED).move_to([cx(13) + 0.35, ys_s[2], 0], aligned_edge=LEFT)
        self.say("早结束的槽位空转：28 格只有 17 格有用。",
                 FadeIn(s17), *[Indicate(m, color=RED, scale_factor=1.05) for t in range(7) for m in st[t] if len(m) == 1],
                 run_time=1.0)
        sres = lab(f"{ST_T} 步，利用率 62%", 26, RED, weight=BOLD).move_to([cx(13) + 0.35, ys_s[3], 0], aligned_edge=LEFT)
        s5 = SurroundingRectangle(st[7][0], color=OC, buff=0.04, stroke_width=3)
        self.sayq("5 号要等到第 8 步：13 步，利用率 62%。",
                  ([LaggedStart(*[FadeIn(st[t]) for t in range(7, ST_T)], lag_ratio=0.25)], 1.4),
                  ([Create(s5), FadeOut(s17), FadeIn(sres)], 0.6))
        self.sayq("连续批处理：每步都调度，跑完立刻离开。",
                  ([FadeIn(cl)], 0.4), ([LaggedStart(*[FadeIn(ct[t]) for t in range(3)], lag_ratio=0.3)], 1.0))
        c5 = SurroundingRectangle([m for m in ct[2] if abs(m.get_center()[1] - ys_c[0]) < 1e-6][0],
                                  color=OC, buff=0.04, stroke_width=3)
        j5 = lab("5 号第 3 步就加入", 24, OC).move_to([cx(13) + 0.35, ys_c[0], 0], aligned_edge=LEFT)
        self.sayq("空位下一步就补上：5 号第 3 步就开始。",
                  ([Create(c5), FadeIn(j5)], 0.6),
                  ([LaggedStart(*[FadeIn(ct[t]) for t in range(3, CT_T)], lag_ratio=0.2), FadeIn(empty_c)], 1.6))
        cres = lab(f"{CT_T} 步，利用率 73%", 26, VC, weight=BOLD).move_to([cx(13) + 0.35, ys_c[3], 0], aligned_edge=LEFT)
        self.say("同样 8 个请求只要 11 步，利用率 73%。",
                 FadeIn(cres), run_time=0.7, extra=0.5)
        self.wipe()

        # ---- simulator numbers + why
        hd = lab("模拟 400 个请求，每秒到 8 个，最多并发 32", 26, INK).move_to([0, 2.65, 0])
        xs = [-3.0, 1.2, 4.4]
        colh = VGroup(lab("静态", 26, RED, weight=BOLD).move_to([xs[1], 1.95, 0]),
                      lab("连续", 26, VC, weight=BOLD).move_to([xs[2], 1.95, 0]))
        rows = []
        for k, (name, a, b) in enumerate(SIM):
            y = 1.3 - k * 0.65
            rows.append(VGroup(lab(name, 26, INK).move_to([xs[0], y, 0]), M(a, size=28, color=RED).move_to([xs[1], y, 0]),
                               M(b, size=28, color=VC).move_to([xs[2], y, 0])))
        self.sayq("放大到 400 个请求：吞吐约 1.9 倍，首 token 几乎不用等。",
                  ([FadeIn(hd), FadeIn(colh), FadeIn(rows[0])], 0.9), ([FadeIn(rows[1]), FadeIn(rows[2])], 0.9), extra=1.5)
        why = VGroup(lab("一步耗时 ≈ 10 ms + 0.05 ms × 本步 token 数", 26, OC),
                     VGroup(lab("batch 1：", 26, INK), M("10.05 ms", size=28, color=INK), lab("    batch 32：", 26, INK),
                            M("11.6 ms", size=28, color=INK)).arrange(RIGHT, buff=0.15)).arrange(DOWN, buff=0.25).move_to([0, -1.45, 0])
        self.say("固定成本占大头：batch 32 一步也只要 11.6 ms。",
                 FadeIn(why, shift=UP * 0.1), run_time=0.9, extra=0.5)
        self.wipe()

        # ---- sweep chart
        cx0, cx1, cy0, cy1 = -5.0, 1.4, -1.6, 2.3
        X = lambda r: cx0 + (r - 0) / 16 * (cx1 - cx0)
        Y = lambda v: cy0 + v / 1800 * (cy1 - cy0)
        axx = Line([cx0, cy0, 0], [cx1, cy0, 0], color=INK2, stroke_width=2)
        axy = Line([cx0, cy0, 0], [cx0, cy1, 0], color=INK2, stroke_width=2)
        xt = VGroup(*[M(str(r), size=20, color=INK).move_to([X(r), cy0 - 0.27, 0]) for r in RATES])
        yt = VGroup(*[M(str(v), size=20, color=INK).next_to([cx0, Y(v), 0], LEFT, buff=0.12) for v in (0, 500, 1000, 1500)])
        xtt = lab("每秒到达的请求数", 22, INK).move_to([(cx0 + cx1) / 2, -2.25, 0])
        ytt = lab("吞吐 token/s", 22, INK).move_to([cx0 + 0.9, cy1 + 0.35, 0])
        ls = VMobject(color=RED, stroke_width=4).set_points_as_corners([[X(r), Y(v), 0] for r, v in zip(RATES, THR_S)])
        lc = VMobject(color=VC, stroke_width=4).set_points_as_corners([[X(r), Y(v), 0] for r, v in zip(RATES, THR_C)])
        ds = VGroup(*[Dot([X(r), Y(v), 0], color=RED, radius=0.06) for r, v in zip(RATES, THR_S)])
        dc = VGroup(*[Dot([X(r), Y(v), 0], color=VC, radius=0.06) for r, v in zip(RATES, THR_C)])
        tx = 2.0
        n1 = lab("静态：卡在 500 出头", 26, RED).move_to([tx, 1.3, 0], aligned_edge=LEFT)
        n2 = lab("连续：一路涨到 1639", 26, VC).move_to([tx, 0.6, 0], aligned_edge=LEFT)
        self.say("到达率往上加：静态卡在 500 出头，连续涨到 1639。",
                 Create(axx), Create(axy), FadeIn(xt), FadeIn(yt), FadeIn(xtt), FadeIn(ytt),
                 Create(ls), FadeIn(ds), Create(lc), FadeIn(dc), FadeIn(n1), FadeIn(n2), run_time=1.6, extra=0.5)
        n3 = lab("前提：PagedAttention", 26, OC, weight=BOLD).move_to([tx, -0.4, 0], aligned_edge=LEFT)
        n4 = lab("长短不一的序列拼一批", 24, INK).move_to([tx, -0.95, 0], aligned_edge=LEFT)
        n5 = lab("显存按块随用随还", 24, INK).move_to([tx, -1.45, 0], aligned_edge=LEFT)
        self.say("前提是 PagedAttention：显存按块随用随还。",
                 FadeIn(n3), FadeIn(n4), FadeIn(n5), run_time=0.9)
        self.wipe()
        self.show_card("面试这样答：连续批处理。", interview(
            "静态批处理要等一批里最长的请求，输出长尾时槽位大量空转",
            "连续批处理按迭代调度：结束即走、空位即补，batch 一直满",
            "decode 加 batch 几乎免费：吞吐约 1.9 倍，首 token 不用排队"))
        self.wipe()
