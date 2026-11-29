import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import math
import os
import numpy as np


# ================================================================ numbers
def gelu(x):
    return 0.5 * x * (1 + math.erf(x / math.sqrt(2)))


def n2(v):
    """2-decimal number with a real minus sign."""
    return f"{v:.2f}".replace("-", "−")


def ni(v):
    return str(int(v)).replace("-", "−")


def pct(x):
    return f"{100 * x:.1f}%"


# ---- 1. why: memory of a 70B model (mixed-precision Adam: 2 + 2 + 4 + 4 + 4 bytes per parameter)
P70 = 70e9
W70_GB = P70 * 2 / 1e9
BYTES = [("bf16 权重", 2, QC), ("bf16 梯度", 2, VC), ("fp32 主权重", 4, OC), ("Adam m", 4, KC), ("Adam v", 4, SC)]
B_PER = sum(b for _, b, _ in BYTES)
ST70_GB = P70 * B_PER / 1e9
CARD = 80
assert W70_GB == 140 and B_PER == 16 and ST70_GB == 1120 and ST70_GB / CARD == 14
assert W70_GB / 8 == 17.5 and W70_GB / 16 == 8.75

# ---- 2. tiny MLP with TP = 2
X = np.array([1, 2, -1, 1])
W1 = np.array([[1, 0, 0, 1],
               [0, 0, 1, 0],
               [-1, 1, 1, -1],
               [0, 0, 0, 1]])
H = X @ W1
G = np.array([round(gelu(v), 2) for v in H])
W2 = np.array([[1, 0],
               [-1, 2],
               [1, 1],
               [0, -1]])
P0 = np.round(G[:2] @ W2[:2], 2)
P1 = np.round(G[2:] @ W2[2:], 2)
Y = np.round(G @ W2, 2)
assert list(H) == [2, -1, 1, 3]
assert int(X @ W1[:, 0]) == 1 * 1 + 2 * 0 + (-1) * (-1) + 1 * 0 == 2
assert [n2(v) for v in G] == ["1.95", "−0.16", "0.84", "3.00"]
assert np.allclose(P0, [1.95 * 1 + (-0.16) * (-1), 1.95 * 0 + (-0.16) * 2]) and np.allclose(P0, [2.11, -0.32])
assert np.allclose(P1, [0.84 * 1 + 3.00 * 0, 0.84 * 1 + 3.00 * (-1)]) and np.allclose(P1, [0.84, -2.16])
assert np.allclose(P0 + P1, Y) and np.allclose(Y, [2.95, -2.48])
# row-first counter-example: GPU0 holds X[:2], W1 rows 0-1; GPU1 holds X[2:], rows 2-3
RA = X[:2] @ W1[:2]
RB = X[2:] @ W1[2:]
assert list(RA) == [1, 0, 2, 1] and list(RB) == [1, -1, -1, 2] and list(RA + RB) == list(H)
assert f"{gelu(1):.2f}" == "0.84" and f"{2 * gelu(1):.2f}" == "1.68" and f"{gelu(2):.2f}" == "1.95"

# ---- 3. backward of f: dX = sum of each card's partial dX
DH = np.array([1, 0, 0, 1])
DX0 = DH[:2] @ W1[:, :2].T
DX1 = DH[2:] @ W1[:, 2:].T
assert list(DX0) == [1, 0, -1, 0] and list(DX1) == [1, 0, -1, 1]
assert list(DX0 + DX1) == list(DH @ W1.T) == [2, 0, -2, 1]
TOY_MSG = 2 * 8 * 128 * 4
assert TOY_MSG == 8192

# ---- 4. all-reduce = reduce-scatter + all-gather (toy, 2 cards, 4 sequence positions)
SA = np.array([1, 2, 3, 4])
SB = np.array([10, 20, 30, 40])
SS = SA + SB
assert list(SS) == [11, 22, 33, 44]
assert TOY_MSG // 2 == 4096

# ---- 5. TP comm estimate (7B, TP = 8, seq 4096, bf16)
MSG = 1 * 4096 * 4096 * 2
N_AR = 4 * 32
PER_GPU = N_AR * 2 * 7 / 8 * MSG
COMPUTE_MS = 6 * 6.7e9 * 4096 / 8 / (312e12 * 0.5) * 1e3
assert MSG == 32 * 2 ** 20 and N_AR == 128 and abs(PER_GPU / 1e9 - 7.5) < 0.05
LINKS = [("NVLink 300 GB/s", 300e9), ("IB NDR 50 GB/s", 50e9), ("IB HDR 25 GB/s", 25e9)]
COMM_MS = [PER_GPU / bw * 1e3 for _, bw in LINKS]
RATIO = [round(c / COMPUTE_MS, 1) for c in COMM_MS]
assert [round(x) for x in COMM_MS] == [25, 150, 301] and round(COMPUTE_MS) == 132 and RATIO == [0.2, 1.1, 2.3]


# ---- 6/7. pipeline schedule simulator (port of the tutorial's: F = 1, B = 2, interleaved chunks 1/v)
def schedule_ops(kind, p, m, v=1):
    ops = []
    for d in range(p):
        if kind == "GPipe":
            o = [("F", i, 0) for i in range(m)] + [("B", i, 0) for i in reversed(range(m))]
        elif kind == "1F1B":
            warm = min(p - d - 1, m)
            o = [("F", i, 0) for i in range(warm)]
            f, b = warm, 0
            while f < m:
                o += [("F", f, 0), ("B", b, 0)]; f += 1; b += 1
            o += [("B", i, 0) for i in range(b, m)]
        else:  # interleaved 1F1B (Megatron order), m must be a multiple of p
            assert m % p == 0
            tot = m * v

            def fwd_id(k):
                return ((k // (p * v)) * p + k % p, (k // p) % v)

            def bwd_id(k):
                mb, c = fwd_id(k)
                return mb, v - 1 - c
            warm = min((p - d - 1) * 2 + (v - 1) * p, tot)
            o = [("F",) + fwd_id(k) for k in range(warm)]
            f, b = warm, 0
            while f < tot:
                o += [("F",) + fwd_id(f), ("B",) + bwd_id(b)]; f += 1; b += 1
            o += [("B",) + bwd_id(k) for k in range(b, tot)]
        ops.append(o)
    return ops


def simulate(kind, p, m, v=1, tf=1.0, tb=2.0):
    ops = schedule_ops(kind, p, m, v)
    S = p * v
    tf_, tb_ = tf / v, tb / v
    done, t_dev, idx = {}, [0.0] * p, [0] * p
    timeline, live, peak = [[] for _ in range(p)], [0] * p, [0] * p
    remaining = sum(len(o) for o in ops)
    while remaining:
        prog = False
        for d in range(p):
            if idx[d] >= len(ops[d]):
                continue
            k, mb, c = ops[d][idx[d]]
            s = c * p + d
            if k == "F":
                ready = s == 0 or ("F", mb, s - 1) in done
                dep = done.get(("F", mb, s - 1), 0.0)
            else:
                ready = ("F", mb, s) in done and (s == S - 1 or ("B", mb, s + 1) in done)
                dep = max(done.get(("F", mb, s), 0.0), done.get(("B", mb, s + 1), 0.0))
            if not ready:
                continue
            dur = tf_ if k == "F" else tb_
            st = max(t_dev[d], dep)
            done[(k, mb, s)] = t_dev[d] = st + dur
            timeline[d].append((k, mb, c, st, dur)); idx[d] += 1; remaining -= 1; prog = True
            live[d] += 1 if k == "F" else -1
            peak[d] = max(peak[d], live[d])
        assert prog
    T = max(t_dev)
    return dict(timeline=timeline, total=T, bubble=1 - m * (tf + tb) / T, peak=[x / v for x in peak])


PP = 4
RES = {m: simulate("GPipe", PP, m) for m in (1, 4, 8, 16)}
for m, r in RES.items():
    assert abs(r["bubble"] - (PP - 1) / (m + PP - 1)) < 1e-12
    assert r["total"] == (m + PP - 1) * 3
assert pct(RES[1]["bubble"]) == "75.0%" and pct(RES[4]["bubble"]) == "42.9%"
assert pct(RES[8]["bubble"]) == "27.3%" and pct(RES[16]["bubble"]) == "15.8%" and RES[8]["total"] == 33
R_P8 = {m: simulate("GPipe", 8, m)["bubble"] for m in (16, 64)}
assert pct(R_P8[16]) == "30.4%" and pct(R_P8[64]) == "9.9%"
assert (PP - 1) * 3 == 9 and RES[8]["total"] - 8 * 3 == 9 and f"{(PP - 1) / 8:.1%}" == "37.5%"
R1F1B = simulate("1F1B", PP, 8)
assert R1F1B["total"] == 33 and R1F1B["peak"] == [4, 3, 2, 1] and RES[8]["peak"] == [8] * 4
RIL2 = simulate("交错", PP, 8, 2)
RIL4 = simulate("交错", PP, 8, 4)
assert RIL2["total"] == 28.5 and pct(RIL2["bubble"]) == "15.8%" and RIL2["peak"][0] == 5.5
assert pct(RIL4["bubble"]) == "8.6%"
for r, v in ((RIL2, 2), (RIL4, 4)):
    assert abs(r["bubble"] - ((PP - 1) / v) / (8 + (PP - 1) / v)) < 1e-12
assert PP + (PP - 1) / 2 == 5.5
# zero bubble, T_F = T_B = T_W = 1 (so the 1F1B backward = B + W = 2 matches the units above)
ZB_1F1B = (PP - 1) * (1 + 1 + 1)
ZB_H1 = (PP - 1) * (1 + 1 - 1)
assert ZB_1F1B == 9 == R1F1B["total"] - 8 * 3 and ZB_H1 == 3 and 2 * PP - 1 == 7
# real 4-stage run in the tutorial (KB of saved activations, GPipe vs 1F1B)
assert 9252 / 2 == 4626


def live_at(res, d, t):
    n = 0
    for k, mb, c, st, dur in res["timeline"][d]:
        if k == "F" and st <= t:
            n += 1
        if k == "B" and st + dur <= t:
            n -= 1
    return n


# ---- 8. 3D grid (Megatron order: tp fastest, then dp, pp outermost)
def coord(r, DP, TP):
    return r // (DP * TP), (r // TP) % DP, r % TP


C8 = [coord(r, 2, 2) for r in range(8)]
assert C8 == [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
for r, (pp, dp, tp) in enumerate(C8):
    assert r == pp * (2 * 2) + dp * 2 + tp


def groups(dim):
    other = [i for i in range(3) if i != dim]
    b = {}
    for r, c in enumerate(C8):
        b.setdefault(tuple(c[i] for i in other), []).append(r)
    return sorted(b.values())


assert groups(2) == [[0, 1], [2, 3], [4, 5], [6, 7]]
assert groups(1) == [[0, 2], [1, 3], [4, 6], [5, 7]]
assert groups(0) == [[0, 4], [1, 5], [2, 6], [3, 7]]
assert coord(13, 1, 8) == (1, 0, 5) and 13 == 1 * 8 + 0 * 8 + 5
# 70B on 64 x 80 GB: TP 8 (<= 8 KV heads), PP 2 (80 layers), DP 4
PER_CARD = 70e9 / (8 * 2)
NOZERO_GB = 16 * PER_CARD / 1e9
ZERO1_GB = (4 * PER_CARD + 12 * PER_CARD / 4) / 1e9
assert PER_CARD == 4.375e9 and NOZERO_GB == 70 and 4 * PER_CARD / 1e9 == 17.5
assert f"{12 * PER_CARD / 4 / 1e9:.1f}" == "13.1" and f"{ZERO1_GB:.1f}" == "30.6" and 80 % 2 == 0 and 8 % 8 == 0
assert 64 // (8 * 2) == 4 and 512 // (1 * 4) == 128 and 128 >= 4 * 2


# ================================================================ drawing helpers
def ints(row, w=0.62, fills=None, size=22):
    return matrix([[ni(v) for v in row]], w=w, size=size, fills=[fills] if fills else None)


def decs(row, w=1.05, fills=None, size=22):
    return matrix([[n2(v) for v in row]], w=w, size=size, fills=[fills] if fills else None)


def timeline_mob(res, u, x0, ys, rowh=0.42, size=22):
    bgs, blocks = VGroup(), []
    W = res["total"] * u
    for d, y in enumerate(ys):
        bg = Rectangle(width=W, height=rowh, stroke_width=0, fill_color=RED, fill_opacity=0.22)
        bg.move_to([x0 + W / 2, y, 0])
        bgs.add(bg)
    for d, ev in enumerate(res["timeline"]):
        for k, mb, c, st, dur in ev:
            col = QC if k == "F" else KC
            r = Rectangle(width=dur * u - 0.03, height=rowh - 0.04, stroke_color=BG, stroke_width=1,
                          fill_color=col, fill_opacity=0.92 if c == 0 else 0.45)
            r.move_to([x0 + (st + dur / 2) * u, ys[d], 0])
            g = VGroup(r)
            if dur * u >= 0.28:
                g.add(M(str(mb), size=size, color=BG).move_to(r))
            blocks.append((st, g))
    blocks.sort(key=lambda z: z[0])
    return bgs, VGroup(*[b for _, b in blocks])


def row_labels(ys, x=-5.85, size=22):
    return VGroup(*[M(f"GPU{d}", size=size, color=INK).move_to([x, y, 0]) for d, y in enumerate(ys)])


def line(text, y, size=24, color=INK, mono=False):
    t = M(text, size=size, color=color) if mono else T(text, size=size, color=color)
    return t.move_to([0, y, 0])


def callout(lines, y, color=RED, x=0.0):
    g = VGroup(*lines).arrange(DOWN, buff=0.16)
    b = SurroundingRectangle(g, color=color, buff=0.2, corner_radius=0.12, stroke_width=2)
    out = VGroup(b, g)
    out.move_to([x, y, 0])
    return out


def interview(text, y, size=26):
    return T(text, size=size, color=OC, weight=BOLD).move_to([0, y, 0])


GPU_C = [QC, KC, VC, PURPLE]


class TPPPVideo(Explainer):
    VIDEO_NAME = "tppp"

    # ---------------- layout check (only when LAYOUT_LOG is set): bounds, text size, text-text overlaps
    def _check(self, tag):
        path = os.environ.get("LAYOUT_LOG")
        if not path:
            return
        skip = {id(self.cap), id(self.sec)}
        texts, out = [], []
        for m in self.mobjects:
            if id(m) in skip:
                continue
            fam = [s for s in m.get_family() if isinstance(s, Text)]
            vis = [s for s in fam if s.get_fill_opacity() > 0.05 and s.width > 1e-3]
            if m.width > 1e-3 and (vis or not fam):
                l, r = m.get_left()[0], m.get_right()[0]
                b, t = m.get_bottom()[1], m.get_top()[1]
                if l < -6.65 or r > 6.65 or b < -2.6 or t > 3.05:
                    out.append(f"BOUNDS {l:.2f},{r:.2f},{b:.2f},{t:.2f} {type(m).__name__} "
                               f"{[s.text for s in vis][:3]}")
            for s in vis:
                if s.font_size < 21.5:
                    out.append(f"SMALL {s.font_size:.1f} {s.text!r}")
                texts.append(s)
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                a, c = texts[i], texts[j]
                ox = min(a.get_right()[0], c.get_right()[0]) - max(a.get_left()[0], c.get_left()[0])
                oy = min(a.get_top()[1], c.get_top()[1]) - max(a.get_bottom()[1], c.get_bottom()[1])
                if ox > 0.02 and oy > 0.02:
                    out.append(f"OVERLAP {a.text!r} / {c.text!r}")
        if out:
            with open(path, "a") as f:
                f.write(f"--- [{self.renderer.time:.1f}s] {tag}\n" + "\n".join(sorted(set(out))) + "\n")

    def say(self, text, *anims, **kw):
        super().say(text, *anims, **kw)
        self._check(text)

    def play_more(self, *anims, run_time=1.0):
        super().play_more(*anims, run_time=run_time)
        self._check("[play_more]")

    def construct(self):
        secs = [self.sec_why, self.sec_mlp, self.sec_fg, self.sec_attn_sp, self.sec_node,
                self.sec_pipe, self.sec_1f1b, self.sec_3d]
        want = os.environ.get("SECS")
        want = {int(s) for s in want.split(",")} if want else None
        if want is None:
            self.title_card("张量并行与流水线并行",
                            "为什么要切模型、TP 怎么切一层、PP 的 bubble、3D 并行怎么配")
        for i, f in enumerate(secs, 1):
            if want is None or i in want:
                f()
        if want is None:
            self.end_card([
                "每参数 16 字节：70B 训练要 1120 GB，必须切模型",
                "MLP 先列后行：中间不通信，前向 1 次 all-reduce",
                "每层前向 2 次、反向 2 次 all-reduce：TP 留在机内",
                "序列并行 = RS + AG：通信不变，norm 激活降到 1/N",
                "bubble = (p−1)/(m+p−1)：1F1B 不改它，激活 m → p",
                "TP 机内、PP 跨机、DP 最外层：编号 TP 变化最快",
            ])

    # ============================================================ 1
    def sec_why(self):
        self.section("为什么要把模型切开", "1")
        s, x0 = 7.4 / 1120, -2.6
        rows = {}
        for key, txt, val, c, y in [("card", "一张卡的显存", CARD, VC, 2.5),
                                    ("w", "70B 的 bf16 权重", W70_GB, QC, 1.8),
                                    ("all", "70B 训练的全部状态", ST70_GB, KC, 1.1)]:
            lab = T(txt, size=24, color=INK).move_to([x0 - 0.2, y, 0], aligned_edge=RIGHT)
            bar = Rectangle(width=val * s, height=0.46, stroke_width=0, fill_color=c, fill_opacity=0.85)
            bar.move_to([x0 + val * s / 2, y, 0])
            v = M(f"{val:g} GB", size=24, color=c).next_to(bar, RIGHT, buff=0.15)
            rows[key] = (lab, bar, v)

        def show(key):
            lab, bar, v = rows[key]
            return [FadeIn(lab), GrowFromEdge(bar, LEFT), FadeIn(v)]
        self.say("先算账：一张训练卡大约 80 GB 显存", *show("card"), run_time=1.0)
        xc = x0 + CARD * s
        dl = DashedLine([xc, 2.85, 0], [xc, 0.75, 0], color=VC, stroke_width=3, dash_length=0.08)
        self.say("70B 光是 bf16 权重就要 140 GB，一张卡放不下", *show("w"), Create(dl), run_time=1.0)

        unit, xs = 0.75, -0.75 * 16 / 2
        segs = VGroup()
        for name, b, c in BYTES:
            w = b * unit
            r = RoundedRectangle(corner_radius=0.06, width=w - 0.06, height=1.0, stroke_color=c, stroke_width=2,
                                 fill_color=c, fill_opacity=0.2).move_to([xs + w / 2, -0.35, 0])
            t1 = T(name, size=22, color=INK)
            t2 = M(f"{b} B", size=22, color=c)
            VGroup(t1, t2).arrange(DOWN, buff=0.1).move_to(r)
            segs.add(VGroup(r, t1, t2))
            xs += w
        sumlab = T("2 + 2 + 4 + 4 + 4 = 每个参数 16 字节", size=26, color=OC, weight=BOLD).move_to([0, -1.3, 0])
        self.say("训练还要梯度、fp32 主权重和 Adam 的 m、v",
                 LaggedStart(*[FadeIn(g, shift=UP * 0.15) for g in segs], lag_ratio=0.2), FadeIn(sumlab),
                 run_time=1.8, extra=0.5)
        self.say("每参数 16 字节：70B 要 1120 GB，是一张卡的 14 倍", *show("all"), run_time=1.2)
        no = T("纯数据并行：每张卡都要放下 1120 GB → 不可能", size=26, color=RED, weight=BOLD).move_to([0, -2.05, 0])
        self.say("纯数据并行每卡放一整份：走不通", FadeIn(no, shift=UP * 0.15), run_time=0.8)
        self.wipe()

        pans = VGroup()
        for i, c in enumerate(GPU_C):
            p = RoundedRectangle(corner_radius=0.12, width=2.9, height=2.0, stroke_color=c, stroke_width=2,
                                 fill_color=c, fill_opacity=0.08)
            t0 = M(f"GPU{i}", size=24, color=c)
            t1 = T("存：1/4 的参数", size=22, color=VC)
            t2 = T("算：完整的每一层", size=22, color=KC)
            VGroup(t0, t1, t2).arrange(DOWN, buff=0.22).move_to(p)
            pans.add(VGroup(p, t0, t1, t2))
        pans.arrange(RIGHT, buff=0.3).move_to([0, 1.5, 0])
        zl = T("ZeRO / FSDP 只切了存储：单层的计算和激活都没变小", size=26, color=INK).move_to([0, -0.2, 0])
        self.say("ZeRO-3 切开了存储，但每张卡仍要算完整的一层",
                 LaggedStart(*[FadeIn(p, shift=UP * 0.15) for p in pans], lag_ratio=0.15), FadeIn(zl), run_time=1.4)
        self.wipe()

        ys = [1.9, 1.3, 0.7, 0.1]
        tpt = T("张量并行 TP：一层内部切开", size=24, color=INK, weight=BOLD).move_to([-3.3, 2.6, 0])
        ppt = T("流水线并行 PP：按层切开", size=24, color=INK, weight=BOLD).move_to([3.3, 2.6, 0])
        tpg, ppg = VGroup(), VGroup()
        for li, y in enumerate(ys):
            tpg.add(T(f"层 {li + 1}", size=22, color=INK2).move_to([-5.95, y, 0]))
            for k in range(4):
                r = Rectangle(width=1.06, height=0.42, stroke_color=BG, stroke_width=2, fill_color=GPU_C[k],
                              fill_opacity=0.75).move_to([-5.5 + 0.55 + 1.1 * k, y, 0])
                tpg.add(r)
                if li == 0:
                    tpg.add(M(f"GPU{k}", size=22, color=BG).move_to(r))
            ppg.add(T(f"层 {li + 1}", size=22, color=INK2).move_to([1.05, y, 0]))
            r = Rectangle(width=4.4, height=0.42, stroke_color=BG, stroke_width=2, fill_color=GPU_C[li],
                          fill_opacity=0.75).move_to([3.7, y, 0])
            ppg.add(r, M(f"GPU{li}", size=22, color=BG).move_to(r))
        self.say("所以要切模型本身：层内切是 TP，按层切是 PP",
                 FadeIn(tpt), FadeIn(ppt), LaggedStart(FadeIn(tpg), FadeIn(ppg), lag_ratio=0.4), run_time=1.6)
        l1 = T("TP = 8 → 每卡权重 17.5 GB", size=24, color=QC).move_to([-3.3, -0.65, 0])
        l2 = T("再加 PP = 2 → 每卡权重 8.75 GB", size=24, color=KC).move_to([3.3, -0.65, 0])
        self.say("TP = 8 每卡 17.5 GB；再加 PP = 2 只要 8.75 GB",
                 FadeIn(l1, shift=UP * 0.1), FadeIn(l2, shift=UP * 0.1), run_time=1.0)
        ans = interview("面试答法：训练每参数约 16 字节；单卡、单机放不下，才切模型本身", -1.75)
        self.say("面试答法：每参数 16 字节，放不下才切模型", FadeIn(ans, shift=UP * 0.15), run_time=0.8)
        self.wipe()

    # ============================================================ 2
    def sec_mlp(self):
        self.section("MLP：先按列切，再按行切", "2")
        form = T("Y = GeLU(X·W1)·W2      两张卡：TP = 2", size=28, color=INK).move_to([0.4, 2.72, 0])
        Yc = 0.85
        mx = ints(X).move_to([-4.75, Yc, 0])
        colf = [heat(QC, 0.55)] * 2 + [heat(KC, 0.55)] * 2
        mw = matrix([[ni(v) for v in row] for row in W1], size=22, fills=[colf] * 4).move_to([-0.95, Yc, 0])
        mh = ints(H, fills=colf).move_to([3.25, Yc, 0])
        dot = T("·", size=36).move_to([-2.75, Yc, 0])
        eq = T("=", size=30).move_to([1.25, Yc, 0])
        lx = T("X", size=24, color=XC).next_to(mx, UP, buff=0.3)
        lw = T("W1", size=24, color=INK).next_to(mw, UP, buff=0.2)
        lh = T("h = X·W1", size=24, color=INK).next_to(mh, UP, buff=0.3)
        left = VGroup(*[row[:2] for row in mw]); right = VGroup(*[row[2:] for row in mw])
        self.say("一个 MLP：Y = GeLU(X·W1)·W2，两张卡做 TP",
                 FadeIn(form), FadeIn(mx), FadeIn(lx), FadeIn(mw), FadeIn(lw), FadeIn(dot), run_time=1.0)
        cut = DashedLine([-0.95, Yc + 1.2, 0], [-0.95, Yc - 1.2, 0], color=INK, stroke_width=3, dash_length=0.1)
        g0 = T("GPU0", size=24, color=QC, weight=BOLD)
        g1 = T("GPU1", size=24, color=KC, weight=BOLD)
        g0.next_to(left, DOWN, buff=0.25).shift(LEFT * 0.2)
        g1.next_to(right, DOWN, buff=0.25).shift(RIGHT * 0.2)
        self.say("W1 按列切：左两列给 GPU0，右两列给 GPU1",
                 Succession(Create(cut, run_time=0.6),
                            AnimationGroup(left.animate.shift(LEFT * 0.2), right.animate.shift(RIGHT * 0.2), FadeOut(cut),
                                           FadeIn(g0), FadeIn(g1), run_time=0.9)), run_time=1.5)
        hl, hr = mh[0][:2], mh[0][2:]
        self.say("每张卡拿完整的 X，各算 h 的两列",
                 Succession(AnimationGroup(FadeIn(eq), FadeIn(lh), TransformFromCopy(left, hl),
                                           TransformFromCopy(right, hr), run_time=1.4),
                            AnimationGroup(hl.animate.shift(LEFT * 0.12), hr.animate.shift(RIGHT * 0.12), run_time=0.4)),
                 run_time=1.8)
        c0 = SurroundingRectangle(VGroup(*[row[0] for row in mw]), color=WHITE, buff=0.05, stroke_width=3)
        h0 = SurroundingRectangle(mh[0][0], color=WHITE, buff=0.05, stroke_width=3)
        wk = M("h[0] = 1·1 + 2·0 + (−1)·(−1) + 1·0 = 2", size=24, color=INK).move_to([-0.6, -1.65, 0])
        self.say("比如 h[0]：X 点乘 W1 的第 0 列，得 2", Create(c0), Create(h0), FadeIn(wk), run_time=1.0, extra=0.8)
        mg = decs(G, fills=[heat(QC, 0.85)] * 2 + [heat(KC, 0.85)] * 2).move_to([3.25, Yc - 1.35, 0])
        mg[0][:2].shift(LEFT * 0.12); mg[0][2:].shift(RIGHT * 0.12)
        ga = arrow(mh.get_bottom() + DOWN * 0.02, mg.get_top() + UP * 0.02, color=OC)
        gl = T("GeLU", size=22, color=OC).next_to(ga, RIGHT, buff=0.12)
        self.say("GeLU 逐元素，只在自己的列上算，不用通信",
                 FadeOut(c0), FadeOut(h0), FadeOut(wk), GrowArrow(ga), FadeIn(gl), TransformFromCopy(mh, mg),
                 run_time=1.2)
        self.wipe()

        # ---- W2 by rows
        Y0, Y1 = 1.9, 0.55
        w2f = [[heat(QC, 0.55)] * 2] * 2 + [[heat(KC, 0.55)] * 2] * 2
        mw2 = matrix([[ni(v) for v in row] for row in W2], size=22, fills=w2f).move_to([-2.3, 1.2, 0])
        lw2 = T("W2", size=24, color=INK).next_to(mw2, UP, buff=0.2)
        top, bot = VGroup(*mw2[:2]), VGroup(*mw2[2:])
        ga0 = decs(G[:2], fills=[heat(QC, 0.85)] * 2).move_to([-4.6, Y0, 0])
        ga1 = decs(G[2:], fills=[heat(KC, 0.85)] * 2).move_to([-4.6, Y1, 0])
        d0 = T("·", size=36).move_to([-3.3, Y0, 0]); d1 = T("·", size=36).move_to([-3.3, Y1, 0])
        lg0 = M("GPU0", size=22, color=QC).move_to([-6.2, Y0, 0])
        lg1 = M("GPU1", size=22, color=KC).move_to([-6.2, Y1, 0])
        self.say("W2 按行切：上两行给 GPU0，正好接住它的两列 h",
                 Succession(AnimationGroup(FadeIn(mw2), FadeIn(lw2), run_time=0.7),
                            AnimationGroup(FadeOut(lw2), top.animate.move_to([-2.3, Y0, 0]), bot.animate.move_to([-2.3, Y1, 0]),
                                           FadeIn(ga0), FadeIn(ga1), FadeIn(d0), FadeIn(d1), FadeIn(lg0), FadeIn(lg1),
                                           run_time=1.2)), run_time=1.9)
        e0 = T("=", size=30).move_to([-1.25, Y0, 0]); e1 = T("=", size=30).move_to([-1.25, Y1, 0])
        mp0 = decs(P0, fills=[heat(QC, 0.85)] * 2).move_to([0.2, Y0, 0])
        mp1 = decs(P1, fills=[heat(KC, 0.85)] * 2).move_to([0.2, Y1, 0])
        lp = T("部分和", size=22, color=INK).next_to(mp0, UP, buff=0.2)
        wk0 = M("GPU0  1.95·[1, 0] + (−0.16)·[−1, 2] = [2.11, −0.32]", size=22, color=QC).move_to([-6.2, -0.6, 0], aligned_edge=LEFT)
        wk1 = M("GPU1  0.84·[1, 1] + 3.00·[0, −1]   = [0.84, −2.16]", size=22, color=KC).move_to([-6.2, -1.1, 0], aligned_edge=LEFT)
        self.say("每张卡乘完，得到一个部分和",
                 FadeIn(e0), FadeIn(e1), FadeIn(mp0), FadeIn(mp1), FadeIn(lp), FadeIn(wk0), FadeIn(wk1),
                 run_time=1.2, extra=1.2)
        my = decs(Y, fills=[heat(OC, 0.8)] * 2).move_to([4.4, 1.25, 0])
        a0 = arrow(mp0.get_right(), my.get_left() + UP * 0.1, color=OC)
        a1 = arrow(mp1.get_right(), my.get_left() + DOWN * 0.1, color=OC)
        lar = T("all-reduce 求和", size=22, color=OC).next_to(my, UP, buff=0.3)
        sums = VGroup(M("2.11 + 0.84 = 2.95", size=22, color=INK),
                      M("−0.32 − 2.16 = −2.48", size=22, color=INK)).arrange(DOWN, buff=0.14, aligned_edge=RIGHT)
        sums.next_to(my, DOWN, buff=0.3)
        chk = T("不切直接算：[1.95, −0.16, 0.84, 3.00]·W2 = [2.95, −2.48]，一模一样", size=22, color=VC)
        chk.move_to([0, -1.85, 0])
        self.say("一次 all-reduce 相加，和不切时完全一样",
                 Succession(AnimationGroup(GrowArrow(a0), GrowArrow(a1), FadeIn(lar), FadeIn(my), FadeIn(sums), run_time=1.4),
                            FadeIn(chk, shift=UP * 0.15, run_time=0.6)), run_time=2.0, extra=0.5)
        self.wipe()

        # ---- counter-example: W1 by rows first
        ya, yb = 1.6, 0.05
        hd = VGroup(T("X 的一半", size=22, color=XC).move_to([-4.5, 2.55, 0]),
                    T("W1 的两行", size=22, color=INK).move_to([-1.6, 2.55, 0]),
                    T("h 的部分和", size=22, color=INK).move_to([2.05, 2.55, 0]))
        parts = VGroup()
        res = []
        for i, (y, xs_, ws, rr, c) in enumerate([(ya, X[:2], W1[:2], RA, QC), (yb, X[2:], W1[2:], RB, KC)]):
            gl_ = M(f"GPU{i}", size=22, color=c).move_to([-6.05, y, 0])
            mxs = ints(xs_, fills=[heat(c, 0.5)] * 2).move_to([-4.5, y, 0])
            dt = T("·", size=36).move_to([-3.45, y, 0])
            mws = matrix([[ni(v) for v in row] for row in ws], size=22, fills=[[heat(c, 0.5)] * 4] * 2).move_to([-1.6, y, 0])
            eqs = T("=", size=30).move_to([0.1, y, 0])
            mr = ints(rr, fills=[heat(c, 0.8)] * 4).move_to([2.05, y, 0])
            parts.add(VGroup(gl_, mxs, dt, mws, eqs))
            res.append(mr)
        self.say("反过来先按行切 W1：每卡只算出 h 的部分和",
                 Succession(AnimationGroup(FadeIn(hd), FadeIn(parts), run_time=1.0),
                            AnimationGroup(TransformFromCopy(parts[0][3], res[0]), TransformFromCopy(parts[1][3], res[1]),
                                           run_time=1.0)), run_time=2.0)
        srow = M("[1, 0, 2, 1] + [1, −1, −1, 2] = [2, −1, 1, 3]", size=24, color=INK).move_to([0, -0.95, 0])
        r0 = SurroundingRectangle(res[0][0][0], color=RED, buff=0.05, stroke_width=3)
        r1 = SurroundingRectangle(res[1][0][0], color=RED, buff=0.05, stroke_width=3)
        bad = T("GeLU(1) + GeLU(1) = 0.84 + 0.84 = 1.68   ≠   GeLU(2) = 1.95", size=24, color=RED, weight=BOLD)
        bad.move_to([0, -1.6, 0])
        self.say("GeLU 非线性：GeLU(1) + GeLU(1) = 1.68 ≠ GeLU(2) = 1.95",
                 FadeIn(srow), Create(r0), Create(r1), FadeIn(bad, shift=UP * 0.1), run_time=1.2, extra=0.5)
        two = T("先行后列：GeLU 前 1 次 all-reduce + 输出再 1 次 all-gather", size=24, color=OC).move_to([0, -2.25, 0])
        self.say("所以 GeLU 前就要通信，输出还要再拼一次：翻倍",
                 FadeIn(two, shift=UP * 0.15), run_time=0.8)
        self.wipe()

        sw = VGroup(M("SwiGLU：Y = down( SiLU(X·Wg) ⊙ (X·Wu) )", size=26, color=INK),
                    T("gate、up 用同一组列下标列切；SiLU 和 ⊙ 都逐元素，不用通信", size=24, color=INK),
                    T("down 行切 + 1 次 all-reduce", size=24, color=INK),
                    T("玩具模型 TP = 2：每卡 gate、up 是 [224, 128]，down 是 [128, 224]", size=24, color=VC)
                    ).arrange(DOWN, buff=0.35).move_to([0, 1.5, 0])
        self.say("SwiGLU 同理：gate、up 同一组列切，逐元素不通信",
                 LaggedStart(*[FadeIn(s_, shift=UP * 0.1) for s_ in sw], lag_ratio=0.3), run_time=1.6, extra=0.5)
        ans = interview("面试答法：先列后行，中间不通信，前向只要 1 次 all-reduce", -0.9)
        self.say("面试答法：先列后行，前向只要 1 次 all-reduce", FadeIn(ans, shift=UP * 0.15), run_time=0.8)
        self.wipe()

    # ============================================================ 3
    def sec_fg(self):
        self.section("f 和 g：前向、反向各几次通信", "3")
        yc = 1.25
        xb = box(0.75, 0.7, color=XC, label="X", size=24).move_to([-6.0, yc, 0])
        fb = box(0.8, 0.7, color=PURPLE, fill_opacity=0.3, label="f", size=26).move_to([-4.75, yc, 0])
        gb = box(0.8, 0.7, color=OC, fill_opacity=0.3, label="g", size=26).move_to([3.75, yc, 0])
        yb = box(0.75, 0.7, color=OC, label="Y", size=24).move_to([5.6, yc, 0])
        lanes = VGroup()
        for i, (c, y) in enumerate([(QC, 2.05), (KC, 0.45)]):
            pnl = RoundedRectangle(corner_radius=0.12, width=6.7, height=0.95, stroke_color=c, stroke_width=2,
                                   fill_color=c, fill_opacity=0.07).move_to([-0.5, y, 0])
            nm = M(f"GPU{i}", size=22, color=c).move_to([-3.3, y, 0])
            b1 = box(1.9, 0.6, color=c, label="X·W1 列切", size=22).move_to([-1.6, y, 0])
            b2 = box(1.2, 0.6, color=OC, label="GeLU", size=22).move_to([0.25, y, 0])
            b3 = box(1.6, 0.6, color=c, label="·W2 行切", size=22).move_to([1.85, y, 0])
            lanes.add(VGroup(pnl, nm, b1, b2, b3))
        fw = VGroup(arrow(xb.get_right(), fb.get_left(), buff=0.05),
                    arrow(fb.get_right(), lanes[0][0].get_left(), buff=0.05),
                    arrow(fb.get_right(), lanes[1][0].get_left(), buff=0.05),
                    arrow(lanes[0][0].get_right(), gb.get_left(), buff=0.05),
                    arrow(lanes[1][0].get_right(), gb.get_left(), buff=0.05),
                    arrow(gb.get_right(), yb.get_left(), buff=0.05))
        self.say("f 是 TP 区的入口，g 是出口",
                 FadeIn(xb), FadeIn(fb), FadeIn(lanes), FadeIn(gb), FadeIn(yb), FadeIn(fw), run_time=1.4)
        ff = T("前向：恒等", size=22, color=PURPLE).move_to([-5.2, 0.45, 0])
        gf = T("前向：all-reduce", size=22, color=OC).move_to([4.5, 0.45, 0])
        self.say("前向：f 什么都不做，g 把部分和加起来",
                 FadeIn(ff), FadeIn(gf),
                 *[ShowPassingFlash(a.copy().set_color(WHITE).set_stroke(width=6), time_width=0.6) for a in fw],
                 Indicate(gb, color=OC), run_time=1.4)
        gbk = T("反向：恒等", size=22, color=OC).move_to([4.5, 0.02, 0])
        self.say("反向：dY 每卡本来就有，g 的反向是恒等",
                 FadeIn(gbk), Indicate(gb, color=OC), run_time=1.0)
        fbk = T("反向：all-reduce", size=22, color=PURPLE).move_to([-5.2, 0.02, 0])
        self.say("f 的反向要 all-reduce：dX 是两卡贡献之和",
                 FadeIn(fbk), Indicate(fb, color=PURPLE), run_time=1.0)

        la = T("设 h 的梯度 dh = [1, 0, 0, 1]", size=24, color=INK).move_to([-6.2, -0.7, 0], aligned_edge=LEFT)
        lb = M("GPU0  dX = 1·W1[:,0] + 0·W1[:,1] = [1, 0, −1, 0]", size=22, color=QC).move_to([-6.2, -1.25, 0], aligned_edge=LEFT)
        lc = M("GPU1  dX = 0·W1[:,2] + 1·W1[:,3] = [1, 0, −1, 1]", size=22, color=KC).move_to([-6.2, -1.75, 0], aligned_edge=LEFT)
        self.say("设 dh = [1, 0, 0, 1]：两张卡各算一份 dX",
                 FadeIn(la), FadeIn(lb), FadeIn(lc), run_time=1.2, extra=1.0)
        ld = T("f 的反向 all-reduce：[2, 0, −2, 1]，正好等于不切时的 dh·W1ᵀ", size=24, color=VC).move_to(
            [-6.2, -2.3, 0], aligned_edge=LEFT)
        self.say("相加得 [2, 0, −2, 1]，正是不切时的 dh·W1ᵀ", FadeIn(ld, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()

        names = [("f", PURPLE), ("注意力", QC), ("g", OC), ("f", PURPLE), ("MLP", VC), ("g", OC)]
        flow = VGroup()
        for nme, c in names:
            w = 0.8 if len(nme) == 1 else 1.7
            flow.add(box(w, 0.7, color=c, fill_opacity=0.2, label=nme, size=24))
        flow.arrange(RIGHT, buff=0.42).move_to([0, 2.4, 0])
        fa = VGroup(*[arrow(flow[i].get_right(), flow[i + 1].get_left(), color=INK2, buff=0.05) for i in range(5)])
        cnt = T("每层：前向 2 次 + 反向 2 次 all-reduce", size=28, color=INK, weight=BOLD).move_to([0, 1.55, 0])
        self.say("一层两个 TP 块：前向 2 次、反向 2 次",
                 FadeIn(flow), FadeIn(fa), FadeIn(cnt, shift=UP * 0.1), run_time=1.2)
        m1 = T("每次消息 b × s × h：玩具模型 2 × 8 × 128 × 4 B = 8192 B", size=24, color=INK).move_to([0, 0.75, 0])
        m2 = T("实测 TP = 2 的 MLP：前向 1 次、反向 1 次，各 8192 B", size=24, color=VC).move_to([0, 0.15, 0])
        self.say("每次消息 b×s×h：玩具模型实测 8192 B",
                 FadeIn(m1), FadeIn(m2), run_time=1.0, extra=0.5)
        d1 = T("PyTorch 把 gate、up 各包成一个列切层：反向各 all-reduce 一次，实测 3 次", size=24, color=KC).move_to([0, -0.6, 0])
        d2 = T("Megatron 把 gate、up 合成一个 linear_fc1：回到 2 次", size=24, color=VC).move_to([0, -1.2, 0])
        self.say("gate、up 分开包实测 3 次；Megatron 合成一层省 1 次",
                 FadeIn(d1, shift=UP * 0.1), FadeIn(d2, shift=UP * 0.1), run_time=0.8, extra=0.8)
        ans = interview("面试答法：f 前向恒等、反向 all-reduce，g 正好相反；每层共 4 次", -2.05)
        self.say("面试答法：f、g 互为共轭，每层 4 次 all-reduce", FadeIn(ans, shift=UP * 0.15), run_time=0.8)
        self.wipe()

    # ============================================================ 4
    def sec_attn_sp(self):
        self.section("注意力按头切，序列并行再省激活", "4")
        xin = box(4.6, 0.6, color=XC, fill_opacity=0.15, label="X：每张卡都有完整的一份", size=22).move_to([0, 2.6, 0])
        pans = VGroup()
        for i, (c, xs) in enumerate([(QC, -3.2), (KC, 3.2)]):
            pnl = RoundedRectangle(corner_radius=0.15, width=5.4, height=2.3, stroke_color=c, stroke_width=2,
                                   fill_color=c, fill_opacity=0.07).move_to([xs, 0.55, 0])
            nm = T(f"GPU{i}", size=24, color=c, weight=BOLD).next_to(pnl, UP, buff=0.08).align_to(pnl, LEFT).shift(RIGHT * 0.15)
            hs = VGroup(box(1.2, 0.55, color=QC, label=f"Q 头 {2 * i}", size=22),
                        box(1.2, 0.55, color=QC, label=f"Q 头 {2 * i + 1}", size=22),
                        box(1.2, 0.55, color=VC, label=f"KV 头 {i}", size=22)).arrange(RIGHT, buff=0.2)
            hs.move_to([xs, 1.2, 0])
            l1 = T("q/k/v 按列切 = 分到自己的头", size=22, color=INK).move_to([xs, 0.45, 0])
            l2 = T("o_proj 按行切 → 部分和", size=22, color=INK).move_to([xs, -0.15, 0])
            pans.add(VGroup(pnl, nm, hs, l1, l2))
        self.say("注意力按头切：各个头互相独立，q/k/v 列切就是分头",
                 FadeIn(xin), FadeIn(pans[0]), FadeIn(pans[1]), run_time=1.4, extra=0.5)
        outb = box(4.6, 0.6, color=OC, fill_opacity=0.18, label="g：all-reduce 求和 → 输出", size=22).move_to([0, -1.45, 0])
        ao = [arrow(pans[i][0].get_bottom(), outb.get_top(), color=OC) for i in range(2)]
        self.say("o_proj 行切出部分和，再一次 all-reduce",
                 *[GrowArrow(a) for a in ao], FadeIn(outb), run_time=1.0)
        shp = T("每卡权重：q [64, 128]   k、v [32, 128]   o [128, 64]", size=24, color=VC).move_to([0, -2.2, 0])
        self.say("玩具模型 TP = 2：每卡 2 个 Q 头、1 个 KV 头",
                 FadeIn(shp, shift=UP * 0.1), run_time=0.8)
        self.wipe()

        cols = [-3.4, -0.6, 1.5, 3.8]
        data = [("模型", "Q 头", "KV 头", "TP 上限"), ("Llama-3.1-8B", "32", "8", "8"),
                ("Qwen2.5-7B", "28", "4", "4"), ("玩具模型", "4", "2", "2")]
        tbl = VGroup()
        for ri, row in enumerate(data):
            y = 2.5 - 0.6 * ri
            for ci, (x, s_) in enumerate(zip(cols, row)):
                col = INK2 if ri == 0 else (OC if ci == 3 else INK)
                tbl.add(T(s_, size=24, color=col, weight=BOLD if ri == 0 or ci == 3 else NORMAL).move_to([x, y, 0]))
        tl = Line([-5.0, 2.2, 0], [4.8, 2.2, 0], color=LINE, stroke_width=2)
        gq = T("TP 再大就得在多张卡上复制 KV 头，浪费显存和计算", size=24, color=OC).move_to([0, 0.05, 0])
        self.say("GQA：每卡至少一个 KV 头，所以 TP ≤ KV 头数",
                 FadeIn(tbl), Create(tl), FadeIn(gq), run_time=1.2, extra=0.5)
        q1 = T("QK-Norm 权重：所有头共享，每卡复制一份", size=24, color=INK).move_to([0, -0.75, 0])
        q2 = T("只用本卡的梯度：误差 0.46", size=24, color=RED).move_to([-3.0, -1.35, 0])
        q3 = T("跨 TP 组 all-reduce 后：误差 2.1e-07", size=24, color=VC).move_to([3.0, -1.35, 0])
        q4 = T("TP 区里被复制的参数，梯度要再 all-reduce 一次", size=24, color=OC, weight=BOLD).move_to([0, -2.0, 0])
        self.say("坑：QK-Norm 每卡复制一份，梯度要再 all-reduce",
                 LaggedStart(FadeIn(q1), FadeIn(q2), FadeIn(q3), FadeIn(q4), lag_ratio=0.3), run_time=1.6, extra=0.6)
        self.wipe()

        # ---- sequence parallelism
        bx = [-4.65, -1.55, 1.55, 4.65]
        spec = [("norm、dropout", XC), ("注意力（TP）", QC), ("norm、dropout", XC), ("MLP（TP）", VC)]
        strip = VGroup(*[box(2.7, 0.8, color=c, fill_opacity=0.2, label=t_, size=22).move_to([x, 2.15, 0])
                         for x, (t_, c) in zip(bx, spec)])
        sa = VGroup(*[arrow(strip[i].get_right(), strip[i + 1].get_left(), buff=0.03, color=INK2) for i in range(3)])
        subs = VGroup(*[T(t_, size=22, color=c).move_to([x, 1.45, 0]) for x, (t_, c) in
                        zip(bx, [("每卡一整份 b×s×h", RED), ("已按头切开", VC), ("每卡一整份 b×s×h", RED), ("已按列切开", VC)])])
        conn = VGroup(*[M(t_, size=22, color=c).move_to([x, 2.85, 0]) for x, (t_, c) in
                        zip([-3.1, 0.0, 3.1], [("f", PURPLE), ("g", OC), ("f", PURPLE)])])
        self.say("norm、dropout 在每张卡上重复算、重复存",
                 FadeIn(strip), FadeIn(sa), FadeIn(subs), FadeIn(conn), run_time=1.2, extra=0.5)

        cx = [-4.0, 0.15, 4.3]
        hdr = VGroup(*[T(t_, size=22, color=c).move_to([x, 0.85, 0]) for x, (t_, c) in
                       zip(cx, [("各卡的部分和", INK), ("reduce-scatter 后", OC), ("all-gather 后", PURPLE)])])
        ry = [0.3, -0.3]
        gl_ = VGroup(*[M(f"GPU{i}", size=22, color=[QC, KC][i]).move_to([-6.05, y, 0]) for i, y in enumerate(ry)])
        inp = VGroup(ints(SA).move_to([cx[0], ry[0], 0]), ints(SB).move_to([cx[0], ry[1], 0]))
        self.say("all-reduce 能拆成 reduce-scatter + all-gather",
                 FadeIn(hdr[0]), FadeIn(gl_), FadeIn(inp), run_time=1.0)
        empty = PANEL
        rs0 = matrix([[ni(SS[0]), ni(SS[1]), "", ""]], w=0.62, size=22,
                     fills=[[heat(OC, 0.6)] * 2 + [empty] * 2]).move_to([cx[1], ry[0], 0])
        rs1 = matrix([["", "", ni(SS[2]), ni(SS[3])]], w=0.62, size=22,
                     fills=[[empty] * 2 + [heat(OC, 0.6)] * 2]).move_to([cx[1], ry[1], 0])
        a1 = arrow([cx[0] + 1.45, 0, 0], [cx[1] - 1.45, 0, 0], color=OC)
        self.say("reduce-scatter：求和的同时切开，每卡拿一半",
                 FadeIn(hdr[1]), GrowArrow(a1), FadeIn(rs0), FadeIn(rs1), run_time=1.0, extra=0.6)
        ag = VGroup(ints(SS, fills=[heat(PURPLE, 0.6)] * 4).move_to([cx[2], ry[0], 0]),
                    ints(SS, fills=[heat(PURPLE, 0.6)] * 4).move_to([cx[2], ry[1], 0]))
        a2 = arrow([cx[1] + 1.45, 0, 0], [cx[2] - 1.45, 0, 0], color=PURPLE)
        ck = M("[1, 2, 3, 4] + [10, 20, 30, 40] = [11, 22, 33, 44]", size=22, color=VC).move_to([0, -0.95, 0])
        self.say("all-gather 拼回来：和 all-reduce 结果一样",
                 FadeIn(hdr[2]), GrowArrow(a2), FadeIn(ag), FadeIn(ck), run_time=1.0, extra=0.5)
        mid = SurroundingRectangle(VGroup(rs0, rs1), color=OC, buff=0.1, corner_radius=0.1, stroke_width=3)
        conn2 = VGroup(*[M(t_, size=22, color=c).move_to([x, 2.85, 0]) for x, (t_, c) in
                         zip([-3.1, 0.0, 3.1], [("all-gather", PURPLE), ("reduce-scatter", OC), ("all-gather", PURPLE)])])
        mtxt = T("两步之间跑 norm、dropout：每卡只有 s/N 个位置", size=24, color=OC).move_to([0, -1.6, 0])
        self.say("序列并行：f 换成 all-gather，g 换成 reduce-scatter",
                 ReplacementTransform(conn, conn2), Create(mid), FadeIn(mtxt), run_time=1.2, extra=0.8)
        subs2 = VGroup(*[T(t_, size=22, color=c).move_to([x, 1.45, 0]) for x, (t_, c) in
                         zip(bx, [("每卡 s/N 个位置", VC), ("已按头切开", VC), ("每卡 s/N 个位置", VC), ("已按列切开", VC)])])
        st1 = T("RMSNorm 输入激活：每卡 8192 B → 4096 B", size=24, color=VC).move_to([0, 0.55, 0])
        st2 = T("通信：前向 1 次 all-gather + 1 次 reduce-scatter，各 8192 B，总量不变", size=24, color=INK).move_to([0, -0.05, 0])
        self.say("norm 区激活降到 1/N，通信总量不变",
                 FadeOut(VGroup(hdr, gl_, inp, rs0, rs1, ag, a1, a2, ck, mid, mtxt)),
                 ReplacementTransform(subs, subs2), FadeIn(st1), FadeIn(st2), run_time=1.2, extra=0.6)
        mis = callout([T("常见误解：序列并行就是上下文并行", size=24, color=RED, weight=BOLD),
                       T("不对：上下文并行切的是注意力本身的序列（Ring Attention）", size=24, color=INK)], -1.05)
        self.say("常见误解：SP 不是上下文并行，后者切注意力本身", FadeIn(mis), run_time=0.8, extra=0.5)
        ans = interview("面试答法：SP 把 all-reduce 拆成 RS + AG，norm 区激活降到 1/N", -2.2, size=24)
        self.say("面试答法：SP 拆开 all-reduce，norm 激活降到 1/N", FadeIn(ans, shift=UP * 0.15), run_time=0.8)
        self.wipe()

    # ============================================================ 5
    def sec_node(self):
        self.section("TP 为什么不出机器", "5")
        seq = [("算注意力", QC), ("all-reduce", KC), ("算 MLP", VC), ("all-reduce", KC), ("下一层", XC)]
        tl = VGroup(*[box(2.2, 0.6, color=c, fill_opacity=0.25, label=t_, size=22) for t_, c in seq]).arrange(RIGHT, buff=0.1)
        tl.move_to([0, 2.45, 0])
        tn = T("下一步要用 all-reduce 的结果：通信很难和计算重叠", size=24, color=INK).move_to([0, 1.75, 0])
        self.say("TP 的代价：每层 4 次 all-reduce，计算要等它",
                 LaggedStart(*[FadeIn(b) for b in tl], lag_ratio=0.15), FadeIn(tn), run_time=1.4)
        ls = [line("7B：hidden 4096、32 层；TP = 8；序列 4096，bf16", 1.05, 24, INK),
              line("每次消息 = 1 × 4096 × 4096 × 2 B = 32 MiB", 0.45, 24, INK, mono=True),
              line("每个 micro-batch = 4 次/层 × 32 层 = 128 次", -0.15, 24, INK),
              line("每卡发送 = 128 × 2 × 7/8 × 32 MiB ≈ 7.5 GB", -0.75, 24, OC, mono=True),
              line("计算 ≈ 6 × 6.7B × 4096 ÷ 8 ÷ (312T × 50%) ≈ 132 ms", -1.4, 24, VC, mono=True)]
        self.say("算一笔：7B、TP = 8，每次消息 32 MiB",
                 FadeIn(ls[0], shift=UP * 0.1), FadeIn(ls[1], shift=UP * 0.1), run_time=0.8, extra=1.0)
        self.say("每个 micro-batch 128 次，环形 all-reduce 每卡共发约 7.5 GB",
                 FadeIn(ls[2], shift=UP * 0.1), FadeIn(ls[3], shift=UP * 0.1), run_time=0.8, extra=1.0)
        self.say("而这个 micro-batch 的计算只要约 132 ms", FadeIn(ls[4], shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()

        x0, sc = -3.0, 6.4 / 301
        ys = [2.0, 1.35, 0.7]
        bars, labs, vals = [], [], []
        for (nm, _), ms, y, c, r in zip(LINKS, COMM_MS, ys, [VC, KC, RED], RATIO):
            b = Rectangle(width=ms * sc, height=0.42, stroke_width=0, fill_color=c, fill_opacity=0.85)
            b.move_to([x0 + ms * sc / 2, y, 0])
            bars.append(b)
            labs.append(M(nm, size=22, color=INK).move_to([x0 - 0.15, y, 0], aligned_edge=RIGHT))
            vals.append(T(f"{ms:.0f} ms，计算的 {r} 倍", size=22, color=c).next_to(b, RIGHT, buff=0.12))
        xc = x0 + COMPUTE_MS * sc
        for b, v in zip(bars, vals):
            if b.get_right()[0] < xc:  # keep short-bar label clear of the compute line
                v.move_to([xc + 0.15, b.get_center()[1], 0], aligned_edge=LEFT)
        cl = DashedLine([xc, 2.45, 0], [xc, 0.3, 0], color=INK, stroke_width=3, dash_length=0.1)
        clab = T(f"计算 {COMPUTE_MS:.0f} ms", size=22, color=INK).next_to(cl, UP, buff=0.06)
        self.say("走机内 NVLink 只要 25 ms",
                 FadeIn(labs[0]), GrowFromEdge(bars[0], LEFT), FadeIn(vals[0]), Create(cl), FadeIn(clab), run_time=1.2)
        self.say("跨机 IB 要 150～301 ms，比计算还长",
                 *[FadeIn(l_) for l_ in labs[1:]], *[GrowFromEdge(b, LEFT) for b in bars[1:]],
                 *[FadeIn(v) for v in vals[1:]], run_time=1.2, extra=0.6)
        mis = callout([T("常见误解：TP 把计算平分了，就没有代价", size=24, color=RED, weight=BOLD),
                       T("实际：每层 4 次 all-reduce 卡在关键路径上，小矩阵也更难跑满 GPU", size=24, color=INK)], -0.75)
        self.say("常见误解：TP 平分计算就没代价；其实 GPU 在干等",
                 FadeIn(mis), run_time=0.8, extra=0.5)
        ans = interview("面试答法：TP 组放在一台机器内（≤ 8 卡），走 NVLink", -2.05)
        self.say("面试答法：TP 组放在一台机器内，≤ 8 卡", FadeIn(ans, shift=UP * 0.15), run_time=0.8)
        self.wipe()

    # ============================================================ 6
    def sec_pipe(self):
        self.section("流水线并行：bubble 从哪来", "6")
        stg = VGroup()
        for i, (txt, c) in enumerate([("层 0–7", QC), ("层 8–15", KC), ("层 16–23", VC), ("层 24–31", PURPLE)]):
            stg.add(VGroup(box(2.1, 0.6, color=c, fill_opacity=0.2, label=txt, size=22),
                           M(f"GPU{i}", size=22, color=c)).arrange(DOWN, buff=0.1))
        stg.arrange(RIGHT, buff=0.75).move_to([0, 2.2, 0])
        sa = VGroup(*[arrow(stg[i][0].get_right(), stg[i + 1][0].get_left(), color=INK2, buff=0.06) for i in range(3)])
        self.say("一台机器放不下时，跨机按层切：流水线并行",
                 LaggedStart(*[FadeIn(s, shift=RIGHT * 0.2) for s in stg], lag_ratio=0.2), FadeIn(sa), run_time=1.4)
        c1 = T("每个边界：前向传 32 MiB 激活，反向传 32 MiB 梯度，点对点", size=24, color=VC).move_to([0, 0.9, 0])
        c2 = T("对比 TP：每个 micro-batch 每卡要发 7.5 GB", size=24, color=KC).move_to([0, 0.3, 0])
        self.say("段与段之间只传激活：7B 每次 32 MiB",
                 FadeIn(c1, shift=UP * 0.1), FadeIn(c2, shift=UP * 0.1), run_time=1.0, extra=0.5)

        u, x0 = 0.33, -5.25
        ys = [1.75, 1.25, 0.75, 0.25]
        rl = row_labels(ys)
        leg = VGroup(
            VGroup(Square(0.3, fill_color=QC, fill_opacity=0.92, stroke_width=0), T("前向 = 1", size=22)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.3, fill_color=KC, fill_opacity=0.92, stroke_width=0), T("反向 = 2", size=22)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.3, fill_color=RED, fill_opacity=0.35, stroke_width=0), T("空等 = bubble", size=22)).arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.6).move_to([0, 2.55, 0])
        bg, blk = timeline_mob(RES[1], u, x0, ys)
        self.say("朴素做法：同一时刻只有一张卡在干活",
                 Succession(AnimationGroup(FadeOut(stg), FadeOut(sa), FadeOut(c1), FadeOut(c2), run_time=0.5),
                            AnimationGroup(FadeIn(rl), FadeIn(bg), FadeIn(leg), run_time=0.5),
                            LaggedStart(*[FadeIn(b) for b in blk], lag_ratio=0.5, run_time=1.4)), run_time=2.4)
        bl = T("m = 1：bubble = 3/4 = 75.0%", size=28, color=OC, weight=BOLD).move_to([0, -0.45, 0])
        self.say("红色是空等：m = 1 时 bubble 是 75%", FadeIn(bl, shift=UP * 0.15),
                 *[Indicate(b, color=RED, scale_factor=1.02) for b in bg], run_time=1.2)
        for m, txt in [(4, "GPipe 切成 4 个 micro-batch 灌进去：42.9%"),
                       (8, "m = 8：降到 27.3%")]:
            nbg, nblk = timeline_mob(RES[m], u, x0, ys)
            nbl = T(f"m = {m}：bubble = 3/{m + 3} = {pct(RES[m]['bubble'])}", size=28, color=OC, weight=BOLD).move_to([0, -0.45, 0])
            self.say(txt, Succession(AnimationGroup(FadeOut(blk), ReplacementTransform(bg, nbg),
                                                    ReplacementTransform(bl, nbl), run_time=0.7),
                                     LaggedStart(*[FadeIn(b) for b in nblk], lag_ratio=0.08, run_time=1.4)), run_time=2.1)
            bg, blk, bl = nbg, nblk, nbl
        k1 = T("每个 micro-batch 在每张卡上占 1 + 2 = 3 格", size=24, color=INK).move_to([0, -1.1, 0])
        k2 = M("总时间 = (m + p − 1) × 3 = (8 + 3) × 3 = 33", size=24, color=INK).move_to([0, -1.65, 0])
        self.say("每个 micro-batch 占 3 格：总时间 (8+3)×3 = 33",
                 FadeIn(k1), FadeIn(k2), run_time=1.0, extra=0.8)
        k3 = T("每张卡空等 (p − 1) × 3 = 9 格：开头灌水、结尾排水", size=24, color=RED).move_to([0, -2.2, 0])
        self.say("每卡空等 (p−1)×3 = 9 格：灌水加排水",
                 FadeIn(k3), *[Indicate(b, color=RED, scale_factor=1.02) for b in bg], run_time=1.0, extra=0.5)
        f1 = T("bubble = (p − 1)/(m + p − 1) = 9/33 = 3/11 = 27.3%", size=28, color=INK, weight=BOLD).move_to([0, -1.1, 0])
        f2 = T(f"p = 4、m = 16 → {pct(RES[16]['bubble'])}     p = 8：m = 16 → {pct(R_P8[16])}，m = 64 → {pct(R_P8[64])}",
               size=24, color=INK).move_to([0, -1.7, 0])
        f3 = T("Megatron 写成 (p − 1)/m = 3/8 = 37.5%：除的是理想时间，同一件事", size=24, color=XC).move_to([0, -2.25, 0])
        self.say("bubble = (p−1)/(m+p−1)：m 越大越小",
                 FadeOut(VGroup(k1, k2, k3)), FadeIn(f1), FadeIn(f2), FadeIn(f3), run_time=1.0, extra=1.5)
        mis = callout([T("常见误解：micro-batch 少一点也没关系", size=24, color=RED, weight=BOLD),
                       T("m = 4 时 42.9% 的时间在空等；经验上 m ≥ 4p", size=24, color=INK)], -1.2)
        self.say("常见误解：m 少也行。m = 4 时近一半在空等",
                 FadeOut(VGroup(f1, f2, f3, bl)), FadeIn(mis), run_time=1.0, extra=0.5)
        ans = interview("面试答法：bubble = (p−1)/(m+p−1)，靠加大 m 把它压下去", -2.2)
        self.say("面试答法：靠加大 m 压 bubble，经验上 m ≥ 4p", FadeIn(ans, shift=UP * 0.15), run_time=0.8)
        self.wipe()

    # ============================================================ 7
    def sec_1f1b(self):
        self.section("1F1B、交错式与 Zero Bubble", "7")
        u, x0 = 0.31, -5.0
        ysA = [2.4, 2.0, 1.6, 1.2]
        ysB = [0.15, -0.25, -0.65, -1.05]
        rowh = 0.36
        bgA, blkA = timeline_mob(RES[8], u, x0, ysA, rowh=rowh)
        bgB, blkB = timeline_mob(R1F1B, u, x0, ysB, rowh=rowh)
        rlA = row_labels(ysA, x=-5.65, size=22)
        rlB = row_labels(ysB, x=-5.65, size=22)
        tA = T("GPipe：全部前向，再全部反向", size=22, color=INK).move_to([x0, 2.85, 0], aligned_edge=LEFT)
        tB = T("1F1B：先热身，再一前一后交替", size=22, color=INK).move_to([x0, 0.6, 0], aligned_edge=LEFT)
        self.say("GPipe：全部前向做完才反向，每卡存 m 份激活",
                 FadeIn(rlA), FadeIn(bgA), FadeIn(tA), LaggedStart(*[FadeIn(b) for b in blkA], lag_ratio=0.04), run_time=1.6)
        self.say("1F1B：热身 p−d−1 个前向，之后一前一后",
                 FadeIn(tB), FadeIn(rlB), FadeIn(bgB), LaggedStart(*[FadeIn(b) for b in blkB], lag_ratio=0.06),
                 run_time=2.0, extra=0.8)
        tot = T("两者总时间都是 33，bubble 都是 27.3%", size=24, color=OC).move_to([0, -1.65, 0])
        mis = T("常见误解：1F1B 缩小了 bubble → 实际 bubble 不变，减的是激活", size=24, color=RED, weight=BOLD).move_to([0, -2.25, 0])
        self.say("总时间都是 33：1F1B 没有缩小 bubble",
                 FadeIn(tot, shift=UP * 0.1), FadeIn(mis, shift=UP * 0.1), run_time=1.0, extra=0.8)

        t = ValueTracker(0.0)
        cur = always_redraw(lambda: Line([x0 + t.get_value() * u, 2.65, 0], [x0 + t.get_value() * u, -1.3, 0],
                                         color=WHITE, stroke_width=3))

        def counter(res, y, c):
            return always_redraw(lambda: T(f"GPU0 在存激活：{live_at(res, 0, t.get_value() + 1e-9)}", size=22, color=c)
                                 .move_to([1.6, y, 0], aligned_edge=LEFT))
        cA = counter(RES[8], 2.85, QC)
        cB = counter(R1F1B, 0.6, VC)
        self.say("激活要等反向做完才释放：看 GPU0 存几份",
                 Succession(AnimationGroup(FadeOut(tot), FadeOut(mis), FadeIn(cur), FadeIn(cA), FadeIn(cB), run_time=0.5),
                            t.animate(rate_func=linear, run_time=4.5).set_value(33.0)), run_time=5.0)
        pkA = VGroup(*[M(f"{v:g}", size=22, color=QC).move_to([5.75, y, 0]) for v, y in zip(RES[8]["peak"], ysA)])
        pkB = VGroup(*[M(f"{v:g}", size=22, color=VC).move_to([5.75, y, 0]) for v, y in zip(R1F1B["peak"], ysB)])
        hA = T("峰值", size=22, color=INK).move_to([5.75, ysA[0] + 0.45, 0])
        hB = T("峰值", size=22, color=INK).move_to([5.75, ysB[0] + 0.45, 0])
        self.remove(cA, cB)
        fA = T("GPU0 在存激活：最多 8", size=22, color=QC).move_to([1.6, 2.85, 0], aligned_edge=LEFT)
        fB = T("GPU0 在存激活：最多 4", size=22, color=VC).move_to([1.6, 0.6, 0], aligned_edge=LEFT)
        self.add(fA, fB)
        real = T("真实 4 级流水线：GPU0 激活 9252 KB → 4626 KB，GPU3 37201 KB → 4650 KB", size=24, color=INK).move_to([0, -1.65, 0])
        self.say("GPipe 存 8 份；1F1B 只存 4、3、2、1 份",
                 FadeOut(cur), FadeIn(hA), FadeIn(hB), FadeIn(pkA), FadeIn(pkB), FadeIn(real, shift=UP * 0.1),
                 run_time=1.0, extra=1.2)
        pk = T("峰值从 m 份降到 p 份，与 m 无关：可以放心加大 m 压 bubble", size=24, color=OC, weight=BOLD).move_to([0, -2.25, 0])
        self.say("峰值从 m 降到 p，于是能放心加大 m", FadeIn(pk, shift=UP * 0.1), run_time=0.8)
        self.wipe()

        # ---- interleaved
        segs = VGroup()
        for k in range(8):
            c = GPU_C[k % 4]
            b = box(1.35, 0.6, color=c, fill_opacity=0.25, label=f"段 {k}", size=22)
            g = M(f"GPU{k % 4}", size=22, color=c)
            segs.add(VGroup(b, g).arrange(DOWN, buff=0.1))
        segs.arrange(RIGHT, buff=0.12).move_to([0, 2.2, 0])
        sl = T("32 层切成 8 段，每张卡放 2 段不连续的层：GPU0 = 段 0 + 段 4", size=24, color=INK).move_to([0, 1.1, 0])
        self.say("交错式：每卡放 v 段不连续的层",
                 LaggedStart(*[FadeIn(s, shift=UP * 0.1) for s in segs], lag_ratio=0.1), FadeIn(sl), run_time=1.6, extra=0.8)
        bgA, blkA = timeline_mob(R1F1B, u, x0, ysA, rowh=rowh)
        bgB, blkB = timeline_mob(RIL2, u, x0, ysB, rowh=rowh)
        tA = T("1F1B：总时间 33", size=22, color=INK).move_to([x0, 2.85, 0], aligned_edge=LEFT)
        tB = T("交错式 v = 2（浅色 = 每卡的第 2 段）：总时间 28.5", size=22, color=INK).move_to([x0, 0.6, 0], aligned_edge=LEFT)
        self.say("每块只有一半：总时间 33 → 28.5",
                 Succession(AnimationGroup(FadeOut(segs), FadeOut(sl), run_time=0.5),
                            AnimationGroup(FadeIn(rlA), FadeIn(rlB), FadeIn(bgA), FadeIn(blkA), FadeIn(tA), FadeIn(tB),
                                           FadeIn(bgB), run_time=0.6),
                            LaggedStart(*[FadeIn(b) for b in blkB], lag_ratio=0.03, run_time=1.6)), run_time=2.7, extra=0.5)
        b1 = T("bubble = (p−1)/v ÷ (m + (p−1)/v)：27.3% → 15.8%，v = 4 时 8.6%", size=24, color=OC).move_to([0, -1.65, 0])
        self.say("bubble 按 1/v 缩小：27.3% → 15.8%", FadeIn(b1, shift=UP * 0.1), run_time=0.8, extra=0.8)
        b2 = T("代价：跨卡 send/recv 变成 v 倍；GPU0 激活峰值 p + (p−1)/v = 5.5 份", size=24, color=RED).move_to([0, -2.25, 0])
        self.say("代价：传输变 v 倍，激活峰值涨到 5.5 份", FadeIn(b2, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()

        # ---- zero bubble
        bw = box(2.6, 0.65, color=KC, fill_opacity=0.3, label="反向 = 2", size=24).move_to([-4.6, 2.3, 0])
        ar = arrow(bw.get_right(), [-2.55, 2.3, 0], color=INK2)
        bB = box(1.3, 0.65, color=KC, fill_opacity=0.5, label="B = 1", size=24).move_to([-1.75, 2.3, 0])
        bW = box(1.3, 0.65, color=OC, fill_opacity=0.5, label="W = 1", size=24).move_to([-0.35, 2.3, 0])
        e1 = T("B：输入的梯度，上一段等着要", size=24, color=KC).move_to([0.75, 2.6, 0], aligned_edge=LEFT)
        e2 = T("W：权重的梯度，晚点算也行", size=24, color=OC).move_to([0.75, 2.0, 0], aligned_edge=LEFT)
        self.say("Zero Bubble：反向拆成 B 和 W",
                 FadeIn(bw), GrowArrow(ar), FadeIn(bB), FadeIn(bW), FadeIn(e1), FadeIn(e2), run_time=1.2, extra=0.6)
        zx, zu = -2.6, 0.62
        zs = [("1F1B", ZB_1F1B, KC, "(p−1)(F+B+W) = 9 格"), ("ZB-H1", ZB_H1, OC, "(p−1)(F+B−W) = 3 格"),
              ("ZB-H2", 0, VC, "激活放宽到 2p−1 = 7 份 → 0 格")]
        zg = VGroup()
        for i, (nm, v, c, txt) in enumerate(zs):
            y = 0.95 - 0.65 * i
            lab = M(nm, size=24, color=INK).move_to([zx - 0.2, y, 0], aligned_edge=RIGHT)
            r = Rectangle(width=max(v * zu, 0.04), height=0.42, stroke_width=0, fill_color=RED, fill_opacity=0.6)
            r.move_to([zx + max(v * zu, 0.04) / 2, y, 0])
            vt = T(txt, size=22, color=c).next_to(r, RIGHT, buff=0.15)
            zg.add(VGroup(lab, r, vt))
        zh = T("p = 4 时每卡空等多少格（F = B = W = 1）", size=24, color=INK).move_to([0, 1.55, 0])
        self.say("W 挪去填空：9 格 → 3 格，ZB-H2 可到 0",
                 FadeIn(zh), LaggedStart(*[FadeIn(z, shift=RIGHT * 0.1) for z in zg], lag_ratio=0.3), run_time=1.6, extra=1.0)
        ans = interview("面试答法：1F1B 省激活不省 bubble；交错式、Zero Bubble 才压 bubble", -1.6, size=24)
        self.say("面试答法：1F1B 省激活，压 bubble 靠交错和 ZB", FadeIn(ans, shift=UP * 0.15), run_time=0.8)
        self.wipe()

    # ============================================================ 8
    def sec_3d(self):
        self.section("3D 并行：编号、分组与怎么配", "8")
        top = T("总卡数 = TP × PP × DP", size=30, color=INK, weight=BOLD).move_to([0, 2.6, 0])
        fml = M("rank = pp·(DP·TP) + dp·TP + tp", size=26, color=INK).move_to([0, 1.95, 0])
        cells = VGroup()
        for r, (pp, dp, tp) in enumerate(C8):
            b = RoundedRectangle(corner_radius=0.1, width=1.45, height=1.05, stroke_color=LINE, stroke_width=2,
                                 fill_color=PANEL2, fill_opacity=1)
            t1 = M(f"rank {r}", size=22, color=INK)
            t2 = M(f"({pp},{dp},{tp})", size=22, color=XC)
            VGroup(t1, t2).arrange(DOWN, buff=0.1).move_to(b)
            cells.add(VGroup(b, t1, t2))
        cells.arrange(RIGHT, buff=0.12).move_to([0, 0.85, 0])
        self.say("总卡数 = TP × PP × DP；编号时 TP 变化最快，PP 在最外层",
                 FadeIn(top, shift=DOWN * 0.1), FadeIn(fml), LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.08),
                 run_time=1.4, extra=0.8)
        tpb = VGroup(*[SurroundingRectangle(VGroup(cells[2 * k], cells[2 * k + 1]), color=OC, buff=0.04,
                                            corner_radius=0.12, stroke_width=3) for k in range(4)])
        tpl = T("TP 组：[0,1] [2,3] [4,5] [6,7]，rank 相邻 → 同一台机器", size=24, color=OC).move_to([0, -0.4, 0])
        self.say("TP 组是相邻的 rank，放进同一台机器",
                 *[Create(b) for b in tpb], FadeIn(tpl), run_time=1.0, extra=0.5)
        hi = [SurroundingRectangle(cells[0], color=WHITE, buff=0.08, corner_radius=0.12, stroke_width=4),
              SurroundingRectangle(cells[2], color=VC, buff=0.08, corner_radius=0.12, stroke_width=4),
              SurroundingRectangle(cells[4], color=PURPLE, buff=0.08, corner_radius=0.12, stroke_width=4)]
        dpl = T("DP 组：[0,2] [1,3] [4,6] [5,7]，隔一个 TP 宽度", size=24, color=VC).move_to([0, -1.0, 0])
        ppl = T("PP 组：[0,4] [1,5] [2,6] [3,7]，跨得最远，可以跨机", size=24, color=PURPLE).move_to([0, -1.6, 0])
        self.say("rank 0 的 DP 伙伴是 2，PP 伙伴是 4",
                 *[Create(h) for h in hi], FadeIn(dpl), FadeIn(ppl), run_time=1.2, extra=0.8)
        self.wipe()

        cw, gap = 1.3, 0.12
        nodes, gpus = VGroup(), []
        for n in range(2):
            row = VGroup()
            for k in range(8):
                sq = RoundedRectangle(corner_radius=0.08, width=cw, height=0.75, stroke_color=[QC, KC][n], stroke_width=2,
                                      fill_color=[QC, KC][n], fill_opacity=0.18)
                row.add(VGroup(sq, M(str(n * 8 + k), size=24, color=INK).move_to(sq)))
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
        self.say("16 卡：TP = 8 在机内，PP = 2 跨两台",
                 Succession(AnimationGroup(FadeIn(nodes), FadeIn(nl), run_time=0.8),
                            AnimationGroup(*[Create(b) for b in tpb], FadeIn(tpl), run_time=0.8),
                            AnimationGroup(LaggedStart(*[GrowArrow(a) for a in pa], lag_ratio=0.08), FadeIn(ppl),
                                           run_time=1.2)), run_time=2.8)
        f16 = M("rank = pp·(DP·TP) + dp·TP + tp,  DP = 1, TP = 8", size=24, color=INK).move_to([0, -1.35, 0])
        ex = M("13 = 1·8 + 0·8 + 5   →   (pp, dp, tp) = (1, 0, 5)", size=24, color=OC).move_to([0, -2.0, 0])
        hl = SurroundingRectangle(gpus[1][5], color=WHITE, buff=0.06, stroke_width=4, corner_radius=0.08)
        self.say("rank 13 = 1·8 + 0·8 + 5 → (1, 0, 5)",
                 FadeIn(f16), FadeIn(ex), Create(hl), run_time=1.2, extra=0.5)
        self.wipe()

        nb = VGroup()
        for pp in range(2):
            for dp in range(4):
                r0 = pp * 32 + dp * 8
                c = [QC, KC][pp]
                b = RoundedRectangle(corner_radius=0.12, width=2.55, height=1.05, stroke_color=c, stroke_width=2,
                                     fill_color=c, fill_opacity=0.15)
                t1 = M(f"rank {r0}–{r0 + 7}", size=22, color=INK)
                t2 = M(f"pp={pp}  dp={dp}", size=22, color=c)
                VGroup(t1, t2).arrange(DOWN, buff=0.1).move_to(b)
                nb.add(VGroup(b, t1, t2))
        topr = VGroup(*nb[:4]).arrange(RIGHT, buff=0.35)
        botr = VGroup(*nb[4:]).arrange(RIGHT, buff=0.35)
        VGroup(topr, botr).arrange(DOWN, buff=1.0).move_to([0.3, 0.68, 0])
        rowl = VGroup(T("PP 段 0", size=22, color=QC).next_to(topr, LEFT, buff=0.18),
                      T("PP 段 1", size=22, color=KC).next_to(botr, LEFT, buff=0.18))
        ttl = T("64 卡 = TP 8 × PP 2 × DP 4，每个框是一台 8 卡机器", size=24, color=INK).move_to([0.3, 2.82, 0])
        self.say("流水线复制 4 份做 DP：一共 64 卡",
                 FadeIn(ttl), LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in nb], lag_ratio=0.08), FadeIn(rowl),
                 run_time=1.6)
        pps = VGroup(*[arrow(topr[i].get_bottom(), botr[i].get_top(), color=VC, buff=0.08) for i in range(4)])
        dpb = SurroundingRectangle(topr, color=OC, buff=0.1, corner_radius=0.12, stroke_width=3)
        lg = VGroup(T("框内：TP（NVLink）", size=22, color=INK),
                    T("竖箭头：PP 跨机", size=22, color=VC),
                    T("横向一排：DP 同步梯度", size=22, color=OC)).arrange(RIGHT, buff=0.6).move_to([0, -1.4, 0])
        lk = T("PP 点对点、量小；DP 每步一次、可与反向重叠：都能走机间 IB", size=24, color=INK).move_to([0, -2.05, 0])
        self.say("TP 走 NVLink；PP、DP 走机间 IB",
                 LaggedStart(*[GrowArrow(a) for a in pps], lag_ratio=0.1), Create(dpb), FadeIn(lg), FadeIn(lk),
                 run_time=1.4, extra=0.6)
        self.wipe()

        h = T("练习：70B，80 层，64 个 Q 头、8 个 KV 头，64 张 80 GB 卡", size=26, color=INK, weight=BOLD).move_to([0, 2.55, 0])
        self.say("练习：70B、80 层、8 个 KV 头、64 张卡怎么配？", FadeIn(h, shift=DOWN * 0.1), run_time=0.8, extra=0.5)
        c1 = T("TP = 8：不超过 8 个 KV 头，正好一台机器", size=24, color=QC).move_to([-6.0, 1.85, 0], aligned_edge=LEFT)
        c2 = T("PP = 2：80 层 ÷ 2 = 每段 40 层", size=24, color=VC).move_to([-6.0, 1.3, 0], aligned_edge=LEFT)
        c3 = T("DP = 64 ÷ (8 × 2) = 4；全局 batch 512、micro-batch 1 → 每条流水线 m = 128", size=24, color=OC).move_to(
            [-6.0, 0.75, 0], aligned_edge=LEFT)
        self.say("TP = 8、PP = 2，剩下 DP = 4，每条流水线 m = 128",
                 LaggedStart(FadeIn(c1, shift=RIGHT * 0.1), FadeIn(c2, shift=RIGHT * 0.1), FadeIn(c3, shift=RIGHT * 0.1),
                             lag_ratio=0.4), run_time=1.4, extra=1.5)
        c4 = T("每卡参数 70B ÷ 16 = 4.375B；不开 ZeRO-1：16 B × 4.375B = 70 GB，太挤", size=24, color=RED).move_to(
            [-6.0, 0.0, 0], aligned_edge=LEFT)
        c5 = M("4 B × 4.375B + 12 B × 4.375B ÷ 4 = 17.5 + 13.1 ≈ 30.6 GB", size=24, color=VC).move_to(
            [-6.0, -1.35, 0], aligned_edge=LEFT)
        c6 = T("ZeRO-1：fp32 主权重和 Adam 状态这 12 字节，再按 DP 切 4 份", size=24, color=INK).move_to(
            [-6.0, -0.75, 0], aligned_edge=LEFT)
        self.say("每卡模型状态：不开 ZeRO-1 要 70 GB，开了只要 30.6 GB",
                 LaggedStart(FadeIn(c4, shift=RIGHT * 0.1), FadeIn(c6, shift=RIGHT * 0.1), FadeIn(c5, shift=RIGHT * 0.1),
                             lag_ratio=0.4), run_time=1.4, extra=1.5)
        self.wipe()

        rules = [("模型和激活放得下一张卡", "纯 DP，最简单最快"),
                 ("放不下，但卡够多", "ZeRO / FSDP"),
                 ("单层太大、序列太长", "机内加 TP（≤ 8），同时开 SP"),
                 ("一台机器放不下一份模型", "跨机加 PP，m ≥ 4p"),
                 ("剩下的卡", "全给 DP，配 ZeRO-1")]
        rg = VGroup()
        for i, (a, b) in enumerate(rules):
            y = 2.5 - 0.6 * i
            rg.add(VGroup(T(a, size=24, color=INK).move_to([-0.5, y, 0], aligned_edge=RIGHT),
                          T("→", size=24, color=INK2).move_to([0, y, 0]),
                          T(b, size=24, color=OC).move_to([0.5, y, 0], aligned_edge=LEFT)))
        self.say("经验规则：先放得下，再把卡尽量给 DP",
                 LaggedStart(*[FadeIn(r, shift=RIGHT * 0.1) for r in rg], lag_ratio=0.2), run_time=1.6, extra=1.0)
        ans = interview("面试答法：TP 放机内（最频繁），PP 跨机（点对点、量小），DP 在最外层", -0.9, size=26)
        self.say("面试答法：TP 放机内，PP 跨机，DP 在最外层", FadeIn(ans, shift=UP * 0.15), run_time=0.8)
        self.wipe()
