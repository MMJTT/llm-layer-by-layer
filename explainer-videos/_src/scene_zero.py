import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import re as _re

_CJK = _re.compile(r"[\u3000-\u9fff\uff00-\uffef]")
_M0 = M


def M(text, size=24, color=INK, **kw):
    """Mono for pure numbers/code; text that contains CJK uses the CJK font so spacing stays even."""
    if _CJK.search(text):
        return Text(text, font=FONT, font_size=size, color=color, **kw)
    return _M0(text, size, color, **kw)

if os.environ.get("ZERO_DRAFT"):            # fast drafts: 854x480 @ 15 fps (layout is resolution-independent)
    config.pixel_width, config.pixel_height, config.frame_rate = 854, 480, 15

# =====================================================================================
# numbers. 1 GB = 1e9 B. Main worked example: a 7B model, full-parameter training on 8 GPUs
# (the notebook's interview question Q6). Every number drawn on screen is computed / asserted here.
# =====================================================================================
GB = 1e9
TRIM = 0.6          # pacing: shave this off every caption's extra hold
PSI = 7e9
N = 8


def zero_mem(psi, n, stage, K=12):
    if stage == 0: return (2 + 2 + K) * psi
    if stage == 1: return 4 * psi + K * psi / n
    if stage == 2: return 2 * psi + (2 + K) * psi / n
    return (2 + 2 + K) * psi / n


def g(x):
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s


P_GB, G_GB, O_GB, MW_GB = 2 * PSI / GB, 2 * PSI / GB, 12 * PSI / GB, 4 * PSI / GB
assert (P_GB, G_GB, O_GB, MW_GB) == (14, 14, 84, 28)
M8 = [zero_mem(PSI, 8, s) / GB for s in range(4)]
assert M8 == [112, 38.5, 26.25, 14]
assert 14 + 14 + 84 / 8 == 38.5 and 84 / 8 == 10.5 and 14 / 8 == 1.75
assert 14 + 1.75 + 10.5 == 26.25 and 1.75 + 1.75 + 10.5 == 14 and 112 / 8 == 14
M64 = [zero_mem(PSI, 64, s) / GB for s in range(4)]
assert f"{M64[1]:.1f}" == "29.3" and f"{M64[2]:.1f}" == "15.5" and M64[3] == 1.75
FLOOR = [112, 4 * PSI / GB, 2 * PSI / GB, 0]
assert FLOOR == [112, 28, 14, 0]
PAPER = [f"{zero_mem(7.5e9, 64, s) / GB:.1f}" for s in range(4)]
assert PAPER == ["120.0", "31.4", "16.6", "1.9"]


# ---- bf16 rounding (round-to-nearest-even on the top 16 bits of fp32)
def bf16(x):
    a = np.array([x], dtype=np.float32).view(np.uint32).astype(np.uint64)
    a = ((a + 0x7FFF + ((a >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return float(a.view(np.float32)[0])


assert bf16(1.0001) == 1.0 and bf16(1.0 + 2 ** -7) == 1.0 + 2 ** -7 and bf16(1 - 2 ** -8) == 1 - 2 ** -8
assert f"{2 ** -7:.4f}" == "0.0078" and f"{2 ** -8:.4f}" == "0.0039" and 1e-4 < 2 ** -8
assert f"{1 + 2 ** -7:.4f}" == "1.0078" and f"{1 + 2 ** -6:.4f}" == "1.0156" and f"{1 - 2 ** -8:.4f}" == "0.9961"
_w32, _wbf = np.float32(1.0), 1.0
for _ in range(100):
    _w32 = np.float32(_w32 + np.float32(1e-4))
    _wbf = bf16(_wbf + 1e-4)
assert _wbf == 1.0 and f"{_w32:.4f}" == "1.0100"

# ---- communication (notebook ch.2 primitives demo + ring cost)
BASE4 = [[10 * r + k for k in range(4)] for r in range(4)]
SUMS = [sum(BASE4[r][k] for r in range(4)) for k in range(4)]
assert SUMS == [60, 64, 68, 72] and 0 + 10 + 20 + 30 == 60
RING_DDP = 2 * (N - 1) / N * P_GB
RING_Z3 = 3 * (N - 1) / N * P_GB
assert RING_DDP == 24.5 and RING_Z3 == 36.75 and RING_Z3 / RING_DDP == 1.5
# notebook 3.2 hand-written ZeRO on 4 processes: bytes sent per rank / (Ψ through a ring)
TOY_COMM = [("DDP", [("AR", 2.0)]), ("ZeRO-1", [("AR", 2.0), ("AG", 1.0)]),
            ("ZeRO-2", [("RS", 1.0), ("AG", 1.0)]), ("ZeRO-3", [("AG", 2.0), ("RS", 1.0)])]
assert [sum(v for _, v in parts) for _, parts in TOY_COMM] == [2.0, 3.0, 2.0, 3.0]
_toy = {"DDP": 889536.0, "ZeRO-1": 1334304.0, "ZeRO-2": 889536.0, "ZeRO-3": 1334304.0}
_unit = 4 * 148256 * 3 / 4
assert [round(_toy[k] / _unit, 2) for k in ("DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3")] == [2.0, 3.0, 2.0, 3.0]

# ---- ZeRO-3 temporaries / persistence (notebook 3.2, 3.3)
LAYER = 256 * 256 + 256
assert LAYER == 65792 and LAYER * 4 * 2 == 526336 and 526336 / 1024 == 514.0
assert 128 * 128 // 2 == 8192 and 128 < 1000
DS_EXTRA2 = 4 * PSI / N / GB
assert DS_EXTRA2 == 3.5 and M8[2] + DS_EXTRA2 == 29.75

# ---- activations (Korthikanti estimate 34·s·b·h bytes per layer, 16-bit, FlashAttention)
S_, B_, H_, L_ = 4096, 4, 4096, 32
ACT_L = 34 * S_ * B_ * H_ / GB
ACT = ACT_L * L_
CKPT_IN = 2 * S_ * B_ * H_ * L_ / GB
assert f"{ACT_L:.2f}" == "2.28" and f"{ACT:.0f}" == "73" and f"{M8[3] + ACT:.0f}" == "87"
assert f"{CKPT_IN:.1f}" == "4.3" and f"{CKPT_IN + ACT_L:.1f}" == "6.6" and f"{M8[3] + CKPT_IN + ACT_L:.1f}" == "20.6"
assert M8[3] + ACT > 80

# ---- FSDP2 measurements (notebook 3.4, 4 ranks)
FWD = "AG AG F0 AG F1 AG F2 AG F3".split()
BWD = "AG AG B3 AG RS B2 AG RS B1 AG RS B0 RS RS".split()
BWD_NR = "B3 RS B2 RS B1 RS B0 RS RS".split()
assert (FWD + BWD).count("AG") == 10 and (FWD + BWD).count("RS") == 5
assert (FWD + BWD_NR).count("AG") == 5 and (FWD + BWD_NR).count("RS") == 5
assert 13642752 / 6821376 == 2.0 and 6821376 / 6821376 == 1.0 and 1705344 * 4 == 6821376
assert 426336 * 4 == 1705344 and 6400 // 4 == 1600 and 128 // 4 == 32


def fsdp_timeline(n_layers=4, t_comm=0.6, t_comp=1.0, prefetch=True):
    comm, comp = [], []
    t_c_free, t_k_free, prev_comp_start = 0.0, 0.0, 0.0
    for i in range(n_layers):
        start = max(t_c_free, t_k_free) if not prefetch else max(t_c_free, prev_comp_start)
        comm.append((start, t_comm)); t_c_free = start + t_comm
        s = max(t_c_free, t_k_free); comp.append((s, t_comp)); t_k_free = s + t_comp; prev_comp_start = s
    return comm, comp, t_k_free


TL_NO = fsdp_timeline(prefetch=False)
TL_PF = fsdp_timeline(prefetch=True)
assert f"{TL_NO[2]:.1f}" == "6.4" and f"{TL_PF[2]:.1f}" == "4.6" and abs(4 * 1.6 - TL_NO[2]) < 1e-9

# ---- offload
assert 12 * PSI / GB == 84 and 2 * PSI / GB == 14 and 14 + 14 == 28 and 28 / 32 == 0.875
LARGEST = 32000 * 4096 * 4 / GB
assert f"{LARGEST:.1f}" == "0.5"
assert 28 / 32 == 0.875

# ---- selection: 7B on 8 x 80 GB
REM = [80 - M8[s] for s in (1, 2, 3)]
assert REM == [41.5, 53.75, 66]
LOSS = [4.3608, 3.2405, 2.5670, 2.1901, 2.1157, 1.9560, 1.7664, 1.6541]


# =====================================================================================
# helpers
# =====================================================================================
def callout(kind, text, y=-1.98, size=25):
    col = {"面试": QC, "误解": RED}[kind]
    tag = VGroup(RoundedRectangle(corner_radius=0.1, width=1.05, height=0.5, fill_color=col, fill_opacity=1, stroke_width=0),
                 T(kind, 24, BG, weight=BOLD))
    tag[1].move_to(tag[0])
    txt = T(text, size, INK)
    if txt.width > 11.0:
        assert 11.0 / txt.width * size >= 22, text
        txt.scale_to_fit_width(11.0)
    row = VGroup(tag, txt).arrange(RIGHT, buff=0.3)
    bg = RoundedRectangle(corner_radius=0.14, width=row.width + 0.6, height=0.78, fill_color=PANEL, fill_opacity=0.95,
                          stroke_color=col, stroke_width=2)
    row.move_to(bg)
    return VGroup(bg, row).move_to([0, y, 0])


def card(head, lines, color, size=26, width=12.0):
    h = T(head, size=26, color=color, weight=BOLD)
    body = [T(l, size=size, color=c) for l, c in lines]
    grp = VGroup(h, *body).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
    if grp.width > width:
        assert width / grp.width * size >= 22, head
        grp.scale_to_fit_width(width)
    fr = SurroundingRectangle(grp, color=color, buff=0.3, corner_radius=0.12, stroke_width=2.5)
    fr.set_fill(PANEL, opacity=0.97)
    return VGroup(fr, grp)


def misc(wrong, rights):
    return card("常见误解", [("✗  " + wrong, INK)] + [(("✓  " if i == 0 else "    ") + r, VC) for i, r in enumerate(rights)], RED)


def lab(text, size=24, color=INK, **kw):
    return T(text, size=size, color=color, **kw)


def tbox(label, w, h, color, size=22, fo=0.22, mono=False, tcolor=INK):
    r = RoundedRectangle(corner_radius=0.08, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    t = (M if mono else T)(label, size=size, color=tcolor)
    if t.width > w * 0.92:
        assert w * 0.92 / t.width * size >= 22, label
        t.scale_to_fit_width(w * 0.92)
    return VGroup(r, t.move_to(r))


# ---- section-2 bars (8 GPUs)
U = 0.036
BASE = -2.05
BW = 0.56
XS = [-6.0 + 0.74 * i for i in range(8)]
BAR_MID = (XS[0] + XS[-1]) / 2
TYPES = [("p", QC), ("g", KC), ("o", VC)]
COL = dict(TYPES)


def rect_at(x, y0, gb, color, op=0.85, w=BW):
    h = max(gb * U, 0.02)
    r = Rectangle(width=w, height=h, stroke_color=BG, stroke_width=1.2, fill_color=color, fill_opacity=op)
    r.move_to([x, y0 + h / 2, 0])
    return r


def build_bar(x, amounts):
    y = BASE
    out = {}
    for t, c in TYPES:
        out[t] = rect_at(x, y, amounts[t], c)
        y += amounts[t] * U
    return out


class ZeroVideo(Explainer):
    VIDEO_NAME = "zero"

    # ------------------------------------------------------------ infrastructure
    def say(self, text, *anims, **kw):
        if "extra" in kw:
            kw["extra"] = max(0.0, kw["extra"] - TRIM)
        super().say(text, *anims, **kw)
        self.audit(text)

    def audit(self, tag):
        out = []
        tops = [m for m in self.mobjects if m is not self.cap and m is not self.sec]
        for m in tops:
            if m.get_family() and m.width > 0:
                l, r, b, t = m.get_left()[0], m.get_right()[0], m.get_bottom()[1], m.get_top()[1]
                if l < -6.68 or r > 6.68 or b < -2.6 or t > 3.08:
                    out.append(f"OUT {type(m).__name__} [{l:.2f},{r:.2f}]x[{b:.2f},{t:.2f}]")
        texts = []
        for m in tops:
            for sm in m.get_family():
                if isinstance(sm, Text) and sm.width > 0.01 and sm.get_fill_opacity() > 0.3:
                    texts.append(sm)
        for i in range(len(texts)):
            a = texts[i]
            for j in range(i + 1, len(texts)):
                b2 = texts[j]
                if (a.get_left()[0] < b2.get_right()[0] - 0.03 and b2.get_left()[0] < a.get_right()[0] - 0.03 and
                        a.get_bottom()[1] < b2.get_top()[1] - 0.03 and b2.get_bottom()[1] < a.get_top()[1] - 0.03):
                    out.append(f"OVERLAP '{a.text[:18]}' / '{b2.text[:18]}'")
        if out:
            with open("/tmp/vid_zero/audit.txt", "a") as f:
                f.write(f"[{self.renderer.time:7.1f}] {tag}\n" + "".join("    " + o + "\n" for o in out))

    def sayq(self, text, first, *rest, extra=0.0):
        """One caption, several animation phases in sequence; total = max(reading time + extra, animations)."""
        extra = max(0.0, extra - TRIM)
        t0 = self.renderer.time
        anims, rt = first
        Explainer.say(self, text, *anims, run_time=rt, hold=0.01)
        for anims, rt in rest:
            self.play_more(*anims, run_time=rt)
        left = reading_time(text) + extra - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        s0, e0, txt = self.caps[-1]
        self.caps[-1] = (s0, self.renderer.time, txt)
        self.audit(text)

    def construct(self):
        only = os.environ.get("ZERO_ONLY")      # draft helper: ZERO_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("ZeRO 与 FSDP：把每张卡的一整份切成 1/N",
                            "16 字节从哪来、三级切分各省多少、通信为什么 2Ψ 和 3Ψ")
        secs = [self.sec_bytes, self.sec_stages, self.sec_comm, self.sec_zero3,
                self.sec_when, self.sec_fsdp, self.sec_offload, self.sec_myth]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "每参数 2 + 2 + 12 = 16 字节：7B 光模型状态就是 112 GB",
            "ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 再切参数",
            "ZeRO-1/2 = RS + AG，通信 2Ψ 和 DDP 一样；ZeRO-3 反向再 AG，3Ψ",
            "ZeRO 只切模型状态：激活不切，没切的部分加卡也不降",
            "FSDP = PyTorch 原生 ZeRO-3：按 block 包单元，预取把 AG 藏起来",
            "offload 用 PCIe 和 CPU 换显存：卡少才用，卡够就加卡",
        ])

    # ================================================================ 1
    def sec_bytes(self):
        self.section("每个参数 16 字节从哪来", "1")
        sq = 0.55
        groups = [("bf16 参数", 2, QC), ("bf16 梯度", 2, KC), ("fp32 主权重", 4, VC), ("Adam m", 4, VC), ("Adam v", 4, VC)]
        gblocks = []
        row = VGroup()
        for name, nb, c in groups:
            blk = VGroup(*[Square(sq, stroke_color=BG, stroke_width=2, fill_color=c, fill_opacity=0.85)
                           for _ in range(nb)]).arrange(RIGHT, buff=0.04)
            gblocks.append(blk)
            row.add(blk)
        row.arrange(RIGHT, buff=0.3).move_to([0, 2.0, 0])
        tops = [T(n, 22, INK).next_to(b, UP, buff=0.14) for (n, _, _), b in zip(groups, gblocks)]
        bots = [T(f"{nb} 字节", 22, INK).next_to(b, DOWN, buff=0.12) for (_, nb, _), b in zip(groups, gblocks)]
        self.say("混合精度：前向反向都用 16 位，参数 2 字节、梯度 2 字节。",
                 LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in gblocks[:2]], lag_ratio=0.3),
                 *[FadeIn(t) for t in tops[:2]], *[FadeIn(t) for t in bots[:2]], run_time=1.2)

        # number line: bf16 values around 1.0
        def vx(v):
            return -2.5 + (v - 1.0) / 2 ** -7 * 3.0
        nl = Line([-4.6, 0.3, 0], [5.0, 0.3, 0], color=XC, stroke_width=3)
        ticks = VGroup()
        tlabs = VGroup()
        for v, s in [(1 - 2 ** -8, "0.9961"), (1.0, "1.0000"), (1 + 2 ** -7, "1.0078"), (1 + 2 ** -6, "1.0156")]:
            ticks.add(Line([vx(v), 0.15, 0], [vx(v), 0.45, 0], color=INK, stroke_width=3))
            tlabs.add(M(s, 22, INK).move_to([vx(v), -0.08, 0]))
        nlt = lab("bf16 在 1.0 附近能表示的数：间隔 2⁻⁷ ≈ 0.0078", 24, INK).move_to([0, 0.95, 0])
        self.say("但更新不能在 bf16 里做：1.0 附近相邻两个数差 0.0078。",
                 Create(nl), FadeIn(ticks), FadeIn(tlabs), FadeIn(nlt), run_time=1.2)
        dot = Dot([vx(1.0), 0.3, 0], radius=0.11, color=RED)
        half = DashedLine([vx(1 + 2 ** -8), 0.05, 0], [vx(1 + 2 ** -8), 0.6, 0], color=OC, stroke_width=2.5)
        halfl = M("0.0039", 22, OC).move_to([vx(1 + 2 ** -8), 0.75, 0])
        r1 = lab("1.0 + 0.0001 在 bf16 里舍入回 1.0：这步更新被吞掉", 26, RED).move_to([0, -0.75, 0])
        self.sayq("一步更新常只有 0.0001，不到半个间隔，加上去还是 1.0。",
                  ([FadeIn(dot), Create(half), FadeOut(nlt), FadeIn(halfl)], 0.7),
                  ([dot.animate.shift(RIGHT * 0.3)], 0.5), ([dot.animate.move_to([vx(1.0), 0.3, 0]), FadeIn(r1)], 0.6),
                  extra=0.6)
        gdot = Dot([vx(1.0), 0.3, 0], radius=0.11, color=VC)
        r2 = lab("连加 100 次：bf16 仍是 1.0000，fp32 是 1.0100", 26, VC).move_to([0, -1.4, 0])
        self.sayq("连加 100 次 bf16 还是 1.0，fp32 到了 1.0100：所以要 4 字节的 fp32 主权重。",
                  ([gdot.animate.move_to([vx(1.01), 0.3, 0]), FadeIn(r2)], 1.2),
                  ([FadeIn(gblocks[2], shift=UP * 0.2), FadeIn(tops[2]), FadeIn(bots[2])], 0.8), extra=0.6)
        self.wipe(keep=[*gblocks, *tops, *bots])
        brace = Brace(VGroup(*gblocks[2:]), DOWN, color=VC, buff=0.5)
        btxt = lab("优化器状态 4 + 4 + 4 = 12 字节，记作 K = 12", 24, VC).next_to(brace, DOWN, buff=0.12)
        self.say("Adam 的 m、v 也是 fp32，各 4 字节：优化器状态共 12 字节。",
                 LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in gblocks[3:]], lag_ratio=0.3),
                 *[FadeIn(t) for t in tops[3:]], *[FadeIn(t) for t in bots[3:]],
                 GrowFromCenter(brace), FadeIn(btxt), run_time=1.4)
        tot = lab("2 + 2 + 12 = 16 字节 / 参数   →   模型状态 16Ψ", 28, OC).move_to([0, -0.15, 0])
        self.say("每参数 16 字节；Ψ 记参数个数，模型状态就是 16Ψ。", FadeIn(tot, shift=UP * 0.2))
        big = M("7B：14 + 14 + 84 = 112 GB  >  80 GB", 28, INK).move_to([0, -0.95, 0])
        self.sayq("7B：14 + 14 + 84 = 112 GB，80 GB 的卡放不下，还没算激活。",
                  ([FadeIn(big, shift=UP * 0.2)], 0.8), ([Indicate(big, color=RED, scale_factor=1.05)], 1.0), extra=0.5)
        self.say("面试：16Ψ 就是参数 2Ψ、梯度 2Ψ、优化器状态 12Ψ。",
                 FadeIn(callout("面试", "16Ψ = 2Ψ 参数 + 2Ψ 梯度 + 12Ψ（fp32 主权重、m、v）"), shift=UP * 0.2), extra=0.8)

    # ================================================================ 2
    def shard(self, t):
        """Cut type-t block on every GPU into N pieces; piece i stays on GPU i."""
        pieces_all, keep, drop = [], [], []
        for i, b in enumerate(self.bars):
            r = b[t]
            h = r.height
            y0 = r.get_bottom()[1]
            ps = VGroup()
            for j in range(N):
                pr = Rectangle(width=BW, height=h / N, stroke_color=BG, stroke_width=1.0 if h < 1 else 1.6,
                               fill_color=COL[t], fill_opacity=0.85)
                pr.move_to([XS[i], y0 + h / N * (j + 0.5), 0])
                ps.add(pr)
            pieces_all.append(ps)
            for j in range(N):
                (keep if j == i else drop).append(ps[j])
        for i, b in enumerate(self.bars):
            self.remove(b[t])
            self.add(pieces_all[i])
        return pieces_all, keep, drop

    def toplabel(self, bars, gb):
        top = max(b["o"].get_top()[1] for b in bars)
        return lab(f"每卡 {g(gb)} GB", 26, INK).move_to([BAR_MID, top + 0.3, 0])

    def rebuild(self, pieces_all, t, amounts, stage):
        newbars = [build_bar(x, amounts) for x in XS]
        anims = []
        for i in range(N):
            for tt, _ in TYPES:
                if tt == t:
                    anims.append(ReplacementTransform(pieces_all[i][i], newbars[i][tt]))
                else:
                    anims.append(ReplacementTransform(self.bars[i][tt], newbars[i][tt]))
        newtop = self.toplabel(newbars, M8[stage])
        anims.append(ReplacementTransform(self.toplab, newtop))
        self.bars = newbars
        self.toplab = newtop
        return anims

    def panel(self, title, formula, nums):
        t = lab(title, 28, INK, weight=BOLD)
        f = M(formula, 24, INK)
        n = M(nums, 24, OC)
        return VGroup(t, f, n).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([0.75, -0.45, 0], aligned_edge=LEFT)

    def sec_stages(self):
        self.section("7B、8 张卡：逐级切开", "2")
        self.bars = [build_bar(x, {"p": P_GB, "g": G_GB, "o": O_GB}) for x in XS]
        glab = VGroup(*[M(f"G{i}", 22, INK).move_to([x, BASE - 0.26, 0]) for i, x in enumerate(XS)])
        self.toplab = self.toplabel(self.bars, M8[0])
        y80 = BASE + 80 * U
        line80 = DashedLine([XS[0] - 0.4, y80, 0], [XS[-1] + 0.4, y80, 0], color=RED, stroke_width=3, dash_length=0.12)
        l80 = lab("80 GB", 22, RED).next_to(line80, RIGHT, buff=0.1)
        leg = VGroup()
        for (t, c), name in zip(TYPES, ["16 位参数  2Ψ = 14 GB", "16 位梯度  2Ψ = 14 GB", "优化器状态  12Ψ = 84 GB"]):
            sw = Square(0.3, fill_color=c, fill_opacity=0.85, stroke_width=0)
            leg.add(VGroup(sw, lab(name, 24, INK)).arrange(RIGHT, buff=0.2))
        leg.arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([0.75, 2.3, 0], aligned_edge=LEFT)
        self.sayq("DDP：8 张卡各存一整份 112 GB，超过 80 GB；8 份一样的优化器状态全是冗余。",
                  ([LaggedStart(*[GrowFromEdge(VGroup(*b.values()), DOWN) for b in self.bars], lag_ratio=0.1),
                    FadeIn(glab), FadeIn(self.toplab), FadeIn(leg), Create(line80), FadeIn(l80)], 1.6),
                  ([*[Indicate(b["o"], color=OC, scale_factor=1.04) for b in self.bars]], 1.2))
        obs = lab("θᵢ 的更新只用 gᵢ、mᵢ、vᵢ", 26, OC).move_to([0.75, -0.45, 0], aligned_edge=LEFT)
        self.say("Adam 逐元素更新：第 i 个参数只用第 i 个 g、m、v。", FadeIn(obs, shift=UP * 0.2))
        pieces, keep, drop = self.shard("o")
        self.say("切成 8 段，GPU i 只负责第 i 段，其余 7 段的状态不必存。",
                 FadeOut(obs), *[p.animate.set_opacity(0.12) for p in drop],
                 *[Indicate(p, color=WHITE, scale_factor=1.06) for p in keep], run_time=1.4)
        p1 = self.panel("ZeRO-1：切优化器状态", "2Ψ + 2Ψ + 12Ψ/N", "14 + 14 + 10.5 = 38.5 GB")
        self.say("ZeRO-1：84 ÷ 8 = 10.5 GB，每卡降到 38.5 GB。",
                 *[FadeOut(p) for p in drop], *self.rebuild(pieces, "o", {"p": P_GB, "g": G_GB, "o": O_GB / N}, 1),
                 FadeIn(p1), run_time=1.5, extra=0.4)
        pieces, keep, drop = self.shard("g")
        p2 = self.panel("ZeRO-2：再切梯度", "2Ψ + (2+12)Ψ/N", "14 + 1.75 + 10.5 = 26.25 GB")
        self.sayq("梯度也只需自己那段的平均值：ZeRO-2，14 ÷ 8 = 1.75，每卡 26.25 GB。",
                  ([*[p.animate.set_opacity(0.12) for p in drop]], 0.9),
                  ([*[FadeOut(p) for p in drop], *self.rebuild(pieces, "g", {"p": P_GB, "g": G_GB / N, "o": O_GB / N}, 2),
                    ReplacementTransform(p1, p2)], 1.4), extra=0.6)
        pieces, keep, drop = self.shard("p")
        p3 = self.panel("ZeRO-3：再切参数", "(2+2+12)Ψ/N = 16Ψ/N", "1.75 + 1.75 + 10.5 = 14 GB")
        self.sayq("参数平时也只存 1/8，用到哪层再拼：ZeRO-3，每卡 14 GB，正好 1/8。",
                  ([*[p.animate.set_opacity(0.12) for p in drop]], 0.9),
                  ([*[FadeOut(p) for p in drop], *self.rebuild(pieces, "p", {"p": P_GB / N, "g": G_GB / N, "o": O_GB / N}, 3),
                    ReplacementTransform(p2, p3)], 1.4), extra=0.8)
        self.wipe()

        # table: N = 8, 64, ∞
        colx = [-5.2, -2.2, 0.9, 3.0, 5.1]
        ys = [2.45, 1.8, 1.2, 0.6, 0.0]
        hdr = ["方案", "每卡公式", "N = 8", "N = 64", "N → ∞"]
        tab = VGroup(*[lab(h, 24, XC).move_to([colx[j], ys[0], 0]) for j, h in enumerate(hdr)])
        rows_v = [["DDP", "16Ψ", "112", "112", "112"],
                  ["ZeRO-1", "4Ψ + 12Ψ/N", g(M8[1]), f"{M64[1]:.1f}", "28"],
                  ["ZeRO-2", "2Ψ + 14Ψ/N", g(M8[2]), f"{M64[2]:.1f}", "14"],
                  ["ZeRO-3", "16Ψ/N", g(M8[3]), g(M64[3]), "0"]]
        assert [float(r[4]) for r in rows_v] == FLOOR
        rowg = []
        for i, r in enumerate(rows_v):
            rg = VGroup()
            for j, v in enumerate(r):
                col = [XC, QC, KC, VC][i] if j == 0 else (OC if j == 4 else INK)
                rg.add(M(v + (" GB" if j >= 2 else ""), 24, col).move_to([colx[j], ys[i + 1], 0]))
            rowg.append(rg)
        sep = Line([-6.3, 2.12, 0], [6.3, 2.12, 0], color=LINE, stroke_width=2)
        self.say("加到 64 卡：ZeRO-3 降到 1.75 GB，ZeRO-1 只降到 29.3 GB。",
                 FadeIn(tab), Create(sep), *[FadeIn(r) for r in rowg[:3]], FadeIn(rowg[3]), run_time=1.4, extra=0.6)
        hl = SurroundingRectangle(VGroup(rowg[1][4], rowg[2][4]), color=OC, buff=0.12, corner_radius=0.1)
        c1 = callout("误解", "卡越多每卡越省？只有切开的部分按 1/N 降，复制的部分一分不少")
        self.say("误解：卡越多越省？ZeRO-1/2 没切的 16 位参数每卡仍是整份。",
                 Create(hl), Indicate(rowg[1][1], color=OC), Indicate(rowg[2][1], color=OC),
                 FadeIn(c1, shift=UP * 0.2), run_time=1.2, extra=0.8)
        c2 = callout("面试", "ZeRO-1：4Ψ + 12Ψ/N；ZeRO-2：2Ψ + 14Ψ/N；ZeRO-3：16Ψ/N")
        self.say("面试：这三条每卡公式要能脱口而出。",
                 FadeOut(c1), FadeIn(c2, shift=UP * 0.2), extra=0.8)

    # ================================================================ 3
    def sec_comm(self):
        self.section("通信：把 all-reduce 拆成两半", "3")
        cw, ch = 0.62, 0.48
        rcol = [QC, KC, VC, PURPLE]
        m1 = matrix([[str(v) for v in row] for row in BASE4], w=cw, h=ch, size=22,
                    fills=[[heat(rcol[r], 0.45)] * 4 for r in range(4)])
        m2 = matrix([[str(SUMS[k]) if k == r else "·" for k in range(4)] for r in range(4)], w=cw, h=ch, size=22,
                    fills=[[heat(OC, 0.7) if k == r else PANEL2 for k in range(4)] for r in range(4)])
        m3 = matrix([[str(s) for s in SUMS] for r in range(4)], w=cw, h=ch, size=22,
                    fills=[[heat(OC, 0.7)] * 4 for r in range(4)])
        Y = 0.95
        m1.move_to([-3.7, Y, 0]); m2.move_to([0.4, Y, 0]); m3.move_to([4.5, Y, 0])
        rl = VGroup(*[M(f"rank{r}", 22, INK).next_to(m1[r], LEFT, buff=0.15) for r in range(4)])
        t1 = lab("每卡一份梯度", 24).next_to(m1, UP, buff=0.22)
        t2 = lab("reduce-scatter 后", 24).next_to(m2, UP, buff=0.22)
        t3 = lab("all-gather 后", 24).next_to(m3, UP, buff=0.22)
        a1 = arrow(m1.get_right(), m2.get_left(), color=OC)
        a2 = arrow(m2.get_right(), m3.get_left(), color=OC)
        self.say("DDP 反向后 all-reduce：4 张卡各 4 个梯度，人人要拿到总和。",
                 FadeIn(m1), FadeIn(rl), FadeIn(t1), run_time=1.0)
        colbox = SurroundingRectangle(VGroup(*[m1[r][0] for r in range(4)]), color=OC, buff=0.05)
        ex = M("0 + 10 + 20 + 30 = 60", 26, OC).move_to([-3.2, -1.0, 0])
        self.sayq("第一步 reduce-scatter：rank i 只把第 i 段加起来。",
                  ([Create(colbox), FadeIn(ex), GrowArrow(a1), FadeIn(t2)], 0.9),
                  ([LaggedStart(*[FadeIn(m2[r]) for r in range(4)], lag_ratio=0.25)], 1.2), extra=0.4)
        eq = M("all-reduce = reduce-scatter + all-gather", 26, INK).move_to([1.2, -1.0, 0])
        eq2 = lab("两步的结果和直接 all-reduce 逐位相同", 24, VC).move_to([1.2, -1.6, 0])
        self.sayq("第二步 all-gather 把加好的段发给所有人：两步合起来就是 all-reduce。",
                  ([GrowArrow(a2), FadeIn(t3), FadeOut(colbox),
                    LaggedStart(*[FadeIn(m3[r]) for r in range(4)], lag_ratio=0.25)], 1.4),
                  ([FadeOut(ex), FadeIn(eq), FadeIn(eq2)], 0.8), extra=0.6)
        self.wipe()

        # ring cost
        cx, cy, rad = -4.45, 0.45, 1.3
        pos = [np.array([cx + rad * np.cos(a), cy + rad * np.sin(a), 0]) for a in (np.pi / 2, 0, -np.pi / 2, np.pi)]
        nodes = VGroup(*[tbox(f"rank{r}", 1.25, 0.6, rcol[r], size=22, mono=True).move_to(pos[r]) for r in range(4)])
        ring = VGroup(*[CurvedArrow(pos[r] + (pos[(r + 1) % 4] - pos[r]) * 0.28, pos[(r + 1) % 4] - (pos[(r + 1) % 4] - pos[r]) * 0.28,
                                    color=INK2, angle=-PI / 4, stroke_width=3, tip_length=0.18) for r in range(4)])
        chunks = VGroup(*[Square(0.26, fill_color=rcol[r], fill_opacity=1, stroke_width=0).move_to(pos[r] + UP * 0.48)
                          for r in range(4)])
        lx = -2.0
        L1 = lab("每步每卡只发 1 段：Ψ/N 个元素", 26).move_to([lx, 2.3, 0], aligned_edge=LEFT)
        L2 = M("reduce-scatter：N−1 步 → (N−1)/N·Ψ", 24).move_to([lx, 1.55, 0], aligned_edge=LEFT)
        L3 = M("all-gather：  再 N−1 步 → (N−1)/N·Ψ", 24).move_to([lx, 0.95, 0], aligned_edge=LEFT)
        L4 = M("all-reduce 合计 2(N−1)/N·Ψ ≈ 2Ψ", 26, OC).move_to([lx, 0.2, 0], aligned_edge=LEFT)
        L5 = M("7B、8 卡：2 × 7/8 × 14 GB = 24.5 GB", 26, INK).move_to([lx, -0.6, 0], aligned_edge=LEFT)

        def hop(k):
            return [chunks[r].animate.move_to(pos[(r + k) % 4] + UP * 0.48) for r in range(4)]
        self.sayq("ring：卡连成环，每步每卡只传 1/N 段给邻居。",
                  ([FadeIn(nodes), Create(ring), FadeIn(L1)], 1.0), ([FadeIn(chunks)], 0.3), (hop(1), 0.8))
        self.sayq("两半各走 N − 1 步：每卡共发 2(N−1)/N·Ψ ≈ 2Ψ，和卡数几乎无关。",
                  ([FadeIn(L2)], 0.5), (hop(2), 0.6), (hop(3), 0.6), ([FadeIn(L3), FadeIn(L4)], 0.6), extra=0.6)
        self.say("7B、8 卡、16 位梯度：每步每卡发 24.5 GB。", FadeIn(L5, shift=UP * 0.2), extra=0.4)
        self.wipe()

        # ZeRO-1/2 flow
        steps = [("反向得完整梯度", XC), ("RS 梯度：Ψ", KC), ("Adam 只更新 1/N", VC), ("AG 新参数：Ψ", QC)]
        fl = VGroup(*[tbox(s, 2.75, 0.75, c, size=24) for s, c in steps]).arrange(RIGHT, buff=0.38).move_to([0, 2.15, 0])
        fa = VGroup(*[arrow(fl[i].get_right(), fl[i + 1].get_left(), color=INK2, buff=0.04) for i in range(3)])
        ftot = lab("Ψ + Ψ = 2Ψ，和 DDP 一样", 26, OC).move_to([0, 1.3, 0])
        self.sayq("ZeRO-1/2 在两半中间插一步：只更新自己那 1/N。",
                  ([FadeIn(fl[0]), FadeIn(fl[1]), GrowArrow(fa[0])], 0.8),
                  ([FadeIn(fl[2]), GrowArrow(fa[1]), FadeIn(fl[3]), GrowArrow(fa[2])], 0.9))
        self.say("RS 一个 Ψ，AG 一个 Ψ：显存省了，通信没多。", FadeIn(ftot, shift=UP * 0.2))
        # measured bars
        base, uy = -1.05, 0.55
        bx = [-4.2, -1.4, 1.4, 4.2]
        kc = {"AR": SC, "RS": KC, "AG": QC}
        bars = VGroup()
        vlabs = VGroup()
        nlabs = VGroup()
        for (name, parts), x in zip(TOY_COMM, bx):
            y = base
            seg = VGroup()
            for k, v in parts:
                r = Rectangle(width=1.1, height=v * uy, stroke_color=BG, stroke_width=1.5, fill_color=kc[k], fill_opacity=0.85)
                r.move_to([x, y + v * uy / 2, 0])
                seg.add(VGroup(r, M(k, 22, BG).move_to(r)))
                y += v * uy
            bars.add(seg)
            tot = sum(v for _, v in parts)
            vlabs.add(M(f"{tot:.2f}Ψ", 24, INK).move_to([x, y + 0.22, 0]))
        nm = ["DDP", "ZeRO-1（AR 版）", "ZeRO-2", "ZeRO-3"]
        for x, n in zip(bx, nm):
            nlabs.add(lab(n, 22, INK).move_to([x, base - 0.25, 0]))
        hl = SurroundingRectangle(VGroup(bars[1], vlabs[1]), color=RED, buff=0.08)
        self.sayq("手写版实测：DDP、ZeRO-2 都是 2.00Ψ；ZeRO-1 若用 all-reduce，3.00Ψ。",
                  ([*[GrowFromEdge(b, DOWN) for b in bars], FadeIn(vlabs), FadeIn(nlabs)], 1.4),
                  ([Create(hl)], 0.7), extra=0.8)
        c1 = callout("面试", "ZeRO-1/2 = all-reduce 拆成 RS + AG，中间只更新 1/N：通信仍是 2Ψ")
        self.say("面试：ZeRO-1/2 是拆开的 all-reduce，两者只差梯度缓冲留不留。",
                 FadeOut(hl), FadeIn(c1, shift=UP * 0.2), extra=1.0)

    # ================================================================ 4
    def sec_zero3(self):
        self.section("ZeRO-3：一层的时间线", "4")
        bx = [-5.2, -3.4, -1.6, 0.2]
        rcol = [QC, KC, VC, PURPLE]
        slots_y = [1.55, 1.05, 0.55, 0.05]
        PW, PH = 0.66, 0.42
        wx_off, gx_off = -0.36, 0.36

        def wpiece(j, i, grad=False):
            c = rcol[j]
            r = RoundedRectangle(corner_radius=0.05, width=PW, height=PH, stroke_color=c, stroke_width=2,
                                 fill_color=c, fill_opacity=0.35 if grad else 0.75)
            lb = M(("g" if grad else "W") + str(j), 22, INK).move_to(r)
            return VGroup(r, lb).move_to([bx[i] + (gx_off if grad else wx_off), slots_y[j], 0])

        boxes, glabs = VGroup(), VGroup()
        for i in range(4):
            b = RoundedRectangle(corner_radius=0.12, width=1.6, height=2.45, stroke_color=LINE, stroke_width=2,
                                 fill_color=PANEL, fill_opacity=0.6).move_to([bx[i], 0.9, 0])
            boxes.add(b)
            glabs.add(M(f"GPU{i}", 22, INK).next_to(b, DOWN, buff=0.12))
        colh = VGroup(*[VGroup(M("W", 22, INK).move_to([bx[i] + wx_off, 2.45, 0]),
                               M("g", 22, INK).move_to([bx[i] + gx_off, 2.45, 0])) for i in range(4)])
        own = [wpiece(i, i) for i in range(4)]
        self.say("ZeRO-3：一层的 W 切成 4 片，GPU i 平时只存 Wi。",
                 FadeIn(boxes), FadeIn(glabs), FadeIn(colh), *[FadeIn(o) for o in own], run_time=1.2)
        px = 1.45
        hdrc = lab("这一层每步的通信", 24, XC).move_to([px, 2.4, 0], aligned_edge=LEFT)
        lines = [lab("① 前向前 all-gather W：Ψ", 24), lab("② 反向前再 all-gather W：Ψ", 24),
                 lab("③ reduce-scatter 梯度：Ψ", 24)]
        for k, l in enumerate(lines):
            l.move_to([px, 1.75 - 0.6 * k, 0], aligned_edge=LEFT)

        def phase(txt, color=OC):
            return lab(txt, 26, color).move_to([-2.5, -1.55, 0])

        def gather_anims():
            copies, anims = [], []
            for i in range(4):
                for j in range(4):
                    if j != i:
                        dst = wpiece(j, i)
                        copies.append(dst)
                        anims.append(TransformFromCopy(own[j], dst, path_arc=-0.6))
            return copies, anims

        ph = phase("前向：all-gather 拼出完整 W")
        copies, anims = gather_anims()
        self.say("前向到这层，先 all-gather，每张卡拼出完整 W。",
                 FadeIn(ph), FadeIn(hdrc), *anims, FadeIn(lines[0]), run_time=1.8)
        ph2 = phase("y = x·Wᵀ：各卡用自己那份数据")
        fulls = [VGroup(own[i], *[c for c in copies if abs(c.get_center()[0] - (bx[i] + wx_off)) < 0.01]) for i in range(4)]
        ph3 = phase("算完立刻释放别人的 3 片", color=INK)
        self.sayq("用完整 W 算 y = x·Wᵀ，各卡算自己那批数据；算完立刻释放别人的 3 片。",
                  ([FadeTransform(ph, ph2), *[Indicate(f, color=OC, scale_factor=1.05) for f in fulls]], 1.2),
                  ([FadeTransform(ph2, ph3), *[FadeOut(c) for c in copies]], 1.0), extra=0.4)
        ph4 = phase("反向：dx = g·W 还要完整 W")
        copies2, anims2 = gather_anims()
        self.say("反向算 dx = g·W 还要完整 W：再 all-gather 一次。",
                 FadeTransform(ph3, ph4), *anims2, FadeIn(lines[1]), run_time=1.8, extra=0.4)
        gp = [[wpiece(j, i, grad=True) for j in range(4)] for i in range(4)]
        ph5 = phase("dW = gᵀ·x：每卡一整层梯度")
        keepg = [gp[i][i] for i in range(4)]
        dropg = [gp[i][j] for i in range(4) for j in range(4) if j != i]
        ph6 = phase("RS：相加后 GPU i 只留 gi", color=INK)
        self.sayq("算出整层梯度 dW，再 reduce-scatter：GPU i 只留第 i 片，其余全扔。",
                  ([FadeTransform(ph4, ph5), *[FadeIn(p) for row in gp for p in row]], 1.0),
                  ([FadeTransform(ph5, ph6), FadeIn(lines[2]), *[FadeOut(c) for c in copies2], *[FadeOut(d) for d in dropg],
                    *[x.animate.set_fill(opacity=0.85) for x in keepg]], 1.3), extra=0.5)
        self.wipe()

        # timeline of one layer
        def seg(xa, xb, y, h, color, label=None, size=22, mono=True, fo=0.3):
            r = RoundedRectangle(corner_radius=0.06, width=xb - xa, height=h, stroke_color=color, stroke_width=2,
                                 fill_color=color, fill_opacity=fo).move_to([(xa + xb) / 2, y, 0])
            if label is None:
                return r
            t = (M if mono else T)(label, size=size, color=INK)
            assert t.width <= (xb - xa) * 0.95, label
            return VGroup(r, t.move_to(r))
        yc, yk, ym = 2.25, 1.3, 0.25
        lanes = VGroup(lab("通信", 24, XC).move_to([-6.0, yc, 0]), lab("计算", 24, XC).move_to([-6.0, yk, 0]),
                       lab("W 显存", 24, XC).move_to([-6.0, ym, 0]))
        ag1 = seg(-5.4, -4.1, yc, 0.62, QC, "① AG W", mono=False)
        fw = seg(-4.1, -2.7, yk, 0.62, VC, "前向", mono=False)
        oth = lab("其他层", 22, INK).move_to([-1.95, yk, 0])
        ag2 = seg(-1.25, 0.05, yc, 0.62, QC, "② AG W", mono=False)
        bw = seg(0.05, 4.35, yk, 0.62, OC, "dx = g·W  dW = gᵀ·x")
        rs = seg(4.35, 5.95, yc, 0.62, KC, "③ RS dW", mono=False)
        shardbar = seg(-5.4, 6.25, ym - 0.28, 0.16, XC, fo=0.6)
        fb1 = seg(-5.4, -2.7, ym + 0.08, 0.56, QC, "完整 W", mono=False, fo=0.45)
        fb2 = seg(-1.25, 5.95, ym + 0.08, 0.56, QC, "完整 W（+ 完整 dW）", mono=False, fo=0.45)
        shl = lab("平时 1/N", 22, INK).move_to([-1.95, ym + 0.15, 0])
        self.sayq("画成时间线：① 前向 AG，② 反向 AG，③ 梯度 RS；平时只有 1/N。",
                  ([FadeIn(lanes), FadeIn(shardbar), FadeIn(shl)], 0.6), ([FadeIn(ag1), FadeIn(fb1)], 0.6),
                  ([FadeIn(fw), FadeIn(oth)], 0.6), ([FadeIn(ag2), FadeIn(fb2)], 0.6), ([FadeIn(bw)], 0.6),
                  ([FadeIn(rs)], 0.6), extra=0.5)
        s1 = lab("三段通信各约 Ψ：合计 3Ψ，是 DDP 2Ψ 的 1.5 倍", 26, OC).move_to([0, -0.75, 0])
        s2 = M("7B、8 卡：3 × 7/8 × 14 GB = 36.75 GB（DDP 24.5 GB）", 24, INK).move_to([0, -1.35, 0])
        self.say("三段各约 Ψ，共 3Ψ，是 DDP 的 1.5 倍：7B 每卡 36.75 GB。",
                 Indicate(VGroup(ag1, ag2, rs), color=OC, scale_factor=1.04), FadeIn(s1), FadeIn(s2), run_time=1.2, extra=0.6)
        self.say("为什么不留着完整 W？那就退回 ZeRO-2 的显存。",
                 Indicate(shl, color=RED, scale_factor=1.2), run_time=1.0, extra=0.4)
        self.say("面试：前向 AG + 反向 AG + 梯度 RS；step 后不用再 AG。",
                 FadeOut(s2), FadeIn(callout("面试", "ZeRO-3：前向 AG + 反向 AG + 梯度 RS = 3Ψ，换来参数也只存 1/N"), shift=UP * 0.2),
                 extra=1.0)

    # ================================================================ 5
    def sec_when(self):
        self.section("谁在什么时候完整；激活不归 ZeRO 管", "5")
        cx = [-1.3, 0.85, 3.0, 5.15]
        ry = [1.75, 1.1, 0.45]
        hdr = VGroup(*[M(n, 24, c).move_to([x, 2.45, 0]) for n, c, x in zip(["DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3"], [XC, QC, KC, VC], cx)])
        rlb = VGroup(*[lab(n, 24, INK).move_to([-4.6, y, 0]) for n, y in zip(["16 位参数", "16 位梯度", "优化器状态"], ry)])
        full = [[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]]
        cells = [[tbox("整份" if full[r][c] else "1/N", 1.75, 0.5, RED if full[r][c] else VC, size=24,
                       fo=0.2 if full[r][c] else 0.35).move_to([cx[c], ry[r], 0]) for c in range(4)] for r in range(3)]
        self.say("四种方案摆一起：每格是这项在每卡存整份还是 1/N。",
                 FadeIn(hdr), FadeIn(rlb), *[FadeIn(c) for row in cells for c in row], run_time=1.2)
        ty = -0.4
        t1 = lab("ZeRO-2：反向中按桶边算边 RS，完整梯度从不同时存在", 24, KC).move_to([0, ty, 0])
        self.say("ZeRO-2 反向中按桶边算边 RS，完整梯度从不同时存在。",
                 Indicate(cells[1][2], color=KC, scale_factor=1.1), FadeIn(t1), run_time=1.0)
        t2 = lab("ZeRO-3 峰值多出最大一层：65,792 个参数 × 4 字节 × 2 = 514 KB", 24, VC).move_to([0, ty - 0.6, 0])
        self.say("ZeRO-3 峰值只多最大一层：玩具 MLP 实测多 514 KB。",
                 Indicate(cells[0][3], color=VC, scale_factor=1.1), FadeIn(t2), run_time=1.0, extra=0.3)
        t3a = M("q_proj [128, 128]：模块上 shape [0]，平时不在", 24, INK).move_to([0, ty - 1.2, 0])
        t3b = M("RMSNorm [128]：小于阈值 1000，gather 后常驻", 24, INK).move_to([0, ty - 1.8, 0])
        self.say("小参数反复 gather 不划算：RMSNorm 常驻，q_proj 平时不在。",
                 FadeIn(t3a), FadeIn(t3b), run_time=1.0, extra=0.5)
        self.wipe()

        # activations
        u, base = 0.045, -2.05
        x1, x2 = -4.6, -2.2
        y80 = base + 80 * u
        l80 = DashedLine([-5.7, y80, 0], [-1.1, y80, 0], color=RED, stroke_width=3, dash_length=0.12)
        l80t = lab("80 GB", 22, RED).next_to(l80, LEFT, buff=0.1)

        def blk(x, y0, gbv, c, label=None):
            h = gbv * u
            r = Rectangle(width=1.3, height=h, stroke_color=BG, stroke_width=1.5, fill_color=c, fill_opacity=0.85)
            r.move_to([x, y0 + h / 2, 0])
            if label is None:
                return r
            return VGroup(r, lab(label, 22, BG).move_to(r))
        ms1 = blk(x1, base, M8[3], VC, "14")
        ms2 = blk(x2, base, M8[3], VC, "14")
        act1 = blk(x1, base + M8[3] * u, ACT, SC, "激活 73")
        ck_in = blk(x2, base + M8[3] * u, CKPT_IN, PURPLE)
        ck_l = blk(x2, base + (M8[3] + CKPT_IN) * u, ACT_L, SC)
        n1 = lab("不检查点", 22, INK).move_to([x1, base - 0.26, 0])
        n2 = lab("激活检查点", 22, INK).move_to([x2, base - 0.26, 0])
        v1 = M("87 GB", 24, RED).next_to(act1, UP, buff=0.1)
        v2 = M("20.6 GB", 24, VC).next_to(ck_l, UP, buff=0.1)
        rx = -0.8
        a1 = lab("ZeRO 切的只是模型状态", 26, INK).move_to([rx, 2.4, 0], aligned_edge=LEFT)
        a2 = lab("激活：每卡各算各的 micro-batch，一点不切", 24, INK).move_to([rx, 1.85, 0], aligned_edge=LEFT)
        f1 = M("每层激活 ≈ 34·s·b·h 字节", 26, OC).move_to([rx, 1.1, 0], aligned_edge=LEFT)
        f2 = M("s = 4096, b = 4, h = 4096 → 2.28 GB", 24, INK).move_to([rx, 0.55, 0], aligned_edge=LEFT)
        f3 = M("× 32 层 = 73 GB", 24, INK).move_to([rx, 0.0, 0], aligned_edge=LEFT)
        self.say("表里没有激活：ZeRO 只切模型状态，激活每卡各算各的。",
                 FadeIn(ms1), FadeIn(n1), Create(l80), FadeIn(l80t), FadeIn(a1), FadeIn(a2), run_time=1.0)
        self.say("粗估每层激活 34·s·b·h 字节：b = 4 时一层 2.28 GB。",
                 FadeIn(f1), FadeIn(f2), run_time=0.8, extra=0.5)
        self.say("32 层 73 GB：加上 ZeRO-3 的 14 GB，87 GB 照样超。",
                 FadeIn(f3), GrowFromEdge(act1, DOWN), FadeIn(v1), run_time=1.2, extra=0.3)
        f4 = M("检查点：每层只存输入 2·s·b·h", 24, PURPLE).move_to([rx, -0.75, 0], aligned_edge=LEFT)
        f5 = M("4.3 + 2.3（正在反向的一层）= 6.6 GB", 24, INK).move_to([rx, -1.3, 0], aligned_edge=LEFT)
        self.say("省激活靠检查点：每层只存输入，共约 6.6 GB。",
                 FadeIn(ms2), FadeIn(n2), GrowFromEdge(VGroup(ck_in, ck_l), DOWN), FadeIn(v2), FadeIn(f4), FadeIn(f5),
                 run_time=1.2, extra=0.6)
        self.wipe()
        mc = misc("ZeRO-3 把激活也切成了 1/N",
                  ["激活跟着 micro-batch × 序列长度走，ZeRO 不碰它；",
                   "省激活靠检查点、减小 micro-batch 或序列并行"]).move_to([0, 0.75, 0])
        self.say("误解：ZeRO-3 也把激活切成 1/N？不会。", FadeIn(mc, shift=UP * 0.15), extra=2.0)
        self.say("面试：ZeRO 切的是模型状态，激活另算。",
                 FadeIn(callout("面试", "ZeRO 切的是模型状态（参数、梯度、优化器状态）；激活另算"), shift=UP * 0.2), extra=0.8)

    # ================================================================ 6
    def sec_fsdp(self):
        self.section("FSDP：wrap 单元与预取", "6")
        rows = [("FULL_SHARD", "＝ ZeRO-3", "reshard_after_forward = True", VC),
                ("SHARD_GRAD_OP", "≈ ZeRO-2", "前向后不释放 = False", KC),
                ("NO_SHARD", "＝ DDP", "不切", XC),
                ("HYBRID_SHARD", "机内切", "机内 FULL_SHARD，机间复制", PURPLE)]
        tab = VGroup()
        for k, (a, b, c, col) in enumerate(rows):
            y = 2.3 - 0.62 * k
            tab.add(VGroup(M(a, 24, INK).move_to([-4.3, y, 0]), lab(b, 24, col).move_to([-1.4, y, 0]),
                           (M if k == 0 else T)(c, size=22 if k == 0 else 24, color=INK).move_to([2.9, y, 0])))
        self.say("FSDP 是 PyTorch 原生的全切分：FULL_SHARD 就是 ZeRO-3。",
                 FadeIn(tab[0], shift=RIGHT * 0.2), FadeIn(tab[2], shift=RIGHT * 0.2), run_time=1.0)
        self.say("SHARD_GRAD_OP 前向后不释放参数，相当于 ZeRO-2。",
                 FadeIn(tab[1], shift=RIGHT * 0.2), FadeIn(tab[3], shift=RIGHT * 0.2), run_time=1.0)
        self.wipe()

        root = tbox("根：embed + norm", 3.2, 0.8, XC, size=22)
        blks = [tbox(f"Block {i}", 1.8, 0.8, QC, size=24, mono=True) for i in range(4)]
        units = VGroup(root, *blks).arrange(RIGHT, buff=0.22).move_to([0, 1.55, 0])
        br = Brace(units, UP, color=OC, buff=0.12)
        tags = VGroup(br, M("fully_shard × 5：每个单元各一次", 24, OC).next_to(br, UP, buff=0.1))
        self.say("每个 block 调一次 fully_shard，根模块再调一次。",
                 LaggedStart(*[FadeIn(u_, shift=DOWN * 0.15) for u_ in units], lag_ratio=0.15), FadeIn(tags), run_time=1.4)
        w1 = lab("单元 = 一次 gather、一次释放的粒度：单元内的参数一起拼、一起扔", 24, INK).move_to([0, 0.85, 0])
        e1 = M("embed   [6400, 128] → 本地 [1600, 128]", 24, INK).move_to([0, 0.15, 0])
        e2 = M("q_proj  [128, 128]  → 本地 [32, 128]", 24, INK).move_to([0, -0.4, 0])
        e3 = M("每卡 426,336 / 1,705,344 = 1/4", 24, VC).move_to([0, -0.95, 0])
        self.say("一个单元一起拼、一起扔；实测每个参数切成 1/4。",
                 FadeIn(w1), FadeIn(e1), FadeIn(e2), FadeIn(e3), run_time=1.2, extra=0.6)
        self.wipe()

        # event strip
        tw, gap = 0.56, 0.07
        ccol = {"A": QC, "R": KC, "F": VC, "B": OC}

        def strip(seq, y, x0):
            g_ = VGroup()
            for k, s in enumerate(seq):
                g_.add(tbox(s, tw, 0.5, ccol[s[0]], size=22, mono=True, fo=0.3).move_to([x0 + k * (tw + gap), y, 0]))
            return g_
        sx0 = -4.6
        rf = lab("前向", 24, XC).move_to([-5.7, 2.3, 0])
        rb = lab("反向", 24, XC).move_to([-5.7, 1.5, 0])
        sf = strip(FWD, 2.3, sx0)
        sb = strip(BWD, 1.5, sx0)
        self.sayq("实测一步：前向每个 block 算之前先 AG，反向再 AG、算完就 RS。",
                  ([FadeIn(rf), LaggedStart(*[FadeIn(t) for t in sf], lag_ratio=0.12)], 1.5),
                  ([FadeIn(rb), LaggedStart(*[FadeIn(t) for t in sb], lag_ratio=0.1)], 1.8), extra=0.6)
        c1 = M("reshard = True ：AG 2.00 + RS 1.00 = 3.00 × 参数字节", 24, OC).move_to([0, 0.65, 0])
        c2 = M("reshard = False：AG 1.00 + RS 1.00 = 2.00 × 参数字节", 24, INK).move_to([0, 0.1, 0])
        self.say("一步 AG 10 次共 2.00 倍参数字节，RS 1.00 倍；关掉 reshard 是 2.00。",
                 FadeIn(c1), FadeIn(c2), run_time=1.0, extra=0.6)
        self.wipe()

        # prefetch timeline
        sc_, tx0 = 1.4, -4.6

        def gantt(tl, yc_, yk_):
            comm, comp, _ = tl
            g_ = VGroup()
            for i, (s, d) in enumerate(comm):
                r = Rectangle(width=d * sc_, height=0.48, stroke_color=BG, stroke_width=1.5, fill_color=QC, fill_opacity=0.75)
                r.move_to([tx0 + (s + d / 2) * sc_, yc_, 0])
                g_.add(VGroup(r, M(f"AG{i}", 22, BG).move_to(r)))
            for i, (s, d) in enumerate(comp):
                r = Rectangle(width=d * sc_, height=0.48, stroke_color=BG, stroke_width=1.5, fill_color=VC, fill_opacity=0.75)
                r.move_to([tx0 + (s + d / 2) * sc_, yk_, 0])
                g_.add(VGroup(r, M(f"L{i}", 22, BG).move_to(r)))
            return g_
        h1 = lab("不预取", 26, INK).move_to([-5.6, 2.5, 0])
        lc1 = VGroup(lab("通信", 22, XC).move_to([-5.6, 1.95, 0]), lab("计算", 22, XC).move_to([-5.6, 1.4, 0]))
        g1 = gantt(TL_NO, 1.95, 1.4)
        e1_ = M("前向 6.4", 26, RED).move_to([tx0 + TL_NO[2] * sc_ + 0.15, 1.4, 0], aligned_edge=LEFT)
        h2 = lab("预取", 26, INK).move_to([-5.6, 0.55, 0])
        lc2 = VGroup(lab("通信", 22, XC).move_to([-5.6, 0.0, 0]), lab("计算", 22, XC).move_to([-5.6, -0.55, 0]))
        g2 = gantt(TL_PF, 0.0, -0.55)
        e2_ = M("前向 4.6", 26, VC).move_to([tx0 + TL_PF[2] * sc_ + 0.15, -0.55, 0], aligned_edge=LEFT)
        self.say("不预取：每层等 AG 完才算，4 层要 6.4。",
                 FadeIn(h1), FadeIn(lc1), LaggedStart(*[FadeIn(b) for b in g1], lag_ratio=0.08), FadeIn(e1_), run_time=1.6)
        self.say("预取：算第 i 层时就 AG 第 i+1 层，只要 4.6。",
                 FadeIn(h2), FadeIn(lc2), LaggedStart(*[FadeIn(b) for b in g2], lag_ratio=0.08), FadeIn(e2_), run_time=1.6,
                 extra=0.4)
        cost = lab("代价：同一时刻有两个单元的完整参数", 24, OC).move_to([0, -1.3, 0])
        self.say("代价：同时存两个单元的完整参数；包太粗就是全模型一起拼。", FadeIn(cost))
        self.say("面试：一个 block 一个单元，预取把 AG 藏在计算后面。",
                 FadeOut(cost), FadeIn(callout("面试", "FSDP = ZeRO-3：一个 block 一个单元，预取把 AG 藏在计算后面")),
                 run_time=0.8, extra=1.0)

    # ================================================================ 7
    def sec_offload(self):
        self.section("CPU / NVMe offload 与它的代价", "7")
        gpu = RoundedRectangle(corner_radius=0.14, width=3.6, height=2.4, stroke_color=QC, stroke_width=2.5,
                               fill_color=QC, fill_opacity=0.1).move_to([-4.1, 1.05, 0])
        gpt = lab("GPU 显存", 26, QC, weight=BOLD).next_to(gpu, UP, buff=0.1)
        gin = VGroup(lab("16 位参数 2Ψ = 14 GB", 24), lab("前向 / 反向", 24, INK)).arrange(DOWN, buff=0.2).move_to(gpu)
        cpu = RoundedRectangle(corner_radius=0.14, width=4.2, height=2.4, stroke_color=VC, stroke_width=2.5,
                               fill_color=VC, fill_opacity=0.1).move_to([3.9, 1.05, 0])
        cpt = lab("CPU 内存", 26, VC, weight=BOLD).next_to(cpu, UP, buff=0.1)
        cin = VGroup(lab("fp32 主权重 + m + v", 24), M("12Ψ = 84 GB", 26, OC), lab("在 CPU 上算 Adam", 24)).arrange(
            DOWN, buff=0.18).move_to(cpu)
        self.say("卡少显存不够：把优化器状态挪到 CPU，这是 ZeRO-Offload。",
                 FadeIn(gpu), FadeIn(gpt), FadeIn(cpu), FadeIn(cpt), run_time=1.0)
        self.say("CPU 存 fp32 主权重和 m、v，7B 共 84 GB，Adam 在 CPU 算。", FadeIn(cin), run_time=0.8)
        self.say("GPU 只留 16 位参数做前向反向：单卡 7B 约 14 GB。", FadeIn(gin), run_time=0.8)
        a_dn = arrow(gpu.get_right() + UP * 0.5, cpu.get_left() + UP * 0.5, color=KC, sw=4)
        a_up = arrow(cpu.get_left() + DOWN * 0.5, gpu.get_right() + DOWN * 0.5, color=QC, sw=4)
        l_dn = lab("梯度 14 GB", 22, KC).next_to(a_dn, UP, buff=0.08)
        l_up = lab("新参数 14 GB", 22, QC).next_to(a_up, DOWN, buff=0.08)
        pcie = M("PCIe", 24, INK).move_to([(gpu.get_right()[0] + cpu.get_left()[0]) / 2, 1.05, 0])
        self.say("代价在 PCIe：每步梯度 14 GB 下去、新参数 14 GB 回来，CPU 算 Adam 也慢。",
                 GrowArrow(a_dn), FadeIn(l_dn), GrowArrow(a_up), FadeIn(l_up), FadeIn(pcie), run_time=1.2)
        res = lab("ZeRO-Offload 论文：单张 32 GB V100 训到 130 亿参数，同卡 DDP 最多 14 亿", 24, VC).move_to([0, -0.9, 0])
        self.say("换来容量：单张 32 GB V100 训到 130 亿参数。",
                 FadeIn(res, shift=UP * 0.2), extra=0.4)
        self.wipe()
        z3 = VGroup(lab("ZeRO-3 + offload_param：参数分片也放 CPU", 26, INK),
                    lab("GPU 只剩正在算的那一层：Llama-2-7B、8 卡估算每卡约 0.5 GB", 24, OC),
                    lab("再往下放到 NVMe 固态盘：ZeRO-Infinity，容量更大，也更慢", 26, INK),
                    lab("offload_param 只能配合 stage 3", 24, INK)).arrange(DOWN, buff=0.36).move_to([0, 1.0, 0])
        self.sayq("ZeRO-3 还能 offload 参数，甚至放 NVMe：GPU 只剩当前层。",
                  ([FadeIn(z3[0]), FadeIn(z3[1])], 0.9), ([FadeIn(z3[2]), FadeIn(z3[3])], 0.9), extra=1.5)
        self.say("面试：offload 拿 PCIe 和 CPU 换显存，卡够就别用。",
                 FadeIn(callout("面试", "offload 拿 PCIe 带宽和 CPU 算力换显存：卡少才用，卡够就加卡"), shift=UP * 0.2), extra=0.8)

    # ================================================================ 8
    def sec_myth(self):
        self.section("常见误解与选型", "8")
        q = lab("ZeRO-3 也把 W 切成了 N 片，它算张量并行吗？", 28, INK, weight=BOLD).move_to([0, 2.55, 0])
        self.say("最常见的混淆：ZeRO-3 也切了 W，它算张量并行吗？", FadeIn(q, shift=DOWN * 0.15))
        sep = DashedLine([0, 2.0, 0], [0, -1.6, 0], color=LINE, stroke_width=2)
        lh = lab("ZeRO-3（数据并行）", 26, VC, weight=BOLD).move_to([-3.3, 1.75, 0])
        rh = lab("张量并行 TP", 26, KC, weight=BOLD).move_to([3.3, 1.75, 0])
        left = VGroup()
        for i, y in enumerate([0.9, -0.3]):
            left.add(VGroup(tbox(f"x{'₀₁'[i]}", 0.9, 0.62, XC, size=24, mono=True).move_to([-5.4, y, 0]),
                            tbox("完整 W", 1.7, 0.62, QC, size=24).move_to([-3.6, y, 0]),
                            tbox(f"y{'₀₁'[i]} 整行", 1.6, 0.62, OC, size=24).move_to([-1.5, y, 0])))
        lt = lab("GPU0、GPU1 各用自己的数据，算完整一层", 22, INK).move_to([-3.3, -1.05, 0])
        right = VGroup()
        for i, y in enumerate([0.9, -0.3]):
            right.add(VGroup(tbox("同一个 x", 1.4, 0.62, XC, size=24).move_to([1.35, y, 0]),
                             tbox("W " + "左右"[i] + "半列", 1.9, 0.62, KC, size=24).move_to([3.3, y, 0]),
                             tbox("y " + "左右"[i] + "半", 1.5, 0.62, OC, size=24).move_to([5.3, y, 0])))
        rt = lab("同一份数据，每卡只算输出的一部分", 22, INK).move_to([3.3, -1.05, 0])
        self.say("ZeRO-3：拼回完整 W，每卡用自己的数据算整层。",
                 Create(sep), FadeIn(lh), *[FadeIn(r, shift=RIGHT * 0.15) for r in left], FadeIn(lt), run_time=1.2)
        self.say("张量并行：W 按列永久切开，同一份数据，各算一部分输出。",
                 FadeIn(rh), *[FadeIn(r, shift=LEFT * 0.15) for r in right], FadeIn(rt), run_time=1.2)
        d1 = lab("通信的是参数（AG / RS）", 24, VC).move_to([-3.3, -1.6, 0])
        d2 = lab("通信的是激活", 24, KC).move_to([3.3, -1.6, 0])
        self.say("ZeRO-3 传参数，TP 传激活：ZeRO-3 还是数据并行。", FadeIn(d1), FadeIn(d2), extra=0.6)
        self.wipe()
        mc = misc("ZeRO-3 就是一种张量并行 / 模型并行",
                  ["ZeRO-3 每卡仍跑完整一层、吃不同的数据，只是参数平时分着存；",
                   "两者能叠加：TP 切层内计算，ZeRO 在数据并行维度上再切状态"]).move_to([0, 0.95, 0])
        ls = VGroup(lab("数学上等价：DeepSpeed stage 1 / 2 / 3 的 loss 完全重合", 24, INK),
                    M("4.3608 → 3.2405 → … → 1.6541", 26, VC)).arrange(DOWN, buff=0.2).move_to([0, -1.25, 0])
        self.say("ZeRO-3 不是张量并行；它也不改数学，loss 完全重合。",
                 FadeIn(mc, shift=UP * 0.15), FadeIn(ls), run_time=0.9, extra=2.5)
        self.wipe()

        # selection
        qq = lab("选型：7B 全参训练，8 张 80 GB 卡，选哪个 stage？", 28, INK, weight=BOLD).move_to([0, 2.55, 0])
        u, base = 0.04, -1.1
        xs = [-4.6, -2.6, -0.6]
        names = ["ZeRO-1", "ZeRO-2", "ZeRO-3"]
        cols = [QC, KC, VC]
        frames, fills, rems, nms = VGroup(), VGroup(), VGroup(), VGroup()
        for k, (x, nm_, c) in enumerate(zip(xs, names, cols)):
            fr = Rectangle(width=1.3, height=80 * u, stroke_color=INK2, stroke_width=2).move_to([x, base + 40 * u, 0])
            h = M8[k + 1] * u
            fi = Rectangle(width=1.3, height=h, stroke_width=0, fill_color=c, fill_opacity=0.8).move_to([x, base + h / 2, 0])
            frames.add(fr)
            fills.add(VGroup(fi, M(g(M8[k + 1]), 22, BG).move_to(fi)))
            rems.add(VGroup(lab("剩", 22, INK), M(g(REM[k]), 22, INK)).arrange(DOWN, buff=0.08)
                     .move_to([x, base + h + (80 * u - h) / 2, 0]))
            nms.add(M(nm_, 22, c).move_to([x, base - 0.26, 0]))
        self.say("选型：7B 全参、8 张 80 GB 卡，各剩多少给激活？",
                 FadeIn(qq), FadeIn(frames), FadeIn(nms), *[GrowFromEdge(f, DOWN) for f in fills], FadeIn(rems), run_time=1.4)
        rx = 0.6
        s1 = lab("ZeRO-2：26.25 GB，通信和 DDP 一样", 24, KC).move_to([rx, 1.4, 0], aligned_edge=LEFT)
        s2 = lab("还剩 53.75 GB 给激活 → 一般首选", 24, INK).move_to([rx, 0.85, 0], aligned_edge=LEFT)
        s3 = lab("放不下 → ZeRO-3：14 GB，通信 ×1.5", 24, VC).move_to([rx, -0.05, 0], aligned_edge=LEFT)
        s4 = lab("还不够 → 检查点；卡少才 offload", 24, INK).move_to([rx, -0.6, 0], aligned_edge=LEFT)
        self.say("ZeRO-2 占 26.25 GB、通信不变，剩 53.75 GB：一般首选。",
                 FadeIn(s1), FadeIn(s2), Indicate(fills[1], color=KC, scale_factor=1.05), run_time=1.0, extra=0.4)
        self.say("激活放不下再上 ZeRO-3，多付 50% 通信。",
                 FadeIn(s3), FadeIn(s4), Indicate(fills[2], color=VC, scale_factor=1.05), run_time=1.0, extra=0.4)
        self.say("面试：先算 16Ψ 和激活，ZeRO-2 优先，不够再 ZeRO-3。",
                 FadeIn(callout("面试", "先算 16Ψ/N 和激活：ZeRO-2 通信不变是首选，放不下再上 ZeRO-3")), run_time=0.8, extra=1.0)
