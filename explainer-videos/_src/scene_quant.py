import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

if os.environ.get("QDRAFT"):          # fast drafts: common.py pins 1280x720/30 at import
    config.pixel_width, config.pixel_height, config.frame_rate = 854, 480, 15


def n2(v, nd=2):
    """Fixed decimals with a real minus sign and no '−0.00'."""
    s = f"{v:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


def ni(v):
    v = int(round(v))
    return str(v).replace("-", "−")


# ================================================================ numbers (all checked here)
# ---- 1. why quantize: decode byte budget (7B, ~2 TB/s), arithmetic intensity of a 4096x4096 layer
P7 = 7e9
GB16, GB8, GB4 = P7 * 2 / 1e9, P7 * 1 / 1e9, P7 * (4 + 16 / 128) / 8 / 1e9
MS16, MS8, MS4 = P7 * 2 / 2e12 * 1e3, P7 / 2e12 * 1e3, P7 * (4 + 16 / 128) / 8 / 2e12 * 1e3
assert f"{GB16:.1f}" == "14.0" and f"{GB8:.1f}" == "7.0" and f"{GB4:.1f}" == "3.6"
assert f"{MS16:.1f}" == "7.0" and f"{MS8:.1f}" == "3.5" and f"{MS4:.1f}" == "1.8"
_K = _N = 4096


def AI(B, bw):
    return 2 * B * _K * _N / (_K * _N * bw + 2 * B * (_K + _N))


AIV = {(B, bw): AI(B, bw) for B in (1, 16, 2048) for bw in (2, 0.5)}
assert [f"{AIV[(1, 2)]:.1f}", f"{AIV[(1, 0.5)]:.1f}"] == ["1.0", "4.0"]
assert [f"{AIV[(16, 2)]:.1f}", f"{AIV[(16, 0.5)]:.1f}"] == ["15.9", "62.1"]
assert [f"{AIV[(2048, 2)]:.0f}", f"{AIV[(2048, 0.5)]:.0f}"] == ["1024", "1638"]
RIDGE = 312e12 / 2e12
assert round(RIDGE) == 156 and AIV[(16, 0.5)] < RIDGE < AIV[(2048, 2)]

# ---- 2. linear quantization on one row
XR = np.array([-0.9, -0.2, 0.0, 0.1, 0.3, 0.5, 1.2, 2.4])
S8 = 2.4 / 127
Q8 = np.round(XR / S8)
E8 = np.abs(Q8 * S8 - XR)
assert list(Q8) == [-48, -11, 0, 5, 16, 26, 64, 127] and f"{S8:.4f}" == "0.0189"
assert abs(E8.max() - S8 / 2) < 1e-9 and f"{E8.max():.4f}" == "0.0094" and int(np.argmax(E8)) == 6
assert f"{63 * S8:.3f}" == "1.191" and f"{64 * S8:.3f}" == "1.209" and f"{62 * S8:.3f}" == "1.172" and f"{65 * S8:.3f}" == "1.228"
S4 = 2.4 / 7
Q4 = np.round(XR / S4)
D4 = Q4 * S4
E4 = np.abs(D4 - XR)
assert list(Q4) == [-3, -1, 0, 0, 1, 1, 4, 7] and f"{S4:.3f}" == "0.343" and f"{E4.max():.2f}" == "0.17"
USED4 = sorted(set(int(v) for v in Q4))
assert USED4 == [-3, -1, 0, 1, 4, 7]
SA = (2.4 + 0.9) / 15
ZA = int(np.round(0.9 / SA))
QA = np.clip(np.round(XR / SA) + ZA, 0, 15)
DA = (QA - ZA) * SA
EA = np.abs(DA - XR)
assert abs(SA - 0.22) < 1e-12 and ZA == 4 and list(QA) == [0, 3, 4, 4, 5, 6, 9, 15] and f"{EA.max():.2f}" == "0.10"
USEDA = sorted(set(int(v) for v in QA))

# ---- 3. granularity (toy model, 28 Linear, INT4 symmetric) and packing
GRAN = [0.1818, 0.1182, 0.0962]          # per-tensor, per-channel, per-group g32
PK = [int(v) + 8 for v in Q4]
assert PK == [5, 7, 8, 8, 9, 9, 12, 15]
BYTES = [(PK[2 * i] << 4) | PK[2 * i + 1] for i in range(4)]
assert [f"{b:08b}" for b in BYTES] == ["01010111", "10001000", "10011001", "11001111"]
assert [(b >> 4, b & 15) for b in BYTES] == [(PK[2 * i], PK[2 * i + 1]) for i in range(4)]
assert 128 * 4 / 8 == 64 and (64 + 2) * 8 / 128 == 4.125

# ---- 4. outliers: one activation row and a toy activation matrix
XO = np.array([0.9, -0.6, 0.3, 90.0, -0.8, 0.2, 0.5, -0.3])
SO = 90 / 127
QO = np.round(XO / SO)
assert f"{SO:.2f}" == "0.71" and set(np.delete(QO, 3)) == {-1.0, 0.0, 1.0} and QO[3] == 127
_ra = np.random.default_rng(7)
XH = np.round(_ra.normal(0, 0.6, (6, 8)), 1)
XH[0] = XO
XH[1:, 3] = [84.0, 93.0, 79.0, 88.0, 95.0]
assert all(int(np.argmax(np.abs(r))) == 3 for r in XH) and np.abs(np.delete(XH, 3, axis=1)).max() < 2
SH = np.abs(XH).max(axis=1) / 127
SH_S = [n2(v) for v in SH]
assert SH_S[0] == "0.71" and all(0.6 < v < 0.76 for v in SH)
assert f"{183.2 / 127:.2f}" == "1.44"

# ---- 5. LLM.int8() split and SmoothQuant on one token
XS = np.array([0.8, -1.2, 120.0, 0.6])
WS = np.array([[0.8, -0.4], [-1.2, 0.5], [0.3, -0.2], [0.2, 0.6]])
YS = XS @ WS
assert np.allclose(YS, [38.2, -24.56])
FP_PART = XS[2] * WS[2]
REST = np.delete(np.arange(4), 2)
EX_PART = XS[REST] @ WS[REST]
assert np.allclose(FP_PART, [36.0, -24.0]) and np.allclose(EX_PART, [2.2, -0.56])
_sx = np.abs(XS[REST]).max() / 127
_sw = np.abs(WS[REST]).max(axis=0) / 127
I8_PART = (np.round(XS[REST] / _sx) @ np.round(WS[REST] / _sw)) * _sx * _sw
assert [n2(v) for v in I8_PART] == ["2.21", "−0.56"] and [n2(v) for v in FP_PART + I8_PART] == ["38.21", "−24.56"]
SS = np.sqrt(np.abs(XS) / np.abs(WS).max(axis=1))
assert np.allclose(SS, [1, 1, 20, 1])
YS2 = (XS / SS) @ (SS[:, None] * WS)
assert np.allclose(YS, YS2)
assert np.abs(XS / SS).max() == 6 and np.abs(SS[:, None] * WS).max() == 6
# SmoothQuant alpha sweep on the synthetic layer (1% of channels x50), W8A8 per-tensor act
ALPHA_E = [0.1189, 0.0784, 0.0515, 0.0344, 0.0238, 0.0179, 0.0155, 0.0165, 0.0208, 0.0289, 0.0423]
ALPHA_BASE = 0.0978
assert int(np.argmin(ALPHA_E)) == 6 and ALPHA_E[0] > ALPHA_BASE > ALPHA_E[-1]

# ---- 6. GPTQ on a 3x4 weight, grid step 0.5
STEP = 0.5


def _q(w):
    return np.round(w / STEP) * STEP


def _rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def gptq_steps(W, H):
    W = W.copy(); hist = [W.copy()]; mults = []; errs = []
    for i in range(W.shape[1]):
        Hi = np.linalg.inv(H[i:, i:])
        q = _q(W[:, i]); e = W[:, i] - q
        r = Hi[0, :] / Hi[0, 0]
        W[:, i:] -= np.outer(e, r); W[:, i] = q
        hist.append(W.copy()); mults.append(r); errs.append(e)
    return hist, mults, errs


_rng = np.random.default_rng(216)
_z = _rng.normal(size=(2, 256)); _A = _rng.normal(size=(4, 2))
XG = _A @ _z + 0.3 * _rng.normal(size=(4, 256))
HG = 2 * XG @ XG.T / 256
W0 = np.round(_rng.uniform(-1.4, 1.4, (3, 4)), 2)
HIST, MULT, ERRS = gptq_steps(W0, HG)
WR = _q(W0)
OUT_RTN = _rel(WR @ XG, W0 @ XG)
OUT_GPTQ = _rel(HIST[-1] @ XG, W0 @ XG)
W_RTN = _rel(WR, W0)
W_GPTQ = _rel(HIST[-1], W0)
assert f"{OUT_RTN:.3f}" == "0.236" and f"{OUT_GPTQ:.3f}" == "0.062"
assert f"{W_RTN:.2f}" == "0.16" and f"{W_GPTQ:.2f}" == "0.31"
for _i in range(4):                     # no value sits near a rounding tie when its column is quantized
    _f = np.abs((HIST[_i][:, _i] / STEP) % 1 - 0.5)
    assert _f.min() > 0.08
assert [n2(v) for v in W0[:, 0]] == ["−0.66", "−0.81", "0.99"]
assert [n2(v) for v in ERRS[0]] == ["−0.16", "0.19", "−0.01"]
assert [n2(v) for v in MULT[0][1:]] == ["0.51", "−2.42", "−2.35"]
assert [n2(v) for v in HIST[1][0, 1:]] == ["−0.96", "0.91", "−1.61"]
# the shown 2-decimal arithmetic for row 1 checks out to 2 decimals
for _j, _m in zip(range(1, 4), [0.51, -2.42, -2.35]):
    assert abs((W0[0, _j] - (-0.16) * _m) - float(n2(HIST[1][0, _j]).replace("−", "-"))) < 0.006
assert f"{np.corrcoef(XG)[0, 2]:.2f}" == "0.84"
HSHOW = [[n2(v, 1) for v in r] for r in HG]
assert HSHOW[0] == ["30.8", "5.0", "11.8", "1.0"]
# toy-model GPTQ table (layer output error on held-out data, ppl)
GT = [("INT4 g32", "0.046", "0.009", "1.583", "1.580"),
      ("INT3 g32", "0.106", "0.021", "1.614", "1.584"),
      ("INT2 g32", "0.321", "0.081", "1.999", "1.596")]

# ---- 7. AWQ: worked group (illustrative) + synthetic layer and toy model results
AW = np.array([0.20, -0.55, 0.90, 0.30]); AX = np.array([20.0, 1, 1, 1]); QM3 = 3


def awq_term(s):
    w = AW.copy(); w[0] *= s
    d = np.abs(w).max() / QM3
    wq = np.round(w / d) * d
    return d, wq[0] / s, abs(wq[0] / s - AW[0]) * AX[0]


_d1, _w1, _e1 = awq_term(1); _d2, _w2, _e2 = awq_term(2); _d8, _w8, _e8 = awq_term(8)
assert f"{_d1:.2f}" == "0.30" and f"{_w1:.2f}" == "0.30" and f"{_e1:.1f}" == "2.0"
assert f"{_d2:.2f}" == "0.30" and f"{_w2:.2f}" == "0.15" and f"{_e2:.1f}" == "1.0"
assert f"{_d8:.2f}" == "0.53" and abs(AW[0] * 8 - 1.6) < 1e-12
assert f"{_d1 / 2 * 20:.1f}" == "3.0" and f"{_d2 / 2 * 20 / 2:.1f}" == "1.5"
AWQ_SYN = [("直接取整 RTN", 0.2692, RED), ("按激活留 1% 为 FP16", 0.1213, LIME),
           ("按权重大小留 1%", 0.2689, XC), ("随机留 1%", 0.2689, XC)]
AWQ_RES = ("AWQ 缩放，α = 0.30", 0.1699, VC)
AWQ_TOY = [("RTN", 0.1064, RED), ("AWQ", 0.1016, VC), ("GPTQ", 0.0212, PURPLE)]
assert f"{(1 - 0.1016 / 0.1064) * 100:.1f}" == "4.5"

# ---- 8. NF4 codebook (bitsandbytes table), double quantization, QLoRA memory
NF4 = [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.091, 0.0,
       0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.723, 1.0]
assert len(NF4) == 16 and sum(v < 0 for v in NF4) == 7 and sum(v > 0 for v in NF4) == 8
assert f"{8 / 64 + 32 / (64 * 256):.3f}" == "0.127" and 32 / 64 == 0.5
assert f"{65.2e9 * (4 + 8 / 64 + 32 / (64 * 256)) / 8 / 1e9:.1f}" == "33.6"
assert abs(33.6 + 9.6 - 43.2) < 1e-9


# ================================================================ helpers
def seq(*anims):
    """Play anims one after another, but begin them all up front so late copies don't show early."""
    return AnimationGroup(*anims, lag_ratio=1.0)


def vrow(strs, y, x=0.55, w=0.95, h=0.5, fills=None, size=22, color=INK, gap=0.08):
    m = matrix([strs], w=w, h=h, size=size, color=color, gap=gap,
               fills=[fills] if fills else None)
    return m[0].move_to([x, y, 0])


def rlabel(text, row, color=INK, size=24):
    t = T(text, size=size, color=color)
    t.next_to(row, LEFT, buff=0.3)
    return t


def panel(title, lines, color=OC, title_color=None, size=28):
    """A centred full-size card: bold title + lines. lines: list of (text, colour)."""
    head = T(title, size=30, color=title_color or color, weight=BOLD)
    body = VGroup(*[T(t, size=size, color=c) for t, c in lines]).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
    g = VGroup(head, body).arrange(DOWN, buff=0.42, aligned_edge=LEFT)
    bg = RoundedRectangle(corner_radius=0.18, width=max(g.width + 1.0, 7.0), height=g.height + 0.8,
                          stroke_color=color, stroke_width=2.5, fill_color=PANEL, fill_opacity=1)
    g.move_to(bg)
    out = VGroup(bg, g)
    out.move_to([0, 0.3, 0])
    assert out.width <= 13.2 and out.height <= 5.4, (title, out.width, out.height)
    return out


def hbar(label, v, k, y, color, x0, nd=3, size=24, h=0.42):
    t = T(label, size=size, color=color)
    t.move_to([x0 - 0.25, y, 0], aligned_edge=RIGHT)
    b = Rectangle(width=max(v * k, 0.02), height=h, stroke_width=0, fill_color=color, fill_opacity=0.85)
    b.move_to([x0, y, 0], aligned_edge=LEFT)
    n = M(f"{v:.{nd}f}", size=24, color=color).next_to(b, RIGHT, buff=0.15)
    return VGroup(t, b, n)


def grow(r):
    return AnimationGroup(FadeIn(r[0]), GrowFromEdge(r[1], LEFT), FadeIn(r[2]))


class QuantVideo(Explainer):
    VIDEO_NAME = "quant"

    def _chk(self):
        for m in self.mobjects:
            if m is self.cap or m is self.sec:
                continue
            if m.get_left()[0] < -6.7 or m.get_right()[0] > 6.7 or m.get_bottom()[1] < -2.62 or m.get_top()[1] > 3.08:
                print(f"[layout] out of bounds at t={self.renderer.time:.1f}: {type(m).__name__} "
                      f"x[{m.get_left()[0]:.2f},{m.get_right()[0]:.2f}] y[{m.get_bottom()[1]:.2f},{m.get_top()[1]:.2f}]")

    def say(self, text, *anims, **kw):
        super().say(text, *anims, **kw)
        self._chk()

    def card(self, caption, title, lines, color=OC):
        """Full-size card (interview line / misconception). Held long enough to read the card too."""
        self.wipe()
        c = panel(title, lines, color=color)
        n = sum(len(re.sub(r"\s", "", t)) for t, _ in lines)
        hold = max(reading_time(caption) + 0.2, 0.6 + n / 10.0)
        self.say(caption, FadeIn(c, shift=UP * 0.15), run_time=0.8, hold=hold)
        return c

    def construct(self):
        secs = os.environ.get("QSEC")
        want = set(secs.split(",")) if secs else None

        def on(k):
            return want is None or k in want
        if on("0"):
            self.title_card("量化：离群值、GPTQ 与 AWQ",
                            "从一行数的 scale 讲起，到 INT4 权重为什么几乎不掉点")
        for k, f in [("1", self.sec_why), ("2", self.sec_linear), ("3", self.sec_gran), ("4", self.sec_outlier),
                     ("5", self.sec_int8_sq), ("6", self.sec_gptq), ("7", self.sec_awq), ("8", self.sec_nf4)]:
            if on(k):
                f()
                self.wipe()
        if on("9"):
            self.end_card([
                "decode 看带宽：权重字节少 4 倍，就快近 4 倍",
                "量化 = 除以 scale 取整，误差 ≤ s/2；分组越细越准",
                "激活离群值：LLM.int8() 拆列，SmoothQuant 搬给权重",
                "GPTQ 看输出误差，用 H⁻¹ 把误差推给后面的列",
                "AWQ 放大显著通道；W4A16 只加速 decode",
            ])

    # ------------------------------------------------------------ 1
    def sec_why(self):
        self.section("为什么量化：decode 的字节账", "1")
        hbm = box(4.0, 1.5, color=KC, fill_opacity=0.14).move_to([-4.1, 1.95, 0])
        ht = VGroup(T("显存 HBM", 26, KC, BOLD), T("7B 权重 FP16：14 GB", 24)).arrange(DOWN, buff=0.14).move_to(hbm)
        cu = box(4.0, 1.5, color=QC, fill_opacity=0.14).move_to([4.1, 1.95, 0])
        ct = VGroup(T("计算单元", 26, QC, BOLD), M("312 TFLOPS", 24)).arrange(DOWN, buff=0.14).move_to(cu)
        ar = Arrow(hbm.get_right(), cu.get_left(), color=OC, buff=0.12, stroke_width=5,
                   max_tip_length_to_length_ratio=0.12)
        bw = M("2 TB/s", 26, OC).next_to(ar, UP, buff=0.12)
        dots = VGroup(*[Square(0.2, stroke_width=0, fill_color=KC, fill_opacity=0.95)
                        .move_to(ar.get_start() + RIGHT * 0.15 + DOWN * 0.32) for _ in range(7)])
        moves = [d.animate.move_to(ar.get_end() + LEFT * 0.2 + DOWN * 0.32) for d in dots]
        self.say("decode 每出 1 个 token，都要把全部权重读一遍",
                 seq(AnimationGroup(FadeIn(hbm), FadeIn(ht), FadeIn(cu), FadeIn(ct), GrowArrow(ar), FadeIn(bw),
                                    run_time=1.0),
                     LaggedStart(*moves, lag_ratio=0.18, run_time=1.8)), run_time=2.8)
        self.play_more(FadeOut(dots), run_time=0.3)

        vec = VGroup(*[Square(0.3, stroke_color=LINE, stroke_width=1.2, fill_color=heat(XC, 0.6), fill_opacity=1)
                       for _ in range(6)]).arrange(RIGHT, buff=0.04)
        mat = VGroup(*[Square(0.3, stroke_color=LINE, stroke_width=1.2, fill_color=heat(QC, 0.4), fill_opacity=1)
                       for _ in range(36)]).arrange_in_grid(6, 6, buff=0.04)
        vec.move_to([-5.3, -1.05, 0]); mat.move_to([-2.6, -1.05, 0])
        times = T("×", 32).move_to([-4.05, -1.05, 0])
        lv = T("1 个 token", 22, XC).next_to(vec, UP, buff=0.2)
        lm = T("权重矩阵", 22, QC).next_to(mat, UP, buff=0.2)
        r1 = T("每个权重：读 2 字节，只做 1 次乘加", 26, INK).move_to([2.95, -0.35, 0])
        r2 = T("时间 ≥ 权重字节 ÷ 带宽", 26, INK).move_to([2.95, -1.15, 0])
        r3 = M("14 GB ÷ 2 TB/s = 7.0 ms", 28, RED).move_to([2.95, -1.9, 0])
        flash = LaggedStart(*[sq.animate.set_fill(KC, 0.95) for sq in mat], lag_ratio=0.03)
        self.say("每个权重读 2 字节只做 1 次乘加：时间 ≥ 字节 ÷ 带宽 ≈ 7 ms",
                 seq(AnimationGroup(FadeIn(vec), FadeIn(mat), FadeIn(times), FadeIn(lv), FadeIn(lm), run_time=0.7),
                     flash, AnimationGroup(FadeIn(r1), run_time=0.4), FadeIn(r2, run_time=0.4),
                     FadeIn(r3, shift=UP * 0.1, run_time=0.4)), run_time=3.2, extra=0.1)
        self.wipe()

        ttl = T("7B 模型：每个 token 至少要读完全部权重", 26).move_to([0.3, 2.62, 0])
        hd = T("每 token 下界", 22, INK).move_to([5.45, 1.95, 0])
        x0, k = -2.9, 0.5
        rows = [("FP16", GB16, MS16, RED), ("INT8", GB8, MS8, OC), ("INT4 g128", GB4, MS4, VC)]
        bars = VGroup()
        for i, (lab, gb, ms, c) in enumerate(rows):
            y = 1.25 - 1.15 * i
            t = T(lab, 26, c).move_to([x0 - 0.25, y, 0], aligned_edge=RIGHT)
            b = Rectangle(width=gb * k, height=0.6, stroke_width=0, fill_color=c, fill_opacity=0.85)
            b.move_to([x0, y, 0], aligned_edge=LEFT)
            v = M(f"{gb:.1f} GB", 24, INK).next_to(b, RIGHT, buff=0.15)
            if v.get_right()[0] > 4.4:
                v = M(f"{gb:.1f} GB", 24, BG).move_to(b.get_right() + LEFT * 0.85)
            m = M(f"{ms:.1f} ms", 26, c).move_to([5.45, y, 0])
            bars.add(VGroup(t, b, v, m))
        self.say("压到 INT4，字节少约 4 倍，下界降到 1.8 ms",
                 seq(AnimationGroup(FadeIn(ttl), FadeIn(hd), run_time=0.4),
                     LaggedStart(*[AnimationGroup(FadeIn(r[0]), GrowFromEdge(r[1], LEFT), FadeIn(r[2]), FadeIn(r[3]))
                                   for r in bars], lag_ratio=0.45, run_time=2.0)), run_time=2.4)
        self.wipe()

        # arithmetic intensity chart, log scale
        base, top = -1.85, 2.15
        L10 = 3.3

        def yv(v):
            return base + np.log10(v) / L10 * (top - base)
        ttl2 = T("算术强度：每读 1 字节做几次运算", 26).move_to([0.6, 2.62, 0])
        axis = Line([-6.2, base, 0], [6.2, base, 0], color=INK, stroke_width=2)
        ridge = DashedLine([-6.2, yv(RIDGE), 0], [6.2, yv(RIDGE), 0], color=OC, stroke_width=2.5, dash_length=0.12)
        rl = T("脊点 156", 22, OC).move_to([2.45, yv(RIDGE) + 0.25, 0])
        up = T("算力瓶颈", 22, KC).move_to([-5.5, yv(RIDGE) + 0.45, 0])
        dn = T("带宽瓶颈", 22, QC).move_to([-5.5, yv(RIDGE) - 0.45, 0])
        leg = VGroup(VGroup(Square(0.26, stroke_width=0, fill_color=RED, fill_opacity=0.9), T("W16", 22, RED)).arrange(RIGHT, buff=0.12),
                     VGroup(Square(0.26, stroke_width=0, fill_color=VC, fill_opacity=0.9), T("W4", 22, VC)).arrange(RIGHT, buff=0.12)
                     ).arrange(RIGHT, buff=0.4).move_to([-4.9, 2.0, 0])
        groups = VGroup()
        for gx, B in zip([-3.2, 0.6, 4.4], [1, 16, 2048]):
            g = VGroup()
            for dx, bw_, c in [(-0.48, 2, RED), (0.48, 0.5, VC)]:
                v = AIV[(B, bw_)]
                hgt = max(yv(v) - base, 0.04)
                b = Rectangle(width=0.82, height=hgt, stroke_width=0, fill_color=c, fill_opacity=0.85)
                b.move_to([gx + dx, base + hgt / 2, 0])
                s = f"{v:.1f}" if v < 100 else f"{v:.0f}"
                n = M(s, 22, c).next_to(b, UP, buff=0.1)
                g.add(VGroup(b, n))
            lab = T(f"B = {B}", 22, INK).move_to([gx, base - 0.32, 0])
            g.add(lab)
            groups.add(g)

        def show(g):
            return AnimationGroup(FadeIn(g[2]), GrowFromEdge(g[0][0], DOWN), FadeIn(g[0][1]),
                                  GrowFromEdge(g[1][0], DOWN), FadeIn(g[1][1]))
        self.say("batch 1 到 16 强度都低于脊点 156：少读就快",
                 seq(AnimationGroup(FadeIn(ttl2), Create(axis), FadeIn(leg), run_time=0.6),
                     AnimationGroup(Create(ridge), FadeIn(rl), FadeIn(up), FadeIn(dn), run_time=0.6),
                     show(groups[0]), show(groups[1])), run_time=2.8)
        self.say("prefill 2048 个 token，强度 1024，是算力瓶颈",
                 show(groups[2]), run_time=1.2)
        self.wipe()

        cards = VGroup()
        for x, c, a, b, d in [(-4.3, QC, "W4A16 / W8A16", "只量化权重", "省显存，decode 快"),
                              (0.0, OC, "W8A8 / FP8", "权重和激活都量化", "低精度矩阵乘，prefill 也快"),
                              (4.3, VC, "KV cache 量化", "缓存的 K、V", "长上下文省显存")]:
            r = RoundedRectangle(corner_radius=0.14, width=4.0, height=2.3, stroke_color=c, stroke_width=2.5,
                                 fill_color=c, fill_opacity=0.1).move_to([x, 1.45, 0])
            g = VGroup(M(a, 24, c), T(b, 24, INK), T(d, 22, INK)).arrange(DOWN, buff=0.28).move_to(r)
            assert g.width < 3.8, d
            cards.add(VGroup(r, g))
        p1 = T("PTQ：训练完用几百条校准数据统计，不再训练", 26, INK).move_to([0.3, -0.6, 0])
        p2 = T("QAT：训练时插入伪量化，效果好但贵", 26, INK).move_to([0.3, -1.4, 0])
        self.say("量化分三类；本期讲的都是训练后量化 PTQ",
                 seq(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards], lag_ratio=0.3, run_time=1.2),
                     AnimationGroup(FadeIn(p1), FadeIn(p2), run_time=0.6)), run_time=1.8, extra=0.0)
        self.card("面试：decode 受带宽限制，字节少几倍就快几倍",
                  "面试这样答", [("decode：每 token 时间 ≈ 权重字节 ÷ 显存带宽", INK),
                                 ("weight-only 量化少读字节 → decode 变快", VC),
                                 ("prefill 是算力瓶颈，少读字节帮助不大", INK)])

    # ------------------------------------------------------------ 2
    def sec_linear(self):
        self.section("线性量化：scale、零点、取整误差", "2")
        form = T("量化：q = round(x ÷ s)        还原：q × s", 28, INK).move_to([0.3, 2.62, 0])
        rx = vrow([n2(v, 1) for v in XR], 1.85)
        lx = rlabel("x", rx, XC)
        sl = T("INT8 对称：s = max|x| ÷ 127 = 2.4 ÷ 127 = 0.0189", 26, OC).move_to([0.55, 1.12, 0])
        rq = vrow([ni(v) for v in Q8], 0.4, fills=[heat(QC, 0.6)] * 8)
        lq = rlabel("q", rq, QC)
        self.say("INT8 对称：s = max|x| ÷ 127，除以 s 再取整",
                 seq(AnimationGroup(Write(form), FadeIn(rx), FadeIn(lx), run_time=1.0),
                     AnimationGroup(FadeIn(sl), run_time=0.5),
                     AnimationGroup(TransformFromCopy(rx, rq), FadeIn(lq), run_time=1.0)), run_time=2.5, extra=0.1)

        def X(v):
            return 0.3 + (v - 1.2) / S8 * 2.4
        nl = Line([X(61.6 * S8), -1.55, 0], [X(65.4 * S8), -1.55, 0], color=INK, stroke_width=2)
        ticks = VGroup(); tl = VGroup()
        for kq in (62, 63, 64, 65):
            xx = X(kq * S8)
            ticks.add(Line([xx, -1.75, 0], [xx, -1.35, 0], color=QC, stroke_width=4))
            tl.add(VGroup(M(f"{kq}", 22, QC).move_to([xx, -0.85, 0]),
                          M(f"{kq * S8:.3f}", 20, INK).move_to([xx, -2.1, 0])))
        pt = Dot([X(1.2), -1.55, 0], radius=0.11, color=RED)
        ptl = M("1.2", 22, RED).next_to(pt, UP, buff=0.42)
        br = DoubleArrow([X(1.2), -1.55, 0], [X(64 * S8), -1.55, 0], buff=0, color=RED, stroke_width=3,
                         tip_length=0.15)
        bl = T("差 0.0094", 24, RED).move_to([(X(64 * S8) + X(65 * S8)) / 2, -1.24, 0])
        assert bl.width < 2.0
        hl = VGroup(SurroundingRectangle(rx[6], color=RED, buff=0.04), SurroundingRectangle(rq[6], color=RED, buff=0.04))
        self.say("取整最多差半格：误差 ≤ s/2，1.2 恰好差 0.0094",
                 seq(AnimationGroup(Create(hl), run_time=0.5),
                     AnimationGroup(Create(nl), FadeIn(ticks), FadeIn(tl), run_time=0.8),
                     AnimationGroup(FadeIn(pt), FadeIn(ptl), run_time=0.4),
                     AnimationGroup(GrowFromCenter(br), FadeIn(bl), run_time=0.6)), run_time=2.3, extra=0.1)
        self.wipe()

        sl4 = T("INT4 对称：s = 2.4 ÷ 7 = 0.343", 28, OC).move_to([0.3, 2.62, 0])
        rx = vrow([n2(v, 1) for v in XR], 1.85)
        lx = rlabel("x", rx, XC)
        rq4 = vrow([ni(v) for v in Q4], 1.1, fills=[heat(QC, 0.6)] * 8)
        lq4 = rlabel("q", rq4, QC)
        rd4 = vrow([n2(v) for v in D4], 0.35)
        ld4 = rlabel("还原", rd4, INK)
        emax = int(np.argmax(E4))
        re4 = vrow([n2(v) for v in E4], -0.4, fills=[heat(RED, 0.9) if i == emax else heat(RED, 0.25) for i in range(8)])
        le4 = rlabel("误差", re4, RED)
        self.say("INT4 只剩 −7…7：s = 0.343，最大误差涨到 0.17",
                 seq(AnimationGroup(FadeIn(sl4), FadeIn(rx), FadeIn(lx), run_time=0.6),
                     AnimationGroup(TransformFromCopy(rx, rq4), FadeIn(lq4), run_time=0.8),
                     AnimationGroup(FadeIn(rd4), FadeIn(ld4), run_time=0.5),
                     AnimationGroup(FadeIn(re4), FadeIn(le4), run_time=0.5)), run_time=2.4, extra=0.0)

        def codes(lo, used, color):
            g = VGroup(*[cell(ni(lo + i), w=0.62, h=0.46, size=22,
                              fill=(heat(color, 0.75) if (lo + i) in used else PANEL),
                              color=(INK if (lo + i) in used else MUTED)) for i in range(16)]).arrange(RIGHT, buff=0.05)
            return g.move_to([0.3, -1.75, 0])
        cg = codes(-8, USED4, QC)
        cl = T("16 个格子，亮的是这一行用到的", 24, INK).move_to([0.3, -1.15, 0])
        waste = SurroundingRectangle(VGroup(*cg[0:5]), color=RED, buff=0.06)
        self.say("这一行偏正：负半边只用到 −3，格子浪费了",
                 seq(AnimationGroup(FadeIn(cl), FadeIn(cg), run_time=0.8), Create(waste)), run_time=1.6)

        sla = T("非对称：s = (2.4 + 0.9) ÷ 15 = 0.22，零点 z = round(0.9 ÷ 0.22) = 4", 26, PURPLE).move_to(sl4)
        rqa = vrow([ni(v) for v in QA], 1.1, fills=[heat(PURPLE, 0.6)] * 8)
        cga = codes(0, USEDA, PURPLE)
        zb = VGroup(SurroundingRectangle(VGroup(rx[2], rqa[2]), color=OC, buff=0.05),
                    SurroundingRectangle(cga[4], color=OC, buff=0.05))
        self.say("非对称：min…max 映到 0…15，零点 z = 4",
                 seq(AnimationGroup(ReplacementTransform(sl4, sla), ReplacementTransform(rq4, rqa),
                                    FadeOut(waste), ReplacementTransform(cg, cga), run_time=1.2),
                     AnimationGroup(Create(zb), run_time=0.6)), run_time=1.8, extra=0.0)
        rda = vrow([n2(v) for v in DA], 0.35)
        rea = vrow([n2(v) for v in EA], -0.4,
                   fills=[heat(RED, 0.9) if abs(EA[i] - EA.max()) < 1e-9 else heat(RED, 0.25) for i in range(8)])
        lda = rlabel("(q − 4) × s", rda, INK)
        self.say("还原用 (q − 4) × 0.22，最大误差降到 0.10",
                 FadeOut(zb), ReplacementTransform(rd4, rda), ReplacementTransform(ld4, lda),
                 ReplacementTransform(re4, rea), run_time=1.2)
        self.card("面试：对称适合权重；非对称多存零点，适合偏一侧的激活",
                  "面试这样答", [("误差 = 舍入（≤ s/2）+ 截断（超出范围被 clamp）", INK),
                                 ("对称：z = 0，矩阵乘里没有零点交叉项", QC),
                                 ("玩具模型 INT4 每行误差：对称 0.118，非对称 0.102", OC)])

    # ------------------------------------------------------------ 3
    def sec_gran(self):
        self.section("粒度：一个 scale 管多大，INT4 怎么存", "3")
        xs = [-3.9, 0.3, 4.5]
        names = ["per-tensor", "per-channel", "per-group"]
        cols = [RED, OC, VC]
        icons = VGroup()
        for kk, xc in enumerate(xs):
            frame = Rectangle(width=2.6, height=1.2, stroke_color=INK, stroke_width=2,
                              fill_color=PANEL2, fill_opacity=1).move_to([xc, 2.2, 0])
            g = VGroup(frame)
            if kk >= 1:
                for j in range(1, 4):
                    yy = 2.2 + 0.6 - 0.3 * j
                    g.add(Line([xc - 1.3, yy, 0], [xc + 1.3, yy, 0], color=cols[kk], stroke_width=2))
            if kk == 2:
                for j in range(1, 4):
                    xx = xc - 1.3 + 2.6 / 4 * j
                    g.add(Line([xx, 1.6, 0], [xx, 2.8, 0], color=cols[kk], stroke_width=2))
            icons.add(g)
        labs = VGroup(*[T(n, size=24, color=cols[kk]).move_to([xs[kk], 1.3, 0]) for kk, n in enumerate(names)])
        subs = VGroup(*[T(s, 22, INK).move_to([xs[kk], 0.9, 0]) for kk, s in
                        enumerate(["整张矩阵一个", "每行一个", "每行每 g 个一个"])])
        self.say("一个 scale 管多大：整张矩阵、每一行，还是每 g 个",
                 LaggedStart(*[FadeIn(VGroup(icons[kk], labs[kk], subs[kk])) for kk in range(3)], lag_ratio=0.35),
                 run_time=1.8)
        base = -2.25
        bars, vals = VGroup(), VGroup()
        for kk, v in enumerate(GRAN):
            b = Rectangle(width=1.3, height=v * 13, stroke_width=0, fill_color=cols[kk], fill_opacity=0.85)
            b.move_to([xs[kk], base + v * 6.5, 0])
            bars.add(b)
            vals.add(M(f"{v:.3f}", size=26, color=cols[kk]).next_to(b, UP, buff=0.12))
        axis = Line([-6.0, base, 0], [6.2, base, 0], color=INK, stroke_width=2)
        ylab = T("INT4 相对误差", size=22, color=INK).move_to([-5.6, -0.2, 0])
        gl = VGroup(T("g = 32", 22, VC), T("每行只有 128 个", 22, VC)).arrange(DOWN, buff=0.08)
        gl.next_to(bars[2], LEFT, buff=0.35).align_to(bars[2], DOWN).shift(UP * 0.1)
        self.say("玩具模型 INT4 误差：0.182 → 0.118 → 0.096",
                 seq(AnimationGroup(Create(axis), FadeIn(ylab), run_time=0.4),
                     LaggedStart(*[AnimationGroup(GrowFromEdge(bars[kk], DOWN), FadeIn(vals[kk])) for kk in range(3)],
                                 lag_ratio=0.35, run_time=1.6),
                     FadeIn(gl, run_time=0.3)), run_time=2.3, extra=0.1)
        self.wipe()

        f1 = M("y[j] = s[j] · Σ q[j,k] · x[k]", 30, OC).move_to([0.3, 2.62, 0])
        f2 = M("y[j] = Σ s[j,g] · Σ q[j,k] · x[k]", 30, VC).move_to([0.3, 2.62, 0])
        rowcols = [QC, KC, VC, PURPLE]
        Wm = VGroup(*[VGroup(*[Square(0.46, stroke_color=LINE, stroke_width=1.5, fill_color=heat(rowcols[i], 0.55),
                                      fill_opacity=1) for _ in range(8)]).arrange(RIGHT, buff=0.05)
                      for i in range(4)]).arrange(DOWN, buff=0.08).move_to([-1.6, 0.35, 0])
        tags = VGroup(*[M(f"× s[{i + 1}]", 24, rowcols[i]).next_to(Wm[i], RIGHT, buff=0.35) for i in range(4)])
        lw = T("W：每一行是一个输出通道", 24, INK).next_to(Wm, UP, buff=0.25)
        note1 = T("scale 在求和外面：整数矩阵乘完，再乘到输出上", 26, OC).move_to([0.3, -1.85, 0])
        self.say("per-channel：一行一个 scale，乘完再乘上，几乎免费",
                 seq(AnimationGroup(FadeIn(f1), FadeIn(Wm), FadeIn(lw), run_time=0.8),
                     LaggedStart(*[FadeIn(t, shift=LEFT * 0.2) for t in tags], lag_ratio=0.25, run_time=0.9),
                     FadeIn(note1, run_time=0.4)), run_time=2.1)
        Wg = VGroup(*[VGroup(*[Square(0.46, stroke_color=LINE, stroke_width=1.5,
                                      fill_color=heat(rowcols[i], 0.35 if j < 4 else 0.8), fill_opacity=1)
                               for j in range(8)]).arrange(RIGHT, buff=0.05) for i in range(4)]).arrange(DOWN, buff=0.08).move_to(Wm)
        for r in Wg:
            r[4:].shift(RIGHT * 0.14)
        tags2 = VGroup(*[M(f"s[{i + 1},1] s[{i + 1},2]", 22, rowcols[i]).next_to(Wg[i], RIGHT, buff=0.3) for i in range(4)])
        note2 = T("scale 在求和里面变：kernel 先反量化，再乘", 26, VC).move_to(note1)
        self.say("per-group：scale 在求和里面变，得先反量化再乘",
                 ReplacementTransform(f1, f2), ReplacementTransform(Wm, Wg), ReplacementTransform(tags, tags2),
                 ReplacementTransform(note1, note2), run_time=1.4, extra=0.1)
        self.wipe()

        cw = 1.2
        rq = vrow([ni(v) for v in Q4], 2.25, w=cw, fills=[heat(QC, 0.6)] * 8)
        lq = rlabel("INT4 q", rq, QC)
        rp = vrow([str(v) for v in PK], 1.45, w=cw, fills=[heat(VC, 0.45)] * 8)
        lp = rlabel("q + 8", rp, VC)
        rb = vrow([f"{v:04b}" for v in PK], 0.65, w=cw, fills=[heat(VC, 0.25)] * 8)
        lb = rlabel("4 bit", rb, VC)
        byt = VGroup()
        for i in range(4):
            pair = VGroup(rb[2 * i], rb[2 * i + 1])
            c = cell(f"{PK[2 * i]:04b} {PK[2 * i + 1]:04b}", w=2 * cw + 0.08, h=0.5, size=22, fill=heat(OC, 0.5))
            c.move_to([pair.get_center()[0], -0.2, 0])
            byt.add(c)
        lby = rlabel("1 字节", byt, OC)
        self.say("INT4 怎么存：加 8 变成 0…15，两个拼成 1 个字节",
                 seq(AnimationGroup(FadeIn(rq), FadeIn(lq), run_time=0.5),
                     AnimationGroup(TransformFromCopy(rq, rp), FadeIn(lp), run_time=0.7),
                     AnimationGroup(TransformFromCopy(rp, rb), FadeIn(lb), run_time=0.7),
                     AnimationGroup(*[TransformFromCopy(VGroup(rb[2 * i], rb[2 * i + 1]), byt[i]) for i in range(4)],
                                    FadeIn(lby), run_time=0.9)), run_time=2.8, extra=0.0)
        gb = Rectangle(width=7.0, height=0.5, stroke_width=0, fill_color=VC, fill_opacity=0.8).move_to([-1.6, -1.2, 0])
        gbt = T("128 个 INT4 = 64 字节", 24, BG).move_to(gb)
        sb = Rectangle(width=0.45, height=0.5, stroke_width=0, fill_color=OC, fill_opacity=0.9).next_to(gb, RIGHT, buff=0.08)
        sbt = T("FP16 scale 2 字节", 24, OC).next_to(sb, RIGHT, buff=0.2)
        fm = M("(64 + 2) × 8 ÷ 128 = 4.125 bit / 参数", 26, INK).move_to([0.3, -1.95, 0])
        self.say("每组 128 个加 2 字节 scale：4.125 bit，7B 约 3.6 GB",
                 seq(AnimationGroup(GrowFromEdge(gb, LEFT), FadeIn(gbt), run_time=0.7),
                     AnimationGroup(FadeIn(sb), FadeIn(sbt), run_time=0.5),
                     FadeIn(fm, run_time=0.5)), run_time=1.7)
        self.card("面试：INT8 按行就够，INT4 要按组，g128 多 0.125 bit",
                  "面试这样答", [("粒度越细，一个大值影响的范围越小", INK),
                                 ("per-channel 的 scale 在矩阵乘后乘回，免费", OC),
                                 ("INT4 per-group g128：16 ÷ 128 = 0.125 bit 开销", VC)])

    # ------------------------------------------------------------ 4
    def sec_outlier(self):
        self.section("离群值：为什么激活难量化", "4")
        cw, ch = 0.84, 0.42
        fills = [[heat(RED, 0.9) if j == 3 else heat(XC, 0.18 + 0.25 * min(1, abs(XH[i, j]) / 1.5)) for j in range(8)]
                 for i in range(6)]
        H = matrix([[n2(v, 1) if abs(v) < 10 else ni(v) for v in r] for r in XH], w=cw, h=ch, size=22, fills=fills,
                   gap=0.05).move_to([-2.0, 1.15, 0])
        tl = VGroup(*[T(f"t{i + 1}", 22, XC).next_to(H[i], LEFT, buff=0.2) for i in range(6)])
        ocl = T("离群通道", 22, RED).next_to(H[0][3], UP, buff=0.12)
        side = VGroup(T("约 6.7B 参数起", 26, RED, BOLD), T("几乎所有层、", 24, INK),
                      T("大部分 token 都有", 24, INK)).arrange(DOWN, buff=0.15, aligned_edge=LEFT).move_to([4.6, 1.7, 0])
        self.say("LLM 激活里有离群通道：少数固定维度，每个 token 都很大",
                 seq(AnimationGroup(FadeIn(H), FadeIn(tl), run_time=0.9),
                     AnimationGroup(FadeIn(ocl), Create(SurroundingRectangle(VGroup(*[r[3] for r in H]), color=RED,
                                                                            buff=0.05)), run_time=0.8),
                     FadeIn(side, run_time=0.5)), run_time=2.2, extra=0.1)
        sc = VGroup(*[M(SH_S[i], 22, OC).move_to([2.3, H[i].get_center()[1], 0]) for i in range(6)])
        sch = T("每行 s", 22, OC).move_to([2.3, 2.85, 0])
        rows_box = VGroup(*[SurroundingRectangle(H[i][3], color=OC, buff=0.03) for i in range(6)])
        qf = [heat(RED, 0.9) if i == 3 else (heat(RED, 0.45) if QO[i] == 0 else heat(QC, 0.5)) for i in range(8)]
        rq = VGroup(*[cell(ni(v), w=cw, h=ch, size=22, fill=qf[i]) for i, v in enumerate(QO)]).arrange(RIGHT, buff=0.05)
        rq.move_to([H.get_center()[0], -0.85, 0])
        lq = T("INT8", 22, QC).next_to(rq, LEFT, buff=0.2)
        self.say("按 token 分 scale 也没用：每行最大都是它，其余只剩 −1、0、1",
                 seq(AnimationGroup(FadeOut(side), FadeIn(sch), LaggedStart(*[Create(b) for b in rows_box], lag_ratio=0.1),
                                    run_time=0.8),
                     AnimationGroup(LaggedStart(*[FadeIn(s) for s in sc], lag_ratio=0.1), run_time=0.6),
                     AnimationGroup(TransformFromCopy(H[0], rq), FadeIn(lq), run_time=0.9)), run_time=2.3, extra=0.1)
        self.wipe()

        fm = M("Y[t,j] ≈ sx[t] · sw[j] · Σ qx[t,k] · qw[j,k]", 28, INK).move_to([0.3, 2.62, 0])
        xr = VGroup(*[cell(f"qx{k + 1}", w=0.9, h=0.5, size=22, fill=heat(XC, 0.4)) for k in range(6)]).arrange(RIGHT, buff=0.08)
        wr = VGroup(*[cell(f"qw{k + 1}", w=0.9, h=0.5, size=22, fill=heat(QC, 0.45)) for k in range(6)]).arrange(RIGHT, buff=0.08)
        xr.move_to([-1.0, 1.45, 0]); wr.move_to([-1.0, 0.55, 0])
        lx = T("token t 的激活", 22, XC).next_to(xr, LEFT, buff=0.25)
        lw = T("输出 j 的权重", 22, QC).next_to(wr, LEFT, buff=0.25)
        tx = M("× sx[t]", 24, OC).next_to(xr, RIGHT, buff=0.35)
        tw = M("× sw[j]", 24, OC).next_to(wr, RIGHT, buff=0.35)
        sig = T("Σ 沿通道 k 求和 → 整数累加", 24, INK).move_to([-1.0, -0.4, 0])
        arrs = VGroup(*[Arrow(wr[k].get_bottom(), sig.get_top(), buff=0.05, stroke_width=2, color=INK2,
                              max_tip_length_to_length_ratio=0.12) for k in range(6)])
        ok = T("每个 token、每个输出行一个 scale：能提到求和外面", 24, VC).move_to([0.3, -1.25, 0])
        pcs = VGroup(*[M(f"÷s{k + 1}", 22, RED).next_to(xr[k], UP, buff=0.1) for k in range(6)])
        bad = T("按通道分 scale：每一项都不同，提不出求和号 → 只能乘进权重", 24, RED).move_to([0.3, -1.95, 0])
        self.say("scale 要提到求和外面：激活只能按 token 分，不能按通道",
                 seq(AnimationGroup(FadeIn(fm), FadeIn(xr), FadeIn(wr), FadeIn(lx), FadeIn(lw), run_time=0.7),
                     AnimationGroup(FadeIn(arrs), FadeIn(sig), run_time=0.5),
                     AnimationGroup(FadeIn(tx), FadeIn(tw), FadeIn(ok), run_time=0.5),
                     LaggedStart(*[FadeIn(p, shift=DOWN * 0.1) for p in pcs], lag_ratio=0.12, run_time=0.8),
                     FadeIn(bad, run_time=0.4)), run_time=2.9, extra=0.5)
        self.wipe()

        b1 = box(4.4, 1.2, color=KC, label="RMSNorm 第 7 通道 × 100", size=22).move_to([-4.3, 1.9, 0])
        assert b1[1].height > 0.2 and T("RMSNorm 第 7 通道 × 100", 22).width < 4.4 * 0.9
        b2 = box(4.0, 1.2, color=QC, label="q/k/v 权重第 7 列 ÷ 100", size=22).move_to([1.0, 1.9, 0])
        b3 = T("输出不变", 26, VC, BOLD).move_to([5.0, 1.9, 0])
        a1 = arrow(b1.get_right(), b2.get_left(), color=INK2); a2 = arrow(b2.get_right(), b3.get_left(), color=INK2)
        x0 = -2.6
        r1 = hbar("第 7 通道 max|x|", 183.2, 0.04, 0.35, RED, x0, nd=1)
        r2 = hbar("其余通道中位数", 2.19, 0.04, -0.45, XC, x0, nd=2)
        st = T("INT8 步长 183.2 ÷ 127 = 1.44：|x| ≈ 2 的数只剩一两个格", 26, OC).move_to([0.3, -1.5, 0])
        self.say("实验：第 7 通道放大 100 倍，权重列除以 100，函数不变",
                 seq(FadeIn(b1), GrowArrow(a1), FadeIn(b2), GrowArrow(a2), FadeIn(b3)), run_time=2.0)
        self.say("它最大 183，步长 1.44，其余 2 左右的数只剩一两格",
                 seq(grow(r1), grow(r2), FadeIn(st)), run_time=2.0)
        self.wipe()

        xs = [-3.7, 0.0, 2.6, 5.1]
        head = VGroup(T("W8A8 方案", 24, INK), T("原模型 KL", 24, INK), T("注入后 KL", 24, RED), T("正确率", 24, RED))
        for kk, hh in enumerate(head):
            hh.move_to([xs[kk], 2.3, 0])
        data = [("激活 per-tensor", "0.0010", "0.140", "30%", RED),
                ("激活 per-token", "0.00014", "0.0326", "39%", RED),
                ("LLM.int8()", "0.00011", "0.00012", "63%", VC),
                ("SmoothQuant", "0.00018", "0.00018", "67%", VC)]
        body = VGroup()
        for i, (a, b, c, d, col) in enumerate(data):
            y = 1.45 - 0.85 * i
            body.add(VGroup(T(a, 24, INK).move_to([xs[0], y, 0]), M(b, 24, INK).move_to([xs[1], y, 0]),
                            M(c, 26, col).move_to([xs[2], y, 0]), M(d, 26, col).move_to([xs[3], y, 0])))
        sep = Line([-6.2, 1.9, 0], [6.4, 1.9, 0], color=LINE, stroke_width=2)
        fp = T("FP32 基线正确率 66%", 24, INK).move_to([0.3, -2.1, 0])
        self.say("按 tensor 掉到 30%，按 token 39%；后两种几乎不受影响",
                 seq(AnimationGroup(FadeIn(head), Create(sep), FadeIn(fp), run_time=0.6),
                     LaggedStart(*[FadeIn(b_) for b_ in body], lag_ratio=0.5, run_time=1.6)), run_time=2.2, extra=0.5)
        self.card("面试：权重平坦好量化；激活离群值按通道出现，per-token 救不了",
                  "面试这样答", [("离群值固定在少数通道，几乎每个 token 都有", INK),
                                 ("解法一：拆出去单独算（LLM.int8()）", VC),
                                 ("解法二：搬给权重（SmoothQuant）", PURPLE)])

    # ------------------------------------------------------------ 5
    def sec_int8_sq(self):
        self.section("LLM.int8() 与 SmoothQuant", "5")
        XL, WL = -5.3, -3.45

        def xcol(vals, fills):
            g = VGroup(*[cell(n2(v, 1), w=0.95, h=0.5, size=22, fill=f) for v, f in zip(vals, fills)])
            return g.arrange(DOWN, buff=0.08)
        fx = [heat(RED, 0.9) if i == 2 else heat(XC, 0.35) for i in range(4)]
        cx = xcol(XS, fx).move_to([XL, 0.55, 0])
        mw = matrix([[n2(v, 1) for v in row] for row in WS], w=0.95, h=0.5, size=22,
                    fills=[[heat(RED, 0.7) if i == 2 else heat(QC, 0.45)] * 2 for i in range(4)]).move_to([WL, 0.55, 0])
        lx = T("x", 26, XC).next_to(cx, UP, buff=0.22)
        lw = T("W", 26, QC).next_to(mw, UP, buff=0.22)
        dot = T("·", 40).move_to([(XL + WL) / 2 - 0.1, 0.55, 0])
        ttl = T("LLM.int8()：阈值 6.0", 26, INK, BOLD).move_to([-4.3, 2.62, 0])
        self.say("LLM.int8()：超过 6 的列拆出来走 FP16，其余走 INT8",
                 seq(AnimationGroup(FadeIn(ttl), FadeIn(cx), FadeIn(mw), FadeIn(lx), FadeIn(lw), run_time=0.8),
                     Create(SurroundingRectangle(VGroup(cx[2], mw[2]), color=RED, buff=0.06))), run_time=1.6, extra=0.0)
        L1 = T("FP16：120 × [0.3, −0.2] = [36.00, −24.00]", 26, RED).move_to([2.6, 1.6, 0])
        L2 = T("INT8：其余三列最大只有 1.2，格子很细", 26, QC).move_to([2.6, 0.75, 0])
        L3 = T("≈ [2.21, −0.56]，精确值 [2.20, −0.56]", 26, QC).move_to([2.6, 0.05, 0])
        L4 = T("相加 ≈ [38.21, −24.56]", 28, OC).move_to([2.6, -0.95, 0])
        L5 = T("不拆时 [38.20, −24.56]", 26, INK).move_to([2.6, -1.65, 0])
        self.say("离群列用 FP16 算；其余三列很平，INT8 也算得很准",
                 seq(AnimationGroup(TransformFromCopy(VGroup(cx[2], mw[2]), L1), run_time=0.8),
                     AnimationGroup(FadeIn(L2), run_time=0.5), AnimationGroup(FadeIn(L3), run_time=0.5)), run_time=1.8,
                 extra=0.5)
        L6 = T("代价：运行时找列、拆两次乘法，小 batch 常比 FP16 慢", 24, RED).move_to([0.3, -2.3, 0])
        self.say("结果几乎不变；但要拆两次乘法，主要省显存，不提速",
                 seq(FadeIn(L4, shift=UP * 0.1), FadeIn(L5), FadeIn(L6)), run_time=1.6, extra=0.1)
        self.wipe()

        eqn = M("x · W = (x ÷ s) · (s · W)", 30, INK).move_to([0.3, 2.62, 0])
        XL2, WL2, YL2 = -4.3, -1.5, 2.2
        cx = xcol(XS, fx).move_to([XL2, 0.7, 0])
        mw = matrix([[n2(v, 1) for v in row] for row in WS], w=0.95, h=0.5, size=22,
                    fills=[[heat(QC, 0.45)] * 2 for _ in range(4)]).move_to([WL2, 0.7, 0])
        my = matrix([[n2(v) for v in YS]], w=1.25, h=0.5, size=22, fills=[[heat(OC, 0.55)] * 2])[0].move_to([YL2, 0.7, 0])
        lx = T("x", 26, XC).next_to(cx, UP, buff=0.22)
        lw = T("W", 26, QC).next_to(mw, UP, buff=0.22)
        ly = T("y = x·W", 24, OC).next_to(my, UP, buff=0.22)
        d1 = T("·", 40).move_to([(XL2 + WL2) / 2 - 0.15, 0.7, 0])
        e1 = T("=", 32).move_to([(WL2 + YL2) / 2 + 0.05, 0.7, 0])
        self.say("SmoothQuant：x 每个通道除以 s，W 对应行乘 s，乘积不变",
                 FadeIn(eqn), FadeIn(cx), FadeIn(mw), FadeIn(my), FadeIn(lx), FadeIn(lw), FadeIn(ly),
                 FadeIn(d1), FadeIn(e1), run_time=1.4)
        sl = T("s = max|x|^α ÷ max|W|^(1−α)，α = 0.5 → s = 1, 1, 20, 1", 26, PURPLE).move_to([0.3, -1.2, 0])
        cx2 = xcol(XS / SS, [heat(PURPLE, 0.6) if i == 2 else heat(XC, 0.35) for i in range(4)]).move_to(cx)
        WS2 = SS[:, None] * WS
        mw2 = matrix([[n2(v, 1) for v in row] for row in WS2], w=0.95, h=0.5, size=22,
                     fills=[[heat(PURPLE, 0.6) if i == 2 else heat(QC, 0.45)] * 2 for i in range(4)]).move_to(mw)
        res = T("两边最大值都变成 6，y 仍是 [38.20, −24.56]", 26, OC).move_to([0.3, -1.95, 0])
        self.say("α = 0.5 时 s = 1、1、20、1：两边最大都变成 6，y 不变",
                 seq(AnimationGroup(FadeIn(sl), run_time=0.6),
                     AnimationGroup(ReplacementTransform(cx, cx2), ReplacementTransform(mw, mw2), run_time=1.2),
                     AnimationGroup(FadeIn(res), Indicate(my, color=OC, scale_factor=1.08), run_time=0.8)),
                 run_time=2.6, extra=0.5)
        fold = VGroup(T("÷ s 离线并进前面 RMSNorm 的权重", 26, VC),
                      T("推理时就是普通 W8A8 INT8 矩阵乘，零额外开销", 26, VC)).arrange(DOWN, buff=0.2)
        fold.move_to([0.3, -1.55, 0])
        self.say("÷ s 离线并进前面的 RMSNorm，推理是普通 W8A8，零开销",
                 FadeOut(sl), FadeOut(res), FadeIn(fold, shift=UP * 0.1), run_time=1.0)
        self.wipe()

        ttl = T("合成层：1% 通道激活 ×50，W8A8 层输出相对误差", 24, INK).move_to([0.3, 2.62, 0])
        why = T("玩具模型的注入恰是平滑的逆操作，太理想，所以换合成层", 24, OC).move_to([0.3, 2.1, 0])
        base, kk = -1.85, 31.0
        axis = Line([-6.0, base, 0], [6.0, base, 0], color=INK, stroke_width=2)
        bars = VGroup(); ticks = VGroup()
        for i, e in enumerate(ALPHA_E):
            x = -5.0 + i * 1.0
            c = VC if i == 6 else (RED if i in (0, 10) else PURPLE)
            b = Rectangle(width=0.62, height=e * kk, stroke_width=0, fill_color=c, fill_opacity=0.85)
            b.move_to([x, base + e * kk / 2, 0])
            bars.add(b)
            ticks.add(M(f"{i / 10:.1f}" if i not in (0, 10) else str(i // 10), 20, INK).move_to([x, base - 0.3, 0]))
        al = T("α", 24, INK).move_to([5.9, base - 0.3, 0])
        bl = DashedLine([-5.6, base + ALPHA_BASE * kk, 0], [5.6, base + ALPHA_BASE * kk, 0], color=OC,
                        stroke_width=2.5, dash_length=0.12)
        blt = T("不平滑 0.098", 22, OC).move_to([4.4, base + ALPHA_BASE * kk + 0.28, 0])
        v0 = M("0.119", 22, RED).next_to(bars[0], UP, buff=0.1)
        v6 = M("0.0155", 22, VC).next_to(bars[6], UP, buff=0.1)
        v10 = M("0.042", 22, RED).next_to(bars[10], UP, buff=0.1)
        self.say("扫 α：α = 0 反而更差，0.6 最低 0.0155，α = 1 又升高",
                 seq(AnimationGroup(FadeIn(ttl), FadeIn(why), Create(axis), FadeIn(ticks), FadeIn(al), run_time=0.6),
                     AnimationGroup(Create(bl), FadeIn(blt), run_time=0.5),
                     LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.12, run_time=1.4),
                     AnimationGroup(FadeIn(v0), FadeIn(v6), FadeIn(v10), run_time=0.5)), run_time=3.0, extra=0.3)
        self.card("面试：SmoothQuant 按 α 把激活难度离线搬给权重，默认 0.5",
                  "面试这样答", [("s = max|x|^α ÷ max|W|^(1−α)：激活除、权重乘", PURPLE),
                                 ("α 太大，权重被放大几十倍，又变难", INK),
                                 ("÷ s 并进前一个 Norm，之后是标准 W8A8", VC)])

    # ------------------------------------------------------------ 6
    def sec_gptq(self):
        self.section("GPTQ：逐列量化，误差推给后面的列", "6")
        a = T("RTN：每个权重各自取最近的格子", 28, RED).move_to([0.3, 2.3, 0])
        b = T("GPTQ：让这一层的输出最接近", 28, VC).move_to([0.3, 1.45, 0])
        c = M("min ‖W·X − Ŵ·X‖²", 34, VC).move_to([0.3, 0.6, 0])
        h = M("H = 2·X·Xᵀ", 32, PURPLE).move_to([0.3, -0.5, 0])
        hn = T("对每一行都是二次型，Hessian 只和输入 X 有关", 26, PURPLE).move_to([0.3, -1.25, 0])
        self.say("GPTQ 不求权重最近，而要这一层的输出 W·X 最接近",
                 seq(FadeIn(a), FadeIn(b), Write(c)), run_time=2.0)
        self.say("每一行的误差都是二次型，Hessian 都是 H = 2XXᵀ",
                 FadeIn(h, shift=UP * 0.1), FadeIn(hn), run_time=1.0, extra=0.0)
        self.wipe()
        o1 = T("OBS：把第 q 个权重钉成量化值", 28, INK).move_to([0.3, 2.2, 0])
        o2 = T("其余权重 −= 误差 × H⁻¹[q, :] ÷ H⁻¹[q, q]", 28, OC).move_to([0.3, 1.3, 0])
        o3 = T("这样调整，输出损失增加最少", 26, INK).move_to([0.3, 0.5, 0])
        o4 = T("GPTQ：所有行按同一列序，一次量化一整列", 28, VC).move_to([0.3, -0.6, 0])
        o5 = T("H 只和 X 有关，所有行共用同一串 H⁻¹", 26, VC).move_to([0.3, -1.4, 0])
        self.say("OBS：钉住一个权重，其余按 H⁻¹ 调整，损失增加最少",
                 seq(FadeIn(o1), FadeIn(o2, shift=UP * 0.1), FadeIn(o3)), run_time=1.8, extra=0.3)
        self.say("GPTQ：所有行同一列序，一次量化一整列，共用 H⁻¹",
                 seq(FadeIn(o4), FadeIn(o5)), run_time=1.0, extra=0.0)
        self.wipe()

        CW, CH = 1.0, 0.56
        X0, Y0 = -2.55, 1.15

        def wmat(Wv, done):
            fills = [[heat(VC, 0.7) if j < done else heat(QC, 0.35) for j in range(4)] for _ in range(3)]
            return matrix([[n2(v) for v in row] for row in Wv], w=CW, h=CH, size=22, fills=fills,
                          gap=0.08).move_to([X0, Y0, 0])
        mw = wmat(HIST[0], 0)
        hd = VGroup(*[T(f"列 {j + 1}", 22, INK).next_to(mw[0][j], UP, buff=0.16) for j in range(4)])
        lw = T("W：3 行 × 4 列，格子 0.5", 24, INK).move_to([X0, 2.75, 0])
        mh = matrix(HSHOW, w=1.0, h=0.5, size=22,
                    fills=[[heat(PURPLE, min(1, abs(float(v.replace('−', '-'))) / 12)) for v in r] for r in HSHOW]).move_to([3.75, 1.0, 0])
        lh = M("H = 2XXᵀ", 26, PURPLE).next_to(mh, UP, buff=0.25)
        cur = mw
        new1 = wmat(HIST[1], 1)
        colbox = SurroundingRectangle(VGroup(*[r[0] for r in cur]), color=OC, buff=0.06)
        ecol = VGroup(*[cell(n2(v), w=1.0, h=CH, size=22, fill=heat(RED, 0.45)) for v in ERRS[0]]).arrange(DOWN, buff=0.08)
        ecol.next_to(cur, LEFT, buff=0.55)
        le = T("误差", 22, RED).next_to(ecol, UP, buff=0.16)
        qcol = VGroup(*[cell(n2(v), w=CW, h=CH, size=22, fill=heat(VC, 0.7)) for v in HIST[1][:, 0]])
        for i in range(3):
            qcol[i].move_to(cur[i][0])
        self.say("小例子：3×4 的 W，格子 0.5；第 1 列先取整，记下误差",
                 seq(AnimationGroup(FadeIn(mw), FadeIn(hd), FadeIn(lw), FadeIn(mh), FadeIn(lh), run_time=0.9),
                     AnimationGroup(Create(colbox), run_time=0.4),
                     AnimationGroup(FadeIn(ecol), FadeIn(le), run_time=0.5),
                     AnimationGroup(*[Transform(cur[i][0], qcol[i]) for i in range(3)], run_time=0.6)), run_time=2.4,
                 extra=0.3)
        mrow = VGroup(*[cell(n2(v), w=CW, h=CH, size=22, fill=heat(OC, 0.45)).next_to(cur[2][j + 1], DOWN, buff=0.25)
                        for j, v in enumerate(MULT[0][1:])])
        lm = T("倍数", 22, OC)
        lm.move_to([cur[2][0].get_center()[0], mrow.get_center()[1], 0])
        self.say("倍数 = H⁻¹ 第一行 ÷ 对角元：0.51、−2.42、−2.35",
                 FadeIn(mrow), FadeIn(lm), Indicate(mh[0], color=PURPLE, scale_factor=1.05), run_time=1.2, extra=0.3)
        ar = M("−1.04 − (−0.16) × 0.51 = −0.96", 26, INK).move_to([X0 + 0.3, -1.3, 0])
        ar2 = M("1.30 − (−0.16) × (−2.42) = 0.91", 26, INK).move_to([X0 + 0.3, -2.0, 0])
        self.say("后面每列减 误差 × 倍数：−1.04 变 −0.96，1.30 变 0.91",
                 seq(AnimationGroup(FadeIn(ar), FadeIn(ar2), run_time=0.8),
                     AnimationGroup(*[Transform(cur[0][j], new1[0][j]) for j in range(1, 4)], run_time=0.8),
                     AnimationGroup(*[Transform(cur[i][j], new1[i][j]) for i in (1, 2) for j in range(1, 4)],
                                    run_time=0.8)), run_time=2.4, extra=0.3)
        anims = [AnimationGroup(FadeOut(colbox), FadeOut(ecol), FadeOut(le), FadeOut(mrow), FadeOut(lm),
                                FadeOut(ar), FadeOut(ar2), run_time=0.4)]
        for step in (1, 2, 3):
            nxt = wmat(HIST[step + 1], step + 1)
            box_ = SurroundingRectangle(VGroup(*[r[step] for r in cur]), color=OC, buff=0.06)
            anims.append(Create(box_, run_time=0.3))
            anims.append(AnimationGroup(*[Transform(cur[i][step], nxt[i][step]) for i in range(3)], run_time=0.5))
            if step < 3:
                anims.append(AnimationGroup(*[Transform(cur[i][j], nxt[i][j]) for i in range(3)
                                              for j in range(step + 1, 4)], run_time=0.5))
            anims.append(FadeOut(box_, run_time=0.2))
        self.say("第 1 列定死，对剩下的列重求 H⁻¹，依次取整到最后",
                 Succession(*anims), run_time=4.2)
        rtn = matrix([[n2(v) for v in row] for row in WR], w=1.0, h=0.5, size=22,
                     fills=[[heat(RED, 0.4)] * 4 for _ in range(3)]).move_to([3.75, 1.0, 0])
        lr = T("RTN 直接取整", 24, RED).next_to(rtn, UP, buff=0.25)
        tb = VGroup(
            VGroup(T(" ", 22), T("RTN", 24, RED), T("GPTQ", 24, VC)),
            VGroup(T("权重误差", 24), M(n2(W_RTN), 26, RED), M(n2(W_GPTQ), 26, VC)),
            VGroup(T("输出误差", 24), M(n2(OUT_RTN, 3), 26, RED), M(n2(OUT_GPTQ, 3), 26, VC)),
        )
        for kk, r in enumerate(tb):
            y = -0.75 - 0.62 * kk
            r[0].move_to([-2.6, y, 0]); r[1].move_to([-0.6, y, 0]); r[2].move_to([1.2, y, 0])
        tb.shift(RIGHT * 1.6)
        self.say("权重误差 0.16 → 0.31 变大，输出误差 0.236 → 0.062 变小",
                 FadeOut(mh), FadeOut(lh), FadeIn(rtn), FadeIn(lr), FadeIn(tb, shift=UP * 0.15), run_time=1.2,
                 extra=0.3)
        self.card("常见误解：权重误差越小越好。要看输出，相关的列能互相抵消",
                  "常见误解", [("误解：量化后权重离原值越近越好", RED),
                               ("例子里通道 1 和 3 的相关系数 0.84", INK),
                               ("GPTQ 故意把权重推远，换来输出更准", VC)], color=RED)
        self.wipe()

        items = VGroup(
            VGroup(T("一次 Cholesky", 26, OC, BOLD), T("H⁻¹ 分解一次，每列要的那一行直接取", 24, INK)),
            VGroup(T("lazy batch", 26, OC, BOLD), T("128 列一块，块内逐列，块外一次矩阵乘批量更新", 24, INK)),
            VGroup(T("dampening", 26, OC, BOLD), T("H 加 1% × 对角均值，防止不可逆", 24, INK)),
        )
        for i, it in enumerate(items):
            it[0].move_to([-4.4, 2.0 - 1.05 * i, 0])
            it[1].move_to([-2.9, 2.0 - 1.05 * i, 0], aligned_edge=LEFT)
        same = T("和每步重新求逆的朴素版相比，结果完全一致", 26, VC).move_to([0.3, -1.4, 0])
        self.say("工程三招：一次 Cholesky、128 列分块更新、对角加 1%",
                 seq(LaggedStart(*[FadeIn(it, shift=RIGHT * 0.15) for it in items], lag_ratio=0.4, run_time=1.5),
                     FadeIn(same, run_time=0.5)), run_time=2.0, extra=0.3)
        self.wipe()

        xs = [-4.6, -1.7, 0.5, 3.0, 5.2]
        head = VGroup(T("玩具模型", 24, INK), T("层输出误差 RTN", 22, RED), T("GPTQ", 22, VC),
                      T("ppl RTN", 22, RED), T("GPTQ", 22, VC))
        for kk, hh in enumerate(head):
            hh.move_to([xs[kk], 2.35, 0])
        body = VGroup()
        for i, r in enumerate(GT):
            y = 1.45 - 0.8 * i
            g = VGroup(T(r[0], 24, INK).move_to([xs[0], y, 0]))
            for kk in range(1, 5):
                g.add(M(r[kk], 26, RED if kk in (1, 3) else VC).move_to([xs[kk], y, 0]))
            body.add(g)
        sep = Line([-6.0, 1.95, 0], [6.4, 1.95, 0], color=LINE, stroke_width=2)
        fp = T("FP32 的 ppl：1.580", 24, INK).move_to([3.0, -0.95, 0])
        hl = SurroundingRectangle(body[2], color=OC, buff=0.12)
        self.say("整个玩具模型：INT2 时 ppl 1.999 → 1.596，几乎追平",
                 seq(AnimationGroup(FadeIn(head), Create(sep), run_time=0.5),
                     LaggedStart(*[FadeIn(b_) for b_ in body], lag_ratio=0.3, run_time=1.2),
                     AnimationGroup(FadeIn(fp), Create(hl), run_time=0.6)), run_time=2.3, extra=0.3)
        warn = VGroup(T("要打折看：玩具模型的输入挤在低维子空间", 26, OC),
                      T("H 的前 10 个特征值占迹的 94.9%，通道高度相关", 26, OC)).arrange(DOWN, buff=0.2)
        warn.move_to([0.3, -1.85, 0])
        self.say("要打折看：这里激活挤在低维，GPTQ 显得格外强",
                 FadeOut(fp), FadeIn(warn, shift=UP * 0.1), run_time=1.0, extra=0.3)
        self.card("面试：GPTQ 逐列取整，用 H⁻¹ 把误差推给后面的列",
                  "面试这样答", [("目标 min‖WX − ŴX‖²，H = 2XXᵀ，每行独立", INK),
                                 ("来自 OBS / OBQ；固定列序，整列并行", VC),
                                 ("需要校准数据；3 bit 时比 RTN 优势更大", OC)])

    # ------------------------------------------------------------ 7
    def sec_awq(self):
        self.section("AWQ：按激活保护显著通道", "7")
        ttl = T("合成层：1% 通道激活 ×20，INT3 g128，层输出相对误差", 24, INK).move_to([0.3, 2.62, 0])
        x0, k = -0.4, 17.0
        rows = VGroup(*[hbar(lab, v, k, 1.75 - 0.72 * i, c, x0) for i, (lab, v, c) in enumerate(AWQ_SYN)])
        self.say("按激活留 1% 为 FP16：0.269 → 0.121；按权重、随机都没用",
                 seq(FadeIn(ttl), grow(rows[0]), grow(rows[1]), grow(rows[2]), grow(rows[3])), run_time=2.6,
                 extra=0.3)
        self.wipe()

        f1 = M("y = Σ w·x = Σ (s·w) · (x ÷ s)", 30, INK).move_to([0.3, 2.62, 0])
        f2 = T("s 不大时组的 max 不变、Δ 不变：这一项误差 ≤ (Δ/2) · |x| ÷ s", 26, OC).move_to([0.3, 1.9, 0])
        self.say("AWQ 不用混合精度，改成缩放：w 乘 s、x 除以 s",
                 Write(f1), run_time=1.0)
        self.say("s 不大时 Δ 不变，误差上限 (Δ/2)·|x|/s，缩小 s 倍",
                 FadeIn(f2, shift=DOWN * 0.1), run_time=0.8, extra=0.3)
        wr = vrow([n2(v) for v in AW], 0.95, x=-0.4, w=1.1, fills=[heat(OC, 0.7)] + [heat(QC, 0.4)] * 3)
        xr = vrow([ni(v) for v in AX], 0.2, x=-0.4, w=1.1, fills=[heat(RED, 0.7)] + [heat(XC, 0.3)] * 3)
        lwr = rlabel("一组 w", wr, QC); lxr = rlabel("x", xr, XC)
        dl = T("INT3：Δ = 0.90 ÷ 3 = 0.30", 26, INK).move_to([4.3, 0.95, 0])
        s1 = T("s = 1：0.20 → 0.30，差 0.10，× 20 = 2.0", 26, RED).move_to([0.3, -0.75, 0])
        self.say("例：Δ = 0.30，显著通道 w = 0.20、x = 20：误差 2.0",
                 seq(AnimationGroup(FadeIn(wr), FadeIn(xr), FadeIn(lwr), FadeIn(lxr), run_time=0.7),
                     AnimationGroup(FadeIn(dl), run_time=0.4), AnimationGroup(FadeIn(s1), run_time=0.5)),
                 run_time=1.6, extra=0.3)
        s2 = T("s = 2：0.40 → 0.30，÷ 2 = 0.15，差 0.05，× 20 = 1.0", 26, VC).move_to([0.3, -1.45, 0])
        self.say("s = 2：0.40 取整 0.30，除回去 0.15，误差减半到 1.0",
                 FadeIn(s2, shift=UP * 0.1),
                 Transform(wr[0], cell("0.40", w=1.1, h=0.5, size=22, fill=heat(VC, 0.7)).move_to(wr[0])),
                 run_time=1.0, extra=0.3)
        wr8 = vrow(["1.60"] + [n2(v) for v in AW[1:]], 0.95, x=-0.4, w=1.1, fills=[heat(RED, 0.8)] + [heat(QC, 0.4)] * 3)
        dl8 = T("s = 8：Δ = 1.6 ÷ 3 = 0.53", 26, RED).move_to(dl)
        s3 = T("Δ 变粗，同组另外 3 个权重的误差都变大 → 要搜 s", 26, RED).move_to([0.3, -2.15, 0])
        self.say("s 太大改掉组的 max：s = 8 时 Δ 涨到 0.53，同组都变粗",
                 seq(AnimationGroup(ReplacementTransform(wr, wr8), ReplacementTransform(dl, dl8), run_time=0.8),
                     FadeIn(s3, run_time=0.5)), run_time=1.3, extra=0.1)
        self.wipe()

        ttl = T("合成层：1% 通道激活 ×20，INT3 g128，层输出相对误差", 24, INK).move_to([0.3, 2.62, 0])
        rows = VGroup(*[hbar(lab, v, k, 1.75 - 0.72 * i, c, x0) for i, (lab, v, c) in enumerate(AWQ_SYN + [AWQ_RES])])
        srch = T("搜索：s = (平均|x|)^α，α = 0, 0.05, …, 1", 26, VC).move_to([0.3, -2.05, 0])
        self.say("所以网格搜 α：s = (平均|x|)^α，搜到 0.30，误差 0.170",
                 seq(AnimationGroup(FadeIn(ttl), *[FadeIn(r) for r in rows[:4]], FadeIn(srch), run_time=0.8),
                     grow(rows[4])), run_time=1.8, extra=0.3)
        self.wipe()

        ttl2 = T("玩具模型 28 层平均，INT3 g32，层输出相对误差", 24, INK).move_to([0.3, 2.62, 0])
        x1, k1 = -1.5, 40.0
        trows = VGroup(*[hbar(lab, v, k1, 1.5 - 0.85 * i, c, x1, nd=4) for i, (lab, v, c) in enumerate(AWQ_TOY)])
        hon = T("玩具模型没有显著通道：AWQ 只降 4.5%", 26, OC).move_to([0.3, -1.6, 0])
        self.say("但玩具模型没有显著通道：AWQ 只降了 4.5%，几乎没帮上",
                 seq(FadeIn(ttl2), LaggedStart(*[grow(r) for r in trows], lag_ratio=0.35, run_time=1.4),
                     FadeIn(hon)), run_time=2.2, extra=0.1)
        self.card("常见误解：GPTQ 不需要数据。它靠校准集估 H，会拟合噪声",
                  "常见误解", [("误解：GPTQ 和 RTN 一样，拿来就能量化", RED),
                               ("通道独立的合成层：GPTQ 0.288，比 RTN 0.269 还差", OC),
                               ("AWQ 只用平均幅度，对校准集更稳", VC)], color=RED)
        self.card("面试：GPTQ 二阶补偿、低 bit 更强；AWQ 一阶缩放、快且稳",
                  "面试这样答", [("AWQ：q/k/v 共用一个 s，并进 RMSNorm", INK),
                                 ("两者产物都是 per-group INT4，同一个 W4A16 kernel", VC),
                                 ("4 bit 下通常接近，也可以叠加使用", OC)])

    # ------------------------------------------------------------ 8
    def sec_nf4(self):
        self.section("NF4、QLoRA 与 W4A16 怎么算", "8")
        L, U = -4.9, 5.5

        def xp(v):
            return L + (v + 1) / 2 * (U - L)
        yi, yn = 2.0, 0.55
        li = Line([L, yi, 0], [U, yi, 0], color=LINE, stroke_width=2)
        ln = Line([L, yn, 0], [U, yn, 0], color=LINE, stroke_width=2)
        ti = VGroup(*[Line([xp(kk / 7), yi - 0.22, 0], [xp(kk / 7), yi + 0.22, 0], color=QC, stroke_width=4)
                      for kk in range(-7, 8)])
        tn = VGroup(*[Line([xp(v), yn - 0.22, 0], [xp(v), yn + 0.22, 0], color=KC, stroke_width=4) for v in NF4])
        lab_i = T("INT4", 26, QC, BOLD).next_to(li, LEFT, buff=0.3)
        lab_n = T("NF4", 26, KC, BOLD).next_to(ln, LEFT, buff=0.3)
        ends = VGroup(M("−1", 22, INK).move_to([L, yn - 0.5, 0]), M("0", 22, INK).move_to([xp(0), yn - 0.5, 0]),
                      M("1", 22, INK).move_to([U, yn - 0.5, 0]))
        bell = FunctionGraph(lambda t: yn + 0.3 + 0.9 * np.exp(-0.5 * ((t - xp(0)) / 1.6) ** 2),
                             x_range=[L, U], color=KC, stroke_width=2, stroke_opacity=0.6)
        self.say("INT4 的格子等间距，可权重近似正态：中间密、两边稀",
                 seq(AnimationGroup(Create(li), FadeIn(lab_i), LaggedStart(*[Create(t) for t in ti], lag_ratio=0.05),
                                    run_time=1.0),
                     AnimationGroup(Create(ln), FadeIn(lab_n), FadeIn(ends), Create(bell), run_time=0.7)),
                 run_time=1.7, extra=0.0)
        zero = SurroundingRectangle(tn[7], color=OC, buff=0.06)
        er = VGroup(T("负 7 个、正 8 个、精确的 0", 26, KC),
                    T("正态数据误差：NF4 0.092，INT4 对称 0.108", 26, INK)).arrange(DOWN, buff=0.2).move_to([0.3, -0.85, 0])
        self.say("NF4 按正态分位数放码：误差 0.092，INT4 0.108",
                 seq(LaggedStart(*[Create(t) for t in tn], lag_ratio=0.06, run_time=1.2),
                     AnimationGroup(Create(zero), FadeIn(er), run_time=0.7)), run_time=1.9, extra=0.3)
        dq = M("32/64 = 0.5 bit  →  8/64 + 32/(64·256) ≈ 0.127 bit", 26, OC).move_to([0.3, -2.1, 0])
        self.say("双重量化：absmax 再存成 FP8，0.5 → 0.127 bit",
                 FadeIn(dq, shift=UP * 0.1), run_time=0.8, extra=0.3)
        self.wipe()

        xin = box(1.2, 0.8, color=XC, label="x", size=26).move_to([-5.6, 0.85, 0])
        bw = box(3.0, 0.95, color=KC, label="NF4 底座 W（冻结）", size=24).move_to([-2.6, 1.9, 0])
        bd = box(2.6, 0.95, color=KC, label="反量化成 BF16", size=24).move_to([0.75, 1.9, 0])
        ba = box(1.7, 0.95, color=VC, label="LoRA A", size=24).move_to([-3.3, -0.2, 0])
        bb = box(1.7, 0.95, color=VC, label="LoRA B", size=24).move_to([-0.9, -0.2, 0])
        tr = T("只训练这里", 22, VC).next_to(VGroup(ba, bb), DOWN, buff=0.15)
        plus = T("+", 36, INK).move_to([2.95, 0.85, 0])
        yout = box(1.2, 0.8, color=OC, label="y", size=26).move_to([4.6, 0.85, 0])
        arrs = VGroup(arrow(xin.get_right(), bw.get_left()), arrow(bw.get_right(), bd.get_left()),
                      arrow(bd.get_right(), plus.get_top() + UP * 0.05), arrow(xin.get_right(), ba.get_left()),
                      arrow(ba.get_right(), bb.get_left()), arrow(bb.get_right(), plus.get_bottom() + DOWN * 0.05),
                      arrow(plus.get_right(), yout.get_left()))
        self.say("QLoRA：NF4 底座冻结，前向临时反量化，只训练 LoRA",
                 seq(AnimationGroup(FadeIn(xin), FadeIn(bw), FadeIn(bd), run_time=0.7),
                     AnimationGroup(FadeIn(ba), FadeIn(bb), FadeIn(tr), run_time=0.5),
                     AnimationGroup(FadeIn(arrs), FadeIn(plus), FadeIn(yout), run_time=0.6)), run_time=1.8, extra=0.0)
        mem = T("65B：底座 33.6 GB + LoRA 训练状态 9.6 GB ≈ 43 GB", 26, OC).move_to([0.3, -1.55, 0])
        toy = T("玩具模型：只训 8.4 万个 LoRA 参数，减法从 0% 学到 100%", 26, VC).move_to([0.3, -2.2, 0])
        self.say("65B 只要约 43 GB，一张 48 GB 卡就能微调",
                 seq(FadeIn(mem), FadeIn(toy)), run_time=1.2, extra=0.3)
        self.wipe()

        k1 = box(3.6, 1.4, color=KC).move_to([-4.3, 1.75, 0])
        k1t = VGroup(T("显存", 26, KC, BOLD), T("打包的 INT4 + scale", 22, INK)).arrange(DOWN, buff=0.14).move_to(k1)
        k2 = box(3.6, 1.4, color=OC).move_to([0.0, 1.75, 0])
        k2t = VGroup(T("寄存器里反量化", 26, OC, BOLD), M("ŵ = s · (q − z)", 22, INK)).arrange(DOWN, buff=0.14).move_to(k2)
        k3 = box(3.6, 1.4, color=QC).move_to([4.3, 1.75, 0])
        k3t = VGroup(T("FP16 Tensor Core", 26, QC, BOLD), T("乘加，FP32 累加", 22, INK)).arrange(DOWN, buff=0.14).move_to(k3)
        ka = VGroup(arrow(k1.get_right(), k2.get_left(), color=INK2), arrow(k2.get_right(), k3.get_left(), color=INK2))
        d1 = T("decode：带宽瓶颈，少读 4 倍字节 → 明显变快", 26, VC).move_to([0.3, -0.2, 0])
        d2 = T("prefill：算力瓶颈，计算量没变，还多了反量化", 26, RED).move_to([0.3, -1.0, 0])
        d3 = T("要加速 prefill / 大 batch：W8A8 或 FP8", 26, OC).move_to([0.3, -1.8, 0])
        self.say("W4A16 矩阵乘：读 INT4，寄存器里反量化，再用 FP16 算",
                 seq(FadeIn(k1), FadeIn(k1t), GrowArrow(ka[0]), FadeIn(k2), FadeIn(k2t), GrowArrow(ka[1]),
                     FadeIn(k3), FadeIn(k3t)), run_time=2.0)
        self.say("省的是读的字节：decode 明显变快，prefill 几乎不变",
                 seq(FadeIn(d1), FadeIn(d2), FadeIn(d3)), run_time=1.6, extra=0.5)
        self.card("常见误解：INT4 处处快 4 倍。prefill 是算力瓶颈，几乎不快",
                  "常见误解", [("误解：INT4 模型在任何场景都快 4 倍", RED),
                               ("其实：只在带宽瓶颈的 decode、小 batch 下快", VC),
                               ("prefill 强度 1024 > 脊点 156，计算量没变", INK)], color=RED)
        self.card("面试：W4A16 加速 decode；prefill 要靠 W8A8 或 FP8",
                  "面试这样答", [("W4A16：读 INT4 → 反量化 → FP16 Tensor Core", INK),
                                 ("QLoRA = NF4 + 双重量化 + LoRA，单卡微调 65B", OC),
                                 ("NF4 主要省显存，速度不如专门的 W4A16 kernel", INK)])
