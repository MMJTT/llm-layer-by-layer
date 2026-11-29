import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math
import warnings
warnings.filterwarnings("ignore")

_SUP = set("⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_M_MONO = M


def M(text, size=24, color=INK, **kw):
    """mono text, but DejaVu Sans Mono spaces superscripts badly: fall back to the CJK sans for those"""
    if any(c in _SUP for c in text):
        return T(text, size, color, **kw)
    return _M_MONO(text, size, color, **kw)

# =====================================================================================
# numbers: everything drawn on screen is computed (numpy) or copied from the two
# notebooks (distributed-inference 01, training-craft 09) and checked here.
# =====================================================================================


def bf16(x):
    """round-to-nearest-even fp32 -> bf16 -> fp32"""
    x = np.asarray(x, dtype=np.float32)
    b = x.view(np.uint32).astype(np.uint64)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return b.view(np.float32)


def h16(x):
    with np.errstate(over="ignore"):
        return np.float16(x)


def mi(s):
    """unicode minus"""
    return s.replace("-", "−")


def e2(v, nd=1):
    """1.2e-38 style with unicode minus, no '+' and no leading zeros in the exponent"""
    m, e = f"{v:.{nd}e}".split("e")
    return mi(f"{m}e{int(e)}")


def bitstr(x, kind):
    if kind == "fp32":
        return format(int(np.float32(x).view(np.uint32)), "032b")
    if kind == "fp16":
        return format(int(np.float16(x).view(np.uint16)), "016b")
    return format(int(bf16(np.float32(x)).view(np.uint32)) >> 16, "016b")


# ---- section 1: bit layouts, 1/3 decoded by hand, range / precision table
THIRD = 1.0 / 3.0
BITS = {k: bitstr(THIRD, k) for k in ("fp32", "fp16", "bf16")}
NE = {"fp32": 8, "fp16": 5, "bf16": 8}
BIAS = {"fp32": 127, "fp16": 15, "bf16": 127}
assert BITS["fp32"] == "00111110101010101010101010101011"      # notebook: 0|01111101|01010101010101010101011
assert BITS["fp16"] == "0011010101010101"                      # notebook: 0|01101|0101010101
assert BITS["bf16"] == "0011111010101011"                      # notebook: 0|01111101|0101011
assert BITS["fp32"][:9] == BITS["bf16"][:9]                     # same sign + 8 exponent bits
assert int(BITS["fp32"][:16], 2) + 1 == int(BITS["bf16"], 2)    # top 16 bits, last bit rounded up
DEC = {}
for _k in ("bf16", "fp16"):
    _b = BITS[_k]; _ne = NE[_k]
    _E = int(_b[1:1 + _ne], 2); _Mb = _b[1 + _ne:]; _Mi = int(_Mb, 2); _den = 2 ** len(_Mb)
    _val = (1 + _Mi / _den) * 2.0 ** (_E - BIAS[_k])
    DEC[_k] = dict(eb=_b[1:1 + _ne], E=_E, mb=_Mb, Mi=_Mi, den=_den, man=1 + _Mi / _den, p=_E - BIAS[_k], val=_val)
assert DEC["bf16"]["E"] == 125 and DEC["bf16"]["p"] == -2 and DEC["bf16"]["Mi"] == 43 and DEC["bf16"]["den"] == 128
assert DEC["bf16"]["man"] == 1.3359375 and DEC["bf16"]["val"] == 0.333984375 == float(bf16(THIRD))
assert DEC["fp16"]["E"] == 13 and DEC["fp16"]["p"] == -2 and DEC["fp16"]["Mi"] == 341 and DEC["fp16"]["den"] == 1024
assert abs(DEC["fp16"]["man"] - 1.3330078125) < 1e-12 and DEC["fp16"]["val"] == float(np.float16(THIRD)) == 0.333251953125
assert f"{DEC['bf16']['val']:.8f}" == "0.33398438" and f"{DEC['fp16']['val']:.8f}" == "0.33325195"
ERR_BF = abs(DEC["bf16"]["val"] - THIRD); ERR_16 = abs(DEC["fp16"]["val"] - THIRD)
assert e2(ERR_BF) == "6.5e−4" and e2(ERR_16) == "8.1e−5" and round(ERR_BF / ERR_16) == 8

FP16_MAX = float(np.finfo(np.float16).max)
assert FP16_MAX == (2 - 2 ** -10) * 2 ** 15 == 65504
BF16_MAX = (2 - 2 ** -7) * 2.0 ** 127
assert f"{BF16_MAX:.1e}" == "3.4e+38" and f"{float(np.finfo(np.float32).max):.1e}" == "3.4e+38"
assert float(np.finfo(np.float16).tiny) == 2 ** -14 and e2(2 ** -14) == "6.1e−5"
assert float(np.finfo(np.float32).tiny) == 2.0 ** -126 and e2(2.0 ** -126) == "1.2e−38"
assert e2(2 ** -24) == "6.0e−8" and float(np.float16(2 ** -24)) == 2 ** -24 and float(np.float16(2 ** -25)) == 0.0
assert float(np.finfo(np.float16).eps) == 2 ** -10 and e2(2 ** -10) == "9.8e−4"
assert float(np.finfo(np.float32).eps) == 2 ** -23 and e2(2 ** -23) == "1.2e−7"
assert e2(2 ** -7) == "7.8e−3" and 2 ** -7 / 2 ** -10 == 8
TAB1 = [("fp32", "3.4e38", "1.2e−38", "2⁻²³ ≈ 1.2e−7"),
        ("fp16", "65504", "6.1e−5", "2⁻¹⁰ ≈ 9.8e−4"),
        ("bf16", "3.4e38", "1.2e−38", "2⁻⁷ ≈ 7.8e−3")]

# ---- section 2: overflow of exp, underflow of small numbers, a gradient histogram
LN_MAX = math.log(FP16_MAX)
assert f"{LN_MAX:.2f}" == "11.09" and f"{math.log(float(np.finfo(np.float32).max)):.1f}" == "88.7"
EXPS = [(z, math.exp(z), h16(math.exp(z))) for z in (10, 11, 12)]
assert [f"{e:,.0f}" for _, e, _ in EXPS] == ["22,026", "59,874", "162,755"]
assert np.isfinite(EXPS[1][2]) and np.isinf(EXPS[2][2])
UNDER = []
for _v in (1e-3, 1e-5, 1e-7, 1e-8):
    UNDER.append((_v, float(np.float16(_v)), float(bf16(np.float32(_v)))))
U16 = [("0" if a == 0 else e2(a, 4)) for _, a, _ in UNDER]
UBF = [e2(b, 4) for _, _, b in UNDER]
assert U16 == ["1.0004e−3", "1.0014e−5", "1.1921e−7", "0"]        # notebook: 1.0004e-03 / 1.0014e-05 / 1.1921e-07 / 0
assert UBF == ["9.9945e−4", "1.0014e−5", "1.0012e−7", "1.0012e−8"]
assert round(UNDER[2][1] / 2 ** -24) == 2 and f"{(UNDER[2][1] - 1e-7) / 1e-7:.0%}" == "19%"
assert f"{UNDER[2][1]:.3g}" == "1.19e-07"

# gradient histogram: the notebook's measured fp16 fates of one toy-MiniMind backward pass
#   S = 2^0: 3.881% -> 0, 50.232% subnormal; 2^8: 35.419% subnormal; 2^16: 0.140% subnormal;
#   2^24: 6.038% inf; 2^32: 50.533% inf.
# The bars are a 3-part log-normal sample fitted to those fractions (main peak 2^-11, rare-token peak 2^-23).
_rng = np.random.default_rng(0)
_N = 200000
_w3 = 0.1463 / 100
_w1 = 1 / (1 + math.exp(-0.069)) * (1 - _w3)
_n1, _n3 = int(round(_N * _w1)), int(round(_N * _w3))
LG = np.concatenate([_rng.normal(-10.9658, 2.4907, _n1), _rng.normal(-22.9099, 1.4695, _N - _n1 - _n3),
                     _rng.normal(-31.7904, 1.0429, _n3)])
G = 2.0 ** LG


def fates(log2S):
    with np.errstate(over="ignore"):
        h = (G * 2.0 ** log2S).astype(np.float16)
    zero = float((h == 0).mean())
    sub = float(((h != 0) & (np.abs(h) < 2.0 ** -14)).mean())
    inf = float(np.isinf(h).mean())
    return zero, sub, 1 - zero - sub - inf, inf


def pc(x):
    return f"{100 * x:.1f}%"


FATE = {s: fates(s) for s in (0, 8, 16, 24, 32)}
assert [pc(v) for v in FATE[0][:2]] == ["3.9%", "50.2%"] and pc(FATE[0][3]) == "0.0%"
assert pc(FATE[8][1]) == "35.4%" and pc(FATE[16][0]) == "0.0%" and pc(FATE[16][1]) == "0.1%" and pc(FATE[16][3]) == "0.0%"
assert pc(FATE[24][3]) == "6.0%" and pc(FATE[32][3]) == "50.5%"

# ---- section 3: one gradient through loss scaling, dynamic scaler
S16 = 65536.0
G1 = 1e-8
assert float(np.float16(G1)) == 0.0
G1S = G1 * S16
G1S16 = float(np.float16(G1S))
assert e2(G1S, 4) == "6.5536e−4" and G1S16 >= 2 ** -14 and e2(G1S16, 4) == "6.5517e−4" and e2(G1S, 2) == "6.55e−4"
G1BACK = float(np.float32(G1S16) / np.float32(S16))
assert e2(G1BACK, 3) == "9.997e−9" and f"{abs(G1BACK - G1) / G1:.2%}" == "0.03%"
BIG = 1.5
assert BIG * S16 == 98304 and np.isinf(h16(BIG * S16)) and float(np.float16(BIG * S16 / 2)) == 49152
# notebook: hand-written scaler == torch GradScaler, init 1024, growth_interval 3, inf injected at steps 4 and 5
SC_USED, SC_AFTER, SKIP = [], [], []
_s, _good = 1024.0, 0
for _i in range(12):
    SC_USED.append(_s)
    _bad = _i in (4, 5)
    SKIP.append(_bad)
    if _bad:
        _s *= 0.5; _good = 0
    else:
        _good += 1
        if _good == 3:
            _s *= 2; _good = 0
    SC_AFTER.append(_s)
assert SC_AFTER == [1024, 1024, 2048, 2048, 1024, 512, 512, 512, 1024, 1024, 1024, 2048]   # notebook print-out
assert SC_USED == [1024, 1024, 1024, 2048, 2048, 1024, 512, 512, 512, 1024, 1024, 1024]
assert [int(not k) for k in SKIP] == [1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1]                   # notebook: 是否更新
assert e2(float(bf16(np.float32(1e-8))), 4) == "1.0012e−8"

# ---- section 4: rounding near 1, 1000 small updates, pure-bf16 model
assert float(np.float16(1) + np.float16(1e-3)) == 1.0009765625                 # notebook 1.000977
assert float(bf16(np.float32(1) + bf16(np.float32(1e-3)))) == 1.0
ADD4 = float(bf16(np.float32(1) + bf16(np.float32(4e-3))))
assert ADD4 == 1.0078125 and f"{(ADD4 - 1 - 4e-3) / 4e-3:.0%}" == "95%"
assert f"{2 ** -7:.4f}" == "0.0078" and f"{2 ** -8:.4f}" == "0.0039"
W32, WBF, W16, MASTER = [1.0], [1.0], [1.0], [1.0]
_w32 = np.float32(1); _wbf = bf16(np.float32(1)); _w16 = np.float16(1)
for _ in range(1000):
    _w32 = np.float32(_w32 + np.float32(1e-4))
    _wbf = bf16(np.float32(_wbf) + np.float32(1e-4))
    _w16 = np.float16(np.float32(_w16) + np.float32(1e-4))
    W32.append(float(_w32)); WBF.append(float(_wbf)); W16.append(float(_w16)); MASTER.append(float(bf16(_w32)))
assert f"{W32[-1]:.5f}" == "1.10002" and WBF[-1] == 1.0 and W16[-1] == 1.0 and f"{MASTER[-1]:.5f}" == "1.10156"
assert MASTER[-1] == 1.1015625 and abs(MASTER[-1] - 1.1) < 2 ** -8                 # nearest bf16 to 1.1
assert 1e-4 < 2 ** -11 and f"{2 ** -11:.5f}" == "0.00049"
# notebook (training-craft 09, 5.2): share of parameters that change after one AdamW step, pure bf16 params
LR_TAB = [("1e−6", 0, 2), ("1e−5", 0, 16), ("1e−4", 0, 88), ("1e−3", 0, 100), ("1e−2", 100, 100)]
for _lr, _gain, _ in LR_TAB:                       # the RMSNorm-gain column follows from bf16 rounding of 1 ± lr
    _l = float(_lr.replace("−", "-"))
    _moved = bf16(np.float32(1 + _l)) != 1 and bf16(np.float32(1 - _l)) != 1
    assert bool(_moved) == (_gain == 100)
assert float(np.float16(1e-4 * 1e-4)) == 0.0 and float(bf16(np.float32(1e-8))) > 0

# ---- section 5: accumulation precision, reductions in fp16
_v = bf16(np.float32(1e-3)); _acc = np.float32(0)
for _ in range(10000):
    _acc = bf16(np.float32(_acc) + _v)
ACC_BF = float(_acc)
ACC_32 = float(np.full(10000, _v, dtype=np.float32).sum())
assert ACC_BF == 0.5 and f"{ACC_32:.4f}" == "9.9945"                       # notebook: 0.5000 / 9.9945
assert 2 ** -8 / 2 > 1e-3 > 2 ** -9 / 2
assert 4096 * 4 ** 2 == 65536 and np.isinf(h16(65536.0))
P20 = math.exp(-20)
assert e2(P20) == "2.1e−9" and float(np.float16(P20)) == 0.0

# ---- section 6: memory bookkeeping (notebook 1.1, 1.2)
GIB = 1024 ** 3
P7 = 7e9
MEM7 = [2 * P7 / GIB, 2 * P7 / GIB, 4 * P7 / GIB, 8 * P7 / GIB]
assert [f"{v:.1f}" for v in MEM7] == ["13.0", "13.0", "26.1", "52.2"] and f"{sum(MEM7):.1f}" == "104.3"
assert f"{16 * P7 / 1e9:.0f}" == "112"
N_MINI = 63912192
assert f"{N_MINI * 4 / 2 ** 20:.1f}" == "243.8" and 4 + 4 + 4 + 4 == 16 and 2 + 2 + 4 + 4 + 4 == 16
_s, _b, _h, _a = 2048, 1, 4096, 32
A34 = 34 * _s * _b * _h / GIB
A5 = 5 * _a * _s * _s * _b / GIB
assert f"{A34:.2f}" == "0.27" and A5 == 0.625 and f"{A34 + A5:.2f}" == "0.89"
assert f"{32 * (A34 + A5):.1f}" == "28.5" and f"{32 * A34:.1f}" == "8.5" and 32 * 2 * _s * _b * _h / GIB == 0.5

# ---- section 7: gradient accumulation and checkpointing (notebook 1.5, 1.6)
NTOK = [248, 25, 111, 125]
NSUM = sum(NTOK)
assert NSUM == 509 and 4 * 25 == 100 and f"{NSUM / 100:.1f}" == "5.1"
ACC_ERR, ACC_NR, ACC_OK = "35%", "0.69", "7.8e−8"                          # notebook: 3.53e-01, 0.6876, 7.80e-08
assert f"{0.353:.0%}" == ACC_ERR and f"{0.6876:.2f}" == ACC_NR
CK_OFF, CK_ON = 144.8, 33.5
CK_SWEEP = [144.8, 130.9, 117.0, 103.1, 89.2, 75.3, 61.5, 47.6, 33.5]          # notebook sweep k = 0..8
assert CK_SWEEP[0] == CK_OFF and CK_SWEEP[-1] == CK_ON
assert f"{(CK_OFF - CK_ON) / 8:.1f}" == "13.9"
assert all(abs((CK_SWEEP[i] - CK_SWEEP[i + 1]) - 13.9) < 0.25 for i in range(8))   # display rounding
CALLS = [8 + k for k in range(9)]
assert CALLS[-1] == 16 and f"{(3 * 8 + 8) / (3 * 8) - 1:.0%}" == "33%"
CK_T = "1.26"                                                                    # notebook: 前向+反向 ×1.26

# ---- section 8: NaN (training-craft 09)
assert f"{1 / 8:.1%}" == "12.5%"
NAN_UP, NAN_IN, NAN_W = "2.5e38", "3.66", "1.2e37"                             # notebook: 2.53e+38, 3.66, 1.19e+37
assert e2(2.53e38) == "2.5e38" and e2(1.19e37) == "1.2e37"
NAN_OK = "1.362"
SC_HEALTHY = (9, 100)
SC_BAD = (99, 100)


# =====================================================================================
# drawing helpers
# =====================================================================================
def tint(c, a=0.3):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), a)


BITC = {"s": SC, "e": KC, "m": QC}


def strip(kind, cw=0.28, ch=0.46, gap=0.025, size=20):
    bits = BITS[kind]
    ne = NE[kind]
    g = VGroup()
    for i, b in enumerate(bits):
        part = "s" if i == 0 else ("e" if i <= ne else "m")
        c = BITC[part]
        r = RoundedRectangle(corner_radius=0.04, width=cw, height=ch, stroke_color=c, stroke_width=1.4,
                             fill_color=tint(c, 0.32), fill_opacity=1)
        g.add(VGroup(r, M(b, size, INK).move_to(r)))
    g.arrange(RIGHT, buff=gap)
    return g


def callout(kind, text, y=-1.98, size=25):
    col = {"面试": QC, "常见误解": RED}[kind]
    lab = T(kind, 24, BG, weight=BOLD)
    tag = VGroup(RoundedRectangle(corner_radius=0.1, width=lab.width + 0.4, height=0.5, fill_color=col, fill_opacity=1,
                                  stroke_width=0), lab)
    lab.move_to(tag[0])
    txt = T(text, size, INK)
    lim = 12.2 - tag.width - 0.9
    if txt.width > lim:
        txt.scale_to_fit_width(lim)
        assert size * lim / T(text, size, INK).width >= 22.5, ("callout text too small", text)
    row = VGroup(tag, txt).arrange(RIGHT, buff=0.3)
    bg = RoundedRectangle(corner_radius=0.14, width=row.width + 0.6, height=0.78, fill_color=PANEL, fill_opacity=0.96,
                          stroke_color=col, stroke_width=2)
    row.move_to(bg)
    return VGroup(bg, row).move_to([0, y, 0])


def rbox(w, h, color, fo=0.14, sw=2):
    return RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=sw,
                            fill_color=color, fill_opacity=fo)


def fit(m, w):
    if m.width > w:
        k = w / m.width
        fs = [t.font_size for t in m.get_family() if isinstance(t, Text)]
        if fs and min(fs) * k < 21.9:
            print(f"SMALLTEXT {min(fs) * k:.1f}: {[t.text for t in m.get_family() if isinstance(t, Text)][:2]}",
                  file=sys.stderr)
        m.scale_to_fit_width(w)
    return m


# histogram geometry (log2 axis)
VMIN, VMAX = -37, 23
HX0, HX1 = -6.2, 6.2
HU = (HX1 - HX0) / (VMAX - VMIN)
HBASE = -1.35
HTOP = 1.75
HBIN = np.arange(-37, 0)
HCOUNT = np.histogram(LG, bins=np.arange(-37, 1))[0]
HSCALE = (HTOP - HBASE) / HCOUNT.max()


def hx(v):
    return HX0 + (v - VMIN) * HU


def fate_col(v):
    if v < -25: return RED
    if v < -14: return OC
    if v < 16: return VC
    return PURPLE


def hist(log2S):
    bars = VGroup()
    for left, c in zip(HBIN, HCOUNT):
        v = left + log2S
        h = max(c * HSCALE, 0.001)
        r = Rectangle(width=HU * 0.86, height=h, stroke_width=0, fill_color=fate_col(v + 0.5),
                      fill_opacity=0.9 if c > 0 else 0)
        r.move_to([hx(v + 0.5), HBASE + h / 2, 0])
        bars.add(r)
    return bars


def legend(fr):
    names = [("变成 0", RED), ("次正规", OC), ("正常", VC), ("inf", PURPLE)]
    items = VGroup()
    for (nm, c), v in zip(names, fr):
        sq = Square(0.24, stroke_width=0, fill_color=c, fill_opacity=0.9)
        items.add(VGroup(sq, T(nm, 22, c), M(pc(v), 22, INK)).arrange(RIGHT, buff=0.14))
    items.arrange(RIGHT, buff=0.55).move_to([0.6, 2.72, 0])
    return items


def hist_frame():
    axis = Line([HX0 - 0.1, HBASE, 0], [HX1 + 0.1, HBASE, 0], color=INK2, stroke_width=2)
    ticks = VGroup()
    for v in range(-32, 23, 8):
        ticks.add(Line([hx(v), HBASE, 0], [hx(v), HBASE - 0.08, 0], color=INK2, stroke_width=2))
        ticks.add(M(mi(str(v)), 20, INK).move_to([hx(v), HBASE - 0.3, 0]))
    xl = T("log₂ |梯度 × S|", 22, INK).move_to([HX1 - 1.1, HBASE - 0.72, 0])
    marks = VGroup()
    for v, txt, c, side in [(-25, "此线以左 → 0", RED, LEFT), (-14, "最小正规 2⁻¹⁴", OC, RIGHT),
                            (np.log2(FP16_MAX), "上限 65504", PURPLE, LEFT)]:
        ln = DashedLine([hx(v), HBASE, 0], [hx(v), 2.05, 0], color=c, dash_length=0.08, stroke_width=2.5)
        t = T(txt, 22, c)
        if side is LEFT:
            t.move_to([hx(v) - 0.1 - t.width / 2, 2.2, 0])
        else:
            t.move_to([hx(v) + 0.1 + t.width / 2, 2.2, 0])
        marks.add(VGroup(ln, t))
    return VGroup(axis, ticks, xl, marks)


def table(heads, rows, xs, y0, dy, size=24, hsize=22, hcolors=None, colors=None, mono_cols=None):
    """heads: list of str; rows: list of tuples of str. Returns (header group, rule, list of row groups)."""
    hcolors = hcolors or [INK] * len(heads)
    H = VGroup(*[T(h, hsize, c, weight=BOLD).move_to([x, y0, 0]) for h, c, x in zip(heads, hcolors, xs)])
    rule = Line([min(xs) - 1.2, y0 - 0.3, 0], [max(xs) + 1.4, y0 - 0.3, 0], color=LINE, stroke_width=2)
    R = []
    for i, r in enumerate(rows):
        g = VGroup()
        for j, v in enumerate(r):
            col = colors[i][j] if colors else INK
            mk = M if (mono_cols is None or j in mono_cols) else T
            g.add(mk(v, size, col).move_to([xs[j], y0 - 0.65 - i * dy, 0]))
        R.append(g)
    return H, rule, R


# =====================================================================================
class MixPrecVideo(Explainer):
    VIDEO_NAME = "mixprec"

    def sayq(self, text, first, *rest, extra=0.0):
        """One caption, several animation phases in sequence; total time = max(reading time, animations)."""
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

    def construct(self):
        only = os.environ.get("MIXPREC_ONLY")      # draft helper: MIXPREC_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None or "title" in pick:
            self.title_card("浮点格式、混合精度与 NaN",
                            "fp16 和 bf16 各坏在哪，loss scaling、fp32 主权重各救什么，显存怎么算，NaN 怎么查")
        secs = [self.s_bits, self.s_fp16, self.s_scaling, self.s_master, self.s_autocast,
                self.s_memory, self.s_accum, self.s_nan]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "fp16 范围窄，bf16 精度粗",
            "fp16 要 loss scaling：乘 S、除回、遇 inf 跳步",
            "主权重和 m、v 留 fp32，否则小更新被舍掉",
            "矩阵乘走 16 位，指数、归约、loss 留 fp32",
            "每参数 16 字节；NaN 先守卫，再分因、定位、回滚",
        ])

    # ------------------------------------------------------------------ 1
    def s_bits(self):
        self.section("浮点数怎么存：指数管范围，尾数管精度", "1")
        fm = T("值 = (−1)^符号 × 1.尾数 × 2^(指数 − 偏置)", 28, OC).move_to([0, 2.55, 0])
        x0 = -5.0
        ys = {"fp32": 1.6, "fp16": 0.8, "bf16": 0.0}
        strips, labs, cnts = {}, VGroup(), VGroup()
        for k, y in ys.items():
            s = strip(k)
            s.move_to([x0 + s.width / 2, y, 0])
            strips[k] = s
            labs.add(M(k, 26, INK).next_to(s, LEFT, buff=0.25))
            ne, nm = NE[k], len(BITS[k]) - 1 - NE[k]
            cnts.add(M(f"1+{ne}+{nm}", 24, INK).next_to(s, RIGHT, buff=0.25))
        leg = VGroup()
        for nm, c in [("符号 1 位", SC), ("指数：决定范围", KC), ("尾数：决定精度", QC)]:
            sq = Square(0.26, stroke_width=0, fill_color=c, fill_opacity=0.85)
            leg.add(VGroup(sq, T(nm, 24, c)).arrange(RIGHT, buff=0.18))
        leg.arrange(RIGHT, buff=0.7).move_to([0, -0.95, 0])
        self.sayq("值 = 符号 × 1.尾数 × 2^指数；三种格式只是位数分法不同。",
                  ([FadeIn(fm, shift=DOWN * 0.15)], 0.6),
                  ([*[FadeIn(strips[k], shift=RIGHT * 0.2) for k in ys], FadeIn(labs), FadeIn(cnts), FadeIn(leg)], 1.2))

        top = VGroup(*strips["fp32"][:16])
        h1 = SurroundingRectangle(top, color=OC, buff=0.06, stroke_width=3)
        h2 = SurroundingRectangle(strips["bf16"], color=OC, buff=0.06, stroke_width=3)
        same = T("高 16 位，末位舍入", 24, OC).move_to([3.0, 0.4, 0])
        self.sayq("bf16 = fp32 的高 16 位再舍入：指数 8 位不变，尾数砍到 7 位。",
                  ([Create(h1)], 0.6), ([TransformFromCopy(h1, h2), FadeIn(same)], 0.9))
        self.wipe()

        # ---- decode 1/3 by hand
        cols = {"bf16": -3.3, "fp16": 3.3}
        dl = {}
        for k, cx in cols.items():
            d = DEC[k]
            hd = T(f"{k} 存 1/3", 28, INK, weight=BOLD).move_to([cx, 2.6, 0])
            s = strip(k, cw=0.29, ch=0.44, size=20).move_to([cx, 1.95, 0])
            l1 = T(f"指数 {d['eb']} = {d['E']}", 24, KC)
            l2 = M(mi(f"{d['E']} - {BIAS[k]} = {d['p']}  →  2⁻²"), 24, KC)
            l3 = T(f"尾数 {d['mb']} = {d['Mi']}", 24, QC)
            l4 = M(f"1 + {d['Mi']}/{d['den']} = {d['man']:.7f}", 24, QC)
            l5 = M(f"{d['man']:.7f} × 2⁻² = {d['val']:.8f}", 24, OC)
            for i, l in enumerate([l1, l2, l3, l4, l5]):
                l.move_to([cx, 1.1 - 0.58 * i, 0])
            dl[k] = dict(hd=hd, s=s, l=[l1, l2, l3, l4, l5])
        sep = DashedLine([0, 2.9, 0], [0, -1.6, 0], color=LINE, stroke_width=2)
        b = dl["bf16"]; f = dl["fp16"]
        eh = SurroundingRectangle(VGroup(*b["s"][1:9]), color=KC, buff=0.04, stroke_width=2.5)
        self.sayq("解码 1/3：bf16 指数位是 125，减偏置 127，得 2⁻²。",
                  ([FadeIn(b["hd"]), FadeIn(b["s"])], 0.7), ([Create(eh), FadeIn(b["l"][0]), FadeIn(b["l"][1])], 0.9),
                  extra=0.2)
        mh = SurroundingRectangle(VGroup(*b["s"][9:]), color=QC, buff=0.04, stroke_width=2.5)
        self.sayq("尾数位是 43，补上隐含的 1：1 + 43/128，乘 2⁻² 得 0.33398。",
                  ([ReplacementTransform(eh, mh), FadeIn(b["l"][2]), FadeIn(b["l"][3])], 0.9),
                  ([FadeIn(b["l"][4], shift=UP * 0.1)], 0.6), extra=0.3)
        eb = T(f"误差 {e2(ERR_BF)}", 26, RED).move_to([-3.3, -2.05, 0])
        ef = T(f"误差 {e2(ERR_16)}，小 8 倍", 26, VC).move_to([3.3, -2.05, 0])
        self.sayq("fp16 指数 5 位、尾数多 3 位：存出 0.33325，误差小 8 倍。",
                  ([FadeOut(mh), Create(sep), FadeIn(f["hd"]), FadeIn(f["s"])], 0.7),
                  ([LaggedStart(*[FadeIn(l) for l in f["l"]], lag_ratio=0.15)], 1.2),
                  ([FadeIn(eb), FadeIn(ef)], 0.5), extra=0.3)
        self.wipe()

        # ---- range / precision table
        fl = M("fp16 最大 = (2 − 2⁻¹⁰) × 2¹⁵ = 65504", 26, KC).move_to([0, 2.55, 0])
        xs = [-5.3, -2.75, 0.1, 3.75]
        H, rule, R = table(["格式", "最大值", "最小正规数", "1 附近的间隔"],
                           TAB1, xs, 1.75, 0.6, size=24,
                           hcolors=[INK, KC, KC, QC],
                           colors=[[INK, INK, INK, INK], [INK, RED, RED, INK], [INK, INK, INK, RED]])
        rng_part = VGroup(*[VGroup(*r[:3]) for r in R])
        prec_part = VGroup(*[r[3] for r in R])
        sub = T("fp16 在 6.1e−5 以下是次正规数：精度递减，最小 2⁻²⁴ ≈ 6.0e−8，再小就是 0", 24, OC).move_to([0, -0.75, 0])
        fit(sub, 12.6)
        self.sayq("范围看指数：fp16 最大 65504，最小正规 6.1e−5，再往下是次正规，6e−8 以下成 0。",
                  ([FadeIn(fl)], 0.6), ([FadeIn(VGroup(*H[:3])), Create(rule), FadeIn(rng_part)], 0.9),
                  ([FadeIn(sub, shift=UP * 0.1)], 0.5))
        self.play_more(Indicate(VGroup(R[1][1], R[1][2]), color=RED, scale_factor=1.1), run_time=0.8)
        self.say("精度看尾数：1 附近 fp16 每格 2⁻¹⁰，bf16 每格 2⁻⁷，粗 8 倍。",
                 FadeIn(H[3]), FadeIn(prec_part))
        self.play_more(Indicate(R[2][3], color=RED, scale_factor=1.12), run_time=0.8)
        mis = callout("常见误解", "bf16 比 fp16 更精确？反了：bf16 精度粗 8 倍，它赢在范围")
        self.say("常见误解：bf16 更精确。反了，它更粗，赢在范围。",
                 FadeOut(sub), FadeIn(mis, shift=UP * 0.2), hold=5.8)
        self.say("面试：指数管范围，尾数管精度。",
                 FadeOut(mis), FadeIn(callout("面试", "指数位 → 范围，尾数位 → 精度；bf16 = fp32 舍入到高 16 位"), shift=UP * 0.2), hold=6.2)

    # ------------------------------------------------------------------ 2
    def s_fp16(self):
        self.section("fp16 的两种死法：上溢成 inf、下溢成 0", "2")
        x0, U = -4.4, 6.9 / 165000
        rows = VGroup()
        line_x = x0 + FP16_MAX * U
        for i, (z, e, h) in enumerate(EXPS):
            y = 2.0 - i * 0.8
            lab = M(f"exp({z})", 24, INK).move_to([x0 - 0.9, y, 0])
            ok = np.isfinite(h)
            bar = Rectangle(width=e * U, height=0.5, stroke_width=0, fill_color=VC if ok else RED, fill_opacity=0.8)
            bar.move_to([x0 + e * U / 2, y, 0])
            val = M(f"{e:,.0f}".replace(",", " ") + ("" if ok else "  → inf"), 24, INK if ok else RED)
            val.move_to([max(bar.get_right()[0], line_x) + 0.2, y, 0], aligned_edge=LEFT)
            rows.add(VGroup(lab, bar, val))
        lim = DashedLine([line_x, 2.55, 0], [line_x, 0.05, 0], color=RED, dash_length=0.1, stroke_width=3)
        limt = T(f"fp16 上限 {FP16_MAX:.0f}", 24, RED).next_to(lim, UP, buff=0.08)
        rule1 = M(f"z > ln 65504 ≈ {LN_MAX:.2f}  ⇒  exp(z) = inf", 28, OC).move_to([0, -0.4, 0])
        self.sayq("上溢：exp(12) = 162755，超过 65504，存成 inf。",
                  ([Create(lim), FadeIn(limt), *[FadeIn(r[0]) for r in rows], *[GrowFromEdge(r[1], LEFT) for r in rows]], 1.2),
                  ([*[FadeIn(r[2]) for r in rows]], 0.6))
        rule2 = T("fp32 / bf16 要到 z ≈ 88.7 才溢出", 26, INK).move_to([0, -1.05, 0])
        self.say(f"门槛是 ln 65504 ≈ {LN_MAX:.2f}；fp32、bf16 要到 88.7。",
                 FadeIn(rule1), FadeIn(rule2))
        rule3 = T("inf / inf = NaN；先减行最大值，最大的 exp 就是 1", 26, RED).move_to([0, -1.75, 0])
        self.say("inf / inf = NaN。所以 softmax 先减行最大值，最大项变 1。",
                 FadeIn(rule3, shift=UP * 0.1))
        self.wipe()

        xs = [-3.6, 0.0, 3.6]
        H, rule, R = table(["真实值", "存成 fp16", "存成 bf16"],
                           [(e2(v, 0), a, b_) for (v, _, _), a, b_ in zip(UNDER, U16, UBF)],
                           xs, 2.5, 0.62, size=26, hsize=24, hcolors=[INK, KC, VC],
                           colors=[[INK, INK, INK], [INK, INK, INK], [INK, OC, INK], [INK, RED, INK]])
        self.say("下溢：1e−3、1e−5 存成 fp16 还行，1e−7 成了 1.19e−7。",
                 FadeIn(VGroup(H[0], H[1])), Create(rule), *[FadeIn(VGroup(r[0], r[1])) for r in R], run_time=1.2)
        grid = VGroup()
        gy = -1.25
        gx0, step = -5.6, 1.45
        for i in range(6):
            grid.add(Line([gx0 + i * step, gy - 0.16, 0], [gx0 + i * step, gy + 0.16, 0], color=OC, stroke_width=3))
        gl = Line([gx0 - 0.2, gy, 0], [gx0 + 5 * step + 0.3, gy, 0], color=INK2, stroke_width=2)
        gt = VGroup(M("0", 22, INK).move_to([gx0, gy - 0.42, 0]), M("6e−8", 22, INK).move_to([gx0 + step, gy - 0.42, 0]),
                    M("1.19e−7", 22, OC).move_to([gx0 + 2 * step, gy - 0.42, 0]))
        d7 = Dot([gx0 + step * (1e-7 / 2 ** -24), gy, 0], radius=0.09, color=OC)
        d8 = Dot([gx0 + step * (1e-8 / 2 ** -24), gy, 0], radius=0.09, color=RED)
        gs = T("次正规区每格固定 6e−8", 24, OC)
        gs.move_to([gx0 + 5 * step + 0.55 + gs.width / 2, gy, 0])
        self.say("6.1e−5 以下每格 6e−8：1e−7 只能凑 2 格，误差 19%；1e−8 成 0。",
                 Create(gl), FadeIn(grid), FadeIn(gt), FadeIn(d7), FadeIn(d8), FadeIn(gs), run_time=1.3)
        self.play_more(Indicate(VGroup(R[2][1], R[3][1]), color=RED, scale_factor=1.12), run_time=0.8)
        self.say("bf16 指数 8 位，这几个都存得下。",
                 FadeIn(H[2]), *[FadeIn(r[2]) for r in R])
        self.wipe()

        hframe = hist_frame()
        hs = hist(0)
        slab = T("S = 1", 30, OC).move_to([-5.2, 1.2, 0])
        self.say("一次反向的真实梯度：主峰 2⁻¹¹，还有一座峰在 2⁻²³。",
                 FadeIn(hframe), LaggedStart(*[GrowFromEdge(b_, DOWN) for b_ in hs], lag_ratio=0.02),
                 FadeIn(slab), run_time=1.6, extra=0.2)
        leg = legend(FATE[0])
        self.say(f"直接存 fp16：{pc(FATE[0][0])} 变 0，{pc(FATE[0][1])} 掉进次正规区。",
                 FadeIn(leg))
        self.play_more(Indicate(VGroup(*[b_ for b_, l in zip(hs, HBIN) if l < -14]), color=OC, scale_factor=1.05),
                       run_time=0.8)
        self.play_more(FadeOut(hframe[2]), VGroup(hframe[:2], hframe[3], hs, slab, leg).animate.shift(UP * 0.25),
                       run_time=0.5)
        self.say("面试：fp16 的病在范围，两头都会溢出。",
                 FadeIn(callout("面试", "fp16 范围只有 6e−8 到 65504：exp 过 11.09 溢出，小梯度下溢成 0", y=-2.12),
                        shift=UP * 0.2), hold=6.2)

    # ------------------------------------------------------------------ 3
    def s_scaling(self):
        self.section("loss scaling：把梯度整体搬进 fp16 的范围", "3")
        frame = hist_frame()
        hs = hist(0)
        slab = T("S = 1", 30, OC).move_to([-5.2, 1.2, 0])
        leg = legend(FATE[0])
        self.play(FadeIn(frame), FadeIn(hs), FadeIn(slab), FadeIn(leg), run_time=0.6)
        h16_ = hist(16)
        s16 = T("S = 2¹⁶", 30, OC).move_to([-5.0, 1.2, 0])
        sht = VGroup(T("每个梯度 × S", 24, OC), T("整体右移 16 格", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        sht.move_to([-6.45 + sht.width / 2, 0.35, 0])
        sh = Arrow([sht.get_left()[0], -0.35, 0], [sht.get_right()[0], -0.35, 0], color=OC, buff=0, stroke_width=4,
                   max_tip_length_to_length_ratio=0.2)
        self.sayq("loss 先乘 S：链式法则让每个梯度都乘 S，直方图整体右移。",
                  ([Transform(hs, h16_), Transform(slab, s16), Transform(leg, legend(FATE[16]))], 2.0),
                  ([GrowArrow(sh), FadeIn(sht)], 0.6))
        h24 = hist(24)
        s24 = T("S = 2²⁴", 30, OC).move_to([-5.0, 1.2, 0])
        self.say(f"S = 2¹⁶：0 没了，次正规只剩 0.1%；S = 2²⁴：{pc(FATE[24][3])} 成了 inf。",
                 FadeOut(sh), FadeOut(sht), Transform(hs, h24), Transform(slab, s24), Transform(leg, legend(FATE[24])),
                 run_time=1.6, extra=0.3)
        self.wipe()

        # ---- one gradient walked through
        ys = [2.45, 1.35, 0.25]
        bw = 12.2
        b0 = VGroup(rbox(bw, 0.8, RED, 0.1), T("真实梯度 g = 1.0e−8   →   直接存 fp16 = 0，这份更新丢了", 26, INK)).move_to([0, ys[0], 0])
        b1 = VGroup(rbox(bw, 0.8, OC, 0.12),
                    M(f"g × S = 1e−8 × 65536 = {e2(G1S, 4)}  →  fp16 存成 {e2(G1S16, 4)}", 24, INK)).move_to([0, ys[1], 0])
        b2 = VGroup(rbox(bw, 0.8, VC, 0.12),
                    T(f"step 前在 fp32 里除回 S：{e2(G1S16, 4)} ÷ 65536 = {e2(G1BACK, 3)}，误差 0.03%", 26, INK)).move_to([0, ys[2], 0])
        for bb in (b0, b1, b2):
            fit(bb[1], bw - 0.4)
            bb[1].move_to(bb[0])
        a01 = arrow(b0.get_bottom(), b1.get_top(), color=INK2, buff=0.04)
        a12 = arrow(b1.get_bottom(), b2.get_top(), color=INK2, buff=0.04)
        self.say("跟一个梯度走一遍：g = 1e−8，直接存 fp16 是 0。",
                 FadeIn(b0, shift=DOWN * 0.15))
        self.say("先乘 65536：6.55e−4 落进正规区，存成 6.5517e−4。",
                 GrowArrow(a01), FadeIn(b1, shift=DOWN * 0.15), extra=0.2)
        self.say("step 前在 fp32 里除回 S：9.997e−9，只差 0.03%。",
                 GrowArrow(a12), FadeIn(b2, shift=DOWN * 0.15), extra=0.2)
        mis = callout("常见误解", "loss scaling 放大了学习率？step 前已除回 S，更新量和不缩放时一样", y=-1.4)
        self.say("常见误解：loss scaling 放大了学习率。除回 S 后更新一样。",
                 FadeIn(mis, shift=UP * 0.2), hold=5.8)
        self.wipe()

        order = [("scaler.scale(loss).backward()", "梯度带着 × S", OC),
                 ("scaler.unscale_(opt)", "除回 S，查 inf / NaN", VC),
                 ("clip_grad_norm_(params, 1.0)", "裁剪看的是真实梯度", QC),
                 ("scaler.step(opt); scaler.update()", "有 inf 就不 step，再调 S", SC)]
        og = VGroup()
        for i, (code, note, c) in enumerate(order):
            row = VGroup(M(code, 24, c), T(note, 24, INK))
            row[0].move_to([-5.9, 2.35 - 0.78 * i, 0], aligned_edge=LEFT)
            row[1].move_to([2.0, 2.35 - 0.78 * i, 0], aligned_edge=LEFT)
            og.add(row)
        mark = SurroundingRectangle(VGroup(og[1], og[2]), color=OC, buff=0.12, stroke_width=3)
        self.sayq("顺序：先 unscale 再裁剪，否则 clip 看的是 S 倍的范数。",
                  ([LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in og], lag_ratio=0.2)], 1.4),
                  ([Create(mark)], 0.5))
        self.wipe()

        # ---- dynamic scaler
        r1 = T("梯度出现 inf / NaN → 跳过这一步，S × 0.5", 26, RED)
        r2 = T("连续 N 步正常 → S × 2", 26, VC)
        rules = VGroup(r1, r2).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([0, 2.45, 0])
        ex1 = M("1.5 × 65536 = 98304 > 65504  →  inf：跳过，S → 32768", 26, RED).move_to([0, 0.9, 0])
        ex2 = M("1.5 × 32768 = 49152  →  存得下，正常更新", 26, VC).move_to([0, 0.2, 0])
        self.sayq("S 动态调：梯度 1.5 乘 65536 超上限，跳过这步、S 减半。",
                  ([FadeIn(rules)], 0.7), ([FadeIn(ex1, shift=UP * 0.1)], 0.6), ([FadeIn(ex2, shift=UP * 0.1)], 0.6),
                  extra=0.4)
        self.play_more(FadeOut(VGroup(ex1, ex2)), rules.animate.scale(0.92).move_to([0, 2.55, 0]), run_time=0.5)
        xs = [-4.6 + i * 0.85 for i in range(12)]

        def yy(s):
            return -0.75 + (np.log2(s) - 9) * 1.1
        ylabs = VGroup(*[M(str(s), 22, INK).move_to([-5.75, yy(s), 0]) for s in (512, 1024, 2048)])
        grid = VGroup(*[DashedLine([-5.1, yy(s), 0], [5.4, yy(s), 0], color=LINE, dash_length=0.08, stroke_width=1.5)
                        for s in (512, 1024, 2048)])
        xax = VGroup(*[M(str(i), 20, INK).move_to([xs[i], -1.35, 0]) for i in range(12)])
        xn = T("步", 22, INK).move_to([5.75, -1.35, 0])
        segs, dots, marks = VGroup(), VGroup(), VGroup()
        for i, s in enumerate(SC_USED):
            dots.add(Dot([xs[i], yy(s), 0], radius=0.09, color=RED if SKIP[i] else VC))
            if i:
                segs.add(Line([xs[i - 1], yy(SC_USED[i - 1]), 0], [xs[i], yy(SC_USED[i - 1]), 0], color=OC, stroke_width=3))
                if SC_USED[i] != SC_USED[i - 1]:
                    segs.add(Line([xs[i], yy(SC_USED[i - 1]), 0], [xs[i], yy(s), 0], color=OC, stroke_width=3))
            if SKIP[i]:
                came_down = i and SC_USED[i - 1] != s
                marks.add(T("跳过", 22, RED).next_to(dots[-1], DOWN if came_down else UP, buff=0.14))
        self.sayq("实测轨迹：N = 3；第 4 和第 5 步有 inf，跳过，S 降到 512。",
                  ([FadeIn(ylabs), FadeIn(grid), FadeIn(xax), FadeIn(xn)], 0.6),
                  ([Create(segs), LaggedStart(*[FadeIn(d, scale=0.5) for d in dots], lag_ratio=0.1)], 1.8),
                  ([FadeIn(marks)], 0.4), ([Indicate(VGroup(dots[4], dots[5]), color=RED, scale_factor=1.6)], 0.8),
                  extra=0.3)
        self.wipe()
        b1_ = T("1e−8 存成 bf16 = 1.0012e−8，最小正规数 1.2e−38", 28, VC).move_to([0, 1.6, 0])
        b2_ = T("梯度落不进下溢区 → 不用乘 S；它的毛病是精度，下一节讲", 26, INK).move_to([0, 0.8, 0])
        self.say("bf16 呢？1e−8 存成 1.0012e−8，掉不进下溢区，不用乘 S。",
                 FadeIn(b1_), FadeIn(b2_))
        self.say("面试：fp16 乘 S、除回、遇 inf 跳步减半。",
                 FadeIn(callout("面试", "fp16：乘 S 防下溢 → unscale → 有 inf 跳步、S 减半；bf16 一般不需要"), shift=UP * 0.2), hold=6.2)

    # ------------------------------------------------------------------ 4
    def s_master(self):
        self.section("fp32 主权重：小更新在 16 位里会被吞掉", "4")
        A, B = 0.9925, 1.0185
        NX0, NX1 = -5.4, 5.8

        def nx(v):
            return NX0 + (v - A) / (B - A) * (NX1 - NX0)

        def numline(y, step_lo, step_hi, c):
            ln = Line([NX0, y, 0], [NX1, y, 0], color=INK2, stroke_width=2)
            tks = VGroup()
            v = 1.0
            while v > A:
                tks.add(Line([nx(v), y - 0.13, 0], [nx(v), y + 0.13, 0], color=c, stroke_width=2.5)); v -= step_lo
            v = 1.0 + step_hi
            while v < B:
                tks.add(Line([nx(v), y - 0.13, 0], [nx(v), y + 0.13, 0], color=c, stroke_width=2.5)); v += step_hi
            return VGroup(ln, tks)
        y16, yb = 2.0, 0.15
        n16 = numline(y16, 2 ** -11, 2 ** -10, KC)
        nb = numline(yb, 2 ** -8, 2 ** -7, VC)
        l16 = M("fp16", 24, KC).move_to([-6.15, y16, 0])
        lb = M("bf16", 24, VC).move_to([-6.15, yb, 0])
        one16 = M("1", 22, INK).move_to([nx(1.0), y16 + 0.42, 0])
        btk = VGroup(*[M(s, 20, INK).move_to([nx(v), yb + 0.42, 0])
                       for v, s in [(1 - 2 ** -8, "0.9961"), (1.0, "1"), (1 + 2 ** -7, "1.0078"), (1 + 2 ** -6, "1.0156")]])
        assert f"{1 - 2 ** -8:.4f}" == "0.9961" and f"{1 + 2 ** -7:.4f}" == "1.0078" and f"{1 + 2 ** -6:.4f}" == "1.0156"
        gap16 = M("每格 2⁻¹⁰ ≈ 0.00098", 22, KC).move_to([3.5, y16 + 0.45, 0])
        half = Rectangle(width=nx(1 + 2 ** -8) - nx(1.0), height=0.34, stroke_width=0, fill_color=RED, fill_opacity=0.35)
        half.move_to([(nx(1.0) + nx(1 + 2 ** -8)) / 2, yb, 0])
        halft = T("半格 0.0039 以内 → 舍回 1", 22, RED).move_to([nx(1.0) + 1.9, yb - 0.5, 0])
        self.sayq("bf16 在 1 往上每格 0.0078；加法舍入到最近格点。",
                  ([FadeIn(n16), FadeIn(nb), FadeIn(l16), FadeIn(lb), FadeIn(one16), FadeIn(btk), FadeIn(gap16)], 1.2),
                  ([FadeIn(half), FadeIn(halft)], 0.6), extra=0.2)
        p = 1.001
        d16 = Dot([nx(p), y16, 0], radius=0.09, color=OC)
        db = Dot([nx(p), yb, 0], radius=0.09, color=RED)
        r16 = M("1 + 0.001 → 1.000977", 24, OC).move_to([nx(p) + 0.25, y16 - 0.55, 0], aligned_edge=LEFT)
        rb = M("1 + 0.001 → 1.0", 24, RED).move_to([-5.4, -0.95, 0], aligned_edge=LEFT)
        snap = Arrow([nx(p), yb - 0.25, 0], [nx(1.0), yb - 0.25, 0], color=RED, buff=0, stroke_width=3,
                     max_tip_length_to_length_ratio=0.5, tip_length=0.14)
        self.say("1 + 0.001：fp16 得 1.000977；bf16 舍回 1，更新没了。",
                 FadeOut(halft), FadeIn(d16), FadeIn(db), FadeIn(r16), FadeIn(rb), GrowArrow(snap), run_time=1.2)
        p4 = 1.004
        d4 = Dot([nx(p4), yb, 0], radius=0.09, color=OC)
        up = Arrow([nx(p4), yb - 0.25, 0], [nx(1 + 2 ** -7), yb - 0.25, 0], color=OC, buff=0, stroke_width=3,
                   max_tip_length_to_length_ratio=0.5, tip_length=0.14)
        r4 = M("1 + 0.004 → 1.0078125，多加了 95%", 24, OC).move_to([-0.6, -0.95, 0], aligned_edge=LEFT)
        self.say("1 + 0.004 过了半格：跳到 1.0078，多加了 95%。",
                 FadeIn(d4), GrowArrow(up), FadeIn(r4))
        self.wipe()

        CX0, CX1 = -5.0, 2.6

        def cx(s):
            return CX0 + s / 1000 * (CX1 - CX0)

        def cy(v):
            return -1.4 + (v - 1.0) / 0.11 * 3.7
        frame = VGroup(Line([CX0, cy(1.0), 0], [CX1 + 0.1, cy(1.0), 0], color=INK2, stroke_width=2),
                       Line([CX0, cy(1.0), 0], [CX0, cy(1.11), 0], color=INK2, stroke_width=2))
        yt = VGroup(*[M(f"{v:.2f}", 20, INK).move_to([CX0 - 0.5, cy(v), 0]) for v in (1.0, 1.05, 1.10)])
        xt = VGroup(*[M(str(s), 20, INK).move_to([cx(s), cy(1.0) - 0.3, 0]) for s in (0, 500, 1000)])
        xn = T("更新步数（每步 +1e−4）", 22, INK).move_to([-1.2, cy(1.0) - 0.75, 0])
        steps = np.arange(0, 1001, 5)

        def curve(vals, c, sw=4):
            m = VMobject().set_points_as_corners([[cx(s), cy(vals[s]), 0] for s in steps])
            return m.set_stroke(c, sw)
        c32, cbf, cms = curve(W32, VC, 5), curve(WBF, RED), curve(MASTER, OC, 3.5)
        t32 = M(f"fp32  {W32[-1]:.5f}", 24, VC).move_to([CX1 + 0.25, cy(W32[-1]) - 0.35, 0], aligned_edge=LEFT)
        tbf = T(f"16 位直接加  {WBF[-1]:.5f}", 24, RED).move_to([CX1 + 0.25, cy(1.0) + 0.3, 0], aligned_edge=LEFT)
        fit(tbf, 6.6 - CX1 - 0.3)
        tms = VGroup(T("fp32 主权重 → 转 bf16", 24, OC), M(f"{MASTER[-1]:.5f}", 24, OC)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.08).move_to([CX1 + 0.25, cy(MASTER[-1]) + 0.62, 0], aligned_edge=LEFT)
        self.sayq("每步加 1e−4，共 1000 步：fp32 走到 1.10002。",
                  ([FadeIn(frame), FadeIn(yt), FadeIn(xt), FadeIn(xn)], 0.6), ([Create(c32)], 1.4), ([FadeIn(t32)], 0.4))
        self.sayq("bf16、fp16 直接加：一直是 1，1e−4 不到半格。",
                  ([Create(cbf)], 1.0), ([FadeIn(tbf)], 0.4))
        mis = callout("常见误解", "fp16 尾数多，就不用主权重？1e−4 照样被舍掉，一步都没动", y=-2.0)
        self.say("常见误解：fp16 尾数多就不用主权重。它也一步没动。", FadeOut(xt), FadeOut(xn),
                 FadeIn(mis, shift=UP * 0.2), hold=5.8)
        self.say("解法：更新加在 fp32 主权重上，再转 bf16：1.10156。",
                 FadeOut(mis), FadeIn(xt), FadeIn(xn), Create(cms), FadeIn(tms), run_time=1.4)
        self.wipe()

        xs = [-3.8, -0.4, 3.4]
        H, rule, R = table(["学习率", "RMSNorm 增益（≈1）", "线性层权重（≈0.02）"],
                           [(lr, f"{g}%", f"{w}%") for lr, g, w in LR_TAB], xs, 2.6, 0.55, size=26, hsize=24,
                           hcolors=[INK, OC, QC],
                           colors=[[INK, RED if g == 0 else VC, RED if w < 50 else VC] for _, g, w in LR_TAB])
        hl = SurroundingRectangle(R[1], color=OC, buff=0.1, stroke_width=3)
        self.sayq("真实模型走一步 AdamW：lr = 1e−5 时增益全没动，权重只动 16%。",
                  ([FadeIn(H), Create(rule), LaggedStart(*[FadeIn(r) for r in R], lag_ratio=0.12)], 1.3),
                  ([Create(hl)], 0.5), extra=0.4)
        mv = T("m、v 也留 fp32：g = 1e−4 时 g² = 1e−8，存成 fp16 就是 0", 26, KC).move_to([0, -1.0, 0])
        self.say("v 存 g²：g = 1e−4 时是 1e−8，fp16 存成 0。",
                 FadeIn(mv, shift=UP * 0.1))
        self.say("面试：更新太小，16 位里会被舍掉。",
                 FadeIn(callout("面试", "更新 ≈ 权重的 1e−3 ~ 1e−5，16 位里会被舍掉 → 主权重、m、v 留 fp32", y=-2.0),
                        shift=UP * 0.2), hold=6.2)

    # ------------------------------------------------------------------ 5
    def s_autocast(self):
        self.section("autocast：哪些算子留在 fp32", "5")
        cw, ch = 4.0, 2.4
        specs = [("降到 16 位", VC, ["linear · matmul", "bmm · conv", "SDPA"]),
                 ("强制 fp32", KC, ["softmax · exp · log", "layer_norm · sum", "各种 loss"]),
                 ("其余：按输入提升", QC, ["bf16 + fp32 → fp32", "权重本身一直是 fp32"])]
        cols = VGroup()
        for i, (hd, c, items) in enumerate(specs):
            bx = rbox(cw, ch, c, 0.1).move_to([-4.25 + 4.25 * i, 1.6, 0])
            t = T(hd, 26, c, weight=BOLD).move_to([bx.get_center()[0], 2.45, 0])
            body = VGroup(*[(M(s, 22, INK) if all(ord(ch_) < 0x3000 for ch_ in s) else T(s, 22, INK)) for s in items])
            body.arrange(DOWN, buff=0.22).move_to([bx.get_center()[0], 1.35, 0])
            for b_ in body:
                fit(b_, cw - 0.3)
            cols.add(VGroup(bx, t, body))
        self.say("autocast 不动权重；每个算子进门时查表定精度。",
                 LaggedStart(*[FadeIn(c_, shift=UP * 0.15) for c_ in cols], lag_ratio=0.25), run_time=1.5)
        hl0 = SurroundingRectangle(cols[0], color=VC, buff=0.06, stroke_width=3)
        self.say("矩阵乘降到 16 位：占绝大部分 FLOPs，内部 fp32 累加。",
                 Create(hl0))
        a1 = M("Σ 10000 个 1e−3：bf16 累加器 = 0.5000    fp32 累加器 = 9.9945", 24, INK).move_to([0, -0.2, 0])
        a2 = T("0.5 附近 bf16 每格 2⁻⁸ ≈ 0.0039：再加 0.001 不到半格，加了等于没加", 24, RED).move_to([0, -0.9, 0])
        fit(a1, 12.6); fit(a2, 12.6)
        self.sayq("累加为什么要 fp32：一万个 1e−3，bf16 加到 0.5 后每格 0.0039，再加全被舍掉。",
                  ([FadeIn(a1, shift=UP * 0.1)], 0.8), ([FadeIn(a2, shift=UP * 0.1)], 0.8), extra=0.3)
        hl1 = SurroundingRectangle(cols[1], color=KC, buff=0.06, stroke_width=3)
        self.say("强制 fp32 的，都是指数运算和大归约。",
                 FadeOut(hl0), FadeOut(a1), FadeOut(a2), Create(hl1))
        n1 = M("norm：d = 4096，每个约 4  →  Σx² = 4096 × 16 = 65536 > 65504  →  inf", 24, KC).move_to([0, -0.2, 0])
        n2 = M("loss：p = e⁻²⁰ ≈ 2.1e−9  →  fp16 存成 0  →  log 0 = −∞", 24, KC).move_to([0, -0.9, 0])
        fit(n1, 12.6); fit(n2, 12.6)
        self.say("比如 norm：4096 个约 4 的数，Σx² = 65536，fp16 存不下。",
                 FadeIn(n1, shift=UP * 0.1))
        self.say("交叉熵取 log：p = e⁻²⁰ ≈ 2.1e−9，fp16 里是 0，log 0 = −∞。",
                 FadeIn(n2, shift=UP * 0.1))
        self.say("面试：矩阵乘走 16 位，归约和 loss 留 fp32。",
                 FadeOut(VGroup(n1, n2)),
                 FadeIn(callout("面试", "matmul 走 16 位、内部 fp32 累加；指数、归约、loss 留 fp32",
                                y=-0.8), shift=UP * 0.2), hold=6.2)

    # ------------------------------------------------------------------ 6
    def s_memory(self):
        self.section("训练显存：每参数 16 字节，激活另算", "6")
        parts = [("权重", 2, QC), ("梯度", 2, CYAN), ("fp32 主权重", 4, OC), ("fp32 m", 4, KC), ("fp32 v", 4, SC)]
        U = 0.62
        x0 = -6.2
        segs = VGroup()
        x = x0
        for nm, b, c in parts:
            r = Rectangle(width=b * U, height=0.8, stroke_color=BG, stroke_width=2, fill_color=c, fill_opacity=0.85)
            r.move_to([x + b * U / 2, 2.0, 0])
            lab = T(nm, 22, BG, weight=BOLD).move_to(r.get_center() + UP * 0.15)
            fit(lab, b * U - 0.12)
            num = M(f"{b} B", 22, BG).move_to(r.get_center() + DOWN * 0.18)
            segs.add(VGroup(r, lab, num))
            x += b * U
        tot = M("= 16 B / 参数", 28, INK).next_to(segs, RIGHT, buff=0.3)
        brace16 = Line(segs[0].get_corner(UL) + UP * 0.12, segs[1].get_corner(UR) + UP * 0.12 + LEFT * 0.06, color=QC, stroke_width=3)
        bt16 = T("bf16", 24, QC).next_to(brace16, UP, buff=0.08)
        self.say("混合精度 + AdamW：bf16 权重 2 字节、梯度 2 字节。",
                 FadeIn(segs[0], shift=RIGHT * 0.2), FadeIn(segs[1], shift=RIGHT * 0.2), Create(brace16), FadeIn(bt16))
        brace = Line(segs[2].get_corner(UL) + UP * 0.12 + RIGHT * 0.06, segs[4].get_corner(UR) + UP * 0.12, color=OC, stroke_width=3)
        bt = T("优化器私有 12 B", 24, OC).next_to(brace, UP, buff=0.08)
        self.say("再加 fp32 主权重、m、v 各 4 字节，共 16 字节。",
                 *[FadeIn(s_, shift=RIGHT * 0.2) for s_ in segs[2:]], FadeIn(tot), Create(brace), FadeIn(bt), run_time=1.3)
        names = ["权重", "梯度", "主权重", "m + v"]
        colors = [QC, CYAN, OC, KC]
        bx0, BU = -4.5, 8.0 / 52.2
        bars = VGroup()
        for i, (nm, v, c) in enumerate(zip(names, MEM7, colors)):
            y = 0.85 - i * 0.55
            r = Rectangle(width=v * BU, height=0.42, stroke_width=0, fill_color=c, fill_opacity=0.85)
            r.move_to([bx0 + v * BU / 2, y, 0])
            bars.add(VGroup(T(nm, 22, INK).move_to([bx0 - 0.85, y, 0]), r,
                            M(f"{v:.1f} GiB", 22, INK).next_to(r, RIGHT, buff=0.15)))
        sumt = T(f"7B 合计 {sum(MEM7):.1f} GiB（{16 * P7 / 1e9:.0f} GB），一张 80GB 卡放不下", 26, RED).move_to([0, -1.5, 0])
        self.say("代入 7B：合计 104.3 GiB，一张 80GB 卡放不下。",
                 LaggedStart(*[FadeIn(b_, shift=RIGHT * 0.2) for b_ in bars], lag_ratio=0.15), FadeIn(sumt), run_time=1.4,
                 extra=0.2)
        self.wipe()

        rows = [("纯 fp32 + AdamW", "4 + 4 + 0 + 8", "16", INK),
                ("混合精度 + AdamW", "2 + 2 + 4 + 8", "16", INK),
                ("纯 bf16（无主权重）", "2 + 2 + 0 + 4", "8", RED)]
        xs = [-3.7, 0.9, 4.4]
        H, rule, R = table(["做法", "权重 + 梯度 + 主权重 + 状态", "字节/参数"],
                           [(a, b, c) for a, b, c, _ in rows], xs, 2.6, 0.6, size=26, hsize=22,
                           colors=[[c, c, c] for *_, c in rows], mono_cols=[1, 2])
        meas = T(f"实测 fp32：6391 万参数，权重、梯度、m、v 各 {N_MINI * 4 / 2 ** 20:.1f} MB → 16.00 B/参数", 24, VC)
        fit(meas, 12.6).move_to([0, -0.15, 0])
        self.sayq("纯 fp32 训练：4 + 4 + 8，也是 16 字节；MiniMind 实测各 243.8 MB，正好 16.00。",
                  ([FadeIn(H), Create(rule), FadeIn(R[0]), FadeIn(R[1])], 1.1), ([FadeIn(meas, shift=UP * 0.1)], 0.5))
        self.say("纯 bf16 只要 8 字节，但没有主权重，更新会被吞。", FadeIn(R[2]))
        mis = callout("常见误解", "混合精度让显存减半？模型状态还是 16 字节，省的是激活和算力", y=-1.3)
        self.say("常见误解：混合精度让显存减半。省的是激活和算力。",
                 FadeIn(mis, shift=UP * 0.2), hold=5.8)
        self.wipe()

        f1 = M("每层激活 ≈ sbh · (34 + 5as/h)  字节（16 位）", 28, INK).move_to([0, 2.5, 0])
        f2 = T("34sbh 对序列长度线性；5as²b 是注意力的 s × s 矩阵", 24, INK).move_to([0, 1.8, 0])
        self.say("激活另算：每层约 sbh(34 + 5as/h) 字节，后一项是 s² 矩阵。",
                 FadeIn(f1), FadeIn(f2))
        c1 = M("s = 2048, h = 4096, a = 32, b = 1", 26, OC).move_to([0, 0.95, 0])
        c2 = M(f"34sbh = {A34:.2f} GiB     5as²b = {A5:.3f} GiB     每层 {A34 + A5:.2f} GiB", 26, INK).move_to([0, 0.3, 0])
        fit(c2, 12.6)
        self.say("代入 s = 2048、h = 4096、a = 32：每层 0.89 GiB。",
                 FadeIn(c1), FadeIn(c2), extra=0.2)
        bars = VGroup()
        vals = [(f"32 层：{32 * (A34 + A5):.1f} GiB", 32 * (A34 + A5), RED),
                (f"FlashAttention：{32 * A34:.1f} GiB", 32 * A34, OC),
                ("再加全检查点：0.5 GiB", 0.5, VC)]
        for i, (t, v, c) in enumerate(vals):
            y = -0.3 - i * 0.52
            r = Rectangle(width=max(v * 0.3, 0.05), height=0.42, stroke_width=0, fill_color=c, fill_opacity=0.85)
            r.move_to([-5.6 + v * 0.3 / 2, y, 0])
            bars.add(VGroup(r, T(t, 24, c).next_to(r, RIGHT, buff=0.2)))
        self.say("32 层 28.5 GiB；FlashAttention 不存 s² 项，降到 8.5。",
                 FadeIn(bars[0], shift=RIGHT * 0.2), FadeIn(bars[1], shift=RIGHT * 0.2), run_time=1.2)
        self.say("面试：每参数 16 字节，激活随 b、s 另算。",
                 FadeIn(bars[2], shift=RIGHT * 0.2),
                 FadeIn(callout("面试", "2 + 2 + 4 + 4 + 4 = 16 B/参数；7B 模型状态 104 GiB，激活 ∝ b·s 另算", y=-2.25),
                        shift=UP * 0.2), hold=6.2)

    # ------------------------------------------------------------------ 7
    def s_accum(self):
        self.section("梯度累积和激活检查点：拿时间换显存", "7")
        mbs = VGroup()
        for i in range(4):
            bx = VGroup(rbox(2.2, 0.75, QC, 0.14), T(f"micro-batch {i + 1}", 22, INK)).move_to([-5.3 + 2.45 * i, 2.4, 0])
            fit(bx[1], 2.1)
            mbs.add(bx)
        grad = VGroup(rbox(9.6, 0.7, OC, 0.14), T(".grad 里累加：Σ ∇(loss_k / K)", 24, INK)).move_to([-1.6, 1.15, 0])
        stp = VGroup(rbox(2.4, 0.7, VC, 0.2), T("一次 step", 24, INK)).move_to([5.1, 1.15, 0])
        arrs = VGroup(*[arrow(m.get_bottom(), [m.get_center()[0], grad.get_top()[1], 0], color=INK2, buff=0.05)
                        for m in mbs[:3]])
        arrs.add(arrow(mbs[3].get_bottom(), [mbs[3].get_center()[0], grad.get_top()[1], 0], color=INK2, buff=0.05))
        a2 = arrow(grad.get_right(), stp.get_left(), color=INK2, buff=0.05)
        self.say("梯度累积：大 batch 切成 K 份，逐份反向、梯度累加，最后 step。",
                 LaggedStart(*[FadeIn(m, shift=DOWN * 0.15) for m in mbs], lag_ratio=0.15), FadeIn(grad), Create(arrs),
                 GrowArrow(a2), FadeIn(stp), run_time=1.6)
        k1 = T("每份 loss ÷ K：不除，梯度大 K 倍，相当于学习率 × K", 24, KC).move_to([0, 0.15, 0])
        k2 = T("显存只要一份的激活；代价是 K 次串行", 24, INK).move_to([0, -0.5, 0])
        self.say("每份 loss 除以 K；显存只要一份的激活，代价是串行。",
                 FadeIn(k1), FadeIn(k2))
        self.wipe()

        bxs = VGroup()
        for i, n in enumerate(NTOK):
            w = 0.6 + n / 248 * 2.0
            bx = VGroup(rbox(w, 0.7, QC if n != 25 else RED, 0.18), M(str(n), 26, INK)).move_to([-4.6 + 3.05 * i, 2.35, 0])
            bxs.add(bx)
        nt = T(f"有效 token：248 + 25 + 111 + 125 = {NSUM}", 26, INK).move_to([0, 1.45, 0])
        self.say("坑：按 token 平均。4 份的有效 token 是 248、25、111、125。",
                 LaggedStart(*[FadeIn(b_) for b_ in bxs], lag_ratio=0.15), FadeIn(nt), run_time=1.2)
        w1 = M("朴素：每份 loss_k / 4  →  25 个 token 那份，每个权重 1/(4×25) = 1/100", 24, RED).move_to([0, 0.6, 0])
        w2 = M(f"大 batch：每个 token 权重 1/509   →   放大了 {NSUM / 100:.1f} 倍", 24, INK).move_to([0, 0.0, 0])
        fit(w1, 12.6); fit(w2, 12.6)
        self.say("朴素做法每份权重 1/4：那 25 个 token 被放大 5 倍。",
                 FadeIn(w1), FadeIn(w2), extra=0.2)
        r1 = T(f"朴素：梯度相对误差 {ACC_ERR}，范数只有 {ACC_NR} 倍", 26, RED).move_to([0, -0.8, 0])
        r2 = T(f"正确：每份 sum(loss) / {NSUM}，误差 {ACC_OK}", 26, VC).move_to([0, -1.45, 0])
        self.say("梯度误差 35%；改成每份 sum(loss) / 509，误差 7.8e−8。",
                 FadeIn(r1), FadeIn(r2), extra=0.2)
        self.wipe()

        # checkpointing
        blk = VGroup()
        for i in range(8):
            b_ = VGroup(rbox(1.2, 0.7, PURPLE, 0.16), T(f"层 {i + 1}", 22, INK)).move_to([-4.9 + 1.4 * i, 2.35, 0])
            blk.add(b_)
        keep = VGroup(*[Dot(b_.get_left() + DOWN * 0.55, radius=0.08, color=VC) for b_ in blk])
        kt = T("只存每层的输入（绿点），中间结果算完就扔；反向到这层时再前向一遍", 24, INK).move_to([0, 1.3, 0])
        fit(kt, 12.6)
        self.say("激活检查点：前向只存每层输入，反向时重算这一层。",
                 LaggedStart(*[FadeIn(b_) for b_ in blk], lag_ratio=0.08), FadeIn(keep), FadeIn(kt), run_time=1.4)
        bars = VGroup()
        BX0, BW = -5.6, 0.72
        for k, v in enumerate(CK_SWEEP):
            h = v / 144.8 * 2.4
            r = Rectangle(width=0.5, height=h, stroke_width=0,
                          fill_color=interpolate_color(ManimColor(RED), ManimColor(VC), k / 8), fill_opacity=0.85)
            r.move_to([BX0 + k * BW, -1.55 + h / 2, 0])
            bars.add(r)
        bl = VGroup(*[M(str(k), 20, INK).move_to([BX0 + k * BW, -1.8, 0]) for k in range(9)])
        bt = T("套了检查点的层数", 22, INK).move_to([BX0 + 4 * BW, -2.22, 0])
        v0 = M(f"{CK_OFF} MB", 22, RED).next_to(bars[0], UP, buff=0.08)
        v8 = M(f"{CK_ON} MB", 22, VC).next_to(bars[8], RIGHT, buff=0.12)
        self.say("8 层玩具模型：保存的张量 144.8 → 33.5 MB，每层省 13.9 MB。",
                 FadeOut(kt), LaggedStart(*[GrowFromEdge(b_, DOWN) for b_ in bars], lag_ratio=0.08), FadeIn(bl), FadeIn(bt),
                 FadeIn(v0), FadeIn(v8), run_time=1.6)
        ct = VGroup(T("前向 : 反向 ≈ 1 : 2", 24, OC),
                    T("每层 3 份算力变 4 份，多 33%", 24, OC),
                    T(f"实测：层前向 8 → 16 次，耗时 × {CK_T}", 24, OC)).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
        ct.move_to([3.4, 0.2, 0])
        fit(ct, 5.4)
        self.say("代价：每层 3 份算力变 4 份，多 33%；实测耗时 × 1.26。",
                 FadeIn(ct, shift=UP * 0.1), extra=0.2)
        self.play_more(FadeOut(VGroup(bars, bl, bt, v0, v8)), ct.animate.move_to([0, 0.5, 0]), run_time=0.5)
        self.say("面试：累积用时间换 batch，检查点用算力换显存。",
                 FadeIn(callout("面试", "累积：时间换 batch，按 token 平均；检查点：多 33% 计算换激活", y=-1.4),
                        shift=UP * 0.2), hold=6.2)

    # ------------------------------------------------------------------ 8
    def s_nan(self):
        self.section("NaN 从哪来，怎么一步步查", "8")
        spec = [("inf − inf", "exp 溢出后再相减"), ("0 × inf", "裁剪系数 0 乘 inf"), ("log(0)", "概率下溢成 0"),
                ("0 / 0", "有效 label 数为 0"), ("softmax(全 −inf)", "整行被 mask"), ("sqrt(−1)", "方差算成负数")]
        cards = VGroup()
        for f_, w in spec:
            r = rbox(4.0, 1.1, RED, 0.1)
            t = VGroup(M(f_, 26, RED), T(w, 22, INK)).arrange(DOWN, buff=0.12).move_to(r)
            cards.add(VGroup(r, t))
        cards.arrange_in_grid(2, 3, buff=(0.25, 0.22)).move_to([0, 1.8, 0])
        self.say("NaN 的来源：inf − inf、0 × inf、log 0、0/0、全 mask 的 softmax 行。",
                 LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards], lag_ratio=0.15), run_time=1.6)
        labels = ["前向激活", "反向梯度", "step 后参数", "下一个干净 batch"]
        vals = ["12.5%", "100%", "100%", "100%"]
        chain = VGroup()
        for lab, v in zip(labels, vals):
            b_ = RoundedRectangle(corner_radius=0.1, width=2.7, height=1.0, stroke_color=SC, stroke_width=2,
                                  fill_color=SC, fill_opacity=0.12 + (0.45 if v == "100%" else 0.0))
            t = VGroup(T(lab, 22, INK), M(v + " NaN", 24, INK)).arrange(DOWN, buff=0.08).move_to(b_)
            chain.add(VGroup(b_, t))
        chain.arrange(RIGHT, buff=0.42).move_to([0, -0.45, 0])
        arrs = VGroup(*[arrow(chain[i].get_right(), chain[i + 1].get_left(), color=SC, buff=0.05) for i in range(3)])
        self.sayq("8 条坏 1 条：前向只坏一行；反向对 batch 求和，梯度全 NaN。",
                  ([FadeIn(chain[0])], 0.6), ([GrowArrow(arrs[0]), FadeIn(chain[1])], 0.6),
                  ([GrowArrow(arrs[1]), FadeIn(chain[2]), GrowArrow(arrs[2]), FadeIn(chain[3])], 0.8), extra=0.2)
        cl = VGroup(M("clip：总范数 = inf → 系数 0 → 正常梯度 [1, 2, 3] 变 [0, 0, 0]", 24, KC),
                    M("      总范数 = NaN → 所有梯度 × NaN", 24, KC)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        fit(cl, 12.6).move_to([0, -1.85, 0])
        self.say("裁剪救不了：范数 inf，系数变 0；NaN 则全变 NaN。",
                 FadeIn(cl, shift=UP * 0.1), extra=0.2)
        self.wipe()

        steps = [("① 守卫", ["loss、梯度范数", "有限吗？", "否：不 step，存现场"], QC),
                 ("② 数据还是状态", ["坏 batch 单独前向", "再换正常 batch"], KC),
                 ("③ 前向 hook", ["按调用顺序记录", "第一个超阈值", "第一个非有限"], OC),
                 ("④ anomaly 模式", ["前向全正常", "反向里第一个", "出 NaN 的算子"], SC)]
        flow = VGroup()
        for t, items, c in steps:
            bx = rbox(2.95, 0.8, c, 0.2, sw=2.5)
            tt = T(t, 25, INK, weight=BOLD).move_to(bx)
            fit(tt, 2.75)
            det = VGroup(*[T(a, 22, c) for a in items]).arrange(DOWN, buff=0.12)
            det.next_to(bx, DOWN, buff=0.25)
            flow.add(VGroup(VGroup(bx, tt), det))
        flow.arrange(RIGHT, buff=0.3, aligned_edge=UP).move_to([0, 1.95, 0])
        farr = VGroup(*[arrow(flow[i][0].get_right(), flow[i + 1][0].get_left(), color=INK2, buff=0.03, tip=0.14)
                        for i in range(3)])
        self.sayq("第一步守卫：loss 或梯度范数不有限，就不 step、存现场。",
                  ([LaggedStart(*[FadeIn(f_[0], shift=RIGHT * 0.15) for f_ in flow], lag_ratio=0.2), Create(farr)], 1.4),
                  ([FadeIn(flow[0][1])], 0.5))
        ex = VGroup(M(f"坏 batch：sum(ce × mask) / mask.sum() = 0 / 0 = NaN", 24, INK),
                    M(f"正常 batch：loss = {NAN_OK}", 24, INK),
                    T("修法：分母写 mask.sum().clamp(min=1)", 24, VC)).arrange(DOWN, buff=0.13)
        fit(ex, 12.6).move_to([0, -1.35, 0])
        hl = SurroundingRectangle(flow[1], color=KC, buff=0.1, stroke_width=3)
        self.say("第二步分数据还是状态：坏 batch 是 0/0，换正常 batch 得 1.362。",
                 FadeIn(flow[1][1]), Create(hl), FadeIn(ex, shift=UP * 0.1), extra=0.2)
        ex2 = VGroup(M(f"up_proj：输入 {NAN_IN}，输出 {NAN_UP}（还有限） ← 第一个超阈值", 24, OC),
                     M("down_proj：输出 inf ← 第一个非有限", 24, RED),
                     T(f"输入正常、权重 {NAN_W} → 参数发散，查学习率", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        fit(ex2, 12.6).move_to([0, -1.35, 0])
        hl2 = SurroundingRectangle(flow[2], color=OC, buff=0.1, stroke_width=3)
        self.say("状态坏了挂 hook：up_proj 输出 2.5e38 还有限，down_proj 变 inf。",
                 FadeIn(flow[2][1]), ReplacementTransform(hl, hl2), FadeOut(ex), FadeIn(ex2, shift=UP * 0.1), extra=0.3)
        ex3 = VGroup(M("torch.where(x > 0, sqrt(x), 0)：前向正常", 24, INK),
                     M("反向 0 × ∞ = NaN  →  报 SqrtBackward0", 24, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.13)
        fit(ex3, 12.6).move_to([0, -1.25, 0])
        hl3 = SurroundingRectangle(flow[3], color=SC, buff=0.1, stroke_width=3)
        self.say("前向正常、梯度 NaN：开 anomaly，它指到 SqrtBackward0。",
                 FadeIn(flow[3][1]), ReplacementTransform(hl2, hl3), FadeOut(ex2), FadeIn(ex3, shift=UP * 0.1))
        self.wipe()

        rows = [("scale 偶尔减半，锯齿", f"正常：100 步跳 {SC_HEALTHY[0]} 步", VC),
                ("scale 一路减半到极小", f"跳 {SC_BAD[0]}/100 步：前向本身溢出", RED),
                ("loss 是 NaN，梯度是 0", "全 ignore 的 batch，模型没坏", OC),
                ("不报错、不 NaN，就是不降", "纯 bf16 参数，更新被舍掉", KC)]
        hd = VGroup(T("症状", 24, INK, weight=BOLD).move_to([-3.2, 2.6, 0]), T("含义", 24, INK, weight=BOLD).move_to([2.9, 2.6, 0]))
        rule = Line([-6.4, 2.3, 0], [6.4, 2.3, 0], color=LINE, stroke_width=2)
        tr = VGroup()
        for i, (a, b_, c) in enumerate(rows):
            y = 1.85 - 0.62 * i
            tr.add(VGroup(T(a, 24, INK).move_to([-3.2, y, 0]), T(b_, 24, c).move_to([2.9, y, 0])))
        self.say("症状：scale 偶尔减半正常；100 步跳 99 步是前向溢出。",
                 FadeIn(hd), Create(rule), FadeIn(tr[0]), FadeIn(tr[1]), run_time=1.1, extra=0.2)
        self.say("loss NaN、梯度 0：全 ignore 的 batch；学不动：查纯 bf16。",
                 FadeIn(tr[2]), FadeIn(tr[3]), extra=0.2)
        rb = T("修好后回滚到出事前的 checkpoint：m、v 已被污染", 26, OC).move_to([0, -0.8, 0])
        self.say("修好后回滚 checkpoint：m、v 已被污染。",
                 FadeIn(rb, shift=UP * 0.1))
        self.say("面试：守卫、分因、hook、anomaly、回滚。",
                 FadeIn(callout("面试", "守卫存现场 → 数据还是状态 → hook 找层 → anomaly 找算子 → 回滚", y=-1.85),
                        shift=UP * 0.2), hold=6.2)
