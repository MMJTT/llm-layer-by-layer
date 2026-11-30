import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math
import itertools

if os.environ.get("ASR2_DRAFT"):           # fast drafts: smaller frames, 15 fps
    config.pixel_width = 854
    config.pixel_height = 480
    config.frame_rate = 15

# ================================================================ (a) published settings: Whisper (small), Qwen2-Audio
SR = 16000
HOP = 160
N_MELS = 80
CHUNK_S = 30
D, DEC_L, HEADS = 768, 12, 12          # Whisper small
HD = D // HEADS
VOCAB = 51865                          # multilingual Whisper vocabulary
TS_STEP = 0.02
HOURS = 680000
CR_TH, LP_TH = 2.4, -1.0
BEAM = 5
QA_POOL = 2                            # Qwen2-Audio: pooling stride 2 after the Whisper encoder

N_SAMP = SR * CHUNK_S
N_FRAMES = N_SAMP // HOP
N_AUDIO = (N_FRAMES + 2 * 1 - 3) // 2 + 1
MS_POS = CHUNK_S * 1000 / N_AUDIO
assert (N_SAMP, N_FRAMES, N_AUDIO, MS_POS, HD) == (480000, 3000, 1500, 20, 64)
assert HOP / SR * 1000 == 10 and math.sqrt(HD) == 8
N_TS = int(round(CHUNK_S / TS_STEP)) + 1
assert N_TS == 1501
QA_TOK = N_AUDIO // QA_POOL
QA_MS = MS_POS * QA_POOL
assert QA_TOK == 750 and QA_MS == 40 and QA_TOK / CHUNK_S == 25
POS_PER_S = int(1000 / MS_POS)
LABEL_POS = HOURS * 3600 * POS_PER_S
assert POS_PER_S == 50 and LABEL_POS == 122_400_000_000 and LABEL_POS // 10 ** 8 == 1224

# ================================================================ (b) toy signal and log-mel (copied from scene_asr.py, for the recap picture)
t_all = np.arange(SR) / SR
F1, A1, F2, A2, T2 = 400, 0.5, 2000, 0.25, 0.5


def sig(t):
    t = np.asarray(t, float)
    return A1 * np.sin(2 * np.pi * F1 * t) + A2 * np.sin(2 * np.pi * F2 * t) * (t >= T2)


X = sig(t_all)
S0 = 9600
FIRST6 = X[S0:S0 + 6]
assert [f"{v:.3f}".replace("-0.000", "0.000") for v in FIRST6] == ["0.000", "0.255", "0.405", "0.404", "0.294", "0.177"]
WIN, NFFT = 400, 400
NBIN = NFFT // 2 + 1


def hann(n):
    k = np.arange(n)
    return 0.5 - 0.5 * np.cos(2 * np.pi * k / n)


HANN = hann(WIN)
XP = np.pad(X, (NFFT // 2, NFFT // 2), mode="reflect")
FRAMES = np.stack([XP[i * HOP:i * HOP + NFFT] for i in range(1 + len(X) // HOP)])[:-1]
assert FRAMES.shape == (100, 400)
POW = np.abs(np.fft.rfft(FRAMES * HANN, axis=1)) ** 2


def hz2mel(f):
    f = np.asarray(f, float)
    return np.where(f >= 1000, 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27), f / (200 / 3))


def mel2hz(m):
    m = np.asarray(m, float)
    return np.where(m >= 15, 1000 * np.exp((np.log(6.4) / 27) * (m - 15)), m * 200 / 3)


FFT_HZ = np.linspace(0, SR / 2, NBIN)
MEL_EDGES = mel2hz(np.linspace(hz2mel(0), hz2mel(SR / 2), N_MELS + 2))
_fd = np.diff(MEL_EDGES); _ramps = np.subtract.outer(MEL_EDGES, FFT_HZ)
TRI = np.zeros((N_MELS, NBIN))
for _i in range(N_MELS):
    TRI[_i] = np.maximum(0, np.minimum(-_ramps[_i] / _fd[_i], _ramps[_i + 2] / _fd[_i + 1]))
MELW = TRI * (2 / (MEL_EDGES[2:] - MEL_EDGES[:-2]))[:, None]
MEL = MELW @ POW.T
LOGM = np.log10(np.maximum(MEL, 1e-10))
NORM = (np.maximum(LOGM, LOGM.max() - 8) + 4) / 4
assert NORM.shape == (80, 100)
VEC = np.random.default_rng(1).standard_normal(5) * 0.8       # illustrative encoder output numbers
VEC_S = [f"{v:.2f}" for v in VEC]
assert VEC_S == ["0.28", "0.66", "0.26", "-1.04", "0.72"]

# ================================================================ (c) alignment toy
NIHAO_S = 0.4
NIHAO_POS = int(round(NIHAO_S * 1000 / MS_POS))
assert NIHAO_POS == 20
ALIGN_A = [0] * 3 + [1] * 7 + [2] * 8 + [0] * 2            # 0 silence, 1 你, 2 好
ALIGN_B = [0] * 3 + [1] * 9 + [2] * 6 + [0] * 2
assert len(ALIGN_A) == len(ALIGN_B) == NIHAO_POS
assert ALIGN_A.index(2) == 10 and ALIGN_B.index(2) == 12

# ================================================================ (d) CTC toy: 4 frames, vocab {ε, 你, 好}, target 你好
CTC_V = ["ε", "你", "好"]
YP = np.array([[.2, .7, .1], [.5, .3, .2], [.3, .1, .6], [.6, .1, .3]])     # [T, V]
assert np.allclose(YP.sum(1), 1)
EXT = [0, 1, 0, 2, 0]                                        # ε 你 ε 好 ε
ALPHA = np.zeros((4, 5))
ALPHA[0, 0], ALPHA[0, 1] = YP[0, 0], YP[0, 1]
for _t in range(1, 4):
    for _s in range(5):
        _v = ALPHA[_t - 1, _s] + (ALPHA[_t - 1, _s - 1] if _s >= 1 else 0)
        if _s >= 2 and EXT[_s] != 0 and EXT[_s] != EXT[_s - 2]:
            _v += ALPHA[_t - 1, _s - 2]
        ALPHA[_t, _s] = _v * YP[_t, EXT[_s]]
P_CTC = ALPHA[3, 3] + ALPHA[3, 4]


def astr(v):
    return "0" if v == 0 else f"{v:.4f}".rstrip("0").rstrip(".")


ASTR = [[astr(ALPHA[t, s]) for s in range(5)] for t in range(4)]
assert ASTR == [["0.2", "0.7", "0", "0", "0"], ["0.1", "0.27", "0.35", "0.14", "0"],
                ["0.03", "0.037", "0.186", "0.456", "0.042"], ["0.018", "0.0067", "0.1338", "0.2037", "0.2988"]]
assert abs(0.2 * 0.5 - ALPHA[1, 0]) < 1e-12 and abs((0.7 + 0.2) * 0.3 - ALPHA[1, 1]) < 1e-12
assert abs((0 + 0.7) * 0.5 - ALPHA[1, 2]) < 1e-12 and abs((0 + 0 + 0.7) * 0.2 - ALPHA[1, 3]) < 1e-12
assert abs(0.1 * 0.3 - ALPHA[2, 0]) < 1e-12 and abs((0.27 + 0.1) * 0.1 - ALPHA[2, 1]) < 1e-12
assert abs((0.35 + 0.27) * 0.3 - ALPHA[2, 2]) < 1e-12 and abs((0.14 + 0.35 + 0.27) * 0.6 - ALPHA[2, 3]) < 1e-12
assert abs((0 + 0.14) * 0.3 - ALPHA[2, 4]) < 1e-12
assert abs((0.456 + 0.186 + 0.037) * 0.3 - ALPHA[3, 3]) < 1e-12 and abs((0.042 + 0.456) * 0.6 - ALPHA[3, 4]) < 1e-12
assert abs(0.03 * 0.6 - ALPHA[3, 0]) < 1e-12 and abs((0.037 + 0.03) * 0.1 - ALPHA[3, 1]) < 1e-12
assert abs((0.186 + 0.037) * 0.6 - ALPHA[3, 2]) < 1e-12


def collapse(p):
    out, prev = [], None
    for c in p:
        if c != prev:
            out.append(c)
        prev = c
    return [c for c in out if c != 0]


_paths = [p for p in itertools.product(range(3), repeat=4) if collapse(p) == [1, 2]]
N_PATHS = len(_paths)
_brute = sum(np.prod([YP[t, c] for t, c in enumerate(p)]) for p in _paths)
assert 3 ** 4 == 81 and N_PATHS == 15 and abs(_brute - P_CTC) < 1e-12 and f"{P_CTC:.4f}" == "0.5025"
LOSS_CTC = -math.log(P_CTC)
assert f"{LOSS_CTC:.3f}" == "0.688"
assert f"{-math.log(0.5):.3f}" == "0.693" and f"{-math.log(0.1):.3f}" == "2.303" and -math.log(1.0) == 0
_pp = {p: np.prod([YP[t, c] for t, c in enumerate(p)]) for p in _paths}
assert [f"{_pp[p]:.3f}" for p in [(1, 0, 2, 0), (1, 1, 2, 0), (1, 0, 2, 2), (0, 1, 0, 2)]] == ["0.126", "0.076", "0.063", "0.005"]
assert abs(0.7 * 0.5 * 0.6 * 0.6 - 0.126) < 1e-12
# rules on longer example paths
assert collapse((1, 1, 0, 2, 2, 0)) == [1, 2] and collapse((0, 0, 1, 1, 0, 0, 0, 2, 0, 0)) == [1, 2]
assert collapse((1, 1, 1)) == [1] and collapse((1, 1, 0, 1)) == [1, 1]
GREEDY = [int(np.argmax(YP[t])) for t in range(4)]
assert GREEDY == [1, 0, 2, 0] and collapse(GREEDY) == [1, 2]


def n_align(T, U):                                           # alignments of U distinct labels in T frames
    S_ = 2 * U + 1
    a = [0] * S_; a[0] = 1; a[1] = 1
    for _ in range(1, T):
        b = [0] * S_
        for s in range(S_):
            b[s] = a[s] + (a[s - 1] if s >= 1 else 0) + (a[s - 2] if s >= 2 and s % 2 == 1 else 0)
        a = b
    return a[-1] + a[-2]


assert n_align(4, 2) == 15 and n_align(8, 2) == 210
BIGDIG = len(str(n_align(1500, 150)))
assert BIGDIG == 339
CELLS_TOY = 5 * 4
CELLS_BIG = (2 * 150 + 1) * 1500
assert CELLS_TOY == 20 and CELLS_BIG == 451_500
# greedy vs best labelling: 2 frames, ε 0.6 / 好 0.4
G_EMPTY = 0.6 * 0.6
G_HAO = 0.4 * 0.6 + 0.6 * 0.4 + 0.4 * 0.4
assert f"{G_EMPTY:.2f}" == "0.36" and f"{G_HAO:.2f}" == "0.64" and abs(G_EMPTY + G_HAO - 1) < 1e-12
assert abs(0.4 * (0.6 + 0.4) + 0.6 * 0.4 - G_HAO) < 1e-12          # prefix view: 好 then (ε or 好), plus ε then 好

# ================================================================ (e) cross-attention toy (2-d, computed)
XQ = np.array([1.0, 2.0])
XK = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
XV = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
XS = XK @ XQ
assert list(XS) == [1.0, 2.0, 3.0]
XE = np.exp(XS)
XW = XE / XE.sum()
XO = XW @ XV
assert [f"{v:.2f}" for v in XE] == ["2.72", "7.39", "20.09"] and f"{XE.sum():.2f}" == "30.19"
assert [f"{v:.2f}" for v in XW] == ["0.09", "0.24", "0.67"] and abs(0.09 + 0.24 + 0.67 - 1) < 1e-12
assert [f"{v:.2f}" for v in XO] == ["0.76", "0.91"]
assert abs(0.09 + 0.67 - 0.76) < 1e-12 and abs(0.24 + 0.67 - 0.91) < 1e-12
# "sat" example: scores illustrative, softmax computed
XA_S = np.array([-1.0, -0.6, 0.4, 2.2, 2.7, 1.1, -0.5, -1.0])
XA_P = np.exp(XA_S) / np.exp(XA_S).sum()
XA_R = np.round(XA_P, 2)
assert abs(XA_R.sum() - 1) < 1e-9 and XA_R.min() >= 0.01 and int(np.argmax(XA_P)) == 4
XA_POS = list(range(30, 38))                                 # encoder positions 30..37 = 0.60..0.74 s
assert [f"{p * 0.02:.2f}" for p in (30, 34, 37)] == ["0.60", "0.68", "0.74"]

# ================================================================ (f) one decoding step: three candidates (logits illustrative, softmax computed)
DEC_LG = [("sat", 2.0), ("sit", 0.0), ("set", -1.0)]
_de = np.exp([v for _, v in DEC_LG])
DP = _de / _de.sum()
assert [f"{v:.3f}" for v in DP] == ["0.844", "0.114", "0.042"] and abs(0.844 + 0.114 + 0.042 - 1) < 1e-12
assert [f"{v:.2f}" for v in _de] == ["7.39", "1.00", "0.37"] and f"{_de.sum():.2f}" == "8.76"
TF_LOSS = -math.log(DP[0])
assert f"{TF_LOSS:.3f}" == "0.170"

# ================================================================ (g) RNN-T walk: 4 frames, target 你好
RT_STEPS = ["你", "ε", "ε", "好", "ε", "ε"]
_t, _u, _out, _trace = 1, 0, [], []
for _a in RT_STEPS:
    _trace.append((_t, _u))
    if _a == "ε":
        _t += 1
    else:
        _out.append(_a); _u += 1
assert "".join(_out) == "你好" and _t == 5 and len(RT_STEPS) == 4 + 2 and RT_STEPS.count("ε") == 4
RT_TRACE = _trace
assert RT_TRACE == [(1, 0), (1, 1), (2, 1), (3, 1), (3, 2), (4, 2)]

# ================================================================ (h) WER / CER, computed by edit distance


def edit_ops(ref, hyp):
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), int); d[:, 0] = range(n + 1); d[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, S_, D_, I_ = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            S_ += ref[i - 1] != hyp[j - 1]; i -= 1; j -= 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            D_ += 1; i -= 1
        else:
            I_ += 1; j -= 1
    return int(d[n, m]), S_, D_, I_


assert edit_ops(list("cat"), list("cut")) == (1, 1, 0, 0)
REF_W = "the cat sat on the mat".split()
HYP_W = "the big cat sit on mat".split()
assert edit_ops(REF_W, HYP_W) == (3, 1, 1, 1) and len(REF_W) == 6 and 3 / 6 == 0.5
REF_C, HYP_C = "今天天气很好", "今天天汽很好啊"
assert edit_ops(list(REF_C), list(HYP_C)) == (2, 1, 0, 1) and f"{2 / 6 * 100:.1f}" == "33.3"
REF_H, HYP_H = "好的", "好的谢谢观看"
assert edit_ops(list(REF_H), list(HYP_H)) == (4, 0, 0, 4) and 4 / 2 == 2.0
NR_REF, NR_HYP = "Hello, World!".split(), "hello world".split()
assert edit_ops(NR_REF, NR_HYP) == (2, 2, 0, 0) and 2 / 2 == 1.0


def normalize(s):
    return re.sub(r"[^\w\s]", "", s.lower()).split()


assert edit_ops(normalize("Hello, World!"), normalize("hello world"))[0] == 0

# ================================================================ (i) illustrative
LONG_W = [(0.0, 30.0, 27.4), (27.4, 57.4, 55.0), (55.0, 75.0, 75.0)]
assert all(abs((b - a) - 30) < 1e-9 or b == 75.0 for a, b, _ in LONG_W) and LONG_W[1][0] == LONG_W[0][2]


# ================================================================ drawing helpers (copied from scene_asr.py, plus a few)
def n2(x, nd=2):
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


def lab(text, size=24, color=INK, **kw):
    assert size >= 22, text
    return T(text, size=size, color=color, **kw)


def chip(text, color=QC, size=22, mono=True, pad=0.2, h=0.56, fo=0.16):
    t = (M if mono else T)(text, size, INK)
    r = RoundedRectangle(corner_radius=0.08, width=t.width + 2 * pad, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    t.move_to(r)
    return VGroup(r, t)


def mbox(label, w, h, color, size=24, fill=0.18, mono=False):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fill)
    t = (M if mono else T)(label, size=size, color=INK)
    assert t.width <= w * 0.94, label
    return VGroup(r, t.move_to(r))


def hbar(w, color, h=0.42, op=0.85):
    return Rectangle(width=max(0.04, w), height=h, stroke_width=0, fill_color=color, fill_opacity=op)


def vbar(hgt, color, w=0.4, op=0.85):
    return Rectangle(width=w, height=max(0.02, hgt), stroke_width=0, fill_color=color, fill_opacity=op)


def tint(c, t):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), t)


def card(head, lines, color, size=26, width=12.0):
    h = T(head, size=28, color=color, weight=BOLD)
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


def recap(*lines):
    return card("小结", [("· " + l, INK) for l in lines], VC)


def wave_line(y, x0, x1, yc, ys, color, sw=2.5):
    xs = np.linspace(x0, x1, len(y))
    pts = [np.array([xs[i], yc + ys * y[i], 0.0]) for i in range(len(y))]
    return VMobject(stroke_color=color, stroke_width=sw).set_points_as_corners(pts)


def envelope(y, x0, x1, yc, ys, color, nb=400):
    b = np.asarray(y).reshape(nb, -1)
    hi, lo = b.max(1), b.min(1)
    xs = np.linspace(x0, x1, nb)
    pts = [[xs[i], yc + ys * hi[i], 0] for i in range(nb)] + [[xs[i], yc + ys * lo[i], 0] for i in range(nb - 1, -1, -1)]
    return Polygon(*pts, stroke_width=0, fill_color=color, fill_opacity=0.85)


_CM = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in
                ["#151830", "#272c78", "#4f58cc", "#8b96ff", "#f2b84b", "#fff1c9"]], float)


def cmap(v):
    v = np.clip(np.asarray(v, float), 0, 1) * (len(_CM) - 1)
    i = np.minimum(v.astype(int), len(_CM) - 2)
    f = (v - i)[..., None]
    return (_CM[i] * (1 - f) + _CM[i + 1] * f).astype(np.uint8)


def img(arr, w, h):
    m = ImageMobject(arr)
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    m.stretch_to_fit_width(w); m.stretch_to_fit_height(h)
    return m


_NF = NORM.min()
MEL_IMG = cmap((NORM[::-1] - _NF) / (NORM.max() - _NF))


def sym(c, size=28, color=INK):
    """one CTC symbol: ε in mono, characters in the CJK font"""
    return M(c, size, XC) if c == "ε" else T(c, size, color)


def row(tokens, y, color=QC, x=0.0, w=0.72, h=0.68, size=28, buff=0.12):
    return VGroup(*[mbox(c, w, h, XC if c == "ε" else color, size=size, mono=(c == "ε")) for c in tokens]
                  ).arrange(RIGHT, buff=buff).move_to([x, y, 0])


def fline(prefix, formula, color=OC, size=24):
    if not prefix:
        return VGroup(M(formula, size, color))
    return VGroup(T(prefix, size, INK), M(formula, size, color)).arrange(RIGHT, buff=0.15)


# CTC grid geometry (shared by sections 4 and 5)
PCW, PCH = 0.72, 0.5
PX0 = -5.0
GW, GH, GGAP = 1.2, 0.5, 0.32
GX0 = 1.2
GY0 = 2.2
ROWY = [GY0 - s * (GH + 0.12) for s in range(5)]
STATES = ["ε", "你", "ε", "好", "ε"]


def gx(t):
    return GX0 + t * (GW + GGAP)


def px(t):
    return PX0 + t * (PCW + 0.06)


EXTRA_CUT = 0.5


class ASR2Video(Explainer):
    VIDEO_NAME = "asr2"

    def sayq(self, text, first, *rest, extra=0.0):
        """One caption, several animation phases in sequence."""
        extra = max(0.0, extra - EXTRA_CUT)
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
        self._check(text)

    def say(self, text, *anims, card=False, **kw):
        assert len(text) <= 52, text
        if not card and "extra" in kw:
            kw["extra"] = max(0.0, kw["extra"] - EXTRA_CUT)
        super().say(text, *anims, **kw)
        self._check(text)

    def _check(self, text):
        for m in self.mobjects:
            if m is self.cap or m is self.sec:
                continue
            l, r, b, t = m.get_left()[0], m.get_right()[0], m.get_bottom()[1], m.get_top()[1]
            if l < -6.75 or r > 6.75 or b < -2.62 or t > 3.1:
                print(f"BOUNDS [{text[:16]}] {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")

    def show_card(self, text, cd, extra=1.5):
        self.say(text, FadeIn(cd, shift=UP * 0.15), run_time=0.8, extra=extra, card=True)

    def tear_down(self):
        print(f"TOTAL_TIME {self.renderer.time:.1f}")
        super().tear_down()

    def construct(self):
        only = os.environ.get("ASR2_ONLY")          # draft helper: ASR2_ONLY=1,3,end renders only those parts
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("ASR 语音转文字（下）：从声音向量到一行文字",
                            "对齐难题 · CTC · Whisper 解码 · 流式与大模型 ASR · 评测")
        secs = [self.s_recap, self.s_align, self.s_rules, self.s_fwd, self.s_loss,
                self.s_wh1, self.s_wh2, self.s_stream, self.s_eval]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "对齐难题：每 20 毫秒一个位置，但数据里没有“哪段对哪个字”",
            "CTC 加空白 ε：先合并相邻重复，再删 ε；对所有路径求和",
            "前向算法一格一格填表：停留 + 下移 + 跳 ε，再乘本位置概率",
            "Whisper：解码器逐个 token 写，交叉注意力自己学会对齐",
            "流式用 Transducer；大模型 ASR = 音频编码器 + 投影 + LLM",
            "WER = (S + D + I) / N，可以超过 100%；中文用 CER",
        ])

    # ================================================================ 1
    def s_recap(self):
        self.section("上集回顾：声音变成 1500 个向量", "1")
        x0w, x1w, ycw, ysw = -6.0, -0.6, 1.3, 1.6
        tf = np.arange(80 * 15) / (15 * SR)
        env = wave_line(sig(0.6 + tf), x0w, x1w, ycw, ysw, QC, sw=3)
        sxs = np.linspace(x0w, x1w, 80 * 15)[::15]
        sdots = VGroup(*[Dot([x, ycw + ysw * v, 0], radius=0.04, color=OC) for x, v in zip(sxs, X[S0:S0 + 80])])
        env = VGroup(env, sdots)
        base = Line([x0w, ycw, 0], [x1w, ycw, 0], color=LINE, stroke_width=2)
        wl = lab("5 毫秒的声音：每个点是一次测量", 24, QC).move_to([-3.3, 2.75, 0])
        info = VGroup(lab("采样率 16 kHz", 28, OC, weight=BOLD), lab("每秒量 16000 次", 26, INK),
                      lab("量到的每个数叫一个样本", 26, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.4, 1.6, 0])
        self.say("上集：麦克风每秒把声音量 16000 次，这叫采样率 16 kHz。",
                 FadeIn(env), Create(base), FadeIn(wl), FadeIn(info[:2], shift=LEFT * 0.2), run_time=1.2)
        srow = VGroup(*[cell(n2(v, 3), 1.0, 0.56, fill=tint(OC, 0.3), stroke=OC, size=24) for v in FIRST6]).arrange(RIGHT, buff=0.1)
        srow.move_to([-2.6, -1.15, 0])
        sl = lab("0.6 秒起的 6 个样本", 24, OC).next_to(srow, UP, buff=0.18).align_to(srow, LEFT)
        self.say("每个样本是 −1 到 1 之间的一个小数，30 秒就有 48 万个。",
                 FadeIn(info[2]), FadeIn(srow, shift=UP * 0.1), FadeIn(sl), run_time=1.0, extra=0.3)
        self.wipe()

        mi = img(MEL_IMG, 6.4, 3.4).move_to([-2.6, 0.6, 0])
        ya = lab("低音 → 高音", 24, INK).rotate(PI / 2).next_to(mi, LEFT, buff=0.2)
        xa = lab("时间 →（每 10 毫秒一帧）", 24, INK).next_to(mi, DOWN, buff=0.15)
        self.say("再每 10 毫秒切一帧，算这一小段里各个频率（音的高低）有多强。",
                 FadeIn(mi), FadeIn(ya), FadeIn(xa), run_time=1.0, extra=0.3)
        sh = VGroup(lab("80 个频率通道", 26, INK), lab("× 3000 帧（30 秒）", 26, INK),
                    chip("[80, 3000]", OC, size=28, h=0.7), lab("叫 log-mel", 26, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        sh.move_to([3.7, 0.6, 0])
        self.say("80 个频率通道 × 3000 帧：30 秒变成一张 [80, 3000] 的表。",
                 FadeIn(sh, shift=LEFT * 0.15), run_time=0.9, extra=0.3)
        self.wipe()

        mi2 = img(MEL_IMG, 2.2, 1.3).move_to([-5.3, 1.9, 0])
        ml = M("[80, 3000]", 22, INK).next_to(mi2, DOWN, buff=0.12)
        enc = mbox("编码器", 1.8, 1.0, VC, size=26).move_to([-2.4, 1.9, 0])
        n = 30
        strip = VGroup(*[Rectangle(width=0.15, height=1.1, stroke_width=0, fill_color=VC, fill_opacity=0.55) for _ in range(n)]
                       ).arrange(RIGHT, buff=0.04).move_to([2.9, 1.9, 0])
        stl = lab("1500 个位置，每个管 20 毫秒", 24, VC).next_to(strip, UP, buff=0.15)
        a1 = arrow(mi2.get_right(), enc.get_left()); a2 = arrow(enc.get_right(), strip.get_left())
        self.say("编码器把这张表变成 1500 个位置，每个位置管 20 毫秒。",
                 FadeIn(mi2), FadeIn(ml), GrowArrow(a1), FadeIn(enc), GrowArrow(a2), FadeIn(strip), FadeIn(stl), run_time=1.2, extra=0.3)
        pick = strip[12].copy().set_fill(OC, 1)
        vec = chip("[ " + ", ".join(n2(float(v)) for v in VEC[:3]) + ", … , " + n2(float(VEC[4])) + " ]", OC, size=26, h=0.66)
        vec.move_to([1.0, 0.0, 0])
        vl = lab("一个向量 = 一串数；这里 768 个数，叫 768 维", 26, INK).next_to(vec, DOWN, buff=0.22)
        va = arrow(strip[12].get_bottom(), vec.get_top(), color=OC)
        self.say("每个位置是一个向量，就是一串数：这里每串 768 个，叫 768 维。",
                 FadeIn(pick), GrowArrow(va), FadeIn(vec), FadeIn(vl), run_time=1.0, extra=0.3)
        shp = chip("[1500, 768]", VC, size=28, h=0.7).move_to([-4.4, -1.3, 0])
        goal = VGroup(lab("这一集：", 28, INK, weight=BOLD), lab("1500 个向量  →  “今天天气很好”", 28, OC, weight=BOLD)
                      ).arrange(RIGHT, buff=0.25).move_to([0, -2.05, 0])
        self.say("合起来是 [1500, 768]。这一集要做的：把它变成一行文字。",
                 FadeIn(shp), FadeIn(goal, shift=UP * 0.1), run_time=1.0, extra=0.5)
        self.wipe()
        cd = card("这一集的路线", [("①  对齐难题：哪段声音对哪个字？", INK), ("②  CTC：加一个空白符，对所有走法求和", INK),
                                 ("③  Whisper：解码器边写边“回头听”", INK), ("④  流式识别与大模型 ASR", INK),
                                 ("⑤  评测：WER 与 CER", INK)], QC).move_to([0, 0.25, 0])
        self.show_card("这一集分五步走。", cd, extra=2.0)

    # ================================================================ 2
    def s_align(self):
        self.section("对齐难题：哪段声音对哪个字", "2")
        seg = X[S0:S0 + 6400]
        wv = envelope(seg, -5.8, -1.0, 1.0, 1.1, QC)
        wl = lab("一段声音（0.4 秒）", 26, QC).move_to([-3.4, 2.5, 0])
        plus = M("+", 36, INK).move_to([0.2, 1.0, 0])
        txt = VGroup(lab("文字：", 30, INK), lab("你好", 40, OC, weight=BOLD)).arrange(RIGHT, buff=0.2).move_to([2.8, 1.0, 0])
        no = lab("没有任何时间标记", 26, RED).move_to([0, -1.0, 0])
        self.sayq("训练数据只给一段声音和文字“你好”，没写“你”从第几毫秒开始。",
                  ([FadeIn(wv), FadeIn(wl), FadeIn(plus), FadeIn(txt)], 1.0), ([FadeIn(no, shift=UP * 0.1)], 0.6), extra=0.3)
        self.wipe()

        cwid, cgap = 0.46, 0.05
        x_start = -4.6

        def strip_row(y, kinds=None):
            g = VGroup()
            for i in range(NIHAO_POS):
                k = 0 if kinds is None else kinds[i]
                col = [XC, QC, OC][k] if kinds is not None else VC
                r = RoundedRectangle(corner_radius=0.05, width=cwid, height=0.56, stroke_color=col, stroke_width=1.5,
                                     fill_color=col, fill_opacity=0.12 if (kinds is not None and k == 0) else 0.35)
                r.move_to([x_start + i * (cwid + cgap), y, 0])
                if kinds is not None and k > 0:
                    g.add(VGroup(r, T("你好"[k - 1], 22, INK).move_to(r)))
                else:
                    g.add(VGroup(r))
            return g
        top = strip_row(2.0)
        tl = lab("20 个位置", 24, VC).next_to(top, LEFT, buff=0.25)
        tt = lab("0.4 秒 ÷ 20 毫秒 = 20 个位置", 24, VC).next_to(top, UP, buff=0.15)
        chars = VGroup(mbox("你", 0.8, 0.75, OC, size=30), mbox("好", 0.8, 0.75, OC, size=30)).arrange(RIGHT, buff=2.5).move_to([0.2, 0.2, 0])
        qs = VGroup(*[DashedLine(chars[i].get_top(), top[k][0].get_bottom(), color=INK, stroke_width=2)
                      for i, k in ((0, 4), (0, 8), (1, 12), (1, 16))])
        qm = VGroup(*[M("?", 30, RED).move_to(q.get_center() + RIGHT * 0.22) for q in qs])
        self.sayq("0.4 秒是 20 个位置，却只有 2 个字：哪几个位置是“你”？",
                  ([FadeIn(top), FadeIn(tl), FadeIn(tt), FadeIn(chars)], 0.8), ([Create(qs), FadeIn(qm)], 0.8), extra=0.5)
        ra = strip_row(0.95, ALIGN_A)
        rb = strip_row(-0.35, ALIGN_B)
        la = lab("切法 A", 24, INK).next_to(ra, LEFT, buff=0.25)
        lb = lab("切法 B", 24, INK).next_to(rb, LEFT, buff=0.25)
        leg = lab("灰色 = 静音", 24, XC).move_to([4.4, -1.25, 0])
        self.say("切法 A：前 3 个位置静音，然后 7 个“你”、8 个“好”，最后 2 个静音。",
                 FadeOut(chars), FadeOut(qs), FadeOut(qm), FadeIn(ra), FadeIn(la), FadeIn(leg), run_time=1.0, extra=0.5)
        bd = VGroup(DashedLine([x_start + 9.5 * (cwid + cgap), 1.35, 0], [x_start + 9.5 * (cwid + cgap), 0.55, 0], color=RED, stroke_width=3),
                    DashedLine([x_start + 11.5 * (cwid + cgap), 0.05, 0], [x_start + 11.5 * (cwid + cgap), -0.75, 0], color=RED, stroke_width=3))
        self.say("切法 B 把边界往后挪两格，也说得通：“你”的尾音和“好”的开头本来就连着。",
                 FadeIn(rb), FadeIn(lb), Create(bd), run_time=1.0, extra=0.5)
        defn = VGroup(lab("对齐", 30, OC, weight=BOLD), lab("= 每个位置对应哪个字（或静音）", 28, INK)).arrange(RIGHT, buff=0.2).move_to([0, -1.9, 0])
        self.say("每个位置对应哪个字或静音，这就叫对齐。数据里没有它。",
                 FadeIn(defn, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()

        big = VGroup(lab("人工逐个位置标注？", 30, INK, weight=BOLD),
                     lab("68 万小时 × 3600 秒 × 每秒 50 个位置", 30, OC),
                     M("= 122,400,000,000", 32, RED),
                     lab("约 1224 亿个位置，标不起", 28, RED)).arrange(DOWN, buff=0.3).move_to([0, 0.4, 0])
        self.sayq("人工逐个标？Whisper 的训练音频有 68 万小时，约 1224 亿个位置。",
                  ([FadeIn(big[0])], 0.5), ([FadeIn(big[1:], shift=UP * 0.1)], 0.8), extra=0.5)
        self.wipe()

        r1 = row(["你", "你", "你", "好", "好", "好"], 1.9, x=-2.0)
        r1b = row(["你", "好"], 0.75, OC, x=-2.0)
        l1 = lab("合并相邻重复", 24, OC).next_to(r1b, RIGHT, buff=0.5)
        self.say("最朴素的想法：每个位置都写一个字，再把相邻的重复合并。",
                 FadeIn(r1), TransformFromCopy(r1, r1b), FadeIn(l1), run_time=1.1, extra=0.3)
        p1 = VGroup(lab("麻烦 1：静音的位置写什么？", 26, RED), lab("麻烦 2：", 26, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        p1.move_to([-3.4, -0.75, 0])
        r2 = row(["谢", "谢", "谢", "谢"], -1.3, x=1.5, w=0.6, h=0.6, size=26)
        ar2 = arrow(r2.get_right(), r2.get_right() + RIGHT * 0.9, color=RED)
        r2b = row(["谢"], -1.3, RED, w=0.6, h=0.6, size=26).next_to(ar2, RIGHT, buff=0.15)
        r2.next_to(p1[1], RIGHT, buff=0.3)
        ar2 = arrow(r2.get_right(), r2.get_right() + RIGHT * 0.9, color=RED)
        r2b.next_to(ar2, RIGHT, buff=0.15)
        self.say("但有两个麻烦：静音位置写什么？“谢谢”也会被合并成一个“谢”。",
                 FadeIn(p1), FadeIn(r2), GrowArrow(ar2), FadeIn(r2b), run_time=1.0, extra=0.5)
        self.wipe()
        routes = VGroup(lab("①  CTC：加一个空白符，对所有可能的对齐求和", 28, QC, weight=BOLD),
                        lab("②  编码器-解码器：让交叉注意力自己学对齐", 28, OC, weight=BOLD),
                        lab("③  Transducer：边读声音边决定出不出字", 28, VC, weight=BOLD)).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        routes.move_to([0, 0.4, 0])
        self.say("主流有三条路绕开逐帧标注。先看第一条：CTC。",
                 LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in routes], lag_ratio=0.3), run_time=1.4, extra=0.8)
        self.wipe()
        self.show_card("小结一下对齐难题。", recap(
            "对齐 = 每个位置（20 毫秒）对应哪个字或静音",
            "数据只给整句文字，边界本来就模糊，人工标不起",
            "三条路：CTC、编码器-解码器、Transducer"), extra=1.5)

    # ================================================================ 3
    def s_rules(self):
        self.section("CTC 的规则：空白符 ε", "3")
        vc = VGroup(chip("ε", XC, size=30, h=0.72, pad=0.3), chip("你", OC, size=30, mono=False, h=0.72, pad=0.3),
                    chip("好", OC, size=30, mono=False, h=0.72, pad=0.3)).arrange(RIGHT, buff=0.3).move_to([1.2, 2.3, 0])
        vl = lab("词表：", 26, INK).next_to(vc, LEFT, buff=0.3)
        vd = lab("词表 = 模型能写出的全部符号；ε 是空白，意思是“这里不写字”", 24, INK).move_to([0, 1.45, 0])
        self.say("CTC 的办法：词表里加一个空白符 ε，意思是“这个位置不写字”。",
                 FadeIn(vl), FadeIn(vc), FadeIn(vd), run_time=1.0, extra=0.3)
        r1 = row(["你", "你", "ε", "好", "好", "ε"], 0.5, x=-1.0)
        l1 = lab("一条路径", 24, QC).next_to(r1, LEFT, buff=0.4)
        self.say("每个位置挑一个符号，连起来叫一条路径。",
                 FadeIn(r1, shift=UP * 0.1), FadeIn(l1), run_time=0.9)
        r2 = row(["你", "ε", "好", "ε"], -0.65, x=-1.0)
        a2 = lab("① 合并相邻重复", 24, OC).next_to(r2, RIGHT, buff=0.5)
        self.say("路径变文字分两步。第一步：相邻的重复只留一个。",
                 TransformFromCopy(r1, r2), FadeIn(a2), run_time=1.0, extra=0.3)
        r3 = row(["你", "好"], -1.8, OC, x=-1.0)
        a3 = lab("② 删掉所有 ε", 24, OC).next_to(r3, RIGHT, buff=0.5).align_to(a2, LEFT)
        self.say("第二步：删掉所有 ε。得到“你好”。",
                 TransformFromCopy(r2, r3), FadeIn(a3), run_time=1.0, extra=0.3)
        self.wipe()

        L = -3.4
        x1 = row(["谢", "谢", "谢"], 1.6, x=L)
        x1b = row(["谢"], 0.3, RED, x=L)
        bad = lab("没有 ε：只剩一个“谢”", 24, RED).next_to(x1b, DOWN, buff=0.25)
        self.say("为什么要 ε？没有它，“谢 谢 谢”合并后只剩一个“谢”。",
                 FadeIn(x1), TransformFromCopy(x1, x1b), FadeIn(bad), run_time=1.1, extra=0.3)
        R = 3.4
        y1 = row(["谢", "谢", "ε", "谢"], 1.6, x=R)
        y2 = row(["谢", "ε", "谢"], 0.3, x=R)
        y3 = row(["谢", "谢"], -1.0, OC, x=R)
        good = lab("ε 把两个“谢”隔开；先合并、再删 ε", 24, VC).next_to(y3, DOWN, buff=0.25)
        self.sayq("有 ε 隔开就行：谢 谢 ε 谢 → 谢 ε 谢 → 谢谢。顺序不能反。",
                  ([FadeIn(y1)], 0.5), ([TransformFromCopy(y1, y2)], 0.8), ([TransformFromCopy(y2, y3), FadeIn(good)], 0.8), extra=0.5)
        self.wipe()
        z = row(["ε", "ε", "你", "你", "ε", "ε", "ε", "好", "ε", "ε"], 1.6, w=0.66, h=0.64, size=26, buff=0.1)
        zb = row(["你", "好"], 0.2, OC)
        za = arrow(z.get_bottom(), zb.get_top(), color=INK)
        zl = lab("静音、过渡的位置都写 ε：模型不必每个位置都出字", 26, INK).move_to([0, -1.0, 0])
        self.say("ε 还能吸收静音：开头、中间、结尾的空档都写 ε。",
                 FadeIn(z), GrowArrow(za), FadeIn(zb), FadeIn(zl), run_time=1.1, extra=0.5)
        self.wipe()

        # ---- probability distribution of one position
        bars = VGroup()
        for i, (c, p) in enumerate(zip(CTC_V, YP[0])):
            b = hbar(4.0 * p, XC if c == "ε" else OC, h=0.5).move_to([-3.6, 1.6 - 0.75 * i, 0], aligned_edge=LEFT)
            bars.add(VGroup(sym(c, 28).next_to(b, LEFT, buff=0.3).set_x(-4.0), b,
                            M(f"{p:.1f}", 26, INK).next_to(b, RIGHT, buff=0.2)))
        bl = lab("第 1 个位置的输出", 26, INK).move_to([-2.5, 2.55, 0])
        sm = VGroup(lab("概率分布：", 26, OC, weight=BOLD), lab("每个符号一个 0~1 的数", 26, INK),
                    M("0.2 + 0.7 + 0.1 = 1", 28, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.6, 1.0, 0])
        self.say("模型在每个位置输出一个概率分布：每个符号一个 0 到 1 的数，加起来是 1。",
                 FadeIn(bl), FadeIn(bars, lag_ratio=0.2), FadeIn(sm, shift=LEFT * 0.1), run_time=1.2, extra=0.5)
        self.wipe()

        ptab, pcells = self.make_ptab()
        ptab.shift(RIGHT * 0.0)
        pnote = lab("每一列加起来都是 1", 24, OC).move_to([px(1.5), ROWY[2] - 0.75, 0])
        self.say("为了能手算，只用 4 个位置。整张概率表如左：每一列是一个分布。",
                 FadeIn(ptab), FadeIn(pnote), run_time=1.0, extra=0.5)
        path = [1, 0, 2, 0]
        hls = VGroup(*[SurroundingRectangle(pcells[path[t]][t], color=VC, buff=0.04, stroke_width=4) for t in range(4)])
        pr = VGroup(lab("路径  你 ε 好 ε  的概率：", 26, INK),
                    M("0.7 × 0.5 × 0.6 × 0.6 = 0.126", 28, VC)).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([2.6, 1.95, 0])
        self.say("一条路径的概率：每个位置各选各的，把选中的概率相乘。你 ε 好 ε 是 0.126。",
                 Create(hls), FadeIn(pr, shift=LEFT * 0.1), run_time=1.0, extra=0.8)
        ps = VGroup()
        for i, (pth, pv) in enumerate((("你ε好ε", "0.126"), ("你你好ε", "0.076"), ("你ε好好", "0.063"), ("ε你ε好", "0.005"))):
            yy = 0.75 - i * 0.5
            for j, c in enumerate(pth):
                ps.add(sym(c, 26).move_to([0.8 + j * 0.55, yy, 0]))
            ps.add(M(pv, 26, OC).move_to([3.6, yy, 0]))
        ps.add(lab("…… 共 15 条", 24, INK).move_to([1.6, 0.75 - 4 * 0.5, 0]))
        fm = VGroup(lab("P(你好) = 这 15 条路径的概率之和", 26, OC, weight=BOLD)).move_to([2.6, -1.95, 0])
        self.say("4 个位置里，能变成“你好”的路径共 15 条。P(你好) 是它们之和。",
                 FadeOut(pnote), FadeIn(ps, shift=UP * 0.1), FadeIn(fm), run_time=1.0, extra=0.8)
        self.wipe()
        cnt = VGroup(lab(f"4 个位置、2 个字：{n_align(4, 2)} 条", 28, INK),
                     lab(f"8 个位置、2 个字：{n_align(8, 2)} 条", 28, INK),
                     lab(f"1500 个位置、150 个字：一个 {BIGDIG} 位数", 28, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        cnt.move_to([0, 0.6, 0])
        self.sayq(f"路径数涨得飞快：8 个位置就 210 条；真实一句话是个 {BIGDIG} 位数。",
                  ([FadeIn(cnt[:2], shift=UP * 0.1)], 0.8), ([FadeIn(cnt[2], shift=UP * 0.1)], 0.6), extra=0.5)
        self.wipe()
        self.show_card("小结一下 CTC 的规则。", recap(
            "词表多一个空白 ε：这个位置不写字",
            "路径 → 文字：先合并相邻重复，再删掉 ε",
            "一条路径的概率 = 各位置概率相乘",
            "P(文字) = 所有能变成它的路径之和"), extra=1.5)

    def make_ptab(self):
        """4-position probability table on the left, rows aligned with grid rows 0..2."""
        heads = VGroup(*[M(f"t={t + 1}", 22, INK).move_to([px(t), 2.75, 0]) for t in range(4)])
        rl = VGroup(*[sym(v, 26).move_to([PX0 - 0.75, ROWY[i], 0]) for i, v in enumerate(CTC_V)])
        cells = [[None] * 4 for _ in range(3)]
        g = VGroup(heads, rl)
        for i in range(3):
            for t in range(4):
                c = cell(f"{YP[t, i]:.1f}", PCW, PCH, fill=tint(OC, YP[t, i] * 0.8), stroke=OC, size=22)
                c.move_to([px(t), ROWY[i], 0])
                cells[i][t] = c
                g.add(c)
        return g, cells

    # ================================================================ 4
    def make_grid(self, filled_upto=-1):
        """α grid: rows = 5 states, columns = 4 positions. Returns (group, cells, labels)."""
        heads = VGroup(*[M(f"t={t + 1}", 22, INK).move_to([gx(t), 2.75, 0]) for t in range(4)])
        rl = VGroup(*[sym(s, 26).move_to([GX0 - 0.85, ROWY[i], 0]) for i, s in enumerate(STATES)])
        cells = [[None] * 4 for _ in range(5)]
        g = VGroup(heads, rl)
        for s in range(5):
            for t in range(4):
                c = self.acell(t, s) if t <= filled_upto else cell("", GW, GH, fill=PANEL2, stroke=LINE, size=22)
                c.move_to([gx(t), ROWY[s], 0])
                cells[s][t] = c
                g.add(c)
        return g, cells

    def acell(self, t, s, col=VC):
        v = ALPHA[t, s]
        c = cell(ASTR[t][s], GW, GH, fill=tint(col, min(1, 0.25 + v * 1.4)) if v > 0 else PANEL2,
                 stroke=col if v > 0 else LINE, size=22)
        return c.move_to([gx(t), ROWY[s], 0])

    def fill_anims(self, cells, t, ss):
        out = []
        for s in ss:
            nc = self.acell(t, s)
            out.append(ReplacementTransform(cells[s][t], nc))
            cells[s][t] = nc
        return out

    def src_arrows(self, cells, t, s):
        """arrows from the allowed source cells in column t-1 into (t, s)"""
        g = VGroup()
        tgt = cells[s][t]
        for d, col in ((0, QC), (1, VC), (2, OC)):
            if s - d < 0:
                continue
            if d == 2 and not (EXT[s] != 0 and EXT[s] != EXT[s - 2]):
                continue
            src = cells[s - d][t - 1]
            g.add(Arrow(src.get_right(), tgt.get_left(), buff=0.04, color=col, stroke_width=3.5,
                        max_tip_length_to_length_ratio=0.3, tip_length=0.14))
        return g

    def s_fwd(self):
        self.section("CTC 前向算法：一格一格填表", "4")
        ptab, pcells = self.make_ptab()
        pl = lab("每个位置的概率 p", 24, OC).move_to([px(1.5), ROWY[2] - 0.72, 0])
        grid, cells = self.make_grid()
        heads, rl = grid[0], grid[1]
        ext = lab("目标“你好”插上 ε：ε 你 ε 好 ε，共 5 个状态", 26, INK).move_to([0, -1.2, 0])
        self.sayq("不枚举怎么求和？左边是概率表；把“你好”前后和中间插上 ε，得 5 个状态。",
                  ([FadeIn(ptab), FadeIn(pl)], 0.8), ([FadeIn(rl, lag_ratio=0.2), FadeIn(ext)], 0.8), extra=0.3)
        route = [1, 2, 3, 4]                               # 你 ε 好 ε
        dots = VGroup(*[Dot(cells[route[t]][t].get_center(), radius=0.09, color=VC) for t in range(4)])
        rline = VMobject(stroke_color=VC, stroke_width=4).set_points_as_corners([d.get_center() for d in dots])
        rtx = lab("例：路径 你 ε 好 ε = 一条从左到右的路线", 26, VC).move_to([0, -1.2, 0])
        self.sayq("画成一张表：行是 5 个状态，列是 4 个位置。每条路径都是从左走到右的一条路线。",
                  ([FadeIn(heads), FadeIn(VGroup(*[cells[s][t] for s in range(5) for t in range(4)]))], 0.8),
                  ([FadeOut(ext), FadeIn(dots), Create(rline), FadeIn(rtx)], 1.0), extra=0.5)
        amean = VGroup(lab("格子里的数 α：", 26, OC, weight=BOLD),
                       lab("所有走到这一格的路线，概率加起来", 26, INK)).arrange(RIGHT, buff=0.2).move_to([0, -1.2, 0])
        aml2 = lab("像数地图上走到每个路口的走法：只靠前一列的结果", 24, INK).move_to([0, -1.85, 0])
        self.say("每格存一个数 α：所有走到这一格的路线的概率之和。像数走到路口的走法。",
                 FadeOut(dots), FadeOut(rline), FadeOut(rtx), FadeIn(amean), FadeIn(aml2), run_time=0.9, extra=0.8)
        # moves, shown into (t=3, 好)
        mv = self.src_arrows(cells, 2, 3)
        tg = SurroundingRectangle(cells[3][2], color=OC, buff=0.05, stroke_width=3)
        mvl = VGroup(fline("", "→", QC, 26), lab("停在原行", 24, QC), fline("", "↘", VC, 26), lab("下移一行", 24, VC),
                     fline("", "↘↘", OC, 26), lab("跳过一个 ε，下移两行", 24, OC)).arrange(RIGHT, buff=0.18).move_to([0, -1.2, 0])
        self.say("从前一列走过来只有三种走法：停在原行、下移一行、跳过一个 ε 下移两行。",
                 FadeOut(amean), FadeOut(aml2), Create(tg), GrowFromEdge(mv, LEFT), FadeIn(mvl), run_time=1.0, extra=0.8)
        sk = VGroup(lab("跳过 ε 只在两个不同的字之间允许", 26, RED, weight=BOLD),
                    lab("目标若是“谢谢”，中间的 ε 不能跳：否则两个“谢”会被合并", 24, INK)).arrange(DOWN, buff=0.12).move_to([0, -2.0, 0])
        self.say("跳过 ε 只在两个不同的字之间允许；“谢谢”中间的 ε 跳了就会被合并。",
                 FadeIn(sk, shift=UP * 0.1), run_time=0.8, extra=0.8)

        # ---- column 1
        rows01 = VGroup(SurroundingRectangle(pcells[0][0], color=VC, buff=0.04), SurroundingRectangle(pcells[1][0], color=VC, buff=0.04))
        c1 = VGroup(fline("开头 ε：", "0.2", VC, 24), fline("你：", "0.7", VC, 24),
                    lab("其余 0：第 1 个位置还走不到后面的状态", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([0, -1.6, 0])
        self.say("第 1 列：路线只能从开头的 ε 或“你”起步，值就是 0.2 和 0.7，其余是 0。",
                 FadeOut(mvl), FadeOut(sk), FadeOut(mv), FadeOut(tg), *self.fill_anims(cells, 0, range(5)), Create(rows01), FadeIn(c1), run_time=1.0, extra=0.8)

        def step(text, t, s, prefix, formula, extra=0.8, rule=False):
            mv_ = self.src_arrows(cells, t, s)
            fl = fline(prefix, formula, OC, 26).move_to([0, -1.55, 0])
            if rule:
                fl = VGroup(fline("每格 =", "(来路的 α 相加) × 本位置的 p", INK, 26), fl).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([0, -1.6, 0])
            ph = VGroup(*[SurroundingRectangle(pcells[EXT[s]][t], color=OC, buff=0.04, stroke_width=3)])
            self.say(text, *self.fill_anims(cells, t, [s]), GrowFromEdge(mv_, LEFT), FadeIn(fl), Create(ph), run_time=0.9, extra=extra)
            return VGroup(mv_, fl, ph)

        self.play_more(FadeOut(c1), FadeOut(rows01), run_time=0.3)
        g1 = step("规则：来路的 α 相加，再乘本位置的概率。第 2 列 ε 行：0.2 × 0.5 = 0.1。", 1, 0, "ε：", "0.2 × 0.5 = 0.1", extra=1.2, rule=True)
        self.play_more(FadeOut(g1), run_time=0.3)
        g2 = step("“你”行：原行 0.7，加上一行 0.2，再乘 0.3 = 0.27。", 1, 1, "你：", "(0.7 + 0.2) × 0.3 = 0.27")
        self.play_more(FadeOut(g2), run_time=0.3)
        g3 = step("中间 ε：原行是 0，上一行“你”0.7，乘 0.5 = 0.35。", 1, 2, "中间 ε：", "(0 + 0.7) × 0.5 = 0.35")
        self.play_more(FadeOut(g3), run_time=0.3)
        mv4 = self.src_arrows(cells, 1, 3)
        f4 = VGroup(fline("好：", "(0 + 0 + 0.7) × 0.2 = 0.14", OC, 26),
                    lab("末尾 ε：两步走不到这么远，还是 0", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([0, -1.65, 0])
        ph4 = SurroundingRectangle(pcells[2][1], color=OC, buff=0.04, stroke_width=3)
        self.say("“好”：可以从“你”跳过 ε 过来，0.7 × 0.2 = 0.14；末尾 ε 还是 0。",
                 *self.fill_anims(cells, 1, [3, 4]), GrowFromEdge(mv4, LEFT), FadeIn(f4), Create(ph4), run_time=0.9, extra=1.0)
        self.play_more(FadeOut(VGroup(mv4, f4, ph4)), run_time=0.3)

        # ---- column 3
        f5 = VGroup(fline("ε：", "0.1 × 0.3 = 0.03", OC, 24),
                    fline("你：", "(0.27 + 0.1) × 0.1 = 0.037", OC, 24),
                    fline("中间 ε：", "(0.35 + 0.27) × 0.3 = 0.186", OC, 24)).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0, -1.62, 0])
        self.say("第 3 列上面三格同样算：0.03、0.037、0.186。",
                 *self.fill_anims(cells, 2, [0, 1, 2]), FadeIn(f5, shift=UP * 0.1), run_time=1.0, extra=1.2)
        mv6 = self.src_arrows(cells, 2, 3)
        f6 = VGroup(fline("好：", "(0.14 + 0.35 + 0.27) × 0.6 = 0.456", OC, 24),
                    fline("末尾 ε：", "(0 + 0.14) × 0.3 = 0.042", OC, 24)).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([0, -1.55, 0])
        self.say("“好”三条来路都在，乘 0.6 得 0.456；末尾 ε 第一次有了值。",
                 FadeOut(f5), *self.fill_anims(cells, 2, [3, 4]), GrowFromEdge(mv6, LEFT), FadeIn(f6), run_time=1.0, extra=1.0)
        self.play_more(FadeOut(VGroup(mv6, f6)), run_time=0.3)

        # ---- column 4
        f7 = VGroup(fline("好：", "(0.456 + 0.186 + 0.037) × 0.3 = 0.2037", OC, 24),
                    fline("末尾 ε：", "(0.042 + 0.456) × 0.6 = 0.2988", OC, 24),
                    lab("上面三格：0.018、0.0067、0.1338", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0, -1.62, 0])
        self.say("第 4 列填完：0.018、0.0067、0.1338、0.2037、0.2988。",
                 *self.fill_anims(cells, 3, range(5)), FadeIn(f7, shift=UP * 0.1), run_time=1.0, extra=1.5)
        self.wipe()
        self.show_card("小结一下前向算法。", recap(
            "目标插 ε：“你好” → ε 你 ε 好 ε，5 个状态",
            "每格 α = 走到这里的所有路线概率之和",
            "来路：停留、下移一行、跳 ε（只在不同的字之间）",
            "α = 来路之和 × 本位置的概率，一列一列往右填"), extra=1.5)

    # ================================================================ 5
    def s_loss(self):
        self.section("CTC 的 loss 与解码", "5")
        ptab, pcells = self.make_ptab()
        grid, cells = self.make_grid(filled_upto=3)
        self.play_more(FadeIn(ptab), FadeIn(grid), run_time=0.6)
        hl = VGroup(SurroundingRectangle(cells[3][3], color=OC, buff=0.05, stroke_width=4),
                    SurroundingRectangle(cells[4][3], color=OC, buff=0.05, stroke_width=4))
        fin = VGroup(lab("合法终点：停在“好”或末尾 ε", 26, INK),
                     M(f"P(你好) = {ALPHA[3, 3]:.4f} + {ALPHA[3, 4]:.4f} = {P_CTC:.4f}", 28, OC)).arrange(DOWN, buff=0.18).move_to([0, -1.5, 0])
        self.say("合法终点是最后一列的“好”或末尾 ε：P = 0.2037 + 0.2988 = 0.5025。",
                 Create(hl), FadeIn(fin, shift=UP * 0.1), run_time=1.0, extra=1.0)
        self.wipe()

        lt = VGroup(lab("loss = −ln P", 30, OC, weight=BOLD),
                    lab("P 越大越好，所以训练让 −ln P 越小越好", 26, INK)).arrange(DOWN, buff=0.2).move_to([0, 2.3, 0])
        tbl = VGroup()
        for i, (pp, lv, col) in enumerate((("1", "0", VC), ("0.5", "0.693", INK), (f"{P_CTC:.4f}", f"{LOSS_CTC:.3f}", OC), ("0.1", "2.303", RED))):
            yy = 0.85 - 0.55 * i
            tbl.add(M(f"P = {pp}", 26, col).move_to([-1.6, yy, 0], aligned_edge=LEFT).set_x(-2.4),
                    M(f"−ln P = {lv}", 26, col).move_to([1.6, yy, 0]))
        self.sayq(f"训练要压低的叫 loss：−ln P。P = 1 时为 0，P 越小越大；玩具是 {LOSS_CTC:.3f}。",
                  ([FadeIn(lt), FadeIn(tbl[0:2])], 0.8), ([FadeIn(tbl[2:])], 0.8), extra=0.8)
        self.wipe()
        chk = VGroup(lab("暴力验算：3⁴ = 81 条路径", 28, INK),
                     lab(f"能合并成“你好”的：{N_PATHS} 条", 28, INK),
                     lab(f"它们的概率之和：{P_CTC:.4f} ✓", 28, VC)).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([0, 1.6, 0])
        self.say("验算：4 个位置、3 个符号，共 81 条路径；合法的 15 条加起来，也是 0.5025。",
                 FadeIn(chk, shift=UP * 0.1), run_time=1.0, extra=0.8)
        cost = VGroup(lab(f"玩具表：5 行 × 4 列 = {CELLS_TOY} 格", 26, INK),
                      lab(f"150 个字、1500 个位置：301 行 × 1500 列 = {CELLS_BIG:,} 格", 26, OC),
                      lab(f"枚举路径：一个 {BIGDIG} 位数", 26, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([0, -1.0, 0])
        self.say(f"填表只要 行数 × 列数 格：真实一句话约 45 万格，而枚举是 {BIGDIG} 位数。",
                 FadeIn(cost, shift=UP * 0.1), run_time=1.0, extra=1.0)
        self.wipe()

        # ---- decoding
        ptab, pcells = self.make_ptab()
        ptab.shift(RIGHT * 0.8)
        hls = VGroup(*[SurroundingRectangle(pcells[GREEDY[t]][t], color=VC, buff=0.04, stroke_width=4) for t in range(4)])
        gd = VGroup(lab("贪心解码：每个位置取概率最大的符号", 26, INK),
                    VGroup(*[sym(STATES[0] if g == 0 else CTC_V[g], 30) for g in GREEDY]).arrange(RIGHT, buff=0.35),
                    lab("→ 合并、删 ε → 你好", 26, VC)).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([3.0, 1.3, 0])
        self.say("识别时要反过来：给定音频，找最可能的文字。最简单的是贪心：每个位置取最大。",
                 FadeIn(ptab), Create(hls), FadeIn(gd), run_time=1.0, extra=0.5)
        self.wipe()
        gt = VGroup(lab("反例：2 个位置，每个位置 ε 0.6、好 0.4", 26, INK),
                    lab("贪心：ε ε → 空串", 26, RED),
                    M(f"P(空) = 0.6 × 0.6 = {G_EMPTY:.2f}", 26, RED),
                    lab("但“好”有三条路径：好ε、ε好、好好", 26, VC),
                    M(f"P(好) = 0.24 + 0.24 + 0.16 = {G_HAO:.2f}", 26, VC)).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        gt.move_to([0, 0.6, 0])
        self.sayq("但最可能的路径 ≠ 最可能的文字。看 2 个位置的反例：贪心得到空串，0.36。",
                  ([FadeIn(gt[0])], 0.5), ([FadeIn(gt[1:3], shift=UP * 0.1)], 0.7), extra=0.5)
        self.say("“好”的三条路径单看都小，加起来却是 0.64：贪心选错了。",
                 FadeIn(gt[3:], shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()
        bs = VGroup(lab("前缀 beam search", 28, OC, weight=BOLD),
                    lab("每一步只保留最好的几个“文字前缀”，并把得到同一前缀的路径概率合并", 24, INK),
                    lab("第 1 个位置后：空串 0.6，“好” 0.4", 26, INK),
                    lab("第 2 个位置后：空串 0.36，“好” 0.4 × 1 + 0.6 × 0.4 = 0.64", 26, VC),
                    lab("还可以给每个前缀加上外部语言模型的分数", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([0, 0.5, 0])
        self.sayq("所以用前缀 beam search：同一文字前缀的概率合并，只留最好几个，还能加语言模型分。",
                  ([FadeIn(bs[:2], shift=UP * 0.1)], 0.7), ([FadeIn(bs[2:4], shift=UP * 0.1)], 0.8), ([FadeIn(bs[4], shift=UP * 0.1)], 0.5), extra=0.8)
        self.wipe()
        ci = VGroup(M("P(路径) = p₁ × p₂ × p₃ × p₄", 28, INK),
                    lab("每个位置只看音频，不看自己已经写了什么", 26, RED)).arrange(DOWN, buff=0.25).move_to([0, 1.8, 0])
        hm = VGroup(M("tiān qì", 28, INK), M("→", 28, INK), lab("天气 ✓", 28, VC), lab("天汽 ✗", 28, RED)).arrange(RIGHT, buff=0.45)
        hm.move_to([0, 0.3, 0])
        fx = lab("补救：外接语言模型打分，或换成带解码器的模型", 26, OC).move_to([0, -1.0, 0])
        self.say("CTC 的硬伤：各位置互相独立，不看自己写过什么。",
                 FadeIn(ci, shift=UP * 0.1), run_time=0.9, extra=0.5)
        self.say("同音字就容易错：“天气”写成“天汽”，要靠语言模型纠正。",
                 FadeIn(hm, shift=UP * 0.1), FadeIn(fx), run_time=0.9, extra=0.5)
        self.wipe()
        self.show_card("小结一下 CTC 的训练与解码。", recap(
            "训练只要整句文字：让 P(正确文字) 变大，loss = −ln P",
            "填表的格数 = 状态数 × 位置数，代替指数级的枚举",
            "解码用前缀 beam search，贪心只是近似",
            "各位置独立，没有内置语言模型"), extra=1.5)
        self.wipe()
        self.show_card("面试这样答 CTC。", interview(
            "加空白 ε；路径先合并重复再删 ε；loss = −ln Σ 合法路径概率",
            "α 递推：停留 + 前进 + 跳 ε（仅相邻字不同），乘本帧概率",
            "条件独立假设：常配外部语言模型做前缀 beam search"), extra=2.0)

    # ================================================================ 6
    def s_wh1(self):
        self.section("Whisper（上）：解码器与交叉注意力", "6")
        enc = Rectangle(width=1.1, height=3.2, stroke_color=VC, stroke_width=2, fill_color=VC, fill_opacity=0.25).move_to([-5.6, 0.7, 0])
        el = VGroup(lab("编码器输出", 24, VC), M("[1500, 768]", 22, INK)).arrange(DOWN, buff=0.1).next_to(enc, DOWN, buff=0.15)
        dec = RoundedRectangle(corner_radius=0.12, width=3.6, height=3.2, stroke_color=PURPLE, stroke_width=2,
                               fill_color=PURPLE, fill_opacity=0.08).move_to([-2.6, 0.7, 0])
        dl = lab("解码器", 26, PURPLE, weight=BOLD).next_to(dec, DOWN, buff=0.15)

        toks = VGroup(chip("开头", XC, size=24, mono=False, h=0.6), *[chip(t, VC, size=24, h=0.6) for t in ("the", "cat", "sat")])
        toks.arrange(RIGHT, buff=0.3).move_to([2.9, 2.3, 0])
        ta = VGroup(*[CurvedArrow(toks[i].get_bottom() + DOWN * 0.05, toks[i + 1].get_bottom() + DOWN * 0.05, angle=0.9, color=OC,
                                  stroke_width=2.5, tip_length=0.14) for i in range(3)])
        tal = lab("写出一个，接到末尾，再写下一个", 24, OC).move_to([2.9, 1.2, 0])
        self.say("第二条路：编码器读出 1500 个向量，解码器像 GPT 一样一次写一个 token。",
                 FadeIn(enc), FadeIn(el), FadeIn(dec), FadeIn(dl), LaggedStart(*[FadeIn(t) for t in toks], lag_ratio=0.25), Create(ta), FadeIn(tal), run_time=1.4, extra=0.3)
        td = VGroup(lab("token = 文字切成的小块", 26, INK, weight=BOLD), lab("英文多是一个词或半个词", 24, INK),
                    lab(f"Whisper 的词表有 {VOCAB:,} 个 token", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([2.9, -0.6, 0])
        self.say(f"token 是文字切成的小块，英文多是一个词或半个词；Whisper 词表有 {VOCAB} 个。",
                 FadeIn(td, shift=UP * 0.1), run_time=0.9, extra=0.5)
        self.wipe(keep=[enc, el, dec, dl])
        subs = VGroup(mbox("MLP", 3.2, 0.7, XC, size=24), mbox("交叉注意力", 3.2, 0.7, VC, size=24),
                      mbox("因果自注意力", 3.2, 0.7, QC, size=24)).arrange(DOWN, buff=0.3).move_to(dec)
        rep = lab(f"× {DEC_L} 层", 26, PURPLE, weight=BOLD).next_to(dec, UP, buff=0.12).align_to(dec, RIGHT)
        cz = VGroup(lab("因果 = 只能看前面", 26, QC, weight=BOLD), lab("写第 3 个 token 时", 24, INK),
                    lab("只看第 1、2 个，不能偷看答案", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([2.9, 1.7, 0])
        self.sayq("每层三块：因果自注意力只看已写的 token，再加交叉注意力和 MLP，共 12 层。",
                  ([LaggedStart(*[FadeIn(s) for s in subs[::-1]], lag_ratio=0.25), FadeIn(rep)], 1.2),
                  ([FadeIn(cz, shift=LEFT * 0.1)], 0.6), extra=0.5)
        kv = arrow(enc.get_right(), subs[1].get_left(), color=VC)
        kvl = lab("音频", 22, VC).next_to(kv, UP, buff=0.08)
        xz = VGroup(lab("交叉注意力 = 对齐", 26, VC, weight=BOLD), lab("每写一个 token，回头在 1500 个", 24, INK),
                    lab("音频位置里找该听的那几帧", 24, INK), lab("像听写时回放录音的那一小段", 24, OC)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([2.9, -0.8, 0])
        self.say("交叉注意力负责对齐：每写一个 token，回头在音频里找该听的那几帧。",
                 GrowArrow(kv), FadeIn(kvl), FadeIn(xz, shift=LEFT * 0.1), run_time=1.0, extra=0.8)
        self.wipe()

        # ---- toy cross-attention
        cols = [-4.9, -2.9, -0.6, 1.6, 4.1]
        hd = VGroup(*[lab(t, 24, c).move_to([x, 1.75, 0]) for t, c, x in
                      zip(["音频位置", "key", "q · key", "权重", "value"], [INK, KC, INK, SC, VC], cols)])
        qch = VGroup(lab("文字这边的 query：", 26, QC), M("q = [1, 2]", 28, QC)).arrange(RIGHT, buff=0.2).move_to([0, 2.55, 0])
        R = []
        for i in range(3):
            yy = 1.05 - 0.68 * i
            kk = XK[i].astype(int); vv = XV[i].astype(int)
            R.append([lab(f"位置 {i + 1}", 24, INK).move_to([cols[0], yy, 0]),
                      M(f"[{kk[0]}, {kk[1]}]", 26, KC).move_to([cols[1], yy, 0]),
                      M(f"1×{kk[0]} + 2×{kk[1]} = {int(XS[i])}", 26, INK).move_to([cols[2], yy, 0]),
                      M(f"{XW[i]:.2f}", 26, SC).move_to([cols[3], yy, 0]),
                      M(f"[{vv[0]}, {vv[1]}]", 26, VC).move_to([cols[4], yy, 0])])
        self.say("最小例子：3 个音频位置，每个有一个 key 和一个 value；文字这边有一个 query。",
                 FadeIn(qch), FadeIn(hd[0]), FadeIn(hd[1]), FadeIn(hd[4]),
                 *[FadeIn(R[i][j]) for i in range(3) for j in (0, 1, 4)], run_time=1.0, extra=0.5)
        self.say("query 和每个 key 做点积，就是对应位置相乘再相加：得到 1、2、3。",
                 FadeIn(hd[2]), *[FadeIn(R[i][2], shift=RIGHT * 0.1) for i in range(3)], run_time=0.9, extra=0.5)
        sm = VGroup(lab("softmax：取 e 的次方，再除以总和", 24, SC),
                    VGroup(M("e¹ : e² : e³ = 2.72 : 7.39 : 20.09", 24, SC), T("总和", 24, SC), M("30.19", 24, SC)).arrange(RIGHT, buff=0.2)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0, -1.15, 0])
        self.say("softmax 把分数变成加起来为 1 的权重：0.09、0.24、0.67。",
                 FadeIn(hd[3]), *[FadeIn(R[i][3]) for i in range(3)], FadeIn(sm, shift=UP * 0.1), run_time=1.0, extra=1.0)
        out = VGroup(lab("输出 = 按权重把 value 加起来", 24, OC),
                     M("0.09×[1,0] + 0.24×[0,1] + 0.67×[1,1] = [0.76, 0.91]", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([0, -1.15, 0])
        self.say("输出 = 按权重把 value 加起来：[0.76, 0.91]，主要来自最像的第 3 个位置。",
                 FadeOut(sm), FadeIn(out, shift=UP * 0.1), run_time=0.9, extra=1.0)
        self.wipe()
        shp = VGroup(fline("Q：", "[1, 64]", QC, 26), fline("K、V：", "[1500, 64]", KC, 26),
                     fline("分数 Q·Kᵀ / √64：", "[1, 1500]", INK, 26), fline("softmax 后 × V：", "[1, 64]", VC, 26),
                     fline("12 个头拼起来：", "[1, 768]", OC, 26)).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([0, 0.6, 0])
        self.sayq("真实大小：每头 64 维，点积除以 √64 = 8，分数 1500 个；12 头拼回 768 维。",
                  ([LaggedStart(*[FadeIn(s, shift=UP * 0.1) for s in shp[:3]], lag_ratio=0.25)], 1.0),
                  ([FadeIn(shp[3:], shift=UP * 0.1)], 0.7), extra=0.8)
        self.wipe()

        bw = 1.3
        bars = VGroup()
        for i, (p, pos) in enumerate(zip(XA_R, XA_POS)):
            x = -4.55 + i * bw
            b = vbar(3.2 * p, OC if i == 4 else QC, w=0.8).move_to([x, -0.9 + 1.6 * p, 0])
            v = M(f"{p:.2f}", 22, INK).next_to(b, UP, buff=0.08)
            tt = M(f"{pos * 0.02:.2f}s", 22, INK).move_to([x, -1.25, 0])
            bars.add(VGroup(b, v, tt))
        bh = lab("写 “sat” 这一步：对 0.60~0.74 秒这 8 个音频位置的注意力", 24, INK).move_to([0, 2.45, 0])
        self.say("真实模型写 sat 时，权重集中在说 sat 的那几帧：对齐是自己学出来的。",
                 FadeIn(bh), LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in bars], lag_ratio=0.1), run_time=1.3, extra=1.0)
        kc = lab("音频不变：编码器只跑一次，交叉注意力的 K、V 也只算一次", 24, OC).move_to([0, -2.05, 0])
        self.say("音频从头到尾不变，所以编码器只跑一次，K、V 也只算一次、缓存复用。",
                 FadeIn(kc, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()
        self.show_card("小结一下 Whisper 的解码器。", recap(
            "解码器一次写一个 token，写完接到末尾",
            "因果自注意力看已写的字，交叉注意力看音频",
            "交叉注意力：q·key → softmax 权重 → 加权 value",
            "对齐不用标注，是交叉注意力自己学出来的"), extra=1.5)

    # ================================================================ 7
    def s_wh2(self):
        self.section("Whisper（下）：特殊 token、训练与长音频", "7")
        sp = [("<|startoftranscript|>", "开始", XC), ("<|en|>", "语言", QC), ("<|transcribe|>", "任务", OC), ("<|notimestamps|>", "时间戳", SC)]
        chips = VGroup(*[chip(t, c, size=22, h=0.6) for t, _, c in sp]).arrange(RIGHT, buff=0.18).move_to([0, 2.3, 0])
        cls = VGroup(*[lab(l, 24, c).next_to(ch_, DOWN, buff=0.15) for ch_, (_, l, c) in zip(chips, sp)])
        self.say("解码器开头先喂几个特殊 token，像填表头：开始、语言、任务、要不要时间戳。",
                 LaggedStart(*[FadeIn(c) for c in chips], lag_ratio=0.2), FadeIn(cls), run_time=1.2, extra=0.5)
        tsk = VGroup(lab("<|transcribe|> 照写原文", 24, OC), lab("<|translate|> 直接译成英文", 24, OC),
                     lab("时间戳 <|0.00|> … <|30.00|>", 24, SC), lab(f"每 0.02 秒一个，共 {N_TS} 个", 24, SC)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([0, 0.0, 0])
        self.say(f"任务可选照写原文或译成英文；时间戳每 0.02 秒一个，共 {N_TS} 个。",
                 FadeIn(tsk, shift=UP * 0.1), run_time=0.9, extra=0.8)
        self.wipe()

        s1 = VGroup(*[chip(t, c, size=22, h=0.56, pad=0.14) for t, c in
                      [("<|startoftranscript|>", XC), ("<|en|>", QC), ("<|transcribe|>", OC), ("<|notimestamps|>", SC)]]).arrange(RIGHT, buff=0.12)
        s2 = VGroup(*[chip(t, c, size=22, h=0.56, pad=0.14) for t, c in [("the", VC), ("cat", VC), ("?", RED)]]).arrange(RIGHT, buff=0.12)
        seq = VGroup(s1, s2).arrange(DOWN, buff=0.15, aligned_edge=LEFT).move_to([0, 2.25, 0])
        st = VGroup(lab("最后一个位置的向量", 24, INK), M("[1, 768] × [768, 51865] = [1, 51865]", 24, OC),
                    lab("乘词嵌入矩阵：每个 token 一个分数，叫 logits", 24, INK)).arrange(DOWN, buff=0.12).move_to([0, 0.75, 0])
        self.say("一个解码步：取最后一个位置的 768 维向量，给词表里每个 token 打一个分数。",
                 FadeIn(seq), FadeIn(st), run_time=1.0, extra=0.8)
        cand = VGroup()
        for i, ((w, lgt), p) in enumerate(zip(DEC_LG, DP)):
            yy = -0.45 - 0.5 * i
            g = VGroup(M(w, 24, INK).move_to([-4.6, yy, 0]),
                       VGroup(T("分数", 24, INK), M(n2(lgt, 1), 24, INK)).arrange(RIGHT, buff=0.12).move_to([-2.9, yy, 0]),
                       hbar(3.0 * p + 0.04, OC if i == 0 else QC, h=0.34).move_to([-1.4, yy, 0], aligned_edge=LEFT))
            g.add(M(f"{p:.3f}", 24, INK).next_to(g[2], RIGHT, buff=0.15))
            cand.add(g)
        cl = VGroup(lab("softmax 后", 24, SC), M("0.844 + 0.114 + 0.042 = 1", 22, SC)).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([3.9, -1.2, 0])
        self.say("假设只剩三个候选，分数 2、0、−1：softmax 后 0.844、0.114、0.042。",
                 FadeIn(cand, shift=UP * 0.1), FadeIn(cl), run_time=1.0, extra=0.8)
        nxt = chip("sat", VC, size=22, h=0.56, pad=0.14).move_to(s2[-1], aligned_edge=LEFT)
        self.say(f"选出 sat 接到末尾，再算下一步，直到写出 <|endoftext|>。",
                 ReplacementTransform(s2[-1], nxt), run_time=1.0, extra=0.5)
        self.wipe()

        # ---- teacher forcing
        ins = ["开头 token", "the", "cat", "sat"]
        outs = ["the", "cat", "sat", "<|endoftext|>"]
        xs = [-4.2, -1.4, 1.4, 4.2]
        ir = VGroup(*[chip(t, XC if i == 0 else QC, size=24, mono=(i > 0), h=0.62) for i, t in enumerate(ins)])
        orr = VGroup(*[chip(t, VC, size=24, h=0.62) for t in outs])
        for i in range(4):
            ir[i].move_to([xs[i], -0.2, 0]); orr[i].move_to([xs[i], 1.6, 0])
        ars = VGroup(*[arrow(ir[i].get_top(), orr[i].get_bottom(), color=INK, buff=0.1) for i in range(4)])
        il = lab("输入：正确答案", 24, QC).next_to(ir, DOWN, buff=0.2)
        ol = lab("要预测的：下一个 token", 24, VC).next_to(orr, UP, buff=0.2)
        self.sayq("训练时每一步都喂正确的前缀、预测下一个，猜错了也照喂：teacher forcing。",
                  ([FadeIn(ir), FadeIn(il)], 0.7), ([FadeIn(orr), FadeIn(ol), LaggedStart(*[GrowArrow(a) for a in ars], lag_ratio=0.2)], 1.0), extra=0.8)
        ls = VGroup(lab("loss = 每个位置 −ln(正确 token 的概率)，再平均", 24, OC),
                    VGroup(T("例：sat 的概率 0.844 →", 24, INK), M(f"−ln 0.844 = {TF_LOSS:.3f}", 24, OC)).arrange(RIGHT, buff=0.15)
                    ).arrange(DOWN, buff=0.14).move_to([0, -1.75, 0])
        self.say(f"所有位置一次并行算完；loss 是每个位置 −ln(正确 token 概率) 的平均。",
                 FadeIn(ls, shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()

        # ---- 30 s windows & long audio
        why = VGroup(lab("编码器只见过固定的 30 秒 = 1500 个位置", 26, INK),
                     lab("短的补 0 到 30 秒，长的必须切开", 26, RED)).arrange(DOWN, buff=0.16).move_to([0, 2.1, 0])
        self.say("Whisper 一次只听 30 秒：短的补 0 到 30 秒，长的必须切开。",
                 FadeIn(why, shift=UP * 0.1), run_time=0.8, extra=0.5)
        tx0, tw = -6.0, 11.5
        tl_ = Line([tx0, -1.95, 0], [tx0 + tw, -1.95, 0], color=LINE, stroke_width=3)
        wins = VGroup()
        for k, (a, b, cut) in enumerate(LONG_W):
            r = Rectangle(width=tw * (b - a) / 75, height=0.46, stroke_color=[QC, OC, VC][k], stroke_width=2,
                          fill_color=[QC, OC, VC][k], fill_opacity=0.25)
            r.move_to([tx0 + tw * (a + b) / 2 / 75, 0.75 - 0.6 * k, 0])
            wins.add(VGroup(r, M(f"{a:.1f} → {b:.1f} s", 22, INK).move_to(r)))
        tks = VGroup(*[M(f"{s}", 22, INK).move_to([tx0 + tw * s / 75, -2.2, 0]) for s in (0, 30, 60, 75)])
        tkl = lab("秒", 22, INK).next_to(tks[-1], RIGHT, buff=0.2)
        cut = DashedLine([tx0 + tw * 27.4 / 75, 1.1, 0], [tx0 + tw * 27.4 / 75, -0.8, 0], color=RED, stroke_width=3)
        cl = lab("最后一句完整话的时间戳 27.4 秒", 24, RED).move_to([tx0 + tw * 27.4 / 75 + 3.0, 1.35, 0])
        self.sayq("长音频滑窗：从上一窗最后一句完整话的时间戳接着听，上一窗文字当提示。",
                  ([Create(tl_), FadeIn(tks), FadeIn(tkl)], 0.5), ([FadeIn(wins[0]), Create(cut), FadeIn(cl)], 0.8),
                  ([LaggedStart(*[FadeIn(w, shift=RIGHT * 0.2) for w in wins[1:]], lag_ratio=0.4)], 1.0), extra=0.5)
        pv = lab("上一窗的文字当提示词喂进去，前后用词更连贯", 24, OC).move_to([0, -1.5, 0])
        self.play_more(FadeIn(pv, shift=UP * 0.1), run_time=0.5)
        self.wait(1.5)
        s0, e0, txt = self.caps[-1]
        self.caps[-1] = (s0, self.renderer.time, txt)
        self.wipe()
        mc = misc("没声音，模型就什么都不输出", ["解码器是条件语言模型：没声音也会“编”，比如“谢谢观看”",
                                              "补 0 的空白、噪声都可能触发；靠语音检测和无语音概率过滤"]).move_to([0, 0.4, 0])
        self.show_card("常见误解：没声音就不会出字。其实 Whisper 会幻觉。", mc, extra=2.0)
        self.wipe()
        self.show_card("小结一下 Whisper 的写法和训练。", recap(
            "开头的特殊 token 指定语言、任务、时间戳",
            "每步：768 维 → 51865 个分数 → softmax → 选一个",
            "训练用 teacher forcing：喂正确前缀，预测下一个",
            "一次 30 秒；长音频按时间戳滑窗"), extra=1.5)
        self.wipe()
        self.show_card("面试这样答 Whisper。", interview(
            "编码器 [1500, d] 只算一次；解码器靠交叉注意力隐式对齐",
            "特殊 token：开始、语言、任务、时间戳（0.02 s 一格，共 1501 个）",
            "固定 30 秒窗口：短的补 0，长的滑窗 + 时间戳 + 上文提示"), extra=2.0)

    # ================================================================ 8
    def s_stream(self):
        self.section("流式 Transducer 与大模型 ASR", "8")
        pl = VGroup(lab("流式 = 边说边出字", 30, VC, weight=BOLD), lab("实时字幕、语音助手都要这样", 26, INK)).arrange(DOWN, buff=0.16).move_to([0, 2.35, 0])
        n = 24
        sa = VGroup(*[Rectangle(width=0.32, height=0.5, stroke_width=0, fill_color=QC, fill_opacity=0.5) for _ in range(n)]).arrange(RIGHT, buff=0.05)
        sb = sa.copy().set_fill(VC, 0.5)
        sa.move_to([0.9, 0.8, 0]); sb.move_to([0.9, -0.9, 0])
        la = lab("双向编码器", 26, QC).next_to(sa, LEFT, buff=0.3)
        lb2 = lab("流式编码器", 26, VC).next_to(sb, LEFT, buff=0.3)
        k = 12
        ra = VGroup(*[CurvedArrow(sa[k].get_top(), sa[j].get_top(), angle=-0.8 if j > k else 0.8, color=QC, stroke_width=2, tip_length=0.12)
                      for j in (2, 6, 18, 22)])
        rb = VGroup(*[CurvedArrow(sb[k].get_top(), sb[j].get_top(), angle=0.8, color=VC, stroke_width=2, tip_length=0.12) for j in (2, 6, 9)])
        ta = lab("要看后面的声音：必须等整段录完", 24, QC).next_to(sa, DOWN, buff=0.15)
        tb = lab("只看过去：声音一到就能算", 24, VC).next_to(sb, DOWN, buff=0.15)
        self.say("实时字幕要边说边出字，这叫流式。Whisper 要等 30 秒窗口，做不到。",
                 FadeIn(pl), FadeIn(sa), FadeIn(la), Create(ra), FadeIn(ta), run_time=1.2, extra=0.3)
        self.say("原因在编码器：双向的每个位置都要看后面；流式编码器只看过去。",
                 FadeIn(sb), FadeIn(lb2), Create(rb), FadeIn(tb), run_time=1.0, extra=0.5)
        self.wipe()

        enc = mbox("编码器（只看过去）", 4.2, 0.75, VC, size=24).move_to([-3.6, 2.3, 0])
        pred = mbox("预测网络（看已出的字）", 4.2, 0.75, QC, size=24).move_to([-3.6, 0.9, 0])
        joint = mbox("联合网络", 2.2, 0.75, OC, size=24).move_to([1.0, 1.6, 0])
        out = mbox("字或 ε", 1.9, 0.75, SC, size=24).move_to([4.6, 1.6, 0])
        ars = VGroup(arrow(enc.get_right(), joint.get_left() + UP * 0.15), arrow(pred.get_right(), joint.get_left() + DOWN * 0.15),
                     arrow(joint.get_right(), out.get_left()))
        pl2 = lab("预测网络 ≈ 一个小语言模型：补上 CTC 不看上文的短板", 26, OC).move_to([0, -0.3, 0])
        self.sayq("RNN-T 三块：编码器、预测网络、联合网络。预测网络看已出的字，像小语言模型。",
                  ([FadeIn(enc), FadeIn(pred), FadeIn(joint), FadeIn(out), FadeIn(ars)], 1.2),
                  ([FadeIn(pl2, shift=UP * 0.1)], 0.6), extra=0.5)
        self.wipe()

        # ---- RNN-T lattice walk
        LX0, LY0, dxl, dyl = -4.2, -1.2, 1.5, 1.25
        nodes = VGroup()
        for t in range(1, 5):
            for u in range(3):
                nodes.add(Dot([LX0 + (t - 1) * dxl, LY0 + u * dyl, 0], radius=0.08, color=LINE))
        xl = VGroup(*[lab(f"第 {t} 帧", 22, INK).move_to([LX0 + (t - 1) * dxl, LY0 - 0.5, 0]) for t in range(1, 5)])
        yl = VGroup(*[lab(s, 22, INK).move_to([LX0 - 1.15, LY0 + u * dyl, 0]) for u, s in enumerate(["已写 0 字", "已写“你”", "已写“你好”"])])
        endp = Dot([LX0 + 4 * dxl - 0.6, LY0 + 2 * dyl, 0], radius=0.1, color=VC)
        endl = lab("结束", 22, VC).next_to(endp, DOWN, buff=0.15)
        self.say("每步二选一：写一个字（竖着走），或写 ε 读下一帧（横着走）。4 帧，目标“你好”。",
                 FadeIn(nodes), FadeIn(xl), FadeIn(yl), FadeIn(endp), FadeIn(endl), run_time=1.0, extra=0.5)
        segs = VGroup(); labs_ = VGroup()
        pts = [np.array([LX0 + (t - 1) * dxl, LY0 + u * dyl, 0]) for t, u in RT_TRACE] + [endp.get_center()]
        for i, a in enumerate(RT_STEPS):
            p0, p1 = pts[i], pts[i + 1]
            col = OC if a != "ε" else XC
            segs.add(Arrow(p0, p1, buff=0.1, color=col, stroke_width=4, max_tip_length_to_length_ratio=0.2, tip_length=0.16))
            mid = (p0 + p1) / 2 + (np.array([-0.3, 0, 0]) if a != "ε" else np.array([0, 0.28, 0]))
            labs_.add(sym(a, 24, OC).move_to(mid))
        sl = VGroup(lab("步骤：", 24, INK), *[sym(a, 26, OC) for a in RT_STEPS]).arrange(RIGHT, buff=0.28).move_to([3.5, 2.5, 0])
        scr = VGroup(lab("屏幕上：", 24, INK), T("你", 30, OC, weight=BOLD), T("好", 30, OC, weight=BOLD)).arrange(RIGHT, buff=0.2).move_to([3.5, 1.5, 0])
        self.sayq("第 1 帧就写出“你”，屏幕上立刻能显示；再写 ε 读第 2 帧……",
                  ([FadeIn(sl[0]), GrowArrow(segs[0]), FadeIn(labs_[0]), FadeIn(sl[1]), FadeIn(scr[0]), FadeIn(scr[1])], 0.8),
                  ([GrowArrow(segs[1]), FadeIn(labs_[1]), FadeIn(sl[2])], 0.6), extra=0.3)
        cnt = lab("4 个 ε + 2 个字 = 6 步", 26, VC, weight=BOLD).move_to([3.5, 0.6, 0])
        self.sayq("第 3 帧写出“好”，最后用 ε 读完。一共 4 个 ε + 2 个字 = 6 步。",
                  ([GrowArrow(segs[2]), FadeIn(labs_[2]), FadeIn(sl[3])], 0.5),
                  ([GrowArrow(segs[3]), FadeIn(labs_[3]), FadeIn(sl[4]), FadeIn(scr[2])], 0.5),
                  ([GrowArrow(segs[4]), FadeIn(labs_[4]), FadeIn(sl[5]), GrowArrow(segs[5]), FadeIn(labs_[5]), FadeIn(sl[6]), FadeIn(cnt)], 0.8), extra=0.5)
        self.wipe()

        def pipe(items, y, cols):
            bxs = VGroup(*[mbox(t, w, 0.72, c, size=22) for (t, w), c in zip(items, cols)]).arrange(RIGHT, buff=0.35).move_to([0.8, y, 0])
            ars_ = VGroup(*[arrow(bxs[i].get_right(), bxs[i + 1].get_left(), buff=0.03, tip=0.12) for i in range(len(bxs) - 1)])
            return VGroup(bxs, ars_)
        v = pipe([("图片", 1.2), ("视觉编码器", 2.2), ("投影", 1.2), ("图片 token", 2.0), ("LLM", 1.2)], 2.0,
                 [XC, QC, OC, SC, PURPLE])
        a = pipe([("语音", 1.2), ("Whisper 编码器", 2.6), ("池化 + 投影", 1.9), ("音频 token", 2.0), ("LLM", 1.2)], 0.6,
                 [XC, VC, OC, SC, PURPLE])
        vl = lab("VLM", 26, QC, weight=BOLD).next_to(v, LEFT, buff=0.25)
        alb = lab("音频 LLM", 26, VC, weight=BOLD).next_to(a, LEFT, buff=0.25)
        self.say("第四条路是大模型 ASR：音频编码器 + 投影 + LLM，结构和看图的 VLM 一样。",
                 FadeIn(v), FadeIn(vl), run_time=1.0)
        self.play_more(FadeIn(a), FadeIn(alb), run_time=0.9)
        qn = VGroup(lab("Qwen2-Audio：Whisper 编码器后再池化 2 倍", 26, INK),
                    lab(f"1500 → {QA_TOK} 个 token，每个 {QA_MS:.0f} ms，每秒 25 个", 26, OC)).arrange(DOWN, buff=0.18).move_to([0, -1.2, 0])
        self.say(f"Qwen2-Audio 再两两合并：30 秒 {QA_TOK} 个音频 token，每个 40 毫秒。",
                 FadeIn(qn, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()
        seq = VGroup(chip("音频 token × 750", SC, size=24, mono=False, h=0.66), chip("请转写这段语音", QC, size=24, mono=False, h=0.66),
                     chip("今天天气很好", VC, size=24, mono=False, h=0.66)).arrange(RIGHT, buff=0.2).move_to([0, 2.0, 0])
        ln = Line(seq[2].get_corner(DL) + DOWN * 0.12, seq[2].get_corner(DR) + DOWN * 0.12, color=VC, stroke_width=3)
        lnl = lab("只有这里算 loss", 24, VC).next_to(ln, DOWN, buff=0.12)
        self.say("音频 token 拼进提示词，后面跟上指令；loss 只算回答的文字。",
                 FadeIn(seq), Create(ln), FadeIn(lnl), run_time=1.0, extra=0.5)
        pc = VGroup(lab("好处：语言知识强，同音字、专有名词更准；还能翻译、总结、问答", 24, VC),
                    lab("代价：模型大、慢；语言先验更强，也更容易“脑补”", 24, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([0, -0.4, 0])
        self.say("好处是语言知识强、能听指令；代价是又大又慢，也更爱脑补。",
                 FadeIn(pc, shift=UP * 0.1), run_time=0.9, extra=0.8)
        self.wipe()
        self.show_card("小结一下流式与大模型 ASR。", recap(
            "流式：编码器只看过去，边说边出字",
            "Transducer：每步写一个字或 ε；训练像 CTC，对所有走法求和",
            "大模型 ASR：音频编码器 + 池化投影 + LLM，像 VLM"), extra=1.5)
        self.wipe()
        self.show_card("面试这样答流式与大模型 ASR。", interview(
            "RNN-T：预测网络看已出文字，联合网络决定出字或读下一帧，适合流式",
            "LLM-ASR：音频编码器 + 池化投影 + LLM，loss 只算回答",
            "Qwen2-Audio：每个音频 token 40 ms，30 秒 750 个"), extra=2.0)

    # ================================================================ 9
    def s_eval(self):
        self.section("评测：WER 与 CER", "9")
        ed = VGroup(lab("编辑距离 = 把识别结果改成参考答案，最少要改几处", 26, INK, weight=BOLD),
                    lab("三种改法：替换 S、删除 D、插入 I", 26, OC)).arrange(DOWN, buff=0.2).move_to([0, 2.1, 0])
        ex = VGroup(M("cat", 32, INK), M("→", 32, INK), M("cut", 32, INK), T("：a 换成 u，替换 1 处，编辑距离 1", 26, INK)).arrange(RIGHT, buff=0.3).move_to([0, 0.6, 0])
        self.sayq("识别得好不好？数最少改几处才和参考一样：编辑距离。cat → cut 就是替换 1 处。",
                  ([FadeIn(ed[0])], 0.6), ([FadeIn(ed[1]), FadeIn(ex, shift=UP * 0.1)], 0.7), extra=0.5)
        self.wipe()
        cw = 1.35
        ref = ["the", "", "cat", "sat", "on", "the", "mat"]
        hyp = ["the", "big", "cat", "sit", "on", "", "mat"]
        kind = ["", "I", "", "S", "", "D", ""]
        kc = {"S": OC, "D": RED, "I": SC, "": VC}
        x0 = -4.0

        def wordcell(w, k):
            c = kc[k]
            return cell(w if w else "—", cw - 0.1, 0.6, fill=tint(c, 0.25), stroke=c, size=24)
        rr = VGroup(*[wordcell(w, k).move_to([x0 + i * cw, 1.9, 0]) for i, (w, k) in enumerate(zip(ref, kind))])
        hh = VGroup(*[wordcell(w, k).move_to([x0 + i * cw, 1.05, 0]) for i, (w, k) in enumerate(zip(hyp, kind))])
        kk = VGroup(*[M(k, 26, kc[k]).move_to([x0 + i * cw, 0.35, 0]) for i, k in enumerate(kind) if k])
        rl = lab("参考", 24, INK).next_to(rr, LEFT, buff=0.3)
        hl = lab("识别", 24, INK).next_to(hh, LEFT, buff=0.3)
        self.say("按词算 WER：先把识别结果和参考逐词对齐。参考有 6 个词。",
                 FadeIn(rr), FadeIn(rl), FadeIn(hh), FadeIn(hl), run_time=1.0, extra=0.5)
        ex2 = lab("插入 I：多了 big     替换 S：sat → sit     删除 D：漏了 the", 24, INK).move_to([0, -0.4, 0])
        self.say("多出 big 是插入，sat → sit 是替换，漏掉 the 是删除。",
                 FadeIn(kk), FadeIn(ex2), run_time=0.9, extra=0.5)
        f = M("WER = (S + D + I) / N = (1 + 1 + 1) / 6 = 50%", 28, OC).move_to([0, -1.2, 0])
        fl = lab("N = 参考的词数", 24, INK).move_to([0, -1.9, 0])
        self.say("WER = (S + D + I) / N，N 是参考词数：3 / 6 = 50%。",
                 FadeIn(f, shift=UP * 0.1), FadeIn(fl), run_time=0.8, extra=0.8)
        self.wipe()

        cc = 0.85
        rc = list(REF_C) + [""]
        hc = list(HYP_C)
        ck = ["", "", "", "S", "", "", "I"]

        def ccell(w, k):
            c = kc[k]
            r = RoundedRectangle(corner_radius=0.06, width=cc - 0.1, height=0.66, stroke_color=c, stroke_width=1.5, fill_color=tint(c, 0.25), fill_opacity=1)
            return VGroup(r, (T(w, 28, INK) if w else M("–", 28, INK)).move_to(r))
        R2 = VGroup(*[ccell(w, k).move_to([-2.4 + i * cc, 1.9, 0]) for i, (w, k) in enumerate(zip(rc, ck))])
        H2 = VGroup(*[ccell(w, k).move_to([-2.4 + i * cc, 1.05, 0]) for i, (w, k) in enumerate(zip(hc, ck))])
        rl2 = lab("参考", 24, INK).next_to(R2, LEFT, buff=0.3)
        hl2 = lab("识别", 24, INK).next_to(H2, LEFT, buff=0.3)
        self.say("中文没有空格，怎么分词也不唯一，所以按字算，叫 CER。",
                 FadeIn(R2), FadeIn(H2), FadeIn(rl2), FadeIn(hl2), run_time=1.0, extra=0.3)
        k2 = VGroup(*[M(k, 26, kc[k]).move_to([-2.4 + i * cc, 0.35, 0]) for i, k in enumerate(ck) if k])
        f2 = M("CER = (1 + 0 + 1) / 6 ≈ 33.3%", 28, OC).move_to([0, -0.5, 0])
        self.say("气 → 汽 是替换，多出的“啊”是插入：CER = 2 / 6 ≈ 33.3%。",
                 FadeIn(k2), FadeIn(f2, shift=UP * 0.1), run_time=0.9, extra=0.5)
        ov = VGroup(lab("参考“好的”，识别成“好的谢谢观看”：插入 4 个字", 26, INK),
                    M("CER = 4 / 2 = 200%", 28, RED)).arrange(DOWN, buff=0.15).move_to([0, -1.75, 0])
        self.say("插入不封顶：参考“好的”，幻觉出“谢谢观看”，CER = 4 / 2 = 200%。",
                 FadeIn(ov, shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()
        nm = VGroup(VGroup(lab("参考：", 26, INK), M("Hello, World!", 28, INK)).arrange(RIGHT, buff=0.2),
                    VGroup(lab("识别：", 26, INK), M("hello world", 28, INK)).arrange(RIGHT, buff=0.2),
                    VGroup(lab("直接比：2 个词都算替换 →", 26, RED), M("WER = 2 / 2 = 100%", 28, RED)).arrange(RIGHT, buff=0.2),
                    VGroup(lab("去标点、统一小写后 →", 26, VC), M("WER = 0%", 28, VC)).arrange(RIGHT, buff=0.2)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([0, 0.6, 0])
        self.sayq("打分前要先做文本归一化：标点、大小写不统一，WER 会从 0 变成 100%。",
                  ([FadeIn(nm[:2])], 0.6), ([FadeIn(nm[2], shift=UP * 0.1)], 0.5), ([FadeIn(nm[3], shift=UP * 0.1)], 0.5), extra=0.8)
        self.wipe()
        self.show_card("小结一下评测。", recap(
            "WER = (替换 + 删除 + 插入) / 参考词数",
            "插入不封顶，WER、CER 都可以超过 100%",
            "中文按字算 CER；打分前先做文本归一化"), extra=1.5)
        self.wipe()
        self.show_card("面试这样答评测。", interview(
            "WER = (S + D + I) / N，编辑距离对齐，N 是参考词数",
            "插入不封顶，WER 可以超过 100%",
            "中文用 CER；打分前先做文本归一化"), extra=2.0)
