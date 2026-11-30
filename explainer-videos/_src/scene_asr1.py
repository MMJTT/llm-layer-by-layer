import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math

if os.environ.get("ASR1_DRAFT"):           # fast drafts: smaller frames, 15 fps
    config.pixel_width = 854
    config.pixel_height = 480
    config.frame_rate = 15

# ================================================================ (a) published settings: Whisper (small)
SR = 16000                     # samples per second
WIN, HOP, NFFT = 400, 160, 400 # 25 ms window, 10 ms hop
N_MELS = 80
CHUNK_S = 30
D, ENC_L, HEADS, MLP_HID = 768, 12, 12, 3072     # Whisper small encoder
HD = D // HEADS

NBIN = NFFT // 2 + 1
N_SAMP = SR * CHUNK_S
N_FRAMES = N_SAMP // HOP
BIN_HZ = SR / NFFT
assert (NBIN, N_SAMP, N_FRAMES, BIN_HZ, HD) == (201, 480000, 3000, 40.0, 64)
assert WIN / SR * 1000 == 25 and HOP / SR * 1000 == 10 and SR // HOP == 100 and WIN - HOP == 240
assert 1000 / SR == 0.0625
CONV_OUT = (N_FRAMES + 2 * 1 - 3) // 2 + 1
N_AUDIO = CONV_OUT
MS_POS = CHUNK_S * 1000 / N_AUDIO
assert N_AUDIO == 1500 and MS_POS == 20 and N_FRAMES // N_AUDIO == 2
assert N_SAMP // N_AUDIO == 320 and 320 / SR * 1000 == 20
CONV1_P = N_MELS * D * 3 + D
CONV2_P = D * D * 3 + D
assert CONV1_P == 185088 and CONV2_P == 1770240 and N_MELS * 3 == 240
RF_FRAMES = 5
RF_MS = (RF_FRAMES - 1) * 10 + 25
assert RF_MS == 65
ATT_3000, ATT_1500 = N_FRAMES ** 2, N_AUDIO ** 2
assert ATT_3000 == 9000000 and ATT_1500 == 2250000 and ATT_3000 // ATT_1500 == 4
RAW_ATT = N_SAMP ** 2
assert f"{RAW_ATT:.1e}" == "2.3e+11" and RAW_ATT * 2 / 1e9 == 460.8
NYQ = SR // 2
assert NYQ == 8000
assert 16384 / 32768 == 0.5
assert 4 * 4 == 16
CHAR_MS = 200                                  # illustrative: one Chinese syllable at normal speed
assert CHAR_MS / MS_POS == 10
POS_EX = 30
assert POS_EX * MS_POS == 600 and (POS_EX + 1) * MS_POS == 620

# ================================================================ (b) toy signals, computed here
# ---- section 1: 100 Hz vs 200 Hz over 20 ms
assert 0.020 * 100 == 2 and 0.020 * 200 == 4 and 1000 / 100 == 10

# ---- section 2: pure 400 Hz, amplitude 0.5; aliasing at 600 Hz
P400_MS = 1000 / 400
assert P400_MS == 2.5 and SR / 400 == 40 and 0.005 * SR == 80
PURE6 = 0.5 * np.sin(2 * np.pi * 400 * np.arange(6) / SR)
PURE6_S = [f"{v:.3f}" for v in PURE6]
assert PURE6_S == ["0.000", "0.078", "0.155", "0.227", "0.294", "0.354"]
_na = np.arange(7)
ALIAS_A = np.sin(2 * np.pi * 400 * _na / 600)
ALIAS_B = -np.sin(2 * np.pi * 200 * _na / 600)
assert np.allclose(ALIAS_A, ALIAS_B) and 400 * 2 > 600

# ---- the 1-second toy sound
t_all = np.arange(SR) / SR
F1, A1, F2, A2, T2 = 400, 0.5, 2000, 0.25, 0.5


def sig(t):
    t = np.asarray(t, float)
    return A1 * np.sin(2 * np.pi * F1 * t) + A2 * np.sin(2 * np.pi * F2 * t) * (t >= T2)


X = sig(t_all)
S0 = 9600                                           # 0.6 s
SEG = X[S0:S0 + 80]                                 # 5 ms
SEG2 = X[S0 + 20:S0 + 100]                          # same sound, 20 samples later
assert np.allclose(SEG2, -SEG) and f"{np.corrcoef(SEG, SEG2)[0, 1]:.2f}" == "-1.00"
assert 20 / SR * 1000 == 1.25 and 20 == (SR // 400) // 2


def hann(n):
    k = np.arange(n)
    return 0.5 - 0.5 * np.cos(2 * np.pi * k / n)     # periodic Hann, like torch.hann_window


HANN = hann(WIN)
assert abs(HANN.sum() - 200) < 1e-9
_fr1 = np.abs(np.fft.rfft(X[S0:S0 + WIN] * HANN)); _fr2 = np.abs(np.fft.rfft(X[S0 + 20:S0 + 20 + WIN] * HANN))
assert np.allclose(_fr1, _fr2)

# ---- section 4: 8-point Fourier toy
N8 = 8
_n8 = np.arange(N8)
SLOW = np.sin(2 * np.pi * 1 * _n8 / N8)
FAST = 0.5 * np.sin(2 * np.pi * 2 * _n8 / N8)
SUM8 = SLOW + FAST
PROD = SUM8 * SLOW
SIN_SC = np.array([(SUM8 * np.sin(2 * np.pi * k * _n8 / N8)).sum() for k in range(5)])
COS_SC = np.array([(SUM8 * np.cos(2 * np.pi * k * _n8 / N8)).sum() for k in range(5)])
assert np.allclose(SIN_SC, [0, 4, 2, 0, 0]) and np.allclose(COS_SC, 0)
assert np.allclose(np.abs(np.fft.rfft(SUM8)), [0, 4, 2, 0, 0])
assert 1 * 8 / 2 == 4 and 0.5 * 8 / 2 == 2 and N8 // 2 + 1 == 5 and NFFT // 2 + 1 == 201
SH8 = np.roll(SUM8, 2)                              # the same 8 numbers, starting 2 points later
SH_SIN = np.array([(SH8 * np.sin(2 * np.pi * k * _n8 / N8)).sum() for k in range(5)])
SH_COS = np.array([(SH8 * np.cos(2 * np.pi * k * _n8 / N8)).sum() for k in range(5)])
assert np.allclose(SH_SIN, [0, 0, -2, 0, 0]) and np.allclose(SH_COS, [0, -4, 0, 0, 0])
assert np.allclose(np.hypot(SH_SIN, SH_COS), np.hypot(SIN_SC, COS_SC))


def n3(x):
    s = f"{x:.3f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


SLOW_S, FAST_S, SUM_S, PROD_S = ([n3(v) for v in a] for a in (SLOW, FAST, SUM8, PROD))
assert SLOW_S == ["0.000", "0.707", "1.000", "0.707", "0.000", "−0.707", "−1.000", "−0.707"]
assert FAST_S == ["0.000", "0.500", "0.000", "−0.500", "0.000", "0.500", "0.000", "−0.500"]
assert SUM_S == ["0.000", "1.207", "1.000", "0.207", "0.000", "−0.207", "−1.000", "−1.207"]
assert PROD_S == ["0.000", "0.854", "1.000", "0.146", "0.000", "0.146", "1.000", "0.854"]
assert abs(sum(float(s) for s in PROD_S) - 4) < 1e-9 and abs(PROD.sum() - 4) < 1e-12

# ---- frames, window, FFT of the toy sound
XP = np.pad(X, (NFFT // 2, NFFT // 2), mode="reflect")       # centred frames, like torch.stft(center=True)
FRAMES = np.stack([XP[i * HOP:i * HOP + NFFT] for i in range(1 + len(X) // HOP)])[:-1]
assert FRAMES.shape == (100, 400)
FI = 60                                                      # frame 60, centred on 0.6 s
FRAME = FRAMES[FI]
assert np.allclose(FRAME, X[FI * HOP - 200:FI * HOP + 200])
SPEC = np.fft.rfft(FRAMES * HANN, axis=1)
POW = np.abs(SPEC) ** 2                                      # [100, 201]
PF = POW[FI]
B1, B2 = F1 // 40, F2 // 40
assert (B1, B2) == (10, 50)
assert np.allclose(PF[[B1 - 1, B1, B1 + 1, B2 - 1, B2, B2 + 1]], [625, 2500, 625, 156.25, 625, 156.25])
assert np.delete(PF, [9, 10, 11, 49, 50, 51]).max() < 1e-12
assert A1 * 200 / 2 == 50 and A2 * 200 / 2 == 25 and 50 ** 2 == 2500 and 25 ** 2 == 625
_tone = np.sin(2 * np.pi * 1010 * np.arange(WIN) / SR)
P_RECT = np.abs(np.fft.rfft(_tone)) ** 2
P_HANN = np.abs(np.fft.rfft(_tone * HANN)) ** 2
_far = np.abs(np.arange(NBIN) - 1010 / 40) > 3
LEAK_R = P_RECT[_far].sum() / P_RECT.sum()
LEAK_H = P_HANN[_far].sum() / P_HANN.sum()
assert f"{LEAK_R * 100:.1f}" == "3.4" and f"{LEAK_H * 100:.3f}" == "0.006"


# ---- mel filterbank (Slaney scale + Slaney area norm, as librosa's default that Whisper's filters come from)
def hz2mel(f):
    f = np.asarray(f, float)
    return np.where(f >= 1000, 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27), f / (200 / 3))


def mel2hz(m):
    m = np.asarray(m, float)
    return np.where(m >= 15, 1000 * np.exp((np.log(6.4) / 27) * (m - 15)), m * 200 / 3)


assert abs(float(hz2mel(500)) - 7.5) < 1e-9 and abs(float(hz2mel(1000)) - 15) < 1e-9 and abs(float(hz2mel(6400)) - 42) < 1e-9
FFT_HZ = np.linspace(0, SR / 2, NBIN)
MEL_EDGES = mel2hz(np.linspace(hz2mel(0), hz2mel(SR / 2), N_MELS + 2))
_fd = np.diff(MEL_EDGES); _ramps = np.subtract.outer(MEL_EDGES, FFT_HZ)
TRI = np.zeros((N_MELS, NBIN))
for _i in range(N_MELS):
    TRI[_i] = np.maximum(0, np.minimum(-_ramps[_i] / _fd[_i], _ramps[_i + 2] / _fd[_i + 1]))
MELW = TRI * (2 / (MEL_EDGES[2:] - MEL_EDGES[:-2]))[:, None]
assert MELW.shape == (80, 201)
W_FIRST = MEL_EDGES[2] - MEL_EDGES[0]; W_LAST = MEL_EDGES[81] - MEL_EDGES[79]
NB_FIRST = int((MELW[0] > 0).sum()); NB_LAST = int((MELW[79] > 0).sum())
assert round(W_FIRST) == 74 and round(W_LAST) == 591 and NB_FIRST == 1 and NB_LAST == 14
MEL = MELW @ POW.T                                           # [80, 100]
CH1, CH2 = 10, 44
assert list(np.argsort(-MEL[:, FI])[:4]) == [CH1, 9, 11, CH2]
C1HZ, C2HZ = MEL_EDGES[CH1 + 1], MEL_EDGES[CH2 + 1]
assert round(C1HZ) == 410 and round(C2HZ) == 2008
_nz = np.nonzero(MELW[CH1])[0]
assert list(_nz) == [10, 11]
WA, WB = MELW[CH1, 10], MELW[CH1, 11]
assert f"{WA:.4f}" == "0.0199" and f"{WB:.4f}" == "0.0050"
M1, M2 = MEL[CH1, FI], MEL[CH2, FI]
assert f"{M1:.1f}" == "52.9" and f"{M2:.2f}" == "9.24" and abs(WA * 2500 + WB * 625 - M1) < 1e-9
CH_SIL = 70                                                  # ~5.4 kHz: nothing there
C3HZ = round(float(MEL_EDGES[CH_SIL + 1]))
assert MEL[CH_SIL, FI] < 1e-10 and C3HZ == 5449
LOGM = np.log10(np.maximum(MEL, 1e-10))
LMAX = LOGM.max()
assert abs(LOGM[CH1, FI] - LMAX) < 1e-4
FLOOR = LMAX - 8
NORM = (np.maximum(LOGM, FLOOR) + 4) / 4                     # [80, 100]
L1, L2 = LOGM[CH1, FI], LOGM[CH2, FI]
assert (f"{L1:.3f}", f"{L2:.3f}", f"{FLOOR:.3f}") == ("1.723", "0.966", "-6.277")
assert f"{LMAX:.3f}" == "1.723"
N1, N2, NF = NORM[CH1, FI], NORM[CH2, FI], NORM[CH_SIL, FI]
assert (f"{N1:.3f}", f"{N2:.3f}", f"{NF:.3f}") == ("1.431", "1.241", "-0.569")
_P2 = np.abs(np.fft.rfft(FRAMES * 2 * HANN, axis=1)) ** 2
_dv = np.log10(MELW @ _P2.T)[[CH1, CH2], FI] - LOGM[[CH1, CH2], FI]
assert np.allclose(_dv, math.log10(4)) and f"{math.log10(4):.3f}" == "0.602"

# ---- section 7: 1-D convolution toy
CV_IN = np.array([2, 0, 1, 3, 1, 0])
CV_K = np.array([1, 2, 1])
_cp = np.pad(CV_IN, 1)
CV_OUT1 = np.array([(_cp[i:i + 3] * CV_K).sum() for i in range(len(CV_IN))])
CV_OUT2 = CV_OUT1[::2]
assert list(CV_OUT1) == [4, 3, 5, 8, 5, 1] and list(CV_OUT2) == [4, 5, 5]
assert (6 + 2 - 3) // 2 + 1 == 3 == len(CV_OUT2) and (6 + 2 - 3) // 1 + 1 == 6
assert np.allclose(np.convolve(_cp, CV_K[::-1], mode="valid"), CV_OUT1)


# ================================================================ drawing helpers
def n2(x, nd=2):
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


def lab(text, size=24, color=INK, **kw):
    assert size >= 22, text
    return T(text, size=size, color=color, **kw)


def chip(text, color=QC, size=24, mono=True, pad=0.2, h=0.56, fo=0.16):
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


def ncell(s, w=1.22, h=0.5, color=QC, size=22, op=0.22):
    r = RoundedRectangle(corner_radius=0.06, width=w, height=h, stroke_color=color, stroke_width=1.5,
                         fill_color=color, fill_opacity=op)
    t = M(s, size, INK)
    assert t.width <= w * 0.94, s
    return VGroup(r, t.move_to(r))


def nrow(vals, color=QC, w=1.22, gap=0.06, size=22):
    return VGroup(*[ncell(v, w, color=color, size=size) for v in vals]).arrange(RIGHT, buff=gap)


def vbar(hgt, color, w=0.4, op=0.85):
    return Rectangle(width=w, height=max(0.02, hgt), stroke_width=0, fill_color=color, fill_opacity=op)


def tint(c, t):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), t)


def card(head, lines, color, size=26, width=12.0):
    h = T(head, size=26, color=color, weight=BOLD)
    body = [T(l, size=size, color=c) for l, c in lines]
    g = VGroup(h, *body).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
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
    return card("小结", [("·  " + l, INK) for l in lines], VC)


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


SPEC_IMG = cmap((np.log10(POW.T[::-1] + 1e-3) + 3) / (np.log10(2500) + 3))          # [201, 100], high freq on top
MEL_IMG = cmap((NORM[::-1] - NF) / (N1 - NF))                                        # [80, 100]


def sinusoids(length, ch, max_ts=10000):
    inc = np.log(max_ts) / (ch // 2 - 1)
    inv = np.exp(-inc * np.arange(ch // 2))
    st = np.arange(length)[:, None] * inv[None, :]
    return np.concatenate([np.sin(st), np.cos(st)], axis=1)


PE = sinusoids(N_AUDIO, D)
assert PE.shape == (1500, 768) and np.all(PE[0, :384] == 0) and np.all(PE[0, 384:] == 1) and D // 2 == 384
PE_IMG = cmap((PE[::10, ::4].T + 1) / 2)                                             # [192, 150]


class ASR1Video(Explainer):
    VIDEO_NAME = "asr1"

    def sayq(self, text, first, *rest, extra=0.0):
        """One caption, several animation phases in sequence."""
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

    def say(self, text, *anims, **kw):
        assert len(text) <= 58, (len(text), text)
        super().say(text, *anims, **kw)
        self._check(text)

    def _check(self, text):
        for m in self.mobjects:
            if m is self.cap or m is self.sec or isinstance(m, ValueTracker):
                continue
            l, r, b, t = m.get_left()[0], m.get_right()[0], m.get_bottom()[1], m.get_top()[1]
            if l < -6.75 or r > 6.75 or b < -2.62 or t > 3.1:
                print(f"BOUNDS [{text[:16]}] {type(m).__name__} x[{l:.2f},{r:.2f}] y[{b:.2f},{t:.2f}]")

    def hold(self, t):
        self.wait(t)
        s0, e0, txt = self.caps[-1]
        self.caps[-1] = (s0, self.renderer.time, txt)

    def show_card(self, text, cd, extra=1.5):
        self.say(text, FadeIn(cd, shift=UP * 0.15), run_time=0.8, extra=extra)

    def tear_down(self):
        print(f"TOTAL_TIME {self.renderer.time:.1f}")
        super().tear_down()

    def construct(self):
        only = os.environ.get("ASR1_ONLY")         # draft helper: ASR1_ONLY=1,3,end renders only those parts
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("ASR 语音转文字（上）：声音怎么变成模型能读的数字",
                            "声音 · 采样 · 傅里叶变换 · 频谱图 · log-mel · 编码器")
        secs = [self.s_sound, self.s_sample, self.s_raw, self.s_fourier, self.s_stft, self.s_mel,
                self.s_conv, self.s_pos, self.s_out]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                t_s = self.renderer.time
                fn()
                self.wipe()
                print(f"SECTION_TIME {i} {self.renderer.time - t_s:.1f}")
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "声音是气压的起伏；16 kHz 采样，每秒 16000 个数",
            "原始样本太长，单个样本也没意义，所以先拆成频率",
            "傅里叶变换：和各个频率的正弦、余弦比像不像",
            "25 ms 帧、10 ms 帧移、Hann 窗、FFT：每帧 201 个频率格",
            "80 个 mel 滤波器 + log₁₀ + 归一化：30 秒 → [80, 3000]",
            "卷积步长 2 → 1500 个位置，每个 20 ms；编码器输出 [1500, 768]",
        ])

    # ================================================================ 1
    def s_sound(self):
        self.section("声音是什么", "1")
        tr = ValueTracker(0.0)
        op = ValueTracker(0.0)
        op2 = ValueTracker(0.0)
        xs0 = np.linspace(-5.0, 6.2, 64)
        kk = 2 * PI / 3.2
        amp = 0.2

        def air():
            ph = tr.get_value()
            return VGroup(*[Line([x + amp * np.sin(kk * x - ph), 1.35, 0], [x + amp * np.sin(kk * x - ph), 2.7, 0],
                                 color=QC, stroke_width=3, stroke_opacity=op.get_value()) for x in xs0])

        def pres():
            ph = tr.get_value()
            xx = np.linspace(-5.0, 6.2, 200)
            pts = [np.array([x, -0.35 - 0.8 * np.cos(kk * x - ph), 0]) for x in xx]
            return VMobject(stroke_color=OC, stroke_width=4, stroke_opacity=op2.get_value()).set_points_smoothly(pts)
        a_mob = always_redraw(air)
        p_mob = always_redraw(pres)
        axis = Line([-5.0, -0.35, 0], [6.2, -0.35, 0], color=LINE, stroke_width=2)
        la = lab("空气", 26, QC, weight=BOLD).move_to([-5.9, 2.02, 0])
        lp = lab("气压", 26, OC, weight=BOLD).move_to([-5.9, -0.35, 0])
        self.add(a_mob)
        self.say("声音是空气的振动：空气一会儿被挤密、一会儿变稀，这种疏密一路往前传。",
                 op.animate(rate_func=linear).set_value(1).build(), FadeIn(la),
                 tr.animate(rate_func=linear).set_value(3 * PI).build(), run_time=4.0)
        self.add(p_mob)
        leg = lab("挤密处气压高，曲线往上；变稀处气压低，曲线往下", 24, INK).move_to([0.6, -1.85, 0])
        self.say("把各处的气压画成曲线：比平常高就往上，比平常低就往下。",
                 op2.animate(rate_func=linear).set_value(1).build(), FadeIn(lp), Create(axis), FadeIn(leg),
                 tr.animate(rate_func=linear).set_value(7 * PI).build(), run_time=4.5)
        a_mob.clear_updaters(); p_mob.clear_updaters()
        self.wipe()

        # ---- microphone
        mt = ValueTracker(0.0)
        boxm = RoundedRectangle(corner_radius=0.2, width=2.6, height=2.6, stroke_color=XC, stroke_width=2.5,
                                fill_color=XC, fill_opacity=0.08).move_to([-3.4, 0.6, 0])
        ml = lab("麦克风", 26, XC, weight=BOLD).next_to(boxm, UP, buff=0.15)

        def memb():
            x = -3.9 + 0.22 * np.sin(mt.get_value())
            return RoundedRectangle(corner_radius=0.05, width=0.12, height=1.9, stroke_width=0,
                                    fill_color=OC, fill_opacity=0.95).move_to([x, 0.6, 0])
        mm = always_redraw(memb)
        mlab = lab("薄膜", 24, OC).move_to([-3.9, -1.0, 0])
        pa = VGroup(*[arrow([-6.4, y, 0], [-5.0, y, 0], color=QC, sw=4) for y in (1.3, 0.6, -0.1)])
        pl = lab("气压", 24, QC).move_to([-5.7, 1.85, 0])
        self.add(mm)
        self.say("麦克风里有一片很薄的膜，气压一推一拉，膜就跟着前后动。",
                 FadeIn(boxm), FadeIn(ml), FadeIn(mlab), FadeIn(pa), FadeIn(pl),
                 mt.animate(rate_func=linear).set_value(8 * PI).build(), run_time=4.0)
        tt = np.linspace(0, 0.01, 400)
        vy = 0.5 * np.sin(2 * np.pi * 400 * tt)
        vx0, vx1 = 0.4, 6.2
        vax = Line([vx0, 0.6, 0], [vx1, 0.6, 0], color=LINE, stroke_width=2)
        vw = wave_line(vy, vx0, vx1, 0.6, 2.0, VC, sw=3.5)
        va = arrow(boxm.get_right(), [vx0 - 0.1, 0.6, 0], color=INK, sw=3)
        vt = VGroup(lab("电压", 24, VC, weight=BOLD).move_to([vx0 + 0.45, 2.15, 0]),
                    lab("时间 →", 24, INK).move_to([vx1 - 0.6, -0.75, 0]))
        self.say("电路把膜的位置变成电压；电压随时间变化的曲线，叫波形。",
                 GrowArrow(va), Create(vax), Create(vw), FadeIn(vt),
                 mt.animate(rate_func=linear).set_value(16 * PI).build(), run_time=4.0)
        mm.clear_updaters()
        self.wipe()

        # ---- frequency and amplitude
        wx0, wx1 = -6.2, 1.6
        t20 = np.linspace(0, 0.02, 600)
        yt, yb = 1.45, -1.05
        w100 = wave_line(np.sin(2 * np.pi * 100 * t20), wx0, wx1, yt, 0.45, QC, sw=3.5)
        w100b = wave_line(np.sin(2 * np.pi * 100 * t20), wx0, wx1, yt, 0.85, QC, sw=3.5)
        w200 = wave_line(np.sin(2 * np.pi * 200 * t20), wx0, wx1, yb, 0.45, KC, sw=3.5)
        ax1 = Line([wx0, yt, 0], [wx1, yt, 0], color=LINE, stroke_width=2)
        ax2 = Line([wx0, yb, 0], [wx1, yb, 0], color=LINE, stroke_width=2)
        xm = (wx0 + wx1) / 2
        per = Rectangle(width=xm - wx0, height=1.1, stroke_width=0, fill_color=OC, fill_opacity=0.18).move_to([(wx0 + xm) / 2, yt, 0])
        pl1 = lab("1 个周期 = 10 毫秒", 24, OC).next_to(per, DOWN, buff=0.1)
        tl = lab("都是 20 毫秒", 24, INK).move_to([xm, 2.75, 0])
        self.say("波形起伏一次叫一个周期；每秒有多少个周期，就是频率，单位赫兹 Hz。",
                 Create(ax1), Create(w100), FadeIn(tl), FadeIn(per), FadeIn(pl1), run_time=1.5)
        r1 = VGroup(lab("2 个周期", 26, QC, weight=BOLD), lab("每秒 100 个 → 100 Hz", 26, INK)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([4.3, yt, 0])
        r2 = VGroup(lab("4 个周期", 26, KC, weight=BOLD), lab("每秒 200 个 → 200 Hz", 26, INK)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([4.3, yb, 0])
        self.sayq("上面 20 毫秒有 2 个周期，每秒 100 个，就是 100 Hz；下面 4 个周期，是 200 Hz。",
                  ([FadeIn(r1, shift=LEFT * 0.1)], 0.8), ([Create(ax2), Create(w200), FadeIn(r2, shift=LEFT * 0.1)], 1.2), extra=0.8)
        r3 = lab("振幅 × 2 → 更响，音高不变", 26, OC, weight=BOLD).move_to([4.3, yt + 0.0, 0])
        self.say("频率越高，音越尖。起伏的高度叫振幅：振幅变大，音高不变，只是更响。",
                 FadeOut(per), FadeOut(pl1), Transform(w100, w100b), FadeOut(r1), FadeIn(r3), run_time=1.0, extra=0.5)
        self.wipe()
        self.show_card("小结一下声音本身。", recap(
            "声音 = 空气气压的起伏，麦克风把它变成电压波形",
            "频率 = 每秒起伏几次，单位 Hz，决定音高",
            "振幅 = 起伏有多大，决定响度"), extra=1.5)

    # ================================================================ 2
    def s_sample(self):
        self.section("采样：把曲线变成一串数", "2")
        x0, x1, yc, ys = -6.2, 1.0, 0.9, 2.6
        tf = np.arange(80 * 15) / (15 * SR)
        yv = 0.5 * np.sin(2 * np.pi * 400 * tf)
        curve = wave_line(yv, x0, x1, yc, ys, QC, sw=3)
        axis = Line([x0, yc, 0], [x1, yc, 0], color=LINE, stroke_width=2)
        tl = lab("5 毫秒的 400 Hz 波形", 24, INK).move_to([-2.6, 2.75, 0])
        xs = np.linspace(x0, x1, 80 * 15)[::15]
        smp = 0.5 * np.sin(2 * np.pi * 400 * np.arange(80) / SR)
        stems = VGroup(*[Line([x, yc, 0], [x, yc + ys * v, 0], color=OC, stroke_width=1.5) for x, v in zip(xs, smp)])
        dots = VGroup(*[Dot([x, yc + ys * v, 0], radius=0.045, color=OC) for x, v in zip(xs, smp)])
        dl = lab("每个点 = 一个样本", 26, OC, weight=BOLD).move_to([-2.6, -0.95, 0])
        self.sayq("计算机存不下连续曲线，只能每隔一小段时间量一次电压，这叫采样；每个数叫一个样本。",
                  ([Create(axis), Create(curve), FadeIn(tl)], 1.2),
                  ([curve.animate.set_stroke(opacity=0.35), LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.02),
                    FadeIn(stems), FadeIn(dl)], 1.4), extra=0.5)
        RX = 4.0
        info = [lab("采样率 16 kHz", 28, OC, weight=BOLD), lab("= 每秒量 16000 次", 26, INK),
                lab("间隔 1 ÷ 16000 秒", 26, INK), lab("= 0.0625 毫秒", 26, INK)]
        ig = VGroup(*info).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([RX, 1.6, 0])
        self.sayq("每秒量多少次叫采样率。语音常用 16 kHz：每秒 16000 次，两点相隔 0.0625 毫秒。",
                  ([FadeIn(VGroup(*info[:2]), shift=LEFT * 0.2)], 0.8), ([FadeIn(VGroup(*info[2:]), shift=LEFT * 0.2)], 0.8), extra=0.5)
        xper = x0 + (x1 - x0) * (40 / 80)
        br = Rectangle(width=xper - x0, height=0.25, stroke_width=0, fill_color=VC, fill_opacity=0.45).move_to([(x0 + xper) / 2, -0.7, 0])
        bl = lab("1 个周期 2.5 毫秒 = 40 个样本", 24, VC).move_to([(x0 + xper) / 2 + 0.6, -1.2, 0])
        self.say("400 Hz 一个周期 1000 ÷ 400 = 2.5 毫秒，含 40 个样本；图里 5 毫秒共 80 个。",
                 FadeOut(dl), FadeIn(br), FadeIn(bl), run_time=0.8, extra=0.8)
        self.wipe()

        row = VGroup(*[ncell(s, 1.2, color=OC) for s in PURE6_S]).arrange(RIGHT, buff=0.1).move_to([0, 1.5, 0])
        rl = lab("这段声音的前 6 个样本", 26, OC, weight=BOLD).next_to(row, UP, buff=0.25)
        conv = VGroup(lab("文件里每个样本是 16 位整数：−32768 ～ 32767", 26, INK),
                      M("16384 ÷ 32768 = 0.5", 28, OC)).arrange(DOWN, buff=0.25).move_to([0, -0.6, 0])
        self.say("每个样本就是一个小数。音频文件里存的是 16 位整数，除以 32768 变成 −1 到 1。",
                 FadeIn(row, shift=UP * 0.1), FadeIn(rl), FadeIn(conv), run_time=1.0, extra=0.5)
        self.wipe()

        # ---- aliasing
        ax0, ax1, ay, ays = -6.2, 2.2, 0.75, 1.3
        t10 = np.linspace(0, 0.01, 800)
        c400 = wave_line(np.sin(2 * np.pi * 400 * t10), ax0, ax1, ay, ays, QC, sw=3)
        c200 = DashedVMobject(wave_line(-np.sin(2 * np.pi * 200 * t10), ax0, ax1, ay, ays, KC, sw=3.5), num_dashes=60)
        aax = Line([ax0, ay, 0], [ax1, ay, 0], color=LINE, stroke_width=2)
        axx = np.linspace(ax0, ax1, 7)
        adots = VGroup(*[Dot([x, ay + ays * v, 0], radius=0.11, color=OC) for x, v in zip(axx, ALIAS_A)])
        ta = VGroup(lab("400 Hz 的音", 26, QC, weight=BOLD), lab("每秒只量 600 次", 26, OC, weight=BOLD)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([4.5, 1.6, 0])
        tb = lab("200 Hz 也穿过这些点", 26, KC, weight=BOLD).move_to([4.5, 0.4, 0])
        self.sayq("采样太慢会出错：每秒只量 600 次 400 Hz 的音，这些点也落在一条 200 Hz 曲线上。",
                  ([Create(aax), Create(c400), FadeIn(ta[0])], 1.0),
                  ([LaggedStart(*[FadeIn(d, scale=1.5) for d in adots], lag_ratio=0.15), FadeIn(ta[1])], 1.0),
                  ([c400.animate.set_stroke(opacity=0.35), Create(c200), FadeIn(tb)], 1.2), extra=0.8)
        rule = VGroup(lab("采样率至少是最高频率的 2 倍", 28, INK, weight=BOLD),
                      M("16000 ÷ 2 = 8000 Hz", 28, OC)).arrange(DOWN, buff=0.2).move_to([0, -1.6, 0])
        self.say("规律：采样率至少是最高频率的 2 倍。16 kHz 最高到 8000 Hz，对语音够用。",
                 FadeIn(rule, shift=UP * 0.1), run_time=0.8, extra=0.5)
        self.wipe()

        env = envelope(X, -6.0, 6.0, 1.1, 1.8, QC)
        base = Line([-6.0, -0.4, 0], [6.0, -0.4, 0], color=LINE, stroke_width=2)
        ticks = VGroup(*[VGroup(Line([x, -0.4, 0], [x, -0.52, 0], color=INK, stroke_width=2),
                                M(s, 22, INK).move_to([x, -0.75, 0])) for x, s in ((-6, "0"), (0, "0.5 s"), (6, "1 s"))])
        l1 = lab("只有 400 Hz", 26, QC, weight=BOLD).move_to([-3.0, 2.7, 0])
        l2 = lab("400 Hz + 2000 Hz", 26, OC, weight=BOLD).move_to([3.0, 2.7, 0])
        cnt = VGroup(lab("1 秒 = 16000 个数", 28, OC, weight=BOLD),
                     M("30 秒 = 30 × 16000 = 480,000 个数", 28, INK)).arrange(DOWN, buff=0.2).move_to([0, -1.55, 0])
        self.sayq("例子声音长 1 秒：先只有 400 Hz，0.5 秒起叠上较轻的 2000 Hz。1 秒就是 16000 个数。",
                  ([FadeIn(env), Create(base), FadeIn(ticks), FadeIn(l1), FadeIn(l2)], 1.2),
                  ([FadeIn(cnt, shift=UP * 0.1)], 0.6), extra=1.2)
        self.wipe()
        self.show_card("小结：采样。", recap(
            "采样 = 每隔固定时间量一次，每个数叫一个样本",
            "采样率 16 kHz：每秒 16000 个样本，最高表示 8000 Hz",
            "30 秒音频 = 一串 480,000 个 −1 ～ 1 的小数"), extra=1.5)

    # ================================================================ 3
    def s_raw(self):
        self.section("为什么不直接把样本喂给模型", "3")
        toks = VGroup()
        for i in range(4):
            col = VGroup(*[Rectangle(width=0.6, height=0.36, stroke_color=QC, stroke_width=1.5,
                                     fill_color=QC, fill_opacity=0.15 + 0.15 * ((i + j) % 3)) for j in range(4)]).arrange(DOWN, buff=0.05)
            tl_ = M(f"token {i + 1}", 22, INK).next_to(col, DOWN, buff=0.15)
            toks.add(VGroup(col, tl_))
        toks.arrange(RIGHT, buff=0.4).move_to([-3.2, 0.8, 0])
        tdesc = lab("每个 token = 一个向量 = 一组数", 26, QC, weight=BOLD).next_to(toks, UP, buff=0.3)
        self.say("先说 Transformer 读什么：一串 token，每个 token 是一个向量，也就是一组数。",
                 LaggedStart(*[FadeIn(t_, shift=UP * 0.1) for t_ in toks], lag_ratio=0.2), FadeIn(tdesc), run_time=1.4)
        grid = VGroup(*[Square(0.5, stroke_color=SC, stroke_width=1.5, fill_color=SC, fill_opacity=0.25) for _ in range(16)])
        grid.arrange_in_grid(4, 4, buff=0.06).move_to([3.6, 0.8, 0])
        gl = lab("4 × 4 = 16 个分数", 26, SC, weight=BOLD).next_to(grid, UP, buff=0.3)
        gd = lab("注意力：每个 token 和每个 token 比一次", 26, INK).move_to([0, -1.8, 0])
        self.say("注意力让每个 token 和所有 token 都比一次：4 个 token 就有 4 × 4 = 16 个分数。",
                 LaggedStart(*[FadeIn(s_) for s_ in grid], lag_ratio=0.05), FadeIn(gl), FadeIn(gd), run_time=1.4, extra=0.5)
        self.wipe()

        big = VGroup(lab("一个样本当一个 token？", 30, INK, weight=BOLD),
                     M("30 秒 = 480,000 个 token", 30, OC)).arrange(DOWN, buff=0.3).move_to([0, 1.7, 0])
        p1 = VGroup(M("480,000² ≈ 2.3 × 10¹¹ 个分数", 30, RED),
                    M("× 2 字节 ≈ 460 GB", 30, RED)).arrange(DOWN, buff=0.25).move_to([0, -0.4, 0])
        p2 = lab("这还只是一层、一个注意力头", 26, INK).move_to([0, -1.85, 0])
        self.sayq("一个样本当一个 token：30 秒 48 万个，分数 2.3 × 10¹¹ 个，存下来要 460 GB。",
                  ([FadeIn(big, shift=UP * 0.15)], 0.8), ([FadeIn(p1, shift=UP * 0.1)], 0.8), ([FadeIn(p2, shift=UP * 0.1)], 0.5), extra=0.5)
        self.wipe()

        wx0, wx1 = -6.2, -0.4
        w1 = wave_line(SEG, wx0, wx1, 0.9, 1.6, QC, sw=3)
        w2 = wave_line(SEG2, wx0, wx1, 0.9, 1.6, KC, sw=3)
        ax = Line([wx0, 0.9, 0], [wx1, 0.9, 0], color=LINE, stroke_width=2)
        k1 = lab("原声", 24, QC, weight=BOLD).move_to([-5.4, 2.7, 0])
        k2 = lab("晚 20 个样本开始", 24, KC, weight=BOLD).move_to([-2.6, 2.7, 0])
        self.say("第二个问题：单个样本几乎不带意义。看同一段声音，晚 20 个样本开始……",
                 Create(ax), Create(w1), FadeIn(k1), run_time=1.0)
        self.play_more(Create(w2), FadeIn(k2), run_time=1.0)
        pr = VGroup(lab("逐点看：每个数都变了号", 26, INK), M("相关系数 −1.00", 28, RED)).arrange(DOWN, buff=0.2)
        pr.move_to([-3.3, -1.4, 0])
        hear = VGroup(lab("可耳朵听起来一模一样", 26, VC, weight=BOLD), lab("只晚了 20 ÷ 16000 = 1.25 毫秒", 24, INK)).arrange(DOWN, buff=0.12).move_to([3.6, 2.3, 0])
        self.sayq("逐点比，每个数都变了号，相关系数 −1.00；可耳朵听来一样，只晚了 1.25 毫秒。",
                  ([FadeIn(pr, shift=UP * 0.1)], 0.8), ([FadeIn(hear)], 0.6), extra=0.5)
        NB1 = 61
        spx = np.linspace(1.0, 6.2, NB1)
        sb = VGroup(*[Line([spx[k], -1.2, 0], [spx[k], -1.2 + 1.9 * _fr1[k] / _fr1.max(), 0], color=VC, stroke_width=4)
                      for k in range(NB1) if _fr1[k] > 1e-6])
        assert _fr1[NB1:].max() < 0.01 * _fr1.max()
        sbase = VGroup(Line([1.0, -1.2, 0], [6.2, -1.2, 0], color=LINE, stroke_width=2),
                       *[M(t, 20, INK).move_to([spx[k], -1.45, 0]) for k, t in ((10, "400 Hz"), (50, "2000 Hz"))])
        sl = lab("两段的频率成分：完全相同", 24, VC).move_to([3.6, 1.2, 0])
        self.say("真正没变的，是里面有哪些频率、各有多强：两段在这一点上完全相同。",
                 Create(sbase), FadeIn(sb), FadeIn(sl), run_time=1.0, extra=0.8)
        self.wipe()
        self.show_card("小结：原始样本的两个问题。", recap(
            "太长：30 秒 48 万个样本，注意力是长度的平方",
            "单个样本没意义：晚一点开始，每个数都变了",
            "不变的是频率成分，所以先把声音拆成频率"), extra=1.5)


    # ================================================================ 4
    def s_fourier(self):
        self.section("频率与傅里叶变换", "4")
        env = wave_line(X[9600:9600 + 200], -6.2, -1.6, 0.6, 1.6, QC, sw=3)
        ar = arrow([-1.3, 0.6, 0], [0.6, 0.6, 0], color=INK, sw=4)
        al = lab("拆开", 24, INK).next_to(ar, UP, buff=0.12)
        bx0 = 1.2
        bars = VGroup(vbar(2.0, OC, w=0.5).move_to([bx0 + 1.2, -0.4 + 1.0, 0]),
                      vbar(1.0, SC, w=0.5).move_to([bx0 + 3.9, -0.4 + 0.5, 0]))
        bb = Line([bx0, -0.4, 0], [6.2, -0.4, 0], color=LINE, stroke_width=2)
        bt = VGroup(M("400 Hz", 22, OC).next_to(bars[0], DOWN, buff=0.15).set_y(-0.7),
                    M("2000 Hz", 22, SC).next_to(bars[1], DOWN, buff=0.15).set_y(-0.7))
        dl = lab("频谱：每个频率各有多强", 28, OC, weight=BOLD).move_to([0, 2.6, 0])
        self.say("频谱：一个声音里每个频率各有多强。就像棱镜把白光拆成一道道颜色。",
                 FadeIn(env), GrowArrow(ar), FadeIn(al), Create(bb), FadeIn(bars), FadeIn(bt), FadeIn(dl), run_time=1.4, extra=0.5)
        self.wipe()

        # ---- 8-point toy
        rx = 0.75
        r_s = nrow(SLOW_S, QC).move_to([rx, 0.75, 0])
        r_f = nrow(FAST_S, KC).move_to([rx, 0.1, 0])
        r_x = nrow(SUM_S, OC).move_to([rx, -0.55, 0])
        cx = [c.get_x() for c in r_s]
        pyc, pys = 2.1, 0.68
        fine = np.linspace(0, 7, 300)

        def cv(fn, color, sw=3):
            pts = [np.array([cx[0] + (cx[-1] - cx[0]) * u / 7, pyc + pys * fn(u), 0]) for u in fine]
            return VMobject(stroke_color=color, stroke_width=sw).set_points_smoothly(pts)

        def dts(vals, color):
            return VGroup(*[Dot([cx[i], pyc + pys * v, 0], radius=0.07, color=color) for i, v in enumerate(vals)])
        pax = Line([cx[0] - 0.3, pyc, 0], [cx[-1] + 0.3, pyc, 0], color=LINE, stroke_width=2)
        c_s = cv(lambda u: np.sin(2 * np.pi * u / 8), QC)
        c_f = cv(lambda u: 0.5 * np.sin(4 * np.pi * u / 8), KC)
        c_x = cv(lambda u: np.sin(2 * np.pi * u / 8) + 0.5 * np.sin(4 * np.pi * u / 8), OC, sw=4)
        d_s, d_f, d_x = dts(SLOW, QC), dts(FAST, KC), dts(SUM8, OC)
        lx = -5.5
        ls = lab("慢波", 24, QC, weight=BOLD).move_to([lx, 0.75, 0])
        lf = lab("快波", 24, KC, weight=BOLD).move_to([lx, 0.1, 0])
        lx_ = lab("相加", 24, OC, weight=BOLD).move_to([lx, -0.55, 0])
        self.sayq("最小的例子，只有 8 个点：慢波起伏 1 次、振幅 1；快波起伏 2 次、振幅 0.5。",
                  ([Create(pax), Create(c_s), FadeIn(d_s), FadeIn(r_s), FadeIn(ls)], 1.3),
                  ([Create(c_f), FadeIn(d_f), FadeIn(r_f), FadeIn(lf)], 1.2), extra=0.8)
        hlc = VGroup(*[SurroundingRectangle(r[1], color=INK, buff=0.03, stroke_width=3) for r in (r_s, r_f, r_x)])
        self.say("逐点相加，比如第 2 个点 0.707 + 0.5 = 1.207，得到我们实际听到的这串数。",
                 c_s.animate.set_stroke(opacity=0.3), c_f.animate.set_stroke(opacity=0.3), FadeOut(d_s), FadeOut(d_f),
                 Create(c_x), FadeIn(d_x), FadeIn(r_x), FadeIn(lx_), FadeIn(hlc), run_time=1.4, extra=0.8)
        q = lab("只给你下面这 8 个数，能找回两个波吗？", 26, INK, weight=BOLD).move_to([0, -1.6, 0])
        self.play_more(FadeOut(hlc), FadeIn(q, shift=UP * 0.1), run_time=0.6)
        self.hold(1.2)
        # keep the sum; bring a test wave
        r_t = nrow(SLOW_S, QC).move_to([rx, -0.55, 0])
        r_p = nrow(PROD_S, VC).move_to([rx, -1.2, 0])
        lt = lab("测试波", 24, QC, weight=BOLD).move_to([lx, -0.55, 0])
        lp_ = lab("相乘", 24, VC, weight=BOLD).move_to([lx, -1.2, 0])
        self.play_more(FadeOut(VGroup(r_s, r_f, ls, lf, q, c_s, c_f)),
                       VGroup(r_x, lx_).animate.shift(UP * 1.3), run_time=0.8)
        c_t = cv(lambda u: np.sin(2 * np.pi * u / 8), QC, sw=3)
        self.say("只给这 8 个数，怎么找回两个波？拿一个测试波，和它逐点相乘，再全部加起来。",
                 Create(c_t), FadeIn(r_t), FadeIn(lt), run_time=1.2)
        tot = VGroup(lab("加起来：", 26, INK), M("0 + 0.854 + 1 + 0.146 + 0 + 0.146 + 1 + 0.854 = 4", 24, VC)
                     ).arrange(RIGHT, buff=0.2).move_to([0, -2.05, 0])
        self.say("乘积是 0、0.854、1、0.146……加起来正好是 4。两个波越像，这个和就越大。",
                 FadeIn(r_p, shift=DOWN * 0.1), FadeIn(lp_), FadeIn(tot), run_time=1.2, extra=1.0)
        self.wipe()

        # ---- scores for test waves 0..4
        sx = [-5.2, -3.8, -2.4, -1.0, 0.4]
        sy0 = -1.3
        sbars = VGroup(*[vbar(0.75 * v, [XC, OC, SC, XC, XC][k], w=0.7).move_to([sx[k], sy0 + 0.75 * v / 2, 0]) for k, v in enumerate(SIN_SC)])
        sbase = Line([sx[0] - 0.6, sy0, 0], [sx[-1] + 0.6, sy0, 0], color=LINE, stroke_width=2)
        sk = VGroup(*[lab(f"起伏 {k} 次", 22, INK).move_to([sx[k], sy0 - 0.35, 0]) for k in range(5)])
        sv = VGroup(*[M(f"{int(round(v))}", 26, INK).move_to([sx[k], sy0 + 0.75 * v + 0.3, 0]) for k, v in enumerate(SIN_SC)])
        sh = lab("每个测试波的得分", 26, INK, weight=BOLD).move_to([-2.4, 2.75, 0])
        self.say("换不同快慢的测试波各算一次：起伏 1 次得 4，2 次得 2，3 次得 0，信号里没有它。",
                 Create(sbase), FadeIn(sk), FadeIn(sbars), FadeIn(sv), FadeIn(sh), run_time=1.4, extra=0.5)
        fm = VGroup(lab("得分 = 振幅 × 点数 ÷ 2", 26, INK, weight=BOLD),
                    M("1 × 8 ÷ 2 = 4", 26, OC), M("0.5 × 8 ÷ 2 = 2", 26, SC),
                    lab("振幅 1 和 0.5：找回来了", 26, VC, weight=BOLD)).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([4.2, 0.6, 0])
        self.say("得分 = 振幅 × 点数 ÷ 2：1 × 8 ÷ 2 = 4，0.5 × 8 ÷ 2 = 2。两个波找回来了。",
                 FadeIn(fm, shift=LEFT * 0.1), run_time=1.0, extra=1.0)
        self.wipe()

        # ---- sin + cos, shift invariance
        hx = [-4.0, -1.6, 0.8, 3.9]
        hdr = VGroup(*[lab(t, 24, QC, weight=BOLD).move_to([x, 2.2, 0]) for t, x in zip(["", "正弦得分", "余弦得分", "强度 √(正² + 余²)"], hx)])
        rows = [("原信号", SIN_SC[1], COS_SC[1]), ("晚 2 个点开始", SH_SIN[1], SH_COS[1])]
        R = VGroup()
        for k, (nm, s_, c_) in enumerate(rows):
            yy = 1.4 - 0.75 * k
            st = f"{int(round(s_))}".replace("-", "−"); ct = f"{int(round(c_))}".replace("-", "−")
            par = lambda z: f"({z})" if z.startswith("−") else z
            mag = f"√({par(st)}² + {par(ct)}²) = {int(round(math.hypot(s_, c_)))}"
            R.add(VGroup(lab(nm, 24, INK).move_to([hx[0], yy, 0]), M(st, 26, INK).move_to([hx[1], yy, 0]),
                         M(ct, 26, INK).move_to([hx[2], yy, 0]), M(mag, 24, OC).move_to([hx[3], yy, 0])))
        assert round(math.hypot(SIN_SC[1], COS_SC[1]), 9) == 4 and round(math.hypot(SH_SIN[1], SH_COS[1]), 9) == 4
        sub = lab("起伏 1 次的那个频率", 26, INK).move_to([0, 2.8, 0])
        self.say("真实的声音不一定从 0 起步，所以每个频率同时用正弦、余弦两种测试波。",
                 FadeIn(hdr), FadeIn(R[0]), FadeIn(sub), run_time=1.0)
        self.say("信号晚 2 个点开始：正弦得分 4 → 0，余弦 0 → −4；强度 √(0² + (−4)²) 还是 4。",
                 FadeIn(R[1], shift=UP * 0.1), run_time=0.8, extra=1.0)
        k2 = lab("起伏 2 次的频率也一样：正弦 2 → −2，强度仍是 2", 24, INK).move_to([0, -0.1, 0])
        assert round(SIN_SC[2], 9) == 2 and round(SH_SIN[2]) == -2 and round(math.hypot(SH_SIN[2], SH_COS[2])) == 2
        self.say("强度只看有哪些频率、各有多强，不管波从哪开始：正好解决上一节的问题。",
                 FadeIn(k2), run_time=0.8, extra=0.5)
        ff = VGroup(lab("对每个频率都算一遍 = 傅里叶变换", 28, OC, weight=BOLD),
                    lab("FFT = 它的快速算法，结果完全一样", 26, INK),
                    M("N 个点 → N ÷ 2 + 1 个频率：8 → 5，400 → 201", 26, VC)).arrange(DOWN, buff=0.22).move_to([0, -1.35, 0])
        self.sayq("每个频率都这样算一遍就是傅里叶变换，FFT 是快速算法；N 个点得 N ÷ 2 + 1 个频率。",
                  ([FadeIn(ff[:2], shift=UP * 0.1)], 0.8), ([FadeIn(ff[2], shift=UP * 0.1)], 0.6), extra=0.8)
        self.wipe()
        self.show_card("小结：傅里叶变换。", recap(
            "频谱 = 一个声音里每个频率各有多强",
            "做法：和每个频率的正弦、余弦逐点相乘再求和",
            "强度 √(正² + 余²) 不受起点影响；FFT 是快速算法"), extra=1.5)

    # ================================================================ 5
    def s_stft(self):
        self.section("分帧、加窗与频谱图", "5")
        a0, a1 = 9300, 10300
        x0, x1 = -6.0, 6.0
        u = (x1 - x0) / (a1 - a0)

        def sx(n):
            return x0 + (n - a0) * u
        q = VGroup(lab("整段 1 秒做一次 FFT：只知道有 400 Hz 和 2000 Hz", 26, INK),
                   lab("却不知道 2000 Hz 是 0.5 秒才出现的", 26, RED, weight=BOLD)).arrange(DOWN, buff=0.25).move_to([0, 1.0, 0])
        wv = wave_line(X[a0:a1], x0, x1, 2.0, 0.8, QC, sw=2)
        self.sayq("整段做 FFT 不知道频率何时出现。所以切成 25 毫秒的短片段，叫帧，里面声音近似不变。",
                  ([FadeIn(q, shift=UP * 0.1)], 0.8), ([FadeOut(q)], 1.8), ([Create(wv)], 1.0), extra=0.3)
        cols = [OC, VC, SC]
        frs = VGroup()
        for k, c in enumerate(cols):
            cidx = (FI + k) * HOP
            yy = 0.65 - 0.62 * k
            r = Rectangle(width=WIN * u, height=0.46, stroke_color=c, stroke_width=2, fill_color=c, fill_opacity=0.22)
            r.move_to([(sx(cidx - 200) + sx(cidx + 200)) / 2, yy, 0])
            t_ = lab(f"第 {FI + k} 帧：400 个样本", 22, INK).move_to(r)
            frs.add(VGroup(r, t_))
        hop = DoubleArrow([sx(FI * HOP - 200), -1.25, 0], [sx((FI + 1) * HOP - 200), -1.25, 0], buff=0, color=INK,
                          stroke_width=3, tip_length=0.15)
        hl = M("160", 24, INK).next_to(hop, DOWN, buff=0.1)
        facts = VGroup(lab("重叠 400 − 160 = 240 个样本", 24, INK),
                       lab("每秒 16000 ÷ 160 = 100 帧", 24, INK),
                       lab("30 秒：480,000 ÷ 160 = 3000 帧", 26, OC, weight=BOLD)).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        facts.move_to([3.3, -1.75, 0])
        self.sayq("帧长 25 毫秒 = 400 个样本，每次挪 10 毫秒 = 160 个，叫帧移；30 秒共 3000 帧。",
                  ([LaggedStart(*[FadeIn(f, shift=DOWN * 0.1) for f in frs], lag_ratio=0.3)], 1.5),
                  ([GrowArrow(hop), FadeIn(hl), FadeIn(facts, shift=UP * 0.1)], 1.0), extra=1.5)
        self.wipe()

        # ---- one frame, Hann window
        fx0, fx1 = -6.2, -0.6
        r1 = wave_line(FRAME, fx0, fx1, 2.05, 0.75, QC, sw=2)
        r2 = wave_line(HANN, fx0, fx1, -0.05, 0.9, OC, sw=3)
        r3 = wave_line(FRAME * HANN, fx0, fx1, -1.75, 0.75, VC, sw=2)
        l1 = lab("第 60 帧（0.6 秒处）", 24, QC).move_to([2.6, 2.05, 0])
        e1 = Dot([fx0, 2.05 + 0.75 * FRAME[0], 0], radius=0.09, color=RED)
        e2 = Dot([fx1, 2.05 + 0.75 * FRAME[-1], 0], radius=0.09, color=RED)
        el = lab("两头突然断开", 24, RED).move_to([2.6, 1.45, 0])
        self.sayq("取出第 60 帧。直接切下来，两头是突然断开的；FFT 会把断口当成很多假频率。",
                  ([Create(r1), FadeIn(l1)], 0.8), ([FadeIn(e1, scale=2), FadeIn(e2, scale=2), FadeIn(el)], 0.5), extra=0.5)
        l2 = VGroup(lab("Hann 窗：中间 1，两头 0", 24, OC, weight=BOLD), M("w[n] = 0.5 − 0.5·cos(2πn / 400)", 24, OC)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([2.9, 0.0, 0])
        l3 = lab("相乘后：两端平滑地落到 0", 24, VC).move_to([2.6, -1.75, 0])
        self.sayq("所以先乘一个窗函数。Hann 窗中间是 1，两头平滑地降到 0。",
                  ([Create(r2), FadeIn(l2)], 0.9), ([Create(r3), FadeIn(l3)], 0.9), extra=0.5)
        self.wipe()

        # ---- leakage
        ks = np.arange(13, 38)

        def leak(P, xc, color):
            db = 10 * np.log10(P[ks] / P.max() + 1e-12)
            hgt = np.clip((db + 80) / 80, 0, 1) * 2.6
            return VGroup(*[vbar(h_, color, w=0.17).move_to([xc - 2.4 + i * 0.2, -1.2 + h_ / 2, 0]) for i, h_ in enumerate(hgt)])
        lb = leak(P_RECT, -3.3, RED)
        hb = leak(P_HANN, 3.3, VC)
        bl = VGroup(Line([-5.8, -1.2, 0], [-0.8, -1.2, 0], color=LINE), Line([0.8, -1.2, 0], [5.8, -1.2, 0], color=LINE))
        tl1 = lab("不加窗", 26, RED, weight=BOLD).move_to([-3.3, 2.3, 0])
        tl2 = lab("Hann 窗", 26, VC, weight=BOLD).move_to([3.3, 2.3, 0])
        sc = lab("一个 1010 Hz 的音，高度按对数画", 24, INK).move_to([0, 2.85, 0])
        v1 = lab(f"漏到远处：{LEAK_R * 100:.1f}% 的能量", 24, RED).move_to([-3.3, -1.75, 0])
        v2 = lab(f"漏到远处：{LEAK_H * 100:.3f}%", 24, VC).move_to([3.3, -1.75, 0])
        self.sayq("能量漏到别的频率叫频谱泄漏：1010 Hz 不加窗漏掉 3.4%，加 Hann 窗只剩 0.006%。",
                  ([FadeIn(sc), FadeIn(bl), FadeIn(tl1), FadeIn(lb, lag_ratio=0.03), FadeIn(v1)], 1.0),
                  ([FadeIn(tl2), FadeIn(hb, lag_ratio=0.03), FadeIn(v2)], 1.0), extra=1.0)
        self.wipe()

        # ---- FFT and power spectrum
        fb = VGroup(mbox("400 个数", 2.0, 0.7, QC, size=24), mbox("FFT", 1.2, 0.7, OC, size=26),
                    mbox("201 个频率格", 2.5, 0.7, VC, size=24)).arrange(RIGHT, buff=0.8).move_to([-2.75, 2.4, 0])
        fa = VGroup(arrow(fb[0].get_right(), fb[1].get_left()), arrow(fb[1].get_right(), fb[2].get_left()))
        ff = VGroup(M("400 ÷ 2 + 1 = 201", 24, INK), M("每格 16000 ÷ 400 = 40 Hz", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        ff.move_to([3.85, 2.4, 0])
        pw = lab("每格：正弦得分² + 余弦得分² = 功率", 26, OC, weight=BOLD).move_to([0, 0.9, 0])
        self.sayq("400 个数做 FFT：201 个频率格，每格 40 Hz；每格正弦² + 余弦² 就是功率。",
                  ([FadeIn(fb), FadeIn(fa), FadeIn(ff)], 1.0), ([FadeIn(pw, shift=UP * 0.1)], 0.6), extra=0.8)
        self.play_more(FadeOut(pw), run_time=0.4)
        px0, px1, py0, pH = -6.0, 6.0, -1.8, 2.5
        NBS = 101
        assert PF[NBS:].max() < 1
        pxs = np.linspace(px0, px1, NBS)
        bars = VGroup(*[Line([pxs[k], py0, 0], [pxs[k], py0 + pH * PF[k] / 2500, 0], color=OC if k < 30 else SC, stroke_width=6)
                        for k in range(NBS) if PF[k] > 1])
        pb = Line([px0, py0, 0], [px1, py0, 0], color=LINE, stroke_width=2)
        tk = VGroup(*[M(s, 20, INK).move_to([pxs[k], py0 - 0.25, 0]) for k, s in ((0, "0"), (25, "1000"), (50, "2000 Hz"), (75, "3000"), (100, "4000"))])
        pl1 = lab("第 10 格 400 Hz：2500", 24, OC).move_to([pxs[10] + 1.9, py0 + pH - 0.05, 0])
        pl2 = lab("第 50 格 2000 Hz：625", 24, SC).move_to([pxs[50] + 2.0, py0 + pH * 0.25 + 0.3, 0])
        self.say("第 60 帧：400 Hz 在第 10 格，功率 2500；2000 Hz 在第 50 格，功率 625。",
                 Create(pb), FadeIn(tk), FadeIn(bars), FadeIn(pl1), FadeIn(pl2), run_time=1.0, extra=0.5)
        calc = VGroup(lab("和上一节同一个公式，点数换成窗的总和 200", 24, INK),
                      M("0.5 × 200 ÷ 2 = 50  →  50² = 2500", 24, OC),
                      M("0.25 × 200 ÷ 2 = 25  →  25² = 625", 24, SC)).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        calc.move_to([2.6, 0.3, 0])
        self.say("能手算：振幅 0.5 × 窗的总和 200 ÷ 2 = 50，平方 2500；25² = 625 同理。",
                 FadeOut(VGroup(fb, fa, ff)), FadeIn(calc, shift=UP * 0.1), run_time=1.0, extra=1.5)
        self.wipe()

        sp = img(SPEC_IMG, 8.4, 4.2).move_to([0.2, 0.55, 0])
        ya = lab("频率 0 → 8000 Hz", 24, INK).rotate(PI / 2).next_to(sp, LEFT, buff=0.2)
        xa = lab("时间 0 → 1 秒（100 帧）", 24, INK).next_to(sp, DOWN, buff=0.15)
        y400 = sp.get_bottom()[1] + 4.2 * (B1 + 0.5) / NBIN
        y2k = sp.get_bottom()[1] + 4.2 * (B2 + 0.5) / NBIN
        la = lab("400 Hz", 22, OC).move_to([sp.get_right()[0] + 0.75, y400, 0])
        lb2 = lab("2000 Hz", 22, OC).move_to([sp.get_right()[0] + 0.8, y2k, 0])
        self.say("每一帧都这样算，按时间排起来，就是频谱图：横轴时间，纵轴频率，越亮越强。",
                 FadeIn(sp), FadeIn(ya), FadeIn(xa), FadeIn(la), FadeIn(lb2), run_time=1.0, extra=0.5)
        shp = chip("1 秒：[201, 100]", OC, size=24).move_to([-3.0, 2.75, 0])
        shp2 = chip("30 秒：[201, 3000]", OC, size=24).move_to([3.0, 2.75, 0])
        self.sayq("400 Hz 是一条贯穿的亮线，2000 Hz 从 0.5 秒才出现。30 秒就是 [201, 3000]。",
                  ([FadeIn(shp)], 0.6), ([FadeIn(shp2)], 0.6), extra=0.5)
        self.wipe()
        self.show_card("小结：频谱图。", recap(
            "分帧：25 毫秒一帧，每次挪 10 毫秒，每秒 100 帧",
            "加 Hann 窗：两头降到 0，减少频谱泄漏",
            "每帧 FFT → 201 个频率格的功率；排起来就是频谱图"), extra=1.5)


    # ================================================================ 6
    def s_mel(self):
        self.section("Mel 滤波器、取对数与归一化", "6")
        e1 = VGroup(M("100 Hz → 200 Hz", 26, VC), lab("差一个八度，一听就出来", 26, INK)).arrange(RIGHT, buff=0.4)
        e2 = VGroup(M("7000 Hz → 7100 Hz", 26, RED), lab("几乎听不出差别", 26, INK)).arrange(RIGHT, buff=0.4)
        eg = VGroup(e1, e2).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([0, 1.2, 0])
        d1 = lab("可 201 个频率格是等宽的：每格 40 Hz", 26, OC, weight=BOLD).move_to([0, -0.8, 0])
        self.sayq("人耳对低频的差别敏感、对高频迟钝；可频率格是等宽的，高频那边格子太多。",
                  ([FadeIn(e1, shift=UP * 0.1), FadeIn(e2, shift=UP * 0.1)], 1.0), ([FadeIn(d1, shift=UP * 0.1)], 0.6), extra=0.8)
        self.wipe()
        ty, by = 0.55, -1.3
        mt = np.linspace(0, hz2mel(8000), N_MELS + 2)
        idx = list(range(0, 80, 5)) + [81]
        top = Line([-6, ty, 0], [6, ty, 0], color=QC, stroke_width=3)
        bot = Line([-6, by, 0], [6, by, 0], color=OC, stroke_width=3)
        conn = VGroup()
        for i in idx:
            xt = -6 + 12 * mt[i] / mt[-1]
            xb = -6 + 12 * MEL_EDGES[i] / 8000
            conn.add(Line([xt, ty, 0], [xb, by, 0], color=INK, stroke_width=1.5, stroke_opacity=0.7))
            conn.add(Dot([xt, ty, 0], radius=0.05, color=QC), Dot([xb, by, 0], radius=0.05, color=OC))
        tl = lab("mel 刻度：等距", 24, QC).next_to(top, UP, buff=0.12).align_to(top, LEFT)
        bl = VGroup(*[M(s, 20, INK).move_to([-6 + 12 * f / 8000, by - 0.25, 0]) for f, s in ((0, "0"), (1000, "1k"), (2000, "2k"), (4000, "4k"), (8000, "8k Hz"))])
        self.sayq("mel 刻度按人耳的感觉重排频率：上面等距的点，落到 Hz 轴上低频密、高频疏。",
                  ([Create(top), FadeIn(tl)], 0.8), ([Create(bot), FadeIn(bl), FadeIn(conn)], 1.0), extra=0.8)
        fm = VGroup(lab("1000 Hz 以下：mel = 3f ÷ 200，例如 500 Hz → 7.5", 26, INK),
                    lab("1000 Hz 以上：mel = 15 + 27·ln(f ÷ 1000) ÷ ln 6.4", 26, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([0, 2.25, 0])
        self.play_more(FadeIn(fm, shift=UP * 0.1), run_time=0.6)
        self.hold(2.5)
        self.wipe()

        # ---- triangles
        bx0, bx1, by0, bH = -6.0, 6.0, -1.1, 2.6
        tris = VGroup()
        for i in range(N_MELS):
            a, c, b = MEL_EDGES[i], MEL_EDGES[i + 1], MEL_EDGES[i + 2]
            pts = [[bx0 + 12 * a / 8000, by0, 0], [bx0 + 12 * c / 8000, by0 + bH, 0], [bx0 + 12 * b / 8000, by0, 0]]
            col = QC if i % 2 == 0 else VC
            tris.add(VMobject(stroke_color=col, stroke_width=2).set_points_as_corners([np.array(p, float) for p in pts]))
        base = Line([bx0, by0, 0], [bx1, by0, 0], color=LINE, stroke_width=2)
        tk = VGroup(*[M(s, 20, INK).move_to([bx0 + 12 * f / 8000, by0 - 0.25, 0]) for f, s in ((0, "0"), (2000, "2000"), (4000, "4000"), (8000, "8000 Hz"))])
        hl1 = tris[0].copy().set_stroke(OC, width=5)
        hl2 = tris[-1].copy().set_stroke(OC, width=5)
        n1 = lab(f"第 1 个：{round(W_FIRST)} Hz 宽，盖 {NB_FIRST} 格", 24, OC).move_to([-3.4, 2.45, 0])
        n2_ = lab(f"第 80 个：{round(W_LAST)} Hz 宽，盖 {NB_LAST} 格", 24, OC).move_to([3.4, 2.45, 0])
        self.sayq(f"mel 轴上等距放 80 个三角形滤波器：最窄的 {round(W_FIRST)} Hz 只盖 {NB_FIRST} 格，最宽的 {round(W_LAST)} Hz 盖 {NB_LAST} 格。",
                  ([Create(base), FadeIn(tk), LaggedStart(*[Create(t_) for t_ in tris], lag_ratio=0.02)], 1.8),
                  ([FadeIn(hl1), FadeIn(hl2), FadeIn(n1), FadeIn(n2_)], 0.8), extra=1.2)
        self.wipe()

        # ---- one filter, then the matrix
        c1 = VGroup(lab(f"第 60 帧，中心 {round(C1HZ)} Hz 的滤波器只盖第 10、11 格：", 24, INK),
                    M(f"{WA:.4f} × 2500 + {WB:.4f} × 625 ≈ {M1:.1f}", 26, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        c1.move_to([0, 1.9, 0])
        c2 = lab("权重小，是因为每个三角形按宽度缩放过：面积都一样", 24, INK).move_to([0, 0.7, 0])
        self.sayq("每个滤波器按三角形的高度给格子加权求和：0.0199 × 2500 + 0.0050 × 625 ≈ 52.9。",
                  ([FadeIn(c1, shift=UP * 0.1)], 0.8), ([FadeIn(c2)], 0.5), extra=1.5)
        mm = VGroup(chip("[80, 201]", QC, size=26, h=0.66), M("×", 30, INK), chip("[201, 3000]", OC, size=26, h=0.66),
                    M("=", 30, INK), chip("[80, 3000]", VC, size=26, h=0.66)).arrange(RIGHT, buff=0.3).move_to([0, -0.6, 0])
        ml = lab("滤波器组   ×   功率谱   =   mel 能量", 24, INK).next_to(mm, DOWN, buff=0.18)
        self.say("80 个滤波器排成一个固定的 [80, 201] 矩阵，乘上功率谱，201 个频率压成 80 个。",
                 FadeIn(mm), FadeIn(ml), run_time=1.0, extra=0.8)
        self.wipe()

        # ---- log & normalisation table
        xs = [-5.4, -2.6, 0.1, 2.8, 5.4]
        hd = VGroup(*[lab(t, 24, QC).move_to([x, 2.4, 0]) for t, x in zip(["通道", "mel 能量", "log₁₀", "截平", "(x + 4) ÷ 4"], xs)])
        rows_ = [(f"{round(C1HZ)} Hz", f"{M1:.1f}", n2(L1, 3), n2(L1, 3), n2(N1, 3)),
                 (f"{round(C2HZ)} Hz", f"{M2:.2f}", n2(L2, 3), n2(L2, 3), n2(N2, 3)),
                 (f"{C3HZ} Hz", "≈ 0", "−10", n2(FLOOR, 3), n2(NF, 3))]
        R = []
        for k, rw in enumerate(rows_):
            yy = 1.6 - 0.62 * k
            R.append([lab(rw[0], 24, INK).move_to([xs[0], yy, 0])] +
                     [M(v, 24, OC if j == 4 else INK).move_to([xs[j], yy, 0]) for j, v in enumerate(rw) if j > 0])
        self.say("这些能量从几乎 0 到几十，差好几个数量级。取 log₁₀ 把它们压到相近的范围。",
                 FadeIn(hd[:3]), *[FadeIn(m) for r in R for m in r[:3]], run_time=1.0, extra=0.5)
        vol = lab("音量 × 2 → 功率 × 4 → 每个通道的 log₁₀ 都 + 0.602", 26, VC).move_to([0, -0.4, 0])
        self.say("好处：音量翻倍，功率 × 4，取对数后每个通道只是加 0.602，响度变成一个常数偏移。",
                 FadeIn(vol, shift=UP * 0.1), run_time=0.8, extra=0.5)
        wn2 = lab("再 (x + 4) ÷ 4：数值大致落在 −1 ～ 1.5，方便网络学习", 24, INK).move_to([0, -1.95, 0])
        wn1 = lab(f"截平：低于 最大值 − 8 = {n2(FLOOR, 3)} 的都抬到这里", 24, INK).move_to([0, -1.25, 0])
        self.sayq("Whisper 再截平：比最大值小 8 以上的都抬到 −6.277；再 (x + 4) ÷ 4，落到 −1～1.5。",
                  ([FadeIn(hd[3]), *[FadeIn(r[3]) for r in R]], 0.8), ([FadeIn(wn1, shift=UP * 0.1)], 0.5),
                  ([FadeIn(hd[4]), *[FadeIn(r[4]) for r in R]], 0.8), ([FadeIn(wn2, shift=UP * 0.1)], 0.5), extra=1.5)
        self.wipe()

        mi = img(MEL_IMG, 7.2, 3.6).move_to([-2.0, 0.55, 0])
        ya = lab("80 个 mel 通道", 24, INK).rotate(PI / 2).next_to(mi, LEFT, buff=0.2)
        xa = lab("1 秒 = 100 帧", 24, INK).next_to(mi, DOWN, buff=0.15)
        sh = VGroup(M("1 秒：[80, 100]", 26, INK), M("30 秒：[80, 3000]", 28, OC), lab("不足 30 秒：音频后面补 0", 24, INK),
                    lab("超过 30 秒：切成 30 秒一段", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([4.0, 0.6, 0])
        self.sayq("1 秒得到 [80, 100]；Whisper 固定吃 30 秒，不够补 0：[80, 3000] 就是模型输入。",
                  ([FadeIn(mi), FadeIn(ya), FadeIn(xa), FadeIn(sh[:2], shift=LEFT * 0.1)], 1.0),
                  ([FadeIn(sh[2:], shift=LEFT * 0.1)], 0.6), extra=1.5)
        self.wipe()
        mc = misc("mel 频谱是模型学出来的一部分", ["它是固定的预处理，没有可学习参数",
                                                "分帧 + FFT → 固定的 [80, 201] 矩阵 → log → 归一化"]).move_to([0, 0.4, 0])
        self.show_card("常见误解：mel 频谱是模型的一部分。", mc, extra=1.5)
        self.wipe()
        self.show_card("小结：log-mel。", recap(
            "mel：按人耳感觉，把 201 个频率格压成 80 个通道",
            "log₁₀：压缩数量级，音量变化变成一个常数偏移",
            "截平 + (x + 4) ÷ 4：30 秒 → [80, 3000]"), extra=1.5)


    # ================================================================ 7
    def s_conv(self):
        self.section("卷积：3000 帧变成 1500 个位置", "7")
        inp = chip("[80, 3000]", VC, size=30, h=0.8).move_to([0, 1.8, 0])
        it = VGroup(lab("80：每帧 80 个数（80 个通道）", 26, INK), lab("3000：一共 3000 帧", 26, INK)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([0, 0.3, 0])
        self.sayq("输入是一个张量，即多维数组，形状 [80, 3000]：3000 帧，每帧 80 个数，叫 80 个通道。",
                  ([FadeIn(inp, shift=UP * 0.1)], 0.8), ([FadeIn(it, shift=UP * 0.1)], 0.6), extra=0.5)
        self.wipe()

        # ---- 1-D conv toy
        cw, gap = 0.8, 0.12
        padded = [0] + list(CV_IN) + [0]
        xin = [0.6 + (i - 3.5) * (cw + gap) for i in range(8)]
        yk, yi, yc_, y1, y2 = 2.55, 1.55, 0.7, -0.15, -1.25
        incells = VGroup(*[ncell(str(v), cw, 0.6, XC if (i == 0 or i == 7) else QC, size=26).move_to([xin[i], yi, 0])
                           for i, v in enumerate(padded)])
        for i in (0, 7):
            incells[i][0].set_stroke(opacity=0.6).set_fill(opacity=0.08)
        kcells = VGroup(*[ncell(str(v), cw, 0.6, OC, size=26) for v in CV_K]).arrange(RIGHT, buff=gap)
        kcells.move_to([xin[1], yk, 0])
        LX = -4.7
        lin = lab("输入", 24, QC, weight=BOLD).move_to([LX, yi, 0])
        lk = lab("卷积核", 24, OC, weight=BOLD).move_to([LX, yk, 0])
        self.say("先看最小的例子：一行 6 个数，和一个宽 3 的小窗 [1, 2, 1]，这个小窗叫卷积核。",
                 FadeIn(VGroup(*incells[1:7])), FadeIn(lin), FadeIn(kcells), FadeIn(lk), run_time=1.0)
        win = SurroundingRectangle(VGroup(incells[0], incells[2]), color=OC, buff=0.07, stroke_width=3)
        o1 = VGroup(*[ncell(str(v), cw, 0.6, VC, size=26).move_to([xin[i + 1], y1, 0]) for i, v in enumerate(CV_OUT1)])
        l1_ = lab("步长 1", 24, VC, weight=BOLD).move_to([LX, y1, 0])
        calc0 = M("0×1 + 2×2 + 0×1 = 4", 26, INK).move_to([0.6, yc_, 0])
        pl = lab("补 0 = 填充", 24, XC).next_to(incells[7], RIGHT, buff=0.2)
        self.say("两头不够 3 个数，就各补一个 0，叫填充。小窗盖住 3 个数，对应相乘再相加。",
                 FadeIn(incells[0]), FadeIn(incells[7]), FadeIn(pl), Create(win), FadeIn(calc0), FadeIn(o1[0]), FadeIn(l1_), run_time=1.0, extra=0.5)
        steps = []
        for i in range(1, 6):
            a, b, c = padded[i], padded[i + 1], padded[i + 2]
            assert a * 1 + b * 2 + c * 1 == CV_OUT1[i]
            steps.append(M(f"{a}×1 + {b}×2 + {c}×1 = {CV_OUT1[i]}", 26, INK).move_to([0.6, yc_, 0]))
        t0 = self.renderer.time
        self.say("然后往右挪一格再算一次，6 个输入得到 6 个输出：4、3、5、8、5、1。",
                 win.animate.shift(RIGHT * (cw + gap)), kcells.animate.shift(RIGHT * (cw + gap)),
                 Transform(calc0, steps[0]), FadeIn(o1[1]), run_time=0.6, hold=0.01)
        for i in range(2, 6):
            self.play_more(win.animate.shift(RIGHT * (cw + gap)), kcells.animate.shift(RIGHT * (cw + gap)),
                           Transform(calc0, steps[i - 1]), FadeIn(o1[i]), run_time=0.6)
        cap = "然后往右挪一格再算一次，6 个输入得到 6 个输出：4、3、5、8、5、1。"
        left = reading_time(cap) - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        s0, e0, txt = self.caps[-1]
        self.caps[-1] = (s0, self.renderer.time, txt)
        o2 = VGroup(*[ncell(str(v), cw, 0.6, KC, size=26).move_to([xin[2 * i + 1], y2, 0]) for i, v in enumerate(CV_OUT2)])
        l2_ = lab("步长 2", 24, KC, weight=BOLD).move_to([LX, y2, 0])
        hl = VGroup(*[SurroundingRectangle(o1[2 * i], color=KC, buff=0.05, stroke_width=3) for i in range(3)])
        fml = M("长度 = ⌊(6 + 2 − 3) ÷ 2⌋ + 1 = 3", 26, OC).move_to([0.6, -2.1, 0])
        self.sayq("步长 2：每次挪 2 格，只剩 4、5、5，长度减半。公式：⌊(6 + 2 − 3) ÷ 2⌋ + 1 = 3。",
                  ([FadeOut(win), FadeOut(calc0), FadeIn(hl), FadeIn(o2), FadeIn(l2_)], 1.0),
                  ([FadeIn(fml, shift=UP * 0.1)], 0.6), extra=1.2)
        self.wipe()

        # ---- real conv 1
        grid = Rectangle(width=4.6, height=2.6, stroke_color=VC, stroke_width=2, fill_color=VC, fill_opacity=0.08).move_to([-3.9, 0.55, 0])
        gl = M("[80, 3000]", 24, VC).next_to(grid, UP, buff=0.15)
        strip = Rectangle(width=0.36, height=2.6, stroke_color=OC, stroke_width=3, fill_color=OC, fill_opacity=0.35).move_to([grid.get_left()[0] + 1.4, 0.55, 0])
        sl = lab("3 帧 × 80 通道 = 240 个数", 24, OC).next_to(grid, DOWN, buff=0.2)
        out1 = ncell("1 个数", 1.3, 0.6, QC, size=24).move_to([0.4, 0.55, 0])
        a1 = arrow(strip.get_right() + RIGHT * 0.05, out1.get_left(), color=OC)
        self.say("真实的第一层：卷积核同时盖住 3 帧 × 80 个通道，也就是 240 个数，算出 1 个数。",
                 FadeIn(grid), FadeIn(gl), FadeIn(strip), FadeIn(sl), GrowArrow(a1), FadeIn(out1), run_time=1.2, extra=0.5)
        col = VGroup(*[Rectangle(width=0.5, height=0.2, stroke_color=QC, stroke_width=1, fill_color=QC,
                                 fill_opacity=0.2 + 0.6 * ((k * 7) % 5) / 5) for k in range(12)]).arrange(DOWN, buff=0.02).move_to([2.3, 0.55, 0])
        cl = lab("768 个卷积核 → 768 个数", 24, QC, weight=BOLD).next_to(col, RIGHT, buff=0.25)
        a2 = arrow(out1.get_right(), col.get_left(), color=QC)
        ps = VGroup(M(f"参数：80 × 768 × 3 + 768 = {CONV1_P:,}", 24, INK),
                    lab("每层后面接 GELU：一个非线性函数", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([2.6, -1.6, 0])
        self.say("这样的卷积核有 768 个，每帧就得到 768 个数，长度不变：[768, 3000]。",
                 GrowArrow(a2), FadeIn(col), FadeIn(cl), run_time=1.0, extra=0.3)
        self.play_more(FadeIn(ps, shift=UP * 0.1), run_time=0.5)
        self.hold(2.5)
        self.wipe()

        d2 = VGroup(M("第二层：768 → 768，核宽 3，步长 2，填充 1", 26, QC),
                    M("⌊(3000 + 2 − 3) ÷ 2⌋ + 1 = 1500", 28, OC),
                    M(f"参数：768 × 768 × 3 + 768 = {CONV2_P:,}", 24, INK)).arrange(DOWN, buff=0.25).move_to([0, 1.6, 0])
        self.say("第二层 768 通道进、768 出，步长 2：用刚才的公式，长度 3000 → 1500。",
                 FadeIn(d2[:2], shift=UP * 0.1), run_time=1.0, extra=0.8)
        self.play_more(FadeIn(d2[2]), run_time=0.4)
        cost = VGroup(M(f"3000² = {ATT_3000:,}", 28, RED), M(f"1500² = {ATT_1500:,}", 28, VC)).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        cost.move_to([-2.6, -0.9, 0])
        cl2 = lab("注意力分数少 4 倍", 28, OC, weight=BOLD).move_to([3.2, -0.9, 0])
        self.say("为什么减半？注意力分数是长度的平方：3000² 是 900 万，1500² 是 225 万。",
                 FadeIn(cost, shift=UP * 0.1), FadeIn(cl2), run_time=0.8, extra=0.8)
        self.wipe()

        # ---- receptive field
        cw2 = 0.5
        frames = VGroup(*[Square(cw2, stroke_color=XC, stroke_width=2, fill_color=XC, fill_opacity=0.2) for _ in range(11)]).arrange(RIGHT, buff=0.08)
        frames.move_to([-1.4, 1.6, 0])
        c1r = VGroup(*[Square(cw2, stroke_color=QC, stroke_width=2, fill_color=QC, fill_opacity=0.2) for _ in range(11)]).arrange(RIGHT, buff=0.08)
        c1r.move_to([-1.4, 0.4, 0])
        c2r = VGroup(*[Square(cw2, stroke_color=VC, stroke_width=2, fill_color=VC, fill_opacity=0.2) for _ in range(5)])
        for j, s_ in enumerate(c2r):
            s_.move_to([c1r[2 * j + 1].get_x(), -0.8, 0])
        rl = VGroup(lab("帧（10 ms）", 22, INK).next_to(frames, LEFT, buff=0.2), lab("卷积 1", 22, QC).next_to(c1r, LEFT, buff=0.2),
                    lab("卷积 2", 22, VC).next_to(c1r, LEFT, buff=0.2).set_y(-0.8))
        j0 = 2
        tgt = c2r[j0]
        mids = [c1r[2 * j0], c1r[2 * j0 + 1], c1r[2 * j0 + 2]]
        lines2 = VGroup(*[Line(tgt.get_top(), m.get_bottom(), color=VC, stroke_width=2.5) for m in mids])
        fr_ids = list(range(2 * j0 - 1, 2 * j0 + 4))
        lines1 = VGroup(*[Line(c1r[k].get_top(), frames[k + d].get_bottom(), color=QC, stroke_width=2)
                          for k in range(2 * j0, 2 * j0 + 3) for d in (-1, 0, 1)])
        hlf = VGroup(*[frames[k].copy().set_fill(OC, 0.7).set_stroke(OC) for k in fr_ids])
        p1 = lab("每个输出位置 = 2 帧 = 20 毫秒", 26, VC, weight=BOLD).move_to([0, -1.75, 0])
        rfl = VGroup(lab("看到 5 帧：", 24, INK), M("4 × 10 + 25 = 65 ms", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([4.4, 0.4, 0])
        self.sayq("每个输出位置对应 2 帧 = 20 毫秒；顺着连线往回数，它一共看到 5 帧，约 65 毫秒。",
                  ([FadeIn(frames), FadeIn(c1r), FadeIn(c2r), FadeIn(rl), FadeIn(p1)], 1.0),
                  ([Create(lines2), Create(lines1), FadeIn(hlf), FadeIn(rfl, shift=LEFT * 0.1)], 1.2), extra=1.0)
        self.wipe()
        self.show_card("小结：卷积前端。", recap(
            "卷积 = 小窗逐段相乘相加；步长 2 让长度减半",
            "第一层 80 → 768 通道，第二层步长 2：3000 → 1500",
            "每个位置管 20 毫秒，注意力的计算省 4 倍"), extra=1.5)

    # ================================================================ 8
    def s_pos(self):
        self.section("位置编码与 Transformer 编码器", "8")
        n = 40
        strip = VGroup(*[Rectangle(width=0.22, height=0.6, stroke_width=0, fill_color=VC, fill_opacity=0.5) for _ in range(n)]).arrange(RIGHT, buff=0.06)
        strip.move_to([-0.6, 1.95, 0])
        sl = lab("1500 个 token（这里画出前 40 个）", 24, VC).next_to(strip, UP, buff=0.15)
        pick = strip[12].copy().set_fill(OC, 1)
        col = VGroup(*[Rectangle(width=0.6, height=0.18, stroke_color=OC, stroke_width=1, fill_color=OC,
                                 fill_opacity=0.15 + 0.6 * ((k * 3) % 7) / 7) for k in range(10)]).arrange(DOWN, buff=0.02).move_to([5.3, 0.2, 0])
        cl = lab("768 个数", 24, OC, weight=BOLD).next_to(col, DOWN, buff=0.15)
        ca = arrow(pick.get_bottom(), col.get_left(), color=OC)
        dd = VGroup(M("480,000 个样本 → 1500 个 token", 28, INK), M("每个 token 管 320 个样本 = 20 毫秒", 26, OC)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([-1.6, -0.6, 0])
        self.sayq("卷积输出转置成 [1500, 768]：1500 个 token，每个是 768 维向量，即 768 个数。",
                  ([FadeIn(strip), FadeIn(sl), FadeIn(pick), GrowArrow(ca), FadeIn(col), FadeIn(cl)], 1.2),
                  ([FadeIn(dd, shift=UP * 0.1)], 0.6), extra=1.5)
        self.wipe()

        # ---- attention ignores order
        toks = VGroup(*[mbox(s, 0.9, 0.7, QC, size=26) for s in "ABCD"]).arrange(RIGHT, buff=0.7).move_to([0, 1.7, 0])
        rays = VGroup(*[ArcBetweenPoints(toks[1].get_top() + UP * 0.05, toks[k].get_top() + UP * 0.05,
                                         angle=(-1.0 if k > 1 else 1.0), color=SC, stroke_width=3) for k in (0, 2, 3)])
        al = lab("每个 token 从所有 token 取信息，按相似度加权", 24, INK).move_to([0, 0.85, 0])
        self.say("注意力：每个 token 按相似度，从所有 token 那里取信息，再加权混合。",
                 FadeIn(toks), Create(rays), FadeIn(al), run_time=1.2, extra=0.3)
        toks2 = VGroup(*[mbox(s, 0.9, 0.7, QC, size=26) for s in "CADB"]).arrange(RIGHT, buff=0.7).move_to([0, -0.3, 0])
        ar_ = VGroup(lab("打乱顺序", 24, INK).next_to(toks2, LEFT, buff=0.5))
        al2 = lab("每个 token 算出的结果不变，只是跟着换了位置", 24, RED).move_to([0, -1.25, 0])
        self.say("可它不看顺序：把 token 打乱，每个 token 算出的结果都不变。所以要告诉它位置。",
                 FadeIn(ar_), FadeIn(toks2), FadeIn(al2), run_time=1.0, extra=0.5)
        self.wipe()

        pe = img(PE_IMG, 6.0, 3.2).move_to([-2.6, 0.75, 0])
        pxl = lab("1500 个位置", 24, INK).next_to(pe, DOWN, buff=0.15)
        pyl = lab("768 维", 24, INK).rotate(PI / 2).next_to(pe, LEFT, buff=0.15)
        pt = VGroup(lab("正弦位置编码", 28, OC, weight=BOLD), M("[1500, 768]，固定，不训练", 24, INK)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.6, 1.9, 0])
        self.say("办法：给每个位置加一个固定的向量，叫正弦位置编码，形状也是 [1500, 768]。",
                 FadeIn(pe), FadeIn(pxl), FadeIn(pyl), FadeIn(pt, shift=LEFT * 0.1), run_time=1.0, extra=0.5)
        p0 = VGroup(lab("前 384 维：sin，后 384 维：cos", 24, INK),
                    lab("位置 0：384 个 0，接 384 个 1", 24, OC)).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([3.6, 0.45, 0])
        p1 = lab("低维变得快，高维变得慢", 24, INK).move_to([3.6, -0.6, 0])
        self.sayq("前 384 维是快慢不同的 sin，后 384 维是 cos；每个位置的组合都不同，像指纹。",
                  ([FadeIn(p0, shift=LEFT * 0.1)], 0.8), ([FadeIn(p1, shift=LEFT * 0.1)], 0.5), extra=0.8)
        add = VGroup(chip("[1500, 768]", VC, size=24), M("+", 28, INK), chip("[1500, 768]", OC, size=24), M("=", 28, INK),
                     chip("[1500, 768]", QC, size=24)).arrange(RIGHT, buff=0.25).move_to([0, -1.75, 0])
        self.say("把它和卷积输出逐个元素相加：[1500, 768] + [1500, 768]，形状不变。",
                 FadeIn(add, shift=UP * 0.1), run_time=0.8)
        self.wipe()

        blk = [("LayerNorm", 1.95, XC), ("自注意力", 1.7, QC), ("+", 0.55, INK), ("LayerNorm", 1.95, XC),
               ("MLP", 1.3, VC), ("+", 0.55, INK)]
        bb = VGroup(*[mbox(t, w, 0.75, c, size=24) for t, w, c in blk]).arrange(RIGHT, buff=0.32).move_to([0, 2.3, 0])
        ba = VGroup(*[arrow(bb[i].get_right(), bb[i + 1].get_left(), buff=0.03, tip=0.12) for i in range(5)])
        rep = lab("× 12 层", 28, OC, weight=BOLD).next_to(bb, DOWN, buff=0.25).align_to(bb, RIGHT)
        dims = VGroup(M("12 个头 × 64 维 = 768", 26, QC), M("MLP：768 → 3072 → 768", 26, VC)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([-2.6, 0.5, 0])
        self.sayq("接着是 12 层 Transformer：每层自注意力 + MLP；12 个头各 64 维，MLP 中间 3072。",
                  ([LaggedStart(*[FadeIn(b) for b in bb], lag_ratio=0.12), FadeIn(ba), FadeIn(rep)], 1.4),
                  ([FadeIn(dims, shift=UP * 0.1)], 0.6), extra=1.0)
        io = VGroup(chip("[1500, 768]", QC, size=26), arrow(ORIGIN, RIGHT * 1.2, color=INK), mbox("12 层", 1.4, 0.6, VC, size=24),
                    arrow(ORIGIN, RIGHT * 1.2, color=INK), chip("[1500, 768]", OC, size=26)).arrange(RIGHT, buff=0.15).move_to([0, -1.5, 0])
        mask = VGroup(lab("双向：每个位置看整段 30 秒", 26, VC, weight=BOLD),
                      lab("没有因果掩码（只许看前面的限制）", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([3.0, 0.5, 0])
        self.sayq("注意力是双向的：没有因果掩码，每个位置都看整段 30 秒；形状一直是 [1500, 768]。",
                  ([FadeIn(mask, shift=UP * 0.1)], 0.8), ([FadeIn(io, shift=UP * 0.1)], 0.6), extra=0.8)
        self.wipe()
        self.show_card("小结：位置与编码器。", recap(
            "注意力本身不看顺序，所以加正弦位置编码",
            "位置编码 [1500, 768] 固定不训练，直接相加",
            "12 层双向 Transformer，形状始终 [1500, 768]"), extra=1.5)

    # ================================================================ 9
    def s_out(self):
        self.section("编码器输出了什么", "9")
        n = 50
        strip = VGroup(*[Rectangle(width=0.2, height=0.6, stroke_width=0, fill_color=VC, fill_opacity=0.5) for _ in range(n)]).arrange(RIGHT, buff=0.04)
        strip.move_to([0, 2.1, 0])
        sl = lab("前 50 个位置 = 前 1 秒", 24, VC).next_to(strip, UP, buff=0.15)
        star = strip[POS_EX].copy().set_fill(OC, 1)
        pl = lab(f"第 {POS_EX} 行：0.60 ～ 0.62 秒", 24, OC, weight=BOLD).next_to(star, DOWN, buff=0.2)
        self.say("编码器输出 [1500, 768]。比如第 30 行，对应 0.60 到 0.62 秒这 20 毫秒。",
                 FadeIn(strip), FadeIn(sl), FadeIn(star), FadeIn(pl), run_time=1.0, extra=0.3)
        rays = VGroup(*[ArcBetweenPoints(star.get_bottom() + DOWN * 0.05, strip[k].get_bottom() + DOWN * 0.05, angle=(0.9 if k > POS_EX else -0.9), color=OC,
                                         stroke_width=1.5, stroke_opacity=0.6) for k in range(0, n, 4) if abs(k - POS_EX) > 2])
        mean = VGroup(lab("这一行的 768 个数描述：", 26, INK),
                      lab("这 20 毫秒在发什么音，前后又是什么声音", 26, OC, weight=BOLD)).arrange(DOWN, buff=0.18).move_to([0, -0.4, 0])
        self.say("这一行的 768 个数描述这 20 毫秒在发什么音；经过注意力，也已经结合了前后的声音。",
                 FadeOut(pl), Create(rays), FadeIn(mean, shift=UP * 0.1), run_time=1.2, extra=0.5)
        self.play_more(FadeOut(rays), run_time=0.3)
        br = Brace(VGroup(*strip[25:35]), DOWN, buff=0.08, color=KC)
        bl = lab("一个汉字约 0.2 秒 ≈ 10 个位置", 24, KC, weight=BOLD).next_to(br, DOWN, buff=0.08)
        self.say("但它不是一个字：普通语速一个汉字大约 0.2 秒，要跨 10 个左右的位置。",
                 FadeOut(mean), GrowFromCenter(br), FadeIn(bl), run_time=0.9, extra=0.5)
        self.wipe()

        stages = [("波形", "[480000]", XC), ("分帧", "[3000, 400]", QC), ("功率谱", "[201, 3000]", OC),
                  ("log-mel", "[80, 3000]", VC), ("卷积", "[768, 1500]", QC), ("+ 位置", "[1500, 768]", OC),
                  ("编码器输出", "[1500, 768]", SC)]
        cells = []
        for nm, shp, c in stages:
            t1 = lab(nm, 24, INK, weight=BOLD); t2 = M(shp, 22, INK)
            g = VGroup(t1, t2).arrange(DOWN, buff=0.1)
            r = RoundedRectangle(corner_radius=0.1, width=2.5, height=1.1, stroke_color=c, stroke_width=2, fill_color=c, fill_opacity=0.15)
            assert g.width < 2.35, nm
            cells.append(VGroup(r, g.move_to(r)))
        row1 = VGroup(*cells[:4]).arrange(RIGHT, buff=0.55).move_to([0, 2.15, 0])
        row2 = VGroup(*cells[4:]).arrange(RIGHT, buff=0.55).move_to([0, 0.2, 0])
        arr = VGroup(*[arrow(row1[i].get_right(), row1[i + 1].get_left(), buff=0.05, tip=0.14) for i in range(3)],
                     *[arrow(row2[i].get_right(), row2[i + 1].get_left(), buff=0.05, tip=0.14) for i in range(2)])
        bend = arrow(row1[3].get_bottom(), row2[0].get_top() + RIGHT * 0.4, buff=0.08, tip=0.14)
        self.say("回顾整条路：48 万个样本 → 3000 帧 → 201 个频率 → 80 个 mel 通道。",
                 LaggedStart(*[FadeIn(c) for c in row1], lag_ratio=0.25), FadeIn(arr[:3]), run_time=1.5, extra=0.5)
        self.say("再经过卷积、位置编码和 12 层 Transformer，变成 1500 个 768 维向量。",
                 GrowArrow(bend), LaggedStart(*[FadeIn(c) for c in row2], lag_ratio=0.25), FadeIn(arr[3:]), run_time=1.5, extra=0.5)
        fx = VGroup(lab("固定计算，没有参数", 24, OC, weight=BOLD).next_to(row1, DOWN, buff=0.12).align_to(row1, LEFT),
                    lab("要训练的模型", 24, VC, weight=BOLD).next_to(row2, DOWN, buff=0.15))
        bx1 = SurroundingRectangle(row1, color=OC, buff=0.12, stroke_width=2)
        bx2 = SurroundingRectangle(row2, color=VC, buff=0.12, stroke_width=2)
        self.say("上面一行都是固定计算，没有可学的参数；从卷积开始才是要训练的模型。",
                 Create(bx1), Create(bx2), FadeIn(fx), run_time=1.0, extra=0.5)
        bt = VGroup(chip("[1, 80, 3000]", OC, size=28, h=0.7), lab("第一维 batch：这一批有几条音频", 26, INK)).arrange(RIGHT, buff=0.4).move_to([0, -1.85, 0])
        self.say("实际送进模型的是 [1, 80, 3000]：多出的第一维叫 batch，表示这一批有几条音频。",
                 FadeIn(bt, shift=UP * 0.1), run_time=0.8, extra=0.8)
        self.wipe()
        self.show_card("面试这样答输入和编码器。", interview(
            "输入：16 kHz，25 ms 窗 / 10 ms 步长，80 mel，30 秒 → [80, 3000]",
            "两层 Conv1d，第二层步长 2：1500 个位置，每个 20 ms",
            "加正弦位置编码，12 层双向 Transformer，输出 [1500, 768]"), extra=1.5)
        self.wipe()
        nx = VGroup(lab("下集", 30, QC, weight=BOLD),
                    lab("这 1500 个向量怎么变成文字", 30, INK, weight=BOLD),
                    lab("CTC · Whisper 解码器 · 怎么评测", 28, OC)).arrange(DOWN, buff=0.3).move_to([0, 0.6, 0])
        self.say("下集讲这 1500 个向量怎么变成文字：CTC、Whisper 的解码器，以及怎么评测。",
                 FadeIn(nx, shift=UP * 0.15), run_time=1.0, extra=1.0)
