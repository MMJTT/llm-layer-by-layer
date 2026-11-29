import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

# ================================================================ numbers (all on-screen numbers live here)
EPS = 1e-5


def s2(x, nd=2):
    """number -> string with a real minus sign; −0.00 -> 0.00."""
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


# ---- 1. variance bookkeeping of one linear layer (width 256)
_r = np.random.default_rng(0)
_X = _r.normal(0, 1, (4096, 256))
VAR_ROWS = []
for _s, _lab in [(0.02, "0.02"), (1 / 16, "1/16"), (0.1, "0.1")]:
    _W = _r.normal(0, _s, (512, 256))
    VAR_ROWS.append((_lab, 256 * _s ** 2, float((_X @ _W.T).var())))
assert [s2(p) for _, p, _ in VAR_ROWS] == ["0.10", "1.00", "2.56"]
assert [s2(m) for _, _, m in VAR_ROWS] == ["0.10", "1.00", "2.55"]


# 50-layer ReLU MLP, no norm / no residual: RMS of the activations per layer
def deep_relu(std, L=50, d=256, B=256, seed=0):
    g = np.random.default_rng(seed)
    h = g.normal(0, 1, (B, d))
    out = [float(np.sqrt((h ** 2).mean()))]
    for _ in range(L):
        W = g.normal(0, std, (d, d))
        h = np.maximum(h @ W.T, 0)
        out.append(float(np.sqrt((h ** 2).mean())))
    return np.array(out)


INITS = [(1 / 16, "σ = 1/16", 256 * (1 / 16) ** 2 / 2, RED), (np.sqrt(2 / 256), "σ = √(2/n)", 1.0, VC),
         (0.12, "σ = 0.12", 256 * 0.12 ** 2 / 2, KC)]
CURVES = [deep_relu(s) for s, *_ in INITS]
FAC = [f"{f:.2f}".rstrip("0").rstrip(".") for _, _, f, _ in INITS]
assert FAC == ["0.5", "1", "1.84"]


def sci(v):
    e = int(np.floor(np.log10(v)))
    return f"{v / 10 ** e:.1f}e{e}".replace("-", "−")


END = [sci(CURVES[0][-1]), s2(CURVES[1][-1]), sci(CURVES[2][-1])]
assert END == ["1.4e−8", "0.47", "2.1e6"]
# 16-layer tanh MLP, 4 classes, last-20-step loss (tutorial run)
TANH16 = [("不归一化", 1.374, RED), ("每层 BN", 0.350, QC), ("每层 LN", 0.360, VC)]
LN4 = float(np.log(4))
assert abs(TANH16[0][1] - LN4) < 0.02 and f"{LN4:.2f}" == "1.39"

# ---- 2./3. a [B=2, T=2, D=5] activation, flattened to 4 tokens x 5 features
XM = np.array([[2, 0, 3, 1, 4],
               [1, 2, 3, 4, 5],
               [4, 2, 1, 5, 3],
               [5, 6, 2, 3, 0]], float)
ROWLAB = ["句1·位1", "句1·位2", "句2·位1", "句2·位2"]


def bn_col(col):
    mu = col.mean(); var = col.var()
    return mu, var, np.sqrt(var), (col - mu) / np.sqrt(var + EPS)


def ln_row(row):
    mu = row.mean(); var = row.var()
    return mu, var, np.sqrt(var), (row - mu) / np.sqrt(var + EPS)


BN_MU, BN_VAR, BN_SD, BN_OUT = bn_col(XM[:, 0])
assert (BN_MU, BN_VAR) == (3.0, 2.5) and s2(BN_SD) == "1.58"
assert [s2(v) for v in BN_OUT] == ["−0.63", "−1.26", "0.63", "1.26"]
LN_MU, LN_VAR, LN_SD, LN_OUT = ln_row(XM[1])
assert (LN_MU, LN_VAR) == (3.0, 2.0) and s2(LN_SD) == "1.41"
assert [s2(v) for v in LN_OUT] == ["−1.41", "−0.71", "0.00", "0.71", "1.41"]
assert abs(LN_OUT.mean()) < 1e-9 and abs(LN_OUT.var() - 1) < 1e-4
# padding: sentence 2 has one token, position 2 is zeros
XP = XM.copy(); XP[3] = 0
PBN_MU, PBN_VAR, PBN_SD, PBN_OUT = bn_col(XP[:, 0])
assert PBN_MU == 1.75 and s2(PBN_SD) == "1.48" and s2(PBN_OUT[0]) == "0.17"
L0 = ln_row(XM[0])[3]
assert np.allclose(L0, ln_row(XP[0])[3]) and [s2(v) for v in L0] == ["0.00", "−1.41", "0.71", "−0.71", "1.41"]
# small batches (tutorial runs): mean jitter ∝ 1/√n, ghost-BN groups of g samples
assert f"{np.sqrt(256 / 2):.1f}" == "11.3"
GHOST = [("2", None), ("4", 0.835), ("8", 0.639), ("32", 0.395), ("128", 0.296), ("LN", 0.247)]
assert all(a[1] > b[1] for a, b in zip(GHOST[1:], GHOST[2:]))

# ---- 4. RMSNorm on the LN row
RMS_ROW = float(np.sqrt((XM[1] ** 2).mean()))
RMS_OUT = XM[1] / RMS_ROW
assert (XM[1] ** 2).sum() == 55 and s2(RMS_ROW) == "3.32"
assert [s2(v) for v in RMS_OUT] == ["0.30", "0.60", "0.90", "1.21", "1.51"]
assert s2(RMS_OUT.mean()) == "0.90" and abs(np.sqrt((RMS_OUT ** 2).mean()) - 1) < 1e-12
assert RMS_ROW ** 2 == LN_MU ** 2 + LN_VAR                       # 11 = 9 + 2
COS = LN_SD / RMS_ROW
assert abs(COS - 1 / np.sqrt(1 + (LN_MU / LN_SD) ** 2)) < 1e-12 and s2(COS) == "0.43" and s2(LN_MU / LN_SD) == "2.12"
assert abs(COS - LN_OUT @ RMS_OUT / np.linalg.norm(LN_OUT) / np.linalg.norm(RMS_OUT)) < 1e-4
# trained toy MiniMind (tutorial): |μ|/σ medians 0.066…0.175 → cos ≥ 0.976; LN vs RMSNorm val loss
assert 1 / np.sqrt(1 + 0.18 ** 2) > 0.976
VAL = [("种子 0", 0.908, 0.912), ("种子 1", 0.887, 0.893)]
assert abs(VAL[0][1] - VAL[1][1]) > 3 * abs(VAL[0][1] - VAL[0][2])
assert 2 * 768 == 1536


# ---- 5./6./7. toy residual net (FFN sub-layers, d = 64, 12 layers) at init: Post-LN vs Pre-LN
def _lnf(x):
    mu = x.mean(-1, keepdims=True)
    sd = np.sqrt(x.var(-1, keepdims=True) + EPS)
    xh = (x - mu) / sd
    return xh, (xh, sd)


def _lnb(c, g):
    xh, sd = c
    return (g - g.mean(-1, keepdims=True) - xh * (g * xh).mean(-1, keepdims=True)) / sd


def toy(pre, L=12, d=64, B=256, seed=0, V=64):
    r = np.random.default_rng(seed)
    W1 = [r.normal(0, np.sqrt(2 / (5 * d)), (d, 4 * d)) for _ in range(L)]
    W2 = [r.normal(0, np.sqrt(2 / (5 * d)), (4 * d, d)) for _ in range(L)]
    Wo = r.normal(0, np.sqrt(1 / d), (d, V))
    x = r.normal(0, 1, (B, d)); y = r.integers(0, V, B)
    cache, norms, sds, rel = [], [float(np.sqrt((x ** 2).sum(-1)).mean())], [], []
    for l in range(L):
        if pre:
            xh, c = _lnf(x); z = xh @ W1[l]; a = np.maximum(z, 0); cache.append((c, z, a)); dx = a @ W2[l]
            rel.append(float((np.sqrt((dx ** 2).sum(-1)) / np.sqrt((x ** 2).sum(-1))).mean()))
            x = x + dx
        else:
            z = x @ W1[l]; a = np.maximum(z, 0); s = x + a @ W2[l]
            sds.append(float(np.sqrt(s.var(-1)).mean()))
            xh, c = _lnf(s); cache.append((c, z, a)); x = xh
        norms.append(float(np.sqrt((x ** 2).sum(-1)).mean()))
    if pre:
        hf, cf = _lnf(x)
    else:
        hf = x
    lg = hf @ Wo
    p = np.exp(lg - lg.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    p[np.arange(B), y] -= 1
    g = (p / B) @ Wo.T
    if pre:
        g = _lnb(cf, g)
    gW2 = [0.0] * L
    for l in range(L - 1, -1, -1):
        c, z, a = cache[l]
        if pre:
            gW2[l] = float(np.linalg.norm(a.T @ g))
            g = g + _lnb(c, ((g @ W2[l].T) * (z > 0)) @ W1[l].T)
        else:
            gs = _lnb(c, g)
            gW2[l] = float(np.linalg.norm(a.T @ gs))
            g = gs + ((gs @ W2[l].T) * (z > 0)) @ W1[l].T
    return np.array(gW2), np.array(norms), np.array(sds), np.array(rel)


NSEED = 8
_POST = [toy(False, seed=s) for s in range(NSEED)]
_PRE = [toy(True, seed=s) for s in range(NSEED)]
G_POST = np.mean([t[0] for t in _POST], 0); G_PRE = np.mean([t[0] for t in _PRE], 0)
N_POST = np.mean([t[1] for t in _POST], 0); N_PRE = np.mean([t[1] for t in _PRE], 0)
SD_POST = float(np.mean([t[2] for t in _POST]))
REL_PRE = np.mean([t[3] for t in _PRE], 0)
assert [s2(G_POST[0]), s2(G_POST[-1]), s2(G_PRE[0]), s2(G_PRE[-1])] == ["0.46", "0.68", "0.46", "0.29"]
assert s2(SD_POST) == "1.14" and abs(N_POST[-1] - 8) < 1e-3
assert f"{REL_PRE[0]:.0%}" == "58%" and f"{REL_PRE[-1]:.0%}" == "26%" and np.all(np.diff(REL_PRE[[0, 3, 6, 9, 11]]) < 0)
DRIFT = [(0.95, 0.95 ** 48), (1.05, 1.05 ** 48)]
assert f"{DRIFT[0][1]:.3f}" == "0.085" and f"{DRIFT[1][1]:.1f}" == "10.4"
# 50 layers, width 128, default init (tutorial run): ‖∂L/∂W₁‖ at layers 1 / 25 / 50
DEEP50 = [("无残差", RED, ["下溢 0", "3.6e−19", "5.5e−3"]),
          ("无残差 + LN", OC, ["0.043", "0.22", "0.16"]),
          ("Pre-Norm 残差", VC, ["0.32", "0.24", "0.22"])]

# ---- 6. 12-layer narrow Transformer, Adam, 100 steps, mean loss of last 10 steps (tutorial run)
LRS = ["1e−3", "1e−2", "3e−2"]
LRTAB = [("Post-Norm", "无 warmup", [1.090, 3.201, 3.407], KC),
         ("Post-Norm", "warmup 50 步", [1.203, 1.396, 3.417], OC),
         ("Pre-Norm", "无 warmup", [1.063, 0.988, 1.239], VC)]
UNIGRAM = 3.406
assert min(r[2][1] for r in LRTAB) == LRTAB[2][2][1] and LRTAB[0][2][1] > 3 and LRTAB[1][2][2] > UNIGRAM

# ---- 7. residual stream growth (tutorial runs) + softmax temperature
MM_RMS = [0.05, 0.40, 0.67, 1.02, 1.40]               # trained 4-layer toy MiniMind: embedding, after layers 1..4
PRE12 = (3.76, 15.69)                                 # trained 12-layer Pre-LN, after layer 1 / layer 12
GROW12 = PRE12[1] / PRE12[0]
assert f"{GROW12:.1f}" == "4.2"
Z0 = np.array([2.0, 1.0, 0.0])


def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()


P0, P1 = softmax(Z0), softmax(Z0 * GROW12)
assert [s2(v) for v in P0] == ["0.67", "0.24", "0.09"] and [s2(v) for v in P1] == ["0.98", "0.02", "0.00"]
assert [s2(v, 1) for v in Z0 * GROW12] == ["8.3", "4.2", "0.0"]
NOFINAL = (0.988, 0.978)

# ---- 8. residual scaling 1/√N (N = 2L residual adds)
NADD = 48
V_RAW = 1 + NADD * 1.0
V_SCL = 1 + NADD * (1.0 / NADD)
assert V_RAW == 49 and V_SCL == 2 and np.sqrt(V_RAW) == 7 and s2(np.sqrt(V_SCL)) == "1.41"
assert s2(1 / np.sqrt(NADD), 3) == "0.144"
MM24 = {"raw": (0.160, 0.894), "scl": (0.160, 0.179)}
assert f"{MM24['raw'][1] / MM24['raw'][0]:.1f}" == "5.6" and f"{MM24['scl'][1] / MM24['scl'][0]:.2f}" == "1.12"
DEPTHS = [4, 8, 16, 24, 48]
GROW_RAW = [1.88, 2.68, 4.46, 5.60, 7.98]
GROW_SCL = [1.11, 1.10, 1.11, 1.12, 1.12]
assert all(a < b for a, b in zip(GROW_RAW, GROW_RAW[1:])) and max(GROW_SCL) - min(GROW_SCL) < 0.03
TRAIN24 = {"raw": (2.492, 0.932), "scl": (2.001, 0.944)}       # loss at step 20, mean of last 10 steps
TIED = (668.5, float(np.log(6400)), 9.055)
assert f"{TIED[1]:.2f}" == "8.76" and TIED[0] / TIED[1] > 70


# ================================================================ drawing helpers
def tint(c, a=0.3):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), a)


def lab(text, size=24, color=INK, **kw):
    return T(text, size=size, color=color, **kw)


def pbox(w, h, c, label, size=24, mono=False):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=c, stroke_width=2.5,
                         fill_color=c, fill_opacity=0.18)
    t = (M(label, size, INK) if mono else T(label, size, INK)).move_to(r)
    if t.width > w * 0.9:
        t.scale_to_fit_width(w * 0.9)
    return VGroup(r, t)


def plus(c=INK):
    circ = Circle(radius=0.2, stroke_color=c, stroke_width=2.5, fill_color=BG, fill_opacity=1)
    return VGroup(circ, M("+", 26, c).move_to(circ))


def vrow(vals, color, w=0.9, h=0.48, size=22, nd=2, t=0.35):
    return VGroup(*[cell(v if isinstance(v, str) else s2(v, nd), w, h, fill=tint(color, t), stroke=color, size=size)
                    for v in vals]).arrange(RIGHT, buff=0.06)


def card(head, lines, color, size=26, width=12.0):
    h = T(head, size=26, color=color, weight=BOLD)
    body = [T(l, size=size, color=c) for l, c in lines]
    g = VGroup(h, *body).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
    if g.width > width:
        assert width / g.width >= 22 / size, head
        g.scale_to_fit_width(width)
    fr = SurroundingRectangle(g, color=color, buff=0.3, corner_radius=0.12, stroke_width=2.5)
    fr.set_fill(PANEL, opacity=0.97)
    return VGroup(fr, g).move_to([0, 0.25, 0])


def misc(wrong, rights):
    return card("常见误解", [("✗  " + wrong, INK)] + [(("✓  " if i == 0 else "     ") + r, VC) for i, r in enumerate(rights)], RED)


def interview(*lines):
    return card("面试这样答", [(l, INK) for l in lines], OC)


def mat_view(X, cx=-3.0, cy=1.35, w=0.72, h=0.5, fills=None):
    """4 x 5 activation grid with token-row labels and feature-column labels."""
    rows = VGroup()
    for i, row in enumerate(X):
        r = VGroup(*[cell(f"{int(v)}", w, h, fill=(fills[i][j] if fills else tint(XC, 0.12)), size=24)
                     for j, v in enumerate(row)]).arrange(RIGHT, buff=0.06)
        rows.add(r)
    rows.arrange(DOWN, buff=0.06).move_to([cx, cy, 0])
    rl = VGroup(*[lab(ROWLAB[i], 22, INK).next_to(rows[i], LEFT, buff=0.2) for i in range(len(X))])
    cl = VGroup(*[M(f"d{'₁₂₃₄₅'[j]}", 24, INK).next_to(rows[0][j], UP, buff=0.14) for j in range(X.shape[1])])
    return rows, rl, cl


class PreNormVideo(Explainer):
    VIDEO_NAME = "prenorm"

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

    def show_card(self, text, cd, extra=1.5):
        self.say(text, FadeIn(cd, shift=UP * 0.15), run_time=0.8, extra=extra)

    def construct(self):
        only = os.environ.get("PRENORM_ONLY")     # draft helper: PRENORM_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("归一化、Pre-Norm 与初始化",
                            "BN / LN / RMSNorm 沿哪个轴 · 梯度走哪条路 · 残差流为什么要缩放")
        secs = [self.s_why, self.s_axes, self.s_bn, self.s_rms, self.s_prepost, self.s_warmup,
                self.s_cost, self.s_scale]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "方差逐层相乘：初始化定起点，归一化每层拉回",
            "BN 跨 batch 统计；LN、RMSNorm 每个 token 自己算",
            "RMSNorm 去掉减均值和 β，γ 要留着",
            "Post-Norm 梯度连乘 LN 要 warmup；Pre-Norm 有恒等路径",
            "Pre-Norm 残差流越加越大：要 final norm、投影 × 1/√(2L)",
        ])

    # ================================================================ 1
    def s_why(self):
        self.section("为什么要归一化：方差一层层地乘", "1")
        x0 = -6.2
        f1 = M("yᵢ = Σₖ Wᵢₖ · xₖ     共 n_in 项", 30, INK).move_to([x0, 2.45, 0], aligned_edge=LEFT)
        f2 = M("Var(y) = n_in · σ² · Var(x)", 32, OC).move_to([x0, 1.55, 0], aligned_edge=LEFT)
        f2b = lab("每项方差 σ²·Var(x)，独立相加", 26, INK).next_to(f2, RIGHT, buff=0.6)
        self.say("一层线性层：每一维是 n_in 项 W·x 之和，方差直接相加。",
                 FadeIn(f1, shift=RIGHT * 0.2), FadeIn(f2, shift=RIGHT * 0.2), FadeIn(f2b), run_time=1.0)

        xs = [-4.6, -1.6, 1.6, 4.6]
        hd = VGroup(*[lab(t, 24, QC).move_to([x, 0.6, 0]) for t, x in
                      zip(["权重 σ", "n_in·σ²（预测）", "实测 Var(y)", ""], xs)])
        rows = VGroup()
        for k, (sl, pr, me) in enumerate(VAR_ROWS):
            y = 0.0 - 0.6 * k
            c = VC if k == 1 else (RED if k == 0 else KC)
            note = ["信号缩小", "恰好保持", "信号放大"][k]
            rows.add(VGroup(M(sl, 26, INK).move_to([xs[0], y, 0]), M(s2(pr), 26, INK).move_to([xs[1], y, 0]),
                            M(s2(me), 26, c).move_to([xs[2], y, 0]), lab(note, 24, c).move_to([xs[3], y, 0])))
        wl = lab("输入方差 1，宽 n_in = 256", 24, INK).move_to([0, -1.95, 0])
        self.sayq("宽 256 实测：σ = 0.02 剩 0.10，σ = 1/16 恰好 1，σ = 0.1 变 2.55。",
                  ([FadeIn(hd), FadeIn(wl)], 0.5),
                  ([LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows], lag_ratio=0.4)], 1.4), extra=0.3)
        self.wipe()

        # ---- 50 layers of ReLU
        top = VGroup(M("ReLU 砍掉一半：每层 × n_in·σ²/2", 28, OC)).move_to([0, 2.6, 0])
        X0, X1 = -5.0, 2.6

        def px(l):
            return X0 + l / 50 * (X1 - X0)

        def py(v):
            return -1.6 + (np.log10(v) + 9) / 16 * 3.6
        frame = VGroup(Line([X0, -1.6, 0], [X1 + 0.1, -1.6, 0], color=INK2, stroke_width=2),
                       Line([X0, -1.6, 0], [X0, 2.05, 0], color=INK2, stroke_width=2))
        yt = VGroup(*[M(s, 22, INK).move_to([X0 - 0.55, py(v), 0]) for v, s in
                      [(1e-8, "1e−8"), (1e-4, "1e−4"), (1, "1"), (1e4, "1e4")]])
        grid1 = DashedLine([X0, py(1), 0], [X1, py(1), 0], color=LINE, dash_length=0.08, stroke_width=1.5)
        xt = VGroup(*[M(str(l), 22, INK).move_to([px(l), -1.9, 0]) for l in (0, 10, 20, 30, 40, 50)])
        xn = lab("层数", 22, INK).move_to([px(25), -2.3, 0])
        yn = lab("激活的 RMS（对数轴）", 22, INK).move_to([X0 + 1.45, 2.25, 0])
        self.say("ReLU 再砍掉一半：每层乘 n_in·σ²/2，50 层就连乘 50 次。",
                 FadeIn(top), FadeIn(frame), FadeIn(yt), FadeIn(xt), FadeIn(xn), FadeIn(yn), Create(grid1), run_time=1.0)

        def curve(vals, c):
            pts = [[px(l), py(max(v, 1e-9)), 0] for l, v in enumerate(vals)]
            return VMobject().set_points_as_corners(pts).set_stroke(c, 4)

        def endlab(k):
            _, nm, _, c = INITS[k]
            g = VGroup(M(nm, 22, c), T(f"方差每层 ×{FAC[k]}", 22, c), T(f"第 50 层 {END[k]}", 22, c)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
            g.move_to([X1 + 0.3, py(max(CURVES[k][-1], 1e-9)), 0], aligned_edge=LEFT)
            return g
        cs = [curve(v, INITS[k][3]) for k, v in enumerate(CURVES)]
        ls = [endlab(k) for k in range(3)]
        ls[2].shift(DOWN * 0.25)
        ls[0].shift(UP * 0.15)
        self.sayq(f"σ = 1/16 每层 ×0.5，第 50 层 RMS 只剩 {END[0]}；σ = 0.12 每层 ×1.84，爆炸到 {END[2]}。",
                  ([Create(cs[0]), FadeIn(ls[0])], 1.4), ([Create(cs[2]), FadeIn(ls[2])], 1.4))
        self.say(f"Kaiming 取 σ = √(2/n_in)：每层恰好 ×1，50 层后还是 {END[1]}。",
                 Create(cs[1]), FadeIn(ls[1]), run_time=1.5, extra=0.3)
        self.wipe()

        # ---- training: 16-layer tanh MLP
        bx0, base = -3.6, -1.9

        def hy(v):
            return v / 1.5 * 3.6
        uni = DashedLine([-5.2, base + hy(LN4), 0], [3.1, base + hy(LN4), 0], color=RED, dash_length=0.1, stroke_width=2.5)
        unil = lab(f"瞎猜 4 类：ln 4 = {LN4:.2f}", 24, RED).next_to(uni, RIGHT, buff=0.15)
        bl = Line([-5.2, base, 0], [3.6, base, 0], color=INK2, stroke_width=2)
        bars = VGroup()
        for k, (nm, v, c) in enumerate(TANH16):
            xc = bx0 + k * 2.6
            r = Rectangle(width=1.3, height=hy(v), stroke_width=0, fill_color=c, fill_opacity=0.85)
            r.move_to([xc, base + hy(v) / 2, 0])
            vt = M(f"{v:.3f}", 24, INK).next_to(r, UP, buff=0.1)
            if k == 0:
                vt.move_to(r).shift(UP * 0.6)
            nl = lab(nm, 24, c).move_to([xc, base - 0.3, 0])
            bars.add(VGroup(r, vt, nl))
        ttl = lab("16 层 tanh 网络，同样的初始化和学习率：训练 loss", 26, INK).move_to([0, 2.6, 0])
        self.sayq("训练中系数不会一直是 1。16 层 tanh 不归一化：loss 停在 1.374，等于瞎猜。",
                  ([FadeIn(ttl), FadeIn(bl), Create(uni), FadeIn(unil)], 0.6), ([FadeIn(bars[0], shift=UP * 0.2)], 0.6))
        self.say("每层加 BN 或 LN，把尺度拉回来：loss 降到 0.35，同一套超参就能训。",
                 FadeIn(bars[1], shift=UP * 0.2), FadeIn(bars[2], shift=UP * 0.2), run_time=0.8, extra=0.3)
        self.wipe()
        self.show_card("面试先讲清这一句。", interview(
            "方差每过一层乘一次 n_in·σ²（ReLU 再 ×1/2）",
            "偏离 1 一点，几十层后就指数级消失或爆炸",
            "初始化让系数从 1 开始；归一化在训练中每层把尺度拉回来"), extra=2.0)

    # ================================================================ 2
    def s_axes(self):
        self.section("BN、LN、RMSNorm：在哪个轴上统计", "2")
        rows, rl, cl = mat_view(XM)
        self.say("[B, T, D] 摊平：2 句话 × 2 个位置 = 4 行 token，每行 D = 5 个特征。",
                 FadeIn(rows), FadeIn(rl), FadeIn(cl), run_time=1.0)
        fm = M("x̂ = (x − μ) / √(σ² + ε)      y = γ ⊙ x̂ + β", 30, INK).move_to([0, -0.55, 0])
        fm2 = lab("所有 norm 同一个公式，只差 μ、σ 由哪些格子算", 26, OC).move_to([0, -1.3, 0])
        self.say("所有 norm 同一个公式：减 μ、除 σ，再乘 γ 加 β；只差 μ、σ 由哪些格子算。",
                 FadeIn(fm, shift=UP * 0.1), FadeIn(fm2), run_time=0.9)

        col = VGroup(*[rows[i][0] for i in range(4)])
        hc = SurroundingRectangle(col, color=KC, buff=0.06, stroke_width=4)
        px0 = 0.3
        p1 = lab("BatchNorm：沿列统计", 28, KC, weight=BOLD).move_to([px0, 2.55, 0], aligned_edge=LEFT)
        p2 = M("μ = (2 + 1 + 4 + 5) / 4 = 3", 26, INK).move_to([px0, 1.85, 0], aligned_edge=LEFT)
        p3 = M("σ² = (1 + 4 + 1 + 4) / 4 = 2.5", 26, INK).move_to([px0, 1.25, 0], aligned_edge=LEFT)
        p4 = M(f"σ = {s2(BN_SD)}", 26, INK).move_to([px0, 0.65, 0], aligned_edge=LEFT)
        self.say("BatchNorm 沿列：d₁ 这一列是 2、1、4、5，均值 μ = 3。",
                 FadeOut(fm), FadeOut(fm2), Create(hc), FadeIn(p1), FadeIn(p2), run_time=0.9)
        outc = vrow(BN_OUT, KC, w=1.0).move_to([0, -0.7, 0])
        outl = lab("d₁ 列归一化后", 24, KC).next_to(outc, LEFT, buff=0.3)
        self.sayq(f"方差 2.5，σ = {s2(BN_SD)}；这一列变成 −0.63、−1.26、0.63、1.26。",
                  ([FadeIn(p3), FadeIn(p4)], 0.6), ([FadeIn(outc, shift=DOWN * 0.25), FadeIn(outl)], 0.9), extra=0.3)
        two = VGroup(SurroundingRectangle(VGroup(rows[0][0], rows[1][0]), color=QC, buff=0.1, stroke_width=3),
                     SurroundingRectangle(VGroup(rows[2][0], rows[3][0]), color=PURPLE, buff=0.1, stroke_width=3))
        tw = lab("句 1 的 token 和句 2 的数一起算统计量", 26, PURPLE).move_to([0, -1.55, 0])
        self.say("注意这 4 个数来自两句话：句 1 的 token 是和句 2 一起归一化的。",
                 Create(two), FadeIn(tw), run_time=0.8, extra=0.3)

        hr = SurroundingRectangle(rows[1], color=VC, buff=0.06, stroke_width=4)
        q1 = lab("LayerNorm：沿行统计", 28, VC, weight=BOLD).move_to([px0, 2.55, 0], aligned_edge=LEFT)
        q2 = M("μ = (1+2+3+4+5) / 5 = 3", 26, INK).move_to([px0, 1.85, 0], aligned_edge=LEFT)
        q3 = M("σ² = (4+1+0+1+4) / 5 = 2", 26, INK).move_to([px0, 1.25, 0], aligned_edge=LEFT)
        q4 = M(f"σ = {s2(LN_SD)}", 26, INK).move_to([px0, 0.65, 0], aligned_edge=LEFT)
        self.say("LayerNorm 沿行：句 1 位 2 这一行是 1 到 5，μ = 3，σ² = 2。",
                 FadeOut(VGroup(hc, two, tw, outc, outl, p1, p2, p3, p4)), Create(hr), FadeIn(q1), FadeIn(q2),
                 FadeIn(q3), FadeIn(q4), run_time=1.0)
        outr = vrow(LN_OUT, VC, w=1.0).move_to([0.4, -0.7, 0])
        outrl = lab("这一行归一化后", 24, VC).next_to(outr, LEFT, buff=0.3)
        chk = lab("均值 0、方差 1，只用了它自己的 5 个数", 26, VC).move_to([0, -1.55, 0])
        self.say("这一行变成 −1.41、−0.71、0、0.71、1.41：均值 0、方差 1，只用它自己。",
                 FadeIn(outr, shift=DOWN * 0.25), FadeIn(outrl), FadeIn(chk), run_time=1.0, extra=0.3)
        cnt = lab("BN：每列一组，共 D = 5 组        LN：每行一组，共 B·T = 4 组", 26, INK).move_to([0, -2.2, 0])
        self.say("BN 每个特征一组统计量，共 D 组；LN 每个 token 一组，共 B·T 组。", FadeIn(cnt, shift=UP * 0.1), run_time=0.6)
        self.wipe()
        self.show_card("面试先说清统计轴。", interview(
            "BN：每个特征在 B·T 个 token 上统计，统计量跨样本",
            "LN / RMSNorm：每个 token 在自己的 D 维上统计",
            "所以 LN 和 batch 无关，训练和推理行为一致"), extra=2.0)

    # ================================================================ 3
    def s_bn(self):
        self.section("BN 为什么不适合 LLM", "3")
        rows, rl, cl = mat_view(XM)
        tr = pbox(5.6, 0.62, QC, "训练：用当前 batch 的 μ、σ", 24).move_to([3.3, 2.3, 0])
        ev = pbox(5.6, 0.62, OC, "推理：用滑动平均的 running stats", 24).move_to([3.3, 1.5, 0])
        self.say("BN 训练时用当前 batch 的 μ、σ，推理时换成滑动平均：两套行为。",
                 FadeIn(rows), FadeIn(rl), FadeIn(cl), FadeIn(tr), FadeIn(ev), run_time=1.0)

        padrow = VGroup(*[cell("0", 0.72, 0.5, fill=tint(RED, 0.3), stroke=RED, size=24) for _ in range(5)]
                        ).arrange(RIGHT, buff=0.06).move_to(rows[3])
        padl = lab("padding", 24, RED).next_to(rl[3], DOWN, buff=0.12)
        self.say("问题一，变长要补 padding：假设句 2 只有 1 个 token，位 2 补 0。",
                 FadeOut(tr), FadeOut(ev), Transform(rows[3], padrow), FadeIn(padl), run_time=1.0)
        col = VGroup(*[rows[i][0] for i in range(4)])
        hc = SurroundingRectangle(col, color=KC, buff=0.06, stroke_width=4)
        px0 = 0.3
        a1 = lab("d₁ 列：2、1、4、0", 26, INK).move_to([px0, 2.5, 0], aligned_edge=LEFT)
        a2 = M(f"μ：3 → {PBN_MU:.2f}", 26, KC).move_to([px0, 1.85, 0], aligned_edge=LEFT)
        a3 = M(f"σ：{s2(BN_SD)} → {s2(PBN_SD)}", 26, KC).move_to([px0, 1.25, 0], aligned_edge=LEFT)
        self.say(f"d₁ 列变成 2、1、4、0：μ 从 3 掉到 {PBN_MU:.2f}，σ 从 {s2(BN_SD)} 变成 {s2(PBN_SD)}。",
                 Create(hc), FadeIn(a1), FadeIn(a2), FadeIn(a3), run_time=0.9)
        h0 = SurroundingRectangle(rows[0][0], color=RED, buff=0.06, stroke_width=4)
        b1 = VGroup(lab("句1·位1 的 BN 输出", 26, INK), M(f"{s2(BN_OUT[0])}  →  {s2(PBN_OUT[0])}", 30, RED)
                    ).arrange(RIGHT, buff=0.4).move_to([0, -0.55, 0])
        lnr = vrow(L0, VC, w=0.9).move_to([1.0, -1.35, 0])
        lnl = lab("LN 输出不变", 24, VC).next_to(lnr, LEFT, buff=0.3)
        self.sayq(f"句 1 位 1 自己的数没变，BN 输出却从 {s2(BN_OUT[0])} 跳到 {s2(PBN_OUT[0])}；LN 只看这一行，输出不变。",
                  ([Create(h0), FadeIn(b1, shift=UP * 0.1)], 0.9), ([FadeIn(lnr), FadeIn(lnl)], 0.8), extra=0.3)
        fut = lab("同一句里，位 1 也会随位 2 变：BN 让 token 看到了未来", 26, RED).move_to([0, -2.15, 0])
        self.say("同理位 1 会随同句的位 2 变：BN 绕过因果 mask，偷看了未来。",
                 FadeIn(fut, shift=UP * 0.1), run_time=0.7, extra=0.3)
        self.wipe()

        # ---- small batches
        top = M("μ 的抖动 ∝ σ/√n：n = 2 比 n = 256 抖 √128 = 11.3 倍", 26, INK).move_to([0, 2.6, 0])
        base, bx0, step = -1.75, -4.6, 1.85

        def hy(v):
            return v / 0.9 * 2.9
        bl = Line([-5.6, base, 0], [5.6, base, 0], color=INK2, stroke_width=2)
        ttl = lab("每步都是 128 个样本，BN 每 g 个样本算一次统计：训练 loss", 24, INK).move_to([0, 1.85, 0])
        bars = VGroup()
        for k, (g, v) in enumerate(GHOST):
            xc = bx0 + k * step
            c = VC if g == "LN" else KC
            nm = lab("LN" if g == "LN" else f"g = {g}", 24, c).move_to([xc, base - 0.32, 0])
            if v is None:
                bars.add(VGroup(M("NaN", 30, RED).move_to([xc, base + 0.4, 0]), nm))
                continue
            r = Rectangle(width=1.0, height=hy(v), stroke_width=0, fill_color=c, fill_opacity=0.85)
            r.move_to([xc, base + hy(v) / 2, 0])
            bars.add(VGroup(r, M(f"{v:.3f}", 22, INK).next_to(r, UP, buff=0.08), nm))
        self.say("问题二，小 batch：抖动和 √n 成反比，batch 2 比 256 抖 11.3 倍。",
                 FadeIn(top, shift=DOWN * 0.1), run_time=0.7)
        self.sayq("组越小 loss 越高：4 个一组 0.835，2 个一组直接 NaN；LN 0.247。",
                  ([FadeIn(ttl), FadeIn(bl)], 0.4),
                  ([LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in reversed(bars)], lag_ratio=0.25)], 1.6), extra=0.3)
        self.wipe()
        self.show_card("面试：BN 在 LLM 里的三个问题。", interview(
            "padding 和变长序列污染 batch 统计量",
            "跨样本、跨位置统计：token 看到别的句子和自己的未来",
            "小 batch 噪声大；推理 batch = 1 时只能用 running stats",
            "LN / RMSNorm 每个 token 自己算，训练推理一致"), extra=2.0)

    # ================================================================ 4
    def s_rms(self):
        self.section("RMSNorm：去掉减均值，只留缩放", "4")
        y1, y2 = 2.45, 1.7
        ln = VGroup(M("LN(x)  = γ ⊙ (x", 28, INK), M("− μ", 28, RED), M(") / √(σ² + ε)", 28, INK),
                    M("+ β", 28, RED)).arrange(RIGHT, buff=0.12).move_to([-0.6, y1, 0])
        rm = M("RMS(x) = γ ⊙ x / √(mean(x²) + ε)", 28, OC).move_to([-0.6, y2, 0])
        rm.align_to(ln, LEFT)
        crosses = VGroup(*[Line(p.get_corner(DL) + LEFT * 0.05, p.get_corner(UR) + RIGHT * 0.05, color=RED, stroke_width=4)
                           for p in (ln[1], ln[3])])
        self.sayq("LN 减均值、除标准差、乘 γ 加 β；RMSNorm 去掉减均值和 β，只除以 RMS。",
                  ([FadeIn(ln, shift=RIGHT * 0.2)], 0.8), ([Create(crosses), FadeIn(rm, shift=RIGHT * 0.2)], 0.9))

        cw = 0.95
        xr = vrow(XM[1], XC, w=cw, nd=0).move_to([-0.9, 0.65, 0])
        lr = vrow(LN_OUT, VC, w=cw).move_to([-0.9, 0.05, 0])
        rr = vrow(RMS_OUT, OC, w=cw).move_to([-0.9, -0.55, 0])
        labs = VGroup(M("x", 26, XC).next_to(xr, LEFT, buff=0.3), lab("LN", 24, VC).next_to(lr, LEFT, buff=0.3),
                      lab("RMSNorm", 24, OC).next_to(rr, LEFT, buff=0.3))
        st = VGroup(M(f"RMS = √(55/5) = {s2(RMS_ROW)}", 24, OC).next_to(xr, RIGHT, buff=0.4),
                    lab("均值 0", 24, VC).next_to(lr, RIGHT, buff=0.4),
                    lab(f"均值 {s2(RMS_OUT.mean())}，RMS 1", 24, OC).next_to(rr, RIGHT, buff=0.4))
        self.say(f"还是那一行 1 到 5：mean(x²) = 55/5 = 11，RMS = √11 = {s2(RMS_ROW)}。",
                 FadeIn(xr), FadeIn(labs[0]), FadeIn(st[0]), run_time=0.8)
        self.sayq(f"RMSNorm 输出 0.30 到 1.51：RMS 恰好是 1，均值 {s2(RMS_OUT.mean())} 没被移走。",
                  ([FadeIn(lr), FadeIn(labs[1]), FadeIn(st[1])], 0.6),
                  ([FadeIn(rr, shift=DOWN * 0.25), FadeIn(labs[2]), FadeIn(st[2])], 0.9), extra=0.3)
        id1 = M("RMS² = μ² + σ²：  11 = 9 + 2", 28, INK).move_to([0, -1.4, 0])
        id2 = M(f"cos(LN, RMS) = σ / RMS = 1/√(1 + (μ/σ)²) = {s2(COS)}", 26, SC).move_to([0, -2.1, 0])
        self.sayq(f"恒等式 RMS² = μ² + σ²。这一行 μ/σ = {s2(LN_MU / LN_SD)}，两个输出的夹角 cos 只有 {s2(COS)}。",
                  ([FadeIn(id1, shift=UP * 0.1)], 0.6), ([FadeIn(id2, shift=UP * 0.1)], 0.6), extra=0.3)
        self.wipe()

        # ---- why it works in real models + cost
        h1 = lab("训好的小模型里，17 个 norm 的输入", 26, INK).move_to([-3.2, 2.5, 0])
        big = VGroup(VGroup(M("|μ|/σ 中位数", 26, INK), M("0.07 ~ 0.18", 34, VC)).arrange(DOWN, buff=0.15),
                     VGroup(M("cos(LN, RMS)", 26, INK), M("≥ 0.976", 34, VC)).arrange(DOWN, buff=0.15)
                     ).arrange(RIGHT, buff=1.0).move_to([-3.2, 1.45, 0])
        self.say("但真实隐藏状态均值很小：|μ|/σ 中位数 0.07 到 0.18，cos 都在 0.976 以上。",
                 FadeIn(h1), FadeIn(big, shift=UP * 0.15), run_time=0.9, extra=0.3)
        xs = [1.4, 3.4, 5.4]
        th = VGroup(*[lab(t, 24, c).move_to([x, 2.5, 0]) for t, x, c in zip(["验证 loss", "RMSNorm", "LN"], xs, [INK, OC, VC])])
        vr = VGroup()
        for k, (sd, a, b) in enumerate(VAL):
            y = 1.85 - 0.6 * k
            vr.add(VGroup(lab(sd, 24, INK).move_to([xs[0], y, 0]), M(f"{a:.3f}", 26, OC).move_to([xs[1], y, 0]),
                          M(f"{b:.3f}", 26, VC).move_to([xs[2], y, 0])))
        self.say("只换 norm：验证 loss 0.908 对 0.912；换个种子就差 0.02，比这还大。",
                 FadeIn(th), FadeIn(vr), run_time=0.9, extra=0.3)
        cx = [-4.0, 0.2, 3.8]
        ch = VGroup(*[lab(t, 24, c).move_to([x, 0.05, 0]) for t, x, c in zip(["", "LayerNorm", "RMSNorm"], cx, [INK, VC, OC])])
        crows = [("统计量", "μ 和 σ²", "只有 mean(x²)"), ("参数（D = 768）", "γ、β 共 1536", "γ 共 768")]
        cr = VGroup()
        for k, (a, b, c) in enumerate(crows):
            y = -0.6 - 0.6 * k
            cr.add(VGroup(lab(a, 24, INK).move_to([cx[0], y, 0]), lab(b, 24, INK).move_to([cx[1], y, 0]),
                          lab(c, 24, OC).move_to([cx[2], y, 0])))
        sp = lab("少一次归约、少一组参数：效果不掉，整网快 7% ~ 64%", 26, OC).move_to([0, -2.1, 0])
        self.sayq("省在哪：只算一次 mean(x²)，参数少一半；效果不掉，整网快 7% 到 64%。",
                  ([FadeIn(ch), FadeIn(cr)], 0.7), ([FadeIn(sp, shift=UP * 0.1)], 0.5), extra=0.3)
        self.wipe()
        self.show_card("误解：RMSNorm 没有参数。", misc(
            "RMSNorm 只是除以 RMS，没有可学参数",
            ["还有 D 个 γ（初始为 1），每一维一个缩放",
             "没有它，进每个子层的输入各维尺度都被钉死",
             "转换权重漏了 norm.weight 不会报错，效果却会崩"]), extra=2.0)
        self.wipe()
        self.show_card("面试这样答 RMSNorm。", interview(
            "去掉 re-centering 和 β，只保留 re-scaling 和 γ",
            "RMS² = μ² + σ²；隐藏状态里 μ/σ 很小，方向几乎和 LN 一样",
            "少一次归约、参数少一半，效果相当，所以 Llama、Qwen 都用它"), extra=2.0)

    # ================================================================ 5
    def s_prepost(self):
        self.section("Post-Norm 与 Pre-Norm：LN 放在哪", "5")

        def block(cx, pre):
            g = VGroup()
            yb, yt = -1.85, 2.3
            xin = M("xₗ", 28, INK).move_to([cx, yb, 0])
            xout = M("xₗ₊₁", 28, INK).move_to([cx, yt, 0])
            bx = cx + 1.45
            if pre:
                yp = 1.3
                p = plus().move_to([cx, yp, 0])
                main = VGroup(Line([cx, yb + 0.25, 0], p.get_bottom(), color=VC, stroke_width=5),
                              arrow(p.get_top(), xout.get_bottom(), color=VC, buff=0.05, sw=5))
                ln = pbox(1.3, 0.55, KC, "LN").move_to([bx, -0.65, 0])
                ff = pbox(1.3, 0.55, QC, "F").move_to([bx, 0.4, 0])
                br = VGroup(Line([cx, -1.45, 0], [bx, -1.45, 0], color=QC, stroke_width=2.5),
                            arrow([bx, -1.45, 0], ln.get_bottom(), color=QC, buff=0.02),
                            arrow(ln.get_top(), ff.get_bottom(), color=QC, buff=0.02),
                            Line(ff.get_top(), [bx, yp, 0], color=QC, stroke_width=2.5),
                            arrow([bx, yp, 0], p.get_right(), color=QC, buff=0.02))
                g.add(main, br, ln, ff, p, xin, xout)
                hl = main
            else:
                yp = 0.55
                p = plus().move_to([cx, yp, 0])
                ln = pbox(1.3, 0.55, KC, "LN").move_to([cx, 1.45, 0])
                ff = pbox(1.3, 0.55, QC, "F").move_to([bx, -0.45, 0])
                main = VGroup(Line([cx, yb + 0.25, 0], p.get_bottom(), color=INK2, stroke_width=4),
                              arrow(p.get_top(), ln.get_bottom(), color=INK2, buff=0.02, sw=4),
                              arrow(ln.get_top(), xout.get_bottom(), color=INK2, buff=0.05, sw=4))
                br = VGroup(Line([cx, -1.45, 0], [bx, -1.45, 0], color=QC, stroke_width=2.5),
                            arrow([bx, -1.45, 0], ff.get_bottom(), color=QC, buff=0.02),
                            Line(ff.get_top(), [bx, yp, 0], color=QC, stroke_width=2.5),
                            arrow([bx, yp, 0], p.get_right(), color=QC, buff=0.02))
                g.add(main, br, ln, ff, p, xin, xout)
                hl = ln
            return g, hl

        post, post_ln = block(-4.3, False)
        pre, pre_main = block(1.9, True)
        tp = lab("Post-Norm（原版 Transformer、BERT）", 24, KC).move_to([-3.6, 2.85, 0])
        tq = lab("Pre-Norm（GPT-2 之后、Llama、Qwen）", 24, VC).move_to([2.6, 2.85, 0])
        fp = M("xₗ₊₁ = LN(xₗ + F(xₗ))", 26, INK).move_to([-3.6, -2.3, 0])
        fq = M("xₗ₊₁ = xₗ + F(LN(xₗ))", 26, INK).move_to([2.6, -2.3, 0])
        self.sayq("Post-Norm：先相加再 LN。LN 压在主干上，每层都要穿过它。",
                  ([FadeIn(post), FadeIn(tp), FadeIn(fp)], 1.1), ([Indicate(post_ln, color=RED, scale_factor=1.15)], 0.8))
        self.sayq("Pre-Norm：LN 只在分支入口，主干是一条只做加法的直通路。",
                  ([FadeIn(pre), FadeIn(tq), FadeIn(fq)], 1.1), ([Indicate(pre_main, color=VC, scale_factor=1.05)], 0.8))
        self.wipe()

        # ---- derivation
        x0 = -6.2
        ph = lab("Pre-Norm", 26, VC, weight=BOLD).move_to([x0, 2.6, 0], aligned_edge=LEFT)
        p1 = M("x_L = x₀ + F₁ + F₂ + … + F_L", 28, INK).move_to([x0, 2.0, 0], aligned_edge=LEFT)
        p2a = M("∂x_L/∂xₗ = Π (I + ∂Fₖ/∂xₖ) =", 28, INK)
        p2b = M("I", 30, VC)
        p2c = M("+ Σ ∂Fₖ/∂xₖ + …", 28, INK)
        p2 = VGroup(p2a, p2b, p2c).arrange(RIGHT, buff=0.18).move_to([x0, 1.35, 0], aligned_edge=LEFT)
        ib = SurroundingRectangle(p2b, color=VC, buff=0.1, stroke_width=3)
        il = lab("直通路：梯度原样到达第 l 层", 24, VC).next_to(p2, RIGHT, buff=0.3)
        if il.get_right()[0] > 6.6:
            il.next_to(p2, DOWN, buff=0.12, aligned_edge=RIGHT)
        self.sayq("Pre-Norm 展开是 x₀ 加各层 F；对 xₗ 求导，连乘展开后总有一项 I，F 再小也挡不住。",
                  ([FadeIn(ph), FadeIn(p1, shift=RIGHT * 0.2)], 0.8), ([FadeIn(p2, shift=RIGHT * 0.2)], 0.8),
                  ([Create(ib), FadeIn(il)], 0.6), extra=0.3)
        qh = lab("Post-Norm", 26, KC, weight=BOLD).move_to([x0, 0.35, 0], aligned_edge=LEFT)
        q1 = M("∂xₗ₊₁/∂xₗ = J_LN · (I + ∂F/∂x)", 28, INK).move_to([x0, -0.25, 0], aligned_edge=LEFT)
        q2 = M("J_LN = (I − 11ᵀ/D − x̂x̂ᵀ/D) / σ", 28, KC).move_to([x0, -0.9, 0], aligned_edge=LEFT)
        q2l = lab("投影掉两个方向，再除以 σ", 24, KC).next_to(q2, RIGHT, buff=0.4)
        q3 = M("∂x_L/∂xₗ = Π J_LN,ₖ · (I + ∂Fₖ/∂xₖ)", 28, INK).move_to([x0, -1.55, 0], aligned_edge=LEFT)
        q3l = lab("没有单独的 I", 24, RED).next_to(q3, RIGHT, buff=0.4)
        self.sayq("Post-Norm 每层多乘一个 LN 的雅可比，主干上没有单独的 I，只能一层层连乘。",
                  ([FadeIn(qh), FadeIn(q1, shift=RIGHT * 0.2), FadeIn(q2, shift=RIGHT * 0.2), FadeIn(q2l)], 1.0),
                  ([FadeIn(q3, shift=RIGHT * 0.2), FadeIn(q3l)], 0.8), extra=0.6)
        q4 = VGroup(lab(f"初始化时 σ ≈ {s2(SD_POST)}，净系数偏 5%：", 26, INK),
                    M(f"0.95⁴⁸ = {DRIFT[0][1]:.3f}", 28, RED), M(f"1.05⁴⁸ = {DRIFT[1][1]:.1f}", 28, RED)
                    ).arrange(RIGHT, buff=0.45).move_to([0, -2.25, 0])
        self.say(f"每层除以 σ ≈ {s2(SD_POST)}、F 再乘回来；净系数偏 5%，48 层就是 0.085 或 10.4。",
                 FadeIn(q4, shift=UP * 0.1), run_time=0.8, extra=0.3)
        self.wipe()

        # ---- per-layer gradient norms at init (toy) and 50-layer table
        L = len(G_POST)
        X0 = -5.9
        bw, step = 0.2, 0.5

        def gy(v):
            return v / 0.75 * 3.3
        base = -1.7
        bl = Line([X0 - 0.1, base, 0], [X0 + L * step + 0.05, base, 0], color=INK2, stroke_width=2)
        bp, bq = VGroup(), VGroup()
        for l in range(L):
            xc = X0 + 0.28 + l * step
            for v, c, grp, off in [(G_POST[l], KC, bp, -bw / 2 - 0.01), (G_PRE[l], VC, bq, bw / 2 + 0.01)]:
                r = Rectangle(width=bw, height=gy(v), stroke_width=0, fill_color=c, fill_opacity=0.9)
                r.move_to([xc + off, base + gy(v) / 2, 0])
                grp.add(r)
        xt = VGroup(*[M(str(l + 1), 22, INK).move_to([X0 + 0.28 + l * step, base - 0.25, 0]) for l in (0, 3, 7, 11)])
        xn = lab("第几层（12 = 靠近输出）", 22, INK).move_to([X0 + 0.28 + 5.5 * step, base - 0.62, 0])
        ttl = lab("初始化时各层 W₂ 的梯度范数", 24, INK).move_to([X0 + L * step / 2, 2.65, 0])
        lp = lab(f"Post-Norm：{s2(G_POST[0])} → {s2(G_POST[-1])}", 24, KC)
        lq = lab(f"Pre-Norm：{s2(G_PRE[0])} → {s2(G_PRE[-1])}", 24, VC)
        leg = VGroup(lp, lq).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to([X0 + 0.05, 2.0, 0], aligned_edge=LEFT)
        self.say(f"12 层玩具网络初始化：Post-Norm 梯度越靠近输出越大，{s2(G_POST[0])} 涨到 {s2(G_POST[-1])}；Pre-Norm 缓慢下降。",
                 FadeIn(bl), FadeIn(xt), FadeIn(xn), FadeIn(ttl),
                 LaggedStart(*[GrowFromEdge(b, DOWN) for b in bp], lag_ratio=0.06),
                 LaggedStart(*[GrowFromEdge(b, DOWN) for b in bq], lag_ratio=0.06), FadeIn(leg), run_time=1.6)

        tx = [1.45, 3.15, 4.55, 5.95]
        th = VGroup(lab("50 层", 24, INK, weight=BOLD).move_to([tx[0], 2.65, 0]),
                    *[lab(f"第 {l} 层", 24, INK).move_to([x, 2.65, 0]) for l, x in zip((1, 25, 50), tx[1:])])
        trs = VGroup()
        for k, (nm, c, vals) in enumerate(DEEP50):
            y = 1.95 - 0.62 * k
            trs.add(VGroup(lab(nm, 22, c).move_to([tx[0], y, 0]),
                           *[(lab(v, 22, c) if "下溢" in v else M(v, 22, c)).move_to([x, y, 0]) for v, x in zip(vals, tx[1:])]))
        tnote = lab("‖∂L/∂W₁‖", 24, OC).move_to([3.9, 0.05, 0])
        self.say("50 层极端情形：不加残差，第 1 层梯度下溢成 0；Pre-Norm 每层都在 0.2 到 0.3。",
                 FadeIn(th), FadeIn(trs), FadeIn(tnote), run_time=1.0, extra=0.3)
        self.wipe()
        self.show_card("面试这样答梯度路径。", interview(
            "Pre-Norm：x_L = x₀ + Σ F，∂x_L/∂xₗ 里总有一项 I，梯度直通",
            "Post-Norm：主干上每层一个 LN，梯度要连乘 L 个 J_LN·(I + ∂F/∂x)",
            "初始化时 Post-Norm 靠近输出的梯度大、各层不均衡"), extra=2.0)

    # ================================================================ 6
    def s_warmup(self):
        self.section("为什么 Post-Norm 离不开 warmup", "6")
        cx = [-4.4, -0.9, 1.6, 4.1]
        hd = VGroup(lab("学习率", 24, INK).move_to([cx[0], 2.55, 0]),
                    *[M(f"lr = {lr}", 26, INK).move_to([x, 2.55, 0]) for lr, x in zip(LRS, cx[1:])])
        rows, cells = VGroup(), []
        for k, (a, b, vals, c) in enumerate(LRTAB):
            y = 1.65 - 1.0 * k
            nm = VGroup(lab(a, 24, c, weight=BOLD), lab(b, 22, c)).arrange(DOWN, buff=0.06).move_to([cx[0], y, 0])
            cs = []
            for v, x in zip(vals, cx[1:]):
                bad = v > 3
                cs.append(cell(f"{v:.3f}" if not bad else f"{v:.2f}", 1.9, 0.68,
                               fill=tint(RED if bad else c, 0.45 if bad else 0.25), stroke=RED if bad else c, size=26
                               ).move_to([x, y, 0]))
            rows.add(nm); cells.append(cs)
        uni = lab(f"只学字符频率的 loss = {UNIGRAM:.2f}：高于 3 就是没学会", 26, RED).move_to([0, -1.55, 0])
        col = lambda j: [cells[k][j] for k in range(3)]
        self.sayq("12 层小 Transformer 训 100 步，三种配置 × 三个学习率；lr = 1e−3 时三个都能训。",
                  ([FadeIn(hd), FadeIn(rows), FadeIn(uni)], 0.9),
                  ([LaggedStart(*[FadeIn(c) for c in col(0)], lag_ratio=0.3)], 1.0), extra=0.3)
        self.say("lr = 1e−2：无 warmup 的 Post-Norm 停在 3.20，接近只学字频的 3.41。",
                 FadeIn(cells[0][1], scale=1.1), run_time=0.7, extra=0.3)
        self.say("加 50 步 warmup 救回到 1.40；Pre-Norm 不要 warmup，直接 0.99。",
                 FadeIn(cells[1][1]), FadeIn(cells[2][1]), run_time=0.8, extra=0.3)
        self.say("lr = 3e−2：Post-Norm 加了 warmup 也崩到 3.42；Pre-Norm 1.24。",
                 LaggedStart(*[FadeIn(c) for c in col(2)], lag_ratio=0.3), run_time=1.0, extra=0.3)
        self.wipe()
        self.show_card("误解：Pre-Norm 全面更好。", misc(
            "Pre-Norm 全面优于 Post-Norm",
            ["Pre-Norm 好训、对学习率不敏感，代价在下一节",
             "Post-Norm 一旦训稳，最终效果常常更好",
             "DeepNorm：xₗ₊₁ = LN(α·xₗ + F(xₗ))，改良 Post 训到 1000 层"]), extra=2.0)
        self.wipe()
        self.show_card("面试这样答 warmup。", interview(
            "Post-Norm 初始化时输出层附近梯度大，大学习率容易训崩",
            "所以要 warmup：先小步走，再升到目标学习率",
            "Pre-Norm 主干恒等，可以少用甚至不用 warmup、用更大的学习率"), extra=2.0)

    # ================================================================ 7
    def s_cost(self):
        self.section("Pre-Norm 的代价：残差流越加越大", "7")
        eq = M("x_L = x₀ + Σ Fₗ(LN(xₗ))", 30, INK).move_to([0, 2.6, 0])
        base, x0 = -1.7, -5.4

        def hy(v):
            return v / 1.5 * 2.9
        bl = Line([x0 - 0.3, base, 0], [x0 + 4 * 1.0 + 0.6, base, 0], color=INK2, stroke_width=2)
        bars = VGroup()
        for k, v in enumerate(MM_RMS):
            xc = x0 + k * 1.0
            r = Rectangle(width=0.62, height=max(hy(v), 0.03), stroke_width=0, fill_color=VC, fill_opacity=0.85)
            r.move_to([xc, base + max(hy(v), 0.03) / 2, 0])
            bars.add(VGroup(r, M(f"{v:.2f}", 22, INK).next_to(r, UP, buff=0.08),
                            lab("emb" if k == 0 else f"{k} 层", 22, INK).move_to([xc, base - 0.3, 0])))
        bt = lab("训好的 4 层小模型：残差流 RMS", 24, VC).move_to([x0 + 2.0, 1.85, 0])
        self.sayq("Pre-Norm 主干只加不减：训好的 4 层小模型，残差流 RMS 从 0.05 涨到 1.40。",
                  ([FadeIn(eq, shift=DOWN * 0.1)], 0.6),
                  ([FadeIn(bt), FadeIn(bl), LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in bars], lag_ratio=0.2)], 1.2))

        # relative update per layer (toy at init)
        rx0, rstep = 0.6, 0.48

        def ry(v):
            return v / 0.6 * 2.9
        rbl = Line([rx0 - 0.3, base, 0], [rx0 + 11 * rstep + 0.3, base, 0], color=INK2, stroke_width=2)
        rb = VGroup()
        for l, v in enumerate(REL_PRE):
            r = Rectangle(width=0.32, height=ry(v), stroke_width=0, fill_color=OC, fill_opacity=0.85)
            r.move_to([rx0 + l * rstep, base + ry(v) / 2, 0])
            rb.add(r)
        rl = VGroup(M(f"{REL_PRE[0]:.0%}", 22, INK).next_to(rb[0], UP, buff=0.08),
                    M(f"{REL_PRE[-1]:.0%}", 22, INK).next_to(rb[-1], UP, buff=0.08))
        rxt = VGroup(*[M(str(l + 1), 22, INK).move_to([rx0 + l * rstep, base - 0.25, 0]) for l in (0, 5, 11)])
        rtt = VGroup(lab("每层改动占残差流的比例", 24, OC), lab("‖F(LN(xₗ))‖ / ‖xₗ‖", 22, OC)
                     ).arrange(DOWN, buff=0.08).move_to([rx0 + 5.5 * rstep, 1.95, 0])
        rxn = lab("第几层", 22, INK).move_to([rx0 + 5.5 * rstep, base - 0.6, 0])
        self.sayq(f"代价一：每层加的量差不多，分母却越来越大，改动占比从 {REL_PRE[0]:.0%} 降到 {REL_PRE[-1]:.0%}。",
                  ([FadeIn(rbl), FadeIn(rtt), FadeIn(rxt), FadeIn(rxn), LaggedStart(*[GrowFromEdge(b, DOWN) for b in rb], lag_ratio=0.08),
                    FadeIn(rl)], 1.5), ([Indicate(rb[-4:], color=RED, scale_factor=1.05)], 1.0), extra=0.3)
        self.wipe()

        # ---- logits temperature
        g12 = VGroup(lab("训好的 12 层模型，残差流 RMS", 24, VC), M(f"{PRE12[0]:.2f} → {PRE12[1]:.2f}", 28, VC),
                     lab(f"涨 {GROW12:.1f} 倍", 24, VC)).arrange(RIGHT, buff=0.5).move_to([0, 2.4, 0])
        self.say(f"代价二：x_L 的尺度随深度漂，12 层模型从 {PRE12[0]:.2f} 涨到 {PRE12[1]:.2f}，{GROW12:.1f} 倍。",
                 FadeIn(g12), run_time=0.8)
        z0 = vrow(Z0, SC, w=1.0, nd=0).move_to([-2.2, 1.2, 0])
        p0 = vrow(P0, OC, w=1.0).move_to([2.6, 1.2, 0])
        z1 = vrow(Z0 * GROW12, SC, w=1.0, nd=1).move_to([-2.2, 0.1, 0])
        p1 = vrow(P1, RED, w=1.0).move_to([2.6, 0.1, 0])
        a0 = arrow(z0.get_right(), p0.get_left(), color=INK2)
        a1 = arrow(z1.get_right(), p1.get_left(), color=INK2)
        sl = lab("softmax", 22, INK).next_to(a0, UP, buff=0.05)
        lz = lab("logits", 24, SC).next_to(z0, LEFT, buff=0.3)
        lz2 = lab(f"× {GROW12:.1f}", 24, SC).next_to(z1, LEFT, buff=0.3)
        self.say("logits 也跟着放大。2、1、0 的 softmax 是 0.67、0.24、0.09；",
                 FadeIn(z0), FadeIn(lz), GrowArrow(a0), FadeIn(sl), FadeIn(p0), run_time=1.0)
        self.say(f"放大 {GROW12:.1f} 倍后变成 0.98、0.02、0.00：温度被深度偷偷改了。",
                 FadeIn(z1, shift=DOWN * 0.25), FadeIn(lz2), GrowArrow(a1), FadeIn(p1), run_time=1.0, extra=0.3)
        chain = VGroup(pbox(2.2, 0.66, VC, "x_L（越来越大）", 22),
                       pbox(1.9, 0.66, KC, "final norm", 22),
                       pbox(1.6, 0.66, QC, "lm_head", 22),
                       pbox(1.4, 0.66, SC, "logits", 22)).arrange(RIGHT, buff=0.55).move_to([0, -1.2, 0])
        carr = VGroup(*[arrow(chain[i].get_right(), chain[i + 1].get_left(), color=INK2, buff=0.06) for i in range(3)])
        self.say("所以末尾要加 final norm：先拉回固定尺度，温度只由 γ 和 lm_head 决定。",
                 LaggedStart(*[FadeIn(c, shift=RIGHT * 0.15) for c in chain], lag_ratio=0.25), Create(carr), run_time=1.4)
        pn = lab(f"Post-Norm 不需要：每层最后一步就是 LN，残差流范数恒为 √64 = {N_POST[-1]:.0f}", 24, KC).move_to([0, -2.15, 0])
        self.say("Post-Norm 不需要：每层最后一步已经是 LN。", FadeIn(pn, shift=UP * 0.1), run_time=0.6)
        self.wipe()
        self.show_card("误解：final norm 可有可无。", misc(
            f"小模型去掉 final norm 也能训（{NOFINAL[0]:.3f} 对 {NOFINAL[1]:.3f}），所以它可有可无",
            ["12 层、100 步看不出来；层数多、训得久时 x_L 的尺度会漂",
             "它几乎零成本，漏掉它是一类不报错、只让训练变差的 bug"]), extra=2.0)
        self.wipe()
        self.show_card("面试这样答 Pre-Norm 的代价。", interview(
            "残差流只加不减，范数随深度增长",
            "深层输出相对残差流越来越小，贡献被稀释",
            "x_L 尺度会漂，所以最后要 final norm 再接 lm_head"), extra=2.0)

    # ================================================================ 8
    def s_scale(self):
        self.section("初始化与残差缩放：1/√(2L)", "8")
        x0 = -6.2
        f1 = M("Var(x_N) ≈ Var(x₀) + N · v", 32, OC).move_to([x0, 2.5, 0], aligned_edge=LEFT)
        f1l = lab("各子层输出近似独立，方差直接相加", 26, INK).next_to(f1, DOWN, buff=0.2, aligned_edge=LEFT)
        self.say("残差流一路相加：各子层输出近似独立，方差随深度线性涨。",
                 FadeIn(f1, shift=RIGHT * 0.2), FadeIn(f1l), run_time=0.8)
        r1 = VGroup(lab("不缩放", 26, RED, weight=BOLD), M("1 + 48 × 1 = 49", 28, INK),
                    M("范数 ×7", 28, RED)).arrange(RIGHT, buff=0.6).move_to([x0, 1.15, 0], aligned_edge=LEFT)
        r2 = VGroup(lab("× 1/√48", 26, VC, weight=BOLD), M("1 + 48 × 1/48 = 2", 28, INK),
                    M("范数 ×1.41", 28, VC)).arrange(RIGHT, buff=0.6).move_to([x0, 0.45, 0], aligned_edge=LEFT)
        for r in (r1, r2):
            r[1].move_to([x0 + 2.0, r[1].get_y(), 0], aligned_edge=LEFT)
            r[2].move_to([x0 + 6.6, r[2].get_y(), 0], aligned_edge=LEFT)
        self.say("设 Var(x₀) = 1、每个子层 v = 1：加 48 次后方差 49，范数涨到 7 倍。", FadeIn(r1, shift=RIGHT * 0.2), run_time=0.8)
        self.say("写回主干的投影乘 1/√N：每次只加 v/N，48 次一共只多 1，范数只涨 1.41 倍。",
                 FadeIn(r2, shift=RIGHT * 0.2), run_time=0.8, extra=0.3)
        n1 = M("N = 2L：每个 block 加两次（注意力、FFN）", 28, INK).move_to([x0, -0.35, 0], aligned_edge=LEFT)
        n2 = M("o_proj、down_proj：std = 0.02 / √(2L)", 28, OC).move_to([x0, -1.05, 0], aligned_edge=LEFT)
        n3 = lab(f"24 层：2L = 48，系数 1/√48 = {s2(1 / np.sqrt(NADD), 3)}", 26, INK).move_to([x0, -1.75, 0], aligned_edge=LEFT)
        self.sayq("N 是残差相加的次数：每个 block 加两次，所以 N = 2L；只缩写回主干的那个投影。",
                  ([FadeIn(n1, shift=RIGHT * 0.2)], 0.6), ([FadeIn(n2, shift=RIGHT * 0.2), FadeIn(n3)], 0.7), extra=0.3)
        self.wipe()

        # ---- measured: growth vs depth
        base, x00, step = -1.6, -5.4, 1.45

        def hy(v):
            return v / 8.5 * 3.3
        bl = Line([x00 - 0.6, base, 0], [x00 + 4 * step + 0.6, base, 0], color=INK2, stroke_width=2)
        braw, bscl = VGroup(), VGroup()
        for k, (d, a, b) in enumerate(zip(DEPTHS, GROW_RAW, GROW_SCL)):
            xc = x00 + k * step
            for v, c, grp, off in [(a, RED, braw, -0.27), (b, VC, bscl, 0.27)]:
                r = Rectangle(width=0.46, height=hy(v), stroke_width=0, fill_color=c, fill_opacity=0.85)
                r.move_to([xc + off, base + hy(v) / 2, 0])
                grp.add(VGroup(r, M(f"{v:.1f}" if c == RED else f"{v:.2f}", 22, INK).next_to(r, UP, buff=0.06)))
        xt = VGroup(*[M(str(d), 22, INK).move_to([x00 + k * step, base - 0.28, 0]) for k, d in enumerate(DEPTHS)])
        xn = lab("层数 L", 22, INK).move_to([x00 + 2 * step, base - 0.65, 0])
        tt = lab("初始化时 ‖x_L‖ / ‖x₀‖", 24, INK).move_to([x00 + 2 * step, 2.55, 0])
        lg = VGroup(lab("全部 N(0, 0.02)", 24, RED), lab("投影 × 1/√(2L)", 24, VC)).arrange(DOWN, aligned_edge=LEFT, buff=0.1
                                                                                         ).move_to([x00 - 0.5, 1.75, 0], aligned_edge=LEFT)
        self.sayq(f"24 层模型初始化：不缩放 {MM24['raw'][0]:.2f} 涨到 {MM24['raw'][1]:.2f}，5.6 倍；缩放后只到 {MM24['scl'][1]:.2f}，1.12 倍。",
                  ([FadeIn(tt), FadeIn(bl), FadeIn(xt), FadeIn(xn), FadeIn(lg)], 0.5),
                  ([GrowFromEdge(braw[3][0], DOWN), FadeIn(braw[3][1]), GrowFromEdge(bscl[3][0], DOWN), FadeIn(bscl[3][1])], 0.9),
                  extra=0.3)
        rest = [i for i in range(5) if i != 3]
        self.say("层数越多差得越多：48 层不缩放涨 8 倍，缩放后还是 1.12 倍，和深度无关。",
                 *[GrowFromEdge(braw[i][0], DOWN) for i in rest], *[FadeIn(braw[i][1]) for i in rest],
                 *[GrowFromEdge(bscl[i][0], DOWN) for i in rest], *[FadeIn(bscl[i][1]) for i in rest], run_time=1.2)
        tx = [2.9, 4.6, 6.0]
        th = VGroup(*[lab(t, 22, INK).move_to([x, 2.55, 0]) for t, x in zip(["24 层训练 loss", "第 20 步", "100 步"], tx)])
        t1 = VGroup(lab("不缩放", 24, RED).move_to([tx[0], 1.9, 0]), M(f"{TRAIN24['raw'][0]:.2f}", 26, RED).move_to([tx[1], 1.9, 0]),
                    M(f"{TRAIN24['raw'][1]:.2f}", 26, RED).move_to([tx[2], 1.9, 0]))
        t2 = VGroup(lab("缩放", 24, VC).move_to([tx[0], 1.3, 0]), M(f"{TRAIN24['scl'][0]:.2f}", 26, VC).move_to([tx[1], 1.3, 0]),
                    M(f"{TRAIN24['scl'][1]:.2f}", 26, VC).move_to([tx[2], 1.3, 0]))
        tn = VGroup(lab("缩放主要让前期", 24, OC), lab("下降得更快", 24, OC)).arrange(DOWN, buff=0.08).move_to([4.5, 0.2, 0])
        self.say("训练时：第 20 步缩放版 2.00、不缩放 2.49；100 步后汇合到 0.94 和 0.93。",
                 FadeIn(th), FadeIn(t1), FadeIn(t2), FadeIn(tn), run_time=0.9, extra=0.3)
        self.wipe()
        self.show_card("误解：有 norm 就不用管初始化。", misc(
            "有了 RMSNorm，初始化随便设",
            ["norm 只管子层的输入；残差流本身没人归一化，尺度由初始化定",
             f"共享 embedding 误用 N(0, 1)：初始 loss {TIED[0]:.1f}，正常应 ≈ ln 6400 = {TIED[1]:.2f}",
             "第 0 步先体检：初始 loss ≈ ln(词表大小)"]), extra=2.0)
        self.wipe()
        self.show_card("面试这样答残差缩放。", interview(
            "残差流方差 ≈ Var(x₀) + N·v，随层数线性增长",
            "写回主干的 o_proj、down_proj 初始化乘 1/√N，N = 2L",
            "每层只加 v/N，总增量和深度无关；GPT-2 就这么做"), extra=2.0)
