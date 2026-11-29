import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

if os.environ.get("MLA_DRAFT"):            # fast drafts: smaller frames, 15 fps
    config.pixel_width = 854
    config.pixel_height = 480
    config.frame_rate = 15


# ================================================================ toy MLA, computed here
# d = 8, 2 heads, d_h = 4, d_c = 3, d_c' = 4, d_h^R = 2, 4 tokens; inputs and weights rounded to 1 decimal
def _q1(a):
    return np.round(a, 1)


D, NH, DH, DC, DCQ, DR = 8, 2, 4, 3, 4, 2
_r = np.random.default_rng(5)
H = _q1(_r.normal(0, 1, (4, D)))                  # hidden states of 4 tokens (row vectors)
W_DKV = _q1(_r.normal(0, 0.45, (D, DC)))          # row convention: c = h @ W_DKV
W_UK = _q1(_r.normal(0, 0.6, (DC, NH * DH)))
W_UV = _q1(_r.normal(0, 0.6, (DC, NH * DH)))
W_DQ = _q1(_r.normal(0, 0.45, (D, DCQ)))
W_UQ = _q1(_r.normal(0, 0.6, (DCQ, NH * DH)))
W_QR = _q1(_r.normal(0, 0.6, (DCQ, NH * DR)))
W_KR = _q1(_r.normal(0, 0.45, (D, DR)))
C = H @ W_DKV                                    # latent c_KV (cached), 4 x 3
K = C @ W_UK                                     # expanded keys, 4 x 8 (2 heads x 4)
V = C @ W_UV
TP = 3                                           # the query is the newest token
CQ = H[TP] @ W_DQ                                # query latent, 4 numbers
Q1 = (CQ @ W_UQ)[:DH]                            # head-1 content query, 4 numbers
W1 = W_UK[:, :DH]                                # 3 x 4 (row conv.); W_UK head 1 = W1ᵀ, 4 x 3
QT = W1 @ Q1                                     # absorbed query q̃, 3 numbers
S = K[:, :DH] @ Q1                               # naive scores against 4 cached tokens
S_ABS = C @ QT
assert np.allclose(S, S_ABS)
PROD = H[TP] * W_DKV[:, 0]                       # the 8 products that make c_0
assert abs(PROD.sum() - C[TP, 0]) < 1e-12 and f"{C[TP, 0]:.2f}" == "-0.25"
assert np.allclose(np.round(C * 100), C * 100)  # 1-decimal x 1-decimal: c is exact at 2 decimals
assert np.linalg.matrix_rank(W_DKV @ W_UK) == 3 and np.linalg.matrix_rank(np.c_[W_DKV @ W_UK, W_DKV @ W_UV]) == 3
assert not np.allclose(K[TP, :DH], K[TP, DH:])  # the two heads get different keys
A = np.exp(S / np.sqrt(DH)); A /= A.sum()        # attention weights (content only, scale 1/√4)
OBAR = A @ C                                     # weighted sum in latent space, 3 numbers
O_NAIVE = A @ V[:, :DH]
O_ABS = OBAR @ W_UV[:, :DH]
assert np.allclose(O_NAIVE, O_ABS)
assert abs(sum(float(f"{a:.2f}") for a in A) - 1) < 1e-9
assert np.abs(np.r_[C.ravel(), K.ravel(), V.ravel(), Q1, QT, CQ]).max() < 3.0


def rope(x, pos, base=100.0):
    """toy RoPE: adjacent pairs, θ_i = base^(-2i/d)."""
    out = np.array(x, dtype=float).copy(); d = len(x)
    for i in range(d // 2):
        th = pos * base ** (-2 * i / d)
        a, b = x[2 * i], x[2 * i + 1]
        out[2 * i], out[2 * i + 1] = a * np.cos(th) - b * np.sin(th), a * np.sin(th) + b * np.cos(th)
    return out


def rmat(pos, d=DH):
    return np.stack([rope(e, pos) for e in np.eye(d)], axis=1)     # rmat(p) @ x == rope(x, p)


# RoPE applied straight to k_C: score_j = (R_t q)ᵀ(R_j W_UK c_j) = qᵀ R_(j−t) W_UK c_j
QT_J = [W1 @ rmat(j - TP).T @ Q1 for j in range(4)]
S_TRUE = np.array([rope(Q1, TP) @ rope(K[j, :DH], j) for j in range(4)])
for j in range(4):
    assert abs(S_TRUE[j] - QT_J[j] @ C[j]) < 1e-9
assert np.allclose(QT_J[TP], QT) and abs(S_TRUE[TP] - S[TP]) < 1e-9
assert all(abs(S_TRUE[j] - S[j]) > 0.15 for j in range(3))
R1 = rmat(1, 2)
assert f"{R1[0, 0]:.2f}" == "0.54" and f"{R1[1, 0]:.2f}" == "0.84"

# decoupled RoPE (2 rotary dims): per-head q_R from c_Q, one shared k_R per token from h
QR = rope(CQ @ W_QR[:, :DR], TP)
KR = np.array([rope(H[j] @ W_KR, j) for j in range(4)])
SR = KR @ QR
TOT = S + SR
W_ATT = np.exp(TOT / np.sqrt(DH + DR)); W_ATT /= W_ATT.sum()
WND = 2 if abs(sum(float(f"{w:.2f}") for w in W_ATT) - 1) < 1e-9 else 3
assert abs(sum(float(f"{w:.{WND}f}") for w in W_ATT) - 1) < 1e-9
# the naive concat dot product equals content + rotary parts
for j in range(4):
    assert abs(np.r_[Q1, QR] @ np.r_[K[j, :DH], KR[j]] - TOT[j]) < 1e-9

# ================================================================ DeepSeek-V3 sizes
NH_R, DH_R, DC_R, DR_R, DCQ_R, DM, LAYERS = 128, 128, 512, 64, 1536, 7168, 61
ELEM = {"MHA": 2 * NH_R * DH_R, "GQA-8": 2 * 8 * DH_R, "GQA-2": 2 * 2 * DH_R, "MQA": 2 * DH_R, "MLA": DC_R + DR_R}
assert ELEM == {"MHA": 32768, "GQA-8": 2048, "GQA-2": 512, "MQA": 256, "MLA": 576}
GiB = 1024 ** 3
CTX = 128 * 1024
MEM = {k: v * LAYERS * 2 * CTX / GiB for k, v in ELEM.items()}
GIBS = {"MHA": "488", "GQA-8": "30.5", "GQA-2": "7.62", "MQA": "3.81", "MLA": "8.58"}
assert {k: (f"{v:.0f}" if k == "MHA" else f"{v:.1f}" if k == "GQA-8" else f"{v:.2f}") for k, v in MEM.items()} == GIBS
PER_TOK_MB = ELEM["MHA"] * LAYERS * 2 / 2 ** 20
assert f"{PER_TOK_MB:.1f}" == "3.8"
RATIO = ELEM["MHA"] / ELEM["MLA"]
assert f"{RATIO:.1f}" == "56.9" and ELEM["MLA"] / ELEM["MQA"] == 2.25
MMLU_7B = {"MHA": 45.2, "GQA-8": 41.2, "MQA": 37.9}             # dense 7B, 1.33T tokens
assert MMLU_7B["MHA"] > MMLU_7B["GQA-8"] > MMLU_7B["MQA"]
ALT_ROPE = NH_R * (DH_R + DR_R) + NH_R * DH_R                     # cache rotated per-head K plus V
assert ALT_ROPE == 40960 and ALT_ROPE > ELEM["MHA"]
KR_PER_HEAD = DC_R + NH_R * DR_R
assert NH_R * DR_R == 8192 and KR_PER_HEAD == 8704


def decode_flops(t, n_h=128, d_h=128, d_c=512, d_hR=64):
    naive = t * (4 * d_c * n_h * d_h + 2 * n_h * (d_h + d_hR) + 2 * n_h * d_h)
    absorbed = 2 * n_h * d_h * d_c * 2 + t * (2 * n_h * (d_c + d_hR) + 2 * n_h * d_c)
    return naive, absorbed


def prefill_flops(T_, n_h=128, d_h=128, d_c=512, d_hR=64):
    naive = T_ * 4 * d_c * n_h * d_h + T_ * T_ * (2 * n_h * (d_h + d_hR) + 2 * n_h * d_h)
    absorbed = T_ * 4 * n_h * d_h * d_c + T_ * T_ * (2 * n_h * (d_c + d_hR) + 2 * n_h * d_c)
    return naive, absorbed


UP_TOK = 4 * DC_R * NH_R * DH_R                                   # up-projection per history token
ABS_TOK = 2 * NH_R * (DC_R + DR_R) + 2 * NH_R * DC_R              # absorbed score + weighting per token
assert round(UP_TOK / 1e4) == 3355 and round(ABS_TOK / 1e4) == 28
NAIVE_GF, ABS_GF = [x / 1e9 for x in decode_flops(32768)]
assert f"{NAIVE_GF:.0f}" == "1102" and f"{ABS_GF:.1f}" == "9.2" and round(NAIVE_GF / ABS_GF) == 120
PRE_N, PRE_A = [x / 1e12 for x in prefill_flops(32768)]
assert f"{PRE_N:.0f}" == "89" and f"{PRE_A:.0f}" == "300" and f"{PRE_A / PRE_N:.1f}" == "3.4"
PARAMS = {"W_DQ": DM * DCQ_R, "W_UQ": DCQ_R * NH_R * DH_R, "W_QR": DCQ_R * NH_R * DR_R, "W_O": NH_R * DH_R * DM,
          "W_DKV": DM * DC_R, "W_KR": DM * DR_R, "W_UK": DC_R * NH_R * DH_R, "W_UV": DC_R * NH_R * DH_R}
PSTR = {k: f"{v / 1e6:.2f}M" for k, v in PARAMS.items()}
assert PSTR == {"W_DQ": "11.01M", "W_UQ": "25.17M", "W_QR": "12.58M", "W_O": "117.44M",
                "W_DKV": "3.67M", "W_KR": "0.46M", "W_UK": "8.39M", "W_UV": "8.39M"}
assert f"{sum(PARAMS.values()) / 1e6:.1f}" == "187.1" and f"{4 * DM * NH_R * DH_R / 1e6:.1f}" == "469.8"
MERGE_QK = DC_R * DCQ_R                                           # W_UKᵀ W_UQ merged, per head
SPLIT_QK = DCQ_R * DH_R + DH_R * DC_R
assert f"{MERGE_QK / 1e4:.1f}" == "78.6" and f"{SPLIT_QK / 1e4:.1f}" == "26.2"
assert DM + 0 == 7168 and DC_R + DR_R == 576
# small fitting experiment (relative MSE vs an MHA teacher, same cache budget 64)
FIT = {"RoPE": (0.313, 0.174), "NoPE": (0.257, 0.131)}
assert all(m < 0.6 * g for g, m in FIT.values())

# ================================================================ drawing helpers
CW, CH, GP = 1.0, 0.48, 0.06
LAT = OC          # latent c_KV: amber (as on the site)
POS = PURPLE      # rotary / position parts
OUT = CYAN        # attention output


def n2(x, nd=2):
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


def tint(c, t):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), t)


def vrow(vals, color, nd=2, w=CW, t=0.35, size=22):
    return VGroup(*[cell(n2(v, nd), w, CH, fill=tint(color, t), stroke=color, size=size) for v in vals]).arrange(RIGHT, buff=GP)


def vcolm(vals, color, nd=2, w=CW, t=0.35, size=22):
    return VGroup(*[cell(n2(v, nd), w, CH, fill=tint(color, t), stroke=color, size=size) for v in vals]).arrange(DOWN, buff=GP)


def vgrid(mat, color, nd=1, w=0.8, t=0.18, size=22):
    rows = VGroup(*[VGroup(*[cell(n2(v, nd), w, CH, fill=tint(color, t), stroke=color, size=size) for v in r]).arrange(RIGHT, buff=GP)
                    for r in mat])
    return rows.arrange(DOWN, buff=GP)


def mbox(label, w, h, color, size=24, fill=0.18, mono=True):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fill)
    t = (M if mono else T)(label, size=size, color=INK)
    assert t.width <= w * 0.92, label
    return VGroup(r, t.move_to(r))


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


def lab(text, size=24, color=INK, **kw):
    return T(text, size=size, color=color, **kw)


def hbar(w, color, h=0.42, op=0.8):
    return Rectangle(width=max(0.04, w), height=h, stroke_width=0, fill_color=color, fill_opacity=op)


class MLAVideo(Explainer):
    VIDEO_NAME = "mla"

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
        only = os.environ.get("MLA_ONLY")
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("MLA：只缓存一个低秩潜向量",
                            "KV cache 账单 · 联合压缩 · 矩阵吸收 · 解耦 RoPE")
        secs = [self.s_bill, self.s_compress, self.s_absorb, self.s_decode, self.s_rope,
                self.s_decouple, self.s_query, self.s_gqa]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "每层每 token 只缓存 576 个数：c_KV 512 + k_R 64",
            "K、V 共用一个潜向量，每头由自己的上投影还原",
            "W_UK 并进查询，W_UV 并进 W_O：精确等价",
            "decode 用吸收（像 MQA），prefill 先展开（像 MHA）",
            "RoPE 的旋转随位置变，夹在中间就吸收不了",
            "解耦 RoPE：64 维位置 key 全头共享，缩放 1/√192",
        ])

    # ================================================================ 1
    def s_bill(self):
        self.section("每个 token 要缓存多少", "1")
        sz = 0.3

        def stack(color, n):
            rows = VGroup(*[VGroup(*[Square(sz, stroke_color=BG, stroke_width=1, fill_color=color, fill_opacity=0.8)
                                     for _ in range(8)]).arrange(RIGHT, buff=0.03) for _ in range(n)])
            return rows.arrange(DOWN, buff=0.06)
        kst = stack(KC, 7).move_to([-3.2, 0.55, 0])
        vst = stack(VC, 7).move_to([0.2, 0.55, 0])
        kl = lab("K cache", 26, KC, weight=BOLD).next_to(kst, UP, buff=0.2)
        vl = lab("V cache", 26, VC, weight=BOLD).next_to(vst, UP, buff=0.2)
        toks = VGroup(*[M(str(i + 1), size=22, color=INK).next_to(kst[i], LEFT, buff=0.25) for i in range(7)])
        tl = lab("历史 token", 24, INK).next_to(toks, LEFT, buff=0.2)
        qb = mbox("q", 0.9, 0.7, QC, size=28).move_to([3.4, 0.55, 0])
        ql = lab("新 token", 24, QC).next_to(qb, UP, buff=0.15)
        ar1 = arrow(qb.get_left(), vst.get_right(), color=QC)
        ar2 = CurvedArrow(qb.get_bottom() + DOWN * 0.05, kst.get_bottom() + DOWN * 0.05, angle=-TAU / 7, color=QC,
                          stroke_width=3, tip_length=0.18)
        for row in list(kst[5:]) + list(vst[5:]) + list(toks[5:]):
            row.set_opacity(0)
        more = lab("上下文越长，每一步要读的 cache 越多", 26, OC).move_to([0, -2.1, 0])
        self.sayq("生成每个新 token，每层都要把历史的 K、V 全读一遍。",
                  ([FadeIn(kl), FadeIn(vl), FadeIn(tl), *[FadeIn(m) for m in (*kst[:5], *vst[:5], *toks[:5])]], 0.9),
                  ([FadeIn(qb), FadeIn(ql), GrowArrow(ar1), Create(ar2)], 0.7),
                  ([*[m.animate.set_opacity(1) for m in (*kst[5:], *vst[5:], *toks[5:])], FadeIn(more, shift=UP * 0.1)], 0.8))
        self.wipe()

        # ---- the bill table
        xs_name, xs_form, xs_cnt, xb0, bmax, xs_gib = -6.3, -4.1, 0.55, 0.85, 3.3, 6.4
        hd = VGroup(lab("机制", 22, QC).move_to([xs_name, 2.6, 0], aligned_edge=LEFT),
                    lab("每层每 token 的个数", 22, QC).move_to([xs_form, 2.6, 0], aligned_edge=LEFT),
                    lab("128K 一条序列", 22, QC).move_to([xs_gib, 2.6, 0], aligned_edge=RIGHT))
        spec = [("MHA", "MHA", "2 × 128 × 128", KC), ("GQA-8", "GQA 8 组", "2 × 8 × 128", SC),
                ("GQA-2", "GQA 2 组", "2 × 2 × 128", SC), ("MQA", "MQA", "2 × 1 × 128", POS),
                ("MLA", "MLA", "512 + 64", LAT)]
        ys = [1.9, 1.2, 0.5, -0.2, -0.9]
        R = {}
        for (k, nm, form, c), y in zip(spec, ys):
            a = lab(nm, 26, c, weight=BOLD).move_to([xs_name, y, 0], aligned_edge=LEFT)
            f = M(form, size=24, color=INK).move_to([xs_form, y, 0], aligned_edge=LEFT)
            n = M(str(ELEM[k]), size=26, color=INK).move_to([xs_cnt, y, 0], aligned_edge=RIGHT)
            if k == "MLA":
                b = VGroup(hbar(DC_R / ELEM["MHA"] * bmax, LAT, op=0.9), hbar(DR_R / ELEM["MHA"] * bmax, POS, op=0.9)
                           ).arrange(RIGHT, buff=0).move_to([xb0, y, 0], aligned_edge=LEFT)
            else:
                b = hbar(ELEM[k] / ELEM["MHA"] * bmax, c).move_to([xb0, y, 0], aligned_edge=LEFT)
            g = M(GIBS[k] + " GiB", size=24, color=INK).move_to([xs_gib, y, 0], aligned_edge=RIGHT)
            R[k] = (a, f, n, b, g)
        calc = lab("32768 个 × 61 层 × 2 字节 ≈ 3.8 MB / token", 26, INK).move_to([0, -1.75, 0])
        gpu = lab("一张 80 GB 的卡连一条请求都放不下", 26, RED).move_to([0, -2.3, 0])

        def row_in(k, with_gib=True):
            a, f, n, b, g = R[k]
            out = [FadeIn(a), FadeIn(f), FadeIn(n), GrowFromEdge(b, LEFT)]
            if with_gib:
                out.append(FadeIn(g))
            return out
        self.say("MHA：每头一份 K、V，2 × 128 头 × 128 维 = 32768 个。",
                 FadeIn(hd), *row_in("MHA", False), run_time=1.0)
        self.sayq("再乘 61 层、2 字节：每 token 3.8 MB，128K 要 488 GiB。",
                  ([FadeIn(calc, shift=UP * 0.1)], 0.6), ([FadeIn(R["MHA"][4]), FadeIn(gpu)], 0.6), extra=0.5)
        self.say("GQA：一组头共用一份 KV；MQA：全部头只留一份。",
                 FadeOut(calc), FadeOut(gpu), *row_in("GQA-8"), *row_in("GQA-2"), *row_in("MQA"), run_time=1.2)
        table = VGroup(hd, *[m for k in ("MHA", "GQA-8", "GQA-2", "MQA") for m in R[k]])
        mm = VGroup(*[VGroup(lab(k.replace("GQA-8", "GQA 8 组"), 26, c, weight=BOLD), M(f"{v:.1f}", size=34, color=INK)
                             ).arrange(DOWN, buff=0.18)
                      for (k, v), c in zip(MMLU_7B.items(), (KC, SC, POS))]).arrange(RIGHT, buff=1.6)
        arr_ = VGroup(*[M("→", size=34, color=INK).move_to((mm[i][1].get_center() + mm[i + 1][1].get_center()) / 2)
                        for i in range(2)])
        mh = lab("同样训练 1.33T token 的 7B 模型，MMLU 得分", 26, INK)
        mg = VGroup(mh, VGroup(mm, arr_)).arrange(DOWN, buff=0.45)
        fr = SurroundingRectangle(mg, color=RED, buff=0.35, corner_radius=0.12, stroke_width=2.5).set_fill(PANEL, 0.97)
        qcard = VGroup(fr, mg).move_to([0, 0.45, 0])
        self.sayq("代价：共享的头看到同一份 KV，MMLU 一级级往下掉。",
                  ([FadeOut(table)], 0.4), ([FadeIn(qcard, shift=UP * 0.15)], 0.6), extra=1.0)
        self.say("MLA：512 维潜向量 + 64 维位置 key，共 576 个。",
                 FadeOut(qcard), FadeIn(table), *row_in("MLA"), run_time=1.0)
        rat = lab("32768 ÷ 576 ≈ 56.9 倍       576 ÷ 256 = 2.25 组 GQA", 28, LAT).move_to([0, -1.85, 0])
        self.say("只有 MHA 的 1/57，约合 2.25 组 GQA；128K 只要 8.58 GiB。",
                 FadeIn(rat, shift=UP * 0.1), Indicate(R["MLA"][2], color=LAT), run_time=1.0, extra=0.5)
        self.wipe()
        self.show_card("面试先把这笔账报出来。", interview(
            "MLA 每层每 token 只存 576 个数：c_KV 512 + k_R 64",
            "是 128 头 MHA 的 1/57，约等于 2.25 组 GQA",
            "但它不是让头共享 K、V：每个头的 K、V 仍各不相同"), extra=3.0)
        self.wipe()

    # ================================================================ 2
    def s_compress(self):
        self.section("低秩联合压缩：只存 c_KV", "2")
        x0 = -6.0
        f1 = M("c_KV = W_DKV · h_t", size=30, color=LAT).move_to([x0, 2.2, 0], aligned_edge=LEFT)
        f2 = M("k_C  = W_UK · c_KV", size=30, color=KC).move_to([x0, 1.1, 0], aligned_edge=LEFT)
        f3 = M("v_C  = W_UV · c_KV", size=30, color=VC).move_to([x0, 0.0, 0], aligned_edge=LEFT)
        s1 = lab("7168 → 512", 28, INK).move_to([1.3, 2.2, 0], aligned_edge=LEFT)
        tag = lab("缓存", 26, LAT, weight=BOLD)
        tagb = SurroundingRectangle(tag, color=LAT, buff=0.12, corner_radius=0.08)
        tg = VGroup(tagb, tag).next_to(s1, RIGHT, buff=0.5)
        s2 = lab("512 → 128 头 × 128 维", 28, INK).move_to([1.3, 1.1, 0], aligned_edge=LEFT)
        s3 = lab("512 → 128 头 × 128 维", 28, INK).move_to([1.3, 0.0, 0], aligned_edge=LEFT)
        dn = lab("下投影", 26, LAT).move_to([x0, -1.3, 0], aligned_edge=LEFT)
        dn2 = lab("一次，存下来", 26, INK).next_to(dn, RIGHT, buff=0.4)
        up = lab("上投影", 26, KC).move_to([x0, -2.0, 0], aligned_edge=LEFT)
        up2 = lab("要用时再还原每个头的 K、V", 26, INK).next_to(up, RIGHT, buff=0.4)
        self.say("MLA 换个思路：不存 KV，只存一个短向量 c_KV。",
                 FadeIn(f1, shift=RIGHT * 0.2), run_time=0.8)
        self.sayq("W_DKV 把 7168 维压到 512 维；用时再上投影回每个头。",
                  ([FadeIn(s1), FadeIn(tg), FadeIn(dn), FadeIn(dn2)], 0.7),
                  ([FadeIn(f2, shift=RIGHT * 0.2), FadeIn(f3, shift=RIGHT * 0.2), FadeIn(s2), FadeIn(s3),
                    FadeIn(up), FadeIn(up2)], 0.9))
        self.wipe()

        # ---- toy: compute c_0 by hand
        xc = 0.9
        hr = vrow(H[TP], XC, nd=1).move_to([xc, 2.3, 0])
        wr = vrow(W_DKV[:, 0], LAT, nd=1, t=0.2).move_to([xc, 1.6, 0])
        pr = vrow(PROD, LAT, nd=2, t=0.4).move_to([xc, 0.9, 0])
        lx = hr.get_left()[0] - 0.25
        hl = M("h_t", size=26, color=XC).move_to([lx, 2.3, 0], aligned_edge=RIGHT)
        wl = lab("W_DKV 第 1 列", 24, LAT).move_to([lx, 1.6, 0], aligned_edge=RIGHT)
        pl = lab("逐项相乘", 24, INK).move_to([lx, 0.9, 0], aligned_edge=RIGHT)
        sm = lab(f"8 个乘积相加 = {n2(C[TP, 0])}", 28, LAT).move_to([xc, 0.15, 0])
        dims = lab("玩具：d = 8，d_c = 3，2 个头，每头 4 维", 26, INK).move_to([0, -1.0, 0])
        self.sayq("玩具亲手算：c 的第 1 个数，是 h 和 W_DKV 第 1 列的点积。",
                  ([FadeIn(hr), FadeIn(hl), FadeIn(dims)], 0.6),
                  ([FadeIn(wr), FadeIn(wl)], 0.6),
                  ([TransformFromCopy(VGroup(hr, wr), pr), FadeIn(pl)], 0.9),
                  ([FadeIn(sm, shift=UP * 0.1)], 0.5), extra=1.0)

        # c column + up-projection layout
        cc = vcolm(C[TP], LAT, t=0.45).move_to([-5.6, -0.1, 0])
        cl = M("c_KV", size=26, color=LAT).next_to(cc, UP, buff=0.2)
        cbox = DashedVMobject(SurroundingRectangle(VGroup(cc, cl), color=LAT, buff=0.2, corner_radius=0.1), num_dashes=40)
        ct = lab("只缓存这 3 个数", 24, LAT, weight=BOLD).next_to(cbox, DOWN, buff=0.15)
        self.sayq("三列各算一次：这 3 个数就是要缓存的全部。",
                  ([FadeOut(VGroup(hr, hl, wr, wl, pr, pl, dims)), sm.animate.move_to([-5.6, 2.45, 0]).set_opacity(0)], 0.5),
                  ([FadeIn(cc), FadeIn(cl), Create(cbox), FadeIn(ct)], 0.8), extra=0.5)
        self.remove(sm)
        yk, yv = 1.1, -1.3
        akl = M("× W_UK", size=24, color=KC).move_to([-3.55, yk, 0])
        avl = M("× W_UV", size=24, color=VC).move_to([-3.55, yv, 0])
        k1 = vrow(K[TP, :DH], KC, t=0.4).move_to([-2.7, yk, 0], aligned_edge=LEFT)
        k2 = vrow(K[TP, DH:], KC, t=0.4).next_to(k1, RIGHT, buff=0.35)
        v1 = vrow(V[TP, :DH], VC, t=0.35).move_to([-2.7, yv, 0], aligned_edge=LEFT)
        v2 = vrow(V[TP, DH:], VC, t=0.35).next_to(v1, RIGHT, buff=0.35)
        k1l = lab("头 1 的 key", 24, KC).next_to(k1, UP, buff=0.15)
        k2l = lab("头 2 的 key", 24, KC).next_to(k2, UP, buff=0.15)
        v1l = lab("头 1 的 value", 24, VC).next_to(v1, UP, buff=0.15)
        v2l = lab("头 2 的 value", 24, VC).next_to(v2, UP, buff=0.15)
        ak = arrow(cbox.get_right() + UP * 0.35, akl.get_left(), color=KC)
        av = arrow(cbox.get_right() + DOWN * 0.35, avl.get_left(), color=VC)
        neq = M("≠", size=36, color=RED).move_to((k1.get_right() + k2.get_left()) / 2 + DOWN * 0.6)
        self.sayq("c 乘 W_UK 得到两个头的 key：两个头各不相同。",
                  ([GrowArrow(ak), FadeIn(akl), FadeIn(k1), FadeIn(k2), FadeIn(k1l), FadeIn(k2l)], 1.0),
                  ([FadeIn(neq), Indicate(k1, color=KC, scale_factor=1.05), Indicate(k2, color=KC, scale_factor=1.05)], 0.8))
        self.sayq("c 乘 W_UV 得到 value。K、V 同出一个 c：联合压缩。",
                  ([GrowArrow(av), FadeIn(avl), FadeIn(v1), FadeIn(v2), FadeIn(v1l), FadeIn(v2l)], 1.0),
                  ([Indicate(cc, color=LAT, scale_factor=1.08)], 0.8))
        self.wipe()

        # ---- why one latent is enough
        g1 = VGroup(lab("MHA：", 28, INK, weight=BOLD), M("k = W_K · h      v = W_V · h", size=28, color=INK)).arrange(RIGHT, buff=0.3)
        g2 = VGroup(lab("MLA：", 28, LAT, weight=BOLD), M("W_K = W_UK · W_DKV", size=28, color=KC)).arrange(RIGHT, buff=0.3)
        g3 = M("W_V = W_UV · W_DKV", size=28, color=VC)
        g1.move_to([-6.0, 2.2, 0], aligned_edge=LEFT)
        g2.move_to([-6.0, 1.2, 0], aligned_edge=LEFT)
        g3.next_to(g2[1], DOWN, buff=0.35, aligned_edge=LEFT)
        sh = lab("共享的下投影", 24, LAT).next_to(g2, RIGHT, buff=0.6)
        rk1 = M("[W_K, W_V] 的秩 ≤ d_c", size=30, color=INK).move_to([-6.0, -0.75, 0], aligned_edge=LEFT)
        rk2 = lab("玩具：8 × 16 的 [W_K, W_V]，秩 = 3", 28, LAT).move_to([-6.0, -1.6, 0], aligned_edge=LEFT)
        self.say("为什么够用？在 MHA 里，K 和 V 本来就都是 h 的线性函数。",
                 FadeIn(g1, shift=RIGHT * 0.2), run_time=0.8)
        self.say("MLA 只是把权重分解成：各自的上投影 × 共享的下投影。",
                 FadeIn(g2, shift=RIGHT * 0.2), FadeIn(g3, shift=RIGHT * 0.2), FadeIn(sh), run_time=1.0)
        self.say("唯一约束：K、V 合起来的秩最多 d_c，玩具里是 3。",
                 FadeIn(rk1, shift=UP * 0.1), FadeIn(rk2, shift=UP * 0.1), run_time=0.9, extra=0.5)
        self.wipe()
        self.show_card("面试这样答联合压缩。", interview(
            "K、V 共用一个 d_c 维潜向量 c_KV，推理时只缓存它",
            "每个头的 K、V 由各自的 W_UK、W_UV 还原，彼此不同",
            "等价于权重被低秩分解的 MHA：秩最多 d_c"), extra=3.0)
        self.wipe()

    # ================================================================ 3
    def s_absorb(self):
        self.section("矩阵吸收：W_UK 并进查询", "3")
        x0, xn = -5.9, 1.7
        L = [M("score_j = qᵀ k_j", size=30, color=INK),
             M("        = qᵀ (W_UK c_j)", size=30, color=INK),
             M("        = (W_UKᵀ q)ᵀ c_j", size=30, color=INK),
             M("        = q̃ᵀ c_j", size=30, color=QC)]
        for i, l in enumerate(L):
            l.move_to([x0, 2.3 - 0.8 * i, 0], aligned_edge=LEFT)
        N = [lab("朴素：先展开出 k_j", 26, KC), lab("k_j 的来历", 26, INK), lab("结合律换个顺序", 26, INK),
             lab("每步只算一次", 26, QC)]
        for i, n in enumerate(N):
            n.move_to([xn, 2.3 - 0.8 * i, 0], aligned_edge=LEFT)
        v3 = lab("V3：q 每头 128 维 → 吸收后 512 维，直接点积缓存的 c_j", 26, LAT).move_to([0, -1.3, 0])
        self.say("朴素做法：每步把全部历史的 c 展开成 K，再打分。",
                 FadeIn(L[0]), FadeIn(N[0]), run_time=0.8)
        self.say("把 k_j 换成它的来历：W_UK 乘 c_j。", FadeIn(L[1], shift=DOWN * 0.1), FadeIn(N[1]), run_time=0.8)
        self.say("结合律：先让 W_UK 和 q 相乘。", FadeIn(L[2], shift=DOWN * 0.1), FadeIn(N[2]), run_time=0.8, extra=0.5)
        self.say("新查询只和当前 token 有关，每步算一次就够。",
                 FadeIn(L[3], shift=DOWN * 0.1), FadeIn(N[3]), FadeIn(v3), run_time=0.9, extra=0.8)
        self.wipe()

        # ---- numbers, head 1, key j = 0
        J = 0
        wg = vgrid(W1.T, KC).move_to([-5.0, 0.35, 0])
        wl = lab("W_UK 头 1（4 × 3）", 24, KC).next_to(wg, UP, buff=0.2)
        xl = -1.95
        y_k, y_q, y_qt, y_c = 2.15, 1.45, -0.35, -1.05

        def lrow(vals, color, y, name, t=0.35):
            r = vrow(vals, color, t=t).move_to([xl + 0.25, y, 0], aligned_edge=LEFT)
            l = M(name, size=26, color=color).move_to([xl, y, 0], aligned_edge=RIGHT)
            return r, l
        qr, qlb = lrow(Q1, QC, y_q, "qᵀ")
        cr, clb = lrow(C[J], LAT, y_c, "c_0", t=0.45)
        kr, klb = lrow(K[J, :DH], KC, y_k, "k_0", t=0.4)
        tr, tlb = lrow(QT, QC, y_qt, "q̃ᵀ", t=0.6)
        s1 = M(f"= {n2(S[J])}", size=34, color=INK).move_to([3.75, (y_k + y_q) / 2, 0])
        s2 = M(f"= {n2(S_ABS[J])}", size=34, color=INK).move_to([3.75, (y_qt + y_c) / 2, 0])
        p1 = lab("朴素", 26, KC, weight=BOLD).move_to([5.7, (y_k + y_q) / 2, 0])
        p2 = lab("吸收", 26, QC, weight=BOLD).move_to([5.7, (y_qt + y_c) / 2, 0])
        self.say("玩具头 1：q 有 4 个数，W_UK 头 1 是 4 × 3。",
                 FadeIn(wg), FadeIn(wl), FadeIn(qr), FadeIn(qlb), FadeIn(cr), FadeIn(clb), run_time=1.0)
        self.sayq("朴素：W_UK 乘 c_0 得到 k_0，再和 q 点积。",
                  ([TransformFromCopy(VGroup(wg, cr), kr), FadeIn(klb), FadeIn(p1)], 1.0),
                  ([FadeIn(s1, shift=LEFT * 0.2)], 0.5))
        self.sayq("吸收：先算出 3 维的新查询，直接和 c_0 点积。",
                  ([TransformFromCopy(VGroup(wg, qr), tr), FadeIn(tlb), FadeIn(p2)], 1.0),
                  ([FadeIn(s2, shift=LEFT * 0.2)], 0.5))
        br = VGroup(Line([4.55, (y_k + y_q) / 2, 0], [4.8, (y_k + y_q) / 2, 0], color=VC, stroke_width=3),
                    Line([4.8, (y_k + y_q) / 2, 0], [4.8, (y_qt + y_c) / 2, 0], color=VC, stroke_width=3),
                    Line([4.55, (y_qt + y_c) / 2, 0], [4.8, (y_qt + y_c) / 2, 0], color=VC, stroke_width=3))
        same = lab("相同", 26, VC, weight=BOLD).move_to([5.3, 0.45, 0])
        self.say(f"都是 {n2(S[J])}：只用了结合律，精确相等，不是近似。",
                 Create(br), FadeIn(same), Indicate(s1, color=VC), Indicate(s2, color=VC), run_time=1.0, extra=0.5)
        self.wipe()

        # ---- value side
        f1 = M("o = Σ a_j v_j = Σ a_j W_UV c_j", size=30, color=INK).move_to([-5.9, 2.35, 0], aligned_edge=LEFT)
        f2 = M("  = W_UV (Σ a_j c_j) = W_UV ō", size=30, color=OUT).move_to([-5.9, 1.65, 0], aligned_edge=LEFT)
        xl2 = -1.0
        rows = []
        for vals, color, y, name, t in [(A, SC, 0.75, "权重 a_j", 0.35), (OBAR, LAT, 0.05, "ō = Σ a_j c_j", 0.45),
                                        (O_NAIVE, OUT, -0.85, "展开 V 再加权", 0.35), (O_ABS, OUT, -1.55, "W_UV · ō", 0.35)]:
            r = vrow(vals, color, t=t).move_to([xl2 + 0.25, y, 0], aligned_edge=LEFT)
            l = lab(name, 26, color).move_to([xl2, y, 0], aligned_edge=RIGHT)
            rows.append((r, l))
        eqv = lab("相同", 26, VC, weight=BOLD).next_to(VGroup(rows[2][0], rows[3][0]), RIGHT, buff=0.4)
        self.sayq("输出同理：W_UV 和 j 无关，可以提到求和外面。",
                  ([FadeIn(f1)], 0.6), ([FadeIn(f2, shift=DOWN * 0.1)], 0.6), extra=0.5)
        self.sayq("先在潜空间里加权得到 ō，再乘 W_UV：结果一样。",
                  ([FadeIn(rows[0][0]), FadeIn(rows[0][1])], 0.5),
                  ([FadeIn(rows[1][0]), FadeIn(rows[1][1])], 0.5),
                  ([FadeIn(rows[2][0]), FadeIn(rows[2][1]), FadeIn(rows[3][0]), FadeIn(rows[3][1]), FadeIn(eqv)], 0.7),
                  extra=1.5)
        bo = mbox("W_O", 1.6, 1.0, OUT, size=28).move_to([-3.2, -0.4, 0])
        bv = mbox("W_UV", 1.6, 1.0, VC, size=28).move_to([-1.2, -0.4, 0])
        bs = mbox("ō", 1.2, 1.0, LAT, size=30).move_to([0.6, -0.4, 0])
        merged = mbox("W_O · W_UV", 3.6, 1.0, OUT, size=28).move_to([-2.2, -0.4, 0])
        mt = lab("预先乘好：每头一块 7168 × 512", 26, OUT).move_to([-1.0, -1.6, 0])
        self.sayq("W_O · W_UV 还能预先乘好，每头一块 7168 × 512。",
                  ([FadeOut(VGroup(*[m for rl in rows for m in rl], eqv))], 0.4),
                  ([FadeIn(bo), FadeIn(bv), FadeIn(bs)], 0.5),
                  ([ReplacementTransform(VGroup(bo, bv), merged), FadeIn(mt)], 0.7), extra=0.5)
        self.wipe()
        self.show_card("面试这样答矩阵吸收。", interview(
            "打分：qᵀ W_UK c = (W_UKᵀ q)ᵀ c，W_UK 并进查询",
            "输出：W_UV 提到求和外面，和 W_O 合并",
            "只用结合律，精确等价；decode 时不必算出每头 K、V"), extra=3.0)
        self.wipe()

    # ================================================================ 4
    def s_decode(self):
        self.section("decode 省在哪，prefill 为什么不吸收", "4")
        qb = mbox("q", 0.9, 0.62, QC, size=28).move_to([-5.7, 2.2, 0])
        strip = VGroup(*[Square(0.34, stroke_color=BG, stroke_width=1, fill_color=LAT, fill_opacity=0.75) for _ in range(18)]
                       ).arrange(RIGHT, buff=0.04).move_to([-0.6, 2.2, 0])
        ar = arrow(qb.get_right(), strip.get_left(), color=QC)
        stl = lab("t 个历史 token 的 c", 24, LAT).next_to(strip, DOWN, buff=0.15)
        stl2 = lab("每个 token 只读 576 个数", 24, LAT).move_to(stl)
        self.say("decode 每步只有 1 个新 query，要扫过全部历史。",
                 FadeIn(qb), GrowArrow(ar), FadeIn(strip), FadeIn(stl), run_time=1.0)
        r1 = VGroup(lab("朴素：每个历史 token 先上投影 512 → 2 × 128 × 128", 26, INK),
                    lab("≈ 3355 万", 26, RED, weight=BOLD)).arrange(RIGHT, buff=0.4).move_to([0, 0.95, 0])
        r2 = VGroup(lab("吸收：每个历史 token 只做 576 维打分 + 512 维加权", 26, INK),
                    lab("≈ 28 万", 26, VC, weight=BOLD)).arrange(RIGHT, buff=0.4).move_to([0, 0.3, 0])
        r2[1].align_to(r1[1], LEFT); r2[0].align_to(r1[0], LEFT)
        self.sayq("每个历史 token：朴素约 3355 万 FLOPs，吸收约 28 万。",
                  ([FadeIn(r1, shift=UP * 0.1)], 0.6), ([FadeIn(r2, shift=UP * 0.1)], 0.6), extra=0.5)
        bx0, bw = -4.1, 7.4
        bh = lab("上下文 32K，decode 一步、一层", 24, QC).move_to([0, -0.45, 0])
        bn = hbar(bw, RED).move_to([bx0, -1.1, 0], aligned_edge=LEFT)
        ba = hbar(bw * ABS_GF / NAIVE_GF, VC).move_to([bx0, -1.75, 0], aligned_edge=LEFT)
        ln = lab("朴素", 26, RED).next_to(bn, LEFT, buff=0.2)
        la = lab("吸收", 26, VC).next_to(ba, LEFT, buff=0.2)
        vn = M(f"{NAIVE_GF:.0f} GFLOPs", size=24, color=INK).next_to(bn, RIGHT, buff=0.15)
        va = M(f"{ABS_GF:.1f} GFLOPs   约 1/120", size=24, color=INK).next_to(ba, RIGHT, buff=0.15)
        self.say("32K 上下文每层每步：1102 对 9.2 GFLOPs，约 120 倍。",
                 FadeIn(bh), FadeIn(ln), GrowFromEdge(bn, LEFT), FadeIn(vn), FadeIn(la), GrowFromEdge(ba, LEFT),
                 FadeIn(va), run_time=1.2)
        self.say("decode 还卡在带宽：吸收版每 token 只读 576 个数。",
                 Transform(stl, stl2), Indicate(strip, color=LAT, scale_factor=1.03), run_time=1.0)
        self.wipe()

        # ---- absorbed decode = MQA
        heads = VGroup(*[mbox(f"头 {i}", 1.15, 0.6, QC, size=22, mono=False) for i in (1, 2, 3)],
                       M("…", size=30, color=INK), mbox("头 128", 1.3, 0.6, QC, size=22, mono=False)
                       ).arrange(RIGHT, buff=0.35).move_to([-0.9, 2.3, 0])
        hq = lab("每头的查询：吸收后 512 维 + q_R 64 维", 24, QC).next_to(heads, DOWN, buff=0.2)
        kbox = VGroup(mbox("c_KV 512", 4.0, 0.7, LAT, size=24), mbox("k_R 64", 1.4, 0.7, POS, size=24)
                      ).arrange(RIGHT, buff=0).move_to([-0.9, 0.1, 0])
        vbox = mbox("c_KV 512", 4.0, 0.7, LAT, size=24).move_to(kbox.get_left() + DOWN * 1.2, aligned_edge=LEFT)
        kl = lab("共享 key", 26, INK, weight=BOLD).next_to(kbox, LEFT, buff=0.3)
        vl = lab("共享 value", 26, INK, weight=BOLD).next_to(vbox, LEFT, buff=0.3)
        ars = VGroup(*[arrow([h.get_x(), hq.get_bottom()[1] - 0.12, 0], kbox.get_top() + UP * 0.05, color=QC, sw=2) for h in heads if not isinstance(h, Text)])
        mq = lab("= 1 个 KV 头的 MQA", 30, POS, weight=BOLD).move_to([4.6, -0.5, 0])
        self.sayq("吸收后的 decode 就是 MQA：所有头共享一份 K、V。",
                  ([FadeIn(heads), FadeIn(hq)], 0.5), ([*[GrowArrow(a) for a in ars], FadeIn(kbox), FadeIn(kl)], 0.7),
                  ([FadeIn(vbox), FadeIn(vl), FadeIn(mq, shift=LEFT * 0.2)], 0.5))
        mc = misc("key 是 576 维，缩放就用 1/√576",
                  ["分数的数值没变，仍是 1/√(128 + 64) = 1/√192"]).move_to([0, 0.3, 0])
        self.sayq("常见误解：缩放别用 1/√576，还是 1/√192。",
                  ([FadeOut(Group(*[m for m in self.mobjects if m not in (self.sec, self.cap)]))], 0.4),
                  ([FadeIn(mc, shift=UP * 0.15)], 0.6), extra=2.0)
        self.wipe()

        # ---- prefill
        p1 = lab("prefill：整段 T 个 query 对 T 个 key，瓶颈是算力", 26, INK).move_to([0, 2.35, 0])
        p2 = VGroup(lab("T² 那一项", 26, OC, weight=BOLD),
                    lab("朴素：192 维打分 + 128 维加权", 26, KC),
                    lab("吸收：576 维打分 + 512 维加权", 26, QC)).arrange(RIGHT, buff=0.5).move_to([0, 1.55, 0])
        bw2 = 5.4
        b1 = hbar(bw2 * PRE_N / PRE_A, KC).move_to([bx0, 0.5, 0], aligned_edge=LEFT)
        b2 = hbar(bw2, QC).move_to([bx0, -0.15, 0], aligned_edge=LEFT)
        l1 = lab("朴素", 26, KC).next_to(b1, LEFT, buff=0.2)
        l2 = lab("吸收", 26, QC).next_to(b2, LEFT, buff=0.2)
        v1 = M(f"{PRE_N:.0f} TFLOPs", size=24, color=INK).next_to(b1, RIGHT, buff=0.15)
        v2 = M(f"{PRE_A:.0f} TFLOPs  约 3.4 倍", size=24, color=INK).next_to(b2, RIGHT, buff=0.15)
        b2h = lab("32K prompt，一层", 24, QC).move_to([bx0, 1.0, 0], aligned_edge=LEFT)
        self.say("prefill 整段一起算，瓶颈变成了算力。", FadeIn(p1), run_time=0.7)
        self.say("T² 项：吸收在 576、512 维上算，朴素只在 192、128 维。",
                 FadeIn(p2, shift=UP * 0.1), run_time=0.8)
        self.say("32K prompt 每层：吸收 300 TFLOPs，朴素 89，贵 3.4 倍。",
                 FadeIn(b2h), FadeIn(l1), GrowFromEdge(b1, LEFT), FadeIn(v1), FadeIn(l2), GrowFromEdge(b2, LEFT),
                 FadeIn(v2), run_time=1.1)
        pa = mbox("prefill：展开 K、V，按 MHA 算", 5.8, 0.75, KC, size=24, mono=False).move_to([-3.2, -1.2, 0])
        pb = mbox("decode：吸收，按 MQA 算", 5.8, 0.75, QC, size=24, mono=False).move_to([3.2, -1.2, 0])
        pc = lab("两条路数值相同；cache 都只存 c_KV + k_R", 26, LAT).move_to([0, -2.05, 0])
        self.say("所以 prefill 先展开成 KV，当 MHA 算；cache 照样只存 c。",
                 FadeIn(pa, shift=UP * 0.1), FadeIn(pb, shift=UP * 0.1), FadeIn(pc), run_time=0.9, extra=0.5)
        self.wipe()
        self.show_card("面试常问：两个阶段各用哪种顺序？", interview(
            "decode：吸收顺序，像 MQA（key 576、value 512），省约 120 倍",
            "prefill：朴素顺序，像 MHA（qk 192、v 128），吸收反而贵 3.4 倍",
            "缩放始终 1/√192；cache 始终只存 c_KV + k_R"), extra=3.0)
        self.wipe()

    # ================================================================ 5
    def s_rope(self):
        self.section("RoPE 为什么破坏吸收", "5")
        ctr = np.array([-3.6, 0.35, 0])
        rad = 1.75
        ax = VGroup(Line(ctr + LEFT * 2.0, ctr + RIGHT * 2.0, color=LINE, stroke_width=2),
                    Line(ctr + DOWN * 2.0, ctr + UP * 2.0, color=LINE, stroke_width=2))
        base = np.array([0.95, 0.31])
        base = base / np.linalg.norm(base) * rad
        vecs, tags = VGroup(), VGroup()
        cols = [QC, CYAN, LIME, OC]
        for m in range(4):
            v = rmat(m, 2) @ base
            a = Arrow(ctr, ctr + np.array([v[0], v[1], 0]), buff=0, color=cols[m], stroke_width=4,
                      max_tip_length_to_length_ratio=0.12)
            vecs.add(a)
            tags.add(M(f"m={m}", size=24, color=cols[m]).move_to(ctr + np.array([v[0], v[1], 0]) +
                                                                   np.array([v[0], v[1], 0]) / rad * 0.45))
        rt = M("R(θ)", size=28, color=INK).move_to([1.3, 1.9, 0])
        rg = vgrid([[R1[0, 0], R1[0, 1]], [R1[1, 0], R1[1, 1]]], RED, nd=2, w=1.0).next_to(rt, RIGHT, buff=0.3)
        rc = lab("m = 1，θ = 1 弧度", 26, RED).next_to(VGroup(rt, rg), DOWN, buff=0.3)
        rd = lab("每对维度转 m·θ 角", 26, INK).next_to(rc, DOWN, buff=0.35)
        rd2 = lab("位置不同，转角不同", 26, INK).next_to(rd, DOWN, buff=0.2)
        self.sayq("RoPE：在位置 m，每对维度转 m·θ 角。",
                  ([FadeIn(ax), GrowArrow(vecs[0]), FadeIn(tags[0])], 0.5),
                  ([*[GrowArrow(v) for v in vecs[1:]], *[FadeIn(t) for t in tags[1:]]], 0.8),
                  ([FadeIn(rt), FadeIn(rg), FadeIn(rc), FadeIn(rd), FadeIn(rd2)], 0.5), extra=0.5)
        self.wipe()

        L = [M("score = (R_t q)ᵀ (R_j W_UK c_j)", size=30, color=INK),
             M("      = qᵀ R_tᵀ R_j W_UK c_j", size=30, color=INK),
             M("      = qᵀ R_(j−t) W_UK c_j", size=30, color=INK)]
        for i, l in enumerate(L):
            l.move_to([-5.9, 2.35 - 0.75 * i, 0], aligned_edge=LEFT)
        y = -0.55
        qb = mbox("qᵀ", 1.0, 0.8, QC, size=28).move_to([-3.9, y, 0])
        rb = mbox("R_(j−t)", 2.0, 0.8, RED, size=28).move_to([-2.25, y, 0])
        kb = mbox("W_UK", 1.5, 0.8, KC, size=28).move_to([-0.45, y, 0])
        cb = mbox("c_j", 1.1, 0.8, LAT, size=28).move_to([0.95, y, 0])
        rn = lab("随 key 的位置 j 变", 26, RED).next_to(rb, DOWN, buff=0.2)
        nb = lab("中间不再是固定矩阵", 28, RED, weight=BOLD).move_to([4.2, y, 0])
        self.say("直接给 k_C 加 RoPE：q 转 R_t，k 转 R_j。", FadeIn(L[0]), run_time=0.8)
        self.say("两个旋转合成 R_(j−t)，只剩相对位置。",
                 FadeIn(L[1], shift=DOWN * 0.1), FadeIn(L[2], shift=DOWN * 0.1), run_time=0.9)
        self.sayq("它夹在 q 和 W_UK 中间，又随 j 变：没法预先乘好。",
                  ([FadeIn(qb), FadeIn(rb), FadeIn(kb), FadeIn(cb)], 0.6),
                  ([FadeIn(rn), Indicate(rb, color=RED, scale_factor=1.06), FadeIn(nb)], 0.7), extra=0.5)
        self.wipe()

        # ---- numbers: one q̃ per position
        hd = M("q̃_j = (R_(j−t) W_UK)ᵀ q,  t = 3", size=26, color=QC).move_to([-6.3, 2.45, 0], aligned_edge=LEFT)
        rows = VGroup()
        for j in range(4):
            r = vrow(QT_J[j], QC, t=0.6 if j == TP else 0.3)
            rows.add(VGroup(M(f"j = {j}", size=24, color=INK), r).arrange(RIGHT, buff=0.3))
        rows.arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([-3.6, 0.65, 0])
        self.sayq("玩具：同一个 q，对 4 个位置得到 4 个不同的查询。",
                  ([FadeIn(hd)], 0.4), ([LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in rows], lag_ratio=0.25)], 1.1))
        hi = SurroundingRectangle(rows[TP], color=OC, buff=0.08, corner_radius=0.08)
        hil = lab("j = t：旋转是单位阵，等于第 3 节那个", 24, OC).next_to(rows, DOWN, buff=0.35).align_to(rows, LEFT)
        self.say("只有 j = t 时旋转是单位阵，才等于第 3 节那个。",
                 Create(hi), FadeIn(hil), run_time=0.8)
        xt, xf = 2.3, 4.9
        th = VGroup(lab("真实分数", 24, SC).move_to([xt, 2.45, 0]), lab("用固定查询", 24, RED).move_to([xf, 2.45, 0]))
        sc_rows = VGroup()
        for j in range(4):
            yy = rows[j].get_center()[1]
            a = cell(n2(S_TRUE[j]), 1.2, CH, fill=tint(SC, 0.35), stroke=SC, size=22).move_to([xt, yy, 0])
            ok = j == TP
            b = cell(n2(S[j]), 1.2, CH, fill=tint(VC if ok else RED, 0.35), stroke=VC if ok else RED, size=22).move_to([xf, yy, 0])
            e = M("=" if ok else "≠", size=30, color=VC if ok else RED).move_to([(xt + xf) / 2, yy, 0])
            sc_rows.add(VGroup(a, e, b))
        self.say("硬用一个固定的查询：除了 j = 3，分数全错。",
                 FadeIn(th), LaggedStart(*[FadeIn(r) for r in sc_rows], lag_ratio=0.2), run_time=1.1, extra=1.0)
        self.wipe()

        o1 = card("退路一：每步重算", [("把全部历史 c 上投影、再旋转", INK), ("算力回到朴素版：32K 时约 120 倍", RED)], KC, width=5.9)
        o2 = card("退路二：缓存旋转后的每头 K", [("128 × 192 + 128 × 128 = 40960", INK), ("比 MHA 的 32768 还多", RED)], KC, width=5.9)
        VGroup(o1, o2).arrange(RIGHT, buff=0.4).move_to([0, 0.4, 0])
        self.sayq("退路：每步重算全部 key，或缓存每头 key，都不划算。",
                  ([FadeIn(o1, shift=UP * 0.1)], 0.6), ([FadeIn(o2, shift=UP * 0.1)], 0.6), extra=1.5)
        self.wipe()
        self.show_card("面试这样答 RoPE 冲突。", interview(
            "RoPE 的旋转依赖位置，夹在 W_UQ 和 W_UK 之间",
            "每个相对距离一个不同矩阵，无法预先吸收",
            "要么每步重算全部 key，要么缓存每头 K：压缩白做"), extra=3.0)
        self.wipe()

    # ================================================================ 6
    def s_decouple(self):
        self.section("解耦 RoPE：位置单独走一路", "6")
        u = 3.2 / 128
        xq = -3.7
        lq = lab("q（每头）", 26, QC).move_to([xq - 0.25, 2.3, 0], aligned_edge=RIGHT)
        lk = lab("k（每头）", 26, KC).move_to([xq - 0.25, 1.45, 0], aligned_edge=RIGHT)
        qc = mbox("q_C 128", 128 * u, 0.62, QC, size=24).move_to([xq, 2.3, 0], aligned_edge=LEFT)
        qr = mbox("q_R 64", 64 * u, 0.62, POS, size=24).next_to(qc, RIGHT, buff=0.08)
        kc = mbox("k_C 128", 128 * u, 0.62, KC, size=24).move_to([xq, 1.45, 0], aligned_edge=LEFT)
        kr = mbox("k_R 64", 64 * u, 0.62, POS, size=24).next_to(kc, RIGHT, buff=0.08)
        cn = lab("内容", 24, INK).next_to(qc, UP, buff=0.12)
        pn = lab("位置", 24, POS).next_to(qr, UP, buff=0.12)
        self.say("解法：内容和位置拆开，q 和 k 各拼一段 64 维位置部分。",
                 FadeIn(lq), FadeIn(lk), FadeIn(qc), FadeIn(kc), FadeIn(qr), FadeIn(kr), FadeIn(cn), FadeIn(pn),
                 run_time=1.0)
        L = [(M("k_C = W_UK · c_KV", size=26, color=KC), lab("不加 RoPE，照常吸收", 26, INK)),
             (M("k_R = RoPE(W_KR · h_t)", size=26, color=POS), lab("所有头共享一份", 26, POS)),
             (M("q_R = RoPE(W_QR · c_Q)", size=26, color=POS), lab("每个头一份", 26, INK))]
        for i, (a, b) in enumerate(L):
            a.move_to([-5.9, 0.45 - 0.62 * i, 0], aligned_edge=LEFT)
            b.move_to([0.6, 0.45 - 0.62 * i, 0], aligned_edge=LEFT)
        self.say("内容部分 k_C 来自 c_KV，不加 RoPE，照常吸收。",
                 FadeIn(L[0][0]), FadeIn(L[0][1]), Indicate(kc, color=KC, scale_factor=1.05), run_time=0.9)
        self.say("位置 key 全部头共享一份；位置 query 每头一份。",
                 FadeIn(L[1][0]), FadeIn(L[1][1]), FadeIn(L[2][0]), FadeIn(L[2][1]),
                 Indicate(kr, color=POS, scale_factor=1.08), run_time=1.0)
        sc = M("score = q_Cᵀ k_C + q_Rᵀ k_R", size=30, color=INK).move_to([-1.2, -1.55, 0])
        sc2 = M("÷ √(128 + 64) = √192", size=28, color=OC).move_to([-1.2, -2.2, 0])
        self.sayq("点积拆成两项：内容分 + 位置分，再除以 √192。",
                  ([FadeIn(sc, shift=UP * 0.1)], 0.6), ([FadeIn(sc2, shift=UP * 0.1)], 0.6), extra=0.8)
        self.wipe()

        # ---- toy table: content (absorbed) + rotary
        cx = [-5.3, -2.9, -0.3, 2.2, 4.7]
        heads = ["j", "内容分（吸收）", "位置分", "合计", "softmax 权重"]
        hc = [INK, QC, POS, INK, SC]
        hdr = VGroup(*[lab(h, 24, c).move_to([x, 2.4, 0]) for h, c, x in zip(heads, hc, cx)])
        ys = [1.7, 1.08, 0.46, -0.16]
        colz = []
        for k_, (vals, c, nd) in enumerate([(S, QC, 2), (SR, POS, 2), (TOT, XC, 2), (W_ATT, SC, WND)]):
            colz.append(VGroup(*[cell(n2(v, nd), 1.3, CH, fill=tint(c, 0.35), stroke=c, size=22).move_to([cx[k_ + 1], y, 0])
                                 for v, y in zip(vals, ys)]))
        jcol = VGroup(*[M(str(j), size=24, color=INK).move_to([cx[0], y, 0]) for j, y in zip(range(4), ys)])
        top = lab("玩具：位置部分 2 维，t = 3 的头 1", 26, POS).move_to([0, -1.0, 0])
        self.say("玩具：位置部分 2 维，头 1 给 4 个 token 打分。",
                 FadeIn(hdr[0]), FadeIn(hdr[1]), FadeIn(jcol), FadeIn(colz[0]), FadeIn(top), run_time=0.9)
        self.say("内容分走吸收，位置分是旋转后的 2 维点积。",
                 FadeIn(hdr[2]), FadeIn(colz[1]), run_time=0.8)
        tot_note = lab("合计 ÷ √6 再 softmax：4 个权重加起来 = 1", 26, SC).move_to([0, -1.75, 0])
        self.sayq("两项相加、除以 √6、softmax：权重和为 1。",
                  ([FadeIn(hdr[3]), FadeIn(colz[2])], 0.6), ([FadeIn(hdr[4]), FadeIn(colz[3]), FadeIn(tot_note)], 0.7),
                  extra=1.0)
        self.wipe()

        # ---- what is cached, and why k_R is shared
        big1 = Rectangle(width=DC_R / 576 * 7.0, height=0.7, stroke_color=LAT, stroke_width=2, fill_color=LAT, fill_opacity=0.35)
        big2 = Rectangle(width=DR_R / 576 * 7.0, height=0.7, stroke_color=POS, stroke_width=2, fill_color=POS, fill_opacity=0.5)
        big = VGroup(big1, big2).arrange(RIGHT, buff=0).move_to([-3.2, 1.9, 0], aligned_edge=LEFT)
        bt1 = M("c_KV 512", size=26, color=INK).move_to(big1)
        bt2 = M("64", size=24, color=INK).move_to(big2)
        bl = lab("每层每 token", 26, INK).next_to(big, LEFT, buff=0.3)
        beq = M("= 576", size=28, color=INK).next_to(big, RIGHT, buff=0.2)
        self.say("要缓存的只多了 k_R：512 + 64 = 576 个。",
                 FadeIn(bl), GrowFromEdge(big, LEFT), FadeIn(bt1), FadeIn(bt2), FadeIn(beq), run_time=1.0)
        sca = 9.0 / KR_PER_HEAD
        a1 = VGroup(hbar(DC_R * sca, LAT, h=0.45), hbar(DR_R * sca, POS, h=0.45)).arrange(RIGHT, buff=0)
        a2 = VGroup(hbar(DC_R * sca, LAT, h=0.45), hbar(NH_R * DR_R * sca, POS, h=0.45)).arrange(RIGHT, buff=0)
        a1.move_to([-3.2, 0.5, 0], aligned_edge=LEFT)
        a2.move_to([-3.2, -0.25, 0], aligned_edge=LEFT)
        al1 = lab("k_R 共享", 26, POS).next_to(a1, LEFT, buff=0.3)
        al2 = lab("k_R 每头一份", 26, RED).next_to(a2, LEFT, buff=0.3)
        av1 = M("576", size=26, color=INK).next_to(a1, RIGHT, buff=0.2)
        av2 = M("512 + 128 × 64 = 8704", size=24, color=INK).move_to([2.4, -0.85, 0])
        self.say("k_R 若每头一份：512 + 128 × 64 = 8704，压缩白做。",
                 FadeIn(al1), GrowFromEdge(a1, LEFT), FadeIn(av1), FadeIn(al2), GrowFromEdge(a2, LEFT), FadeIn(av2),
                 run_time=1.1)
        qn = lab("q_R 不进 cache：每头一份只多一点计算", 26, QC).move_to([0, -1.6, 0])
        qn2 = lab("代价：位置部分像 MQA，所有头共享同一份位置 key", 26, OC).move_to([0, -2.2, 0])
        self.sayq("q_R 不进 cache，每头一份只多点计算。",
                  ([FadeIn(qn, shift=UP * 0.1)], 0.5), ([FadeIn(qn2, shift=UP * 0.1)], 0.5), extra=1.5)
        self.wipe()
        self.show_card("面试这样答解耦 RoPE。", interview(
            "位置另开 64 维：q_R 每头一份，k_R 全部头共享",
            "score = q_Cᵀk_C + q_Rᵀk_R，缩放 1/√192",
            "cache = c_KV 512 + k_R 64 = 576"), extra=3.0)
        self.wipe()

    # ================================================================ 7
    def s_query(self):
        self.section("查询压缩与完整数据流", "7")
        hb = mbox("h_t 7168", 1.7, 0.7, XC, size=24).move_to([-5.6, 0.45, 0])
        wdq = mbox("W_DQ", 1.2, 0.6, QC, size=22).move_to([-3.7, 1.9, 0])
        cqb = mbox("c_Q 1536", 1.75, 0.6, QC, size=22, fill=0.35).move_to([-2.0, 1.9, 0])
        wuq = mbox("W_UQ", 1.2, 0.6, QC, size=22).move_to([0.1, 2.5, 0])
        qcb = mbox("q_C 128 头 × 128", 2.9, 0.6, QC, size=22, mono=False).move_to([2.55, 2.5, 0])
        wqr = mbox("W_QR", 1.2, 0.6, POS, size=22).move_to([0.1, 1.3, 0])
        rq = mbox("RoPE", 1.1, 0.6, RED, size=22).move_to([1.5, 1.3, 0])
        qrb = mbox("q_R 128 头 × 64", 2.9, 0.6, POS, size=22, mono=False).move_to([3.65, 1.3, 0])
        aq = [arrow(hb.get_top(), wdq.get_left(), sw=2.5), arrow(wdq.get_right(), cqb.get_left(), sw=2.5),
              arrow(cqb.get_right(), wuq.get_left(), sw=2.5), arrow(wuq.get_right(), qcb.get_left(), sw=2.5),
              arrow(cqb.get_right(), wqr.get_left(), sw=2.5), arrow(wqr.get_right(), rq.get_left(), sw=2.5),
              arrow(rq.get_right(), qrb.get_left(), sw=2.5)]
        self.sayq("查询也压缩：h 先压成 1536 维的 c_Q，再出每头的 q_C、q_R。",
                  ([FadeIn(hb), GrowArrow(aq[0]), FadeIn(wdq), GrowArrow(aq[1]), FadeIn(cqb)], 0.7),
                  ([GrowArrow(aq[2]), FadeIn(wuq), GrowArrow(aq[3]), FadeIn(qcb),
                    GrowArrow(aq[4]), FadeIn(wqr), GrowArrow(aq[5]), FadeIn(rq), GrowArrow(aq[6]), FadeIn(qrb)], 0.9))
        cqn = lab("不进 cache", 24, QC).next_to(cqb, UP, buff=0.12)
        self.say("c_Q 不进 cache，压它只为省训练激活和参数。",
                 FadeIn(cqn), Indicate(cqb, color=QC, scale_factor=1.08), run_time=0.8)
        wdkv = mbox("W_DKV", 1.3, 0.6, LAT, size=22).move_to([-3.9, -0.7, 0])
        ckvb = mbox("c_KV 512", 1.7, 0.6, LAT, size=22, fill=0.4).move_to([-0.7, -0.7, 0])
        wkr = mbox("W_KR", 1.3, 0.6, POS, size=22).move_to([-3.9, -1.75, 0])
        rk = mbox("RoPE", 1.1, 0.6, RED, size=22).move_to([-2.5, -1.75, 0])
        krb = mbox("k_R 64", 1.7, 0.6, POS, size=22, fill=0.4).move_to([-0.7, -1.75, 0])
        ak = [arrow(hb.get_bottom(), wdkv.get_left(), sw=2.5), arrow(wdkv.get_right(), ckvb.get_left(), sw=2.5),
              arrow(hb.get_bottom(), wkr.get_left(), sw=2.5), arrow(wkr.get_right(), rk.get_left(), sw=2.5),
              arrow(rk.get_right(), krb.get_left(), sw=2.5)]
        cache = DashedVMobject(SurroundingRectangle(VGroup(ckvb, krb), color=LAT, buff=0.15, corner_radius=0.1), num_dashes=40)
        ctag = lab("缓存", 26, LAT, weight=BOLD).next_to(cache, RIGHT, buff=0.2)
        self.sayq("只有 c_KV 和 k_R 进 cache，其余都用完即丢。",
                  ([GrowArrow(ak[0]), FadeIn(wdkv), GrowArrow(ak[1]), FadeIn(ckvb),
                    GrowArrow(ak[2]), FadeIn(wkr), GrowArrow(ak[3]), FadeIn(rk), GrowArrow(ak[4]), FadeIn(krb)], 0.9),
                  ([Create(cache), FadeIn(ctag)], 0.5))
        n1 = lab("实现里：W_DKV、W_KR 合成", 24, INK).move_to([1.7, -0.55, 0], aligned_edge=LEFT)
        n1b = lab("一层 7168 → 576，再切 512 + 64", 24, INK).move_to([1.7, -1.0, 0], aligned_edge=LEFT)
        assert max(n1.get_right()[0], n1b.get_right()[0]) < 6.9
        self.say("实现里：W_DKV 和 W_KR 拼成一层，7168 → 576。",
                 FadeIn(n1), FadeIn(n1b), Indicate(VGroup(wdkv, wkr), color=LAT, scale_factor=1.06), run_time=0.9)
        n2_ = lab("c_Q、c_KV 后各有 RMSNorm", 24, OC).move_to([1.7, -1.55, 0], aligned_edge=LEFT)
        n2b = lab("在 W_UK 之前，不影响吸收", 24, OC).move_to([1.7, -2.0, 0], aligned_edge=LEFT)
        self.say("c_Q、c_KV 后各有 RMSNorm，在 W_UK 之前，不影响吸收。",
                 FadeIn(n2_), FadeIn(n2b), run_time=0.8)
        self.wipe()

        # ---- parameter bill
        left = ["W_DQ", "W_UQ", "W_QR", "W_O"]
        right = ["W_DKV", "W_KR", "W_UK", "W_UV"]
        tb = VGroup()
        for names, x, c in [(left, -5.2, QC), (right, 1.0, LAT)]:
            for i, nm in enumerate(names):
                y = 2.2 - 0.62 * i
                tb.add(M(nm, size=26, color=c).move_to([x, y, 0], aligned_edge=LEFT),
                       M(PSTR[nm], size=26, color=INK).move_to([x + 4.3, y, 0], aligned_edge=RIGHT))
        tot = lab("一层合计 187.1M；同尺寸 MHA 469.8M", 28, OC).move_to([0, -0.6, 0])
        self.say("参数：一层 MLA 约 1.87 亿，同尺寸 MHA 约 4.70 亿。",
                 LaggedStart(*[FadeIn(m) for m in tb], lag_ratio=0.05), FadeIn(tot), run_time=1.2, extra=0.5)
        mc = misc("吸收时把 W_UQ 和 W_UK 也合成一个矩阵更快",
                  ["按 V3 尺寸反而更慢：合并后每头 78.6 万次乘加，", "分两步（1536 → 128 → 512）只要 26.2 万"])
        mc.move_to([0, 0.3, 0])
        self.sayq("常见误解：W_UQ 和 W_UK 再合并会更快？其实更慢。",
                  ([FadeOut(tb), FadeOut(tot)], 0.4), ([FadeIn(mc, shift=UP * 0.15)], 0.6), extra=2.5)
        self.wipe()
        self.show_card("面试这样答查询压缩。", interview(
            "c_Q 压缩只为省训练激活和参数，和 KV cache 无关",
            "进 cache 的只有一个 7168 → 576 投影的输出",
            "吸收不是越多越好：按尺寸选最省的结合顺序"), extra=3.0)
        self.wipe()

    # ================================================================ 8
    def s_gqa(self):
        self.section("和 GQA 比，常见误解", "8")
        segs = VGroup(*[mbox(t, 2.4, 0.7, c, size=24, mono=False, fill=0.3)
                        for t, c in [("K 组 1", KC), ("K 组 2", KC), ("V 组 1", VC), ("V 组 2", VC)]]).arrange(RIGHT, buff=0.06)
        segs.move_to([0, 1.9, 0])
        sl = lab("c = 2 组 K、V 拼起来：d_c = 2 × 组数 × d_h", 26, LAT).next_to(segs, UP, buff=0.2)
        self.say("不考虑 RoPE，GQA 是 MLA 的特例：c 就是几组 K、V 拼起来。",
                 FadeIn(segs), FadeIn(sl), run_time=0.9)
        hs = VGroup(*[mbox(f"头 {i + 1}", 1.4, 0.65, QC, size=24, mono=False) for i in range(4)]).arrange(RIGHT, buff=1.3)
        hs.move_to([0, -0.6, 0])
        sel = VGroup()
        for i, h in enumerate(hs):
            g = i // 2
            sel.add(arrow(h.get_top(), segs[g].get_bottom(), color=KC, sw=3))
            sel.add(DashedLine(h.get_top() + RIGHT * 0.25, segs[2 + g].get_bottom(), color=VC, stroke_width=2.5, dash_length=0.1))
        seln = lab("W_UK、W_UV = 0/1 选择矩阵：每头只挑自己组那一段", 26, INK).move_to([0, -1.55, 0])
        self.say("W_UK、W_UV 取 0/1 选择矩阵：每头挑自己组那段。",
                 FadeIn(hs), *[Create(a) for a in sel], FadeIn(seln), run_time=1.2)
        mix = VGroup()
        for i, h in enumerate(hs):
            for sgm in segs:
                mix.add(Line(h.get_top(), sgm.get_bottom(), color=CYAN, stroke_width=1.6, stroke_opacity=0.55))
        mixn = lab("MLA：上投影是学出来的，每头取潜空间的任意组合", 26, CYAN).move_to([0, -2.2, 0])
        self.say("MLA 的上投影是学出来的：每头能取任意组合。",
                 FadeOut(sel), Create(mix), FadeIn(mixn), run_time=1.1)
        self.wipe()

        hd = lab("同样的 cache 预算（每 token 64 个数）拟合一个 MHA 老师", 26, INK).move_to([0, 2.45, 0])
        hd2 = lab("相对误差，越低越好", 24, OC).move_to([0, 1.95, 0])
        x0, sc = -2.4, 7.0 / 0.35
        bars = VGroup()
        y = 1.25
        for grp, (g, m) in FIT.items():
            gl = lab("老师带 RoPE" if grp == "RoPE" else "老师不带位置编码", 24, INK).move_to([x0 - 0.3, y - 0.3, 0], aligned_edge=RIGHT)
            b1 = hbar(g * sc, SC).move_to([x0, y, 0], aligned_edge=LEFT)
            b2 = hbar(m * sc, LAT).move_to([x0, y - 0.6, 0], aligned_edge=LEFT)
            t1 = VGroup(lab("GQA 2 组", 22, SC), M(f"{g:.3f}", size=24, color=INK)).arrange(RIGHT, buff=0.2).next_to(b1, RIGHT, buff=0.15)
            t2 = VGroup(lab("MLA", 22, LAT), M(f"{m:.3f}", size=24, color=INK)).arrange(RIGHT, buff=0.2).next_to(b2, RIGHT, buff=0.15)
            bars.add(VGroup(gl, b1, b2, t1, t2))
            y -= 1.5
        self.say("同样 cache 预算拟合 MHA 老师：MLA 误差约降一半。",
                 FadeIn(hd), FadeIn(hd2), *[FadeIn(b) for b in bars], run_time=1.1, extra=0.8)
        big = lab("大模型实测：8 项基准 7 项高于 MHA，cache 只有 MHA 的 4%", 26, VC).move_to([0, -2.3, 0])
        self.say("大模型上：八项基准七项高于 MHA，cache 只有 4%。",
                 FadeIn(big, shift=UP * 0.1), run_time=0.8)
        self.wipe()

        m1 = misc("MLA 就是 GQA，只是换了种分组",
                  ["GQA 同组的头 K、V 完全相同；", "MLA 每头由自己的 W_UK、W_UV 还原，各不相同"]).move_to([0, 0.3, 0])
        m2 = misc("吸收在 prefill 也是免费的",
                  ["decode 省约 120 倍；prefill 反而贵约 3.4 倍，", "所以 prefill 先展开 K、V，按 MHA 算"]).move_to([0, 0.3, 0])
        m3 = misc("潜向量是有损缓存，用了就掉点",
                  ["不是事后压缩：模型从头按低秩结构训练，", "推理时吸收精确相等；只有 d_c 压得太小才会掉"]).move_to([0, 0.3, 0])
        self.say("误解一：MLA 就是 GQA。", FadeIn(m1, shift=UP * 0.15), run_time=0.6, extra=3.0)
        self.say("误解二：吸收在 prefill 也划算。", FadeOut(m1), FadeIn(m2, shift=UP * 0.15), run_time=0.6, extra=3.0)
        self.say("误解三：潜向量是有损缓存，会掉点。", FadeOut(m2), FadeIn(m3, shift=UP * 0.15), run_time=0.6, extra=3.0)
        self.wipe()
        q1 = card("面试题：MLA 为什么比 GQA 省，效果还更好？", [
            ("省：每层每 token 576 个数，约 2.25 组 GQA", INK),
            ("好：每头从共享潜空间取不同的 K、V；GQA 同组完全相同", INK),
            ("不考虑 RoPE 时，GQA 是 MLA 的特例", INK)], OC).move_to([0, 0.3, 0])
        q2 = card("面试题：k_R 为什么共享，q_R 却每头一份？", [
            ("k_R 要进 cache：每头一份就多 8192 个，压缩白做", INK),
            ("q_R 不进 cache：多几份只多一点计算", INK),
            ("位置部分相当于做了 MQA，内容部分是低秩共享", INK)], OC).move_to([0, 0.3, 0])
        self.say("面试题：MLA 为什么比 GQA 省，效果还更好？", FadeIn(q1, shift=UP * 0.15), run_time=0.7, extra=3.5)
        self.say("面试题：k_R 为什么共享，q_R 却每头一份？", FadeOut(q1), FadeIn(q2, shift=UP * 0.15), run_time=0.7,
                 extra=3.5)
        self.wipe()
