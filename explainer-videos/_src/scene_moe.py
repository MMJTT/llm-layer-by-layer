import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math

# =====================================================================================
# data: the site's MoE animation (seed 20261128): 64 tokens, d = 6, 8 experts, top-2.
# Same RNG and draw order as the page, so every number below is recomputed here.
# =====================================================================================


def _imul(a, b):
    return (a * b) & 0xffffffff


def _rng(seed):
    st = [seed & 0xffffffff]

    def r():
        st[0] = (st[0] + 0x6D2B79F5) & 0xffffffff
        z = st[0]
        z = _imul(z ^ (z >> 15), z | 1)
        z = (z ^ ((z + _imul(z ^ (z >> 7), z | 61)) & 0xffffffff)) & 0xffffffff
        return ((z ^ (z >> 14)) & 0xffffffff) / 4294967296
    return r


_r = _rng(20261128)


def _gauss():
    u = max(1e-9, _r()); v = _r()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


def _randM(n, m, sd):
    return [[float(f"{_gauss() * sd:.2f}") for _ in range(m)] for _ in range(n)]


NE, KK, NB = 8, 2, 64
MU = np.array(_randM(1, 6, 0.7)[0])
XB = np.array([[float(f"{v + MU[j]:.2f}") for j, v in enumerate(row)] for row in _randM(NB, 6, 0.8)])
EC = np.array(_randM(NE, 6, 0.45))                       # expert centroids e_i (rows of W_g^T)
W1E = [np.array(_randM(6, 4, 0.5)) for _ in range(NE)]
W2E = [np.array(_randM(4, 6, 0.5)) for _ in range(NE)]
TOK = ["小", "猫", "爱", "吃", "鱼"]


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def topk(row, k=KK):
    return [int(j) for j in np.argsort(-row, kind="stable")[:k]]


def silu(v):
    return v / (1 + np.exp(-v))


ZB = XB @ EC.T
SMB, SGB = softmax(ZB), sigmoid(ZB)


def loads(sel_scores):
    c = np.zeros(NE, int)
    for row in sel_scores:
        for j in topk(row):
            c[j] += 1
    return c


def r3(v):
    return float(f"{v:.3f}")


def f3(v):
    return f"{v:.3f}".replace("-", "−")


def f2(v):
    return f"{v:.2f}".replace("-", "−")


def sg(v, nd=3):
    s = f"{abs(v):.{nd}f}"
    return ("−" if v < 0 else "+") + s


# ---- section 1: dense vs MoE, DeepSeek-V3 bookkeeping (config from the notebook, section 8.1)
EXP_P = 3 * 7168 * 2048
assert EXP_P == 44040192 and f"{EXP_P / 1e6:.1f}" == "44.0"
assert f"{257 * EXP_P / 1e9:.2f}" == "11.32" and f"{9 * EXP_P / 1e6:.0f}" == "396"
assert f"{257 / 9:.1f}" == "28.6" and f"{2 * 9 * EXP_P / 1e9:.2f}" == "0.79"
_d, _nh = 7168, 128
_attn = (_d * 1536 + 1536 + 1536 * _nh * 192 + _d * 576 + 512 + 512 * _nh * 256 + _nh * 128 * _d)
_emb = 129280 * _d
_base = 61 * (_attn + 2 * _d) + 3 * 3 * _d * 18432 + 58 * (256 * _d + 256) + 2 * _emb + _d
V3_TOTAL = (_base + 58 * 257 * EXP_P) / 1e9
V3_ACT = (_base + 58 * 9 * EXP_P) / 1e9
V3_ROUTED = 58 * 256 * EXP_P / 1e9
V3_ATT = 61 * _attn / 1e9
V3_EXA = 58 * 9 * EXP_P / 1e9
assert f"{V3_TOTAL:.1f}" == "671.0" and f"{V3_ACT:.1f}" == "37.6"
assert f"{V3_ROUTED:.1f}" == "653.9" and f"{V3_TOTAL - V3_ROUTED:.1f}" == "17.1"
assert f"{V3_ROUTED / V3_TOTAL * 100:.1f}" == "97.4"
assert f"{V3_ATT:.2f}" == "11.41" and f"{V3_EXA:.2f}" == "22.99" and f"{V3_ACT - V3_ATT - V3_EXA:.2f}" == "3.15"
assert f"{V3_ACT:.2f}" == "37.55" and abs(11.41 + 22.99 + 3.15 - 37.55) < 1e-9

# ---- section 2: one token ("猫") through the router
TC = 1
X_CAT = XB[TC]
Z_CAT = np.array([r3(v) for v in ZB[TC]])                      # shown logits (3 decimals)
assert list(X_CAT) == [0.12, 1.75, 0.47, -0.75, 1.08, 0.3]
assert list(EC[1]) == [0.07, 1.49, 0.53, 0.41, -0.17, -0.05]
assert abs(sum(a * b for a, b in zip(X_CAT, EC[1])) - Z_CAT[1]) < 5e-4 and Z_CAT[1] == 2.359
EXP_CAT = np.array([r3(math.exp(v)) for v in Z_CAT])
EXP_SUM = r3(EXP_CAT.sum())
assert abs(sum(EXP_CAT) - EXP_SUM) < 1e-9 and EXP_SUM == 21.862 and EXP_CAT[1] == 10.58
P_CAT = np.array([r3(v / EXP_SUM) for v in EXP_CAT])
assert abs(P_CAT.sum() - 1.0) < 1e-9 and P_CAT[1] == 0.484 and P_CAT[3] == 0.164
IDX5 = [topk(SGB[t]) for t in range(5)]
assert IDX5 == [[2, 7], [1, 3], [2, 4], [1, 5], [1, 5]]
assert all(sorted(topk(SMB[t])) == sorted(IDX5[t]) for t in range(5))     # softmax / sigmoid pick the same top-2
TOP_SUM = r3(P_CAT[1] + P_CAT[3])
assert TOP_SUM == 0.648
G_CAT = (r3(P_CAT[1] / TOP_SUM), r3(P_CAT[3] / TOP_SUM))
assert G_CAT == (0.747, 0.253)
S_CAT = np.array([r3(v) for v in sigmoid(Z_CAT)])
assert list(S_CAT) == [0.419, 0.914, 0.672, 0.782, 0.298, 0.73, 0.192, 0.61]
SIG_SUM = r3(S_CAT.sum())
assert f"{SIG_SUM:.2f}" == "4.62"
GS_CAT = (r3(S_CAT[1] / (S_CAT[1] + S_CAT[3])), r3(S_CAT[3] / (S_CAT[1] + S_CAT[3])))
assert GS_CAT == (0.539, 0.461)

# ---- section 3: dispatch / combine for the 5 tokens (softmax top-2, renormalised)
W5 = []
for t in range(5):
    p = SMB[t][IDX5[t]]
    W5.append([r3(v) for v in p / p.sum()])
assert W5[1] == [0.747, 0.253] and all(abs(sum(w) - 1) < 0.0015 for w in W5)
FLAT = [e for row in IDX5 for e in row]
ORDER = [int(o) for o in np.argsort(FLAT, kind="stable")]
TOKI = [o // 2 for o in ORDER]
assert ORDER == [2, 6, 8, 0, 4, 3, 5, 7, 9, 1] and TOKI == [1, 3, 4, 0, 2, 1, 2, 3, 4, 0]
assert [e + 1 for e in FLAT] == [3, 8, 2, 4, 3, 5, 2, 6, 2, 6]
CNT5 = [FLAT.count(e) for e in range(NE)]
assert CNT5 == [0, 3, 2, 1, 1, 2, 0, 1]
FFN2 = np.array([r3(v) for v in silu(X_CAT @ W1E[1]) @ W2E[1]])
FFN4 = np.array([r3(v) for v in silu(X_CAT @ W1E[3]) @ W2E[3]])
Y_CAT = np.array([r3(G_CAT[0] * a + G_CAT[1] * b) for a, b in zip(FFN2, FFN4)])
_ytrue = W5[1][0] * (silu(X_CAT @ W1E[1]) @ W2E[1]) + W5[1][1] * (silu(X_CAT @ W1E[3]) @ W2E[3])
assert np.abs(Y_CAT - _ytrue).max() < 2e-3
assert (FFN2[1], FFN4[1], Y_CAT[1]) == (0.386, 0.665, 0.457)

# ---- section 4: the 64-token batch
C0 = loads(SGB)
assert list(C0) == [8, 42, 23, 17, 9, 16, 3, 10] and C0.sum() == 128
MEAN = NB * KK // NE
assert MEAN == 16 and f"{42 / 16:.1f}" == "2.6"
MUE = MU @ EC.T
MUE2 = [f2(v) for v in MUE]
assert MUE2 == ["−0.28", "1.11", "0.60", "0.25", "0.17", "0.41", "−0.47", "0.05"]
assert [int(i) for i in np.argsort(-MUE)[:2]] == [1, 2] and [int(i) for i in np.argsort(-C0)[:2]] == [1, 2]
ZN = (XB - MU) @ EC.T
CN = loads(sigmoid(ZN))
assert list(CN) == [14, 21, 14, 21, 15, 18, 11, 14] and CN.min() == 11 and CN.max() == 21


def cap_of(cf):
    return math.ceil(cf * NB * KK / NE)


def dropped(cf):
    return int(np.maximum(C0 - cap_of(cf), 0).sum())


CAPT = [(1.0, "1.0"), (1.25, "1.25"), (2.0, "2.0"), (2.625, "2.625")]
DROPS = {s: (cap_of(c), dropped(c), f"{dropped(c) / 128 * 100:.1f}%") for c, s in CAPT}
assert DROPS["1.0"] == (16, 34, "26.6%") and DROPS["1.25"] == (20, 25, "19.5%")
assert DROPS["2.0"] == (32, 10, "7.8%") and DROPS["2.625"] == (42, 0, "0.0%")
assert [int(max(c - 16, 0)) for c in C0 if c > 16] == [26, 7, 1] and 8 * cap_of(2.625) == 336

# ---- section 5: balance loss on this batch
FI = C0 * NE / (KK * NB)
PI = SMB.mean(0)
assert list(FI) == [0.5, 2.625, 1.4375, 1.0625, 0.5625, 1.0, 0.1875, 0.625]
FI_S = ["0.500", "2.625", "1.438", "1.062", "0.562", "1.000", "0.188", "0.625"]
PI_S = [f3(v) for v in PI]
assert PI_S == ["0.076", "0.312", "0.136", "0.134", "0.083", "0.113", "0.046", "0.101"]
FP = FI * PI
FP_S = [f3(float(a) * float(b)) for a, b in zip(FI_S, PI_S)]       # from the shown (rounded) f and P
LBAL = FP.sum()
LBAL_SHOWN = sum(float(s) for s in FP_S)
assert FP_S[1] == "0.819" and f"{LBAL_SHOWN:.3f}" == "1.427" and abs(LBAL - LBAL_SHOWN) < 0.003 and f"{LBAL:.1f}" == "1.4"
assert f"{2.625 * 0.312:.3f}" == "0.819"
FIN = CN * NE / (KK * NB)
LBAL_N = (FIN * softmax(ZN).mean(0)).sum()
assert f"{LBAL_N:.2f}" == "1.03"
_f_col = np.zeros(NE); _f_col[:2] = 4.0; _P_col = np.zeros(NE); _P_col[:2] = 0.5
assert (_f_col * _P_col).sum() == 4.0 == NE / KK
S_CAT_SM = SMB[TC]
assert f3(S_CAT_SM[0]) == "0.033" and f3(S_CAT_SM[1]) == "0.484"
AVG_CAT = (FI * S_CAT_SM).sum()
assert f"{AVG_CAT:.3f}" == "1.777"
BR_CAT = np.array([float(a) - 1.777 for a in FI_S])          # shown f minus shown 1.777
BR_S = [f3(v) for v in BR_CAT]
assert BR_S == ["−1.277", "0.848", "−0.339", "−0.715", "−1.215", "−0.777", "−1.589", "−1.152"]
assert np.abs(BR_CAT - (FI - AVG_CAT)).max() < 0.002
assert (BR_CAT > 0).sum() == 1 and BR_CAT[1] > 0
LSE_CAT = math.log(EXP_SUM)
assert f"{LSE_CAT:.4f}" == "3.0847" and f"{3.0847 ** 2:.3f}" == "9.515"

# ---- section 6: DeepSeekMoE
assert math.comb(16, 2) == 120 and math.comb(64, 8) == 4426165368
_e16 = 3 * 2048 * 1408
_b16 = 28 * (4 * 2048 * 16 * 128 + 2 * 2048) + 3 * 2048 * 10944 + 2 * 102400 * 2048 + 2048
T16 = (_b16 + 27 * (66 * _e16 + 64 * 2048)) / 1e9
A16 = (_b16 + 27 * (8 * _e16 + 64 * 2048)) / 1e9
assert f"{T16:.1f}" == "16.4" and f"{A16:.1f}" == "2.8"

# ---- section 7: V3 bias, simulated on the same 64 tokens (gamma = 0.01 for the demo)
GAM = 0.01
BH, LH = [np.zeros(NE)], [C0]
for _ in range(30):
    b = BH[-1] + GAM * np.sign(MEAN - loads(SGB + BH[-1]))
    BH.append(b); LH.append(loads(SGB + b))
assert list(LH[1]) == [8, 41, 23, 17, 10, 16, 3, 10]
assert [round(v, 2) for v in BH[1]] == [0.01, -0.01, -0.01, -0.01, 0.01, 0.0, 0.01, 0.01]
assert list(LH[30]) == [16, 17, 17, 16, 16, 14, 16, 16]
BF = BH[30]
assert f2(BF[1]) == "−0.22" and f2(BF[6]) == "0.22"
S_SMALL = np.array([r3(v) for v in SGB[0]])
B2 = np.array([round(v, 2) for v in BF])
assert np.abs(B2 - BF).max() < 1e-9
assert topk(S_SMALL) == [2, 7] and sorted(topk(S_SMALL + B2)) == [0, 7]
assert (S_SMALL[2], S_SMALL[7], S_SMALL[0]) == (0.686, 0.685, 0.661) and (B2[2], B2[7], B2[0]) == (-0.07, 0.03, 0.13)
assert r3(S_SMALL[2] + B2[2]) == 0.616 and r3(S_SMALL[7] + B2[7]) == 0.715 and r3(S_SMALL[0] + B2[0]) == 0.791
assert (r3(0.661 / (0.661 + 0.685)), r3(0.685 / (0.661 + 0.685))) == (0.491, 0.509)
assert r3(0.661 + 0.685) == 1.346 and (r3(0.661 / 1.346), r3(0.685 / 1.346)) == (0.491, 0.509)
# notebook section 7 (toy task, 3 seeds): eval max-load / mean and task loss
TOY = [("不做均衡", "1.86", "0.141", INK), ("aux  α = 0.01", "1.65", "0.138", INK),
       ("aux  α = 0.3", "1.10", "0.135", INK), ("aux  α = 3", "1.12", "0.173", RED)]
assert f"{0.1728 / 0.1413 - 1:.0%}" == "22%"

# ---- section 8: expert parallel
assert 8 * 7168 * 2 == 114688
assert f"{42 / 16:.1f}" == "2.6" and f"{max(LH[30]) / 16:.2f}" == "1.06"
assert 8 * 80 == 640 < 671 and f"{(1 - 0.9944) * 100:.1f}" == "0.6"


# =====================================================================================
def ebox(label, w=1.15, h=0.65, color=QC, fo=0.12, size=22):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fo)
    return VGroup(r, M(label, size).move_to(r))


def callout(kind, text, y=-1.98, size=25):
    col = {"面试": QC, "误解": RED, "坑": RED}[kind]
    tag = VGroup(RoundedRectangle(corner_radius=0.1, width=1.05, height=0.5, fill_color=col, fill_opacity=1, stroke_width=0),
                 T(kind, 24, BG, weight=BOLD))
    tag[1].move_to(tag[0])
    txt = T(text, size, INK)
    if txt.width > 11.0:
        txt.scale_to_fit_width(11.0)
    row = VGroup(tag, txt).arrange(RIGHT, buff=0.3)
    bg = RoundedRectangle(corner_radius=0.14, width=row.width + 0.6, height=0.78, fill_color=PANEL, fill_opacity=0.95,
                          stroke_color=col, stroke_width=2)
    row.move_to(bg)
    return VGroup(bg, row).move_to([0, y, 0])


def rlab(text, y, x=-5.5, color=XC, size=22):
    return T(text, size, color).move_to([x, y, 0])


def cellrow(vals, xs, y, w=1.12, h=0.5, size=22, fill=PANEL2, fills=None, color=INK, colors=None):
    g = VGroup()
    for i, (v, x) in enumerate(zip(vals, xs)):
        g.add(cell(v, w=w, h=h, size=size, fill=(fills[i] if fills else fill),
                   color=(colors[i] if colors else color)).move_to([x, y, 0]))
    return g


def table_rows(extra=False):
    cols = [-3.2, 0.6, 3.4]
    th = VGroup(T("做法", 24, XC).move_to([cols[0], 2.6, 0]), T("最忙 / 平均", 24, XC).move_to([cols[1], 2.6, 0]),
                T("任务 loss", 24, XC).move_to([cols[2], 2.6, 0]))
    data = TOY + ([("bias  γ = 0.001", "1.09", "0.142", VC)] if extra else [])
    rows = VGroup()
    for i, (n, mx, ls, col) in enumerate(data):
        y = 2.0 - 0.55 * i
        c = VC if i == 4 else INK
        rows.add(VGroup(T(n, 26, c).move_to([cols[0], y, 0]), M(mx, 26, c).move_to([cols[1], y, 0]),
                        M(ls, 26, col).move_to([cols[2], y, 0])))
    return th, rows


class MoEVideo(Explainer):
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
        only = os.environ.get("MOE_ONLY")      # draft helper: MOE_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("MoE：路由、Top-K 与负载均衡", "参数和算力怎么解耦，路由怎么选，负载怎么管住")
        secs = [self.sec_why, self.sec_router, self.sec_dispatch, self.sec_imbalance,
                self.sec_aux, self.sec_dsmoe, self.sec_bias, self.sec_ep]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "总参数定显存，激活参数定算力：V3 是 671B / 37.6B",
            "路由：点积打分 → softmax 或 sigmoid → Top-K → 归一化",
            "实现：展平、argsort、按段算、乘门控、index_add_",
            "不均衡：最忙的卡拖慢一步，超出容量就丢 token",
            "aux loss：fᵢ 给方向、Pᵢ 传梯度，α 大了伤效果",
            "V3 的 bias 只改选谁，不进权重、不产生梯度",
        ])

    # ------------------------------------------------------------------ 1
    def sec_why(self):
        self.section("为什么要 MoE：参数和算力解耦", "1")
        lt = T("稠密 FFN（SwiGLU）", 26, INK, weight=BOLD).move_to([-3.4, 2.6, 0])
        mats = VGroup(box(4.2, 0.55, KC, label="W_gate：d × d_ff", size=24),
                      box(4.2, 0.55, KC, label="W_up：d × d_ff", size=24),
                      box(4.2, 0.55, KC, label="W_down：d_ff × d", size=24)).arrange(DOWN, buff=0.18).move_to([-3.4, 1.2, 0])
        pf = T("参数 = 3 · d · d_ff", 28, INK).move_to([-3.4, -0.1, 0])
        self.say("稠密 FFN：参数 3·d·d_ff，每个 token 都要乘过全部参数。",
                 FadeIn(lt), LaggedStart(*[FadeIn(m, shift=RIGHT * 0.2) for m in mats], lag_ratio=0.2), FadeIn(pf), run_time=1.4)
        ff = T("每 token 算力 ≈ 2 × 参数", 28, OC).move_to([-3.4, -0.85, 0])
        cpl = T("参数 ×2  →  算力 ×2", 28, RED).move_to([-3.4, -1.6, 0])
        self.say("一次乘加 2 FLOPs：算力 ≈ 2 × 参数，参数翻倍算力也翻倍。", FadeIn(ff, shift=UP * 0.2), FadeIn(cpl))
        sep = DashedLine([0.2, 2.8, 0], [0.2, -2.2, 0], color=LINE, stroke_width=2)
        rt = box(2.4, 0.62, SC, label="路由器", size=24).move_to([3.4, 2.45, 0])
        ex = VGroup(*[ebox(f"E{i + 1}", w=0.6, h=0.95, color=(OC if i in (1, 3) else QC), fo=(0.5 if i in (1, 3) else 0.1))
                      .move_to([0.95 + 0.7 * i, 0.95, 0]) for i in range(8)])
        arr = VGroup(arrow(rt.get_bottom(), ex[1].get_top(), color=OC), arrow(rt.get_bottom(), ex[3].get_top(), color=OC))
        t1 = T("N 个专家，每个 token 只算 K 个", 26, INK).move_to([3.4, -0.25, 0])
        t2 = T("参数 ∝ N      算力 ∝ K", 28, OC).move_to([3.4, -1.0, 0])
        self.say("MoE：N 个专家加一个路由器，每个 token 只算挑中的 K 个。",
                 Create(sep), FadeIn(rt), LaggedStart(*[FadeIn(e, shift=DOWN * 0.2) for e in ex], lag_ratio=0.08),
                 Create(arr), FadeIn(t1), FadeIn(t2), run_time=1.6)
        self.wipe()

        l1 = M("一个专家 = 3 × 7168 × 2048 = 44,040,192 ≈ 44.0M", 26, INK).move_to([0, 2.55, 0])
        self.say("代入 DeepSeek-V3：一个专家 3 × 7168 × 2048 = 44.0M 参数。", FadeIn(l1, shift=DOWN * 0.2))
        rng = np.random.default_rng(7)
        lit = set(rng.choice(256, 8, replace=False).tolist())
        grid = VGroup()
        for k in range(256):
            r, c = divmod(k, 16)
            sq = Square(0.15, stroke_width=0, fill_color=(OC if k in lit else QC), fill_opacity=(0.95 if k in lit else 0.3))
            sq.move_to([-5.85 + c * 0.19, 1.75 - r * 0.19, 0])
            grid.add(sq)
        shared = Square(0.34, stroke_width=0, fill_color=VC, fill_opacity=0.95).move_to([-6.35, 1.66, 0])
        glab = T("1 共享 + 256 路由", 24, INK).move_to([-4.6, -1.5, 0])
        e1 = T("每层 257 个专家：257 × 44.0M = 11.32B", 26, INK)
        e2 = T("每个 token 只走 1 + 8 = 9 个：396M", 26, OC)
        e3 = T("参数 / 激活 = 257 / 9 = 28.6 倍", 26, INK)
        e4 = T("每 token 算力 ≈ 2 × 396M = 0.79 GFLOPs", 26, OC)
        rows = VGroup(e1, e2, e3, e4).arrange(DOWN, buff=0.42, aligned_edge=LEFT).move_to([2.3, 0.4, 0])
        self.sayq("每层 257 个专家共 11.32B，每个 token 只走 9 个：参数是激活的 28.6 倍。",
                  ([FadeIn(grid, lag_ratio=0.002), FadeIn(shared), FadeIn(glab), FadeIn(e1), FadeIn(e2)], 1.4),
                  ([FadeIn(e3), FadeIn(e4)], 0.8), extra=0.8)
        self.wipe()

        x0, wt = -5.6, 11.2
        sc = wt / V3_TOTAL

        def seg(xa, w, y, col, lab=None, h=0.55, size=22):
            r = Rectangle(width=w, height=h, stroke_color=BG, stroke_width=1.5, fill_color=col, fill_opacity=0.88)
            r.move_to([xa + w / 2, y, 0])
            return VGroup(r, T(lab, size, BG).move_to(r)) if lab else VGroup(r)

        tt = T("总参数 671.0B", 28, INK).move_to([x0, 2.55, 0], aligned_edge=LEFT)
        tb = VGroup(seg(x0, V3_ROUTED * sc, 1.95, QC, "路由专家 653.9B（97.4%）"),
                    seg(x0 + V3_ROUTED * sc, (V3_TOTAL - V3_ROUTED) * sc, 1.95, XC))
        tbo = T("其他 17.1B", 22, XC).move_to([x0 + wt, 1.4, 0], aligned_edge=RIGHT)
        at = T("每 token 激活 37.55B（约 37.6B）", 28, OC).move_to([x0, 0.85, 0], aligned_edge=LEFT)
        ab = seg(x0, V3_ACT * sc, 0.35, OC, h=0.4)
        za = wt / V3_ACT
        zb = VGroup(seg(x0, V3_ATT * za, -0.75, KC, "注意力 11.41B"),
                    seg(x0 + V3_ATT * za, V3_EXA * za, -0.75, OC, "共享 + 8 个路由专家 22.99B"),
                    seg(x0 + (V3_ATT + V3_EXA) * za, (V3_ACT - V3_ATT - V3_EXA) * za, -0.75, XC, "3.15"))
        zo = T("其他", 22, XC).next_to(zb[2], DOWN, buff=0.12)
        conn = VGroup(DashedLine(ab.get_corner(DL), zb.get_corner(UL), color=MUTED, stroke_width=1.5),
                      DashedLine(ab.get_corner(DR), zb.get_corner(UR), color=MUTED, stroke_width=1.5))
        self.sayq("全模型 671.0B，每 token 只激活约 37.6B，其中注意力就占 11.41B。",
                  ([FadeIn(tt), GrowFromEdge(tb, LEFT), FadeIn(tbo)], 1.2),
                  ([FadeIn(at), GrowFromEdge(ab, LEFT), Create(conn), FadeIn(zb), FadeIn(zo)], 1.2), extra=0.5)
        self.say("面试：总参数定容量和显存，激活参数定每个 token 的算力。",
                 FadeIn(callout("面试", "总参数 → 容量和显存；激活参数 → 每个 token 的 FLOPs"), shift=UP * 0.2))

    # ------------------------------------------------------------------ 2
    def sec_router(self):
        self.section("路由器：一个 token 走一遍 8 个专家", "2")
        xs6 = [-3.3 + 1.12 * i for i in range(6)]
        xl = T("x（猫）", 24, XC).move_to([-5.3, 2.55, 0])
        xc = cellrow([f2(v) for v in X_CAT], xs6, 2.55, w=1.0)
        wg = T("× W_g [6 × 8]", 26, QC).move_to([4.6, 2.55, 0])
        el = T("e₂", 26, QC).move_to([-5.3, 1.9, 0])
        ecs = cellrow([f2(v) for v in EC[1]], xs6, 1.9, w=1.0, fill=heat(QC, 0.35))
        d1 = M("0.12×0.07 + 1.75×1.49 + 0.47×0.53", 26, INK).move_to([0.2, 1.05, 0])
        d2 = M("+ (−0.75)×0.41 + 1.08×(−0.17) + 0.30×(−0.05)", 26, INK).move_to([0.2, 0.5, 0])
        d3 = M("= 2.359", 30, OC).move_to([0.2, -0.15, 0])
        self.sayq("路由器 W_g 的每一列是一个专家的质心：「猫」和 e₂ 点积，得到 2.359。",
                  ([FadeIn(xl), FadeIn(xc), FadeIn(wg)], 0.8), ([FadeIn(el), FadeIn(ecs)], 0.8),
                  ([FadeIn(d1), FadeIn(d2)], 0.9), ([FadeIn(d3, shift=UP * 0.15)], 0.5), extra=1.2)
        xs8 = [-3.75 + 1.32 * i for i in range(8)]
        hdr = VGroup(*[M(f"E{i + 1}", 22, XC).move_to([x, 2.8, 0]) for i, x in enumerate(xs8)])
        zl = rlab("logit", 2.25)
        zc = cellrow([f3(v) for v in Z_CAT], xs8, 2.25, w=1.22)
        self.sayq("8 个专家都这样算，得到一行 logit：专家 2 最高，专家 4 第二。",
                  ([FadeOut(VGroup(xl, xc, wg, el, ecs, d1, d2))], 0.5),
                  ([ReplacementTransform(d3, zc[1]), FadeIn(hdr), FadeIn(zl),
                    *[FadeIn(zc[i]) for i in range(8) if i != 1]], 1.0))
        el2 = rlab("eᶻ", 1.45)
        ec = cellrow([f3(v) for v in EXP_CAT], xs8, 1.45, w=1.22)
        c1 = M("e^2.359 = 10.580      Σ eᶻ = 21.862", 26, INK).move_to([0.6, -0.95, 0])
        pl = rlab("softmax", 0.65)
        pc = cellrow([f3(v) for v in P_CAT], xs8, 0.65, w=1.22, fills=[heat(SC, v, 0, 0.5) for v in P_CAT])
        c2 = M("10.580 / 21.862 = 0.484      一行之和 = 1.000", 26, INK).move_to([0.6, -0.95, 0])
        self.sayq("softmax：先取指数，再除以总和 21.862，专家 2 得 0.484，整行和为 1。",
                  ([FadeIn(el2), *[TransformFromCopy(a, b) for a, b in zip(zc, ec)], FadeIn(c1)], 1.2),
                  ([FadeIn(pl), *[TransformFromCopy(a, b) for a, b in zip(ec, pc)], ReplacementTransform(c1, c2)], 1.2), extra=0.8)
        top = VGroup(SurroundingRectangle(pc[1], color=OC, buff=0.05, stroke_width=3),
                     SurroundingRectangle(pc[3], color=OC, buff=0.05, stroke_width=3))
        c3 = M("0.484 + 0.164 = 0.648  < 1", 26, OC).move_to([0.6, -0.95, 0])
        self.say("Top-2 只留 0.484 和 0.164，两者之和只有 0.648。",
                 Create(top), *[pc[i].animate.set_opacity(0.3) for i in (0, 2, 4, 5, 6, 7)], ReplacementTransform(c2, c3))
        gl = rlab("归一化", -0.15)
        gvals = ["—"] * 8; gvals[1] = f3(G_CAT[0]); gvals[3] = f3(G_CAT[1])
        gc = cellrow(gvals, xs8, -0.15, w=1.22, fills=[heat(OC, 0.8) if i in (1, 3) else PANEL for i in range(8)],
                     colors=[INK if i in (1, 3) else MUTED for i in range(8)])
        n1 = T("不归一化（DeepSeekMoE、V2）：直接用 0.484 和 0.164", 26, INK).move_to([0, -1.0, 0])
        n2 = T("归一化（Mixtral、MiniMind）：0.484 / 0.648 = 0.747，另一个 0.253", 26, OC).move_to([0, -1.65, 0])
        self.say("V2 直接用这两个数；Mixtral 再归一化成 0.747 / 0.253。",
                 FadeIn(gl), FadeIn(gc), FadeOut(c3), FadeIn(n1), FadeIn(n2), run_time=1.3, extra=1.2)
        self.wipe(keep=[hdr, zl, *zc])

        sl = rlab("sigmoid", 1.45)
        sc_ = cellrow([f3(v) for v in S_CAT], xs8, 1.45, w=1.22, fills=[heat(VC, v, 0, 1) for v in S_CAT])
        s1 = T("每个专家独立落在 0 到 1 之间，8 个加起来是 4.62，不是 1", 26, INK).move_to([0.6, -0.95, 0])
        self.say("V3 改用 sigmoid：每个专家独立打分，8 个加起来不是 1。",
                 FadeIn(sl), *[TransformFromCopy(a, b) for a, b in zip(zc, sc_)], FadeIn(s1), run_time=1.3)
        top2 = VGroup(SurroundingRectangle(sc_[1], color=OC, buff=0.05, stroke_width=3),
                      SurroundingRectangle(sc_[3], color=OC, buff=0.05, stroke_width=3))
        gl2 = rlab("归一化", 0.65)
        g2v = ["—"] * 8; g2v[1] = f3(GS_CAT[0]); g2v[3] = f3(GS_CAT[1])
        gc2 = cellrow(g2v, xs8, 0.65, w=1.22, fills=[heat(OC, 0.8) if i in (1, 3) else PANEL for i in range(8)],
                      colors=[INK if i in (1, 3) else MUTED for i in range(8)])
        s2_ = M("0.914 / (0.914 + 0.782) = 0.539", 26, OC).move_to([0.6, -0.95, 0])
        s3 = T("softmax 版是 0.747 / 0.253，sigmoid 版更平均", 26, INK).move_to([0.6, -1.55, 0])
        self.sayq("选中的仍是专家 2 和 4，归一化后是 0.539 / 0.461，更平均。",
                  ([Create(top2), *[sc_[i].animate.set_opacity(0.3) for i in (0, 2, 4, 5, 6, 7)]], 0.8),
                  ([FadeIn(gl2), FadeIn(gc2), ReplacementTransform(s1, s2_), FadeIn(s3)], 1.0), extra=0.8)
        c_pit = callout("坑", "top-1 再归一化：权重恒为 1，路由器拿不到梯度")
        self.say("坑：top-1 再归一化，权重恒为 1，路由器没有梯度。",
                 FadeOut(s3), FadeIn(c_pit, shift=UP * 0.2))
        c_int = callout("面试", "打分 → softmax 或 sigmoid → Top-K → 要不要归一化")
        self.say("面试：打分、softmax 或 sigmoid、Top-K、要不要归一化。",
                 FadeOut(c_pit), FadeIn(c_int, shift=UP * 0.2))

    # ------------------------------------------------------------------ 3
    def sec_dispatch(self):
        self.section("dispatch 与 combine：形状怎么走", "3")
        ys = [2.0 - 0.62 * i for i in range(5)]
        th = VGroup(T("token", 24, XC).move_to([-4.6, 2.65, 0]), T("idx  [5, 2]", 24, QC).move_to([-1.9, 2.65, 0]),
                    T("w  [5, 2]", 24, OC).move_to([1.4, 2.65, 0]))
        rows = VGroup()
        for t in range(5):
            tk = box(0.9, 0.52, XC, label=TOK[t], size=26).move_to([-4.6, ys[t], 0])
            ix = M(f"E{IDX5[t][0] + 1}   E{IDX5[t][1] + 1}", 26, QC).move_to([-1.9, ys[t], 0])
            wv = M(f"{f3(W5[t][0])}   {f3(W5[t][1])}", 26, OC).move_to([1.4, ys[t], 0])
            rows.add(VGroup(tk, ix, wv))
        self.say("5 个 token 一起路由：idx 和 w 都是 [5, 2]。",
                 FadeIn(th), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.12), run_time=1.6, extra=0.6)
        self.wipe()

        sx = [-5.5 + 1.22 * i for i in range(10)]
        cards = VGroup()
        for s, e in enumerate(FLAT):
            c = box(1.1, 0.56, QC, fill_opacity=0.15, label=f"{TOK[s // 2]} E{e + 1}", size=24).move_to([sx[s], 2.3, 0])
            cards.add(c)
        fl = M("idx.flatten() = [3,8, 2,4, 3,5, 2,6, 2,6]", 26, QC).move_to([0, 1.5, 0])
        groups = [(1, [0, 1, 2]), (2, [3, 4]), (3, [5]), (4, [6]), (5, [7, 8]), (7, [9])]
        moves = [cards[o].animate.move_to([sx[pos], 0.6, 0]) for pos, o in enumerate(ORDER)]
        brs, blabs = VGroup(), VGroup()
        for e, ps in groups:
            a, b = sx[ps[0]] - 0.52, sx[ps[-1]] + 0.52
            brs.add(Line([a, 0.12, 0], [b, 0.12, 0], color=OC, stroke_width=4))
            blabs.add(M(f"E{e + 1}", 24, OC).move_to([(a + b) / 2, -0.2, 0]))
        o1 = M("order = argsort = [2,6,8, 0,4, 3, 5, 7,9, 1]", 26, INK).move_to([0, -0.95, 0])
        self.sayq("展平成 10 个槽位，按专家编号 argsort，同一专家的排成一段。",
                  ([LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in cards], lag_ratio=0.06), FadeIn(fl)], 1.2),
                  ([FadeOut(fl), *moves], 1.4), ([Create(brs), FadeIn(blabs), FadeIn(o1)], 0.7), extra=0.6)
        o2 = M("tok = order // 2 = [1,3,4, 0,2, 1, 2, 3,4, 0]", 26, INK).move_to([0, -1.55, 0])
        o3 = M("xs = x[tok]：[10, 6]", 26, QC).move_to([0, -2.15, 0])
        self.say("order // 2 就是 token 编号：xs = x[tok]，形状 [10, 6]。", FadeIn(o2), FadeIn(o3), extra=0.8)
        gl = VGroup(*[T(f"[{len(ps)}, 6]", 24, INK).move_to([blabs[i].get_x(), 0.55, 0]) for i, (e, ps) in enumerate(groups)])
        sk = T("E1、E7 没有槽位：直接跳过", 26, INK).move_to([0, 2.3, 0])
        self.say("每个专家对自己那一段做一次矩阵乘，专家 1、7 直接跳过。",
                 FadeOut(cards), FadeOut(o1), FadeOut(o2), FadeOut(o3), FadeIn(gl), FadeIn(sk), run_time=1.0)
        self.wipe()

        # combine picture: out [10, d] -> index_add_ -> y [5, d]
        oy = [2.45 - 0.42 * i for i in range(10)]
        ty = [2.05 - 0.62 * i for i in range(5)]
        ocells = VGroup(*[box(2.1, 0.34, QC, fill_opacity=0.2, label=f"{TOK[TOKI[p]]} · E{FLAT[ORDER[p]] + 1} × w", size=22)
                          .move_to([-3.6, oy[p], 0]) for p in range(10)])
        ycells = VGroup(*[box(1.6, 0.48, OC, fill_opacity=0.2, label=f"y[{TOK[t]}]", size=24).move_to([2.6, ty[t], 0]) for t in range(5)])
        ol = T("out  [10, 6]", 24, QC).move_to([-3.6, -1.85, 0])
        yl = T("y  [5, 6]", 24, OC).move_to([2.6, -1.25, 0])
        lines = VGroup()
        for p in range(10):
            t = TOKI[p]
            lines.add(Line(ocells[p].get_right(), ycells[t].get_left(), color=(OC if t == 1 else LINE),
                           stroke_width=(4 if t == 1 else 2)))
        fx = M("index_add_(0, tok, out)", 26, INK).move_to([2.6, -1.85, 0])
        self.say("输出乘上门控值，再用 index_add_ 加回原 token 那一行。",
                 FadeIn(ocells), FadeIn(ycells), FadeIn(ol), FadeIn(yl), Create(lines), FadeIn(fx), run_time=1.6)
        warn = VGroup(T("直接赋值", 26, RED), T("会互相覆盖", 26, RED)).arrange(DOWN, buff=0.15).move_to([5.1, 1.43, 0])
        self.sayq("「猫」的两份输出要累加，直接赋值会互相覆盖。",
                  ([FadeIn(warn)], 0.6), ([Indicate(ycells[1], color=OC)], 0.8), extra=0.4)
        self.wipe()

        xs6 = [-3.0 + 1.3 * i for i in range(6)]
        r1 = cellrow([f3(v) for v in FFN2], xs6, 2.2, w=1.24)
        r2 = cellrow([f3(v) for v in FFN4], xs6, 1.35, w=1.24)
        r3_ = cellrow([f3(v) for v in Y_CAT], xs6, 0.3, w=1.24, fill=heat(OC, 0.45))
        l1 = T("FFN₂(x)", 24, QC).move_to([-4.7, 2.2, 0])
        l2 = T("FFN₄(x)", 24, QC).move_to([-4.7, 1.35, 0])
        l3 = T("y（猫）", 24, OC).move_to([-4.7, 0.3, 0])
        w1 = M("× 0.747", 26, OC).move_to([5.0, 2.2, 0])
        w2 = M("× 0.253", 26, OC).move_to([5.0, 1.35, 0])
        bar = Line([xs6[0] - 0.55, 0.8, 0], [xs6[-1] + 0.55, 0.8, 0], color=XC, stroke_width=2)
        ck = M("0.747 × 0.386 + 0.253 × 0.665 = 0.457", 26, INK).move_to([0, -0.5, 0])
        self.sayq("「猫」= 0.747 × FFN₂ + 0.253 × FFN₄，每一维都能验算。",
                  ([FadeIn(l1), FadeIn(r1), FadeIn(w1), FadeIn(l2), FadeIn(r2), FadeIn(w2)], 1.0),
                  ([Create(bar), FadeIn(l3), *[TransformFromCopy(VGroup(r1[i], r2[i]), r3_[i]) for i in range(6)]], 1.0),
                  ([FadeIn(ck)], 0.5), ([Indicate(r3_[1], color=OC)], 0.6), extra=1.0)
        hf = T("h = u + FFNₛ(u) + Σᵢ gᵢ · FFNᵢ(u)", 30, INK).move_to([0, -1.25, 0])
        self.say("再加上共享专家和残差，就是这一层的输出 h。", FadeIn(hf, shift=UP * 0.2))
        self.say("面试手撕：展平、argsort、按段算、乘门控、index_add_。",
                 FadeIn(callout("面试", "展平 → argsort → 按段算 → 乘门控 → index_add_"), shift=UP * 0.2))

    # ------------------------------------------------------------------ 4
    def sec_imbalance(self):
        self.section("负载不均衡：富者愈富，超容量就丢", "4")
        bx = [-6.0 + 0.95 * i for i in range(8)]
        base, unit = -1.05, 0.068

        def frame():
            axis = Line([-6.45, base, 0], [1.0, base, 0], color=LINE, stroke_width=2)
            xl = VGroup(*[M(f"E{i + 1}", 22, XC).move_to([x, base - 0.3, 0]) for i, x in enumerate(bx)])
            return axis, xl

        def bars(vals, hot=True):
            g, v = VGroup(), VGroup()
            for c, x in zip(vals, bx):
                h = max(c * unit, 0.03)
                col = (RED if c >= 32 else (OC if c > 16 else QC)) if hot else QC
                b = Rectangle(width=0.62, height=h, stroke_width=0, fill_color=col, fill_opacity=0.85).move_to([x, base + h / 2, 0])
                g.add(b)
                v.add(M(str(c), 22, INK).next_to(b, UP, buff=0.08))
            return g, v

        axis, xl = frame()
        meanl = DashedLine([-6.45, base + 16 * unit, 0], [1.0, base + 16 * unit, 0], color=VC, stroke_width=2)
        meant = T("平均 16", 22, VC).move_to([0.55, base + 16 * unit + 0.45, 0])
        b0, v0 = bars(C0)
        ttl = T("64 个 token × top-2 = 128 个槽位", 26, INK).move_to([3.85, 2.55, 0])
        hot = VGroup(T("专家 2：42 个 = 2.6 × 平均", 26, RED), T("专家 7：只有 3 个", 26, QC)).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        hot.move_to([3.85, 1.6, 0])
        self.sayq("64 个 token、128 个槽位，平均每个专家 16 个；专家 2 却拿了 42 个。",
                  ([Create(axis), FadeIn(xl), FadeIn(ttl), LaggedStart(*[GrowFromEdge(b, DOWN) for b in b0], lag_ratio=0.08),
                    FadeIn(v0), Create(meanl), FadeIn(meant)], 1.5),
                  ([FadeIn(hot)], 0.5), ([Indicate(b0[1], color=RED)], 0.8))
        f1 = T("所有 token 都含公共方向 μ：", 26, INK)
        f2_ = T("zᵢ = μ·eᵢ + （各自的部分）·eᵢ", 26, OC)
        fg = VGroup(f1, f2_).arrange(DOWN, buff=0.25, aligned_edge=LEFT).move_to([3.85, 0.35, 0])
        self.say("原因一：token 共有一个方向 μ，每个 logit 里都含 μ·eᵢ。", FadeIn(fg, shift=UP * 0.2))
        mrow = VGroup(*[M(s, 22, (RED if i == 1 else (OC if i == 2 else INK))).move_to([x, -1.8, 0]) for i, (s, x) in enumerate(zip(MUE2, bx))])
        mlab = T("← μ·eᵢ", 24, INK).move_to([1.85, -1.8, 0])
        self.say("μ·eᵢ 对谁都一样：专家 2 最大、专家 3 第二，正是最忙的两个。",
                 FadeIn(mrow), FadeIn(mlab), extra=0.8)
        b1, v1 = bars(CN)
        nt = T("减掉 μ 再路由：最多 21，最少 11", 26, VC).move_to([3.85, -0.95, 0])
        self.say("把 μ 减掉再路由，负载就变成 11 到 21。",
                 Transform(b0, b1), Transform(v0, v1), FadeIn(nt), FadeOut(mrow), FadeOut(mlab), run_time=1.4)
        self.wipe()

        cyc = VGroup(box(4.6, 0.75, OC, label="某个专家多分到一些 token", size=26),
                     box(4.6, 0.75, OC, label="它的梯度多、训练得更好", size=26),
                     box(4.6, 0.75, OC, label="路由器更愿意选它", size=26)).arrange(DOWN, buff=0.55).move_to([-1.4, 0.55, 0])
        carr = VGroup(arrow(cyc[0].get_bottom(), cyc[1].get_top(), color=OC), arrow(cyc[1].get_bottom(), cyc[2].get_top(), color=OC),
                      CurvedArrow(cyc[2].get_right() + RIGHT * 0.1, cyc[0].get_right() + RIGHT * 0.1, angle=TAU / 3.2, color=OC, stroke_width=3))
        side = T("任务 loss 不管忙闲", 26, RED).move_to([4.5, 0.55, 0])
        self.say("原因二：多分到 token → 训得更好 → 更常被选，富者愈富。",
                 LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in cyc], lag_ratio=0.3), Create(carr), FadeIn(side), run_time=1.8)
        self.wipe()

        axis2, xl2 = frame()
        b2, v2 = bars(C0, hot=False)
        cf = VGroup(T("容量 = ⌈CF × T·K / N⌉", 28, INK), M("= 1.0 × 128 / 8 = 16", 26, VC)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        cf.move_to([3.85, 2.2, 0])
        capl = DashedLine([-6.45, base + 16 * unit, 0], [1.0, base + 16 * unit, 0], color=VC, stroke_width=3)
        capt = T("容量 16", 22, VC).move_to([0.55, base + 16 * unit + 0.27, 0])
        self.say("代价：buffer 预先定好，容量 = CF × T·K / N，CF = 1 时是 16。",
                 Create(axis2), FadeIn(xl2), FadeIn(b2), FadeIn(v2), FadeIn(cf), Create(capl), FadeIn(capt), run_time=1.4)
        over = VGroup()
        for c, x in zip(C0, bx):
            if c > 16:
                h = (c - 16) * unit
                over.add(Rectangle(width=0.62, height=h, stroke_width=0, fill_color=RED, fill_opacity=0.95).move_to([x, base + 16 * unit + h / 2, 0]))
        dl = VGroup(M("丢弃 = 26 + 7 + 1 = 34", 26, RED), M("34 / 128 = 26.6%", 26, RED)).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        dl.move_to([3.85, 0.65, 0])
        self.sayq("超出的 34 个槽位被丢掉，占 26.6%，只靠残差进下一层。",
                  ([FadeIn(over), FadeIn(dl)], 1.0), ([Indicate(over, color=RED)], 0.8), extra=0.6)
        tab = VGroup()
        hdrs = VGroup(T("CF", 24, XC), T("容量", 24, XC), T("丢弃", 24, XC))
        for j, h in enumerate(hdrs):
            h.move_to([2.4 + 1.6 * j, 2.4, 0])
        tab.add(hdrs)
        for i, (c, s) in enumerate(CAPT):
            cp, dn, pc = DROPS[s]
            col = VC if dn == 0 else (RED if dn > 30 else INK)
            tab.add(VGroup(M(s, 24, INK).move_to([2.4, 1.85 - 0.55 * i, 0]), M(str(cp), 24, INK).move_to([4.0, 1.85 - 0.55 * i, 0]),
                           M(pc, 24, col).move_to([5.6, 1.85 - 0.55 * i, 0])))
        self.say("调大 CF：2.0 还丢 7.8%，要 2.625 才一个不丢。",
                 FadeOut(cf), FadeOut(dl), FadeIn(tab, lag_ratio=0.1), run_time=1.2, extra=0.8)
        wst = T("8 × 42 = 336 格，只用了 128 格", 26, RED).move_to([3.85, -0.4, 0])
        self.say("可那时 8 个 buffer 共 336 格，只用 128 格，空槽白算。", FadeIn(wst, shift=UP * 0.2))
        self.say("面试：CF 大了浪费 buffer 和通信，小了丢 token。",
                 FadeIn(callout("面试", "CF 大：buffer 和通信浪费；CF 小：丢 token"), shift=UP * 0.2))

    # ------------------------------------------------------------------ 5
    def sec_aux(self):
        self.section("辅助均衡损失：Σ fᵢ · Pᵢ 从哪来", "5")
        cx = [-3.2 + 1.2 * i for i in range(8)]
        hdr = VGroup(*[M(f"E{i + 1}", 22, XC).move_to([x, 2.8, 0]) for i, x in enumerate(cx)])
        r_c = cellrow([str(c) for c in C0], cx, 2.25, w=1.1, fills=[heat(RED, c, 0, 42) for c in C0])
        r_f = cellrow(FI_S, cx, 1.65, w=1.1)
        r_p = cellrow(PI_S, cx, 1.05, w=1.1)
        r_fp = cellrow(FP_S, cx, 0.45, w=1.1, fills=[heat(OC, v, 0, 0.82) for v in FP])
        labs = VGroup(rlab("槽位数", 2.25), rlab("fᵢ", 1.65), rlab("Pᵢ", 1.05), rlab("fᵢ · Pᵢ", 0.45))
        fdef = T("fᵢ = 槽位数 × N / (K·T) = 槽位数 / 16，完全均衡时每个都是 1", 26, INK).move_to([0, -0.45, 0])
        fnot = T("fᵢ 来自 top-k 计数：分段常数，没有梯度", 26, RED).move_to([0, -1.1, 0])
        self.sayq("fᵢ = 槽位数 × N/(K·T)，均衡时都是 1；但它是计数，没有梯度。",
                  ([FadeIn(hdr), FadeIn(labs[0]), FadeIn(r_c), FadeIn(fdef)], 1.0),
                  ([FadeIn(labs[1]), *[TransformFromCopy(a, b) for a, b in zip(r_c, r_f)]], 1.0),
                  ([FadeIn(fnot)], 0.5), extra=0.8)
        pyes = T("Pᵢ = 路由器给专家 i 的平均 softmax 概率：可导", 26, VC).move_to([0, -1.75, 0])
        self.say("Pᵢ 是平均 softmax 概率，可导：专家 2 是 0.312。",
                 FadeIn(labs[2]), FadeIn(r_p), FadeIn(pyes), run_time=1.0)
        form = M("L_bal = Σ fᵢ · Pᵢ", 32, OC).move_to([0, -0.75, 0])
        fsub = T("反向时 fᵢ 只当常数权重，梯度走 Pᵢ", 26, INK).move_to([0, -1.5, 0])
        self.say("L = Σ fᵢ·Pᵢ：fᵢ 当常数权重，梯度只走 Pᵢ。",
                 FadeOut(fdef), FadeOut(fnot), FadeOut(pyes), FadeIn(form), FadeIn(fsub))
        res = M("2.625 × 0.312 = 0.819     Σ = 1.427", 28, OC).move_to([0, -0.5, 0])
        self.say("专家 2 这一项 2.625 × 0.312 = 0.819，8 项合计约 1.43。",
                 FadeOut(form), FadeOut(fsub), FadeIn(labs[3]),
                 LaggedStart(*[FadeIn(c) for c in r_fp], lag_ratio=0.06), FadeIn(res), run_time=1.4)
        nl = NumberLine(x_range=[1, 4, 1], length=9.0, color=XC, include_numbers=False).move_to([0.3, -1.45, 0])
        ticks = VGroup(*[M(str(v), 20, XC).next_to(nl.n2p(v), DOWN, buff=0.18) for v in (1, 2, 3, 4)])
        marks = VGroup()
        for v, lab, col, where in [(1.0, "完全均衡", VC, "down"), (LBAL_N, "去掉 μ：1.03", QC, "upl"),
                                   (LBAL, "这批：1.43", OC, "upr"), (4.0, "挤进 2 个：4", RED, "upl")]:
            d = Dot(nl.n2p(v), radius=0.1, color=col)
            t = T(lab, 22, col)
            if where == "down":
                t.next_to(d, DOWN, buff=0.55).shift(LEFT * 0.55)
            elif where == "upl":
                t.next_to(d, UP, buff=0.18).shift(LEFT * 0.6)
            else:
                t.next_to(d, UP, buff=0.18).shift(RIGHT * 0.6)
            marks.add(VGroup(d, t))
        self.say("完全均衡是 1，挤进 2 个专家是 4 = N/K，去掉 μ 那批是 1.03。",
                 FadeOut(res), Create(nl), FadeIn(ticks), LaggedStart(*[FadeIn(m) for m in marks], lag_ratio=0.25), run_time=1.6, extra=0.8)
        self.wipe()

        g1 = M("∂L/∂zᵢ = sᵢ · (fᵢ − Σⱼ fⱼ sⱼ) / T", 32, OC).move_to([0, 2.5, 0])
        g2 = T("括号 = 专家 i 的负载 − 这个 token 眼里的平均负载", 26, INK).move_to([0, 1.85, 0])
        self.say("对 logit 求导，看梯度往哪推：∂L/∂zᵢ = sᵢ(fᵢ − Σⱼ fⱼsⱼ)/T。", FadeIn(g1, shift=DOWN * 0.2), extra=0.6)
        cx = [-3.4 + 1.25 * i for i in range(8)]
        hdr2 = VGroup(*[M(f"E{i + 1}", 22, XC).move_to([x, 1.2, 0]) for i, x in enumerate(cx)])
        rs = cellrow([f3(v) for v in S_CAT_SM], cx, 0.65, w=1.2, fills=[heat(SC, v, 0, 0.5) for v in S_CAT_SM])
        rf = cellrow(FI_S, cx, 0.05, w=1.2)
        rb = cellrow(BR_S, cx, -0.55, w=1.2, fills=[heat(RED, 0.9) if v > 0 else heat(VC, 0.55) for v in BR_CAT])
        l2 = VGroup(rlab("s（猫）", 0.65), rlab("fᵢ", 0.05), rlab("fᵢ − 1.777", -0.55))
        avg = M("Σⱼ fⱼ sⱼ = 0.500×0.033 + 2.625×0.484 + … = 1.777", 26, INK).move_to([0, -1.3, 0])
        self.say("括号 = 专家负载 − 这个 token 眼里的平均负载，猫是 1.777。",
                 FadeIn(g2), FadeIn(hdr2), FadeIn(l2[:2]), FadeIn(rs), FadeIn(rf), FadeIn(avg), run_time=1.2, extra=0.8)
        up = T("正 → 被压低", 24, RED).next_to(rb[1], DOWN, buff=0.15)
        dn = T("负 → 被抬高", 24, VC).next_to(rb[5], DOWN, buff=0.15)
        self.sayq("专家 2 的 2.625 大于 1.777，梯度为正、被压低；其余 7 个被抬高。",
                  ([FadeIn(l2[2]), FadeOut(avg), LaggedStart(*[FadeIn(c) for c in rb], lag_ratio=0.06)], 1.2),
                  ([FadeIn(up), FadeIn(dn)], 0.5), ([Indicate(rb[1], color=RED)], 0.7))
        self.wipe()

        cmp_ = VGroup(
            VGroup(M("Σ fᵢ²  ", 30, RED), T("fᵢ 是计数，没有梯度，推不动路由器", 26, INK)),
            VGroup(M("Σ Pᵢ²  ", 30, RED), T("概率平均了，argmax 仍可能扎堆", 26, INK)),
            VGroup(M("Σ fᵢ·Pᵢ", 30, VC), T("fᵢ 指方向（谁过载），Pᵢ 传梯度", 26, INK)))
        for g in cmp_:
            g.arrange(RIGHT, buff=0.6)
        cmp_.arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to([0, 1.5, 0])
        self.say("Σfᵢ² 没有梯度；只压 ΣPᵢ²，argmax 仍可能扎堆。",
                 LaggedStart(*[FadeIn(g, shift=RIGHT * 0.2) for g in cmp_], lag_ratio=0.3), run_time=1.5, extra=1.0)
        z1 = M("z-loss = 平均 (log Σⱼ exp zⱼ)²", 28, PURPLE).move_to([0, -0.15, 0])
        z2 = M("猫：log 21.862 = 3.0847，平方 = 9.515，系数 0.001", 26, INK).move_to([0, -0.8, 0])
        self.say("z-loss 另管数值稳定：惩罚 logsumexp 的平方。", FadeIn(z1, shift=UP * 0.2), FadeIn(z2), extra=0.8)
        self.say("面试：fᵢ 不可导给方向，Pᵢ 可导传梯度。",
                 FadeIn(callout("面试", "fᵢ（不可导）给方向，Pᵢ（可导）传梯度"), shift=UP * 0.2))

    # ------------------------------------------------------------------ 6
    def sec_dsmoe(self):
        self.section("DeepSeekMoE：细粒度切分 + 共享专家", "6")
        coarse = VGroup(*[Rectangle(width=0.5, height=0.9, stroke_width=0, fill_color=(OC if i in (3, 11) else QC),
                                    fill_opacity=(0.9 if i in (3, 11) else 0.3)) for i in range(16)]).arrange(RIGHT, buff=0.1)
        coarse.move_to([0.6, 1.65, 0])
        ct = T("16 个专家选 2 个：C(16, 2) = 120 种组合", 26, INK).move_to([0.6, 2.55, 0])
        self.say("16 个专家选 2 个，只有 C(16,2) = 120 种组合。", FadeIn(ct), FadeIn(coarse))
        litf = {12, 13, 14, 15, 44, 45, 46, 47}
        fine = VGroup(*[Rectangle(width=0.1, height=0.9, stroke_width=0, fill_color=(OC if i in litf else QC),
                                  fill_opacity=(0.9 if i in litf else 0.3)) for i in range(64)]).arrange(RIGHT, buff=0.05)
        fine.move_to([0.6, -0.2, 0])
        ft = T("每个切成 4 份：64 选 8，参数和算力都不变", 26, INK).move_to([0.6, 0.7, 0])
        cn = M("C(64, 8) = 4,426,165,368", 30, OC).move_to([0.6, -1.25, 0])
        self.sayq("切成 4 份：64 选 8，参数算力不变，组合数变成约 44 亿。",
                  ([FadeIn(ft), TransformFromCopy(coarse, fine)], 1.5), ([FadeIn(cn, shift=UP * 0.2)], 0.6), extra=0.8)
        sh = VGroup(*[Rectangle(width=0.3, height=0.9, stroke_width=0, fill_color=VC, fill_opacity=0.95) for _ in range(2)]).arrange(RIGHT, buff=0.08)
        sh.next_to(fine, LEFT, buff=0.35)
        shl = T("共享 ×2", 24, VC).next_to(sh, DOWN, buff=0.15)
        unlit = [fine[i].animate.set_fill(QC, opacity=0.3) for i in (44, 47)]
        s16 = T("16B 模型：2 共享 + 64 路由，激活 2 + 6", 26, INK).move_to([0.6, -1.25, 0])
        s16b = T("总参 16.4B，每个 token 只用 2.8B", 28, OC).move_to([0.6, -1.85, 0])
        self.sayq("再加 2 个共享专家、路由改选 6 个：16B 模型每个 token 只用 2.8B。",
                  ([FadeIn(sh), FadeIn(shl), *unlit, FadeOut(cn), FadeIn(s16)], 1.3), ([FadeIn(s16b, shift=UP * 0.2)], 0.6), extra=0.6)
        mis = callout("误解", "专家按话题分工？统计路由看不出话题，更多跟着词和句法走")
        self.say("误解：专家按话题分工。路由统计里看不出话题，更多跟着词和句法。",
                 FadeOut(s16), FadeOut(s16b), FadeIn(mis, shift=UP * 0.2), extra=0.6)
        self.say("面试：细粒度让组合更灵活，共享专家吸收通用知识。",
                 FadeOut(mis), FadeIn(callout("面试", "细粒度 → 组合更灵活；共享专家 → 通用知识、少冗余"), shift=UP * 0.2))

    # ------------------------------------------------------------------ 7
    def sec_bias(self):
        self.section("DeepSeek-V3：不用辅助损失的 bias", "7")
        th, rows = table_rows()
        self.say("aux 的两难：α = 0.01 管不住，α = 3 均衡了，loss 却涨 22%。",
                 FadeIn(th), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows], lag_ratio=0.2), run_time=1.6, extra=1.0)
        self.say("误解：aux loss 提升效果。它只管负载，还和任务梯度抢路由器。",
                 FadeIn(callout("误解", "aux loss 让模型更好？它只管负载，α 大了反而伤效果"), shift=UP * 0.2))
        self.wipe()

        vx = [-5.75 + 0.95 * i for i in range(8)]
        vb, vs = -1.15, 0.052
        vaxis = Line([-6.2, vb, 0], [1.2, vb, 0], color=LINE, stroke_width=2)
        vmean = DashedLine([-6.2, vb + 16 * vs, 0], [1.2, vb + 16 * vs, 0], color=VC, stroke_width=2)
        vlab = VGroup(*[M(f"E{i + 1}", 22, XC).move_to([x, vb - 0.28, 0]) for i, x in enumerate(vx)])
        blab = T("b", 24, OC).move_to([-6.45, -1.9, 0])

        def vbars(r):
            g, v, bb = VGroup(), VGroup(), VGroup()
            for c, b, x in zip(LH[r], BH[r], vx):
                h = c * vs
                col = RED if c >= 24 else (QC if c >= 12 else CYAN)
                rect = Rectangle(width=0.58, height=h, stroke_width=0, fill_color=col, fill_opacity=0.85).move_to([x, vb + h / 2, 0])
                g.add(rect)
                v.add(M(str(c), 22, INK).next_to(rect, UP, buff=0.06))
                bs = "0" if abs(b) < 1e-9 else sg(b, 2)
                bb.add(T(bs, 22, OC).move_to([x, -1.9, 0]))
            return g, v, bb

        def rlabel(r):
            return T(f"第 {r} 轮", 26, INK).move_to([-2.45, 2.0, 0])

        f1 = T("选谁：TopK(sᵢ + bᵢ)", 28, OC)
        f2_ = T("权重：sᵢ / Σ 选中 sⱼ（不含 b）", 26, VC)
        fg = VGroup(f1, f2_).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([3.85, 2.3, 0])
        self.say("V3 给每个专家一个 bias：选谁看 s + b，权重仍用 s。", FadeIn(fg, shift=DOWN * 0.2))
        rule = VGroup(T("每步结束后看负载：", 26, INK), M("b ← b + γ·sign(16 − load)", 24, OC),
                      T("不进 loss，不求梯度", 26, RED)).arrange(DOWN, buff=0.25, aligned_edge=LEFT).move_to([3.85, 0.35, 0])
        self.say("b 不进 loss、不求梯度：每步结束，过载减 γ，欠载加 γ。", FadeIn(rule, shift=UP * 0.2))
        g0, n0, bb0 = vbars(0)
        rnd = rlabel(0)
        g1_, n1_, bb1 = vbars(1)
        self.sayq("回到这 64 个 token，第 1 轮：过载的 b 减 0.01，欠载的加 0.01。",
                  ([Create(vaxis), Create(vmean), FadeIn(vlab), FadeIn(blab), FadeIn(g0), FadeIn(n0), FadeIn(bb0), FadeIn(rnd)], 1.0),
                  ([Transform(bb0, bb1), Transform(rnd, rlabel(1))], 0.8), extra=0.6)
        self.say("新的 bias 下，专家 2 少收一个：42 → 41。", Transform(g0, g1_), Transform(n0, n1_), run_time=0.8)
        phases = []
        for r in [5, 10, 20, 30]:
            g1, n1, bb1 = vbars(r)
            phases.append(([Transform(g0, g1), Transform(n0, n1), Transform(bb0, bb1), Transform(rnd, rlabel(r))], 0.8))
        self.sayq("迭代 30 轮，负载收在 14 到 17；专家 2 的 b 到了 −0.22。", *phases, extra=0.8)
        ex = VGroup(
            T("「小」的分数 s + b：", 26, INK),
            VGroup(M("E3: 0.686 − 0.07 = 0.616", 22, RED), T("出局", 22, RED)).arrange(RIGHT, buff=0.2),
            VGroup(M("E8: 0.685 + 0.03 = 0.715", 22, INK), T("保留", 22, INK)).arrange(RIGHT, buff=0.2),
            VGroup(M("E1: 0.661 + 0.13 = 0.791", 22, VC), T("入选", 22, VC)).arrange(RIGHT, buff=0.2),
        ).arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to([4.0, 0.45, 0])
        self.say("看「小」：专家 3 加上 b 后掉出前二，专家 1 入选。",
                 FadeOut(rule), FadeIn(ex, lag_ratio=0.15), run_time=1.4, extra=1.2)
        wr = VGroup(T("权重只用原始 s：", 24, OC), M("0.661 + 0.685 = 1.346", 22, OC), M("0.661 / 1.346 = 0.491", 22, OC),
                    M("0.685 / 1.346 = 0.509", 22, OC)).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        wr.shift(RIGHT * (1.7 - wr.get_left()[0]) + UP * (-0.6 - wr.get_top()[1]))
        assert wr.get_right()[0] < 6.5 and wr.get_bottom()[1] > -2.5 and wr.get_top()[1] < ex.get_bottom()[1] - 0.1
        self.say("权重仍只用原始 s：0.491 / 0.509，b 不进去。", FadeIn(wr, shift=UP * 0.2), extra=1.0)
        self.wipe()
        th2, rws = table_rows(extra=True)
        v3t = T("V3：γ = 0.001，最后 500B token 设为 0；另留 α = 0.0001 的序列级损失", 24, INK).move_to([0, -0.85, 0])
        self.say("玩具实验：bias 把最忙压到 1.09 倍，loss 不变；V3 用 γ = 0.001。",
                 FadeIn(th2), FadeIn(rws[:4]), FadeIn(rws[4], shift=RIGHT * 0.2), FadeIn(v3t), run_time=1.2, extra=0.8)
        self.say("面试：bias 只改选谁，不进权重、不产生梯度。",
                 FadeIn(callout("面试", "bias 只改「选谁」：不进权重、不进 loss、没有梯度"), shift=UP * 0.2))

    # ------------------------------------------------------------------ 8
    def sec_ep(self):
        self.section("专家并行与 all-to-all", "8")
        ys = [2.45 - 0.5 * i for i in range(8)]
        unit = 0.115
        cs = -4.0
        xmax = cs + 42 * unit
        lanes, d1s, d2s, comps, waits = VGroup(), VGroup(), VGroup(), VGroup(), VGroup()
        for i, y in enumerate(ys):
            lanes.add(M(f"GPU{i + 1}·E{i + 1}", 22, XC).move_to([-5.75, y, 0]))
            d1s.add(Rectangle(width=0.7, height=0.36, stroke_width=0, fill_color=CYAN, fill_opacity=0.55).move_to([-4.45, y, 0]))
        hd = VGroup(T("dispatch", 22, CYAN).move_to([-4.45, 2.85, 0]), T("中间：各卡算自己的专家（条长 = 收到的槽位数）", 22, INK).move_to([cs, -1.65, 0], aligned_edge=LEFT),
                    T("combine", 22, CYAN).move_to([xmax + 0.5, 2.85, 0]))
        rp2 = VGroup(T("all-to-all：", 26, CYAN), T("把槽位的隐藏向量", 26, INK),
                     T("发到专家所在的卡", 26, INK)).arrange(DOWN, buff=0.15, aligned_edge=LEFT).move_to([4.3, 1.6, 0])
        self.sayq("专家并行：专家分到各张卡，dispatch 用 all-to-all 发出隐藏向量。",
                  ([FadeIn(lanes)], 0.6),
                  ([FadeIn(hd[0]), LaggedStart(*[GrowFromEdge(d, LEFT) for d in d1s], lag_ratio=0.05), FadeIn(rp2)], 1.1))
        rp3 = VGroup(T("发的是激活，不是权重", 26, OC), M("8×7168×2 = 114,688 B", 24, INK),
                     T("每个 token、每层、BF16", 24, INK)).arrange(DOWN, buff=0.15, aligned_edge=LEFT).move_to([4.3, -0.2, 0])
        self.say("发的是激活，不是权重：每个 token 每层 114,688 字节。", FadeIn(rp3, shift=UP * 0.2), extra=1.0)
        for i, (y, c) in enumerate(zip(ys, C0)):
            w = c * unit
            comps.add(Rectangle(width=w, height=0.36, stroke_width=0, fill_color=(RED if c == 42 else QC), fill_opacity=0.85).move_to([cs + w / 2, y, 0]))
            waits.add(Rectangle(width=max(xmax - cs - w, 0.001), height=0.36, stroke_width=0, fill_color=MUTED, fill_opacity=0.22)
                      .move_to([(cs + w + xmax) / 2, y, 0]))
            d2s.add(Rectangle(width=0.7, height=0.36, stroke_width=0, fill_color=CYAN, fill_opacity=0.55).move_to([xmax + 0.5, y, 0]))
        self.say("算完再一次 all-to-all（combine）发回，乘门控相加。",
                 FadeOut(rp2), FadeOut(rp3), FadeIn(hd[1:]),
                 LaggedStart(*[GrowFromEdge(c, LEFT) for c in comps], lag_ratio=0.05), FadeIn(d2s), run_time=1.6)
        vline = DashedLine([xmax, 2.7, 0], [xmax, ys[-1] - 0.3, 0], color=RED, stroke_width=2)
        balx = cs + 16 * unit
        bline = DashedLine([balx, 2.7, 0], [balx, ys[-1] - 0.3, 0], color=VC, stroke_width=2)
        rq = VGroup(T("一步 = 最忙的那张卡", 26, INK), M("42 / 16 ≈ 2.6 ×", 26, RED)).arrange(DOWN, buff=0.25, aligned_edge=LEFT).move_to([4.5, 1.0, 0])
        self.say("一步要等最忙的卡：42 比 16，慢到 2.6 倍。",
                 FadeIn(waits), Create(vline), Create(bline), FadeIn(rq), run_time=1.2, extra=0.8)
        comps2, waits2 = VGroup(), VGroup()
        xmax2 = cs + 17 * unit
        for y, c in zip(ys, LH[30]):
            w = c * unit
            comps2.add(Rectangle(width=w, height=0.36, stroke_width=0, fill_color=QC, fill_opacity=0.85).move_to([cs + w / 2, y, 0]))
            waits2.add(Rectangle(width=max(xmax2 - cs - w, 0.001), height=0.36, stroke_width=0, fill_color=MUTED, fill_opacity=0.22)
                       .move_to([(cs + w + xmax2) / 2, y, 0]))
        d2b = VGroup(*[Rectangle(width=0.7, height=0.36, stroke_width=0, fill_color=CYAN, fill_opacity=0.55).move_to([xmax2 + 0.5, y, 0]) for y in ys])
        vline2 = DashedLine([xmax2, 2.7, 0], [xmax2, ys[-1] - 0.3, 0], color=VC, stroke_width=2)
        rq2 = VGroup(T("bias 均衡 30 轮后", 26, VC), M("17 / 16 ≈ 1.06 ×", 26, VC)).arrange(DOWN, buff=0.25, aligned_edge=LEFT).move_to([4.5, -0.6, 0])
        self.say("bias 均衡后最忙的卡只收 17 个：只慢 1.06 倍。",
                 Transform(comps, comps2), Transform(waits, waits2), Transform(d2s, d2b), Transform(vline, vline2),
                 FadeOut(bline), hd[2].animate.move_to([xmax2 + 0.5, 2.85, 0]), FadeIn(rq2), run_time=1.4)
        self.wipe()

        nd = VGroup(T("V3：每个 token 最多发往 4 个节点", 28, INK),
                    T("跨节点走 InfiniBand，比节点内 NVLink 慢得多", 26, INK),
                    T("256 选 8：平均跨 5.27 个节点 → 最多 4 个", 26, OC),
                    T("选中专家的亲和度之和只少 0.6%", 26, VC)).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to([0, 1.4, 0])
        self.say("V3 还限制每个 token 最多去 4 个节点，少走慢的跨节点链路。",
                 LaggedStart(*[FadeIn(n, shift=RIGHT * 0.2) for n in nd], lag_ratio=0.25), run_time=1.6, extra=1.2)
        self.wipe()
        mw = 10.0 / 700
        mb1 = Rectangle(width=671 * mw, height=0.6, stroke_width=0, fill_color=RED, fill_opacity=0.85).move_to([-5.6 + 671 * mw / 2, 1.6, 0])
        mb2 = Rectangle(width=640 * mw, height=0.6, stroke_width=0, fill_color=VC, fill_opacity=0.85).move_to([-5.6 + 640 * mw / 2, 0.45, 0])
        mb3 = Rectangle(width=37.6 * mw, height=0.6, stroke_width=0, fill_color=OC, fill_opacity=0.85).move_to([-5.6 + 37.6 * mw / 2, -0.7, 0])
        ml1 = T("671B 权重，FP8：671 GB", 26, INK).move_to([-5.6, 2.2, 0], aligned_edge=LEFT)
        ml2 = T("8 张 80 GB 的卡：640 GB", 26, INK).move_to([-5.6, 1.05, 0], aligned_edge=LEFT)
        ml3 = T("每 token 真正参与计算的只有 37.6B", 26, OC).move_to([-4.85, -0.7, 0], aligned_edge=LEFT)
        self.say("误解：MoE 省显存。FP8 的 671B 要 671 GB，8 张 80 GB 都装不下。",
                 FadeIn(ml1), GrowFromEdge(mb1, LEFT), FadeIn(ml2), GrowFromEdge(mb2, LEFT), FadeIn(mb3), FadeIn(ml3),
                 FadeIn(callout("误解", "MoE 省显存？省的是算力，显存按总参数算"), shift=UP * 0.2), run_time=1.6, extra=0.8)
        self.wipe()
        self.say("面试：前向两次 all-to-all，负载均衡就是计算和通信的均衡。",
                 FadeIn(callout("面试", "前向 2 次 all-to-all、反向 2 次；均衡 = 计算和通信都均衡", y=0.3), shift=UP * 0.2))
