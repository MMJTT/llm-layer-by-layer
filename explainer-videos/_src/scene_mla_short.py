import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np

# ---------------------------------------------------------------- toy MLA (d=8, 2 heads, d_h=4, d_c=3, 4 tokens)
_r = np.random.default_rng(20261130)
D, NH, DH, DC = 8, 2, 4, 3
H = _r.normal(0, 1, (4, D))                 # hidden states of 4 tokens
W_DKV = _r.normal(0, 0.5, (D, DC))
W_UK = _r.normal(0, 0.7, (DC, NH * DH))
W_UV = _r.normal(0, 0.7, (DC, NH * DH))
W_Q = _r.normal(0, 0.5, (D, NH * DH))
C = H @ W_DKV                               # latent c_KV, 4 x 3   (cached)
K = C @ W_UK                                # expanded per-head keys, 4 x 8
V = C @ W_UV
T_POS = 3                                   # the query is the newest token
Q1 = (H[T_POS] @ W_Q)[:DH]                  # head-1 query, 4 numbers
WUK1 = W_UK[:, :DH]                         # 3 x 4  (k = c @ WUK1)
J = 1                                       # the key we score against
S_NAIVE = float(Q1 @ K[J, :DH])
QT = WUK1 @ Q1                              # absorbed query, 3 numbers
S_ABS = float(QT @ C[J])
assert abs(S_NAIVE - S_ABS) < 1e-9
assert np.linalg.matrix_rank(K) == 3        # 4 tokens x 8 dims, but rank = d_c
assert np.abs(np.r_[H.ravel(), C.ravel(), K.ravel(), V.ravel()]).max() < 10


def rope(x, pos):
    """toy RoPE on 4 dims: pairs (0,1),(2,3), theta = 10000^(-2i/4)."""
    out = x.copy()
    for i in range(DH // 2):
        th = pos * 10000 ** (-2 * i / DH)
        a, b = x[2 * i], x[2 * i + 1]
        out[2 * i], out[2 * i + 1] = a * np.cos(th) - b * np.sin(th), a * np.sin(th) + b * np.cos(th)
    return out


def rot_mat(pos):
    return np.stack([rope(e, pos) for e in np.eye(DH)], axis=1)   # R @ x == rope(x, pos)


# with RoPE: score_j = (R_t q)^T (R_j W_UK c_j) = q^T R_(j-t) W_UK c_j  ->  absorbed query depends on j
QT_J = [WUK1 @ rot_mat(j - T_POS).T @ Q1 for j in range(4)]
for j in range(4):
    s_rope = rope(Q1, T_POS) @ rope(K[j, :DH], j)
    assert abs(s_rope - QT_J[j] @ C[j]) < 1e-9
assert np.allclose(QT_J[T_POS], QT)

# ---------------------------------------------------------------- real numbers (DeepSeek-V3, notebook)
NH_R, DH_R, DC_R, DR_R, LAYERS = 128, 128, 512, 64, 61
ELEM = {"MHA": 2 * NH_R * DH_R, "GQA-8": 2 * 8 * DH_R, "GQA-2": 2 * 2 * DH_R, "MLA": DC_R + DR_R, "MQA": 2 * DH_R}
assert ELEM == {"MHA": 32768, "GQA-8": 2048, "GQA-2": 512, "MLA": 576, "MQA": 256}
RATIO = ELEM["MHA"] / ELEM["MLA"]            # 56.9
assert f"{RATIO:.1f}" == "56.9" and ELEM["MLA"] / 256 == 2.25
GiB = 1024 ** 3
CTX = 128 * 1024
MEM = {k: v * 2 * LAYERS * CTX / GiB for k, v in ELEM.items()}
assert round(MEM["MHA"]) == 488 and f"{MEM['MLA']:.1f}" == "8.6" and f"{MEM['GQA-8']:.1f}" == "30.5"
EXPANDED = NH_R * (DH_R + DR_R) + NH_R * DH_R   # cache rotated per-head K plus V
assert EXPANDED == 40960
# decode FLOPs per layer at context 32768 (notebook formula)
def _decode_flops(t, n_h=128, d_h=128, d_c=512, d_hR=64):
    naive = t * 2 * d_c * 2 * n_h * d_h + t * (2 * n_h * (d_h + d_hR) + 2 * n_h * d_h)
    absorbed = 2 * n_h * d_h * d_c * 2 + t * (2 * n_h * (d_c + d_hR) + 2 * n_h * d_c)
    return naive, absorbed
NAIVE_GF, ABS_GF = [x / 1e9 for x in _decode_flops(32768)]
assert f"{NAIVE_GF:.0f}" == "1102" and f"{ABS_GF:.1f}" == "9.2" and round(NAIVE_GF / ABS_GF) == 120

CW, CH, GP = 0.66, 0.36, 0.05


def tint(c, t):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), t)


def vcol(vals, x, y, color, t=0.35, w=CW, h=CH):
    """column vector centred at (x, y)."""
    g = VGroup(*[cell(float(v), w, h, fill=tint(color, t), stroke=color, size=18) for v in vals])
    g.arrange(DOWN, buff=GP).move_to([x, y, 0])
    return g


def vrow(vals, x_left, y, color, t=0.35, w=CW, h=CH):
    g = VGroup(*[cell(float(v), w, h, fill=tint(color, t), stroke=color, size=18) for v in vals])
    g.arrange(RIGHT, buff=GP)
    g.move_to([x_left + g.width / 2, y, 0])
    return g


def grid(mat, x, y, color, t=0.18, w=CW, h=CH):
    rows = VGroup()
    for r in mat:
        rows.add(VGroup(*[cell(float(v), w, h, fill=tint(color, t), stroke=color, size=18) for v in r]).arrange(RIGHT, buff=GP))
    rows.arrange(DOWN, buff=GP).move_to([x, y, 0])
    return rows


def mbox(label, w, h, color, size=22, fill=0.18):
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fill)
    t = M(label, size=size, color=INK)
    if t.width > w * 0.88:
        t.scale_to_fit_width(w * 0.88)
    return VGroup(r, t.move_to(r))


class MLAVideo(Explainer):
    VIDEO_NAME = "mla"

    def sayx(self, text, *anims, after=0.0, run_time=None):
        rt = run_time if run_time is not None else (1.2 if anims else 0.3)
        self.say(text, *anims, run_time=run_time, hold=max(rt + 0.1, reading_time(text) - after))

    def construct(self):
        self.title_card("MLA：只缓存一个低秩潜向量", "K 和 V 压进同一个短向量；矩阵吸收；解耦 RoPE")
        self.part_size()
        self.part_compress()
        self.part_absorb()
        self.part_rope()
        self.part_decouple()
        self.end_card([
            "只缓存 c_KV 512 + k_R 64",
            "W_UK 并进 q，W_UV 并进 W_O",
            "RoPE 夹在中间，吸收就失效",
            "解耦：64 维位置 key，全头共享",
        ])

    # ================================================================ 1
    def part_size(self):
        self.section("每个 token 缓存多少", "1")
        head = T("每层、每个 token 要缓存的元素个数（DeepSeek-V3：128 头 × 128 维）", size=21, color=INK2).move_to([0, 2.72, 0])
        x0, wmax = -3.0, 8.0
        sc = wmax / ELEM["MHA"]
        spec = [("MHA", "MHA", KC, "2×128×128"), ("GQA-8", "GQA · 8 组", OC, "2×8×128"),
                ("GQA-2", "GQA · 2 组", OC, "2×2×128"), ("MLA", "MLA", VC, "512+64"), ("MQA", "MQA", PURPLE, "2×1×128")]
        ys = [2.1, 1.55, 1.0, 0.45, -0.1]
        rows = {}
        for (key, lab, c, form), y in zip(spec, ys):
            w = ELEM[key] * sc
            if key == "MLA":
                b1 = Rectangle(width=DC_R * sc, height=0.36, stroke_width=0, fill_color=VC, fill_opacity=0.85)
                b2 = Rectangle(width=DR_R * sc, height=0.36, stroke_width=0, fill_color=KC, fill_opacity=0.85)
                b = VGroup(b1, b2).arrange(RIGHT, buff=0).move_to([x0, y, 0], aligned_edge=LEFT)
            else:
                b = Rectangle(width=w, height=0.36, stroke_color=c, stroke_width=1.5, fill_color=c,
                              fill_opacity=0.75).move_to([x0, y, 0], aligned_edge=LEFT)
            l = T(lab, size=20, color=VC if key == "MLA" else INK2).move_to([x0 - 0.25, y, 0], aligned_edge=RIGHT)
            v = M(f"{ELEM[key]}", size=20, color=INK).next_to(b, RIGHT, buff=0.15)
            f = M(form, size=18, color=MUTED).next_to(l, LEFT, buff=0.25)
            rows[key] = VGroup(l, b, v, f)
        self.sayx("每层都要为每个历史 token 存一份 K 和 V。",
                  FadeIn(head), FadeIn(rows["MHA"][0]), FadeIn(rows["MHA"][3]),
                  GrowFromEdge(rows["MHA"][1], LEFT), FadeIn(rows["MHA"][2]), run_time=1.4)
        self.sayx("MHA：2 × 128 头 × 128 维，共 32768 个。")
        self.sayx("GQA 几个头共用一组 K 和 V，MQA 只留一组。",
                  *[AnimationGroup(FadeIn(rows[k][0]), FadeIn(rows[k][3]), GrowFromEdge(rows[k][1], LEFT), FadeIn(rows[k][2]))
                    for k in ("GQA-8", "GQA-2", "MQA")], run_time=1.5)
        self.sayx("MLA 只存 512 维潜向量，加 64 维 RoPE key。",
                  FadeIn(rows["MLA"][0]), FadeIn(rows["MLA"][3]), GrowFromEdge(rows["MLA"][1], LEFT),
                  FadeIn(rows["MLA"][2]), run_time=1.2)

        # zoomed MLA bar
        zx0, zsc = -3.0, 7.0 / 576
        z1 = Rectangle(width=DC_R * zsc, height=0.55, stroke_color=VC, stroke_width=2, fill_color=VC, fill_opacity=0.35)
        z2 = Rectangle(width=DR_R * zsc, height=0.55, stroke_color=KC, stroke_width=2, fill_color=KC, fill_opacity=0.45)
        zb = VGroup(z1, z2).arrange(RIGHT, buff=0).move_to([zx0, -1.0, 0], aligned_edge=LEFT)
        zt1 = M("c_KV · 512", size=20, color=INK).move_to(z1)
        zt2 = M("k_R 64", size=18, color=KC).next_to(z2, UP, buff=0.08)
        zl = T("MLA 放大", size=20, color=VC).move_to([zx0 - 0.25, -1.0, 0], aligned_edge=RIGHT)
        zeq = M("= 576", size=22, color=INK).next_to(zb, RIGHT, buff=0.15)
        guide = DashedLine(rows["MLA"][1].get_corner(DL), zb.get_corner(UL), color=MUTED, dash_length=0.06, stroke_width=1.5)
        note = T(f"MHA ÷ MLA = {RATIO:.1f} 倍；576 = 2.25 组 GQA 的量（每组 256）", size=21, color=INK).move_to([0, -1.68, 0])
        mem = T(f"V3 共 61 层、128K 上下文、bf16：MHA {MEM['MHA']:.0f} GiB，GQA-8 {MEM['GQA-8']:.1f} GiB，MLA {MEM['MLA']:.1f} GiB",
                size=20, color=INK2).move_to([0, -2.2, 0])
        self.sayx("共 576 个：比 MHA 少 57 倍，约合 2.25 组 GQA。",
                  Create(guide), FadeIn(zl), GrowFromEdge(zb, LEFT), FadeIn(zt1), FadeIn(zt2), FadeIn(zeq), run_time=1.3,
                  after=1.0)
        self.play_more(FadeIn(note, shift=UP * 0.15), run_time=0.8)
        self.sayx("128K 上下文：MHA 要 488 GiB，MLA 只要 8.6。",
                  FadeIn(mem, shift=UP * 0.15), run_time=0.9)
        self.wipe()

    # ================================================================ 2
    def part_compress(self):
        self.section("低秩联合压缩", "2")
        t = T_POS
        hcol = vcol(H[t], -5.8, 0.05, QC, t=0.25)
        hl = M("h_t", size=22, color=QC).next_to(hcol, UP, buff=0.15)
        hd = T("d = 8", size=18, color=MUTED).next_to(hcol, DOWN, buff=0.12)
        wd = mbox("W_DKV", 1.35, 0.8, INK2).move_to([-4.3, 0.05, 0])
        wdd = M("8→3", size=18, color=MUTED).next_to(wd, DOWN, buff=0.1)
        ccol = vcol(C[t], -2.85, 0.05, VC, t=0.45)
        cl = M("c_KV", size=22, color=VC).move_to([-2.85, ccol.get_top()[1] + 0.85, 0])
        cache = DashedVMobject(Rectangle(width=1.15, height=ccol.height + 1.05, color=VC, stroke_width=2),
                               num_dashes=30).move_to(ccol.get_center() + DOWN * 0.08)
        cache_t = T("缓存", size=20, color=VC, weight=BOLD).next_to(cache, DOWN, buff=0.1)
        a1 = arrow(hcol.get_right(), wd.get_left(), buff=0.08)
        a2 = arrow(wd.get_right(), ccol.get_left(), buff=0.12)

        wuk = mbox("W_UK", 1.25, 0.7, KC).move_to([-1.15, 1.3, 0])
        wuv = mbox("W_UV", 1.25, 0.7, VC).move_to([-1.15, -1.2, 0])
        a3 = arrow(cache.get_right() + UP * 0.3, wuk.get_left(), buff=0.08)
        a4 = arrow(cache.get_right() + DOWN * 0.3, wuv.get_left(), buff=0.08)
        k1 = vcol(K[t, :4], 0.55, 1.3, KC, t=0.4)
        k2 = vcol(K[t, 4:], 1.3, 1.3, KC, t=0.4)
        v1 = vcol(V[t, :4], 0.55, -1.2, VC, t=0.3)
        v2 = vcol(V[t, 4:], 1.3, -1.2, VC, t=0.3)
        kl = VGroup(M("k¹", size=20, color=KC).next_to(k1, UP, buff=0.1), M("k²", size=20, color=KC).next_to(k2, UP, buff=0.1))
        vl = VGroup(M("v¹", size=20, color=VC).next_to(v1, DOWN, buff=0.1), M("v²", size=20, color=VC).next_to(v2, DOWN, buff=0.1))
        a5 = arrow(wuk.get_right(), k1.get_left(), buff=0.08)
        a6 = arrow(wuv.get_right(), v1.get_left(), buff=0.08)
        heads = T("每头 4 维", size=18, color=MUTED).move_to([0.92, 0.05, 0])

        nx = 2.3
        notes = VGroup(
            T("玩具：d = 8，d_c = 3，2 头 × 4 维", size=20, color=INK2),
            T("V3：d = 7168，d_c = 512", size=20, color=INK),
            T("      128 头 × 128 维", size=20, color=INK),
            T("缓存 512 个数，不存 32768 个", size=20, color=VC),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([nx, 1.6, 0], aligned_edge=LEFT)
        rank = VGroup(
            T("4 个 token 的 K：4 × 8 矩阵", size=20, color=INK2),
            T(f"秩 = {np.linalg.matrix_rank(K)}（最多 d_c）", size=22, color=KC, weight=BOLD),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([nx, -1.0, 0], aligned_edge=LEFT)

        self.sayx("先用 W_DKV 把 h 压成短向量 c_KV。",
                  FadeIn(hcol), FadeIn(hl), FadeIn(hd), GrowArrow(a1), FadeIn(wd), FadeIn(wdd), GrowArrow(a2),
                  FadeIn(ccol), FadeIn(cl), run_time=1.6)
        self.sayx("只缓存它：玩具里 3 个数，V3 里 512 个。",
                  Create(cache), FadeIn(cache_t), FadeIn(notes[0]), FadeIn(notes[1]), FadeIn(notes[2]), FadeIn(notes[3]),
                  run_time=1.4)
        self.sayx("用时再上投影：W_UK 出每头的 k，W_UV 出 v。",
                  GrowArrow(a3), FadeIn(wuk), GrowArrow(a5), FadeIn(k1), FadeIn(k2), FadeIn(kl), run_time=1.2, after=1.2)
        self.play_more(GrowArrow(a4), FadeIn(wuv), GrowArrow(a6), FadeIn(v1), FadeIn(v2), FadeIn(vl), FadeIn(heads), run_time=1.2)
        self.sayx("K 和 V 共用一个 c_KV，所以叫「联合」压缩。",
                  Indicate(ccol, color=VC, scale_factor=1.08), run_time=1.0)
        self.sayx("所有 k 都在同一个 3 维子空间里：低秩。",
                  FadeIn(rank, shift=UP * 0.15), run_time=1.0)
        self.sayx("可每步都展开全部历史，计算量太大。",
                  Indicate(VGroup(k1, k2, v1, v2), color=RED, scale_factor=1.04), run_time=1.0)
        self.wipe()

    # ================================================================ 3
    def part_absorb(self):
        self.section("矩阵吸收", "3")
        form = M("qᵀk_j = qᵀ(W_UK c_j) = (W_UKᵀq)ᵀ c_j", size=24, color=INK).move_to([0, 2.72, 0])
        y1, y2 = 1.25, -1.3
        lab1 = T("朴素", size=22, color=INK2, weight=BOLD).move_to([-6.15, y1, 0])
        lab2 = T("吸收", size=22, color=VC, weight=BOLD).move_to([-6.15, y2, 0])
        q1 = vrow(Q1, -5.65, y1, QC)
        ql = M("qᵀ", size=20, color=QC).next_to(q1, UP, buff=0.1)
        wg = grid(WUK1.T, -1.5, y1, KC)            # 4 x 3: k = W @ c
        wl = M("W_UK", size=20, color=KC).next_to(wg, UP, buff=0.1)
        cg = vcol(C[J], 0.6, y1, VC, t=0.45)
        cl = M("c_j", size=20, color=VC).next_to(cg, UP, buff=0.1)
        kcol = vcol(K[J, :DH], -1.5, y1, KC, t=0.4)
        kl = M("k_j", size=20, color=KC).next_to(kcol, UP, buff=0.1)
        s1 = M(f"= {S_NAIVE:.2f}", size=26, color=INK).move_to([2.2, y1, 0])
        self.sayx("分数是 q 乘 W_UK 再乘 c。",
                  FadeIn(form), FadeIn(lab1), FadeIn(q1), FadeIn(ql), FadeIn(wg), FadeIn(wl), FadeIn(cg), FadeIn(cl),
                  run_time=1.4)
        self.sayx("朴素：先把 c 展开成 k，再和 q 点积。",
                  ReplacementTransform(VGroup(wg, cg), kcol), ReplacementTransform(VGroup(wl, cl), kl),
                  FadeIn(s1, shift=LEFT * 0.2), run_time=1.5)

        q2 = vrow(Q1, -5.65, y2, QC)
        ql2 = M("qᵀ", size=20, color=QC).next_to(q2, UP, buff=0.1)
        wg2 = grid(WUK1.T, -1.5, y2, KC)
        wl2 = M("W_UK", size=20, color=KC).next_to(wg2, UP, buff=0.1)
        cg2 = vcol(C[J], 0.6, y2, VC, t=0.45)
        cl2 = M("c_j", size=20, color=VC).next_to(cg2, UP, buff=0.1)
        qt = vrow(QT, -5.65, y2, QC, t=0.55)
        qtl = M("q̃ᵀ = (W_UKᵀq)ᵀ", size=20, color=QC).next_to(qt, UP, buff=0.1).align_to(qt, LEFT)
        s2 = M(f"= {S_ABS:.2f}", size=26, color=VC).move_to([2.2, y2, 0])
        self.sayx("结合律：把 W_UK 先并到 q 上。",
                  FadeIn(lab2), FadeIn(q2), FadeIn(ql2), FadeIn(wg2), FadeIn(wl2), FadeIn(cg2), FadeIn(cl2), run_time=1.2,
                  after=1.4)
        self.play_more(wg2.animate.move_to(q2.get_center() + RIGHT * 0.3), wl2.animate.set_opacity(0), run_time=1.0)
        self.play_more(ReplacementTransform(VGroup(q2, wg2), qt), ReplacementTransform(ql2, qtl),
                       cg2.animate.move_to([-1.3, y2, 0]), cl2.animate.move_to([-1.3, y2 + cg2.height / 2 + 0.1 + cl2.height / 2, 0]),
                       run_time=0.9)
        self.sayx("得到 3 维查询，直接点积缓存的 c：分数相同。",
                  FadeIn(s2, shift=LEFT * 0.2), run_time=0.9, after=1.2)
        eq = T("两条路分数相同", size=22, color=VC).move_to([4.5, 0.15, 0])
        br = VGroup(Line([3.3, y1, 0], [3.5, y1, 0], color=MUTED), Line([3.5, y1, 0], [3.5, y2, 0], color=MUTED),
                    Line([3.3, y2, 0], [3.5, y2, 0], color=MUTED))
        self.play_more(Create(br), FadeIn(eq), Indicate(s1, color=VC), Indicate(s2, color=VC), run_time=1.2)
        self.play_more(Wait(0.5), run_time=0.5)
        self.wipe()

        # ---- W_UV into W_O, MQA view, FLOPs
        f2 = M("u = W_O · W_UV · Σ a_j c_j", size=24, color=INK).move_to([0, 2.72, 0])
        bo = mbox("W_O", 1.3, 1.1, OC).move_to([-5.3, 1.5, 0])
        bv = mbox("W_UV", 1.3, 1.1, VC).move_to([-3.3, 1.5, 0])
        sc = mbox("Σ a_j c_j", 1.9, 1.1, VC, size=20, fill=0.08).move_to([-1.05, 1.5, 0])
        scn = T("在 512 维潜空间里加权", size=18, color=MUTED).next_to(sc, DOWN, buff=0.12)
        merged = mbox("W_O·W_UV", 2.6, 1.1, OC, size=22).move_to([-4.3, 1.5, 0])
        mn = T("预先乘好", size=18, color=MUTED).next_to(merged, DOWN, buff=0.12)
        self.sayx("同理，W_UV 并进输出投影 W_O。",
                  FadeIn(f2), FadeIn(bo), FadeIn(bv), FadeIn(sc), FadeIn(scn), run_time=1.2, after=1.0)
        self.play_more(bo.animate.shift(RIGHT * 0.65), bv.animate.shift(LEFT * 0.65), run_time=0.8)
        self.play_more(ReplacementTransform(VGroup(bo, bv), merged), FadeIn(mn), run_time=0.7)

        mqa = VGroup(
            T("decode 时：所有头共享同一份缓存", size=21, color=INK),
            M("key 576 维（512 + 64），value 512 维", size=20, color=INK2),
            T("→ 形状像 MQA，只是维度更宽", size=21, color=VC),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([0.6, 1.5, 0], aligned_edge=LEFT)
        self.sayx("decode 就像 MQA：所有头共享 576 维 key。",
                  FadeIn(mqa, shift=UP * 0.15), run_time=1.0)

        x0, wmax = -2.2, 7.6
        bsc = wmax / NAIVE_GF
        ttl = T("decode 一步、每层 FLOPs（上下文 32K）", size=20, color=INK2).move_to([0, -0.35, 0])
        bn = Rectangle(width=wmax, height=0.42, stroke_color=RED, stroke_width=1.5, fill_color=RED, fill_opacity=0.6
                       ).move_to([x0, -0.95, 0], aligned_edge=LEFT)
        ba = Rectangle(width=max(0.05, ABS_GF * bsc), height=0.42, stroke_color=VC, stroke_width=1.5, fill_color=VC,
                       fill_opacity=0.8).move_to([x0, -1.55, 0], aligned_edge=LEFT)
        ln = T("朴素：展开 K 和 V", size=20, color=INK2).move_to([x0 - 0.2, -0.95, 0], aligned_edge=RIGHT)
        la = T("吸收", size=20, color=VC).move_to([x0 - 0.2, -1.55, 0], aligned_edge=RIGHT)
        vn = M(f"{NAIVE_GF:.0f} G", size=20, color=INK).move_to(bn.get_right() + LEFT * 0.55)
        va = M(f"{ABS_GF:.1f} G  （约 1/120）", size=20, color=INK).next_to(ba, RIGHT, buff=0.15)
        pre = T("prefill 卡算力：反而按朴素顺序更省（吸收版贵约 3.4 倍）", size=20, color=MUTED).move_to([0, -2.25, 0])
        self.sayx("32K 上下文，每层每步 1102 → 9 GFLOPs。",
                  FadeIn(ttl), FadeIn(ln), GrowFromEdge(bn, LEFT), FadeIn(vn), FadeIn(la), GrowFromEdge(ba, LEFT),
                  FadeIn(va), run_time=1.5)
        self.sayx("prefill 卡算力，反而先展开 K 和 V。",
                  FadeIn(pre, shift=UP * 0.15), run_time=0.9)
        self.wipe()

    # ================================================================ 4
    def part_rope(self):
        self.section("RoPE 为什么破坏吸收", "4")
        f1 = M("(R_t q)ᵀ (R_j W_UK c_j) = qᵀ R_(j−t) W_UK c_j", size=24, color=INK).move_to([0, 2.72, 0])
        y = 1.55
        qb = mbox("qᵀ", 1.0, 0.75, QC).move_to([-4.2, y, 0])
        rb = mbox("R_(j−t)", 1.6, 0.75, RED, size=20).move_to([-2.65, y, 0])
        kb = mbox("W_UK", 1.25, 0.75, KC).move_to([-1.1, y, 0])
        cb = mbox("c_j", 0.95, 0.75, VC).move_to([0.2, y, 0])
        rnote = T("随 key 的位置 j 变", size=20, color=RED).next_to(rb, DOWN, buff=0.15)
        self.sayx("RoPE 按位置旋转：q 乘 R_t，k 乘 R_j。", FadeIn(f1), run_time=1.0)
        self.sayx("合并后，R_(j−t) 夹在 q 和 W_UK 中间。",
                  FadeIn(qb), FadeIn(rb), FadeIn(kb), FadeIn(cb), run_time=1.2)
        self.sayx("它随 key 的位置 j 变，没法预先乘好。",
                  FadeIn(rnote), Indicate(rb, color=RED, scale_factor=1.06), run_time=1.0)

        tx = 1.6
        tt = M("q̃_j = (R_(j−t) W_UK)ᵀ q   （t = 3）", size=20, color=INK2).move_to([tx, 0.65, 0], aligned_edge=LEFT)
        tt.move_to([0, 0.3, 0])
        rows = VGroup()
        for j in range(4):
            lab = M(f"j = {j}", size=20, color=INK2)
            r = VGroup(*[cell(float(v), 0.8, CH, fill=tint(QC, 0.35 if j < 3 else 0.6), stroke=QC, size=18) for v in QT_J[j]]
                       ).arrange(RIGHT, buff=GP)
            rows.add(VGroup(lab, r).arrange(RIGHT, buff=0.3))
        rows.arrange(DOWN, buff=0.08, aligned_edge=LEFT).move_to([-2.3, -0.88, 0])
        tag = T("j = t：不旋转，等于第 3 节的吸收查询", size=19, color=MUTED).next_to(rows[3], RIGHT, buff=0.35)
        self.sayx("同一个 q，对每个 j 得到不同的查询。",
                  FadeIn(tt), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in rows], lag_ratio=0.2), FadeIn(tag),
                  run_time=1.6)
        self.sayx("等于给每个历史 token 重算：吸收失效。",
                  Indicate(VGroup(*[r[1] for r in rows[:3]]), color=RED, scale_factor=1.03), run_time=1.0)
        alt = T("另一条路：缓存旋转后的每头 K 和 V → 128×192 + 128×128 = 40960 个，比 MHA 的 32768 还多",
                size=19, color=RED).move_to([0, -2.3, 0])
        self.sayx("或者缓存旋转后的每头 key：比 MHA 还大。", FadeIn(alt, shift=UP * 0.15), run_time=0.9)
        self.wipe()

    # ================================================================ 5
    def part_decouple(self):
        self.section("解耦 RoPE", "5")
        # q and k, split into content / position parts (widths to scale: 128 vs 64)
        u = 2.6 / 128
        xq = -3.6
        lq = T("q（每头）", size=20, color=INK2).move_to([xq - 0.25, 2.2, 0], aligned_edge=RIGHT)
        lk = T("k（每头）", size=20, color=INK2).move_to([xq - 0.25, 1.15, 0], aligned_edge=RIGHT)
        qc = mbox("q_C 128", 128 * u, 0.6, QC, size=20).move_to([xq, 2.2, 0], aligned_edge=LEFT)
        qr = mbox("q_R 64", 64 * u, 0.6, OC, size=20).next_to(qc, RIGHT, buff=0.08)
        kc = mbox("k_C 128", 128 * u, 0.6, KC, size=20).move_to([xq, 1.15, 0], aligned_edge=LEFT)
        kr = mbox("k_R 64", 64 * u, 0.6, OC, size=20).next_to(kc, RIGHT, buff=0.08)
        srcs = VGroup(
            M("k_C = W_UK c_KV       不旋转，可吸收", size=19, color=INK),
            M("q_R = RoPE(W_QR c_Q)  每头一份", size=19, color=INK),
            M("k_R = RoPE(W_KR h_t)  所有头共享一份", size=19, color=OC),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([1.1, 1.7, 0], aligned_edge=LEFT)
        self.sayx("解法：另开 64 维，专门放位置信息。",
                  FadeIn(lq), FadeIn(lk), FadeIn(qc), FadeIn(kc), FadeIn(qr), FadeIn(kr), run_time=1.3)
        self.sayx("内容部分仍来自 c_KV，不旋转，可吸收。",
                  FadeIn(srcs[0]), Indicate(kc, color=KC, scale_factor=1.05), run_time=1.0)
        self.sayx("q_R 每头一个，k_R 全部头共享一个。",
                  FadeIn(srcs[1]), FadeIn(srcs[2]), Indicate(kr, color=OC, scale_factor=1.08), run_time=1.2)

        score = M("score = q_Cᵀk_C + q_Rᵀk_R", size=24, color=INK).move_to([0, 0.2, 0])
        sn = VGroup(T("内容：走吸收", size=19, color=KC), T("位置：直接点积", size=19, color=OC)
                    ).arrange(RIGHT, buff=1.4).next_to(score, DOWN, buff=0.15)
        scl = T("缩放仍是 1/√(128+64)", size=19, color=MUTED).next_to(sn, DOWN, buff=0.12)
        self.sayx("分数 = 内容点积 + 位置点积。",
                  FadeIn(score, shift=UP * 0.15), FadeIn(sn), FadeIn(scl), run_time=1.1)

        cx0, csc = -3.4, 7.2 / 576
        c1 = Rectangle(width=512 * csc, height=0.55, stroke_color=VC, stroke_width=2, fill_color=VC, fill_opacity=0.35)
        c2 = Rectangle(width=64 * csc, height=0.55, stroke_color=OC, stroke_width=2, fill_color=OC, fill_opacity=0.45)
        cb = VGroup(c1, c2).arrange(RIGHT, buff=0).move_to([cx0, -1.62, 0], aligned_edge=LEFT)
        ct = VGroup(M("c_KV · 512", size=20, color=INK).move_to(c1), M("k_R 64", size=18, color=OC).next_to(c2, UP, buff=0.08))
        cl = T("每层每 token 缓存", size=20, color=INK2).move_to([cx0 - 0.2, -1.62, 0], aligned_edge=RIGHT)
        ceq = M("= 576", size=22, color=INK).next_to(cb, RIGHT, buff=0.15)
        cn = T("k_R 若每头一份：要多 128 × 64 = 8192 个", size=19, color=MUTED).move_to([0, -2.2, 0])
        self.sayx("k_R 只存一份，与 c_KV 一起缓存：共 576 个。",
                  FadeIn(cl), GrowFromEdge(cb, LEFT), FadeIn(ct), FadeIn(ceq), run_time=1.3, after=2.2)
        self.play_more(FadeIn(cn, shift=UP * 0.15), run_time=0.8)
        self.play_more(Wait(1.4), run_time=1.4)
        self.wipe()

        qa = [("缓存的是什么？", "每层每 token：c_KV（512）+ 共享的 k_R（64）"),
              ("为什么能吸收？", "W_UK 和 W_UV 是固定矩阵，靠结合律并进 q 和 W_O"),
              ("为什么要解耦 RoPE？", "旋转随位置变，夹在中间就并不进去；单独开 64 维")]
        g = VGroup()
        for qq, aa in qa:
            g.add(VGroup(T(qq, size=24, color=QC, weight=BOLD), T(aa, size=22, color=INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.14))
        g.arrange(DOWN, aligned_edge=LEFT, buff=0.42).move_to([0, 0.3, 0])
        hd = T("面试三问", size=26, color=INK2, weight=BOLD).next_to(g, UP, buff=0.4).align_to(g, LEFT)
        self.sayx("面试常问这三点。", FadeIn(hd), FadeIn(g[0]), run_time=1.0, after=2.0)
        self.play_more(FadeIn(g[1], shift=UP * 0.1), run_time=0.8)
        self.play_more(FadeIn(g[2], shift=UP * 0.1), run_time=0.8)
        self.play_more(Wait(3.0), run_time=3.0)
        self.wipe()
