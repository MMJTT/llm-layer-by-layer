import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".")))
from common import *
import numpy as np
import math

# =====================================================================================
# numbers (all asserted here; the scene only formats them)
# =====================================================================================

# ---- 1. GPU memory hierarchy (A100): SRAM per SM, SM count, bandwidths, peak bf16 matmul
SM_N, SM_KB = 108, 192
SRAM_MB = SM_N * SM_KB / 1024
assert round(SRAM_MB) == 20
CAP_RATIO = 80 * 1024 / SRAM_MB                      # 80 GB HBM vs ~20 MB SRAM
assert 3900 < CAP_RATIO < 4100
PEAK_TF, HBM_TBS, SRAM_TBS = 312, 2.0, 19
RIDGE = PEAK_TF / HBM_TBS
assert RIDGE == 156 and round(SRAM_TBS / HBM_TBS) in (9, 10)
NN, DD = 8192, 128
AI_QK = (2 * NN * NN * DD) / ((2 * NN * DD + NN * NN) * 2)    # FLOPs / bytes of S = QKᵀ in bf16
assert round(AI_QK) == 124
AI_SM = 5 / 4                                        # softmax: ~5 ops per element, read 2 B + write 2 B
assert round(AI_SM) == 1

# ---- 2. standard attention HBM ledger, N = 8192, d = 128, bf16, one head
S_ELEMS = NN * NN
S_MB = S_ELEMS * 2 / 2 ** 20
QK_MB = 2 * NN * DD * 2 / 2 ** 20
assert S_ELEMS == 67108864 and S_MB == 128 and QK_MB == 4
IDEAL = QK_MB + 4 * S_MB + QK_MB
assert IDEAL == 520
EAGER = (9 * NN ** 2 + 4 * NN * DD) * 2 / 2 ** 20
assert EAGER == 1160
FLOPS_FWD = 4 * NN * NN * DD
assert round(FLOPS_FWD / 1e8) == 344
T_MEM = IDEAL * 2 ** 20 / (HBM_TBS * 1e12) * 1e3      # ms
T_FLOP = FLOPS_FWD / (PEAK_TF * 1e12) * 1e3
T_EAGER = EAGER * 2 ** 20 / (HBM_TBS * 1e12) * 1e3
assert f"{T_MEM:.2f}" == "0.27" and f"{T_FLOP:.2f}" == "0.11" and f"{T_EAGER:.2f}" == "0.61"
S_32K_GB = 32768 ** 2 * 2 / 2 ** 30
assert S_32K_GB == 2

# ---- 3. safe softmax in fp16
X3 = np.array([12.0, 9.0, 3.0])
with np.errstate(over="ignore", invalid="ignore"):
    E3_16 = np.exp(X3.astype(np.float16))
    P3_16 = E3_16 / E3_16.sum()
assert np.isinf(E3_16[0]) and float(E3_16[1]) == 8104 and f"{float(E3_16[2]):.2f}" == "20.08"
assert np.isnan(P3_16[0]) and P3_16[1] == 0 and P3_16[2] == 0
assert float(np.finfo(np.float16).max) == 65504 and round(math.exp(12)) == 162755
E3S = np.exp(X3 - X3.max())
L3S = E3S.sum()
P3S = E3S / L3S
assert [f"{x:.4f}" for x in E3S] == ["1.0000", "0.0498", "0.0001"] and f"{L3S:.4f}" == "1.0499"
assert [f"{x:.4f}" for x in P3S] == ["0.9525", "0.0474", "0.0001"]
assert abs(sum(round(x, 4) for x in P3S) - 1) < 1e-9

# ---- 4. online softmax: one query row, 8 scores in 2 blocks, v = one column of V
S_ROW = np.array([1.2, -0.5, 2.0, 0.3, 3.1, -1.1, 0.9, 2.4])
V_COL = np.array([0.5, -1.2, 0.9, 2.0, -0.3, 1.5, 0.7, -0.8])
M1 = S_ROW[:4].max()
E1 = np.exp(S_ROW[:4] - M1)
L1 = E1.sum()
O1 = E1 @ V_COL[:4]
M2 = max(M1, S_ROW[4:].max())
ALPHA = np.exp(M1 - M2)
E2 = np.exp(S_ROW[4:] - M2)
L2B = E2.sum()
O2B = E2 @ V_COL[4:]
L_FIN = ALPHA * L1 + L2B
O_FIN = ALPHA * O1 + O2B
ONLINE = O_FIN / L_FIN
P_FULL = np.exp(S_ROW - S_ROW.max()); P_FULL /= P_FULL.sum()
FULL = P_FULL @ V_COL
WRONG = (O1 + O2B) / (L1 + L2B)
LSE = M2 + np.log(L_FIN)
P5 = np.exp(S_ROW[4] - LSE)
assert abs(ONLINE - FULL) < 1e-12 and abs(P5 - P_FULL[4]) < 1e-12


def r4(x):
    return round(float(x), 4)


# every on-screen sum / product must check out with the rounded numbers shown
assert r4(sum(r4(x) for x in E1)) == r4(L1)
assert r4(sum(r4(x) * v for x, v in zip(E1, V_COL[:4]))) == r4(O1)
assert r4(sum(r4(x) for x in E2)) == r4(L2B)
assert r4(sum(r4(x) * v for x, v in zip(E2, V_COL[4:]))) == r4(O2B)
assert r4(r4(ALPHA) * r4(L1) + r4(L2B)) == r4(L_FIN)
assert r4(r4(ALPHA) * r4(O1) + r4(O2B)) == r4(O_FIN)
assert r4(r4(O_FIN) / r4(L_FIN)) == r4(ONLINE) == r4(FULL)
assert r4((r4(O1) + r4(O2B)) / (r4(L1) + r4(L2B))) == r4(WRONG)
assert r4(3.1 + math.log(r4(L_FIN))) == r4(LSE)
assert r4(math.exp(3.1 - r4(LSE))) == r4(P5)
assert f"{M1:.1f}" == "2.0" and f"{M2:.1f}" == "3.1"

# ---- 5. tiled forward: SRAM budget (N=1024, d=64, blocks 64, fp32) and HBM traffic (N=8192)
NS, DS, BS = 1024, 64, 64
IN_ELEMS = 3 * BS * DS                               # Qi, Kj, Vj
MID_ELEMS = BS * BS + BS * BS + BS * DS              # Sij, Pij, acc
assert IN_ELEMS == 12288 and MID_ELEMS == 12288
SRAM_USE_KB = (IN_ELEMS + MID_ELEMS) * 4 / 1024
assert SRAM_USE_KB == 96 and SRAM_USE_KB <= SM_KB
NAIVE_MID = 2 * NS * NS
assert NAIVE_MID == 2097152 and NAIVE_MID * 4 / 2 ** 20 == 8 and NAIVE_MID // MID_ELEMS == 170
BR = 128
FA_NC = (NN * DD + (NN / BR) * 2 * NN * DD + NN * DD) * 2 / 2 ** 20
FA_C = (NN * DD + (NN / BR) * (NN / 2 + BR / 2) * 2 * DD + NN * DD) * 2 / 2 ** 20
assert FA_NC == 260 and FA_C == 134
assert IDEAL / FA_NC == 2 * BR / DD == 2
assert round(EAGER / FA_NC, 1) == 4.5 and round(EAGER / FA_C, 1) == 8.7

# ---- 6. causal block skipping
NB = 8
BLK_DONE = NB * (NB + 1) // 2
assert BLK_DONE == 36 and NB * NB - BLK_DONE == 28
NB_BIG = NN // BR
assert NB_BIG == 64 and NB_BIG ** 2 == 4096 and NB_BIG * (NB_BIG + 1) // 2 == 2080

# ---- 7. backward
P_MB = NN * NN * 2 / 2 ** 20
L_KB = NN * 4 / 1024
assert P_MB == 128 and L_KB == 32
FL_BWD_STD, FL_BWD_FA = 4 * 2, 4 * 2 + 2             # in units of N²d: 4 matmuls, + recompute S = QKᵀ
assert (FL_BWD_STD, FL_BWD_FA) == (8, 10)
SAVED_FA_KB = (4 * 512 * 64 + 512) * 4 / 1024
assert SAVED_FA_KB == 514

# ---- 8. FA2
NONMM_TF = 19.5
assert round(PEAK_TF / NONMM_TF) == 16
HEADS = 32
assert NB_BIG * HEADS == 2048


def f4(x):
    return f"{x:.4f}".replace("-", "−")


def f1(x):
    return f"{x:.1f}".replace("-", "−")


def card(head, lines, color, size=26):
    h = T(head, size=26, color=color, weight=BOLD)
    body = [T(l, size=size, color=c) for l, c in lines]
    g = VGroup(h, *body).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
    fr = SurroundingRectangle(g, color=color, buff=0.28, corner_radius=0.12, stroke_width=2.5)
    fr.set_fill(PANEL, opacity=0.96)
    return VGroup(fr, g)


def hbar(val, vmax, width, color, h=0.42):
    return Rectangle(width=max(0.03, width * val / vmax), height=h, stroke_width=0,
                     fill_color=color, fill_opacity=0.85)


def tile(lab, c, w=1.15, h=0.55, size=22):
    r = RoundedRectangle(corner_radius=0.07, width=w, height=h, stroke_color=c, stroke_width=2,
                         fill_color=c, fill_opacity=0.28)
    t = T(lab, size=size, color=INK).move_to(r)
    return VGroup(r, t)


def refill(mob, color, op):
    """Recolor via an explicit target copy (several .animate on one mobject share one target)."""
    return Transform(mob, mob.copy().set_fill(color, opacity=op))


def refade(mob, op):
    return Transform(mob, mob.copy().set_opacity(op))


def sq_grid(n, m, sz, c, op=0.85, buff=0.03):
    return VGroup(*[Square(sz, stroke_color=BG, stroke_width=1, fill_color=c, fill_opacity=op)
                    for _ in range(n * m)]).arrange_in_grid(n, m, buff=buff)


class FlashVideo(Explainer):
    VIDEO_NAME = "flash"

    # ---------------------------------------------------------------- QA helpers
    def setup(self):
        super().setup()
        self.qa_warn = []

    def _qa(self, tag):
        skip = {self.sec, self.cap}
        texts = []
        for m in self.mobjects:
            if m in skip:
                continue
            if m.get_left()[0] < -6.65 or m.get_right()[0] > 6.65 or m.get_top()[1] > 3.03 or m.get_bottom()[1] < -2.58:
                self.qa_warn.append(f"[bounds] {tag}: {type(m).__name__} "
                                    f"x[{m.get_left()[0]:.2f},{m.get_right()[0]:.2f}] y[{m.get_bottom()[1]:.2f},{m.get_top()[1]:.2f}]")
            for sub in m.get_family():
                if isinstance(sub, Text) and sub.text.strip() and sub.get_fill_opacity() > 0.05:
                    texts.append(sub)
                    if sub.font_size < 21.5 and not getattr(sub, "tick", False):
                        self.qa_warn.append(f"[small] {tag}: '{sub.text}' size {sub.font_size:.1f}")
        for a in range(len(texts)):
            for b in range(a + 1, len(texts)):
                p, q = texts[a], texts[b]
                ox = min(p.get_right()[0], q.get_right()[0]) - max(p.get_left()[0], q.get_left()[0])
                oy = min(p.get_top()[1], q.get_top()[1]) - max(p.get_bottom()[1], q.get_bottom()[1])
                if ox > 0.03 and oy > 0.03:
                    self.qa_warn.append(f"[overlap] {tag}: '{p.text}' / '{q.text}'")

    def say(self, text, *anims, **kw):
        super().say(text, *anims, **kw)
        self._qa(text[:18])

    def play_more(self, *anims, run_time=1.0):
        super().play_more(*anims, run_time=run_time)
        self._qa("play_more")

    def sayq(self, text, first, *rest, extra=0.0):
        """One caption, several animation phases in sequence; total time = max(reading time, animations)."""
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
        self._qa(text[:18])

    def tear_down(self):
        super().tear_down()
        out = "/tmp/vid_flash/qa_warn.txt"
        seen = []
        for w in self.qa_warn:
            if w not in seen:
                seen.append(w)
        open(out, "w", encoding="utf-8").write("\n".join(seen) + "\n")
        print(f"QA warnings: {len(seen)} (see {out})")
        with open("/tmp/vid_flash/caps.txt", "w", encoding="utf-8") as fh:
            for a, b, t in self.caps:
                fh.write(f"{a:7.1f} {b - a:5.1f} {len(t):3d} {t}\n")
        if self.caps:
            print(f"video length ≈ {self.renderer.time:.1f} s, captions {len([c for c in self.caps if c[2]])}")

    # ---------------------------------------------------------------- main
    def construct(self):
        only = os.environ.get("FLASH_ONLY")     # draft helper: FLASH_ONLY=3,4 renders only those sections
        pick = set(only.split(",")) if only else None
        if pick is None:
            self.title_card("FlashAttention：分块 + online softmax",
                            "不是少算，而是少搬：N×N 的 S、P 永远不落 HBM")
        secs = [self.sec_hier, self.sec_std, self.sec_safe, self.sec_online,
                self.sec_tiled, self.sec_causal, self.sec_backward, self.sec_fa2]
        for i, fn in enumerate(secs, 1):
            if pick is None or str(i) in pick:
                fn()
                self.wipe()
        if pick is not None and "end" not in pick:
            return
        self.end_card([
            "慢在 N² 的 S、P 进出 HBM，不在 FLOPs",
            "online softmax：维护 m、l、o，最大值变了乘 e^(m旧−m新)",
            "分块后 S、P 只在 SRAM：读写 Θ(N²d²/M)，显存 O(N)",
            "反向只存 L = m + log l，按块重算 P：以算换存",
            "FA2：Q 块放外层、最后才除 l、沿序列并行",
        ])

    # ================================================================ 1
    def sec_hier(self):
        self.section("GPU 的两层存储与算术强度", "1")
        sram = box(4.9, 1.75, color=CYAN, fill_opacity=0.14).move_to([-4.0, 1.75, 0])
        sram_t = VGroup(T("SRAM（片上）", size=26, color=CYAN, weight=BOLD),
                        T("每个 SM 192 KB", size=22, color=INK),
                        T("约 19 TB/s", size=22, color=INK)).arrange(DOWN, buff=0.1).move_to(sram)
        hbm = box(4.9, 1.5, color=QC, fill_opacity=0.12).move_to([-4.0, -1.55, 0])
        hbm_t = VGroup(T("HBM（显存）", size=26, color=QC, weight=BOLD),
                       T("40 / 80 GB · 约 2 TB/s", size=22, color=INK)).arrange(DOWN, buff=0.12).move_to(hbm)
        up = Arrow([-5.2, -0.75, 0], [-5.2, 0.82, 0], color=INK2, buff=0, stroke_width=4,
                   max_tip_length_to_length_ratio=0.2)
        self.say("GPU 有两层存储：HBM 显存大但慢，SRAM 在片上，小但快",
                 FadeIn(sram), FadeIn(sram_t), FadeIn(hbm), FadeIn(hbm_t), run_time=1.2)

        gap1 = T("容量差约 4000 倍", size=22, color=INK).move_to([-4.85, 0.3, 0], aligned_edge=LEFT)
        gap2 = T("带宽差约 10 倍", size=22, color=INK).move_to([-4.85, -0.2, 0], aligned_edge=LEFT)
        dots = VGroup(*[Square(0.16, stroke_width=0, fill_color=QC, fill_opacity=0.9).move_to([-5.2, -0.7, 0])
                        for _ in range(3)])
        self.sayq("SRAM 全卡才约 20 MB，算之前都得先把数据搬上去",
                  ([GrowArrow(up), FadeIn(gap1), FadeIn(gap2)], 1.0),
                  ([FadeIn(dots)], 0.2),
                  ([LaggedStart(*[d.animate.move_to([-5.2, 0.7, 0]) for d in dots], lag_ratio=0.3)], 1.2),
                  ([FadeOut(dots)], 0.2))
        # keep the 20 MB fact visible as its own full-size label inside the SRAM box line
        sram_t2 = VGroup(T("SRAM（片上）", size=26, color=CYAN, weight=BOLD),
                         T("每个 SM 192 KB，全卡 ≈ 20 MB", size=22, color=INK),
                         T("约 19 TB/s", size=22, color=INK)).arrange(DOWN, buff=0.1).move_to(sram)
        self.play_more(FadeOut(sram_t), FadeIn(sram_t2), run_time=0.6)

        # right panel: arithmetic intensity
        f1t = T("算术强度 = 运算次数 ÷ 搬运的字节数", size=26, color=INK).move_to([2.85, 2.5, 0])
        self.say("判断瓶颈看算术强度：每搬 1 字节做几次运算",
                 FadeIn(f1t, shift=DOWN * 0.15), run_time=0.8)
        f2t = T("312 TFLOPS ÷ 2 TB/s = 156 次 / 字节", size=24, color=OC).move_to([2.85, 2.0, 0])
        X0, X1, Y = -0.4, 6.2, 0.15

        def xv(v):
            return X0 + (X1 - X0) * v / 200

        axis = Line([X0, Y, 0], [X1, Y, 0], color=INK2, stroke_width=3)
        ticks = VGroup()
        for v in (0, 100, 200):
            ticks.add(Line([xv(v), Y - 0.08, 0], [xv(v), Y + 0.08, 0], color=INK2, stroke_width=3))
            tl = M(str(v), size=20, color=INK2).move_to([xv(v), Y - 0.3, 0])
            tl.tick = True
            ticks.add(tl)
        ridge = DashedLine([xv(RIDGE), Y - 0.1, 0], [xv(RIDGE), Y + 0.9, 0], color=OC, stroke_width=3)
        ridge_l = M("156", size=22, color=OC).move_to([xv(RIDGE), Y + 1.1, 0])
        reg1 = T("搬运受限", size=24, color=RED).move_to([1.6, Y + 0.6, 0])
        reg2 = T("算力受限", size=24, color=VC).move_to([5.5, Y + 0.6, 0])
        self.say("312 TFLOPS ÷ 2 TB/s = 156：强度低于它，算力就在等数据",
                 FadeIn(f2t), Create(axis), FadeIn(ticks), Create(ridge), FadeIn(ridge_l),
                 FadeIn(reg1), FadeIn(reg2), run_time=1.2)
        dq = Dot([xv(AI_QK), Y, 0], radius=0.11, color=KC)
        dq_l = T(f"QKᵀ ≈ {AI_QK:.0f}", size=22, color=KC).move_to([xv(AI_QK), Y - 0.72, 0])
        why_qk = T("N×N 的输出很大，d 又小：强度只有约 d", size=24, color=INK).move_to([-0.6, -1.3, 0], aligned_edge=LEFT)
        self.say(f"N=8192、d=128 时，连矩阵乘 QKᵀ 的强度也只有 {AI_QK:.0f}",
                 FadeIn(dq, scale=0.5), FadeIn(dq_l), FadeIn(why_qk), run_time=1.0)
        ds = Dot([xv(AI_SM), Y, 0], radius=0.11, color=SC)
        ds_l = T("softmax ≈ 1", size=22, color=SC).move_to([-0.6, Y - 0.72, 0], aligned_edge=LEFT)
        assert ds_l.get_right()[0] < dq_l.get_left()[0] - 0.2
        self.say("softmax 每个元素读写 4 字节，只做约 5 次运算：强度约 1",
                 FadeIn(ds, scale=0.5), FadeIn(ds_l), run_time=1.0)
        self.play_more(Indicate(ds_l, color=SC, scale_factor=1.15), run_time=0.8)
        line = T("面试句：注意力卡在访存，不卡在算力", size=26, color=OC, weight=BOLD).move_to([2.85, -2.0, 0])
        self.say("面试句：注意力的瓶颈是访存，不是算力", FadeIn(line, shift=UP * 0.15), run_time=0.8, extra=0.8)

    # ================================================================ 2
    def sec_std(self):
        self.section("标准注意力：S、P 进出 HBM 的账", "2")
        kx = [-4.35, 0.0, 4.35]
        kl = ["① S = QKᵀ/√d", "② P = softmax(S)", "③ O = P·V"]
        ks = VGroup(*[box(3.9, 0.75, color=c, fill_opacity=0.14, label=l, size=24).move_to([x, 2.45, 0])
                      for x, l, c in zip(kx, kl, [SC, PURPLE, OC])])
        karr = VGroup(arrow(ks[0].get_right(), ks[1].get_left(), buff=0.06),
                      arrow(ks[1].get_right(), ks[2].get_left(), buff=0.06))
        self.say("标准实现分三个 kernel，每步结果都写回 HBM 再读回",
                 FadeIn(ks), GrowArrow(karr[0]), GrowArrow(karr[1]), run_time=1.2)

        Sg = sq_grid(6, 6, 0.22, SC).move_to([-0.6, 0.62, 0])
        sl = VGroup(T("S：8192 × 8192", size=22, color=SC),
                    T("= 67,108,864 个元素", size=22, color=INK),
                    T("× 2 字节 = 128 MB", size=22, color=INK)).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        sl.move_to([0.45, 0.62, 0], aligned_edge=LEFT)
        self.say("N=8192、d=128、bf16：一个头的 S 有 6700 万个元素，128 MB",
                 FadeIn(Sg, scale=0.6), FadeIn(sl), run_time=1.0)

        head = T("HBM 读写账", size=24, color=INK, weight=BOLD).move_to([-6.3, 1.6, 0], aligned_edge=LEFT)
        rows_d = [("读 Q、K", "4 MB", INK), ("写 S", "128 MB", SC), ("读 S", "128 MB", SC),
                  ("写 P", "128 MB", PURPLE), ("读 P", "128 MB", PURPLE), ("读 V、写 O", "4 MB", INK)]
        assert sum(float(v.split()[0]) for _, v, _ in rows_d) == IDEAL
        rows = VGroup()
        for k, (a, b, c) in enumerate(rows_d):
            y = 1.05 - 0.52 * k
            rows.add(VGroup(T(a, size=22, color=c).move_to([-6.3, y, 0], aligned_edge=LEFT),
                            M(b, size=22, color=c).move_to([-2.6, y, 0], aligned_edge=RIGHT)))
        sep = Line([-6.3, -1.83, 0], [-2.55, -1.83, 0], color=LINE, stroke_width=2)
        tot = VGroup(T("合计", size=24, color=OC, weight=BOLD).move_to([-6.3, -2.15, 0], aligned_edge=LEFT),
                     M("520 MB", size=24, color=OC).move_to([-2.6, -2.15, 0], aligned_edge=RIGHT))
        self.say("第 1 步读 Q、K 4 MB，写出 S 128 MB",
                 FadeIn(head), FadeIn(rows[0]), FadeIn(rows[1]),
                 ks[0][0].animate.set_fill(SC, opacity=0.45), run_time=1.0)
        self.say("第 2 步读回 S、写出 P：又是两个 128 MB",
                 FadeIn(rows[2]), FadeIn(rows[3]), ks[0][0].animate.set_fill(SC, opacity=0.14),
                 ks[1][0].animate.set_fill(PURPLE, opacity=0.45), run_time=1.0)
        self.say("第 3 步读 P、读 V、写 O：合计 520 MB，几乎全是 S 和 P",
                 FadeIn(rows[4]), FadeIn(rows[5]), Create(sep), FadeIn(tot),
                 ks[1][0].animate.set_fill(PURPLE, opacity=0.14),
                 ks[2][0].animate.set_fill(OC, opacity=0.45), run_time=1.2)

        yb1, yb2 = -0.85, -1.5
        bl1 = T("搬运 520 MB", size=22, color=RED).move_to([-1.5, yb1, 0], aligned_edge=LEFT)
        bl2 = T("运算 344 亿次", size=22, color=VC).move_to([-1.5, yb2, 0], aligned_edge=LEFT)
        b1 = hbar(T_MEM, T_MEM, 3.0, RED); b1.move_to([1.3 + b1.width / 2, yb1, 0])
        b2 = hbar(T_FLOP, T_MEM, 3.0, VC); b2.move_to([1.3 + b2.width / 2, yb2, 0])
        v1 = M(f"{T_MEM:.2f} ms", size=22, color=INK).next_to(b1, RIGHT, buff=0.15)
        v2 = M(f"{T_FLOP:.2f} ms", size=22, color=INK).next_to(b2, RIGHT, buff=0.15)
        self.say(f"搬 520 MB 要 {T_MEM:.2f} ms，算 344 亿次只要 {T_FLOP:.2f} ms：时间花在搬运",
                 FadeIn(bl1), FadeIn(bl2), GrowFromEdge(b1, LEFT), GrowFromEdge(b2, LEFT),
                 FadeIn(v1), FadeIn(v2), run_time=1.2, extra=0.5)

        e1 = T("PyTorch 逐算子：scale、mask、softmax", size=22, color=INK).move_to([-1.5, 1.15, 0], aligned_edge=LEFT)
        e2 = T(f"各读写一遍 N²，约 9N²：{EAGER:.0f} MB", size=22, color=RED).move_to([-1.5, 0.6, 0], aligned_edge=LEFT)
        e3 = T("训练还要存 P：N=32768 时一个头 2 GB", size=22, color=INK).move_to([-1.5, 0.05, 0], aligned_edge=LEFT)
        self.sayq(f"逐算子执行约 9 次 N² 读写，{EAGER:.0f} MB；训练还要存 P",
                  ([FadeOut(Sg), FadeOut(sl), FadeIn(e1), FadeIn(e2)], 1.0),
                  ([FadeIn(e3)], 0.6))
        line = T("面试句：慢在 N² 的 S、P 进出 HBM", size=24, color=OC, weight=BOLD).move_to([2.4, -2.15, 0])
        self.say("面试句：标准注意力慢在 N² 的 S、P 进出 HBM", FadeIn(line, shift=UP * 0.15),
                 run_time=0.8, extra=0.8)

    # ================================================================ 3
    def sec_safe(self):
        self.section("safe softmax：为什么要减最大值", "3")
        form = T("softmax：p = e^s ÷ Σ e^s", size=28, color=INK).move_to([0, 2.45, 0])
        cx = [-2.15, -0.72, 0.71]
        LX = -3.0

        def crow(vals, y, fills, color=INK, w=1.35):
            return VGroup(*[cell(v, w=w, h=0.52, fill=f, color=color, size=22).move_to([x, y, 0])
                            for v, x, f in zip(vals, cx, fills)])

        def rlab(s, y, c=INK):
            return M(s, size=22, color=c).move_to([LX, y, 0], aligned_edge=RIGHT)

        def note(s, y, c=INK):
            return T(s, size=22, color=c).move_to([1.6, y, 0], aligned_edge=LEFT)

        y1, y2, y3 = 1.55, 0.9, 0.25
        s_r = crow(["12", "9", "3"], y1, [heat(SC, 1)] * 3)
        n1 = note("fp16 最大只能表示 65504", y1)
        self.say("用 fp16 算一行分数 12、9、3：它的上限只有 65504",
                 FadeIn(form), FadeIn(s_r), FadeIn(rlab("s", y1, SC)), FadeIn(n1), run_time=1.0)
        e_r = crow(["inf", "8104", "20.08"], y2, [heat(RED, 1), PANEL2, PANEL2])
        p_r = crow(["NaN", "0", "0"], y3, [heat(RED, 1), PANEL2, PANEL2], color=INK)
        n2 = note("e^12 ≈ 162755 → 溢出成 inf", y2, RED)
        n3 = note("inf ÷ inf = NaN，整行作废", y3, RED)
        lab_e, lab_p = rlab("e^s", y2), rlab("p", y3)
        self.sayq("e^12 ≈ 162755 溢出成 inf，inf ÷ inf = NaN，整行作废",
                  ([FadeIn(e_r), FadeIn(lab_e), FadeIn(n2)], 0.9),
                  ([FadeIn(p_r), FadeIn(lab_p), FadeIn(n3)], 0.9))

        y4, y5, y6 = -0.6, -1.25, -1.9
        sm_r = crow(["0", "−3", "−9"], y4, [heat(QC, 0.8)] * 3)
        n4 = note("先减行最大值 m = 12", y4, QC)
        self.say("先减行最大值 m = 12：分数变成 0、−3、−9",
                 FadeIn(sm_r), FadeIn(rlab("s−m", y4, QC)), FadeIn(n4), run_time=1.0)
        es_r = crow([f"{x:.4f}" for x in E3S], y5, [PANEL2] * 3)
        ps_r = crow([f"{x:.4f}" for x in P3S], y6, [heat(VC, 0.7)] * 3)
        n5 = note(f"指数都 ≤ 1，Σ = {L3S:.4f}", y5)
        n6 = note("p 加起来正好 1", y6, VC)
        self.sayq("指数都 ≤ 1 不会溢出，归一化得 0.9525、0.0474、0.0001",
                  ([FadeIn(es_r), FadeIn(rlab("e^(s−m)", y5)), FadeIn(n5)], 0.9),
                  ([FadeIn(ps_r), FadeIn(rlab("p", y6, VC)), FadeIn(n6)], 0.9))
        self.wipe(keep=[form])

        idl = VGroup(
            VGroup(T("e^(s−m) ÷ Σ e^(s−m)", size=26, color=INK)),
            VGroup(T("= e^s ·", size=26, color=INK), T("e^(−m)", size=26, color=OC),
                   T("÷ ( Σ e^s ·", size=26, color=INK), T("e^(−m)", size=26, color=OC),
                   T(")", size=26, color=INK)).arrange(RIGHT, buff=0.12),
            VGroup(T("= e^s ÷ Σ e^s", size=26, color=VC)),
        ).arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([0, 1.25, 0])
        self.say("结果不变：分子分母同乘 e^(−m)，正好约掉",
                 FadeIn(idl[0]), FadeIn(idl[1]), run_time=1.0)
        self.play_more(FadeIn(idl[2]), Indicate(idl[1][1], color=OC), Indicate(idl[1][3], color=OC), run_time=0.9)

        w, g = 1.0, 0.08

        def xs(k):
            return -3.9 + k * (w + g) + (0.4 if k >= 4 else 0)

        yr = -0.35
        row = VGroup(*[cell(f1(x), w=w, h=0.52, fill=heat(SC, x, -1.1, 3.1), size=22).move_to([xs(k), yr, 0])
                       for k, x in enumerate(S_ROW)])
        bl1 = T("块 1", size=22, color=QC).next_to(VGroup(*row[:4]), UP, buff=0.12)
        bl2 = T("块 2", size=22, color=KC).next_to(VGroup(*row[4:]), UP, buff=0.12)
        need = T("m = 3.1，Σ 要把 8 项都加上", size=24, color=INK).move_to([0, -1.15, 0])
        self.say("代价：m 和 Σ 是整行的量，要看完整行才知道",
                 FadeOut(form), FadeIn(row), FadeIn(bl1), FadeIn(bl2), FadeIn(need), run_time=1.0)
        hb1 = SurroundingRectangle(VGroup(*row[:4]), color=QC, buff=0.07, stroke_width=3)
        mx = SurroundingRectangle(row[4], color=RED, buff=0.05, stroke_width=4)
        need2 = T("只看块 1 会以为 m = 2.0，块 2 里却有 3.1", size=24, color=OC).move_to([0, -1.15, 0])
        self.sayq("分块时只看块 1 会以为 m = 2.0，块 2 却冒出 3.1",
                  ([Create(hb1), Transform(need, need2)], 0.9),
                  ([Create(mx)], 0.6))
        line = T("面试句：减最大值防溢出，数学上结果不变", size=26, color=OC, weight=BOLD).move_to([0, -2.05, 0])
        self.say("面试句：减最大值防溢出、不改结果；难点是它要整行信息",
                 FadeIn(line, shift=UP * 0.15), run_time=0.8, extra=0.6)

    # ================================================================ 4
    def sec_online(self):
        self.section("online softmax：一行数逐块推", "4")
        w, h, g = 1.2, 0.52, 0.07
        X0 = -4.45

        def xs(k):
            return X0 + k * (w + g) + (0.4 if k >= 4 else 0)

        ys, yv, ye = 2.3, 1.68, 1.06
        srow = VGroup(*[cell(f1(x), w=w, h=h, fill=heat(SC, x, -1.1, 3.1), size=22).move_to([xs(k), ys, 0])
                        for k, x in enumerate(S_ROW)])
        vrow = VGroup(*[cell(f1(x), w=w, h=h, fill=PANEL2, size=22).move_to([xs(k), yv, 0])
                        for k, x in enumerate(V_COL)])
        LX = -5.12
        ls = M("s", size=24, color=SC).move_to([LX, ys, 0], aligned_edge=RIGHT)
        lv = M("v", size=24, color=VC).move_to([LX, yv, 0], aligned_edge=RIGHT)
        b1 = T("块 1", size=22, color=QC).next_to(VGroup(*srow[:4]), UP, buff=0.1)
        b2 = T("块 2", size=22, color=KC).next_to(VGroup(*srow[4:]), UP, buff=0.1)
        self.say("还是这一行，分两块；v 是 V 的一列，目标是 softmax(s)·v",
                 FadeIn(srow), FadeIn(vrow), FadeIn(ls), FadeIn(lv), FadeIn(b1), FadeIn(b2), run_time=1.2)

        panel = RoundedRectangle(corner_radius=0.12, width=3.75, height=2.95, stroke_color=LINE, stroke_width=2,
                                 fill_color=PANEL, fill_opacity=0.9).move_to([-4.65, -0.95, 0])
        ptitle = T("每行只存 3 个数", size=22, color=INK).move_to([-4.65, 0.2, 0])
        SY = {"m": -0.45, "l": -1.12, "o": -1.79}
        names = VGroup(*[T(f"{k} =", size=26, color=c).move_to([-6.25, y, 0], aligned_edge=LEFT)
                         for (k, y), c in zip(SY.items(), [RED, QC, OC])])
        vals = {"m": M("−∞", size=26, color=INK), "l": M("0", size=26, color=INK), "o": M("0", size=26, color=INK)}
        for k, mob in vals.items():
            mob.move_to([-5.3, SY[k], 0], aligned_edge=LEFT)

        def setv(k, s, c=INK):
            new = M(s, size=26, color=c).move_to([-5.3, SY[k], 0], aligned_edge=LEFT)
            return Transform(vals[k], new)

        self.say("只维护三个数：最大值 m、分母 l、未归一化的输出 o",
                 FadeIn(panel), FadeIn(ptitle), FadeIn(names), *[FadeIn(v) for v in vals.values()], run_time=1.0)

        DX = -2.35
        DYS = [0.2, -0.45, -1.1, -1.75]

        def dline(s, k, c=INK, size=22):
            return T(s, size=size, color=c).move_to([DX, DYS[k], 0], aligned_edge=LEFT)

        hl1 = SurroundingRectangle(VGroup(*srow[:4], *vrow[:4]), color=QC, buff=0.07, stroke_width=3)
        le = M("e^(s−m)", size=22, color=OC).move_to([LX, ye, 0], aligned_edge=RIGHT)
        e1 = VGroup(*[cell(f4(x), w=w, h=h, fill=heat(OC, x, 0, 1.3), size=22).move_to([xs(k), ye, 0])
                      for k, x in enumerate(E1)])
        self.sayq("块 1：最大值 2.0，m = 2.0，再算 e^(s−2.0)",
                  ([Create(hl1), setv("m", "2.0")], 0.8),
                  ([FadeIn(le), FadeIn(e1)], 0.8))
        d0 = dline(f"l = {f4(E1[0])} + {f4(E1[1])} + 1 + {f4(E1[3])} = {f4(L1)}", 0)
        d1 = dline(f"o = Σ e^(s−m)·v = {f4(O1)}", 1)
        self.say(f"l 是这四个数的和 {f4(L1)}，o 是它们和 v 的加权和 {f4(O1)}",
                 FadeIn(d0), FadeIn(d1), setv("l", f4(L1)), setv("o", f4(O1)), run_time=1.0)

        hl2 = SurroundingRectangle(VGroup(*srow[4:], *vrow[4:]), color=KC, buff=0.07, stroke_width=3)
        mx = SurroundingRectangle(srow[4], color=RED, buff=0.04, stroke_width=4)
        self.say("块 2 出现 3.1 > 2.0：m 换成 3.1，旧 l、o 的基准错了",
                 ReplacementTransform(hl1, hl2), Create(mx), setv("m", "3.1", RED), run_time=1.0)
        self.play_more(Indicate(vals["l"], color=OC), Indicate(vals["o"], color=OC), run_time=0.8)
        d2 = dline("e^(s−3.1) = e^(s−2.0) × e^(2.0−3.1)", 2)
        d3 = dline(f"α = e^(2.0−3.1) = {f4(ALPHA)}", 3, OC, size=24)
        self.say(f"换基准只差常数：旧量统一乘 α = e^(2.0−3.1) = {f4(ALPHA)}",
                 FadeIn(d2), FadeIn(d3), run_time=1.0, extra=0.8)
        e2 = VGroup(*[cell(f4(x), w=w, h=h, fill=heat(OC, x, 0, 1.3), size=22).move_to([xs(k + 4), ye, 0])
                      for k, x in enumerate(E2)])
        self.say("块 2 直接按新的最大值 3.1 算指数",
                 FadeIn(e2), run_time=1.0)
        d0b = dline(f"l = {f4(ALPHA)} × {f4(L1)} + {f4(L2B)} = {f4(L_FIN)}", 0, QC, size=24)
        self.say(f"合并分母：l = α × 旧 l + 块 2 的和 = {f4(L_FIN)}",
                 FadeOut(d0), FadeIn(d0b), setv("l", f4(L_FIN)), run_time=1.0, extra=0.5)
        d1b = dline(f"o = {f4(ALPHA)} × {f4(O1)} + ({f4(O2B)}) = {f4(O_FIN)}", 1, OC, size=24)
        self.say(f"合并输出：o = α × 旧 o + 块 2 的加权和 = {f4(O_FIN)}",
                 FadeOut(d1), FadeIn(d1b), setv("o", f4(O_FIN)), run_time=1.0, extra=0.5)

        d2b = dline(f"online：o ÷ l = {f4(O_FIN)} ÷ {f4(L_FIN)} = {f4(ONLINE)}", 2, VC, size=24)
        d3b = dline(f"一次性：softmax(s)·v = {f4(FULL)}", 3, VC, size=24)
        self.say(f"最后除一次：o ÷ l = {f4(ONLINE)}，和一次性 softmax 完全相同",
                 FadeOut(d2), FadeOut(d3), FadeIn(d2b), FadeIn(d3b), run_time=1.0, extra=0.8)
        w0 = dline(f"不乘 α：({f4(O1)} − {f4(-O2B)}) ÷ ({f4(L1)} + {f4(L2B)})", 0, RED)
        w1 = dline(f"= {f4(WRONG)}，完全错了", 1, RED, size=24)
        self.say(f"忘了乘 α 直接相加：得到 {f4(WRONG)}，错了",
                 FadeOut(d0b), FadeOut(d1b), FadeIn(w0), FadeIn(w1), run_time=1.0)
        self.wipe()

        fl = VGroup(T("m新 = max(m旧, 这一块的最大值)", size=28, color=RED),
                    T("l新 = e^(m旧−m新) · l旧 + Σ e^(s−m新)", size=28, color=QC),
                    T("o新 = e^(m旧−m新) · o旧 + Σ e^(s−m新) · v", size=28, color=OC),
                    T("全部块结束：O = o ÷ l，再存 L = m + log l", size=28, color=VC)).arrange(
            DOWN, buff=0.36, aligned_edge=LEFT).move_to([0, 1.15, 0])
        self.sayq("推广到多块就是这三行；o 是向量时每列乘同一个 α",
                  ([FadeIn(fl[0]), FadeIn(fl[1]), FadeIn(fl[2])], 1.0),
                  ([FadeIn(fl[3])], 0.6), extra=0.8)
        line = T("面试句：维护 m、l、o，最大值变了就把旧量乘 e^(m旧−m新)", size=26, color=OC, weight=BOLD)
        line.move_to([0, -1.55, 0])
        self.say("面试句：维护 m、l、o，最大值一变就把旧量乘 e^(m旧−m新)",
                 FadeIn(line, shift=UP * 0.15), run_time=0.8, extra=0.8)

    # ================================================================ 5
    def sec_tiled(self):
        self.section("分块前向：SRAM 里放什么", "5")
        code = [(0, "for i 遍历 Q 块："), (1, "读 Qi 进 SRAM"), (1, "m = −∞，l = 0，acc = 0"),
                (1, "for j 遍历 K/V 块："), (2, "读 Kj、Vj 进 SRAM"), (2, "Sij = Qi·Kjᵀ / √d"),
                (2, "online 更新 m、l、acc"), (1, "Oi = acc ÷ l，Li = m + log l"), (1, "写 Oi、Li 回 HBM")]
        cpanel = RoundedRectangle(corner_radius=0.12, width=5.25, height=4.7, stroke_color=LINE, stroke_width=2,
                                  fill_color=PANEL, fill_opacity=0.9).move_to([-3.95, 0.42, 0])
        lines = VGroup(*[T(s, size=22, color=INK2).move_to([-6.4 + 0.42 * ind, 2.42 - 0.5 * k, 0], aligned_edge=LEFT)
                         for k, (ind, s) in enumerate(code)])

        def act(*ks, c=OC):
            return [lines[k].animate.set_color(c) for k in ks]

        def dim(*ks):
            return [lines[k].animate.set_color(INK) for k in ks]

        hbm = RoundedRectangle(corner_radius=0.12, width=7.4, height=1.5, stroke_color=QC, stroke_width=2,
                               fill_color=QC, fill_opacity=0.1).move_to([2.8, 2.12, 0])
        hbm_l = T("HBM", size=24, color=QC, weight=BOLD).move_to([-0.4, 2.12, 0])

        def strip(c, x):
            return VGroup(*[Square(0.26, stroke_color=BG, stroke_width=1, fill_color=c, fill_opacity=0.75)
                            for _ in range(4)]).arrange(RIGHT, buff=0.04).move_to([x, 1.9, 0])

        gx4 = [0.75, 2.4, 4.05, 5.7]
        Qs, Ks, Vs, Os = strip(QC, gx4[0]), strip(KC, gx4[1]), strip(VC, gx4[2]), strip(PANEL2, gx4[3])
        Os.set_fill(PANEL2, opacity=1)
        hl = VGroup(*[T(n, size=22, color=c).move_to([x, 2.45, 0])
                      for n, c, x in zip(["Q", "K", "V", "O、L"], [QC, KC, VC, OC], gx4)])
        sram = RoundedRectangle(corner_radius=0.12, width=7.4, height=3.05, stroke_color=CYAN, stroke_width=2,
                                fill_color=CYAN, fill_opacity=0.08).move_to([2.8, -0.78, 0])
        sram_l = T("SRAM（一个 SM）", size=24, color=CYAN, weight=BOLD).move_to([-0.65, 0.42, 0], aligned_edge=LEFT)
        tQ = tile("Qi", QC, w=1.3).move_to([0.4, -0.2, 0])
        tK = tile("Kj", KC, w=1.3).move_to([2.0, -0.2, 0])
        tV = tile("Vj", VC, w=1.3).move_to([3.6, -0.2, 0])
        tS = tile("Sij", SC, w=1.3).move_to([5.3, -0.2, 0])
        tml = tile("m、l", RED, w=1.3).move_to([0.4, -1.08, 0])
        tacc = tile("acc", OC, w=1.3).move_to([2.0, -1.08, 0])
        self.say("分块：Q 切成行块，K 和 V 切成列块；HBM 里只放输入输出",
                 FadeIn(cpanel), FadeIn(lines), FadeIn(hbm), FadeIn(hbm_l), FadeIn(hl),
                 FadeIn(Qs), FadeIn(Ks), FadeIn(Vs), FadeIn(Os), FadeIn(sram), FadeIn(sram_l), run_time=1.2)

        q0 = Qs[0].copy()
        self.sayq("外层取一个 Qi 放进 SRAM，m、l、acc 清零",
                  ([*act(0, 1, 2), q0.animate.move_to(tQ)], 1.0),
                  ([FadeOut(q0), FadeIn(tQ), FadeIn(tml), FadeIn(tacc)], 0.6))
        k0, v0 = Ks[0].copy(), Vs[0].copy()
        self.sayq("内层依次搬入 Kj、Vj，在 SRAM 里算小块 Sij",
                  ([*dim(0, 1, 2), *act(3, 4, 5), k0.animate.move_to(tK), v0.animate.move_to(tV)], 1.0),
                  ([FadeOut(k0), FadeOut(v0), FadeIn(tK), FadeIn(tV), FadeIn(tS)], 0.6))
        self.sayq("用 online 更新合进状态，Sij 用完就丢",
                  ([*dim(3, 4, 5), *act(6), Indicate(tS, color=SC, scale_factor=1.12)], 0.8),
                  ([Indicate(tml, color=RED, scale_factor=1.1), Indicate(tacc, color=OC, scale_factor=1.1)], 0.7),
                  ([refade(tS, 0.25)], 0.4))
        steps = []
        for j in range(1, 4):
            steps.append(([refill(Ks[j], INK, 1), refill(Vs[j], INK, 1),
                           refill(Ks[j - 1], KC, 0.75), refill(Vs[j - 1], VC, 0.75),
                           refade(tS, 1), Indicate(tK, color=INK), Indicate(tV, color=INK)], 0.6))
            steps.append(([Indicate(tacc, color=OC, scale_factor=1.1), refade(tS, 0.25)], 0.45))
        self.sayq("j 往后走只换 Kj、Vj，Qi 和 acc 一直留在 SRAM",
                  ([*act(4, 5, 6), refill(Ks[0], INK, 1), refill(Vs[0], INK, 1)], 0.5),
                  *steps)
        oc = tacc.copy()
        self.sayq("扫完后 Oi = acc ÷ l，和 Li 一起写回 HBM，只写一次",
                  ([*dim(4, 5, 6), *act(7, 8), refill(Ks[3], KC, 0.75), refill(Vs[3], VC, 0.75)], 0.6),
                  ([oc.animate.scale(0.4).move_to(Os[0])], 0.9),
                  ([FadeOut(oc), Os[0].animate.set_fill(OC, opacity=0.9)], 0.4))
        fused = T("S、P 只在 SRAM 里出现", size=24, color=OC, weight=BOLD).move_to([-6.4, -2.25, 0], aligned_edge=LEFT)
        self.say("一个融合 kernel 算完：S、P 从没进过 HBM",
                 *dim(7, 8), FadeIn(fused), Indicate(hbm, color=QC, scale_factor=1.03), run_time=1.0, extra=0.5)
        bud = T(f"N=1024、块 64：共 {SRAM_USE_KB:.0f} KB ≤ 192 KB", size=24, color=CYAN).move_to([2.8, -1.62, 0])
        bud2 = T("中间量 48 KB；朴素的 S、P 要 8 MB", size=24, color=OC).move_to([2.8, -2.05, 0])
        self.sayq("N=1024、块 64：SRAM 里共 96 KB；朴素实现的 S、P 要 8 MB",
                  ([FadeIn(bud)], 0.8), ([FadeIn(bud2)], 0.8), extra=0.5)
        self.wipe()

        fa = T("FA 读写 = 读 Q 一遍 + 每个 Q 块读一遍 K、V + 写 O", size=24, color=INK).move_to([0, 2.45, 0])
        fb = T("= 2Nd + (N/Br) · 2Nd = 2Nd + 2N²d / Br", size=24, color=QC).move_to([0, 1.9, 0])
        self.say("数读写：Q 读一遍、O 写一遍，K、V 每个 Q 块重读一遍",
                 FadeIn(fa), FadeIn(fb), run_time=1.0)
        data = [("PyTorch 逐算子", EAGER, RED), ("理想三步实现", IDEAL, KC), ("FlashAttention", FA_NC, QC)]
        yb = [0.95, 0.3, -0.35]
        bars = VGroup()
        for (name, val, c), y in zip(data, yb):
            lab = T(name, size=22, color=INK).move_to([-2.6, y, 0], aligned_edge=RIGHT)
            r = hbar(val, EAGER, 6.8, c); r.move_to([-2.4 + r.width / 2, y, 0])
            v = M(f"{val:.0f} MB", size=22, color=INK).next_to(r, RIGHT, buff=0.15)
            bars.add(VGroup(lab, r, v))
        self.say(f"N=8192、块 128：FA {FA_NC:.0f} MB，理想三步 {IDEAL:.0f}，逐算子 {EAGER:.0f}",
                 *[GrowFromEdge(b[1], LEFT) for b in bars], *[FadeIn(b[0]) for b in bars],
                 *[FadeIn(b[2]) for b in bars], run_time=1.4, extra=0.5)
        n1 = T("比理想三步少 2Br/d = 2 倍：同样是 N² 量级", size=24, color=INK).move_to([0, -0.95, 0])
        n2 = T("Br ≈ M/d → 读写 Θ(N²d²/M)，M 是 SRAM 大小", size=24, color=QC).move_to([0, -1.5, 0])
        self.sayq("比理想三步只少 2Br/d = 2 倍；一般读写是 Θ(N²d²/M)",
                  ([FadeIn(n1)], 0.7), ([FadeIn(n2)], 0.7), extra=0.5)
        line = T("面试句：读写仍是 N²，但系数小；显存 O(N²) → O(N)", size=24, color=OC, weight=BOLD)
        line.move_to([0, -2.08, 0])
        self.say("面试句：读写仍是 N²，系数小；显存从 O(N²) 降到 O(N)",
                 FadeIn(line, shift=UP * 0.15), run_time=0.8, extra=0.6)

    # ================================================================ 6
    def sec_causal(self):
        self.section("因果 mask：整块跳过", "6")
        nb, sz, gap = NB, 0.48, 0.05
        cells = VGroup(*[Square(sz, stroke_color=LINE, stroke_width=1, fill_color=PANEL2, fill_opacity=1)
                         for _ in range(nb * nb)]).arrange_in_grid(nb, nb, buff=gap).move_to([-3.0, 0.32, 0])

        def C(i, j):
            return cells[i * nb + j]

        klab = T("K/V 块 j →", size=22, color=KC).next_to(cells, UP, buff=0.12)
        qlab = T("Q 块 i ↓", size=22, color=QC).next_to(cells, LEFT, buff=0.15).align_to(cells, UP)
        lower = [C(i, j) for i in range(nb) for j in range(nb) if j < i]
        diag = [C(i, i) for i in range(nb)]
        upper = [C(i, j) for i in range(nb) for j in range(nb) if j > i]
        assert len(lower) == 28 and len(diag) == 8 and len(upper) == 28
        self.say("因果 mask：query i 只看前 i 个 key，右上三角全是 −∞",
                 FadeIn(cells), FadeIn(klab), FadeIn(qlab), run_time=1.0)
        self.play_more(*[c.animate.set_fill("#3a3c4c") for c in upper], run_time=0.6)

        def leg(c, s, y, op=0.9):
            sqm = Square(0.36, stroke_width=0, fill_color=c, fill_opacity=op).move_to([-0.35, y, 0])
            return VGroup(sqm, T(s, size=24, color=INK).next_to(sqm, RIGHT, buff=0.2))

        l1 = leg(QC, "对角线下方：整块算，不用 mask", 2.25)
        l2 = leg(RED, "对角线上：块内 mask", 1.6)
        l3 = leg("#3a3c4c", "右上方：整块跳过", 0.95, op=1)
        l3[0].set_stroke(LINE, width=1.5)
        self.sayq("按块分三类：下方整块算，对角块做块内 mask",
                  ([*[c.animate.set_fill(QC, opacity=0.75) for c in lower], FadeIn(l1)], 0.9),
                  ([*[c.animate.set_fill(RED, opacity=0.85) for c in diag], FadeIn(l2)], 0.9))
        cur = 5
        rb = SurroundingRectangle(VGroup(*[C(cur, j) for j in range(nb)]), color=OC, buff=0.04, stroke_width=3)
        scan = [([Indicate(C(cur, j), color=OC, scale_factor=1.25)], 0.3) for j in range(cur + 1)]
        stop = T("到对角线就停", size=22, color=OC).next_to(rb, DOWN, buff=0.1).align_to(C(cur, cur + 1), LEFT)
        stop.move_to([C(cur, cur + 1).get_center()[0] + 0.85, C(cur, 0).get_center()[1] - 0.47, 0])
        self.sayq("右上方整块跳过：不读 K、V 也不算，扫到对角线就停",
                  ([FadeIn(l3), Create(rb)], 0.6), *scan)
        n1 = T("8×8 块：只算 36 块，跳过 28 块", size=24, color=INK).move_to([-0.35, 0.15, 0], aligned_edge=LEFT)
        n2 = T("N=8192、块 128：4096 块只算 2080 块", size=24, color=INK).move_to([-0.35, -0.42, 0], aligned_edge=LEFT)
        n3 = T(f"HBM 读写：{FA_NC:.0f} MB → {FA_C:.0f} MB", size=24, color=VC).move_to([-0.35, -0.99, 0], aligned_edge=LEFT)
        n4 = T(f"比 PyTorch 逐算子少 {EAGER / FA_C:.1f} 倍", size=24, color=VC).move_to([-0.35, -1.52, 0], aligned_edge=LEFT)
        self.sayq("8×8 块只算 36 块；N=8192 时 4096 块只算 2080 块",
                  ([FadeIn(n1)], 0.6), ([FadeIn(n2)], 0.6))
        self.sayq(f"读写 {FA_NC:.0f} 降到 {FA_C:.0f} MB，比逐算子少 {EAGER / FA_C:.1f} 倍，计算也约减半",
                  ([FadeIn(n3)], 0.6), ([FadeIn(n4)], 0.6), extra=0.5)
        mis = T("误解：省一半来自因果结构，非因果时一块都跳不了", size=24, color=OC, weight=BOLD)
        mis.move_to([0.0, -2.2, 0])
        self.say("误解：这一半是因果结构送的，非因果时一块都跳不了",
                 FadeIn(mis, shift=UP * 0.15), run_time=0.8, extra=0.6)

    # ================================================================ 7
    def sec_backward(self):
        self.section("反向：不存 P，存 L 再重算", "7")
        Pg = sq_grid(7, 7, 0.24, PURPLE, buff=0.02).move_to([-4.6, 1.35, 0])
        pl1 = T("标准：存 N×N 的 P", size=24, color=INK).move_to([-4.6, 0.1, 0])
        pl2 = T("每头 128 MB", size=24, color=PURPLE).move_to([-4.6, -0.4, 0])
        self.say("反向要用 P：标准实现存下 N×N 的 P，每头 128 MB",
                 FadeIn(Pg), FadeIn(pl1), FadeIn(pl2), run_time=1.0)
        Lc = sq_grid(7, 1, 0.24, OC, buff=0.02).move_to([-1.3, 1.35, 0])
        ll1 = T("FA：只存 O 和 L", size=24, color=INK).move_to([-1.3, 0.1, 0])
        ll2 = T("L 每行 1 个数：32 KB", size=24, color=OC).move_to([-1.3, -0.4, 0])
        self.say("FA 不存 P，只存 O 和每行一个数 L = m + log l",
                 FadeIn(Lc), FadeIn(ll1), FadeIn(ll2), run_time=1.0)
        ex = VGroup(T("L = m + log l", size=24, color=OC),
                    M(f"= 3.1 + log {f4(L_FIN)} = {f4(LSE)}", size=22, color=INK),
                    T("p = e^(s − L)", size=24, color=OC),
                    M(f"e^(3.1 − {f4(LSE)}) = {f4(P5)}", size=22, color=INK)).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        ex.move_to([0.95, 1.1, 0], aligned_edge=LEFT)
        self.sayq(f"第 4 节那一行：L = 3.1 + log {f4(L_FIN)} = {f4(LSE)}",
                  ([FadeIn(ex[0]), FadeIn(ex[1])], 0.8))
        chk = T(f"= 一次性 softmax 里的 {P_FULL[4]:.3f}", size=22, color=VC).next_to(ex, DOWN, buff=0.22).align_to(ex, LEFT)
        self.sayq(f"任一概率一步还原：e^(3.1 − {f4(LSE)}) = {f4(P5)}",
                  ([FadeIn(ex[2]), FadeIn(ex[3])], 0.8), ([FadeIn(chk)], 0.5), extra=0.5)
        self.wipe()

        fx = -6.3
        g1 = T("① 重算：Pij = exp(Qi·Kjᵀ/√d − Li)", size=24, color=OC).move_to([fx, 2.45, 0], aligned_edge=LEFT)
        g2 = T("② dV = Pᵀ·dO，dP = dO·Vᵀ", size=24, color=INK).move_to([fx, 1.9, 0], aligned_edge=LEFT)
        g3 = T("③ dS = P ⊙ (dP − D)，D = 每行 Σ P·dP", size=24, color=INK).move_to([fx, 1.35, 0], aligned_edge=LEFT)
        g3b = T("D = Σ P·(dO·v) = dO·(Σ P·v) = 每行 Σ dO ⊙ O", size=24, color=VC).move_to(
            [fx + 0.55, 0.8, 0], aligned_edge=LEFT)
        g4 = T("④ dQ = dS·K/√d，dK = dSᵀ·Q/√d", size=24, color=INK).move_to([fx, 0.25, 0], aligned_edge=LEFT)
        g5 = T("和 autograd 对比：误差 ≤ 2.5e-6", size=24, color=VC).move_to([fx + 0.55, -0.3, 0], aligned_edge=LEFT)
        self.sayq("反向按块走：用 Q、K、L 重算 Pij，再算 dV 和 dP",
                  ([FadeIn(g1)], 0.7), ([FadeIn(g2)], 0.7))
        self.say("softmax 反向：dS = P ⊙ (dP − D)，D 是每行 Σ P·dP",
                 FadeIn(g3), run_time=0.8)
        self.say("D 不要整行 P：它就是每行 dO 和 O 的点积",
                 FadeIn(g3b), run_time=0.8, extra=0.8)
        self.sayq("再算 dQ、dK；和 autograd 对比误差 ≤ 2.5e-6",
                  ([FadeIn(g4)], 0.7), ([FadeIn(g5)], 0.6))
        c1 = T(f"代价：反向 FLOPs {FL_BWD_STD}N²d → {FL_BWD_FA}N²d，多算一次 QKᵀ", size=24, color=RED).move_to(
            [fx, -0.95, 0], aligned_edge=LEFT)
        c2 = T("换来：不存 P；N=512 时存的从 1.6 MB → 514 KB", size=24, color=VC).move_to(
            [fx, -1.55, 0], aligned_edge=LEFT)
        self.sayq("代价：反向 FLOPs 8N²d → 10N²d；换来不存 N² 的 P",
                  ([FadeIn(c1)], 0.7), ([FadeIn(c2)], 0.7), extra=0.5)
        line = T("面试句：反向用 L 按块重算 P，以算换存", size=26, color=OC, weight=BOLD).move_to([0, -2.25, 0])
        self.say("面试句：反向用 L 按块重算 P，以算换存",
                 FadeIn(line, shift=UP * 0.15), run_time=0.8, extra=0.6)

    # ================================================================ 8
    def sec_fa2(self):
        self.section("FlashAttention-2 与常见误解", "8")
        items = VGroup(T("① 循环顺序", size=26, color=INK2, weight=BOLD),
                       T("② 少做非矩阵乘", size=26, color=INK2, weight=BOLD),
                       T("③ 沿序列并行", size=26, color=INK2, weight=BOLD))
        for k, it in enumerate(items):
            it.move_to([-6.35, 1.9 - 1.3 * k, 0], aligned_edge=LEFT)
        gain = T("A100 上约快 2 倍，达到峰值的 50%～70%", size=24, color=VC).move_to([-6.35, -2.15, 0], aligned_edge=LEFT)
        self.say("FA2 改了三处，A100 上比 FA1 约快 2 倍",
                 FadeIn(items), FadeIn(gain), run_time=1.0)
        RX = -2.45
        r1 = VGroup(T("FA1：外层 K/V 块，内层 Q 块", size=24, color=INK),
                    T("每轮都把 Oi、l、m 读出、更新、写回 HBM", size=24, color=RED)).arrange(
            DOWN, buff=0.22, aligned_edge=LEFT).move_to([RX, 1.75, 0], aligned_edge=LEFT)
        r2 = VGroup(T("FA2：外层 Q 块，内层 K/V 块", size=24, color=INK),
                    T("Oi、l、m 留在片上，结束时只写一次", size=24, color=VC)).arrange(
            DOWN, buff=0.22, aligned_edge=LEFT).move_to([RX, 0.25, 0], aligned_edge=LEFT)
        self.say("① FA1 外层是 K/V 块：每轮都要把 Oi、l、m 读出再写回",
                 items[0].animate.set_color(OC), FadeIn(r1), run_time=1.0)
        self.say("FA2 把 Q 块放外层：Oi 留在片上，最后只写一次",
                 FadeIn(r2), run_time=1.0)
        lab1 = T("矩阵乘（Tensor Core）", size=24, color=INK).move_to([RX, 2.3, 0], aligned_edge=LEFT)
        bm = hbar(PEAK_TF, PEAK_TF, 6.2, QC); bm.move_to([RX + bm.width / 2, 1.75, 0])
        vm = M("312 TFLOPS", size=22, color=INK).next_to(bm, RIGHT, buff=0.12)
        lab2 = T("其他 FP32 运算（exp、除法、max）", size=24, color=INK).move_to([RX, 1.05, 0], aligned_edge=LEFT)
        bn = hbar(NONMM_TF, PEAK_TF, 6.2, RED); bn.move_to([RX + bn.width / 2, 0.5, 0])
        vn = M("19.5 TFLOPS", size=22, color=INK).next_to(bn, RIGHT, buff=0.12)
        self.say("② 矩阵乘 312 TFLOPS，其他运算只有 19.5，贵 16 倍",
                 FadeOut(r1), FadeOut(r2), items[0].animate.set_color(INK2), items[1].animate.set_color(OC),
                 FadeIn(lab1), GrowFromEdge(bm, LEFT), FadeIn(vm), FadeIn(lab2), GrowFromEdge(bn, LEFT), FadeIn(vn),
                 run_time=1.2)
        assert vm.get_right()[0] < 6.6
        r3 = VGroup(T("所以每块不除 l，全部结束才除一次", size=24, color=OC),
                    T("反向也只存 L 一个数，不存 m 和 l", size=24, color=OC)).arrange(
            DOWN, buff=0.22, aligned_edge=LEFT).move_to([RX, -0.55, 0], aligned_edge=LEFT)
        self.say("所以每块不除 l，最后才除一次；反向只存 L",
                 FadeIn(r3), run_time=1.0)

        smg = sq_grid(9, 12, 0.24, PANEL2, op=1, buff=0.06).move_to([0.75, -0.2, 0])
        for k in range(32):
            smg[k].set_fill(QC, opacity=0.9)
        t1 = T("batch 1 × 32 头 = 32 个线程块", size=24, color=INK).move_to([RX, 2.2, 0], aligned_edge=LEFT)
        sm1 = T("108 个 SM", size=24, color=INK).move_to([3.25, 0.35, 0], aligned_edge=LEFT)
        sm2 = T("只有 32 个在干活", size=24, color=RED).move_to([3.25, -0.2, 0], aligned_edge=LEFT)
        self.say("③ batch 1、32 个头只有 32 个线程块，108 个 SM 大多闲着",
                 FadeOut(lab1), FadeOut(bm), FadeOut(vm), FadeOut(lab2), FadeOut(bn), FadeOut(vn), FadeOut(r3),
                 items[1].animate.set_color(INK2), items[2].animate.set_color(OC),
                 FadeIn(t1), FadeIn(smg), FadeIn(sm1), FadeIn(sm2), run_time=1.2)
        t2 = T("再按 Q 块切：64 块 × 32 头 = 2048 个线程块", size=24, color=VC).move_to([RX, 2.2, 0], aligned_edge=LEFT)
        sm2b = T("全部有活干", size=24, color=VC).move_to([3.25, -0.2, 0], aligned_edge=LEFT)
        self.say("FA2 再按 Q 块切：64 × 32 = 2048 个线程块，SM 吃满",
                 Transform(t1, t2), Transform(sm2, sm2b),
                 *[smg[k].animate.set_fill(QC, opacity=0.9) for k in range(32, 108)], run_time=1.2)
        self.wipe()

        cards = [
            ("误解 1：FlashAttention 是近似注意力", "其实是精确注意力：和朴素实现只差 3e-7，是浮点舍入"),
            ("误解 2：FlashAttention 减少了 FLOPs", "前向仍是 4N²d，反向因为重算还多 2N²d"),
            ("误解 3：FlashAttention 把 O(N²) 变成 O(N)", "只有显存是 O(N)；计算仍是 O(N²d)，读写仍是 N² 量级"),
        ]
        cm = VGroup()
        for k, (a, b) in enumerate(cards):
            g_ = VGroup(T(a, size=26, color=RED, weight=BOLD), T(b, size=24, color=VC)).arrange(
                DOWN, buff=0.18, aligned_edge=LEFT)
            fr = RoundedRectangle(corner_radius=0.12, width=12.6, height=1.3, stroke_color=LINE, stroke_width=2,
                                  fill_color=PANEL, fill_opacity=0.95)
            g_.move_to(fr).align_to(fr, LEFT).shift(RIGHT * 0.35)
            cm.add(VGroup(fr, g_).move_to([0, 2.15 - 1.5 * k, 0]))
        self.say("误解 1：FA 是近似。其实是精确的，差 3e-7 只是浮点舍入",
                 FadeIn(cm[0], shift=UP * 0.15), run_time=0.8, extra=0.5)
        self.say("误解 2：FA 减少 FLOPs。前向仍是 4N²d，反向还多算",
                 FadeIn(cm[1], shift=UP * 0.15), run_time=0.8, extra=0.5)
        self.say("误解 3：FA 是 O(N)。只有显存是 O(N)，计算仍是 O(N²d)",
                 FadeIn(cm[2], shift=UP * 0.15), run_time=0.8, extra=0.5)
        self.wipe()

        iv = card("面试官问：FlashAttention 为什么快？", [
            ("① 瓶颈在访存：N² 的 S、P 来回进出 HBM", INK),
            ("② 分块 + online softmax：S、P 只在 SRAM，一个 kernel 算完", INK),
            ("③ 反向只存 L = m + log l，按块重算 P，以算换存", INK),
            ("④ 精确、FLOPs 不变；读写 Θ(N²d²/M)，显存 O(N)", INK),
        ], OC, size=26).move_to([0, 0.25, 0])
        self.sayq("面试这样答：先讲访存瓶颈，再讲分块和 online softmax",
                  ([FadeIn(iv[0]), FadeIn(iv[1][0])], 0.6),
                  ([FadeIn(iv[1][1]), FadeIn(iv[1][2])], 0.8))
        self.sayq("最后补反向重算，以及精确、FLOPs 不变",
                  ([FadeIn(iv[1][3]), FadeIn(iv[1][4])], 0.8), extra=1.0)
