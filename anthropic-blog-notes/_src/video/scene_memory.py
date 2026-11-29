import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../explainer-videos/_src")))
from common import *
import numpy as np

# ---------------------------------------------------------------- numbers quoted from the article
# "The components of agent memory" (Anthropic, 2026-11-06)
POKE_S37_FILES, POKE_S37_DIRS, POKE_S37_CHARS, POKE_S37_BADGES = 413, 225, 977_930, 1
POKE_F5_FILES, POKE_F5_CHARS, POKE_F5_BADGES = 10, 43_406, 4          # 9 files in 2 folders + global.md
assert 9 + 1 == POKE_F5_FILES
ONLY_FAIL = [("Opus 5", -0.234), ("Opus 4.7", -0.150), ("Sonnet 4.6", -0.020)]   # change in memory gain
CERULEAN_AT = "1,935"
WIKI_FILES, WIKI_TOK = "约 35 万", "约 4.2 亿"                                     # ~350,000 files, ~420M tokens
WIKI_2 = (103, 766); WIKI_128 = (222, 12_893)
WIKI_ONLY = (13, 48); WIKI_SEARCH = (54, 61); SEARCH_ONLY = 53
MERGER_WIKI, MERGER_SEARCH = 87, 73
BLOAT_IN, BLOAT_OUT = 115, 203
assert round(BLOAT_OUT / BLOAT_IN, 2) == 1.77


def tint(c, t):
    return interpolate_color(ManimColor(PANEL2), ManimColor(c), t)


def fit(m, w):
    if m.width > w:
        m.scale_to_fit_width(w)
    return m


def layer(w, h, color, title, sub, tsize=22, ssize=18):
    r = RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=0.16)
    a = fit(T(title, size=tsize, color=INK, weight=BOLD), w * 0.9)
    b = fit(T(sub, size=ssize, color=INK2), w * 0.9)
    tx = VGroup(a, b).arrange(DOWN, buff=0.1).move_to(r)
    return VGroup(r, tx)


def ncard(lines, color, w, size=20, title=None, tcolor=None):
    """A note / file card: rounded panel with a coloured left stripe and text lines."""
    rows = VGroup(*[fit(T(s, size=size, color=c), w - 0.5) for s, c in lines]).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
    if title:
        tt = T(title, size=size - 2, color=tcolor or color, weight=BOLD)
        rows = VGroup(tt, rows).arrange(DOWN, buff=0.16, aligned_edge=LEFT)
    h = rows.height + 0.4
    r = RoundedRectangle(corner_radius=0.1, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=PANEL, fill_opacity=1.0)
    stripe = Rectangle(width=0.09, height=h - 0.16, stroke_width=0, fill_color=color, fill_opacity=1).move_to(
        r.get_left() + RIGHT * 0.14)
    rows.move_to(r).align_to(r, LEFT).shift(RIGHT * 0.3)
    return VGroup(r, stripe, rows)


def darrow(a, b, color=INK2, sw=2.5):
    ar = Arrow(a, b, color=color, buff=0.08, stroke_width=sw, max_tip_length_to_length_ratio=0.2, tip_length=0.16)
    return DashedVMobject(ar, num_dashes=14, dashed_ratio=0.6)


class MemoryScene(Explainer):
    VIDEO_NAME = "memory"

    def sayx(self, text, *anims, after=0.0, run_time=None):
        rt = run_time if run_time is not None else (1.2 if anims else 0.3)
        self.say(text, *anims, run_time=run_time, hold=max(rt + 0.1, reading_time(text) - after))

    def hold(self, t):
        self.wait(t)
        if self.caps:
            s_, e_, t_ = self.caps[-1]
            self.caps[-1] = (s_, self.renderer.time, t_)

    def construct(self):
        self.title_card("Agent 记忆的组成", "向前生活时写笔记，向后回看时去做梦", tag="Anthropic 博客 · 讲解视频")
        self.part_why()
        self.part_layers()
        self.part_online()
        self.part_dream()
        self.part_tradeoff()
        self.end_card([
            "写记忆是在预测未来：在线写笔记靠模型判断显著性",
            "四层：transcript → 笔记 → wiki → 注入上下文",
            "写多了拖垮主任务，写错了被后续会话当真",
            "dreaming 对照原始记录纠错、建 wiki，要花算力",
        ])

    # ================================================================ 1
    def part_why(self):
        self.section("为什么难：向前生活，向后理解", "1")
        labels = ["打开仓库", "测试报错", "格式偏好", "改了配置", "测试通过", "？", "？", "？"]
        later = ["格式又错", "提交代码", "收尾"]
        bw, bh, gap = 1.3, 0.62, 0.2
        x0 = -(8 * bw + 7 * gap) / 2 + bw / 2
        ev = VGroup()
        for i, s in enumerate(labels):
            fut = i >= 5
            r = RoundedRectangle(corner_radius=0.08, width=bw, height=bh, stroke_color=MUTED if fut else XC, stroke_width=1.5,
                                 fill_color=PANEL2, fill_opacity=1)
            t = fit(T(s, size=18, color=MUTED if fut else INK), bw * 0.88).move_to(r)
            ev.add(VGroup(r, t).move_to([x0 + i * (bw + gap), 1.5, 0]))
        now_x = (ev[4].get_right()[0] + ev[5].get_left()[0]) / 2
        now = VGroup(DashedLine([now_x, 2.15, 0], [now_x, 0.85, 0], color=OC, stroke_width=3),
                     T("此刻", size=20, color=OC).move_to([now_x, 2.4, 0]))
        fwd = arrow([-5.8, 0.6, 0], [5.8, 0.6, 0], color=QC, sw=3)
        fwd_l = T("必须向前生活", size=20, color=QC).move_to([-4.6, 0.3, 0])
        tag = T("示意", size=18, color=MUTED).move_to([5.9, 2.4, 0])
        self.say("Kierkegaard：人生要向后理解，却得向前去过。",
                 LaggedStart(*[FadeIn(e, shift=RIGHT * 0.2) for e in ev], lag_ratio=0.12),
                 GrowArrow(fwd), FadeIn(fwd_l), FadeIn(now), FadeIn(tag), run_time=2.0)

        note = ncard([("改了配置", INK), ("测试通过", INK)], VC, 3.2, size=20, title="此刻写下的笔记")
        note.move_to([-1.6, -1.35, 0])
        picks = [ev[3].copy(), ev[4].copy()]
        fut_new = VGroup()
        for k, s in enumerate(later):
            e = ev[5 + k]
            r = e[0].copy().set_stroke(XC)
            t = fit(T(s, size=18, color=INK), bw * 0.88).move_to(r)
            fut_new.add(VGroup(r, t))
        back = CurvedArrow(ev[5].get_top() + UP * 0.05, ev[2].get_top() + UP * 0.05, angle=PI / 3, color=RED,
                           stroke_width=3, tip_length=0.18)
        miss = T("要用的是这条，当时没记", size=20, color=RED).move_to([3.4, -0.9, 0])
        miss_ar = arrow(miss.get_left() + LEFT * 0.05, ev[2].get_bottom() + DOWN * 0.05, color=RED, sw=2)
        back_l = T("向后才看懂", size=20, color=RED).move_to([0.9, 2.75, 0])
        self.sayx("写记忆也一样：此刻就得决定记哪条，哪条重要却要事后才知道。",
                  FadeIn(note[0]), FadeIn(note[1]), FadeIn(note[2][0]),
                  picks[0].animate.move_to(note[2][1][0]).set_opacity(0),
                  picks[1].animate.move_to(note[2][1][1]).set_opacity(0), run_time=1.2, after=2.4)
        self.play_more(FadeIn(note[2][1]), run_time=0.4)
        self.play_more(*[Transform(ev[5 + k], fut_new[k]) for k in range(3)], now.animate.shift(RIGHT * (bw + gap)),
                       run_time=0.8)
        self.play_more(Create(back), FadeIn(back_l), FadeIn(miss), GrowArrow(miss_ar),
                       ev[2][0].animate.set_stroke(RED, width=3), run_time=1.2)
        self.wipe()

        # ---- hippocampus / neocortex vs transcript / dreaming
        def row(y, items, colors, mid_label, mid_color):
            bs = VGroup(*[layer(3.3, 0.95, c, a, b, tsize=21, ssize=17) for (a, b), c in zip(items, colors)])
            xs = [-4.3, -0.4, 4.3]
            for b_, x in zip(bs, xs):
                b_.move_to([x, y, 0])
            a1 = arrow(bs[0].get_right(), bs[1].get_left(), color=INK2)
            a2 = CurvedArrow(bs[1].get_right() + UP * 0.12, bs[2].get_left() + UP * 0.12, angle=-PI / 4,
                             color=mid_color, stroke_width=3, tip_length=0.18)
            ml = fit(T(mid_label, size=18, color=mid_color), 2.5).move_to([1.95, y + 0.85, 0])
            return VGroup(bs, a1, a2, ml)

        hum = row(1.55, [("白天的经历", "源源不断"), ("海马体 hippocampus", "当下快速记录"), ("新皮层 neocortex", "长期知识")],
                  [XC, CYAN, PURPLE], "睡眠 / 静息时回放 replay", CYAN)
        agt = row(-1.2, [("会话 session", "边做边产生"), ("原始记录 transcript", "实时、完整"), ("整理过的记忆", "笔记 · wiki · 注入")],
                  [XC, QC, VC], "空闲时 dreaming 回读", OC)
        hl = T("人脑", size=22, color=CYAN, weight=BOLD).move_to([-5.9, 2.45, 0])
        al = T("Agent", size=22, color=OC, weight=BOLD).move_to([-5.85, -0.3, 0])
        stc = T("sleep-time compute（Letta 与 UC Berkeley 提出）", size=18, color=MUTED).move_to([1.9, -2.2, 0])
        self.sayx("人脑靠海马体当下记、睡眠时回放；Agent 先记 transcript，空闲时 dreaming。",
                  FadeIn(hl), FadeIn(hum[0][0]), GrowArrow(hum[1]), FadeIn(hum[0][1]),
                  Create(hum[2]), FadeIn(hum[3]), FadeIn(hum[0][2]), run_time=1.8, after=6.0)
        self.play_more(FadeIn(al), FadeIn(agt[0][0]), GrowArrow(agt[1]), FadeIn(agt[0][1]),
                       Create(agt[2]), FadeIn(agt[3]), FadeIn(agt[0][2]), FadeIn(stc), run_time=1.8)
        self.hold(1.2)
        self.wipe()

    # ================================================================ 2
    def build_stack(self, cx=-1.9, top=2.3, h=0.92, gap=0.14, ws=(4.4, 5.4, 6.4, 7.4)):
        spec = [("注入上下文 injected context", "每个会话开头直接加载", OC),
                ("记忆表示 representations（如 wiki）", "把笔记连成地图", PURPLE),
                ("记忆笔记 memory notes", "Claude 写下的显著观察", VC),
                ("原始记录 transcripts", "可搜索的完整事件日志", XC)]
        st = VGroup()
        for i, ((a, b, c), w) in enumerate(zip(spec, ws)):
            st.add(layer(w, h, c, a, b).move_to([cx, top - i * (h + gap), 0]))
        return st

    def part_layers(self):
        self.section("四层记忆层级", "2")
        st = self.build_stack()
        self.st = st
        self.say("从下往上四层：原始记录、笔记、表示（如 wiki）、注入上下文。",
                 LaggedStart(*[FadeIn(st[i], shift=UP * 0.25) for i in (3, 2, 1, 0)], lag_ratio=0.35), run_time=2.6)

        # session with a context window strip
        sess = RoundedRectangle(corner_radius=0.14, width=2.9, height=2.2, stroke_color=QC, stroke_width=2,
                                fill_color=QC, fill_opacity=0.08).move_to([4.75, 1.2, 0])
        sl = T("新会话", size=22, color=QC, weight=BOLD).move_to(sess.get_top() + DOWN * 0.32)
        cells = VGroup(*[Rectangle(width=0.2, height=0.36, stroke_color=LINE, stroke_width=1, fill_color=PANEL2,
                                   fill_opacity=1) for _ in range(10)]).arrange(RIGHT, buff=0.03)
        cells.move_to(sess.get_center() + DOWN * 0.05)
        cwl = T("上下文窗口", size=18, color=INK2).next_to(cells, DOWN, buff=0.15)
        inj = arrow(st[0].get_right(), [sess.get_left()[0], st[0].get_center()[1], 0], color=OC, sw=4)
        injl = T("每次都加载", size=18, color=OC).next_to(inj, UP, buff=0.08)
        fill_inj = [cells[i].animate.set_fill(OC, opacity=0.85) for i in range(3)]
        self.say("最顶层每个会话开头直接注入，不用搜，甚至不用知道它存在。",
                 FadeIn(sess), FadeIn(sl), FadeIn(cells), FadeIn(cwl), GrowArrow(inj), FadeIn(injl), *fill_inj,
                 run_time=1.6)

        tx = sess.get_left()[0]
        das = VGroup(*[darrow(st[i].get_right(), [tx + 0.25, sess.get_bottom()[1] + 0.05, 0], color=st[i][0].get_stroke_color())
                       for i in (1, 2, 3)])
        dl = T("需要时才读 / 搜", size=18, color=INK2).move_to([4.75, -0.55, 0])
        up = VGroup(T("越往上：越精炼、越常被读、越占 token", size=20, color=OC),
                    T("越往下：越全、越接近事实、只能搜", size=20, color=XC)).arrange(RIGHT, buff=0.6).move_to([0, -2.2, 0])
        fit(up, 12.8)
        self.say("其余层用时才读或搜；越往上越精炼越贵，下层是上层的 ground truth。",
                 *[Create(d) for d in das], FadeIn(dl), FadeIn(up, shift=UP * 0.2),
                 *[cells[i].animate.set_fill(VC, opacity=0.5) for i in (5, 6)], run_time=1.8)
        self.wipe()

    # ================================================================ 3
    def part_online(self):
        self.section("在线写笔记：靠模型判断显著性", "3")
        card = ncard([("规则：……", INK), ("怎么知道它是对的：……", INK), ("踩过的陷阱：……", INK)], VC, 5.2, size=22,
                     title="一条闭环的记忆笔记")
        card.move_to([-2.6, 0.9, 0])
        src = T("Opus 5 在 CL-Bench 上的笔记结构（据原文描述）", size=18, color=MUTED).next_to(card, DOWN, buff=0.2)
        fut = VGroup(*[RoundedRectangle(corner_radius=0.1, width=1.3, height=0.8, stroke_color=QC, stroke_width=2,
                                        fill_color=QC, fill_opacity=0.1) for _ in range(3)]).arrange(DOWN, buff=0.25)
        fut.move_to([3.9, 0.9, 0])
        ftx = VGroup(*[T(f"未来会话 {i + 1}", size=18, color=INK).move_to(fut[i]) for i in range(3)])
        for t in ftx:
            fit(t, 1.2)
        ars = VGroup(*[arrow(card.get_right(), fut[i].get_left(), color=VC, sw=2.5) for i in range(3)])
        bet = T("赌：它们会用到，而且不用再验证", size=20, color=VC).move_to([2.7, -1.15, 0])
        self.say("写记忆是预测：写下一条规则，就是赌未来还会用到它。",
                 FadeIn(card, shift=RIGHT * 0.2), FadeIn(src), FadeIn(fut), FadeIn(ftx),
                 LaggedStart(*[GrowArrow(a) for a in ars], lag_ratio=0.25), FadeIn(bet), run_time=1.8)
        self.wipe()

        # ---- Pokémon: 413 files vs 10 files
        sq, g = 0.115, 0.03
        tiny = VGroup(*[Square(sq, stroke_width=0, fill_color=RED, fill_opacity=0.55) for _ in range(POKE_S37_FILES)])
        tiny.arrange_in_grid(rows=18, cols=23, buff=g)
        tiny.move_to([-3.4, 0.75, 0])
        assert 18 * 23 >= POKE_S37_FILES
        lt = T("Sonnet 3.7：什么都记", size=22, color=RED, weight=BOLD).next_to(tiny, UP, buff=0.18)
        ls = VGroup(T(f"{POKE_S37_FILES} 个文件 · {POKE_S37_DIRS} 个文件夹", size=20, color=INK),
                    T(f"徽章 × {POKE_S37_BADGES}", size=20, color=OC)).arrange(RIGHT, buff=0.5).next_to(tiny, DOWN, buff=0.2)
        stamp = T("约第 10,000 步时的记忆目录（原文数据）", size=18, color=MUTED).move_to([0, -2.4, 0])
        self.say("宝可梦里，Sonnet 3.7 什么都记：413 个文件、225 个文件夹。",
                 FadeIn(lt), LaggedStart(*[FadeIn(s) for s in tiny], lag_ratio=0.004), FadeIn(ls), FadeIn(stamp),
                 run_time=2.2)

        names = ["global.md", "locations/ 1", "locations/ 2", "locations/ 3", "locations/ 4",
                 "gameplay/ 1", "gameplay/ 2", "gameplay/ 3", "gameplay/ 4", "gameplay/ 5"]
        fcards = VGroup()
        for i, n in enumerate(names):
            c = OC if i == 0 else (CYAN if n.startswith("loc") else VC)
            r = RoundedRectangle(corner_radius=0.06, width=1.45, height=0.42, stroke_color=c, stroke_width=1.5,
                                 fill_color=c, fill_opacity=0.18)
            t = fit(M(n, size=16, color=INK), 1.3).move_to(r)
            fcards.add(VGroup(r, t))
        fcards.arrange_in_grid(rows=5, cols=2, buff=(0.15, 0.12)).move_to([3.4, 0.75, 0])
        assert len(fcards) == POKE_F5_FILES
        rt_ = T("Fable 5：挑着记", size=22, color=VC, weight=BOLD).move_to([3.4, lt.get_center()[1], 0])
        rs = VGroup(T(f"{POKE_F5_FILES} 个文件", size=20, color=INK),
                    T(f"徽章 × {POKE_F5_BADGES}", size=20, color=OC)).arrange(RIGHT, buff=0.5).move_to([3.4, ls.get_center()[1], 0])
        dash = T("仪表盘：目标 + 计划 + 用记忆的规则", size=17, color=OC).next_to(fcards, RIGHT, buff=0.12)
        dash.next_to(fcards[0], UP, buff=0.12).align_to(fcards[0], LEFT)
        sal = T("只记屏幕上读不到的：策略、计划、验证过的规则", size=18, color=VC).move_to([3.4, -1.95, 0])
        self.say("Fable 5 只有 10 个文件，只记屏幕上读不到的策略和规则；4 枚徽章对 1 枚。",
                 FadeIn(rt_), LaggedStart(*[FadeIn(c, shift=UP * 0.1) for c in fcards], lag_ratio=0.1),
                 FadeIn(rs), FadeIn(sal), run_time=1.8)

        # churn: 6 created, 9 deleted, 0 game actions
        rng = np.random.default_rng(7)
        idx = rng.choice(POKE_S37_FILES, 9, replace=False)
        newsq = VGroup(*[Square(sq, stroke_width=0, fill_color=OC, fill_opacity=0.95) for _ in range(6)])
        for k, s in enumerate(newsq):
            s.move_to(tiny[POKE_S37_FILES - 1 - k * 5])
        churn = VGroup(T("17 步内：新建 6 个、删除 9 个文件", size=20, color=OC),
                       T("游戏里的动作：0", size=20, color=RED, weight=BOLD)).arrange(DOWN, buff=0.12)
        churn_bg = BackgroundRectangle(churn, color=BG, fill_opacity=0.92, buff=0.15)
        VGroup(churn_bg, churn).move_to(tiny.get_center())
        self.sayx("写多了：状态一直变，记录不断过时；有 17 步只在改文件，游戏一步没动。",
                  *[tiny[i].animate.set_fill(MUTED, opacity=0.2) for i in idx],
                  LaggedStart(*[FadeIn(s, scale=1.6) for s in newsq], lag_ratio=0.2), run_time=1.6, after=3.0)
        self.play_more(FadeIn(churn_bg), FadeIn(churn), run_time=0.6)
        self.hold(2.0)
        self.wipe(keep=())

        # steering: "record only failures"
        zx, scale, top = 1.6, 14.0, 1.9
        axis = Line([zx, 2.4, 0], [zx, -0.6, 0], color=INK2, stroke_width=2)
        bars = VGroup()
        for i, (name, v) in enumerate(ONLY_FAIL):
            y = top - i * 0.9
            w = abs(v) * scale
            b = Rectangle(width=max(w, 0.04), height=0.52, stroke_width=0, fill_color=RED, fill_opacity=0.75)
            b.move_to([zx - w / 2, y, 0])
            nm = T(name, size=22, color=INK).move_to([zx + 0.25, y, 0], aligned_edge=LEFT)
            val = M(f"−{abs(v):.3f}", size=22, color=RED).next_to(b, LEFT, buff=0.15)
            bars.add(VGroup(b, nm, val))
        head = T("规定「只记录失败」后，记忆带来的增益变化（CL-Bench，原文数据）", size=20, color=INK2).move_to([0, 2.75, 0])
        fit(head, 12.5)
        self.sayx("死规则反而有害：限定「只记录失败」，Opus 5 记忆增益少了 0.234。",
                 FadeIn(head), Create(axis),
                 LaggedStart(*[AnimationGroup(GrowFromEdge(b[0], RIGHT), FadeIn(b[1]), FadeIn(b[2])) for b in bars],
                             lag_ratio=0.3), run_time=2.0, after=1.6)
        msg = T("只告诉它记忆用来做什么，不规定怎么记", size=26, color=VC, weight=BOLD).move_to([0, -1.6, 0])
        self.play_more(FadeIn(msg, shift=UP * 0.2), run_time=0.8)
        self.wipe()

    # ================================================================ 4
    def part_dream(self):
        self.section("离线 dreaming：回读 transcript", "4")
        st = self.build_stack(cx=-1.0, top=2.25, h=0.82, gap=0.16, ws=(4.4, 5.3, 6.2, 7.1))
        frame = DashedVMobject(RoundedRectangle(corner_radius=0.2, width=7.6, height=3.95, stroke_color=OC, stroke_width=2)
                               .move_to([-1.0, 0.8, 0]), num_dashes=60)
        fl = T("dreaming：离线回读，可跨多个会话", size=20, color=OC, weight=BOLD).move_to([-1.0, -1.55, 0])
        src = st[3][0].get_right() + LEFT * 0.4 + UP * 0.1
        tags = [("纠错", VC, 2), ("建 wiki", PURPLE, 1), ("提拔到注入层", OC, 0)]
        ups = VGroup()
        labs = VGroup()
        for k, (t, c, i) in enumerate(tags):
            tgt = st[i][0].get_right() + RIGHT * 0.15
            ex = 3.6 + k * 0.0
            p = CubicBezier(src + RIGHT * 0.45, [ex + 0.4 * k, src[1] + 0.4, 0], [ex + 0.4 * k, tgt[1], 0], tgt + RIGHT * 0.05)
            p.set_stroke(c, width=3)
            tip = Triangle(color=c, fill_color=c, fill_opacity=1).scale(0.09).rotate(PI / 2).move_to(tgt + RIGHT * 0.02)
            ups.add(VGroup(p, tip))
            labs.add(T(t, size=20, color=c).move_to([4.1 + 0.25 * k, tgt[1], 0], aligned_edge=LEFT))
        self.say("离线 dreaming 做三件事：纠错、建 wiki、提拔到注入层。",
                 FadeIn(st), Create(frame), FadeIn(fl),
                 LaggedStart(*[AnimationGroup(Create(u), FadeIn(l)) for u, l in zip(ups, labs)], lag_ratio=0.4),
                 run_time=2.4)
        self.wipe()

        # ---- Mt. Moon
        route = Rectangle(width=4.4, height=0.42, stroke_width=0, fill_color=XC, fill_opacity=0.25).move_to([-4.0, -1.75, 0])
        rl = T("来时的路", size=18, color=INK2).move_to(route)
        ledge = Line([-6.0, -0.95, 0], [-2.7, -0.95, 0], color=KC, stroke_width=5)
        ll = T("单向悬崖：掉下去回不来", size=18, color=KC).move_to([-4.35, -1.25, 0])
        pc = box(1.6, 0.7, color=CYAN, label="宝可梦中心", size=18).move_to([-3.5, -0.1, 0])
        cave = RoundedRectangle(corner_radius=0.3, width=4.0, height=1.2, stroke_color=PURPLE, stroke_width=2,
                                fill_color=PURPLE, fill_opacity=0.12).move_to([-0.3, 0.55, 0])
        cl = T("月见山 Mt. Moon", size=20, color=PURPLE).move_to(cave)
        wi = T("西入口", size=17, color=INK2).next_to(cave, DOWN, buff=0.08).align_to(cave, LEFT)
        ei = T("东出口", size=17, color=INK2).next_to(cave, DOWN, buff=0.08).align_to(cave, RIGHT)
        city = box(1.8, 0.8, color=VC, label="华蓝市 Cerulean", size=18).move_to([3.2, 0.55, 0])
        mapg = VGroup(route, rl, ledge, ll, pc, cave, cl, wi, ei, city)
        note = ncard([("宝可梦中心在东侧", RED), ("「Mt Moon DONE」", RED)], RED, 3.9, size=20, title="记忆笔记（错的）")
        note.move_to([4.35, 2.05, 0])
        agent = Dot(pc.get_bottom() + DOWN * 0.12, radius=0.12, color=OC)
        cnt = T("掉回来路 × 0", size=20, color=RED).move_to([0.4, -1.75, 0])
        self.sayx("Claude 错把宝可梦中心记在东侧，写下「Mt Moon DONE」，结果三次掉下悬崖。",
                  FadeIn(mapg), FadeIn(note, shift=LEFT * 0.2), FadeIn(agent), FadeIn(cnt), run_time=1.4, after=4.1)
        start = agent.get_center()
        for k in range(3):
            p1 = [-4.9 + 0.4 * k, -0.7, 0]
            p2 = [-4.9 + 0.4 * k, -1.75, 0]
            self.play_more(agent.animate.move_to(p1), run_time=0.5)
            self.play_more(agent.animate.move_to(p2), Transform(cnt, T(f"掉回来路 × {k + 1}", size=20, color=RED).move_to(cnt)),
                           run_time=0.4)
            self.play_more(agent.animate.move_to(start), run_time=0.45)

        tr = VGroup(*[Rectangle(width=0.32, height=0.32, stroke_color=LINE, stroke_width=1, fill_color=QC,
                                fill_opacity=0.35) for _ in range(12)]).arrange(RIGHT, buff=0.04).move_to([-3.2, 2.3, 0])
        trl = T("transcript", size=18, color=QC).next_to(tr, DOWN, buff=0.1)
        hit = SurroundingRectangle(tr[7:9], color=OC, buff=0.04, stroke_width=3)
        fixed = ncard([("宝可梦中心在西入口", VC), ("还没过山：回洞里", VC)], VC, 3.9, size=20, title="dreaming 改写后").move_to(note)
        self.sayx("dreaming 对照 transcript 改正笔记，修正后第 1,935 步到达华蓝市。",
                  FadeIn(tr), FadeIn(trl), run_time=0.6, after=3.6)
        self.play_more(Create(hit), TransformFromCopy(tr[7:9], note[2]), run_time=0.8)
        self.play_more(ReplacementTransform(note, fixed), run_time=0.6)
        path = [cave.get_left() + RIGHT * 0.1, cave.get_right() + LEFT * 0.1, city.get_left() + LEFT * 0.2]
        self.play_more(Succession(*[agent.animate.move_to(p) for p in path]), run_time=1.4)
        arr = T(f"第 {CERULEAN_AT} 步到达（原文数据）", size=18, color=VC).move_to([4.5, -0.2, 0])
        self.play_more(FadeIn(arr), Flash(agent, color=VC), run_time=0.6)
        self.wipe()

        # ---- wiki over sessions
        def graph(n, k, cx, seed, rad):
            r = np.random.default_rng(seed)
            ang = r.uniform(0, 2 * PI, n); rr = rad * np.sqrt(r.uniform(0.02, 1, n))
            pts = np.stack([cx + rr * np.cos(ang), 0.75 + 0.9 * rr * np.sin(ang), np.zeros(n)], 1)
            edges = VGroup()
            for i in range(n):
                d = np.linalg.norm(pts - pts[i], axis=1)
                for j in np.argsort(d)[1:k + 1]:
                    if j > i or i not in np.argsort(np.linalg.norm(pts - pts[j], axis=1))[1:k + 1]:
                        edges.add(Line(pts[i], pts[j], stroke_width=1, color=PURPLE, stroke_opacity=0.35))
            dots = VGroup(*[Dot(p, radius=0.045, color=PURPLE) for p in pts])
            return VGroup(edges, dots)

        g1 = graph(24, 2, -3.2, 1, 1.45)
        g2 = graph(60, 5, 3.0, 2, 1.75)
        l1 = T(f"2 个会话：{WIKI_2[0]} 页 · {WIKI_2[1]} 链接", size=20, color=INK).move_to([-3.2, -1.25, 0])
        l2 = T(f"128 个会话：{WIKI_128[0]} 页 · {WIKI_128[1]:,} 链接", size=20, color=INK).move_to([3.0, -1.25, 0])
        corpus = T(f"Stainless 内部文档：{WIKI_FILES}份文件，{WIKI_TOK} token；25 道题", size=20, color=INK2).move_to([0, 2.75, 0])
        note2 = T("点线为示意，页数和链接数为原文数据", size=18, color=MUTED).move_to([0, -1.85, 0])
        ga = arrow([-1.2, 0.75, 0], [0.9, 0.75, 0], color=OC)
        gal = T("一轮轮 dreaming", size=18, color=OC).next_to(ga, UP, buff=0.08)
        self.say("建 wiki：dreaming 从 2 个会话做到 128 个，页面和链接越来越密。",
                 FadeIn(corpus), FadeIn(g1), FadeIn(l1), GrowArrow(ga), FadeIn(gal),
                 Succession(Wait(0.6), AnimationGroup(Create(g2[0]), FadeIn(g2[1]), FadeIn(l2))), FadeIn(note2), run_time=2.4)
        self.wipe(keep=[corpus])

        # chart of endpoints
        ox, oy, W, H = -3.6, -1.6, 6.4, 3.7
        yv = lambda p: oy + H * p / 70.0
        xa = Line([ox, oy, 0], [ox + W, oy, 0], color=INK2, stroke_width=2)
        ya = Line([ox, oy, 0], [ox, oy + H, 0], color=INK2, stroke_width=2)
        ticks = VGroup()
        for p in (0, 20, 40, 60):
            ticks.add(M(f"{p}%", size=16, color=MUTED).move_to([ox - 0.42, yv(p), 0]))
            ticks.add(Line([ox, yv(p), 0], [ox + W, yv(p), 0], color=LINE, stroke_width=1))
        xl = VGroup(T("2 个会话", size=18, color=INK2).move_to([ox + 0.4, oy - 0.3, 0]),
                    T("128 个会话", size=18, color=INK2).move_to([ox + W - 0.5, oy - 0.3, 0]))
        series = [("wiki + 搜索", WIKI_SEARCH, OC), ("只用 wiki", WIKI_ONLY, PURPLE), ("只用搜索", (SEARCH_ONLY, SEARCH_ONLY), XC)]
        lines = VGroup()
        legend = VGroup()
        for name, (a, b), c in series:
            p0, p1 = [ox + 0.4, yv(a), 0], [ox + W - 0.5, yv(b), 0]
            ln = DashedLine(p0, p1, color=c, stroke_width=3) if a == b else Line(p0, p1, color=c, stroke_width=3)
            d0, d1 = Dot(p0, radius=0.07, color=c), Dot(p1, radius=0.07, color=c)
            v0 = M(f"{a}%", size=18, color=c).next_to(d0, LEFT, buff=0.12)
            v1 = M(f"{b}%", size=18, color=c).next_to(d1, RIGHT, buff=0.12)
            if name == "只用搜索":
                v0.next_to(d0, DOWN, buff=0.1); v1.next_to(d1, RIGHT, buff=0.12)
            if name == "只用 wiki":
                v0.next_to(d0, RIGHT, buff=0.15); v1.next_to(d1, DOWN, buff=0.12)
            if name == "wiki + 搜索":
                v0.next_to(d0, UP, buff=0.1); v1.next_to(d1, UP, buff=0.1).shift(RIGHT * 0.35)
            lines.add(VGroup(ln, d0, d1, v0, v1))
            legend.add(VGroup(Line(ORIGIN, RIGHT * 0.4, color=c, stroke_width=4), T(name, size=19, color=c)).arrange(RIGHT, buff=0.15))
        legend.arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([4.6, 1.2, 0])
        save = T("wiki + 搜索：每题省约 2 万 token", size=18, color=OC).move_to([4.5, -0.3, 0])
        en = T("只连端点，原文数据", size=17, color=MUTED).move_to([4.6, -0.8, 0])
        self.say("只用 wiki：13%→48%；加上搜索：54%→61%，高于只搜索的 53%。",
                 Create(xa), Create(ya), FadeIn(ticks), FadeIn(xl),
                 LaggedStart(*[Create(l) for l in lines], lag_ratio=0.3), FadeIn(legend), FadeIn(save), FadeIn(en),
                 run_time=2.4)
        self.wipe()

        # ---- injection must stay small
        top = layer(3.6, 1.2, OC, "注入上下文", "每个会话都会加载").move_to([-4.2, 1.2, 0])
        top[1].shift(UP * 0.12)
        bad = Rectangle(width=2.4, height=0.07, stroke_width=0, fill_color=RED, fill_opacity=1).move_to(top[0].get_bottom() + UP * 0.17)
        sess = VGroup()
        for i in range(3):
            y = 2.1 - i * 1.0
            r = RoundedRectangle(corner_radius=0.1, width=3.4, height=0.72, stroke_color=QC, stroke_width=1.5,
                                 fill_color=QC, fill_opacity=0.06).move_to([1.0, y, 0])
            lab = T(f"会话 {i + 1}", size=18, color=QC).move_to(r.get_left() + RIGHT * 0.45)
            strip = VGroup(*[Rectangle(width=0.18, height=0.32, stroke_width=0.8, stroke_color=LINE,
                                       fill_color=OC if j < 4 else PANEL2, fill_opacity=0.8) for j in range(10)])
            strip.arrange(RIGHT, buff=0.02).move_to(r.get_center() + RIGHT * 0.4)
            red = strip[3].copy().set_fill(RED, opacity=1)
            sess.add(VGroup(r, lab, strip, red))
        fan = VGroup(*[arrow(top.get_right(), s[0].get_left(), color=OC, sw=2.5) for s in sess])
        cons = VGroup(T("占 token", size=20, color=OC), T("错一条，就每个会话都错", size=20, color=RED),
                      T("指令越长，遵循度越低", size=20, color=INK2)).arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to([4.6, 0.95, 0])
        fit(cons, 3.1)
        cons.move_to([5.0, 1.1, 0])
        self.sayx("注入层每次都加载，错一条就次次都错；Claude Code 只载 MEMORY.md 前 200 行。",
                 FadeIn(top), FadeIn(bad), LaggedStart(*[GrowArrow(a) for a in fan], lag_ratio=0.2),
                 *[FadeIn(s[:3]) for s in sess], LaggedStart(*[FadeIn(s[3], scale=1.5) for s in sess], lag_ratio=0.25),
                 FadeIn(cons), run_time=2.2, after=1.8)

        md = VGroup()
        for i in range(7):
            hl = i < 3
            md.add(Rectangle(width=3.0, height=0.14, stroke_width=0, fill_color=OC if hl else MUTED,
                             fill_opacity=0.8 if hl else 0.3))
        md.arrange(DOWN, buff=0.06)
        mdr = RoundedRectangle(corner_radius=0.1, width=3.5, height=md.height + 0.85, stroke_color=OC, stroke_width=2,
                               fill_color=PANEL, fill_opacity=1)
        mdt = M("MEMORY.md", size=20, color=OC)
        mdg = VGroup(mdr, mdt, md)
        mdt.move_to(mdr.get_top() + DOWN * 0.3)
        md.next_to(mdt, DOWN, buff=0.2)
        mdg.move_to([-4.2, -1.3, 0])
        br = Brace(md[:3], RIGHT, color=OC, buff=0.1)
        brl = T("前 200 行或 25 KB：当索引，每次加载", size=19, color=OC).next_to(br, RIGHT, buff=0.15)
        br2 = Brace(md[3:], RIGHT, color=MUTED, buff=0.1)
        brl2 = T("其余细节：需要时再读", size=19, color=INK2).next_to(br2, RIGHT, buff=0.15)
        self.play_more(FadeIn(mdg), GrowFromCenter(br), FadeIn(brl), GrowFromCenter(br2), FadeIn(brl2), run_time=1.6)
        self.hold(1.2)
        self.wipe()

    # ================================================================ 5
    def part_tradeoff(self):
        self.section("权衡：写多、写错、何时 dream", "5")
        xs, ws = [-4.75, -0.95, 3.9], [2.4, 4.9, 4.6]
        hdr = VGroup(*[T(s, size=21, color=INK2, weight=BOLD).move_to([x, 2.7, 0]) for s, x in zip(["问题", "会怎样", "怎么办"], xs)])
        rows_spec = [
            ("写多了", RED, "翻记忆挤占主任务\n记录随环境变化不断过时", "只记读不到的东西\n注入层保持很小"),
            ("写错了", KC, "后续会话直接信任它\n放在注入层就每次都错", "dreaming 对照\ntranscript 纠正"),
            ("何时 dream", OC, "要花算力\n不可能把全部记忆重查一遍", "盯住易变的信息\n按访问频率定节奏"),
        ]
        rows = []
        for k, (a, c, b, d) in enumerate(rows_spec):
            y = 1.85 - k * 1.12
            cells = VGroup()
            for j, (txt, x, w) in enumerate(zip([a, b, d], xs, ws)):
                r = RoundedRectangle(corner_radius=0.1, width=w, height=0.98, stroke_color=c if j == 0 else LINE,
                                     stroke_width=2 if j == 0 else 1.2, fill_color=c if j == 0 else PANEL,
                                     fill_opacity=0.18 if j == 0 else 1).move_to([x, y, 0])
                t = T(txt, size=22 if j == 0 else 19, color=INK if j else c, weight=BOLD if j == 0 else NORMAL,
                      line_spacing=0.8)
                fit(t, w - 0.25).move_to(r)
                cells.add(VGroup(r, t))
            rows.append(cells)
        self.say("写多了挤占主任务、记录过时；写错了会被后续会话当真，放注入层就次次都错。",
                 FadeIn(hdr), FadeIn(rows[0], shift=UP * 0.15), FadeIn(rows[1], shift=UP * 0.15), run_time=1.4)
        self.say("dreaming 要算力，不能全量重查：优先查易变、常被访问的记忆。",
                 FadeIn(rows[2], shift=UP * 0.15), run_time=1.0)
        w1 = ncard([(f"跨文档合并题：wiki {MERGER_WIKI}% · 只搜索 {MERGER_SEARCH}%", INK)], VC, 5.6, size=19,
                   title="wiki 值得建").move_to([-3.25, -1.6, 0])
        w2 = ncard([("单文档查找：无明显增益", INK), ("另一任务：wiki 膨胀到原文 1.77 倍", INK)], RED, 5.6, size=19,
                   title="wiki 不值得建").move_to([3.3, -1.6, 0])
        w1.align_to([0, -1.08, 0], UP); w2.align_to([0, -1.08, 0], UP)
        self.say("wiki 看任务：跨文档题 87% 胜过只搜的 73%，单文档查找则没有增益。",
                 FadeIn(w1, shift=UP * 0.15), FadeIn(w2, shift=UP * 0.15), run_time=1.2)
        self.wipe()
