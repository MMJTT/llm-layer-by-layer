import os, sys; sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../explainer-videos/_src")))
from common import *
import numpy as np

# Effective context engineering for AI agents (Anthropic, 2025-09-29)
# Numbers that come from the article: n² pairwise relations, "five most recently accessed files",
# sub-agents use "tens of thousands of tokens" but return "1,000-2,000 tokens",
# Pokémon notes "1,234 steps ... gained 8 levels toward the target of 10".
# Everything else (cell counts, the 4/8-token attention grid) is a labelled toy illustration.

CW, GAP = 0.42, 0.06
N = 24                                   # cells in the toy context window

# fill pattern for an agent loop: system prompt, tools, then messages / tool results
FILL = [QC, QC, PURPLE, PURPLE] + [XC, KC, KC, XC, KC, KC, XC, KC, XC, KC, KC, XC, KC, XC, KC, KC]
assert len(FILL) == 20

# toy attention rows: uniform weights, each row sums to 1
for _n in (4, 8):
    assert abs(sum([1.0 / _n] * _n) - 1.0) < 1e-12
assert 4 ** 2 == 16 and 8 ** 2 == 64


def slots(n, y, xc=0.0, w=CW, gap=GAP):
    total = n * w + (n - 1) * gap
    x0 = xc - total / 2
    return VGroup(*[RoundedRectangle(corner_radius=0.05, width=w, height=w, stroke_color=LINE, stroke_width=1.5,
                                     fill_color=PANEL, fill_opacity=1).move_to([x0 + w / 2 + i * (w + gap), y, 0])
                    for i in range(n)])


def tok(color, at, w=CW, op=0.85):
    return RoundedRectangle(corner_radius=0.05, width=w, height=w, stroke_color=color, stroke_width=1.5,
                            fill_color=color, fill_opacity=op).move_to(at)


def frame(g, color=INK2):
    return SurroundingRectangle(g, buff=0.08, color=color, corner_radius=0.08, stroke_width=2)


def chip(label, color, w=1.3, h=0.5, size=20):
    return box(w, h, color=color, fill_opacity=0.22, label=label, size=size, radius=0.1)


def fit(m, w):
    if m.width > w:
        m.scale_to_fit_width(w)
    return m


class ContextScene(Explainer):
    VIDEO_NAME = "context"

    def sayx(self, text, *anims, after=0.0, run_time=None):
        """say() whose caption also covers `after` seconds of play_more that follow it."""
        rt = run_time if run_time is not None else (1.2 if anims else 0.3)
        self.say(text, *anims, run_time=run_time, hold=max(rt + 0.1, reading_time(text) - after))

    def construct(self):
        self.title_card("上下文工程 Context Engineering",
                        "Anthropic · Effective context engineering for AI agents", tag="Anthropic 工程博客 · 讲解")
        self.part_intro()
        self.part_finite()
        self.part_altitude()
        self.part_jit()
        self.part_long()
        self.end_card([
            "上下文工程 = 每一轮挑选进窗口的 token",
            "上下文越长越腐化：n² 关系摊薄注意力预算",
            "提示写在合适高度，资料用工具即时加载",
            "长程任务靠压缩、结构化笔记和子代理",
        ])

    # ================================================================ 1
    def part_intro(self):
        self.section("从提示工程到上下文工程", "1")
        lx = -3.6
        lh = T("提示工程 prompt engineering", size=26, color=QC, weight=BOLD).move_to([lx, 2.55, 0])
        b1 = box(3.4, 0.8, QC, label="系统提示 + 用户消息", size=22).move_to([lx, 1.5, 0])
        b2 = box(2.0, 0.75, OC, label="LLM", size=24).move_to([lx, 0.1, 0])
        b3 = box(2.0, 0.75, VC, label="输出", size=22).move_to([lx, -1.3, 0])
        a1 = arrow(b1.get_bottom(), b2.get_top())
        a2 = arrow(b2.get_bottom(), b3.get_top())
        once = T("一次性任务", size=22, color=INK2).move_to([lx, -2.15, 0])
        div = DashedLine([-0.6, 2.9, 0], [-0.6, -2.4, 0], color=LINE, stroke_width=2)

        dot = Dot(b1.get_bottom(), radius=0.09, color=OC)
        self.sayx("提示工程：写好一段提示词，送进模型，一次就结束。",
                 FadeIn(lh, shift=DOWN * 0.2), FadeIn(b1, shift=DOWN * 0.2),
                 GrowArrow(a1), FadeIn(b2), GrowArrow(a2), FadeIn(b3), FadeIn(once), run_time=1.4, after=1.5)
        self.play_more(FadeIn(dot, run_time=0.1), run_time=0.1)
        self.play_more(dot.animate.move_to(b3.get_center()), run_time=1.0)
        self.play_more(FadeOut(dot), Create(div), run_time=0.4)

        rx = 3.3
        rh = T("上下文工程 context engineering", size=26, color=KC, weight=BOLD).move_to([rx, 2.55, 0])
        names = [("系统提示", QC), ("工具", PURPLE), ("MCP", CYAN), ("文档", VC), ("消息历史", XC), ("工具结果", KC)]
        pool = VGroup()
        for i, (nm, c) in enumerate(names):
            pool.add(chip(nm, c).move_to([rx + (i % 3 - 1) * 1.45, 1.85 - (i // 3) * 0.6, 0]))
        win = slots(8, 0.0, xc=rx)
        wfr = frame(win)
        wlab = T("窗口", size=20, color=INK2).next_to(wfr, LEFT, buff=0.2)
        llm = box(1.8, 0.7, OC, label="LLM", size=24).move_to([rx, -1.25, 0])
        a3 = arrow([rx, 0.98, 0], [rx, 0.32, 0])
        pick = T("挑选", size=20, color=OC).next_to(a3, LEFT, buff=0.12)
        a4 = arrow([rx, -0.3, 0], [rx, -0.88, 0])
        st, en = llm.get_right() + RIGHT * 0.05, pool[5].get_right() + RIGHT * 0.05
        loop = CurvedArrow(st, en, angle=PI / 2, color=INK2, stroke_width=3, tip_length=0.18)
        lp = T("每一轮", size=20, color=INK2).move_to([5.75, -1.05, 0])
        self.sayx("Agent 在循环里跑，每轮都冒出新消息和工具结果。",
                 FadeIn(rh, shift=DOWN * 0.2), LaggedStart(*[FadeIn(c, scale=0.8) for c in pool], lag_ratio=0.12),
                 FadeIn(llm), Create(loop), FadeIn(lp), run_time=1.6, after=1.9)
        newc = chip("工具结果", KC).move_to(llm.get_right())
        path = ArcBetweenPoints(st, en, angle=PI / 2)
        self.play_more(FadeIn(newc, run_time=0.2), run_time=0.2)
        self.play_more(MoveAlongPath(newc, path), run_time=1.2)
        self.play_more(FadeOut(newc), Indicate(pool[5], color=KC), run_time=0.5)

        picks = [0, 1, 4, 5]
        toks = VGroup(*[tok(names[k][1], win[j].get_center()) for j, k in enumerate(picks)])
        self.sayx("上下文工程：每一轮都重新挑选，哪些 token 进窗口。",
                 FadeIn(win), Create(wfr), FadeIn(wlab), GrowArrow(a3), FadeIn(pick), GrowArrow(a4), run_time=1.0, after=2.1)
        self.play_more(*[TransformFromCopy(pool[k], toks[j]) for j, k in enumerate(picks)], run_time=1.3)
        self.play_more(Indicate(VGroup(win, toks), color=OC, scale_factor=1.04), run_time=0.8)
        self.wipe()

    # ================================================================ 2
    def part_finite(self):
        self.section("为什么上下文是有限资源", "2")
        y = 2.3
        sl = slots(N, y)
        fr = frame(sl)
        lab = T("上下文窗口（格数仅示意）", size=20, color=INK2).move_to([3.9, 2.85, 0])
        self.play(FadeIn(sl), Create(fr), FadeIn(lab), run_time=0.6)

        cells = VGroup(*[tok(c, sl[i].get_center()) for i, c in enumerate(FILL)])
        leg = VGroup()
        for nm, c in [("系统提示", QC), ("工具", PURPLE), ("消息", XC), ("工具结果", KC)]:
            leg.add(VGroup(tok(c, ORIGIN, w=0.26), T(nm, size=20, color=INK2)).arrange(RIGHT, buff=0.12))
        leg.arrange(RIGHT, buff=0.55).move_to([0, 1.6, 0])
        self.say("窗口画成 token 格子条：Agent 每跑一轮就往里塞。",
                 LaggedStart(*[FadeIn(c, shift=DOWN * 0.3) for c in cells], lag_ratio=0.12), FadeIn(leg), run_time=2.2)

        needle = SurroundingRectangle(cells[9], color=OC, buff=0.05, stroke_width=3)
        ops = np.linspace(0.75, 0.22, len(cells))
        rot = T("上下文腐化 context rot", size=22, color=RED).move_to([0, 1.6, 0])
        self.sayx("token 越多，模型从中准确回忆信息的能力越差。",
                 FadeOut(leg), FadeIn(rot), Create(needle), run_time=0.6, after=1.6)
        self.play_more(*[c.animate.set_fill(opacity=float(o)).set_stroke(opacity=0.5) for c, o in zip(cells[::-1], ops)],
                       needle.animate.set_stroke(opacity=0.35), run_time=1.6)

        # attention grid: n x n relations
        def grid(n, side):
            g = VGroup(*[Square(side, stroke_color=SC, stroke_width=1, fill_color=heat(SC, 1.0 / n, 0, 0.3), fill_opacity=1)
                         for _ in range(n * n)])
            g.arrange_in_grid(n, n, buff=side * 0.12)
            return g
        g4 = grid(4, 0.5).move_to([-3.6, -0.6, 0])
        g8 = grid(8, 0.27).move_to([-3.6, -0.6, 0])
        gl4 = T("4 个 token → 4² = 16 对关系", size=22, color=SC).move_to([-3.6, 0.95, 0])
        gl8 = T("8 个 token → 8² = 64 对关系", size=22, color=SC).move_to([-3.6, 0.95, 0])
        
        bx0, bw = 0.6, 5.2
        btitle = T("注意力预算 attention budget", size=22, color=OC).move_to([bx0 + bw / 2, 0.95, 0])

        def budget(n):
            w = bw / n
            segs = VGroup()
            for i in range(n):
                r = Rectangle(width=w, height=0.62, stroke_color=BG, stroke_width=2, fill_color=OC,
                              fill_opacity=0.25 + 0.5 * ((i % 2) == 0)).move_to([bx0 + w / 2 + i * w, 0.05, 0])
                t = fit(M(f"{1.0 / n:g}", size=16, color=INK), w * 0.86).move_to(r)
                segs.add(VGroup(r, t))
            return segs
        b4, b8 = budget(4), budget(8)
        bl4 = T("4 个 token：每个分到 0.25", size=20, color=INK2).move_to([bx0 + bw / 2, -0.75, 0])
        bl8 = T("8 个 token：每个只剩 0.125", size=20, color=INK2).move_to([bx0 + bw / 2, -0.75, 0])
        bnote = T("（均匀分配，仅示意）", size=18, color=MUTED).move_to([bx0 + bw / 2, -1.2, 0])

        self.say("根源：每个 token 都关注所有 token，n 个就有 n² 对关系。",
                 FadeOut(rot), FadeIn(g4), FadeIn(gl4), FadeIn(btitle), FadeIn(b4), FadeIn(bl4),
                 FadeIn(bnote), run_time=1.3)
        self.say("长度翻倍，关系翻四倍，每个 token 分到的注意力被摊薄。",
                 ReplacementTransform(g4, g8), Transform(gl4, gl8),
                 ReplacementTransform(b4, b8), Transform(bl4, bl8), run_time=1.4)
        self.play(*[FadeOut(m) for m in (g8, gl4, btitle, b8, bl4, bnote)], run_time=0.5)

        ox, oy = -4.0, -2.1
        xa = Arrow([ox, oy, 0], [4.3, oy, 0], buff=0, color=INK2, stroke_width=2, tip_length=0.15)
        ya = Arrow([ox, oy, 0], [ox, 1.15, 0], buff=0, color=INK2, stroke_width=2, tip_length=0.15)
        xl = T("上下文长度", size=20, color=INK2).move_to([3.4, -2.4, 0])
        yl = T("召回 / 推理精度", size=20, color=INK2).next_to(ya.get_end(), RIGHT, buff=0.2)
        curve = ParametricFunction(lambda t: np.array([t, oy + 2.8 * np.exp(-0.18 * (t - ox)), 0]),
                                   t_range=[ox, 4.0], color=VC, stroke_width=5)
        cliff = DashedVMobject(VMobject().set_points_as_corners([[ox, 0.7, 0], [0.5, 0.7, 0], [0.5, -2.0, 0]]),
                               num_dashes=26).set_stroke(RED, 3)
        cl = T("不是悬崖", size=22, color=RED).move_to([1.6, 0.3, 0])
        gl = T("而是平滑的性能梯度（示意）", size=22, color=VC).move_to([2.6, -0.5, 0])
        self.sayx("是平滑的梯度，不是悬崖；所以要挑最小的高信号 token 集。",
                 Create(xa), Create(ya), FadeIn(xl), FadeIn(yl), Create(cliff), FadeIn(cl), run_time=1.0, after=2.2)
        self.play_more(Create(curve), FadeIn(gl), run_time=1.3)
        key = T("目标：找最小的一组高信号 token", size=26, color=OC, weight=BOLD).move_to([1.9, 0.45, 0])
        keyb = SurroundingRectangle(key, color=OC, buff=0.18, corner_radius=0.1, stroke_width=2).set_fill(BG, 0.9)
        self.play_more(FadeIn(keyb), FadeIn(key), FadeOut(cl), cliff.animate.set_stroke(opacity=0.3), run_time=0.9)
        self.play_more(Circumscribe(keyb, color=OC, buff=0.05), run_time=1.0)
        self.wipe()

    # ================================================================ 3
    def part_altitude(self):
        self.section("系统提示的「合适高度」", "3")
        line = Line([-5.6, 1.65, 0], [5.6, 1.65, 0], stroke_width=8)
        line.set_color(color=[RED, OC, VC, OC, RED])
        ll = T("太具体 · 硬编码", size=22, color=RED).move_to([-4.3, 2.2, 0])
        ml = T("合适高度 right altitude", size=22, color=VC, weight=BOLD).move_to([0, 2.2, 0])
        rl = T("太空泛 · 笼统", size=22, color=RED).move_to([4.3, 2.2, 0])
        mk = Triangle(color=INK, fill_color=INK, fill_opacity=1).scale(0.14).move_to([0, 1.3, 0])
        self.play(Create(line), FadeIn(ll), FadeIn(ml), FadeIn(rl), FadeIn(mk), run_time=0.9)

        def card(xc, color, lines, w=3.5, h=2.55, indent=None):
            r = RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color, stroke_width=2,
                                 fill_color=PANEL, fill_opacity=1).move_to([xc, -0.35, 0])
            txt = VGroup(*lines).arrange(DOWN, buff=0.14, aligned_edge=LEFT)
            if indent:
                for ln, k in zip(txt, indent):
                    ln.shift(RIGHT * 0.3 * k)
            fit(txt, w - 0.3)
            txt.move_to(r)
            return VGroup(r, txt)
        lc = card(-4.4, RED, [M("if 提到「退款」:", 20, KC), M("if 状态 == A:", 20, INK2), M("回复模板一", 20, INK2),
                              M("elif 状态 == B:", 20, INK2), M("回复模板二", 20, INK2), M("else: …", 20, INK2)],
                  indent=[0, 1, 2, 1, 2, 1])
        lcl = T("脆弱、难维护", size=22, color=RED).move_to([-4.4, -2.15, 0])
        self.say("系统提示要找合适高度。太具体：硬编码 if-else，脆而难维护。",
                 mk.animate.move_to([-4.4, 1.3, 0]), FadeIn(lc, shift=UP * 0.2), FadeIn(lcl), run_time=1.2)
        rc = card(4.4, RED, [T("「你是个乐于助人的助手，", 22, INK2), T("  把事情办好。」", 22, INK2)])
        rcl = T("缺具体信号", size=22, color=RED).move_to([4.4, -2.15, 0])
        self.say("太空泛：没给具体信号，或误以为模型懂背景。",
                 mk.animate.move_to([4.4, 1.3, 0]), FadeIn(rc, shift=UP * 0.2), FadeIn(rcl), run_time=1.2)
        sec = [M("<background_information>", 20, PURPLE), M("<instructions>", 20, QC),
               M("## Tool guidance", 20, CYAN), M("## Output description", 20, VC)]
        mc = card(0, VC, sec, w=4.3)
        mcl = T("引导行为 + 强启发式", size=22, color=VC).move_to([0, -2.15, 0])
        self.sayx("合适高度：分区写清原则，给强启发式和几个典型例子。",
                 mk.animate.move_to([0, 1.3, 0]), FadeIn(mc, shift=UP * 0.2), FadeIn(mcl), run_time=1.2, after=1.8)
        self.play_more(LaggedStart(*[Indicate(s, color=OC, scale_factor=1.08) for s in sec], lag_ratio=0.25), run_time=1.8)
        mcl2 = T("最小 ≠ 最短", size=24, color=OC, weight=BOLD).move_to([0, -2.15, 0])
        self.say("最小不等于最短：先试最小提示，再按失败模式补。",
                 Transform(mcl, mcl2), lc.animate.set_opacity(0.35), rc.animate.set_opacity(0.35), run_time=1.0)
        self.wipe()

    # ================================================================ 4
    def part_jit(self):
        self.section("即时检索 vs 预先全部塞入", "4")
        ty, by = 2.2, 0.75
        tl = T("预先检索：推理前用 embedding 搬进来", size=22, color=VC)
        tl.move_to([-5.73 + tl.width / 2, 2.8, 0])
        ts = slots(N, ty); tf = frame(ts)
        tc = VGroup(*[tok(VC, ts[i].get_center(), op=0.7) for i in range(22)])
        full = T("几乎全满", size=20, color=RED).move_to([4.6, 2.8, 0])
        self.sayx("预先检索：推理前用 embedding 把资料全搬进窗口。",
                 FadeIn(tl), FadeIn(ts), Create(tf), run_time=0.8, after=1.6)
        self.play_more(LaggedStart(*[FadeIn(c, shift=DOWN * 0.25) for c in tc], lag_ratio=0.08), FadeIn(full), run_time=1.6)

        bl = T("即时检索 just-in-time：只放轻量标识", size=22, color=CYAN)
        bl.move_to([-5.73 + bl.width / 2, 1.35, 0])
        bs = slots(N, by); bf = frame(bs)
        refs = VGroup(*[VGroup(tok(CYAN, bs[i].get_center(), op=0.35), M("@", 16, CYAN).move_to(bs[i])) for i in (1, 2, 3)])
        tree = RoundedRectangle(corner_radius=0.12, width=5.6, height=2.5, stroke_color=LINE, stroke_width=2,
                                fill_color=PANEL, fill_opacity=1).move_to([-3.0, -1.05, 0])
        th = T("文件系统（窗口之外）", size=20, color=INK2)
        fl = [M("tests/test_utils.py", 20, INK), M("src/core_logic/test_utils.py", 20, INK),
              M("data/big_table.csv", 20, INK), M("CLAUDE.md", 20, QC)]
        tv = VGroup(th, *fl).arrange(DOWN, buff=0.13, aligned_edge=LEFT)
        fit(tv, 5.2).move_to(tree)
        self.say("即时检索：只放路径、链接这类轻量引用，要用时再调工具。",
                 FadeIn(bl), FadeIn(bs), Create(bf), FadeIn(refs, shift=DOWN * 0.2), FadeIn(tree), FadeIn(tv), run_time=1.3)

        tools = VGroup(chip("glob", PURPLE, w=1.6), chip("grep", PURPLE, w=1.6), chip("head / tail", PURPLE, w=1.6))
        tools.arrange(DOWN, buff=0.18).move_to([1.6, -1.05, 0])
        loaded = VGroup(*[tok(VC, bs[i].get_center(), op=0.8) for i in (14, 15)])
        a = arrow(fl[2].get_right() + RIGHT * 0.1, tools[2].get_left())
        a2 = arrow(tools[0].get_top(), bf.get_bottom() * [0, 1, 0] + RIGHT * tools.get_x(), color=VC, buff=0.05)
        sl = T("只取一小段", size=20, color=VC).move_to([3.3, -0.05, 0])
        self.sayx("比如 Claude Code 用 head、tail 只看大文件的一小段。",
                 FadeIn(tools), Indicate(fl[2], color=OC), run_time=1.0, after=1.5)
        self.play_more(GrowArrow(a), Indicate(tools[2], color=OC), run_time=0.7)
        self.play_more(GrowArrow(a2), FadeIn(loaded, shift=DOWN * 0.2), FadeIn(sl), run_time=0.8)

        waste = VGroup(*[tok(RED, bs[i].get_center(), op=0.35) for i in (16, 17, 18)])
        cost = VGroup(T("代价：更慢", size=22, color=RED), T("走死胡同 → 浪费上下文", size=22, color=RED))
        cost.arrange(DOWN, buff=0.15, aligned_edge=LEFT).move_to([4.65, -1.3, 0])
        self.say("代价：更慢，工具和启发式不到位还会走死胡同。",
                 FadeIn(waste, shift=DOWN * 0.2), FadeIn(cost), run_time=1.1)
        cmd = tok(QC, bs[0].get_center(), op=0.85)
        hy = T("Claude Code：混合策略", size=22, color=OC)
        hy.move_to([5.73 - hy.width / 2, 1.35, 0])
        self.say("Claude Code 两者混用：CLAUDE.md 预先放，glob、grep 即时找。",
                 FadeOut(waste), FadeOut(cost), TransformFromCopy(fl[3], cmd), FadeIn(hy),
                 Indicate(tools[0], color=OC), Indicate(tools[1], color=OC), run_time=1.4)
        self.wipe()

    # ================================================================ 5
    def part_long(self):
        self.section("长程任务三招", "5")
        # ---- compaction
        y1, y2 = 2.1, 0.3
        s1 = slots(N, y1); f1 = frame(s1)
        cols = FILL + [XC, KC, KC, XC]
        c1 = VGroup(*[tok(c, s1[i].get_center()) for i, c in enumerate(cols)])
        warn = T("快满了", size=20, color=RED).move_to([5.0, 2.72, 0])
        self.sayx("长程任务一跑几小时，token 总量超过窗口。",
                 FadeIn(s1), Create(f1), LaggedStart(*[FadeIn(c, shift=DOWN * 0.25) for c in c1], lag_ratio=0.06),
                 run_time=1.8, after=0.5)
        self.play_more(f1.animate.set_color(RED), FadeIn(warn), run_time=0.5)

        s2 = slots(N, y2); f2 = frame(s2)
        nl = T("新窗口", size=20, color=VC).move_to([5.1, 0.92, 0])
        kc_idx = [i for i, c in enumerate(cols) if c == KC]
        keep_idx = [i for i, c in enumerate(cols) if c != KC]
        summ = VGroup(*[tok(OC, s2[i].get_center(), op=0.9) for i in range(3)])
        clab = T("压缩 compaction", size=22, color=OC, weight=BOLD).move_to([0, 1.2, 0])
        self.sayx("第一招压缩：总结历史，丢掉冗余工具输出，开新窗口。",
                 FadeIn(clab), *[c1[i].animate.shift(DOWN * 0.5).set_opacity(0) for i in kc_idx], run_time=1.0, after=1.3)
        self.play_more(FadeIn(s2), Create(f2), FadeIn(nl),
                       *[ReplacementTransform(c1[i], summ[k % 3]) if k < 3 else FadeOut(c1[i], target_position=summ[k % 3])
                         for k, i in enumerate(keep_idx)], s1.animate.set_opacity(0.35), run_time=1.3)
        self.add(summ)
        sumlab = VGroup(T("· 架构决策", 20, OC), T("· 未解决的 bug", 20, OC), T("· 实现细节", 20, OC))
        sumlab.arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to([-5.73, -0.65, 0], aligned_edge=UL)
        files = VGroup(*[tok(CYAN, s2[i].get_center(), op=0.8) for i in range(3, 8)])
        brace = Line(files[0].get_bottom() + DOWN * 0.12, files[-1].get_bottom() + DOWN * 0.12, color=CYAN, stroke_width=2)
        flab = T("最近访问的 5 个文件（原文）", size=20, color=CYAN).next_to(brace, DOWN, buff=0.15).shift(RIGHT * 0.9)
        self.sayx("摘要留下决策、bug 和细节，再加最近访问的 5 个文件。",
                 FadeIn(sumlab), run_time=0.8, after=1.0)
        self.play_more(LaggedStart(*[FadeIn(f, shift=DOWN * 0.2) for f in files], lag_ratio=0.15), Create(brace), FadeIn(flab),
                       run_time=1.0)
        self.wipe()

        # ---- structured notes
        s3 = slots(N, y1); f3 = frame(s3)
        pat = [XC, KC, LIME, XC, KC, KC, LIME, XC, KC, XC, LIME, KC, XC, KC]
        c3 = VGroup(*[tok(c, s3[i].get_center()) for i, c in enumerate(pat)])
        note = RoundedRectangle(corner_radius=0.14, width=7.6, height=2.55, stroke_color=LIME, stroke_width=2,
                                fill_color=PANEL, fill_opacity=1).move_to([0, -0.95, 0])
        nh = T("结构化笔记 structured note-taking · NOTES.md", size=22, color=LIME, weight=BOLD)
        nh.move_to(note.get_top() + DOWN * 0.38)
        nlines = VGroup(T("· 目标与当前进度", 22, INK), T("· 关键决策与依赖", 22, INK), T("· 下一步待办", 22, INK))
        nlines.arrange(DOWN, buff=0.14, aligned_edge=LEFT).next_to(nh, DOWN, buff=0.22)
        lime_idx = [i for i, c in enumerate(pat) if c == LIME]
        self.sayx("第二招结构化笔记：把进度写进窗口外的 NOTES.md。",
                 FadeIn(s3), Create(f3), LaggedStart(*[FadeIn(c, shift=DOWN * 0.25) for c in c3], lag_ratio=0.08),
                 FadeIn(note), FadeIn(nh), run_time=1.6, after=1.2)
        self.play_more(*[TransformFromCopy(c3[i], nlines[k]) for k, i in enumerate(lime_idx)], run_time=1.2)
        reset = T("上下文重置", size=22, color=RED).move_to([4.6, 2.75, 0])
        back = VGroup(*[tok(LIME, s3[i].get_center()) for i in range(3)])
        self.sayx("重置后先读回笔记再接着干，原文里 Claude 玩宝可梦就靠这个。",
                 FadeOut(c3, shift=UP * 0.2), FadeIn(reset), run_time=0.9, after=2.4)
        self.play_more(*[TransformFromCopy(nlines[k], back[k]) for k in range(3)], run_time=1.2)
        pk = VGroup(T("· 最近 1,234 步：在 1 号道路练级", 22, INK),
                    T("· 皮卡丘已升 8 级，目标是 10 级", 22, INK))
        pk.arrange(DOWN, buff=0.16, aligned_edge=LEFT).next_to(nh, DOWN, buff=0.3)
        nh2 = T("原文例子：Claude 玩宝可梦的笔记", size=22, color=LIME, weight=BOLD).move_to(nh)
        self.play_more(ReplacementTransform(nlines, pk), Transform(nh, nh2), FadeOut(reset), run_time=1.2)
        self.play_more(Indicate(pk, color=LIME, scale_factor=1.03), run_time=1.6)
        self.wipe()

        # ---- sub-agents
        main = box(4.6, 0.62, OC, label="主代理：高层计划 + 汇总", size=22).move_to([0, 2.45, 0])
        ms = slots(10, 1.6); mf = frame(ms)
        mcells = VGroup(*[tok(QC, ms[i].get_center()) for i in range(2)])
        subs, sbars, sfr, scells = VGroup(), [], VGroup(), []
        xs = [-4.2, 0.0, 4.2]
        for x in xs:
            subs.add(box(2.6, 0.55, PURPLE, label="子代理 sub-agent", size=20).move_to([x, 0.35, 0]))
            b = slots(7, -0.45, xc=x)
            sbars.append(b); sfr.add(frame(b))
            scells.append(VGroup(*[tok(c, b[i].get_center()) for i, c in enumerate([XC, KC, KC, XC, KC, KC, KC])]))
        arr = VGroup(*[arrow(mf.get_bottom(), s.get_top(), color=INK2) for s in subs])
        tens = T("每个子代理可能用掉几万 token（原文）", size=20, color=INK2).move_to([0, -1.1, 0])
        self.sayx("第三招子代理：各用干净窗口深挖，可能用掉几万 token。",
                 FadeIn(main), FadeIn(ms), Create(mf), FadeIn(mcells), *[GrowArrow(a) for a in arr],
                 FadeIn(subs), *[FadeIn(b) for b in sbars], Create(sfr), run_time=1.4, after=1.4)
        self.play_more(*[LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in sc], lag_ratio=0.15) for sc in scells],
                       FadeIn(tens), run_time=1.4)
        dist = VGroup(*[tok(OC, ms[2 + k].get_center(), op=0.95) for k in range(3)])
        dl = T("只交回 1,000–2,000 token 的精炼摘要（原文）", size=20, color=OC).move_to([0, -1.7, 0])
        self.sayx("但只交回 1,000–2,000 token 的摘要。",
                 FadeIn(dl), *[VGroup(*scells[k]).animate.set_opacity(0.25) for k in range(3)], run_time=0.8, after=1.3)
        self.play_more(*[TransformFromCopy(scells[k][-1], dist[k]) for k in range(3)], run_time=1.3)
        self.wipe()

        # ---- which one when
        rows = [("压缩", OC, "需要大量来回的对话：保持对话连贯"),
                ("结构化笔记", LIME, "有清晰里程碑的迭代开发"),
                ("多代理", PURPLE, "可并行探索的复杂研究与分析")]
        tb = VGroup()
        for nm, c, txt in rows:
            k = box(2.6, 0.75, c, label=nm, size=24)
            t = T(txt, size=24, color=INK)
            tb.add(VGroup(k, t).arrange(RIGHT, buff=0.5))
        tb.arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to([0, 0.35, 0])
        hd = T("原文：怎么选，看任务特点", size=24, color=INK2).move_to([0, 2.55, 0])
        self.say("怎么选：长对话用压缩，有里程碑用笔记，并行研究用多代理。",
                 FadeIn(hd), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in tb], lag_ratio=0.4), run_time=2.0)
