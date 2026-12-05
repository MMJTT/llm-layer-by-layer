import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
import collections

# =====================================================================================
#  Tokenizer 与解码采样: byte-level BPE, greedy / temperature / top-k / top-p /
#  repetition penalty, speculative decoding (Leviathan et al. 2023).
#  Every number on screen is computed or asserted below.
# =====================================================================================
ONLY = os.environ.get("TOKDEC_ONLY")          # e.g. "3,4" renders only those sections
if os.environ.get("TOKDEC_DRAFT"):
    config.pixel_width, config.pixel_height, config.frame_rate = 854, 480, 15


def B(a):
    """Animation builders (.animate) ignore a run_time set afterwards; build them first."""
    return a.build() if hasattr(a, "build") else a


# ---------------------------------------------------------------- byte-level BPE (toy)
CORPUS = "学习，再学习，机器学习，深度学习。learn, relearn, learner, learning."


def pretok(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if "一" <= c <= "鿿":
            j = i
            while j < len(s) and "一" <= s[j] <= "鿿":
                j += 1
            out.append(s[i:j]); i = j
        elif c == " " or c.isascii() and c.isalpha():
            j = i + 1 if c == " " else i
            while j < len(s) and s[j].isascii() and s[j].isalpha():
                j += 1
            out.append(s[i:j]); i = j
        else:
            out.append(c); i += 1
    return out


PIECES = pretok(CORPUS)
assert PIECES == ["学习", "，", "再学习", "，", "机器学习", "，", "深度学习", "。", "learn", ",", " relearn", ",",
                  " learner", ",", " learning", "."]
WCOUNT = collections.Counter(PIECES)
WORDS = list(dict.fromkeys(PIECES))           # unique pieces, first-seen order


def bpe_train(words, counts, n):
    state = {w: [bytes([b]) for b in w.encode()] for w in words}
    merges, log = [], []
    for _ in range(n):
        pc, first, k = collections.Counter(), {}, 0
        for w in words:
            s = state[w]
            for a, b in zip(s, s[1:]):
                pc[(a, b)] += counts[w]
                if (a, b) not in first:
                    first[(a, b)] = k; k += 1
        best = max(pc, key=lambda p: (pc[p], -first[p]))
        ties = sorted([p for p in pc if pc[p] == pc[best]], key=lambda p: first[p])
        merges.append(best); log.append((pc[best], ties))
        for w in words:
            s, out, i = state[w], [], 0
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == best:
                    out.append(s[i] + s[i + 1]); i += 2
                else:
                    out.append(s[i]); i += 1
            state[w] = out
    # what would a 13th round find?
    pc = collections.Counter()
    for w in words:
        for a, b in zip(state[w], state[w][1:]):
            pc[(a, b)] += counts[w]
    return merges, log, state, max(pc.values())


def bpe_encode(text, merges):
    toks = [bytes([b]) for b in text.encode()]
    for a, b in merges:
        out, i = [], 0
        while i < len(toks):
            if i + 1 < len(toks) and toks[i] == a and toks[i + 1] == b:
                out.append(a + b); i += 2
            else:
                out.append(toks[i]); i += 1
        toks = out
    return toks


def lab(b):
    """Display label of a byte string: decoded text where possible, hex for the leftover bytes."""
    try:
        return b.decode().replace(" ", "␣")
    except UnicodeDecodeError:
        pass
    for cut in range(len(b), 0, -1):          # longest decodable prefix
        try:
            head = b[:cut].decode()
            return head.replace(" ", "␣") + "·" + "".join(f"{x:02X}" for x in b[cut:])
        except UnicodeDecodeError:
            continue
    return "".join(f"{x:02X}" for x in b)


MERGES, MLOG, FINAL, NEXT_MAX = bpe_train(WORDS, WCOUNT, 12)
assert NEXT_MAX == 1                                    # after 12 merges every pair occurs once
assert [lab(a + b) for a, b in MERGES] == ["E5AD", "学", "学·E4", "学·E4B9", "学习", "le", "lea", "lear", "learn",
                                          "EFBC", "，", "␣learn"]
assert MLOG[0][0] == 4 and len(MLOG[0][1]) == 9 and MLOG[0][1][0] == (b"\xe5", b"\xad")
assert MLOG[1][0] == 4 and MLOG[9][0] == 3 and MLOG[11][0] == 2
assert WCOUNT["，"] == 3 and WCOUNT[","] == 3
ENC1 = bpe_encode("学习率", MERGES)
ENC2 = bpe_encode(" relearning", MERGES)
ENC3 = bpe_encode("鲸", MERGES)
assert [lab(t) for t in ENC1] == ["学习", "E7", "8E", "87"]
assert [lab(t) for t in ENC2] == ["␣", "r", "e", "learn", "i", "n", "g"]
assert [lab(t) for t in ENC3] == ["E9", "B2", "B8"]
assert "猫".encode() == b"\xe7\x8c\xab" and "a".encode() == b"a" and "😀".encode() == b"\xf0\x9f\x98\x80"

# MiniMind tokenizer (6400 tokens), outputs recorded from its tokenizer.json
MM_IDS = {"今天": 5640, "天气": 3660, "很": 1574, "好": 658}
MM_EX = [("今天天气很好", ["今天", "天气", "很", "好"]),
         ("我爱机器学习", ["我", "爱", "机器学习"]),
         ("鲸鱼", ["E9B2", "B8", "鱼"]),
         ("魑魅魍魉", ["E9AD", "91", "E9AD", "85", "E9AD", "8D", "E9AD", "89"]),
         (" learning", ["␣learning"]),
         ("learning", ["le", "ar", "ning"])]
assert "鲸".encode() == b"\xe9\xb2\xb8" and "魑魅魍魉".encode().hex().upper() == "E9AD91E9AD85E9AD8DE9AD89"

# ---------------------------------------------------------------- sampling numbers
CW = ["好", "热", "冷", "不", "晴", "闷"]
CZ = np.array([3.0, 2.2, 1.8, 1.2, 0.6, 0.1])


def softmax(z, T=1.0):
    e = np.exp((np.asarray(z, float) - np.max(z)) / T)
    return e / e.sum()


P1 = softmax(CZ)
pc = lambda x: f"{100 * x:.1f}%"
assert [pc(x) for x in P1] == ["48.5%", "21.8%", "14.6%", "8.0%", "4.4%", "2.7%"]
assert pc(softmax(CZ, 0.5)[0]) == "75.1%" and pc(softmax(CZ, 0.2)[0]) == "98.0%" and pc(softmax(CZ, 2)[0]) == "31.6%"
assert [f"{np.exp(0.8 / t):.2f}" for t in (1, 0.5, 2)] == ["2.23", "4.95", "1.49"]
TOPK = P1[:3] / P1[:3].sum()
assert pc(P1[:3].sum()) == "84.9%" and [pc(x) for x in TOPK] == ["57.1%", "25.7%", "17.2%"]
CUM = np.cumsum(P1)
assert [pc(x) for x in CUM[:4]] == ["48.5%", "70.3%", "84.9%", "92.9%"] and CUM[2] < 0.9 <= CUM[3]
PEAK_W = ["国", "家", "人", "党", "中", "的"]; PEAK = np.array([0.95, 0.02, 0.012, 0.008, 0.006, 0.004])
FLAT_W = ["蓝", "红", "绿", "黑", "白", "紫"]; FLAT = np.array([0.25, 0.21, 0.18, 0.15, 0.12, 0.09])
assert np.isclose(PEAK.sum(), 1) and np.isclose(FLAT.sum(), 1)
assert np.argmax(np.cumsum(PEAK) >= 0.9) == 0 and np.argmax(np.cumsum(FLAT) >= 0.9) == 4
assert pc(np.cumsum(FLAT)[4]) == "91.0%"
THETA = 1.3
CZ_PEN = CZ.copy(); CZ_PEN[0] = CZ[0] / THETA
P_PEN = softmax(CZ_PEN)
assert f"{CZ_PEN[0]:.2f}" == "2.31" and pc(P_PEN[0]) == "32.0%"

# ---------------------------------------------------------------- speculative decoding
SP = np.array([0.5, 0.3, 0.15, 0.05]); SQ = np.array([0.3, 0.5, 0.1, 0.1]); SW = ["A", "B", "C", "D"]
SMIN = np.minimum(SP, SQ); SRES = np.maximum(0, SP - SQ)
assert np.allclose(SMIN, [0.3, 0.3, 0.1, 0.05]) and np.isclose(SMIN.sum(), 0.75)
assert np.allclose(SRES, [0.2, 0, 0.05, 0]) and np.isclose(SRES.sum(), 0.25) and np.allclose(SMIN + SRES, SP)
_rng = np.random.default_rng(0); _N = 100000
_x = _rng.choice(4, size=_N, p=SQ); _u = _rng.random(_N)
_acc = _u < np.minimum(1, SP[_x] / SQ[_x])
_res = _rng.choice(4, size=_N, p=SRES / SRES.sum())
SIM = np.bincount(np.where(_acc, _x, _res), minlength=4) / _N
SIMQ = np.bincount(_x, minlength=4) / _N
assert [f"{v:.3f}" for v in SIM] == ["0.498", "0.302", "0.149", "0.050"]
assert [f"{v:.2f}" for v in SIMQ[:2]] == ["0.30", "0.50"] and abs(_acc.mean() - 0.75) < 0.005


def exp_tokens(a, g):
    return (1 - a ** (g + 1)) / (1 - a)


assert f"{exp_tokens(0.8, 4):.2f}" == "3.36" and f"{exp_tokens(0.8, 4) / (4 * 0.05 + 1):.1f}" == "2.8"
# worked round: (token, p, q, u)
ROUND = [("好", 0.485, 0.40, None), ("，", 0.45, 0.60, 0.31), ("适合", 0.20, 0.50, 0.72), ("出门", None, None, None)]
assert ROUND[0][1] >= ROUND[0][2] and np.isclose(ROUND[1][1] / ROUND[1][2], 0.75) and 0.31 < 0.75
assert np.isclose(ROUND[2][1] / ROUND[2][2], 0.40) and 0.72 > 0.40

# colours
BYTE_C, CN_C, EN_C, PART_C = XC, OC, VC, KC
PC_, QC_ = QC, CYAN                         # target p blue, draft q cyan


def kind_color(b):
    if len(b) == 1:
        return KC if b[0] >= 0x80 else XC
    try:
        s = b.decode()
    except UnicodeDecodeError:
        return KC
    return OC if any("一" <= c <= "鿿" or c in "，。" for c in s) else VC


def tile(label, color=QC, h=0.46, size=21, minw=0.5, pad=0.2, op=0.2):
    mono = all(ord(c) < 128 or c in "␣·" for c in label)
    t = (M if mono else T)(label, size=size, color=INK)
    w = max(minw, t.width + pad)
    r = RoundedRectangle(corner_radius=0.08, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=op)
    t.move_to(r)
    return VGroup(r, t)


def btile(b, **kw):
    return tile(lab(b), kind_color(b), **kw)


def row_of(bs, **kw):
    g = VGroup(*[btile(b, **kw) for b in bs])
    g.arrange(RIGHT, buff=0.06)
    return g


def bars(vals, words, color, x0=-4.0, bw=0.9, gap=0.35, base=-1.6, hmax=3.4, vmax=None, labels=True,
         fmtf=None, wsize=30, vsize=22, colors=None):
    """Vertical bar chart. Returns VGroup(bars, word labels, value labels)."""
    vmax = vmax or max(vals)
    rs, ws, vs = VGroup(), VGroup(), VGroup()
    for i, (v, w) in enumerate(zip(vals, words)):
        x = x0 + i * (bw + gap)
        h = max(0.02, hmax * v / vmax)
        c = colors[i] if colors else color
        r = Rectangle(width=bw, height=h, stroke_width=0, fill_color=c, fill_opacity=0.85)
        r.move_to([x, base + h / 2, 0])
        rs.add(r)
        ws.add(T(w, size=wsize, color=INK).move_to([x, base - 0.32, 0]))
        if labels:
            vs.add(M((fmtf or pc)(v), size=vsize, color=INK).next_to(r, UP, buff=0.1))
    return VGroup(rs, ws, vs)


def interval(probs, words, colors, x0=-5.0, x1=5.0, y=0.0, h=0.55, size=24):
    """0..1 strip cut into segments by probability."""
    g = VGroup()
    x = x0
    for p, w, c in zip(probs, words, colors):
        wd = (x1 - x0) * p
        r = Rectangle(width=max(wd, 0.001), height=h, stroke_color=BG, stroke_width=2, fill_color=c,
                      fill_opacity=0.85).move_to([x + wd / 2, y, 0])
        t = T(w, size=size, color=BG if wd > 0.45 else INK, weight=BOLD).move_to(r)
        if wd <= 0.45:
            t.set_opacity(0)
        g.add(VGroup(r, t))
        x += wd
    return g


SIX = [OC, KC, SC, PURPLE, CYAN, LIME]
RX = 4.4                                     # right-hand text column centre


def fit(m, w=4.3):
    if m.width > w:
        m.scale_to_fit_width(w)
    return m


class TokDec(Explainer):
    def S(self, text, *anims, **kw):
        self.say(text, *[B(a) for a in anims], **kw)

    def construct(self):
        secs = [self.s1, self.s2, self.s3, self.s4, self.s5, self.s6, self.s7, self.s8]
        want = None if not ONLY else {int(x) for x in ONLY.split(",")}
        if want is None:
            self.title_card("Tokenizer 与解码采样", "BPE 怎么切词 · 温度与 top-p 怎么选词 · 投机解码怎么提速", tag="动手微调前的基础")
        for i, f in enumerate(secs, 1):
            if want is None or i in want:
                f()
                self.wipe()
        if want is None:
            self.end_card([
                "BPE 从 256 个字节出发，反复合并最常见的相邻对",
                "字节级 BPE 永远没有 UNK，生僻字只是多几个 token",
                "中文费 token：起点是 3 个字节，合不合并全看语料",
                "温度改形状不改排序；top-k、top-p 砍掉长尾",
                "投机解码：min(p, q) 加 (p − q)⁺ 正好等于 p",
                "加速看接受率 α：草稿越像大模型，每轮收获越多",
            ])

    # ================================================================== 1
    def s1(self):
        self.section("模型读的是编号", "1")
        sent = T("今天天气很", size=56, color=INK).move_to(UP * 2.1)
        self.S("模型读不了文字，它只认识一串整数编号。", FadeIn(sent, shift=DOWN * 0.2))
        toks = VGroup(*[tile(w, OC, h=0.8, size=40, pad=0.4) for w in ["今天", "天气", "很"]]).arrange(RIGHT, buff=0.3)
        toks.move_to(UP * 2.1)
        self.S("第一步是分词：把「今天天气很」切成 3 个 token。", ReplacementTransform(sent, toks))
        ids = VGroup(*[M(str(MM_IDS[w]), size=30, color=QC).next_to(t, DOWN, buff=0.3) for t, w in zip(toks, ["今天", "天气", "很"])])
        self.S("每个 token 查词表得到编号：5640、3660、1574。", LaggedStart(*[FadeIn(i, shift=DOWN * 0.2) for i in ids], lag_ratio=0.3))
        vocab = VGroup(T("词表", size=26, color=INK2), M("6400", size=34, color=QC)).arrange(RIGHT, buff=0.25)
        vocab.to_edge(RIGHT, buff=0.8).shift(UP * 2.1)
        self.S("这是 MiniMind 的真实分词器，词表一共 6400 个 token。", FadeIn(vocab))
        model = box(3.0, 1.0, QC, label="Transformer", size=28).move_to(LEFT * 3.6 + DOWN * 0.8)
        a1 = arrow(ids.get_bottom() + DOWN * 0.05, model.get_top(), color=INK2)
        rng = np.random.default_rng(7)
        lg = rng.normal(0, 1, 120); lg[80] = 3.4
        strip = VGroup(*[Rectangle(width=0.045, height=0.1 + 0.32 * (v + 3), stroke_width=0, fill_color=OC,
                                   fill_opacity=0.8) for v in lg]).arrange(RIGHT, buff=0.012, aligned_edge=DOWN)
        strip.move_to(RIGHT * 2.6 + DOWN * 0.8)
        lgl = T("6400 个 logits", size=26, color=OC).next_to(strip, DOWN, buff=0.15)
        a2 = arrow(model.get_right(), strip.get_left(), color=INK2)
        self.S("编号送进模型，出来的是 6400 个分数，叫 logits，每个 token 一个。",
               LaggedStart(Create(a1), FadeIn(model), Create(a2), FadeIn(strip, lag_ratio=0.02), FadeIn(lgl), lag_ratio=0.3), run_time=2.4)
        hi = strip[80]
        pick = tile("好", OC, h=0.8, size=40, pad=0.4).next_to(hi, UP, buff=0.2)
        self.S("第二步是解码：从这些分数里选出下一个 token。", hi.animate.set_fill(SC, 1), FadeIn(pick, shift=UP * 0.2))
        pid = M(str(MM_IDS["好"]), size=30, color=QC)
        tgt = pick.copy().next_to(toks, RIGHT, buff=0.3)
        pid.next_to(tgt, DOWN, buff=0.3)
        loop = CurvedArrow(strip.get_bottom() + DOWN * 0.6 + RIGHT * 0.2, model.get_bottom() + DOWN * 0.1,
                           color=INK2, angle=-TAU / 6)
        self.S("选中「好」，编号 658，接到句子后面，再跑下一轮。",
               Succession(pick.animate.move_to(tgt), FadeIn(pid)), FadeOut(vocab))
        self.wipe()
        parts = VGroup(
            VGroup(tile("怎么切", OC, h=0.9, size=36, pad=0.6), T("分词：字节与 BPE", size=28, color=INK)).arrange(DOWN, buff=0.3),
            VGroup(tile("怎么选", SC, h=0.9, size=36, pad=0.6), T("采样：温度、top-k、top-p", size=28, color=INK)).arrange(DOWN, buff=0.3),
            VGroup(tile("选得快", QC, h=0.9, size=36, pad=0.6), T("投机解码", size=28, color=INK)).arrange(DOWN, buff=0.3),
        ).arrange(RIGHT, buff=1.0).move_to(UP * 0.3)
        self.S("这集分三段：先讲怎么切，再讲怎么选，最后讲怎么选得更快。",
               LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in parts], lag_ratio=0.4), run_time=2.0)

    # ================================================================== 2
    def s2(self):
        self.section("从字节开始", "2")
        h1 = T("按词切", size=34, color=KC, weight=BOLD).move_to(LEFT * 4.2 + UP * 2.4)
        h2 = T("按字切", size=34, color=PURPLE, weight=BOLD).move_to(UP * 2.4)
        h3 = T("按字节切", size=34, color=VC, weight=BOLD).move_to(RIGHT * 4.2 + UP * 2.4)
        self.S("词表该按什么单位来建？先看两种最直接的。", FadeIn(h1), FadeIn(h2))
        w1 = VGroup(tile("the", VC, size=26), tile("cat", VC, size=26), tile("sat", VC, size=26)).arrange(RIGHT, buff=0.12)
        w2 = VGroup(tile("ChatGPT", RED, size=26), tile("unfriendliness", RED, size=26)).arrange(DOWN, buff=0.18)
        w1.next_to(h1, DOWN, buff=0.5); w2.next_to(w1, DOWN, buff=0.4)
        self.S("按词切：常见词好办，可新词、人名、长单词一来，词表里就没有。", FadeIn(w1), FadeIn(w2, shift=UP * 0.2))
        unk = VGroup(tile("UNK", RED, size=26, op=0.5), tile("UNK", RED, size=26, op=0.5)).arrange(DOWN, buff=0.18).move_to(w2)
        self.S("没见过的词只能变成 UNK，信息直接丢了。", ReplacementTransform(w2, unk))
        c1 = VGroup(*[tile(c, PURPLE, size=30) for c in "我爱猫"]).arrange(RIGHT, buff=0.1).next_to(h2, DOWN, buff=0.5)
        big = VGroup(T("Unicode 字符", size=26, color=INK), T("15 万+", size=34, color=PURPLE)).arrange(DOWN, buff=0.15)
        big.next_to(c1, DOWN, buff=0.4)
        self.S("按字切：中文常用字几千个，再加上生僻字和各国文字，Unicode 有十几万个字符。", FadeIn(c1), FadeIn(big))
        c2 = VGroup(*[tile(c, PURPLE, size=24, minw=0.36, pad=0.12) for c in "learning"]).arrange(RIGHT, buff=0.05)
        c2.next_to(big, DOWN, buff=0.4)
        self.S("而且英文按字母切，同样一句话序列会长好几倍。", FadeIn(c2, lag_ratio=0.1))
        self.play(FadeOut(VGroup(h1, w1, unk, h2, c1, big, c2)), h3.animate.move_to(UP * 2.4), run_time=0.6)
        rows = VGroup()
        for s, col in [("a", VC), ("猫", OC), ("😀", PURPLE)]:
            ch = T(s, size=44, color=INK) if s != "😀" else T("表情", size=34, color=INK)
            bs = VGroup(*[tile(f"{b:02X}", KC if b >= 0x80 else XC, size=26, h=0.6, minw=0.8) for b in s.encode()]).arrange(RIGHT, buff=0.1)
            n = T(f"{len(s.encode())} 个字节", size=28, color=col)
            r = VGroup(ch, arrow(ORIGIN, RIGHT * 1.0, color=INK2), bs, n).arrange(RIGHT, buff=0.4)
            rows.add(r)
        rows.arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to(DOWN * 0.1)
        self.S("字节级 BPE 的做法：先把文字编码成 UTF-8 字节。", FadeIn(rows[0]), FadeIn(rows[1]))
        self.S("英文字母 1 个字节，汉字 3 个字节，表情 4 个字节。", FadeIn(rows[2]),
               Indicate(rows[1][2]), run_time=1.5)
        self.play(FadeOut(rows), run_time=0.5)
        grid = VGroup(*[Square(0.27, stroke_color=LINE, stroke_width=1, fill_color=KC if k >= 128 else XC,
                               fill_opacity=0.55) for k in range(256)]).arrange_in_grid(8, 32, buff=0.04)
        grid.move_to(UP * 0.25)
        g0 = M("00", size=22, color=INK).next_to(grid, LEFT, buff=0.2).align_to(grid, UP)
        g1 = M("FF", size=22, color=INK).next_to(grid, RIGHT, buff=0.2).align_to(grid, DOWN)
        self.S("字节一共只有 256 种，从 00 到 FF；任何文字都能写成一串字节。",
               LaggedStart(*[FadeIn(s) for s in grid], lag_ratio=0.004), FadeIn(g0), FadeIn(g1), run_time=2.0)
        cap = T("初始词表 = 256 个字节", size=34, color=VC, weight=BOLD).move_to(h3)
        self.S("所以初始词表就是这 256 个字节，永远不会遇到不认识的字。", ReplacementTransform(h3, cap))
        m3 = VGroup(tile("E7", KC, size=26, h=0.6, minw=0.8), tile("8C", KC, size=26, h=0.6, minw=0.8),
                    tile("AB", KC, size=26, h=0.6, minw=0.8)).arrange(RIGHT, buff=0.1).next_to(grid, DOWN, buff=0.4)
        cat = tile("猫", OC, size=34, h=0.6, minw=1.0).move_to(m3)
        self.S("可只用字节，一个汉字要占 3 个 token，太浪费了。", FadeIn(m3))
        self.S("BPE 要做的，就是把经常挨在一起的字节合并成新 token。", ReplacementTransform(m3, cat), run_time=1.4)

    # ================================================================== 3
    def _layout_rows(self, states, x0=-6.3, y0=2.6, dy=0.44):
        rows = VGroup()
        for k, w in enumerate(WORDS):
            r = row_of(states[w], h=0.38, size=19, minw=0.44, pad=0.14)
            r.move_to([0, y0 - k * dy, 0]).align_to([x0 + 0.95, 0, 0], LEFT)
            rows.add(r)
        return rows

    def _merge_anim(self, rows, states, pair, row_tiles):
        """Return (animations, new_rows) merging `pair` in every row."""
        a, b = pair
        anims, new_rows = [], VGroup()
        for k, w in enumerate(WORDS):
            s = states[w]
            out, groups, i = [], [], 0
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == pair:
                    out.append(s[i] + s[i + 1]); groups.append((i, i + 1)); i += 2
                else:
                    out.append(s[i]); groups.append((i,)); i += 1
            states[w] = out
            nr = row_of(out, h=0.38, size=19, minw=0.44, pad=0.14)
            nr.move_to(row_tiles[k].get_center()).align_to(row_tiles[k], LEFT)
            keep = VGroup()
            for g, nt in zip(groups, nr):
                if len(g) == 1:
                    anims.append(row_tiles[k][g[0]].animate.move_to(nt)); keep.add(row_tiles[k][g[0]])
                else:
                    anims.append(ReplacementTransform(VGroup(row_tiles[k][g[0]], row_tiles[k][g[1]]), nt)); keep.add(nt)
            new_rows.add(keep)
        return [B(x) for x in anims], new_rows

    def s3(self):
        self.section("BPE 训练：一步步合并", "3")
        corp = T(CORPUS, size=30, color=INK).move_to(UP * 1.2)
        if corp.width > 12.8:
            corp.scale_to_fit_width(12.8)
        self.S("拿这段中英混合的小语料来训练。", FadeIn(corp, shift=UP * 0.2), run_time=1.2)
        pieces = VGroup(*[tile(p.replace(" ", "␣"), OC if not p[0].isascii() else (VC if p.strip().isalpha() else XC),
                               size=22, h=0.5, minw=0.36, pad=0.16) for p in PIECES])
        pieces[:8].arrange(RIGHT, buff=0.12).move_to(UP * 0.2)
        pieces[8:].arrange(RIGHT, buff=0.12).move_to(DOWN * 0.6)
        self.S("先粗切：按标点和空格分开，空格跟着后面的英文词。合并只在这些小块内部发生。",
               ReplacementTransform(corp, pieces), run_time=1.6)
        self.play(FadeOut(pieces), run_time=0.5)
        # word table with counts, as byte tiles
        states = {w: [bytes([b]) for b in w.encode()] for w in WORDS}
        words_g = VGroup()
        for k, w in enumerate(WORDS):
            t = tile(w.replace(" ", "␣"), OC if not w[0].isascii() else (VC if w.strip().isalpha() else XC), size=19, h=0.38, minw=0.4, pad=0.14)
            t.move_to([0, 2.6 - k * 0.44, 0]).align_to([-5.35, 0, 0], LEFT)
            words_g.add(t)
        counts = VGroup(*[M(f"×{WCOUNT[w]}", size=20, color=OC if WCOUNT[w] > 1 else INK2).move_to([-5.95, 2.6 - k * 0.44, 0])
                          for k, w in enumerate(WORDS)])
        self.S("相同的小块合在一起数次数：全角逗号和半角逗号各出现 3 次，其他都是 1 次。",
               LaggedStart(*[FadeIn(x) for x in words_g], lag_ratio=0.08), FadeIn(counts), run_time=1.8)
        rows = self._layout_rows(states)
        self.S("每个小块拆成字节：汉字的字节是橙色，每个字 3 个；英文字母和空格各 1 个，是灰色。",
               *[ReplacementTransform(words_g[k], rows[k]) for k in range(len(WORDS))], run_time=1.6)
        # pair tally for round 1
        cnt, ties = MLOG[0]
        tl = VGroup(T("第 1 轮：相邻字节对", size=24, color=INK, weight=BOLD))
        for (a, b) in ties[:6]:
            tl.add(VGroup(M(f"{lab(a)} {lab(b)}", size=22, color=KC if a[0] >= 0x80 else INK),
                          M(f"×{cnt}", size=22, color=OC)).arrange(RIGHT, buff=0.5))
        tl.add(M("…", size=22, color=INK))
        tl.arrange(DOWN, buff=0.16, aligned_edge=LEFT).move_to([3.9, 0.6, 0])
        firsts = VGroup(*[SurroundingRectangle(VGroup(rows[k][i], rows[k][i + 1]), color=OC, buff=0.04, stroke_width=3)
                          for k, w in enumerate(WORDS) for i in range(len(states[w]) - 1)
                          if (states[w][i], states[w][i + 1]) == MERGES[0]])
        assert MERGES[0] == (b"\xe5", b"\xad") and len(firsts) > 0
        self.S("第一轮：数所有相邻的字节对，每次出现都要乘上小块本身的次数。", FadeIn(tl[0]), FadeIn(tl[1:], lag_ratio=0.15), run_time=1.6)
        self.S("最多的是 4 次，有 9 个对并列；这里规定并列时取最先出现的那个：E5 和 AD。",
               Create(firsts), tl[1].animate.set_color(OC), run_time=1.2)
        mt_head = T("合并表", size=24, color=INK, weight=BOLD).move_to([4.6, 2.75, 0])
        mt = VGroup()

        def mrow(i):
            a, b = MERGES[i]
            r = VGroup(M(f"{i + 1:>2}", size=19, color=INK2), M(f"{lab(a)} + {lab(b)}", size=19, color=INK) if all(ord(c) < 128 or c in "␣·" for c in lab(a) + lab(b)) else T(f"{lab(a)} + {lab(b)}", size=19, color=INK),
                       T("→", size=19, color=INK2), btile(a + b, h=0.36, size=17, minw=0.4, pad=0.12)).arrange(RIGHT, buff=0.15)
            r.move_to([4.5, 2.3 - i * 0.4, 0]).align_to([2.55, 0, 0], LEFT)
            return r

        anims, rows2 = self._merge_anim(rows, states, MERGES[0], rows)
        r0 = mrow(0)
        self.S("把所有的 E5 AD 换成一个新 token，记进合并表第 1 条。",
               FadeOut(tl), FadeOut(firsts), *anims, FadeIn(mt_head), FadeIn(r0), run_time=1.4)
        rows = rows2; mt.add(r0)

        def step(i, text=None, rt=1.0, extra_anims=()):
            nonlocal rows
            anims, rn = self._merge_anim(rows, states, MERGES[i], rows)
            r = mrow(i)
            mt.add(r)
            if text:
                self.S(text, *anims, FadeIn(r), *extra_anims, run_time=rt)
            else:
                self.play(*anims, FadeIn(r), run_time=rt)
            rows = rn

        step(1, "第二轮重新数：新 token 和 A6 挨着出现 4 次，合并之后正好是一个完整的「学」。", rt=1.4)
        step(2, "接着三轮：「学」先吞下「习」的第一个字节，再吞第二个、第三个。", rt=1.0)
        step(3, None, rt=0.9)
        step(4, "「学习」成了一个 token。", rt=1.0)
        self.S("注意中间那两步：token 里只有一个半字。合并只看频率，从来不管字的边界。",
               Indicate(mt[2], color=KC), Indicate(mt[3], color=KC), run_time=1.6)
        step(5, "英文这边：l 加 e，再依次加上 a、r、n，4 轮拼出 learn。", rt=0.9)
        step(6, None, rt=0.7)
        step(7, None, rt=0.7)
        step(8, None, rt=0.8)
        step(9, "全角逗号的 3 个字节出现了 3 次，两轮就合成了一个 token。", rt=1.0)
        step(10, None, rt=0.8)
        step(11, "第 12 轮：空格和 learn 挨着出现 2 次，合出带空格的 learn。", rt=1.2)
        self.S("再往后，每个字节对都只出现 1 次，这个小例子就停在这里。", Indicate(rows, scale_factor=1.03, color=INK))
        vs = VGroup(M("256", size=40, color=XC), T("+ 12 =", size=34, color=INK), M("268", size=40, color=VC)).arrange(RIGHT, buff=0.3)
        vs.scale(1.3).move_to([-2.4, 0.3, 0])
        self.play(FadeOut(rows), FadeOut(counts), run_time=0.5)
        self.S("词表从 256 长到 268。真实训练会一直合并到目标大小：MiniMind 停在 6400，Qwen2.5 大约 15 万。", FadeIn(vs, shift=UP * 0.2))
        self.S("所以 BPE 训练的产物只有两样：词表，和一张有先后顺序的合并表。",
               Indicate(mt, color=OC, scale_factor=1.04), run_time=1.4)
        self.mt_keep = mt

    # ================================================================== 4
    def s4(self):
        self.section("切新句子，中文为什么费 token", "4")
        title = T("学习率 relearning", size=38, color=INK).move_to(UP * 2.3)
        r1 = row_of([bytes([b]) for b in "学习率".encode()], h=0.6, size=24, minw=0.66)
        r2 = row_of([bytes([b]) for b in " relearning".encode()], h=0.6, size=24, minw=0.5)
        r1.move_to(UP * 0.9); r2.move_to(DOWN * 0.3)
        self.S("用学到的合并表切一段新文字：「学习率 relearning」。先拆成字节。", FadeIn(title), FadeIn(r1), FadeIn(r2))
        s1 = [bytes([b]) for b in "学习率".encode()]
        s2 = [bytes([b]) for b in " relearning".encode()]

        def apply(s, pair):
            out, groups, i = [], [], 0
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == pair:
                    out.append(s[i] + s[i + 1]); groups.append((i, i + 1)); i += 2
                else:
                    out.append(s[i]); groups.append((i,)); i += 1
            return out, groups

        def morph(row, s, pair, **kw):
            out, groups = apply(s, pair)
            if len(out) == len(s):
                return [], row, s
            nr = row_of(out, **kw).move_to(row)
            an, keep = [], VGroup()
            for g, nt in zip(groups, nr):
                if len(g) == 1:
                    an.append(row[g[0]].animate.move_to(nt)); keep.add(row[g[0]])
                else:
                    an.append(ReplacementTransform(VGroup(row[g[0]], row[g[1]]), nt)); keep.add(nt)
            return [B(x) for x in an], keep, out

        ptr = T("合并表第 1 条", size=28, color=OC).move_to(DOWN * 1.6)
        first = True
        for i, pair in enumerate(MERGES):
            an1, r1, s1 = morph(r1, s1, pair, h=0.6, size=24, minw=0.66)
            an2, r2, s2 = morph(r2, s2, pair, h=0.6, size=24, minw=0.5)
            nptr = T(f"合并表第 {i + 1} 条：{lab(pair[0])} + {lab(pair[1])}", size=28, color=OC).move_to(DOWN * 1.6)
            if first:
                self.S("再按合并表的顺序一条条照做：第 1 条能用就全用上，再看第 2 条，一直到最后。",
                       FadeIn(nptr), *an1, *an2, run_time=1.2)
                first = False
            else:
                self.play(FadeTransform(ptr, nptr), *an1, *an2, run_time=0.45)
            ptr = nptr
        assert [lab(t) for t in s1] == ["学习", "E7", "8E", "87"] and len(s2) == 7
        self.play(FadeOut(ptr), run_time=0.3)
        self.S("结果：「学习」是一个 token；「率」训练时没见过，留成 3 个字节。", Indicate(r1[1:], color=KC))
        self.S("relearning 也一样：拼出已有的 learn，剩下的空格、r、e、i、n、g 各占一个，共 7 个。", Indicate(r2, color=VC))
        whale = VGroup(T("鲸", size=44, color=INK), arrow(ORIGIN, RIGHT, color=INK2), row_of(ENC3, h=0.6, size=24, minw=0.66)).arrange(RIGHT, buff=0.35)
        whale.move_to(DOWN * 1.6)
        self.S("再生僻的字，最差也就是多几个字节 token，永远不会变成 UNK。这是字节级 BPE 最大的好处。", FadeIn(whale))
        self.wipe()
        # MiniMind table
        head = T("MiniMind 分词器（词表 6400）", size=30, color=QC, weight=BOLD).move_to(UP * 2.6)
        tab = VGroup()
        for src, toks in MM_EX:
            col = [KC if all(c in "0123456789ABCDEF" for c in t) else (OC if any("\u4e00" <= c <= "\u9fff" for c in t) else VC) for t in toks]
            tt = VGroup(*[tile(t, c, h=0.46, size=21, minw=0.5) for t, c in zip(toks, col)]).arrange(RIGHT, buff=0.06)
            s = T(src.replace(" ", "␣"), size=28, color=INK)
            n = T(f"{len(toks)} 个", size=26, color=OC)
            tab.add(VGroup(s, tt, n))
        for k, r in enumerate(tab):
            y = 1.75 - k * 0.72
            r[0].move_to([-4.6, y, 0]); r[1].move_to([0, y, 0]).align_to([-2.7, 0, 0], LEFT); r[2].move_to([5.6, y, 0])
        self.S("换成 MiniMind 的真实分词器看看。", FadeIn(head), FadeIn(tab[0][0]), FadeIn(tab[1][0]))
        self.S("常用的「今天」「天气」各算一个，「机器学习」四个字整个是一个 token。",
               FadeIn(tab[0][1:]), FadeIn(tab[1][1:]), run_time=1.2)
        self.S("「鲸」被切成两段：E9 B2 一个，B8 一个；「魑魅魍魉」一共用了 8 个。",
               FadeIn(tab[2]), FadeIn(tab[3]), run_time=1.2)
        self.S("英文也有讲究：前面带空格的 learning 是 1 个 token，句首没空格的 learning 要切成 3 段。",
               FadeIn(tab[4]), FadeIn(tab[5]), run_time=1.2)
        self.wipe()
        why = VGroup(
            VGroup(T("起点", size=30, color=KC, weight=BOLD), T("每个汉字 = 3 个字节", size=30, color=INK)).arrange(RIGHT, buff=0.4),
            VGroup(T("合并", size=30, color=OC, weight=BOLD), T("训练语料里够常见，才会合成一个", size=30, color=INK)).arrange(RIGHT, buff=0.4),
            VGroup(T("代价", size=30, color=RED, weight=BOLD), T("token 多：更贵、更慢、上下文装得少", size=30, color=INK)).arrange(RIGHT, buff=0.4),
        ).arrange(DOWN, buff=0.55, aligned_edge=LEFT).move_to(UP * 0.4)
        self.S("所以中文常被切成多个 token：起点就是 3 个字节，合不合并，全看训练语料里它出现得多不多。",
               FadeIn(why[0], shift=RIGHT * 0.2), FadeIn(why[1], shift=RIGHT * 0.2), run_time=1.4)
        self.S("以英文为主训练的词表，中文合并得少，很多汉字要 2 到 3 个 token：更贵、更慢，上下文也装得少。",
               FadeIn(why[2], shift=RIGHT * 0.2))
        self.wipe()
        # streaming
        st_h = T("流式输出，一个 token 一个 token 地到", size=30, color=INK).move_to(UP * 2.3)
        t1 = tile("E9B2", KC, h=0.7, size=28, minw=1.2); t2 = tile("B8", KC, h=0.7, size=28, minw=1.0)
        VGroup(t1, t2).arrange(RIGHT, buff=0.15).move_to(LEFT * 2.6 + UP * 0.8)
        o1 = T("�", size=60, color=RED).move_to(RIGHT * 2.6 + UP * 0.8)
        a = arrow(LEFT * 0.4 + UP * 0.8, RIGHT * 1.6 + UP * 0.8, color=INK2)
        self.S("这也影响流式输出：只收到「鲸」的前两个字节时，解码出来是替换符。",
               FadeIn(st_h), FadeIn(t1), Create(a), FadeIn(o1))
        o2 = T("鲸", size=60, color=OC).move_to(o1)
        self.S("所以流式输出要先攒着：字节凑齐一个完整的字，再显示出来。", FadeIn(t2, shift=LEFT * 0.2), ReplacementTransform(o1, o2))
        emb = VGroup(T("embedding 与输出层", size=30, color=INK), T("词表大小 × 隐藏维度", size=34, color=QC, weight=BOLD)).arrange(DOWN, buff=0.25)
        emb.move_to(DOWN * 1.2)
        self.S("词表也不是越大越好：embedding 和输出层，各有「词表大小乘隐藏维度」这么多参数。", FadeIn(emb, shift=UP * 0.2))
        self.S("以后微调时如果要加新的特殊 token，词表和这两层都要跟着一起扩。", Indicate(emb[1], color=QC))

    # ================================================================== 5
    def s5(self):
        self.section("从 logits 到概率", "5")
        ctx = T("今天天气很 ___", size=34, color=INK).move_to([-3.4, 2.6, 0])
        self.S("下半场：模型给出 logits 之后，怎么选下一个 token。", FadeIn(ctx))
        lgb = bars(CZ, CW, OC, x0=-5.6, bw=0.9, gap=0.4, base=-1.4, hmax=2.9, vmax=3.0, fmtf=lambda v: f"{v:.1f}")
        lgn = T("logits", size=30, color=OC).move_to([RX, 2.6, 0])
        self.S("假设「今天天气很」后面只剩这 6 个候选，logits 分别是 3.0、2.2、1.8、1.2、0.6、0.1。",
               FadeIn(lgb[0], lag_ratio=0.1), FadeIn(lgb[1]), FadeIn(lgb[2]), FadeIn(lgn), run_time=1.6)
        f = fit(T("p = e^z ÷ Σ e^z", size=34, color=INK)).move_to([RX, 1.7, 0])
        self.S("softmax：每个数取指数，再除以它们的总和，变成加起来等于 1 的概率。", Write(f))
        pb = bars(P1, CW, SC, x0=-5.6, bw=0.9, gap=0.4, base=-1.4, hmax=2.9, vmax=0.5)
        pn = T("概率", size=30, color=SC).move_to(lgn)
        self.S("「好」占 48.5%，「热」21.8%，「冷」14.6%，后面越来越小。",
               ReplacementTransform(lgb, pb), ReplacementTransform(lgn, pn), run_time=1.4)
        gr = SurroundingRectangle(pb[0][0], color=OC, buff=0.08)
        self.S("最简单的选法叫 greedy：永远挑概率最大的那个。", Create(gr))
        loop = fit(T("很好很好很好很好……", size=30, color=RED)).move_to([RX, 0.6, 0])
        self.S("greedy 每次结果都一样，长文本里容易兜圈子，反复说同一段话。", FadeIn(loop, shift=DOWN * 0.2))
        self.play(FadeOut(VGroup(gr, loop, f)), run_time=0.4)
        self.play(FadeOut(ctx), FadeOut(pn), run_time=0.3)
        iv = interval(P1, CW, SIX, x0=-5.5, x1=5.5, y=2.25, h=0.5)
        z0 = M("0", size=22, color=INK).next_to(iv, LEFT, buff=0.15); z1 = M("1", size=22, color=INK).next_to(iv, RIGHT, buff=0.15)
        recol = [B(pb[0][i].animate.set_fill(SIX[i], 0.85)) for i in range(6)]
        self.S("另一种是按概率抽签：把 0 到 1 的区间按概率切成几段。", FadeIn(iv), FadeIn(z0), FadeIn(z1), *recol)
        rng = np.random.default_rng(11)
        us = [0.21, 0.63, 0.40, 0.88]
        assert all(0 < u < 1 for u in us)
        mk = Triangle(color=INK, fill_opacity=1).scale(0.12).rotate(PI)
        mk.move_to([-5.5 + 11 * us[0], 2.75, 0])
        self.S("随机落一个点，落在哪段就选哪个：「好」被抽中的机会是 48.5%，「闷」只有 2.7%。",
               FadeIn(mk, shift=DOWN * 0.3), Succession(*[mk.animate.move_to([-5.5 + 11 * u, 2.75, 0]) for u in us[1:]]), run_time=2.4)
        self.play(FadeOut(VGroup(iv, z0, z1, mk)), FadeIn(ctx), run_time=0.4)
        # temperature, driven by a tracker
        Tt = ValueTracker(1.0)
        self.remove(pb)
        live = always_redraw(lambda: bars(softmax(CZ, Tt.get_value()), CW, SC, x0=-6.0, bw=0.8, gap=0.35, base=-1.7,
                                          hmax=3.0, vmax=1.0, colors=SIX))
        self.add(live)
        tl = always_redraw(lambda: M(f"T = {Tt.get_value():.2f}", size=34, color=OC).move_to([RX, 2.5, 0]))
        f2 = fit(T("p = e^(z/T) ÷ Σ e^(z/T)", size=32, color=INK)).move_to([RX, 1.7, 0])
        self.S("温度 T 改变分布的形状：做 softmax 之前，先把每个 logit 除以 T。", FadeIn(tl), Write(f2), run_time=1.4)
        self.S("T 调到 0.5：差距被放大，「好」涨到 75.1%。", B(Tt.animate.set_value(0.5)), run_time=2.0)
        self.S("T 再降到 0.2：几乎只剩「好」，98.0%。T 趋近 0，就等于 greedy。", B(Tt.animate.set_value(0.2)), run_time=2.0)
        self.S("T 调到 2：差距被压扁，「好」只剩 31.6%，冷门词的机会变大。", B(Tt.animate.set_value(2.0)), run_time=2.5)
        self.play(B(Tt.animate.set_value(1.0)), run_time=1.0)
        r = fit(T("p好 ÷ p热 = e^((3.0 − 2.2) ÷ T)", size=30, color=INK), w=5.0).move_to([RX, 0.85, 0])
        self.S("为什么？任意两个词的概率之比，等于 e 的「logit 差值除以 T」次方。", FadeIn(r))
        tab = VGroup(*[VGroup(M(f"T = {t}", size=26, color=OC), M(f"{np.exp(0.8 / t):.2f} 倍", size=26, color=INK)).arrange(RIGHT, buff=0.5)
                       for t in (1, 0.5, 2)]).arrange(DOWN, buff=0.18, aligned_edge=LEFT).next_to(r, DOWN, buff=0.3).set_x(RX)
        self.S("「好」比「热」高 0.8：T 是 1 时概率差 2.23 倍，T 是 0.5 时 4.95 倍，T 是 2 时 1.49 倍。",
               LaggedStart(*[FadeIn(x) for x in tab], lag_ratio=0.4), run_time=1.6)
        self.S("T 越大越接近均匀分布，更有创意，也更容易胡说；T 越小越保守。", B(Tt.animate.set_value(5.0)), run_time=2.0)
        self.play(B(Tt.animate.set_value(1.0)), run_time=1.0)
        mis = fit(T("常见误解：温度会改变排序", size=30, color=RED, weight=BOLD)).next_to(tab, DOWN, buff=0.4)
        mis.set_x(RX)
        self.S("常见误解：温度会改变排序。不会，最可能的词永远最可能，变的只是差距。", FadeIn(mis))
        self.remove(live, tl); live.clear_updaters(); tl.clear_updaters()

    # ================================================================== 6
    def s6(self):
        self.section("top-k、top-p 与重复惩罚", "6")
        pb = bars(P1, CW, SC, x0=-5.6, bw=0.9, gap=0.4, base=-1.4, hmax=2.9, vmax=0.5, colors=SIX)
        self.add(pb)
        tail = VGroup(*[Rectangle(width=0.05, height=0.05 + 0.25 * np.exp(-k / 20), stroke_width=0, fill_color=INK2,
                                  fill_opacity=0.7) for k in range(45)]).arrange(RIGHT, buff=0.03, aligned_edge=DOWN)
        tail.next_to(pb[0][-1], RIGHT, buff=0.3).align_to(pb[0][-1], DOWN)
        tl = T("几千个冷门词", size=26, color=INK2).next_to(tail, UP, buff=0.3)
        self.S("真实词表有几千上万个冷门词：每个概率都很小，加起来却不小，抽签时总有机会抽到离谱的词。",
               FadeIn(tail, lag_ratio=0.02), FadeIn(tl), run_time=1.6)
        self.play(FadeOut(VGroup(tail, tl)), run_time=0.4)
        kx = (pb[0][2].get_right()[0] + pb[0][3].get_left()[0]) / 2
        k3 = DashedLine([kx, -1.7, 0], [kx, 2.2, 0], color=INK)
        kl = T("top-k，k = 3", size=30, color=INK).move_to([RX, 2.6, 0])
        self.S("top-k：只留概率最高的 k 个，其余清零，再重新归一化。", Create(k3), FadeIn(kl))
        nb = bars(np.r_[TOPK, 0, 0, 0], CW, SC, x0=-5.6, bw=0.9, gap=0.4, base=-1.4, hmax=2.9, vmax=0.5, colors=SIX)
        for i in range(3, 6):
            nb[2][i].set_opacity(0)
        s = T("合计 84.9%", size=30, color=OC).move_to([RX, 1.8, 0])
        self.S("k 取 3：留下好、热、冷，合计 84.9%；各自除以它，变成 57.1%、25.7%、17.2%。",
               FadeIn(s), ReplacementTransform(pb, nb), run_time=1.6)
        self.S("可 k 是写死的：分布很尖时 k 太大，分布很平时 k 又太小。", Indicate(kl))
        self.wipe()
        pa = bars(PEAK, PEAK_W, QC, x0=-6.0, bw=0.6, gap=0.22, base=-1.5, hmax=2.9, vmax=1.0, vsize=18, wsize=26,
                  fmtf=lambda v: f"{100 * v:.0f}%" if v >= 0.01 else f"{100 * v:.1f}%")
        fa = bars(FLAT, FLAT_W, VC, x0=1.4, bw=0.6, gap=0.22, base=-1.5, hmax=2.9, vmax=1.0, vsize=18, wsize=26,
                  fmtf=lambda v: f"{100 * v:.0f}%")
        ha = T("中华人民共和 ___", size=28, color=INK).move_to([-4.0, 2.55, 0])
        hb = T("我最喜欢的颜色是 ___", size=28, color=INK).move_to([3.4, 2.55, 0])
        self.S("看两个分布：「中华人民共和」后面几乎只能是「国」，95%；「我最喜欢的颜色是」后面却有很多合理选择。",
               FadeIn(ha), FadeIn(pa), FadeIn(hb), FadeIn(fa), run_time=1.4)
        pl = T("top-p：从大到小累加，刚好够 p 就停", size=30, color=OC).move_to([0, 1.8, 0])
        self.S("top-p：按概率从大到小累加，到刚好达到 p 为止，只留这一小撮。", FadeIn(pl))
        ca = SurroundingRectangle(pa[0][0], color=OC, buff=0.08)
        cb = SurroundingRectangle(VGroup(*fa[0][:5]), color=OC, buff=0.08)
        lab_a = T("留 1 个", size=28, color=OC).move_to([-4.0, -2.35, 0])
        lab_b = T("累计 91%，留 5 个", size=28, color=OC).move_to([3.4, -2.35, 0])
        self.S("p 取 0.9：第一个分布只留「国」一个；第二个要累加到第 5 个才到 91%，留 5 个。",
               Create(ca), Create(cb), FadeIn(lab_a), FadeIn(lab_b), run_time=1.4)
        self.S("留几个由分布自己决定，这就是 top-p，也叫核采样。", Indicate(pl))
        self.wipe()
        pb = bars(P1, CW, SC, x0=-5.6, bw=0.9, gap=0.4, base=-1.4, hmax=2.9, vmax=0.5, colors=SIX, labels=False)
        cum = VGroup(*[M(pc(c), size=22, color=OC).next_to(pb[0][i], UP, buff=0.12) for i, c in enumerate(CUM[:4])])
        cl = T("累计概率", size=28, color=OC).move_to([RX, 2.6, 0])
        self.add(pb)
        self.S("回到「天气很」：累加起来是 48.5%、70.3%、84.9%、92.9%，top-p 取 0.9 留下前 4 个。",
               FadeIn(cl), LaggedStart(*[FadeIn(c) for c in cum], lag_ratio=0.35), run_time=1.8)
        self.wipe()
        # repetition penalty
        hist = T("已生成：今天天气很好，", size=30, color=INK).move_to([-3.4, 2.6, 0])
        lg = bars(CZ, CW, OC, x0=-5.6, bw=0.9, gap=0.4, base=-1.4, hmax=2.9, vmax=3.0, fmtf=lambda v: f"{v:.2f}" if v != round(v, 1) else f"{v:.1f}")
        self.S("重复惩罚：已经出现过的 token，把它的 logit 往下压。", FadeIn(hist), FadeIn(lg))
        rule = VGroup(T("logit > 0：除以 θ", size=30, color=INK), T("logit < 0：乘以 θ", size=30, color=INK)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        rule.move_to([RX, 1.6, 0]).align_to([2.4, 0, 0], LEFT)
        self.S("Hugging Face 的写法：logit 是正数就除以惩罚系数 θ，是负数就乘以 θ。", FadeIn(rule))
        lg2 = bars(CZ_PEN, CW, OC, x0=-5.6, bw=0.9, gap=0.4, base=-1.4, hmax=2.9, vmax=3.0, fmtf=lambda v: f"{v:.2f}" if abs(v - round(v, 1)) > 1e-9 else f"{v:.1f}")
        pp = VGroup(T("θ = 1.3", size=30, color=OC), T("好：48.5% → 32.0%", size=30, color=SC)).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        pp.next_to(rule, DOWN, buff=0.45).align_to(rule, LEFT)
        self.S("「好」已经说过，θ 取 1.3：3.0 除以 1.3 变成 2.31，概率从 48.5% 降到 32.0%。",
               ReplacementTransform(lg, lg2), FadeIn(pp), run_time=1.4)
        neg = fit(T("−2 ÷ 1.3 = −1.54，反而变大", size=28, color=RED), w=4.4).next_to(pp, DOWN, buff=0.4).align_to(rule, LEFT)
        assert f"{-2 / 1.3:.2f}" == "-1.54"
        self.S("为什么要分正负：负数如果也去除以 θ，比如 −2 变成 −1.54，反而变大了，被罚的词更容易出现。", FadeIn(neg))
        self.wipe()
        chain = VGroup(*[tile(x, c, h=0.8, size=28, pad=0.5) for x, c in
                         [("重复惩罚", KC), ("除以温度", OC), ("top-k", PURPLE), ("top-p", CYAN), ("抽签", SC)]]).arrange(RIGHT, buff=0.55)
        arrs = VGroup(*[arrow(chain[i].get_right(), chain[i + 1].get_left(), color=INK2) for i in range(4)])
        chain.move_to(UP * 0.8); arrs = VGroup(*[arrow(chain[i].get_right(), chain[i + 1].get_left(), color=INK2) for i in range(4)])
        self.S("常见实现的顺序：先重复惩罚，再除温度，再做 top-k 和 top-p，最后抽签。",
               LaggedStart(*[FadeIn(x) for x in chain], lag_ratio=0.25), FadeIn(arrs), run_time=1.8)
        iv = VGroup(T("面试这样答", size=28, color=OC, weight=BOLD),
                    T("温度改形状，top-k 和 top-p 砍长尾，惩罚管重复。", size=30, color=INK)).arrange(DOWN, buff=0.25).move_to(DOWN * 1.2)
        self.S("面试这样答：温度改形状，top-k 和 top-p 砍长尾，惩罚管重复。", FadeIn(iv, shift=UP * 0.2))

    # ================================================================== 7
    def s7(self):
        self.section("投机解码：小模型起草，大模型验证", "7")
        h = T("怎么选得更快？", size=40, color=INK, weight=BOLD).move_to(UP * 2.2)
        self.S("最后一个问题：怎么选得更快。", FadeIn(h))
        w = VGroup(box(2.4, 0.9, QC, label="显存里的权重", size=24), box(2.4, 0.9, OC, label="计算单元", size=24)).arrange(RIGHT, buff=2.4).move_to(UP * 0.5)
        a = arrow(w[0].get_right(), w[1].get_left(), color=INK2, sw=6)
        t1 = VGroup(tile("1 个 token", SC, size=24, pad=0.4)).next_to(w[1], DOWN, buff=0.5)
        self.S("KV cache 那集讲过：decode 每步只算一个 token，时间几乎都花在把权重从显存搬出来。", FadeIn(w), GrowArrow(a), FadeIn(t1))
        t5 = VGroup(*[tile("tok", SC, size=22, minw=0.6, pad=0.2) for _ in range(5)]).arrange(RIGHT, buff=0.08).next_to(w[1], DOWN, buff=0.5)
        same = T("搬一次权重，耗时差不多", size=30, color=OC).next_to(t5, DOWN, buff=0.4)
        self.S("所以一次喂 5 个 token 做验证，耗时和喂 1 个差不多。", ReplacementTransform(t1, t5), FadeIn(same))
        self.wipe()
        dq = box(2.6, 0.9, CYAN, label="草稿模型 q（小）", size=24).move_to([-4.6, 2.3, 0])
        tp = box(2.6, 0.9, QC, label="大模型 p", size=24).move_to([-4.6, 0.5, 0])
        self.S("投机解码：找一个小得多的草稿模型 q，先快速往后猜 γ 个 token。", FadeIn(dq))
        pre = T("今天天气很", size=30, color=INK).move_to([-1.6, 2.3, 0])
        dr = VGroup(*[tile(t, CYAN, h=0.6, size=26, pad=0.3) for t, *_ in ROUND]).arrange(RIGHT, buff=0.15).next_to(pre, RIGHT, buff=0.25)
        self.S("比如 γ 取 4：草稿模型接着「今天天气很」，一个接一个猜出「好」「，」「适合」「出门」。",
               FadeIn(pre), LaggedStart(*[FadeIn(x, shift=RIGHT * 0.2) for x in dr], lag_ratio=0.5), run_time=2.4)
        down = arrow(dr.get_bottom() + DOWN * 0.1, [dr.get_center()[0], 0.95, 0], color=INK2)
        cols = VGroup(*[Rectangle(width=0.95, height=0.6, stroke_color=QC, stroke_width=2, fill_color=QC, fill_opacity=0.25) for _ in range(5)])
        cols.arrange(RIGHT, buff=0.12).move_to([dr.get_center()[0] + 0.3, 0.5, 0])
        cl = VGroup(*[M(f"p{i + 1}", size=22, color=INK).move_to(c) for i, c in enumerate(cols)])
        self.S("大模型 p 把这 4 个一起读进去，一次前向就得到 5 个位置的概率。", FadeIn(tp), Create(down), FadeIn(cols), FadeIn(cl), run_time=1.4)
        rule = T("接受概率 = min(1, p(x) ÷ q(x))", size=30, color=OC).move_to([1.2, -0.6, 0])
        self.S("然后从左往右逐个检查：草稿 token x 被接受的概率，是 p(x) 除以 q(x)，最多为 1。", FadeIn(rule))
        marks = VGroup()

        def mark(i, ok, txt):
            m = T("✓" if ok else "×", size=36, color=VC if ok else RED, weight=BOLD).next_to(dr[i], UP, buff=0.15)
            nt = T(txt, size=28, color=INK).move_to([1.2, -1.4, 0])
            return m, nt
        m1, n1 = mark(0, True, "p = 0.485 ≥ q = 0.40：接受")
        self.S("「好」：大模型给 0.485，草稿只给 0.40，p 比 q 大，直接接受。", FadeIn(m1), FadeIn(n1))
        m2, n2 = mark(1, True, "0.45 ÷ 0.60 = 0.75，抽到 0.31 < 0.75：接受")
        self.S("「，」：p 是 0.45，q 是 0.60，以 0.75 的概率接受；随机数抽到 0.31，小于 0.75，接受。",
               FadeIn(m2), ReplacementTransform(n1, n2))
        m3, n3 = mark(2, False, "0.20 ÷ 0.50 = 0.40，抽到 0.72 > 0.40：拒绝")
        self.S("「适合」：p 是 0.20，q 是 0.50，接受概率 0.40；抽到 0.72，拒绝。",
               FadeIn(m3), ReplacementTransform(n2, n3), dr[2][0].animate.set_stroke(RED), run_time=1.2)
        new = tile("我们", QC, h=0.6, size=26, pad=0.3).move_to(dr[2]).shift(DOWN * 0.0)
        self.S("一旦拒绝，后面的草稿全部作废，在这个位置从修正过的分布里重抽一个：抽到「我们」。",
               FadeOut(dr[3], shift=UP * 0.3), FadeOut(m3), ReplacementTransform(dr[2], new), run_time=1.4)
        res = T("大模型跑 1 次，产出 3 个 token", size=32, color=OC, weight=BOLD).move_to([1.2, -1.4, 0])
        self.S("这一轮大模型只跑了一次，却一下产出 3 个 token。", ReplacementTransform(n3, res))
        bonus = T("全部接受：第 5 个位置再白送 1 个，一轮最多 γ + 1 个", size=28, color=INK).next_to(res, UP, buff=0.25)
        self.play(FadeOut(rule), run_time=0.3)
        self.S("如果 4 个全被接受，还能用第 5 个位置的概率白送一个，所以一轮最多 γ 加 1 个。", FadeIn(bonus), Indicate(cols[4]))

    # ================================================================== 8
    def s8(self):
        self.section("为什么分布一点没变", "8")
        q = T("这样抽出来的，和只用大模型抽，一样吗？", size=36, color=INK, weight=BOLD).move_to(UP * 0.5)
        self.S("关键问题：这样抽出来的，真的和只用大模型一样吗？", FadeIn(q))
        self.play(FadeOut(q), run_time=0.4)
        X0, BW, GAP, BASE, HM = -5.6, 0.9, 0.55, -1.7, 7.0     # 1.0 prob -> 7 units (0.5 -> 3.5)

        def xb(i):
            return X0 + i * (BW + GAP)

        def col(vals, color, op=0.85, dx=0.0, w=BW):
            g = VGroup()
            for i, v in enumerate(vals):
                hgt = max(0.001, HM * v)
                g.add(Rectangle(width=w, height=hgt, stroke_width=0, fill_color=color, fill_opacity=op).move_to([xb(i) + dx, BASE + hgt / 2, 0]))
            return g
        words = VGroup(*[M(w, size=28, color=INK).move_to([xb(i), BASE - 0.32, 0]) for i, w in enumerate(SW)])
        pB = col(SP, PC_, 0.35)
        pO = VGroup(*[Rectangle(width=BW, height=HM * v, stroke_color=PC_, stroke_width=3, fill_opacity=0).move_to(r) for v, r in zip(SP, pB)])
        pl = VGroup(*[M(f"{v:.2f}", size=22, color=PC_).next_to(r, UP, buff=0.08) for v, r in zip(SP, pB)])
        self.S("用 4 个 token 的小例子：大模型 p 是 0.5、0.3、0.15、0.05。", FadeIn(words), FadeIn(pB), FadeIn(pO), FadeIn(pl))
        qO = VGroup(*[DashedVMobject(Rectangle(width=BW + 0.12, height=HM * v, stroke_color=QC_, stroke_width=3), num_dashes=24).move_to([xb(i), BASE + HM * v / 2, 0])
                      for i, v in enumerate(SQ)])
        ql = VGroup(*[M(f"{v:.2f}", size=22, color=QC_).next_to(qO[i], UP, buff=0.08) for i, v in enumerate(SQ)])
        leg = VGroup(VGroup(Square(0.3, fill_color=PC_, fill_opacity=0.6, stroke_color=PC_), T("大模型 p", size=26, color=INK)).arrange(RIGHT, buff=0.2),
                     VGroup(DashedVMobject(Square(0.3, stroke_color=QC_), num_dashes=8), T("草稿 q", size=26, color=INK)).arrange(RIGHT, buff=0.2)
                     ).arrange(DOWN, buff=0.2, aligned_edge=LEFT).move_to([4.6, 2.5, 0])
        self.S("草稿模型 q 是 0.3、0.5、0.1、0.1。实心的是 p，虚线框是 q。", FadeIn(qO), FadeIn(ql), FadeIn(leg))
        f1 = T("路 1：按 q 抽到 x，再接受", size=28, color=VC).move_to([3.5, 1.6, 0])
        f1b = T("q · min(1, p/q) = min(p, q)", size=28, color=INK).next_to(f1, DOWN, buff=0.2)
        self.S("第一条路：先按 q 抽到 x，再以 min(1, p 除以 q) 的概率接受。", FadeIn(f1))
        self.S("走这条路得到 x 的概率，是 q 乘以 min(1, p 除以 q)，化简就是 min(p, q)。", FadeIn(f1b))
        gm = col(SMIN, VC, 0.85)
        gl = VGroup(*[M(f"{v:.2f}", size=22, color=INK).move_to(r) for v, r in zip(SMIN, gm)])
        gl[3].next_to(gm[3], UP, buff=0.06).set_color(VC)
        al = T("合计 0.75 = 接受率 α", size=28, color=VC).next_to(f1b, DOWN, buff=0.3)
        self.S("绿色就是两个分布重叠的部分：0.3、0.3、0.1、0.05，加起来 0.75，正好是接受率 α。",
               FadeIn(gm), FadeOut(pl), FadeOut(ql), FadeIn(gl), FadeIn(al), run_time=1.4)
        f2 = T("路 2：被拒绝，概率 1 − 0.75 = 0.25", size=28, color=KC).next_to(al, DOWN, buff=0.35)
        self.S("第二条路：被拒绝。拒绝的概率是 1 减 0.75，等于 0.25。", FadeIn(f2))
        rs = VGroup()
        for i, v in enumerate(SRES):
            if v > 0:
                rs.add(Rectangle(width=BW, height=HM * v, stroke_width=0, fill_color=KC, fill_opacity=0.9)
                       .move_to([xb(i), BASE + HM * SMIN[i] + HM * v / 2, 0]))
        rl = VGroup(M("0.20", size=22, color=INK).move_to(rs[0]), M("0.05", size=22, color=KC).next_to(rs[1], UP, buff=0.08))
        f3 = T("重抽分布 = (p − q)⁺ 归一化", size=28, color=KC).next_to(f2, DOWN, buff=0.2)
        self.S("重抽用的修正分布，是 p 减 q 里大于 0 的部分再归一化：橙色这两块，0.2 和 0.05。",
               FadeIn(rs), FadeIn(rl), FadeIn(f3), run_time=1.4)
        f4 = T("Σ(p − q)⁺ = 1 − Σ min(p, q) = 0.25", size=28, color=INK).next_to(f3, DOWN, buff=0.2)
        self.S("这两块的总量也是 0.25：因为 p 和 q 各自加起来都是 1，p 减 q 的正部之和，就是 1 减重叠部分。", FadeIn(f4))
        self.S("拒绝的概率 0.25，乘上归一化后的修正分布，得到 x 的概率正好就是 (p − q)⁺ 本身。", Indicate(rs, color=KC))
        eq = T("min(p, q) + (p − q)⁺ = p", size=36, color=OC, weight=BOLD).move_to(f4)
        self.S("两条路相加：min(p, q) 加 (p − q)⁺ 等于 p。绿色加橙色，恰好拼回整根蓝柱。",
               FadeOut(f4), FadeIn(eq), Indicate(VGroup(gm, rs), color=OC), run_time=1.6)
        self.wipe()
        # simulation
        sh = T("模拟 10 万次", size=32, color=INK, weight=BOLD).move_to(UP * 2.5)
        tb = VGroup()
        hdr = VGroup(M(" ", size=26), *[M(w, size=28, color=INK) for w in SW]).arrange(RIGHT, buff=1.0)
        for name, vals, c in [("大模型 p", [f"{v:.2f}" for v in SP], PC_), ("投机解码", [f"{v:.3f}" for v in SIM], OC),
                              ("只用草稿", [f"{v:.2f}" for v in SIMQ], QC_)]:
            tb.add(VGroup(T(name, size=28, color=c), *[M(v, size=28, color=INK) for v in vals]))
        grid = VGroup(hdr, *tb)
        for r in grid:
            for j, m in enumerate(r):
                m.move_to([-3.6 + j * 1.9, 0, 0])
        for k, r in enumerate(grid):
            r.shift(UP * (1.4 - k * 0.8))
        self.S("模拟 10 万次：投机解码抽出来是 0.498、0.302、0.149、0.050，和 p 一致；只用草稿会是 0.30 和 0.50。",
               FadeIn(sh), FadeIn(grid[0]), FadeIn(grid[1]), FadeIn(grid[2]), FadeIn(grid[3]), run_time=1.6)
        ll = T("无损：草稿再差，也只会更慢，不会更差", size=32, color=VC, weight=BOLD).move_to(DOWN * 1.8)
        self.S("所以投机解码是无损的：草稿再差，也只会让它变慢，不会让结果变差。", FadeIn(ll, shift=UP * 0.2))
        self.wipe()
        # speedup curves
        ax = Axes(x_range=[0, 8, 1], y_range=[1, 6.5, 1], x_length=6.2, y_length=3.9, tips=False,
                  axis_config={"color": INK2, "stroke_width": 2, "include_ticks": True}).move_to([-2.3, 0.45, 0])
        xl = VGroup(*[M(str(i), size=20, color=INK2).next_to(ax.c2p(i, 1), DOWN, buff=0.15) for i in range(0, 9, 2)])
        yl = VGroup(*[M(str(i), size=20, color=INK2).next_to(ax.c2p(0, i), LEFT, buff=0.15) for i in range(1, 7)])
        xn = T("草稿长度 γ", size=24, color=INK).next_to(ax, DOWN, buff=0.55)
        yn = T("每轮期望 token 数", size=24, color=INK).rotate(PI / 2).next_to(ax, LEFT, buff=0.6)
        form = fit(T("E = (1 − α^(γ+1)) ÷ (1 − α)", size=32, color=OC), 3.9).move_to([RX + 0.2, 2.5, 0])
        self.S("加速多少，看接受率 α。假设每个位置都以 α 的概率被接受，一轮期望产出的 token 数，就是右上角这个式子。",
               Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(xn), FadeIn(yn), Write(form), run_time=2.0)
        curves = VGroup()
        labs = VGroup()
        for a, c in [(0.6, KC), (0.8, OC), (0.9, VC)]:
            pts = [ax.c2p(g, exp_tokens(a, g)) for g in range(0, 9)]
            cv = VMobject(color=c, stroke_width=4).set_points_smoothly(pts)
            curves.add(cv)
            labs.add(M(f"α = {a}", size=22, color=c).next_to(pts[-1], RIGHT, buff=0.12))
        dot = Dot(ax.c2p(4, exp_tokens(0.8, 4)), color=OC, radius=0.09)
        ex = VGroup(T("α = 0.8，γ = 4：3.36 个", size=28, color=INK),
                    T("草稿成本 = 大模型的 5%", size=28, color=INK),
                    T("3.36 ÷ 1.2 ≈ 2.8 倍", size=30, color=OC, weight=BOLD)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        fit(ex, 3.9).move_to([RX + 0.2, 0.7, 0])
        self.S("α 是 0.8、γ 是 4：期望 3.36 个。草稿每次的成本按大模型的 5% 算，总加速约 2.8 倍。",
               Create(curves[1]), FadeIn(labs[1]), FadeIn(dot), FadeIn(ex), run_time=1.8)
        self.S("γ 也不是越大越好：越往后越容易被拒绝，曲线很快就走平了。", Create(curves[0]), Create(curves[2]), FadeIn(labs[0]), FadeIn(labs[2]), run_time=1.6)
        paper = VGroup(T("原论文 T5-XXL 实测", size=28, color=INK),
                       T("快 2 到 3 倍，输出不变", size=28, color=VC, weight=BOLD)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        paper.next_to(ex, DOWN, buff=0.55).align_to(ex, LEFT)
        self.S("原论文在 T5-XXL 上实测，比标准实现快 2 到 3 倍，输出完全相同。", FadeIn(paper))
        self.wipe()
        g0 = VGroup(T("温度为 0 时", size=30, color=OC, weight=BOLD),
                    T("草稿 token = 大模型的 argmax → 接受", size=30, color=INK),
                    T("否则换成大模型的 argmax", size=30, color=INK)).arrange(DOWN, buff=0.25, aligned_edge=LEFT).move_to(UP * 1.85)
        mtp = VGroup(T("草稿也可以来自模型自己", size=30, color=QC, weight=BOLD),
                     T("DeepSeek-V3 的 MTP 头：第 2 个 token 接受率 85% 到 90%", size=28, color=INK)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        mtp.next_to(g0, DOWN, buff=0.5).align_to(g0, LEFT)
        dx = -VGroup(g0, mtp).get_center()[0]; g0.shift(RIGHT * dx); mtp.shift(RIGHT * dx)
        self.S("温度等于 0 时规则更简单：草稿 token 等于大模型的 argmax 就接受，否则就换成 argmax。", FadeIn(g0))
        self.S("草稿也可以来自模型自己：MTP 那集讲过的多 token 预测头，在 DeepSeek-V3 上第 2 个 token 的接受率是 85% 到 90%。", FadeIn(mtp))
        iv = VGroup(T("面试这样答", size=28, color=OC, weight=BOLD),
                    T("小模型起草，大模型一次验证", size=28, color=INK),
                    T("接受-拒绝采样保证分布不变，加速看接受率", size=28, color=INK)).arrange(DOWN, buff=0.18)
        iv.move_to(DOWN * 1.6)
        self.S("面试这样答：小模型起草，大模型一次验证；接受-拒绝采样保证分布不变；加速多少看接受率。", FadeIn(iv, shift=UP * 0.2))
