"""Shared style + helpers for the 难点讲解视频 (Manim CE 0.22, no LaTeX).

Render:  /tmp/venv/bin/manim -r 1280,720 --fps 30 --disable_caching -o NAME.mp4 scene_x.py SceneClass
Every scene subclasses Explainer and talks through self.say(...): the caption at the bottom
is the narration (no voice), and its on-screen time follows the reading speed.
"""
from manim import *
import json, os, re

# ---- palette: the study site's dark theme
BG = "#0d0e18"; PANEL = "#151830"; PANEL2 = "#1d2140"; LINE = "#2c3052"
INK = "#ecebf3"; INK2 = "#a3a2b6"; MUTED = "#6b6a80"
QC = "#8b96ff"   # Query / accent blue
KC = "#ff8157"   # Key  / orange
VC = "#3fd3a0"   # Value / green
SC = "#f07cc4"   # score / probability pink
OC = "#f2b84b"   # output / amber
XC = "#c3c6d4"   # input / residual grey
RED = "#ff5c6c"; CYAN = "#4fd1db"; PURPLE = "#b69cff"; LIME = "#a3d95a"

FONT = "Noto Sans CJK SC"
MONO = "DejaVu Sans Mono"

config.background_color = BG
config.pixel_width = 1280
config.pixel_height = 720
config.frame_rate = 30

# content safe area (frame is 14.22 x 8): keep drawings within y in [-2.55, 3.0]; caption sits below
CAP_Y = -3.32
TOP_Y = 3.55


def T(text, size=26, color=INK, weight=NORMAL, font=FONT, **kw):
    """Chinese-capable text. size is Manim font_size (26 ≈ comfortable label)."""
    return Text(text, font=font, font_size=size, color=color, weight=weight, **kw)


def M(text, size=24, color=INK, **kw):
    """Monospace text for numbers, shapes and formulas (unicode, no LaTeX)."""
    return Text(text, font=MONO, font_size=size, color=color, **kw)


def fmt(x, nd=2):
    s = f"{x:.{nd}f}"
    return "0" + s[1:] if False else s


def cell(val, w=0.62, h=0.46, fill=PANEL2, stroke=LINE, color=INK, size=18, opacity=1.0, nd=2):
    """One matrix cell: rounded square + centred number (val may be str or float)."""
    r = RoundedRectangle(corner_radius=0.06, width=w, height=h, stroke_color=stroke, stroke_width=1.5,
                         fill_color=fill, fill_opacity=opacity)
    txt = val if isinstance(val, str) else f"{val:.{nd}f}"
    t = M(txt, size=size, color=color)
    if t.width > w * 0.9:
        t.scale_to_fit_width(w * 0.9)
    t.move_to(r)
    return VGroup(r, t)


def matrix(vals, w=0.62, h=0.46, fill=PANEL2, color=INK, size=18, nd=2, gap=0.06, fills=None):
    """vals: 2-D list. Returns VGroup of rows (each a VGroup of cells). fills: same-shape list of fill colours."""
    rows = VGroup()
    for i, row in enumerate(vals):
        r = VGroup(*[cell(v, w, h, fill=(fills[i][j] if fills else fill), color=color, size=size, nd=nd)
                     for j, v in enumerate(row)])
        r.arrange(RIGHT, buff=gap)
        rows.add(r)
    rows.arrange(DOWN, buff=gap)
    return rows


def heat(color, x, lo=0.0, hi=1.0):
    """Blend from PANEL2 to color by x in [lo, hi]."""
    t = 0 if hi == lo else max(0.0, min(1.0, (x - lo) / (hi - lo)))
    return interpolate_color(ManimColor(PANEL2), ManimColor(color), t)


def box(w, h, color=QC, fill_opacity=0.18, label=None, size=22, radius=0.12):
    r = RoundedRectangle(corner_radius=radius, width=w, height=h, stroke_color=color, stroke_width=2,
                         fill_color=color, fill_opacity=fill_opacity)
    if label is None:
        return r
    t = T(label, size=size, color=INK)
    if t.width > w * 0.9:
        t.scale_to_fit_width(w * 0.9)
    t.move_to(r)
    return VGroup(r, t)


def arrow(a, b, color=INK2, buff=0.1, sw=3, tip=0.18):
    return Arrow(a, b, color=color, buff=buff, stroke_width=sw, max_tip_length_to_length_ratio=0.25,
                 tip_length=tip)


def _wrap(text, n=27):
    """Wrap a caption into ≤2 balanced lines, preferring punctuation breaks."""
    if len(text) <= n:
        return [text]
    best, bi = None, None
    mid = len(text) / 2
    for i, ch in enumerate(text):
        if ch in "，。；：、！？）" and 6 < i < len(text) - 3:
            d = abs(i + 1 - mid)
            if best is None or d < best:
                best, bi = d, i + 1
    if bi is None or best > n * 0.45:
        bi = int(round(mid))
        # never split inside an ASCII run like "120 GB" or "softmax": move to the nearest safe boundary
        runs = [(m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9._+/^()=%×·√ⁱᵀ-]+(?: +[A-Za-z0-9._+/^()=%×·√ⁱᵀ-]+)*", text)]
        def bad(i):
            return any(s0 < i < e0 for s0, e0 in runs)
        def ok(i):
            return 3 < i < len(text) - 2 and not bad(i) and text[i] not in "，。；：、！？）」’”"
        for d in range(0, len(text)):
            for i in (bi - d, bi + d):
                if ok(i):
                    bi = i; break
            else:
                continue
            break
    return [text[:bi].rstrip(), text[bi:].lstrip()]


def reading_time(text):
    n = len(re.sub(r"\s", "", text))
    return max(2.6, 0.9 + n / 5.5)


class Explainer(Scene):
    """Base scene: captions, section header, title & end cards, SRT log."""
    VIDEO_NAME = "video"

    def setup(self):
        self.cap = None
        self.sec = None
        self.caps = []

    # ---------------- captions
    def _cap_mob(self, text):
        lines = _wrap(text)
        g = VGroup(*[T(l, size=27, color=INK) for l in lines]).arrange(DOWN, buff=0.12)
        if g.width > 12.6:
            g.scale_to_fit_width(12.6)
        bg = RoundedRectangle(corner_radius=0.14, width=max(g.width + 0.7, 3), height=g.height + 0.34,
                              fill_color="#000000", fill_opacity=0.62, stroke_width=0)
        g.move_to(bg)
        out = VGroup(bg, g)
        out.move_to([0, CAP_Y + (0.0 if len(lines) == 1 else 0.12), 0])
        return out

    def say(self, text, *anims, run_time=None, extra=0.0, hold=None):
        """Show caption `text` while playing `anims` (together). Waits until the caption has been readable."""
        dur = reading_time(text) + extra if hold is None else hold
        new = self._cap_mob(text)
        t0 = self.renderer.time
        swap = [FadeIn(new, run_time=0.3)]
        if self.cap is not None:
            swap.append(FadeOut(self.cap, run_time=0.25))
        if anims:
            rt = run_time if run_time is not None else 1.2
            for an in anims:
                an.run_time = rt
            # caption swap keeps its own short fade; the drawing anims use rt
            self.play(AnimationGroup(*swap, Wait(run_time=rt)), *anims)
        else:
            self.play(*swap, run_time=0.3)
        self.cap = new
        left = dur - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        self.caps.append((t0, self.renderer.time, text))

    def play_more(self, *anims, run_time=1.0):
        """Animate without changing the caption (time counts toward the current caption)."""
        t0 = self.renderer.time
        self.play(*anims, run_time=run_time)
        if self.caps:
            s, e, txt = self.caps[-1]
            self.caps[-1] = (s, self.renderer.time, txt)

    def clear_cap(self):
        if self.cap is not None:
            self.play(FadeOut(self.cap), run_time=0.25)
            self.cap = None

    # ---------------- section header (top-left, persists)
    def section(self, text, num=None):
        lab = (f"{num}  " if num else "") + text
        new = T(lab, size=24, color=INK2, weight=BOLD).to_corner(UL, buff=0.35)
        bar = Line(new.get_corner(DL) + DOWN * 0.1, new.get_corner(DR) + DOWN * 0.1, color=QC, stroke_width=3)
        g = VGroup(new, bar)
        if self.sec is None:
            self.play(FadeIn(g, shift=RIGHT * 0.2), run_time=0.5)
        else:
            self.play(FadeOut(self.sec), FadeIn(g, shift=RIGHT * 0.2), run_time=0.5)
        self.sec = g

    def play_clip(self, wav, dur, *anims):
        """Play a short audio clip (the narrated build mixes it in); visuals run during it."""
        if anims:
            self.play(*anims, run_time=dur)
        else:
            self.wait(dur)

    def wipe(self, keep=()):
        """Fade out everything except the section header, caption and `keep`."""
        keepset = set([self.sec, self.cap, *keep])
        gone = [m for m in self.mobjects if m not in keepset]
        if gone:
            self.play(*[FadeOut(m) for m in gone], run_time=0.5)

    # ---------------- cards
    def title_card(self, title, subtitle, tag="难点讲解"):
        k = T(tag, size=22, color=QC, weight=BOLD)
        t = T(title, size=54, color=INK, weight=BOLD)
        if t.width > 12:
            t.scale_to_fit_width(12)
        s = T(subtitle, size=28, color=INK2)
        if s.width > 12:
            s.scale_to_fit_width(12)
        g = VGroup(k, t, s).arrange(DOWN, buff=0.35)
        line = Line(LEFT * 1.2, RIGHT * 1.2, color=QC, stroke_width=4).next_to(t, DOWN, buff=0.18)
        s.next_to(line, DOWN, buff=0.3)
        self.play(FadeIn(k, shift=DOWN * 0.2), Write(t), run_time=1.2)
        self.play(Create(line), FadeIn(s), run_time=0.8)
        self.wait(2.2)
        self.play(FadeOut(VGroup(k, t, s, line)), run_time=0.6)

    def end_card(self, points, title="记住这几点"):
        self.clear_cap()
        self.wipe()
        if self.sec is not None:
            self.play(FadeOut(self.sec), run_time=0.3); self.sec = None
        h = T(title, size=40, color=INK, weight=BOLD)
        items = VGroup()
        for i, p in enumerate(points):
            dot = Circle(radius=0.17, color=QC, fill_color=QC, fill_opacity=1).set_stroke(width=0)
            n = M(str(i + 1), size=18, color=BG).move_to(dot)
            txt = T(p, size=27, color=INK)
            if txt.width > 11:
                txt.scale_to_fit_width(11)
            items.add(VGroup(VGroup(dot, n), txt).arrange(RIGHT, buff=0.3))
        items.arrange(DOWN, buff=0.38, aligned_edge=LEFT)
        g = VGroup(h, items).arrange(DOWN, buff=0.6)
        g.move_to(ORIGIN)
        self.play(FadeIn(h, shift=DOWN * 0.2), run_time=0.6)
        t0 = self.renderer.time
        for it in items:
            self.play(FadeIn(it, shift=RIGHT * 0.2), run_time=0.5)
            self.wait(max(1.6, len(it[1].text) / 6.0))
        self.wait(2.5)
        self.caps.append((t0, self.renderer.time, ""))
        self.play(FadeOut(g), run_time=0.8)

    def tear_down(self):
        # write an .srt next to the media dir so the site can offer soft subtitles too
        out = os.environ.get("SRT_OUT")
        if not out:
            return

        def ts(x):
            h = int(x // 3600); m = int(x % 3600 // 60); s = x % 60
            return f"{h:02d}:{m:02d}:{int(s):02d},{min(999, int(round((s - int(s)) * 1000))):03d}"
        lines, k = [], 0
        for s, e, txt in self.caps:
            if not txt:
                continue
            k += 1
            lines.append(f"{k}\n{ts(s)} --> {ts(e)}\n{txt}\n")
        open(out, "w", encoding="utf-8").write("\n".join(lines))


# ---- narrated mode (voice + bilingual captions); silent rendering is unchanged when NARR_MODE is unset
if os.environ.get("NARR_MODE"):
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "narr"))
    from narrate import install as _install
    _install(Explainer, T, INK, CAP_Y, reading_time)
