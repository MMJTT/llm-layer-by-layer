"""Narrated mode for Explainer scenes.

NARR_MODE=collect  NARR_OUT=x.json   -> records every caption (title card, say, end card) in order
NARR_MODE=render   NARR_JSON=x.json  NARR_OUT=x.timeline.json
    -> each caption is shown as bilingual chunks (Chinese line + English line) timed to the
       synthesized narration; the scene waits until the narration of a caption has finished.
"""
import json, os
from manim import *

LEAD = 0.15     # silence before the first chunk of a caption
GAP = 0.14      # silence between chunks
TAIL = 0.40     # silence after the last chunk
OFF = np.array([0.0, 60.0, 0.0])


def install(Explainer, T, INK, CAP_Y, reading_time):
    mode = os.environ["NARR_MODE"]

    def _setup(self):
        orig_setup(self)
        self.narr_items = []          # collect
        self.narr_queue = None        # render
        self.narr_log = []            # (start, wav, zh, en)
        self.narr_clips = []          # (start, wav)
        if mode == "render":
            self.narr_queue = list(json.load(open(os.environ["NARR_JSON"], encoding="utf-8"))["items"])

    def _next(self, kind, zh):
        if mode == "collect":
            self.narr_items.append({"kind": kind, "zh": zh})
            return None
        if not self.narr_queue:
            raise RuntimeError(f"narration script ran out at: {zh}")
        it = self.narr_queue.pop(0)
        if it["zh"] != zh:
            raise RuntimeError(f"narration script out of order:\n  scene: {zh}\n  script: {it['zh']}")
        return it

    def _chunk_mob(self, zh, en):
        z = T(zh, size=26, color=INK)
        if z.width > 12.8:
            z.scale_to_fit_width(12.8)
        e = T(en, size=19, color=INK)
        if e.width > 12.8:
            e.scale_to_fit_width(12.8)
        g = VGroup(z, e).arrange(DOWN, buff=0.13)
        bg = RoundedRectangle(corner_radius=0.14, width=max(g.width + 0.7, 3), height=g.height + 0.32,
                              fill_color="#000000", fill_opacity=0.62, stroke_width=0)
        g.move_to(bg)
        out = VGroup(bg, g)
        out.move_to([0, CAP_Y + 0.02, 0])
        if out.get_bottom()[1] < -3.97:
            out.shift(UP * (-3.97 - out.get_bottom()[1]))
        return out

    def _holder(self, it):
        """A caption group whose visible chunk follows the narration clock; returns (holder, duration)."""
        chunks = it["chunks"]
        mobs = [_chunk_mob(self, c["zh"], c["en"]) for c in chunks]
        home = [m.get_center().copy() for m in mobs]
        starts, t = [], LEAD
        for c in chunks:
            starts.append(t)
            t += c["dur"] + GAP
        dur = t - GAP + TAIL
        t0 = self.renderer.time
        for c, s in zip(chunks, starts):
            self.narr_log.append({"t": t0 + s, "wav": c["wav"], "zh": c["zh"], "en": c["en"], "d": c["dur"]})
        holder = VGroup(*mobs)

        def upd(h, dt):
            now = self.renderer.time - t0
            k = 0
            for i, s in enumerate(starts):
                if now >= s - LEAD:
                    k = i
            for i, m in enumerate(mobs):
                m.move_to(home[i] if i == k else home[i] + OFF)
        for i, m in enumerate(mobs):
            if i:
                m.move_to(home[i] + OFF)
        holder.add_updater(upd)
        holder.narr_end = t0 + dur
        return holder, dur

    def _drop_cap(self):
        if self.cap is not None:
            self.cap.clear_updaters()
            self.remove(self.cap)
            self.cap = None

    def _say(self, text, *anims, run_time=None, extra=0.0, hold=None):
        it = _next(self, "say", text)
        if mode == "collect":
            return orig_say(self, text, *anims, run_time=run_time, extra=extra, hold=hold)
        _drop_cap(self)
        t0 = self.renderer.time
        holder, dur = _holder(self, it)
        self.add(holder)
        self.cap = holder
        if anims:
            rt = run_time if run_time is not None else 1.2
            for an in anims:
                an.run_time = rt
            self.play(*anims)
        dur = max(dur, (hold or 0.0)) + extra
        left = dur - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        self.caps.append((t0, self.renderer.time, text))

    def _clear_cap(self):
        if mode == "collect":
            return orig_clear(self)
        _drop_cap(self)

    def _title_card(self, title, subtitle, tag="难点讲解"):
        it = _next(self, "title", title + "｜" + subtitle)
        if mode == "collect":
            return orig_title(self, title, subtitle, tag)
        k = T(tag, size=22, color=QC_, weight=BOLD)
        t = T(title, size=54, color=INK, weight=BOLD)
        if t.width > 12:
            t.scale_to_fit_width(12)
        s = T(subtitle, size=28, color=INK2_)
        if s.width > 12:
            s.scale_to_fit_width(12)
        g = VGroup(k, t, s).arrange(DOWN, buff=0.35)
        line = Line(LEFT * 1.2, RIGHT * 1.2, color=QC_, stroke_width=4).next_to(t, DOWN, buff=0.18)
        s.next_to(line, DOWN, buff=0.3)
        t0 = self.renderer.time
        holder, dur = _holder(self, it)
        self.add(holder); self.cap = holder
        self.play(FadeIn(k, shift=DOWN * 0.2), Write(t), run_time=1.2)
        self.play(Create(line), FadeIn(s), run_time=0.8)
        left = max(dur, 4.2) - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        _drop_cap(self)
        self.play(FadeOut(VGroup(k, t, s, line)), run_time=0.6)

    def _end_card(self, points, title="记住这几点"):
        if mode == "collect":
            _next(self, "end_title", title)
            for p in points:
                _next(self, "end_item", p)
            return orig_end(self, points, title)
        _drop_cap(self)
        self.wipe()
        if self.sec is not None:
            self.play(FadeOut(self.sec), run_time=0.3); self.sec = None
        h = T(title, size=40, color=INK, weight=BOLD)
        items = VGroup()
        for i, p in enumerate(points):
            dot = Circle(radius=0.17, color=QC_, fill_color=QC_, fill_opacity=1).set_stroke(width=0)
            n = Text(str(i + 1), font="DejaVu Sans Mono", font_size=18, color=BG_).move_to(dot)
            txt = T(p, size=27, color=INK)
            if txt.width > 11:
                txt.scale_to_fit_width(11)
            items.add(VGroup(VGroup(dot, n), txt).arrange(RIGHT, buff=0.3))
        items.arrange(DOWN, buff=0.38, aligned_edge=LEFT)
        g = VGroup(h, items).arrange(DOWN, buff=0.6)
        g.move_to(UP * 0.35)
        it = _next(self, "end_title", title)
        t0 = self.renderer.time
        holder, dur = _holder(self, it)
        self.add(holder); self.cap = holder
        self.play(FadeIn(h, shift=DOWN * 0.2), run_time=0.6)
        left = dur - (self.renderer.time - t0)
        if left > 0.05:
            self.wait(left)
        for itm, p in zip(items, points):
            it = _next(self, "end_item", p)
            _drop_cap(self)
            t0 = self.renderer.time
            holder, dur = _holder(self, it)
            self.add(holder); self.cap = holder
            self.play(FadeIn(itm, shift=RIGHT * 0.2), run_time=0.5)
            left = max(dur, 1.6) - (self.renderer.time - t0)
            if left > 0.05:
                self.wait(left)
        _drop_cap(self)
        self.wait(2.0)
        self.play(FadeOut(g), run_time=0.8)

    def _tear_down(self):
        out = os.environ.get("NARR_OUT")
        if mode == "collect":
            if out:
                json.dump({"items": self.narr_items}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            return
        if self.narr_queue:
            raise RuntimeError(f"{len(self.narr_queue)} narration items were not used; first: {self.narr_queue[0]['zh']}")
        if out:
            json.dump({"duration": self.renderer.time, "chunks": self.narr_log, "clips": self.narr_clips}, open(out, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)

    orig_clip = Explainer.play_clip

    def _play_clip(self, wav, dur, *anims):
        if mode == "render":
            self.narr_clips.append({"t": self.renderer.time + 0.05, "wav": wav})
        orig_clip(self, wav, dur, *anims)

    Explainer.play_clip = _play_clip

    import common as _c
    global QC_, INK2_, BG_
    QC_, INK2_, BG_ = _c.QC, _c.INK2, _c.BG
    orig_setup = Explainer.setup; orig_say = Explainer.say; orig_clear = Explainer.clear_cap
    orig_title = Explainer.title_card; orig_end = Explainer.end_card
    Explainer.setup = _setup; Explainer.say = _say; Explainer.clear_cap = _clear_cap
    Explainer.title_card = _title_card; Explainer.end_card = _end_card; Explainer.tear_down = _tear_down
