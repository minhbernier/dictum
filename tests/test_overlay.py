from dictum import overlay as ov


def test_level_from_rms_scale():
    assert ov.level_from_rms(0.0) == 0.0
    assert ov.level_from_rms(1e-4) == 0.0          # -80 dBFS: silent room
    assert ov.level_from_rms(0.1) == 1.0           # -20 dBFS: loud speech
    mid = ov.level_from_rms(0.01)                  # -40 dBFS: normal speech
    assert 0.3 < mid < 0.6


def test_smooth_rises_fast_falls_slow():
    up = ov.smooth(0.0, 1.0)
    down = 1.0 - ov.smooth(1.0, 0.0)
    assert up > down > 0


def test_bar_heights_bounds_and_shape():
    quiet, loud = [0.0] * (ov.MID + 1), [1.0] * (ov.MID + 1)
    for mode in (ov.LISTENING, ov.FINISHING):
        for t in (0.0, 0.37, 5.1):
            for history in ([], quiet, [0.5] * 3, loud):
                hs, al = ov.bar_heights(mode, history, t), ov.bar_alphas(mode, history, t)
                assert len(hs) == len(al) == ov.N_BARS
                assert all(ov.BAR_MIN - 1e-9 <= h <= ov.BAR_MAX + 1e-9 for h in hs)
                assert all(0.0 <= a <= 1.0 for a in al)
    assert all(h == ov.BAR_MIN for h in ov.bar_heights(ov.LISTENING, quiet, 1.0))   # silence: a row of dots
    hs = ov.bar_heights(ov.LISTENING, loud, 0.0)
    assert hs[ov.MID] > hs[0] and hs[ov.MID] > hs[-1]              # tallest in the middle


def test_a_sound_ripples_out_from_the_centre():
    history = []
    history = ov.push(history, 1.0)                                # a loud moment, just now
    now = ov.bar_heights(ov.LISTENING, history, 0.0)
    assert now[ov.MID] > ov.BAR_MIN and now[ov.MID - 1] == now[ov.MID + 1] == ov.BAR_MIN
    for _ in range(3):
        history = ov.push(history, 0.0)                            # then silence
    later = ov.bar_heights(ov.LISTENING, history, 0.0)
    assert later[ov.MID] == ov.BAR_MIN and later[ov.MID - 3] > ov.BAR_MIN and later[ov.MID + 3] > ov.BAR_MIN
    for _ in range(ov.N_BARS):
        history = ov.push(history, 0.0)
    assert len(history) == ov.MID + 1                              # and it never grows without bound


def test_finishing_is_a_row_of_dots_with_a_moving_highlight():
    assert set(ov.bar_heights(ov.FINISHING, [1.0] * 9, 0.3)) == {ov.BAR_MIN}
    a, b = ov.bar_alphas(ov.FINISHING, [], 0.10), ov.bar_alphas(ov.FINISHING, [], 0.40)
    assert a.index(max(a)) < b.index(max(b))                       # it travels left to right


def test_target_mode_transitions():
    assert ov.target_mode("idle", None) is None
    assert ov.target_mode("armed", None) is None    # fn+key combos never flash it
    assert ov.target_mode("recording", None) == ov.LISTENING
    assert ov.target_mode("processing", ov.LISTENING) == ov.FINISHING
    assert ov.target_mode("processing", None) is None
    assert ov.target_mode("idle", ov.FINISHING) is None


def test_config_round_trip(tmp_path, monkeypatch):
    from dictum import config as cfgmod

    path = tmp_path / "config.toml"
    monkeypatch.setattr(cfgmod, "CONFIG_PATH", path)
    c = cfgmod.Config()
    c.overlay = False
    c.save()
    assert "overlay = false" in path.read_text()
    assert cfgmod.Config.load().overlay is False


def test_bars_take_more_of_their_colour_the_louder_they_are():
    quiet, loud = [0.0] * (ov.MID + 1), [1.0] * (ov.MID + 1)
    for theme in (*ov.THEMES, "no-such-theme"):                    # an unknown name falls back, no crash
        for mode, history in ((ov.LISTENING, quiet), (ov.LISTENING, loud), (ov.LISTENING, []), (ov.FINISHING, [])):
            colors = ov.bar_colors(theme, mode, history, 0.4)
            assert len(colors) == ov.N_BARS
            assert all(0.0 <= c <= 1.0 for rgb in colors for c in rgb)
    assert ov.theme_color("no-such-theme", 3) == ov.theme_color(ov.DEFAULT_THEME, 3)

    def colourful(rgb):
        return max(rgb) - min(rgb)

    soft, full = ov.bar_colors("aurora", ov.LISTENING, quiet, 0.0), ov.bar_colors("aurora", ov.LISTENING, loud, 0.0)
    assert all(colourful(f) > colourful(s) for s, f in zip(soft, full))
    assert full[0] != full[-1]                                     # a gradient across the row
    assert all(colourful(c) == 0 for c in ov.bar_colors("mono", ov.LISTENING, loud, 0.0))   # plain white
    sweep = ov.bar_colors("aurora", ov.FINISHING, [], 0.25)
    lit = ov.bar_alphas(ov.FINISHING, [], 0.25)
    assert colourful(sweep[lit.index(max(lit))]) > colourful(sweep[lit.index(min(lit))])   # colour rides the highlight


def test_every_menu_colour_is_a_real_theme_and_the_default_exists():
    import ast
    from pathlib import Path

    from dictum.config import Config
    src = (Path(ov.__file__).parent / "app.py").read_text()       # app.py needs AppKit: read, don't import
    line = next(ln for ln in src.splitlines() if ln.startswith("THEME_TITLES = "))
    titles = ast.literal_eval(line.split("=", 1)[1].split("#")[0].strip())
    assert set(titles) == set(ov.THEMES)
    assert Config().overlay_theme == ov.DEFAULT_THEME and ov.DEFAULT_THEME in ov.THEMES


def _fake(s):
    return 7.0 * len(s)


def test_caption_tail_keeps_short_text_and_collapses_whitespace():
    assert ov.caption_tail("so I think", 400, _fake) == "so I think"
    assert ov.caption_tail("  so \n I   think ", 400, _fake) == "so I think"
    assert ov.caption_tail("", 400, _fake) == "" and ov.caption_tail("  \n", 400, _fake) == ""


def test_caption_tail_cuts_the_head_on_a_word_boundary():
    text = "um so I think we should meet on Tuesday no wait Wednesday"
    out = ov.caption_tail(text, 140, _fake)           # room for 20 characters
    assert out.startswith(ov.CAP_ELLIPSIS) and _fake(out) <= 140
    body = out[1:]
    assert text.endswith(body) and text[len(text) - len(body) - 1] == " "   # starts at a word start
    bigger = ov.caption_tail(text, 200, _fake)
    assert len(bigger) > len(out)                      # more room, more words, never fewer


def test_caption_tail_is_never_empty_for_text():
    out = ov.caption_tail("short extraordinarilylongwordthatcannotfit", 70, _fake)
    assert out.startswith(ov.CAP_ELLIPSIS) and len(out) > 1 and _fake(out) <= 70
    assert ov.caption_tail("x" * 500, 1, _fake) == ov.CAP_ELLIPSIS + "x"   # absurdly narrow: still something
    assert ov.caption_tail("word " * 5000, 100, _fake)


def test_caption_size_bounds():
    w, h = ov.caption_size("hi", _fake)
    assert w == ov.PILL_W and h == ov.CAP_H            # never narrower than the pill
    w, _ = ov.caption_size("a" * 20, _fake)
    assert ov.PILL_W < w <= ov.CAP_MAX_W and w == 7 * 20 + 2 * ov.CAP_PAD_X
    assert ov.caption_size("a" * 200, _fake)[0] == ov.CAP_MAX_W
    inner = ov.caption_tail("word " * 100, ov.CAP_MAX_W - 2 * ov.CAP_PAD_X, _fake)
    assert ov.caption_size(inner, _fake)[0] <= ov.CAP_MAX_W


def test_caption_visibility_rules():
    assert ov.caption_visible(ov.LISTENING, True, "hello")
    assert not ov.caption_visible(ov.LISTENING, False, "hello")      # switched off
    assert not ov.caption_visible(ov.FINISHING, True, "hello")       # raw words must not linger
    assert not ov.caption_visible(None, True, "hello")
    assert not ov.caption_visible(ov.LISTENING, True, "")
    assert not ov.caption_visible(ov.LISTENING, True, "  \n")


def test_overlay_contract_defaults():
    assert ov.Overlay(lambda: 0.0).show_words is True
    o = ov.Overlay(lambda: 0.0, lambda: "hi")
    o.show_words = False
    assert o.show_words is False


def test_measure_text_matches_the_drawn_width():
    w = ov.measure_text("so I think we should meet")
    assert 100 < w < 300 and ov.measure_text("so I think we should meet and more") > w


def test_toast_text_one_two_and_many_terms():
    assert ov.toast_text(["Kestrolon"]) == "Learned 'Kestrolon' · undo in the menu"
    assert ov.toast_text(["A", "B"]) == "Learned 'A', 'B' · undo in the menu"
    assert ov.toast_text(["A", "B", "C"]) == "Learned 3 words · undo in the menu"
    assert ov.toast_text(["Gone"], "Removed", "") == "Removed 'Gone'"
    assert ov.toast_text([]) == "" and ov.toast_text(["", "  "]) == ""


def test_toast_text_truncates_and_strips_control_characters():
    out = ov.toast_text(["x" * 40])
    assert "x" * 23 + "…" in out and "x" * 24 not in out
    assert ov.toast_text(["bad\nterm\x1b[0m"]) == "Learned 'bad term [0m' · undo in the menu"


def test_toast_is_refused_when_the_pill_is_off_or_has_no_caption():
    o = ov.Overlay(lambda: 0.0, words_fn=lambda: "")
    o.enabled = False
    assert o.toast("hi") is False
    o.enabled, o._cap_broken = True, True
    assert o.toast("hi") is False
    assert ov.Overlay(lambda: 0.0).toast("hi") is False       # built without words_fn: no caption panel
    assert ov.Overlay(lambda: 0.0, words_fn=lambda: "").toast("") is False


def test_idle_tick_runs_out_a_toast_and_stops_the_timer_when_done():
    class Timer:
        stopped = 0

        def stop(self):
            self.stopped += 1

    o = ov.Overlay(lambda: 0.0, words_fn=lambda: "")
    o._timer = Timer()
    o._toast_until = 100.0
    o._hide_caption = lambda: setattr(o, "_cap_hide_at", 100.2)
    o._order_out_caption = lambda: setattr(o, "_cap_hide_at", None)
    o._tick_idle(99.0)
    assert o._timer.stopped == 0 and o._toast_until == 100.0          # still showing: keep ticking
    o._tick_idle(100.0)
    assert o._toast_until is None and o._timer.stopped == 0           # fading out: keep ticking
    o._tick_idle(100.3)
    assert o._timer.stopped == 1


def test_a_new_dictation_clears_the_toast():
    o = ov.Overlay(lambda: 0.0, words_fn=lambda: "")
    o._toast_until = 1e12
    hidden = []
    o._hide_caption = lambda: hidden.append(1)
    o._build = lambda: None
    o._panel = o._view = object()
    o._place = lambda: (_ for _ in ()).throw(RuntimeError("stop here"))
    try:
        o.update("recording")
    except RuntimeError:
        pass
    assert o._toast_until is None and hidden == [1]


def test_toast_is_refused_while_a_dictation_is_on_screen_so_the_banner_is_used():
    o = ov.Overlay(lambda: 0.0, words_fn=lambda: "")
    o._mode = ov.LISTENING
    assert o.toast("Learned 'x'") is False


# ---- pill position

def test_pill_origin_bottom_is_the_old_placement_exactly():
    for vx, vy, vw, vh in ((0, 0, 1440, 875), (-1920, 25, 1920, 1055), (1440, -300, 2560, 1400)):
        x, y = ov.pill_origin("bottom", vx, vy, vw, vh)
        assert (x, y) == (vx + (vw - ov.PILL_W) / 2, vy + ov.BOTTOM_MARGIN)
    assert ov.pill_origin("no-such-place", 0, 0, 1000, 800) == ov.pill_origin("bottom", 0, 0, 1000, 800)


def test_pill_origin_top_sits_under_the_top_edge_of_the_visible_frame():
    x, y = ov.pill_origin("top", -1920, 25, 1920, 1055)
    assert y + ov.PILL_H + ov.TOP_MARGIN == 25 + 1055
    assert x == -1920 + (1920 - ov.PILL_W) / 2


def test_caption_goes_on_the_open_side_and_never_overlaps_the_pill():
    for pos in ov.POSITIONS:
        px, py = ov.pill_origin(pos, 0, 0, 1440, 875)
        for h in (ov.CAP_H, 3 * ov.CAP_H):
            cx, cy = ov.caption_origin(pos, px, py, ov.CAP_MAX_W, h)
            assert cx == px + ov.PILL_W / 2 - ov.CAP_MAX_W / 2
            assert cy + h <= py or cy >= py + ov.PILL_H          # a gap, not an overlap
            assert 0 <= cy and cy + h <= 875                      # on screen
    px, py = ov.pill_origin("bottom", 0, 0, 1440, 875)
    assert ov.caption_origin("bottom", px, py, 200, 26)[1] == py + ov.PILL_H + ov.CAP_GAP     # as before
    px, py = ov.pill_origin("top", 0, 0, 1440, 875)
    assert ov.caption_origin("top", px, py, 200, 26)[1] + 26 == py - ov.CAP_GAP


def test_the_pill_slides_in_from_its_own_edge():
    assert ov.slide_sign("bottom") == 1 and ov.slide_sign("top") == -1 and ov.slide_sign("junk") == 1


def test_position_defaults_to_bottom_and_round_trips(tmp_path, monkeypatch, caplog):
    from dictum import config as cfgmod

    path = tmp_path / "config.toml"
    monkeypatch.setattr(cfgmod, "CONFIG_PATH", path)
    assert cfgmod.Config().pill_position == "bottom"
    c = cfgmod.Config()
    c.pill_position = "top"
    c.save()
    assert 'pill_position = "top"' in path.read_text()
    assert cfgmod.Config.load().pill_position == "top"
    path.write_text(path.read_text().replace('"top"', '"middle"'))
    assert cfgmod.Config.load().pill_position == "bottom" and "pill_position" in caplog.text
    path.write_text("[ui]\noverlay = true\n")
    assert cfgmod.Config.load().pill_position == "bottom"      # a missing key


def test_menu_stats_defaults_on_and_round_trips(tmp_path, monkeypatch):
    from dictum import config as cfgmod

    path = tmp_path / "config.toml"
    monkeypatch.setattr(cfgmod, "CONFIG_PATH", path)
    assert cfgmod.Config().menu_stats is True
    c = cfgmod.Config()
    c.menu_stats = False
    c.save()
    assert "menu_stats = false" in path.read_text() and cfgmod.Config.load().menu_stats is False
    path.write_text("[ui]\n")
    assert cfgmod.Config.load().menu_stats is True


# ---- the toast, the caption and the pill's position together

class FakePanel:
    """Records where the caption panel is put; animator() is itself, as an AppKit panel's would move it."""

    def __init__(self):
        from AppKit import NSMakeRect
        self.rect = NSMakeRect(0, 0, 0, 0)

    def setFrame_display_(self, rect, _display):
        self.rect = rect

    def frame(self):
        return self.rect

    def setFrameOrigin_(self, origin):
        from AppKit import NSMakeRect
        self.rect = NSMakeRect(origin[0], origin[1], self.rect.size.width, self.rect.size.height)

    def animator(self):
        return self

    def setAlphaValue_(self, _alpha): ...
    def orderFrontRegardless(self): ...


class FakeView:
    text = ""

    def setNeedsDisplay_(self, _flag): ...


def shown_toast(position, text):
    o = ov.Overlay(lambda: 0.0, words_fn=lambda: "")
    o.position = position
    o._panel, o._cap_panel, o._cap_view = object(), FakePanel(), FakeView()
    o._place = lambda: setattr(o, "_origin", ov.pill_origin(o.position, 0, 0, 1440, 875))
    o._ensure_timer = lambda: None
    o._show_toast(text, 6.0)
    r = o._cap_panel.rect
    return o, (r.origin.x, r.origin.y, r.size.width, r.size.height)


def test_the_learn_toast_sits_where_the_caption_does_below_the_pill_at_the_top():
    text = ov.toast_text(["Kestrolon"])
    for position in ov.POSITIONS:
        o, (x, y, w, h) = shown_toast(position, text)
        px, py = o._origin
        assert o._toast_until is not None and o._cap_shown and o._cap_view.text == text
        assert (x, y) == ov.caption_origin(position, px, py, w, h)          # the caption's own spot
        if position == "top":
            assert y + h == py - ov.CAP_GAP                                  # below the pill
        else:
            assert y == py + ov.PILL_H + ov.CAP_GAP                          # above it, as before
        assert 0 <= y and y + h <= 875                                       # on the screen


# ---- a toast keeps its verb, and is never lost silently

def test_a_toast_of_long_words_says_the_count_not_a_cut_head():
    text = ov.toast_text(["a" * 24, "b" * 24])
    assert text.startswith("Learned 2 words") and len(text) <= ov.TOAST_MAX_CHARS + 20
    assert ov.toast_text(["Alpha", "Beta"]) == "Learned 'Alpha', 'Beta' · undo in the menu"


def test_caption_head_keeps_the_start_where_caption_tail_keeps_the_end():
    measure = lambda t: float(len(t))  # noqa: E731
    line = "Learned 'Kubernetes' and more words here"
    assert ov.caption_head(line, 100, measure) == line
    out = ov.caption_head(line, 22, measure)
    assert out.startswith("Learned") and out.endswith(ov.CAP_ELLIPSIS) and len(out) <= 22
    assert ov.caption_head("x" * 50, 10, measure).endswith(ov.CAP_ELLIPSIS)


def test_a_toast_drawn_on_screen_starts_with_its_verb():
    text = "Learned 'abcdefghijklmnopqrstuvwx', 'abcdefghijklmnopqrstuvwy' · undo in the menu"
    o, _ = shown_toast("bottom", text)
    assert o._cap_view.text.startswith("Learned")


def test_a_toast_that_cannot_be_drawn_goes_to_the_fallback():
    o = ov.Overlay(lambda: 0.0, words_fn=lambda: "")
    lost = []
    o.toast_fallback = lost.append
    o._mode = ov.LISTENING                    # a dictation began after toast() said yes
    o._show_toast("Learned 'x'", 6.0)
    assert lost == ["Learned 'x'"]
    o2 = ov.Overlay(lambda: 0.0, words_fn=lambda: "")
    o2._panel = object()
    o2._cap_panel = None
    o2.toast_fallback = lost.append
    o2._show_toast("Learned 'y'", 6.0)
    assert lost[-1] == "Learned 'y'"


# ---- the notch, and a position change in the middle of a dictation

def test_a_top_pill_stays_below_the_notch_even_when_the_menu_bar_hides():
    assert ov.below_the_notch(900.0, 900.0, 38.0) == 862.0       # visibleFrame reaches the top edge: use the inset
    assert ov.below_the_notch(862.0, 900.0, 38.0) == 862.0       # a menu bar that shows: visibleFrame already wins
    assert ov.below_the_notch(900.0, 900.0, 0.0) == 900.0        # no notch, nothing to clear


def test_place_puts_the_top_pill_under_the_safe_area():
    from AppKit import NSMakeRect

    class Screen:
        def frame(self):
            return NSMakeRect(0, 0, 1512, 982)

        def visibleFrame(self):                    # menu bar hidden: the visible frame reaches the top
            return NSMakeRect(0, 0, 1512, 982)

        def safeAreaInsets(self):
            class Insets:
                top = 38.0
            return Insets()

    o = ov.Overlay(lambda: 0.0)
    o._screen_under_mouse = lambda: Screen()
    o._panel, o._pos = FakePanel(), "top"
    o._place()
    x, y = o._origin
    assert y + ov.PILL_H + ov.TOP_MARGIN == 982 - 38.0


def test_a_position_changed_mid_dictation_waits_for_the_next_one():
    o = ov.Overlay(lambda: 0.0, words_fn=lambda: "")
    o.position = "bottom"
    o._panel, o._cap_panel, o._cap_view, o._view = FakePanel(), FakePanel(), FakeView(), FakeView()
    o._place = lambda: setattr(o, "_origin", ov.pill_origin(o._pos, 0, 0, 1440, 875))
    o._ensure_timer = lambda: None
    o.update("recording")
    assert o._mode is not None and o._pos == "bottom"
    o.position = "top"                                  # Settings changed while the pill is up
    px, py = o._origin
    assert o._caption_origin(200, ov.CAP_H) == ov.caption_origin("bottom", px, py, 200, ov.CAP_H)
    o._layout_caption("hello")
    r = o._cap_panel.rect
    assert r.origin.y > py                              # still above the pill, sliding up with it
    o.update("idle")
    o._mode = None
    o.update("recording")                               # the next dictation takes the new position
    assert o._pos == "top"
