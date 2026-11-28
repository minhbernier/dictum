import threading

import Quartz

from dictum.live import LiveSession
from dictum.typer import (
    JITTER,
    MAX_CHAR_S,
    MIN_CHAR_S,
    SPACE_PAUSE,
    SYNTHETIC_MARK,
    TYPE_KEYCODE,
    Typer,
    char_delay,
    make_key_events,
)


def unicode_of(ev):
    n, s = Quartz.CGEventKeyboardGetUnicodeString(ev, 20, None, None)
    return n, s


def test_key_events_are_marked_flagless_and_never_posted():
    down, up = make_key_events("h")
    for ev in (down, up):
        assert Quartz.CGEventGetFlags(ev) == 0
        assert Quartz.CGEventGetIntegerValueField(ev, Quartz.kCGEventSourceUserData) == SYNTHETIC_MARK
        assert Quartz.CGEventGetIntegerValueField(ev, Quartz.kCGKeyboardEventKeycode) == TYPE_KEYCODE
        assert unicode_of(ev) == (1, "h")


def test_non_bmp_char_is_one_event_with_two_units():
    down, _ = make_key_events("👋")
    assert unicode_of(down) == (2, "👋")


def test_char_delay_bounds():
    assert abs(char_delay(10_000, False, rng=lambda: 0.5) - MIN_CHAR_S) < 1e-9
    assert abs(char_delay(1, False, rng=lambda: 0.5) - MAX_CHAR_S) < 1e-9


def test_after_release_the_last_chars_are_not_slowed_down():
    # 2026-11-01: window/backlog grew as the backlog shrank, so 50 chars took ~0.66 s
    assert sum(char_delay(n, True, rng=lambda: 0.5) for n in range(50, 0, -1)) < 0.2


class FakePoster:
    def __init__(self):
        self.posted = []

    def post(self, unit):
        self.posted.append(unit)


def make_typer(poster=None, **kw):
    ended = []
    delays = []
    t = Typer(poster or FakePoster(), on_session_end=ended.append, sleep=delays.append,
              clock=lambda: 1.0, rng=lambda: 0.5,
              secure_check=kw.pop("secure_check", lambda: False),
              front_app=kw.pop("front_app", lambda: "App"),
              copy_text=kw.pop("copy_text", lambda t: None),
              copy_secure=kw.pop("copy_secure", lambda t: None),
              notify=kw.pop("notify", lambda *a: None))
    return t, ended, delays


def run_items(typer, items):
    """Drive the typer loop body synchronously (no thread, no sleeping)."""
    for item in items:
        if item[0] == "text":
            typer._type_chunk(item[1], item[2])
        else:
            typer._finish(item[1])


def session(app="App"):
    return LiveSession(1, 1, 0.0, app)


def test_all_chars_in_order_with_sane_delays():
    poster = FakePoster()
    t, ended, delays = make_typer(poster)
    s = session()
    t.feed(s, "hello world")
    t.feed(s, " again")
    t.end(s)
    while not t._q.empty():
        run_items(t, [t._q.get_nowait()])
    assert "".join(poster.posted) == "hello world again"
    assert s.chars == 17 and s.first_char_at == 1.0
    assert len(ended) == 1 and t._pending == 0
    lo, hi = MIN_CHAR_S * (1 - JITTER), MAX_CHAR_S * SPACE_PAUSE * (1 + JITTER)
    assert all(lo <= d <= hi for d in delays)


def test_big_backlog_gives_min_delay():
    t, _, delays = make_typer()
    s = session()
    t.feed(s, "x" * 500)
    t._type_chunk(s, t._q.get_nowait()[2])
    assert delays[0] < 0.01 and abs(delays[0] - MIN_CHAR_S) < 1e-9


def test_cancel_mid_chunk_stops_posting():
    poster = FakePoster()
    t, _, _ = make_typer(poster)
    s = session()
    orig = poster.post

    def post_then_cancel(u):
        orig(u)
        if len(poster.posted) == 3:
            s.cancel()

    poster.post = post_then_cancel
    t.feed(s, "abcdefgh")
    t._type_chunk(s, "abcdefgh")
    assert "".join(poster.posted) == "abc"
    assert t._pending == 0


def test_focus_change_diverts_and_copies_once():
    poster = FakePoster()
    copied, notes = [], []
    front = ["App"]
    t, ended, _ = make_typer(poster, front_app=lambda: front[0], copy_text=copied.append,
                             notify=lambda *a: notes.append(a))
    s = session()
    s.full_text += ["hello ", "world"]
    t.feed(s, "hello ")
    t._type_chunk(s, t._q.get_nowait()[2])
    front[0] = "Other"
    t.feed(s, "world")
    t._type_chunk(s, t._q.get_nowait()[2])
    t._finish(s)
    assert "".join(poster.posted) == "hello "
    assert s.diverted == "focus"
    assert copied == ["hello world"] and len(notes) == 1 and len(ended) == 1


def test_focus_blip_does_not_divert():
    poster = FakePoster()
    fronts = iter(["Other", "Other", "App"])          # Spotlight/notification flash, then back
    t, _, delays = make_typer(poster, front_app=lambda: next(fronts, "App"))
    s = session()
    t.feed(s, "hello")
    t._type_chunk(s, t._q.get_nowait()[2])
    assert s.diverted is None and "".join(poster.posted) == "hello"


def test_focus_divert_records_the_app():
    t, _, _ = make_typer(FakePoster(), front_app=lambda: "Google Chrome")
    s = session()
    t.feed(s, "hello")
    t._type_chunk(s, t._q.get_nowait()[2])
    assert s.diverted == "focus" and s.diverted_to == "Google Chrome"


def test_secure_divert_uses_copy_secure():
    poster = FakePoster()
    secure, notes = [], []
    t, ended, _ = make_typer(poster, secure_check=lambda: True, copy_secure=secure.append,
                             notify=lambda *a: notes.append(a))
    s = session()
    s.full_text.append("secret")
    t.feed(s, "secret")
    t._type_chunk(s, "secret")
    t._finish(s)
    assert poster.posted == [] and s.diverted == "secure"
    assert secure == ["secret"] and len(notes) == 1 and len(ended) == 1


def test_thread_loop_survives_errors_and_ends_once():
    class Boom(FakePoster):
        def post(self, unit):
            raise RuntimeError("x")

    t, ended, _ = make_typer(Boom())
    s = session()
    done = threading.Event()
    t.on_session_end = lambda sess: (ended.append(sess), done.set())
    t.start()
    t.feed(s, "abc")
    t.end(s)
    assert done.wait(2)
    assert len(ended) == 1 and t._pending == 0


class KeyPoster(FakePoster):
    def post_key(self, keycode):
        self.posted.append(("key", keycode))


class ScreenPoster:
    """Executes the posted events on a text + caret, like the focused app would."""

    def __init__(self, text):
        self.text, self.caret, self.posted = text, len(text), []

    def post(self, unit):
        self.posted.append(unit)
        self.text = self.text[:self.caret] + unit + self.text[self.caret:]
        self.caret += len(unit)

    def post_key(self, keycode):
        from dictum.typer import DELETE_KEYCODE, LEFT_KEYCODE, RIGHT_KEYCODE
        self.posted.append(("key", keycode))
        if keycode == LEFT_KEYCODE:
            self.caret -= 1
        elif keycode == RIGHT_KEYCODE:
            self.caret += 1
        elif keycode == DELETE_KEYCODE:
            self.text = self.text[:self.caret - 1] + self.text[self.caret:]
            self.caret -= 1
        assert 0 <= self.caret <= len(self.text)


def run_fix(typed, target, abort=lambda: None, *, screen=None, from_end=False, chunked=False,
            front_app=lambda: "App"):
    """Fix typed -> target through Typer._replace; returns (result, poster, session)."""
    from dictum.polish import plan_edits
    poster = ScreenPoster(screen if screen is not None else typed)
    t, _, _ = make_typer(poster, front_app=front_app)
    t.chunked_insert = chunked
    s = session()
    s.screen = poster.text
    edits = plan_edits(typed, target)
    results = []
    t._replace(s, edits, edits[0].start, typed[edits[0].start:edits[-1].end], len(typed),
               from_end, abort, results.append)
    return results[0], poster, s


def test_fix_lands_in_place_and_caret_returns_to_the_end():
    from dictum.typer import DELETE_KEYCODE
    r, poster, s = run_fix("we went to the max plane today and then home",
                           "we went to the Max plan today and then home")
    assert r == "ok" and poster.text == s.screen == "we went to the Max plan today and then home"
    assert poster.caret == len(poster.text)
    assert poster.posted.count(("key", DELETE_KEYCODE)) <= 3


def test_long_insert_splits_at_20_units_and_per_char_fallback():
    r, poster, _ = run_fix("ab", "a" + "x" * 45 + "b", chunked=True)
    assert r == "ok" and [u for u in poster.posted if isinstance(u, str)] == ["x" * 20, "x" * 20, "x" * 5]
    r2, poster2, _ = run_fix("ab", "axyzb")
    assert [u for u in poster2.posted if isinstance(u, str)] == list("xyz")


def test_replace_aborts_when_user_acts():
    r, poster, _ = run_fix("the max plane", "the Max plan", lambda: "key:4")
    assert r == "aborted" and poster.posted == []


def test_nothing_posted_when_the_screen_no_longer_holds_the_region():
    r, poster, _ = run_fix("the max plane", "the Max plan", screen="the mix plane")
    assert r == "screen_changed" and poster.posted == []


def test_from_end_offsets_survive_text_changing_before_them():
    # the release fix was planned on "aa bb cc"; a sentence fix since made the start longer
    r, poster, s = run_fix("aa bb cc", "aa bb cd", screen="aaaa bb cc", from_end=True)
    assert r == "ok" and poster.text == s.screen == "aaaa bb cd"


def test_abort_before_the_second_edit_keeps_the_first_whole():
    seen = iter([None, "key:4"])          # fine at start, user typed before edit 2
    r, poster, s = run_fix("aa. Bb cc dd ee ff gg hh ii", "aa, bb cc dd ee ff gg hh ij",
                           lambda: next(seen))
    assert r == "partial"
    assert poster.text == s.screen == "aa. Bb cc dd ee ff gg hh ij"   # edit 1 whole, edit 2 never
    assert poster.caret == len(poster.text)                           # caret back home


def test_click_mid_walk_stops_before_any_delete_and_leaves_the_caret():
    from dictum.typer import DELETE_KEYCODE, LEFT_KEYCODE, WALK_ABORT_EVERY
    typed = "x" + " filler" * 20
    seen = iter([None, "mouse@+0.2s"])        # click after the first 25 arrows
    r, poster, s = run_fix(typed, "y" + typed[1:], lambda: next(seen))
    assert r == "partial" and poster.text == s.screen == typed
    assert poster.posted == [("key", LEFT_KEYCODE)] * WALK_ABORT_EVERY
    assert ("key", DELETE_KEYCODE) not in poster.posted


def test_key_press_mid_walk_walks_the_caret_back():
    typed = "x" + " filler" * 20
    seen = iter([None, "key:4"])
    r, poster, _ = run_fix(typed, "y" + typed[1:], lambda: next(seen))
    assert r == "partial" and poster.text == typed and poster.caret == len(typed)


def test_replace_skips_when_focus_moved():
    r, poster, _ = run_fix("the max plane", "the Max plan", front_app=lambda: "Other")
    assert r == "diverted" and poster.posted == []


def test_typing_records_the_screen_and_reports_idle():
    poster = FakePoster()
    t, _, _ = make_typer(poster)
    idle = []
    t.on_idle = idle.append
    s = session()
    t._add_pending(5)
    t._type_chunk(s, "hello")
    assert s.screen == "hello" and idle == [s]


def test_queued_key_waits_for_queued_edits_and_dead_sessions_skip_edits():
    poster = KeyPoster()
    t, _, _ = make_typer(poster)
    s = session()
    s.screen = "ab"
    from dictum.polish import Edit
    t.replace(s, [Edit(1, 2, "c")], region_start=1, region="b", snap_len=2,
              abort=lambda: None, on_done=lambda r: None)
    t.post_key_queued(36)
    t.start()
    import time as _t
    for _ in range(100):
        if ("key", 36) in poster.posted:
            break
        _t.sleep(0.01)
    assert poster.posted[-1] == ("key", 36) and "c" in poster.posted   # Return after the edit
    r, p2, _ = run_fix("the max plane", "the Max plan")
    s2 = session()
    s2.screen, s2.polish_dead = "the max plane", True
    out = []
    t._replace(s2, [Edit(4, 5, "M")], 4, "m", 13, False, lambda: None, out.append)
    assert out == ["aborted"]


def test_planned_is_fed_text_with_edits_applied_even_before_it_is_typed():
    from dictum.polish import Edit
    poster = ScreenPoster("")
    t, ended, _ = make_typer(poster)
    s = session()
    t.feed(s, "the max plane")
    t.feed(s, " today")
    assert s.planned == "the max plane today" and s.screen == ""   # nothing typed yet
    t._type_chunk(*t._q.get_nowait()[1:])                         # "the max plane" lands
    out = []
    t._replace(s, [Edit(4, 5, "M")], 4, "m", 13, False, lambda: None, out.append)
    assert out == ["ok"] and s.screen == "the Max plane"
    assert s.planned == "the Max plane today"                      # still screen + untyped
    t._type_chunk(*t._q.get_nowait()[1:])
    t.end(s)
    assert not s.drained.is_set()
    run_items(t, [t._q.get_nowait()])
    assert s.drained.is_set() and poster.text == s.screen == s.planned and len(ended) == 1
