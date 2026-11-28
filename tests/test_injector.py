import time

import pytest

from dictum import injector
from AppKit import NSPasteboard, NSPasteboardItem, NSPasteboardTypeString

from dictum.injector import _save_pasteboard, _write_text, inject

# conftest replaces inject_checked so no offline test touches the real clipboard; these
# tests stand in a private pasteboard for the user's, so they run the real one.
_real_inject_checked = injector.inject_checked


@pytest.fixture
def pasteboard(monkeypatch):
    """A private pasteboard in place of the user's, and a ⌘V that does nothing."""
    pb = NSPasteboard.pasteboardWithUniqueName()
    marker = "dictum-test-original-content"
    pb.clearContents()
    item = NSPasteboardItem.alloc().init()
    item.setString_forType_(marker, NSPasteboardTypeString)
    pb.writeObjects_([item])

    class Shim:
        @staticmethod
        def generalPasteboard():
            return pb

    monkeypatch.setattr(injector, "NSPasteboard", Shim)
    monkeypatch.setattr(injector, "inject_checked", _real_inject_checked)
    monkeypatch.setattr(injector, "_lazy_ok", True)
    monkeypatch.setattr(injector, "_post_cmd_v", lambda: None)
    monkeypatch.setattr(injector, "notify", lambda *a: None)
    return pb, marker


def test_dry_run_paste_sequence():
    ops = inject("hello", method="paste", dry_run=True)
    assert ops == [
        "secure-input-check",
        "pasteboard-save",
        "pasteboard-write(transient)",
        "post cmd-v down/up",
        "wait 700ms for a read",
        "sleep 180ms",
        "restore-if-changecount-ours",
        "keep-on-clipboard-if-unread",
    ]


def test_delayed_rendering_hands_the_text_over_only_when_it_is_read():
    """The mechanism the failed-paste check rests on: nothing is served until a read."""
    import threading

    read = threading.Event()
    pb = NSPasteboard.pasteboardWithUniqueName()
    pb.clearContents()
    count, _held = injector._write_text_lazy(pb, "lazy hello 👋", read)
    assert pb.changeCount() == count and not read.is_set()
    assert pb.stringForType_(NSPasteboardTypeString) == "lazy hello 👋"
    assert read.is_set()
    pb.releaseGlobally()


def test_a_read_of_only_the_markers_is_not_a_paste():
    """A clipboard manager or Universal Clipboard reading the transient/concealed markers must
    not count as the app taking the text: only a read of the text itself does."""
    import threading

    read = threading.Event()
    pb = NSPasteboard.pasteboardWithUniqueName()
    pb.clearContents()
    injector._write_text_lazy(pb, "marker test", read)
    pb.dataForType_(injector.TRANSIENT_TYPE)
    pb.dataForType_(injector.CONCEALED_TYPE)
    assert not read.is_set()
    assert pb.stringForType_(NSPasteboardTypeString) == "marker test"
    assert read.is_set()
    pb.releaseGlobally()


def test_the_probe_runs_on_a_private_pasteboard():
    assert injector._probe_lazy() is True


def test_a_paste_no_app_reads_is_reported_and_kept_for_cmd_v(pasteboard, monkeypatch):
    pb, _ = pasteboard
    notes = []
    monkeypatch.setattr(injector, "notify", lambda title, msg: notes.append(msg))
    result = injector.inject_checked("hello there", read_timeout_ms=40)
    assert result.pasted is False and result.reason == "unread" and result.copied
    assert pb.stringForType_(NSPasteboardTypeString) == "hello there"   # still pasteable by hand
    assert notes and "clipboard" in notes[0]


def test_a_paste_an_app_reads_lands_and_gives_the_clipboard_back(pasteboard, monkeypatch):
    pb, marker = pasteboard
    monkeypatch.setattr(injector, "_post_cmd_v", lambda: pb.stringForType_(NSPasteboardTypeString))
    result = injector.inject_checked("hello there", restore_delay_ms=0)
    assert result.pasted is True and result.reason == "ok"
    assert result.landed_in_s is not None and 0 <= result.landed_in_s < 1
    assert pb.stringForType_(NSPasteboardTypeString) == marker


def test_the_landing_time_can_be_measured_from_the_key_release(pasteboard, monkeypatch):
    pb, _ = pasteboard
    monkeypatch.setattr(injector, "_post_cmd_v", lambda: pb.stringForType_(NSPasteboardTypeString))
    result = injector.inject_checked("hello there", restore_delay_ms=0, since=time.monotonic() - 2.5)
    assert result.landed_in_s >= 2.5      # release → read, not call start → read


def test_a_failed_paste_does_not_clobber_something_the_user_copied_meanwhile(pasteboard, monkeypatch):
    pb, _ = pasteboard
    notes = []
    monkeypatch.setattr(injector, "notify", lambda title, msg: notes.append(msg))

    def user_copies():
        item = NSPasteboardItem.alloc().init()
        item.setString_forType_("their own copy", NSPasteboardTypeString)
        pb.clearContents()
        pb.writeObjects_([item])

    monkeypatch.setattr(injector, "_post_cmd_v", user_copies)
    result = injector.inject_checked("hello there", read_timeout_ms=40)
    assert result.pasted is False
    assert pb.stringForType_(NSPasteboardTypeString) == "their own copy"
    assert notes and "history" in notes[0]


def test_without_delayed_rendering_a_paste_is_assumed_to_land(pasteboard, monkeypatch):
    pb, marker = pasteboard
    monkeypatch.setattr(injector, "_lazy_ok", False)
    result = injector.inject_checked("hello there", restore_delay_ms=0)
    assert result.pasted is True and result.reason == "ok"
    assert result.landed_in_s is None         # no promise, so no read to time
    assert pb.stringForType_(NSPasteboardTypeString) == marker


def test_dry_run_type_sequence():
    ops = inject("héllo 👋", method="type", dry_run=True)
    assert ops[0] == "secure-input-check"
    assert "type" in ops[1]


def test_empty_text_is_noop():
    assert inject("", dry_run=True) == []


def test_clipboard_save_write_restore_roundtrip():
    """Real operations on a private pasteboard; never overwrite the user's clipboard."""
    pb = NSPasteboard.pasteboardWithUniqueName()

    marker = "dictum-test-original-content"
    pb.clearContents()
    item = NSPasteboardItem.alloc().init()
    item.setString_forType_(marker, NSPasteboardTypeString)
    pb.writeObjects_([item])

    saved = _save_pasteboard(pb)
    our_count = _write_text(pb, "dictum-test-injected")
    assert pb.stringForType_(NSPasteboardTypeString) == "dictum-test-injected"

    # changeCount guard: nothing else wrote, so restore should proceed
    assert pb.changeCount() == our_count
    pb.clearContents()
    pb.writeObjects_(saved)
    assert pb.stringForType_(NSPasteboardTypeString) == marker

    pb.releaseGlobally()


def test_decode_range_takes_a_tuple_or_an_object():
    from types import SimpleNamespace
    assert injector.decode_range((5, 3)) == (5, 3)
    assert injector.decode_range(SimpleNamespace(location=2, length=4)) == (2, 4)


def test_decode_range_reads_a_real_ax_value():
    ax = pytest.importorskip("ApplicationServices")
    cf = pytest.importorskip("CoreFoundation")
    value = ax.AXValueCreate(ax.kAXValueCFRangeType, cf.CFRange(5, 3))
    ok, r = ax.AXValueGetValue(value, ax.kAXValueCFRangeType, None)
    assert ok and injector.decode_range(r) == (5, 3)


def test_a_field_read_that_hangs_gives_up_in_bounded_time_and_never_piles_up(monkeypatch):
    import threading
    import time

    release, started = threading.Event(), []

    def hung():
        started.append(1)
        release.wait(5)
        return ("a", "b", "c")

    monkeypatch.setattr(injector, "_read_field_state", hung)
    monkeypatch.setattr(injector, "AX_DEADLINE_S", 0.1)
    t0 = time.monotonic()
    assert injector.field_state() is None and time.monotonic() - t0 < 1.0
    t0 = time.monotonic()
    assert injector.field_state() is None and time.monotonic() - t0 < 0.05     # no second wait
    assert started == [1]                                                      # and no second thread
    release.set()
    injector._ax_stuck["field_state"].join(2)
    monkeypatch.setattr(injector, "_read_field_state", lambda: ("x", "y", ""))
    assert injector.field_state() == ("x", "y", "")                           # reads work again


def test_a_field_read_that_raises_is_none_and_a_selection_that_hangs_is_false(monkeypatch):
    import threading

    monkeypatch.setattr(injector, "_read_field_state", lambda: 1 / 0)
    assert injector.field_state() is None
    release = threading.Event()
    monkeypatch.setattr(injector, "_select_range", lambda l, n: release.wait(5) or True)
    monkeypatch.setattr(injector, "AX_DEADLINE_S", 0.1)
    assert injector.select_range(0, 3) is False
    release.set()
    injector._ax_stuck["select_range"].join(2)


def test_a_second_read_during_an_ordinary_slow_read_waits_instead_of_answering_none(monkeypatch):
    import threading
    import time

    calls, answers = [], iter(["A-read", "B-read"])

    def slow():
        calls.append(1)
        time.sleep(0.2)
        return next(answers), "", ""

    monkeypatch.setattr(injector, "_read_field_state", slow)
    monkeypatch.setattr(injector, "AX_DEADLINE_S", 2.0)
    got = {}
    first = threading.Thread(target=lambda: got.update(a=injector.field_state()))
    first.start()
    time.sleep(0.05)                       # the first read is under way, nothing is hung
    got["b"] = injector.field_state()
    first.join(3)
    assert got["a"] == ("A-read", "", "") and got["b"] == ("B-read", "", "")
    assert calls == [1, 1]                 # each caller got a real read, one after the other


def test_a_second_selection_runs_its_own_range_after_the_first(monkeypatch):
    import threading
    import time

    seen = []

    def select(location, length):
        seen.append((location, length))
        time.sleep(0.15)
        return True

    monkeypatch.setattr(injector, "_select_range", select)
    monkeypatch.setattr(injector, "AX_DEADLINE_S", 2.0)
    got = {}
    first = threading.Thread(target=lambda: got.update(a=injector.select_range(0, 3)))
    first.start()
    time.sleep(0.05)
    got["b"] = injector.select_range(5, 2)
    first.join(3)
    assert got == {"a": True, "b": True} and seen == [(0, 3), (5, 2)]


class _NoTimer:
    """threading.Timer that never fires on its own: a test calls .fire()."""
    made: list = []

    def __init__(self, seconds, fn):
        self.fn = fn
        _NoTimer.made.append(self)

    def start(self):
        pass

    def fire(self):
        self.fn()


def test_the_expiry_timer_clears_the_secret_it_wrote(pasteboard, monkeypatch):
    pb, _ = pasteboard
    monkeypatch.setattr(injector, "_expiring_count", None)
    monkeypatch.setattr(injector.threading, "Timer", _NoTimer)
    injector.copy_with_expiry("the secret", seconds=30)
    _NoTimer.made[-1].fire()
    assert pb.stringForType_(NSPasteboardTypeString) is None and injector._expiring_count is None


def test_a_cmd_c_read_does_not_restore_a_secret_meant_to_expire(pasteboard, monkeypatch):
    pb, _ = pasteboard
    monkeypatch.setattr(injector, "_expiring_count", None)
    monkeypatch.setattr(injector.threading, "Timer", _NoTimer)
    injector.copy_with_expiry("the secret", seconds=30)

    def fake_copy(keycode):          # the app answers Cmd-C with its selection
        pb.clearContents()
        pb.setString_forType_("selected words", NSPasteboardTypeString)

    monkeypatch.setattr(injector, "_post_command", fake_copy)
    assert injector.copy_selection(wait_s=0.2) == "selected words"
    assert pb.stringForType_(NSPasteboardTypeString) is None


def test_a_password_dictation_is_never_pasted_even_after_focus_left_the_field(pasteboard, monkeypatch):
    """Spoken into a password field, then Tab to the username while it was transcribed: secure
    input is off by paste time, but the words must still only go to the clipboard."""
    pb, _ = pasteboard
    posted = []
    monkeypatch.setattr(injector, "_post_cmd_v", lambda: posted.append(1))
    monkeypatch.setattr(injector, "secure_input_active", lambda: False)
    monkeypatch.setattr(injector, "_expiring_count", None)
    monkeypatch.setattr(injector.threading, "Timer", _NoTimer)   # no real 30 s timer left behind
    result = injector.inject_checked("hunter two", private=True)
    assert posted == [] and result.pasted is False and result.reason == "secure" and result.copied
    assert pb.stringForType_(NSPasteboardTypeString) == "hunter two"   # for a manual ⌘V, with expiry
    assert injector._expiring_count == pb.changeCount()


def test_a_paste_does_not_restore_a_secret_that_is_meant_to_expire(pasteboard, monkeypatch):
    """A secure-field copy has 30 s on the clipboard. A dictation pasted inside those 30 s used to
    save it and put it back as a new item, so the timer never cleared it."""
    pb, _ = pasteboard
    monkeypatch.setattr(injector, "_expiring_count", None)
    monkeypatch.setattr(injector.threading, "Timer", _NoTimer)
    injector.copy_with_expiry("the secret", seconds=60)
    assert pb.stringForType_(NSPasteboardTypeString) == "the secret"
    monkeypatch.setattr(injector, "_post_cmd_v", lambda: pb.stringForType_(NSPasteboardTypeString))
    result = injector.inject_checked("an ordinary sentence", restore_delay_ms=0)
    assert result.pasted is True
    assert pb.stringForType_(NSPasteboardTypeString) is None             # cleared, not restored


def test_an_ordinary_clipboard_is_still_given_back(pasteboard, monkeypatch):
    pb, marker = pasteboard
    monkeypatch.setattr(injector, "_expiring_count", -1)                  # some old, gone item
    monkeypatch.setattr(injector, "_post_cmd_v", lambda: pb.stringForType_(NSPasteboardTypeString))
    injector.inject_checked("hello", restore_delay_ms=0)
    assert pb.stringForType_(NSPasteboardTypeString) == marker


def test_pasteboard_lock_serialises_paste_and_expiring_copy(pasteboard, monkeypatch):
    """A concurrent copy_with_expiry while inject_checked runs must wait until paste+restore ends
    rather than slipping between _is_expiring and _save_pasteboard and being restored later."""
    import threading
    import time

    pb, _ = pasteboard
    monkeypatch.setattr(injector, "_expiring_count", None)
    monkeypatch.setattr(injector.threading, "Timer", _NoTimer)
    started = threading.Event()
    order = []

    def slow_paste():
        order.append("paste_start")
        started.set()
        time.sleep(0.08)
        pb.stringForType_(NSPasteboardTypeString)
        order.append("paste_read")

    monkeypatch.setattr(injector, "_post_cmd_v", slow_paste)
    t1 = threading.Thread(target=lambda: injector.inject_checked("ordinary", restore_delay_ms=20))
    t1.start()
    assert started.wait(2)
    t2 = threading.Thread(target=lambda: (injector.copy_with_expiry("the secret", seconds=30), order.append("secret_written")))
    t2.start()
    t1.join(3)
    t2.join(3)
    assert order == ["paste_start", "paste_read", "secret_written"]
    assert pb.stringForType_(NSPasteboardTypeString) == "the secret"
    assert injector._expiring_count == pb.changeCount()
    _NoTimer.made[-1].fire()
    assert pb.stringForType_(NSPasteboardTypeString) is None
