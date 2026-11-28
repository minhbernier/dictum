import queue

import Quartz

from dictum.hotkey import HotkeyListener
from dictum.typer import SYNTHETIC_MARK


def key_down_event(mark=None):
    ev = Quartz.CGEventCreateKeyboardEvent(None, 12, True)  # built, never posted
    if mark is not None:
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGEventSourceUserData, mark)
    return ev


def test_synthetic_keydown_is_ignored_while_fn_held():
    q = queue.Queue()
    listener = HotkeyListener(q)
    listener._down = True
    listener._callback(None, Quartz.kCGEventKeyDown, key_down_event(SYNTHETIC_MARK), None)
    assert q.empty()


def test_real_keydown_is_forwarded():
    q = queue.Queue()
    listener = HotkeyListener(q)
    listener._down = True
    listener._callback(None, Quartz.kCGEventKeyDown, key_down_event(), None)
    assert q.get_nowait()[:2] == ("other_key", 12)


def test_last_user_input_tracks_real_keys_and_clicks_not_synthetic():
    q = queue.Queue()
    listener = HotkeyListener(q)
    listener._callback(None, Quartz.kCGEventKeyDown, key_down_event(SYNTHETIC_MARK), None)
    assert listener.last_user_input == 0.0          # our own typing never counts
    listener._callback(None, Quartz.kCGEventKeyDown, key_down_event(), None)
    t_key = listener.last_user_input
    assert t_key > 0 and q.empty()                  # idle: tracked, not forwarded
    click = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (0, 0), 0)
    listener._callback(None, Quartz.kCGEventLeftMouseDown, click, None)
    assert listener.last_user_input >= t_key


def flags_event(keycode, flags):
    ev = Quartz.CGEventCreateKeyboardEvent(None, keycode, True)
    Quartz.CGEventSetType(ev, Quartz.kCGEventFlagsChanged)
    Quartz.CGEventSetFlags(ev, flags)
    return ev


def test_command_key_reports_down_and_up_and_a_combo_is_forwarded():
    q = queue.Queue()
    listener = HotkeyListener(q, command_key="right_option")
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(61, 0x0040), None)
    assert q.get_nowait()[0] == "command_down"
    listener._callback(None, Quartz.kCGEventKeyDown, key_down_event(), None)
    assert q.get_nowait()[:2] == ("other_key", 12)   # right-option typing an accent
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(61, 0), None)
    assert q.get_nowait()[0] == "command_up"


def test_left_option_and_an_unset_command_key_are_ignored():
    q = queue.Queue()
    listener = HotkeyListener(q, command_key="right_option")
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(58, 0x0020), None)
    assert q.empty()
    listener = HotkeyListener(q)
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(61, 0x0040), None)
    assert q.empty()


def test_a_release_missed_while_the_tap_was_off_is_caught_up(monkeypatch):
    """The tap times out while fn is down and fn is let go in the gap: without a resync _down
    stays set, the recording runs on and the next press is swallowed as a repeat."""
    q = queue.Queue()
    listener = HotkeyListener(q)
    listener._down = True
    monkeypatch.setattr(Quartz, "CGEventSourceFlagsState", lambda state: 0)   # nothing held now
    monkeypatch.setattr(Quartz, "CGEventSourceKeyState", lambda state, key: False)
    monkeypatch.setattr(Quartz, "CGEventTapEnable", lambda tap, on: None)
    listener._callback(None, Quartz.kCGEventTapDisabledByTimeout, None, None)
    assert listener._down is False and q.get_nowait()[0] == "key_up"


def test_a_resync_never_invents_a_press(monkeypatch):
    """A press missed in the gap may have been an fn-combo: it must not start a dictation."""
    q = queue.Queue()
    listener = HotkeyListener(q)
    monkeypatch.setattr(Quartz, "CGEventSourceFlagsState", lambda state: listener.flag_mask)
    monkeypatch.setattr(Quartz, "CGEventSourceKeyState", lambda state, key: True)
    listener._callback(None, Quartz.kCGEventTapDisabledByTimeout, None, None)
    assert q.empty() and listener._down is False


def test_a_held_key_is_not_released_when_either_reading_says_down(monkeypatch):
    for flags_say_down, key_says_down in ((True, False), (False, True)):
        q = queue.Queue()
        listener = HotkeyListener(q)
        listener._down = True
        monkeypatch.setattr(Quartz, "CGEventSourceFlagsState",
                            lambda state, d=flags_say_down: listener.flag_mask if d else 0)
        monkeypatch.setattr(Quartz, "CGEventSourceKeyState", lambda state, key, d=key_says_down: d)
        listener._callback(None, Quartz.kCGEventTapDisabledByTimeout, None, None)
        assert q.empty() and listener._down is True
