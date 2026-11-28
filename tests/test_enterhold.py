import queue
import time

import Quartz

from dictum.enterhold import EnterHold
from dictum.hotkey import HotkeyListener
from dictum.typer import SYNTHETIC_MARK


def key_event(keycode, down=True, flags=0, mark=None):
    ev = Quartz.CGEventCreateKeyboardEvent(None, keycode, down)  # built, never posted
    Quartz.CGEventSetFlags(ev, flags)
    if mark is not None:
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGEventSourceUserData, mark)
    return ev


def make(cap_s=3.0, clock=time.monotonic):
    posted = []
    hold = EnterHold(posted.append, cap_s=cap_s, clock=clock)
    listener = HotkeyListener(queue.Queue())
    listener.enter_hold = hold
    return hold, listener, posted


def down(l, kc, **kw):
    return l._callback(None, Quartz.kCGEventKeyDown, key_event(kc, True, **kw), None)


def up(l, kc, **kw):
    return l._callback(None, Quartz.kCGEventKeyUp, key_event(kc, False, **kw), None)


def test_return_swallowed_only_while_open_and_not_counted_as_input():
    hold, l, posted = make()
    assert down(l, 36) is not None and l.last_user_input > 0   # closed: normal, counts
    l.last_user_input = 0.0
    hold.open(1)
    assert down(l, 36) is None and down(l, 76) is None          # both Return and keypad Enter
    assert l.last_user_input == 0.0 and l.events_q.empty()
    assert up(l, 36) is None                                    # matching keyup eaten
    assert up(l, 12) is not None                                # unrelated keyup untouched
    hold.finish(1)
    assert posted == [36]                                       # one replay, first keycode
    assert down(l, 36) is not None


def test_other_keys_and_modified_return_pass_and_count_as_touch():
    hold, l, posted = make()
    hold.open(1)
    assert down(l, 12) is not None and l.last_user_input > 0
    for flag in (Quartz.kCGEventFlagMaskShift, Quartz.kCGEventFlagMaskCommand,
                 Quartz.kCGEventFlagMaskControl, Quartz.kCGEventFlagMaskAlternate):
        l.last_user_input = 0.0
        assert down(l, 36, flags=flag) is not None and l.last_user_input > 0
    hold.finish(1)
    assert posted == []                                         # nothing was held


def test_synthetic_return_is_never_swallowed():
    hold, l, _ = make()
    hold.open(1)
    assert down(l, 36, mark=SYNTHETIC_MARK) is not None
    hold.finish(1)


def test_keyup_swallowed_even_if_hold_ended_between_down_and_up():
    hold, l, posted = make()
    hold.open(1)
    assert down(l, 36) is None
    hold.finish(1)
    assert up(l, 36) is None and up(l, 36) is not None          # once only


def test_no_return_pressed_means_no_replay():
    hold, _, posted = make()
    hold.open(1)
    hold.finish(1)
    assert posted == [] and not hold.active.is_set()


def test_stale_gen_finish_ignored_but_new_dictation_finish_releases():
    hold, l, posted = make()
    hold.open(2)
    down(l, 36)
    hold.finish(1)                                              # older polish ending
    assert posted == [] and hold.active.is_set()
    hold.finish(reason="new_dictation")
    assert posted == [36]


def test_cap_releases_immediately_and_marks_polish_stale(caplog):
    caplog.set_level("INFO", logger="dictum")
    hold, l, posted = make(cap_s=0.05)
    hold.open(7)
    assert down(l, 36) is None
    time.sleep(0.3)
    assert posted == [36] and hold.sent_early_gen == 7
    assert "polish hold_enter held=" in caplog.text
    hold.finish(7)                                              # late polish end: no 2nd replay
    assert posted == [36]
    assert down(l, 36) is not None                              # window over: passes through


def test_deadline_passed_does_not_swallow():
    t = [100.0]
    hold, l, _ = make(cap_s=3.0, clock=lambda: t[0])
    hold.open(1)
    t[0] = 104.0
    assert down(l, 36) is not None
    hold.finish(1)


def test_tap_disabled_event_still_reenables():
    hold, l, _ = make()
    l._tap = None
    ev = object()
    assert l._callback(None, Quartz.kCGEventTapDisabledByTimeout, ev, None) is ev
    assert l.reenable_count == 1
