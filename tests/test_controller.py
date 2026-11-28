import queue
import threading
import time

import numpy as np

from dictum.controller import Controller
from dictum.state import AppState


class FakeRecorder:
    def start(self, spool=True):
        self.__dict__.setdefault("starts", []).append(spool)

    def discard(self): ...

    def stop(self):
        return np.zeros(16000, dtype=np.float32)


def make_controller():
    state = AppState()
    state.ready = True
    state.sounds_enabled = False
    events = queue.Queue()
    jobs, presses = [], []
    ctl = Controller(events, FakeRecorder(), lambda *a: jobs.append(a), state,
                     hold_threshold_ms=50, on_record_start=lambda: presses.append(1))
    return ctl, events, jobs, presses


def test_hold_prewarms_once_then_commits():
    ctl, events, jobs, presses = make_controller()
    threading.Timer(0.15, lambda: events.put(("key_up", time.monotonic()))).start()
    ctl._armed(pressed_at=time.monotonic())
    assert presses == [1]
    assert len(jobs) == 1
    assert ctl.recorder.starts == [True]          # a dictation is spooled (the command key is not)


def test_short_tap_does_not_prewarm():
    ctl, events, jobs, presses = make_controller()
    events.put(("key_up", time.monotonic()))
    ctl._armed(pressed_at=time.monotonic())
    assert presses == []
    assert jobs == []


def test_failing_record_start_hook_still_commits():
    ctl, events, jobs, _ = make_controller()

    def boom():
        raise RuntimeError("prewarm exploded")

    ctl.on_record_start = boom
    threading.Timer(0.15, lambda: events.put(("key_up", time.monotonic()))).start()
    ctl._armed(pressed_at=time.monotonic())
    assert len(jobs) == 1


# ---- live mode ----

class LiveFakeRecorder(FakeRecorder):
    rec_id = 7

    def __init__(self):
        self.stop_kwargs = []
        self.discarded = 0

    def stop(self, trim=True):
        self.stop_kwargs.append(trim)
        return np.ones(16000, dtype=np.float32)

    def discard(self):
        self.discarded += 1


class FakeSession:
    def __init__(self):
        self.finished_with = None
        self.cancelled = False

    def finish(self, audio, released_at):
        self.finished_with = (audio, released_at)

    def cancel(self):
        self.cancelled = True


class FakeLive:
    def __init__(self, enabled=True, boom=False):
        self._enabled, self.boom = enabled, boom
        self.begun = []
        self.session = FakeSession()

    def enabled(self):
        return self._enabled

    def begin(self, gen, rec_id, pressed_at):
        if self.boom:
            raise RuntimeError("begin exploded")
        self.begun.append((gen, rec_id, pressed_at))
        return self.session


def make_live_controller(live):
    state = AppState()
    state.ready = True
    state.sounds_enabled = False
    events = queue.Queue()
    jobs, presses = [], []
    rec = LiveFakeRecorder()
    ctl = Controller(events, rec, lambda *a: jobs.append(a), state, hold_threshold_ms=50,
                     on_record_start=lambda: presses.append(1), live=live)
    return ctl, events, jobs, presses, rec


def test_live_begin_gets_rec_id_and_skips_prewarm_and_job():
    live = FakeLive()
    ctl, events, jobs, presses, rec = make_live_controller(live)
    threading.Timer(0.15, lambda: events.put(("key_up", 123.0))).start()
    ctl._armed(pressed_at=time.monotonic())
    assert len(live.begun) == 1 and live.begun[0][1] == 7
    assert presses == [] and jobs == []
    audio, released_at = live.session.finished_with
    assert len(audio) == 16000 and released_at == 123.0
    assert rec.stop_kwargs == [False]
    assert ctl.state.phase.value == "processing"


def test_live_esc_cancels_session():
    live = FakeLive()
    ctl, events, jobs, _presses, rec = make_live_controller(live)
    threading.Timer(0.15, lambda: events.put(("other_key", 53, time.monotonic()))).start()
    threading.Timer(0.25, lambda: events.put(("key_up", time.monotonic()))).start()
    ctl._armed(pressed_at=time.monotonic())
    assert live.session.cancelled and live.session.finished_with is None
    assert rec.discarded >= 1 and jobs == []


def test_live_disabled_uses_old_path():
    live = FakeLive(enabled=False)
    ctl, events, jobs, presses, rec = make_live_controller(live)
    threading.Timer(0.15, lambda: events.put(("key_up", time.monotonic()))).start()
    ctl._armed(pressed_at=time.monotonic())
    assert live.begun == [] and presses == [1] and len(jobs) == 1
    assert rec.stop_kwargs == [True] or rec.stop_kwargs == []  # old path calls stop() with defaults


def test_live_begin_failure_falls_back_to_paste():
    live = FakeLive(boom=True)
    ctl, events, jobs, presses, _rec = make_live_controller(live)
    threading.Timer(0.15, lambda: events.put(("key_up", time.monotonic()))).start()
    ctl._armed(pressed_at=time.monotonic())
    assert presses == [1] and len(jobs) == 1


# ---- hands-free ----

def press_tap(ctl, events):
    now = time.monotonic()
    events.put(("key_up", now + 0.01))
    ctl._armed(pressed_at=now)


def test_double_tap_records_until_the_next_tap():
    ctl, events, jobs, _ = make_controller()
    ctl.hands_free = True
    press_tap(ctl, events)
    assert jobs == []
    threading.Timer(0.15, lambda: events.put(("key_down", time.monotonic()))).start()
    t0 = time.monotonic()
    press_tap(ctl, events)
    assert len(jobs) == 1 and time.monotonic() - t0 >= 0.1
    assert ctl.state.status_text == ""


def test_two_slow_taps_and_hands_free_off_do_nothing():
    ctl, events, jobs, _ = make_controller()
    ctl.hands_free = True
    press_tap(ctl, events)
    ctl._last_tap_at -= 1.0
    press_tap(ctl, events)
    assert jobs == []
    ctl, events, jobs, _ = make_controller()
    press_tap(ctl, events)
    press_tap(ctl, events)
    assert jobs == []


def test_esc_cancels_hands_free():
    ctl, events, jobs, _ = make_controller()
    ctl.hands_free = True
    press_tap(ctl, events)
    threading.Timer(0.1, lambda: events.put(("other_key", 53, time.monotonic()))).start()
    press_tap(ctl, events)
    assert jobs == [] and ctl.state.status_text == "cancelled"


def test_mute_wraps_the_recording_and_restores_before_the_job():
    ctl, events, _, _ = make_controller()
    log = []

    class Guard:
        def mute(self):
            log.append("mute")

        def restore(self):
            log.append("restore")

    ctl.audio_guard = Guard()
    ctl.on_job = lambda *a: log.append("job")
    threading.Timer(0.12, lambda: events.put(("key_up", time.monotonic()))).start()
    ctl._armed(pressed_at=time.monotonic())
    assert log[:3] == ["mute", "restore", "job"]


# ---- command key ----

def command_controller():
    ctl, events, _, _ = make_controller()
    got = []
    ctl.on_command = lambda *a: got.append(a)
    return ctl, events, got


def test_holding_the_command_key_sends_the_instruction():
    ctl, events, got = command_controller()
    threading.Timer(0.12, lambda: events.put(("command_up", time.monotonic()))).start()
    ctl._command_armed(pressed_at=time.monotonic())
    assert len(got) == 1 and ctl.state.phase.value != "recording"


def test_a_tap_or_a_typed_accent_on_the_command_key_does_nothing():
    ctl, events, got = command_controller()
    events.put(("command_up", time.monotonic()))
    ctl._command_armed(pressed_at=time.monotonic())
    events.put(("other_key", 14, time.monotonic()))
    events.put(("command_up", time.monotonic()))
    ctl._command_armed(pressed_at=time.monotonic())
    assert got == []


def test_an_accent_typed_with_the_command_key_doesnt_disturb_the_last_dictation():
    ctl, events, _ = command_controller()
    gen = ctl.state.generation()
    events.put(("other_key", 14, time.monotonic()))
    events.put(("command_up", time.monotonic()))
    ctl._command_armed(pressed_at=time.monotonic())
    assert ctl.state.generation() == gen


def test_esc_cancels_the_command():
    ctl, events, got = command_controller()

    def esc():
        events.put(("other_key", 53, time.monotonic()))
        events.put(("command_up", time.monotonic()))

    threading.Timer(0.12, esc).start()
    ctl._command_armed(pressed_at=time.monotonic())
    assert got == [] and ctl.state.status_text == "cancelled"


def test_state_changes_ask_for_a_refresh_at_once_and_only_when_something_changed():
    """The menu bar and the pill follow the state through this hook, not a 10 Hz timer."""
    from dictum.state import AppState, Phase
    state = AppState()
    calls = []
    state.on_change = lambda: calls.append(state.phase)
    state.phase = Phase.IDLE
    state.phase = Phase.IDLE                      # no change: no refresh
    state.status_text = "hands-free: tap to stop"
    state.status_text = "hands-free: tap to stop"
    state.polish_started()
    state.polish_finished()
    assert calls == [Phase.IDLE] * 4


def test_a_failing_refresh_hook_never_breaks_the_thread_that_changed_state():
    from dictum.state import AppState, Phase
    state = AppState()

    def broken():
        raise RuntimeError("no menu yet")

    state.on_change = broken
    state.phase = Phase.RECORDING                 # must not raise into the controller thread
    assert state.phase is Phase.RECORDING


def test_the_command_key_recording_is_not_spooled_but_a_dictation_is():
    ctl, events, got = command_controller()
    threading.Timer(0.12, lambda: events.put(("command_up", time.monotonic()))).start()
    ctl._command_armed(pressed_at=time.monotonic())
    assert ctl.recorder.starts == [False]


def test_an_error_in_a_dictation_leaves_the_hotkey_working(monkeypatch):
    """One unexpected error used to end the controller thread: the key did nothing until a restart."""
    import dictum.injector as injector
    monkeypatch.setattr(injector, "notify", lambda *a: None)
    ctl, events, jobs, presses = make_controller()

    class Boom(FakeRecorder):
        fail = True

        def start(self, spool=True):
            if Boom.fail:
                Boom.fail = False
                raise RuntimeError("audio unit went away")
            super().start(spool)

    ctl.recorder = Boom()
    t = threading.Thread(target=ctl.run, daemon=True)
    t.start()
    events.put(("key_down", time.monotonic()))           # fails
    time.sleep(0.2)
    assert t.is_alive() and ctl.state.busy_token == 0
    events.put(("key_down", time.monotonic()))           # the next press records
    time.sleep(0.15)
    events.put(("key_up", time.monotonic()))
    time.sleep(0.2)
    ctl.running = False
    t.join(2)
    assert len(jobs) == 1
