import numpy as np
import pytest

from dictum.recorder import Recorder


def make_recorder():
    r = Recorder.__new__(Recorder)  # skip device lookup; no stream is ever opened
    import threading
    r._recording = threading.Event()
    r._lock = threading.Lock()
    r._chunks, r._rec_id, r._n = [], 0, 0
    r._resting, r._watch = False, None
    return r


def test_available_and_peek_offsets():
    r = make_recorder()
    r.start()
    rid = r.rec_id
    r._append(np.arange(10, dtype=np.float32))
    r._append(np.arange(10, 25, dtype=np.float32))
    assert r.available(rid) == 25
    np.testing.assert_array_equal(r.peek(rid, 0), np.arange(25))
    np.testing.assert_array_equal(r.peek(rid, 20), np.arange(20, 25))
    assert r.available(rid) == 25  # non-destructive


def test_stale_rec_id_is_empty():
    r = make_recorder()
    r.start()
    old = r.rec_id
    r._append(np.ones(5, dtype=np.float32))
    r.start()
    assert r.rec_id == old + 1
    assert r.available(old) == 0 and len(r.peek(old, 0)) == 0
    assert r.available(r.rec_id) == 0


def test_stop_without_trim_is_raw_concat_and_resets():
    r = make_recorder()
    r.start()
    quiet = np.zeros(8000, dtype=np.float32)
    loud = np.full(800, 0.5, dtype=np.float32)
    r._append(quiet)
    r._append(loud)
    r._append(quiet)
    raw = r.stop(trim=False)
    assert len(raw) == 8000 * 2 + 800
    assert r.available(r.rec_id) == 0
    r.start()
    r._append(quiet)
    r._append(loud)
    r._append(quiet)
    assert len(r.stop()) < len(raw)  # trimmed variant still trims


# ---- watchdog: a stream that stops calling back is replaced (2026-11-14: mic dead for 16 h) ----

class FakeStream:
    made = []

    def __init__(self, **kw):
        self.kw, self.started, self.aborted, self.closed = kw, False, False, False
        FakeStream.made.append(self)

    def start(self):
        self.started = True

    def abort(self):
        self.aborted = True

    def close(self):
        self.closed = True

    def stop(self):
        pass


def watched_recorder(monkeypatch, device=3):
    import dictum.recorder as rec
    FakeStream.made = []
    calls = []
    monkeypatch.setattr(rec.sd, "InputStream", FakeStream)
    monkeypatch.setattr(rec.sd, "_terminate", lambda: calls.append("terminate"))
    monkeypatch.setattr(rec.sd, "_initialize", lambda: calls.append("initialize"))
    monkeypatch.setattr(rec, "pick_input_device", lambda pref="auto": device)
    monkeypatch.setattr(rec.threading.Thread, "start", lambda self: None)   # drive check() by hand
    r = Recorder("auto")
    r.open()
    return r, calls


def test_live_stream_is_left_alone(monkeypatch):
    import dictum.recorder as rec
    r, calls = watched_recorder(monkeypatch)
    assert not r.check(now=r._last_cb + rec.STALL_S - 0.1)
    assert len(FakeStream.made) == 1 and calls == []


def test_dead_stream_is_reopened_and_records_again(monkeypatch):
    import dictum.recorder as rec
    r, calls = watched_recorder(monkeypatch)
    first = FakeStream.made[0]
    assert r.check(now=r._last_cb + rec.STALL_S + 1)
    assert first.aborted and first.closed
    assert calls == ["terminate", "initialize"]        # device list refreshed before picking again
    new = FakeStream.made[-1]
    assert new is not first and new.started and r._stream is new
    r.start()
    new.kw["callback"](np.full((160, 1), 0.5, dtype=np.float32), 160, None, None)
    assert r.available(r.rec_id) == 160                # audio flows through the new stream
    assert not r.check()                                # and it counts as alive again


def test_failed_reopen_is_retried(monkeypatch):
    import dictum.recorder as rec
    r, _ = watched_recorder(monkeypatch)

    def boom(**kw):
        raise RuntimeError("no device")

    monkeypatch.setattr(rec.sd, "InputStream", boom)
    assert not r.check(now=r._last_cb + rec.STALL_S + 1)
    assert r._stream is None and r.stalled()            # still wants a stream
    monkeypatch.setattr(rec.sd, "InputStream", FakeStream)
    assert r.check()
    assert r._stream is FakeStream.made[-1]


def test_closed_recorder_is_not_reopened(monkeypatch):
    import dictum.recorder as rec
    r, _ = watched_recorder(monkeypatch)
    r.close()
    assert not r.check(now=r._last_cb + rec.STALL_S + 100)


def test_only_one_reopen_at_a_time(monkeypatch):
    import dictum.recorder as rec
    r, calls = watched_recorder(monkeypatch)
    with r._reopen_lock:                                 # someone else is already reopening or closing
        assert not r.check(now=r._last_cb + rec.STALL_S + 1)
    assert len(FakeStream.made) == 1 and calls == []


def test_user_is_told_when_the_mic_cannot_be_reopened(monkeypatch):
    import dictum.recorder as rec
    r, _ = watched_recorder(monkeypatch)
    told = []
    r.on_problem = told.append

    def boom(**kw):
        raise RuntimeError("no device")

    monkeypatch.setattr(rec.sd, "InputStream", boom)
    for _ in range(12):
        r.check(now=r._last_cb + rec.STALL_S + 1)
    assert len(told) == 1 and "Relaunch" in told[0]      # once, not on every pass


def test_reopen_recovers_after_portaudio_failed_to_restart(monkeypatch):
    """Terminate worked, initialize failed: the next pass must still initialize (terminate now raises)."""
    import dictum.recorder as rec
    r, _ = watched_recorder(monkeypatch)
    state = {"up": True, "init_fails": True}

    def terminate():
        if not state["up"]:
            raise RuntimeError("PortAudio not initialized")
        state["up"] = False

    def initialize():
        if state["init_fails"]:
            raise RuntimeError("CoreAudio busy")
        state["up"] = True

    monkeypatch.setattr(rec.sd, "_terminate", terminate)
    monkeypatch.setattr(rec.sd, "_initialize", initialize)
    assert not r.check(now=r._last_cb + rec.STALL_S + 1)
    state["init_fails"] = False
    assert r.check()
    assert state["up"] and r._stream is FakeStream.made[-1]


def test_watchdog_runs_again_after_close_then_open(monkeypatch):
    import dictum.recorder as rec
    r, _ = watched_recorder(monkeypatch)
    r.close()
    r.open()
    assert r.check(now=r._last_cb + rec.STALL_S + 1)


# ---- the mic rests between dictations, so macOS doesn't show it in use all day ----

class LiveStream(FakeStream):
    """Like PortAudio: start, stop and abort only from the right state, and audio arrives once
    started (unless deliver is off, as for a device that went away while the stream rested)."""
    deliver = True

    def __init__(self, **kw):
        super().__init__(**kw)
        self.running, self.starts, self.aborts, self.stops = False, 0, 0, 0

    def start(self):
        if self.running:
            raise RuntimeError("Stream is not stopped")
        self.running = self.started = True
        self.starts += 1
        if LiveStream.deliver:
            self.kw["callback"](np.zeros((160, 1), dtype=np.float32), 160, None, None)

    def abort(self):
        if not self.running:
            raise RuntimeError("Stream is stopped")
        self.running, self.aborted = False, True
        self.aborts += 1

    def stop(self):
        if not self.running:
            raise RuntimeError("Stream is stopped")
        self.running = False
        self.stops += 1


def live_recorder(monkeypatch, keep_on=False):
    import dictum.recorder as rec
    FakeStream.made = []
    LiveStream.deliver = True
    calls = []
    monkeypatch.setattr(rec.sd, "InputStream", LiveStream)
    monkeypatch.setattr(rec.sd, "_terminate", lambda: calls.append("terminate"))
    monkeypatch.setattr(rec.sd, "_initialize", lambda: calls.append("initialize"))
    monkeypatch.setattr(rec, "pick_input_device", lambda pref="auto": 3)
    monkeypatch.setattr(rec.threading.Thread, "start", lambda self: None)   # drive check() by hand
    monkeypatch.setattr(rec, "WAKE_TIMEOUT_S", 0.05)
    r = Recorder("auto", keep_on=keep_on)
    r.open()
    return r, FakeStream.made[0], calls


def pass_at(r, seconds_from_now):
    """A watchdog pass that long from now, on a stream that kept delivering audio until then."""
    import time
    now = time.monotonic() + seconds_from_now
    if not r._resting:
        r._last_cb = now
    return r.check(now=now)


def test_the_mic_rests_after_a_dictation_and_wakes_on_the_next_press(monkeypatch):
    import dictum.recorder as rec
    r, stream, _ = live_recorder(monkeypatch)
    r.start()
    r.stop()
    pass_at(r, rec.MIC_REST_S - 1)
    assert stream.running                               # a quick next dictation finds it on
    pass_at(r, rec.MIC_REST_S + 1)
    assert not stream.running and r._resting           # macOS stops showing the mic in use
    assert not pass_at(r, 10_000) and len(FakeStream.made) == 1   # resting is not dead
    r.start()
    assert r._wake.is_set()                             # the watchdog thread is woken at once
    assert not r.check()                                # and starts the same stream again
    assert stream.running and stream.starts == 2 and not r._resting
    stream.kw["callback"](np.full((160, 1), 0.5, dtype=np.float32), 160, None, None)
    assert r.available(r.rec_id) >= 160                 # the press records


def test_a_tap_or_fn_combo_rests_the_mic_after_a_few_seconds(monkeypatch):
    import dictum.recorder as rec
    r, stream, _ = live_recorder(monkeypatch)
    pass_at(r, rec.MIC_REST_AFTER_TAP_S + 1)
    assert not stream.running                           # opened at launch and not used
    r.start()
    r.check()
    r.discard()                                         # it was fn+arrow, not a dictation
    pass_at(r, rec.MIC_REST_AFTER_TAP_S - 1)
    assert stream.running
    pass_at(r, rec.MIC_REST_AFTER_TAP_S + 1)
    assert not stream.running


def test_keep_mic_on_never_rests(monkeypatch):
    import dictum.recorder as rec
    r, stream, _ = live_recorder(monkeypatch, keep_on=True)
    r.start()
    r.stop()
    pass_at(r, rec.MIC_REST_S + 100)
    assert stream.running and not r._resting


def test_a_press_while_the_mic_is_going_to_rest_still_records(monkeypatch):
    import dictum.recorder as rec
    r, stream, _ = live_recorder(monkeypatch)
    stop_now = stream.abort

    def abort_then_press():
        stop_now()
        r.start()                                       # fn went down while CoreAudio was stopping

    stream.abort = abort_then_press
    pass_at(r, rec.MIC_REST_AFTER_TAP_S + 1)
    assert stream.running and not r._resting and stream.starts == 2


@pytest.mark.parametrize("how", ["silent", "raises"])
def test_a_mic_that_wont_wake_is_replaced(monkeypatch, how):
    import dictum.recorder as rec
    r, stream, calls = live_recorder(monkeypatch)
    pass_at(r, rec.MIC_REST_AFTER_TAP_S + 1)
    assert r._resting
    if how == "silent":
        LiveStream.deliver = False                      # headphones plugged in while it rested
    else:
        def gone():
            raise RuntimeError("device unavailable")
        stream.start = gone
    r.start()
    assert r.check()                                    # True: it had to reopen
    new = FakeStream.made[-1]
    assert new is not stream and stream.closed and new.running and not r._resting
    assert calls == ["terminate", "initialize"]         # device list refreshed, as for a dead stream


def test_quitting_with_the_mic_resting_closes_it_cleanly(monkeypatch):
    import dictum.recorder as rec
    r, stream, _ = live_recorder(monkeypatch)
    pass_at(r, rec.MIC_REST_AFTER_TAP_S + 1)
    r.close()                                           # stop() on a stopped stream would raise
    assert stream.closed and stream.stops == 0 and r._wake.is_set()


def test_the_watchdog_wakes_at_once_for_a_press(monkeypatch):
    import time
    r, _, _ = live_recorder(monkeypatch)
    passes = []

    def one_pass(now=None):
        passes.append(time.monotonic())
        r._closing.set()

    r.check = one_pass
    r._wake.set()                                       # what start() does when the mic rests
    started = time.monotonic()
    r._watch_loop()
    assert passes and passes[0] - started < 0.5         # not the 2 s idle cadence


def test_one_bad_watchdog_pass_does_not_end_the_thread_that_wakes_the_mic(monkeypatch):
    r, _, _ = live_recorder(monkeypatch)
    passes = []

    def flaky(now=None):
        passes.append(1)
        if len(passes) == 1:
            raise RuntimeError("unexpected")
        r._closing.set()

    r.check = flaky
    r._wake.set()
    r._watch_loop()           # would end at the first exception without the catch
    assert len(passes) == 2


def test_a_press_restarts_a_dead_watchdog_when_the_mic_rests(monkeypatch):
    import dictum.recorder as rec
    r, _, _ = live_recorder(monkeypatch)       # its watchdog thread was never really started
    pass_at(r, rec.MIC_REST_AFTER_TAP_S + 1)
    restarted = []
    r._start_watch = lambda: restarted.append(1)
    r.start()
    assert restarted == [1]


def test_a_wake_that_cannot_reopen_is_retried_and_reported_like_a_dead_mic(monkeypatch):
    import dictum.recorder as rec
    r, _, _ = live_recorder(monkeypatch)
    told = []
    r.on_problem = told.append
    pass_at(r, rec.MIC_REST_AFTER_TAP_S + 1)
    LiveStream.deliver = False

    def boom(**kw):
        raise RuntimeError("no device")

    monkeypatch.setattr(rec.sd, "InputStream", boom)
    r.start()
    assert not r.check()
    assert r._reopen_failures == 1 and not r._resting and r.stalled()   # the next pass retries
    for _ in range(6):
        r.check()
    assert len(told) == 1 and "Relaunch" in told[0]


def test_a_good_wake_clears_earlier_failures(monkeypatch):
    import dictum.recorder as rec
    r, _, _ = live_recorder(monkeypatch)
    pass_at(r, rec.MIC_REST_AFTER_TAP_S + 1)
    r._reopen_failures = 3
    r.start()
    r.check()
    assert r._reopen_failures == 0


# ---- a CoreAudio call that never comes back (2026-11-21: a rest deadlocked, the mic was dead for a day) ----

class FakeTimer:
    """threading.Timer without its thread: fire() is STUCK_S going by while the call is inside CoreAudio."""
    made = []

    def __init__(self, interval, fn, args=()):
        self.interval, self.fn, self.args, self.cancelled, self.daemon = interval, fn, args, False, False
        FakeTimer.made.append(self)

    def start(self):
        pass

    def cancel(self):
        self.cancelled = True

    def fire(self):
        if not self.cancelled:
            self.fn(*self.args)


def stuck_recorder(monkeypatch):
    import dictum.recorder as rec
    r, stream, _ = live_recorder(monkeypatch)
    FakeTimer.made = []
    monkeypatch.setattr(rec.threading, "Timer", FakeTimer)
    told, stuck = [], []
    r.on_problem, r.on_stuck = told.append, stuck.append
    return r, stream, told, stuck


def stuck_inside(stream, name):
    """Make stream.<name> spend STUCK_S inside CoreAudio before it returns."""
    real = getattr(stream, name)

    def call():
        timer = FakeTimer.made[-1]
        import dictum.recorder as rec
        assert timer.interval == rec.STUCK_S and not timer.cancelled
        timer.fire()
        return real()

    setattr(stream, name, call)


def test_a_rest_stuck_in_coreaudio_is_handed_to_the_restart_once(monkeypatch, caplog):
    import dictum.recorder as rec
    r, stream, told, stuck = stuck_recorder(monkeypatch)
    stuck_inside(stream, "abort")
    r.start()
    r.stop()
    with caplog.at_level("WARNING", logger="dictum"):
        pass_at(r, rec.MIC_REST_S + 1)                 # the rest is due: its stop never comes back
    assert stuck == ["resting the mic"] and told == []
    assert "stuck 20 s inside macOS audio while resting the mic" in caplog.text
    assert r.stuck == "" and "came back" in caplog.text   # this one did return in the end: not stuck now


def test_a_wake_stuck_in_coreaudio_is_handed_to_the_restart(monkeypatch):
    import dictum.recorder as rec
    r, stream, told, stuck = stuck_recorder(monkeypatch)
    r.start()
    r.stop()
    pass_at(r, rec.MIC_REST_S + 1)
    assert r._resting and stuck == []
    stuck_inside(stream, "start")
    r.start()                                           # the next press: the watchdog wakes the mic
    r.check()
    assert stuck == ["waking the mic"] and told == []


def test_a_reopen_stuck_in_coreaudio_is_handed_to_the_restart(monkeypatch):
    import dictum.recorder as rec
    r, _, told, stuck = stuck_recorder(monkeypatch)
    monkeypatch.setattr(rec.sd, "_terminate", lambda: FakeTimer.made[-1].fire())
    assert r.check(now=r._last_cb + rec.STALL_S + 1)    # a dead stream is replaced; the reopen sticks a while
    assert stuck == ["reopening the mic"] and told == []


def test_without_a_restart_the_user_is_told_to_restart_dictum(monkeypatch):
    import dictum.recorder as rec
    r, stream, told, _ = stuck_recorder(monkeypatch)
    r.on_stuck = None
    stuck_inside(stream, "abort")
    r.start()
    r.stop()
    pass_at(r, rec.MIC_REST_S + 1)
    assert len(told) == 1 and "stuck" in told[0] and "start it again" in told[0]


def test_a_restart_that_fails_still_tells_the_user(monkeypatch):
    import dictum.recorder as rec
    r, stream, told, _ = stuck_recorder(monkeypatch)

    def broken(what):
        raise RuntimeError("no launcher")

    r.on_stuck = broken
    stuck_inside(stream, "abort")
    r.start()
    r.stop()
    pass_at(r, rec.MIC_REST_S + 1)
    assert len(told) == 1 and "stuck" in told[0]


def test_watchdog_passes_that_touch_no_audio_start_no_timer(monkeypatch):
    r, _, _, _ = stuck_recorder(monkeypatch)
    for seconds in (0.5, 1.0, 1.5, 2.0):                # every 2 s all day: no thread per pass
        pass_at(r, seconds)
    assert FakeTimer.made == []


def test_a_real_timer_catches_a_call_that_really_blocks(monkeypatch):
    """The tests above fire the clock by hand; here a call really blocks and the real timer fires."""
    import threading

    import dictum.recorder as rec
    monkeypatch.setattr(rec, "STUCK_S", 0.05)
    r = Recorder.__new__(Recorder)                      # the class defaults cover everything _deadline uses
    r.on_problem = None
    got, called, release = [], threading.Event(), threading.Event()
    r.on_stuck = lambda what: (got.append(what), called.set())

    def blocked_call():
        with r._deadline("resting the mic"):
            release.wait(5)

    t = threading.Thread(target=blocked_call, daemon=True)
    t.start()
    try:
        assert called.wait(2), "the timer never fired"
    finally:
        release.set()
        t.join(2)
    assert got == ["resting the mic"] and r.stuck == ""


def test_a_stuck_call_is_said_once(monkeypatch):
    import dictum.recorder as rec
    r, _, _, stuck = stuck_recorder(monkeypatch)
    r._stuck(rec.RESTING)
    r._stuck(rec.RESTING)
    r._stuck(rec.WAKING)
    assert stuck == [rec.RESTING]


def test_a_timer_that_fires_just_after_the_call_returned_says_nothing(monkeypatch):
    import dictum.recorder as rec
    r, _, _, stuck = stuck_recorder(monkeypatch)
    with r._deadline(rec.RESTING):
        pass
    timer = FakeTimer.made[-1]
    timer.fn(*timer.args)                                # Timer.run got past its check just before cancel()
    assert stuck == [] and r.stuck == ""


def test_opening_the_mic_at_launch_is_on_the_clock_too(monkeypatch):
    import dictum.recorder as rec
    FakeStream.made = []
    monkeypatch.setattr(rec.sd, "InputStream", LiveStream)
    monkeypatch.setattr(rec, "pick_input_device", lambda pref="auto": 3)
    monkeypatch.setattr(rec.threading.Thread, "start", lambda self: None)
    FakeTimer.made = []
    monkeypatch.setattr(rec.threading, "Timer", FakeTimer)
    stuck = []
    r = Recorder("auto", on_stuck=stuck.append)

    class StuckAtStart(LiveStream):
        def start(self):
            FakeTimer.made[-1].fire()
            super().start()

    monkeypatch.setattr(rec.sd, "InputStream", StuckAtStart)
    r.open()
    assert stuck == [rec.OPENING]


def test_opening_while_macos_may_still_ask_for_the_mic_starts_no_clock(monkeypatch):
    import dictum.recorder as rec
    FakeStream.made = []
    monkeypatch.setattr(rec.sd, "InputStream", LiveStream)
    monkeypatch.setattr(rec, "pick_input_device", lambda pref="auto": 3)
    monkeypatch.setattr(rec.threading.Thread, "start", lambda self: None)
    FakeTimer.made = []
    monkeypatch.setattr(rec.threading, "Timer", FakeTimer)
    Recorder("auto").open(stuck_clock=False)
    assert FakeTimer.made == []


def test_a_reopen_after_a_wake_that_heard_nothing_counts_as_the_wake(monkeypatch):
    import dictum.recorder as rec
    r, _, _, stuck = stuck_recorder(monkeypatch)
    r.start()
    r.stop()
    pass_at(r, rec.MIC_REST_S + 1)
    LiveStream.deliver = False                           # it wakes, but no audio comes: reopened
    monkeypatch.setattr(rec.sd, "_terminate", lambda: FakeTimer.made[-1].fire())
    r.start()
    r.check()
    assert stuck == [rec.WAKING]                         # so the app turns resting off, as for any jammed wake
