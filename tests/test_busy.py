"""The busy file: Dictum says it is mid-dictation, so the window never restarts it over one (D3)."""
import queue
import signal
import threading
import time

import numpy as np
import pytest

from dictum import app, busy
from dictum import controller as controller_mod
from dictum import pipeline as pipeline_mod
from dictum.config import Config
from dictum.controller import ESC_KEYCODE, Controller
from dictum.pipeline import Pipeline
from dictum.state import AppState

LOUD = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 0.5).astype(np.float32)


@pytest.fixture
def busy_file(tmp_path, monkeypatch):
    path = tmp_path / "tmp" / "busy"
    path.parent.mkdir()
    monkeypatch.setenv("DICTUM_BUSY_FILE", str(path))
    return path


def test_the_file_holds_our_pid_while_a_dictation_is_in_progress_and_goes_when_it_ends(busy_file):
    import os

    assert not busy_file.exists()
    token = busy.begin()
    assert busy_file.read_text() == str(os.getpid())
    busy.end(token)
    assert not busy_file.exists()
    busy.end(token)                 # a second way out of the same dictation is harmless
    busy.end(0)


def test_overlapping_dictations_keep_the_file_until_the_last_one_ends(busy_file):
    a, b = busy.begin(), busy.begin()
    busy.end(a)
    assert busy_file.exists()
    busy.end(b)
    assert not busy_file.exists()


def test_with_the_variable_unset_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.delenv("DICTUM_BUSY_FILE", raising=False)
    monkeypatch.chdir(tmp_path)
    busy.end(busy.begin())
    busy.clear()
    assert list(tmp_path.iterdir()) == []


def test_clear_removes_a_file_left_by_an_earlier_run(busy_file):
    busy_file.write_text("99999")
    busy.clear()
    assert not busy_file.exists()


def test_a_folder_that_is_gone_never_hurts_a_dictation(tmp_path, monkeypatch):
    monkeypatch.setenv("DICTUM_BUSY_FILE", str(tmp_path / "gone" / "busy"))
    busy.end(busy.begin())


def test_a_dictation_nobody_ended_stops_holding_the_file_after_a_long_while(busy_file, monkeypatch):
    busy.begin()
    now = time.monotonic()
    monkeypatch.setattr(busy.time, "monotonic", lambda: now + busy.STALE_S + 1)
    busy.end(busy.begin())
    assert not busy_file.exists()


# ---- the key: every way out of a dictation ----

class Rec:
    def start(self, spool=True):
        pass

    def discard(self):
        pass

    def stop(self, trim=True):
        return LOUD


def rig(monkeypatch, text="hello there"):
    state = AppState()
    state.ready = True
    state.sounds_enabled = False

    class Tr:
        def transcribe(self, audio, sample_rate=16000):
            if isinstance(text, Exception):
                raise text
            return text

    class Cl:
        last_tier = "regex"

        def clean(self, text, app_name="unknown", **kw):
            return text

        polish = clean

    p = Pipeline(Tr(), Cl(), state, Config(), recorder=Rec())
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Code")
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: False)
    out = {"pasted": [], "copied": [], "notes": []}
    monkeypatch.setattr(pipeline_mod.injector, "inject_checked",
                    lambda t, **kw: out["pasted"].append(t) or pipeline_mod.injector.PasteResult())
    monkeypatch.setattr(pipeline_mod.injector, "copy_only", lambda t: out["copied"].append(t))
    monkeypatch.setattr(pipeline_mod.injector, "notify", lambda title, msg: out["notes"].append(msg))
    monkeypatch.setattr(Pipeline, "_background", staticmethod(lambda fn, *a: fn(*a)))
    monkeypatch.setattr(controller_mod, "_frontmost_app", lambda: "Code")
    events = queue.Queue()
    ctl = Controller(events, Rec(), p.submit, state, hold_threshold_ms=30, hands_free=True)
    return p, ctl, events, out


def press_and_hold(ctl, events, hold=0.12, extra=()):
    t = time.monotonic()
    for ev in extra:
        threading.Timer(hold / 2, lambda ev=ev: events.put(ev)).start()
    threading.Timer(hold, lambda: events.put(("key_up", time.monotonic()))).start()
    ctl._armed(pressed_at=t)


def test_the_file_exists_from_the_key_going_down_and_not_after_a_short_tap(busy_file, monkeypatch):
    p, ctl, events, _ = rig(monkeypatch)
    seen = []
    monkeypatch.setattr(ctl.recorder, "start", lambda spool=True: seen.append(busy_file.exists()))
    events.put(("key_up", time.monotonic()))
    ctl._armed(pressed_at=time.monotonic())
    assert seen == [True] and not busy_file.exists() and p.jobs_q.empty()


def test_a_key_combo_leaves_no_file(busy_file, monkeypatch):
    p, ctl, events, _ = rig(monkeypatch)
    events.put(("other_key", 123))
    events.put(("key_up", time.monotonic()))
    ctl._armed(pressed_at=time.monotonic())
    assert not busy_file.exists()


def test_escape_leaves_no_file(busy_file, monkeypatch):
    p, ctl, events, _ = rig(monkeypatch)
    press_and_hold(ctl, events, hold=0.3, extra=[("other_key", ESC_KEYCODE)])
    assert not busy_file.exists()


def test_a_released_dictation_holds_the_file_until_it_is_pasted(busy_file, monkeypatch):
    p, ctl, events, out = rig(monkeypatch)
    press_and_hold(ctl, events)
    assert busy_file.exists() and busy.released_in_flight()      # queued, not yet worked on
    p._handle(p.jobs_q.get_nowait())
    assert out["pasted"] == ["hello there"] and not busy_file.exists()
    assert not busy.released_in_flight()


def test_hands_free_holds_the_file_for_the_whole_recording(busy_file, monkeypatch):
    p, ctl, events, out = rig(monkeypatch)
    events.put(("key_up", time.monotonic()))             # first tap
    ctl._armed(pressed_at=time.monotonic())
    assert not busy_file.exists()                       # a tap alone is nothing
    seen = []
    events.put(("key_up", time.monotonic()))             # second tap: hands-free starts
    threading.Timer(0.15, lambda: (seen.append(busy_file.exists()),
                                   events.put(("key_down", time.monotonic())))).start()
    ctl._armed(pressed_at=time.monotonic())
    assert seen == [True] and p.jobs_q.qsize() == 1 and busy_file.exists()
    p._handle(p.jobs_q.get_nowait())
    assert out["pasted"] == ["hello there"] and not busy_file.exists()


def _job(p, **kw):
    p.state.busy_token = busy.begin()
    audio = kw.pop("audio", LOUD)
    p.submit(audio, kw.pop("app", "Code"), p.state.generation())
    return p.jobs_q.get_nowait()


@pytest.mark.parametrize("how", ["too_quiet", "empty", "error", "heard", "copied", "pasted"])
def test_every_way_out_of_a_paste_dictation_removes_the_file(busy_file, monkeypatch, how):
    p, _ctl, _events, out = rig(monkeypatch, text="" if how == "empty" else RuntimeError("boom")
                                if how == "error" else "hello there")
    if how == "heard":
        p.state.raw = True
    job = _job(p, audio=np.zeros(16000, dtype=np.float32) if how == "too_quiet" else LOUD,
               app="Slack" if how == "copied" else "Code")      # focus moved on: copied, not pasted
    assert busy_file.exists()
    p._handle(job)
    assert not busy_file.exists()
    if how == "heard":
        assert out["pasted"] == ["hello there"]
    if how == "copied":
        assert out["copied"] and not out["pasted"]


def test_retry_holds_the_file_until_the_text_is_on_the_clipboard(busy_file, monkeypatch):
    p, _ctl, _events, out = rig(monkeypatch)
    p.retry(LOUD)
    assert busy_file.exists()
    p._handle(p.jobs_q.get_nowait())
    assert out["copied"] and not busy_file.exists()


def test_retry_of_silence_and_a_failing_retry_remove_the_file(busy_file, monkeypatch):
    p, _ctl, _events, _out = rig(monkeypatch, text="")
    p.retry(LOUD)
    p._handle(p.jobs_q.get_nowait())
    assert not busy_file.exists()
    p, _ctl, _events, _out = rig(monkeypatch, text=RuntimeError("boom"))
    p.retry(LOUD)
    p._handle(p.jobs_q.get_nowait())
    assert not busy_file.exists()


def test_recover_holds_the_file_and_removes_it_however_it_ends(busy_file, monkeypatch, tmp_path):
    from dictum.spool import Spool, to_pcm

    p, _ctl, _events, out = rig(monkeypatch)
    p.spool = Spool(tmp_path / "spool", threaded=False)
    p.spool.folder.mkdir(mode=0o700)
    path = p.spool.folder / "rec-1700000000000-1.pcm"
    path.write_bytes(to_pcm([LOUD]))
    assert p.recover(str(path))
    assert busy_file.exists()
    p._handle(p.jobs_q.get_nowait())
    assert out["copied"] and not busy_file.exists()
    p.recover(str(tmp_path / "gone.pcm"))             # the file is gone: nothing to do
    p._handle(p.jobs_q.get_nowait())
    assert not busy_file.exists()


def test_live_typing_holds_the_file_until_the_text_is_final(busy_file, monkeypatch):
    from dictum import live

    p, _ctl, _events, _out = rig(monkeypatch)
    s = live.LiveSession(1, 0, time.monotonic(), "Code")
    s.busy = busy.begin()
    assert busy_file.exists()
    p._dictation_over(s)
    assert not busy_file.exists()


def test_a_live_session_that_escape_cancels_removes_the_file(busy_file, monkeypatch):
    p, ctl, events, _ = rig(monkeypatch)

    class Session:
        busy = 0
        raw = False
        cancelled = False

        def cancel(self):
            self.cancelled = True

    session = Session()

    class Live:
        def enabled(self):
            return True

        def begin(self, gen, rec_id, pressed_at):
            return session

    ctl.live = Live()
    press_and_hold(ctl, events, hold=0.3, extra=[("other_key", ESC_KEYCODE)])
    assert session.cancelled and session.busy and not busy_file.exists()


# ---- startup, exit, SIGTERM ----

def test_the_quit_hooks_remove_the_file(busy_file, monkeypatch):
    monkeypatch.setattr(app, "_QUIT_HOOKS", [])
    monkeypatch.setattr(app.atexit, "register", lambda fn: None)
    monkeypatch.setattr(app.rumps.events, "before_quit", lambda fn: None)
    from PyObjCTools import MachSignals
    monkeypatch.setattr(MachSignals, "signal", lambda n, h: None)
    app.install_quit_handling()
    busy.begin()
    app.run_quit_hooks()
    assert not busy_file.exists()


def test_sigterm_with_nothing_released_quits_at_once(busy_file, monkeypatch):
    monkeypatch.setattr(app, "_QUIT_HOOKS", [])
    quits = []
    monkeypatch.setattr(app.rumps, "quit_application", lambda *a: quits.append(1))
    busy.begin()          # a key still held: nothing released to wait for
    app._on_sigterm(signal.SIGTERM)
    assert quits == [1] and not busy_file.exists()


def _sigterm_rig(monkeypatch):
    monkeypatch.setattr(app, "_QUIT_HOOKS", [])
    monkeypatch.setattr(app, "_sigterm_waiting", "")
    quits = []
    monkeypatch.setattr(app.rumps, "quit_application", lambda *a: quits.append(time.monotonic()))
    from PyObjCTools import AppHelper
    monkeypatch.setattr(AppHelper, "callAfter", lambda fn, *a: fn(*a))
    return quits


def test_sigterm_lets_a_released_dictation_finish_first(busy_file, monkeypatch):
    quits = _sigterm_rig(monkeypatch)
    token = busy.begin(released=True)
    app._on_sigterm(signal.SIGTERM)
    time.sleep(0.2)
    assert quits == []                                # still waiting for the paste
    busy.end(token)
    deadline = time.monotonic() + 2
    while not quits and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(quits) == 1


def test_sigterm_waits_at_most_ten_seconds(busy_file, monkeypatch):
    assert app.SIGTERM_GRACE_S == 10.0
    quits = _sigterm_rig(monkeypatch)
    monkeypatch.setattr(app, "SIGTERM_GRACE_S", 0.3)
    busy.begin(released=True)                         # never ends
    t0 = time.monotonic()
    app._on_sigterm(signal.SIGTERM)
    deadline = t0 + 3
    while not quits and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(quits) == 1 and 0.25 <= quits[0] - t0 < 2.0


# ---- SIGINT: Dictum.app quitting (Cmd-Q, the Dock, logout) and Ctrl-C in a terminal

def _quit_rig(monkeypatch, launcher: int):
    """The SIGTERM rig, plus the quit-only and restart-only hooks DictumApp registers for the
    cleanup model, and who started this Dictum (launcher: Dictum.app's PID, 0 = a terminal)."""
    quits = _sigterm_rig(monkeypatch)
    monkeypatch.setattr(app, "launcher_pid", lambda: launcher)
    calls = []
    app.at_quit(lambda: calls.append("unload"), restart=False)
    app.at_restart(lambda: calls.append("hand over"))
    return quits, calls


def _wait_for(quits, seconds: float = 3.0) -> None:
    deadline = time.monotonic() + seconds
    while not quits and time.monotonic() < deadline:
        time.sleep(0.02)


def test_the_app_quitting_lets_a_released_dictation_be_pasted_then_gives_the_model_back(busy_file, monkeypatch):
    quits, calls = _quit_rig(monkeypatch, launcher=4242)
    token = busy.begin(released=True)        # being transcribed, cleaned or pasted
    app._on_sigint(signal.SIGINT)            # Cmd-Q in the window: Supervisor.stop() sends SIGINT
    time.sleep(0.2)
    assert quits == [] and calls == []       # still waiting for the paste, as a quit by SIGTERM did
    busy.end(token)
    _wait_for(quits)
    assert len(quits) == 1 and calls == ["unload"]       # a real quit: the model is given back


def test_the_app_quitting_waits_at_most_the_grace_and_a_second_sigint_quits_at_once(busy_file, monkeypatch):
    quits, calls = _quit_rig(monkeypatch, launcher=4242)
    monkeypatch.setattr(app, "SIGTERM_GRACE_S", 0.3)
    busy.begin(released=True)                # never ends
    t0 = time.monotonic()
    app._on_sigint(signal.SIGINT)
    _wait_for(quits)
    assert len(quits) == 1 and 0.25 <= quits[0] - t0 < 2.0 and calls == ["unload"]
    monkeypatch.setattr(app, "SIGTERM_GRACE_S", 30.0)
    app.at_quit(lambda: calls.append("unload again"), restart=False)
    quits.clear()
    busy.begin(released=True)                # another one that never ends (the quit cleared the first)
    app._on_sigint(signal.SIGINT)
    assert quits == []
    app._on_sigint(signal.SIGINT)            # asked twice: now
    assert len(quits) == 1 and calls == ["unload", "unload again"]


def test_ctrl_c_in_a_terminal_quits_at_once_even_mid_dictation(busy_file, monkeypatch):
    quits, calls = _quit_rig(monkeypatch, launcher=0)
    busy.begin(released=True)
    app._on_sigint(signal.SIGINT)
    assert len(quits) == 1 and calls == ["unload"] and not busy_file.exists()


def test_the_app_quitting_while_a_restart_waits_is_a_real_quit_after_the_paste(busy_file, monkeypatch):
    quits, calls = _quit_rig(monkeypatch, launcher=4242)
    token = busy.begin(released=True)
    app._on_sigterm(signal.SIGTERM)          # a settings restart, waiting for the paste
    app._on_sigint(signal.SIGINT)            # then the app quits
    time.sleep(0.2)
    assert quits == [] and calls == []       # the paste still comes first
    busy.end(token)
    _wait_for(quits)
    assert len(quits) == 1 and calls == ["unload"]       # not the restart's hand-over


def test_a_sigterm_while_the_app_quitting_waits_quits_at_once_and_still_gives_the_model_back(busy_file, monkeypatch):
    quits, calls = _quit_rig(monkeypatch, launcher=4242)
    busy.begin(released=True)
    app._on_sigint(signal.SIGINT)            # the app quits, waiting for the paste
    app._on_sigterm(signal.SIGTERM)          # then the system ends the session
    assert len(quits) == 1 and calls == ["unload"]


def test_a_restart_with_nothing_released_still_hands_the_model_over(busy_file, monkeypatch):
    quits, calls = _quit_rig(monkeypatch, launcher=4242)
    app._on_sigterm(signal.SIGTERM)
    assert len(quits) == 1 and calls == ["hand over"]
