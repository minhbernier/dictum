"""Raw mode: hold Shift with the dictation key and that one dictation is pasted exactly as heard.
Off by default; when off, nothing here changes any dictation."""
import queue
import threading
import time

import numpy as np
import pytest
import Quartz

import dictum.pipeline as pipeline_mod
from dictum import live, menutext
from dictum.config import Config
from dictum.controller import RAW_NOTE, Controller
from dictum.hotkey import HotkeyListener
from dictum.pipeline import Job
from dictum.state import AppState
from test_controller import FakeRecorder, LiveFakeRecorder
from test_hardening import dictation
from test_hotkey import flags_event, key_down_event

SHIFT = Quartz.kCGEventFlagMaskShift
FN = Quartz.kCGEventFlagMaskSecondaryFn


def drain(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait()[0])
    return out


# ---- hotkey -----------------------------------------------------------------------------

def test_shift_already_down_when_fn_goes_down_sends_raw_mod_after_key_down():
    q = queue.Queue()
    listener = HotkeyListener(q, raw_shift=True)
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(63, FN | SHIFT), None)
    assert drain(q) == ["key_down", "raw_mod"]


@pytest.mark.parametrize("keycode", [56, 60])
def test_shift_pressed_while_fn_is_held_sends_raw_mod(keycode):
    q = queue.Queue()
    listener = HotkeyListener(q, raw_shift=True)
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(63, FN), None)
    assert drain(q) == ["key_down"]
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(keycode, FN | SHIFT), None)
    assert drain(q) == ["raw_mod"]


def test_shift_with_the_key_up_keeps_the_idle_queue_silent():
    q = queue.Queue()
    listener = HotkeyListener(q, raw_shift=True)
    for keycode in (56, 60):
        listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(keycode, SHIFT), None)
    assert q.empty()


def test_releasing_shift_sends_nothing():
    q = queue.Queue()
    listener = HotkeyListener(q, raw_shift=True)
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(63, FN), None)
    drain(q)
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(56, FN), None)   # Shift mask cleared
    assert q.empty()


def test_with_raw_shift_off_shift_never_sends_anything():
    q = queue.Queue()
    listener = HotkeyListener(q)
    assert listener.raw_shift is False
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(63, FN | SHIFT), None)
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(56, FN | SHIFT), None)
    assert drain(q) == ["key_down"]


def test_the_menu_switch_takes_effect_on_a_running_listener():
    q = queue.Queue()
    listener = HotkeyListener(q)
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(63, FN), None)
    drain(q)
    listener.raw_shift = True
    listener._callback(None, Quartz.kCGEventFlagsChanged, flags_event(56, FN | SHIFT), None)
    assert drain(q) == ["raw_mod"]


def test_fn_shift_arrow_is_still_an_ordinary_combo_key():
    q = queue.Queue()
    listener = HotkeyListener(q, raw_shift=True)
    listener._down = True
    listener._callback(None, Quartz.kCGEventKeyDown, key_down_event(), None)
    assert q.get_nowait()[:2] == ("other_key", 12)


# ---- controller -------------------------------------------------------------------------

def make_controller(recorder=None, live=None):
    state = AppState()
    state.ready = True
    state.sounds_enabled = False
    events, jobs, seen = queue.Queue(), [], []

    def on_job(*a):
        seen.append(state.raw)          # what Pipeline.submit would read, on this same thread
        jobs.append(a)

    ctl = Controller(events, recorder or FakeRecorder(), on_job, state, hold_threshold_ms=50,
                     live=live)
    return ctl, events, jobs, seen, state


def hold(ctl, events, *evs, release_after=0.25):
    for delay, ev in evs:
        threading.Timer(delay, lambda e=ev: events.put((e, time.monotonic()))).start()
    threading.Timer(release_after, lambda: events.put(("key_up", time.monotonic()))).start()
    ctl._armed(pressed_at=time.monotonic())


def test_raw_mod_while_armed_marks_the_dictation_and_it_resets_after():
    ctl, events, jobs, seen, state = make_controller()
    events.put(("raw_mod", time.monotonic()))
    hold(ctl, events)
    assert seen == [True] and len(jobs) == 1
    assert state.raw is False and state.status_text == ""
    hold(ctl, events)
    assert seen == [True, False]            # the next dictation is not raw


def test_raw_mod_while_recording_marks_it_and_shows_the_note():
    ctl, events, jobs, seen, state = make_controller()
    notes = []
    state.on_change = lambda: notes.append(state.status_text)
    hold(ctl, events, (0.12, "raw_mod"), release_after=0.3)
    assert seen == [True] and RAW_NOTE in notes
    assert state.status_text == ""          # the header goes back to "Finishing..."


def test_a_short_tap_with_shift_makes_no_job_and_does_not_leak_to_the_next():
    ctl, events, jobs, seen, state = make_controller()
    events.put(("raw_mod", time.monotonic()))
    events.put(("key_up", time.monotonic()))
    ctl._armed(pressed_at=time.monotonic())
    assert jobs == [] and state.raw is False and state.status_text == ""
    hold(ctl, events)
    assert seen == [False]


def test_fn_shift_arrow_discards_and_the_next_dictation_is_not_raw():
    ctl, events, jobs, seen, state = make_controller()
    events.put(("raw_mod", time.monotonic()))
    events.put(("other_key", 123, time.monotonic()))
    events.put(("key_up", time.monotonic()))
    ctl._armed(pressed_at=time.monotonic())
    assert jobs == [] and state.raw is False
    hold(ctl, events)
    assert seen == [False]


def test_esc_still_cancels_a_raw_recording_and_raw_does_not_leak():
    ctl, events, jobs, seen, state = make_controller()
    for delay, ev in ((0.12, ("raw_mod", 0.0)), (0.16, ("other_key", 53, 0.0))):
        threading.Timer(delay, lambda e=ev: events.put(e)).start()
    threading.Timer(0.3, lambda: events.put(("key_up", time.monotonic()))).start()
    ctl._armed(pressed_at=time.monotonic())
    assert jobs == [] and state.raw is False
    hold(ctl, events)
    assert seen == [False]


class OneSessionLive:
    def __init__(self):
        self.session = live.LiveSession(1, 7, 0.0, "Code")

    def enabled(self):
        return True

    def begin(self, gen, rec_id, pressed_at):
        return self.session


def test_live_session_is_born_raw_when_shift_was_down_first():
    fake = OneSessionLive()
    ctl, events, _, _, state = make_controller(LiveFakeRecorder(), fake)
    seen_raw = []
    fake.session.finish = lambda audio, released_at: seen_raw.append(fake.session.raw)
    events.put(("raw_mod", time.monotonic()))
    hold(ctl, events)
    assert seen_raw == [True]


def test_live_raw_mod_during_recording_flags_the_session():
    fake = OneSessionLive()
    ctl, events, _, _, state = make_controller(LiveFakeRecorder(), fake)
    seen_raw = []
    fake.session.finish = lambda audio, released_at: seen_raw.append(fake.session.raw)
    hold(ctl, events, (0.12, "raw_mod"), release_after=0.3)
    assert seen_raw == [True]


def test_a_live_session_with_no_shift_stays_normal():
    fake = OneSessionLive()
    ctl, events, _, _, state = make_controller(LiveFakeRecorder(), fake)
    hold(ctl, events)
    assert fake.session.raw is False


def test_a_normal_live_session_is_not_raw():
    assert live.LiveSession(1, 7, 0.0, "Code").raw is False


# ---- pipeline, paste mode -----------------------------------------------------------------

class NoModel:
    last_tier = "local"

    def clean(self, *a, **k):
        raise AssertionError("raw mode must not ask a cleanup model")

    transform = polish = clean


def raw_job(job):
    return Job(audio=job.audio, app_name=job.app_name, gen=job.gen, raw=True)


def test_a_raw_dictation_is_pasted_as_heard_and_no_model_is_asked(monkeypatch, tmp_path):
    said = "um so new line the Zentriks thing press enter"
    p, job, out = dictation(monkeypatch, tmp_path, "Notes", said=said)
    (tmp_path / "dictionary.txt").write_text("Dictum = zentriks\n")
    p.cleaner = NoModel()
    p._rules = lambda text, found: pytest.fail("snippets must not run on a raw dictation")
    p._process(raw_job(job))
    assert out["pasted"] == ["um so new line the Dictum thing press enter"]


def test_without_raw_the_same_words_go_through_cleanup(monkeypatch, tmp_path):
    p, job, out = dictation(monkeypatch, tmp_path, "Notes", said="um so hello there")
    p._process(job)
    assert out["pasted"] != ["um so hello there"]     # fillers are removed as always


def test_raw_keeps_dictionary_off_pastes_the_pure_transcript(monkeypatch, tmp_path):
    p, job, out = dictation(monkeypatch, tmp_path, "Notes", said="the zentriks thing")
    (tmp_path / "dictionary.txt").write_text("Dictum = zentriks\n")
    p.config.raw_keeps_dictionary = False
    p.cleaner = NoModel()
    p._process(raw_job(job))
    assert out["pasted"] == ["the zentriks thing"]


def test_a_raw_dictation_in_a_terminal_is_flattened(monkeypatch, tmp_path):
    p, job, out = dictation(monkeypatch, tmp_path, "Terminal", said="ls\nrm -rf build")
    p.cleaner = NoModel()
    p._process(raw_job(job))
    assert out["pasted"] == ["ls rm -rf build"]


def test_raw_goes_to_history_as_heard_and_logs_the_raw_tier(monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO", logger="dictum")
    p, job, out = dictation(monkeypatch, tmp_path, "Notes", said="um hello")
    added = []
    p.history = type("H", (), {"add": lambda self, *a: added.append(a[:3])})()
    p._background = lambda fn, *a: fn(*a)
    p.cleaner = NoModel()
    p._process(raw_job(job))
    assert added == [("Notes", "um hello", "um hello")]
    assert "(raw)" in caplog.text and "um hello" not in caplog.text       # no dictated text in logs
    assert p.state.status_text == ""                                    # not "pasted raw (cleanup unavailable)"


def test_a_raw_dictation_into_a_password_field_is_never_kept(monkeypatch, tmp_path):
    p, job, out = dictation(monkeypatch, tmp_path, "Safari", said="hunter2 is my password")
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: True)
    added = []
    p.history = type("H", (), {"add": lambda self, *a: added.append(a)})()
    p._background = lambda fn, *a: fn(*a)
    p.cleaner = NoModel()
    p._process(raw_job(job))
    assert added == []


def test_submit_reads_the_flag_and_a_normal_submit_is_not_raw():
    state = AppState()
    p = pipeline_mod.Pipeline(None, NoModel(), state, Config())
    audio = np.zeros(8, dtype=np.float32)
    state.raw = True
    p.submit(audio, "Notes", 1)
    state.raw = False
    p.submit(audio, "Notes", 2)
    assert [j.raw for j in (p.jobs_q.get_nowait(), p.jobs_q.get_nowait())] == [True, False]


def test_a_dictation_that_starts_raw_never_cleans_while_talking(monkeypatch):
    class Rec(FakeRecorder):
        rec_id = 3

        def recording(self, rid):
            return True

    class Words:
        def transcribe_words(self, *a):
            return []

    for raw, split in ((True, False), (False, True)):
        state = AppState()
        state.ready = True
        state.raw = raw
        p = pipeline_mod.Pipeline(Words(), NoModel(), state, Config(), recorder=Rec())
        p.prewarm = lambda: None
        monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Notes")
        p.begin_paste()
        assert p._paste_session is not None and p._paste_session.split is split


# ---- live mode ----------------------------------------------------------------------------

def live_pipeline(monkeypatch, raw):
    from test_polish_pipeline import make
    p, s, typer = make("fixed", monkeypatch)
    s.raw = raw
    return p, s


def test_live_raw_session_gets_no_fixes_no_rules_no_held_return(monkeypatch):
    p, s = live_pipeline(monkeypatch, True)
    p.enter_hold = type("EH", (), {"open": lambda self, *a, **k: pytest.fail("Return held"),
                                   "finish": lambda self, *a, **k: None, "sent_early_gen": None})()
    assert p._should_polish(s, s.screen) is False
    assert p._chunk_ready(s) is None
    p.snippets.get = lambda: {"zz": "snippet"}
    s.screen = "zz"
    assert p._apply_rules(s, "zz") == "zz"
    p.on_release(s)


def test_live_session_without_raw_is_unchanged(monkeypatch):
    p, s = live_pipeline(monkeypatch, False)
    assert p._should_polish(s, s.screen) is True


# ---- config / stats / menu ---------------------------------------------------------------

def test_raw_config_defaults_and_roundtrip(tmp_path, monkeypatch):
    from dictum import config as config_mod
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    cfg = Config.load()
    assert cfg.raw_shift is False and cfg.raw_keeps_dictionary is True
    cfg.raw_shift, cfg.raw_keeps_dictionary = True, False
    cfg.save()
    again = Config.load()
    assert again.raw_shift is True and again.raw_keeps_dictionary is False


def test_stats_counts_the_raw_tier():
    from dictum import stats
    assert stats.TIER_LABELS["raw"] == "pasted as heard"


def test_menu_has_the_switch_and_the_status_note():
    assert any(r and r[0] == "raw_shift" for r in menutext.KEYS) and ("keys", "Keys") in menutext.SETTINGS
    # "As heard", as the switch says: "Raw" is the cleanup level, which still runs the rules
    assert menutext.header("recording", RAW_NOTE).startswith("As heard")
