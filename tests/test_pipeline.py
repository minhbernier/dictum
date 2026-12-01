import time

import numpy as np
import pytest

from dictum import pipeline as pipeline_mod
from dictum.config import Config
from dictum.pipeline import KEEP_WARM_INTERVAL_S, Pipeline
from dictum.state import AppState


class FakeTranscriber:
    def __init__(self, text="hello there"):
        self.text = text
        self.calls: list[str] = []

    def load(self):
        self.calls.append("load")

    def touch(self):
        self.calls.append("touch")

    def transcribe(self, audio, sample_rate=16000):
        self.calls.append("transcribe")
        return self.text


class FakeCleaner:
    last_tier = "regex"

    def clean(self, text, app_name="unknown", **_kw):
        return text


def make_pipeline(keep_warm_minutes=10.0):
    state = AppState()
    state.ready = True
    cfg = Config(keep_warm_minutes=keep_warm_minutes)
    tr = FakeTranscriber()
    return Pipeline(tr, FakeCleaner(), state, cfg), tr


def drain(p):
    items = []
    while not p.jobs_q.empty():
        items.append(p.jobs_q.get_nowait())
    return items


def test_prewarm_queues_one_touch_when_cold():
    p, _ = make_pipeline()
    p._last_touch = -1e9
    p.prewarm()
    p.prewarm()  # second press while the first warm is still pending: no pile-up
    assert drain(p) == [pipeline_mod._WARM]


def test_prewarm_skipped_when_model_recently_used(monkeypatch):
    p, _ = make_pipeline()
    monkeypatch.setattr(pipeline_mod.time, "monotonic", lambda: 1000.0)
    p._last_touch = 1000.0 - 5
    p.prewarm()
    assert drain(p) == []


def test_prewarm_skipped_before_model_ready():
    p, _ = make_pipeline()
    p.state.ready = False
    p.prewarm()
    assert drain(p) == []


def test_worker_handles_warm_sentinel_and_clears_pending():
    p, tr = make_pipeline()
    p._last_touch = -1e9
    p.prewarm()
    p._handle(p.jobs_q.get_nowait())
    assert tr.calls == ["touch"]
    assert not p._warm_pending.is_set()
    p.prewarm()  # cleared, but now hot → still no new warm
    assert drain(p) == []


def test_keep_warm_window(monkeypatch):
    p, _ = make_pipeline(keep_warm_minutes=10)
    p._last_use = 1000.0
    p._last_touch = 1000.0
    # inside the window: wake up when the next touch is due
    assert p._next_timeout(1000.0) == pytest.approx(KEEP_WARM_INTERVAL_S)
    assert p._next_timeout(1000.0 + KEEP_WARM_INTERVAL_S + 1) == pytest.approx(0.0, abs=0.2)
    # past the window: block until the next job
    assert p._next_timeout(1000.0 + 10 * 60 + 1) is None


def test_keep_warm_disabled():
    p, _ = make_pipeline(keep_warm_minutes=0)
    p._last_use = 1000.0
    p._last_touch = 1000.0
    assert p._next_timeout(1001.0) is None


def test_never_used_means_no_keep_warm():
    p, _ = make_pipeline()
    assert p._next_timeout(5.0) is None


def test_model_load_opens_keep_warm_window():
    p, tr = make_pipeline()
    p.jobs_q.put(None)  # stop the worker right after load
    p._run()
    assert tr.calls == ["load"]
    assert p._last_use is not None
    assert p._next_timeout(p._last_use) == pytest.approx(KEEP_WARM_INTERVAL_S)


def test_job_marks_model_used_and_logs_total_and_the_landing_time(monkeypatch, caplog):
    p, tr = make_pipeline()
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Code")
    pasted, seen = [], []

    def fake(text, **kw):
        pasted.append(text)
        seen.append(kw)
        return pipeline_mod.injector.PasteResult(landed_in_s=0.83)

    monkeypatch.setattr(pipeline_mod.injector, "inject_checked", fake)
    loud = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 0.5).astype(np.float32)
    p.submit(loud, "Code", p.state.generation())
    caplog.set_level("INFO", logger="dictum")
    p._handle(p.jobs_q.get_nowait())
    assert pasted == ["hello there"]
    assert tr.calls == ["transcribe"]
    assert p._last_use > 0 and p._last_touch > 0
    assert "total=" in caplog.text
    assert seen[0]["since"] <= time.monotonic()      # measured from the key release, not the inject call
    assert "landed=0.83s" in caplog.text


def test_prewarm_skipped_while_worker_busy():
    p, _ = make_pipeline()
    p._last_touch = -1e9
    p.state.worker_busy = True
    p.prewarm()
    assert drain(p) == []


def test_dropped_job_does_not_count_as_touch():
    p, tr = make_pipeline()
    p._last_touch = 0.0
    p.submit(np.zeros(16000, dtype=np.float32), "Code", p.state.generation())  # too quiet
    p._handle(p.jobs_q.get_nowait())
    assert tr.calls == []
    assert p._last_touch == 0.0
    assert p._last_use is not None


# ---- live mode ----

def test_live_enabled_requires_method_typer_recorder_and_words():
    from dictum.state import Phase  # noqa: F401
    p, tr = make_pipeline()
    p.config.injection_method = "live"
    assert not p.live_enabled()  # no typer/recorder
    p.typer, p.recorder = object(), object()
    assert not p.live_enabled()  # transcriber lacks transcribe_words
    tr.transcribe_words = lambda *a, **k: []
    assert p.live_enabled()
    p.config.injection_method = "paste"
    assert not p.live_enabled()


def test_begin_live_queues_session(monkeypatch):
    p, _ = make_pipeline()
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Code")
    s = p.begin_live(3, 9, 1.5)
    assert drain(p) == [s]
    assert (s.gen, s.rec_id, s.pressed_at, s.app_name) == (3, 9, 1.5, "Code")


def test_handle_live_session_runs_and_leaves_phase_alone(monkeypatch):
    from dictum.state import Phase
    p, _ = make_pipeline()
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Code")
    calls = []
    monkeypatch.setattr(pipeline_mod.live, "run_session", lambda s, **kw: calls.append((s, kw)))
    p.state.phase = Phase.PROCESSING
    s = p.begin_live(p.state.generation(), 1, 0.0)
    p._handle(p.jobs_q.get_nowait())
    assert calls[0][0] is s and not p.state.worker_busy
    assert p.state.phase == Phase.PROCESSING  # typer end callback owns it
    p._live_done(s)
    assert p.state.phase == Phase.IDLE


def test_live_done_logs_without_text(monkeypatch, caplog):
    p, _ = make_pipeline()
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Code")
    s = p.begin_live(p.state.generation(), 1, 10.0)
    s.first_char_at, s.last_char_at, s.released_at = 11.0, 12.5, 12.0
    s.commit_lags, s.chars, s.passes, s.audio_s = [0.9, 1.1, 1.0], 5, 4, 2.0
    s.full_text.append("secret words")
    caplog.set_level("INFO", logger="dictum")
    p._live_done(s)
    assert "live app=Code" in caplog.text and "first_word=1.00s" in caplog.text
    assert "commit_lag_p50=1.00s" in caplog.text and "total=0.50s" in caplog.text
    assert "secret" not in caplog.text
    assert " chars=5 words=2 diverted=" in caplog.text            # a count the menu stats line reads


def test_live_done_logs_no_word_count_for_a_password_field(monkeypatch, caplog):
    p, _ = make_pipeline()
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Safari")
    s = p.begin_live(p.state.generation(), 1, 10.0)
    s.first_char_at, s.last_char_at, s.released_at = None, None, 12.0
    s.diverted, s.audio_s = "secure", 2.0
    s.full_text.append("correct horse battery staple")
    caplog.set_level("INFO", logger="dictum")
    p._live_done(s)
    assert " chars=0 words=0 diverted=secure" in caplog.text
    assert "horse" not in caplog.text


def test_live_done_stale_generation_does_not_reset_phase(monkeypatch):
    from dictum.state import Phase
    p, _ = make_pipeline()
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Code")
    s = p.begin_live(p.state.generation(), 1, 0.0)
    p.state.bump_generation()
    p.state.phase = Phase.RECORDING
    p._live_done(s)
    assert p.state.phase == Phase.RECORDING


def test_slow_keep_warm_touches_back_off_and_a_fast_one_resets(monkeypatch):
    """A slow touch means a busy GPU, not a swapped-out model: touching every 30 s then only
    blocks the worker in front of the next dictation."""
    p, tr = make_pipeline(keep_warm_minutes=10)
    p._last_use = 0.0
    now = [0.0]
    monkeypatch.setattr(pipeline_mod.time, "monotonic", lambda: now[0])
    tr.touch = lambda: now.__setitem__(0, now[0] + 2.0)       # each touch takes 2 s
    p._touch("keep-warm")
    assert p._next_timeout(now[0]) == pytest.approx(2 * KEEP_WARM_INTERVAL_S)
    for _ in range(6):
        p._touch("keep-warm")
    assert p._next_timeout(now[0]) == pytest.approx(pipeline_mod.KEEP_WARM_MAX_BACKOFF * KEEP_WARM_INTERVAL_S)
    tr.touch = lambda: now.__setitem__(0, now[0] + 0.05)      # the GPU is free again
    p._touch("keep-warm")
    assert p._next_timeout(now[0]) == pytest.approx(KEEP_WARM_INTERVAL_S)


def test_a_pasted_dictation_is_kept_in_history_with_its_audio_but_not_from_a_password_field(monkeypatch):
    p, _ = make_pipeline()
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Code")
    monkeypatch.setattr(pipeline_mod.injector, "inject_checked",
                    lambda text, **kw: pipeline_mod.injector.PasteResult())
    monkeypatch.setattr(Pipeline, "_background", staticmethod(lambda fn, *a: fn(*a)))
    kept = []
    p.history = type("H", (), {"add": lambda self, app, raw, final, audio: kept.append((app, raw, final, len(audio)))})()
    loud = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 0.5).astype(np.float32)
    secure = [False]
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: secure[0])
    p.submit(loud, "Code", p.state.generation())
    p._handle(p.jobs_q.get_nowait())
    assert kept == [("Code", "hello there", "hello there", 16000)]
    secure[0] = True
    p.submit(loud, "Code", p.state.generation())
    p._handle(p.jobs_q.get_nowait())
    assert len(kept) == 1


def paste_run(monkeypatch, p, raw_app="Slack", secure=False):
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: raw_app)
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: secure)
    pasted = []
    monkeypatch.setattr(pipeline_mod.injector, "inject_checked",
                    lambda text, **kw: pasted.append(text) or pipeline_mod.injector.PasteResult())
    loud = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 0.5).astype(np.float32)
    p.submit(loud, raw_app, p.state.generation())
    p._handle(p.jobs_q.get_nowait())
    return pasted


class HintedCleaner(FakeCleaner):
    def __init__(self):
        self.seen = []

    def clean(self, text, app_name="unknown", context="", hints=""):
        self.seen.append({"context": context, "hints": hints})
        return text


class PrivacyCleaner(FakeCleaner):
    def __init__(self):
        self.private = []

    def clean(self, text, app_name="unknown", context="", hints="", private=False):
        self.private.append(private)
        return text


def test_a_dictation_into_a_password_field_is_cleaned_privately(monkeypatch):
    long = "so this is a long enough dictation that it would normally go to the model for cleanup"
    for secure in (True, False):
        p, tr = make_pipeline()
        tr.text = long
        p.cleaner = PrivacyCleaner()
        paste_run(monkeypatch, p, secure=secure)
        assert p.cleaner.private == [secure]


def test_paste_mode_gives_cleanup_the_app_style_and_the_text_before_the_cursor(monkeypatch):
    from dictum.focus import Focus

    p, _ = make_pipeline()
    p.cleaner = HintedCleaner()
    p.config.style_work = "formal"
    p.capture_focus = lambda read_screen=True: Focus(app="Slack", before="Earlier sentence.")
    monkeypatch.setattr(pipeline_mod.threading, "Thread", lambda target, args=(), **kw: type(
        "T", (), {"start": lambda self: target(*args)})())      # the focus read finishes at once
    p.begin_paste()
    drain(p)                                 # the prewarm touch it queued
    paste_run(monkeypatch, p)
    assert p.cleaner.seen == [{"context": "Earlier sentence.", "hints": "Style: formal. Full capitals and punctuation."}]


def test_paste_mode_still_works_when_the_focus_read_never_finished(monkeypatch):
    p, _ = make_pipeline()
    p.cleaner = HintedCleaner()
    p.capture_focus = lambda read_screen=True: (_ for _ in ()).throw(RuntimeError("no window"))
    monkeypatch.setattr(pipeline_mod.threading, "Thread", lambda target, args=(), **kw: type(
        "T", (), {"start": lambda self: target(*args)})())
    p.begin_paste()
    drain(p)                                 # the prewarm touch it queued
    assert paste_run(monkeypatch, p) == ["hello there"]
    assert p.cleaner.seen == [{"context": "", "hints": ""}]


def test_paste_mode_tags_project_files(monkeypatch, tmp_path):
    from dictum.focus import Focus

    p, tr = make_pipeline()
    tr.text = "open pipeline dot py please"
    monkeypatch.setattr(p.project_files, "index", lambda project: {"pipeline.py": "src/dictum/pipeline.py"})
    p._focus_box = {"focus": Focus(app="Code", project=tmp_path)}
    assert paste_run(monkeypatch, p, raw_app="Code") == ["open @src/dictum/pipeline.py please"]


def test_paste_mode_watches_for_hand_corrections_unless_the_text_was_sent_or_is_secret(monkeypatch):
    p, tr = make_pipeline()
    started = []
    p.edit_watcher = type("W", (), {"start": lambda self, text, app, gen: started.append(text)})()
    paste_run(monkeypatch, p)
    assert started == ["hello there"]
    paste_run(monkeypatch, p, secure=True)
    assert started == ["hello there"]
    tr.text = "ship it press enter"
    p.typer = type("Ty", (), {"post_key_queued": lambda self, keycode, guard=None: None})()
    paste_run(monkeypatch, p)
    assert started == ["hello there"]


def test_focus_read_in_one_app_is_not_used_for_a_paste_into_another(monkeypatch, tmp_path):
    from dictum.focus import Focus

    p, tr = make_pipeline()
    p.cleaner = HintedCleaner()
    tr.text = "open pipeline dot py"
    monkeypatch.setattr(p.project_files, "index", lambda project: {"pipeline.py": "src/pipeline.py"})
    p._focus_box = {"focus": Focus(app="Code", before="secret draft", project=tmp_path)}
    assert paste_run(monkeypatch, p, raw_app="Mail") == ["open pipeline dot py"]
    assert p.cleaner.seen == [{"context": "", "hints": ""}]
    assert p._focus_box is None          # and it is never reused by the next dictation


def test_a_real_dictation_restarts_the_keep_warm_cadence(monkeypatch):
    p, _ = make_pipeline()
    p._slow_touches = 5
    paste_run(monkeypatch, p)
    assert p._slow_touches == 0


class CountingCleaner(FakeCleaner):
    def __init__(self):
        self.calls = []

    def clean(self, text, app_name="unknown", context="", hints=""):
        self.calls.append(text)
        return "MODEL: " + text


def test_a_short_clean_dictation_is_pasted_without_waiting_for_a_model(monkeypatch):
    p, tr = make_pipeline()
    p.cleaner = CountingCleaner()
    monkeypatch.setattr(pipeline_mod, "spelled_right", lambda w: True)
    tr.text = "Um, commit the the change."
    assert paste_run(monkeypatch, p) == ["Commit the change."] and p.cleaner.calls == []
    assert p.cleaner.last_tier == "rules"
    tr.text = "Send it Tuesday, no wait, Wednesday."              # something for a model to fix
    assert paste_run(monkeypatch, p) == ["MODEL: Send it Tuesday, no wait, Wednesday."]
    p.config.skip_model_max_words = 0                             # switched off: always ask
    tr.text = "Commit the change."
    assert paste_run(monkeypatch, p) == ["MODEL: Commit the change."]


def test_spoken_line_breaks_are_applied_after_cleanup_and_never_end_the_text(monkeypatch):
    p, tr = make_pipeline()
    monkeypatch.setattr(pipeline_mod, "spelled_right", lambda w: True)
    tr.text = "First point. New line. Second point. New line."
    assert paste_run(monkeypatch, p, raw_app="Notes") == ["First point.\nSecond point."]


def test_a_dictation_that_continues_a_sentence_is_fitted_to_it(monkeypatch):
    from dictum.focus import Focus

    p, tr = make_pipeline()
    monkeypatch.setattr(pipeline_mod, "spelled_right", lambda w: True)
    tr.text = "And then we ship."
    p._focus_box = {"focus": Focus(app="Notes", before="We test it")}
    assert paste_run(monkeypatch, p, raw_app="Notes") == [" and then we ship."]


# ---- spoken formatting (src/dictum/spoken.py): off by default, each rule behind its own switch

LAUNCH = "send two thousand four hundred fifty dollars on november twenty first at three p m"


class SeenCleaner(FakeCleaner):
    def __init__(self):
        self.seen = []

    def clean(self, text, app_name="unknown", **kw):
        self.seen.append(text)
        self.kw = kw
        return text


def test_formatting_rules_off_change_nothing_and_the_cleaner_sees_the_spelled_out_text(monkeypatch):
    p, tr = make_pipeline()
    tr.text = LAUNCH
    p.cleaner = SeenCleaner()
    p.config.format_symbols = p.config.format_times = False
    assert paste_run(monkeypatch, p) == [LAUNCH]
    assert p.cleaner.seen == [LAUNCH]


def test_formatting_rules_on_rewrite_the_pasted_text_and_the_symbols_reach_the_cleaner(monkeypatch):
    p, tr = make_pipeline()
    tr.text = LAUNCH
    p.cleaner = SeenCleaner()
    p.config.format_symbols = p.config.format_times = p.config.format_dates = True
    assert paste_run(monkeypatch, p) == ["send $2,450 on November 21 at 3 p.m."]
    assert p.cleaner.seen == ["send $2,450 on november twenty first at three p m"]


def test_each_formatting_switch_works_alone_in_the_pipeline(monkeypatch):
    for flag, want in (("format_times", "send two thousand four hundred fifty dollars on november twenty first at 3 p.m."),
                       ("format_dates", "send two thousand four hundred fifty dollars on November 21 at three p m")):
        p, tr = make_pipeline()
        tr.text = LAUNCH
        p.config.format_symbols = p.config.format_times = False
        setattr(p.config, flag, True)
        assert paste_run(monkeypatch, p) == [want]


def test_a_spoken_list_pastes_with_line_breaks_except_in_a_terminal(monkeypatch):
    said = "first, write the spec. second, build it. third, ship it."
    for app, newlines in (("Notes", True), ("Terminal", False)):
        p, tr = make_pipeline()
        tr.text = said
        p.config.format_lists = True
        out, = paste_run(monkeypatch, p, raw_app=app)
        assert ("\n" in out) is newlines, (app, out)
        if newlines:
            assert out == "1. Write the spec.\n2. Build it.\n3. Ship it."


def test_email_layout_only_in_a_mail_app_with_an_empty_message(monkeypatch):
    from dictum.focus import Focus

    said = "Hi Sam, thanks for the update. Best, Alex."
    cases = (("Mail", "", "Hi Sam,\n\nThanks for the update.\n\nBest,\nAlex"),
             ("Mail", "Dear Sam,\n", said), ("Slack", "", said))
    for app, before, want in cases:
        p, tr = make_pipeline()
        tr.text = said
        p.config.format_email_layout = True
        p._focus_for = lambda box, name, app=app, before=before: Focus(app=app, before=before)
        assert paste_run(monkeypatch, p, raw_app=app) == [want]
    p, tr = make_pipeline()
    tr.text = said
    p._focus_for = lambda box, name: Focus(app="Mail")
    assert paste_run(monkeypatch, p, raw_app="Mail") == [said]                  # switch off


def test_technical_words_run_after_the_cleaner_and_before_snippets(monkeypatch):
    p, tr = make_pipeline()
    tr.text = "open main dot py and email john at gmail dot com"
    p.cleaner = SeenCleaner()
    p.config.format_technical = True
    assert paste_run(monkeypatch, p, raw_app="Code") == ["open main.py and email john@gmail.com"]
    assert p.cleaner.seen == [tr.text]                       # the model never sees the converted text


def test_formatting_in_a_password_field_stays_local_and_out_of_history(monkeypatch):
    p, tr = make_pipeline()
    tr.text = "twenty dollars"
    p.cleaner = SeenCleaner()
    p.config.format_symbols = True
    kept = []
    p.history = type("H", (), {"add": lambda self, app, raw, final, audio: kept.append(final)})()
    assert paste_run(monkeypatch, p, secure=True) == ["$20"]
    assert kept == []
    assert p.cleaner.kw.get("private") is True


def test_a_snippet_phrase_spoken_in_words_still_fires_once_the_formatting_rules_rewrite_it(monkeypatch, tmp_path):
    from dictum.textrules import Snippets

    f = tmp_path / "snippets.txt"
    f.write_text("twenty percent discount code = SAVE20\nfive p m slot = BOOK5\nmy rate = RATE\n")
    for said, want in (("Use the twenty percent discount code.", "Use the SAVE20."),
                       ("Meet me at five p m for the five p m slot.", "Meet me at 5 p.m. for the BOOK5."),
                       ("What is my rate today?", "What is RATE today?"),
                       ("Use the 20% discount code.", "Use the SAVE20.")):
        p, tr = make_pipeline()
        p.snippets = Snippets(f)
        tr.text = said
        assert paste_run(monkeypatch, p) == [want]


def test_a_paste_into_a_password_field_logs_no_length_or_word_count(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    for secure, want in ((True, " chars=0 words=0"), (False, " chars=11 words=2")):
        caplog.clear()
        p, _ = make_pipeline()
        paste_run(monkeypatch, p, raw_app="Safari", secure=secure)
        line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("dictation app="))
        assert want in line, line


def test_a_snippet_on_a_bare_time_still_fires_after_a_cue_word(monkeypatch, tmp_path):
    from dictum.textrules import Snippets

    f = tmp_path / "snippets.txt"
    f.write_text("five pm = 17:00\nmy 3 pm slot = the afternoon slot\n")
    g = tmp_path / "digits.txt"
    g.write_text("5 pm = FIVE\n")
    for path, said, want in ((f, "lets meet at five pm tomorrow", "lets meet at 17:00 tomorrow"),
                             (f, "five pm works", "17:00 works"),
                             (f, "We close by five pm", "We close by 17:00"),
                             (g, "See you at 5 PM tomorrow", "See you at FIVE tomorrow"),
                             (g, "5 PM works.", "FIVE works."),
                             (f, "I booked my 3 pm slot", "I booked the afternoon slot")):
        p, tr = make_pipeline()
        p.snippets = Snippets(path)
        tr.text = said
        assert paste_run(monkeypatch, p) == [want], said


def test_the_worker_outlives_a_job_that_raises(monkeypatch):
    """One error used to end the worker thread: every later dictation queued forever, silently."""
    import threading

    p, _ = make_pipeline()
    notes, handled = [], []
    monkeypatch.setattr(pipeline_mod.injector, "notify", lambda *a: notes.append(a[1]))

    def handle(job):
        if job == "bad":
            raise RuntimeError("boom")
        handled.append(job)

    monkeypatch.setattr(p, "_handle", handle)
    t = threading.Thread(target=p._run, daemon=True)
    t.start()
    p.jobs_q.put("bad")
    p.jobs_q.put("good")
    p.jobs_q.put(None)
    t.join(3)
    assert handled == ["good"] and notes and not p.state.worker_busy


def test_a_failed_job_gives_back_its_busy_token_and_the_processing_phase(monkeypatch):
    from dictum.state import Phase

    p, _ = make_pipeline()
    ended = []
    monkeypatch.setattr(pipeline_mod.busy, "end", ended.append)
    monkeypatch.setattr(pipeline_mod.injector, "notify", lambda *a: None)

    class Held:
        busy = 41
        closed = False

        def close(self):
            Held.closed = True

    p.state.phase = Phase.PROCESSING
    p._after_failed_job(Held())
    assert ended == [41] and Held.closed and p.state.phase == Phase.IDLE


def test_non_parts_paste_keeps_private_flag_when_focus_leaves_password_field(monkeypatch):
    """When paste_in_parts and overlay_words are off, begin_paste still records secure input so
    tabbing out before releasing fn never treats the spoken password as public text."""
    p, _ = make_pipeline()
    p.config.paste_in_parts = False
    p.config.overlay_words = False
    secure = [True]
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: secure[0])
    p.begin_paste()
    assert p._paste_session is None and p._paste_hidden is True
    secure[0] = False                                  # tabbed out of password field before release
    p.submit(np.zeros(1600, dtype=np.float32), "Safari", 1)
    items = []
    while not p.jobs_q.empty():
        items.append(p.jobs_q.get_nowait())
    jobs = [x for x in items if isinstance(x, pipeline_mod.Job)]
    assert len(jobs) == 1 and jobs[0].private is True and p._paste_hidden is False


def test_live_done_logs_zero_chars_and_words_for_hidden_session(caplog):
    from dictum.live import LiveSession

    caplog.set_level("INFO", logger="dictum")
    p, _ = make_pipeline()
    s = LiveSession(gen=1, rec_id=1, pressed_at=0.0, app_name="Safari")
    s.hidden = True
    s.chars = 12
    s.full_text.append("my secret pw")
    p._live_done(s)
    assert "chars=0 words=0" in caplog.text


def test_live_polish_strips_control_chars_in_terminals(monkeypatch):
    from dictum.live import LiveSession

    p, _ = make_pipeline()
    p.config.live_polish = True
    p.config.cleanup_enabled = True
    p.config.skip_model_max_words = 0
    class StubCleaner:
        local = object()
        max = None
        last_polish_tier = "local"
        def polish(self, text, ctx="", **kw):
            return "run the scripts\x1b\x0f for our app"
    p.cleaner = StubCleaner()
    replaced = []
    class StubTyper:
        def replace(self, session, edits, **kw):
            replaced.append(edits)
            kw["on_done"]("ok")
    p.typer = StubTyper()
    s = LiveSession(gen=p.state.generation(), rec_id=1, pressed_at=0.0, app_name="Terminal")
    typed = "run the script for our app"
    s.screen = s.planned = typed
    s.full_text[:] = [typed]
    s.chars = len(typed)
    s.first_char_at = 0.5
    s.drained.set()
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: False)
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Terminal")
    p._polish(s, final=True)
    assert replaced
    for edits in replaced:
        for e in edits:
            assert "\x1b" not in e.insert and "\x0f" not in e.insert and "\n" not in e.insert


def test_live_final_latches_hidden_and_blocked_password_field_still_copies(monkeypatch):
    from dictum.live import LiveSession

    p, _ = make_pipeline()
    s = LiveSession(gen=1, rec_id=1, pressed_at=0.0, app_name="1Password")
    s.full_text.append("my secret")
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: True)
    p._live_final(s)
    assert s.hidden is True

    copied, notes = [], []
    monkeypatch.setattr(pipeline_mod.injector, "copy_with_expiry", copied.append)
    monkeypatch.setattr(pipeline_mod.injector, "notify", lambda *a: notes.append(a))
    s.diverted = "blocked"
    p._dictation_over(s)
    assert copied == ["my secret"] and notes


def test_a_short_dictation_with_a_misheard_topic_term_still_goes_to_the_model(monkeypatch):
    """Every word of "icon value" is a real word, so the gate would paste it as it is. On a
    math screen it is a likely mishearing: the model must see it. The topic alone is no reason."""
    from dictum.focus import Focus

    p, tr = make_pipeline()
    p.cleaner = CountingCleaner()
    monkeypatch.setattr(pipeline_mod, "spelled_right", lambda w: True)
    monkeypatch.setattr(pipeline_mod.threading, "Thread", lambda target, args=(), **kw: type(
        "T", (), {"start": lambda self: target(*args)})())      # the focus read finishes at once
    p.capture_focus = lambda read_screen=True: Focus(app="Notes", topic="mathematics")
    for said, pasted in (("Find the icon value.", ["MODEL: Find the icon value."]),
                         ("Commit the change.", ["Commit the change."])):
        tr.text = said
        p.begin_paste()
        drain(p)
        assert paste_run(monkeypatch, p, raw_app="Notes") == pasted
