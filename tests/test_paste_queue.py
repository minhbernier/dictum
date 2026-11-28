"""Paste mode: a dictation that was released must land even if the user starts the next one
(or taps fn, or presses fn+arrow) before it has been pasted. Only Esc cancels, and only the
recording it was pressed during."""
import numpy as np
import pytest

import dictum.pipeline as pipeline_mod
from dictum.config import Config
from dictum.pipeline import Job, Pipeline
from dictum.state import AppState, Phase

LOUD = np.ones(16000, dtype=np.float32)


class Transcriber:
    def __init__(self, texts, on_call=None):
        self.texts = list(texts)
        self.on_call = on_call

    def transcribe(self, audio, sample_rate=16000):
        if self.on_call:
            self.on_call("transcribe")
        return self.texts.pop(0)


class Cleaner:
    last_tier = "local"

    def __init__(self, on_call=None):
        self.on_call = on_call

    def clean(self, text, app_name="unknown", **kw):
        if self.on_call:
            self.on_call("clean")
        return text


def make(monkeypatch, texts, *, bump_on=None, tmp_path):
    state = AppState()
    state.ready = True
    state.bump_generation()                 # the first dictation's key-down
    cfg = Config(dictionary_path=str(tmp_path / "dictionary.txt"), skip_model_max_words=0)

    def maybe_bump(step):
        if step == bump_on:
            state.bump_generation()         # the next dictation's key-down, mid-pipeline

    p = Pipeline(Transcriber(texts, maybe_bump), Cleaner(maybe_bump), state, cfg)
    p._rules = lambda text, found: text      # no snippet file reads
    pasted = []
    monkeypatch.setattr(pipeline_mod.injector, "inject_checked",
                    lambda text, **kw: pasted.append(text) or pipeline_mod.injector.PasteResult())
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Code")
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: False)
    return p, state, pasted


@pytest.mark.parametrize("bump_on", ["queued", "transcribe", "clean"])
def test_next_press_never_drops_a_released_dictation(monkeypatch, tmp_path, bump_on):
    p, state, pasted = make(monkeypatch, ["first message here"], bump_on=bump_on, tmp_path=tmp_path)
    job = Job(audio=LOUD, app_name="Code", gen=state.generation())
    if bump_on == "queued":
        state.bump_generation()             # pressed again while the job waited in the queue
    p._process(job)
    assert pasted == ["first message here"]


def test_two_quick_dictations_both_land_in_order(monkeypatch, tmp_path):
    p, state, pasted = make(monkeypatch, ["first message", "second message"], tmp_path=tmp_path)
    p.submit(LOUD, "Code", state.generation())
    state.bump_generation()                 # second key-down before the first was pasted
    p.submit(LOUD, "Code", state.generation())
    state.phase = Phase.PROCESSING
    p._handle(p.jobs_q.get_nowait())
    assert state.phase == Phase.PROCESSING, "the older job must not end the newer one's processing"
    p._handle(p.jobs_q.get_nowait())
    assert pasted == ["first message", "second message"]
    assert state.phase == Phase.IDLE


def test_spoken_enter_still_sends_the_first_message(monkeypatch, tmp_path):
    p, state, pasted = make(monkeypatch, ["see you at noon, press enter"], bump_on="clean",
                            tmp_path=tmp_path)
    keys = []

    class Typer:
        def post_key_queued(self, key, *, guard=None):
            if guard is None or guard():
                keys.append(key)

    p.typer = Typer()
    p._process(Job(audio=LOUD, app_name="Code", gen=state.generation()))
    assert pasted and keys == [36], "the message the user said to send was left unsent"


def test_spoken_enter_still_skipped_after_a_real_key_press(monkeypatch, tmp_path):
    p, state, pasted = make(monkeypatch, ["see you at noon, press enter"], tmp_path=tmp_path)
    keys = []

    class Typer:
        def post_key_queued(self, key, *, guard=None):
            if guard is None or guard():
                keys.append(key)

    p.typer = Typer()
    job = Job(audio=LOUD, app_name="Code", gen=state.generation())
    p.user_input_at = lambda: job.released_at + 1     # the user typed after letting go
    p._process(job)
    assert pasted and keys == []


def test_an_overtaken_dictation_does_not_learn_from_the_field(monkeypatch, tmp_path):
    started = []

    class Watcher:
        def start(self, text, app, gen):
            started.append(text)

    p, state, pasted = make(monkeypatch, ["first one here"], bump_on="clean", tmp_path=tmp_path)
    p.edit_watcher = Watcher()
    p._process(Job(audio=LOUD, app_name="Code", gen=state.generation()))
    assert pasted == ["first one here"] and started == []      # the next dictation owns the field
    p2, state2, _ = make(monkeypatch, ["second one here"], tmp_path=tmp_path)
    p2.edit_watcher = Watcher()
    p2._process(Job(audio=LOUD, app_name="Code", gen=state2.generation()))
    assert started == ["second one here"]


def test_an_overtaken_dictation_leaves_the_new_status_alone(monkeypatch, tmp_path):
    p, state, pasted = make(monkeypatch, ["first one here"], bump_on="clean", tmp_path=tmp_path)
    p.cleaner.last_tier = "regex"
    state.status_text = "hands-free: tap to stop"
    p._process(Job(audio=LOUD, app_name="Code", gen=state.generation()))
    assert pasted and state.status_text == "hands-free: tap to stop"


def test_a_spoken_return_goes_out_before_the_next_dictation_pastes(monkeypatch, tmp_path):
    import threading
    import time

    events = []
    p, state, _ = make(monkeypatch, ["see you at noon, press enter", "second message"], tmp_path=tmp_path)
    monkeypatch.setattr(pipeline_mod.injector, "inject_checked",
                    lambda text, **kw: events.append(text) or pipeline_mod.injector.PasteResult())

    class SlowTyper:                    # a typer still busy with something else for 0.3 s
        def post_key_queued(self, key, *, guard=None):
            def later():
                time.sleep(0.3)
                if guard is None or guard():
                    events.append(f"key {key}")
            threading.Thread(target=later, daemon=True).start()

    p.typer = SlowTyper()
    p.submit(LOUD, "Code", state.generation())
    state.bump_generation()
    p.submit(LOUD, "Code", state.generation())
    p._handle(p.jobs_q.get_nowait())
    p._handle(p.jobs_q.get_nowait())
    assert events == ["see you at noon", "key 36", "second message"]
