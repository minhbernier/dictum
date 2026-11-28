"""Paste mode in parts: finished sentences are cut off and cleaned while the key is held. On
release the whole recording is still transcribed, and a part's cleanup is reused only when
that transcript repeats the part word for word, so the words never depend on the cuts."""
import threading
import time

import numpy as np
import pytest

import dictum.pipeline as pipeline_mod
from dictum import parts
from dictum.config import Config
from dictum.live import Word
from dictum.parts import (
    PasteSession,
    ends_sentence,
    match_parts,
    pause_finder,
    rest_after,
    split_point,
)
from dictum.pipeline import Job, Pipeline
from dictum.state import AppState

SR = 16000


def words(spec: str, start: float = 0.2, gap: float = 0.05, dur: float = 0.25, pause: float = 0.4) -> list[Word]:
    """Words from a sentence string, evenly spaced; a sentence end gets a longer pause after it."""
    out, t = [], start
    for text in spec.split():
        out.append(Word(text, t, t + dur))
        t += dur + (pause if ends_sentence(text) else gap)
    return out


def texts(ws):
    return [w.text for w in ws]


def speech(script, seconds):
    """Audio that is loud while a word is spoken and silent between words."""
    audio = np.zeros(int(seconds * SR), dtype=np.float32)
    for w in script:
        a, b = int(w.start * SR), min(len(audio), int(w.end * SR))
        if a < b:
            audio[a:b] = 0.3 * np.sin(np.arange(b - a) * 2 * np.pi * 220 / SR)
    return audio


def any_pause(lo, hi):
    return (lo + hi) / 2


def no_pause(lo, hi):
    return None


# ---- where a cut may go

@pytest.mark.parametrize("word,ends", [
    ("store.", True), ("why?", True), ("great!", True), ('done."', True), ("OK.", True),
    ("Dr.", False), ("U.S.", False), ("p.m.", False), ("so...", False), ("a.", False),
    ("etc.", False), ("what?!", False), ("store", False), ("store,", False), (".", False),
])
def test_ends_sentence(word, ends):
    assert ends_sentence(word) is ends


def test_cuts_after_a_finished_sentence_at_the_pause():
    ws = words("So I was thinking we could go to the store. Then maybe we grab food after")
    i, at = split_point(ws, texts(ws), any_pause)
    assert texts(ws)[i] == "store." and ws[i].end < at < ws[i + 1].start + 0.02


def test_the_pass_before_must_have_heard_the_same_words():
    ws = words("So I was thinking we could go to the store. Then maybe we grab food after")
    before = texts(ws)
    before[9] = "store,"                             # only the punctuation differs: still agreed
    assert split_point(ws, before, any_pause) is not None
    before[3] = "thinkin"                            # a word differs: wait for it to settle
    assert split_point(ws, before, any_pause) is None
    assert split_point(ws, texts(ws)[:9], any_pause) is None     # the pass before stopped short of it
    assert split_point(ws, [], any_pause) is None


def test_no_cut_until_enough_words_are_heard_past_the_sentence_end():
    ws = words("So I was thinking we could go to the store. Then maybe")
    assert split_point(ws, texts(ws), any_pause) is None


def test_no_cut_in_a_short_first_part():
    ws = words("Okay sure thing. Then maybe we grab food after")
    assert split_point(ws, texts(ws), any_pause) is None


def test_no_cut_without_a_real_pause_in_the_audio():
    ws = words("So I was thinking we could go to the store. Then maybe we grab food after")
    assert split_point(ws, texts(ws), no_pause) is None


def test_no_cut_when_the_next_word_does_not_start_a_sentence():
    ws = words("So I was thinking we could go to the store. then maybe we grab food after")
    assert split_point(ws, texts(ws), any_pause) is None


@pytest.mark.parametrize("opening", [
    "Actually, make it Wednesday at three",
    "No, wait, Wednesday at three",
    "Sorry, I meant Wednesday",
    "Wednesday. And yeah it was sick",              # a one-word restart
    "On Wednesday. Sounds good to me",              # a two-word restart
])
def test_never_cuts_right_before_words_that_take_the_sentence_back(opening):
    ws = words(f"I'm gonna meet the team at the office on Tuesday. {opening}")
    found = split_point(ws, texts(ws), any_pause)
    # A cut after the correction is fine: "Tuesday. Wednesday." stay in one part, to be fixed together.
    assert found is None or texts(ws)[found[0]] != "Tuesday."


def test_takes_the_latest_safe_sentence_end():
    ws = words("I went to the store and got some milk. Then I came back home and slept. Next we eat lunch today")
    assert texts(ws)[split_point(ws, texts(ws), any_pause)[0]] == "slept."


def test_a_pause_is_found_from_the_sound_level():
    ws = words("So I was thinking we could go to the store. Then maybe we grab food after")
    audio = speech(ws, ws[-1].end + 0.2)
    find = pause_finder(audio, 0.0)
    at = find((ws[9].start + ws[9].end) / 2, ws[10].start + 0.02)
    assert ws[9].end < at < ws[10].start                                   # in the silence after "store."
    assert find((ws[2].start + ws[2].end) / 2, ws[3].start + 0.02) is None  # 50 ms between words is no pause
    loud = 0.3 * np.ones(SR * 3, dtype=np.float32)
    assert pause_finder(loud, 0.0)(0.5, 2.5) is None
    assert pause_finder(np.zeros(100, dtype=np.float32), 0.0)(0.0, 1.0) is None   # too short to measure


def test_a_pause_is_found_in_a_window_that_starts_later_in_the_recording():
    ws = words("So I was thinking we could go to the store. Then maybe we grab food after", start=10.0)
    audio = speech(ws, ws[-1].end + 0.2)[int(9.5 * SR):]
    at = pause_finder(audio, 9.5)((ws[9].start + ws[9].end) / 2, ws[10].start + 0.02)
    assert ws[9].end < at < ws[10].start


# ---- matching the whole transcript to the parts

def test_parts_match_the_whole_transcript_word_for_word():
    whole = "So, I was thinking. Then maybe we eat! And call Dave"
    assert match_parts(whole, ["So I was thinking.", "then maybe we eat."]) == [4, 8]
    assert rest_after(whole, 8) == "And call Dave"


def test_matching_stops_at_the_first_part_heard_differently():
    whole = "So I was thinking. Then maybe we eat. And call Dave"
    assert match_parts(whole, ["So I was thinking.", "Then baby we eat.", "And call Dave"]) == [4]
    assert match_parts(whole, ["So I was sinking."]) == []
    assert match_parts(whole, []) == []
    assert match_parts("", ["So I was thinking."]) == []


def test_matching_ignores_marks_that_are_not_words():
    whole = "So I was thinking — really thinking... (Then) we eat"
    assert match_parts(whole, ["So I was thinking really thinking."]) == [7]
    assert rest_after(whole, 7) == "(Then) we eat"
    assert match_parts(whole, ["so i was thinking, really thinking", "then we eat"]) == [7, 10]


# ---- the session loop, with a fake microphone and speech model

SCRIPT = words("So I was thinking we could go to the store and get milk. "
               "Then maybe we grab some food after that if we want. And then we call Dave tonight about it")
LENGTH = SCRIPT[-1].end + 0.3


class Mic:
    def __init__(self, script=SCRIPT, rec_id=7):
        self.rec_id = rec_id
        self.audio = speech(script, max(LENGTH, script[-1].end + 0.3) + 5)
        self.n = 0
        self.on = True
        self.thrown = False

    def recording(self, rec_id):
        return self.on and rec_id == self.rec_id

    def discarded(self, rec_id):
        return self.thrown and rec_id == self.rec_id

    def available(self, rec_id):
        return self.n if rec_id == self.rec_id else 0

    def peek(self, rec_id, start):
        return self.audio[start:self.n].copy()


class Ears:
    """Hears the scripted words that lie fully inside the audio it is given."""

    def __init__(self, script=SCRIPT, fail_on=None):
        self.script = script
        self.windows = []
        self.fail_on = fail_on

    def transcribe_words(self, audio, offset_s=0.0):
        self.windows.append((offset_s, offset_s + len(audio) / SR))
        if self.fail_on is not None and len(self.windows) == self.fail_on:
            raise RuntimeError("GPU hiccup")
        end = offset_s + len(audio) / SR
        return [w for w in self.script if w.start >= offset_s - 0.01 and w.end <= end]

    def transcribe(self, audio, sample_rate=16000):
        return " ".join(w.text for w in self.script)


def start_session(mic, ears, clean=None, split=True, hidden=lambda: False):
    session = PasteSession(mic.rec_id, 0.0, "Code", {}, split=split)
    t = threading.Thread(target=parts.run, args=(session,), kwargs={
        "recorder": mic, "transcriber": ears, "clean": clean, "hidden": hidden, "poll_s": 0.001}, daemon=True)
    t.start()
    return session, t


def talk(mic, session, until_s, step_s=0.8, wait_s=1.0):
    """Speak in steps; each full step gives the loop exactly one pass (a short last step may not)."""
    t = mic.n / SR
    while t < until_s:
        t = min(until_s, t + step_s)
        before = session.passes
        short = int(t * SR) - mic.n < parts.MIN_NEW_S * SR
        mic.n = int(t * SR)
        deadline = time.monotonic() + (0.02 if short else wait_s)
        while session.passes == before and time.monotonic() < deadline:
            time.sleep(0.001)


def release(session, t):
    assert session.finish(Job(audio=np.zeros(1, np.float32), app_name="Code", gen=1))
    t.join(2)
    assert not t.is_alive()
    session.close()


def wait_parts(session, timeout=2.0):
    deadline = time.monotonic() + timeout
    return all(p.done.wait(max(0.0, deadline - time.monotonic())) for p in list(session.parts))


def test_finished_sentences_are_cut_off_and_cleaned_while_talking():
    mic, ears = Mic(), Ears()
    cleaned = []

    def clean(raw, before):
        cleaned.append((raw, before))
        return raw.upper(), "local"

    session, t = start_session(mic, ears, clean)
    talk(mic, session, LENGTH)
    assert [p.raw for p in session.parts] == [
        "So I was thinking we could go to the store and get milk.",
        "Then maybe we grab some food after that if we want.",
    ]
    assert wait_parts(session)
    assert cleaned[1] == ("Then maybe we grab some food after that if we want.",
                          "So I was thinking we could go to the store and get milk.")
    for cut_s in session.cut_at:                       # each cut is in a pause, never inside a word
        assert not any(w.start < cut_s < w.end for w in SCRIPT)
    assert session.heard.startswith("And then we call")
    assert session.preview().startswith("So I was thinking")
    release(session, t)


def test_passes_only_reread_the_audio_since_the_last_cut():
    mic, ears = Mic(), Ears()
    session, t = start_session(mic, ears)
    talk(mic, session, LENGTH)
    assert ears.windows[-1][0] == pytest.approx(session.cut / SR) and session.cut / SR > 5.0
    release(session, t)


def test_a_long_stretch_with_nowhere_to_cut_stops_cutting_and_keeps_passes_short(monkeypatch):
    monkeypatch.setattr(parts, "MAX_WINDOW_S", 3.0)
    monkeypatch.setattr(parts, "CAPTION_S", 2.0)
    run_on = words(" ".join(["word"] * 40))            # no sentence end anywhere
    mic, ears = Mic(run_on), Ears(run_on)
    session, t = start_session(mic, ears)
    talk(mic, session, 8.0)
    assert not session.split and session.parts == []
    start, end = ears.windows[-1]
    assert end - start <= 2.0 + 0.01
    release(session, t)


def test_esc_ends_the_session_at_once_and_a_late_release_goes_the_ordinary_way():
    mic, ears = Mic(), Ears()
    session, t = start_session(mic, ears)
    talk(mic, session, 3.0)
    mic.on, mic.thrown = False, True
    t.join(1)
    assert not t.is_alive() and session.closed
    assert session.finish(Job(audio=np.zeros(1, np.float32), app_name="Code", gen=1)) is False


def test_a_failed_pass_means_the_whole_recording_is_cleaned_in_one_piece():
    mic, ears = Mic(), Ears(fail_on=3)
    session, t = start_session(mic, ears)
    talk(mic, session, 3.0)                            # passes 1-3; the third one fails
    talk(mic, session, LENGTH, wait_s=0.02)            # no passes come after a failure
    assert session.passes == 2 and len(ears.windows) == 3
    assert session.parts == [] and session.cut == 0
    release(session, t)


def test_nothing_is_shown_while_typing_into_a_password_field():
    mic, ears = Mic(), Ears()
    session, t = start_session(mic, ears, hidden=lambda: True)
    talk(mic, session, 4.0)
    assert session.heard and session.preview() == ""
    release(session, t)


def test_words_only_mode_never_cuts():
    mic, ears = Mic(), Ears()
    session, t = start_session(mic, ears, split=False)
    talk(mic, session, LENGTH)
    assert session.parts == [] and session.preview().startswith("So I was thinking")
    release(session, t)


def test_a_closed_session_cleans_nothing_more_and_leaves_no_part_waiting():
    started, go = threading.Event(), threading.Event()

    def slow(raw, before):
        started.set()
        go.wait(2)
        return raw, "local"

    session = PasteSession(1, 0.0)
    session._clean = slow
    first = session.add_part("One two three four five six seven eight.")
    assert started.wait(2)                               # being cleaned now
    queued = session.add_part("Nine ten eleven twelve thirteen fourteen fifteen sixteen.")
    session.close()
    assert queued.done.is_set() and queued.text is None  # dropped from the queue, and says so
    late = session.add_part("Seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three.")
    assert late.done.is_set() and late.text is None
    go.set()
    assert first.done.wait(2) and first.text == first.raw


# ---- the pipeline: on release the whole recording is transcribed, matching parts are reused

class Transcriber:
    def __init__(self, text):
        self.text = text
        self.heard = []

    def transcribe(self, audio, sample_rate=16000):
        self.heard.append(len(audio))
        return self.text

    def transcribe_words(self, audio, offset_s=0.0):
        return []


class Cleaner:
    last_tier = "local"

    def __init__(self):
        self.calls = []

    def clean(self, text, app_name="unknown", **kw):
        self.calls.append(text)
        return text.replace("um ", "")


def make_pipeline(monkeypatch, tmp_path, whole_text, front="Code"):
    state = AppState()
    state.ready = True
    cfg = Config(dictionary_path=str(tmp_path / "dictionary.txt"), skip_model_max_words=0)
    p = Pipeline(Transcriber(whole_text), Cleaner(), state, cfg)
    p._rules = lambda text, found: text
    pasted = []
    monkeypatch.setattr(pipeline_mod.injector, "inject_checked",
                    lambda text, **kw: pasted.append(text) or pipeline_mod.injector.PasteResult())
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: front)
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: False)
    monkeypatch.setattr(pipeline_mod.injector, "copy_only", lambda text: pasted.append(("copied", text)))
    monkeypatch.setattr(pipeline_mod.injector, "notify", lambda *a: None)
    return p, state, pasted


LOUD = (np.sin(np.linspace(0, 440 * 2 * np.pi * 9, 9 * SR)) * 0.5).astype(np.float32)


def released_session(p, cleaned, app="Code"):
    """A session that cut parts off while talking; `cleaned` pairs each part's raw text with what
    its cleanup returned (None = it failed)."""
    session = PasteSession(1, 0.0, app, {})
    for raw, text in cleaned:
        part = session.add_part(raw)
        part.text, part.tier = text, "local"
        part.done.set()
    job = Job(audio=LOUD, app_name=app, gen=p.state.generation())
    assert session.finish(job)
    return session, job


def test_release_reuses_the_matching_parts_and_cleans_only_the_rest(monkeypatch, tmp_path, caplog):
    p, _, pasted = make_pipeline(monkeypatch, tmp_path,
                                 "So um I was thinking we could go. Then maybe we eat after. And um then we call Dave.")
    session, job = released_session(p, [("So um I was thinking we could go.", "So I was thinking we could go."),
                                         ("Then maybe we eat after.", "Then maybe we eat after!")])
    with caplog.at_level("INFO", logger="dictum"):
        p._process(job, session)
    session.close()
    assert pasted == ["So I was thinking we could go. Then maybe we eat after! And then we call Dave."]
    assert p.cleaner.calls == ["And then we call Dave."]        # the rules took the "um" out first
    assert p.transcriber.heard == [len(LOUD)]                 # the whole recording, once
    assert "parts=2/2" in caplog.text


def test_a_part_the_whole_transcript_heard_differently_is_cleaned_again(monkeypatch, tmp_path):
    p, _, pasted = make_pipeline(monkeypatch, tmp_path,
                                 "So I was thinking we could go. Then baby we eat after. And then we call Dave.")
    session, job = released_session(p, [("So I was thinking we could go.", "SO I WAS THINKING WE COULD GO."),
                                         ("Then maybe we eat after.", "THEN MAYBE WE EAT AFTER."),
                                         ("And then we call Dave.", "AND THEN WE CALL DAVE.")])
    p._process(job, session)
    session.close()
    assert p.cleaner.calls == ["Then baby we eat after. And then we call Dave."]
    assert pasted == ["SO I WAS THINKING WE COULD GO. Then baby we eat after. And then we call Dave."]


def test_a_part_whose_cleanup_failed_is_not_reused(monkeypatch, tmp_path):
    p, _, _pasted = make_pipeline(monkeypatch, tmp_path, "So I was thinking we could go. Then maybe we eat after.")
    session, job = released_session(p, [("So I was thinking we could go.", None)])
    p._process(job, session)
    session.close()
    assert p.cleaner.calls == ["So I was thinking we could go. Then maybe we eat after."]


def test_words_that_take_back_the_last_part_are_cleaned_together_with_it(monkeypatch, tmp_path):
    p, _, _pasted = make_pipeline(monkeypatch, tmp_path,
                                 "So we said hi to everyone there. Then we meet on Tuesday. Actually, Wednesday.")
    session, job = released_session(p, [("So we said hi to everyone there.", "So we said hi to everyone there."),
                                         ("Then we meet on Tuesday.", "Then we meet on Tuesday.")])
    p._process(job, session)
    session.close()
    assert p.cleaner.calls == ["Then we meet on Tuesday. Actually, Wednesday."]


def test_pressed_in_one_app_and_released_in_another_reuses_nothing(monkeypatch, tmp_path):
    p, _, pasted = make_pipeline(monkeypatch, tmp_path, "So I was thinking we could go. And more.", front="Slack")
    session, job = released_session(p, [("So I was thinking we could go.", "CLEANED IN CODE'S STYLE.")], app="Code")
    job = Job(audio=job.audio, app_name="Slack", gen=job.gen)
    p._process(job, session)
    session.close()
    assert pasted == ["So I was thinking we could go. And more."]


def test_a_failure_reusing_parts_cleans_the_whole_dictation(monkeypatch, tmp_path):
    p, _, pasted = make_pipeline(monkeypatch, tmp_path, "everything said.")
    session, job = released_session(p, [("So I was thinking we could go.", "x")])
    monkeypatch.setattr(p, "_reuse_parts", lambda raw, session: 1 / 0)
    p._process(job, session)
    session.close()
    assert pasted == ["everything said."]


def test_release_hands_the_job_to_the_session_or_queues_it(monkeypatch, tmp_path):
    p, state, _ = make_pipeline(monkeypatch, tmp_path, "x")
    audio = np.zeros(SR, dtype=np.float32)
    p.submit(audio, "Code", state.generation())               # no session: the ordinary job
    assert isinstance(p.jobs_q.get_nowait(), Job)
    session = PasteSession(1, 0.0, "Code", {})
    p._paste_session = session
    p.submit(audio, "Code", state.generation())
    assert p.jobs_q.empty() and session.job is not None and session.job.audio is audio
    assert p._paste_session is None
    closed = PasteSession(2, 0.0, "Code", {})
    closed.close()
    p._paste_session = closed
    p.submit(audio, "Code", state.generation())
    assert isinstance(p.jobs_q.get_nowait(), Job)


def test_a_session_starts_only_in_paste_mode_with_a_recorder_and_word_timings(monkeypatch, tmp_path):
    p, _state, _ = make_pipeline(monkeypatch, tmp_path, "x")
    p.recorder = Mic()
    p.capture_focus = None
    p.begin_paste()
    assert any(isinstance(j, PasteSession) for j in list(p.jobs_q.queue))
    for change in ({"injection_method": "live"}, {"paste_in_parts": False, "overlay_words": False}):
        p2, _, _ = make_pipeline(monkeypatch, tmp_path, "x")
        p2.recorder = Mic()
        for k, v in change.items():
            setattr(p2.config, k, v)
        p2.begin_paste()
        assert not any(isinstance(j, PasteSession) for j in list(p2.jobs_q.queue))


def test_the_pill_shows_words_only_for_the_recording_in_progress(monkeypatch, tmp_path):
    p, _, _ = make_pipeline(monkeypatch, tmp_path, "x")
    p.recorder = Mic()
    session = PasteSession(p.recorder.rec_id, 0.0, "Code", {})
    session.heard = "so I think"
    p._paste_session = session
    assert p.heard() == "so I think"
    p.config.overlay_words = False
    assert p.heard() == ""
    p.config.overlay_words = True
    p.recorder.on = False                                     # released or cancelled
    assert p.heard() == ""
    p.recorder.on = True
    session.close()
    assert p.heard() == ""


def test_end_to_end_a_long_dictation_lands_whole_and_in_order(monkeypatch, tmp_path):
    """The worker runs the session while the key is held; release hands it the audio."""
    whole = " ".join(w.text for w in SCRIPT)
    p, state, pasted = make_pipeline(monkeypatch, tmp_path, whole)
    mic, ears = Mic(), Ears()
    p.recorder, p.transcriber.transcribe_words = mic, ears.transcribe_words
    monkeypatch.setattr(parts, "POLL_S", 0.001)
    earlier = Job(audio=LOUD, app_name="Code", gen=state.generation())
    p.jobs_q.put(earlier)                                     # a dictation released before this one
    p.begin_paste()
    worker = threading.Thread(target=lambda: [p._handle(p.jobs_q.get()) for _ in range(len(p.jobs_q.queue))],
                              daemon=True)
    worker.start()
    session = p._paste_session
    deadline = time.monotonic() + 2
    while session.passes == 0 and time.monotonic() < deadline:
        mic.n += SR // 4
        time.sleep(0.01)
    talk(mic, session, LENGTH)
    assert len(session.parts) == 2
    mic.on = False
    p.submit(mic.audio[:mic.n].copy(), "Code", state.generation())
    worker.join(5)
    assert not worker.is_alive()
    assert pasted == [whole, whole]                           # the earlier one first, then this one
    assert p.cleaner.calls[-1] == "And then we call Dave tonight about it"   # only the rest, on release


# ---- the replay used by `dictum eval parts`

def test_simulate_cuts_like_the_app_and_reuses_parts_the_whole_transcript_repeats():
    audio = speech(SCRIPT, LENGTH)
    ticks = iter(range(10_000))
    sim = parts.simulate(Ears(), audio, clock=lambda: next(ticks) * 0.01)      # each model call 10 ms
    assert sim["parts"] == ["So I was thinking we could go to the store and get milk.",
                            "Then maybe we grab some food after that if we want."]
    assert sim["reused"] == 2 and sim["rest"] == "And then we call Dave tonight about it"
    assert sim["cut_times"] == sorted(sim["cut_times"]) and len(sim["cut_times"]) == 2
    assert 0 <= sim["late_s"] <= 0.011 and not sim["gave_up"]


def test_run_parts_estimates_the_wait_both_ways(tmp_path):
    from dictum import evalset
    from dictum.history import History

    h = History(folder=tmp_path, keep_audio=5)
    h.add("Code", "raw", " ".join(w.text for w in SCRIPT), speech(SCRIPT, LENGTH))
    h.add("Code", "short", "short", np.full(SR, 0.1, dtype=np.float32))       # too short to replay
    rows = evalset.run_parts(Ears(), h, evalset.with_audio(h), min_seconds=6.0,
                             clean=lambda text, context, gate: (text, True))
    assert len(rows) == 1 and rows[0]["reused"] == 2
    assert rows[0]["parts_text"] == rows[0]["whole_text"] and rows[0]["differ"][0] == 0
    summary = evalset.parts_summary(rows)
    assert summary["recordings"] == 1 and summary["with_reuse"] == 1 and summary["differ_rate"] == 0.0
    assert summary["wait_parts_p50"] is not None and summary["wait_whole_p50"] is not None


# ---- fixes from the review

def test_self_corrections_are_recognised_in_their_usual_spoken_forms():
    from dictum.parts import corrects_last

    for opening in ("No wait, make it Wednesday", "Wait no, Wednesday", "Uh, actually, Wednesday",
                    "Um, no, Wednesday", "Sorry, I meant Dave", "Never mind, skip it", "Or rather, three"):
        assert corrects_last(opening), opening
    for opening in ("Then we go home after", "No one came to the party", "Wednesday works for me"):
        assert not corrects_last(opening), opening


@pytest.mark.parametrize("opening", ["No wait, make it Wednesday at three", "Uh, actually, make it Wednesday"])
def test_no_cut_before_a_correction_the_old_check_missed(opening):
    ws = words(f"I'm gonna meet the team at the office on Tuesday. {opening}")
    found = split_point(ws, texts(ws), any_pause)
    assert found is None or texts(ws)[found[0]] != "Tuesday."


def test_a_recording_that_touched_a_password_field_stays_hidden():
    seen = iter([True, False, False, False, False, False, False, False, False, False])
    mic, ears = Mic(), Ears()
    session, t = start_session(mic, ears, hidden=lambda: next(seen, False))
    talk(mic, session, 4.0)
    assert session.passes >= 3 and session.hidden and session.preview() == ""
    release(session, t)


def test_esc_then_a_quick_tap_still_ends_the_cancelled_session_at_once(monkeypatch):
    from dictum import recorder as recorder_mod

    monkeypatch.setattr(recorder_mod, "pick_input_device", lambda preference="auto": None)
    r = recorder_mod.Recorder()                       # never opened: only the bookkeeping is tested
    r.start(); first = r.rec_id
    r.discard()                                       # Esc
    r.start(); r.discard()                            # a quick tap of fn right after
    assert r.discarded(first)
    r.start(); kept = r.rec_id
    assert not r.discarded(kept)                      # still recording
    r.stop()
    assert not r.discarded(kept)                      # released: kept, not thrown away


def test_giving_up_drops_the_parts_not_yet_cleaned():
    started, go = threading.Event(), threading.Event()
    cleaned = []

    def slow(raw, before):
        started.set()
        go.wait(2)
        cleaned.append(raw)
        return raw, "local"

    session = PasteSession(1, 0.0)
    session._clean = slow
    session.add_part("One two three four five six seven eight.")
    assert started.wait(2)
    queued = session.add_part("Nine ten eleven twelve thirteen fourteen fifteen sixteen.")
    assert session.give_up()
    go.set()
    assert queued.done.wait(2) and queued.text is None
    time.sleep(0.05)
    assert cleaned == ["One two three four five six seven eight."]


def test_a_part_only_the_rules_cleaned_is_cleaned_again(monkeypatch, tmp_path):
    p, _, _pasted = make_pipeline(monkeypatch, tmp_path, "So I was thinking we could go. Then maybe we eat after.")
    session = PasteSession(1, 0.0, "Code", {})
    part = session.add_part("So I was thinking we could go.")
    part.text, part.tier = "So I was thinking we could go.", "regex"     # the model was still loading
    part.done.set()
    job = Job(audio=LOUD, app_name="Code", gen=p.state.generation())
    session.finish(job)
    p._process(job, session)
    session.close()
    assert p.cleaner.calls == ["So I was thinking we could go. Then maybe we eat after."]


def test_the_rest_of_a_long_dictation_always_goes_to_the_model(monkeypatch, tmp_path):
    p, _, _pasted = make_pipeline(monkeypatch, tmp_path, "So I was thinking we could go to the game. See you their.")
    p.config.skip_model_max_words = 8                 # the default: short, clean-looking text skips the model
    session, job = released_session(p, [("So I was thinking we could go to the game.",
                                         "So I was thinking we could go to the game.")])
    p._process(job, session)
    session.close()
    assert p.cleaner.calls == ["See you their."]       # judged as part of a long dictation, not alone


def test_speech_from_a_password_field_is_cleaned_privately_and_not_kept(monkeypatch, tmp_path):
    seen = []

    class Private(Cleaner):
        def clean(self, text, app_name="unknown", **kw):
            seen.append(kw.get("private", False))
            return text

    p, _, _pasted = make_pipeline(monkeypatch, tmp_path, "So I was thinking we could go. And my code is four four one nine.")
    p.cleaner = Private()
    kept = []
    p.history = type("H", (), {"add": lambda self, *a: kept.append(a)})()
    monkeypatch.setattr(Pipeline, "_background", staticmethod(lambda fn, *a: fn(*a)))
    session, job = released_session(p, [("So I was thinking we could go.", "So I was thinking we could go.")])
    session.hidden = True                             # a pass saw secure input; focus has moved on since
    p._process(job, session)
    session.close()
    assert seen == [True] and kept == []


def test_a_dictation_cleaned_in_pieces_is_logged_with_its_most_telling_tier():
    from dictum.pipeline import strongest_tier

    assert strongest_tier(["local", "local", "rules"]) == "local"
    assert strongest_tier(["local", "regex"]) == "regex"
    assert strongest_tier(["max", "local"]) == "max"
    assert strongest_tier([]) == "rules"


def test_no_passes_for_words_the_pill_cannot_show(monkeypatch, tmp_path):
    p, _, _ = make_pipeline(monkeypatch, tmp_path, "x")
    p.recorder = Mic()
    p.config.paste_in_parts, p.config.overlay_words, p.config.overlay = False, True, False
    p.begin_paste()
    assert not any(isinstance(j, PasteSession) for j in list(p.jobs_q.queue))


def test_simulate_drops_a_pass_that_ends_after_release():
    """run() throws away the words of a pass still running at release; the replay must too."""
    audio = speech(SCRIPT, LENGTH)
    clock = iter(range(1_000_000))
    slow = parts.simulate(Ears(), audio, clock=lambda: next(clock) * 1.0)     # every model call takes 1 s
    assert all(t <= LENGTH for t in slow["cut_times"])


# ---- fixes from the second review

def test_a_short_restart_at_release_sends_the_part_back_with_it():
    from dictum.parts import plan_reuse

    whole = "I'm gonna meet the team at the office on Tuesday. Wednesday. And yeah it was sick."
    raws = ["I'm gonna meet the team at the office on Tuesday."]
    assert plan_reuse(whole, raws, [True]) == (0, whole)


def test_a_correction_opening_a_later_part_sends_the_part_it_corrects_back():
    from dictum.parts import plan_reuse

    raws = ["Let's all meet at the office on Tuesday at three.",
            "No wait, make it Wednesday at four since the room is booked.",
            "Then we can grab lunch after."]
    whole = " ".join(raws) + " See you there everyone."
    k, rest = plan_reuse(whole, raws, [True, True, True])
    assert k == 0 and rest == whole


def test_reuse_stops_at_the_first_part_that_cannot_be_kept():
    from dictum.parts import plan_reuse

    raws = ["One two three four five six seven eight.", "Nine ten eleven twelve thirteen fourteen fifteen."]
    whole = " ".join(raws) + " And the rest of it here."
    assert plan_reuse(whole, raws, [True, False]) == (1, raws[1] + " And the rest of it here.")
    assert plan_reuse(whole, raws, [True, True]) == (2, "And the rest of it here.")


def test_no_cut_while_only_fillers_were_heard_past_the_sentence_end():
    ws = words("Let's all meet at the office on Tuesday at three. Um, so, uh, no wait")
    assert split_point(ws[:15], texts(ws[:15]), any_pause) is None


def test_corrections_in_other_languages_are_recognised():
    from dictum.parts import corrects_last

    for opening in ("Perdón, quise decir el miércoles", "Non, attends, plutôt mercredi",
                    "Nein, warte, lieber am Mittwoch", "Desculpa, quer dizer quarta", "Scusa, volevo dire mercoledì"):
        assert corrects_last(opening), opening


def test_a_number_with_a_full_stop_is_not_a_sentence_end():
    assert not ends_sentence("15.")              # "den 15. Dezember"
    assert ends_sentence("2026.") is False
    assert ends_sentence("Dezember.")


def test_a_number_keeps_its_sign_when_words_are_compared():
    from dictum.parts import word_key

    assert word_key("-5.") != word_key("5.")
    assert word_key("(+3)") == "+3" and word_key('"-12,') == "-12"
    assert word_key("well-known") == "well-known" and word_key("—") == ""


def test_a_part_gets_back_the_full_stop_a_casual_style_dropped():
    from dictum.parts import with_end_mark

    assert with_end_mark("So I was thinking we could go.", "So I was thinking we could go") == \
        "So I was thinking we could go."
    assert with_end_mark("Are we going?", "Are we going") == "Are we going?"
    assert with_end_mark("We are going.", "We're going!") == "We're going!"     # already ends a sentence
    assert with_end_mark("We said ok", "We said ok") == "We said ok"             # nothing to give back


def test_in_a_chat_app_parts_keep_their_full_stops_and_only_the_message_end_loses_one(monkeypatch, tmp_path):
    p, _, pasted = make_pipeline(monkeypatch, tmp_path,
                                 "So I was thinking we could go to the store. Then maybe we grab food after.")
    session, job = released_session(p, [("So I was thinking we could go to the store.",
                                         "So I was thinking we could go to the store")])     # casual: no period
    p.cleaner.clean = lambda text, app_name="unknown", **kw: text.rstrip(".")
    p._process(job, session)
    session.close()
    assert pasted == ["So I was thinking we could go to the store. Then maybe we grab food after"]


def test_on_release_parts_still_queued_are_dropped_and_only_the_one_in_flight_is_waited_for(monkeypatch, tmp_path):
    whole = ("One two three four five six seven eight. Nine ten eleven twelve thirteen fourteen fifteen sixteen. "
             "Seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three. And the rest.")
    p, _, pasted = make_pipeline(monkeypatch, tmp_path, whole)
    started, go = threading.Event(), threading.Event()

    def slow(raw, before):
        started.set()
        go.wait(0.3)                       # the first part is still being cleaned at release
        return raw.upper(), "local"

    session = PasteSession(1, 0.0, "Code", {})
    session._clean = slow
    session.add_part("One two three four five six seven eight.")
    assert started.wait(2)
    session.add_part("Nine ten eleven twelve thirteen fourteen fifteen sixteen.")
    session.add_part("Seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three.")
    job = Job(audio=LOUD, app_name="Code", gen=p.state.generation())
    session.finish(job)
    t0 = time.monotonic()
    p._process(job, session)
    assert time.monotonic() - t0 < 1.0
    assert p.cleaner.calls == [("Nine ten eleven twelve thirteen fourteen fifteen sixteen. "
                                "Seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three. And the rest.")]
    assert pasted[0].startswith("ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT. Nine ten")


def test_a_password_field_at_release_makes_the_dictation_private(monkeypatch, tmp_path):
    p, state, _ = make_pipeline(monkeypatch, tmp_path, "x")
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: True)
    session = PasteSession(1, 0.0, "Code", {})                  # never seen by a pass: the worker was busy
    p._paste_session = session
    p.submit(LOUD, "Code", state.generation())
    assert session.hidden and session.job.private
    gone = PasteSession(2, 0.0, "Code", {})
    gone.hidden = True
    gone.give_up()                                              # ended before the release arrived
    p._paste_session = gone
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: False)
    p.submit(LOUD, "Code", state.generation())
    queued = p.jobs_q.get_nowait()
    assert isinstance(queued, Job) and queued.private


def test_released_in_another_app_stops_cleaning_the_parts_at_once(monkeypatch, tmp_path):
    p, _, _ = make_pipeline(monkeypatch, tmp_path, "So I was thinking we could go. And more.", front="Slack")
    cleaned = []
    session = PasteSession(1, 0.0, "Code", {})
    session.add_part("So I was thinking we could go.")
    session._clean = lambda raw, before: (cleaned.append(raw), (raw, "local"))[1]
    job = Job(audio=LOUD, app_name="Slack", gen=p.state.generation())
    session.finish(job)
    p._process(job, session)
    assert session.closed
    queued = session.add_part("Something said later and cut off.")
    assert queued.done.is_set() and cleaned == []


def test_a_reply_far_longer_than_its_piece_is_not_pasted(monkeypatch, tmp_path):
    p, _, pasted = make_pipeline(monkeypatch, tmp_path, "So I was thinking we could go to the game. Talk soon.")
    session, job = released_session(p, [("So I was thinking we could go to the game.",
                                         "So I was thinking we could go to the game.")])
    p.cleaner.clean = lambda text, app_name="unknown", **kw: (
        "So I was thinking we could go to the game. " + text if text == "Talk soon." else text)   # echoes its context
    p._process(job, session)
    session.close()
    assert pasted == ["So I was thinking we could go to the game. Talk soon."]


def test_no_passes_for_a_pill_that_must_stay_empty():
    mic, ears = Mic(), Ears()
    session = PasteSession(mic.rec_id, 0.0, "Code", {}, split=False)
    session.hidden = True                                       # a password field from the start
    t = threading.Thread(target=parts.run, args=(session,), kwargs={
        "recorder": mic, "transcriber": ears, "poll_s": 0.001}, daemon=True)
    t.start()
    mic.n = 5 * SR
    time.sleep(0.1)
    assert ears.windows == []
    release(session, t)


# ---- fixes from the final review

def test_a_number_restated_on_its_own_counts_as_a_restart():
    from dictum.parts import plan_reuse, restarts

    assert restarts("45. So we need more chairs") and restarts("Fifty. So we need more chairs")
    whole = "We have about 40 people coming to the event on Saturday. 45. So we need more chairs."
    assert plan_reuse(whole, ["We have about 40 people coming to the event on Saturday."], [True])[0] == 0


def test_a_restart_between_two_kept_parts_is_judged_on_the_whole_transcript():
    from dictum.parts import plan_reuse

    raws = ["I'm gonna meet the team at the office on Tuesday.", "Wednesday and yeah it was sick and we had fun."]
    whole = ("I'm gonna meet the team at the office on Tuesday. Wednesday. And yeah it was sick and we had fun. "
             "See you all there tomorrow.")
    assert plan_reuse(whole, raws, [True, True])[0] == 0


def test_plain_cues_and_cues_after_an_interjection_are_recognised():
    from dictum.parts import corrects_last

    for opening in ("Non, mercredi à trois heures", "Nein, am Mittwoch um drei", "Não, na quarta às três",
                    "Attends, mercredi", "Espera, el miércoles", "Aspetta, mercoledì", "Warte, am Mittwoch",
                    "Oh wait, Wednesday at three", "Oh no, Wednesday", "Okay wait, Wednesday", "Well no, Wednesday"):
        assert corrects_last(opening), opening
    assert not corrects_last("No one came to the party")
    assert not corrects_last("Nobody knew the answer")


def test_a_full_stop_goes_back_after_symbols_too():
    from dictum.parts import with_end_mark

    assert with_end_mark("We grew by 5%.", "we grew by 5%") == "we grew by 5%."
    assert with_end_mark("It was 20°.", "it was 20°") == "it was 20°."
    assert with_end_mark("Great job.", "great job 🎉") == "great job 🎉."
    assert with_end_mark("And then,", "and then,") == "and then,"            # a deliberate continuation


def test_sign_currency_and_decimal_point_stay_part_of_a_number():
    from dictum.parts import word_key

    assert word_key("-$5") != word_key("$5") and word_key("$5") == "$5"
    assert word_key(".5") != word_key("5")
    assert word_key("–5") == word_key("-5") == "-5"


def test_a_password_field_at_release_is_private_even_without_a_session(monkeypatch, tmp_path):
    p, state, _ = make_pipeline(monkeypatch, tmp_path, "x")
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: True)
    p.submit(LOUD, "Code", state.generation())
    assert p.jobs_q.get_nowait().private


def test_release_does_not_wait_for_a_part_that_could_never_be_kept(monkeypatch, tmp_path):
    p, _, _pasted = make_pipeline(monkeypatch, tmp_path,
                                 "Then baby we go to the shop after that. And then we go home again tonight.")
    go = threading.Event()
    session = PasteSession(1, 0.0, "Code", {})
    first = session.add_part("Then maybe we go to the shop after that.")    # the release transcript differs
    first.text, first.tier = first.raw, "local"
    first.done.set()
    session._clean = lambda raw, before: (go.wait(2), (raw, "local"))[1]
    session.add_part("And then we go home again tonight.")                  # being cleaned at release
    job = Job(audio=LOUD, app_name="Code", gen=p.state.generation())
    session.finish(job)
    t0 = time.monotonic()
    p._process(job, session)
    go.set()
    assert time.monotonic() - t0 < 0.5
    assert p.cleaner.calls == ["Then baby we go to the shop after that. And then we go home again tonight."]


def test_no_cutting_with_ai_cleanup_off(monkeypatch, tmp_path):
    p, _, _ = make_pipeline(monkeypatch, tmp_path, "x")
    p.recorder = Mic()
    p.config.cleanup_enabled, p.config.overlay_words, p.config.overlay = False, False, True
    p.begin_paste()
    assert not any(isinstance(j, PasteSession) for j in list(p.jobs_q.queue))
    p.config.overlay_words = True                     # words still shown: a session, but nothing is cut
    p.begin_paste()
    sessions = [j for j in list(p.jobs_q.queue) if isinstance(j, PasteSession)]
    assert sessions and not sessions[-1].split


# ---- Shift mid-recording (paste as heard): no more parts go to the model

def test_no_part_is_sent_to_the_cleanup_model_once_shift_is_down():
    mic, ears = Mic(), Ears()
    cleaned, shift = [], threading.Event()

    def clean(raw, before):
        cleaned.append(raw)
        return raw, "local"

    session = PasteSession(mic.rec_id, 0.0, "Code", {})
    t = threading.Thread(target=parts.run, args=(session,), kwargs={
        "recorder": mic, "transcriber": ears, "clean": clean, "poll_s": 0.001, "raw": shift.is_set}, daemon=True)
    t.start()
    talk(mic, session, 2.0)
    shift.set()                          # Shift goes down mid-recording
    deadline = time.monotonic() + 2
    while session._clean is not None and time.monotonic() < deadline:
        time.sleep(0.001)
    wait_parts(session)
    sent = list(cleaned)
    talk(mic, session, LENGTH)
    release(session, t)
    assert cleaned == sent and session.split is False
    assert all(p.text is None for p in session.parts[len(sent):])


def test_stop_cleaning_drops_the_waiting_parts_and_a_part_added_later_is_not_cleaned():
    started, go = threading.Event(), threading.Event()
    cleaned = []

    def slow(raw, before):
        started.set()
        go.wait(2)
        cleaned.append(raw)
        return raw, "local"

    session = PasteSession(1, 0.0)
    session._clean = slow
    session.add_part("One two three four five six seven eight.")
    assert started.wait(2)
    queued = session.add_part("Nine ten eleven twelve thirteen fourteen fifteen sixteen.")
    session.stop_cleaning()
    later = session.add_part("Seventeen eighteen nineteen twenty twenty one.")
    go.set()
    assert queued.done.wait(2) and later.done.wait(2) and queued.text is None and later.text is None
    time.sleep(0.05)
    assert cleaned == ["One two three four five six seven eight."]     # only the one already in flight


def test_the_pipeline_cleaner_callback_sends_nothing_once_shift_is_down(monkeypatch, tmp_path):
    p, _, _ = make_pipeline(monkeypatch, tmp_path, "x")
    p.cleaner.calls.clear()
    p.state.raw = True
    p.recorder = Mic()
    session = PasteSession(7, 0.0, "Code", {})
    session.finish(Job(audio=LOUD, app_name="Code", gen=p.state.generation()))
    p._run_paste(session)
    session._clean("Some words that were heard.", "")
    assert p.cleaner.calls == []
