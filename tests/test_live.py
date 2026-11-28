from types import SimpleNamespace

import numpy as np
import pytest

from dictum import live
from dictum.live import (
    SR,
    Agreement,
    LiveSession,
    TextAssembler,
    Word,
    lag_stats,
    run_session,
    simulate,
    wer,
    words_from_tokens,
)


def W(text, start, end=None):
    return Word(text, start, start + 0.3 if end is None else end)


def seq(texts, t0=0.0, step=0.4):
    return [W(t, t0 + i * step) for i, t in enumerate(texts)]


# ---- Agreement ----

def test_first_pass_commits_nothing_second_commits_n_minus_one():
    a = Agreement()
    hyp = seq(["one", "two", "three", "four"])
    assert a.update(hyp) == []
    out = a.update(hyp)
    assert [w.text for w in out] == ["one", "two", "three"]  # never the last word


def test_disagreement_stops_commit():
    a = Agreement()
    a.update(seq(["one", "two", "three", "four"]))
    out = a.update(seq(["one", "TWO", "three", "four", "five"]))
    assert [w.text for w in out] == ["one"]


def test_anchor_dup_case_not_retyped():
    a = Agreement()
    a.committed = seq(["open", "the", "app"])
    last_end = a.committed[-1].end
    # the model re-transcribes "app" starting a hair after last_end
    hyp = [W("the", 0.4), W("app", last_end + 0.02, last_end + 0.3), W("now", last_end + 0.5)]
    assert [w.text for w in a._new_region(hyp)] == ["now"]


def test_anchor_dropped_word_case_is_committed():
    a = Agreement()
    a.committed = seq(["go", "to", "the"])
    last_end = a.committed[-1].end
    hyp = [W("to", 0.4), W("the", 0.8, last_end), W("gym", last_end - 0.1, last_end + 0.3),
           W("around", last_end + 0.4)]
    assert [w.text for w in a._new_region(hyp)] == ["gym", "around"]


def test_anchor_must_be_near_last_commit_not_a_later_repeat():
    a = Agreement()
    a.committed = seq(["the"])
    last_end = a.committed[-1].end
    hyp = [W("the", last_end + 5.0), W("cat", last_end + 5.4)]
    # "the" matches text but is far away -> timestamp fallback keeps both
    assert [w.text for w in a._new_region(hyp)] == ["the", "cat"]


def test_timestamp_fallback_when_no_anchor():
    a = Agreement()
    a.committed = seq(["alpha", "beta"])
    last_end = a.committed[-1].end
    hyp = [W("zzz", 0.0), W("yyy", last_end - 0.5), W("new", last_end), W("words", last_end + 0.4)]
    assert [w.text for w in a._new_region(hyp)] == ["new", "words"]


def test_final_commits_everything_including_last():
    a = Agreement()
    out = a.update(seq(["one", "two"]), final=True)
    assert [w.text for w in out] == ["one", "two"]


def test_window_start_zero_when_fits_in_context():
    a = Agreement()
    assert a.window_start() == 0.0
    a.committed = seq(["a", "b", "c"], step=0.3)
    assert a.window_start() == 0.0


def test_window_start_gap_midpoint():
    a = Agreement(left_context_s=1.0)
    a.committed = [W("a", 0.0, 0.5), W("b", 1.0, 1.4), W("c", 2.0, 2.5), W("d", 3.0, 3.5)]
    # cutoff = 3.5 - 1.0 = 2.5 -> first word with start >= 2.5 is d (i=3)
    assert a.window_start() == pytest.approx((2.5 + 3.0) / 2)


# ---- words_from_tokens ----

def tok(text, start, dur=0.1):
    return SimpleNamespace(text=text, start=start, duration=dur, end=start + dur)


def test_words_from_tokens():
    tokens = [tok(" he", 0.0), tok("llo", 0.1), tok(" wor", 0.5), tok("ld.", 0.6),
              tok(" ", 1.0), tok("again", 1.1), tok(" ", 1.5)]
    ws = words_from_tokens(tokens, offset_s=10.0)
    assert [w.text for w in ws] == ["hello", "world.", "again"]
    assert ws[0].start == pytest.approx(10.0)
    assert ws[0].end == pytest.approx(10.2)
    assert ws[1].end == pytest.approx(10.7)
    assert ws[2].start == pytest.approx(11.1)


# ---- TextAssembler ----

def test_assembler_spacing():
    asm = TextAssembler()
    assert asm.render(seq(["hello", "there"])) == "hello there"
    assert asm.render(seq(["friend"])) == " friend"


def test_assembler_drops_fillers():
    assert TextAssembler().render(seq(["um,"])) == ""
    assert TextAssembler().render(seq(["Um,", "so"])) == "so"


def test_assembler_lowercases_a_common_word_capitalised_mid_sentence():
    # 2026-11-01: "it would matter, But like I don't" (a held pause mark resolved to ",")
    assert TextAssembler().render(seq(["matter,", "But", "like"])) == "matter, but like"
    assert TextAssembler().render(seq(["so", "Like", "this"])) == "so like this"
    # sentence starts, names and "I" keep their capital
    assert TextAssembler().render(seq(["done.", "But", "then"])) == "done. But then"
    assert TextAssembler().render(seq(["But", "why"])) == "But why"
    assert TextAssembler().render(seq(["ask,", "Claude", "I", "mean"])) == "ask, Claude I mean"
    asm = TextAssembler()
    assert asm.render(seq(["really?"])) + asm.render(seq(["So"])) == "really? So"


def test_assembler_filler_sentence_end():
    asm = TextAssembler()
    assert asm.render(seq(["think", "um."])) == " think".lstrip() + "."
    asm2 = TextAssembler()
    assert asm2.render(seq(["done.", "um."])) == "done."


# ---- simulate ----

class OracleTranscriber:
    def __init__(self, words, margin=0.3):
        self.words, self.margin = words, margin

    def transcribe_words(self, audio, offset_s=0.0):
        hi = offset_s + len(audio) / SR - self.margin
        return [w for w in self.words if w.end <= hi and w.start >= offset_s]


TRUE = [W(t, 0.5 + i * 0.5, 0.5 + i * 0.5 + 0.3)
        for i, t in enumerate(["this", "is", "a", "long", "enough", "sentence", "to", "cross", "several", "windows", "okay"])]
TRUE[-1] = W("okay.", TRUE[-1].start, TRUE[-1].end)


def test_simulate_matches_full_text():
    audio = np.zeros(int((TRUE[-1].end + 1.0) * SR), dtype=np.float32)
    res = simulate(OracleTranscriber(TRUE), audio)
    assert res["live"] == res["full"] == " ".join(w.text for w in TRUE)
    p50, p95 = lag_stats(res["full_words"], res["words"], res["release_t"])
    assert np.isfinite(p50) and np.isfinite(p95)
    assert res["passes"] > 3


def test_wer():
    assert wer("a b c", "a b c") == 0.0
    assert wer("Hello, world", "hello world") == 0.0
    assert wer("a b c d", "a x c") == pytest.approx(0.5)
    assert wer("", "") == 0.0


# ---- run_session ----

class FakeRecorder:
    def __init__(self):
        self.n = 0

    def available(self, rec_id):
        self.n += int(0.5 * SR)
        return self.n

    def peek(self, rec_id, start):
        return np.zeros(max(self.n - start, 0), dtype=np.float32)


class ScriptTranscriber:
    def __init__(self, words):
        self.words = words
        self.calls = 0

    def transcribe_words(self, audio, offset_s=0.0):
        self.calls += 1
        return list(self.words)


class FakeTyper:
    def __init__(self):
        self.fed, self.ended = [], 0

    def feed(self, session, text):
        self.fed.append(text)

    def end(self, session):
        self.ended += 1


def loud(seconds=1.0):
    return (np.sin(np.linspace(0, 440 * 2 * np.pi, int(SR * seconds))) * 0.5).astype(np.float32)


def test_run_session_types_and_finishes():
    words = seq(["hello", "brave", "world"], step=0.2)
    s = LiveSession(1, 1, 0.0, "App")
    typer = FakeTyper()
    tr = ScriptTranscriber(words)
    s.finish(loud(), 1.0)  # finished up front: skips loop, runs the final pass
    run_session(s, recorder=FakeRecorder(), transcriber=tr, typer=typer)
    assert "".join(typer.fed) == "hello brave world"
    assert typer.ended == 1 and tr.calls == 1


def test_run_session_live_passes_then_final():
    import threading
    words = seq(["hello", "brave", "world"], step=0.2)
    s = LiveSession(1, 1, 0.0, "App")
    typer = FakeTyper()
    tr = ScriptTranscriber(words)
    done = threading.Event()

    def on_pass():
        if s.passes >= 2:  # after two live passes, release
            s.finish(loud(), 1.0)
            done.set()

    run_session(s, recorder=FakeRecorder(), transcriber=tr, typer=typer, on_pass=on_pass)
    assert "".join(typer.fed) == "hello brave world"
    assert s.passes >= 2 and typer.ended == 1
    assert len(s.commit_lags) == 3


def test_run_session_cancel_stops_feeding():
    words = seq(["hello", "brave", "world"], step=0.2)
    s = LiveSession(1, 1, 0.0, "App")
    typer = FakeTyper()

    def on_pass():
        s.cancel()

    run_session(s, recorder=FakeRecorder(), transcriber=ScriptTranscriber(words), typer=typer,
                on_pass=on_pass)
    assert typer.fed == [] and typer.ended == 1


def test_run_session_too_quiet():
    s = LiveSession(1, 1, 0.0, "App")
    typer = FakeTyper()
    s.finish(np.zeros(SR, dtype=np.float32), 1.0)
    run_session(s, recorder=FakeRecorder(), transcriber=ScriptTranscriber([]), typer=typer)
    assert s.too_quiet and typer.fed == [] and typer.ended == 1


def test_run_session_ends_typer_on_exception():
    class Boom:
        def transcribe_words(self, *a, **k):
            raise RuntimeError("x")

    s = LiveSession(1, 1, 0.0, "App")
    typer = FakeTyper()
    s.finish(loud(), 1.0)
    with pytest.raises(RuntimeError):
        run_session(s, recorder=FakeRecorder(), transcriber=Boom(), typer=typer)
    assert typer.ended == 1


def test_module_constants():
    assert live.MIN_NEW_S == 0.4


def test_newest_word_commits_after_trailing_silence():
    from dictum.live import Agreement, Word
    a = Agreement()
    hyp = [Word("how", 0.0, 0.3), Word("running?", 0.4, 0.9)]
    assert a.update(hyp, audio_end=1.0) == []                       # first sighting: nothing agreed
    assert [w.text for w in a.update(hyp, audio_end=1.2)] == ["how"]  # newest still held: 0.3 s silence
    assert [w.text for w in a.update([hyp[1]], audio_end=1.6)] == ["running?"]  # 0.7 s silence: commit


def test_newest_word_still_held_while_speaking():
    from dictum.live import Agreement, Word
    a = Agreement()
    hyp = [Word("how", 0.0, 0.3), Word("run", 0.4, 0.9)]
    a.update(hyp, audio_end=1.0)
    assert [w.text for w in a.update(hyp, audio_end=1.1)] == ["how"]


# ---- pause marks ----

def _pause_commit(a, words, end):
    """Two agreeing passes ending in >= TRAIL_SILENCE_S of silence commit everything."""
    from dictum.live import Word
    hyp = [Word(t, i * 0.4, i * 0.4 + 0.3) for i, t in enumerate(words)]
    a.update(hyp, audio_end=end)
    return a.update(hyp, audio_end=end)


def test_period_at_a_pause_is_dropped_when_speech_continues_the_sentence():
    from dictum.live import Agreement, TextAssembler, Word
    a, asm = Agreement(), TextAssembler()
    typed = asm.render(_pause_commit(a, ["water", "specifically", "Denver."], 2.0))
    assert typed == "water specifically Denver"                   # mark held, not typed
    resumed = [Word("Denver", 0.8, 1.1), Word("during", 2.2, 2.5), Word("winter", 2.6, 2.9),
               Word("months", 3.0, 3.3)]
    a.update(resumed, audio_end=3.4)
    typed += asm.render(a.update(resumed, audio_end=3.4))
    assert typed == "water specifically Denver during winter"


def test_period_kept_when_the_next_pass_still_ends_the_sentence_there():
    from dictum.live import Agreement, TextAssembler, Word
    a, asm = Agreement(), TextAssembler()
    typed = asm.render(_pause_commit(a, ["that's", "it."], 2.0))
    resumed = [Word("it.", 0.4, 0.7), Word("Next", 2.2, 2.5), Word("thing", 2.6, 2.9),
               Word("here", 3.0, 3.3)]
    a.update(resumed, audio_end=3.4)
    typed += asm.render(a.update(resumed, audio_end=3.4))
    assert typed == "that's it. Next thing"


def test_comma_kept_when_confirmed_and_question_mark_never_held():
    from dictum.live import Agreement, TextAssembler, Word
    a, asm = Agreement(), TextAssembler()
    typed = asm.render(_pause_commit(a, ["so", "yeah,"], 2.0))
    resumed = [Word("yeah,", 0.4, 0.7), Word("anyway", 2.2, 2.5), Word("ok", 2.6, 2.9)]
    a.update(resumed, audio_end=3.0)
    typed += asm.render(a.update(resumed, audio_end=3.0))
    assert typed == "so yeah, anyway"
    a2 = Agreement()
    assert [w.text for w in _pause_commit(a2, ["you", "there?"], 2.0)] == ["you", "there?"]
    assert a2.held_mark == ""


def test_held_mark_typed_at_release_when_nothing_follows():
    from dictum.live import Agreement, TextAssembler
    a, asm = Agreement(), TextAssembler()
    typed = asm.render(_pause_commit(a, ["all", "done."], 2.0))
    typed += asm.render(a.update([], final=True))
    assert typed == "all done."


def test_abbreviations_and_ellipses_at_a_pause_are_left_alone():
    from dictum.live import Agreement
    for word in ("U.S.", "Dr.", "so...", "etc."):
        a = Agreement()
        assert [w.text for w in _pause_commit(a, ["like", word], 2.0)][-1] == word
        assert a.held_mark == ""


def test_live_hidden_session_diverts_secure_even_after_leaving_password_field():
    from dictum.live import LiveSession
    from dictum.typer import Typer

    typed, copied_secure, copied_plain, notes = [], [], [], []
    typer = Typer(
        poster=typed.append,
        front_app=lambda: "Notes",
        secure_check=lambda: False,          # focus already left the password field
        copy_secure=copied_secure.append,
        copy_text=copied_plain.append,
        notify=lambda *a: notes.append(a),
    )
    s = LiveSession(gen=1, rec_id=1, pressed_at=0.0, app_name="Notes")
    s.hidden = True                          # started in a password field
    s.full_text.append("secret pass")
    typer._type_chunk(s, "secret pass")
    typer._finish(s)
    assert typed == [] and s.diverted == "secure"
    assert copied_secure == ["secret pass"] and copied_plain == []

    # Even if focus changed to another app, a hidden session still uses expiring copy_secure
    copied_secure.clear()
    copied_plain.clear()
    s2 = LiveSession(gen=2, rec_id=2, pressed_at=0.0, app_name="Notes")
    s2.hidden = True
    s2.diverted = "focus"
    s2.full_text.append("secret two")
    typer._finish(s2)
    assert copied_secure == ["secret two"] and copied_plain == []


def test_live_emit_strips_control_chars_in_terminals():
    from dictum.live import LiveSession, TextAssembler, Word, _emit

    fed = []
    class StubTyper:
        def feed(self, session, text):
            fed.append(text)

    s = LiveSession(gen=1, rec_id=1, pressed_at=0.0, app_name="Terminal")
    asm = TextAssembler()
    _emit(s, asm, [Word("echo", 0.0, 0.2)], StubTyper(), lambda: 0.25)
    _emit(s, asm, [Word("hi\x1b[31m\nrm", 0.3, 0.5)], StubTyper(), lambda: 0.55)
    assert len(fed) == 2 and fed[0] == "echo"
    assert fed[1].startswith(" ") and "\x1b" not in fed[1] and "\n" not in fed[1]
