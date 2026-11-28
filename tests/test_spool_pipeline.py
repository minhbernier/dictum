"""The pipeline's side of the audio spool: delete when the text lands, keep on failure, recover."""
import numpy as np

from dictum import pipeline as pipeline_mod
from dictum.config import Config
from dictum.pipeline import Pipeline, RecoverJob
from dictum.spool import Spool, to_pcm
from dictum.state import AppState

LOUD = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 0.5).astype(np.float32)


class Tr:
    def __init__(self, text="hello there"):
        self.text = text

    def transcribe(self, audio, sample_rate=16000):
        if isinstance(self.text, Exception):
            raise self.text
        return self.text


class Cl:
    last_tier = "regex"

    def clean(self, text, app_name="unknown", **kw):
        if isinstance(Cl.boom, Exception):
            raise Cl.boom
        return text

    boom = None


class Rec:
    """The part of the Recorder the pipeline talks to."""

    def __init__(self):
        self.rec_id = 7
        self.calls = []

    def spool_done(self, rec_id):
        self.calls.append(("done", rec_id))

    def drop_spool(self, rec_id):
        self.calls.append(("drop", rec_id))

    def spool_keep(self, rec_id):
        self.calls.append(("keep", rec_id))
        return True


def make(monkeypatch, text="hello there", secure=False):
    Cl.boom = None
    p = Pipeline(Tr(text), Cl(), AppState(), Config(), recorder=Rec())
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Code")
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: secure)
    out = {"pasted": [], "notes": [], "copied": []}
    monkeypatch.setattr(pipeline_mod.injector, "inject_checked",
                    lambda t, **kw: out["pasted"].append(t) or pipeline_mod.injector.PasteResult())
    monkeypatch.setattr(pipeline_mod.injector, "copy_only", lambda t: out["copied"].append(t))
    monkeypatch.setattr(pipeline_mod.injector, "notify", lambda title, msg: out["notes"].append(msg))
    monkeypatch.setattr(Pipeline, "_background", staticmethod(lambda fn, *a: fn(*a)))
    return p, out


def run(p, audio=LOUD):
    p.submit(audio, "Code", p.state.generation())
    p._handle(p.jobs_q.get_nowait())


def test_a_normal_dictation_deletes_its_spool_file_once(monkeypatch):
    p, out = make(monkeypatch)
    run(p)
    assert out["pasted"] == ["hello there"]
    assert p.recorder.calls == [("done", 7)]


def test_a_too_quiet_clip_and_an_empty_transcript_also_delete(monkeypatch):
    p, _ = make(monkeypatch)
    run(p, np.zeros(16000, dtype=np.float32))
    assert p.recorder.calls == [("done", 7)]
    p, _ = make(monkeypatch, text="")
    run(p)
    assert p.recorder.calls == [("done", 7)]


def test_a_failed_job_keeps_the_file_and_says_where_to_recover(monkeypatch):
    p, out = make(monkeypatch, text=RuntimeError("model down"))
    run(p)
    assert p.recorder.calls == [("keep", 7)]
    assert out["pasted"] == []
    assert "Recover Last Recording" in out["notes"][0]


def test_a_failed_private_job_deletes_its_file(monkeypatch):
    p, out = make(monkeypatch, text=RuntimeError("boom"), secure=True)
    run(p)
    # dropped at submit (private), and deleted again after the failure: never kept
    assert ("keep", 7) not in p.recorder.calls
    assert ("drop", 7) in p.recorder.calls
    assert "Recover" not in out["notes"][0]


def test_a_private_job_is_dropped_at_submit(monkeypatch):
    p, _ = make(monkeypatch, secure=True)
    p.submit(LOUD, "Code", p.state.generation())
    assert p.recorder.calls == [("drop", 7)]


def test_a_recorder_without_a_spool_changes_nothing(monkeypatch):
    p, out = make(monkeypatch)
    p.recorder = None
    run(p)
    assert out["pasted"] == ["hello there"]


def test_failure_note_is_the_old_one_when_there_is_no_file(monkeypatch):
    p, out = make(monkeypatch, text=RuntimeError("x"))
    p.recorder.spool_keep = lambda rec_id: False
    run(p)
    assert out["notes"] == ["Dictation failed — see log"]


def test_live_session_end_deletes(monkeypatch):
    p, _ = make(monkeypatch)

    class S:
        rec_id = 9
        release_queued = False
        gen = 0
        cancelled = True
        too_quiet = False
        chunk_idle = type("E", (), {"is_set": lambda s: True, "wait": lambda s, t: None})()
        audio_s = 0.0
        chars = 0

    monkeypatch.setattr(Pipeline, "_dictation_over", lambda self, s: None, raising=False)
    p._live_done(S())
    assert ("done", 9) in p.recorder.calls


# ---- recovery ----

def spooled(tmp_path, audio=LOUD):
    sp = Spool(tmp_path / "spool", threaded=False)
    sp.folder.mkdir(mode=0o700)
    path = sp.folder / "rec-1700000000000-1.pcm"
    path.write_bytes(to_pcm([audio]))
    return sp, path


def test_recovery_copies_to_the_clipboard_never_pastes_then_deletes(monkeypatch, tmp_path):
    p, out = make(monkeypatch, text="recovered words")
    monkeypatch.setattr(pipeline_mod.injector, "inject_checked",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("recovery must never paste")))
    p.spool, path = spooled(tmp_path)
    kept = []
    p.history = type("H", (), {"add": lambda self, app, raw, final, audio: kept.append((app, raw, final))})()
    p.recover(str(path))
    p._handle(p.jobs_q.get_nowait())
    assert out["copied"] == ["recovered words"]
    assert kept == [("recovered", "recovered words", "recovered words")]
    assert not path.exists()
    assert any("Recovered" in n for n in out["notes"])


def test_recovery_with_a_raising_transcriber_keeps_the_file(monkeypatch, tmp_path):
    p, out = make(monkeypatch, text=RuntimeError("down"))
    p.spool, path = spooled(tmp_path)
    p._handle(RecoverJob(str(path)))
    assert path.exists() and out["copied"] == []
    assert any("still saved" in n for n in out["notes"])


def test_recovery_with_a_raising_cleaner_keeps_the_file(monkeypatch, tmp_path):
    p, out = make(monkeypatch, text="a long enough sentence that the model would be asked about it, really")
    Cl.boom = RuntimeError("ollama down")
    p.config.skip_model_max_words = 0
    p.spool, path = spooled(tmp_path)
    p._handle(RecoverJob(str(path)))
    assert path.exists() and out["copied"] == []


def test_recovery_of_silence_deletes_and_says_nothing_heard(monkeypatch, tmp_path):
    p, out = make(monkeypatch)
    p.spool, path = spooled(tmp_path, np.zeros(16000, dtype=np.float32))
    p._handle(RecoverJob(str(path)))
    assert not path.exists()
    assert any("Nothing could be heard" in n for n in out["notes"])


def test_recovery_of_only_fillers_leaves_the_clipboard_alone(monkeypatch, tmp_path):
    # [cleanup] drop_empty (control) cleans "Um." to nothing: an empty copy would wipe the clipboard
    p, out = make(monkeypatch, text="Um.")
    p.spool, path = spooled(tmp_path)
    kept = []
    p.history = type("H", (), {"add": lambda self, *a: kept.append(a)})()
    p._background = lambda fn, *a: fn(*a)
    p._handle(RecoverJob(str(path)))
    assert out["copied"] == [] and kept == [] and not path.exists()
    assert any("only filler words" in n for n in out["notes"])
    p, out = make(monkeypatch, text="Um.")
    p.config.drop_empty = False                     # the guard off: recovered as before
    (tmp_path / "off").mkdir()
    p.spool, path = spooled(tmp_path / "off")
    p._handle(RecoverJob(str(path)))
    assert out["copied"] == ["Um."]                 # as heard, not the lone "." it used to leave


# ---- mic-quality hook ----

from dictum.micquality import MicWatch  # noqa: E402

QUIET = (np.sin(np.linspace(0, 440 * 2 * np.pi, 32000)) * 0.0006).astype(np.float32)   # about -66 dBFS


def test_default_pipeline_pastes_exactly_as_before_with_and_without_a_watch(monkeypatch):
    texts = ["hello there", "so this is a longer one, with some words", "ok"]
    for text in texts:
        for audio in (LOUD, QUIET):
            plain, a = make(monkeypatch, text=text)
            run(plain, audio)
            watched, b = make(monkeypatch, text=text)
            watched.micwatch = MicWatch(lambda t, m: b["notes"].append(m), device_name=lambda: "Built-in")
            run(watched, audio)
            assert a["pasted"] == b["pasted"]


def test_near_silent_clip_with_words_is_dropped_only_when_opted_in(monkeypatch):
    p, out = make(monkeypatch)
    p.micwatch = MicWatch(lambda t, m: out["notes"].append(m), device_name=lambda: "Built-in")
    run(p, QUIET)
    assert out["pasted"] == ["hello there"] and any("almost no sound" in n for n in out["notes"])
    p, out = make(monkeypatch)
    p.micwatch = MicWatch(lambda t, m: out["notes"].append(m), device_name=lambda: "Built-in",
                          drop_near_silent=True)
    run(p, QUIET)
    assert out["pasted"] == []
    assert p.recorder.calls == [("done", 7)]            # still cleaned up as a finished job


def test_a_raising_measure_still_pastes(monkeypatch):
    from dictum import micquality

    monkeypatch.setattr(micquality, "measure", lambda audio: 1 / 0)
    p, out = make(monkeypatch)
    p.micwatch = MicWatch(lambda t, m: out["notes"].append(m), device_name=lambda: "Built-in",
                          drop_near_silent=True)
    run(p, QUIET)
    assert out["pasted"] == ["hello there"]


def test_notices_never_contain_the_dictated_words(monkeypatch, caplog):
    p, out = make(monkeypatch, text="zyzzyva quokka")
    p.micwatch = MicWatch(lambda t, m: out["notes"].append(m), device_name=lambda: "Built-in")
    caplog.set_level("DEBUG", logger="dictum")
    run(p, QUIET)
    assert "zyzzyva" not in " ".join(out["notes"]) and "zyzzyva" not in caplog.text


# ---- live mode: a failure keeps the recording, whichever thread gets there first ----

def test_a_live_failure_keeps_the_recording_with_the_real_typer_thread(monkeypatch):
    import threading

    from dictum import live
    from dictum.typer import Typer

    class Poster:
        def post(self, text): ...
        def post_key(self, code): ...

    class LiveRec(Rec):
        def available(self, rec_id):
            return 16000 * 2

        def peek(self, rec_id, start):
            return LOUD

    class Boom:
        def transcribe_words(self, audio, offset_s=0.0):
            raise RuntimeError("speech model failed")

    for _ in range(20):          # the old code lost this race most of the time
        p, out = make(monkeypatch)
        p.recorder = LiveRec()
        ended = threading.Event()
        typer = Typer(Poster(), sleep=lambda _: None, secure_check=lambda: False, front_app=lambda: "Code",
                      on_session_end=lambda s: (p._live_done(s), ended.set()))
        typer.start()
        p.typer, p.transcriber = typer, Boom()
        s = live.LiveSession(1, 7, 0.0, "Code")
        s.finish(LOUD, 1.0)
        p._run_live(s)
        assert ended.wait(5)
        assert ("keep", 7) in p.recorder.calls and ("done", 7) not in p.recorder.calls
        assert any("Recover Last Recording" in n for n in out["notes"])


def test_a_live_session_that_did_not_fail_is_deleted_as_before(monkeypatch):
    p, out = make(monkeypatch)
    monkeypatch.setattr(Pipeline, "_dictation_over", lambda self, s: None, raising=False)

    from dictum import live

    s = live.LiveSession(0, 7, 0.0, "Code")
    s.cancel()
    p._live_done(s)
    assert p.recorder.calls == [("done", 7)] and out["notes"] == []


def test_a_second_recover_click_is_ignored_and_a_gone_file_is_not_a_failure(monkeypatch, tmp_path):
    p, out = make(monkeypatch, text="recovered words")
    p.spool, path = spooled(tmp_path)
    assert p.recover(str(path)) is True
    assert p.recover(str(path)) is False                  # the row is still shown: the click is ignored
    assert p.jobs_q.qsize() == 1
    p._handle(p.jobs_q.get_nowait())
    assert not path.exists() and p.recover(str(path)) is True    # free again once it has run
    p._handle(p.jobs_q.get_nowait())                      # the file is gone: done, not failed
    assert not any("failed" in n for n in out["notes"]) and out["copied"] == ["recovered words"]
