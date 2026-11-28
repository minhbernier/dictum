"""The Neural Engine speech backend, tested against a fake helper (no model, no Swift)."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from dictum import asrhelper, config
from dictum.asrhelper import AneTranscriber, AppleTranscriber

FAKE = Path(__file__).parent / "fixtures" / "fake_asr_helper.py"


class FakeFallback:
    def __init__(self):
        self.loaded = 0
        self.calls = []

    def load(self):
        self.loaded += 1

    def touch(self):
        pass

    def transcribe(self, audio, sample_rate=16000):
        self.calls.append("t")
        return "from fallback"

    def transcribe_words(self, audio, offset_s=0.0):
        self.calls.append("w")
        return []


def ane(monkeypatch, mode="normal", tmp_path=None, **kw):
    monkeypatch.setenv("FAKE_ASR_MODE", mode)
    if tmp_path is not None:
        monkeypatch.setenv("FAKE_ASR_STATE", str(tmp_path / "state"))
    fb = FakeFallback()
    t = AneTranscriber("ultra", helper_path=str(FAKE), argv_prefix=[sys.executable],
                       fallback_factory=lambda: fb, **kw)
    t.fb = fb
    return t


def audio(seconds=1.0):
    return np.zeros(int(16000 * seconds), dtype=np.float32)


@pytest.fixture
def t(monkeypatch):
    x = ane(monkeypatch)
    x.load()
    yield x
    x.close()


def test_ready_handshake_then_words_carry_the_offset(t):
    words = t.transcribe_words(audio(1.0), offset_s=2.0)
    assert [(w.text, w.start, w.end) for w in words] == [("Hello,", 2.0, 2.2), ("n16000.", 2.3, 2.5)]
    assert t.ready_info["argv"][:2] == ["--model", "ultra"] and "--offline" in t.ready_info["argv"]


def test_transcribe_keeps_the_punctuation_the_helper_wrote(t):
    assert t.transcribe(audio(1.0)) == "Hello, n16000."


def test_audio_under_a_tenth_of_a_second_never_reaches_the_helper(monkeypatch):
    x = ane(monkeypatch)                      # never loaded: a request would have to start it
    assert x.transcribe(audio(0.05)) == "" and x.transcribe_words(audio(0.05), 1.0) == []
    assert x._proc is None


def test_wrong_sample_rate_is_an_error(t):
    with pytest.raises(ValueError):
        t.transcribe(audio(1.0), sample_rate=44100)


def test_a_helper_that_dies_mid_request_is_restarted_and_the_request_retried(monkeypatch, tmp_path):
    x = ane(monkeypatch, "die-first", tmp_path)
    x.load()
    first = x._proc
    assert x.transcribe(audio(1.0)) == "Hello, n16000."
    assert x._proc is not first and x.fb.calls == []
    x.close()


def test_a_helper_that_keeps_dying_hands_over_to_the_fallback_and_says_so(monkeypatch, tmp_path, caplog):
    x = ane(monkeypatch, "die-always", tmp_path)
    x.load()
    with caplog.at_level("WARNING"):
        assert x.transcribe(audio(1.0)) == "from fallback"
    assert any("ane: helper" in r.message for r in caplog.records)
    assert x.transcribe(audio(1.0)) == "from fallback" and x._proc is None   # stays on the fallback
    assert x.fb.loaded == 1


def test_a_helper_that_never_answers_is_killed_not_waited_on(monkeypatch):
    x = ane(monkeypatch, "hang", reply_timeout_base=0.4, reply_timeout_per_s=0.0)
    x.load()
    proc = x._proc
    t0 = time.monotonic()
    assert x.transcribe(audio(1.0)) == "from fallback"
    assert time.monotonic() - t0 < 6
    assert proc.poll() is not None
    time.sleep(0.2)
    assert not [th for th in threading.enumerate() if th.name.startswith("asr-reader") and th.is_alive()]


def test_two_threads_each_get_their_own_reply(t):
    got = {}

    def run(secs):
        got[secs] = t.transcribe(audio(secs))

    threads = [threading.Thread(target=run, args=(s,)) for s in (1.0, 2.0, 3.0, 4.0)]
    [x.start() for x in threads]
    [x.join(20) for x in threads]
    assert got == {s: f"Hello, n{int(16000 * s)}." for s in (1.0, 2.0, 3.0, 4.0)}


def test_touch_pings_the_helper_and_never_raises(t):
    t.touch()
    t.close()
    t.touch()           # nothing running: a keep-warm must not start a model or fail


def test_missing_helper_falls_back_with_a_clear_log_line(monkeypatch, tmp_path, caplog):
    fb = FakeFallback()
    x = AneTranscriber("ultra", helper_path=str(tmp_path / "nope"), fallback_factory=lambda: fb)
    with caplog.at_level("WARNING"):
        x.load()
    assert "ane: helper not found" in caplog.text and "fluid" in caplog.text
    assert x.transcribe(audio()) == "from fallback" and fb.loaded == 1


def test_model_not_downloaded_falls_back_and_names_setup_ane(monkeypatch, caplog):
    x = ane(monkeypatch, "no-model")
    with caplog.at_level("WARNING"):
        x.load()
    assert "setup-ane" in caplog.text
    assert x.transcribe(audio()) == "from fallback"


def test_a_helper_that_never_gets_ready_times_out(monkeypatch, caplog):
    x = ane(monkeypatch, "slow-start", load_timeout=0.5)
    with caplog.at_level("WARNING"):
        x.load()
    assert "did not get ready" in caplog.text and x._proc is None


def test_the_helpers_stderr_is_never_copied_into_the_log(monkeypatch, caplog):
    x = ane(monkeypatch, "noisy")
    with caplog.at_level("DEBUG"):
        x.load()
        x.transcribe(audio())
        time.sleep(0.3)
    x.close()
    assert "SECRET-DICTATED-WORDS" not in caplog.text
    assert "load 12ms" in caplog.text            # its own prefixed numbers line is kept


def test_the_helper_stops_when_the_app_closes_its_end(t):
    proc = t._proc
    t.close()
    assert proc.poll() is not None


def test_apple_engine_passes_engine_and_locale(monkeypatch):
    monkeypatch.setattr(asrhelper.platform, "mac_ver", lambda: ("26.1", ("", "", ""), ""))
    monkeypatch.setenv("FAKE_ASR_MODE", "normal")
    x = AppleTranscriber("en-US", helper_path=str(FAKE), argv_prefix=[sys.executable],
                         fallback_factory=FakeFallback)
    x.load()
    argv = x.ready_info["argv"]
    assert argv[argv.index("--engine") + 1] == "apple" and argv[argv.index("--locale") + 1] == "en-US"
    assert "--model" not in argv
    x.close()


def test_apple_engine_with_empty_locale_leaves_the_choice_to_the_system(monkeypatch):
    monkeypatch.setattr(asrhelper.platform, "mac_ver", lambda: ("26.0", ("", "", ""), ""))
    monkeypatch.setenv("FAKE_ASR_MODE", "normal")
    x = AppleTranscriber("", helper_path=str(FAKE), argv_prefix=[sys.executable], fallback_factory=FakeFallback)
    x.load()
    assert "--locale" not in x.ready_info["argv"]
    x.close()


def test_apple_engine_before_macos_26_says_so_and_falls_back(monkeypatch, caplog):
    monkeypatch.setattr(asrhelper.platform, "mac_ver", lambda: ("15.4", ("", "", ""), ""))
    fb = FakeFallback()
    x = AppleTranscriber("en-US", helper_path=str(FAKE), argv_prefix=[sys.executable], fallback_factory=lambda: fb)
    with caplog.at_level("WARNING"):
        x.load()
    assert "macOS 26" in caplog.text and x._proc is None and x.transcribe(audio()) == "from fallback"


def test_helper_lookup_prefers_the_config_path_then_the_app_then_the_build_folder(tmp_path):
    p = tmp_path / "dictum-asr"
    p.write_text("x")
    assert asrhelper.find_helper(str(p)) == str(p)
    assert asrhelper.find_helper(str(tmp_path / "gone"), search=[]) is None
    q = tmp_path / "second"
    q.write_text("x")
    assert asrhelper.find_helper("", search=[tmp_path / "none", q]) == str(q)


def test_make_transcriber_picks_the_right_model_name():
    from dictum.transcriber import FLUID_MODEL, make_transcriber

    assert make_transcriber("parakeet-ane", FLUID_MODEL).model_name == "ultra"
    assert make_transcriber("parakeet-ane", "v3").model_name == "v3"
    assert make_transcriber("parakeet-ane", "/nonexistent").model_name == "ultra"
    assert make_transcriber("fluid", "ultra").model_name == FLUID_MODEL
    assert make_transcriber("parakeet", "v3").model_name != "v3"
    assert isinstance(make_transcriber("apple", FLUID_MODEL, locale="en-US"), AppleTranscriber)


def test_make_transcriber_passes_the_configured_helper_path():
    from dictum.transcriber import make_transcriber

    assert make_transcriber("parakeet-ane", "ultra", helper="/x/dictum-asr")._helper_config == "/x/dictum-asr"


def test_setup_runs_the_helper_in_download_mode(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("FAKE_ASR_MODE", "normal")
    ran = []
    monkeypatch.setattr(asrhelper.subprocess, "call", lambda cmd, **kw: ran.append(cmd) or 0)
    assert asrhelper.setup_helper("ultra", str(FAKE)) == 0
    assert ran[0][-3:] == ["--download", "--model", "ultra"]
    assert asrhelper.setup_helper("ultra", str(tmp_path / "gone")) == 1
    assert "not found" in capsys.readouterr().out


def test_doctor_line_reports_helper_and_platform(tmp_path):
    cfg = config.Config()
    assert asrhelper.doctor_lines(cfg) == []                  # default backend: say nothing
    cfg.stt_backend = "parakeet-ane"
    cfg.stt_ane_helper = str(tmp_path / "gone")
    assert "not found" in asrhelper.doctor_lines(cfg)[0]
    cfg.stt_ane_helper = str(FAKE)
    assert "found" in asrhelper.doctor_lines(cfg)[0] and "not found" not in asrhelper.doctor_lines(cfg)[0]


def test_an_error_reply_falls_back_for_that_clip_and_warns(monkeypatch, caplog):
    x = ane(monkeypatch, "error")
    x.load()
    with caplog.at_level("WARNING"):
        assert x.transcribe(audio()) == "from fallback"
        assert x.transcribe_words(audio()) == []
    assert x.fb.calls == ["t", "w"]
    assert x.fb.loaded == 1                       # loaded once, reused
    assert x._fb is None                          # the helper itself is still in use
    assert "could not transcribe this clip" in caplog.text
    x.close()


def test_a_good_reply_never_touches_the_fallback(t):
    assert t.transcribe(audio()).startswith("Hello")
    assert t.fb.loaded == 0


def test_strict_mode_stops_instead_of_swapping_engines(monkeypatch, tmp_path):
    x = ane(monkeypatch, "error", strict=True)
    x.load()
    with pytest.raises(RuntimeError):
        x.transcribe(audio())
    x.close()
    y = AneTranscriber("ultra", helper_path=str(tmp_path / "nope"), strict=True)
    with pytest.raises(RuntimeError, match="helper not found"):
        y.load()


def test_a_tilde_path_is_expanded_and_a_relative_path_made_absolute(monkeypatch, tmp_path):
    (tmp_path / "bin").mkdir()
    h = tmp_path / "bin" / "dictum-asr"
    h.write_text("x")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert asrhelper.find_helper("~/bin/dictum-asr") == str(h.resolve())
    monkeypatch.chdir(tmp_path)
    assert asrhelper.find_helper("bin/dictum-asr") == str(h.resolve())
    assert asrhelper.find_helper("~/missing") is None


def test_apple_missing_model_names_the_apple_setup_command(monkeypatch, caplog):
    monkeypatch.setattr(asrhelper.platform, "mac_ver", lambda: ("26.0", ("", "", ""), ""))
    monkeypatch.setenv("FAKE_ASR_MODE", "no-model")
    fb = FakeFallback()
    x = AppleTranscriber("en-US", helper_path=str(FAKE), argv_prefix=[sys.executable], fallback_factory=lambda: fb)
    with caplog.at_level("WARNING"):
        x.load()
    assert "dictum setup-ane --apple" in caplog.text
    assert "the en-US model" in caplog.text


def test_setup_ane_follows_the_configured_backend_and_ignores_model_case(monkeypatch):
    from dictum import __main__ as m
    calls = []
    monkeypatch.setattr(asrhelper, "setup_helper", lambda *a, **k: calls.append((a, k)) or 0)
    cfg = config.Config()
    cfg.stt_backend, cfg.stt_model = "apple", "V3"
    monkeypatch.setattr(config.Config, "load", classmethod(lambda c: cfg))
    monkeypatch.setattr(sys, "argv", ["dictum", "setup-ane"])
    with pytest.raises(SystemExit):
        m.main()
    assert calls[-1][1]["apple"] is True
    cfg.stt_backend = "parakeet-ane"
    with pytest.raises(SystemExit):
        m.main()
    assert calls[-1][0][0] == "v3" and calls[-1][1]["apple"] is False


def test_the_helper_next_to_the_running_bundle_is_found_first(monkeypatch, tmp_path):
    import importlib.util                                 # conftest empties default_search for the suite
    spec = importlib.util.spec_from_file_location("dictum.asrhelper_fresh", asrhelper.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    app = tmp_path / "Dictum.app"
    (app / "Contents/MacOS").mkdir(parents=True)
    h = app / "Contents/MacOS/dictum-asr"
    h.write_text("")
    monkeypatch.setenv("DICTUM_APP", str(app))
    assert fresh.default_search()[0] == h
    assert fresh.find_helper("") == str(h)


def test_the_helper_is_read_through_a_buffer(t):
    import io
    assert isinstance(t._proc.stdout, io.BufferedReader)


def test_a_helper_that_died_while_idle_is_back_after_the_next_keep_warm(t):
    t._proc.kill()
    t._proc.wait()
    old = t._proc
    t.touch()
    assert t._proc is not None and t._proc is not old and t._proc.poll() is None
    assert t.transcribe(audio(1.0)) == "Hello, n16000." and t.fb.loaded == 0
