import logging
import time

import numpy as np
import pytest

from dictum import micquality as mq
from dictum.micquality import Level, MicWatch, Notices, findings, input_kind, measure
from dictum.recorder import trim_silence

SR = 16000


def tone(seconds, amp=0.1, start=0.0, total=None):
    """Silence, then a (varying) tone burst, so frame levels differ like speech does."""
    total = total if total is not None else start + seconds
    a = np.zeros(int(total * SR), dtype=np.float32)
    t = np.arange(int(seconds * SR)) / SR
    burst = amp * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    a[int(start * SR): int(start * SR) + len(burst)] = burst
    return a


def noise(seconds, amp):
    return (np.random.default_rng(1).standard_normal(int(seconds * SR)) * amp).astype(np.float32)


# ---- measure ----

def test_speech_from_sample_zero_has_zero_lead():
    lv = measure(tone(1.0, 0.1, total=2.0))
    assert lv.lead_ms == 0.0 and lv.seconds == pytest.approx(2.0)


def test_a_burst_after_silence_has_that_lead_and_trim_leaves_the_pad():
    raw = tone(1.0, 0.1, start=0.4, total=2.0)
    assert 380 <= measure(raw).lead_ms <= 420
    lead = measure(trim_silence(raw)).lead_ms
    assert 60 <= lead <= 100          # trim_silence keeps 3 x 30 ms: if this changes, retune CLIPPED_LEAD_MS


def test_levels_in_dbfs():
    lv = measure(noise(2.0, 10 ** (-60 / 20)))
    assert lv.speech_dbfs == pytest.approx(-60, abs=2)
    loud = measure(tone(1.0, 0.5, total=1.2))
    assert -20 < loud.speech_dbfs < -5


def test_a_600_second_clip_is_bounded():
    audio = np.zeros(600 * SR, dtype=np.float32)
    t0 = time.perf_counter()
    lv = measure(audio)
    assert time.perf_counter() - t0 < 0.05
    assert lv.seconds == pytest.approx(600)


def test_empty_and_tiny_clips_do_not_raise():
    assert measure(np.zeros(0, dtype=np.float32)).speech_dbfs < -100
    assert measure(np.ones(10, dtype=np.float32)).lead_ms == 0.0


# ---- device kind ----

def test_transport_codes_map():
    assert input_kind("X", None, reader=lambda n, i: "bluetooth") == "bluetooth"
    assert input_kind("X", None, reader=lambda n, i: "built-in") == "built-in"


def test_the_coreaudio_codes_are_translated():
    assert mq._TRANSPORT["blue"] == "bluetooth" and mq._TRANSPORT["blea"] == "bluetooth"
    assert mq._TRANSPORT["bltn"] == "built-in" and mq._TRANSPORT["usb "] == "usb"


def boom(name, idx):
    raise OSError("no CoreAudio")


def test_name_fallback_when_coreaudio_fails():
    assert input_kind("AirPods Pro", 3, reader=boom) == "bluetooth"
    assert input_kind("MacBook Pro Microphone", 1, reader=boom) == "built-in"
    assert input_kind("Scarlett 2i2 USB", 1, reader=boom) == "usb"
    assert input_kind("Generic Mic", 1, 48000, reader=boom) == "other"
    assert input_kind("Generic Mic", 1, 16000, reader=boom) == "bluetooth"
    assert input_kind("Generic Mic", 1, reader=lambda n, i: None) == "other"


def test_the_real_coreaudio_reader_never_raises_through_input_kind(monkeypatch):
    # whatever this machine has, input_kind answers with one of the four kinds
    assert input_kind("no such device 12345", None) in ("built-in", "bluetooth", "usb", "other")


# ---- findings: each rule fires exactly at its threshold ----

def lv(speech, lead=500, noise_=-80, seconds=3.0):
    return Level(speech, noise_, lead, seconds)


def kinds(f):
    return [k for k, _ in f]


def test_low_volume_threshold_and_length():
    assert "low_volume" in kinds(findings(lv(mq.LOW_DBFS - 0.1), None, 3))
    assert "low_volume" not in kinds(findings(lv(mq.LOW_DBFS), None, 3))
    assert "low_volume" not in kinds(findings(lv(-50, seconds=1.0), None, 3))      # too short to judge
    assert "(input volume 12%)" in dict(findings(lv(-50), None, 3, 12))["low_volume"]


def test_near_silent_needs_words_and_the_threshold():
    assert "near_silent" in kinds(findings(lv(mq.NEAR_SILENT_DBFS - 0.1), None, 1))
    assert "near_silent" not in kinds(findings(lv(mq.NEAR_SILENT_DBFS - 0.1), None, 0))
    assert "near_silent" not in kinds(findings(lv(mq.NEAR_SILENT_DBFS), None, 5))


def test_clipped_start_is_never_a_warning():
    start = lv(-25, lead=mq.CLIPPED_LEAD_MS, noise_=-60)
    for wake in (None, 149, 150, 900):
        assert findings(start, wake, 3) == [("clipped_start", "")]       # log only, whatever the wake time
        sent = []
        assert Notices(lambda t, m: sent.append(m)).feed(findings(start, wake, 3), "A", 3.0) == []
        assert sent == []
    assert findings(lv(-25, lead=mq.CLIPPED_LEAD_MS + 10, noise_=-60), 400, 3) == []   # speech starts later
    assert findings(lv(-25, lead=0, noise_=-28), 400, 3) == []                          # no speech to clip


def test_normal_levels_find_nothing():
    assert findings(lv(-30), 40, 6) == []


# ---- throttle ----

def make_notices():
    sent = []
    return Notices(lambda title, msg: sent.append(msg)), sent


def test_each_cause_and_device_speaks_once_and_a_new_device_rearms():
    n, sent = make_notices()
    f = [("near_silent", "heard nothing")]
    assert n.feed(f, "Mic A", 3.0) == ["near_silent"]
    assert n.feed(f, "Mic A", 3.0) == []
    assert n.feed(f, "Mic B", 3.0) == ["near_silent"]
    assert sent == ["heard nothing", "heard nothing"]


def test_low_volume_needs_three_in_a_row_and_a_good_clip_resets():
    n, sent = make_notices()
    low = [("low_volume", "x")]
    assert n.feed(low, "A", 3.0) == [] and n.feed(low, "A", 3.0) == []
    assert n.feed([], "A", 3.0) == []                    # a good long clip resets the streak
    assert n.feed(low, "A", 3.0) == [] and n.feed(low, "A", 3.0) == []
    assert n.feed(low, "A", 3.0, lambda: 20) == ["low_volume"]
    n.join()
    assert "input volume 20%" in sent[0]
    assert n.feed(low, "A", 3.0) == []                   # once per session


def test_the_volume_read_never_runs_on_the_calling_thread():
    import threading

    sent, seen, done = [], [], threading.Event()

    def slow_volume():
        seen.append(threading.current_thread())
        return 20

    n = Notices(lambda title, msg: (sent.append(msg), done.set()))
    low = [("low_volume", "x")]
    n.feed(low, "A", 3.0)
    n.feed(low, "A", 3.0)
    assert n.feed(low, "A", 3.0, slow_volume) == ["low_volume"]
    assert done.wait(2) and "input volume 20%" in sent[0]
    assert seen and seen[0] is not threading.current_thread()


def test_a_short_clip_neither_counts_nor_resets():
    n, _ = make_notices()
    low = [("low_volume", "x")]
    n.feed(low, "A", 3.0)
    n.feed(low, "A", 3.0)
    n.feed([], "A", 0.8)                                 # too short to say anything
    assert n.feed(low, "A", 3.0) == ["low_volume"]


def test_log_only_findings_are_logged_not_announced(caplog):
    n, sent = make_notices()
    with caplog.at_level(logging.INFO, logger="dictum"):
        assert n.feed([("clipped_start", "")], "A", 3.0) == []
    assert sent == [] and "clipped_start" in caplog.text


def test_warnings_off_is_silent():
    n, sent = make_notices()
    n.enabled = False
    assert n.feed([("near_silent", "x")], "A", 3.0) == [] and sent == []


# ---- MicWatch: the pipeline's hook ----

def watch(**kw):
    sent = []
    w = MicWatch(lambda title, msg: sent.append(msg), device_name=lambda: "Built-in", **kw)
    return w, sent


QUIET = tone(2.0, 0.0006, total=2.0)        # about -66 dBFS
NORMAL = tone(1.0, 0.1, total=2.0)


def test_normal_speech_is_never_touched():
    w, sent = watch(drop_near_silent=True)
    assert w.inspect(NORMAL, "hello there", 1) is False and sent == []


def test_near_silent_with_words_notifies_and_drops_only_when_opted_in():
    w, sent = watch(drop_near_silent=False)
    assert w.inspect(QUIET, "secret words", 1) is False
    assert len(sent) == 1 and "almost no sound" in sent[0]
    w, sent = watch(drop_near_silent=True)
    assert w.inspect(QUIET, "secret words", 1) is True


def test_a_quiet_clip_without_words_is_not_dropped_by_this():
    w, _ = watch(drop_near_silent=True)
    assert w.inspect(QUIET, "", 1) is False


def test_an_analysis_error_never_drops_or_raises():
    w, _ = watch(drop_near_silent=True)
    w.device_name = lambda: 1 / 0
    assert w.inspect(QUIET, "words", 1) is False


def test_notices_and_logs_carry_none_of_the_transcript(caplog):
    w, sent = watch(drop_near_silent=True)
    with caplog.at_level(logging.DEBUG, logger="dictum"):
        w.inspect(QUIET, "zyzzyva quokka", 1)
    assert "zyzzyva" not in " ".join(sent) + caplog.text and "quokka" not in caplog.text


def test_a_slow_waking_mic_with_a_clipped_start_says_nothing():
    w, sent = watch(lag_fn=lambda rec_id: 400.0)
    first_word_cut = tone(1.0, 0.2, total=1.1)
    w.inspect(first_word_cut, "hello", 5)
    assert sent == []


# ---- reports ----

def test_levels_summary_counts_and_handles_none():
    assert "No kept" in mq.levels_summary([])
    out = mq.levels_summary([lv(-30), lv(-50), lv(-58), lv(-25, lead=0, noise_=-60)])
    assert "4 recordings" in out and "would count as quiet:        2" in out
    assert "near-silent:  1" in out and "start looks clipped:         1" in out


def test_mic_lines_for_each_case():
    out = mq.mic_lines("MacBook Pro Microphone", "built-in", 48000, 70, keep_mic_on=True)
    from dictum.doctor import line
    assert out[0] == line("input device", "MacBook Pro Microphone (built-in, 48000 Hz)")
    assert out[1] == line("input volume", "70%") and len(out) == 2
    bt = mq.mic_lines("AirPods Pro", "bluetooth", 16000, 70, keep_mic_on=True)
    assert any("Bluetooth" in line for line in bt)
    low = mq.mic_lines("Mic", "built-in", 48000, 20, keep_mic_on=True)
    assert "low" in low[1]
    unknown = mq.mic_lines("Mic", "other", None, None, keep_mic_on=False)
    assert "unknown" in unknown[1] and any("keep_mic_on" in line for line in unknown)


def test_collect_levels_reads_only_kept_recordings_within_the_window(tmp_path):
    from dictum.history import History

    now = [1_000_000.0]
    h = History(tmp_path, clock=lambda: now[0])
    h.add("Code", "old", "old", tone(1.0, 0.1, total=1.2))
    now[0] += 3 * 86400
    h.add("Code", "new", "new", tone(1.0, 0.3, total=1.2))
    h.add("Code", "no audio", "no audio")
    both = mq.collect_levels(h)
    assert len(both) == 2
    recent = mq.collect_levels(h, days=1, now=now[0])
    assert len(recent) == 1 and recent[0].speech_dbfs > both[1].speech_dbfs


def test_collect_levels_measures_a_restyled_dictations_recording_once(tmp_path):
    # Redo Last As (commands) adds an entry that shares its original's recording
    from dictum.history import History

    h = History(tmp_path)
    h.add("Mail", "hi sam see you at six", "Hi Sam, see you at six.", tone(1.0, 0.2, total=1.2))
    first = h.recent(1)[0]
    h.add("Mail", first.raw, "Dear Sam, I will see you at six.", audio_name=first.audio, kind="redo:formal")
    assert [e.audio for e in h.recent(2)] == [first.audio, first.audio]
    assert len(mq.collect_levels(h)) == 1


def test_doctor_mic_report_without_audio_devices(monkeypatch):
    from dictum import doctor
    from dictum.config import Config

    import sounddevice as sd
    monkeypatch.setattr(sd, "query_devices", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("none")))
    assert doctor.mic_report(Config())[0].startswith(doctor.line("input device", "unknown"))


def test_doctor_mic_report_lists_device_and_volume_and_never_opens_the_mic(monkeypatch):
    import sounddevice as sd

    from dictum import doctor
    from dictum.config import Config

    monkeypatch.setattr("dictum.recorder.pick_input_device", lambda pref="auto": 1)
    monkeypatch.setattr(sd, "query_devices", lambda *a, **k: {"name": "AirPods Pro", "default_samplerate": 16000.0})
    monkeypatch.setattr(mq, "input_volume", lambda: 25)
    monkeypatch.setattr(mq, "record_test_clip", lambda *a: (_ for _ in ()).throw(AssertionError("opened the mic")))
    lines = doctor.mic_report(Config())
    assert lines[0].startswith(doctor.line("input device", "AirPods Pro (bluetooth")) and "25%" in lines[1]
    assert any("Bluetooth" in line for line in lines)


def test_check_mic_records_a_test_clip_and_reports_its_level(monkeypatch, capsys):
    import sounddevice as sd

    from dictum import doctor
    from dictum.config import Config

    monkeypatch.setattr("dictum.recorder.pick_input_device", lambda pref="auto": 1)
    monkeypatch.setattr(sd, "query_devices", lambda *a, **k: {"name": "Mic", "default_samplerate": 48000.0})
    monkeypatch.setattr(mq, "input_volume", lambda: None)
    monkeypatch.setattr(mq, "record_test_clip", lambda idx, seconds=3.0: tone(1.0, 0.1, total=3.0))
    lines = doctor.mic_report(Config(), test_clip=True)
    assert any(line.startswith(doctor.line("input level", "speech")) and "fine" in line for line in lines)
    monkeypatch.setattr(mq, "record_test_clip", lambda idx, seconds=3.0: (_ for _ in ()).throw(OSError("busy")))
    failed = doctor.mic_report(Config(), test_clip=True)
    assert failed[-1] == doctor.line("input level", "could not record a test clip (busy)")


def test_dictum_levels_command_prints_the_summary(monkeypatch, capsys):
    from dictum import __main__ as cli
    from dictum.history import History

    History().add("Code", "hi", "hi", tone(1.0, 0.1, total=1.2))     # the isolated history folder
    monkeypatch.setattr("sys.argv", ["dictum", "levels", "--days", "7"])
    cli.main()
    out = capsys.readouterr().out
    assert "1 recordings" in out and "p50=" in out
