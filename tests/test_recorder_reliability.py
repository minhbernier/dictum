"""Recorder hooks for crash recovery and mic-quality notices."""
import numpy as np

import dictum.recorder as rec
from dictum import micquality
from dictum.recorder import Recorder


import pytest


@pytest.fixture(autouse=True)
def no_device_scan(monkeypatch):
    monkeypatch.setattr(rec, "pick_input_device", lambda pref="auto": None)


class Stream:
    def __init__(self, **kw):
        self.kw = kw

    def start(self): ...
    def abort(self): ...
    def close(self): ...
    def stop(self): ...


def make(monkeypatch, names, pref="auto", device=1, notices=None):
    """names: what device_name() will answer on each call, in order."""
    monkeypatch.setattr(rec.sd, "InputStream", Stream)
    monkeypatch.setattr(rec.sd, "_terminate", lambda: None)
    monkeypatch.setattr(rec.sd, "_initialize", lambda: None)
    monkeypatch.setattr(rec.threading.Thread, "start", lambda self: None)
    monkeypatch.setattr(rec, "pick_input_device", lambda p="auto": device)
    monkeypatch.setattr(rec.sd, "query_devices", lambda idx=None: {"name": names[0], "default_samplerate": 16000.0})
    monkeypatch.setattr(micquality, "input_kind",
                        lambda name, idx=None, rate=None, reader=None: "bluetooth" if "AirPods" in name else "built-in")
    got = [] if notices is None else notices
    r = Recorder(pref, on_notice=got.append)
    monkeypatch.setattr(Recorder, "device_name", lambda self: names[0])
    return r, got


def test_bluetooth_notice_on_open_and_again_only_for_a_changed_device(monkeypatch):
    names = ["AirPods Pro"]
    r, got = make(monkeypatch, names)
    r.open()
    assert len(got) == 1 and "AirPods Pro" in got[0] and "Bluetooth" in got[0]
    r.start()
    r.discard()
    r.reopen()                       # same device again: nothing new
    assert len(got) == 1
    names[0] = "AirPods Max"
    r.reopen()
    assert len(got) == 2 and "AirPods Max" in got[1]


def test_a_built_in_mic_says_nothing(monkeypatch):
    r, got = make(monkeypatch, ["MacBook Pro Microphone"])
    r.open()
    r.reopen()
    assert got == []


def test_a_missing_input_device_is_announced_exactly_once(monkeypatch):
    r, got = make(monkeypatch, ["MacBook Pro Microphone"], pref="Yeti", device=None)
    r.open()
    r.reopen()
    assert len(got) == 1 and "Yeti" in got[0]


def test_without_on_notice_nothing_is_checked(monkeypatch):
    r, _ = make(monkeypatch, ["AirPods Pro"])
    r.on_notice = None
    called = []
    monkeypatch.setattr(micquality, "input_kind", lambda *a, **k: called.append(1) or "bluetooth")
    r.open()
    assert called == []


def test_a_notice_that_raises_does_not_stop_the_mic(monkeypatch):
    r, _ = make(monkeypatch, ["AirPods Pro"])
    r.on_notice = lambda m: 1 / 0
    r.open()
    assert r._stream is not None


def test_wake_lag_is_recorded_per_recording_and_bounded(monkeypatch):
    r = Recorder.__new__(Recorder)
    import threading
    r._recording, r._lock = threading.Event(), threading.Lock()
    r._chunks, r._rec_id, r._n = [], 0, 0
    r._resting, r._watch = False, None
    clock = [100.0]
    monkeypatch.setattr(rec.time, "monotonic", lambda: clock[0])
    ids = []
    for i in range(10):
        r.start()
        ids.append(r.rec_id)
        clock[0] += 0.2 + i * 0.01
        r._append(np.zeros(160, dtype=np.float32))
        r._append(np.zeros(160, dtype=np.float32))      # only the first block counts
        clock[0] += 1
        r.stop()
    assert r.lag_ms(ids[-1]) == __import__("pytest").approx(200 + 90, abs=1)
    assert r.lag_ms(ids[0]) is None                      # only the last 8 are kept
    assert len(r._press_at) <= 8 and len(r._first_at) <= 8
    assert r.lag_ms(9999) is None


class BoomSpool:
    def __getattr__(self, name):
        raise AssertionError("the audio path must never touch the spool: " + name)


def test_append_never_calls_the_spool():
    r = Recorder("auto")
    r._recording.set()
    r.spool = BoomSpool()
    for _ in range(1000):
        r._append(np.zeros(160, dtype=np.float32), r._rec_id)
    assert r.available(r.rec_id) == 160000


def test_start_false_spools_nothing_and_without_a_spool_stop_is_unchanged():
    class S:
        def __init__(self):
            self.calls = []

        def begin(self, *a):
            self.calls.append("begin")

        def tail(self, *a):
            self.calls.append("tail")

        def drop(self, *a):
            self.calls.append("drop")

    s = S()
    r = Recorder("auto", spool=s)
    r.start(spool=False)
    r._append(np.ones(8000, dtype=np.float32))
    audio = r.stop(trim=False)
    assert "begin" not in s.calls and len(audio) == 8000
    plain = Recorder("auto")          # no spool: today's behaviour
    plain.start()
    plain._append(np.ones(8000, dtype=np.float32))
    assert np.array_equal(plain.stop(trim=False), audio)
    r.start()
    r.discard()
    assert s.calls[-2:] == ["begin", "drop"]


def test_device_name_is_cached_and_never_asks_portaudio_from_another_thread(monkeypatch):
    import threading

    import sounddevice as sd

    calls = []

    def query(*a, **k):
        calls.append(threading.current_thread())
        return {"name": "Built-in", "default_samplerate": 48000.0}

    monkeypatch.setattr(sd, "query_devices", query)
    monkeypatch.setattr(sd.default, "device", (0, 0), raising=False)
    r = Recorder()
    r._cache_device_name()                     # the thread that owns PortAudio, at open/reopen
    asked = len(calls)
    out = []
    t = threading.Thread(target=lambda: out.append(r.device_name()))
    t.start(); t.join()
    assert out == ["Built-in"] and len(calls) == asked
