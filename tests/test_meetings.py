"""Storage tests for the meetings subsystem.

Fakes only: no speech model, no microphone, no keystrokes, no network. Every write goes
to tmp_path, and both clocks are injected or monkeypatched.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dictum import meetings as M
from dictum.meetings import Meetings, Status, TranscriptRecord, new_meeting


class Clock:
    """Deterministic stand-in for time.time."""

    def __init__(self, start: float = 1000.0, step: float = 0.0) -> None:
        self.now = start
        self.step = step

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        return value


@pytest.fixture
def store(tmp_path: Path) -> Meetings:
    return Meetings(root=tmp_path / "meetings")


def test_new_meeting_meta_shape_clocks_and_perms(monkeypatch) -> None:
    mono = iter([5_000_000_000, 5_250_000_000])
    monkeypatch.setattr(M, "_mono_now", lambda: next(mono))

    meta = new_meeting(source="mic", clock=Clock(1000.0, 0.25))

    assert meta.schema_version == 1
    assert len(meta.id) == 32
    assert meta.source == "mic"
    assert meta.status is Status.recording
    assert meta.wall_start_ns == 1_000_000_000_000
    assert meta.mono_start_ns == 5_000_000_000
    assert meta.wall_end_ns is None and meta.mono_end_ns is None and meta.duration_s is None
    assert meta.sample_rate == 16_000 and meta.channels == 1
    assert meta.backend is None and meta.error is None and meta.transcript_lines == 0
    assert meta.is_partial is True

    folder = M._default_root() / meta.id
    assert folder.stat().st_mode & 0o777 == 0o700
    for name in ("meta.json", "mic.pcm", "transcript.jsonl"):
        assert (folder / name).stat().st_mode & 0o777 == 0o600
    assert (folder / "mic.pcm").read_bytes() == b""
    assert (folder / "transcript.jsonl").read_bytes() == b""

    saved = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert set(saved) == {
        "schema_version", "id", "source", "status", "wall_start_ns", "mono_start_ns",
        "wall_end_ns", "mono_end_ns", "duration_s", "sample_rate", "channels",
        "backend", "transcript_lines", "error",
    }
    assert saved["status"] == "recording"
    assert saved["id"] == meta.id


def test_new_meeting_import_source(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(M, "MEETINGS_DIR", tmp_path / "other" / "meetings")
    meta = new_meeting(source="import", clock=Clock(42.0))
    assert meta.source == "import"
    assert (tmp_path / "other" / "meetings" / meta.id / "meta.json").is_file()
    with pytest.raises(ValueError):
        new_meeting(source="bogus", clock=Clock(1.0))


def test_stop_sets_end_stamps_and_duration(store, monkeypatch) -> None:
    mono = iter([1_000_000_000, 1_400_000_000])
    monkeypatch.setattr(M, "_mono_now", lambda: next(mono))
    monkeypatch.setattr(M, "_wall_now", lambda: 2_000_000_000_000)

    mid = store.start()
    assert store.load_meta(mid).status is Status.recording

    done = store.stop(mid)
    assert done.wall_end_ns == 2_000_000_000_000
    assert done.mono_end_ns == 1_400_000_000
    assert done.duration_s == pytest.approx(0.4)
    assert done.status is Status.stopped
    assert done.is_partial is False
    assert store.load_meta(mid).duration_s == pytest.approx(0.4)

    # A second stop must not move the stamps.
    assert store.stop(mid).wall_end_ns == done.wall_end_ns
    assert store.stop(mid).duration_s == done.duration_s


def test_append_audio_is_append_only_int16_le(store) -> None:
    mid = store.start()
    store.append_audio(mid, np.array([0.0, 1.0, -1.0, 0.5], dtype=np.float32))
    store.append_audio(mid, np.array([-0.5, 0.25], dtype=np.float32))

    path = store.root / mid / "mic.pcm"
    raw = path.read_bytes()
    assert len(raw) % 2 == 0  # int16 samples: an odd byte count means a torn write
    assert np.frombuffer(raw, dtype="<i2").tolist() == [0, 32767, -32767, 16384, -16384, 8192]
    assert path.stat().st_mode & 0o777 == 0o600

    # In-range and out-of-range floats are clipped; int16 input passes through.
    store.append_audio(mid, np.array([2.0, -2.0], dtype=np.float32))
    store.append_audio(mid, np.array([-32768, 32767], dtype=np.int16))
    assert np.frombuffer(path.read_bytes(), dtype="<i2").tolist()[-4:] == [
        32767, -32767, -32768, 32767,
    ]


def test_transcript_roundtrip_torn_tail_and_meta_count(store) -> None:
    mid = store.start()
    words = [{"text": "hello", "start_s": 0.0, "end_s": 0.5}]
    first = TranscriptRecord(0.0, 1.0, None, "hello", words)
    second = TranscriptRecord(1.0, 2.0, "speaker-a", "world")

    parsed = json.loads(first.to_jsonl())
    assert parsed["start_s"] == 0.0 and parsed["speaker"] is None
    assert parsed["text"] == "hello" and parsed["words"] == words
    assert first.to_jsonl().endswith("\n")

    assert store.append_transcript(mid, [first, second]) == 2
    path = store.root / mid / "transcript.jsonl"
    assert path.stat().st_mode & 0o777 == 0o600
    assert store.load_meta(mid).transcript_lines == 2
    assert [json.loads(line)["text"] for line in path.read_text().splitlines()] == [
        "hello", "world",
    ]

    # Simulate a kill mid-write: a final line with no closing brace or newline.
    with open(path, "ab") as f:
        f.write(b'{"start_s": 2.0, "end_s"')
    assert store.append_transcript(mid, [TranscriptRecord(2.0, 3.0, None, "after")]) == 1
    assert [r.text for r in store.load_transcript(mid)] == ["hello", "world", "after"]
    assert store.load_meta(mid).transcript_lines == 3
    # Two valid lines, the sealed torn fragment on its own line, then the new record.
    assert path.read_bytes().count(b"\n") == 4
    assert b'{"start_s": 2.0, "end_s"\n' in path.read_bytes()


def test_kill_after_n_appends_leaves_readable_files(store) -> None:
    mid = store.start()
    for i in range(5):
        store.append_audio(mid, np.full(8, 0.1 * (i + 1), dtype=np.float32))
        store.append_transcript(mid, [TranscriptRecord(i, i + 1, None, f"line {i}")])
    # Nothing calls stop(): this is what a killed recording looks like on disk.

    raw = (store.root / mid / "mic.pcm").read_bytes()
    assert len(raw) % 2 == 0
    assert np.frombuffer(raw, dtype="<i2").size == 40  # 5 chunks x 8 samples
    for line in (store.root / mid / "transcript.jsonl").read_text().splitlines():
        json.loads(line)  # every complete line parses
    assert [r.text for r in store.load_transcript(mid)] == [f"line {i}" for i in range(5)]
    assert store.load_meta(mid).status is Status.recording


def test_list_skips_bad_folders_and_sorts_newest_first(store) -> None:
    ids = [store.start() for _ in range(3)]
    # Pin wall_start_ns so the sort order is deterministic without patching global time.
    for mid, wall in zip(ids, (3_000, 1_000, 2_000)):
        path = store.root / mid / "meta.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["wall_start_ns"] = wall
        path.write_text(json.dumps(meta), encoding="utf-8")

    torn = store.root / ids[1] / "transcript.jsonl"
    with open(torn, "ab") as f:
        f.write(b'{"start_s": 1.0, "end_s"')
    (store.root / "not-a-meeting").mkdir()  # a folder with no meta at all

    found = store.list()
    assert [meta.id for meta in found] == [ids[0], ids[2], ids[1]]
    assert [meta.wall_start_ns for meta in found] == [3_000, 2_000, 1_000]
    assert store.load_transcript(ids[1]) == []


def test_failed_os_replace_keeps_prior_meta(store, monkeypatch) -> None:
    mid = store.start()
    before = (store.root / mid / "meta.json").read_bytes()

    def boom(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(M.os, "replace", boom)
    with pytest.raises(OSError):
        store.set_status(mid, Status.transcribed, backend="fake-asr")

    assert (store.root / mid / "meta.json").read_bytes() == before
    assert store.load_meta(mid).status is Status.recording
    assert store.load_meta(mid).backend is None
    assert list((store.root / mid).glob(".meta-*.tmp")) == []


def test_set_status_lifecycle_and_fields(store) -> None:
    mid = store.start()
    assert store.set_status(mid, "stopped").status is Status.stopped
    assert store.set_status(mid, Status.transcribing, backend="fake-asr").backend == "fake-asr"
    transcription = store.set_status(mid, Status.transcribed, transcript_lines=7)
    assert transcription.transcript_lines == 7
    assert store.set_status(mid, Status.summarized).status is Status.summarized

    failed = store.set_status(store.start(), Status.failed, error="killed")
    assert failed.status is Status.failed and failed.error == "killed"
    with pytest.raises(ValueError):
        store.set_status(mid, "not-a-status")


def test_rm_deletes_folder(store) -> None:
    mid = store.start()
    folder = store.root / mid
    assert folder.is_dir()
    store.rm(mid)
    assert not folder.exists()
    store.rm(mid)  # idempotent


def test_ids_are_validated(store) -> None:
    for bad in ("../etc", "nope", "0" * 31, "0" * 33):
        with pytest.raises(ValueError):
            store.rm(bad)
        with pytest.raises(ValueError):
            store.load_meta(bad)
