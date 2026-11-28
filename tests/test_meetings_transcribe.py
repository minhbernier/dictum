"""Meeting transcription tests. Fakes only: no STT model, no mic, no keystrokes."""

from __future__ import annotations

import importlib
import json
import math
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest

from dictum import meetings_transcribe as mt
from dictum.meetings_transcribe import (
    ChunkConfig,
    Hypothesis,
    MergeGapError,
    UnsupportedBackend,
    Word,
)

SR = 16000
CFG = ChunkConfig()


def write_pcm(path, samples: int, ramp: bool = False) -> None:
    """Write int16 LE mono PCM in bounded blocks; ramp gives unique sample values."""
    with open(path, "wb") as fh:
        left = samples
        block = 0
        while left:
            n = min(SR, left)
            if ramp:
                values = (np.arange(block * SR, block * SR + n, dtype=np.int32)
                          % 32767).astype("<i2")
            else:
                values = np.zeros(n, dtype="<i2")
            fh.write(values.tobytes())
            left -= n
            block += 1


class CountingTranscriber:
    """Returns adaptive fake words; counts model loads and backend calls."""

    def __init__(self, words=()) -> None:
        self.words = list(words)
        self.loads = 0
        self.calls = 0
        self.offsets: list[float] = []

    def load(self) -> None:
        self.loads += 1

    def transcribe_words(self, audio: np.ndarray, offset_s: float = 0.0):
        self.calls += 1
        self.offsets.append(offset_s)
        start = round(offset_s * SR)
        end = start + len(audio)
        return [types.SimpleNamespace(text=w.text, start=w.start_s, end=w.end_s)
                for w in self.words
                if start <= round(w.start_s * SR) < end]


def one_chunk(index: int, start_s: float, end_s: float, words,
              boundary_s: float) -> Hypothesis:
    return Hypothesis(index, start_s, end_s, boundary_s, tuple(words))


def test_chunk_spans_and_exact_left_context(tmp_path):
    pcm = tmp_path / "mic.pcm"
    write_pcm(pcm, 90 * SR, ramp=True)
    chunks = list(mt.iter_chunks(pcm, CFG))

    assert [round(c.start_s, 3) for c in chunks] == [0, 28, 56, 84]
    assert [round(c.end_s, 3) for c in chunks] == [30, 58, 86, 90]
    assert [c.boundary_s for c in chunks] == [28, 56, 84, math.inf]
    for c in chunks:
        feed = max(0, round(c.start_s * SR) - round(CFG.left_context_s * SR))
        assert c.feed_start_s == pytest.approx(feed / SR)
        assert len(c.audio) == round(c.end_s * SR) - feed
        expected = ((np.arange(feed, feed + len(c.audio), dtype=np.int32) % 32767)
                    / 32767.0)
        np.testing.assert_allclose(c.audio, expected)


def test_last_chunk_clipped(tmp_path):
    pcm = tmp_path / "mic.pcm"
    write_pcm(pcm, 65 * SR, ramp=True)
    chunks = list(mt.iter_chunks(pcm, CFG))

    assert len(chunks) == 3
    last = chunks[-1]
    assert last.start_s == pytest.approx(56.0)
    assert last.end_s == pytest.approx(65.0)
    assert last.boundary_s == math.inf
    assert last.feed_start_s == pytest.approx(51.0)
    assert len(last.audio) == 14 * SR  # 5 s context + 9 s of remaining audio
    expected_last = ((65 * SR - 1) % 32767) / 32767.0
    assert last.audio[-1] == pytest.approx(expected_last)


def test_peak_fake_audio_is_one_chunk(tmp_path, monkeypatch):
    pcm = tmp_path / "mic.pcm"
    write_pcm(pcm, 95 * SR)
    real_frombuffer = np.frombuffer
    sizes: list[int] = []

    def spy(buffer, **kwargs):
        sizes.append(len(buffer))
        return real_frombuffer(buffer, **kwargs)

    monkeypatch.setattr(mt.np, "frombuffer", spy)
    chunks = list(mt.iter_chunks(pcm, CFG))

    assert len(chunks) == 4
    limit = int((CFG.chunk_s + CFG.left_context_s) * SR)
    assert max(len(c.audio) for c in chunks) <= limit
    assert max(sizes) <= limit * 2  # bytes read, never the whole 95 s file


def test_model_loaded_once_and_one_pass_per_chunk(tmp_path):
    pcm = tmp_path / "mic.pcm"
    write_pcm(pcm, 65 * SR)
    transcriber = CountingTranscriber()
    seen: list[Hypothesis] = []
    chunks = list(mt.iter_chunks(pcm, CFG))

    mt.transcribe_chunks(iter(chunks), transcriber, CFG, seen.append)

    assert transcriber.loads == 1
    assert transcriber.calls == len(chunks)
    assert [h.chunk_index for h in seen] == [c.index for c in chunks]
    assert transcriber.offsets == [c.feed_start_s for c in chunks]
    assert all(isinstance(w, Word) for h in seen for w in h.words)


def test_unsupported_backend_fails_before_loading():
    class WhisperLike:
        def load(self):
            raise AssertionError("must not load a backend without word timings")

        def transcribe(self, audio):
            return "no word timings"

    with pytest.raises(UnsupportedBackend, match="transcribe_words"):
        mt.transcribe_chunks([], WhisperLike(), CFG, lambda _h: None)


def test_overlap_duplicate_emitted_once():
    # Boundary jitter: both hypotheses claim the same word at 28.5 s.
    shared = Word("shared", 28.5, 29.0)
    per_chunk = [
        one_chunk(0, 0, 30, [Word("lead", 0, 1), Word("filler", 1, 28.5), shared], 29.0),
        one_chunk(1, 28, 58, [shared, Word("tail", 29.0, 30.0)], 56.0),
    ]
    merged = mt.merge_overlapping(per_chunk, CFG)

    assert [w.text for w in merged] == ["lead", "filler", "shared", "tail"]
    assert merged[2].start_s == pytest.approx(28.5)
    assert merged[2].end_s == pytest.approx(29.0)


def test_straddling_word_once_with_continuous_coverage():
    straddling = Word("straddle", 27.5, 28.5)
    per_chunk = [
        one_chunk(0, 0, 30,
                  [Word("one", 27.0, 27.5), straddling, Word("dropped", 28.5, 29.0)], 28.0),
        one_chunk(1, 28, 58,
                  [straddling, Word("three", 28.5, 29.0), Word("four", 29.0, 30.0)], 56.0),
    ]
    merged = mt.merge_overlapping(per_chunk, CFG)

    assert [w.text for w in merged] == ["one", "straddle", "three", "four"]
    assert sum(w.text == "straddle" for w in merged) == 1
    for previous, word in zip(merged, merged[1:]):
        assert word.start_s - previous.end_s <= CFG.eps_s


def test_overlap_only_word_emitted_by_next_chunk():
    overlap_word = Word("overlap", 28.5, 29.0)
    tail = Word("tail", 29.0, 30.0)
    per_chunk = [
        one_chunk(0, 0, 30,
                  [Word("spans_boundary", 27.0, 28.5), overlap_word, tail], 28.0),
        one_chunk(1, 28, 58, [overlap_word, tail, Word("next", 30.0, 31.0)], 56.0),
    ]
    merged = mt.merge_overlapping(per_chunk, CFG)

    assert [w.text for w in merged] == ["spans_boundary", "overlap", "tail", "next"]
    assert sum(w.text == "overlap" for w in merged) == 1


def test_an_ordinary_pause_is_kept_and_only_an_overlap_is_an_error():
    # Real word timings leave 50-300 ms between words; that is silence, not a lost word.
    paused = mt.merge_overlapping(
        [one_chunk(0, 0, 30, [Word("hello", 0, 0.4), Word("world", 0.6, 1.0)], math.inf)], CFG)
    assert [w.text for w in paused] == ["hello", "world"]
    assert paused[1].start_s - paused[0].end_s == pytest.approx(0.2)
    records = mt.words_to_records(paused, CFG)
    assert len(records) == 1                       # well under segment_gap_s
    with pytest.raises(MergeGapError, match="overlap"):
        mt.merge_overlapping([one_chunk(0, 0, 30, [Word("a", 0, 10), Word("b", 9.5, 11)],
                                        math.inf)], CFG)


def test_boundary_jitter_emits_the_same_word_once_but_keeps_repetitions():
    # The two passes time the boundary word 28.50 and 28.56: still one word.
    per_chunk = [
        one_chunk(0, 0, 30, [Word("shared", 28.50, 29.0)], 29.0),
        one_chunk(1, 28, 58, [Word("shared", 28.56, 29.0), Word("next", 29.0, 30.0)], 56.0),
    ]
    assert [w.text for w in mt.merge_overlapping(per_chunk, CFG)] == ["shared", "next"]
    # Two genuine "go"s spoken 0.6 s apart in one chunk are not the same word twice.
    repeats = [Word("go", 1.0, 1.4), Word("go", 2.0, 2.4)]
    assert [w.text for w in mt.merge_overlapping(
        [one_chunk(0, 0, 30, repeats, math.inf)], CFG)] == ["go", "go"]


def test_intra_chunk_duplicate_empty_chunk_and_out_of_order_words():
    a = Word("a", 0.0, 1.0)
    b_long = Word("b", 1.0, 2.0)
    b_short = Word("b", 1.0, 1.8)
    c = Word("c", 2.0, 3.0)
    per_chunk = [
        one_chunk(0, 0, 30, [c, b_short, a, b_long], 28.0),
        one_chunk(1, 28, 58, [], 56.0),
    ]
    merged = mt.merge_overlapping(per_chunk, CFG)

    assert merged == [a, b_long, c]
    assert per_chunk[0].words[0] is c  # pure: inputs untouched


def test_ten_minutes_yield_no_duplicates_and_no_gaps(tmp_path):
    pcm = tmp_path / "ten_minutes.pcm"
    write_pcm(pcm, 600 * SR)
    words = [Word(f"w{i}", i * 4800 / SR, (i + 1) * 4800 / SR) for i in range(2000)]
    transcriber = CountingTranscriber(words)
    seen: list[Hypothesis] = []

    mt.transcribe_chunks(mt.iter_chunks(pcm, CFG), transcriber, CFG, seen.append)
    merged = mt.merge_overlapping(seen, CFG)

    assert len(merged) == len(words)
    assert len({(w.start_s, w.text) for w in merged}) == len(words)
    assert [w.text for w in merged] == [w.text for w in words]
    for previous, word in zip(merged, merged[1:]):
        assert word.start_s - previous.end_s <= CFG.eps_s


@pytest.fixture
def meetings_stub(monkeypatch):
    """Use the real meetings.py when present, otherwise a minimal fake contract."""
    try:
        return importlib.import_module("dictum.meetings")
    except ImportError:
        pass
    module = types.ModuleType("dictum.meetings")

    @dataclass
    class TranscriptRecord:
        start_s: float
        end_s: float
        speaker: str | None
        text: str
        words: list | None = None

        def to_jsonl(self) -> dict:
            return {"start_s": self.start_s, "end_s": self.end_s,
                    "speaker": self.speaker, "text": self.text}

    class Status:
        TRANSCRIBING = "transcribing"
        TRANSCRIBED = "transcribed"
        FAILED = "failed"

    module.TranscriptRecord = TranscriptRecord
    module.Status = Status
    module.MEETINGS_DIR = "meetings"
    monkeypatch.setitem(sys.modules, "dictum.meetings", module)
    return module


def test_words_to_records_groups_on_segment_gap(meetings_stub):
    words = [Word("a", 0.0, 1.0), Word("b", 1.1, 2.0), Word("c", 3.0, 4.0)]
    records = mt.words_to_records(words, CFG)

    assert len(records) == 2
    assert records[0].text == "a b"
    assert (records[0].start_s, records[0].end_s) == pytest.approx((0.0, 2.0))
    assert records[0].speaker is None
    assert records[1].text == "c"
    assert json.loads(records[0].to_jsonl())["text"] == "a b"
    assert json.loads(records[0].to_jsonl())["words"][0]["text"] == "a"


class FakeStore:
    def __init__(self, root, pcm_path):
        self.root = root
        self.pcm_path = pcm_path
        self.statuses: list[tuple[object, str | None]] = []
        self.records: list = []

    def load_meta(self, id):
        return types.SimpleNamespace(pcm_path=str(self.pcm_path))

    def set_status(self, id, status, error=None):
        self.statuses.append((status, error))

    def append_transcript(self, id, records):
        self.records.extend(records)
        return len(records)


def test_transcribe_meeting_writes_only_through_store(tmp_path, meetings_stub):
    pcm = tmp_path / "mic.pcm"
    write_pcm(pcm, 35 * SR)
    words = [Word("hello", 0.0, 0.5), Word("world", 0.5, 1.0)]
    store = FakeStore(tmp_path, pcm)
    progress: list[str] = []

    mt.transcribe_meeting(store, "m1", CountingTranscriber(words), CFG, progress.append)

    assert [getattr(s, "value", s) for s, _ in store.statuses] == [
        "transcribing", "transcribed"]
    assert [r.text for r in store.records] == ["hello world"]
    assert len(progress) == 2


def test_transcribe_meeting_marks_failure(tmp_path, meetings_stub):
    store = FakeStore(tmp_path, tmp_path / "missing.pcm")

    with pytest.raises(FileNotFoundError):
        mt.transcribe_meeting(store, "m2", CountingTranscriber(), CFG)

    assert getattr(store.statuses[-1][0], "value", store.statuses[-1][0]) == "failed"
    assert store.statuses[-1][1]
    assert not store.records


def test_transcribe_meeting_with_real_store(tmp_path):
    from dictum.meetings import Meetings, Status

    store = Meetings(root=tmp_path / "meetings")
    mid = store.start()
    store.append_audio(mid, np.zeros(35 * SR, dtype="<i2"))
    store.stop(mid)
    words = [Word("hello", 0.0, 0.5), Word("world", 0.5, 1.0)]

    mt.transcribe_meeting(store, mid, CountingTranscriber(words), CFG)

    assert store.load_meta(mid).status is Status.transcribed
    records = store.load_transcript(mid)
    assert [r.text for r in records] == ["hello world"]
    assert records[0].words[0]["text"] == "hello"

    bad_id = store.start()
    store.stop(bad_id)
    (tmp_path / "meetings" / bad_id / "mic.pcm").unlink()
    with pytest.raises(FileNotFoundError):
        mt.transcribe_meeting(store, bad_id, CountingTranscriber(), CFG)
    assert store.load_meta(bad_id).status is Status.failed
    assert store.load_meta(bad_id).error


def test_retranscribing_does_not_append_the_transcript_twice(tmp_path):
    from dictum.meetings import Meetings

    store = Meetings(root=tmp_path / "meetings")
    mid = store.start()
    store.append_audio(mid, np.zeros(35 * SR, dtype="<i2"))
    store.stop(mid)
    transcriber = CountingTranscriber([Word("hello", 0.0, 0.5)])

    mt.transcribe_meeting(store, mid, transcriber, CFG)
    calls = transcriber.calls
    mt.transcribe_meeting(store, mid, transcriber, CFG)

    assert transcriber.calls == calls                 # no second backend pass
    assert [r.text for r in store.load_transcript(mid)] == ["hello"]
