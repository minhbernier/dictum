"""Offline transcription of a recorded meeting: bounded chunks, stable word merge.

The meeting audio is a 16 kHz mono int16 LE PCM file. ``iter_chunks`` reads only one
window at a time (seek + frombuffer), so a ten-minute meeting never lives in memory.
Each chunk is fed to the backend with left context; only words starting in
``[start_s, boundary_s)`` are owned by that chunk. The overlap region belongs to the
next chunk, which re-sees it with its own left context. ``merge_overlapping`` is pure.

Word timings are required: ``whispercpp`` has no ``transcribe_words`` and cannot be
used here. ``live.Word`` uses ``text``/``start``/``end`` rather than ``start_s``/
``end_s``, so this module defines its own :class:`Word` with explicit ``*_s`` names
and adapts backend words in ``transcribe_chunks``.

IMPORTANT: every magnitude in :class:`ChunkConfig` is PROVISIONAL and UNMEASURED.
A measurement pass on real long recordings must replace them (max safe chunk length,
word error rate at boundaries, peak memory). Nothing here claims they are validated.
"""

from __future__ import annotations

import inspect
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

PCM_BYTES_PER_SAMPLE = 2
DEFAULT_SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Word:
    """A backend word with absolute, second-based timestamps."""

    text: str
    start_s: float
    end_s: float


class UnsupportedBackend(RuntimeError):
    """The configured STT backend cannot produce word timestamps."""


class MergeGapError(ValueError):
    """Accepted words overlap or leave a gap larger than the configured epsilon."""


@dataclass(frozen=True)
class ChunkConfig:
    """Provisional, unmeasured chunking/merge settings. See module docstring.

    Invariants: ``0 < overlap_s <= left_context_s < chunk_s``.
    """

    chunk_s: float = 30.0
    left_context_s: float = 5.0
    overlap_s: float = 2.0
    segment_gap_s: float = 0.5
    eps_s: float = 0.02
    # Two passes over the overlap may time the same word slightly differently.
    # Provisional too: the real jitter has to be measured before this is trusted.
    boundary_jitter_s: float = 0.25

    def __post_init__(self) -> None:
        if not (0 < self.overlap_s <= self.left_context_s < self.chunk_s):
            raise ValueError("require 0 < overlap_s <= left_context_s < chunk_s")
        if self.segment_gap_s <= 0:
            raise ValueError("segment_gap_s must be positive")
        if self.eps_s < 0:
            raise ValueError("eps_s must be non-negative")
        if self.boundary_jitter_s < 0:
            raise ValueError("boundary_jitter_s must be non-negative")


@dataclass(frozen=True)
class Chunk:
    """One bounded audio window plus its ownership boundaries.

    ``start_s`` (a_i) is where this chunk's words become authoritative; ``end_s``
    (b_i) is the last audio sample fed to the backend; ``boundary_s`` (a_{i+1}) is
    where the next chunk takes over. The backend sees ``[feed_start_s, end_s]``,
    i.e. ``[a_i - left_context_s, b_i]`` clipped at zero. ``boundary_s`` is
    ``math.inf`` for the final chunk.
    """

    index: int
    start_s: float
    end_s: float
    boundary_s: float
    feed_start_s: float
    audio: np.ndarray = field(compare=False, repr=False)  # float32, mono, 16 kHz


@dataclass(frozen=True)
class Hypothesis:
    """One chunk's word hypotheses, kept for the subsequent merge."""

    chunk_index: int
    start_s: float
    end_s: float
    boundary_s: float
    words: tuple[Word, ...]


def iter_chunks(pcm_path: str | Path, cfg: ChunkConfig,
                sample_rate: int = DEFAULT_SAMPLE_RATE) -> Iterator[Chunk]:
    """Yield chunks from an int16 LE mono PCM file, one window at a time.

    Every chunk owns ``[a_i, a_{i+1})`` where ``a_{i+1} = b_i - overlap_s``; the
    last chunk owns to infinity. Audio is read with ``seek``/``frombuffer`` and
    converted to float32 exactly as ``transcriber.load_wav`` does, so peak
    allocated audio is bounded by ``chunk_s + left_context_s``.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    chunk_samples = round(cfg.chunk_s * sample_rate)
    overlap_samples = round(cfg.overlap_s * sample_rate)
    left_samples = round(cfg.left_context_s * sample_rate)
    stride = chunk_samples - overlap_samples
    if stride <= 0:  # guarded by ChunkConfig, but keep direct construction safe
        raise ValueError("chunk_s must exceed overlap_s")

    with open(pcm_path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        total_samples = fh.tell() // PCM_BYTES_PER_SAMPLE
        if not total_samples:
            return
        a = 0
        index = 0
        while a < total_samples:
            b = min(a + chunk_samples, total_samples)
            feed = max(0, a - left_samples)
            fh.seek(feed * PCM_BYTES_PER_SAMPLE)
            raw = fh.read((b - feed) * PCM_BYTES_PER_SAMPLE)
            audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
            last = b >= total_samples
            yield Chunk(
                index=index,
                start_s=a / sample_rate,
                end_s=b / sample_rate,
                boundary_s=math.inf if last else (b - overlap_samples) / sample_rate,
                feed_start_s=feed / sample_rate,
                audio=audio,
            )
            if last:
                break
            a = b - overlap_samples
            index += 1


def _as_word(obj: Any) -> Word:
    """Adapt a backend word (e.g. live.Word: text/start/end) to our Word."""
    if isinstance(obj, Word):
        return obj
    if isinstance(obj, dict):
        text = obj.get("text")
        start_s = obj.get("start_s", obj.get("start"))
        end_s = obj.get("end_s", obj.get("end"))
    else:
        text = getattr(obj, "text", None)
        start_s = getattr(obj, "start_s", None)
        if start_s is None:
            start_s = getattr(obj, "start", None)
        end_s = getattr(obj, "end_s", None)
        if end_s is None:
            end_s = getattr(obj, "end", None)
    if text is None or start_s is None or end_s is None:
        raise TypeError(f"not a word with text/start/end: {obj!r}")
    return Word(str(text), float(start_s), float(end_s))


def transcribe_chunks(chunks: Iterable[Chunk], transcriber: Any, cfg: ChunkConfig,
                      emit: Callable[[Hypothesis], Any]) -> None:
    """Load the model once per meeting, transcribe each chunk, emit hypotheses.

    ``transcribe_words`` receives the chunk audio (left context included) and
    ``offset_s=chunk.feed_start_s`` so returned timestamps are absolute. ``emit``
    is called once per chunk with a :class:`Hypothesis`. Backends without word
    timings fail loudly before any model load.
    """
    if not callable(getattr(transcriber, "transcribe_words", None)):
        raise UnsupportedBackend(
            f"{type(transcriber).__name__} has no transcribe_words; meeting transcripts "
            "need word timings (fluid or parakeet). whispercpp cannot transcribe meetings."
        )
    load = getattr(transcriber, "load", None)
    if callable(load):
        load()  # exactly once for the whole meeting, before the first chunk
    for chunk in chunks:
        backend_words = transcriber.transcribe_words(chunk.audio,
                                                     offset_s=chunk.feed_start_s)
        emit(Hypothesis(
            chunk_index=chunk.index,
            start_s=chunk.start_s,
            end_s=chunk.end_s,
            boundary_s=chunk.boundary_s,
            words=tuple(_as_word(w) for w in (backend_words or ())),
        ))


def _hypotheses(per_chunk: Iterable[Any], cfg: ChunkConfig) -> list[Hypothesis]:
    """Normalize Hypotheses, (chunk, words) pairs, dicts or bare word lists.

    Bare word lists get their ownership window from the config and their position;
    the last list owns to infinity. This keeps the merge callable with just words.
    """
    raw = list(per_chunk)
    stride = cfg.chunk_s - cfg.overlap_s
    out: list[Hypothesis] = []
    for index, item in enumerate(raw):
        if isinstance(item, Hypothesis):
            out.append(item)
            continue
        if isinstance(item, Chunk):
            words = getattr(item, "words", ())
            out.append(Hypothesis(item.index, item.start_s, item.end_s,
                                  item.boundary_s, tuple(_as_word(w) for w in words)))
            continue
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], Chunk):
            chunk, words = item
            out.append(Hypothesis(chunk.index, chunk.start_s, chunk.end_s,
                                  chunk.boundary_s, tuple(_as_word(w) for w in words)))
            continue
        if isinstance(item, dict):
            words = item.get("words", ())
            start_s = float(item.get("start_s", index * stride))
            end_s = float(item.get("end_s", start_s + cfg.chunk_s))
            boundary_s = item.get("boundary_s")
            if boundary_s is None:
                boundary_s = math.inf if index == len(raw) - 1 else end_s - cfg.overlap_s
            out.append(Hypothesis(index, start_s, end_s, float(boundary_s),
                                  tuple(_as_word(w) for w in words)))
            continue
        words = tuple(_as_word(w) for w in item)
        start_s = index * stride
        end_s = start_s + cfg.chunk_s
        boundary_s = math.inf if index == len(raw) - 1 else end_s - cfg.overlap_s
        out.append(Hypothesis(index, start_s, end_s, boundary_s, words))
    return out


def _key(word: Word) -> tuple[float, str]:
    return (round(word.start_s, 6), word.text)


def merge_overlapping(per_chunk: Iterable[Any], cfg: ChunkConfig) -> list[Word]:
    """Merge per-chunk word hypotheses into one duplicate-free timeline.

    A word belongs to exactly one chunk: the one whose ``[start_s, boundary_s)``
    contains ``word.start_s``. Earlier words came from left context and overlap
    words belong to the next chunk. Within a chunk, duplicates by
    ``(start_s, text)`` keep the largest ``end_s``; across chunks, the same word
    timed slightly differently within ``boundary_jitter_s`` is emitted once.
    Accepted words are sorted by ``(start_s, end_s, chunk_index)``. A genuine
    overlap raises :class:`MergeGapError`; a gap between words is normal silence
    and is left for :func:`words_to_records` to split into segments. Pure: no IO,
    no mutation of the inputs.
    """
    accepted: list[tuple[Word, int]] = []
    for hyp in _hypotheses(per_chunk, cfg):
        deduped: dict[tuple[float, str], Word] = {}
        for word in hyp.words:
            if word.end_s < word.start_s:
                raise MergeGapError(
                    f"chunk {hyp.chunk_index}: word ends before it starts: {word!r}"
                )
            if not (hyp.start_s <= word.start_s < hyp.boundary_s):
                continue  # owned by the previous or the next chunk
            key = _key(word)
            old = deduped.get(key)
            if old is None or word.end_s > old.end_s:
                deduped[key] = word
        accepted.extend((word, hyp.chunk_index) for word in deduped.values())

    accepted.sort(key=lambda pair: (pair[0].start_s, pair[0].end_s, pair[1]))
    merged: list[Word] = []
    prev: Word | None = None
    prev_index = -1
    covered_end = -math.inf
    for word, index in accepted:
        if prev is not None:
            # The same word can be timed slightly differently by the two passes over
            # the overlap. Exact key or same text from a different chunk within the
            # jitter window: keep the longest version, never emit it twice.
            jittered = (word.text == prev.text and index != prev_index
                        and abs(word.start_s - prev.start_s) <= cfg.boundary_jitter_s)
            if _key(word) == _key(prev) or jittered:
                if word.end_s > prev.end_s:
                    merged[-1] = word
                    prev = word
                    covered_end = max(covered_end, word.end_s)
                continue
            overlap = covered_end - word.start_s
            if overlap > cfg.eps_s:
                raise MergeGapError(
                    f"chunks {index} and {prev_index}: accepted words overlap "
                    f"by {overlap:.3f}s ({prev!r} then {word!r})"
                )
            # A gap between words is ordinary silence, not a lost word: words_to_records
            # splits segments at segment_gap_s. Only an overlap is a merge failure.
        merged.append(word)
        prev = word
        prev_index = index
        covered_end = max(covered_end, word.end_s)
    return merged


def _meetings_module():
    """Late import of the meeting store."""
    from . import meetings
    return meetings


def _status(module: Any, name: str) -> Any:
    cls = getattr(module, "Status", None)
    if cls is not None:
        member = getattr(cls, name.upper(), None)
        if member is not None:
            return member
        try:
            return cls(name.lower())
        except (TypeError, ValueError):
            pass
    return name.lower()


def words_to_records(words: Sequence[Word], cfg: ChunkConfig) -> list[Any]:
    """Group words into records on gaps >= segment_gap_s; speaker is null in v1.

    Returned objects are ``TranscriptRecord`` from ``dictum.meetings``. ``words``
    is stored as a JSON-safe array when the record supports it.
    """
    meetings = _meetings_module()
    cls = meetings.TranscriptRecord
    try:
        names = set(inspect.signature(cls).parameters)
    except (TypeError, ValueError):
        names = set()
    records: list[Any] = []
    group: list[Word] = []

    def flush() -> None:
        if not group:
            return
        payload: dict[str, Any] = {
            "start_s": group[0].start_s,
            "end_s": group[-1].end_s,
            "speaker": None,
            "text": " ".join(w.text for w in group),
        }
        if not names or "words" in names:
            payload["words"] = [
                {"text": w.text, "start_s": w.start_s, "end_s": w.end_s} for w in group
            ]
        if names:
            payload = {k: v for k, v in payload.items() if k in names}
        records.append(cls(**payload))
        group.clear()

    for word in words:
        if group and word.start_s - group[-1].end_s >= cfg.segment_gap_s:
            flush()
        group.append(word)
    flush()
    return records


def _pcm_path(store: Any, id: str) -> Path:
    meta = store.load_meta(id)
    if meta is not None:
        if isinstance(meta, dict):
            for key in ("pcm_path", "audio_path", "mic_path"):
                if meta.get(key):
                    return Path(meta[key])
        else:
            for attr in ("pcm_path", "audio_path", "mic_path"):
                value = getattr(meta, attr, None)
                if value:
                    return Path(value)
    root = getattr(store, "root", None)
    if root is None:
        # MEETINGS_DIR is already the meetings directory (an absolute path by default).
        meetings = _meetings_module()
        root = Path(getattr(meetings, "MEETINGS_DIR", "meetings"))
    return Path(root) / str(id) / "mic.pcm"


def _failed_status(store: Any, id: str, module: Any, exc: Exception) -> None:
    failed = _status(module, "FAILED")
    try:
        store.set_status(id, failed, error=str(exc))
    except TypeError:
        store.set_status(id, failed)


def transcribe_meeting(store: Any, id: str, transcriber: Any, cfg: ChunkConfig,
                       progress: Callable[[str], Any] | None = None,
                       force: bool = False) -> None:
    """Transcribe a recorded meeting and write only through ``store``.

    Status goes ``transcribing`` -> ``transcribed``, or ``failed`` with the error
    on any exception (which is re-raised). Audio is read from the meeting's PCM
    path; nothing is written to disk here — records go through
    ``store.append_transcript(id, records)``.
    """
    meetings = _meetings_module()
    prior = store.load_meta(id)
    written = getattr(prior, "transcript_lines", 0)
    if not force and written and prior.status in (
            _status(meetings, "TRANSCRIBING"), _status(meetings, "TRANSCRIBED"),
            _status(meetings, "SUMMARIZED")):
        # A crash after the append but before the status write must not append twice.
        if progress is not None:
            progress(f"meeting {id}: transcript already written")
        store.set_status(id, _status(meetings, "TRANSCRIBED"))
        return
    try:
        store.set_status(id, _status(meetings, "TRANSCRIBING"))
        pcm_path = _pcm_path(store, id)
        hypotheses: list[Hypothesis] = []

        def emit(hyp: Hypothesis) -> None:
            hypotheses.append(hyp)
            if progress is not None:
                progress(f"meeting {id}: chunk {hyp.chunk_index + 1}")

        transcribe_chunks(iter_chunks(pcm_path, cfg), transcriber, cfg, emit)
        words = merge_overlapping(hypotheses, cfg)
        store.append_transcript(id, words_to_records(words, cfg))
        store.set_status(id, _status(meetings, "TRANSCRIBED"))
    except Exception as exc:
        _failed_status(store, id, meetings, exc)
        raise
