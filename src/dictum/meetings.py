"""On-disk meetings: one crash-safe folder per long-form recording.

Layout under MEETINGS_DIR (the default is ``config.CONFIG_DIR / "meetings"``)::

    <uuid4 hex>/
        meta.json          # atomically replaced; keeps BOTH wall and monotonic clocks
        mic.pcm            # append-only int16 LE, 16 kHz, mono
        transcript.jsonl   # append-only, one JSON object per line

Folder 0700, files 0600. This module is storage only: it never loads a speech model,
opens the microphone, or posts keystrokes. The capture loop is wired in a later phase.

A killed process leaves the meeting in ``recording``, so a meeting still marked recording
after the recorder is gone is a partial one, not a finished one; ``MeetingMeta.is_partial``
reports that status. Readers never assume the last JSONL line is complete: a killed write can
leave a torn tail, which is skipped rather than parsed.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Iterable

import numpy as np

from . import config

SAMPLE_RATE = 16_000
CHANNELS = 1
SCHEMA_VERSION = 1
_ID_RE = re.compile(r"[0-9a-f]{32}")


MEETINGS_DIR = config.CONFIG_DIR / "meetings"


def _default_root() -> Path:
    """The one path every default-root call goes through; tests patch MEETINGS_DIR."""
    return MEETINGS_DIR


class Status(StrEnum):
    recording = "recording"
    stopped = "stopped"
    transcribing = "transcribing"
    transcribed = "transcribed"
    summarized = "summarized"
    failed = "failed"


# The canonical lifecycle. Kept as data for callers; not enforced here, because a
# synchronous transcription or a crash-recovery pass may legitimately skip a step.
VALID_TRANSITIONS: dict[Status, frozenset[Status]] = {
    Status.recording: frozenset({Status.stopped, Status.failed}),
    Status.stopped: frozenset({Status.transcribing, Status.failed}),
    Status.transcribing: frozenset({Status.transcribed, Status.failed}),
    Status.transcribed: frozenset({Status.summarized}),
    Status.summarized: frozenset(),
    Status.failed: frozenset(),
}


@dataclass
class MeetingMeta:
    schema_version: int = SCHEMA_VERSION
    id: str = ""
    source: str = "mic"
    status: Status = Status.recording
    wall_start_ns: int = 0
    mono_start_ns: int = 0
    wall_end_ns: int | None = None
    mono_end_ns: int | None = None
    duration_s: float | None = None
    sample_rate: int = SAMPLE_RATE
    channels: int = CHANNELS
    backend: str | None = None
    transcript_lines: int = 0
    error: str | None = None

    @property
    def is_partial(self) -> bool:
        """A meeting still marked recording was interrupted before stop()."""
        return self.status is Status.recording

    def to_dict(self) -> dict:
        return {
            "schema_version": int(self.schema_version),
            "id": self.id,
            "source": self.source,
            "status": str(self.status),
            "wall_start_ns": int(self.wall_start_ns),
            "mono_start_ns": int(self.mono_start_ns),
            "wall_end_ns": None if self.wall_end_ns is None else int(self.wall_end_ns),
            "mono_end_ns": None if self.mono_end_ns is None else int(self.mono_end_ns),
            "duration_s": None if self.duration_s is None else float(self.duration_s),
            "sample_rate": int(self.sample_rate),
            "channels": int(self.channels),
            "backend": self.backend,
            "transcript_lines": int(self.transcript_lines),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> MeetingMeta:
        return cls(
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            id=str(data.get("id", "")),
            source=str(data.get("source", "mic")),
            status=Status(str(data.get("status", Status.recording))),
            wall_start_ns=int(data.get("wall_start_ns", 0)),
            mono_start_ns=int(data.get("mono_start_ns", 0)),
            wall_end_ns=None if data.get("wall_end_ns") is None else int(data["wall_end_ns"]),
            mono_end_ns=None if data.get("mono_end_ns") is None else int(data["mono_end_ns"]),
            duration_s=None if data.get("duration_s") is None else float(data["duration_s"]),
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
            channels=int(data.get("channels", CHANNELS)),
            backend=data.get("backend"),
            transcript_lines=int(data.get("transcript_lines", 0)),
            error=data.get("error"),
        )


@dataclass(frozen=True)
class TranscriptRecord:
    start_s: float
    end_s: float
    speaker: str | None = None
    text: str = ""
    words: list[dict] | None = None

    def to_dict(self) -> dict:
        out: dict = {
            "start_s": float(self.start_s),
            "end_s": float(self.end_s),
            "speaker": self.speaker,
            "text": self.text,
        }
        if self.words:
            out["words"] = [dict(word) for word in self.words]
        return out

    def to_jsonl(self) -> str:
        """One complete line, trailing newline included, ready to append verbatim."""
        return json.dumps(self.to_dict(), ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, data: dict) -> TranscriptRecord:
        return cls(
            start_s=float(data["start_s"]),
            end_s=float(data["end_s"]),
            speaker=data.get("speaker"),
            text=str(data.get("text", "")),
            words=data.get("words"),
        )


def _wall_ns(clock) -> int:
    return int(clock() * 1_000_000_000)


def _wall_now() -> int:
    return _wall_ns(time.time)


def _mono_now() -> int:
    return time.monotonic_ns()


def _folder(root: Path, mid: str) -> Path:
    """Only uuid4 hex is accepted as an id, so no meeting can escape the root."""
    if not isinstance(mid, str) or _ID_RE.fullmatch(mid) is None:
        raise ValueError(f"invalid meeting id: {mid!r}")
    return root / mid


def _touch(path: Path) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.close(fd)
    path.chmod(0o600)


def _write_meta(path: Path, meta: MeetingMeta) -> None:
    """Commit a complete meta.json: temp file in the same dir, fsync, atomic replace."""
    folder = path.parent
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    fd, name = tempfile.mkstemp(prefix=".meta-", suffix=".tmp", dir=folder)
    os.close(fd)
    tmp = Path(name)
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(meta.to_dict(), f, ensure_ascii=False, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        tmp.chmod(0o600)
        os.replace(tmp, path)
        try:  # make the rename itself durable; not every filesystem allows this
            dirfd = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(dirfd)
            finally:
                os.close(dirfd)
        except OSError:
            pass
    finally:
        tmp.unlink(missing_ok=True)


def _read_meta(path: Path) -> MeetingMeta:
    return MeetingMeta.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _create(root: Path, *, source: str, clock) -> MeetingMeta:
    if source not in ("mic", "import"):
        raise ValueError(f"invalid meeting source: {source!r}")
    mid = uuid.uuid4().hex
    folder = _folder(root, mid)
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    # Create the append targets before the meta, so a reader that sees a meta always
    # finds the files it expects.
    _touch(folder / "mic.pcm")
    _touch(folder / "transcript.jsonl")
    meta = MeetingMeta(
        id=mid,
        source=source,
        status=Status.recording,
        wall_start_ns=_wall_ns(clock),
        mono_start_ns=_mono_now(),
    )
    _write_meta(folder / "meta.json", meta)
    return meta


def new_meeting(*, source: str = "mic", clock=time.time) -> MeetingMeta:
    """Create a meeting at the default root and return its initial meta."""
    return _create(_default_root(), source=source, clock=clock)


def load_meta(mid: str) -> MeetingMeta:
    """Load a meeting from the default root by id."""
    return _read_meta(_folder(_default_root(), mid) / "meta.json")


def rm(mid: str) -> bool:
    """Delete a meeting at the default root. False means there was nothing to delete."""
    path = _folder(_default_root(), mid)
    if not path.is_dir():
        return False
    shutil.rmtree(path)
    return True


class Meetings:
    """Storage for meeting folders under ``root`` (the default root is resolved now)."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root is not None else _default_root()

    def _path(self, mid: str, name: str) -> Path:
        return _folder(self.root, mid) / name

    def _save(self, meta: MeetingMeta) -> None:
        _write_meta(self._path(meta.id, "meta.json"), meta)

    def start(self, recorder=None, source: str = "mic") -> str:
        """Create the folder and initial meta only.

        ``recorder`` is accepted so callers can pass their capture object today; the
        capture loop itself is wired in a later phase.
        """
        return _create(self.root, source=source, clock=time.time).id

    def stop(self, mid: str) -> MeetingMeta:
        """Stamp both end clocks, compute duration, and move to ``stopped``."""
        meta = self.load_meta(mid)
        if meta.wall_end_ns is not None:  # idempotent: a double stop changes nothing
            return meta
        meta.wall_end_ns = _wall_now()
        meta.mono_end_ns = _mono_now()
        meta.duration_s = max(0.0, (meta.mono_end_ns - meta.mono_start_ns) / 1_000_000_000)
        meta.status = Status.stopped
        self._save(meta)
        return meta

    def append_audio(self, mid: str, pcm: np.ndarray) -> None:
        """Append one chunk as int16 LE. Floating input in [-1, 1] is scaled to PCM.

        Only the new samples are held in memory; the existing file is never read.
        """
        arr = np.asarray(pcm)
        if arr.ndim == 0:
            raise ValueError("pcm must be a 1-D array of samples")
        if np.issubdtype(arr.dtype, np.floating):
            scaled = np.clip(
                np.rint(np.clip(arr.astype(np.float32), -1.0, 1.0) * 32767.0),
                -32768, 32767,
            ).astype("<i2")
        else:
            scaled = arr.astype("<i2", copy=False)
        if scaled.size == 0:
            return
        path = self._path(mid, "mic.pcm")
        with open(path, "ab") as f:
            f.write(scaled.tobytes())
        path.chmod(0o600)

    def append_transcript(self, mid: str, records: Iterable[TranscriptRecord | dict]) -> int:
        """Append complete JSONL lines, sealing any torn tail first. Returns the count."""
        lines: list[str] = []
        for rec in records:
            if isinstance(rec, TranscriptRecord):
                lines.append(rec.to_jsonl())
            elif isinstance(rec, dict):
                lines.append(TranscriptRecord.from_dict(rec).to_jsonl())
            else:
                raise TypeError(f"not a transcript record: {rec!r}")
        if not lines:
            return 0
        payload = "".join(lines).encode("utf-8")
        path = self._path(mid, "transcript.jsonl")
        with open(path, "a+b") as f:
            f.seek(0, os.SEEK_END)
            if f.tell():
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    payload = b"\n" + payload  # a killed write left a partial line
            f.seek(0, os.SEEK_END)
            f.write(payload)
            f.flush()
        path.chmod(0o600)
        meta = self.load_meta(mid)
        meta.transcript_lines += len(lines)
        self._save(meta)
        return len(lines)

    def load_transcript(self, mid: str) -> list[TranscriptRecord]:
        """Every complete record, in order; malformed/torn lines are skipped."""
        try:
            raw = self._path(mid, "transcript.jsonl").read_bytes()
        except OSError:
            return []
        out: list[TranscriptRecord] = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                out.append(TranscriptRecord.from_dict(json.loads(line)))
            except (ValueError, TypeError, KeyError):
                continue
        return out

    def set_status(self, mid: str, status: Status | str, **fields) -> MeetingMeta:
        """Change status and any named meta fields, then commit atomically."""
        meta = self.load_meta(mid)
        meta.status = Status(status)
        known = vars(meta)
        for key, value in fields.items():
            if key == "status":
                meta.status = Status(value)
            elif key in known:  # tolerate extra keys from a newer caller
                setattr(meta, key, value)
        self._save(meta)
        return meta

    def list(self) -> list[MeetingMeta]:
        """Readable meetings, newest first. Folders without a valid meta are skipped.

        A meeting still in ``recording`` is partial: a crash left it there.
        """
        try:
            children = list(self.root.iterdir())
        except OSError:
            return []
        out: list[MeetingMeta] = []
        for child in children:
            if not child.is_dir():
                continue
            try:
                out.append(_read_meta(child / "meta.json"))
            except (OSError, ValueError, TypeError):
                continue
        out.sort(key=lambda meta: (meta.wall_start_ns, meta.id), reverse=True)
        return out

    def load_meta(self, mid: str) -> MeetingMeta:
        return _read_meta(self._path(mid, "meta.json"))

    def rm(self, mid: str) -> bool:
        """Delete a folder; False when that meeting does not exist."""
        path = _folder(self.root, mid)
        if not path.is_dir():
            return False
        shutil.rmtree(path)
        return True
