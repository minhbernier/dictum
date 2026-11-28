"""Past dictations on this Mac only: what was said, what it became, and the last recordings
so a bad one can be run again. Folder 0700, files 0600. Nothing here leaves the machine."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
import re
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

log = logging.getLogger("dictum")

HISTORY_DIR = Path("~/.local/share/dictum").expanduser()
KEEP_ENTRIES = 500
KEEP_AUDIO = 20
SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Entry:
    at: float
    app: str
    raw: str          # as typed, before any fix
    final: str        # what ended up on screen
    audio: str = ""   # wav file name, while it is still kept
    kind: str = ""    # "" for a dictation; "redo:formal" etc. for a restyle of one (not a new utterance)


class History:
    def __init__(self, folder: Path | None = None, keep_entries: int = KEEP_ENTRIES,
                 keep_audio: int = KEEP_AUDIO, clock=time.time) -> None:
        self.folder = folder if folder is not None else HISTORY_DIR   # looked up now, so tests can redirect it
        self.keep_entries = keep_entries
        self.keep_audio = keep_audio
        self.clock = clock
        self.version = 0          # bumps on every add; the menu rebuilds when it changes
        self._lock = threading.Lock()
        self._path = self.folder / "history.jsonl"

    def _prepare(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.folder.chmod(0o700)

    def _save_audio(self, audio: np.ndarray, at: float) -> str:
        name = f"{int(at * 1000)}-{uuid.uuid4().hex}.wav"
        path = self.folder / name
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        path.chmod(0o600)
        for old in sorted(self.folder.glob("*.wav"), key=lambda p: p.stat().st_mtime_ns)[:-self.keep_audio or None]:
            old.unlink(missing_ok=True)
        return name

    def add(self, app: str, raw: str, final: str, audio: np.ndarray | None = None,
            audio_name: str = "", kind: str = "") -> None:
        """audio_name: reuse a recording already on disk (a restyled dictation shares its
        original's), so "Retry Last Recording" still works and nothing is saved twice."""
        if not (raw or final).strip():
            return
        at = self.clock()
        try:
            with self._lock:
                self._prepare()
                name = audio_name or (self._save_audio(audio, at)
                                      if audio is not None and self.keep_audio > 0 else "")
                with open(self._path, "a", encoding="utf-8") as f:
                    row = {"at": at, "app": app, "raw": raw, "final": final, "audio": name}
                    if kind:
                        row["kind"] = kind
                    f.write(json.dumps(row) + "\n")
                self._path.chmod(0o600)
                self._trim()
                self.version += 1
        except OSError:
            log.exception("history write failed")   # a full disk must not stop dictation

    def _trim(self) -> None:
        lines = self._path.read_bytes().splitlines(keepends=True)
        if len(lines) > self.keep_entries * 2:      # rewritten rarely, not on every dictation
            self._path.write_bytes(b"".join(lines[-self.keep_entries:]))

    def recent(self, n: int = 10) -> list[Entry]:
        """Newest first."""
        try:
            lines = self._path.read_bytes().splitlines()
        except OSError:
            return []
        out: list[Entry] = []
        for line in reversed(lines):
            if len(out) == n:
                break
            try:
                out.append(Entry(**json.loads(line)))
            except (ValueError, TypeError):
                continue      # one torn line must not lose the rest
        return out

    def load_audio(self, entry: Entry) -> np.ndarray | None:
        if not entry.audio:
            return None
        try:
            with wave.open(str(self.folder / entry.audio), "rb") as w:
                data = w.readframes(w.getnframes())
        except (OSError, wave.Error):
            return None
        return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32767


def clear(folder: Path | None = None) -> int:
    """Delete every saved dictation and every kept recording (the spool folder is not touched).
    How many files went. Turning History off calls this: off means nothing stays."""
    folder = folder if folder is not None else HISTORY_DIR
    gone = 0
    try:
        names = [*folder.glob("*.wav"), folder / "history.jsonl"]
    except OSError:
        return 0
    for path in names:
        try:
            path.unlink()
            gone += 1
        except OSError:
            pass
    return gone


def trim_audio(keep: int, folder: Path | None = None) -> int:
    """Keep only the newest `keep` recordings (0 = none). How many were deleted. History.add
    only trims while saving a new one, so a lowered limit would otherwise change nothing."""
    folder = folder if folder is not None else HISTORY_DIR
    gone = 0
    try:
        found = sorted(folder.glob("*.wav"), key=lambda p: p.stat().st_mtime_ns)
    except OSError:
        return 0
    for old in found[:max(0, len(found) - max(0, keep))]:
        try:
            old.unlink()
            gone += 1
        except OSError:
            pass
    return gone


def search(entries, *, text: str | None = None, app: str | None = None, since: float | None = None,
           limit: int = 20, raw: bool = False) -> list[Entry]:
    """Filter entries (newest first, as `recent` returns them) for `dictum history`.
    `text` is a case-insensitive substring of what will be shown (the final text, or the raw one
    with raw=True). `app` must equal the app's name, case aside, so `Code` is not `T3 Code (Nightly)`.
    `since` is an epoch time."""
    needle = text.casefold() if text else None
    wanted = app.casefold() if app else None
    out: list[Entry] = []
    for e in entries:
        if since is not None and e.at < since:
            continue
        if wanted is not None and (e.app or "").casefold() != wanted:
            continue
        if needle is not None and needle not in ((e.raw if raw else (e.final or e.raw)) or "").casefold():
            continue
        out.append(e)
        if len(out) >= limit:
            break
    return out


_CONTROL = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")


def render(entries, raw: bool = False) -> str:
    """Plain text for the terminal: `2026-11-21 07:44  Code`, then the words indented two spaces,
    a blank line between entries. Control characters (escape codes in a hand-edited file) become
    spaces so nothing can drive the terminal; newlines are kept."""
    blocks = []
    for e in entries:
        body = (e.raw if raw else (e.final or e.raw)) or ""
        body = _CONTROL.sub(" ", body.replace("\r\n", "\n").replace("\r", "\n"))
        head = _CONTROL.sub(" ", f"{datetime.fromtimestamp(e.at):%Y-%m-%d %H:%M}  {e.app}")
        blocks.append(head + "\n" + "\n".join("  " + ln for ln in body.split("\n")))
    return "\n\n".join(blocks)
