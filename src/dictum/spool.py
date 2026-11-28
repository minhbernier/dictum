"""Crash insurance for a recording. While you talk, the audio is also appended to a private file
(~/.local/share/dictum/spool), which is removed as soon as the text has landed. If Dictum
crashes, is killed, or the speech or cleanup step fails, the file is still there and "Recover
Last Recording" in the menu turns it into text on the clipboard.

Nothing here touches the audio callback: one daemon thread owns every file operation. It sleeps
on a queue with no timeout while nobody is recording, and wakes every SPOOL_TICK_S while one is.
Format: raw int16 little-endian, 16 kHz mono, no header, so a torn file is always readable.

Privacy: folder 0700, files 0600 (created with O_EXCL | O_NOFOLLOW, so there is no umask
window); a symlinked or foreign folder disables the spool; the file is created only once there
is enough audio to be a dictation; and if a password field (secure input) is active at any
tick, the file is deleted and that recording is never spooled again. File names hold a time and
a process id, never words or an app name; logs carry only names and byte counts."""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import queue
import re
import stat
import threading
import time
from pathlib import Path

import numpy as np

from .history import HISTORY_DIR

log = logging.getLogger("dictum")

SAMPLE_RATE = 16000
SPOOL_DIR = HISTORY_DIR / "spool"
SPOOL_TICK_S = 0.5        # how often a recording in progress is written out
SPOOL_SYNC_S = 1.0        # fsync cadence: a kernel panic loses what is only in the page cache
SPOOL_MIN_S = 0.4         # shorter than this is never a dictation: taps never touch the disk
SPOOL_KEEP_H = 24         # voice audio must not sit on disk for ever
SPOOL_SWEEP_EVERY_S = 3600   # while Dictum runs, old recordings are deleted this often
SPOOL_MAX_FILES = 3       # leftovers kept for recovery, newest first
ANNOUNCED = "announced"   # names of leftovers the launch notice already mentioned
_NAME = re.compile(r"^rec-(\d+)-(\d+)\.pcm$")
_MAX_TRACKED = 16


def to_pcm(chunks: list[np.ndarray]) -> bytes:
    if not chunks:
        return b""
    audio = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


def read_pcm(path: str | Path) -> np.ndarray:
    """A spooled recording as float32 audio. An odd trailing byte (a torn write) is dropped."""
    data = Path(path).read_bytes()
    data = data[: len(data) // 2 * 2]
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32767


def _writer_alive(path: Path) -> bool:
    """True while some process holds the write lock on this file. The kernel drops a lock when
    its process dies (a crash, a kill, a panic), so a lock that can be taken means no writer,
    whatever pid the file name carries (pids restart from low numbers after a reboot)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return True            # vanished or unreadable: never touch it
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return True
    finally:
        os.close(fd)           # also drops the probe's own lock
    return False


class _Active:
    def __init__(self, rec_id: int, view) -> None:
        self.rec_id = rec_id
        self.view = view            # view(idx) -> chunks from idx on, or None once the recording ended
        self.idx = 0                # chunks consumed so far
        self.samples = 0
        self.pending: list[np.ndarray] = []   # consumed but not yet on disk (file not created yet)
        self.fd: int | None = None
        self.path: Path | None = None
        self.dead = False
        self.synced_at = 0.0


class Spool:
    def __init__(self, folder: Path | None = None, *, secure=lambda: False, clock=time.time,
                 pid: int | None = None, threaded: bool = True,
                 tick_s: float = SPOOL_TICK_S) -> None:
        self.folder = folder if folder is not None else SPOOL_DIR
        self.secure = secure
        self.clock = clock
        self.pid = os.getpid() if pid is None else pid
        self.tick_s = tick_s
        self.version = 0                   # bumps when the set of recoverable files changes
        self.disabled = False
        self._threaded = threaded
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._active: _Active | None = None
        self._paths: dict[int, Path] = {}  # rec_id -> its file, until done / dropped / kept
        self._dead: set[int] = set()
        self._tracked: set[int] = set()    # begun and not yet finished (any thread may read it)
        self._kept: set[str] = set()       # file names of this process kept for recovery
        self._dir_ok: bool | None = None
        self._warned = False
        self._swept = time.monotonic()

    # ---- called from any thread: one queue put, microseconds ------------------------------

    def begin(self, rec_id: int, view) -> None:
        if self.disabled:
            return
        self._tracked.add(rec_id)
        self._send(("begin", rec_id, view))

    def tail(self, rec_id: int, chunks: list[np.ndarray]) -> None:
        if rec_id in self._tracked:
            self._send(("tail", rec_id, chunks))

    def drop(self, rec_id: int) -> None:
        """Thrown away (Esc, a tap, a key combo, a password field): delete the file."""
        if rec_id in self._tracked:
            self._tracked.discard(rec_id)
            self._send(("drop", rec_id))

    done = drop    # the text landed: the same, the insurance is no longer needed

    def keep(self, rec_id: int) -> bool:
        """The dictation failed: leave the file for Recover Last Recording. True if there is one."""
        if rec_id not in self._tracked:
            return False
        self._tracked.discard(rec_id)
        self._send(("keep", rec_id))
        return True

    def remove(self, path: str | Path) -> None:
        """Recovery finished (or found nothing): delete that file."""
        p = Path(path)
        with contextlib.suppress(OSError):
            p.unlink()
        self._kept.discard(p.name)
        self.version += 1

    def sweep_if_due(self, now: float | None = None) -> None:
        """Called from the menu refresh: a clock compare, and once an hour one queue put. The
        sweep itself (a folder listing) runs on the spool thread, never the main one."""
        now = time.monotonic() if now is None else now
        if now - self._swept >= SPOOL_SWEEP_EVERY_S:
            self._swept = now
            self._send(("sweep",))

    def _send(self, cmd: tuple) -> None:
        self._q.put(cmd)
        if self._threaded and (self._thread is None or not self._thread.is_alive()):
            self._thread = threading.Thread(target=self._loop, name="dictum-spool", daemon=True)
            self._thread.start()

    def flush(self, timeout: float = 5.0) -> None:
        """Wait until everything queued so far has been handled (tests, shutdown)."""
        if not self._threaded:
            self.pump()
            return
        ev = threading.Event()
        self._send(("sync", ev))
        ev.wait(timeout)

    # ---- the spool thread ----------------------------------------------------------------

    def _loop(self) -> None:
        while True:
            try:
                cmd = self._q.get(timeout=self.tick_s) if self._active is not None else self._q.get()
            except queue.Empty:
                cmd = None
            try:
                if cmd is not None:
                    self._command(cmd)
                self._tick()
            except Exception:  # noqa: BLE001 - insurance must never take the app down
                log.exception("spool: pass failed")
                self._active = None

    def pump(self) -> None:
        """Handle everything queued, then one tick. What the thread does; tests call it directly."""
        while True:
            try:
                cmd = self._q.get_nowait()
            except queue.Empty:
                break
            self._command(cmd)
        self._tick()

    def _command(self, cmd: tuple) -> None:
        kind, *rest = cmd
        if kind == "sync":
            rest[0].set()
        elif kind == "sweep":
            self.sweep()
        elif kind == "begin":
            rec_id, view = rest
            if self._active is not None:       # an earlier recording that was never closed out
                self._discard(self._active)
            self._active = _Active(rec_id, view)
            if self.secure():
                self._kill(self._active)
        elif kind == "tail":
            rec_id, chunks = rest
            act = self._active
            if act is not None and act.rec_id == rec_id:
                if self.secure():                  # released in a password field: nothing stays
                    self._kill(act)
                else:
                    self._consume(act, chunks[act.idx:])
                self._finish(act)
                self._active = None
        elif kind == "drop":
            self._forget(rest[0])
        elif kind == "keep":
            path = self._paths.pop(rest[0], None)
            if self._active is not None and self._active.rec_id == rest[0]:
                path = self._active.path
                self._finish(self._active)
                self._active = None
            if path is not None:
                self._kept.add(path.name)
                self.version += 1
                self.sweep()            # the age limit and the cap hold for files kept now, too

    def _forget(self, rec_id: int) -> None:
        act = self._active
        if act is not None and act.rec_id == rec_id:
            self._discard(act)
            self._active = None
        path = self._paths.pop(rec_id, None)
        if path is not None:
            with contextlib.suppress(OSError):
                path.unlink()
        self._tracked.discard(rec_id)

    def _tick(self) -> None:
        act = self._active
        if act is None or act.dead:
            return
        if self.secure():
            self._kill(act)
            return
        chunks = act.view(act.idx)
        if chunks:
            self._consume(act, chunks)

    def _consume(self, act: _Active, chunks: list[np.ndarray]) -> None:
        if act.dead or not chunks:
            return
        if self.secure():
            self._kill(act)
            return
        act.idx += len(chunks)
        act.samples += sum(len(c) for c in chunks)
        act.pending.extend(chunks)
        if act.fd is None and act.samples < SPOOL_MIN_S * SAMPLE_RATE:
            return
        try:
            if act.fd is None:
                act.fd = self._create(act)
            data = to_pcm(act.pending)
            act.pending = []
            view = memoryview(data)
            while view:
                view = view[os.write(act.fd, view):]
            now = self.clock()
            if now - act.synced_at >= SPOOL_SYNC_S:
                os.fsync(act.fd)
                act.synced_at = now
        except OSError as e:
            if not self._warned:
                self._warned = True
                log.warning("spool: write failed (errno=%s); this recording stays in memory only", e.errno)
            self._kill(act)

    def _create(self, act: _Active) -> int:
        if not self._ready():
            raise OSError("spool folder unusable")
        name = f"rec-{int(self.clock() * 1000)}-{self.pid}.pcm"
        path = self.folder / name
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)    # "a writer is alive", see _writer_alive
        act.path = path
        self._paths[act.rec_id] = path
        while len(self._paths) > _MAX_TRACKED:
            self._paths.pop(next(iter(self._paths)))
        return fd

    def _ready(self) -> bool:
        if self._dir_ok is None:
            self._dir_ok = self._prepare()
            self.disabled = not self._dir_ok
        return bool(self._dir_ok)

    def _prepare(self) -> bool:
        try:
            self.folder.parent.mkdir(parents=True, exist_ok=True)
            if not self.folder.is_symlink():
                self.folder.mkdir(mode=0o700, exist_ok=True)
            st = os.lstat(self.folder)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
                log.warning("spool: %s is a link or not yours; crash recovery is off", self.folder.name)
                return False
            os.chmod(self.folder, 0o700)
            return True
        except OSError as e:
            log.warning("spool: cannot use the folder (errno=%s); crash recovery is off", e.errno)
            return False

    def _close(self, act: _Active) -> None:
        if act.fd is not None:
            with contextlib.suppress(OSError):
                os.fsync(act.fd)
            with contextlib.suppress(OSError):
                os.close(act.fd)
            act.fd = None

    def _finish(self, act: _Active) -> None:
        self._close(act)
        act.pending = []

    def _discard(self, act: _Active) -> None:
        self._close(act)
        if act.path is not None:
            with contextlib.suppress(OSError):
                act.path.unlink()
            self._paths.pop(act.rec_id, None)
        act.pending = []
        act.dead = True

    def _kill(self, act: _Active) -> None:
        """Stop spooling this recording for good and leave nothing of it on disk."""
        self._discard(act)
        self._dead.add(act.rec_id)
        while len(self._dead) > _MAX_TRACKED:
            self._dead.pop()
        self._tracked.discard(act.rec_id)
        if self._active is act:
            self._active = None        # nothing left to poll for: the thread goes back to sleep

    # ---- recovery -------------------------------------------------------------------------

    def _entries(self) -> list[tuple[int, int, Path]]:
        """(started ms, pid, path) for every spool file, newest first."""
        out = []
        try:
            names = os.listdir(self.folder)
        except OSError:
            return []
        for name in names:
            m = _NAME.match(name)
            if m:
                out.append((int(m.group(1)), int(m.group(2)), self.folder / name))
        return sorted(out, reverse=True)

    def _inflight(self) -> set[Path]:
        """Files of recordings still being processed by this process (not yet done or kept)."""
        return set(list(self._paths.values()))

    def leftovers(self) -> list[Path]:
        """Recordings no live Dictum is writing, long enough to be speech and not older than
        SPOOL_KEEP_H, newest first. A file this process is still processing is not one."""
        out = []
        busy = self._inflight()
        now_ms = self.clock() * 1000
        for ms, _pid, path in self._entries():
            if path in busy or now_ms - ms > SPOOL_KEEP_H * 3600 * 1000 or _writer_alive(path):
                continue
            try:
                if path.stat().st_size < SPOOL_MIN_S * SAMPLE_RATE * 2:
                    continue
            except OSError:
                continue
            out.append(path)
        return out

    def unannounced(self) -> list[Path]:
        """Leftovers the launch notice has not named yet, so a recording is announced once, not at
        every launch until it ages out."""
        seen = self._announced()
        return [p for p in self.leftovers() if p.name not in seen]

    def _announced(self) -> set[str]:
        try:
            return set((self.folder / ANNOUNCED).read_text().split())
        except OSError:
            return set()

    def mark_announced(self, paths) -> None:
        """Remember these file names (a time and a pid, never words), only while they exist."""
        names = {Path(p).name for p in paths} | self._announced()
        names &= {path.name for _ms, _pid, path in self._entries()}
        try:
            fd = os.open(self.folder / ANNOUNCED, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write("\n".join(sorted(names)) + "\n")
        except OSError:
            pass

    def sweep(self) -> int:
        """Delete what is too old (whatever its pid), too short, or beyond the newest
        SPOOL_MAX_FILES. A file with a live writer or in flight here is never touched, except
        for age. Returns how many files it deleted."""
        deleted = 0
        now_ms = self.clock() * 1000
        keep = 0
        busy = self._inflight()
        for ms, _pid, path in self._entries():
            if path in busy:
                continue
            old = now_ms - ms > SPOOL_KEEP_H * 3600 * 1000
            small = False
            if not old:
                if _writer_alive(path):
                    continue
                try:
                    small = path.stat().st_size < SPOOL_MIN_S * SAMPLE_RATE * 2
                except OSError:
                    continue
                if small and now_ms - ms < 60_000:
                    continue        # just created by another copy, not locked yet
                if not small:
                    keep += 1
            if old or small or keep > SPOOL_MAX_FILES:
                with contextlib.suppress(OSError):
                    path.unlink()
                    deleted += 1
        if deleted:
            self.version += 1
        return deleted

    def purge(self) -> int:
        """Crash recovery is off: delete every recording nobody is writing, however young."""
        deleted = 0
        busy = self._inflight()
        for _ms, _pid, path in self._entries():
            if path in busy or _writer_alive(path):
                continue
            with contextlib.suppress(OSError):
                path.unlink()
                deleted += 1
        if deleted:
            self.version += 1
        with contextlib.suppress(OSError):
            (self.folder / ANNOUNCED).unlink()
        return deleted
