"""Tells the window when a dictation is in progress, so a settings change never cuts one off.

The window starts Dictum with DICTUM_BUSY_FILE=<a path in the app's temporary folder>. While at
least one dictation is in progress (from its key going down until its text is pasted, dropped or
left on the clipboard), this keeps that file, holding Dictum's PID. The window waits for the file
to go before it restarts Dictum for a settings change. With the variable unset nothing is written (the tokens are still kept, for the SIGTERM wait).

Each dictation holds a token from begin() to end(); the file exists while any token is held.
end() is safe to call twice, so every way out of a dictation may call it. A token nobody ended
(a bug) is dropped after STALE_S, so the file can never hold a restart for ever."""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

log = logging.getLogger("dictum")

ENV = "DICTUM_BUSY_FILE"
STALE_S = 1800.0          # longer than the longest dictation (hands-free: 10 minutes) and its processing

_lock = threading.Lock()
_changed = threading.Condition(_lock)
_tokens: dict[int, list] = {}      # token -> [started, released]
_next = 0


def _path() -> Path | None:
    value = os.environ.get(ENV, "")
    return Path(value) if value else None


def _prune(now: float) -> None:
    for token in [t for t, (started, _r) in _tokens.items() if now - started > STALE_S]:
        del _tokens[token]
        log.warning("busy: a dictation was never reported finished; dropping it")


def _sync() -> None:
    """Make the file match the tokens. Never raises: a missing temp folder must not hurt a dictation."""
    path = _path()
    if path is None:
        return
    try:
        if _tokens:
            tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
            tmp.write_text(str(os.getpid()))
            os.replace(tmp, path)
        else:
            path.unlink(missing_ok=True)
    except OSError:
        log.debug("busy file %s: not updated", path, exc_info=True)


def begin(released: bool = False) -> int:
    """A dictation starts (the key went down). Returns its token (never 0). Tokens are kept
    whether or not a file is wanted: a SIGTERM also waits for released dictations."""
    global _next
    with _changed:
        now = time.monotonic()
        _prune(now)
        _next += 1
        _tokens[_next] = [now, released]
        _sync()
        return _next


def release(token: int) -> None:
    """The key came up: the dictation is now only waiting to be transcribed, cleaned and pasted."""
    if not token:
        return
    with _changed:
        if token in _tokens:
            _tokens[token][1] = True
            _changed.notify_all()


def end(token: int) -> None:
    """The dictation is over, however it ended. Safe to call more than once."""
    if not token:
        return
    with _changed:
        _tokens.pop(token, None)
        _prune(time.monotonic())
        _sync()
        _changed.notify_all()


def clear() -> None:
    """Startup and exit: no dictation is in progress, and no file may say so."""
    with _changed:
        _tokens.clear()
        path = _path()
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                log.debug("busy file %s: not removed", path, exc_info=True)
        _changed.notify_all()


def released_in_flight() -> bool:
    """Is a dictation whose key is already up still being finished?"""
    with _lock:
        return any(released for _started, released in _tokens.values())


def wait_released(timeout_s: float) -> bool:
    """Wait until no released dictation is left, at most timeout_s. True when none is."""
    deadline = time.monotonic() + timeout_s
    with _changed:
        while any(released for _started, released in _tokens.values()):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            _changed.wait(remaining)
        return True


def reset() -> None:
    """Tests: forget every token without touching a file."""
    global _next
    with _changed:
        _tokens.clear()
        _next = 0
