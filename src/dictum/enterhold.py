"""Hold a Return keypress while a polish is pending, then replay it.

The user often dictates into a chat box and hits Return right after releasing
fn, before polish lands. Return would count as a touch (polish aborts) and send
the raw text. Instead the tap swallows it, and once polish finishes we post one
synthetic Return, so the corrected text is what gets sent.

Threads: the tap thread calls swallow() (tiny, lock held for a few attribute
reads); the polish/controller threads call open()/finish(); the cap timer thread
calls finish(). The synthetic Return is always posted OUTSIDE the lock."""

from __future__ import annotations

import logging
import threading
import time

log = logging.getLogger("dictum")

RETURN_KEYCODES = (36, 76)  # kVK_Return, kVK_ANSI_KeypadEnter
HOLD_CAP_S = 3.0


class EnterHold:
    def __init__(self, post_return, cap_s: float = HOLD_CAP_S, clock=time.monotonic) -> None:
        self.post_return = post_return  # post_return(keycode): synthetic, tagged Return down+up
        self.cap_s = cap_s
        self.clock = clock
        self._lock = threading.Lock()
        self.active = threading.Event()
        self._gen: int | None = None
        self._deadline = 0.0
        self._held_at: float | None = None
        self._keycode = 36
        self._timer: threading.Timer | None = None
        self._replay = post_return
        # gen whose Return was released by the cap while its polish still ran: the
        # replacement would now land AFTER the send, so polish must abort.
        self.sent_early_gen: int | None = None

    def open(self, gen: int, *, replay=None) -> None:
        """Fn just released with a polish expected for `gen`."""
        with self._lock:
            self._cancel_timer()
            self._gen = gen
            self._replay = replay or self.post_return
            self._held_at = None
            self._deadline = self.clock() + self.cap_s
            self.active.set()
            self._timer = threading.Timer(self.cap_s, self.finish, kwargs={"gen": gen, "reason": "cap"})
            self._timer.daemon = True
            self._timer.start()

    def swallow(self, keycode: int) -> bool:
        """Tap thread: True = eat this Return keydown."""
        if not self.active.is_set():
            return False
        with self._lock:
            now = self.clock()
            if not self.active.is_set() or now >= self._deadline:
                return False
            if self._held_at is None:
                self._held_at = now
                self._keycode = keycode
            return True

    def holding(self, gen: int) -> bool:
        """A Return for `gen` is being held, so finish() will send it."""
        with self._lock:
            return self.active.is_set() and self._gen == gen and self._held_at is not None

    def finish(self, gen: int | None = None, reason: str = "done") -> None:
        """Polish is over (any result), a new dictation began (gen=None), or the cap hit."""
        with self._lock:
            if not self.active.is_set() or (gen is not None and gen != self._gen):
                return
            self.active.clear()
            self._cancel_timer()
            held_at, keycode, owner = self._held_at, self._keycode, self._gen
            replay = self._replay
            self._held_at = None
            if held_at is not None and reason == "cap":
                self.sent_early_gen = owner
            held = self.clock() - held_at if held_at is not None else 0.0
        if held_at is None:
            return
        log.info("polish hold_enter held=%.2fs reason=%s", held, reason)
        try:
            replay(keycode)
        except Exception:
            log.exception("hold_enter replay failed")

    def _cancel_timer(self) -> None:
        t, self._timer = self._timer, None
        if t is not None and t is not threading.current_thread():
            t.cancel()
