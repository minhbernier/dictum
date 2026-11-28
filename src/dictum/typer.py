"""Human-paced live typing: one synthetic key event per character.

Why each choice:
- flags are forced to 0 on every event. The user is physically HOLDING fn while we
  type, and fn+letter fires macOS Globe shortcuts (fn+E emoji, fn+F full screen,
  fn+A focus Dock, fn+N, fn+Q, fn+C, fn+H).
- private event source: its modifier state is independent of the hardware's.
- posted at kCGSessionEventTap: this is after HID-level processing.
- TYPE_KEYCODE is a key with no Globe shortcut. The unicode string carries the text.
- every event is tagged with SYNTHETIC_MARK so dictum's own hotkey tap ignores it.
  Otherwise our typing would look like an fn-combo and kill the next dictation."""

from __future__ import annotations

import logging
import queue
import random
import threading
import time

import Quartz

log = logging.getLogger("dictum")

SYNTHETIC_MARK = 0x64696374     # "dict", in kCGEventSourceUserData
TYPE_KEYCODE = 50               # kVK_ANSI_Grave: no Globe+key binding (0='A' is Globe+A = focus Dock)
LIVE_DRAIN_S = 0.35             # while held: spread the backlog over ~this long (smooth, ≤~0.4s behind)
MIN_CHAR_S = 0.003
MAX_CHAR_S = 0.045              # ~22 chars/s at most: visibly typed, never slower than speech needs
JITTER = 0.35                   # ±35% per char so it doesn't look mechanical
SPACE_PAUSE = 1.5               # small extra beat after a space, only when not catching up
SPACE_PAUSE_MIN_S = 0.015       # unjittered delay must exceed this for the space beat
DELETE_KEYCODE = 51             # kVK_Delete (backspace)
LEFT_KEYCODE, RIGHT_KEYCODE = 123, 124
EDIT_KEY_S = 0.0                # polish: pause per arrow/backspace/insert (config edit_key_ms); 0 =
                                # one burst, so the caret's trip is over before a frame is drawn
INSERT_UNITS = 20               # CGEventKeyboardSetUnicodeString's limit per event
WALK_ABORT_EVERY = 25           # re-check abort this often while the caret walks left
BURST_KEYS = 25                 # polish keys per burst; a bigger burst reaches a terminal app as
BURST_GAP_S = 0.002             # one huge input chunk and Claude Code dropped most of a 165-arrow
                                # walk back (caret left mid-text). 25 + 2 ms gaps: ~30 ms per fix
DIVERT_POLL_S = 0.05            # another app frontmost: re-check this often...
DIVERT_POLLS = 12               # ...for ~0.6 s before diverting (a blip of focus isn't a switch)

_source = None


def _event_source():
    global _source
    if _source is None:
        _source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
    return _source


def make_key_events(text_unit: str) -> tuple:
    """(down, up) CGEvents carrying text_unit (one char, or up to INSERT_UNITS UTF-16
    units for a polish insert). Built here, posted only by QuartzPoster."""
    n_units = len(text_unit.encode("utf-16-le")) // 2  # 2 for a non-BMP char
    events = []
    for down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(_event_source(), TYPE_KEYCODE, down)
        Quartz.CGEventKeyboardSetUnicodeString(ev, n_units, text_unit)
        Quartz.CGEventSetFlags(ev, 0)
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGEventSourceUserData, SYNTHETIC_MARK)
        events.append(ev)
    return tuple(events)


def make_keycode_events(keycode: int) -> tuple:
    """(down, up) for a bare key (backspace, arrows), flags cleared and tagged like typed text."""
    events = []
    for down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(_event_source(), keycode, down)
        Quartz.CGEventSetFlags(ev, 0)
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGEventSourceUserData, SYNTHETIC_MARK)
        events.append(ev)
    return tuple(events)


class QuartzPoster:
    def post(self, text_unit: str) -> None:
        for ev in make_key_events(text_unit):
            Quartz.CGEventPost(Quartz.kCGSessionEventTap, ev)

    def post_key(self, keycode: int) -> None:
        for ev in make_keycode_events(keycode):
            Quartz.CGEventPost(Quartz.kCGSessionEventTap, ev)


def char_delay(backlog: int, released: bool, rng=random.random) -> float:
    if released:     # the user is waiting: a shrinking backlog must not slow the last chars
        d = MIN_CHAR_S
    else:
        d = min(MAX_CHAR_S, max(MIN_CHAR_S, LIVE_DRAIN_S / max(backlog, 1)))
    return d * (1 + JITTER * (2 * rng() - 1))


class Typer:
    """Single daemon thread 'dictum-typer'. Never called from the tap thread."""

    def __init__(self, poster=None, *, on_session_end=None, sleep=time.sleep,
                 clock=time.monotonic, rng=random.random,
                 secure_check=None, front_app=None, copy_text=None, copy_secure=None,
                 notify=None, edit_key_s: float = EDIT_KEY_S, chunked_insert: bool = False) -> None:
        from . import injector

        self.poster = poster or QuartzPoster()
        self.on_session_end = on_session_end
        self.sleep, self.clock, self.rng = sleep, clock, rng
        self.secure_check = secure_check or injector.secure_input_active
        self.front_app = front_app or injector.frontmost_app
        self.copy_text = copy_text or injector.copy_only
        self.copy_secure = copy_secure or injector.copy_with_expiry
        self.notify = notify or injector.notify
        self.edit_key_s = edit_key_s
        self.chunked_insert = chunked_insert
        # Set while a polish edit runs: our burst of synthetic keys can get the hotkey
        # tap disabled by timeout, and that re-enable must not read as the user acting.
        self.editing = threading.Event()
        self._burst = 0  # polish keys posted since the last BURST_GAP_S
        self.on_idle = None  # on_idle(session), typer thread: caught up with every word fed
        self._q: queue.Queue = queue.Queue()
        self._pending = 0
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="dictum-typer", daemon=True)
        self._thread.start()

    def feed(self, session, text: str) -> None:
        with self._lock:
            self._pending += len(text)
        plan_lock = getattr(session, "plan_lock", None)
        if plan_lock is not None:
            with plan_lock:
                session.planned += text
        self._q.put(("text", session, text))

    def end(self, session) -> None:
        self._q.put(("end", session))

    def replace(self, session, edits, *, region_start: int, region: str, snap_len: int,
                from_end: bool = False, abort, on_done) -> None:
        """Apply polish edits (polish.plan_edits, offsets into a snapshot of session.screen
        that was snap_len long) on the typer thread, serialised with any new typing.

        Offsets count from the start of the text (a sentence fixed while the user keeps
        talking: only text after it grows) or, with from_end, from the end (the release
        fix: an earlier sentence's fix may still land first and shift it). Nothing is
        posted unless the screen still holds `region` there.

        abort() returns None or what the user did ("key:36", "mouse@..."); it is checked
        before starting, between edits and during the caret's walk, never mid-delete.
        Every edit is all-or-nothing, so a stop never leaves half a word. on_done(result)
        gets "ok", "aborted"/"diverted"/"screen_changed" (nothing posted), "partial"
        (some edits applied) or "error"."""
        self._q.put(("replace", session, edits, region_start, region, snap_len, from_end,
                     abort, on_done))

    def post_key_queued(self, keycode: int, *, guard=None) -> None:
        """Post one key in typing order: after any edit already queued or running, so a
        replayed Return can never land while the caret is away from the end."""
        self._q.put(("key", keycode, guard))

    def _add_pending(self, n: int) -> None:
        with self._lock:
            self._pending += n

    def _backlog(self) -> int:
        with self._lock:
            return self._pending

    def _run(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item[0] == "text":
                    self._type_chunk(item[1], item[2])
                elif item[0] == "replace":
                    self._replace(*item[1:])
                elif item[0] == "key":
                    if item[2] is None or item[2]():
                        self.poster.post_key(item[1])
                    else:   # the target changed since: say so, or a missing send looks random
                        log.info("key %d dropped: app, field or dictation changed", item[1])
                else:
                    self._finish(item[1])
            except Exception:
                log.exception("typer item failed")

    def _check_divert(self, s) -> None:
        if getattr(s, "hidden", False) or self.secure_check():
            s.diverted = "secure"
        else:
            front = self.front_app()
            polls = 0
            while front != s.app_name and "unknown" not in (front, s.app_name):
                if polls == DIVERT_POLLS:
                    break
                self.sleep(DIVERT_POLL_S)
                polls += 1
                front = self.front_app()
            else:
                return
            s.diverted = "focus"
            s.diverted_to = front

    def _type_chunk(self, s, text: str) -> None:
        remaining = len(text)  # pending still owed for this chunk (kept right even on error)
        try:
            for ch in text:
                if s.cancelled or s.diverted:
                    return
                self._check_divert(s)
                if s.diverted:
                    return
                self.poster.post(ch)
                s.screen += ch
                now = self.clock()
                if s.first_char_at is None:
                    s.first_char_at = now
                s.last_char_at = now
                s.chars += 1
                remaining -= 1
                self._add_pending(-1)
                released = s.finished.is_set()
                backlog = self._backlog()
                delay = char_delay(backlog, released, rng=self.rng)
                if ch == " " and char_delay(backlog, released, rng=lambda: 0.5) > SPACE_PAUSE_MIN_S:
                    delay *= SPACE_PAUSE
                self.sleep(delay)
        finally:
            if remaining:
                self._add_pending(-remaining)
        if self.on_idle is not None and not self._backlog() and not (s.cancelled or s.diverted):
            try:
                self.on_idle(s)  # caught up: everything committed so far is on screen
            except Exception:
                log.exception("on_idle failed")

    def _pause(self) -> None:
        if self.edit_key_s:
            self.sleep(self.edit_key_s)
        self._burst += 1
        if self._burst >= BURST_KEYS:
            self._burst = 0
            self.sleep(BURST_GAP_S)

    def _keys(self, keycode: int, n: int) -> None:
        for _ in range(n):
            self.poster.post_key(keycode)
            self._pause()

    def _insert(self, text: str) -> None:
        if not self.chunked_insert:
            for ch in text:
                self.poster.post(ch)
                self._pause()
            return
        chunk = ""
        for ch in text:
            if len((chunk + ch).encode("utf-16-le")) // 2 > INSERT_UNITS:
                self.poster.post(chunk)
                self._pause()
                chunk = ""
            chunk += ch
        if chunk:
            self.poster.post(chunk)
            self._pause()

    def _replace(self, s, edits, region_start, region, snap_len, from_end, abort,
                 on_done) -> None:
        """Right to left: walk the caret to each edit, fix it, and walk back to the end.
        s.screen is updated after every edit so it always matches what is on screen."""
        result = "ok"
        try:
            if s.polish_dead:                 # given up on while this waited in the queue
                result = "aborted"
                return
            screen = s.screen
            shift = len(screen) - snap_len if from_end else 0
            start = region_start + shift
            if shift < 0 and from_end or screen[start:start + len(region)] != region:
                result = "screen_changed"
                return
            self._check_divert(s)
            if s.diverted:
                result = "diverted"
                return
            if abort():
                result = "aborted"
                return
            self.editing.set()
            self._burst = 0
            caret = len(screen)

            def stopped() -> bool:
                """A click mid-walk must not send the rest of the arrows and the delete to
                wherever the caret is now; a key press still gets the caret back home."""
                stop = abort()
                if stop and not str(stop).startswith("mouse"):
                    self._keys(RIGHT_KEYCODE, len(screen) - caret)
                return bool(stop)

            for i, e in enumerate(reversed(edits)):
                e0, e1 = e.start + shift, e.end + shift
                if i and stopped():
                    result = "partial"
                    return
                while caret > e1:
                    step = min(caret - e1, WALK_ABORT_EVERY)
                    self._keys(LEFT_KEYCODE, step)
                    caret -= step
                    if stopped():
                        result = "partial"
                        return
                self._keys(DELETE_KEYCODE, e1 - e0)
                if e.insert:
                    self._insert(e.insert)
                screen = screen[:e0] + e.insert + screen[e1:]
                s.screen = screen
                with s.plan_lock:   # planned starts with screen, so the same offsets hold
                    s.planned = s.planned[:e0] + e.insert + s.planned[e1:]
                caret = e0 + len(e.insert)
            self._keys(RIGHT_KEYCODE, len(screen) - caret)
        except Exception:
            log.exception("polish replace failed")
            result = "error"
        finally:
            self.editing.clear()
            on_done(result)

    def _finish(self, s) -> None:
        try:
            full = "".join(s.full_text)
            if s.diverted == "secure" or (getattr(s, "hidden", False) and s.diverted == "focus"):
                self.copy_secure(full)
                self.notify("dictum", "Secure input field — text on your clipboard for 30s (⌘V)")
            elif s.diverted == "focus":
                self.copy_text(full)
                self.notify("dictum", "App changed while typing — full text on your clipboard")
        except Exception:
            log.exception("typer divert handling failed")
        drained = getattr(s, "drained", None)
        if drained is not None:
            drained.set()
        if self.on_session_end is not None:
            self.on_session_end(s)

