"""Quartz event tap on a dedicated thread.

Iron rule: the tap callback only classifies and enqueues a primitive tuple —
no model, network, AppKit, logging, or CGEventRef ever crosses the queue.
A stalled callback gets the tap silently disabled by the macOS watchdog
(kCGEventTapDisabledByTimeout); we re-enable defensively but prevention is
the design.

Emits abstract events so the controller never sees keycodes:
  ("key_down", t) / ("key_up", t)    — the configured hotkey
  ("other_key", keycode, t)          — any KeyDown, forwarded only while
                                       the controller has armed the gate
  ("command_down", t) / ("command_up", t) — the rewrite-the-selection key, if set
  ("raw_mod", t)                     — Shift is down while the hotkey is down (only when
                                       raw_shift is on); never sent while the hotkey is up

The tap is an active filter (kCGEventTapOptionDefault) for ONE reason: while
`enter_hold` is open it swallows a plain Return so polish can land first. Every
other event is returned unchanged.
"""

from __future__ import annotations

import queue
import threading
import time

import Quartz

from .enterhold import RETURN_KEYCODES
from .typer import SYNTHETIC_MARK

# Return only counts as "plain" with none of these: replaying a plain Return for
# shift/cmd/ctrl/opt+Return would change what the user meant.
RETURN_BLOCKING_FLAGS = (Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskControl
                         | Quartz.kCGEventFlagMaskAlternate | Quartz.kCGEventFlagMaskShift)

MOUSE_DOWN_TYPES = (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventRightMouseDown,
                    Quartz.kCGEventOtherMouseDown)

# (keycode, flag mask) per configurable hotkey
KEY_SPECS = {
    "fn": (63, Quartz.kCGEventFlagMaskSecondaryFn),
    # 0x0010 = NX_DEVICERCMDKEYMASK, the right-Command device bit.
    # kCGEventFlagMaskCommand is set for EITHER cmd key, so using it would lose
    # the right-cmd key_up whenever the left cmd is also held → stuck recording.
    "right_cmd": (54, 0x0010),
    "right_option": (61, 0x0040),   # NX_DEVICERALTKEYMASK, for the same reason
}


SHIFT_KEYCODES = (56, 60)   # left and right Shift


def _is_synthetic(event) -> bool:
    return Quartz.CGEventGetIntegerValueField(event, Quartz.kCGEventSourceUserData) == SYNTHETIC_MARK


class HotkeyListener:
    def __init__(self, events_q: queue.Queue, key: str = "fn", command_key: str = "",
                 raw_shift: bool = False) -> None:
        if key not in KEY_SPECS or (command_key and command_key not in KEY_SPECS):
            raise ValueError(f"unknown hotkey {key!r}/{command_key!r}; choose from {sorted(KEY_SPECS)}")
        self.events_q = events_q
        self.keycode, self.flag_mask = KEY_SPECS[key]
        self.command_keycode, self.command_mask = KEY_SPECS.get(command_key, (None, 0))
        self._command_down = False
        # Menu-switchable at any time: Shift with the hotkey means "paste this one as heard".
        self.raw_shift = raw_shift
        # Controller sets this while ARMED/RECORDING so we forward KeyDowns
        # (combo detection + Esc). Keeps events_q silent at idle.
        self.forward_keydowns = threading.Event()
        self._down = False
        # Long-lived refs: if the CFMachPort is GC'd, re-enabling from the
        # callback breaks. Never let these fall out of scope.
        self._tap = None
        self._source = None
        self._thread: threading.Thread | None = None
        self.tap_ok = False
        self.reenable_count = 0
        self.edit_reenables = 0
        # Monotonic time of the user's last real key or mouse press. Live polish
        # only rewrites typed text if nothing happened after the dictation began.
        self.last_user_input = 0.0
        self.last_user_input_kind = ""  # what it was ("key:36", "mouse", ...), for polish logs
        # EnterHold, set by the app. None = never swallow anything.
        self.enter_hold = None
        # Typer.editing, set by the app: a polish edit's key burst is running.
        self.editing = None
        self._swallowed_up: set[int] = set()  # Return keycodes whose keydown we ate

    def _resync(self, now: float) -> None:
        """After the tap was off, catch up a release that fell in the gap. Without it _down stayed
        set: the recording ran to max_seconds and the next press was swallowed as a repeat.
        Only a release, never a press (a press missed in the gap may have been an fn-combo), and
        only when the modifier flags and the key's own state both say it is up: a wrong "up"
        would cut a dictation short while the key is still held."""
        state = Quartz.kCGEventSourceStateCombinedSessionState
        flags = Quartz.CGEventSourceFlagsState(state)
        if self._down and not flags & self.flag_mask and not Quartz.CGEventSourceKeyState(state, self.keycode):
            self._down = False
            self.events_q.put(("key_up", now))
        if (self._command_down and self.command_keycode is not None and not flags & self.command_mask
                and not Quartz.CGEventSourceKeyState(state, self.command_keycode)):
            self._command_down = False
            self.events_q.put(("command_up", now))

    def _callback(self, proxy, type_, event, refcon):
        if type_ in (Quartz.kCGEventTapDisabledByTimeout, Quartz.kCGEventTapDisabledByUserInput):
            self.reenable_count += 1
            if self.editing is not None and self.editing.is_set():
                # Our own burst of synthetic keys timed the tap out; real keys pressed
                # from now on are still seen and still stop the edit. (Counted, not
                # logged: no logging in the callback. The polish log line reports it.)
                self.edit_reenables += 1
            else:
                # Events were missed while the tap was off: assume the user acted.
                self.last_user_input = time.monotonic()
                self.last_user_input_kind = "tap_reenabled"
            if self._tap is not None:
                Quartz.CGEventTapEnable(self._tap, True)
            self._resync(time.monotonic())
            return event
        now = time.monotonic()
        if type_ == Quartz.kCGEventFlagsChanged:
            keycode = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            if keycode == self.keycode:
                pressed = bool(Quartz.CGEventGetFlags(event) & self.flag_mask)
                if pressed != self._down:
                    self._down = pressed
                    self.events_q.put(("key_down" if pressed else "key_up", now))
                    if pressed and self.raw_shift and Quartz.CGEventGetFlags(event) & Quartz.kCGEventFlagMaskShift:
                        self.events_q.put(("raw_mod", now))    # Shift was already down
            elif keycode in SHIFT_KEYCODES and self.raw_shift:
                if self._down and Quartz.CGEventGetFlags(event) & Quartz.kCGEventFlagMaskShift:
                    self.events_q.put(("raw_mod", now))        # Shift pressed while fn is held
            elif keycode == self.command_keycode:
                pressed = bool(Quartz.CGEventGetFlags(event) & self.command_mask)
                if pressed != self._command_down:
                    self._command_down = pressed
                    self.events_q.put(("command_down" if pressed else "command_up", now))
        elif type_ == Quartz.kCGEventKeyUp:
            # only the keyup matching a Return we swallowed is eaten
            if self._swallowed_up:
                keycode = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
                if keycode in self._swallowed_up and not _is_synthetic(event):
                    self._swallowed_up.discard(keycode)
                    return None
        elif type_ == Quartz.kCGEventKeyDown:
            # our own live typing: not a user key, must not look like an fn-combo
            if _is_synthetic(event):
                return event
            keycode = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            hold = self.enter_hold
            if hold is not None and hold.active.is_set():
                if (keycode in RETURN_KEYCODES
                        and not Quartz.CGEventGetFlags(event) & RETURN_BLOCKING_FLAGS
                        and hold.swallow(keycode)):
                    self._swallowed_up.add(keycode)
                    return None  # held Return: not user input, not an fn-combo key
            self.last_user_input = now
            self.last_user_input_kind = f"key:{keycode}"
            if self._down or self._command_down or self.forward_keydowns.is_set():
                self.events_q.put(("other_key", keycode, now))
        elif type_ in MOUSE_DOWN_TYPES:
            self.last_user_input = now
            self.last_user_input_kind = "mouse"
        return event

    def start(self) -> bool:
        """Create the tap on a dedicated thread. Returns tap creation success."""
        created = threading.Event()

        def run() -> None:
            mask = (Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged)
                    | Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
                    | Quartz.CGEventMaskBit(Quartz.kCGEventKeyUp))
            for t in MOUSE_DOWN_TYPES:
                mask |= Quartz.CGEventMaskBit(t)
            self._tap = Quartz.CGEventTapCreate(
                Quartz.kCGSessionEventTap,
                Quartz.kCGHeadInsertEventTap,
                Quartz.kCGEventTapOptionDefault,
                mask,
                self._callback,
                None,
            )
            if self._tap is None:
                created.set()
                return
            self._source = Quartz.CFMachPortCreateRunLoopSource(None, self._tap, 0)
            Quartz.CFRunLoopAddSource(
                Quartz.CFRunLoopGetCurrent(), self._source, Quartz.kCFRunLoopCommonModes
            )
            Quartz.CGEventTapEnable(self._tap, True)
            self.tap_ok = True
            created.set()
            Quartz.CFRunLoopRun()

        self._thread = threading.Thread(target=run, name="dictum-tap", daemon=True)
        self._thread.start()
        created.wait(timeout=5)
        return self.tap_ok
