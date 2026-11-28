"""Hold/combo state machine on its own thread.

Owns recorder start/stop and is the ONLY writer of AppState.generation.
Receives abstract events from the tap thread via events_q; emits Jobs via
the injected on_job sink (jobs_q.put in the app, print in probe mode).
"""

from __future__ import annotations

import logging
import queue
import subprocess
import time

from AppKit import NSWorkspace

from . import busy
from .state import AppState, Phase

log = logging.getLogger("dictum")

ESC_KEYCODE = 53
RAW_NOTE = "raw: no cleanup"
DOUBLE_TAP_S = 0.4      # two taps this close start hands-free recording

SOUNDS = {
    "start": "/System/Library/Sounds/Pop.aiff",
    "stop": "/System/Library/Sounds/Tink.aiff",
    "notready": "/System/Library/Sounds/Basso.aiff",
}


def _play(state: AppState, name: str) -> None:
    if state.sounds_enabled:
        subprocess.Popen(
            ["/usr/bin/afplay", SOUNDS[name]],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def _frontmost_app() -> str:
    try:
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        return str(app.localizedName()) if app else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


class Controller:
    def __init__(self, events_q, recorder, on_job, state: AppState, *,
                 hold_threshold_ms: int = 180, max_seconds: int = 90,
                 forward_keydowns=None, on_record_start=None, live=None,
                 hands_free: bool = False, hands_free_max_s: int = 600,
                 on_command=None, audio_guard=None) -> None:
        self.events_q = events_q
        self.recorder = recorder
        self.on_job = on_job
        self.state = state
        self.hold_threshold = hold_threshold_ms / 1000.0
        self.max_seconds = max_seconds
        # threading.Event from HotkeyListener; set while we want KeyDowns
        self.forward_keydowns = forward_keydowns
        # Pipeline.prewarm in the app: pages the model in while the user talks.
        self.on_record_start = on_record_start
        # Live typing hook: enabled() -> bool, begin(gen, rec_id, pressed_at) -> LiveSession.
        self.live = live
        self.hands_free = hands_free
        self.hands_free_max_s = hands_free_max_s
        # on_command(audio, app, gen): hold the second key, say how to rewrite the selection.
        self.on_command = on_command
        # OutputMute in the app when "mute while dictating" is on: mute()/restore().
        self.audio_guard = audio_guard
        self._last_tap_at = 0.0
        self.running = True

    def _set_gate(self, on: bool) -> None:
        if self.forward_keydowns is not None:
            (self.forward_keydowns.set if on else self.forward_keydowns.clear)()

    def run(self) -> None:
        while self.running:
            try:
                ev = self.events_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if ev[0] == "command_down" and self.on_command is not None and self.state.ready:
                self._command_armed(pressed_at=ev[1])
                continue
            if ev[0] != "key_down":
                continue  # stray key_up/other_key while IDLE
            if not self.state.ready:
                _play(self.state, "notready")
                self.state.status_text = "still loading model"
                # swallow events until release so we start clean
                self._drain_until_release()
                continue
            try:
                self._armed(pressed_at=ev[1])
            except Exception:  # noqa: BLE001 - one bad dictation must not end the hotkey for the day
                self._recover_from_error()

    def _recover_from_error(self) -> None:
        """An unexpected error in a dictation: log it, drop the recording, free its busy token
        and go back to idle, so the next press works. Without this the thread ended and the key
        did nothing until a restart."""
        log.exception("dictation failed in the controller")
        try:
            self.recorder.discard()
        except Exception:  # noqa: BLE001
            log.exception("discarding the recording failed too")
        self.state.phase = Phase.IDLE
        self._set_gate(False)
        token = getattr(self.state, "busy_token", 0)
        if token:
            self.state.busy_token = 0
            busy.end(token)
        self.state.status_text = "error — see log"
        try:
            from . import injector      # here: the controller is tested without AppKit side effects
            injector.notify("dictum", "That dictation hit an error and was dropped — see the log")
        except Exception:  # noqa: BLE001
            pass

    def _drain_until_release(self) -> None:
        while True:
            try:
                ev = self.events_q.get(timeout=5)
            except queue.Empty:
                return
            if ev[0] == "key_up":
                return

    def _armed(self, pressed_at: float) -> None:
        """ARMED: recorder runs from the first instant (no clipped onset while the mic is on;
        after it has rested, the moment it takes to wake is lost),
        but nothing is committed until the hold threshold passes with no
        other key pressed (fn+arrow etc. must not trigger dictation)."""
        self.state.phase = Phase.ARMED
        self.state.status_text = ""  # drop any stale "cancelled"/"pasted raw" message
        self.state.raw = False
        self.state.bump_generation()
        token = busy.begin()      # a dictation is in progress from the key going down
        self.state.busy_token = token
        self._set_gate(True)
        deadline = pressed_at + self.hold_threshold
        try:
            self.recorder.start()      # inside the try: if it raises, the token is still ended
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._recording(started_at=pressed_at)
                    return
                try:
                    ev = self.events_q.get(timeout=remaining)
                except queue.Empty:
                    continue
                if ev[0] == "key_up":  # short tap
                    if self.hands_free and ev[1] - self._last_tap_at <= DOUBLE_TAP_S:
                        self._last_tap_at = 0.0
                        self._recording(started_at=pressed_at, locked=True)
                        return
                    self._last_tap_at = ev[1]
                    self.recorder.discard()
                    return
                if ev[0] == "raw_mod":    # Shift held with the key: this one is pasted as heard
                    self._mark_raw()
                    continue
                if ev[0] == "other_key":  # fn-combo (fn+arrow, fn+delete...)
                    self.recorder.discard()
                    self._combo()
                    return
        finally:
            if self.state.phase in (Phase.ARMED, Phase.RECORDING):
                self.state.phase = Phase.IDLE
            self._set_gate(False)
            self._end_raw()
            if getattr(self.state, "busy_token", 0) == token:
                self.state.busy_token = 0      # no job or session took it: a tap, a combo, Esc, an error
                busy.end(token)

    def _mark_raw(self, session=None) -> None:
        self.state.raw = True
        self.state.status_text = RAW_NOTE
        if session is not None:
            session.raw = True    # live mode: no more fixes, from now on

    def _end_raw(self) -> None:
        """The dictation is over (committed, cancelled or dropped): the next one starts normal."""
        self.state.raw = False
        if self.state.status_text == RAW_NOTE:
            self.state.status_text = ""

    def _combo(self) -> None:
        """Wait out the combo: ignore everything until the hotkey releases."""
        self.state.phase = Phase.IDLE
        while True:
            try:
                ev = self.events_q.get(timeout=5)
            except queue.Empty:
                return
            if ev[0] == "key_up":
                return

    def _recording(self, started_at: float, locked: bool = False) -> None:
        """locked: double-tapped, so it runs until the next tap instead of the key's release."""
        self.state.phase = Phase.RECORDING
        session = self._begin_live(started_at)
        if session is not None and self.state.raw:
            session.raw = True    # Shift was down before the recording began: born raw
        if session is not None:
            session.busy, self.state.busy_token = getattr(self.state, "busy_token", 0), 0   # it ends the token
        # In live mode the first pass IS the prewarm.
        if session is None and self.on_record_start is not None:
            try:
                self.on_record_start()
            except Exception:
                log.exception("on_record_start failed")
        _play(self.state, "start")
        if locked:
            self.state.status_text = "hands-free: tap to stop"
        self._guard("mute")
        cap = started_at + (self.hands_free_max_s if locked else self.max_seconds)
        try:
            while True:
                remaining = cap - time.monotonic()
                if remaining <= 0:
                    # stuck-key safety: process, don't drop
                    self._finish_recording(session, time.monotonic())
                    if not locked:
                        self._drain_until_release()
                    return
                try:
                    ev = self.events_q.get(timeout=remaining)
                except queue.Empty:
                    continue
                if ev[0] == ("key_down" if locked else "key_up"):
                    self._finish_recording(session, ev[1])
                    return
                if ev[0] == "other_key" and ev[1] == ESC_KEYCODE:
                    self._guard("restore")
                    if session is not None:
                        session.cancel()
                        busy.end(session.busy)
                    self.recorder.discard()
                    self.state.bump_generation()  # a released paste-mode dictation still lands
                    self.state.status_text = "cancelled"
                    if not locked:
                        self._drain_until_release()
                    return
                if ev[0] == "raw_mod":
                    self._mark_raw(session)
        except Exception:
            if session is not None:      # it took the busy token: no one else will end it
                session.cancel()
                busy.end(session.busy)
            raise
        finally:
            self._guard("restore")
            self._end_raw()
            if locked and self.state.status_text.startswith("hands-free"):
                self.state.status_text = ""

    def _guard(self, action: str) -> None:
        if self.audio_guard is not None:
            try:
                getattr(self.audio_guard, action)()
            except Exception:
                log.exception("audio guard %s failed", action)

    def _finish_recording(self, session, released_at: float) -> None:
        self._guard("restore")
        if session is not None:
            self._commit_live(session, released_at)
        else:
            self._commit()

    def _command_armed(self, pressed_at: float) -> None:
        """Hold the second key and say how to rewrite the selected text. Same rules as the
        main key: a quick tap or a key combo does nothing."""
        self.state.phase = Phase.ARMED
        self.state.status_text = ""
        self._set_gate(True)
        self.recorder.start(spool=False)   # an instruction, not a dictation: nothing to save
        deadline = pressed_at + self.hold_threshold
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    # Only now: this key also types accents, and a new generation would
                    # abort the fix of the dictation before it.
                    self.state.bump_generation()
                    self._command_recording(pressed_at)
                    return
                try:
                    ev = self.events_q.get(timeout=remaining)
                except queue.Empty:
                    continue
                if ev[0] == "command_up":
                    self.recorder.discard()
                    return
                if ev[0] == "other_key":      # right-option typing: an accent, a symbol
                    self.recorder.discard()
                    self._wait_command_up()
                    return
        finally:
            if self.state.phase in (Phase.ARMED, Phase.RECORDING):
                self.state.phase = Phase.IDLE
            self._set_gate(False)

    def _wait_command_up(self) -> None:
        while True:
            try:
                ev = self.events_q.get(timeout=5)
            except queue.Empty:
                return
            if ev[0] == "command_up":
                return

    def _command_recording(self, started_at: float) -> None:
        self.state.phase = Phase.RECORDING
        _play(self.state, "start")
        cap = started_at + self.max_seconds
        while True:
            remaining = cap - time.monotonic()
            if remaining > 0:
                try:
                    ev = self.events_q.get(timeout=remaining)
                except queue.Empty:
                    continue
                if ev[0] == "other_key" and ev[1] == ESC_KEYCODE:
                    self.recorder.discard()
                    self.state.bump_generation()
                    self.state.status_text = "cancelled"
                    self._wait_command_up()
                    return
                if ev[0] != "command_up":
                    continue
            audio = self.recorder.stop()
            _play(self.state, "stop")
            self.state.phase = Phase.PROCESSING
            self.on_command(audio, _frontmost_app(), self.state.generation())
            if remaining <= 0:
                self._wait_command_up()
            return

    def _begin_live(self, started_at: float):
        if not (self.live and self.live.enabled()):
            return None
        try:
            return self.live.begin(self.state.generation(), getattr(self.recorder, "rec_id", 0), started_at)
        except Exception:
            log.exception("live begin failed")
            return None

    def _commit_live(self, session, released_at: float) -> None:
        """Hand the full audio to the live worker for its final pass. No job is
        queued: the session is already on the worker's queue. The typer's end
        callback returns the phase to IDLE. A new press never cancels a session;
        only Esc does."""
        busy.release(session.busy)
        audio = self.recorder.stop(trim=False)  # raw: the worker's sample offsets must stay valid
        _play(self.state, "stop")
        self.state.phase = Phase.PROCESSING
        session.finish(audio, released_at)
        on_release = getattr(self.live, "on_release", None)
        if on_release is not None:
            try:
                on_release(session)
            except Exception:
                log.exception("on_release failed")

    def _commit(self) -> None:
        audio = self.recorder.stop()
        _play(self.state, "stop")
        self.state.phase = Phase.PROCESSING
        self.on_job(audio, _frontmost_app(), self.state.generation())
