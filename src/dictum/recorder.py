"""Mic capture. One PortAudio stream is opened once and kept; start/stop/discard only toggle a
flag and clear/snapshot the buffer, so the hot path never opens or closes a stream (fn taps and
combos would glitch audio).

Between dictations the stream rests: it is stopped, not closed, MIC_REST_S after a recording
(MIC_REST_AFTER_TAP_S after a tap or an fn combo that recorded nothing). macOS then stops showing
the microphone as in use, and the audio hardware can sleep. The next key press wakes it from
the watchdog thread, so the hotkey path never waits on CoreAudio. [audio] keep_mic_on keeps it
running instead.

A watchdog reopens the stream when it stops calling back. PortAudio streams die
silently when the audio hardware changes under them (headphones connected, a
device added or removed, some wakes from sleep); the app then records 0.00 s on
every press until it is relaunched (2026-11-14: dead from 20:00 to the next noon).

Every call into CoreAudio that can block (opening the mic at launch, and the watchdog's resting,
waking and reopening) runs on a STUCK_S clock. CoreAudio can deadlock a stop against its own I/O thread: on 2026-11-21 a rest met a
change of the default input, the stop waited on a lock the I/O thread held while that thread
waited on one the stop held, and the mic stayed dead for a day with nothing said. Nothing in
that process can get the mic back, since every later PortAudio call waits on the same locks,
so a stuck call is handed to on_stuck: the app restarts dictum, and the new process has a
working mic.
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
MIN_SECONDS = 0.4
NOISE_FLOOR_RMS = 1e-4
STALL_S = 3.0        # an open stream calls back every few ms; this long with nothing means it died
WATCH_EVERY_S = 2.0
STUCK_S = 20.0       # a stop or a start takes milliseconds and a reopen well under a second
RESTING, WAKING, REOPENING, OPENING = ("resting the mic", "waking the mic", "reopening the mic",
                                       "opening the mic")    # what can get stuck
MIC_REST_S = 30.0           # after a recording: back-to-back dictations don't wait for the mic
MIC_REST_AFTER_TAP_S = 3.0  # after a tap, an fn combo or a cancel
WAKE_TIMEOUT_S = 2.0        # a built-in mic calls back within milliseconds; a Bluetooth one can take ~1 s

log = logging.getLogger("dictum")


def pick_input_device(preference: str = "auto") -> int | None:
    """Pin the built-in mic by default — recording through AirPods drops them
    to degraded HFP and pauses audio output."""
    devices = sd.query_devices()
    if preference != "auto":
        for i, d in enumerate(devices):
            if d["max_input_channels"] > 0 and preference.lower() in d["name"].lower():
                return i
        return None
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0 and "macbook" in d["name"].lower() and "microphone" in d["name"].lower():
            return i
    return None  # sounddevice default


class Recorder:
    # Class-level defaults: tests build a Recorder with __new__, and none of these may be needed.
    spool = None
    on_notice = None
    on_stuck = None
    stuck: str = ""             # what a CoreAudio call that hasn't come back was doing; "" when none
    _stuck_lock = threading.Lock()   # the instance gets its own; this one serves __new__-built tests
    _notified: set | None = None
    _press_at: dict | None = None
    _first_at: dict | None = None
    _name: str = "unknown"      # the input device's name, read where PortAudio is ours (see _cache_device_name)

    def __init__(self, device_preference: str = "auto", on_problem=None, keep_on: bool = False,
                 spool=None, on_notice=None, on_stuck=None) -> None:
        self.on_stuck = on_stuck        # called once, from a timer thread, with what got stuck in CoreAudio
        self.stuck = ""
        self._stuck_lock = threading.Lock()
        self.spool = spool              # spool.Spool: the recording is also kept in a private file
        self.on_notice = on_notice      # called with a short message about the microphone itself
        self._notified = set()          # (kind, device) already announced
        self._press_at = {}             # rec_id -> key press / first audio block, last 8 only
        self._first_at = {}
        self.on_problem = on_problem    # called with a short message when the mic cannot be recovered
        self.keep_on = keep_on          # never rest the stream between dictations
        self._reopen_lock = threading.Lock()   # two closes of one stream at once deadlock in CoreAudio
        self._recording = threading.Event()
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._rec_id = 0
        self._kept = -1        # the last recording stopped and kept (released); any other that ended was thrown away
        self._n = 0  # samples in the current recording
        self._device_preference = device_preference
        self._device = pick_input_device(device_preference)
        self._stream: sd.InputStream | None = None
        self.level = 0.0  # RMS of the latest block while recording (read by the overlay)
        self._last_cb = 0.0       # monotonic time of the latest stream callback
        self._opened = False      # open() succeeded once: from then on the watchdog keeps a stream alive
        self._closing = threading.Event()
        self._wake = threading.Event()     # start() or close() wants the watchdog thread now
        self._resting = False     # the stream is stopped on purpose (not dead): see the module doc
        self._rest_at = math.inf  # monotonic time from which an unused stream may rest
        self._woken_at = 0.0      # when the latest press asked a resting stream to start
        self._heard = threading.Event()    # set by the first callback after a wake
        self._watch: threading.Thread | None = None
        self._reopen_failures = 0

    def open(self, stuck_clock: bool = True) -> None:
        """Open the persistent stream (triggers the mic TCC prompt). It runs on the STUCK_S clock
        like the watchdog's calls, since a start can jam the same way; stuck_clock=False leaves
        it off while macOS may still be showing the permission prompt."""
        if self._stream is not None:
            return
        with self._deadline(OPENING) if stuck_clock else contextlib.nullcontext():
            self._open_stream()
            self._announce_device()
        self._opened = True
        self._closing.clear()
        self._rest_at = time.monotonic() + MIC_REST_AFTER_TAP_S   # opened at launch, not for a dictation
        if self._watch is None or not self._watch.is_alive():
            self._start_watch()

    def _start_watch(self) -> None:
        self._watch = threading.Thread(target=self._watch_loop, name="dictum-mic-watch", daemon=True)
        self._watch.start()

    def _open_stream(self) -> None:
        self._cache_device_name()

        def callback(indata, frames, time_info, status) -> None:
            self._last_cb = time.monotonic()
            if self._woken_at and not self._heard.is_set():
                self._heard.set()
            with self._lock:
                rec_id = self._rec_id if self._recording.is_set() else None
            if rec_id is not None:
                mono = indata[:, 0].copy()
                self._append(mono, rec_id)
            else:
                self.level = 0.0

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=self._device,
            callback=callback,
        )
        self._stream.start()
        self._resting = False
        self._last_cb = time.monotonic()

    def stalled(self, now: float | None = None) -> bool:
        """True when a stream should be delivering audio and has not for STALL_S."""
        if not self._opened or self._closing.is_set() or self._resting:
            return False
        if self._stream is None:    # an earlier reopen failed: keep trying
            return True
        return (time.monotonic() if now is None else now) - self._last_cb > STALL_S

    def reopen(self) -> None:
        """Replace a dead stream. PortAudio lists devices once, at init, so after a hardware
        change both its list and our device index are stale: restart it and pick again."""
        with self._reopen_lock:
            self._reopen()

    def _reopen(self) -> None:
        old, self._stream = self._stream, None
        if old is not None and self._resting:
            with contextlib.suppress(Exception):   # already stopped: aborting it again would raise
                old.close()
        elif old is not None:
            try:
                old.abort()     # stop() can block forever on a stream that already died
                old.close()
            except Exception:  # noqa: BLE001 - it is dead either way
                log.debug("mic: closing the dead stream failed", exc_info=True)
        self._resting = False
        try:
            sd._terminate()
        except Exception:  # noqa: BLE001 - already terminated: an earlier pass got this far and then failed
            log.debug("mic: PortAudio terminate failed", exc_info=True)
        sd._initialize()    # always: skipping it after a failed pass would leave PortAudio off for good
        self._device = pick_input_device(self._device_preference)
        self._open_stream()
        self._announce_device()

    def check(self, now: float | None = None) -> bool:
        """One watchdog pass: wake a resting stream someone is recording into, rest an unused
        one, replace a dead one. Returns True when it reopened the stream."""
        if not self._reopen_lock.acquire(blocking=False):
            return False            # a reopen or a close is already running
        try:
            if self._resting and not self._closing.is_set():
                return self._recording.is_set() and self._wake_up()
            if not self.stalled(now):
                if self._due_to_rest(time.monotonic() if now is None else now):
                    self._rest()
                return False
            idle = (time.monotonic() if now is None else now) - self._last_cb
            return self._replace(f"no audio for {idle:.0f}s")
        finally:
            self._reopen_lock.release()

    def _replace(self, why: str, what: str = REOPENING) -> bool:
        """Open a fresh stream in place of a dead one, with a watch for a reopen that hangs and
        a notice when it keeps failing. True when it worked; otherwise the next pass retries.
        Watchdog thread, under _reopen_lock."""
        t0 = time.monotonic()
        try:
            with self._deadline(what):
                self._reopen()
        except Exception:  # noqa: BLE001 - any PortAudio failure: try again on the next pass
            self._resting = False
            self._reopen_failures += 1
            if self._reopen_failures == 1 or self._reopen_failures % 30 == 0:
                log.exception("mic: %s, reopen failed (attempt %d)", why, self._reopen_failures)
            if self._reopen_failures == 5:
                self._problem("Microphone stopped and won't reopen. Relaunch Dictum.")
            return False
        log.warning("mic: %s, stream reopened in %.2fs device=%s after %d failed tries",
                    why, time.monotonic() - t0, self.device_name(), self._reopen_failures)
        self._reopen_failures = 0
        return True

    def _due_to_rest(self, now: float) -> bool:
        return (not self.keep_on and self._stream is not None and not self._closing.is_set()
                and not self._recording.is_set() and now >= self._rest_at)

    def _rest(self) -> None:
        """Stop the stream until the next press. Watchdog thread, under _reopen_lock."""
        stream = self._stream
        if stream is None:
            return
        try:
            with self._deadline(RESTING):
                stream.abort()       # at once: nothing is being recorded
        except Exception:  # noqa: BLE001 - a stream that can't stop is dead: the stall path replaces it
            log.debug("mic: could not rest the stream", exc_info=True)
            return
        self._resting = True
        self._woken_at = 0.0
        if self._recording.is_set():     # a press landed while it was stopping
            self._wake_up()

    def _wake_up(self) -> bool:
        """Start a resting stream again; if it won't deliver audio, replace it. Returns True when
        it had to reopen. Watchdog thread, under _reopen_lock."""
        asked = self._woken_at or time.monotonic()
        self._woken_at = asked
        self._heard.clear()
        stream = self._stream
        try:
            if stream is None:
                raise RuntimeError("no stream to wake")
            with self._deadline(WAKING):
                stream.start()
            heard = self._heard.wait(WAKE_TIMEOUT_S)
        except Exception:  # noqa: BLE001 - devices changed while it rested: open a fresh stream
            log.debug("mic: restarting the resting stream failed", exc_info=True)
            heard = False
        self._woken_at = 0.0
        if heard:
            self._resting = False
            self._last_cb = time.monotonic()
            self._reopen_failures = 0
            log.info("mic: on again, first audio %.0f ms after the key", (time.monotonic() - asked) * 1000)
            return False
        return self._replace("no audio after waking it", WAKING)   # still part of a wake: see app._keep_the_mic_on

    @contextlib.contextmanager
    def _deadline(self, what: str):
        """Run one CoreAudio call on a clock: _stuck runs if it hasn't returned after STUCK_S.
        Only these calls get a timer, so a pass that touches no audio (nearly every one) starts
        no thread."""
        call = {"done": False}
        timer = threading.Timer(STUCK_S, self._stuck, args=(what, call))
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
            with self._stuck_lock:      # a timer firing as the call returns either sees done or is undone
                call["done"] = True
                came_back = self.stuck == what
                if came_back:
                    self.stuck = ""
            if came_back:               # slow after all, not deadlocked
                log.warning("mic: macOS audio came back after %s took over %.0f s", what, STUCK_S)

    def _stuck(self, what: str, call: dict | None = None) -> None:
        """Timer thread: a CoreAudio call has run STUCK_S, which no working stop, start or reopen
        does. Said once; on_stuck (the app) restarts dictum, since no later PortAudio call in this
        process can return (see the module doc)."""
        with self._stuck_lock:
            if self.stuck or (call is not None and call["done"]):
                return
            self.stuck = what
        log.error("mic: stuck %.0f s inside macOS audio while %s", STUCK_S, what)
        if self.on_stuck is not None:
            try:
                self.on_stuck(what)
                return
            except Exception:  # noqa: BLE001 - then the user is still told
                log.exception("mic: on_stuck failed")
        self._problem("The microphone is stuck in macOS audio. Quit Dictum and start it again.")

    def _problem(self, message: str) -> None:
        if self.on_problem is not None:
            try:
                self.on_problem(message)
            except Exception:  # noqa: BLE001 - a failed notification must not kill the watchdog
                log.debug("mic: on_problem failed", exc_info=True)

    def _watch_loop(self) -> None:
        while not self._closing.is_set():
            self._wake.wait(WATCH_EVERY_S)
            self._wake.clear()
            if self._closing.is_set():
                return
            try:
                self.check()
            except Exception:  # noqa: BLE001 - this thread is the only thing that wakes a resting mic
                log.exception("mic: watchdog pass failed")

    def _append(self, mono: np.ndarray, rec_id: int | None = None) -> None:
        with self._lock:
            if not self._recording.is_set() or (rec_id is not None and rec_id != self._rec_id):
                return
            if self._n == 0:
                self._stamp("_first_at", self._rec_id)
            self._chunks.append(mono)
            self._n += len(mono)
            self.level = float(np.sqrt(np.mean(mono * mono))) if len(mono) else 0.0

    @property
    def rec_id(self) -> int:
        return self._rec_id

    def available(self, rec_id: int) -> int:
        """Samples captured so far in recording rec_id (0 if it's no longer current)."""
        with self._lock:
            return self._n if rec_id == self._rec_id else 0

    def peek(self, rec_id: int, start_sample: int) -> np.ndarray:
        """Non-destructive copy of the audio from start_sample on; empty if rec_id is stale."""
        with self._lock:
            if rec_id != self._rec_id:
                return np.zeros(0, dtype=np.float32)
            chunks = list(self._chunks)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks)[start_sample:]

    def _announce_device(self) -> None:
        """Say once per device when the input is one that hurts accuracy: a Bluetooth headset (call
        quality clips the start and end of speech), or an [audio] input_device that isn't there.
        Runs after the stream opens and after a reopen, never per dictation."""
        if self.on_notice is None:
            return
        try:
            from . import micquality

            if self._device_preference != "auto" and self._device is None:
                self._notice("missing", self._device_preference,
                             micquality.missing_device_message(self._device_preference))
            name = self.device_name()
            try:
                rate = sd.query_devices(self._device if self._device is not None else sd.default.device[0]
                                        )["default_samplerate"]
            except Exception:  # noqa: BLE001 - the rate only sharpens a guess
                rate = None
            if micquality.input_kind(name, self._device, rate) == "bluetooth":
                self._notice("bluetooth", name, micquality.bluetooth_message(name))
        except Exception:  # noqa: BLE001 - a notice must never stop the mic from opening
            log.debug("mic: device check failed", exc_info=True)

    def _notice(self, kind: str, key: str, message: str) -> None:
        if self._notified is None:
            self._notified = set()
        if (kind, key) in self._notified:
            return
        self._notified.add((kind, key))
        log.info("mic: notice %s device=%s", kind, key)
        self.on_notice(message)

    def _stamp(self, which: str, rec_id: int) -> None:
        """Remember the time for one recording; only the last 8 are kept."""
        d = getattr(self, which)
        if d is None:
            d = {}
            setattr(self, which, d)
        d[rec_id] = time.monotonic()
        _bound(d)

    def lag_ms(self, rec_id: int) -> float | None:
        """Key press to first audio block for one recent recording: how long the mic took to wake."""
        press, first = (self._press_at or {}).get(rec_id), (self._first_at or {}).get(rec_id)
        return None if press is None or first is None else max(0.0, (first - press) * 1000)

    def _spool_view(self, rec_id: int, idx: int):
        """Spool thread: the chunks from idx on of recording rec_id, or None once it has ended
        (stop() then hands the spool the rest). Copies references only, under the lock."""
        with self._lock:
            if rec_id != self._rec_id or not self._recording.is_set():
                return None
            return self._chunks[idx:]

    def spool_done(self, rec_id: int) -> None:
        """The text landed (or the clip was dropped): the saved file is no longer needed."""
        if self.spool is not None:
            self.spool.done(rec_id)

    drop_spool = spool_done     # a password field: never kept

    def spool_keep(self, rec_id: int) -> bool:
        """The dictation failed: keep the file. True if there is one to recover."""
        return self.spool is not None and self.spool.keep(rec_id)

    def _cache_device_name(self) -> None:
        """Ask PortAudio for the input's name. Only the thread that opens the stream calls this
        (open, or the watchdog's reopen under _reopen_lock): the worker thread must never query
        PortAudio, which is not safe while a reopen terminates it."""
        try:
            idx = self._device
            if idx is None:
                idx = sd.default.device[0]
            self._name = sd.query_devices(idx)["name"]
        except Exception:  # noqa: BLE001
            self._name = "unknown"

    def device_name(self) -> str:
        """The name cached when the stream was last opened; safe from any thread."""
        return self._name

    def start(self, spool: bool = True) -> None:
        with self._lock:
            self._chunks = []
            self._n = 0
            self._rec_id += 1
            rec_id = self._rec_id
            self._stamp("_press_at", rec_id)
            self._recording.set()
            self._rest_at = math.inf
        if spool and self.spool is not None:     # one queue put: the audio callback never waits on a file
            self.spool.begin(rec_id, lambda idx, rid=rec_id: self._spool_view(rid, idx))
        if self._resting:              # the watchdog thread wakes it: never wait on CoreAudio here
            self._woken_at = time.monotonic()
            self._wake.set()
            watch = self._watch
            if watch is not None and not watch.is_alive() and not self._closing.is_set():
                self._start_watch()    # it died: nothing else would wake the mic

    def recording(self, rec_id: int) -> bool:
        """True while recording rec_id is still being captured."""
        with self._lock:
            return self._recording.is_set() and rec_id == self._rec_id

    def discarded(self, rec_id: int) -> bool:
        """True once recording rec_id has ended without being stopped and kept: Esc, a tap, a key
        combo. Remembering only the last kept one means a tap right after Esc can't hide the Esc."""
        with self._lock:
            live = self._recording.is_set() and rec_id == self._rec_id
            return not live and rec_id != self._kept

    def discard(self) -> None:
        with self._lock:
            rec_id = self._rec_id
            self._recording.clear()
            self._chunks = []
            self._n = 0
            self.level = 0.0
            self._rest_at = time.monotonic() + MIC_REST_AFTER_TAP_S
        if self.spool is not None:
            self.spool.drop(rec_id)

    def stop(self, trim: bool = True) -> np.ndarray:
        """Snapshot by value — the next recording must not mutate an
        in-flight job's audio. trim=False keeps sample offsets valid for live mode."""
        with self._lock:
            self._recording.clear()
            self._kept = rec_id = self._rec_id
            chunks, self._chunks = self._chunks, []
            self._n = 0
            self.level = 0.0
            self._rest_at = time.monotonic() + MIC_REST_S
        if self.spool is not None:
            self.spool.tail(rec_id, chunks)     # the file ends complete; one queue put
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(chunks)
        return trim_silence(audio) if trim else audio

    def close(self) -> None:
        self._closing.set()
        if hasattr(self, "_wake"):
            self._wake.set()
        with self._reopen_lock:
            if self._stream is not None:
                if not self._resting:
                    self._stream.stop()
                self._stream.close()
                self._stream = None
            self._resting = False


class NoopRecorder:
    """For probe-hotkey: exercises the state machine without a mic."""

    def open(self) -> None: ...
    def start(self, spool: bool = True) -> None: ...
    def discard(self) -> None: ...
    def close(self) -> None: ...
    def device_name(self) -> str:
        return "noop"

    rec_id = 0
    level = 0.0

    def available(self, rec_id: int) -> int:
        return 0

    def recording(self, rec_id: int) -> bool:
        return False

    def discarded(self, rec_id: int) -> bool:
        return False

    def peek(self, rec_id: int, start_sample: int) -> np.ndarray:
        return np.zeros(0, dtype=np.float32)

    def stop(self, trim: bool = True) -> np.ndarray:
        return np.zeros(SAMPLE_RATE, dtype=np.float32)


def _bound(d: dict, n: int = 8) -> None:
    while len(d) > n:
        del d[next(iter(d))]


def trim_silence(audio: np.ndarray, frame_ms: int = 30, threshold: float = 5e-4,
                 pad_frames: int = 3) -> np.ndarray:
    """RMS head/tail trim — cheap stand-in for a VAD model."""
    frame = int(SAMPLE_RATE * frame_ms / 1000)
    if len(audio) < frame * 2:
        return audio
    n = len(audio) // frame
    rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1))
    loud = np.flatnonzero(rms > threshold)
    if len(loud) == 0:
        return audio
    start = max(0, (loud[0] - pad_frames)) * frame
    end = min(n, loud[-1] + 1 + pad_frames) * frame
    return audio[start:end]


def too_quiet(audio: np.ndarray) -> bool:
    if len(audio) < SAMPLE_RATE * MIN_SECONDS:
        return True
    return float(np.sqrt(np.mean(audio**2))) < NOISE_FLOOR_RMS
