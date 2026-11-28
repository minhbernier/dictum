"""Is the microphone getting in the way of accuracy? Four causes cover most bad dictations:
a quiet input, a Bluetooth headset (call-quality audio clips the start and end of speech), a mic
that took too long to wake so the first word is cut off, and a clip that is almost silent
that the speech model still wrote words for.

Everything here only ever tells the user: notifications are throttled (once per session per
cause and device) and carry numbers, never the dictated words. The one thing that changes what
lands is [audio] drop_near_silent, which is opt-in. All measuring is bounded and cannot raise
out of the pipeline's call (MicWatch.inspect swallows errors).

The thresholds are first guesses: calibrate them with `dictum levels` on your own recordings."""

from __future__ import annotations

import logging
import subprocess
import threading
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("dictum")

SAMPLE_RATE = 16000
FRAME = 320                     # 20 ms
ANALYSE_S = 10.0                # only the head of a clip is measured: bounded cost for a long one
LOW_DBFS = -45.0                # speech this quiet (90th-percentile frame) = a very low input volume
NEAR_SILENT_DBFS = -55.0        # so quiet that words are most likely invented
CLIPPED_LEAD_MS = 30            # speech already loud this early = the start of the first word is gone
LOW_STREAK = 3                  # quiet clips in a row before telling anyone
LOW_MIN_S = 1.5                 # shorter clips say little about the input level
_EPS = 1e-9


@dataclass(frozen=True)
class Level:
    speech_dbfs: float
    noise_dbfs: float
    lead_ms: float      # time to the first frame clearly above the noise
    seconds: float      # of the whole clip


def _db(x: float) -> float:
    return 20.0 * float(np.log10(max(x, _EPS)))


def measure(audio: np.ndarray) -> Level:
    """Levels of a (trimmed) clip from 20 ms frame RMS: speech = 90th percentile, noise = 10th."""
    seconds = len(audio) / SAMPLE_RATE
    head = np.asarray(audio[: int(ANALYSE_S * SAMPLE_RATE)], dtype=np.float32)
    n = len(head) // FRAME
    if n == 0:
        return Level(-120.0, -120.0, 0.0, seconds)
    frames = head[: n * FRAME].reshape(n, FRAME)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    p90, p10 = float(np.percentile(rms, 90)), float(np.percentile(rms, 10))
    above = np.flatnonzero(rms > max(4 * p10, 0.35 * p90))
    lead = float(above[0]) * 20.0 if len(above) and p90 > 0 else n * 20.0
    return Level(_db(p90), _db(p10), lead, seconds)


# ---- what kind of input device ----------------------------------------------------------------

_BLUETOOTH_NAMES = ("airpods", "beats", "bluetooth", "buds", "wh-", "wf-", "bose", "jabra")
_TRANSPORT = {"bltn": "built-in", "blue": "bluetooth", "blea": "bluetooth", "usb ": "usb"}


def _coreaudio_transport(name: str, device_index: int | None) -> str | None:
    """The transport type of the input device called `name`, read from CoreAudio, or None."""
    import ctypes
    import ctypes.util

    ca = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

    def fourcc(s: str) -> int:
        return int.from_bytes(s.encode(), "big")

    class Address(ctypes.Structure):
        _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32), ("element", ctypes.c_uint32)]

    def get(obj: int, selector: str, size: int | None = None) -> bytes:
        addr = Address(fourcc(selector), fourcc("glob"), 0)
        n = ctypes.c_uint32(0)
        if size is None:
            if ca.AudioObjectGetPropertyDataSize(obj, ctypes.byref(addr), 0, None, ctypes.byref(n)):
                raise OSError(selector)
        else:
            n = ctypes.c_uint32(size)
        buf = ctypes.create_string_buffer(n.value)
        if ca.AudioObjectGetPropertyData(obj, ctypes.byref(addr), 0, None, ctypes.byref(n), buf):
            raise OSError(selector)
        return buf.raw[: n.value]

    cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
    cf.CFRelease.argtypes = [ctypes.c_void_p]

    def device_name(dev: int) -> str:
        ref = ctypes.c_void_p.from_buffer_copy(get(dev, "lnam", ctypes.sizeof(ctypes.c_void_p)))
        out = ctypes.create_string_buffer(256)
        ok = cf.CFStringGetCString(ref, out, 256, 0x08000100)     # kCFStringEncodingUTF8
        cf.CFRelease(ref)
        return out.value.decode() if ok else ""

    raw = get(1, "dev#")                                         # kAudioObjectSystemObject
    for dev in np.frombuffer(raw, dtype=np.uint32):
        if device_name(int(dev)) == name:
            tran = get(int(dev), "tran", 4)
            return _TRANSPORT.get(int.from_bytes(tran, "little").to_bytes(4, "big").decode("latin1"))
    return None


def input_kind(name: str, device_index: int | None = None, rate: float | None = None,
               reader=_coreaudio_transport) -> str:
    """'built-in' | 'bluetooth' | 'usb' | 'other'. CoreAudio first; if that fails, the name and
    the sample rate (Bluetooth headsets in call mode run at 16 or 24 kHz). Never raises."""
    try:
        kind = reader(name, device_index)
        if kind:
            return kind
    except Exception:  # noqa: BLE001 - exotic device, no CoreAudio: fall back to the name
        log.debug("mic: CoreAudio transport read failed", exc_info=True)
    low = name.lower()
    if any(w in low for w in _BLUETOOTH_NAMES):
        return "bluetooth"
    if "macbook" in low or "built-in" in low:
        return "built-in"
    if "usb" in low:
        return "usb"
    if rate in (16000, 24000, 16000.0, 24000.0):
        return "bluetooth"
    return "other"


def input_volume() -> int | None:
    """The system input volume, 0-100, or None. Only for `dictum check` and the text of a
    quiet-mic notice, never per dictation."""
    try:
        out = subprocess.run(["/usr/bin/osascript", "-e", "input volume of (get volume settings)"],
                             capture_output=True, text=True, timeout=1.0, check=True).stdout.strip()
        return int(out)
    except Exception:  # noqa: BLE001 - no GUI session, a timeout, "missing value": unknown
        return None


# ---- what to say ------------------------------------------------------------------------------

def bluetooth_message(name: str) -> str:
    return (f"Recording from {name} over Bluetooth. Call-quality audio can clip the start and end "
            "of speech and pauses playback. Set [audio] input_device to your Mac's microphone.")


def missing_device_message(preference: str) -> str:
    return (f"No microphone matching [audio] input_device = \"{preference}\" was found, so the "
            "default microphone is used.")


def low_volume_message(volume: int | None) -> str:
    shown = f" (input volume {volume}%)" if volume is not None else ""
    return f"Your microphone is quiet{shown}. Raise it in System Settings > Sound > Input."


def findings(level: Level, wake_ms: float | None, n_words: int,
             volume: int | None = None) -> list[tuple[str, str]]:
    """(cause, message) for what is wrong with one clip. An empty message = log only."""
    out: list[tuple[str, str]] = []
    if level.speech_dbfs < LOW_DBFS and level.seconds >= LOW_MIN_S:
        out.append(("low_volume", low_volume_message(volume)))
    if level.lead_ms <= CLIPPED_LEAD_MS and level.speech_dbfs > level.noise_dbfs + 6:
        # Log only: at this threshold it matches about a quarter of ordinary recordings, so
        # it is no warning. `dictum levels` still counts it.
        out.append(("clipped_start", ""))
    if level.speech_dbfs < NEAR_SILENT_DBFS and n_words >= 1:
        out.append(("near_silent", "Dictum heard almost no sound but wrote words. The wrong microphone "
                    "may be selected, or it may be muted."))
    return out


class Notices:
    """Throttle: a cause is announced at most once per session per device (a different device
    re-arms it), and a quiet mic only after LOW_STREAK quiet clips in a row. In memory only."""

    def __init__(self, notify, enabled: bool = True) -> None:
        self.notify = notify
        self.enabled = enabled
        self._said: set[tuple[str, str]] = set()
        self._low = 0
        self._device = ""
        self._threads: list[threading.Thread] = []

    def feed(self, finds: list[tuple[str, str]], device: str, seconds: float,
             volume_fn=lambda: None) -> list[str]:
        """Returns the causes actually announced."""
        if not self.enabled:
            return []
        if device != self._device:
            self._device, self._low = device, 0
        kinds = {k for k, _ in finds}
        if "low_volume" in kinds:
            self._low += 1
        elif seconds >= LOW_MIN_S:
            self._low = 0                 # a clip long enough to judge, and it was fine
        told = []
        for kind, message in finds:
            log.info("mic: %s device=%s", kind, device)      # numbers and names, never words
            if not message or (kind, device) in self._said:
                continue
            if kind == "low_volume":
                if self._low < LOW_STREAK:
                    continue
                # The system volume read is a slow osascript call: never on the paste path.
                self._said.add((kind, device))
                t = threading.Thread(target=self._announce, args=(None, volume_fn), daemon=True,
                                     name="dictum-mic-volume")
                self._threads = [x for x in self._threads if x.is_alive()] + [t]
                t.start()
                told.append(kind)
                continue
            self._said.add((kind, device))
            self._announce(message)
            told.append(kind)
        return told

    def _announce(self, message: str | None, volume_fn=None) -> None:
        try:
            if message is None:
                message = low_volume_message(volume_fn())
            self.notify("dictum", message)
        except Exception:  # noqa: BLE001 - a notification must never break a dictation
            log.debug("mic: notify failed", exc_info=True)

    def join(self, timeout: float = 5.0) -> None:
        """Wait for a volume read that is still running (tests)."""
        for t in list(self._threads):
            t.join(timeout)


class MicWatch:
    """The pipeline's hook: after a clip has been heard, look at its levels. Returns True only
    when the clip should be dropped (drop_near_silent on, almost silent, but words came out)."""

    def __init__(self, notify, device_name=lambda: "", kind_fn=input_kind, lag_fn=lambda rec_id: None,
                 drop_near_silent: bool = False, volume_fn=input_volume) -> None:
        self.notices = Notices(notify)
        self.device_name = device_name
        self.kind_fn = kind_fn
        self.lag_fn = lag_fn
        self.drop_near_silent = drop_near_silent
        self.volume_fn = volume_fn

    def inspect(self, audio: np.ndarray, raw: str, rec_id: int = 0) -> bool:
        try:
            level = measure(audio)
            n_words = len(raw.split())
            wake = self.lag_fn(rec_id) if rec_id else None
            device = self.device_name()
            finds = findings(level, wake, n_words)
            self.notices.feed(finds, device, level.seconds, self.volume_fn)
            if self.drop_near_silent and any(k == "near_silent" for k, _ in finds):
                log.info("drop near-silent clip speech=%.0fdBFS words=%d", level.speech_dbfs, n_words)
                return True
        except Exception:  # noqa: BLE001 - analysis must never delay or break a paste
            log.debug("mic: analysis failed", exc_info=True)
        return False


# ---- dictum levels / dictum check -------------------------------------------------------------

def levels_summary(levels: list[Level]) -> str:
    """The calibration report: how loud the user's own dictations are, and how often the
    start looks clipped. Counts and decibels only."""
    if not levels:
        return "No kept recordings to measure."
    speech = np.array([lv.speech_dbfs for lv in levels])
    pct = {q: float(np.percentile(speech, q)) for q in (1, 5, 25, 50, 75, 95)}
    lines = [f"{len(levels)} recordings",
             "speech level (dBFS, 90th percentile frame):  " + "  ".join(f"p{q}={v:.1f}" for q, v in pct.items()),
             f"current thresholds: quiet below {LOW_DBFS:.0f}, near-silent below {NEAR_SILENT_DBFS:.0f}"]
    edges = list(range(-70, -9, 5))
    lines.append("")
    for lo in edges:
        hi = lo + 5
        n = int(np.sum((speech >= lo) & (speech < hi)))
        lines.append(f"  {lo:>4} to {hi:>4}  {'#' * min(n, 60)} {n}")
    below, above = int(np.sum(speech < edges[0])), int(np.sum(speech >= edges[-1] + 5))
    if below or above:
        lines.append(f"  outside the chart: {below} quieter, {above} louder")
    quiet = int(np.sum(speech < LOW_DBFS))
    silent = int(np.sum(speech < NEAR_SILENT_DBFS))
    clipped = sum(lv.lead_ms <= CLIPPED_LEAD_MS and lv.speech_dbfs > lv.noise_dbfs + 6 for lv in levels)
    lines += ["", f"would count as quiet:        {quiet} ({100 * quiet / len(levels):.1f}%)",
              f"would count as near-silent:  {silent} ({100 * silent / len(levels):.1f}%)",
              f"start looks clipped:         {clipped} ({100 * clipped / len(levels):.1f}%)"]
    return "\n".join(lines)


def collect_levels(history, days: float | None = None, now: float | None = None) -> list[Level]:
    """The levels of the kept recordings (newest first), optionally only the last `days`. Reads
    the user's own history folder and nothing else; no model, no microphone."""
    import time

    cutoff = None if days is None else (time.time() if now is None else now) - days * 86400
    out = []
    for entry in history.recent(100_000):
        if entry.kind:
            continue      # a restyle (Redo Last As) shares its dictation's recording
        if cutoff is not None and entry.at < cutoff:
            continue
        audio = history.load_audio(entry)
        if audio is not None and len(audio):
            out.append(measure(audio))
    return out


def record_test_clip(device: int | None, seconds: float = 3.0) -> np.ndarray:
    """`dictum check --mic`: the only place this module opens the microphone."""
    import sounddevice as sd

    clip = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                  device=device)
    sd.wait()
    return clip[:, 0]


def mic_lines(name: str, kind: str, rate: float | None, volume: int | None, keep_mic_on: bool,
              level: Level | None = None) -> list[str]:
    """`dictum check`: the input device and what is likely to hurt accuracy."""
    from .doctor import line

    detail = f"{kind}" + (f", {rate:.0f} Hz" if rate else "")
    lines = [line("input device", f"{name} ({detail})"),
             line("input volume", (f"{volume}%" if volume is not None else "unknown")
                  + (" (low: raise it in System Settings > Sound > Input)" if volume is not None and volume < 30 else ""))]
    if kind == "bluetooth":
        lines.append(line("bluetooth", bluetooth_message(name)))
    if not keep_mic_on:
        lines.append(line("between dictations", "the mic rests; if the first word is cut off, "
                          "set [audio] keep_mic_on = true"))
    if level is not None:
        verdict = ("very quiet" if level.speech_dbfs < LOW_DBFS else "fine")
        lines.append(line("input level", f"speech {level.speech_dbfs:.0f} dBFS, noise {level.noise_dbfs:.0f} dBFS "
                          f"({verdict}; from the 3-second test clip)"))
    return lines
