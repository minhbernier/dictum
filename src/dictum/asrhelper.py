"""Speech on the Neural Engine, and Apple's own engine, through the optional dictum-asr helper.

dictum-asr is a small Swift program (asr/) that keeps one model loaded and transcribes
16 kHz mono audio sent over a pipe. This module starts it lazily, talks to it, restarts it once if
it dies, and hands over to Fluid Speech Pro (with a clear log line) when it cannot be used, so
dictation never stops working because an optional helper is missing.

Protocol (stdin/stdout, one request at a time):
  helper -> {"ready":true,"model":"ultra","load_ms":N}
  app    -> {"id":7,"n":48000,"offset":1.25}\\n + n little-endian float32 samples
  helper -> {"id":7,"text":"...","words":[{"w":"hi","s":1.31,"e":1.55}],"ms":41}\\n
            (s and e already include offset: absolute seconds, like live.Word)
  app    -> {"ping":1,"id":8}\\n   helper -> {"id":8,"ms":3}\\n   (keep-warm)
stdout carries only protocol lines. stderr lines starting "dictum-asr:" are logged (numbers and
status only); anything else the helper prints is dropped, so no dictated text reaches the log.
Closing stdin ends the helper. The helper never downloads anything at dictation time."""

from __future__ import annotations

import json
import logging
import os
import platform
import queue
import subprocess
import threading
from pathlib import Path

import numpy as np

from . import config
from .recorder import SAMPLE_RATE

log = logging.getLogger(__name__)

ANE_MODEL = "ultra"
ANE_MODELS = ("ultra", "v3", "v2")
HELPER_NAME = "dictum-asr"
LOAD_TIMEOUT_S = 180.0        # the first start compiles Core ML models
REPLY_TIMEOUT_BASE_S = 10.0
REPLY_TIMEOUT_PER_S = 0.5
EXIT_MODEL_MISSING = 3
_REPO = Path(__file__).resolve().parents[2]


def default_search() -> list[Path]:
    running = os.environ.get("DICTUM_APP", "")     # the launcher exports the bundle it runs from
    here = [Path(running) / "Contents/MacOS" / HELPER_NAME] if running else []
    return [*here, Path("~/Applications/Dictum.app/Contents/MacOS").expanduser() / HELPER_NAME,
            _REPO / "build/Dictum.app/Contents/MacOS" / HELPER_NAME,
            _REPO / "asr/.build/release" / HELPER_NAME]


def find_helper(configured: str = "", search: list[Path] | None = None) -> str | None:
    """The configured path if it exists, else the first place the build puts it."""
    if configured:
        full = Path(configured).expanduser()
        return str(full.resolve()) if full.exists() else None
    for p in default_search() if search is None else search:
        if Path(p).exists():
            return str(p)
    return None


class _Failed(Exception):
    """The helper died, hung or answered out of step."""


class _Rejected(Exception):
    """The helper is fine but could not transcribe this one request (its error reply)."""


class _Unavailable(Exception):
    """The helper cannot be used at all (missing, no model, never ready)."""


_RESCUE = object()


def _fluid_fallback():
    from .transcriber import FluidTranscriber
    return FluidTranscriber(config.FLUID_MODEL)


class AneTranscriber:
    """Parakeet on the Neural Engine ([stt] backend = "parakeet-ane")."""

    engine = "parakeet"
    label = "ane"

    def __init__(self, model_name: str = ANE_MODEL, helper_path: str = "", *, argv_prefix=(),
                 fallback_factory=_fluid_fallback, load_timeout: float = LOAD_TIMEOUT_S,
                 reply_timeout_base: float = REPLY_TIMEOUT_BASE_S,
                 reply_timeout_per_s: float = REPLY_TIMEOUT_PER_S, strict: bool = False) -> None:
        self.strict = strict            # measuring: a missing or failing helper stops the run
        self._rescue_fb = None
        self.model_name = model_name
        self._helper_config = helper_path
        self._prefix = list(argv_prefix)
        self._fallback_factory = fallback_factory
        self._load_timeout = load_timeout
        self._t_base, self._t_per = reply_timeout_base, reply_timeout_per_s
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._lines: queue.Queue | None = None
        self._next_id = 0
        self._fb = None
        self.ready_info: dict = {}
        self._threads = 0

    # -- what the subclass changes ------------------------------------------------
    def _args(self) -> list[str]:
        return ["--model", self.model_name, "--offline"]

    def _check_platform(self) -> str | None:
        return None

    _setup_hint = "dictum setup-ane"

    # -- starting and stopping ---------------------------------------------------
    def load(self) -> None:
        with self._lock:
            if self._fb is not None:
                return
            try:
                self._start()
            except _Unavailable as e:
                self._use_fallback(str(e))

    def _use_fallback(self, reason: str) -> None:
        if self.strict:
            self._kill()
            raise RuntimeError(f"{self.label}: {reason}")
        log.warning("%s: %s; using fluid (Fluid Speech Pro) instead", self.label, reason)
        self._kill()
        self._fb = self._fallback_factory()
        self._fb.load()

    def _start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        problem = self._check_platform()
        if problem:
            raise _Unavailable(problem)
        path = find_helper(self._helper_config)
        if path is None:
            raise _Unavailable(f"helper not found ({self._helper_config or 'build it with DICTUM_BUILD_ANE=1 scripts/build-app.sh, which needs Xcode 26'})")
        try:
            proc = subprocess.Popen([*self._prefix, path, *self._args()], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)   # buffered: readline is one read, not one per byte
        except OSError as e:
            raise _Unavailable(f"helper would not start ({type(e).__name__})") from e
        self._proc = proc
        self._lines = q = queue.Queue()
        self._threads += 1
        threading.Thread(target=self._read_stdout, args=(proc, q), daemon=True,
                         name=f"asr-reader-{self._threads}").start()
        threading.Thread(target=self._read_stderr, args=(proc,), daemon=True,
                         name=f"asr-stderr-{self._threads}").start()
        try:
            head = q.get(timeout=self._load_timeout)
        except queue.Empty:
            self._kill()
            raise _Unavailable("helper did not get ready in time") from None
        if head is None:
            code = proc.wait()
            self._kill()
            if code == EXIT_MODEL_MISSING:
                raise _Unavailable(f"the {self.model_name} model is not downloaded (run: {self._setup_hint})")
            raise _Unavailable(f"helper stopped while starting (exit {code})")
        if not head.get("ready"):
            self._kill()
            raise _Unavailable("helper sent no ready line")
        self.ready_info = head
        log.info("%s: helper ready (%s, load %s ms)", self.label, head.get("model", self.model_name), head.get("load_ms"))

    @staticmethod
    def _read_stdout(proc, q) -> None:
        try:
            for raw in iter(proc.stdout.readline, b""):
                try:
                    q.put(json.loads(raw))
                except ValueError:
                    continue            # not protocol: ignore, never log
        except (OSError, ValueError):
            pass
        q.put(None)

    @staticmethod
    def _read_stderr(proc) -> None:
        try:
            for raw in iter(proc.stderr.readline, b""):
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("dictum-asr:"):
                    log.info("%s", line[:200])
        except (OSError, ValueError):
            pass

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def close(self) -> None:
        with self._lock:
            self._kill()

    # -- requests ----------------------------------------------------------------
    def _exchange(self, header: dict, payload: bytes, timeout: float) -> dict:
        proc, q = self._proc, self._lines
        self._next_id += 1
        header = {**header, "id": self._next_id}
        try:
            proc.stdin.write(json.dumps(header).encode() + b"\n" + payload)
            proc.stdin.flush()
        except (OSError, ValueError) as e:
            raise _Failed("write failed") from e
        try:
            reply = q.get(timeout=timeout)
        except queue.Empty:
            raise _Failed("timed out") from None
        if reply is None or reply.get("id") != self._next_id:
            raise _Failed("helper died or answered out of step")
        if reply.get("error"):
            raise _Rejected("could not transcribe this clip")
        return reply

    def _call(self, audio: np.ndarray, offset_s: float) -> dict | None:
        """The helper's reply, or None when the fallback has taken over."""
        samples = np.ascontiguousarray(audio, dtype="<f4")
        header = {"n": int(len(samples)), "offset": float(offset_s)}
        timeout = self._t_base + self._t_per * len(samples) / SAMPLE_RATE
        with self._lock:
            if self._fb is not None:
                return None
            for attempt in (1, 2):
                try:
                    self._start()
                    return self._exchange(header, samples.tobytes(), timeout)
                except _Unavailable as e:
                    self._use_fallback(str(e))
                    return None
                except _Rejected as e:
                    log.warning("%s: helper %s; using fluid for this clip", self.label, e)
                    return _RESCUE
                except _Failed as e:
                    log.warning("%s: helper %s", self.label, e)
                    self._kill()
            self._use_fallback("helper keeps failing")
            return None

    def _rescue(self):
        """Fluid, for one clip the helper refused; the helper stays in use for the next one."""
        with self._lock:
            if self._rescue_fb is None:
                if self.strict:
                    raise RuntimeError(f"{self.label}: the helper could not transcribe a clip")
                self._rescue_fb = self._fallback_factory()
                self._rescue_fb.load()
            return self._rescue_fb

    def touch(self) -> None:
        with self._lock:
            if self._fb is not None:
                self._fb.touch()
                return
            if self._proc is None:
                return
            if self._proc.poll() is not None:       # died while idle (memory pressure): back before the next dictation
                log.warning("%s: helper stopped while idle; restarting it", self.label)
                self._kill()
                try:
                    self._start()
                except _Unavailable as e:
                    log.warning("%s: %s", self.label, e)     # the next dictation decides about the fallback
                return
            try:
                self._exchange({"ping": 1}, b"", 30.0)
            except _Failed as e:
                log.warning("%s: keep-warm ping failed (%s)", self.label, e)
                self._kill()

    def transcribe_words(self, audio: np.ndarray, offset_s: float = 0.0) -> list:
        from .live import Word

        if len(audio) < SAMPLE_RATE // 10:
            return []
        reply = self._call(audio, offset_s)
        if reply is _RESCUE:
            return self._rescue().transcribe_words(audio, offset_s)
        if reply is None:
            return self._fb.transcribe_words(audio, offset_s)
        return [Word(w["w"], float(w["s"]), float(w["e"])) for w in reply.get("words", [])]

    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {sample_rate}")
        if len(audio) < SAMPLE_RATE // 10:
            return ""
        reply = self._call(audio, 0.0)
        if reply is _RESCUE:
            return self._rescue().transcribe(audio, sample_rate)
        if reply is None:
            return self._fb.transcribe(audio, sample_rate)
        return str(reply.get("text", "")).strip()


class AppleTranscriber(AneTranscriber):
    """Apple's own speech engine, macOS 26 and later ([stt] backend = "apple"). One locale,
    no language detection; the model is Apple's, fetched once by `dictum setup-ane --apple`."""

    engine = "apple"
    label = "apple"
    _setup_hint = "dictum setup-ane --apple"

    def __init__(self, locale: str = "", helper_path: str = "", **kw) -> None:
        super().__init__(locale, helper_path, **kw)

    def _args(self) -> list[str]:
        return ["--engine", "apple", *(["--locale", self.model_name] if self.model_name else []), "--offline"]

    def _check_platform(self) -> str | None:
        try:
            major = int(platform.mac_ver()[0].split(".")[0])
        except (ValueError, IndexError):
            major = 0
        return None if major >= 26 else "Apple's speech engine needs macOS 26 or later"


# -- setup and doctor --------------------------------------------------------------
def setup_helper(model: str = ANE_MODEL, helper: str = "", apple: bool = False, locale: str = "") -> int:
    """The only thing that downloads a model: run by `dictum setup-ane`, never while dictating."""
    path = find_helper(helper)
    if path is None:
        print("dictum-asr helper not found. Build it with: DICTUM_BUILD_ANE=1 scripts/build-app.sh (needs Xcode 26)")
        return 1
    if apple:
        cmd = [path, "--engine", "apple", "--download", *(["--locale", locale] if locale else [])]
    else:
        cmd = [path, "--download", "--model", model]
    return subprocess.call(cmd)


def doctor_lines(cfg) -> list[str]:
    if cfg.stt_backend not in ("parakeet-ane", "apple"):
        return []
    from .doctor import line

    path = find_helper(cfg.stt_ane_helper)
    lines = [line("speech helper", "found at " + path if path else "not found (dictation uses Fluid Speech Pro "
                  "instead); build it with DICTUM_BUILD_ANE=1 scripts/build-app.sh (needs Xcode 26)")]
    if cfg.stt_backend == "apple":
        err = AppleTranscriber()._check_platform()
        lines.append(line("apple speech engine", err or "macOS is new enough"))
    return lines
