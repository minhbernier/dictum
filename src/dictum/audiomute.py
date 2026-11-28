"""Silence system audio while dictating, so speakers don't leak into the mic. Puts the volume
back only if it wasn't already muted."""

from __future__ import annotations

import subprocess
import threading
import time

START_SOUND_S = 0.15   # let the start sound play out before muting


def _osascript(script: str) -> str:
    try:
        return subprocess.run(["/usr/bin/osascript", "-e", script], capture_output=True, text=True,
                              timeout=2.0, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


class OutputMute:
    def __init__(self, run=_osascript, delay_s: float = START_SOUND_S, sleep=time.sleep) -> None:
        self.run = run
        self.delay_s = delay_s
        self.sleep = sleep
        self._lock = threading.Lock()
        self._wanted = False
        self._ours = False

    def mute(self) -> None:
        self._wanted = True
        threading.Thread(target=self._mute, name="dictum-mute", daemon=True).start()

    def _mute(self) -> None:
        self.sleep(self.delay_s)
        with self._lock:
            if self._wanted and not self._ours and self.run("output muted of (get volume settings)") == "false":
                self._ours = True      # first: a timed-out call may still have muted
                self.run("set volume output muted true")

    def restore(self) -> None:
        self._wanted = False
        threading.Thread(target=self.restore_now, name="dictum-unmute", daemon=True).start()

    def restore_now(self) -> None:
        self._wanted = False
        with self._lock:
            if self._ours:
                self.run("set volume output muted false")
                self._ours = False
