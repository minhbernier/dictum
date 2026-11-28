"""Shared cross-thread state.

Thread ownership (writes):
  - phase, status_text: controller thread (worker may set status_text transiently)
  - generation: controller thread ONLY (single writer, lock-guarded accessor)
  - raw: controller thread ONLY (Shift was held with this dictation's key)
  - ready: worker thread (set once after model warm-up)
  - cleanup_enabled, sounds_enabled: main/menu thread (mirrors config)
All other threads read only.

on_change is called from whichever thread changed phase, status_text or the polishing count,
so the menu bar and the pill update at once instead of on a fast polling timer.
"""

from __future__ import annotations

import enum
import threading


class Phase(enum.Enum):
    LOADING = "loading"
    IDLE = "idle"
    ARMED = "armed"
    RECORDING = "recording"
    PROCESSING = "processing"


class AppState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._generation = 0
        self.on_change = None     # set by the app: must return at once (it only queues a refresh)
        self._phase = Phase.LOADING
        self.ready = False
        self._status_text = ""
        self.cleanup_enabled = True
        self.sounds_enabled = True
        self.worker_busy = False
        self.raw = False          # this dictation is to be pasted exactly as heard
        self.busy_token = 0       # busy.py token of the key-down in progress until a job or session takes it
        self._polish_pending = 0  # live polishes queued or running

    @property
    def phase(self) -> Phase:
        return self._phase

    @phase.setter
    def phase(self, value: Phase) -> None:
        changed = value is not self._phase
        self._phase = value
        if changed:
            self._changed()

    @property
    def status_text(self) -> str:
        return self._status_text

    @status_text.setter
    def status_text(self, value: str) -> None:
        changed = value != self._status_text
        self._status_text = value
        if changed:
            self._changed()

    @property
    def polishing(self) -> bool:
        return self._polish_pending > 0

    def polish_started(self) -> None:
        with self._lock:
            self._polish_pending += 1
        self._changed()

    def polish_finished(self) -> None:
        with self._lock:
            self._polish_pending = max(0, self._polish_pending - 1)
        self._changed()

    def _changed(self) -> None:
        hook = self.on_change
        if hook is not None:
            try:
                hook()
            except Exception:  # noqa: BLE001 - a UI refresh must never break the thread that changed state
                pass

    def bump_generation(self) -> int:
        """Controller thread only."""
        with self._lock:
            self._generation += 1
            return self._generation

    def generation(self) -> int:
        with self._lock:
            return self._generation
