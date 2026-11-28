"""First-run help with the macOS permissions, and the globe-key warning.

Shows something only when a permission is actually missing: a Mac that is fully set up sees
nothing at all. Each permission is asked about at most once per launch, and one button turns
the dialogs off for good ([ui] permission_prompts). No Cocoa here: the app passes in the dialog
and the system calls, so all of it is tested without a screen. Never touches dictated text.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import config
from .update import under_launcher

# $TERM_PROGRAM of the app Dictum was started from -> the name its permissions are listed under
TERM_PROGRAMS = {"Apple_Terminal": "Terminal", "iTerm.app": "iTerm", "vscode": "Visual Studio Code",
                 "ghostty": "Ghostty", "WezTerm": "WezTerm"}
POLL_S = 3
POLL_MAX = 200          # 10 minutes
SETTINGS = "Open System Settings"
NOT_NOW = "Not Now"
NEVER = "Don't Ask Again"


@dataclass(frozen=True)
class Need:
    key: str            # also the key in permissions.PANES
    title: str
    why: str
    how: str


NEEDS = {
    "microphone": Need("microphone", "Microphone access",
                       "Dictum listens only while you hold the key, and the audio never leaves your Mac.",
                       "In the list, switch on {who}."),
    "accessibility": Need("accessibility", "Accessibility access",
                          "Accessibility lets Dictum paste the text where your cursor is.",
                          "In the list, switch on {who}."),
    "input_monitoring": Need("input_monitoring", "Input Monitoring",
                             "Input Monitoring lets Dictum notice when you hold the key.",
                             "In the list, switch on {who}. Dictum will need a restart after."),
}


@dataclass(frozen=True)
class Snapshot:
    accessibility: bool
    input_monitoring: bool       # the preflight answer
    tap_ok: bool                 # the key listener started, which proves Input Monitoring works
    mic: str                     # permissions.microphone_status()


def missing_needs(s: Snapshot) -> list[Need]:
    """In the order they are asked. Screen Recording is optional and never asked about; an
    undetermined microphone is left to the system's own prompt; an unknown one is not a need."""
    out = []
    if s.mic == "denied":
        out.append(NEEDS["microphone"])
    if not s.accessibility:
        out.append(NEEDS["accessibility"])
    if not (s.input_monitoring or s.tap_ok):
        out.append(NEEDS["input_monitoring"])
    return out


def who(env: dict | None = None, launcher: bool | None = None) -> str:
    """The name macOS lists the grant under."""
    if launcher is None:
        launcher = under_launcher()
    if launcher:
        return "Dictum"
    env = os.environ if env is None else env
    return TERM_PROGRAMS.get(env.get("TERM_PROGRAM", ""), "the app you started Dictum from")


def dialog_for(need: Need, name: str) -> tuple[str, str, list[str]]:
    return (f"{name} needs {need.title}", f"{need.why}\n\n{need.how.format(who=name)}",
            [SETTINGS, NOT_NOW, NEVER])


# ---- the globe key ----

def globe_notice_text(label: str) -> str:
    return (f"The globe key is set to '{label}', so macOS may react each time you hold fn. "
            "In System Settings > Keyboard, set 'Press the globe key to' to Do Nothing.")


def _marker() -> Path:
    return config.CONFIG_DIR / "globe-notified"


def globe_notice_due(value: int | None) -> bool:
    """True once per setting: the notification is not repeated every launch."""
    try:
        return _marker().read_text().strip() != str(value)
    except OSError:
        return True


def globe_notice_done(value: int | None) -> None:
    try:
        _marker().parent.mkdir(parents=True, exist_ok=True)
        _marker().write_text(f"{value}\n")
    except OSError:
        pass


class Onboarding:
    """Everything is injected, so the app supplies Cocoa and the tests supply fakes."""

    def __init__(self, read: Callable[[], Snapshot], ask: Callable[[str, str, list[str]], int],
                 open_pane: Callable[[str], None], notify: Callable[[str, str], None],
                 turn_off: Callable[[], None], offer_restart: Callable[[], None],
                 globe: Callable[[], object | None] = lambda: None, name: str = "Dictum",
                 log: Callable[[str], None] = lambda _m: None) -> None:
        self.read, self.ask, self.open_pane, self.notify = read, ask, open_pane, notify
        self.turn_off, self.offer_restart, self.globe, self.name, self.log = turn_off, offer_restart, globe, name, log
        self.asked: set[str] = set()
        self.opened: list[str] = []
        self.restart_wanted = False
        self.tap_dead = False       # the key listener was not running at launch: it needs a new process
        self.polls = 0

    def start(self) -> bool:
        """Ask about each missing permission once. True when a Settings pane was opened, so the
        caller should poll."""
        snapshot = self.read()
        self.tap_dead = not snapshot.tap_ok
        needs = [n for n in missing_needs(snapshot) if n.key not in self.asked]
        if needs:
            self.log("onboarding missing=" + ",".join(n.key for n in needs))
        for need in needs:
            self.asked.add(need.key)
            choice = self.ask(*dialog_for(need, self.name))
            if choice == 0:
                self.open_pane(need.key)
                self.opened.append(need.key)
                if need.key in ("input_monitoring", "microphone"):
                    self.restart_wanted = True      # both only take effect in a new process
            elif choice == 2:
                self.turn_off()
                self.log("onboarding turned off by the user")
                return bool(self.opened)
        self._globe_notice()
        return bool(self.opened)

    def start_without_dialogs(self) -> None:
        """Dictum.app: the window's Setup page is the onboarding, so no dialog is shown here.
        Only the globe-key notification (not a dialog) is kept."""
        snapshot = self.read()
        self.tap_dead = not snapshot.tap_ok
        missing = missing_needs(snapshot)
        if missing:
            self.log("onboarding left to the Setup page missing=" + ",".join(n.key for n in missing))
        self._globe_notice()

    def _globe_notice(self) -> None:
        state = self.globe()
        if state is not None and getattr(state, "steals_fn", False) and globe_notice_due(state.value):
            self.notify("dictum", globe_notice_text(state.label))
            globe_notice_done(state.value)

    def poll(self) -> bool:
        """True when polling should stop."""
        self.polls += 1
        missing = missing_needs(self.read())
        still = {n.key for n in missing}
        if any(key in still for key in self.opened):
            return self.polls >= POLL_MAX
        if self.restart_wanted or self.tap_dead:
            self.offer_restart()        # a tap that failed at launch stays dead after any grant
        elif not missing:
            self.notify("dictum", "All set: hold the key and talk")
        else:
            self.notify("dictum", "Still off: " + ", ".join(n.title for n in missing))
        return True
