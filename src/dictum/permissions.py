"""TCC permission checks + onboarding instructions.

Grants attach to whatever binary runs us: the terminal app during development,
.venv/bin/python under launchd. `uv sync` relinks the venv binary and silently
kills the grants — re-grant after syncing.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

import Quartz
from ApplicationServices import AXIsProcessTrusted, AXIsProcessTrustedWithOptions


def accessibility_trusted(prompt: bool = False) -> bool:
    if prompt:
        opts = {"AXTrustedCheckOptionPrompt": True}
        return bool(AXIsProcessTrustedWithOptions(opts))
    return bool(AXIsProcessTrusted())


def input_monitoring_granted() -> bool:
    # kCGPreflightListenEventAccess — non-prompting check (macOS 10.15+)
    return bool(Quartz.CGPreflightListenEventAccess())


def request_input_monitoring() -> bool:
    return bool(Quartz.CGRequestListenEventAccess())


def microphone_ok() -> tuple[bool, str]:
    """Open a 0.2s input stream. Triggers the mic TCC prompt on first run."""
    try:
        import sounddevice as sd

        with sd.InputStream(samplerate=16000, channels=1, dtype="float32"):
            pass
        return True, "capture stream opened"
    except Exception as e:  # noqa: BLE001 — any failure here means "not usable"
        return False, str(e)


# System Settings panes. The URL forms are the documented ones; confirm each opens the right
# page on the macOS you run (they have changed between releases).
PANES = {
    "microphone": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "input_monitoring": "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
}


def open_pane(key: str) -> None:
    subprocess.Popen(["/usr/bin/open", PANES[key]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# AVAuthorizationStatus: 0 not determined, 1 restricted, 2 denied, 3 authorized.
_MIC_STATUS = {0: "undetermined", 1: "restricted", 2: "denied", 3: "granted"}


_AV_DEVICE = None      # AVCaptureDevice, looked up once: loading the bundle with a class scan took ~1 s


def _capture_device():
    global _AV_DEVICE
    if _AV_DEVICE is None:
        import objc

        objc.loadBundle("AVFoundation", {}, bundle_path="/System/Library/Frameworks/AVFoundation.framework",
                        scan_classes=False)
        _AV_DEVICE = objc.lookUpClass("AVCaptureDevice")
    return _AV_DEVICE


def microphone_status() -> str:
    """granted | denied | restricted | undetermined | unknown. Never prompts, never opens the mic.
    The first call looks the class up (about 20 ms); later ones are a single status read."""
    try:
        return _MIC_STATUS.get(int(_capture_device().authorizationStatusForMediaType_("soun")), "unknown")
    except Exception:  # noqa: BLE001 - any failure to ask the system means "unknown", never a crash
        return "unknown"


# "Press the globe key to" in System Settings > Keyboard, stored as AppleFnUsageType in the
# HIToolbox domain: 0 Do Nothing, 1 Change Input Source, 2 Show Emoji & Symbols, 3 Start
# Dictation. The key is ABSENT on a Mac where it was never changed, and fn works there (seen on
# the author's Mac), so a missing key is fine. Only an explicit 1-3 steals the key.
GLOBE_ACTIONS = {0: "Do Nothing", 1: "Change Input Source", 2: "Show Emoji & Symbols", 3: "Start Dictation"}


@dataclass(frozen=True)
class GlobeState:
    value: int | None
    label: str
    steals_fn: bool


def globe_key_setting() -> GlobeState | None:
    """The globe-key action, or None when it cannot be read."""
    try:
        from Foundation import CFPreferencesAppSynchronize, CFPreferencesCopyAppValue

        CFPreferencesAppSynchronize("com.apple.HIToolbox")
        raw = CFPreferencesCopyAppValue("AppleFnUsageType", "com.apple.HIToolbox")
    except Exception:  # noqa: BLE001
        return None
    if raw is None:
        return GlobeState(None, "not changed from the macOS default", False)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    label = GLOBE_ACTIONS.get(value)
    if label is None:
        return GlobeState(value, f"an unknown action ({value})", False)
    return GlobeState(value, label, value != 0)


def globe_conflict(hotkey: str = "fn") -> GlobeState | None:
    """The state, only when the globe key is set to an action that will fight the fn hotkey."""
    if hotkey != "fn":
        return None
    state = globe_key_setting()
    return state if state is not None and state.steals_fn else None


def check_all(verbose: bool = True, hotkey: str = "fn") -> bool:
    """`dictum check`'s first section: the three permissions (the result), the globe key (a note
    only: it never fails the check), then what to do about anything missing."""
    ax = accessibility_trusted()
    im = input_monitoring_granted()
    mic, mic_detail = microphone_ok()
    status = microphone_status()
    if status in ("denied", "restricted"):      # a stream can open and record silence while denied
        mic, mic_detail = False, f"macOS has microphone access {status} for this app"
    if verbose:
        from .doctor import line

        todo = []
        print("Permissions")
        print(line("accessibility", "OK" if ax else "MISSING"))
        print(line("input monitoring", "OK" if im else "MISSING"))
        print(line("microphone", "OK" if mic else f"MISSING ({mic_detail})"))
        for pane, granted in (("Accessibility", ax), ("Input Monitoring", im), ("Microphone", mic)):
            if not granted:
                who = (f"the app that runs dictum (terminal or {sys.executable})" if not todo
                       else "the same app")
                todo.append(f"→ System Settings → Privacy & Security → {pane}:\n  add + enable {who}")
        if hotkey == "fn":
            globe = globe_key_setting()
            if globe is None:
                print(line("globe key", "could not read the setting"))
            elif globe.steals_fn:
                print(line("globe key", f"NOT SET (it is '{globe.label}')"))
                todo.append("→ System Settings → Keyboard → 'Press 🌐 key to': Do Nothing,"
                            "\n  or macOS also acts on fn each time you hold it")
            else:
                print(line("globe key", f"OK ({globe.label})"))
        print(line("python binary", sys.executable))
        if todo:
            print("\n" + "\n".join(todo))
        elif ax and im and mic:
            print("\nAll permissions granted.")
    return ax and im and mic
