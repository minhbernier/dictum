"""One small modal dialog, shared by the update check and the permission prompts. Cocoa only
here; the wording and the decisions live in update.py and onboarding.py. Main thread only."""

from __future__ import annotations


def ask(title: str, message: str, buttons: list[str]) -> int:
    """Show an alert and return the index of the clicked button (the first is the default)."""
    from AppKit import NSAlert, NSApp

    NSApp.activateIgnoringOtherApps_(True)        # a menu-bar app has no window to raise it
    alert = NSAlert.alloc().init()
    alert.setMessageText_(title)
    alert.setInformativeText_(message)
    for name in buttons:
        alert.addButtonWithTitle_(name)
    response = int(alert.runModal())
    return max(0, min(len(buttons) - 1, response - 1000))     # NSAlertFirstButtonReturn = 1000
