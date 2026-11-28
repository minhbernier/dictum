"""The wording of the menu-bar menu: its two status lines and its layout. Kept apart from
app.py (which needs a running Cocoa app) so it can be tested."""

from __future__ import annotations

PHASE_TITLES = {
    "loading": "Loading the speech model…",
    "idle": "Ready",
    "armed": "Ready",
    "recording": "Listening…",
    "processing": "Finishing…",
}
# Short notes other parts of the app leave in state.status_text, as the menu should say them.
NOTES = {
    "still loading model": "Still loading the speech model…",
    "hands-free: tap to stop": "Hands-free: tap the key to stop",
    "cancelled": "Cancelled",
    "model load FAILED — see log": "The speech model failed to load (see the log)",
    "error — see log": "Something went wrong (see the log)",
    "pasted raw (cleanup unavailable)": "Pasted without cleanup (none was available)",
    "raw: no cleanup": "As heard: no cleanup for this one",      # Shift held (Keys > Hold Shift to Paste As Heard)
    "restyling": "Restyling the last dictation…",
    "writing": "Writing…",
}
# What cleans the text when the local model can't: [cleanup] backend → its name in the menu.
FALLBACKS = {"max": "Claude", "api": "Claude API", "local": "rules only"}

# The layout. Rows are (key, title) or, at the top, (key, title, SF Symbol name); None is a
# divider. Each key has a handler or a submenu in app.py, and titles are Title Case and unique.
#
# The top level is what you do with your dictations, the two switches people flip, and two
# submenus: at most TOP_CAP rows show all the time, so the menu stays one glance long. A row
# that only matters some of the time may join them while it does (SOMETIMES, hidden otherwise
# by app.py). Everything else goes into a submenu: a new switch into Settings, grouped with the
# switches it belongs with.
TOP = (
    ("status", "Dictum", ""),             # replaced at once by header() and cleanup_line()
    ("cleanup_status", "Cleanup", ""),
    ("week_status", "Past 7 Days", ""),   # replaced by the background digest's line; hidden when off
    None,
    ("open_window", "Open Dictum…", "macwindow"),   # only when Dictum.app started this process
    None,
    ("recent", "Recent Dictations", "clock.arrow.circlepath"),   # then RECENT_TAIL
    ("paste_last", "Paste Last Dictation", "doc.on.clipboard"),
    ("copy_raw", "Copy Last Without Fixes", "doc.on.doc"),
    ("retry", "Retry Last Recording", "arrow.clockwise"),
    ("recover", "Recover Last Recording", "arrow.uturn.backward"),   # shown only after a crash or a failure
    None,
    ("live", "Live Typing (Beta)", "keyboard"),
    ("cleanup", "AI Cleanup", "sparkles"),
    None,
    ("dictionary", "Dictionary", "character.book.closed"),
    ("settings", "Settings", "gearshape"),
    None,
)
TOP_CAP = 11                    # rows that always show; there are 10
SOMETIMES = frozenset({"week_status", "open_window", "recover"})
# Recent Dictations lists the last dictations (click one to copy it); these rows follow the list
# and act on the newest one.
RECENT_TAIL = (
    None,
    ("redo", "Redo Last As", "wand.and.stars"),
)
# Redo Last As: the last dictation again, in another voice (the words come from what was heard).
REDO = (
    ("redo_formal", "Formal"),
    ("redo_casual", "Casual"),
    ("redo_very_casual", "Very Casual"),
    ("redo_email", "Email"),
    None,
    ("redo_raw", "As Heard"),
)
DICTIONARY = (
    ("edit_dictionary", "Edit Dictionary…"),
    ("undo_learned", "Undo Last Learned Words"),
    None,
    ("edit_snippets", "Edit Snippets…"),
    ("edit_instructions", "Edit Cleanup Instructions…"),
)
SETTINGS = (
    ("local_model", "Clean Up on This Mac"),
    ("parts", "Clean Up While Talking"),
    ("screen", "Read Words on Screen"),
    ("cleanup_level", "Cleanup Level"),     # LEVEL_TITLES
    ("formatting", "Formatting"),           # FORMATTING
    ("keys", "Keys"),                       # KEYS
    None,
    ("overlay", "On-Screen Indicator"),
    ("words", "Show Words While Talking"),
    ("theme", "Indicator Colour"),          # app.THEME_TITLES
    ("position", "Indicator Position"),     # app.POSITION_TITLES
    ("sounds", "Sounds"),
    ("mute", "Mute Audio While Dictating"),
    None,
    ("open_config", "Open Config File…"),
    ("open_log", "Open Log…"),
    None,
    ("update", "Check for Updates…"),
)
# What holding a key does, beyond dictating: Shift with the dictation key, and the rewrite key
# with nothing selected. Both apply at once, no restart.
KEYS = (
    ("raw_shift", "Hold Shift to Paste As Heard"),
    ("generate", "Write Without a Selection"),
)
UPDATE_TITLE = "Check for Updates…"   # restored after the menu row shows "Checking…" or "Updating…"
# The Cleanup Level submenu: config value -> row title (control.LEVELS).
LEVEL_TITLES = {"full": "Full", "light": "Light (Misheard Words Only)", "raw": "Raw (No AI)"}
# The Formatting submenu, one switch per rule in the config's [format] section: the key is
# "fmt_" + the rule's name (spoken.RULE_NAMES). Money/percent/decimals and Times start on, the
# rest off until the user turns them on.
FORMATTING = (
    ("fmt_symbols", "Money, Percent, Decimals"),
    ("fmt_times", "Times"),
    ("fmt_dates", "Dates"),
    ("fmt_lists", "Numbered Lists"),
    ("fmt_email_layout", "Email Greeting, Sign-Off"),
    ("fmt_spoken_punctuation", "Spoken Punctuation"),
    ("fmt_technical", "File Names, Emails, Web Addresses"),
)
# After the switches: a disabled line (no handler), because Live Typing never runs these rules.
FORMATTING_FOOTER = (
    None,
    ("fmt_live_note", "Live Typing Skips These Rules"),
)
QUIT = "Quit Dictum"


def top_rows(window: bool) -> tuple:
    """TOP for this run: without "Open Dictum…" when no Dictum.app window can open (run from
    a terminal), and never two dividers in a row."""
    out: list = []
    for row in TOP:
        if row is not None and row[0] == "open_window" and not window:
            continue
        if row is None and (not out or out[-1] is None):
            continue
        out.append(row)
    return tuple(out)


def header(phase_value: str, status_text: str = "") -> str:
    """The first line of the menu: what Dictum is doing right now."""
    if status_text:
        return NOTES.get(status_text, status_text[:1].upper() + status_text[1:])
    return PHASE_TITLES.get(phase_value, "")


def cleanup_line(enabled: bool, local_status: str, level: str = "full", backend: str = "local") -> str:
    """The second line: what will clean the next dictation. At the raw level ([cleanup] level,
    Settings > Cleanup Level) no model is asked, whatever the local model's state."""
    if not enabled:
        return "Cleanup: off"
    if level == "raw":
        return "Cleanup: rules only (Raw level)"
    # With a Claude backend the text also goes to Claude when the local answer is slow or fails.
    if backend in ("max", "api") and local_status.startswith("Cleanup: on this Mac"):
        return local_status + ", Claude if slow"
    return local_status


def week_line(words: int, saved_s: float, streak: int, exact: bool) -> str:
    """The stats row: `Past 7 days: 10,005 words · about 3 h saved · 5-day streak`. Counts only.
    "Past 7 days", not "this week": a calendar week would read 0 every Monday morning."""
    from .stats import duration

    if words <= 0:
        return "Past 7 days: no dictations yet"
    # An estimate (log lines from before the log carried a word count) is rounded to hundreds
    # only from 100 words up: below that the number is shown as it is, never "about 0 words".
    noun = "word" if words == 1 else "words"
    shown = f"{words:,} {noun}" if exact or words < 100 else f"about {round(words / 100) * 100:,} words"
    parts = [shown]
    if saved_s >= 30:
        parts.append(f"about {duration(saved_s)} saved")
    if streak >= WEEK_STREAK_MIN:
        parts.append(f"{streak}-day streak")
    return "Past 7 days: " + " \u00b7 ".join(parts)


WEEK_STREAK_MIN = 3
