"""What surrounds a dictation: the app, its window, the field's text, its project, the words
on screen and the subject they are about (topics.py). Read once as a dictation starts, on its own thread, so nothing waits on
it; fixes use whatever has arrived. Never stored. Field text and the words that sound like
what was said go to the fixing model: Gemma on this Mac, or Sonnet when it isn't loaded.

Also the one list of what kind of app has focus (below), which every rule that treats apps
differently asks.

Only Chromium browsers get their accessibility tree switched on. Electron editors must not:
VS Code takes that as a screen reader and changes how the editor behaves."""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

log = logging.getLogger("dictum")

# ---------------------------------------------------------------- what kind of app has focus
#
# Apps are known by the name macOS shows (NSWorkspace localizedName); a bundle ID is matched
# where a setting may name one ([apps], [cleanup] ai_apps_level). The categories:
#   terminal    no line break or control key reaches it (normalize.terminal_safe), and the
#               formatting rules that add line breaks (lists, email layout) skip it
#   editor      the VS Code family: @file tags and the project from the window title; name
#               rescue reads no on-screen words there
#   technical   [format] technical writes code words there (user_id, --verbose)
#   email       [styles] email picks the style (style_kind); [format] email_layout lays out a
#               greeting and a sign-off (is_email)
#   ai          [cleanup] ai_apps_level: chat and coding apps whose text is a prompt for an AI
#
# What decides how one dictation is cleaned, strongest first (control.resolve, control.hints):
#   level   Shift held with the key (as heard) > an [apps] entry (bundle ID over name, field by
#           field) > ai_apps_level, in an ai app > [cleanup] level
#   style   an [apps] style > the [styles] entry of the app's category; level light sends none
#   format  each [format] rule runs at every level except as heard, in the apps its own
#           category allows; an [apps] entry or a level never turns a rule on or off

CHROMIUM_BROWSERS = frozenset({"Google Chrome", "Brave Browser", "Microsoft Edge", "Arc", "Chromium",
                               "Vivaldi", "Opera", "Dia", "Comet"})
BROWSERS = CHROMIUM_BROWSERS | {"Safari", "Firefox"}
TERMINALS = frozenset({"Terminal", "iTerm2", "Ghostty", "Warp", "kitty", "Alacritty", "WezTerm"})
# app name -> its folder in Application Support, where VS Code forks list their workspaces
EDITORS = {"Code": "Code", "Code - Insiders": "Code - Insiders", "Cursor": "Cursor",
           "Windsurf": "Windsurf", "VSCodium": "VSCodium"}
T3_CODE = frozenset({"T3 Code", "T3 Code (Beta)", "T3 Code (Nightly)"})
TECHNICAL_APPS = TERMINALS | frozenset(EDITORS) | T3_CODE | {"Xcode", "Zed"}
# The default of [cleanup] polish_unverified_apps: live polish can't read these fields back
# (Electron, terminals), but they make no autocorrect either, so what was typed is on screen.
UNVERIFIED_APPS = ("Code", "Cursor", "Terminal", "iTerm2", "Ghostty", "Warp", "Zed")
PERSONAL_APPS = frozenset({"Messages", "WhatsApp", "Discord", "Telegram", "Signal", "Messenger", "Instagram"})
WORK_APPS = frozenset({"Slack", "Microsoft Teams", "Teams"})
EMAIL_APPS = frozenset({"Mail", "Superhuman", "Spark", "Microsoft Outlook", "Outlook", "Mimestream"})
EMAIL_TITLES = ("Gmail", "Outlook", "Superhuman")      # a mail site, in a window or tab title
# [format] email_layout also lays out mail written in Airmail. The [styles] list has never had
# it: adding it there would change today's style in Airmail, so that stays the author's call.
EMAIL_LAYOUT_APPS = EMAIL_APPS | {"Airmail"}
# [cleanup] ai_apps_level. Names match in any case. The bundle IDs of Cursor, Terminal, iTerm2,
# Ghostty, Warp and ChatGPT are from memory, not read from an Info.plist, so names match too.
# VS Code ("Code") is left out on purpose: what is typed there is mostly code and prose.
AI_APPS = frozenset(n.lower() for n in ({"Claude", "ChatGPT", "Codex", "Cursor"} | T3_CODE | TERMINALS))
AI_BUNDLES = frozenset(b.lower() for b in (
    "com.anthropic.claudefordesktop", "com.openai.codex", "com.openai.chat", "com.t3tools.t3code",
    "com.todesktop.230313mzl4w4u92", "com.apple.Terminal", "com.googlecode.iterm2",
    "com.mitchellh.ghostty", "dev.warp.Warp-Stable"))
AI_TITLES = ("Claude", "ChatGPT")      # a browser tab on one of these sites


def is_terminal(app: str) -> bool:
    return app in TERMINALS


def is_editor(app: str) -> bool:
    return app in EDITORS


def is_technical(app: str) -> bool:
    return app in TECHNICAL_APPS


def style_kind(app: str, title: str = "") -> str:
    """The app's [styles] category: "personal", "work", "email" or "other". A mail site's name
    anywhere in the window title counts as email: the style is only a hint to the model."""
    if app in PERSONAL_APPS:
        return "personal"
    if app in WORK_APPS:
        return "work"
    if app in EMAIL_APPS or any(t in title for t in EMAIL_TITLES):
        return "email"
    return "other"


# The real title forms of a mail tab: "Inbox (3) - me@gmail.com - Gmail", "Mail - Me - Outlook",
# "Inbox | Me | Outlook", or the bare site name; a browser's own name may trail.
_MAIL_TAB = re.compile(
    r"(?:^|.*[-\u2013\u2014|][ \t]+)(?:%s)(?:[ \t]+[-\u2013\u2014][ \t]+(?:Google Chrome|Brave|Microsoft Edge|Arc"
    r"|Chromium|Safari|Firefox)(?:[ \t]+[-\u2013\u2014].*)?)?[ \t]*$" % "|".join(EMAIL_TITLES), re.DOTALL)


def is_email(app: str, title: str = "") -> bool:
    """Where [format] email_layout may add line breaks: a mail app, or a mail site in a browser
    tab. Stricter than the style's test: "Outlook notes.md" in an editor is not an email, and
    neither is a page that only mentions Gmail ("Why is Gmail slow - Google Search")."""
    return app in EMAIL_LAYOUT_APPS or (app in BROWSERS and bool(_MAIL_TAB.match(title or "")))


def is_ai_app(app: str, bundle: str = "", title: str = "") -> bool:
    if app.lower() in AI_APPS or (bundle and bundle.lower() in AI_BUNDLES):
        return True
    return app in BROWSERS and any(t in title for t in AI_TITLES)


def bundle_id_of(name: str) -> str:
    """Bundle ID of the running app with this display name; '' when there is none."""
    if not name or name == "unknown":
        return ""
    try:
        from AppKit import NSWorkspace

        for app in NSWorkspace.sharedWorkspace().runningApplications():
            if str(app.localizedName()) == name:
                return str(app.bundleIdentifier() or "")
    except Exception:  # noqa: BLE001 - best effort: the name still matches
        pass
    return ""


# ---------------------------------------------------------------- reading what has focus

APP_SUPPORT = Path("~/Library/Application Support").expanduser()
FIELD_CHARS = 500         # how much of the field either side of the caret (Wispr Flow's figure)
MAX_SCREEN_WORDS = 800    # bounds the sound-alike search; a full screen of code is ~500
CAPTURE_TIMEOUT_S = 3.0
SOUND_ALIKE_CUTOFF = 0.7  # dramatically/grammatically 0.88, fiddlers/fillers 0.80
MAX_HINT_WORDS = 30
_WORD = re.compile(r"[A-Za-z][\w'-]{2,}")

_STYLES = {
    "formal": "Style: formal. Full capitals and punctuation.",
    "casual": "Style: casual. Capitals, but less punctuation: no period at the end of the message.",
    "very casual": "Style: very casual. All lowercase, less punctuation: no period at the end of the message.",
    "excited": "Style: excited. More exclamation marks.",
}


@dataclass(frozen=True)
class Focus:
    app: str = ""
    title: str = ""
    before: str = ""
    after: str = ""
    selected: str = ""
    project: Path | None = None
    screen_words: tuple[str, ...] = ()
    name_words: tuple[str, ...] = ()   # names verified on screen, for [cleanup] rescue_names (rescue.py)
    topic: str = ""                    # the subject the window is full of, for [cleanup] topic_terms (topics.py)
    learned: tuple[str, ...] = ()      # words learned from earlier screens, for [cleanup] learn_screen_terms (seen.py)


def window_title(pid: int) -> str:
    try:
        from ApplicationServices import (
            AXUIElementCopyAttributeValue,
            AXUIElementCreateApplication,
        )

        err, win = AXUIElementCopyAttributeValue(AXUIElementCreateApplication(pid), "AXFocusedWindow", None)
        if err or win is None:
            return ""
        err, title = AXUIElementCopyAttributeValue(win, "AXTitle", None)
        return str(title) if not err and title else ""
    except Exception:  # noqa: BLE001 - AX is best-effort
        return ""


def enable_browser_accessibility(pid: int) -> None:
    """Chromium builds its tree only for assistive tech. Without this it reads as nothing
    and fixes can't be verified. Stays on until the browser quits; costs it a little speed."""
    try:
        from ApplicationServices import (
            AXUIElementCreateApplication,
            AXUIElementSetAttributeValue,
        )

        # returns kAXErrorNoImplementation (-25208) yet Chrome does switch it on
        AXUIElementSetAttributeValue(AXUIElementCreateApplication(pid), "AXEnhancedUserInterface", True)
    except Exception:  # noqa: BLE001
        log.info("focus: could not enable browser accessibility")


ELECTRON_FRAMEWORK = "Contents/Frameworks/Electron Framework.framework"
ELECTRON_SETTLE_S = 0.3   # Electron builds its tree after the switch: one retry this long after
_electron_pids: dict[int, bool] = {}   # pid -> is an Electron app; checked once per process


def is_electron(pid: int, bundle_path: str | None) -> bool:
    """Whether this app is built on Electron (VS Code, Slack, Discord, Cursor, T3 Code...), by
    the framework in its bundle. Cached per pid: a relaunched app gets a new pid."""
    if pid not in _electron_pids:
        _electron_pids[pid] = bool(bundle_path) and os.path.isdir(os.path.join(bundle_path, ELECTRON_FRAMEWORK))
    return _electron_pids[pid]


def enable_electron_accessibility(pid: int) -> bool:
    """Electron hides its text fields from Accessibility until an assistive app asks with
    AXManualAccessibility (its own switch: AXEnhancedUserInterface is the Chromium one). Without
    it the field reads as nothing, so a second dictation can't see the text before the cursor
    and lands without its space. True when the app accepted it."""
    try:
        from ApplicationServices import (
            AXUIElementCreateApplication,
            AXUIElementSetAttributeValue,
        )

        return AXUIElementSetAttributeValue(AXUIElementCreateApplication(pid), "AXManualAccessibility", True) == 0
    except Exception:  # noqa: BLE001 - AX is best-effort
        log.info("focus: could not enable electron accessibility")
        return False


_electron_enabled: set[int] = set()


def _electron_ready(pid: int, bundle_path: str | None) -> bool:
    """Switch an Electron app's Accessibility on, once per process. True only on the call that
    first switched it on, so the caller knows the tree may not be built yet."""
    if pid in _electron_enabled or not is_electron(pid, bundle_path):
        return False
    if enable_electron_accessibility(pid):
        _electron_enabled.add(pid)
        return True
    return False


def editor_workspaces(app: str, support: Path | None = None) -> list[Path]:
    """Folders this editor has open or had open, most recent window first."""
    folder = EDITORS.get(app)
    if folder is None:
        return []
    support = APP_SUPPORT if support is None else support    # looked up now: tests move it
    try:
        data = json.loads((support / folder / "User/globalStorage/storage.json").read_text())
    except (OSError, ValueError):
        return []
    windows = data.get("windowsState", {})
    uris = [windows.get("lastActiveWindow", {}).get("folder"),
            *[w.get("folder") for w in windows.get("openedWindows", [])],
            *data.get("profileAssociations", {}).get("workspaces", {})]
    out: list[Path] = []
    for uri in uris:
        if uri and uri.startswith("file://"):
            path = Path(unquote(urlparse(uri).path))
            if path not in out:
                out.append(path)
    return out


def project_from_title(title: str, workspaces: list[Path]) -> Path | None:
    """VS Code titles read "pipeline.py — dictum" or "node — my-notes"."""
    for segment in reversed(title.split(" — ")):
        for path in workspaces:
            if path.name == segment.strip() and path.is_dir():
                return path
    return None


def _front_window_id(pid: int) -> int | None:
    import Quartz

    windows = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID) or []
    return next((w["kCGWindowNumber"] for w in windows
                 if w["kCGWindowOwnerPID"] == pid and w.get("kCGWindowLayer") == 0), None)


def screen_access() -> bool:
    import Quartz

    return bool(Quartz.CGPreflightScreenCaptureAccess())


def request_screen_access() -> bool:
    """Shows the system prompt the first time. Only ever called from the menu item."""
    import Quartz

    return bool(Quartz.CGRequestScreenCaptureAccess())


def read_screen_words(pid: int) -> tuple[str, ...]:
    """OCR of the frontmost window, words only."""
    return unique_words(read_screen_text(pid))


def read_screen_text(pid: int) -> str:
    """OCR of the frontmost window, a line per line read. The image is deleted as soon as it
    is read. "" without Screen Recording, without a window, or when the read fails."""
    try:
        import Foundation
        import Vision

        if not screen_access():
            return ""
        wid = _front_window_id(pid)
        if wid is None:
            return ""
        with tempfile.TemporaryDirectory(prefix="dictum-") as tmp:
            os.chmod(tmp, 0o700)
            image = os.path.join(tmp, "w.png")
            subprocess.run(["/usr/sbin/screencapture", "-x", "-o", "-l", str(wid), image],
                           timeout=CAPTURE_TIMEOUT_S, check=True)
            request = Vision.VNRecognizeTextRequest.alloc().init()
            request.setRecognitionLevel_(1)   # fast: spelling of names matters, layout doesn't
            handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(
                Foundation.NSURL.fileURLWithPath_(image), None)
            handler.performRequests_error_([request], None)
            lines = [o.topCandidates_(1)[0].string() for o in (request.results() or [])]
        return "\n".join(lines)
    except Exception:
        log.exception("focus: screen read failed")
        return ""


def unique_words(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_WORD.findall(text)))[:MAX_SCREEN_WORDS]


NO_LEARNING_APPS = PERSONAL_APPS | WORK_APPS | EMAIL_APPS | {"Thunderbird", "FaceTime", "Zoom", "zoom.us"}
# a messaging or mail site in a browser tab's title
_NO_LEARNING_TITLE = re.compile(
    r"\b(whatsapp|messenger|telegram|discord|instagram|slack|teams|signal|imessage|messages|gmail|"
    r"outlook|inbox|mail|linkedin|facebook|snapchat|tiktok|x\.com|twitter)\b", re.IGNORECASE)


def learn_from(app: str, title: str) -> bool:
    """Whether this window's words may be learned: not a conversation or a mailbox, whose
    unknown words are other people's names, and not a browser tab that can't be named."""
    if app in NO_LEARNING_APPS or is_email(app, title):
        return False
    if app in BROWSERS:
        return bool(title.strip()) and not _NO_LEARNING_TITLE.search(title)
    return True


def capture(*, read_screen: bool = True, topic_terms: bool = True, learn_terms: bool = False) -> Focus:
    from AppKit import NSWorkspace

    from . import injector      # here, not at the top: config imports this module for its app lists

    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    if app is None or injector.secure_input_active():  # a password field: read nothing
        return Focus()
    name, pid = str(app.localizedName()), app.processIdentifier()
    just_enabled = False
    if name in CHROMIUM_BROWSERS:
        enable_browser_accessibility(pid)
    else:
        url = app.bundleURL()
        just_enabled = _electron_ready(pid, str(url.path()) if url is not None else None)
    title = window_title(pid)
    state = injector.field_state()
    if state is None and just_enabled:
        time.sleep(ELECTRON_SETTLE_S)   # off the key thread: the user is still speaking
        state = injector.field_state()
    before, after, selected = state if state else ("", "", "")
    seen = read_screen_text(pid) if read_screen else ""
    words = unique_words(seen)
    # The picture was taken after the title was read: learn from it only if the same window,
    # and no password field, is in front now.
    steady = learn_terms and not injector.secure_input_active() and window_title(pid) == title
    from . import topics
    from .rescue import name_words

    # what is in view, not the whole document: the field around the caret, and the window
    topic = topics.detect("\n".join([title, before[-FIELD_CHARS:], after[:FIELD_CHARS],
                                     selected[:FIELD_CHARS], seen])) if topic_terms else ""
    return Focus(name, title, before[-FIELD_CHARS:], after[:FIELD_CHARS], selected[:FIELD_CHARS],
                 project_from_title(title, editor_workspaces(name)),
                 unique_words(" ".join([before, after, selected, " ".join(words)])),
                 name_words(title, before[-FIELD_CHARS:], after[:FIELD_CHARS], selected[:FIELD_CHARS],
                            words, name),
                 topic, _learned(name, title, words, topic, steady) if learn_terms else ())


def _learned(app: str, title: str, words: tuple[str, ...], topic: str, steady: bool) -> tuple[str, ...]:
    """Counts this window's unknown words (seen.py) and returns the ones learned so far."""
    try:
        from . import seen, topics

        store, subjects = seen.default(), topics.names(topic)
        if steady and learn_from(app, title):
            store.observe(words, subjects)
        return store.terms(subjects)
    except Exception:
        log.exception("focus: learned words unavailable")
        return ()


def sound_alikes(dictated: str, on_screen: tuple[str, ...], limit: int = MAX_HINT_WORDS) -> list[str]:
    """On-screen words that may be what a dictated word was misheard from: close in spelling
    but not identical, or the same word with a capital. Sending only these keeps the prompt
    short and doesn't invite the model to reach for the rest of the screen."""
    if not on_screen:
        return []
    exact = set(on_screen)
    by_lower = {w.lower(): w for w in on_screen}
    out: list[str] = []
    for word in dict.fromkeys(_WORD.findall(dictated)):
        lower = word.lower()
        if len(lower) < 4:
            continue
        if word in exact:      # said and spelled the same: nothing to correct
            continue
        if lower in by_lower:  # "parakeet" said, "Parakeet" on screen
            out.append(by_lower[lower])
            continue
        out += [by_lower[m] for m in difflib.get_close_matches(lower, by_lower, n=2, cutoff=SOUND_ALIKE_CUTOFF)]
    return list(dict.fromkeys(out))[:limit]


def app_style(app: str, title: str, styles: dict[str, str]) -> str:
    """The instruction for this app's category; "" when its style is the default."""
    return _STYLES.get(styles.get(style_kind(app, title), ""), "")


def word_hints(focus: Focus, dictated: str) -> list[str]:
    """What the screen says about spelling: its words that sound like what was said, and the
    terms of the subject it is about (topics.py) and the words learned from earlier screens
    (seen.py), which need not be on screen."""
    from . import topics

    parts = []
    words = sound_alikes(dictated, focus.screen_words)
    if words:
        parts.append("Words on screen: " + ", ".join(words))
    parts.append(topics.hint(dictated, focus.topic, focus.learned))
    return [p for p in parts if p]


def build_hints(focus: Focus | None, dictated: str, styles: dict[str, str]) -> str:
    if focus is None:
        return ""
    parts = [app_style(focus.app, focus.title, styles), *word_hints(focus, dictated)]
    return " ".join(p for p in parts if p)
