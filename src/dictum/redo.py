"""Redo Last As (menu): the last dictation again as Formal / Casual / Very Casual / Email, or
exactly As Heard. The words start from what was heard (history raw), never from an earlier
restyle, so styles never compound.

Where the result lands: it replaces the old text only when the field read-back PROVES the last
paste is still there (the text before the caret ends with it, and selecting it reads back as
exactly it). Otherwise it is pasted at the cursor, or put on the clipboard if the user chose that
([history] redo_unreadable). Never in a password field.

The text is finished by the same code as a dictation (Pipeline._after_cleanup: spoken "press
enter" cut off, the [format] rules, the fit to the cursor, file names, snippets), except that a
redo never presses Return. A restyle asks no model at all while AI Cleanup is off or the level
(this app's, as for a dictation) is Raw; As Heard never asks one.

Models: the local one first (Cleaner.transform). Only when the user's own setting is the Claude
API and the field is not a password field may that one be asked next. The Claude Code sessions
are locked to the correct-don't-answer prompt and are never used. No dictated text is logged."""

from __future__ import annotations

import logging
import re
import threading
import time

from . import control, injector, normalize, rawmode
from .cleaner import _strip_wrapping
from .learn import spelled_right
from .localclean import TRANSFORM_MAX_TOKENS, TRANSFORM_SYSTEM
from .maxclean import parse_terms
from .replyguard import REFUSAL
from .textrules import drop_ellipses, press_enter_start

log = logging.getLogger("dictum")

_KEEP = "Keep every fact, name and number. Do not add anything that was not said."
STYLES = {
    "formal": f"Rewrite this in a formal, professional tone. {_KEEP} Do not add a greeting or sign-off.",
    "casual": f"Rewrite this in a relaxed, casual tone, as in a text message. {_KEEP}",
    "very_casual": f"Rewrite this very casually: all lowercase, minimal punctuation, as in a quick chat message. {_KEEP}",
    "email": f"Rewrite this as the body of a clear, polite email in short paragraphs. {_KEEP} "
             "Do not add a greeting or sign-off.",
}
RAW = "raw"
MIN_SPAN_WORDS = 2          # one common word at the end of a field proves nothing
_OPENER = r"(?:sure|certainly|of course|okay|here(?:'s| is)|below is)"
_PREAMBLE_LINE = re.compile(rf"^\s*{_OPENER}\b[^\n]*?:(?:\s|$)", re.IGNORECASE)
_busy = threading.Lock()     # one Redo at a time: two quick clicks must not paste twice


def utf16_len(text: str) -> int:
    """Accessibility counts text in UTF-16 units: an emoji is two."""
    return len(text.encode("utf-16-le")) // 2


def find_span(before: str, final: str) -> tuple[int, int] | None:
    """(start, end) character offsets of `final` at the END of `before` (the text before the
    caret), or None. Exact first; then tolerant of the spacing a field changes (non-breaking
    spaces, line breaks). Only whitespace may follow it. Needs two words or more."""
    words = final.split()
    if len(words) < MIN_SPAN_WORDS:
        return None
    body = before.rstrip()
    want = final.strip()
    if body.endswith(want):
        return len(body) - len(want), len(body)
    m = re.search(r"\s+".join(re.escape(w) for w in words) + r"\s*$", before)
    if m is None:
        return None
    return m.start(), len(before.rstrip())


def acceptable(src: str, out: str | None) -> bool:
    """A restyle must still be the same message: not empty, not a refusal or a preamble, no
    prompt tags, and not far shorter or longer than what went in."""
    if not out or not out.strip():
        return False
    if "<selected>" in out or "<request>" in out:
        return False
    # "Sure, here is the rewrite:" is a preamble; "Okay, sounds good." is a message. Only an
    # opener that introduces something with a colon counts, and not when the message had it too.
    # A refusal counts only if the message was not one.
    if _PREAMBLE_LINE.match(out) and not _PREAMBLE_LINE.match(src):
        return False
    if REFUSAL.match(out) and not REFUSAL.match(src):
        return False
    sw, ow = len(src.split()), len(out.split())
    low = 0.4 * sw if sw >= 5 else 1
    return low <= ow <= max(2.5 * sw, sw + 20)


def _squash(text: str) -> str:
    return " ".join(text.split())


def restyle(pipe, text: str, instruction: str, private: bool) -> str | None:
    """The local model; then, only if the user's own setting is the Claude API, that one."""
    out = pipe.cleaner.transform(text, instruction)
    if out is not None:
        return out
    cfg = pipe.config
    getter = getattr(pipe.cleaner, "_get_client", None)
    if cfg.cleanup_backend != "api" or private or getter is None:
        return None
    try:
        client = getter()
        if client is None:
            return None
        resp = client.messages.create(
            model=cfg.cleanup_model, max_tokens=TRANSFORM_MAX_TOKENS, system=TRANSFORM_SYSTEM,
            messages=[{"role": "user", "content": f"<selected>{text}</selected>\n<request>{instruction}</request>"}],
            timeout=cfg.transform_timeout_s)
        if resp.stop_reason == "max_tokens":
            return None
        return resp.content[0].text.strip() or None
    except Exception:  # noqa: BLE001 - any API failure means no restyle, never a crash
        return None


def _replace_proven(before: str, span: tuple[int, int]) -> bool:
    """Select the old text and read the selection back; True only if it is exactly that text."""
    start, end = span
    old = before[start:end]
    if not injector.select_range(utf16_len(before[:start]), utf16_len(old)):
        return False
    now = injector.field_state()
    if now is not None and _squash(now[2]) == _squash(old) and now[2].strip():
        return True
    injector.select_range(utf16_len(before), 0)     # put the caret back where it was
    return False


def run(pipe, style: str) -> None:
    """Worker thread (never the menu thread: pasting sleeps and Accessibility has timeouts).
    One Redo at a time."""
    if not _busy.acquire(blocking=False):
        injector.notify("dictum", "Still working on the last restyle")
        return
    try:
        _run(pipe, style)
    except Exception:  # noqa: BLE001 - a redo must never take the app down or leave the pill stuck
        log.exception("redo style=%s failed", style)
        try:
            injector.notify("dictum", "Couldn't redo that: see the log. Nothing was changed")
        except Exception:  # noqa: BLE001
            pass
    finally:
        if pipe.state.status_text == "restyling":
            pipe.state.status_text = ""
        _busy.release()


def _finish(pipe, text: str, style: str, app: str, before: str | None) -> str:
    """The restyled text finished like a dictation's. As Heard is left as it was heard (as a
    dictation with Shift is). before = the text before the cursor, None when not read yet."""
    if style == RAW:
        return text.rstrip("\n") if before is None else normalize.fit_to_cursor(text, before, ordinary=spelled_right)
    text = normalize.format_commands(drop_ellipses(text), app).rstrip("\n")
    return pipe._after_cleanup(text, app, None, before=before).rstrip("\n")


def _moved_on(pipe, app: str, asked_at: float, gen: int) -> bool:
    """The user did something since the click: typed or clicked, started a dictation, or left the app."""
    front = injector.frontmost_app()
    return (pipe.user_input_at() > asked_at or pipe.state.generation() != gen
            or (front != app and "unknown" not in (front, app)))


def _run(pipe, style: str) -> None:
    cfg = pipe.config
    if style != RAW and style not in STYLES:
        return
    entries = pipe.history.recent(1) if pipe.history is not None else []
    if not entries:
        injector.notify("dictum", "No dictations yet")
        return
    entry = entries[0]
    if injector.secure_input_active():
        injector.notify("dictum", "Not in a password field: nothing was changed")
        log.info("redo style=%s result=secure", style)
        return
    app = injector.frontmost_app()
    if control.resolve(app, None, cfg).block:
        # before the model: a blocked app's text is not sent anywhere for nothing
        injector.notify("dictum", "Blocked in this app by your settings — nothing was redone")
        log.info("redo style=%s app=%s result=blocked", style, app)
        return
    t0 = time.monotonic()
    gen = pipe.state.generation()
    if style == RAW:
        out = rawmode.heard_text(entry.raw, cfg)
    else:
        why = control.model_blocked(cfg, control.resolve(app, None, cfg).level)
        if why:
            injector.notify("dictum", why)
            log.info("redo style=%s result=no_model", style)
            return
        if not cfg.local_model and cfg.cleanup_backend != "api":    # rules only, and no API to ask
            injector.notify("dictum", control.no_model_note("Redo Last As"))
            log.info("redo style=%s result=no_model", style)
            return
        src = normalize.tidy(entry.raw, parse_terms(cfg.dictionary_terms()), spelled_right, cfg.format_rules())
        tail = press_enter_start(src)
        if tail is not None and cfg.press_enter:
            src = src[:tail]        # a spoken "press enter" is a key, not words to restyle
        if not src.strip():
            injector.notify("dictum", "Nothing to restyle in that dictation")
            return
        pipe.state.status_text = "restyling"
        try:
            out = restyle(pipe, src, STYLES[style], private=False)
            out = _strip_wrapping(out) if out else out
        finally:
            if pipe.state.status_text == "restyling":
                pipe.state.status_text = ""
        if out is None:
            injector.notify("dictum", "Couldn't restyle that: is Ollama running?")
            log.info("redo style=%s result=no_reply", style)
            return
        if not acceptable(src, out):
            injector.notify("dictum", "Couldn't restyle that: the result didn't look right, so nothing was pasted")
            log.info("redo style=%s result=rejected", style)
            return
    llm_s = time.monotonic() - t0
    if _moved_on(pipe, app, t0, gen):
        # Nothing has been read or selected yet: just hand the text over, like Write does.
        text = _finish(pipe, out, style, app, None)
        if not injector.secure_input_active():
            injector.copy_only(text)
            injector.notify("dictum", "You moved on: the new version is on your clipboard")
        log.info("redo style=%s app=%s land=clipboard moved=1 llm=%.2fs", style, app, llm_s)
        return
    land, before, caret = "cursor", "", None
    watcher = getattr(pipe, "edit_watcher", None)
    if watcher is not None:
        watcher.suspend()       # a restyle is not the user correcting the old dictation
    state = injector.field_state()
    note = "Pasted at the cursor. The old text is still there (Dictum can't see this field)"
    if state is not None:
        before, _after, selected = state
        if selected.strip():
            land = "selection"
        else:
            span = find_span(before, entry.final)
            if span is not None and _replace_proven(before, span):
                land, caret, before = "replace", utf16_len(before), before[:span[0]]
            else:
                note = "The old text was changed or moved, so it was left alone: the new version is at the cursor"
    text = normalize.terminal_safe(_finish(pipe, out.rstrip("\n"), style, app, before), app)

    front = injector.frontmost_app()
    if injector.secure_input_active():
        if caret is not None:
            injector.select_range(caret, 0)
        injector.notify("dictum", "Not in a password field: nothing was pasted")
        log.info("redo style=%s result=secure", style)
        return
    moved = _moved_on(pipe, app, t0, gen)
    if moved or (land == "cursor" and cfg.redo_unreadable == "clipboard"):
        if caret is not None and front == app:
            injector.select_range(caret, 0)      # the old text must not stay selected
        injector.copy_only(text)
        injector.notify("dictum", "On your clipboard: select the old text and paste" if front == app and not moved
                        else "You moved on: the new version is on your clipboard")
        log.info("redo style=%s app=%s land=clipboard chars=%d llm=%.2fs", style, app, len(text), llm_s)
        return
    rule = control.resolve(app, None, cfg)   # an [apps] method holds for a redo too (a block returned early)
    injector.inject(text, method=rule.method or "paste", restore_delay_ms=cfg.restore_delay_ms,
                    blocked=rule.block)
    if rule.block:
        return                                  # the settings changed during the model call
    if land == "cursor":
        injector.notify("dictum", note)
    if pipe.history is not None:
        pipe.history.add(app, entry.raw, text, audio_name=entry.audio, kind=f"redo:{style}")
    log.info("redo style=%s app=%s land=%s chars=%d llm=%.2fs", style, app, land, len(text), llm_s)
