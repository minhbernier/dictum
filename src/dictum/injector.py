"""Text injection: pasteboard-swap + simulated Cmd-V (the pattern Wispr,
Handy, and VoiceInk all use), with a changeCount guard on restore, a
secure-input guard, and a chunked unicode-typing fallback.

The paste is written with delayed rendering, so the pasteboard asks us for
the text only when some app actually reads it. An app that never asks never
pasted: that is the one reliable sign a Cmd-V was swallowed, and the text
stays on the clipboard instead of vanishing.
"""

from __future__ import annotations

import ctypes
import logging
import subprocess
import threading
import time
from dataclasses import dataclass, field

import Quartz
import objc
from AppKit import NSPasteboard, NSPasteboardItem, NSPasteboardTypeString, NSWorkspace
from Foundation import NSObject

from .typer import SYNTHETIC_MARK, _event_source, make_key_events

log = logging.getLogger("dictum")

TRANSIENT_TYPE = "org.nspasteboard.TransientType"
CONCEALED_TYPE = "org.nspasteboard.ConcealedType"  # honored by password/history managers
CMD_V_KEYCODE = 9
CMD_C_KEYCODE = 8
TYPE_CHUNK_UTF16 = 20  # CGEventKeyboardSetUnicodeString max units per event
SECURE_CLEAR_SECONDS = 30.0
# How long a paste may go unread before it counts as failed. A normal app reads
# within a few ms; the margin is for a slow or remote one. Too short only costs
# a wrong "didn't land" notice, never the text: a late read still gets it.
PASTE_READ_TIMEOUT_MS = 700

_carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
_carbon.IsSecureEventInputEnabled.restype = ctypes.c_bool


def secure_input_active() -> bool:
    """True in password fields (and when a crashed app left it stuck on)."""
    return bool(_carbon.IsSecureEventInputEnabled())


def notify(title: str, message: str) -> None:
    # Pass text as argv, never interpolate into the script source — AppleScript
    # then treats it as plain string data, immune to quotes/backslashes/& breakout.
    subprocess.Popen(
        ["/usr/bin/osascript",
         "-e", "on run argv",
         "-e", "display notification (item 1 of argv) with title (item 2 of argv)",
         "-e", "end run",
         message, title],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def frontmost_app() -> str:
    try:
        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        return str(app.localizedName()) if app else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def copy_only(text: str) -> None:
    """Leave text on the clipboard without pasting (focus-change / fallback path)."""
    with _pb_lock:
        _write_text(NSPasteboard.generalPasteboard(), text)


# Serialises all pasteboard transactions across threads (worker, typer, menu actions, expiry
# timer) so a concurrent paste or Cmd-C read can never snapshot a copy_with_expiry secret and
# restore it with a fresh changeCount, defeating the 30 s timer.
_pb_lock = threading.RLock()
_expiring_count: int | None = None
_expiring_lock = _pb_lock


def _is_expiring(pb) -> bool:
    with _pb_lock:
        return _expiring_count is not None and pb.changeCount() == _expiring_count


def copy_with_expiry(text: str, seconds: float = SECURE_CLEAR_SECONDS) -> None:
    """Clipboard copy that clears itself after `seconds` unless the user copied
    something else meanwhile (secure-input / divert paths). A dictation pasted in the
    meantime does not put it back (see _save_for_restore)."""
    global _expiring_count
    pb = NSPasteboard.generalPasteboard()
    with _pb_lock:
        our_count = _write_text(pb, text)
        _expiring_count = our_count

    def _clear_if_untouched(count: int = our_count) -> None:
        global _expiring_count
        pb2 = NSPasteboard.generalPasteboard()
        with _pb_lock:
            if pb2.changeCount() == count:  # still ours; ⌘V doesn't bump changeCount
                pb2.clearContents()
            if _expiring_count == count:
                _expiring_count = None

    timer = threading.Timer(seconds, _clear_if_untouched)
    timer.daemon = True
    timer.start()


def _save_for_restore(pb) -> list[NSPasteboardItem]:
    """What to put back after a paste or a Cmd-C read: the user's clipboard, but never a text
    copy_with_expiry left there. That one is cleared instead of restored, so it can't outlive
    its 30 s."""
    return [] if _is_expiring(pb) else _save_pasteboard(pb)


def _save_pasteboard(pb) -> list[NSPasteboardItem]:
    saved = []
    for item in pb.pasteboardItems() or []:
        copy = NSPasteboardItem.alloc().init()
        for t in item.types():
            data = item.dataForType_(t)
            if data is not None:
                copy.setData_forType_(data, t)
        saved.append(copy)
    return saved


def _write_text(pb, text: str) -> int:
    pb.clearContents()
    item = NSPasteboardItem.alloc().init()
    item.setString_forType_(text, NSPasteboardTypeString)
    item.setString_forType_("", TRANSIENT_TYPE)  # hint clipboard managers to skip it
    item.setString_forType_("", CONCEALED_TYPE)  # nspasteboard.org: confidential, no history
    pb.writeObjects_([item])
    return pb.changeCount()


class _TextProvider(NSObject):
    """Serves the paste text only when an app reads the pasteboard, and records that read.

    AppKit checks `conformsToProtocol:` against a protocol the Objective-C runtime
    does not register (so `objc.protocolNamed` can't find it and PyObjC can't declare
    it); answering yes to the one check is what makes the item accept us.
    """

    def initWithText_signal_(self, text, read):
        self = objc.super(_TextProvider, self).init()
        if self is None:
            return None
        self._text = text
        self._read = read
        return self

    def conformsToProtocol_(self, proto):  # noqa: N802 - Objective-C selector
        return True

    def pasteboard_item_provideDataForType_(self, pb, item, type_):  # noqa: N802
        t = str(type_)
        item.setString_forType_(self._text if t == NSPasteboardTypeString else "", t)
        if t == NSPasteboardTypeString:
            # Only a read of the text is a paste. A clipboard manager or Universal Clipboard
            # asking for the transient/concealed markers must not count as the app taking it.
            self._read.set()

    def pasteboardFinishedWithDataProvider_(self, pb):  # noqa: N802
        pass


def _write_text_lazy(pb, text: str, read: threading.Event) -> tuple[int, object]:
    """Write `text` as a promise: `read` is set when an app asks for it. Falls back to an
    eager write (and reports it as read) if this Mac won't take a data provider."""
    item = NSPasteboardItem.alloc().init()
    provider = _TextProvider.alloc().initWithText_signal_(text, read)
    types = [NSPasteboardTypeString, TRANSIENT_TYPE, CONCEALED_TYPE]
    if not item.setDataProvider_forTypes_(provider, types):
        read.set()          # can't tell either way: behave as the eager write always has
        return _write_text(pb, text), None
    pb.clearContents()
    pb.writeObjects_([item])
    return pb.changeCount(), (item, provider)   # the item does not retain its provider


_lazy_ok: bool | None = None


def lazy_pasteboard_works() -> bool:
    """Whether delayed rendering works here, checked once on a private pasteboard. False
    means every paste falls back to an eager write: no detection, but nothing breaks."""
    global _lazy_ok
    if _lazy_ok is None:
        _lazy_ok = _probe_lazy()
    return _lazy_ok


def _probe_lazy() -> bool:
    try:
        read = threading.Event()
        pb = NSPasteboard.pasteboardWithUniqueName()
        pb.clearContents()
        item = NSPasteboardItem.alloc().init()
        provider = _TextProvider.alloc().initWithText_signal_("dictum-probe", read)
        if not item.setDataProvider_forTypes_(provider, [NSPasteboardTypeString]):
            return False
        if not pb.writeObjects_([item]):
            return False
        return str(pb.stringForType_(NSPasteboardTypeString)) == "dictum-probe" and read.is_set()
    except Exception:  # noqa: BLE001 - a broken probe means the eager path, not a crash
        log.exception("pasteboard probe failed")
        return False


@dataclass
class PasteResult:
    """What an injection did. `pasted` is False only when the app demonstrably never read
    the text (or typing was asked for, which can't be watched)."""
    ops: list[str] = field(default_factory=list)
    pasted: bool = True
    copied: bool = False      # left on the clipboard on purpose (secure field, failed paste)
    reason: str = "ok"        # "ok" | "empty" | "typed" | "secure" | "unread" | "blocked"
    landed_in_s: float | None = None   # call start → the app read the text: the wait the user feels,
                                       # without the clipboard-restore sleep that follows it


def _post_command(keycode: int) -> None:
    for down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(_event_source(), keycode, down)
        Quartz.CGEventSetFlags(ev, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventSetIntegerValueField(ev, Quartz.kCGEventSourceUserData, SYNTHETIC_MARK)
        Quartz.CGEventPost(Quartz.kCGSessionEventTap, ev)


def _post_cmd_v() -> None:
    _post_command(CMD_V_KEYCODE)


def _type_text(text: str) -> None:
    """Fallback: synthesize typing, chunked by code point so a surrogate pair
    is never split across the 20-UTF-16-unit-per-event limit."""

    def _post(chunk: str, n_units: int) -> None:
        for ev in make_key_events(chunk):
            Quartz.CGEventPost(Quartz.kCGSessionEventTap, ev)
        time.sleep(0.005)

    chunk, n_units = "", 0
    for ch in text:
        u = len(ch.encode("utf-16-le")) // 2  # 1 for BMP, 2 for a surrogate pair
        if n_units + u > TYPE_CHUNK_UTF16:
            _post(chunk, n_units)
            chunk, n_units = "", 0
        chunk += ch
        n_units += u
    if chunk:
        _post(chunk, n_units)


def copy_selection(wait_s: float = 0.6) -> str:
    """The app's selected text through Cmd-C, for apps Accessibility can't read. The user's
    clipboard is put back afterwards."""
    with _pb_lock:
        pb = NSPasteboard.generalPasteboard()
        saved = _save_for_restore(pb)
        count = pb.changeCount()
        _post_command(CMD_C_KEYCODE)
        deadline = time.monotonic() + wait_s
        while pb.changeCount() == count and time.monotonic() < deadline:
            time.sleep(0.01)
        if pb.changeCount() == count:      # nothing selected: the clipboard never changed
            return ""
        text = pb.stringForType_(NSPasteboardTypeString) or ""
        pb.clearContents()
        if saved:
            pb.writeObjects_(saved)
        return str(text)


def inject(text: str, *, method: str = "paste", restore_delay_ms: int = 180,
           blocked: bool = False, dry_run: bool = False) -> list[str]:
    """The executed (or planned, if dry_run) operation sequence. Callers that need to know
    whether the paste landed use `inject_checked`."""
    return inject_checked(text, method=method, restore_delay_ms=restore_delay_ms,
                          blocked=blocked, dry_run=dry_run).ops


def inject_checked(text: str, *, method: str = "paste", restore_delay_ms: int = 180,
                   read_timeout_ms: int = PASTE_READ_TIMEOUT_MS,
                   blocked: bool = False, private: bool = False, since: float | None = None,
                   dry_run: bool = False) -> PasteResult:
    """Paste (or type) `text`, and say whether the app took it.

    A paste that nothing read within `read_timeout_ms` did not land: the text is left on
    the clipboard, a notice says so, and the caller can skip the Return it would have sent.
    `blocked` is the user's own [apps] block: nothing is pasted or typed, and the text goes
    to the clipboard for a manual ⌘V. `since` (a monotonic stamp, e.g. the key release) makes
    `landed_in_s` the wait the user felt; without it, the time is measured from this call.
    `private` = spoken into a password field: copied with expiry like a secure field, even if
    the focus has left it since.
    """
    ops: list[str] = []
    if not text:
        return PasteResult(ops, reason="empty")
    if blocked:
        if not dry_run:
            copy_with_expiry(text)
            notify("dictum", "Blocked in this app by your settings — text on your clipboard for 30s (⌘V)")
        return PasteResult(["blocked: copied only (clears in 30s)"], pasted=False,
                           copied=not dry_run, reason="blocked")
    # private: it was spoken into a password field. Focus may have moved on to a visible field
    # of the same app while it was transcribed (Tab to the username): never paste it there.
    if (private or secure_input_active()) and not dry_run:
        copy_with_expiry(text)
        notify("dictum", "Secure input field — text on your clipboard for 30s (⌘V)")
        return PasteResult(["secure-input: copied only (clears in 30s)"], pasted=False,
                           copied=True, reason="secure")

    if method == "type":
        ops = ["secure-input-check", f"type {len(text)} chars chunked"]
        if not dry_run:
            _type_text(text)
        return PasteResult(ops, reason="typed")   # typed keys can't be watched

    ops = ["secure-input-check", "pasteboard-save", "pasteboard-write(transient)",
           "post cmd-v down/up", f"wait {read_timeout_ms}ms for a read",
           f"sleep {restore_delay_ms}ms", "restore-if-changecount-ours",
           "keep-on-clipboard-if-unread"]
    if dry_run:
        return PasteResult(ops)

    unread_notice: str | None = None
    with _pb_lock:
        pb = NSPasteboard.generalPasteboard()
        saved = _save_for_restore(pb)
        read = threading.Event()
        lazy = lazy_pasteboard_works()
        started = since if since is not None else time.monotonic()
        if lazy:
            our_count, _held = _write_text_lazy(pb, text, read)
        else:
            our_count, _held = _write_text(pb, text), None
        # Tight section: nothing between the write and the post (the caller checks
        # the focused app immediately before calling inject()).
        posted = time.monotonic()
        _post_cmd_v()
        landed = not lazy or read.wait(read_timeout_ms / 1000.0)
        if landed:
            landed_in_s = time.monotonic() - started if lazy else None   # no read to time without a promise
            time.sleep(max(0.0, restore_delay_ms / 1000.0 - (time.monotonic() - posted)))
            if pb.changeCount() == our_count:  # user may have copied something meanwhile
                pb.clearContents()
                if saved:
                    pb.writeObjects_(saved)
            return PasteResult(ops, landed_in_s=landed_in_s)

        # Nothing read it: the Cmd-V was swallowed (no text field, an app that ignores
        # synthetic keys, a secure prompt). Keep the text where ⌘V can still reach it.
        log.info("paste unread after %dms method=paste", read_timeout_ms)
        if pb.changeCount() == our_count:
            _write_text(pb, text)   # a plain item: this process may not be around to serve a promise
            unread_notice = "That paste didn't land — the text is on your clipboard (⌘V)"
        else:                     # the user copied something else meanwhile: don't clobber it
            unread_notice = "That paste didn't land — the text is in Dictum's history"
    notify("dictum", unread_notice)
    return PasteResult(ops, pasted=False, copied=True, reason="unread")


AX_TIMEOUT_S = 0.3


def text_before_caret() -> str | None:
    """Text of the focused field up to the caret, via Accessibility. None when the app
    doesn't expose it (Electron terminals, many web views) or anything goes wrong."""
    state = field_state()
    if state is None or state[2]:        # a selection, not a caret: don't guess
        return None
    return state[0]


def decode_range(r) -> tuple[int, int]:
    """(location, length) from what AXValueGetValue hands back: a (location, length) tuple on
    current PyObjC, an object with .location/.length on older ones."""
    if hasattr(r, "location"):
        return int(r.location), int(r.length)
    location, length = r
    return int(location), int(length)


AX_DEADLINE_S = 1.0      # one whole field read or selection: more than this and it is as if the field can't be read
_ax_stuck: dict[str, threading.Thread] = {}
_ax_lock = threading.Lock()


def _ax_bounded(name: str, fn, default):
    """fn() within AX_DEADLINE_S, else `default`. The per-call messaging timeout bounds each
    Accessibility call, not the several a read makes, and an app that is hung or beachballing
    can still hold one up. The read runs on a daemon thread. A read that has run longer than
    AX_DEADLINE_S is stuck, and the next call answers `default` at once (no pile of threads)
    until it has ended. A read that is merely under way (several threads ask: the edit watcher,
    the key-down read, the selection) is waited for, and then this call makes its own read, all
    within the one deadline."""
    deadline = time.monotonic() + AX_DEADLINE_S
    while True:
        with _ax_lock:
            busy = _ax_stuck.get(name)
            if busy is None or not busy.is_alive():
                box: list = []

                def run(box=box) -> None:
                    try:
                        box.append(fn())
                    except Exception:  # noqa: BLE001 - AX is best-effort
                        pass

                worker = threading.Thread(target=run, name=f"dictum-ax-{name}", daemon=True)
                worker.started_at = time.monotonic()
                _ax_stuck[name] = worker
                worker.start()
                break
            wait = min(busy.started_at + AX_DEADLINE_S, deadline) - time.monotonic()
        if wait <= 0:
            return default              # stuck: it has had its whole deadline
        busy.join(wait)
        if busy.is_alive():
            return default
    worker.join(max(0.0, deadline - time.monotonic()))
    return box[0] if box else default


def field_state() -> tuple[str, str, str] | None:
    """(text before the selection, text after it, selected text) of the focused field, or
    None when the app doesn't expose it, fails, or takes longer than AX_DEADLINE_S."""
    return _ax_bounded("field_state", _read_field_state, None)


def _read_field_state() -> tuple[str, str, str] | None:
    try:
        from ApplicationServices import (
            AXUIElementCopyAttributeValue,
            AXUIElementCreateSystemWide,
            AXUIElementSetMessagingTimeout,
            AXValueGetValue,
            kAXFocusedUIElementAttribute,
            kAXSelectedTextRangeAttribute,
            kAXValueAttribute,
            kAXValueCFRangeType,
        )

        system = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(system, AX_TIMEOUT_S)
        err, el = AXUIElementCopyAttributeValue(system, kAXFocusedUIElementAttribute, None)
        if err or el is None:
            return None
        AXUIElementSetMessagingTimeout(el, AX_TIMEOUT_S)
        err, value = AXUIElementCopyAttributeValue(el, kAXValueAttribute, None)
        if err or not isinstance(value, str):
            return None
        err, rng = AXUIElementCopyAttributeValue(el, kAXSelectedTextRangeAttribute, None)
        if err or rng is None:
            return None
        ok, r = AXValueGetValue(rng, kAXValueCFRangeType, None)
        if not ok:
            return None
        units = value.encode("utf-16-le")    # AX ranges count UTF-16 units
        location, length = decode_range(r)
        at, end = 2 * location, 2 * (location + length)
        before, after, selected = (units[a:b].decode("utf-16-le", errors="ignore")
                                   for a, b in ((0, at), (end, len(units)), (at, end)))
        return before, after, selected
    except Exception:  # noqa: BLE001 - AX is best-effort
        return None


def select_range(location: int, length: int) -> bool:
    """Select `length` UTF-16 units from `location` in the focused field, via Accessibility
    (the same units field_state counts in). True only means the app accepted the call: some web
    views accept it and ignore it, so a caller that depends on the selection reads it back.
    False when it fails or takes longer than AX_DEADLINE_S."""
    return bool(_ax_bounded("select_range", lambda: _select_range(location, length), False))


def _select_range(location: int, length: int) -> bool:
    try:
        from ApplicationServices import (
            AXUIElementCopyAttributeValue,
            AXUIElementCreateSystemWide,
            AXUIElementSetAttributeValue,
            AXUIElementSetMessagingTimeout,
            AXValueCreate,
            kAXFocusedUIElementAttribute,
            kAXSelectedTextRangeAttribute,
            kAXValueCFRangeType,
        )
        from CoreFoundation import CFRange

        system = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(system, AX_TIMEOUT_S)
        err, el = AXUIElementCopyAttributeValue(system, kAXFocusedUIElementAttribute, None)
        if err or el is None:
            return False
        AXUIElementSetMessagingTimeout(el, AX_TIMEOUT_S)
        value = AXValueCreate(kAXValueCFRangeType, CFRange(location, length))
        return AXUIElementSetAttributeValue(el, kAXSelectedTextRangeAttribute, value) == 0
    except Exception:  # noqa: BLE001 - AX is best-effort
        return False
