"""Floating on-screen indicator while fn is held.

The menu-bar icon alone is not enough: on a notched MacBook a crowded menu
bar hides it behind the notch. This is a small dark capsule at the bottom
centre of the screen under the mouse, or at its top ([ui] pill_position).
While recording, your voice ripples out from the middle of a row of bars:
the newest sound is the centre bar, and each bar further out shows what you
said a moment earlier. While the text is being finished the bars rest as
dots and a soft highlight sweeps across.

A second capsule, the caption, sits on the pill's open side: above it at the
bottom, below it at the top. It shows the words heard so far while you talk,
and between dictations a short toast (auto-learn's "Learned 'X'").

The panel is borderless and non-activating, ignores the mouse, and never
becomes key, so it cannot steal focus from the app being typed into.
All AppKit calls happen on the main thread (rumps timers run there).
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import Any

log = logging.getLogger("dictum")

N_BARS = 17           # odd: one centre bar
MID = N_BARS // 2
BAR_W = 2.5
BAR_GAP = 2.5
BAR_MIN = 2.5         # a resting bar is a dot
BAR_MAX = 18.0
PAD_X = 15.0
PILL_H = 30.0
BARS_W = N_BARS * BAR_W + (N_BARS - 1) * BAR_GAP
PILL_W = PAD_X + BARS_W + PAD_X
BOTTOM_MARGIN = 28.0  # above the Dock / bottom of the visible frame
TOP_MARGIN = 12.0     # below the menu bar, when the pill sits at the top
RISE = 7.0            # the capsule slides this far into place as it fades in
POSITIONS = ("bottom", "top")
DEFAULT_POSITION = "bottom"
# Bars shrink toward the edges, so a loud moment reads as a soft lens, not a block.
TAPER = tuple(0.42 + 0.58 * math.cos(d / MID * math.pi / 2) ** 1.4 for d in range(MID + 1))
FADE_S = 0.18
TICK_S = 1 / 30

# Bar colours, left to right across the row, as (r, g, b). A bar takes more of its colour the
# louder it is, so silence is a row of pale dots and speech blooms into the gradient.
THEMES: dict[str, tuple[tuple[float, float, float], ...]] = {
    "aurora": ((0.36, 0.90, 1.00), (0.45, 0.58, 1.00), (0.72, 0.47, 1.00), (1.00, 0.45, 0.76)),
    "ember": ((1.00, 0.86, 0.40), (1.00, 0.62, 0.30), (1.00, 0.40, 0.42), (0.98, 0.36, 0.72)),
    "mint": ((0.55, 1.00, 0.72), (0.30, 0.92, 0.80), (0.28, 0.78, 1.00), (0.45, 0.60, 1.00)),
    "mono": ((1.0, 1.0, 1.0), (1.0, 1.0, 1.0)),
}
DEFAULT_THEME = "aurora"
SWEEPS_PER_S = 1.9    # finishing: how often the highlight crosses the row

LISTENING = "listening"
FINISHING = "finishing"


def clean_position(position: str) -> str:
    """An unknown name is the default: a typo in the config never hides the pill."""
    return position if position in POSITIONS else DEFAULT_POSITION


def pill_origin(position: str, vx: float, vy: float, vw: float, vh: float) -> tuple[float, float]:
    """Lower-left corner of the pill inside a visible frame (Cocoa: y grows upward)."""
    x = vx + (vw - PILL_W) / 2
    if clean_position(position) == "top":
        return x, vy + vh - TOP_MARGIN - PILL_H
    return x, vy + BOTTOM_MARGIN


def below_the_notch(visible_top: float, frame_top: float, safe_top_inset: float) -> float:
    """The highest y a top-placed pill may use. A menu bar that hides itself (and full screen)
    lets visibleFrame reach the very top of the display, where a notch is; the safe area's top
    inset says how far down the notch and menu bar reach."""
    return min(visible_top, frame_top - max(0.0, safe_top_inset))


def slide_sign(position: str) -> int:
    """+1: the pill rises into place (bottom). -1: it drops into place (top)."""
    return -1 if clean_position(position) == "top" else 1


def caption_origin(position: str, pill_x: float, pill_y: float, cap_w: float, cap_h: float) -> tuple[float, float]:
    """The caption sits on the open side of the pill: above it at the bottom, below it at the top."""
    x = pill_x + PILL_W / 2 - cap_w / 2
    if clean_position(position) == "top":
        return x, pill_y - CAP_GAP - cap_h
    return x, pill_y + PILL_H + CAP_GAP

# The caption: the words heard so far (or a toast), in a second capsule on the pill's open side.
CAP_H = 26.0
CAP_PAD_X = 14.0
CAP_GAP = 8.0         # between the caption and the pill
CAP_MAX_W = 440.0
CAP_FONT_PT = 13.0
CAP_ELLIPSIS = "\u2026"
CAP_ALPHA = 0.92


def level_from_rms(rms: float) -> float:
    """Mic RMS -> 0..1 on a log scale (-55 dBFS silent, -20 dBFS full)."""
    if rms <= 1e-6:
        return 0.0
    db = 20.0 * math.log10(rms)
    return min(1.0, max(0.0, (db + 55.0) / 35.0))


def smooth(prev: float, target: float, attack: float = 0.6, release: float = 0.15) -> float:
    """Fast rise, slow fall, so bars don't flicker between syllables."""
    k = attack if target > prev else release
    return prev + (target - prev) * k


def push(history: list[float], level: float) -> list[float]:
    """The newest level first; one entry per distance from the centre bar."""
    return [level, *history][:MID + 1]


def bar_heights(mode: str, history: list[float], t: float) -> list[float]:
    """history[d] = the level d ticks ago, drawn d bars out from the centre on both sides."""
    if mode == FINISHING:
        return [BAR_MIN] * N_BARS
    span = BAR_MAX - BAR_MIN
    out = []
    for i in range(N_BARS):
        d = abs(i - MID)
        level = history[d] if d < len(history) else 0.0
        # a little life of its own, so a held note doesn't freeze into a shape
        alive = 0.86 + 0.14 * math.sin(t * 7.0 + i * 1.7)
        out.append(BAR_MIN + span * level * TAPER[d] * alive)
    return out


def bar_alphas(mode: str, history: list[float], t: float) -> list[float]:
    """How bright each bar is. Listening: louder is brighter, edges dimmer. Finishing: a soft
    highlight travels left to right across the dots."""
    if mode == FINISHING:
        centre = (t * SWEEPS_PER_S % 1.0) * (N_BARS + 6) - 3   # runs past both ends
        return [0.28 + 0.72 * math.exp(-((i - centre) ** 2) / 5.0) for i in range(N_BARS)]
    out = []
    for i in range(N_BARS):
        d = abs(i - MID)
        level = history[d] if d < len(history) else 0.0
        out.append(min(1.0, 0.42 + 0.2 * TAPER[d] + 0.5 * level))
    return out


def theme_color(theme: str, i: int) -> tuple[float, float, float]:
    """Bar i's own colour: its place along the theme's gradient."""
    stops = THEMES.get(theme) or THEMES[DEFAULT_THEME]
    pos = i / (N_BARS - 1) * (len(stops) - 1)
    k = min(int(pos), len(stops) - 2)
    f = pos - k
    return tuple(a + (b - a) * f for a, b in zip(stops[k], stops[k + 1]))  # type: ignore[return-value]


def bar_colors(theme: str, mode: str, history: list[float], t: float) -> list[tuple[float, float, float]]:
    """Each bar's colour now: white mixed toward its theme colour. Listening: the louder the
    bar, the more colour. Finishing: the travelling highlight carries the colour."""
    strength = bar_alphas(mode, history, t) if mode == FINISHING else None
    out = []
    for i in range(N_BARS):
        if strength is not None:
            tint = 0.35 + 0.65 * max(0.0, (strength[i] - 0.28) / 0.72)
        else:
            d = abs(i - MID)
            level = history[d] if d < len(history) else 0.0
            tint = min(1.0, 0.45 + 0.75 * level)
        out.append(tuple(1.0 + (c - 1.0) * tint for c in theme_color(theme, i)))
    return out  # type: ignore[return-value]


def target_mode(phase_value: str, current: str | None) -> str | None:
    """What the pill should show for a controller phase.

    ARMED (fn down < hold threshold) shows nothing, so fn+key combos never
    flash it. PROCESSING only shows if a recording was on screen, so the
    pill reads as one continuous gesture.
    """
    if phase_value == "recording":
        return LISTENING
    if phase_value == "processing" and current is not None:
        return FINISHING
    return None


def _draw_capsule(w: float, h: float) -> None:
    """The near-black capsule shared by the pill and the caption: a vertical gradient, a hairline
    and fully rounded ends, so the two read as one object."""
    from AppKit import NSBezierPath, NSColor, NSGradient, NSMakeRect

    r = (h - 1) / 2
    pill = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(NSMakeRect(0.5, 0.5, w - 1, h - 1), r, r)
    # near-black, a touch lighter at the top: reads as a lit object, not a hole
    NSGradient.alloc().initWithStartingColor_endingColor_(
        NSColor.colorWithCalibratedWhite_alpha_(0.035, 0.94),
        NSColor.colorWithCalibratedWhite_alpha_(0.135, 0.94)).drawInBezierPath_angle_(pill, 90.0)
    # hairline so it still reads over dark pages and dark mode
    NSColor.colorWithCalibratedWhite_alpha_(1.0, 0.16).set()
    pill.setLineWidth_(1.0)
    pill.stroke()


def draw_pill(w: float, h: float, heights: list[float], alphas: list[float],
              colors: list[tuple[float, float, float]] | None = None) -> None:
    """The capsule and its bars, into the current graphics context (the view and the
    preview renderer in scripts/render-overlay.py both call this)."""
    from AppKit import NSBezierPath, NSColor, NSGraphicsContext, NSMakeRect, NSShadow

    _draw_capsule(w, h)
    x = PAD_X
    for i, (bh, a) in enumerate(zip(heights, alphas)):
        a = max(0.0, min(1.0, a))
        r_, g_, b_ = colors[i] if colors else (1.0, 1.0, 1.0)
        bar = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            NSMakeRect(x, (h - bh) / 2, BAR_W, bh), BAR_W / 2, BAR_W / 2)
        glow = min(1.0, (bh - BAR_MIN) / (BAR_MAX - BAR_MIN) + (a - 0.6)) if colors else 0.0
        if glow > 0.05:
            # a soft halo in the bar's own colour, stronger the taller or brighter it is
            NSGraphicsContext.saveGraphicsState()
            halo = NSShadow.alloc().init()
            halo.setShadowColor_(NSColor.colorWithCalibratedRed_green_blue_alpha_(r_, g_, b_, 0.75 * glow))
            halo.setShadowBlurRadius_(5.0)
            halo.setShadowOffset_((0.0, 0.0))
            halo.set()
            NSColor.colorWithCalibratedRed_green_blue_alpha_(r_, g_, b_, a).set()
            bar.fill()
            NSGraphicsContext.restoreGraphicsState()
        else:
            NSColor.colorWithCalibratedRed_green_blue_alpha_(r_, g_, b_, a).set()
            bar.fill()
        x += BAR_W + BAR_GAP


def _caption_attrs() -> dict:
    from AppKit import (
        NSColor,
        NSFont,
        NSFontAttributeName,
        NSFontWeightMedium,
        NSForegroundColorAttributeName,
    )

    return {
        NSFontAttributeName: NSFont.systemFontOfSize_weight_(CAP_FONT_PT, NSFontWeightMedium),
        NSForegroundColorAttributeName: NSColor.colorWithCalibratedWhite_alpha_(1.0, CAP_ALPHA),
    }


def _attributed(text: str):
    from AppKit import NSAttributedString

    return NSAttributedString.alloc().initWithString_attributes_(text, _caption_attrs())


def measure_text(text: str) -> float:
    """Width in points of one line of caption text. Measuring and drawing both go through the same
    attributed string, so the capsule is exactly as wide as what is drawn in it."""
    return float(_attributed(text).size().width)


TOAST_TERM_MAX = 24
TOAST_MAX_CHARS = 56      # about 390 points of caption font: inside CAP_MAX_W minus its padding


def _toast_term(term: str) -> str:
    term = "".join(" " if ord(c) < 32 or c == "\x7f" else c for c in term).strip()
    term = " ".join(term.split())
    return term if len(term) <= TOAST_TERM_MAX else term[:TOAST_TERM_MAX - 1] + "\u2026"


def toast_text(learned: list[str], verb: str = "Learned", tail: str = " \u00b7 undo in the menu") -> str:
    """The pill's toast: the learned words only, never the dictated sentence."""
    terms = [t for t in (_toast_term(x) for x in learned) if t]
    if not terms:
        return ""
    if len(terms) >= 3:
        return f"{verb} {len(terms)} words{tail}"
    text = f"{verb} " + ", ".join(f"'{t}'" for t in terms) + tail
    if len(text) > TOAST_MAX_CHARS:      # two long words: the count says what happened; never a cut head
        return f"{verb} {len(terms)} words{tail}"
    return text


def caption_tail(text: str, max_width: float, measure: Callable[[str], float]) -> str:
    """The newest words of `text` that fit in `max_width`, as a single line.

    Whitespace is collapsed. When everything fits it is returned as is; otherwise the head is cut
    on a word boundary and the result starts with an ellipsis. A non-empty text never comes back
    empty: if even the last word is too wide it is trimmed from its front, character by character.
    """
    words = text.split()
    if not words:
        return ""
    whole = " ".join(words)
    if measure(whole) <= max_width:
        return whole
    words = words[-200:]        # far more than ever fits; keeps the measuring cheap
    best = 0
    for k in range(1, len(words) + 1):
        if measure(CAP_ELLIPSIS + " ".join(words[-k:])) > max_width:
            break
        best = k
    if best:
        return CAP_ELLIPSIS + " ".join(words[-best:])
    last = words[-1]
    while len(last) > 1 and measure(CAP_ELLIPSIS + last) > max_width:
        last = last[1:]
    return CAP_ELLIPSIS + last


def caption_head(text: str, max_width: float, measure: Callable[[str], float]) -> str:
    """A toast's line: the start of `text` that fits in `max_width`, cut on a word boundary and
    ended with an ellipsis. Unlike caption_tail the verb is never the part that goes."""
    whole = " ".join(text.split())
    if not whole or measure(whole) <= max_width:
        return whole
    words = whole.split()
    best = 0
    for k in range(1, len(words) + 1):
        if measure(" ".join(words[:k]) + CAP_ELLIPSIS) > max_width:
            break
        best = k
    if best:
        return " ".join(words[:best]) + CAP_ELLIPSIS
    first = words[0]
    while len(first) > 1 and measure(first + CAP_ELLIPSIS) > max_width:
        first = first[:-1]
    return first + CAP_ELLIPSIS


def caption_size(text: str, measure: Callable[[str], float]) -> tuple[float, float]:
    """Capsule (width, height) for an already-truncated line: it hugs the text, but is never
    narrower than the pill or wider than CAP_MAX_W."""
    w = measure(text) + 2 * CAP_PAD_X
    return min(CAP_MAX_W, max(PILL_W, math.ceil(w))), CAP_H


def caption_visible(mode: str | None, show_words: bool, text: str) -> bool:
    """The caption shows only while listening and there is something to show. After release the
    pasted text is the cleaned version, so the raw words must not linger."""
    return bool(show_words and mode == LISTENING and text and text.strip())


def draw_caption(w: float, h: float, text: str) -> None:
    """The caption capsule and its one line of text, into the current graphics context."""
    from AppKit import NSMakePoint

    _draw_capsule(w, h)
    if not text:
        return
    line = _attributed(text)
    size = line.size()
    # centred on both axes from the measured size, so left and right padding match exactly
    line.drawAtPoint_(NSMakePoint((w - size.width) / 2, (h - size.height) / 2))


def _make_view_classes():
    import objc
    from AppKit import NSView

    class DictumBarsView(NSView):
        def initWithFrame_(self, frame):
            self = objc.super(DictumBarsView, self).initWithFrame_(frame)  # noqa: PLW0642 (PyObjC init idiom)
            if self is None:
                return None
            self.heights = [BAR_MIN] * N_BARS
            self.alphas = [0.5] * N_BARS
            self.colors = None
            return self

        def drawRect_(self, _rect):
            b = self.bounds()
            draw_pill(b.size.width, b.size.height, self.heights, self.alphas, self.colors)

    class DictumCaptionView(NSView):
        def initWithFrame_(self, frame):
            self = objc.super(DictumCaptionView, self).initWithFrame_(frame)  # noqa: PLW0642
            if self is None:
                return None
            self.text = ""
            return self

        def drawRect_(self, _rect):
            b = self.bounds()
            draw_caption(b.size.width, b.size.height, self.text)

    return DictumBarsView, DictumCaptionView


_VIEW_CLASS = None


class Overlay:
    def __init__(self, level_fn, words_fn: Callable[[], str] | None = None) -> None:
        self._level_fn = level_fn  # () -> current mic RMS, any thread-safe float
        self._words_fn = words_fn  # () -> words heard so far, "" for none / not to be shown
        self._cap_panel: Any = None   # the caption's own panel, built lazily with the pill
        self._cap_view: Any = None
        self._cap_text = ""           # the truncated line currently laid out
        self._cap_raw = ""            # the last raw string seen, so we re-layout only on change
        self._cap_shown = False
        self._cap_hide_at: float | None = None
        self._cap_broken = False
        self._toast_until: float | None = None   # a short message is showing in the caption panel
        self.toast_fallback: Callable[[str], None] | None = None   # (text): a toast that could not be drawn
        self.show_words = True
        self._panel: Any = None   # NSPanel, built lazily on the main thread
        self._view: Any = None    # DictumBarsView
        self._timer: Any = None   # rumps.Timer
        self._mode: str | None = None
        self._level = 0.0
        self._history: list[float] = []
        self._origin = (0.0, 0.0)
        self._hide_at: float | None = None
        self.enabled = True
        self.theme = DEFAULT_THEME
        self.position = DEFAULT_POSITION
        self._pos = DEFAULT_POSITION   # the position taken when the pill appeared: it holds for the whole dictation

    def _build(self) -> None:
        global _VIEW_CLASS
        from AppKit import NSMakeRect

        if _VIEW_CLASS is None:
            _VIEW_CLASS = _make_view_classes()
        rect = NSMakeRect(0, 0, PILL_W, PILL_H)
        self._panel, self._view = self._make_panel(rect, _VIEW_CLASS[0])
        if self._words_fn is not None:
            try:
                self._cap_panel, self._cap_view = self._make_panel(
                    NSMakeRect(0, 0, PILL_W, CAP_H), _VIEW_CLASS[1])
            except Exception as exc:  # noqa: BLE001 - no caption is better than no pill
                self._cap_broken = True
                log.warning("caption disabled, could not build it: %s", type(exc).__name__)

    @staticmethod
    def _make_panel(rect, view_class):
        """A borderless, click-through, non-activating panel at status level that joins every
        space and full screen. The pill and the caption share this so they behave identically."""
        from AppKit import (
            NSBackingStoreBuffered,
            NSColor,
            NSPanel,
            NSStatusWindowLevel,
            NSWindowCollectionBehaviorCanJoinAllSpaces,
            NSWindowCollectionBehaviorFullScreenAuxiliary,
            NSWindowCollectionBehaviorIgnoresCycle,
            NSWindowCollectionBehaviorStationary,
            NSWindowStyleMaskBorderless,
            NSWindowStyleMaskNonactivatingPanel,
        )

        panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            rect, NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered, False,
        )
        panel.setLevel_(NSStatusWindowLevel)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setIgnoresMouseEvents_(True)
        panel.setHidesOnDeactivate_(False)
        panel.setReleasedWhenClosed_(False)
        panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorIgnoresCycle
        )
        view = view_class.alloc().initWithFrame_(rect)
        panel.setContentView_(view)
        return panel, view

    @staticmethod
    def _screen_under_mouse():
        from AppKit import NSEvent, NSMouseInRect, NSScreen

        # The screen under the mouse. NSScreen.mainScreen() follows *our* key
        # window, and a menu-bar app has none, so with an external monitor it
        # picked whichever display it liked (measured 2026-10-18).
        mouse = NSEvent.mouseLocation()
        screens = list(NSScreen.screens())
        screen = next((s for s in screens if NSMouseInRect(mouse, s.frame(), False)), None)
        return screen or NSScreen.mainScreen() or screens[0]

    def _place(self) -> None:
        screen = self._screen_under_mouse()
        vf, fr = screen.visibleFrame(), screen.frame()
        try:
            inset = float(screen.safeAreaInsets().top)       # the notch, macOS 12 and later
        except (AttributeError, TypeError):
            inset = 0.0
        top = below_the_notch(vf.origin.y + vf.size.height, fr.origin.y + fr.size.height, inset)
        x, y = pill_origin(self._pos, vf.origin.x, vf.origin.y, vf.size.width, top - vf.origin.y)
        self._origin = (x, y)
        self._panel.setFrameOrigin_((x, y - slide_sign(self._pos) * RISE))

    def update(self, phase_value: str) -> None:
        """Call from the main thread on every UI refresh."""
        want = target_mode(phase_value, self._mode) if self.enabled else None
        if want == self._mode:
            return
        if want is None:
            self._mode = None
            self._hide_at = time.monotonic() + FADE_S
            self._hide_caption()
            if self._panel is not None:
                self._animate(0.0, self._origin[1] - slide_sign(self._pos) * RISE / 2)
            return
        if self._panel is None:
            self._build()
        if self._mode is None:
            self._level, self._history = 0.0, []
            self._cap_raw = ""
            if self._toast_until is not None:      # a new dictation: the toast yields to live words
                self._toast_until = None
                self._hide_caption()
            self._pos = clean_position(self.position)      # a change in Settings waits for the next dictation
            self._place()
            self._panel.setAlphaValue_(0.0)
            self._panel.orderFrontRegardless()
            self._animate(1.0, self._origin[1])
        self._mode = want
        self._hide_at = None
        self._ensure_timer()

    def _animate(self, alpha: float, y: float) -> None:
        """Fade and slide together: up into place when it appears, a little down as it leaves."""
        from AppKit import NSAnimationContext

        NSAnimationContext.beginGrouping()
        NSAnimationContext.currentContext().setDuration_(FADE_S)
        self._panel.animator().setAlphaValue_(alpha)
        self._panel.animator().setFrameOrigin_((self._origin[0], y))
        NSAnimationContext.endGrouping()

    def _ensure_timer(self) -> None:
        import rumps

        if self._timer is None:
            self._timer = rumps.Timer(self._tick, TICK_S)
        if not self._timer.is_alive():
            self._timer.start()

    def _tick(self, _timer=None) -> None:
        now = time.monotonic()
        if self._mode is None:
            self._tick_idle(now)
            return
        try:
            rms = float(self._level_fn())
        except Exception:  # noqa: BLE001 - a meter glitch must never break the UI timer
            rms = 0.0
        self._level = smooth(self._level, level_from_rms(rms))
        self._history = push(self._history, self._level)
        self._view.heights = bar_heights(self._mode, self._history, now)
        self._view.alphas = bar_alphas(self._mode, self._history, now)
        self._view.colors = bar_colors(self.theme, self._mode, self._history, now)
        self._view.setNeedsDisplay_(True)
        self._tick_caption(now)

    def _tick_idle(self, now: float) -> None:
        """The pill is hidden: finish its fade, and run out a toast's time. The timer stops once
        nothing is left to do, so it never runs on for nothing."""
        try:
            if self._toast_until is not None and now >= self._toast_until:
                self._toast_until = None
                self._hide_caption()
            if self._cap_hide_at is not None and now >= self._cap_hide_at:
                self._order_out_caption()
        except Exception as exc:  # noqa: BLE001 - the toast must never break the pill
            self._toast_until, self._cap_broken = None, True
            log.warning("caption disabled after an error: %s", type(exc).__name__)
        if self._hide_at is not None and now >= self._hide_at:
            self._panel.orderOut_(None)
            self._order_out_caption()
            self._hide_at = None
        if (self._toast_until is None and self._hide_at is None and self._cap_hide_at is None
                and self._timer is not None):
            self._timer.stop()

    # -- toast -------------------------------------------------------------------------------

    def toast(self, text: str, seconds: float = 6.0) -> bool:
        """Show a short message in the caption's place, beside where the pill sits (above it at
        the bottom, below it at the top). Safe from any thread. Returns whether it can be shown
        (the pill is on and its caption works), so the caller can fall back to a notification;
        the drawing itself happens later, on the main thread."""
        if not text or not self.enabled or self._cap_broken or self._words_fn is None:
            return False
        if self._mode is not None:      # a dictation is on screen: live words come first, so the banner tells them
            return False
        try:
            from PyObjCTools import AppHelper

            AppHelper.callAfter(self._show_toast, text, seconds)
        except Exception:  # noqa: BLE001 - no main loop (tests, shutdown): not shown
            return False
        return True

    def _toast_lost(self, text: str) -> None:
        """A toast that toast() accepted but the main thread could not draw: say it in the
        banner instead (toast_fallback, set by the app) so a learned word is never silent."""
        fallback = self.toast_fallback
        if fallback is not None:
            try:
                fallback(text)
            except Exception:  # noqa: BLE001 - a banner failure must not reach the UI timer
                log.warning("toast fallback failed")

    def _show_toast(self, text: str, seconds: float) -> None:
        """Main thread. Skipped while a dictation is on screen: live words come first."""
        try:
            if not self.enabled or self._cap_broken or self._words_fn is None or self._mode is not None:
                self._toast_lost(text)      # toast() said yes, then a dictation began (or the caption broke)
                return
            if self._panel is None:
                self._build()
            if self._cap_panel is None:
                self._toast_lost(text)
                return
            if not self._cap_shown:
                self._pos = clean_position(self.position)
                self._place()
            self._toast_until = time.monotonic() + seconds
            self._cap_raw = text
            self._layout_caption(text, head=True)
            self._cap_view.setNeedsDisplay_(True)
            self._show_caption()
            self._ensure_timer()
        except Exception as exc:  # noqa: BLE001 - mirrors _tick_caption: only the caption goes
            self._toast_until, self._cap_broken = None, True
            log.warning("caption disabled after an error: %s", type(exc).__name__)
            self._toast_lost(text)

    # -- caption -----------------------------------------------------------------------------

    def _tick_caption(self, now: float) -> None:
        """Keep the caption in step with the words heard so far. Any failure here turns the caption
        off for good (logged once) rather than touching the pill."""
        if self._cap_broken or self._cap_panel is None:
            return
        try:
            if self._cap_hide_at is not None and now >= self._cap_hide_at:
                self._order_out_caption()
            raw = ""
            if self.show_words and self._mode == LISTENING and self._words_fn is not None:
                raw = self._words_fn() or ""
            if not caption_visible(self._mode, self.show_words, raw):
                self._hide_caption()
                return
            if raw != self._cap_raw or not self._cap_shown:
                self._cap_raw = raw
                self._layout_caption(raw)
                self._cap_view.setNeedsDisplay_(True)     # only when the words change: they don't move
            self._show_caption()
        except Exception as exc:  # noqa: BLE001 - the caption must never break the pill
            self._cap_broken = True
            log.warning("caption disabled after an error: %s", type(exc).__name__)
            try:
                self._hide_caption()
            except Exception:  # noqa: BLE001, S110 - already logged once above
                pass

    def _caption_origin(self, width: float, height: float = CAP_H) -> tuple[float, float]:
        """Beside the pill on its open side, centred on it, on whichever screen the pill is on."""
        return caption_origin(self._pos, self._origin[0], self._origin[1], width, height)

    def _layout_caption(self, raw: str, head: bool = False) -> None:
        from AppKit import NSMakeRect

        text = (caption_head if head else caption_tail)(raw, CAP_MAX_W - 2 * CAP_PAD_X, measure_text)
        w, h = caption_size(text, measure_text)
        self._cap_text = text
        self._cap_view.text = text
        x, y = self._caption_origin(w, h)
        if not self._cap_shown:
            y -= slide_sign(self._pos) * RISE      # it slides into place with the pill as it fades in
        self._cap_panel.setFrame_display_(NSMakeRect(x, y, w, h), False)

    def _show_caption(self) -> None:
        if self._cap_shown:
            return
        from AppKit import NSAnimationContext

        self._cap_shown = True
        self._cap_hide_at = None
        self._cap_panel.setAlphaValue_(0.0)
        self._cap_panel.orderFrontRegardless()
        size = self._cap_panel.frame().size
        NSAnimationContext.beginGrouping()
        NSAnimationContext.currentContext().setDuration_(FADE_S)
        self._cap_panel.animator().setAlphaValue_(1.0)
        self._cap_panel.animator().setFrameOrigin_(self._caption_origin(size.width, size.height))
        NSAnimationContext.endGrouping()

    def _hide_caption(self) -> None:
        """Fade it out (with the pill, or when listening ends); the window is ordered out once the
        fade is done."""
        if not self._cap_shown or self._cap_panel is None:
            return
        from AppKit import NSAnimationContext

        self._cap_shown = False
        self._cap_raw = ""
        self._cap_hide_at = time.monotonic() + FADE_S
        size = self._cap_panel.frame().size
        x, y = self._caption_origin(size.width, size.height)
        NSAnimationContext.beginGrouping()
        NSAnimationContext.currentContext().setDuration_(FADE_S)
        self._cap_panel.animator().setAlphaValue_(0.0)
        self._cap_panel.animator().setFrameOrigin_((x, y - slide_sign(self._pos) * RISE / 2))
        NSAnimationContext.endGrouping()

    def _order_out_caption(self) -> None:
        self._cap_hide_at = None
        if self._cap_panel is not None and not self._cap_shown:
            self._cap_panel.orderOut_(None)
