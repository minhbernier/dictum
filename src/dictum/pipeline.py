"""Worker thread: model preload (job 0) then transcribe → clean → paste. Paste-mode
dictations run one at a time and every released one lands, in order. Generation checks
keep live-mode fixes and voice rewrites off text that a newer dictation now owns.
A long paste-mode dictation is transcribed and cleaned in parts while the key is still
held (parts.py), so on release only its last sentence is left.

Speed on an 8 GB Mac: the model is fast once resident (~0.1–1s), but idle
minutes let the OS swap it out, and paging it back in cost 2–50s per
dictation. So the worker also (a) touches the model the moment recording
starts, paging it in while the user is still talking, and (b) keeps it
resident for keep_warm_minutes after each dictation."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import busy, control
from . import focus as focus_mod
from . import topics as topics_mod
from . import injector, live, normalize, rawmode, spoken
from . import generate as generate_mod
from . import redo as redo_mod
from . import rescue as rescue_mod
from . import spool as spool_mod
from . import parts as parts_mod
from .cleaner import Cleaner
from . import config as config_mod
from .config import Config
from .learn import spelled_right
from .maxclean import parse_terms
from .polish import (
    MAX_EDIT_KEYS,
    Edit,
    apply_edits,
    deleted_inserted,
    edit_keys,
    key_count,
    moved_offset,
    open_sentence_start,
    plan_edits,
    reopen_start,
    safe_to_delete,
    word_edit,
)
from .recorder import too_quiet, trim_silence
from .state import AppState, Phase
from .textrules import (
    ProjectFiles,
    Snippets,
    drop_ellipses,
    expand_snippets,
    press_enter_start,
    tag_files,
)
from .transcriber import Transcriber

log = logging.getLogger("dictum")


TIER_ORDER = ("regex", "claude", "max", "local", "rules")   # most telling first


def strongest_tier(tiers: list[str]) -> str:
    """One tier for a dictation cleaned in pieces: "regex" if any piece fell back to the rules
    for lack of a model, else the most capable model any piece used; "rules" = none needed one."""
    for tier in TIER_ORDER:
        if tier in tiers:
            return tier
    return tiers[-1] if tiers else "rules"


def setup_logging() -> None:
    path = config_mod.LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(path),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )


KEEP_WARM_INTERVAL_S = 30.0  # re-touch cadence inside the keep-warm window
KEEP_WARM_MAX_BACKOFF = 10   # a slow touch means the GPU is busy, not that the model was swapped
                             # out (measured 2026-11-20: 270 of 299 stalls fell on the two days
                             # another app kept the GPU busy), so touch less often: up to 5 min
HOT_S = 35.0                 # touched this recently → still resident, skip the prewarm
                             # (> the keep-warm cadence, so no redundant touches in the window)
_WARM = object()             # queue sentinel: page the model in, produce nothing
CHUNK_MIN_WORDS = 8          # fix a sentence while talking once it has this many words
CONTEXT_CHARS = 400          # text before the part being fixed, sent as read-only context
MAX_CHUNK_FAILS = 2          # while-talking fixes that may fail before they stop for the session
DRAIN_WAIT_S = 5.0           # release fix: the last words must be typed by then
RELEASE_WAIT_S = 2.5         # release fix waits this long for a sentence fix, then skips
LAG_SLACK = 200              # chars the app may still be behind our typing while talking
RETURN_KEYCODE = 36
RETURN_ORDER_WAIT_S = 1.0    # paste mode: how long the next queued dictation waits for a spoken Return


@dataclass(frozen=True)
class Job:
    audio: np.ndarray  # float32 mono 16k, snapshotted by value
    app_name: str
    gen: int
    released_at: float = field(default_factory=time.monotonic)
    focus_box: dict | None = None   # {"focus": Focus} once the key-down read finishes; may stay empty
    private: bool = False           # spoken into a password field: no cloud model, no history
    rec_id: int = 0                 # which recording this is: its crash-recovery file (spool.py)
    raw: bool = False               # Shift was held: paste exactly what was heard
    busy: int = 0                   # its token in busy.py: ended however the dictation ends


@dataclass(frozen=True)
class CommandJob(Job):
    """The audio is an instruction for the selected text, not text to type."""


@dataclass(frozen=True)
class RetryJob:
    """Run a saved recording through again; the result goes on the clipboard."""
    audio: np.ndarray
    busy: int = 0


@dataclass(frozen=True)
class RecoverJob:
    """A recording that was saved while it was made (spool.py), run through again after a crash
    or a failure; the result goes on the clipboard."""
    path: str
    busy: int = 0


class Pipeline:
    def __init__(self, transcriber: Transcriber, cleaner: Cleaner,
                 state: AppState, config: Config, recorder=None, typer=None,
                 user_input_at=lambda: 0.0, enter_hold=None,
                 user_input_kind=lambda: "", edit_reenables=lambda: 0) -> None:
        self.jobs_q: queue.Queue = queue.Queue()
        self._recovering: set[str] = set()      # recordings queued or being recovered (a second click is ignored)
        self._recovering_lock = threading.Lock()
        self.polish_q: queue.Queue = queue.Queue()   # after release: the rest of a dictation
        self.chunk_q: queue.Queue = queue.Queue()    # while talking: one finished sentence
        self.enter_hold = enter_hold  # EnterHold: holds a Return while polish is pending
        self.user_input_at = user_input_at  # monotonic time of the last real key/mouse press
        self.user_input_kind = user_input_kind  # what that press was ("key:36", "mouse", ...)
        self.edit_reenables = edit_reenables    # hotkey-tap timeouts during our own edits
        self.transcriber = transcriber
        self.cleaner = cleaner
        self.state = state
        self.config = config
        self.recorder = recorder
        self.typer = typer
        self._thread: threading.Thread | None = None
        self._warm_pending = threading.Event()
        # Worker-thread writes; the controller only reads _last_touch (float
        # assignment is atomic, and a stale read just means one extra touch).
        self._last_touch = 0.0           # monotonic time the model last ran
        self._last_use: float | None = None  # last real dictation; None = none yet
        self._slow_touches = 0           # keep-warm touches in a row that took over 0.5 s
        self.capture_focus = None        # focus.capture in the app; None = no screen context
        self.snippets = Snippets()
        self.project_files = ProjectFiles()
        self.history = None              # history.History in the app
        self.spool = None                # spool.Spool in the app: where crash recovery files live
        self.micwatch = None             # micquality.MicWatch in the app: mic-quality notices
        self.edit_watcher = None         # learn.EditWatcher in the app
        self._focus_box: dict | None = None   # the newest paste-mode key-down's focus read
        self._paste_session: parts_mod.PasteSession | None = None   # the recording in progress
        self._paste_hidden: bool = False      # secure input active at paste key-down (even without PasteSession)

    def submit(self, audio: np.ndarray, app_name: str, gen: int) -> None:
        """Controller thread, key released. With a paste session running, it takes the job (it
        is already on the queue, in order); otherwise the job is queued now."""
        box, self._focus_box = self._focus_box, None    # one key-down's read serves one dictation
        session, self._paste_session = self._paste_session, None
        paste_hidden, self._paste_hidden = getattr(self, "_paste_hidden", False), False
        # In a password field at key-down or release: private, even if focus moved on before
        # release (non-parts paste mode) or before the worker picked up the job.
        private = injector.secure_input_active() or paste_hidden or (session is not None and session.hidden)
        if session is not None:
            session.hidden = private
        rec_id = getattr(self.recorder, "rec_id", 0)
        rec_id = rec_id if isinstance(rec_id, int) else 0
        if private:
            self._spool("drop_spool", rec_id)    # audio from a password field is never kept
        token, self.state.busy_token = getattr(self.state, "busy_token", 0), 0   # this job ends it
        busy.release(token)
        job = Job(audio=audio, app_name=app_name, gen=gen, focus_box=box, private=private, rec_id=rec_id,
                  raw=bool(getattr(self.state, "raw", False)), busy=token)
        if session is None or not session.finish(job):
            self.jobs_q.put(job)

    def _in_parts(self) -> bool:
        """A paste session runs while the key is held: there is a recorder that can say which
        recording is live, a speech model with word timings, and something to do (clean in parts,
        or show the words)."""
        recorder, cfg = getattr(self, "recorder", None), self.config
        return (recorder is not None and hasattr(recorder, "recording")
                and hasattr(getattr(self, "transcriber", None), "transcribe_words")
                and getattr(cfg, "injection_method", "paste") != "live"
                and ((getattr(cfg, "paste_in_parts", False) and getattr(cfg, "cleanup_enabled", True))
                     or (getattr(cfg, "overlay_words", False) and getattr(cfg, "overlay", False))))

    def heard(self) -> str:
        """Main thread: the words heard so far in the recording in progress, for the pill."""
        session = self._paste_session
        if session is None or session.closed or not self.config.overlay_words:
            return ""
        recording = getattr(self.recorder, "recording", None)
        if recording is not None and not recording(session.rec_id):
            return ""     # released or cancelled: those words belong to a recording that is over
        return session.preview()

    def begin_paste(self) -> None:
        """Controller thread, as a paste-mode recording starts: warm the model, and read the
        focused app in the background so its style, screen words and project files are ready
        by the time the key is released. Never waits for the read."""
        self.prewarm()
        backends = (getattr(self.cleaner, "max", None), getattr(self.cleaner, "local", None))
        for backend in backends if control.can_ask_model(self.config) else ():
            freshen = getattr(backend, "freshen", None)
            if freshen is not None:
                freshen()   # a model given back, or a Claude session closed, returns while the user talks
        box: dict = {}
        self._focus_box = box
        if self.capture_focus is not None:
            threading.Thread(target=self._read_focus_into, args=(box,),
                             name="dictum-focus", daemon=True).start()
        hidden = injector.secure_input_active()
        self._paste_hidden = hidden
        self._paste_session = None
        if self._in_parts() and self.state.ready:
            session = parts_mod.PasteSession(
                self.recorder.rec_id, time.monotonic(), injector.frontmost_app(), box,
                split=(self.config.paste_in_parts and self.config.cleanup_enabled
                       and not getattr(self.state, "raw", False)))   # raw from the start: no model, local or cloud
            session.hidden = hidden    # a password field from the start
            self._paste_session = session
            self.jobs_q.put(session)

    def _read_focus_into(self, box: dict) -> None:
        try:
            found = self.capture_focus(read_screen=self.config.read_screen)
            if self.config.tag_files and found.project is not None:
                self.project_files.index(found.project)
            box["focus"] = found
        except Exception:
            log.exception("focus read failed")

    @staticmethod
    def _background(fn, *args) -> None:
        threading.Thread(target=fn, args=args, daemon=True).start()

    def submit_command(self, audio: np.ndarray, app_name: str, gen: int) -> None:
        self.jobs_q.put(CommandJob(audio=audio, app_name=app_name, gen=gen))

    def retry(self, audio: np.ndarray) -> None:
        self.jobs_q.put(RetryJob(audio=audio, busy=busy.begin(released=True)))

    def recover(self, path: str) -> bool:
        """Queue a recovery. False when that recording is already queued or being recovered."""
        with self._recovering_lock:
            if path in self._recovering:
                return False
            self._recovering.add(path)
        self.jobs_q.put(RecoverJob(path=path, busy=busy.begin(released=True)))
        return True

    def redo_last(self, style: str) -> None:
        """Menu: the last dictation again in another style (redo.py), on its own thread."""
        self._background(redo_mod.run, self, style)

    def _spool(self, action: str, rec_id: int):
        """Tell the recorder what became of a recording's crash-recovery file. Never raises."""
        fn = getattr(self.recorder, action, None)
        if not rec_id or fn is None:
            return None
        try:
            return fn(rec_id)
        except Exception:  # noqa: BLE001 - insurance, not part of the dictation
            log.debug("spool %s failed", action, exc_info=True)
            return None

    def live_enabled(self) -> bool:
        return (self.config.injection_method == "live" and self.typer is not None
                and self.recorder is not None and hasattr(self.transcriber, "transcribe_words"))

    # The Controller's `live` hook is this object itself: enabled() / begin().
    enabled = live_enabled

    def begin_live(self, gen: int, rec_id: int, pressed_at: float) -> live.LiveSession:
        if self.enter_hold is not None:
            self.enter_hold.finish(reason="new_dictation")  # a newer dictation owns the Return now
        for backend in ((getattr(self.cleaner, "max", None), getattr(self.cleaner, "local", None))
                        if control.can_ask_model(self.config) else ()):
            freshen = getattr(backend, "freshen", None)
            if freshen is not None:
                freshen()  # a backend dead after sleep comes back while the user speaks
        session = live.LiveSession(gen, rec_id, pressed_at, injector.frontmost_app())
        session.hidden = injector.secure_input_active()    # a password field from the start
        if control.resolve(session.app_name, None, self.config).block:
            # The user's [apps] block: nothing is typed here, and the text goes to the clipboard
            # when the dictation ends (see _dictation_over). Set before any word can reach the typer.
            session.diverted = "blocked"
        if self.capture_focus is not None:
            threading.Thread(target=self._read_focus, args=(session,),
                             name="dictum-focus", daemon=True).start()
        self.jobs_q.put(session)
        return session

    def _read_focus(self, session: live.LiveSession) -> None:
        try:
            found = self.capture_focus(read_screen=self.config.read_screen)
            if self.config.tag_files and found.project is not None:
                self.project_files.index(found.project)   # cached for the fixes to come
            session.focus = found
        except Exception:
            log.exception("focus read failed")

    begin = begin_live

    def _can_polish(self) -> bool:
        return ((getattr(self.cleaner, "max", None) is not None
                 or getattr(self.cleaner, "local", None) is not None)
                and self.config.cleanup_enabled and self.config.live_polish)

    def on_release(self, session: live.LiveSession) -> None:
        """Controller thread, fn just released: if a polish is likely, start holding Return."""
        if (self.enter_hold is not None and self._can_polish() and self.config.polish_on_release
                and not session.raw):
            self.enter_hold.open(session.gen, replay=lambda keycode: self.typer.post_key_queued(
                keycode, guard=lambda: self._return_target_valid(session)))

    def _return_target_valid(self, session: live.LiveSession) -> bool:
        # This runs on the typer thread immediately before posting, including after
        # the cap expires. sent_early_gen blocks edits, not the user's held Return.
        return (session.gen == self.state.generation() and not session.cancelled
                and not session.diverted
                and self.user_input_at() <= (session.first_char_at or session.pressed_at)
                and injector.frontmost_app() == session.app_name
                and not injector.secure_input_active())

    def _live_final(self, session: live.LiveSession) -> None:
        """Worker thread, every word fed (some maybe still being typed): start the release
        fix now so the cleaner's reply overlaps the typing; it applies once typing ends."""
        typed = "".join(session.full_text)
        if injector.secure_input_active():
            session.hidden = True
        if self._private(session):    # a password field: no fix, no model, whatever the typer has done yet
            return
        said_enter = (self._wants_press_enter(typed) and not session.cancelled and not session.raw
                      and not session.too_quiet and not session.diverted)
        ruled = (not session.cancelled and not session.too_quiet and not session.diverted
                 and session.gen == self.state.generation()
                 and self._apply_rules(session, typed) != typed)
        if said_enter or ruled or (self.config.polish_on_release
                                   and self._should_polish(session, typed, typed_yet=False)):
            session.release_queued = True
            # Counted before the phase drops to IDLE so the on-screen pill never flickers off.
            self.state.polish_started()
            self.polish_q.put(session)

    def _live_done(self, session: live.LiveSession) -> None:
        """Typer's on_session_end: the session has fully drained, so the user's wait is over."""
        if getattr(session, "failed", False):
            saved = bool(self._spool("spool_keep", session.rec_id))   # the rest was never typed
            injector.notify("dictum", "Live typing failed. Your recording is saved: use Recover Last "
                            "Recording in the menu." if saved else "Live typing failed — see log")
        else:
            self._spool("spool_done", session.rec_id)
        polish = session.release_queued
        if session.gen == self.state.generation() and self.state.phase == Phase.PROCESSING:
            self.state.phase = Phase.IDLE
        if not polish:
            self._background(self._dictation_over, session)
        if polish:
            pass  # _polish(final) was waiting on session.drained and now applies its edits
        elif self.enter_hold is not None:
            hold = self.enter_hold

            def finish_after_sentence_fix() -> None:
                session.chunk_idle.wait(RELEASE_WAIT_S)
                hold.finish(session.gen, reason="no_polish")

            if session.chunk_idle.is_set():
                hold.finish(session.gen, reason="no_polish")
            else:   # this is the typer thread: never block it, the fix needs it
                threading.Thread(target=finish_after_sentence_fix, daemon=True).start()
        if session.cancelled:
            log.info("live cancelled gen=%d chars=%d", session.gen, session.chars)
            return
        if session.too_quiet:
            log.info("drop too-quiet audio (%.2fs)", session.audio_s)
            return
        first = session.first_char_at - session.pressed_at if session.first_char_at else 0.0
        # release -> last typed char; 0 when typing ended before release (a divert)
        total = (max(0.0, session.last_char_at - session.released_at)
                 if session.last_char_at and session.released_at else 0.0)
        lags = sorted(session.commit_lags)
        p50 = lags[len(lags) // 2] if lags else 0.0
        # pass_p50/pass_max split machine lag from algorithm lag: on an idle
        # machine a pass is ~0.2 s and the algorithm alone gives ~0.65 s lag.
        ps = sorted(session.pass_s)
        pass_p50 = ps[len(ps) // 2] if ps else 0.0
        pass_max = ps[-1] if ps else 0.0
        private = bool(session.hidden or session.diverted in ("secure", "blocked"))
        log.info(
            "live app=%s gen=%d audio=%.1fs passes=%d first_word=%.2fs commit_lag_p50=%.2fs "
            "pass_p50=%.2fs pass_max=%.2fs final_pass=%.2fs total=%.2fs chars=%d words=%d diverted=%s",
            session.app_name, session.gen, session.audio_s, session.passes, first, p50,
            pass_p50, pass_max, session.final_pass_s, total,
            0 if private else session.chars,
            # a count only, never the text; a blocked or password-field dictation keeps even that
            0 if private else len("".join(session.full_text).split()),
            f"{session.diverted}:{session.diverted_to}" if session.diverted_to else session.diverted,
        )

    def _private(self, session: live.LiveSession) -> bool:
        """True for a dictation made in a password field, or diverted from one. Only the typer
        sets `diverted`, and it may not have run yet when the key is released, so the session's
        own flag and the live secure-input state decide too."""
        return bool(session.diverted or session.hidden or injector.secure_input_active())

    def _should_polish(self, session: live.LiveSession, typed: str, *, typed_yet: bool = True) -> bool:
        """typed_yet=False: asked at the final pass, before the typer has caught up."""
        return (
            self._can_polish() and not session.raw
            and not session.cancelled and not session.too_quiet and not self._private(session)
            and (session.chars == len(typed) or not typed_yet) and len(typed.split()) >= 3
            and session.gen == self.state.generation()
        )

    def _wants_press_enter(self, text: str) -> bool:
        return self.config.press_enter and press_enter_start(text) is not None

    def _apply_rules(self, session: live.LiveSession, text: str) -> str:
        return text if session.raw else self._rules(text, session.focus)

    def _snippets_as_formatted(self, app_name: str) -> dict[str, str] | None:
        """The snippets, plus each phrase as the [format] rules write it ("twenty percent discount
        code" as "20% discount code"): by the time snippets run, the dictation has been formatted
        too, so a phrase spoken in words would otherwise stop matching once a rule is on."""
        snippets = self.snippets.get()
        if not snippets:
            return None
        rules = self.config.format_rules()
        out = dict(snippets)
        for phrase, value in snippets.items():
            try:
                said = spoken.technical(spoken.finish(spoken.pre(phrase, rules), rules, app_name), rules, app_name)
            except Exception:  # noqa: BLE001 - a rule failing on a phrase must not stop the paste
                continue
            if said != phrase:
                out.setdefault(said, value)
            try:        # "five pm" has no cue word on its own, but "at five pm" is written "at 5 p.m."
                cued = spoken.technical(spoken.finish(spoken.pre("at " + phrase, rules), rules, app_name),
                                        rules, app_name)
            except Exception:  # noqa: BLE001
                continue
            if cued.startswith("at ") and cued[3:] not in (phrase, said):
                out.setdefault(cued[3:], value)
        return out if len(out) > len(snippets) else None

    def _rules(self, text: str, found, snippets: dict[str, str] | None = None) -> str:
        """Exact swaps no model decides: the user's snippets (`snippets`: with their formatted
        phrases too, paste mode only), and project files as @path."""
        text = expand_snippets(text, snippets if snippets is not None else self.snippets.get())
        if self.config.tag_files and found is not None and found.project is not None:
            text = tag_files(text, self.project_files.index(found.project))
        return text

    def _untouched(self, session: live.LiveSession) -> bool:
        """No new dictation, and no user key/mouse press since typing began. A press before the
        first typed char can't have touched any of it: 2026-11-01 a click into the box 0.3 s
        after pressing fn cost a whole message its fixes. A click elsewhere still shows up as
        the app or the text not matching, before anything is edited."""
        typing_began = session.first_char_at
        return (session.gen == self.state.generation()
                and (typing_began is None or self.user_input_at() <= typing_began)
                and not (self.enter_hold is not None and self.enter_hold.sent_early_gen == session.gen))

    def _touch_desc(self, session: live.LiveSession) -> str:
        """Why _untouched() is False, for the polish log: which input, and when relative to
        fn release (negative = while still dictating)."""
        if session.gen != self.state.generation():
            return "new_dictation"
        if self.enter_hold is not None and self.enter_hold.sent_early_gen == session.gen:
            return "hold_cap"
        at = self.user_input_at()
        ref = session.released_at or session.pressed_at
        return f"{self.user_input_kind() or 'input'}@{at - ref:+.2f}s"

    # ---- polish: the cleaner fixes the typed text in place
    #
    # While fn is held, once the typer has caught up and CHUNK_MIN_WORDS+ words sit before
    # the start of the sentence being spoken, the cleaner gets everything since the last fix
    # (that open sentence included, so a pause period before it can still be joined away)
    # and only the edits before the open sentence are applied. After release only the rest
    # is left, so the release fix is one short call.

    def _chunk_ready(self, session: live.LiveSession) -> int | None:
        """Where a while-talking fix would stop (screen offset), or None if not now."""
        if not (self.config.polish_while_talking and self._can_polish()) or session.raw:
            return None
        if (session.finished.is_set() or session.cancelled or self._private(session)
                or session.polish_dead or not session.chunk_idle.is_set()
                or session.gen != self.state.generation() or not self._untouched(session)):
            return None
        if session.chunk_fails >= MAX_CHUNK_FAILS:
            return None
        start = session.polished_upto
        cut = open_sentence_start(session.screen[start:])
        if cut is None or len(session.screen[start:start + cut].split()) < CHUNK_MIN_WORDS:
            return None
        if start + cut <= session.chunk_failed_cut:   # same text that just failed: wait
            return None
        return start + cut

    def _typer_idle(self, session: live.LiveSession) -> None:
        """Typer thread, caught up with every committed word: maybe fix sentences now."""
        cut = self._chunk_ready(session)
        if cut is not None:
            session.chunk_idle.clear()
            session.chunk_end = cut
            self.chunk_q.put(session)

    def _chunk_loop(self) -> None:
        while True:
            session = self.chunk_q.get()
            try:
                self._polish(session, final=False)
            except Exception:
                log.exception("chunk polish failed")
            finally:
                session.chunk_end = None
                session.chunk_idle.set()

    def _polish_loop(self) -> None:
        while True:
            session = self.polish_q.get()
            try:
                self._polish(session, final=True)
                self._press_enter(session)
            except Exception:
                log.exception("polish failed")
            finally:
                self.state.polish_finished()
                if self.enter_hold is not None:
                    self.enter_hold.finish(session.gen)  # replay the held Return, any result
                self._background(self._dictation_over, session)

    def _dictation_over(self, session: live.LiveSession) -> None:
        """The text is final: keep it in history, and watch for the user correcting it."""
        busy.end(session.busy)
        if session.cancelled or session.too_quiet:
            return
        if session.diverted == "blocked":      # the user's [apps] block, in live mode (even in a password field)
            text = " ".join("".join(session.full_text).split())
            if text:
                injector.copy_with_expiry(text)
                injector.notify("dictum", "Blocked in this app by your settings — text on your "
                                          "clipboard for 30s (⌘V)")
            return                 # a blocked app's dictation is not kept either
        if session.diverted == "secure" or session.hidden:
            return                 # never keep what was said into a password field
        try:
            if self.history is not None:
                self.history.add(session.app_name, "".join(session.full_text), session.screen,
                                 session.final_audio)
            if (self.edit_watcher is not None and session.screen.strip() and not session.diverted
                    and press_enter_start("".join(session.full_text)) is None):   # already sent
                self.edit_watcher.start(session.screen, session.app_name, session.gen)
        except Exception:
            log.exception("after-dictation hook failed")

    def _press_enter(self, session: live.LiveSession) -> None:
        """The dictation ended with spoken "press enter": take those words back out and send.
        Same checks as a fix, because this one presses Return on the user's behalf."""
        if not self.config.press_enter or session.raw or not session.drained.wait(DRAIN_WAIT_S):
            return
        screen = session.screen
        tail = press_enter_start(screen)
        if tail is None:
            return
        result = "touched"
        try:
            if session.diverted or session.polish_dead or session.cancelled:
                result = "skipped"
                return
            if not self._untouched(session):
                return
            front = injector.frontmost_app()
            if front != session.app_name and "unknown" not in (front, session.app_name):
                result = "focus_changed"
                return
            before = injector.text_before_caret()
            if before is None:
                if session.app_name not in self.config.polish_unverified_apps:
                    result = "unverifiable"
                    return
            elif not before.endswith(screen):
                result = "screen_mismatch"
                return
            done = threading.Event()
            box: list[str] = []

            def finished(r: str) -> None:
                box.append(r)
                done.set()

            self.typer.replace(
                session, [Edit(tail, len(screen), "")], region_start=tail, region=screen[tail:],
                snap_len=len(screen), from_end=True, on_done=finished,
                abort=lambda: None if self._untouched(session) else self._touch_desc(session))
            done.wait(15.0)
            result = box[0] if box else "timeout"
            if result != "ok":
                session.polish_dead = True
                return
            # A Return the user pressed meanwhile is already held, and finish() replays it.
            if self.enter_hold is None or not self.enter_hold.holding(session.gen):
                self.typer.post_key_queued(RETURN_KEYCODE,
                                           guard=lambda: self._return_target_valid(session))
        finally:
            log.info("polish press_enter app=%s gen=%d result=%s", session.app_name, session.gen, result)

    def _polish(self, session: live.LiveSession, final: bool) -> None:
        """Ask the cleaner about screen[start:end] (with the text before it as context),
        then fix only the characters that changed, in place."""
        result, n_del, n_ins, llm_s = "touched", 0, 0, 0.0
        n_edits = n_keys = 0
        apply_s = drain_s = 0.0
        tap_off0 = self.edit_reenables()
        kind = "release" if final else "sentence"
        busy = False
        if final:
            # a sentence fix still running lands first; then this one takes the rest
            busy = not session.chunk_idle.wait(RELEASE_WAIT_S)
        # The release fix starts at the final pass: its text is everything fed, typed or not
        snap = session.planned if final else session.screen
        start = min(session.polished_upto, len(snap))
        reopened = reopen_start(snap, start)    # "...on Tuesday. Actually, Wednesday."
        if reopened < start:
            log.info("polish %s gen=%d reopen=%d->%d", kind, session.gen, start, reopened)
            start = reopened
        end = len(snap)
        if final and self.config.press_enter:    # the command isn't text: leave it out of the fix
            tail = press_enter_start(snap)
            if tail is not None:
                end = max(tail, start)
        # while talking, only edits before the open sentence (screen offset `cut`) apply
        cut = end if final else min(session.chunk_end or end, end)
        try:
            if session.polish_dead:
                result = "dead"
                return
            if self._private(session):           # checked again here: nothing reaches a model from a password field
                result = "private"
                return
            if busy:                             # overlapping it would edit the same words twice
                result = "sentence_busy"
                return
            region = snap[start:end]
            body = region.lstrip()
            lead = region[:len(region) - len(body)]
            short = len(body.split()) < (1 if start else 3)     # too short to send to a model
            rule = control.resolve(session.app_name, session.focus, self.config, heard=session.raw)
            short = short or not control.asks_model(rule.level)     # raw and heard: never a model
            if short and self._apply_rules(session, body) == body:
                result = "short"
                return
            if not self._untouched(session):  # stale already: don't send it anywhere
                return
            ctx = snap[max(0, start - CONTEXT_CHARS):start]
            if start > CONTEXT_CHARS:
                ctx = ctx.partition(" ")[2]          # start the context on a whole word
            found = session.focus
            if found is not None and found.before and len(ctx) < CONTEXT_CHARS:
                # what was in the field before this dictation began, where it can be read
                ctx = found.before[-(CONTEXT_CHARS - len(ctx)):] + " " + ctx
            hints = control.hints(found, body, self.config.styles(), rule)
            t0 = time.monotonic()
            cleaned = None if short else self.cleaner.polish(
                body, ctx.strip(), **({"hints": hints} if hints else {}))
            llm_s = time.monotonic() - t0
            if session.raw:                      # Shift went down while the model was working:
                result = "as_heard"              # this dictation stays exactly as heard
                return
            fixed = None
            if cleaned is not None:
                cleaned = drop_ellipses(cleaned)
                fixed = word_edit(body, cleaned, punctuation=self.config.polish_punctuation)
            ruled = normalize.terminal_safe(self._apply_rules(session, body if fixed is None else fixed), session.app_name)
            if fixed is None and ruled == body:   # no fix, and no snippet or file name either
                result = "no_reply" if cleaned is None else "rewrite_rejected"
                return
            fixed = ruled
            at = start + len(lead)               # diff only the part being fixed
            edits = [Edit(e.start + at, e.end + at, e.insert) for e in plan_edits(body, fixed)
                     if final or e.start + at < cut]
            if not edits:
                result = "unchanged"
                if not final:
                    session.polished_upto = cut
                return
            if final:
                waited = time.monotonic()
                if not session.drained.wait(DRAIN_WAIT_S):
                    result = "typing_slow"
                    return
                drain_s = time.monotonic() - waited
                if (session.diverted or session.screen != snap
                        or session.chars != len("".join(session.full_text))):
                    result = "screen_changed"   # typing stopped short or diverted
                    return
            target = apply_edits(snap, edits)
            n_edits, n_keys = len(edits), key_count(edit_keys(snap, edits))
            n_del, n_ins = deleted_inserted(edits)
            if n_keys > MAX_EDIT_KEYS:
                result = "too_long"
                return
            # the caret walks over snap[first:] and, coming back, the new text there
            first = edits[0].start
            if not (safe_to_delete(snap[first:]) and safe_to_delete(target[first:])):
                result = "emoji_span"
                return
            if not self._untouched(session):
                result = "touched"
                return
            front = injector.frontmost_app()
            if front != session.app_name and "unknown" not in (front, session.app_name):
                result = "focus_changed"
                return
            # The screen must still end with exactly what we typed, or the edits would land
            # on the user's own text (dropped keys, "--" -> em dash, text replacements).
            before = injector.text_before_caret()
            now = session.screen
            if before is None:
                if session.app_name not in self.config.polish_unverified_apps:
                    result = "unverifiable"
                    return
            elif final and not (before.endswith(now) and now.startswith(snap[:end])):
                result = "screen_mismatch"
                return
            elif not final and (not now.startswith(snap[:cut]) or before.find(
                    snap[start:cut], max(0, len(before) - (len(now) - start) - LAG_SLACK)) < 0):
                result = "screen_mismatch"   # typing is still landing, so no endswith here
                return
            done = threading.Event()
            box: list[str] = []

            def finished(r: str) -> None:
                box.append(r)
                done.set()

            t_apply = time.monotonic()
            region_start = edits[0].start
            self.typer.replace(
                session, edits, region_start=region_start,
                region=snap[region_start:edits[-1].end], snap_len=len(snap), from_end=final,
                on_done=finished,
                abort=lambda: None if self._untouched(session) else self._touch_desc(session))
            done.wait(15.0)
            apply_s = time.monotonic() - t_apply
            result = box[0] if box else "timeout"
            if result == "ok" and not final:
                session.polished_upto = moved_offset(cut, edits)
            if result in ("partial", "error", "timeout", "screen_changed"):
                session.polish_dead = True
            if result in ("error", "timeout") and final:
                injector.copy_only(target)
                injector.notify("dictum", "Correction interrupted — fixed text is on your clipboard")
        finally:
            if not final and result not in ("ok", "unchanged"):
                session.chunk_fails += 1
                session.chunk_failed_cut = cut
            touch = (f" touch={self._touch_desc(session)}"
                     if result in ("touched", "partial", "aborted") else "")
            tap_off = self.edit_reenables() - tap_off0
            # release: fn up -> fix done, the wait the user feels before Return goes through
            since = (f" drain_wait={drain_s:.2f}s since_release={time.monotonic() - session.released_at:.2f}s"
                     if final and session.released_at is not None else "")
            log.info("polish %s app=%s gen=%d tier=%s llm=%.2fs result=%s edits=%d keys=%d apply=%dms "
                     "del=%d ins=%d%s%s%s", kind, session.app_name, session.gen,
                     getattr(self.cleaner, "last_polish_tier", "") or "-", llm_s, result,
                     n_edits, n_keys, apply_s * 1000, n_del, n_ins, since, touch,
                     f" tap_off={tap_off}" if tap_off else "")

    def _run_live(self, session: live.LiveSession) -> None:
        self.state.worker_busy = True
        try:
            live.run_session(session, recorder=self.recorder, transcriber=self.transcriber,
                             typer=self.typer, on_pass=self._mark_touch, on_final=self._live_final)
        except Exception:
            log.exception("live session failed")  # run_session already ended the typer
            self._spool("spool_keep", session.rec_id)    # the words may not all have been typed
        finally:
            self.state.worker_busy = False
            self._last_use = time.monotonic()

    def _mark_touch(self) -> None:
        self._last_touch = time.monotonic()

    def prewarm(self) -> None:
        """Controller thread, as recording starts. Queues a touch so a swapped-out
        model pages back in while the user is still talking; the transcribe that
        follows the release then runs warm."""
        # worker_busy: a dictation is using the model right now, so it's resident.
        if not self.state.ready or self._warm_pending.is_set() or self.state.worker_busy:
            return
        if time.monotonic() - self._last_touch < HOT_S:
            return
        self._warm_pending.set()
        self.jobs_q.put(_WARM)

    def _next_timeout(self, now: float) -> float | None:
        """How long the worker may block on the queue. None = until the next job
        (keep-warm off, or the window since the last dictation has passed)."""
        window = self.config.keep_warm_minutes * 60
        if window <= 0 or self._last_use is None or now - self._last_use >= window:
            return None
        interval = KEEP_WARM_INTERVAL_S * min(2 ** self._slow_touches, KEEP_WARM_MAX_BACKOFF)
        return max(0.0, self._last_touch + interval - now)

    def _touch(self, reason: str) -> None:
        t0 = time.monotonic()
        try:
            self.transcriber.touch()
        except Exception:
            log.exception("%s touch failed", reason)
        finally:
            # Always advance, or a failing touch would spin the keep-warm loop.
            self._last_touch = time.monotonic()
        dt = self._last_touch - t0
        if reason == "keep-warm":
            self._slow_touches = self._slow_touches + 1 if dt > 0.5 else 0
        if dt > 0.5:  # swapped out or a busy GPU; this is the wait the user skipped
            log.info("%s: model paged back in (%.2fs)", reason, dt)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="dictum-worker", daemon=True)
        self._thread.start()
        threading.Thread(target=self._polish_loop, name="dictum-polish", daemon=True).start()
        threading.Thread(target=self._chunk_loop, name="dictum-polish-sentence", daemon=True).start()
        if self.typer is not None:
            self.typer.on_idle = self._typer_idle

    def _stale(self, job: Job) -> bool:
        return job.gen != self.state.generation()

    def _run(self) -> None:
        # Job 0: load + warm up the model before any dictation is accepted.
        t0 = time.monotonic()
        try:
            self.transcriber.load()
            self._last_touch = time.monotonic()
            # Load opens the keep-warm window too, or an unused dictum gets
            # swapped out and the first press pays a multi-second page-in.
            self._last_use = self._last_touch
            self.state.ready = True
            log.info("model ready in %.1fs", time.monotonic() - t0)
        except Exception:
            log.exception("model load failed")
            self.state.status_text = "model load FAILED — see log"
            injector.notify("dictum", "Model load failed — see log")
            return
        while True:
            try:
                job = self.jobs_q.get(timeout=self._next_timeout(time.monotonic()))
            except queue.Empty:
                try:
                    self._touch("keep-warm")
                except Exception:  # noqa: BLE001
                    log.exception("keep-warm failed")
                continue
            if job is None:
                return
            try:
                self._handle(job)
            except Exception:  # noqa: BLE001 - the worker must outlive any one job
                # Without this one error ended the thread: every later dictation queued forever,
                # with no notice, until a restart.
                log.exception("job failed in the worker")
                self._after_failed_job(job)
                try:
                    injector.notify("dictum", "That dictation hit an error — see the log. "
                                              "Retry Last Recording can try it again.")
                except Exception:  # noqa: BLE001
                    pass

    def _after_failed_job(self, job: object) -> None:
        """What a job that raised was holding, given back: its busy token (or the window's
        settings restart waits out the 30 min stale drop), its parts session, the menu's
        PROCESSING phase. Each step is best-effort: this runs because something already broke."""
        self.state.worker_busy = False
        for step in (lambda: busy.end(getattr(job, "busy", 0) or 0),
                     lambda: getattr(job, "close", lambda: None)(),
                     lambda: getattr(job, "cancel", lambda: None)() if isinstance(job, live.LiveSession) else None):
            try:
                step()
            except Exception:  # noqa: BLE001
                log.exception("cleaning up after the failed job")
        if self.state.phase == Phase.PROCESSING:
            self.state.phase = Phase.IDLE

    def _handle(self, job: Job | object) -> None:
        if job is _WARM:
            try:
                self._touch("prewarm")
            finally:
                # Cleared only after the touch, so presses during it don't queue more.
                self._warm_pending.clear()
            return
        if isinstance(job, live.LiveSession):
            # No phase reset here: the typer's end callback owns it in live mode.
            self._run_live(job)
            return
        if isinstance(job, RetryJob):
            self._retry(job)
            return
        if isinstance(job, RecoverJob):
            self._recover(job)
            return
        session = None
        if isinstance(job, parts_mod.PasteSession):
            session = job
            job = self._run_paste(session)
            if job is None:
                return              # cancelled: the controller ended its token
        self.state.worker_busy = True
        try:
            if isinstance(job, CommandJob):
                self._rewrite_selection(job)
            else:
                self._process(job, session)
            self._spool("spool_done", job.rec_id)       # the text landed, or there was nothing to type
        except Exception:
            log.exception("job failed")
            if not (isinstance(job, Job) and self._stale(job)):   # a newer dictation's status wins
                self.state.status_text = "error — see log"
            if job.private:
                self._spool("spool_done", job.rec_id)           # a password field: never kept
                saved = False
            else:
                saved = bool(self._spool("spool_keep", job.rec_id))
            injector.notify("dictum", "Dictation failed. Your recording is saved: use Recover Last "
                            "Recording in the menu." if saved else "Dictation failed — see log")
        finally:
            if session is not None:
                session.close()
            self.state.worker_busy = False
            self._last_use = time.monotonic()
            busy.end(job.busy)      # pasted, dropped, empty, too short, as heard, copied or failed
            # Only reset if THIS job is still the current one — a superseded
            # job must not clear the PROCESSING set by a newer dictation.
            if job.gen == self.state.generation() and self.state.phase == Phase.PROCESSING:
                self.state.phase = Phase.IDLE

    def _run_paste(self, session: parts_mod.PasteSession) -> Job | None:
        """Worker thread, while the key is held: the passes that cut finished sentences off
        and clean them. Returns the released dictation, or None if it was cancelled."""
        self.state.worker_busy = True
        try:
            parts_mod.run(
                session, recorder=self.recorder, transcriber=self.transcriber,
                on_pass=self._mark_touch, hidden=injector.secure_input_active,
                raw=lambda: bool(getattr(self.state, "raw", False)),
                clean=lambda raw, before: (raw, "rules") if getattr(self.state, "raw", False) else self._clean_text(
                    raw, session.app_name, self._focus_for(session.focus_box, session.app_name), before,
                    private=session.hidden, gate=False))
        finally:
            self.state.worker_busy = False
        if session.job is None:
            session.close()
            log.info("paste session cancelled passes=%d parts=%d", session.passes, len(session.parts))
        return session.job

    @staticmethod
    def _focus_for(box: dict | None, app_name: str):
        """Whatever the key-down's focus read has by now, unless it was read in another app
        (pressed in one, released in another: that app's text and files don't apply)."""
        found = (box or {}).get("focus")
        if found is not None and found.app != app_name and "unknown" not in (found.app, app_name) and found.app:
            return None
        return found

    def _clean_text(self, raw: str, app_name: str, found, before: str = "", *, private: bool = False,
                    gate: bool = True, rule: control.AppRule | None = None) -> tuple[str, str]:
        """(cleaned text, which tier did it) for one stretch of speech. Rules first: fillers,
        stutters, the formatting rules that read spoken words ([format], spoken.pre) and
        dictionary names cost milliseconds and can't invent a word. Then a model only when
        something is left for one to fix, and only at a level that asks one. before = what was
        said just before it. private = it was spoken into a password field: no cloud model.
        gate=False: always ask the model, for a piece of a longer dictation (the short-dictation
        shortcut judges a whole dictation, and the model would have read this piece as part of
        one). rule = the level and style _process decided for the dictation; a piece cleaned
        while the key is held asks control.resolve itself."""
        extra = {}
        # What live mode already had: the app's style, words on screen that sound like what
        # was said, and the text before the cursor.
        if rule is None:
            rule = control.resolve(app_name, found, self.config)
        hints = control.hints(found, raw, self.config.styles(), rule)
        if hints:
            extra["hints"] = hints
        context = " ".join(x for x in (found.before if found is not None else "", before) if x)
        if context:
            extra["context"] = context[-CONTEXT_CHARS:]
        terms = parse_terms(self.config.dictionary_terms())
        gate_terms = terms
        tidied = normalize.tidy(raw, terms, spelled_right, self.config.format_rules())
        if self.config.drop_empty and control.is_filler_only(tidied):
            self.cleaner.last_tier = "rules"    # only fillers: nothing to paste (see _process)
            return "", "rules"
        if (getattr(self.config, "rescue_names", False) and gate and not private and found is not None
                and getattr(found, "name_words", ()) and len(raw.split()) <= rescue_mod.RESCUE_MAX_WORDS
                and not injector.secure_input_active()):
            # names verified on screen fix one misheard word, nothing more (rescue.apply_names)
            fixed, held = rescue_mod.apply_names(tidied, found.name_words, spelled_right)
            log.info("rescue names=%d", rescue_mod.count_changes(tidied, fixed))
            tidied = fixed
            gate_terms = rescue_mod.extend_terms(terms, sorted(held))
        if not control.asks_model(rule.level):   # raw: the rules' text; no model, no cloud
            self.cleaner.last_tier = "rules"
            return tidied, "rules"
        limit = self.config.skip_model_max_words
        why = normalize.needs_model(tidied, gate_terms, spelled_right, limit) if limit > 0 and gate else "always"
        if not why and found is not None and topics_mod.mishearings(
                tidied, getattr(found, "topic", ""), getattr(found, "learned", ())):
            why = "topic term"      # every word is a real word ("icon value"), but the screen says otherwise
        if private or injector.secure_input_active():
            extra["private"] = True   # a password field: the text must not go to a cloud model
        if why or not self.config.cleanup_enabled:
            out = self.cleaner.clean(tidied, app_name, **extra)
            tier = self.cleaner.last_tier
            if before and len(out.split()) > 2 * len(tidied.split()) + 3:
                # A piece of a longer dictation came back far longer than it went in: the model
                # repeated its context or answered. The rules' text is safe.
                log.info("cleanup: reply for a piece is %d words for %d; using the rules' text",
                         len(out.split()), len(tidied.split()))
                return tidied, "regex"
            return out, tier
        self.cleaner.last_tier = "rules"
        return tidied, "rules"

    def _reuse_parts(self, raw: str, session: parts_mod.PasteSession) -> tuple[list[parts_mod.Part], str]:
        """Worker thread, on release, with the whole recording transcribed as `raw`: the parts
        cut off while talking whose cleanup can be kept, and the rest of `raw` to clean now
        (parts.plan_reuse decides). Parts still waiting to be cleaned are dropped first, so
        their words go out in the one cleanup of the rest rather than one call each; only the
        part being cleaned right now is waited for, and not for long."""
        session.close()
        parts = list(session.parts)
        raws = [p.raw for p in parts]

        def keepable(p: parts_mod.Part) -> bool:
            return bool(p.text) and p.tier != "regex"

        # The most that could be kept if the part still being cleaned comes back good: no need
        # to wait for a part the transcript or a correction rules out anyway.
        best, _ = parts_mod.plan_reuse(raw, raws, [not p.done.is_set() or keepable(p) for p in parts])
        deadline = time.monotonic() + parts_mod.WAIT_PARTS_S
        for part in parts[:best]:
            if not part.done.wait(max(0.0, deadline - time.monotonic())):
                break
        k, rest = parts_mod.plan_reuse(raw, raws, [p.done.is_set() and keepable(p) for p in parts])
        return parts[:k], rest

    def _retry(self, job: RetryJob) -> None:
        self.state.worker_busy = True
        handed = False
        try:
            raw = self.transcriber.transcribe(job.audio)
            self._last_touch = time.monotonic()
            if not raw:
                injector.notify("dictum", "Nothing could be heard in that recording")
                return
            handed = True       # the background cleanup ends the token
            self._background(self._finish_retry, raw, job.busy)   # a model call must not hold up dictation
        except Exception:
            log.exception("retry failed")
            injector.notify("dictum", "Retry failed — see log")
        finally:
            if not handed:
                busy.end(job.busy)
            self.state.worker_busy = False
            self._last_use = time.monotonic()

    def _finish_copy(self, text: str, app_name: str = "unknown") -> str:
        """Text that goes on the clipboard (a retried or recovered recording), finished as a
        dictation is: spoken line breaks, then _after_cleanup. It never presses Return, so a
        spoken "press enter" is only cut off."""
        return self._after_cleanup(normalize.format_commands(drop_ellipses(text), app_name).rstrip("\n"),
                                   app_name, None)

    def _recover(self, job: RecoverJob) -> None:
        """Worker thread: a recording saved by the spool, to text on the clipboard. Never pasted:
        after a crash nobody knows which window is focused. The file stays until the text is
        safely on the clipboard, and stays if anything fails."""
        self.state.worker_busy = True
        try:
            if not Path(job.path).exists():     # an earlier job already recovered it
                return
            audio = trim_silence(spool_mod.read_pcm(job.path))
            raw = "" if too_quiet(audio) else self.transcriber.transcribe(audio)
            self._last_touch = time.monotonic()
            if not raw:
                self._remove_spooled(job.path)
                injector.notify("dictum", "Nothing could be heard in that recording")
                return
            text, _tier = self._clean_text(raw, "unknown", None, private=False)
            if not text.strip():            # [cleanup] drop_empty: only fillers, nothing to keep
                self._remove_spooled(job.path)
                injector.notify("dictum", "Nothing to recover: that recording was only filler words")
                return
            text = self._finish_copy(text)
            injector.copy_only(text)
            if self.history is not None:
                self._background(self.history.add, "recovered", raw, text, audio)   # so Retry works
            self._remove_spooled(job.path)
            injector.notify("dictum", "Recovered: the text is on your clipboard")
            log.info("recovered chars=%d", len(text))
        except Exception:
            log.exception("recover failed")
            injector.notify("dictum", "Recovery failed — the recording is still saved; see the log")
        finally:
            with self._recovering_lock:
                self._recovering.discard(job.path)
            busy.end(job.busy)
            self.state.worker_busy = False
            self._last_use = time.monotonic()

    def _remove_spooled(self, path: str) -> None:
        if self.spool is not None:
            self.spool.remove(path)
        else:
            Path(path).unlink(missing_ok=True)

    def _finish_retry(self, raw: str, token: int = 0) -> None:
        try:
            level = control.resolve("unknown", None, self.config).level   # no app: [cleanup] level
            # The rules first, as a dictation has them (fillers, the [format] rules, the dictionary).
            tidied = normalize.tidy(raw, parse_terms(self.config.dictionary_terms()), spelled_right,
                                    self.config.format_rules())
            if self.config.drop_empty and control.is_filler_only(tidied):
                injector.notify("dictum", "Nothing to retry: that recording was only filler words")
                return
            if not control.asks_model(level):   # raw: rules and dictionary only, never a model
                text = tidied
            elif level == "light":
                text = self.cleaner.polish(tidied, hints=control.LIGHT_HINT) or tidied
            else:
                text = self.cleaner.polish(tidied) or tidied
            text = self._finish_copy(text)
            injector.copy_only(text)
            injector.notify("dictum", "Retried: the new text is on your clipboard")
            log.info("retry chars=%d", len(raw))
        except Exception:
            log.exception("retry failed")
        finally:
            busy.end(token)

    def _rewrite_selection(self, job: CommandJob) -> None:
        """Worker thread: hear the instruction. The rewrite runs elsewhere: with a cold model
        it can take 30 s, and the worker is also what types the next dictation."""
        if self._stale(job) or too_quiet(job.audio):
            return
        t0 = time.monotonic()
        request = self.transcriber.transcribe(job.audio)
        self._last_touch = time.monotonic()
        if request and not self._stale(job):
            self._background(self._finish_rewrite, job, request, self._last_touch - t0)

    def _selected_text(self, app_name: str) -> str:
        state = injector.field_state()
        if state is not None:
            return state[2]
        selected = injector.copy_selection()
        # With nothing selected, VS Code's Cmd-C copies the whole line, newline included.
        # Rewriting that would paste a new line in at the caret, not replace anything.
        return "" if focus_mod.is_editor(app_name) and selected.endswith("\n") else selected

    def _finish_rewrite(self, job: CommandJob, request: str, t_stt: float) -> None:
        """Replace the selected text with what the user just asked for."""
        try:
            def still_owned() -> bool:
                return (not self._stale(job) and self.user_input_at() <= job.released_at
                        and injector.frontmost_app() == job.app_name
                        and not injector.secure_input_active())

            # The worker and background queue may outlive the original selection.
            # Check before reading it, not only after sending it to a model.
            if not still_owned():
                log.info("command app=%s gen=%d result=target_changed", job.app_name, job.gen)
                return
            selected = self._selected_text(job.app_name)
            if not still_owned():
                return
            if not selected.strip():
                if self.config.generate:     # opt-in: write new text at the cursor (generate.py)
                    generate_mod.run(self, job, request, t_stt, still_owned)
                    return
                injector.notify("dictum", "Highlight some text first, then hold the key and say what to do")
                log.info("command app=%s gen=%d result=no_selection", job.app_name, job.gen)
                return
            if not self.config.local_model:      # rules only: no model on this Mac can rewrite it
                injector.notify("dictum", control.no_model_note("Rewriting a selection"))
                log.info("command app=%s gen=%d result=no_model", job.app_name, job.gen)
                return
            asked_at = time.monotonic()
            out = self.cleaner.transform(selected, request)
            if out is not None:
                out = normalize.terminal_safe(out, job.app_name)
            llm_s = time.monotonic() - asked_at
            result = "ok"
            if out is None:
                result = "no_reply"
                injector.notify("dictum", "Couldn't rewrite that — is Ollama running?")
            elif self._stale(job):
                result = "stale"
                injector.copy_only(out)
                injector.notify("dictum", "You started dictating — the rewrite is on your clipboard")
            elif (self.user_input_at() > asked_at
                  or injector.frontmost_app() not in (job.app_name, "unknown")):
                result = "touched"      # the selection may be gone: pasting would land elsewhere
                injector.copy_only(out)
                injector.notify("dictum", "You moved on — the rewrite is on your clipboard")
            else:
                rule = control.resolve(job.app_name, None, self.config)   # method and block only
                result = "blocked" if rule.block else "ok"
                injector.inject(out, method=rule.method or "paste",
                                restore_delay_ms=self.config.restore_delay_ms, blocked=rule.block)
            log.info("command app=%s gen=%d stt=%.2fs llm=%.2fs result=%s chars=%d",
                     job.app_name, job.gen, t_stt, llm_s, result, len(out or ""))
        except Exception:
            log.exception("command failed")

    def _after_cleanup(self, text: str, app_name: str, found, *, before: str | None = None) -> str:
        """Paste mode, once the model or the rules have cleaned the text and the spoken line
        breaks are in, in this order: a spoken "press enter" comes off the end (it is a key, not
        text); the formatting rules that need whole sentences (spoken.finish); the fit to the
        text before the cursor; file names and code words (spoken.technical); and last the exact
        swaps, snippets and @file tags. The formatting rules that read spoken words ran before
        the model, inside normalize.tidy (see _clean_text). Never for a dictation pasted as heard.
        before = the text before the cursor when the caller read it itself (Redo Last As reads
        the field after the model has answered); None takes it from `found`. The same function
        finishes a dictation, a recovered or retried recording and a redo: the last three never
        press Return, so for them the spoken words are only cut off."""
        tail = press_enter_start(text)
        if tail is not None and self.config.press_enter:
            text = text[:tail]
        rules = self.config.format_rules()
        if before is None:
            before = found.before if found is not None else None
        text = spoken.finish(text, rules, app_name, found.title if found is not None else "",
                             before or "")
        if before is not None:      # before snippets and @file tags: those are exact text
            text = normalize.fit_to_cursor(text, before, ordinary=spelled_right)
        text = spoken.technical(text, rules, app_name)
        extra = self._snippets_as_formatted(app_name)
        return self._rules(text, found) if extra is None else self._rules(text, found, extra)

    def _process(self, job: Job, session: parts_mod.PasteSession | None = None) -> None:
        # A released dictation always lands, even if the user has already pressed fn again:
        # a newer key-down is the next message, not a cancel. Jobs run one at a time on this
        # thread, so they paste in the order they were spoken.
        if too_quiet(job.audio):
            log.info("drop too-quiet audio (%.2fs)", len(job.audio) / 16000)
            return
        t0 = time.monotonic()
        t_wait = t0 - job.released_at   # queued behind a touch or another job
        raw = self.transcriber.transcribe(job.audio)
        self._last_touch = time.monotonic()  # only a job that ran the model counts
        self._slow_touches = 0               # real use: the keep-warm cadence starts over
        t_stt = self._last_touch - t0
        if not raw:
            log.info("empty transcript, dropping")
            return
        if self.micwatch is not None and self.micwatch.inspect(job.audio, raw, job.rec_id):
            return      # [audio] drop_near_silent: almost no sound, so the words are invented
        found = self._focus_for(job.focus_box, job.app_name)
        # Meant for a password field: nothing may leave this Mac, and if focus moves the text
        # must not stay on the clipboard either.
        private = job.private or injector.secure_input_active() or (session is not None and session.hidden)
        t0 = time.monotonic()
        # How much this dictation is cleaned, decided once (control.resolve): Shift held with the
        # key (heard), else an [apps] entry, the AI-apps preset or [cleanup] level.
        rule = control.resolve(job.app_name, found, self.config, heard=job.raw)
        if rule.level == control.HEARD:
            # Exactly as heard, with only the dictionary's spellings: no model, local or cloud, and
            # no filler removal, spoken commands, formatting, snippets, @file tags or press-enter.
            if session is not None:
                session.close()       # parts cleaned before Shift went down are not used
            text, tier, n_parts, said_enter = rawmode.heard_text(raw, self.config), "raw", 0, False
            t_clean = time.monotonic() - t0
            text = text.rstrip("\n")
        else:
            reused: list[parts_mod.Part] = []
            rest = raw
            if session is not None and session.parts:
                if session.app_name == job.app_name or "unknown" in (session.app_name, job.app_name):
                    # Parts cleaned while the key was held, in the style of the app they were spoken into
                    try:
                        reused, rest = self._reuse_parts(raw, session)
                    except Exception:
                        log.exception("reusing the parts failed; cleaning the whole dictation")
                        reused, rest = [], raw
                else:
                    session.close()       # released in another app: its parts are no use, stop cleaning them
            # A part's cleanup read it as a whole message, so it may have dropped the full stop a
            # casual style leaves off the end of a message; every part but a last one gets it back.
            pieces = [parts_mod.with_end_mark(p.raw, p.text) if (i < len(reused) - 1 or rest.strip()) else p.text
                      for i, p in enumerate(reused)]
            cleaned, tiers = "", [p.tier for p in reused]
            if rest.strip():
                cleaned, tier = self._clean_text(rest, job.app_name, found, " ".join(pieces),
                                                 private=private, gate=not reused, rule=rule)
                tiers.append(tier)
            if rest.strip() and not reused and not cleaned.strip():
                log.info("nothing left after cleanup, dropping")   # filler-only: not even a lone "."
                return
            text = " ".join(x for x in (*pieces, cleaned) if x)
            n_parts = len(reused)
            tier = strongest_tier(tiers)
            text = normalize.format_commands(drop_ellipses(text), job.app_name)
            t_clean = time.monotonic() - t0
            text = text.rstrip("\n")  # a trailing "new line" must not submit a terminal/chat line
            said_enter = self.config.press_enter and press_enter_start(raw) is not None
            text = self._after_cleanup(text, job.app_name, found)
        text = normalize.terminal_safe(text, job.app_name)   # snippets and @file tags included
        # If focus moved to a different app during the 0.5–4s pipeline, pasting
        # would land in the wrong window (worst case: multi-line into a terminal).
        front = injector.frontmost_app()
        if front != job.app_name and "unknown" not in (front, job.app_name):
            if private or injector.secure_input_active():
                injector.copy_with_expiry(text)      # meant for a password field: never left there
                injector.notify("dictum", "App changed during processing — text is on your clipboard for 30s")
            else:
                injector.copy_only(text)
                injector.notify("dictum", "App changed during processing — text is on your clipboard")
            log.info("focus changed %s -> %s; copied not pasted (gen=%d)", job.app_name, front, job.gen)
            return
        secure = injector.secure_input_active() or private
        result = injector.inject_checked(
            text,
            method=rule.method or self.config.injection_method,   # an [apps] entry can force typing
            restore_delay_ms=self.config.restore_delay_ms,
            blocked=rule.block,                                   # never insert here: clipboard only
            private=private,                                      # a password: never pasted in plain sight
            since=job.released_at,                                # landed = release → the app's read
        )
        # inject only copies in a secure field: Return there would submit a password form.
        # A paste nothing read must not be followed by a Return either: it would send an
        # empty message, and the text is on the clipboard waiting for a manual ⌘V.
        if said_enter and result.pasted and self.typer is not None and not injector.secure_input_active():
            # A newer dictation already recording doesn't stop it: the user asked to send this one.
            decided = threading.Event()

            def guard() -> bool:
                try:
                    return (self.user_input_at() <= job.released_at
                            and injector.frontmost_app() == job.app_name
                            and not injector.secure_input_active())
                finally:
                    decided.set()

            self.typer.post_key_queued(RETURN_KEYCODE, guard=guard)
            if not self.jobs_q.empty():    # the next dictation must not paste before this Return
                decided.wait(RETURN_ORDER_WAIT_S)
        # total = key release → text pasted: the wait the user actually feels
        # stt and clean: the work left after release. parts = how many pieces it was done in.
        # paste=unread: the app never read the pasteboard; the text is on the clipboard.
        # paste=blocked: an [apps] entry said not to insert here; the text is on the clipboard.
        # landed: release → the app actually read the text, without the restore sleep after it.
        paste_note = f" paste={result.reason}" if result.reason in ("unread", "blocked") else ""
        if result.landed_in_s is not None:
            paste_note += f" landed={result.landed_in_s:.2f}s"
        log.info(
            "dictation app=%s gen=%d audio=%.1fs wait=%.2fs stt=%.2fs clean=%.2fs(%s) total=%.2fs chars=%d%s%s",
            job.app_name, job.gen, len(job.audio) / 16000, t_wait, t_stt, t_clean,
            tier, time.monotonic() - job.released_at, 0 if secure else len(text),   # a password field: no length, not even a word count
            f" words={0 if secure else len(text.split())} parts={n_parts}/{len(session.parts)} passes={session.passes}"
            if session is not None else f" words={0 if secure else len(text.split())}",
            paste_note,
        )
        if self.history is not None and not secure and not rule.block:   # never keep what went into a password field or a blocked app
            # off the worker: writing the WAV must not delay the next dictation
            self._background(self.history.add, job.app_name, raw, text, job.audio)
        # A newer dictation owns the field now: its paste would read as the user's own edit.
        if (self.edit_watcher is not None and text.strip() and not secure and not said_enter
                and result.pasted and not self._stale(job)):
            try:      # learn the words the user fixes by hand, as live mode does
                self.edit_watcher.start(text, job.app_name, job.gen)
            except Exception:
                log.exception("learn start failed")
        if tier == "regex" and self.config.cleanup_enabled and not self._stale(job):
            self.state.status_text = "pasted raw (cleanup unavailable)"
