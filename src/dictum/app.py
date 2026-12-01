"""Menu-bar app: rumps on the main thread, everything else on daemons."""

from __future__ import annotations

import atexit
import os
import queue
import signal
import subprocess
import threading
import time
from datetime import datetime
from typing import Any

import rumps
from PyObjCTools import AppHelper

from . import busy, dialogs, focus, menutext, normalize, onboarding, permissions, stats
from . import update as updater
from .audiomute import OutputMute
from .cleaner import Cleaner
from . import config as config_mod
from .config import Config, claude_extra_installed
from . import control
from .controller import Controller
from .enterhold import EnterHold
from .history import History
from .hotkey import HotkeyListener
from .injector import copy_only, field_state, frontmost_app, inject, notify
from .learn import Dictionary, EditWatcher, announce_undo
from .overlay import Overlay
from .pipeline import Pipeline, log, setup_logging
from .micquality import MicWatch
from . import recorder as recorder_mod
from .recorder import Recorder
from .spool import Spool
from .state import AppState, Phase
from .transcriber import make_transcriber
from .typer import Typer

RECENT_ITEMS = 10
RECENT_TITLE = 60
SAFETY_REFRESH_S = 1.0   # changes refresh at once; this only catches slow ones
DIGEST_EVERY_S = 300.0   # the menu's stats line is recomputed at most this often, off the main thread
THEME_TITLES = {"aurora": "Aurora", "ember": "Ember", "mint": "Mint", "mono": "White"}   # overlay.THEMES
POSITION_TITLES = {"bottom": "Bottom", "top": "Top"}   # overlay.POSITIONS


def launcher_pid() -> int:
    """The Dictum.app launcher that started this process (it sets DICTUM_LAUNCHER_PID), or 0
    when Dictum runs any other way, such as from a terminal."""
    try:
        pid = int(os.environ.get("DICTUM_LAUNCHER_PID", "0"))
    except ValueError:
        return 0
    return pid if pid > 0 and os.getppid() == pid else 0


def make_recorder(config: Config, spool) -> Recorder:
    """The app's microphone: its problems are told to the user, and a mic stuck inside macOS
    audio restarts dictum (restart_for_stuck_mic)."""
    recorder: Recorder      # the handler below reads it once it exists
    recorder = Recorder(config.input_device,
                        on_problem=lambda message: notify("dictum", message),
                        on_stuck=lambda what: restart_for_stuck_mic(what, config, recorder),
                        keep_on=config.keep_mic_on, spool=spool,
                        on_notice=(lambda message: notify("dictum", message)) if config.mic_warnings else None)
    return recorder


def open_mic(recorder: Recorder) -> None:
    """Open the app's microphone at launch, on the stuck clock (Recorder.open) unless macOS may
    still be showing its permission prompt, which a start may wait on."""
    recorder.open(stuck_clock=permissions.microphone_status() != "undetermined")

ICONS = {
    Phase.LOADING: "⏳",
    Phase.IDLE: "🎤",
    Phase.ARMED: "🎤",
    Phase.RECORDING: "🔴",
    Phase.PROCESSING: "✍️",
}
# The menu-bar icon: system symbols drawn in the menu bar's own colour, so it matches every
# other icon up there in light and dark. The emoji above are the fallback on an older macOS.
SYMBOLS = {
    Phase.LOADING: "hourglass",
    Phase.IDLE: "mic",
    Phase.ARMED: "mic",
    Phase.RECORDING: "mic.fill",       # red while recording
    Phase.PROCESSING: "ellipsis",
}


def fill_recent(menu: Any, texts: list[str], tail: list[Any]) -> None:
    """The Recent Dictations submenu: the last dictations, newest first (click one to copy it),
    then the rows that act on the newest one (menutext.RECENT_TAIL: a divider, Redo Last As).
    Rebuilt whenever history changes; the tail rows are the same items every time."""
    if len(menu):   # rumps can't clear a menu that was never given an item
        menu.clear()
    for text in texts:
        title = " ".join(text.split())
        menu.add(rumps.MenuItem(title[:RECENT_TITLE] + ("…" if len(title) > RECENT_TITLE else ""),
                                callback=lambda _item, t=text: threading.Thread(
                                    target=copy_only, args=(t,), daemon=True).start()))
    for row in tail:
        if row is not None:
            menu.add(row)
        elif texts:           # no divider above Redo Last As while the list is empty
            menu.add(rumps.separator)


def _set_symbol(item: Any, name: str) -> None:
    """A system symbol beside a menu row, as the system's own menus have. Skipped quietly on a
    macOS without the symbol."""
    try:
        from AppKit import NSImage

        image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, None)
        if image is not None:
            item._menuitem.setImage_(image)
    except Exception:  # noqa: BLE001 - decoration only
        pass


def _unreadable_config(app) -> bool:
    """config.toml could not be parsed, so this run is on the defaults with History and crash
    recovery off (Config.load). Those are off for this run only: the launch cleanups that delete
    saved dictations and recordings when the user turned them off must not run."""
    return bool(getattr(getattr(app, "config", None), "config_error", ""))


class DictumApp(rumps.App):
    def __init__(self) -> None:
        super().__init__("dictum", title=ICONS[Phase.LOADING], quit_button=menutext.QUIT)
        setup_logging()
        busy.clear()        # a file left by an earlier run must not hold a restart
        self.config = Config.load()
        if self.config.config_error:
            notice = (f"config.toml has a mistake ({self.config.config_error}). Dictum started on its "
                      "defaults, with History and crash recovery off for this run, and will not change the "
                      "file until you fix it")
            notify("dictum", notice)
            self.config.on_unsaved = lambda: notify(
                "dictum", "config.toml can't be read, so this change lasts only until you quit Dictum")
        self.state = AppState()
        self.state.cleanup_enabled = self.config.cleanup_enabled
        self.state.sounds_enabled = self.config.sounds

        # Startup self-check: TCC grants silently die when uv sync relinks
        # the venv python — line 1 of the log must make that diagnosable.
        # Under Dictum.app the window's Setup page asks, so no system prompt on top of it here.
        ax = permissions.accessibility_trusted(prompt=launcher_pid() == 0)
        log.info("startup accessibility=%s", "trusted" if ax else "UNTRUSTED")

        self.events_q: queue.Queue = queue.Queue()
        self.listener = HotkeyListener(self.events_q, key=self.config.hotkey_key,
                                       command_key=self.config.command_key,
                                       raw_shift=self.config.raw_shift)
        tap_ok = self._tap_ok = self.listener.start()
        log.info("startup tap=%s key=%s", "OK" if tap_ok else "NONE", self.config.hotkey_key)
        if not tap_ok:
            notify("dictum", "Hotkey tap failed — grant Input Monitoring, then relaunch")

        from .injector import secure_input_active

        # Crash insurance: the recording is also kept in a private file until the text lands.
        self.spool = Spool(secure=secure_input_active) if self.config.spool_enabled else None
        self.recorder = make_recorder(self.config, self.spool)
        try:
            open_mic(self.recorder)
            log.info("startup mic=%s", self.recorder.device_name())
        except Exception:  # noqa: BLE001 - any PortAudio failure: notify and keep running
            log.exception("mic open failed")
            notify("dictum", "Microphone unavailable — grant access, then relaunch")

        self.max_cleaner = None
        if self.config.cleanup_backend == "max" and not claude_extra_installed("claude_agent_sdk"):
            log.warning("startup cleanup=claude-code but the Claude add-on is missing: "
                        "uv sync --extra claude")
            notify("dictum", "Claude cleanup needs the Claude add-on: run `uv sync --extra claude`, "
                   "then relaunch. Until then the local model and rules clean up.")
        elif self.config.cleanup_backend == "max":
            from .maxclean import MaxCleaner

            # Warms in the background; until a session is ready cleanup falls back to regex.
            self.max_cleaner = MaxCleaner(self.config.max_model, size=self.config.max_pool_size,
                                          terms_source=self.config.dictionary_terms,
                                          watch=self.config.dictionary_file(),
                                          instructions_source=self.config.cleanup_instructions,
                                          instructions_watch=self.config.instructions_file())
            if control.can_ask_model(self.config):     # level raw and nothing else asking: stay cold
                self.max_cleaner.start()
            log.info("startup cleanup=max model=%s pool=%d warm=%s", self.config.max_model,
                     self.config.max_pool_size, control.can_ask_model(self.config))
        from .localclean import LocalCleaner

        # Loads in the background and stands aside for any other Ollama model. Until it is
        # ready, or while it's off, fixes come from Sonnet.
        self.local_cleaner = LocalCleaner(self.config.local_model, url=self.config.local_url,
                                          terms_source=self.config.dictionary_terms,
                                          watch=self.config.dictionary_file(),
                                          instructions_source=self.config.cleanup_instructions,
                                          instructions_watch=self.config.instructions_file(),
                                          enabled=self.config.polish_backend == "local",
                                          warm_at_start=control.can_ask_model(self.config))
        self.local_cleaner.on_missing = lambda: notify(
            "dictum", f"AI cleanup needs the model: run `ollama pull {self.config.local_model}` "
                      "in a terminal; dictation still works")
        self.local_cleaner.start()
        at_quit(self.local_cleaner.unload_now, restart=False)   # a window restart keeps it loaded...
        at_restart(self.local_cleaner.hand_over)                # ...and the next process still owns it
        log.info("startup polish=%s model=%s", self.config.polish_backend, self.config.local_model)
        cleaner = Cleaner(self.config, self.max_cleaner, self.local_cleaner)
        rules_only = self.config.cleanup_backend == "local" and not self.config.local_model
        if self.config.cleanup_enabled and not rules_only and not cleaner.available():
            # Don't persist this to config — the user's preference stands and
            # cleanup self-heals once the key appears. Cleaner.clean() already
            # falls back to regex per-dictation when there's no client.
            notify("dictum", "AI cleanup isn't set up (run `dictum check`); dictation still works")

        transcriber = make_transcriber(self.config.stt_backend, self.config.stt_model,
                                       quantize_bits=self.config.stt_quantize_bits,
                                       helper=self.config.stt_ane_helper, locale=self.config.stt_locale)
        self.typer = Typer(edit_key_s=self.config.edit_key_ms / 1000,
                           chunked_insert=self.config.chunked_insert)
        self.listener.editing = self.typer.editing
        self.pipeline = Pipeline(transcriber, cleaner, self.state, self.config,
                                 recorder=self.recorder, typer=self.typer,
                                 user_input_at=lambda: self.listener.last_user_input,
                                 user_input_kind=lambda: self.listener.last_user_input_kind,
                                 edit_reenables=lambda: self.listener.edit_reenables)
        self.typer.on_session_end = self.pipeline._live_done
        self.pipeline.capture_focus = lambda read_screen=True: focus.capture(
            read_screen=read_screen, topic_terms=self.config.topic_terms,
            learn_terms=self.config.learn_screen_terms)
        self.history = History(keep_audio=self.config.history_keep_audio) if self.config.history_enabled else None
        self.pipeline.history = self.history
        self.pipeline.spool = self.spool
        if self.config.mic_warnings or self.config.drop_near_silent:
            self.pipeline.micwatch = MicWatch(
                notify, device_name=self.recorder.device_name, lag_fn=self.recorder.lag_ms,
                drop_near_silent=self.config.drop_near_silent)
            self.pipeline.micwatch.notices.enabled = self.config.mic_warnings
        self.dictionary = Dictionary(self.config.dictionary_file())
        if self.config.auto_learn:
            self.pipeline.edit_watcher = EditWatcher(
                self.dictionary, read_field=field_state, frontmost=frontmost_app,
                generation=self.state.generation, notify=notify, gate=self.config.learn_gate,
                notice=self.config.learn_notice, last_input=lambda: self.listener.last_user_input_kind,
                toast=lambda m: getattr(self, 'overlay', None) is not None and self.overlay.toast(m))    # late-bound: the overlay is built after this
        # Return pressed between fn release and polish landing is held, then replayed.
        self.pipeline.enter_hold = self.listener.enter_hold = EnterHold(
            # Not "outlast a slow fix": 2026-11-01 that held a Return 6.82 s through two timeouts.
            self.typer.post_key_queued, cap_s=self.config.return_wait_cap_s)
        self.typer.start()
        self.pipeline.start()
        log.info("startup injection=%s", self.config.injection_method)
        self._history_housekeeping()
        self._check_leftovers()

        self.output_mute = OutputMute()
        at_quit(self.output_mute.restore_now)   # quitting mid-dictation must not leave it silent
        self.controller = Controller(
            self.events_q,
            self.recorder,
            self.pipeline.submit,
            self.state,
            hold_threshold_ms=self.config.hold_threshold_ms,
            max_seconds=self.config.max_seconds,
            forward_keydowns=self.listener.forward_keydowns,
            on_record_start=self.pipeline.begin_paste,
            live=self.pipeline,
            hands_free=self.config.hands_free,
            hands_free_max_s=self.config.hands_free_max_s,
            on_command=self.pipeline.submit_command if self.config.command_key else None,
            audio_guard=self.output_mute if self.config.mute_while_dictating else None,
        )
        threading.Thread(target=self.controller.run, name="dictum-controller", daemon=True).start()

        # The caption beside the pill shows what has been heard so far (paste mode only), and
        # auto-learn's toast between dictations: above the pill at the bottom, below it at the top.
        self.overlay = Overlay(lambda: self.recorder.level, words_fn=self.pipeline.heard)
        self.overlay.show_words = self.config.overlay_words
        self.overlay.toast_fallback = lambda text: notify("dictum", text)   # a toast lost to a new dictation
        self.overlay.enabled = self.config.overlay
        self.overlay.theme = self.config.overlay_theme
        self.overlay.position = self.config.pill_position
        self.digest = stats.LogDigest()
        self._digest_due, self._digest_busy = 0.0, False
        log.info("startup screen_words=%s", "on" if self.config.read_screen and focus.screen_access()
                 else "off (no Screen Recording)" if self.config.read_screen else "off")

        self._build_menu()
        # Every change to the phase, the status line or a polish refreshes the menu bar at once
        # (on the main thread); the timer only catches the slow things, such as the local
        # model's status and new history. A 10 Hz timer here woke the app 10 times a second
        # all day.
        self._refresh_queued = False
        self.state.on_change = self._state_changed
        self._timer = rumps.Timer(self.refresh, SAFETY_REFRESH_S)
        self._timer.start()
        self._update_busy = False
        if self.config.permission_prompts:     # one look at what is missing, once the run loop is up
            self._onboarding_timer = rumps.Timer(self._start_onboarding, 1.5)
            self._onboarding_timer.start()

    def _build_menu(self) -> None:
        """The menu, from menutext's layout: status, the last dictations, the two switches
        people flip, and two submenus for everything else (menutext explains the rules)."""
        handlers = {
            "open_window": self.open_window,
            "paste_last": self.paste_last, "copy_raw": self.copy_last_raw, "retry": self.retry_last,
            "recover": self.recover_last,
            "live": self.toggle_live, "cleanup": self.toggle_cleanup,
            "redo_formal": lambda _item: self.redo_last("formal"),
            "redo_casual": lambda _item: self.redo_last("casual"),
            "redo_very_casual": lambda _item: self.redo_last("very_casual"),
            "redo_email": lambda _item: self.redo_last("email"),
            "redo_raw": lambda _item: self.redo_last("raw"),
            "raw_shift": self.toggle_raw_shift, "generate": self.toggle_generate,
            "edit_dictionary": self.edit_dictionary, "undo_learned": self.undo_learned,
            "edit_snippets": self.edit_snippets, "edit_instructions": self.edit_instructions,
            "local_model": self.toggle_gemma, "screen": self.toggle_screen,
            "overlay": self.toggle_overlay, "words": self.toggle_words, "parts": self.toggle_parts,
            "sounds": self.toggle_sounds, "mute": self.toggle_mute,
            "open_config": self.open_config, "open_log": self.open_log,
            "update": self.check_updates,
            **{key: self.toggle_format for key, _title in menutext.FORMATTING},
        }
        checked = {
            "live": self.config.injection_method == "live", "cleanup": self.config.cleanup_enabled,
            "local_model": self.local_cleaner.enabled and bool(getattr(self.local_cleaner, "model", True)),
            "screen": self.config.read_screen and focus.screen_access(),
            "overlay": self.config.overlay, "words": self.config.overlay_words,
            "parts": self.config.paste_in_parts,
            "raw_shift": self.config.raw_shift, "generate": self.config.generate,
            "sounds": self.config.sounds,
            "mute": self.config.mute_while_dictating,
            **{key: getattr(self.config, "format_" + key[4:]) for key, _title in menutext.FORMATTING},
        }
        items: dict[str, Any] = {}

        def make(key: str, title: str, symbol: str = "") -> Any:
            item = rumps.MenuItem(title, callback=handlers.get(key))   # no handler: a status line or a submenu
            if key in checked:
                item.state = checked[key]
            if symbol:
                _set_symbol(item, symbol)
            items[key] = item
            return item

        def fill(parent: Any, rows: tuple) -> None:
            for row in rows:
                parent.add(rumps.separator if row is None else make(*row))

        self.menu = [None if row is None else make(*row) for row in menutext.top_rows(launcher_pid() > 0)]
        tail = [None if row is None else make(*row) for row in menutext.RECENT_TAIL]
        fill(items["dictionary"], menutext.DICTIONARY)
        fill(items["redo"], menutext.REDO)
        fill(items["settings"], menutext.SETTINGS)
        fill(items["keys"], menutext.KEYS)
        fill(items["formatting"], menutext.FORMATTING + menutext.FORMATTING_FOOTER)
        for name, title in THEME_TITLES.items():
            item = rumps.MenuItem(title, callback=self.pick_theme)
            item.state = name == self.config.overlay_theme
            items["theme"].add(item)
        for name, title in POSITION_TITLES.items():
            item = rumps.MenuItem(title, callback=self.pick_position)
            item.state = name == self.config.pill_position
            items["position"].add(item)
        for name, title in menutext.LEVEL_TITLES.items():
            item = rumps.MenuItem(title, callback=self.pick_level)
            item.state = name == self.config.cleanup_level
            items["cleanup_level"].add(item)
        self.level_menu = items["cleanup_level"]
        self.status_item, self.fixes_status = items["status"], items["cleanup_status"]
        self.week_item, self.position_menu = items["week_status"], items["position"]
        self.recent_menu, self.theme_menu = items["recent"], items["theme"]
        self.recover_item = items["recover"]
        self._recent_tail = tail
        fill_recent(self.recent_menu, [], tail)       # Redo Last As, until history fills the list
        self._recent_version = -1
        self._spool_version = -1
        self._show_recover()

    def _history_housekeeping(self) -> None:
        """At launch: with History off nothing from it may stay on disk; with it on, a lowered
        recording limit takes effect now, not at the next save. A config.toml that can't be read
        turns History off for this run only, and the file may have it on: nothing is deleted then."""
        from . import history as history_mod
        if _unreadable_config(self):
            return
        try:
            if not self.config.history_enabled:
                history_mod.clear()
            else:
                history_mod.trim_audio(self.config.history_keep_audio)
        except Exception:  # noqa: BLE001
            log.exception("history cleanup failed")

    def _check_leftovers(self) -> None:
        """At launch: a recording left behind by a crash is offered once, in a notification and
        in the menu. Old or tiny leftovers are deleted first."""
        if self.spool is None:
            if _unreadable_config(self):
                return      # off only because config.toml can't be read: keep what is there
            try:     # crash recovery is off: recordings kept earlier must not stay on disk
                Spool(threaded=False).purge()
            except Exception:  # noqa: BLE001
                log.exception("spool cleanup failed")
            return
        try:
            self.spool.sweep()
            fresh = self.spool.unannounced()
            if fresh:             # once per recording: the menu row stays until it is recovered or aged out
                notify("dictum", "Dictum closed in the middle of a recording. "
                       "Use Recover Last Recording in the menu.")
                self.spool.mark_announced(fresh)
                log.info("startup spool leftovers=%d", len(self.spool.leftovers()))
        except Exception:  # noqa: BLE001 - insurance, never a reason to fail at launch
            log.exception("spool scan failed")

    def _show_recover(self) -> None:
        """The Recover row exists only while there is something to recover."""
        self._spool_version = self.spool.version if self.spool is not None else -1
        has = self.spool is not None and bool(self.spool.leftovers())
        try:
            self.recover_item._menuitem.setHidden_(not has)
        except Exception:  # noqa: BLE001 - decoration; a missing method just leaves it shown
            pass

    def _show_icon(self, phase) -> None:
        if phase == getattr(self, "_icon_phase", None):
            return
        self._icon_phase = phase
        try:
            if not hasattr(self, "_nsapp"):          # before the run loop: try again next refresh
                self._icon_phase = None
                return
            from AppKit import NSColor, NSImage, NSImageSymbolConfiguration

            button = self._nsapp.nsstatusitem.button()
            image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(SYMBOLS[phase], "dictum")
            if phase == Phase.RECORDING:
                image = image.imageWithSymbolConfiguration_(
                    NSImageSymbolConfiguration.configurationWithPaletteColors_([NSColor.systemRedColor()]))
            else:
                image.setTemplate_(True)
            button.setImage_(image)
            button.setTitle_("")
        except Exception:  # noqa: BLE001 - no symbols, or a rumps internals change: the emoji still work
            self.title = ICONS.get(phase, "🎤")

    def _state_changed(self) -> None:
        """Any thread: queue one refresh on the main thread."""
        if not self._refresh_queued:
            self._refresh_queued = True
            try:
                AppHelper.callAfter(self._refresh_now)
            except Exception:  # noqa: BLE001 - the 1 s timer still refreshes
                self._refresh_queued = False

    def _refresh_now(self) -> None:
        self._refresh_queued = False
        try:
            self.refresh(None)
        except Exception:  # noqa: BLE001 - never let a menu refresh reach the run loop
            log.exception("menu refresh failed")

    def refresh(self, _timer) -> None:
        self._refresh_queued = False      # also from the timer: a lost callAfter can't stall updates
        phase = self.state.phase
        if phase == Phase.LOADING and self.state.ready:
            phase = self.state.phase = Phase.IDLE
        self._show_icon(phase)
        try:
            # keep the pill's "finishing" wave up while live polish is in flight
            shown = "processing" if self.state.polishing and phase == Phase.IDLE else phase.value
            self.overlay.update(shown)
        except Exception:  # noqa: BLE001 - disable the pill, keep dictating
            log.exception("overlay update failed")
            self.overlay.enabled = False
        status = menutext.header(phase.value, self.state.status_text)
        if self.status_item.title != status:
            self.status_item.title = status
        fixes = menutext.cleanup_line(self.config.cleanup_enabled, self.local_cleaner.status(
            menutext.FALLBACKS.get(self.config.cleanup_backend, "rules only")), self.config.cleanup_level,
            self.config.cleanup_backend)
        if self.fixes_status.title != fixes:
            self.fixes_status.title = fixes
        if self.config.menu_stats:
            self._maybe_digest()
        week = self.digest.line if self.config.menu_stats else ""
        if week and self.week_item.title != week:
            self.week_item.title = week
        if self.week_item.hidden == bool(week):
            self.week_item.hidden = not week
        if self.history is not None and self.history.version != self._recent_version:
            self._rebuild_recent()
        if self.spool is not None:
            self.spool.sweep_if_due()         # the 24 h age limit holds in a Dictum that runs for days
            if self.spool.version != self._spool_version:
                self._show_recover()

    def _maybe_digest(self) -> None:
        """Start the log digest on a daemon thread when it is due. Never reads a file here: the main
        thread only compares a clock and, once in a while, starts a thread."""
        if not self.state.ready or self._digest_busy or time.monotonic() < self._digest_due:
            return
        self._digest_busy = True
        self._digest_due = time.monotonic() + DIGEST_EVERY_S
        threading.Thread(target=self._run_digest, name="dictum-digest", daemon=True).start()

    def _run_digest(self) -> None:
        try:
            self.digest.refresh(config_mod.LOG_PATH, datetime.now())
        except Exception:  # noqa: BLE001 - a stats line must never break anything
            log.warning("menu stats failed", exc_info=False)
        finally:
            self._digest_busy = False

    def _rebuild_recent(self) -> None:
        self._recent_version = self.history.version
        fill_recent(self.recent_menu, [e.final or e.raw for e in self.history.recent(RECENT_ITEMS)],
                    self._recent_tail)

    def open_window(self, _item) -> None:
        pid = launcher_pid()
        if pid:
            os.kill(pid, signal.SIGUSR1)    # Dictum.app owns the window: it shows it on this signal

    def _last_entry(self):
        recent = self.history.recent(1) if self.history is not None else []
        if not recent:
            notify("dictum", "No dictations yet")
            return None
        return recent[0]

    def paste_last(self, _item) -> None:
        entry = self._last_entry()
        if entry is not None:   # not on the main thread: inject sleeps while the app pastes
            app = frontmost_app()
            rule = control.resolve(app, None, self.config)
            text = normalize.terminal_safe(entry.final or entry.raw, app)
            method = rule.method or ("paste" if self.config.injection_method == "live" else self.config.injection_method)
            threading.Thread(target=inject, args=(text,),
                             kwargs={"method": method, "restore_delay_ms": self.config.restore_delay_ms,
                                     "blocked": rule.block}, daemon=True).start()

    def copy_last_raw(self, _item) -> None:
        entry = self._last_entry()
        if entry is not None:
            def _copy(raw=entry.raw) -> None:
                copy_only(raw)
                notify("dictum", "Your last dictation, before fixes, is on your clipboard")
            threading.Thread(target=_copy, daemon=True).start()

    def retry_last(self, _item) -> None:
        entry = self._last_entry()
        if entry is None:
            return
        audio = self.history.load_audio(entry)
        if audio is None:
            notify("dictum", "That recording wasn't kept")
        else:
            self.pipeline.retry(audio)

    def recover_last(self, _item) -> None:
        found = self.spool.leftovers() if self.spool is not None else []
        if not found:
            notify("dictum", "No recording to recover")
            self._show_recover()
        else:
            if self.pipeline.recover(str(found[0])):
                notify("dictum", "Recovering the last recording…")
            else:
                notify("dictum", "Already recovering that recording")

    def redo_last(self, style: str) -> None:
        """Menu click: the last dictation again in another style. Runs on a thread of its own."""
        self.pipeline.redo_last(style)

    def toggle_raw_shift(self, item) -> None:
        """Shift with the key pastes one dictation as heard. Applies at once, no restart."""
        self.config.raw_shift = not self.config.raw_shift
        self.listener.raw_shift = self.config.raw_shift
        item.state = self.config.raw_shift
        self.config.save()

    def toggle_generate(self, item) -> None:
        """The command key with nothing selected writes text at the cursor (local model only)."""
        self.config.generate = not self.config.generate
        item.state = self.config.generate
        self.config.save()

    def undo_learned(self, _item) -> None:
        announce_undo(self.dictionary.undo_last(), self.config.learn_notice, self.overlay.toast, notify)

    def toggle_gemma(self, item) -> None:
        on = not self.local_cleaner.enabled
        self.local_cleaner.set_enabled(on)     # off unloads it at once
        self.config.polish_backend = "local" if on else "max"
        item.state = on
        self.config.save()

    def toggle_mute(self, item) -> None:
        self.output_mute.restore()      # turned off mid-dictation: nothing else would unmute
        self.config.mute_while_dictating = not self.config.mute_while_dictating
        self.controller.audio_guard = self.output_mute if self.config.mute_while_dictating else None
        item.state = self.config.mute_while_dictating
        self.config.save()

    def toggle_format(self, item) -> None:
        """One spoken-formatting rule on or off; the next dictation uses it, no restart."""
        key = next((k for k, title in menutext.FORMATTING if title == item.title), "")
        if not key:
            return
        attr = "format_" + key[4:]
        setattr(self.config, attr, not getattr(self.config, attr))
        item.state = getattr(self.config, attr)
        self.config.save()

    def toggle_live(self, item) -> None:
        live_on = self.config.injection_method != "live"
        self.config.injection_method = "live" if live_on else "paste"
        item.state = live_on
        self.config.save()

    def toggle_cleanup(self, item) -> None:
        self.config.cleanup_enabled = not self.config.cleanup_enabled
        self.state.cleanup_enabled = self.config.cleanup_enabled
        item.state = self.config.cleanup_enabled
        self.config.save()
        self._warm_if_needed()

    def _warm_if_needed(self) -> None:
        """A setting changed that lets a dictation ask a model: warm the Claude sessions that were
        left cold at launch (the local model loads when the next dictation starts)."""
        if self.max_cleaner is not None and control.can_ask_model(self.config):
            threading.Thread(target=self.max_cleaner.start, name="dictum-max-start", daemon=True).start()

    def toggle_sounds(self, item) -> None:
        self.config.sounds = not self.config.sounds
        self.state.sounds_enabled = self.config.sounds
        item.state = self.config.sounds
        self.config.save()

    def pick_theme(self, item) -> None:
        """Applies to the next dictation; no restart."""
        name = next((n for n, title in THEME_TITLES.items() if title == item.title), "")
        if not name:
            return
        self.config.overlay_theme = name
        self.overlay.theme = name
        for other in self.theme_menu.values():
            other.state = other.title == item.title
        self.config.save()

    def pick_position(self, item) -> None:
        """Applies to the next dictation; no restart."""
        name = next((n for n, title in POSITION_TITLES.items() if title == item.title), "")
        if not name:
            return
        self.config.pill_position = name
        self.overlay.position = name
        for other in self.position_menu.values():
            other.state = other.title == item.title
        self.config.save()

    def toggle_parts(self, item) -> None:
        """Paste mode: clean finished sentences while the key is still held. From the next dictation."""
        self.config.paste_in_parts = not self.config.paste_in_parts
        item.state = self.config.paste_in_parts
        self.config.save()

    def toggle_words(self, item) -> None:
        """Applies from the next dictation. Turning it off also stops the passes made only for it."""
        self.config.overlay_words = not self.config.overlay_words
        self.overlay.show_words = self.config.overlay_words
        item.state = self.config.overlay_words
        self.config.save()

    def toggle_overlay(self, item) -> None:
        self.config.overlay = not self.config.overlay
        self.overlay.enabled = self.config.overlay
        item.state = self.config.overlay
        self.config.save()

    def toggle_screen(self, item) -> None:
        on = not (self.config.read_screen and focus.screen_access())
        if on and not focus.request_screen_access():  # the system prompt, the first time
            notify("dictum", "Allow Dictum under Screen Recording, then relaunch it")
        self.config.read_screen = on
        item.state = on and focus.screen_access()
        self.config.save()

    def pick_level(self, item) -> None:
        """Applies to the next dictation; no restart. Level lives in the hints, not the prompt."""
        name = next((n for n, title in menutext.LEVEL_TITLES.items() if title == item.title), "")
        if not name:
            return
        self.config.cleanup_level = name
        for other in self.level_menu.values():
            other.state = other.title == item.title
        self.config.save()
        self._warm_if_needed()

    def edit_instructions(self, _item) -> None:
        subprocess.Popen(["/usr/bin/open", "-t", str(self.config.ensure_instructions_file())])

    def edit_snippets(self, _item) -> None:
        subprocess.Popen(["/usr/bin/open", "-t", str(self.pipeline.snippets.ensure_file())])

    def edit_dictionary(self, _item) -> None:
        path = self.config.dictionary_file()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# One proper noun per line — the cleanup model corrects near-misses to these.\n"
                            "# Nothing leaves this Mac unless you turn Claude on in the settings.\n"
                            "# To teach a mishearing: term = what it gets heard as, another one\n"
                            "# Saved edits apply within a few seconds; no restart needed.\n")
        subprocess.Popen(["/usr/bin/open", "-t", str(path)])

    def open_config(self, _item) -> None:
        subprocess.Popen(["/usr/bin/open", "-t", str(config_mod.CONFIG_PATH)])

    def open_log(self, _item) -> None:
        subprocess.Popen(["/usr/bin/open", str(config_mod.LOG_PATH)])

    # ---- updates: only on a click; the git work is on a thread, the dialogs on the main thread ----

    def check_updates(self, item) -> None:
        if self._update_busy:
            return
        if self.state.phase is not Phase.IDLE:
            notify("dictum", "Finish this dictation first")
            return
        self._update_busy = True
        item.title = "Checking for Updates…"

        def work() -> None:
            status = updater.check(updater.repo_root())
            AppHelper.callAfter(self._show_update, item, status)

        threading.Thread(target=work, name="dictum-update-check", daemon=True).start()

    def _show_update(self, item, status) -> None:
        try:
            title, message, buttons = updater.dialog_for(status)
            choice = dialogs.ask(title, message, buttons)
        except Exception:  # noqa: BLE001 - a dialog problem must not leave the menu stuck
            log.exception("update dialog failed")
            choice, status = 1, updater.UpdateStatus("error")
        if status.kind != "behind" or choice != 0:
            item.title = menutext.UPDATE_TITLE
            self._update_busy = False
            return
        item.title = "Updating…"

        def work() -> None:
            result = updater.apply(updater.repo_root(), status)
            AppHelper.callAfter(self._update_done, item, result)

        threading.Thread(target=work, name="dictum-update", daemon=True).start()

    def _update_done(self, item, result) -> None:
        item.title = menutext.UPDATE_TITLE
        self._update_busy = False
        title, message, buttons = updater.result_dialog(result, updater.under_launcher())
        if dialogs.ask(title, message, buttons) == 0 and result.ok and buttons[0] == "Restart":
            self._restart()

    def _restart(self) -> None:
        if updater.start_restart_helper():
            rumps.quit_application()
        else:
            notify("dictum", "Quit Dictum from the menu and start it again")

    # ---- first run: explain what is missing, only when something is ----

    def _permission_snapshot(self) -> onboarding.Snapshot:
        return onboarding.Snapshot(accessibility=permissions.accessibility_trusted(),
                                   input_monitoring=permissions.input_monitoring_granted(),
                                   tap_ok=self._tap_ok, mic=permissions.microphone_status())

    def _turn_off_prompts(self) -> None:
        self.config.permission_prompts = False
        self.config.save()

    def _offer_restart(self) -> None:
        choice = dialogs.ask("Restart Dictum", "The permission you just gave takes effect after a restart.",
                             ["Restart", "Later"])
        if choice == 0:
            self._restart()

    def _start_onboarding(self, timer) -> None:
        timer.stop()
        try:
            self._onboarding = onboarding.Onboarding(
                read=self._permission_snapshot, ask=dialogs.ask, open_pane=permissions.open_pane,
                notify=notify, turn_off=self._turn_off_prompts, offer_restart=self._offer_restart,
                globe=lambda: permissions.globe_conflict(self.config.hotkey_key),
                name=onboarding.who(), log=log.info)
            if launcher_pid() > 0:      # Dictum.app: the window's Setup page is the onboarding
                self._onboarding.start_without_dialogs()
                return
            if self._onboarding.start():
                self._onboarding_poll = rumps.Timer(self._poll_onboarding, onboarding.POLL_S)
                self._onboarding_poll.start()
        except Exception:  # noqa: BLE001 - help must never stop the app
            log.exception("onboarding failed")

    def _poll_onboarding(self, timer) -> None:
        try:
            done = self._onboarding.poll()
        except Exception:  # noqa: BLE001
            log.exception("onboarding poll failed")
            done = True
        if done:
            timer.stop()


_QUIT_HOOKS: list = []     # (fn, when): when is "always", "quit" (not on a restart) or "restart" (only then)
_QUIT_LOCK = threading.Lock()
_ENDING = threading.Event()     # a quit or a restart has started running the quit hooks
_HOOKS_DONE = threading.Event()     # ...and they have all run


def at_quit(fn, restart: bool = True) -> None:
    """Run fn when dictum ends: normal exit, Quit from the menu (NSApp ends in C exit(), which
    skips atexit), SIGINT (Ctrl-C, and the window app quitting) or SIGTERM (the window's restart).
    Each hook runs once. restart=False: not on SIGTERM, because the window restarts Dictum that
    way after every setting change and the new process would only have to load again what this
    one gave back (the cleanup model: about 13 s)."""
    _QUIT_HOOKS.append((fn, "always" if restart else "quit"))


def at_restart(fn) -> None:
    """Run fn only when the window restarts dictum (SIGTERM): what the next process takes over."""
    _QUIT_HOOKS.append((fn, "restart"))


def run_quit_hooks(restart: bool = False) -> None:
    """restart: this is a SIGTERM, so the hooks marked restart=False are dropped, not run, and
    the hooks for a restart are run. Otherwise it is a real quit and those are dropped."""
    _ENDING.set()
    with _QUIT_LOCK:
        wanted = ("always", "restart") if restart else ("always", "quit")
        hooks = [fn for fn, when in _QUIT_HOOKS if when in wanted]
        _QUIT_HOOKS.clear()
    for fn in hooks:
        try:
            fn()
        except Exception:  # noqa: BLE001 - one failed cleanup must not stop the others
            log.exception("quit hook failed")
    _HOOKS_DONE.set()


SIGTERM_GRACE_S = 10.0      # a dictation already released gets this long to be pasted
_sigterm_waiting = ""       # "restart" (SIGTERM) or "quit" (SIGINT): a signal waits for that paste


def _quit_now(restart: bool) -> None:
    """Clean up and quit through AppKit. restart: the window's restart (the hooks for it run,
    the model stays loaded); otherwise a real quit, which gives the model back."""
    global _sigterm_waiting
    _sigterm_waiting = ""
    run_quit_hooks(restart=restart)
    busy.clear()
    rumps.quit_application()


def _quit_when_pasted() -> None:
    """The wait for a released dictation is over: quit, unless a second signal already did."""
    if _sigterm_waiting:
        _quit_now(restart=_sigterm_waiting == "restart")


def _quit_after_release(restart: bool, why: str) -> None:
    """Quit, but let a dictation already released (being transcribed, cleaned or pasted) be
    pasted first, for at most SIGTERM_GRACE_S. A SIGINT that comes while a restart waits turns it
    into a real quit, still after the paste; any other second signal quits at once."""
    global _sigterm_waiting
    if _sigterm_waiting == "restart" and not restart:
        _sigterm_waiting = "quit"
        return
    if _sigterm_waiting:
        _quit_now(restart=restart and _sigterm_waiting == "restart")
        return
    if not busy.released_in_flight():
        _quit_now(restart)
        return
    _sigterm_waiting = "restart" if restart else "quit"
    log.info("%s: finishing the dictation in progress (up to %.0f s)", why, SIGTERM_GRACE_S)

    def finish_then_quit() -> None:
        busy.wait_released(SIGTERM_GRACE_S)
        try:
            from PyObjCTools import AppHelper

            AppHelper.callAfter(_quit_when_pasted)    # AppKit quits from the main thread
        except Exception:  # noqa: BLE001
            _quit_when_pasted()

    threading.Thread(target=finish_then_quit, name="dictum-sigterm", daemon=True).start()


def _on_sigterm(signum=None, frame=None) -> None:
    """The window restarts dictum with SIGTERM, which would end Python at once and leave the Mac
    muted mid-dictation. A dictation already released (being transcribed, cleaned or pasted) is
    finished first, for at most SIGTERM_GRACE_S; then clean up and quit through AppKit."""
    log.info("SIGTERM: cleaning up and quitting")
    _quit_after_release(restart=True, why="SIGTERM")


def _on_sigint(signum=None, frame=None) -> None:
    """Ctrl-C in a terminal, and the window app quitting (Cmd-Q, the Dock, logout): the same as
    Quit Dictum in the menu, so the cleanup model this Dictum loaded is given back. The window's
    restart sends SIGTERM instead, which keeps it. When the window app quits, a dictation already
    released is still pasted first (at most SIGTERM_GRACE_S), as it was when the app quit with
    SIGTERM; Ctrl-C in a terminal quits at once, as rumps' own handler did."""
    log.info("SIGINT: quitting")
    if launcher_pid():
        _quit_after_release(restart=False, why="SIGINT")
    else:
        _quit_now(restart=False)


MIC_STUCK_EXIT = 75         # EX_TEMPFAIL: Dictum.app's launcher starts dictum again after any exit but 0
STUCK_HOOKS_WAIT_S = 5.0    # the cleanups a restart runs get this long before the process ends anyway
STUCK_RESTARTS_PER_HOUR = 2     # the third jam in an hour stops dictum: the Mac's audio needs a restart


def restart_for_stuck_mic(what: str, config: Config | None = None, recorder: Recorder | None = None) -> None:
    """The recorder is stuck inside macOS audio (Recorder._stuck), so this process can't record
    again, and a normal quit could hang on the same locks on its way out. Under Dictum.app: a
    dictation already released is pasted first (as for SIGTERM), the window restart's cleanups
    run (the cleanup model is handed to the next process, muted sound comes back, Claude helpers
    end), and the process ends at once without touching PortAudio; the launcher starts a fresh
    dictum 5 s later, with a working mic. A quit already under way ends as a quit (status 0, the
    model given back, once that quit's own cleanups have run), and so does a mic that keeps
    jamming (_too_many_stuck_restarts). Run any other way, nothing would start dictum again, so
    the user is told what to do. A rest or a wake that got stuck also turns resting off for good
    (_keep_the_mic_on), or the next dictum would jam the same way."""
    kept_on = what in (recorder_mod.RESTING, recorder_mod.WAKING) and _keep_the_mic_on(what, config, recorder)
    if _ENDING.is_set():
        _HOOKS_DONE.wait(STUCK_HOOKS_WAIT_S)     # the quit under way finishes its cleanups first
        os._exit(0)
    if not launcher_pid():
        notify("dictum", "The microphone is stuck in macOS audio. Quit Dictum and start it again.")
        return
    code = 0 if _sigterm_waiting == "quit" else MIC_STUCK_EXIT     # "quit": Dictum.app is quitting
    try:
        if code and _too_many_stuck_restarts():
            code = 0                                   # Dictum.app quits along with it
            notify("dictum", "The microphone keeps getting stuck in macOS audio, so Dictum stopped. "
                             "Restart your Mac, then open Dictum.")
        elif code and kept_on:
            turned = "back on" if what == recorder_mod.WAKING else "off"
            notify("dictum", f"The microphone got stuck in macOS audio when Dictum turned it {turned}, "
                             "so Dictum now keeps it on between dictations and is restarting. Dictate "
                             "again in about half a minute.")
        elif code:
            notify("dictum", "The microphone got stuck in macOS audio, so Dictum is restarting. "
                             "Dictate again in about half a minute.")
        log.error("mic: stuck while %s: %s dictum", what, "restarting" if code else "quitting")

        pasting = busy.released_in_flight()

        def finish() -> None:
            if pasting:
                busy.wait_released(SIGTERM_GRACE_S)
            run_quit_hooks(restart=code != 0)

        hooks = threading.Thread(target=finish, name="dictum-stuck-mic", daemon=True)
        hooks.start()
        # a cleanup that hangs too must not keep the mic dead
        hooks.join(STUCK_HOOKS_WAIT_S + (SIGTERM_GRACE_S if pasting else 0))
    except Exception:  # noqa: BLE001 - whatever failed above, this process must still end
        log.exception("mic: the cleanups before the restart failed")
    finally:
        os._exit(code)


def _too_many_stuck_restarts(now: float | None = None) -> bool:
    """Count this restart in a small file that outlives the process. True when it makes more
    than STUCK_RESTARTS_PER_HOUR in the past hour: the launcher only gives up on crashes within a
    minute of starting, and a dictum that ran longer before it jammed would otherwise restart
    forever, with a notice each time."""
    from . import maxclean

    path = maxclean.DATA_DIR / "mic-stuck-restarts"     # Dictum's cache folder, ~/.cache/dictum
    now = time.time() if now is None else now
    try:
        times = [float(t) for t in path.read_text(encoding="utf-8").split()]
    except (OSError, ValueError):
        times = []
    times = [t for t in times if -60 <= now - t < 3600] + [now]   # a minute of clock skew is still "now"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{t:.3f}\n" for t in times), encoding="utf-8")
    except OSError:
        log.debug("mic: could not count the restart", exc_info=True)
    return len(times) > STUCK_RESTARTS_PER_HOUR


def _keep_the_mic_on(what: str, config: Config | None = None, recorder: Recorder | None = None) -> bool:
    """Save [audio] keep_mic_on = true (Settings: Keep the microphone on between dictations), and
    set it on the running config and recorder too, so a menu toggle saving that config can't
    write the old value back. Resting the mic stops and starts its stream, and on some Macs every
    stop deadlocks: on 2026-11-22 a freshly started dictum jammed on its first rest, 3 s after
    launch. Without this the restarted dictum would jam the same way. A mic that is never
    stopped doesn't meet that deadlock."""
    if config is not None:
        config.keep_mic_on = True
    if recorder is not None:
        recorder.keep_on = True
    try:
        from .appdata import set_setting

        set_setting("keep_mic_on", "true")
    except Exception:  # noqa: BLE001 - the restart still happens; the next jam saves it again
        log.exception("mic: could not save keep_mic_on")
        return False
    log.warning("mic: %s got stuck, so the mic now stays on between dictations ([audio] keep_mic_on)", what)
    return True


def _install_sigint() -> None:
    from PyObjCTools import MachSignals

    MachSignals.signal(signal.SIGINT, _on_sigint)


def install_quit_handling() -> None:
    atexit.register(run_quit_hooks)
    from . import maxclean

    at_quit(maxclean.kill_all_children)
    at_quit(busy.clear)       # no busy file may outlive Dictum
    try:
        rumps.events.before_quit(run_quit_hooks)
    except Exception:  # noqa: BLE001 - an older rumps: atexit still covers a plain exit
        log.debug("before_quit hook unavailable", exc_info=True)
    try:
        from PyObjCTools import MachSignals

        MachSignals.signal(signal.SIGTERM, _on_sigterm)   # delivered in the run loop, like rumps' SIGINT
    except Exception:  # noqa: BLE001
        signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        # rumps installs its own SIGINT handler (it stops the loop and terminates the app) just
        # before it runs before_start, so ours goes in after it
        rumps.events.before_start(_install_sigint)
    except Exception:  # noqa: BLE001
        log.debug("before_start hook unavailable", exc_info=True)


def run_app() -> None:
    install_quit_handling()
    DictumApp().run()
