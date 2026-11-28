"""The window restarts dictum with SIGTERM: the cleanups must run, not be skipped."""
import signal
import threading

import pytest

from dictum import app


def test_sigterm_runs_each_cleanup_once_then_quits_through_appkit(monkeypatch):
    monkeypatch.setattr(app, "_QUIT_HOOKS", [])
    calls = []
    app.at_quit(lambda: calls.append("unmute"))
    app.at_quit(lambda: (_ for _ in ()).throw(RuntimeError("boom")))     # one failing hook...
    app.at_quit(lambda: calls.append("unload"))                          # ...never stops the next
    quit_calls = []
    monkeypatch.setattr(app.rumps, "quit_application", lambda *a: quit_calls.append(1))
    app._on_sigterm(signal.SIGTERM)
    assert calls == ["unmute", "unload"] and quit_calls == [1]
    app.run_quit_hooks()                                                 # atexit later: nothing runs twice
    assert calls == ["unmute", "unload"]


def test_run_app_installs_a_sigterm_handler_and_the_before_quit_hook(monkeypatch):
    from PyObjCTools import MachSignals

    installed, before = {}, []
    monkeypatch.setattr(MachSignals, "signal", lambda n, h: installed.update({n: h}))
    monkeypatch.setattr(app.rumps.events, "before_quit", lambda fn: before.append(fn))
    monkeypatch.setattr(app.atexit, "register", lambda fn: None)
    monkeypatch.setattr(app, "_QUIT_HOOKS", [])
    app.install_quit_handling()
    assert installed[signal.SIGTERM] is app._on_sigterm and before == [app.run_quit_hooks]


def test_a_window_restart_leaves_the_cleanup_model_loaded_but_a_real_quit_unloads_it(monkeypatch):
    monkeypatch.setattr(app, "_QUIT_HOOKS", [])
    calls = []
    app.at_quit(lambda: calls.append("unmute"))
    app.at_quit(lambda: calls.append("unload"), restart=False)
    monkeypatch.setattr(app.rumps, "quit_application", lambda *a: None)
    app._on_sigterm(signal.SIGTERM)             # the window's restart: the next process finds it loaded
    app.run_quit_hooks()                         # AppKit's before_quit, right after: still nothing to unload
    assert calls == ["unmute"]
    app.at_quit(lambda: calls.append("unload"), restart=False)
    app.run_quit_hooks()                         # Quit from the menu, or a plain exit
    assert calls == ["unmute", "unload"]


# ---- K1: Quit (the menu, Ctrl-C, the window app quitting) gives the model back; a restart keeps it

class _Ollama:
    """A stub Ollama that has the cleanup model loaded once it was asked to warm it."""
    def __init__(self):
        self.loaded, self.unloads = [], []

    def __call__(self, req, timeout=None):
        import io
        import json
        if req.full_url.endswith("/api/ps"):
            return io.BytesIO(json.dumps({"models": [{"name": n} for n in self.loaded]}).encode())
        body = json.loads(req.data)
        if req.full_url.endswith("/api/generate"):
            self.unloads.append(body["model"])
            self.loaded = [n for n in self.loaded if n != body["model"]]
            return io.BytesIO(b"{}")
        self.loaded = [body["model"]]
        return io.BytesIO(json.dumps({"message": {"content": "ok"}, "done_reason": "stop"}).encode())


def _running_dictum(monkeypatch, ollama):
    """A LocalCleaner that loaded the model, wired to the quit hooks as DictumApp wires it."""
    from dictum.localclean import LocalCleaner

    monkeypatch.setattr(app, "_QUIT_HOOKS", [])
    monkeypatch.setattr(app.rumps, "quit_application", lambda *a: None)
    cleaner = LocalCleaner("gemma", urlopen=ollama)
    cleaner.check()
    assert ollama.loaded == ["gemma"]
    app.at_quit(cleaner.unload_now, restart=False)
    app.at_restart(cleaner.hand_over)
    return cleaner


def test_sigint_is_quit_dictum_and_gives_the_model_back(monkeypatch):
    ollama = _Ollama()
    _running_dictum(monkeypatch, ollama)
    app._on_sigint(signal.SIGINT)
    assert ollama.unloads == ["gemma"] and ollama.loaded == []


def test_sigterm_keeps_the_model_loaded_and_the_next_process_still_gives_it_back(monkeypatch):
    ollama = _Ollama()
    _running_dictum(monkeypatch, ollama)
    app._on_sigterm(signal.SIGTERM)                  # the window's restart
    assert ollama.unloads == [] and ollama.loaded == ["gemma"]
    from dictum.localclean import LocalCleaner
    monkeypatch.setattr(app, "_QUIT_HOOKS", [])
    nxt = LocalCleaner("gemma", urlopen=ollama)      # the new process
    nxt.check()
    app.at_quit(nxt.unload_now, restart=False)
    app.at_restart(nxt.hand_over)
    app._on_sigint(signal.SIGINT)                    # then a real quit (Cmd-Q in the window app)
    assert ollama.unloads == ["gemma"]


def test_the_menus_quit_runs_the_same_hooks_as_sigint(monkeypatch):
    ollama = _Ollama()
    _running_dictum(monkeypatch, ollama)
    app.run_quit_hooks()                             # before_quit, as AppKit's terminate fires it
    assert ollama.unloads == ["gemma"]


def test_a_sigint_handler_replaces_rumps_own_once_the_run_loop_starts(monkeypatch):
    from PyObjCTools import MachSignals

    installed, before_start = {}, []
    monkeypatch.setattr(MachSignals, "signal", lambda n, h: installed.update({n: h}))
    monkeypatch.setattr(app.rumps.events, "before_start", lambda fn: before_start.append(fn))
    monkeypatch.setattr(app.rumps.events, "before_quit", lambda fn: None)
    monkeypatch.setattr(app.atexit, "register", lambda fn: None)
    monkeypatch.setattr(app, "_QUIT_HOOKS", [])
    app.install_quit_handling()
    assert signal.SIGINT not in installed            # rumps installs its own just before before_start
    assert len(before_start) == 1
    before_start[0]()                                # rumps emits before_start right after that
    assert installed[signal.SIGINT] is app._on_sigint


# ---- a mic stuck inside macOS audio: Dictum restarts itself (2026-11-21: dead for a day, nothing said) ----


class Exited(Exception):
    pass


def stuck_mic(monkeypatch, launcher=4242):
    monkeypatch.setattr(app, "_ENDING", threading.Event())
    monkeypatch.setattr(app, "_HOOKS_DONE", threading.Event())
    monkeypatch.setattr(app, "launcher_pid", lambda: launcher)
    told, hooks, exits = [], [], []
    monkeypatch.setattr(app, "_keep_the_mic_on", lambda what, config=None, recorder=None: True)
    monkeypatch.setattr(app, "notify", lambda title, message: told.append(message))
    monkeypatch.setattr(app, "run_quit_hooks", lambda restart=False: hooks.append(restart))

    def fake_exit(code):
        exits.append(code)
        raise Exited

    monkeypatch.setattr(app.os, "_exit", fake_exit)
    return told, hooks, exits


def test_a_stuck_mic_under_dictum_app_runs_the_restart_cleanups_and_ends_for_a_fresh_start(monkeypatch):
    told, hooks, exits = stuck_mic(monkeypatch)
    with pytest.raises(Exited):
        app.restart_for_stuck_mic("resting the mic")
    assert hooks == [True]                              # the window restart's: the model stays for the next process
    assert exits == [app.MIC_STUCK_EXIT] and app.MIC_STUCK_EXIT != 0   # not 0: the launcher starts dictum again
    assert len(told) == 1 and "restarting" in told[0]


def test_a_cleanup_that_hangs_too_does_not_keep_the_mic_dead(monkeypatch):
    _, _, exits = stuck_mic(monkeypatch)
    block = threading.Event()
    monkeypatch.setattr(app, "run_quit_hooks", lambda restart=False: block.wait(10))
    monkeypatch.setattr(app, "STUCK_HOOKS_WAIT_S", 0.05)
    try:
        with pytest.raises(Exited):
            app.restart_for_stuck_mic("waking the mic")
    finally:
        block.set()
    assert exits == [app.MIC_STUCK_EXIT]


def test_run_from_a_terminal_a_stuck_mic_is_reported_not_ended(monkeypatch):
    told, hooks, exits = stuck_mic(monkeypatch, launcher=0)
    app.restart_for_stuck_mic("resting the mic")
    assert exits == [] and hooks == [] and len(told) == 1 and "start it again" in told[0]


def test_a_mic_stuck_while_dictum_quits_ends_it_as_the_quit_would(monkeypatch):
    _, hooks, exits = stuck_mic(monkeypatch)
    app._ENDING.set()
    app._HOOKS_DONE.set()
    with pytest.raises(Exited):
        app.restart_for_stuck_mic("resting the mic")
    assert exits == [0] and hooks == []                 # 0: Dictum.app quits instead of starting it again


def test_running_the_quit_hooks_marks_dictum_as_ending_then_done(monkeypatch):
    monkeypatch.setattr(app, "_ENDING", threading.Event())
    monkeypatch.setattr(app, "_HOOKS_DONE", threading.Event())
    monkeypatch.setattr(app, "_QUIT_HOOKS", [])
    seen = []
    app.at_quit(lambda: seen.append((app._ENDING.is_set(), app._HOOKS_DONE.is_set())))
    app.run_quit_hooks()
    assert seen == [(True, False)] and app._HOOKS_DONE.is_set()


def test_the_apps_microphone_hands_a_stuck_mic_to_the_restart_with_its_config(monkeypatch):
    import dictum.recorder as rec
    from dictum import config as config_mod

    monkeypatch.setattr(rec, "pick_input_device", lambda pref="auto": None)
    cfg = config_mod.Config()
    r = app.make_recorder(cfg, None)
    got = []
    monkeypatch.setattr(app, "restart_for_stuck_mic", lambda *args: got.append(args))
    r.on_stuck(rec.RESTING)
    assert got == [(rec.RESTING, cfg, r)] and r._stream is None   # built, never opened


def test_a_stuck_rest_keeps_the_mic_on_from_then_on_so_the_next_dictum_cannot_jam_the_same_way():
    from dictum import recorder
    from dictum.config import Config

    assert Config.load().keep_mic_on is False
    assert app._keep_the_mic_on(recorder.RESTING)
    assert Config.load().keep_mic_on is True        # saved: Settings shows "Keep the microphone on" switched on


def test_only_a_stuck_rest_or_wake_changes_the_setting(monkeypatch):
    from dictum import recorder

    told, _, exits = stuck_mic(monkeypatch)
    kept = []
    monkeypatch.setattr(app, "_keep_the_mic_on", lambda what, config=None, recorder=None: kept.append(what) or True)
    monkeypatch.setattr(app, "_too_many_stuck_restarts", lambda now=None: False)   # the cap has its own test
    for what in (recorder.RESTING, recorder.WAKING, recorder.REOPENING):
        with pytest.raises(Exited):
            app.restart_for_stuck_mic(what)
    assert kept == [recorder.RESTING, recorder.WAKING] and exits == [app.MIC_STUCK_EXIT] * 3
    assert "keeps it on" in told[0] and "keeps it on" in told[1] and "keeps it on" not in told[2]
    assert "turned it off" in told[0] and "turned it back on" in told[1]


def test_a_setting_that_cannot_be_saved_still_restarts_dictum(monkeypatch):
    from dictum import appdata, recorder

    def broken(key, value):
        raise ValueError("config.toml has a syntax error")

    monkeypatch.setattr(appdata, "set_setting", broken)
    assert app._keep_the_mic_on(recorder.RESTING) is False
    told, _, exits = stuck_mic(monkeypatch)
    monkeypatch.setattr(app, "_keep_the_mic_on", lambda what, config=None, recorder=None: False)
    with pytest.raises(Exited):
        app.restart_for_stuck_mic(recorder.RESTING)
    assert exits == [app.MIC_STUCK_EXIT] and "keeps it on" not in told[0]


def test_a_rest_stuck_while_dictum_quits_still_keeps_the_mic_on(monkeypatch):
    from dictum import recorder

    _, _, exits = stuck_mic(monkeypatch)
    kept = []
    monkeypatch.setattr(app, "_keep_the_mic_on", lambda what, config=None, recorder=None: kept.append(what) or True)
    app._ENDING.set()
    app._HOOKS_DONE.set()
    with pytest.raises(Exited):
        app.restart_for_stuck_mic(recorder.RESTING)
    assert kept == [recorder.RESTING] and exits == [0]   # the next launch must not rest and jam again


def test_a_mic_stuck_while_dictum_app_quits_ends_as_a_quit_and_gives_the_model_back(monkeypatch):
    from dictum import recorder

    told, hooks, exits = stuck_mic(monkeypatch)
    monkeypatch.setattr(app, "_sigterm_waiting", "quit")    # Dictum.app is quitting, waiting for a paste
    with pytest.raises(Exited):
        app.restart_for_stuck_mic(recorder.RESTING)
    assert exits == [0] and hooks == [False] and told == []


def test_a_dictation_already_released_is_pasted_before_the_restart(monkeypatch):
    from dictum import busy, recorder

    _, _, exits = stuck_mic(monkeypatch)
    order = []
    monkeypatch.setattr(busy, "released_in_flight", lambda: True)
    monkeypatch.setattr(busy, "wait_released", lambda timeout: order.append(("paste", timeout)) or True)
    monkeypatch.setattr(app, "run_quit_hooks", lambda restart=False: order.append(("hooks", restart)))
    with pytest.raises(Exited):
        app.restart_for_stuck_mic(recorder.REOPENING)
    assert order == [("paste", app.SIGTERM_GRACE_S), ("hooks", True)] and exits == [app.MIC_STUCK_EXIT]


def test_a_notice_that_fails_still_restarts_dictum(monkeypatch):
    from dictum import recorder

    _, _, exits = stuck_mic(monkeypatch)

    def broken(title, message):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(app, "notify", broken)
    with pytest.raises(Exited):
        app.restart_for_stuck_mic(recorder.RESTING)
    assert exits == [app.MIC_STUCK_EXIT]                  # the old failure: a dead mic and a live process


def test_a_mic_that_keeps_jamming_stops_dictum_instead_of_restarting_it_forever(monkeypatch):
    from dictum import maxclean, recorder

    told, hooks, exits = stuck_mic(monkeypatch)
    maxclean.DATA_DIR.mkdir(parents=True, exist_ok=True)
    import time as time_mod
    now = time_mod.time()
    (maxclean.DATA_DIR / "mic-stuck-restarts").write_text(f"{now - 7200:.0f}\n{now - 600:.0f}\n")
    with pytest.raises(Exited):
        app.restart_for_stuck_mic(recorder.REOPENING)    # second in the hour (the one 2 h ago is forgotten)
    with pytest.raises(Exited):
        app.restart_for_stuck_mic(recorder.REOPENING)    # third: stop, before the launcher's own give-up
    assert exits == [app.MIC_STUCK_EXIT, 0] and hooks == [True, False]
    assert "keeps getting stuck" in told[-1] and "Restart your Mac" in told[-1]


def test_keeping_the_mic_on_also_changes_the_running_config_and_recorder(monkeypatch):
    from types import SimpleNamespace

    from dictum import recorder
    from dictum.config import Config

    cfg, rec = Config(), SimpleNamespace(keep_on=False)
    assert app._keep_the_mic_on(recorder.RESTING, cfg, rec)
    assert cfg.keep_mic_on and rec.keep_on              # a menu toggle saving cfg can't undo it


def test_a_restart_counted_a_moment_ago_still_counts_whatever_the_clock_does():
    for _ in range(app.STUCK_RESTARTS_PER_HOUR):
        assert not app._too_many_stuck_restarts(now=1000.6)
    assert app._too_many_stuck_restarts(now=1000.2)      # a little before the saved times: still this hour


def test_a_mic_stuck_mid_quit_lets_that_quits_cleanups_finish_first(monkeypatch):
    from dictum import recorder

    real_run_quit_hooks = app.run_quit_hooks
    stuck_mic(monkeypatch)
    monkeypatch.setattr(app, "run_quit_hooks", real_run_quit_hooks)
    monkeypatch.setattr(app, "_QUIT_HOOKS", [])
    release = threading.Event()
    ran = []
    app.at_quit(lambda: (release.wait(2), ran.append("unmute")))
    at_exit = []

    def exit_now(code):
        at_exit.append((code, list(ran)))                 # what had run when the process would have ended
        raise Exited

    monkeypatch.setattr(app.os, "_exit", exit_now)
    quit_thread = threading.Thread(target=app.run_quit_hooks, daemon=True)
    quit_thread.start()                                   # a quit is running its cleanups, slowly
    assert app._ENDING.wait(1)
    threading.Timer(0.1, release.set).start()
    with pytest.raises(Exited):
        app.restart_for_stuck_mic(recorder.REOPENING)    # the stuck mic arrives mid-quit
    quit_thread.join(2)
    assert at_exit == [(0, ["unmute"])]                  # the quit's cleanup ran before the exit


def test_a_released_dictation_gets_its_paste_time_even_though_the_cleanups_are_capped(monkeypatch):
    import time as time_mod

    from dictum import busy, recorder

    _, _, exits = stuck_mic(monkeypatch)
    order = []
    monkeypatch.setattr(app, "STUCK_HOOKS_WAIT_S", 0.05)
    monkeypatch.setattr(busy, "released_in_flight", lambda: True)
    monkeypatch.setattr(busy, "wait_released", lambda timeout: time_mod.sleep(0.2) or order.append("pasted"))
    monkeypatch.setattr(app, "run_quit_hooks", lambda restart=False: order.append("hooks"))
    with pytest.raises(Exited):
        app.restart_for_stuck_mic(recorder.REOPENING)
    assert order == ["pasted", "hooks"] and exits == [app.MIC_STUCK_EXIT]


def test_the_app_opens_its_mic_on_the_stuck_clock_unless_macos_may_be_asking(monkeypatch):
    from dictum import permissions

    class FakeRecorder:
        def __init__(self):
            self.calls = []

        def open(self, **kwargs):
            self.calls.append(kwargs)

    for status, clock in (("granted", True), ("unknown", True), ("undetermined", False)):
        monkeypatch.setattr(permissions, "microphone_status", lambda status=status: status)
        r = FakeRecorder()
        app.open_mic(r)
        assert r.calls == [{"stuck_clock": clock}], status


def test_the_app_builds_and_opens_its_mic_with_the_stuck_handling():
    import inspect

    source = inspect.getsource(app.DictumApp.__init__)
    assert "self.recorder = make_recorder(self.config, self.spool)" in source
    assert "open_mic(self.recorder)" in source
