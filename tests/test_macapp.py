"""The window app (macapp/*.swift) compiled into a test harness and run against a fake
`dictum` in a temporary folder. The harness never starts Dictum, opens a window or reads any
of the author's data; it needs swiftc, so the tests skip without it."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MACAPP = ROOT / "macapp"
HARNESS = Path(__file__).resolve().parent / "swift" / "harness_main.swift"
SOURCES = ["Model.swift", "Supervisor.swift", "Icon.swift", "Views.swift"]

pytestmark = pytest.mark.skipif(sys.platform != "darwin" or shutil.which("swiftc") is None,
                                reason="needs macOS and swiftc")


@pytest.fixture(scope="session")
def harness() -> Path:
    digest = hashlib.sha256()
    for path in [*(MACAPP / name for name in SOURCES), HARNESS]:
        digest.update(path.read_bytes())
    cache = Path(tempfile.gettempdir()) / f"dictum-swift-harness-{digest.hexdigest()[:16]}"
    binary = cache / "harness"
    if not binary.exists():
        work = cache.with_name(cache.name + f".build{os.getpid()}")
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        shutil.copy(HARNESS, work / "main.swift")
        env = {**os.environ, "CLANG_MODULE_CACHE_PATH": str(work / "modules")}
        done = subprocess.run(["swiftc", "-target", "arm64-apple-macos14.0", "-o", str(work / "harness"),
                               *(str(MACAPP / name) for name in SOURCES), str(work / "main.swift")],
                              capture_output=True, text=True, env=env)
        assert done.returncode == 0, done.stderr[-4000:]
        shutil.rmtree(cache, ignore_errors=True)
        work.rename(cache)
    return binary


FAKE_CHILD = textwrap.dedent("""\
    #!/bin/sh
    # stands in for `.venv/bin/python -m dictum run`
    D="$DICTUM_TEST_DIR"
    if [ "$3" != "run" ]; then exec "$FAKE_PY" "$DICTUM_FAKE" "$@"; fi
    MODE=$(cat "$D/mode" 2>/dev/null)
    echo "start $$ busyfile=$DICTUM_BUSY_FILE offline=$HF_HUB_OFFLINE" >> "$D/events.log"
    case "$MODE" in
      busy|stubborn) echo $$ > "$DICTUM_BUSY_FILE" ;;
      stale) echo 999999 > "$DICTUM_BUSY_FILE" ;;
    esac
    trap 'echo int >> "$D/events.log"; rm -f "$DICTUM_BUSY_FILE"; exit 0' INT
    if [ "$MODE" = stubborn ]; then
      trap 'echo term >> "$D/events.log"' TERM
    else
      trap 'echo term >> "$D/events.log"; rm -f "$DICTUM_BUSY_FILE"; exit 0' TERM
    fi
    # only while the harness that started it runs: a stubborn child (it ignores SIGTERM) must
    # not outlive the test
    while kill -0 "$PPID" 2>/dev/null; do sleep 0.1; done
    """)


def app_data(**overrides) -> dict:
    """What `dictum app-data` prints, cut down to what the window reads."""
    data = {
        "version": "0.1.0",
        "settings": {"speech": "fluid", "history": True, "crash_recovery": True, "sounds": True,
                     "hotkey": "fn", "cleanup": True, "cleanup_backend": "local"},
        "choices": {"speech": ["fluid", "fluid-clean", "parakeet"], "hotkey": ["fn", "right_cmd"]},
        "speech": {"backend": "fluid", "name": "Fluid Speech Pro", "model": "m", "size_gb": 0.8, "downloaded": True,
                   "options": {"fluid": {"downloaded": True, "size_gb": 0.8},
                               "parakeet": {"downloaded": False, "size_gb": 2.5}}},
        "cleanup": {"local": {"ready": True, "detail": "OK (gemma4:e4b-mlx)"},
                    "claude": {"ready": False, "detail": "off"}, "api": {"ready": False, "detail": "none"}},
        "dictionary": [], "recent": [], "stats": None,
    }
    data.update(overrides)
    return data


@pytest.fixture
def sandbox(tmp_path):
    home = tmp_path / "home"
    (home / "Library" / "Logs").mkdir(parents=True)
    repo = tmp_path / "repo"
    (repo / ".venv" / "bin").mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    python = repo / ".venv" / "bin" / "python"
    python.write_text(FAKE_CHILD)
    python.chmod(0o755)
    return {"appdata": app_data(), "home": home, "repo": repo, "dir": work, "tmp": tmp, "python": python}


def run(harness, sandbox, scenario: str, timeout: float = 60) -> dict[str, str]:
    """The harness's `key=value` lines, as a dict."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(sandbox["home"]), "TMPDIR": str(sandbox["tmp"]) + "/",
           "DICTUM_TEST_HOME": str(sandbox["home"]), "DICTUM_TEST_REPO": str(sandbox["repo"]),
           "DICTUM_TEST_DIR": str(sandbox["dir"]), "FAKE_PY": sys.executable,
           "DICTUM_FAKE": str(HARNESS.with_name("fake_dictum.py"))}
    if "appdata" in sandbox:
        (sandbox["dir"] / "appdata.json").write_text(json.dumps(sandbox["appdata"]))
    done = subprocess.run([str(harness), scenario], capture_output=True, text=True, env=env, timeout=timeout)
    assert done.returncode == 0, done.stderr
    out = {}
    for line in done.stdout.splitlines():
        key, _, rest = line.partition("=")
        if key in ("toast", "message", "caption", "tiles", "note"):      # one free-text value per line
            out[key] = rest
            continue
        for part in line.split(" "):
            key, _, value = part.partition("=")
            out[key] = value
    return out


def events(sandbox) -> list[str]:
    path = sandbox["dir"] / "events.log"
    return path.read_text().splitlines() if path.exists() else []


def leftover_children(sandbox, wait: float = 3.0) -> list[str]:
    """PIDs of a fake dictum from this test's folder still running once the harness is gone
    (killed, so a failed check leaves nothing running on this Mac). pytest's folder starts with
    /private/var; Process starts the child as /var/..., which the pattern without /private matches."""
    import time
    folder = str(sandbox["repo"].parent).removeprefix("/private")
    deadline = time.monotonic() + wait
    while True:
        found = subprocess.run(["pgrep", "-f", folder], capture_output=True, text=True).stdout.split()
        if not found or time.monotonic() > deadline:
            break
        time.sleep(0.1)
    for pid in found:
        subprocess.run(["kill", "-9", pid], capture_output=True)
    return found


# ---- D3: a settings restart never interrupts a dictation

def test_the_child_is_told_where_to_keep_its_busy_file_in_the_apps_temporary_folder(harness, sandbox):
    out = run(harness, sandbox, "supervisor-env")
    first = events(sandbox)[0]
    assert f"busyfile={out['busyFile']}" in first
    assert out["busyFile"].startswith(out["tempDir"]) and "dictum-busy" in out["busyFile"]
    assert "offline=1" in first                      # the rest of dictumEnvironment() is still there


def test_a_restart_waits_while_the_child_is_in_a_dictation_then_restarts(harness, sandbox):
    out = run(harness, sandbox, "supervisor-wait")
    assert out["busy"] == "true"
    assert out["termWhileBusy"] == "0"               # held off for as long as the file held its PID
    assert out["termAfterRelease"] == "1" and out["restarted"] == "true"


def test_a_busy_file_with_another_pid_does_not_hold_a_restart_up(harness, sandbox):
    out = run(harness, sandbox, "supervisor-stale")
    assert out["termed"] == "true" and out["restarted"] == "true"


def test_a_restart_waits_for_a_dictation_for_at_most_the_limit(harness, sandbox):
    out = run(harness, sandbox, "supervisor-cap")
    assert out["termed"] == "true"
    assert 0.9 <= float(out["after"]) < 2.5


def test_a_child_that_ignores_sigterm_is_killed_only_after_the_grace_period(harness, sandbox):
    out = run(harness, sandbox, "supervisor-grace")
    assert float(out["gap"]) >= 1.2                  # SIGKILL no sooner than killGrace after SIGTERM
    assert out["restarted"] == "true"
    assert leftover_children(sandbox) == []          # the restarted stubborn child ends with the harness


# ---- K1: quitting the app is Quit Dictum for the child; a settings restart keeps the model loaded

def test_quitting_the_app_sends_sigint_and_a_settings_restart_sends_sigterm(harness, sandbox):
    out = run(harness, sandbox, "supervisor-signals")
    assert out["restartTerm"] == "1" and out["restartInt"] == "0"      # the restart: SIGTERM only
    assert out["quitInt"] == "1" and out["quitTerm"] == "1"            # the quit added SIGINT, no SIGTERM
    assert out["gone"] == "true" and out["restarted"] == "true"
    assert leftover_children(sandbox) == []


def test_the_signal_the_window_sends_on_quit_is_the_one_dictum_treats_as_quit_dictum():
    import re
    import signal as sig

    from dictum import app

    source = (MACAPP / "Supervisor.swift").read_text()
    stop = source.split("func stop() {")[1].split("\n    }\n")[0]
    sent = re.findall(r"kill\(p\.processIdentifier, (SIG[A-Z]+)\)", stop)
    assert sent == ["SIGINT"]                                          # the quit path
    restart = source.split("func restart() {")[1].split("\n    /// Whether")[0]
    assert "kill(p.processIdentifier, SIGTERM)" in restart and "SIGINT" not in restart
    # what dictum runs on each: SIGINT is the real quit, SIGTERM the restart
    assert getattr(sig, sent[0]) == sig.SIGINT and app._on_sigint is not app._on_sigterm


def test_the_supervisor_defaults_are_15_minutes_and_15_seconds():
    source = (MACAPP / "Supervisor.swift").read_text()
    assert "maxBusyWait: TimeInterval = 15 * 60" in source
    assert "killGrace: TimeInterval = 15\n" in source


def test_the_settings_page_says_a_dictation_in_progress_finishes_first():
    views = (MACAPP / "Views.swift").read_text()
    assert "A dictation in progress finishes first." in views
    assert views.count("Self.restartNote") == 2             # the title's subtitle and the bottom note


# D3 across the two halves: the file the window watches is the one dictum's own busy.py keeps.
REAL_BUSY_CHILD = textwrap.dedent("""\
    #!/bin/sh
    # `.venv/bin/python -m dictum run` as far as the busy file goes: dictum's own busy.py, in a
    # dictation from the start until the window's SIGTERM
    D="$DICTUM_TEST_DIR"
    if [ "$3" != "run" ]; then exec "$FAKE_PY" "$DICTUM_FAKE" "$@"; fi
    echo "start $$ busyfile=$DICTUM_BUSY_FILE offline=$HF_HUB_OFFLINE" >> "$D/events.log"
    exec "$FAKE_PY" - "@SRC@" "$D" <<'PY'
    import os, signal, sys, time
    sys.path.insert(0, sys.argv[1])
    from dictum import busy

    def term(*_):
        with open(os.path.join(os.environ["DICTUM_TEST_DIR"], "events.log"), "a") as f:
            f.write("term\\n")
        busy.clear()
        os._exit(0)

    signal.signal(signal.SIGTERM, term)
    busy.clear()        # startup, as Dictum does
    busy.begin()        # the key went down
    parent = os.getppid()
    while os.getppid() == parent:       # never outlive the harness that started it
        time.sleep(0.1)
    PY
    """).replace("@SRC@", str(ROOT / "src"))


def test_the_window_holds_a_restart_while_dictums_own_busy_file_names_the_child(harness, sandbox):
    sandbox["python"].write_text(REAL_BUSY_CHILD)
    out = run(harness, sandbox, "supervisor-wait")
    assert out["busy"] == "true"                     # the PID busy.py writes is the child the window runs
    assert out["termWhileBusy"] == "0"
    assert out["termAfterRelease"] == "1" and out["restarted"] == "true"
    assert leftover_children(sandbox) == []


def test_the_window_and_dictum_agree_on_the_busy_file_and_the_timeouts():
    from dictum import app, busy, config
    from dictum.config import Config

    source = (MACAPP / "Supervisor.swift").read_text()
    assert f'environment["{busy.ENV}"] = busyFile' in source
    assert "maxBusyWait: TimeInterval = 15 * 60" in source and Config().hands_free_max_s < 15 * 60
    # a longer value is cut at load, so no hands-free recording can outlast the window's wait
    assert config.HANDS_FREE_MAX_LIMIT_S <= 15 * 60 - app.SIGTERM_GRACE_S
    config.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CONFIG_PATH.write_text("[hotkey]\nhands_free_max_s = 5000\n")
    assert Config.load().hands_free_max_s == config.HANDS_FREE_MAX_LIMIT_S
    assert "killGrace: TimeInterval = 15\n" in source and app.SIGTERM_GRACE_S < 15


# ---- D4: the Setup badge counts a cleanup problem only when no cleanup path is ready

NOT_READY = {"local": {"ready": False, "detail": "not ready: Ollama isn't running"},
             "claude": {"ready": False, "detail": "off"}, "api": {"ready": False, "detail": "none"}}


def test_the_setup_badge_counts_a_cleanup_problem_when_no_path_is_ready(harness, sandbox):
    sandbox["appdata"]["cleanup"] = NOT_READY
    assert run(harness, sandbox, "model-badge") == {"badge": "1", "problem": "true"}


def test_a_ready_rules_entry_is_not_a_problem_on_the_badge(harness, sandbox):
    sandbox["appdata"]["cleanup"] = {**NOT_READY, "rules": {"ready": True, "detail": "Rules only (this Mac has 8 GB)"}}
    assert run(harness, sandbox, "model-badge") == {"badge": "0", "problem": "false"}


def test_any_other_ready_path_is_not_a_problem_either(harness, sandbox):
    sandbox["appdata"]["cleanup"] = {**NOT_READY, "claude": {"ready": True, "detail": "OK if Claude Code is logged in (x)"}}
    assert run(harness, sandbox, "model-badge")["badge"] == "0"


def test_the_badge_still_counts_the_other_setup_problems_with_cleanup_fine(harness, sandbox):
    sandbox["appdata"]["speech"]["downloaded"] = False
    sandbox["appdata"]["cleanup"] = {**NOT_READY, "rules": {"ready": True, "detail": "Rules only"}}
    assert run(harness, sandbox, "model-badge")["badge"] == "1"


def test_a_ready_rules_row_shows_ready_and_the_paths_that_do_not_work_are_not_in_use_not_warnings(harness, sandbox):
    sandbox["appdata"]["cleanup"] = {**NOT_READY, "rules": {"ready": True, "detail": "Rules only (this Mac has 8 GB)"}}
    out = run(harness, sandbox, "model-rows")
    assert out["row-rules"] == "ready"
    assert out["row-local"] == out["row-claude"] == out["row-api"] == "notInUse"


def test_with_no_path_ready_the_rows_show_the_warning(harness, sandbox):
    sandbox["appdata"]["cleanup"] = NOT_READY
    out = run(harness, sandbox, "model-rows")
    assert out["row-local"] == "warning" and out["row-rules"] == "absent"


def test_a_ready_local_model_row_is_ready_and_the_rest_not_in_use(harness, sandbox):
    out = run(harness, sandbox, "model-rows")                         # the default fixture: local ready
    assert out["row-local"] == "ready" and out["row-claude"] == "notInUse"


def doctors_cleanup(monkeypatch, gb, models, **settings) -> dict:
    """The cleanup map dictum's own doctor sends in app-data, for a Mac with `gb` of memory."""
    from dictum import config, doctor

    monkeypatch.setattr(config, "physical_memory_bytes", lambda: gb * 2**30)
    return json.loads(json.dumps(doctor.cleanup_status(config.Config(**settings), models, None, False)))


def test_a_small_mac_shows_rules_only_once_and_no_cleanup_problem(harness, sandbox, monkeypatch):
    sandbox["appdata"]["cleanup"] = doctors_cleanup(monkeypatch, 8, None)
    assert run(harness, sandbox, "model-setup") == {"badge": "0", "problem": "false",
                                                    "rulesRow": "true", "localRow": "false"}


def test_a_big_mac_whose_model_is_not_pulled_still_shows_the_cleanup_problem(harness, sandbox, monkeypatch):
    sandbox["appdata"]["cleanup"] = doctors_cleanup(monkeypatch, 64, [])
    assert run(harness, sandbox, "model-setup") == {"badge": "1", "problem": "true",
                                                    "rulesRow": "false", "localRow": "true"}


def test_ai_cleanup_turned_off_is_no_problem_and_keeps_the_model_row(harness, sandbox, monkeypatch):
    sandbox["appdata"]["cleanup"] = doctors_cleanup(monkeypatch, 64, None, cleanup_enabled=False)
    assert run(harness, sandbox, "model-setup") == {"badge": "0", "problem": "false",
                                                    "rulesRow": "true", "localRow": "true"}


# ---- F1 / F11: the kept recording needs History on

def test_the_kept_recording_switch_reads_off_while_history_is_off(harness, sandbox):
    sandbox["appdata"]["settings"]["history"] = False
    assert run(harness, sandbox, "model-keeps") == {"history": "false", "crash": "true", "keeps": "false",
                                                           "switchEnabled": "false"}


def test_the_kept_recording_switch_follows_its_setting_while_history_is_on(harness, sandbox):
    assert run(harness, sandbox, "model-keeps")["keeps"] == "true"


def test_the_kept_recording_switch_is_usable_only_with_history_on(harness, sandbox):
    sandbox["appdata"]["settings"]["history"] = False
    assert run(harness, sandbox, "model-keeps")["switchEnabled"] == "false"
    sandbox["appdata"]["settings"]["history"] = True
    assert run(harness, sandbox, "model-keeps")["switchEnabled"] == "true"


def test_the_kept_recording_switch_is_wired_to_that_state():
    views = (MACAPP / "Views.swift").read_text()
    row = views.split('Toggle("Keep the last recording until it\'s pasted"')[1].split("\n")[:2]
    assert "isOn: keepFlag" in row[0] and ".disabled(!model.keepsRecordingSwitchEnabled)" in row[1]
    assert "get: { model.keepsLastRecording }" in views


# ---- S1: the Privacy footer says what turning History off does

def test_turning_history_off_in_the_window_deletes_what_the_footer_says_it_deletes_and_saves_no_more():
    from dictum import appdata, history
    from dictum.config import Config

    history.HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    (history.HISTORY_DIR / "history.jsonl").write_text('{"at": 1, "app": "x", "text": "hello"}\n')
    (history.HISTORY_DIR / "1.wav").write_bytes(b"RIFF")
    appdata.set_setting("history", "false")
    assert not (history.HISTORY_DIR / "history.jsonl").exists() and not list(history.HISTORY_DIR.glob("*.wav"))
    assert Config.load().history_enabled is False and appdata.recent(Config.load()) == []


def test_the_privacy_footer_wording_is_in_the_window():
    views = (MACAPP / "Views.swift").read_text()
    footer = views.split("} footer: {\n                Text(\"With the microphone off")[1].split("\n")[0]
    for said in ("Turning History off deletes every saved dictation and recording right away",
                 "saves no more", "Paste Last, Retry Last Recording and Redo Last As",
                 "needs History on"):
        assert said in footer, said


# ---- F2: permissions granted after Dictum started

def test_granting_the_last_permission_restarts_the_dictum_that_started_without_them(harness, sandbox):
    out = run(harness, sandbox, "model-grants")
    assert "Restarting Dictum" in out["toast"] and "permission" in out["toast"].lower()
    assert out["restarted"] == "true"
    assert out["starts"] == "2"                       # a second look at the same grants restarts nothing


def test_nothing_restarts_when_the_permissions_were_there_all_along(harness, sandbox):
    assert run(harness, sandbox, "model-grants-already")["starts"] == "1"


# ---- F7: a speech model that is not on this Mac yet

def test_a_failed_download_puts_the_old_model_back_and_the_picker_shows_it(harness, sandbox):
    (sandbox["dir"] / "download_fail").write_text("1")
    out = run(harness, sandbox, "model-speech")
    assert out == {"speech": "fluid", "pending": "none"}
    calls = [e for e in events(sandbox) if e.startswith("call")]
    assert calls[0].startswith("call app-set speech parakeet pending=yes")   # the switch is on record first
    assert calls[1].startswith("call warmup speech=parakeet") and "offline=" in calls[1]
    assert calls[2].startswith("call app-set speech fluid")


def test_a_finished_download_keeps_the_new_model_and_the_record_is_gone(harness, sandbox):
    assert run(harness, sandbox, "model-speech") == {"speech": "parakeet", "pending": "none"}


def test_quitting_mid_download_puts_the_old_model_back_at_the_next_launch(harness, sandbox):
    (sandbox["dir"] / "download_secs").write_text("8")
    assert run(harness, sandbox, "model-speech-interrupt")["pending"] == "kept"
    out = run(harness, sandbox, "model-relaunch")
    assert out["pending"] == "none" and out["speech"] == "fluid"
    assert "went back" in out["message"] and "Fluid" in out["message"]
    assert events(sandbox)[-1].startswith("call app-set speech fluid")


def test_the_next_launch_keeps_the_new_model_when_the_download_did_finish(harness, sandbox):
    (sandbox["dir"] / "download_secs").write_text("8")
    run(harness, sandbox, "model-speech-interrupt")
    (sandbox["dir"] / "parakeet_downloaded").write_text("1")      # the orphaned download got there
    out = run(harness, sandbox, "model-relaunch")
    assert out == {"message": "none", "pending": "none", "speech": "parakeet"}
    assert not [e for e in events(sandbox) if e.startswith("call app-set speech fluid")]


def test_a_launch_with_nothing_pending_changes_nothing(harness, sandbox):
    out = run(harness, sandbox, "model-relaunch")
    assert out["message"] == "none" and not [e for e in events(sandbox) if e.startswith("call")]


def test_a_restart_already_scheduled_does_not_fire_in_the_middle_of_a_model_download(harness, sandbox):
    (sandbox["dir"] / "download_secs").write_text("3")
    out = run(harness, sandbox, "model-defer")
    assert out["startsDuringDownload"] == "1"          # it would restart onto a model that is not there
    assert out["restarted"] == "true" and out["speech"] == "parakeet"


# ---- S2: Home shows the streak and the edit rate

def test_home_shows_the_streak_and_the_edit_rate_with_plain_labels(harness, sandbox):
    sandbox["appdata"]["stats"] = {"dictations": 40, "words": 900, "words_per_minute": 120.0, "time_saved_seconds": 600.0,
                                   "wait": {"p50": 0.8}, "streak": {"current": 5, "longest": 9},
                                   "edit_rate": {"checked": 25, "edited": 3, "rate": 0.12, "coverage": 0.6}}
    out = run(harness, sandbox, "model-tiles")
    assert out["tiles"] == "5|days in a row;12%|edited by hand after pasting"
    assert out["columns"] == "3"          # six tiles: two rows of three
    assert out["caption"] == "You changed 3 of the 25 dictations Dictum could check by hand after pasting."


def test_home_leaves_out_what_the_stats_do_not_have(harness, sandbox):
    sandbox["appdata"]["stats"] = {"dictations": 4, "streak": {"current": 0, "longest": 1}}
    out = run(harness, sandbox, "model-tiles")
    assert out["tiles"] == "" and out["caption"] == "none" and out["columns"] == "4"
    sandbox["appdata"]["stats"] = {"dictations": 4, "streak": {"current": 1, "longest": 1}}
    out = run(harness, sandbox, "model-tiles")
    assert out["tiles"] == "1|day in a row"
    assert out["columns"] == "5"          # five tiles in one row, not four and one alone


# ---- K4, K5: the Settings page notes

def test_formatting_says_live_typing_skips_these_rules_as_a_section_note():
    from dictum import menutext

    views = (MACAPP / "Views.swift").read_text()
    # the window's own name for live typing (the Text arrives picker), not the menu's
    assert 'static let formattingNote = "Text that arrives live, as you talk, skips these rules."' in views
    assert 'case ("typing", "live"): return "Live, as you talk (beta)"' in views
    formatting = views.split('Text("Formatting")')[1].split("Section {")[0]
    assert "} footer: {" in formatting and "Text(Self.formattingNote)" in formatting
    assert dict(menutext.FORMATTING_FOOTER[1:])["fmt_live_note"].lower() == "live typing skips these rules"


def test_a_mac_with_no_cleanup_model_gets_a_note_naming_what_needs_one(harness, sandbox):
    sandbox["appdata"]["local_model"] = ""
    out = run(harness, sandbox, "model-cleanup-note")
    assert out["localModel"] == ""
    assert "rules only" in out["note"] and "Full and Light" in out["note"] and "words on screen" in out["note"]
    assert "Setup" in out["note"] and "\n" not in out["note"]


def test_no_cleanup_note_with_a_model_with_claude_chosen_or_from_an_older_dictum(harness, sandbox):
    sandbox["appdata"]["local_model"] = "gemma4:e4b-mlx"
    assert run(harness, sandbox, "model-cleanup-note")["note"] == "none"
    sandbox["appdata"]["local_model"] = ""
    sandbox["appdata"]["settings"]["cleanup_backend"] = "max"      # Claude can clean there
    assert run(harness, sandbox, "model-cleanup-note")["note"] == "none"
    del sandbox["appdata"]["local_model"]
    sandbox["appdata"]["settings"]["cleanup_backend"] = "local"
    out = run(harness, sandbox, "model-cleanup-note")
    assert out["note"] == "none" and out["localModel"] == "nil"


def test_the_cleanup_note_names_only_switches_that_need_a_model_in_the_code():
    # Full/Light and the screen words reach only a model's prompt (control.hints, focus.build_hints);
    # "Clean up while you talk" is transcription in parts and runs on rules, so the note must not name it
    views = (MACAPP / "Views.swift").read_text()
    note = views.split("static func cleanupNote")[1].split("var body")[0]
    assert "Full and Light" in note and "words on screen" in note and "while you talk" not in note
