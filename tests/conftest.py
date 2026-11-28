"""Keep offline tests away from the real home folder and from this Mac's live state.

Every test that is not marked `live` runs with:
  - every file Dictum reads or writes moved into the test's own tmp_path (tests/test_isolation.py
    lists them; a new data path belongs in both places), and the Dictum checkout itself hidden
    from `dictum update`;
  - this Mac's state pinned: secure input off, no keys posted, no microphone, no System Settings
    panes, no restart helper, no NSWorkspace app lookups, no dictum-asr helper found.
A test that is about one of these sets it itself, after this fixture has run.
"""
import sys
import threading

import pytest
import Quartz
import sounddevice

from dictum import (asrhelper, busy, config, focus, history, injector, localclean, maxclean, meetings, permissions,
                    recorder, spool, update)


@pytest.fixture(autouse=True)
def isolate_offline_tests(tmp_path, monkeypatch, request):
    if request.node.get_closest_marker('live'):
        return
    # ---- files: ~/.config/dictum, ~/.local/share/dictum, ~/Library/Logs, ~/.cache
    monkeypatch.setattr(config, 'CONFIG_DIR', tmp_path / 'config')    # dictionary, instructions,
    monkeypatch.setattr(config, 'CONFIG_PATH', tmp_path / 'config' / 'config.toml')   # snippets, globe marker
    monkeypatch.setattr(config, 'KEY_PATH', tmp_path / 'missing-key')
    monkeypatch.setattr(config, 'LOG_PATH', tmp_path / 'logs' / 'dictum.log')    # stats, the menu digest
    monkeypatch.setattr(history, 'HISTORY_DIR', tmp_path / 'data')              # history, `dictum history`
    monkeypatch.setattr(spool, 'SPOOL_DIR', tmp_path / 'data' / 'spool')
    monkeypatch.setattr(meetings, 'MEETINGS_DIR', tmp_path / 'meetings')       # meeting folders
    monkeypatch.setattr(maxclean, 'DATA_DIR', tmp_path / 'cache')
    monkeypatch.setattr(localclean, 'HANDOVER_PATH', tmp_path / 'model-handover')
    monkeypatch.setattr(focus, 'APP_SUPPORT', tmp_path / 'Application Support')
    monkeypatch.setattr(update, 'repo_root', lambda: tmp_path / 'not-a-checkout')
    from huggingface_hub import constants as hf
    monkeypatch.setattr(hf, 'HF_HUB_CACHE', str(tmp_path / 'huggingface'))
    monkeypatch.setattr(hf, 'HF_HUB_OFFLINE', True)
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    monkeypatch.delenv('DICTUM_BUSY_FILE', raising=False)     # no test writes the app's busy file
    monkeypatch.delenv('DICTUM_LAUNCHER_PID', raising=False)  # no test is under Dictum.app: a stuck mic
    if 'dictum.app' in sys.modules:                           # must never reach os._exit
        monkeypatch.setattr(sys.modules['dictum.app'], '_ENDING', threading.Event())
        monkeypatch.setattr(sys.modules['dictum.app'], '_HOOKS_DONE', threading.Event())
    busy.reset()
    # the cleanup model a new config starts with depends on this Mac's memory: pin a big Mac
    monkeypatch.setattr(config, 'physical_memory_bytes', lambda: 64 * 2**30)

    # ---- this Mac's state
    # Any password dialog on this Mac turns secure input on, and the app then refuses to paste,
    # rewrite or send (2026-11-21: 11 tests failed while a system password prompt was open).
    monkeypatch.setattr(injector, 'secure_input_active', lambda: False)
    # never find (and so never start) a real dictum-asr helper from the user's installed app
    monkeypatch.setattr(asrhelper, 'default_search', lambda: [])
    # no test may ask NSWorkspace which apps are running: a test that wants a bundle ID passes
    # bundle_of itself
    monkeypatch.setattr(focus, 'bundle_id_of', lambda name: '')

    def no_real_settings(*args, **kwargs):
        raise AssertionError('Offline tests must not open System Settings or start the restart helper')
    monkeypatch.setattr(permissions, 'open_pane', no_real_settings)
    monkeypatch.setattr(update, 'start_restart_helper', no_real_settings)

    def no_real_keys(*args):
        raise AssertionError('Offline tests must mock CGEventPost; never type into the active app')
    monkeypatch.setattr(Quartz, 'CGEventPost', no_real_keys)

    # A real paste writes the user's clipboard and waits for an app to read it. Dry runs are
    # fine (they touch nothing); anything else must be mocked by the test.
    real_inject_checked = injector.inject_checked

    def no_real_paste(text, **kwargs):
        if kwargs.get('dry_run'):
            return real_inject_checked(text, **kwargs)
        raise AssertionError('Offline tests must mock injector.inject_checked; never touch the clipboard')
    monkeypatch.setattr(injector, 'inject_checked', no_real_paste)

    def no_real_mic(*args, **kwargs):
        raise AssertionError('Offline tests must mock sounddevice.InputStream; never open the real microphone')
    monkeypatch.setattr(sounddevice, 'InputStream', no_real_mic)


@pytest.fixture(autouse=True)
def stop_recorder_watchdogs(monkeypatch):
    """A recorder's watchdog thread outlives a test that forgets close(). Once monkeypatch has
    put the real sounddevice back, it would reopen the real microphone and hang the run at
    exit. Stop every watchdog a test started, before monkeypatch undoes anything (this fixture
    uses monkeypatch, so it is torn down first)."""
    opened = []
    real_open = recorder.Recorder.open

    def tracking_open(self, *args, **kwargs):
        opened.append(self)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(recorder.Recorder, 'open', tracking_open)
    yield
    for r in opened:
        r._closing.set()
        r._wake.set()
        if r._watch is not None and r._watch.is_alive():
            r._watch.join(5)
            assert not r._watch.is_alive(), 'a recorder watchdog is still running after its test'
