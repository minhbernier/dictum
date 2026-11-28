"""Permission prompts and the globe-key check. No Cocoa, no microphone, no real dialog."""
import re
from pathlib import Path

import pytest

from dictum import config, doctor, menutext, onboarding, permissions
from dictum.onboarding import Onboarding, Snapshot

SRC = Path(onboarding.__file__).parent
ALL_OK = Snapshot(accessibility=True, input_monitoring=True, tap_ok=True, mic="granted")


def keys(s):
    return [n.key for n in onboarding.missing_needs(s)]


def snap(**kw):
    return Snapshot(**{**ALL_OK.__dict__, **kw})


def test_everything_granted_needs_nothing():
    assert keys(ALL_OK) == []


@pytest.mark.parametrize('change,expected', [
    ({'mic': 'denied'}, ['microphone']),
    ({'accessibility': False}, ['accessibility']),
    ({'input_monitoring': False, 'tap_ok': False}, ['input_monitoring']),
])
def test_each_single_missing_permission(change, expected):
    assert keys(snap(**change)) == expected


def test_all_missing_in_order():
    assert keys(Snapshot(False, False, False, 'denied')) == ['microphone', 'accessibility', 'input_monitoring']


@pytest.mark.parametrize('mic', ['undetermined', 'unknown', 'restricted', 'granted'])
def test_mic_states_that_are_not_a_need(mic):
    assert keys(snap(mic=mic)) == []


def test_a_working_tap_counts_as_input_monitoring():
    assert keys(snap(input_monitoring=False, tap_ok=True)) == []


def test_screen_recording_is_never_asked_about():
    assert not any('screen' in k for n in onboarding.NEEDS.values() for k in (n.key, n.title.lower()))


def test_pane_urls():
    for key, name in (('microphone', 'Privacy_Microphone'), ('accessibility', 'Privacy_Accessibility'),
                      ('input_monitoring', 'Privacy_ListenEvent')):
        assert permissions.PANES[key].startswith('x-apple.systempreferences:') and name in permissions.PANES[key]
    assert set(onboarding.NEEDS) <= set(permissions.PANES)


def test_who():
    assert onboarding.who({}, launcher=True) == 'Dictum'
    assert onboarding.who({'TERM_PROGRAM': 'Apple_Terminal'}, launcher=False) == 'Terminal'
    assert onboarding.who({'TERM_PROGRAM': 'vscode'}, launcher=False) == 'Visual Studio Code'
    assert 'started Dictum from' in onboarding.who({}, launcher=False)


class Rig:
    def __init__(self, snapshots, answers, globe=None):
        self.snaps, self.answers, self.shown, self.opened, self.notes = list(snapshots), list(answers), [], [], []
        self.off = self.restarts = 0
        self.globe_state = globe
        self.ob = Onboarding(read=self.read, ask=self.ask, open_pane=self.opened.append,
                             notify=lambda t, m: self.notes.append(m), turn_off=self.turn_off,
                             offer_restart=self.restart, globe=lambda: self.globe_state)

    def read(self):
        return self.snaps.pop(0) if len(self.snaps) > 1 else self.snaps[0]

    def ask(self, title, msg, buttons):
        self.shown.append((title, msg, buttons))
        return self.answers.pop(0)

    def turn_off(self):
        self.off += 1

    def restart(self):
        self.restarts += 1


def test_a_fully_set_up_mac_sees_nothing():
    r = Rig([ALL_OK], [])
    assert r.ob.start() is False
    assert r.shown == [] and r.notes == [] and r.opened == []


def test_dialog_only_for_what_is_missing_and_opens_its_pane():
    r = Rig([snap(accessibility=False)], [0])
    assert r.ob.start() is True
    assert len(r.shown) == 1 and 'Accessibility' in r.shown[0][0] and r.opened == ['accessibility']
    assert r.shown[0][2] == [onboarding.SETTINGS, onboarding.NOT_NOW, onboarding.NEVER]


def test_each_permission_is_asked_once_per_launch():
    r = Rig([snap(accessibility=False)], [1])           # Not Now
    assert r.ob.start() is False and r.opened == []
    assert r.ob.start() is False and len(r.shown) == 1  # never asked again this launch


def test_dont_ask_again_turns_the_prompts_off_and_stops():
    r = Rig([Snapshot(False, False, False, 'denied')], [2])
    r.ob.start()
    assert r.off == 1 and len(r.shown) == 1


def test_poll_notifies_when_granted_and_stops():
    r = Rig([snap(accessibility=False), snap(accessibility=False), ALL_OK], [0])
    r.ob.start()
    assert r.ob.poll() is False and r.notes == []
    assert r.ob.poll() is True and r.notes == ['All set: hold the key and talk'] and r.restarts == 0


def test_poll_offers_a_restart_for_input_monitoring_and_mic():
    r = Rig([snap(input_monitoring=False, tap_ok=False), ALL_OK], [0])
    r.ob.start()
    assert r.ob.poll() is True and r.restarts == 1 and r.notes == []


def test_declined_need_is_not_all_set_and_a_dead_tap_offers_restart():
    # Accessibility opened, Input Monitoring declined; the tap never started.
    r = Rig([Snapshot(False, False, False, 'granted'), Snapshot(True, False, False, 'granted')], [0, 1])
    r.ob.start()
    assert r.ob.poll() is True
    assert r.restarts == 1 and 'All set: hold the key and talk' not in r.notes


def test_dead_tap_with_only_accessibility_missing_offers_restart():
    r = Rig([snap(accessibility=False, input_monitoring=True, tap_ok=False), snap(input_monitoring=True, tap_ok=False)], [0])
    r.ob.start()
    assert r.ob.poll() is True and r.restarts == 1 and r.notes == []


def test_mic_denied_after_start_is_not_all_set():
    r = Rig([snap(accessibility=False, mic='undetermined'), snap(mic='denied')], [0])
    r.ob.start()
    assert r.ob.poll() is True and r.restarts == 0
    assert 'All set: hold the key and talk' not in r.notes and 'Microphone' in r.notes[0]


def test_poll_keeps_waiting_while_an_opened_need_is_missing():
    r = Rig([snap(accessibility=False), snap(accessibility=False, mic='denied')], [0])
    r.ob.start()
    assert r.ob.poll() is False and r.notes == [] and r.restarts == 0


def test_poll_gives_up_after_ten_minutes():
    r = Rig([snap(accessibility=False)], [0])
    r.ob.start()
    results = [r.ob.poll() for _ in range(onboarding.POLL_MAX)]
    assert results[-1] is True and not any(results[:-1])


def test_messages_have_no_dictated_text_machinery():
    src = (SRC / 'onboarding.py').read_text()
    assert not re.search(r'from \.(pipeline|history|cleaner|controller)|import (pipeline|history)', src)
    assert 'permission_prompts' in (SRC / 'app.py').read_text()


def test_onboarding_only_reachable_when_the_config_switch_is_on():
    app = (SRC / 'app.py').read_text()
    gate = re.search(r'if self\.config\.permission_prompts:\s*[^\n]*\n\s*self\._onboarding_timer', app)
    assert gate, 'the onboarding timer must sit directly under the permission_prompts check'
    assert app.count('_start_onboarding') == 2          # the definition and the one gated timer


# ---- globe key ----

class FakeGlobe:
    def __init__(self, value):
        self.value, self.label, self.steals_fn = value, permissions.GLOBE_ACTIONS.get(value, 'x'), bool(value)


def patch_pref(monkeypatch, value):
    import Foundation
    monkeypatch.setattr(Foundation, 'CFPreferencesAppSynchronize', lambda d: None)
    monkeypatch.setattr(Foundation, 'CFPreferencesCopyAppValue', lambda k, d: value)


def test_missing_globe_key_is_fine(monkeypatch):
    patch_pref(monkeypatch, None)          # the author's Mac: the key does not exist and fn works
    state = permissions.globe_key_setting()
    assert state.value is None and not state.steals_fn
    assert permissions.globe_conflict('fn') is None


def test_do_nothing_is_fine(monkeypatch):
    patch_pref(monkeypatch, 0)
    assert permissions.globe_conflict('fn') is None


@pytest.mark.parametrize('value,label', [(1, 'Change Input Source'), (2, 'Show Emoji & Symbols'), (3, 'Start Dictation')])
def test_explicit_actions_conflict_only_for_the_fn_hotkey(monkeypatch, value, label):
    patch_pref(monkeypatch, value)
    state = permissions.globe_conflict('fn')
    assert state.label == label and state.steals_fn
    assert permissions.globe_conflict('right_cmd') is None


def test_unreadable_or_odd_values_never_warn(monkeypatch):
    patch_pref(monkeypatch, 'garbage')
    assert permissions.globe_key_setting() is None and permissions.globe_conflict('fn') is None
    patch_pref(monkeypatch, 99)
    assert permissions.globe_conflict('fn') is None


def test_real_read_returns_without_raising():
    state = permissions.globe_key_setting()
    assert state is None or isinstance(state, permissions.GlobeState)


def test_globe_notification_is_one_time_non_modal_and_never_a_dialog():
    r = Rig([ALL_OK], [], globe=FakeGlobe(2))
    r.ob.start()
    r.ob.start()
    assert len(r.notes) == 1 and 'Show Emoji & Symbols' in r.notes[0] and r.shown == []
    assert (config.CONFIG_DIR / 'globe-notified').read_text().strip() == '2'


def test_globe_notification_again_when_the_setting_changes():
    r = Rig([ALL_OK], [], globe=FakeGlobe(2))
    r.ob.start()
    r.globe_state = FakeGlobe(3)
    r.ob.start()
    assert len(r.notes) == 2


def test_no_globe_notification_when_fine():
    r = Rig([ALL_OK], [], globe=None)
    r.ob.start()
    assert r.notes == []


def test_check_all_prints_the_globe_line_and_ignores_it_in_the_result(monkeypatch, capsys):
    monkeypatch.setattr(permissions, 'accessibility_trusted', lambda prompt=False: True)
    monkeypatch.setattr(permissions, 'input_monitoring_granted', lambda: True)
    monkeypatch.setattr(permissions, 'microphone_ok', lambda: (True, ''))
    monkeypatch.setattr(permissions, 'microphone_status', lambda: 'granted')
    monkeypatch.setattr(permissions, 'globe_key_setting', lambda: permissions.GlobeState(2, 'Show Emoji & Symbols', True))
    assert permissions.check_all(hotkey='fn') is True
    out = capsys.readouterr().out
    assert doctor.line("globe key", "NOT SET (it is 'Show Emoji & Symbols')") in out
    monkeypatch.setattr(permissions, 'globe_key_setting', lambda: permissions.GlobeState(None, 'not changed from the macOS default', False))
    permissions.check_all(hotkey='fn')
    assert doctor.line("globe key", "OK") in capsys.readouterr().out
    permissions.check_all(hotkey='right_cmd')
    assert 'globe key' not in capsys.readouterr().out


def test_a_denied_microphone_fails_the_check(monkeypatch):
    monkeypatch.setattr(permissions, 'accessibility_trusted', lambda prompt=False: True)
    monkeypatch.setattr(permissions, 'input_monitoring_granted', lambda: True)
    monkeypatch.setattr(permissions, 'microphone_ok', lambda: (True, 'capture stream opened'))
    monkeypatch.setattr(permissions, 'microphone_status', lambda: 'denied')
    assert permissions.check_all(verbose=False) is False


def test_microphone_status_is_unknown_not_an_exception_when_avfoundation_fails(monkeypatch):
    import objc
    def boom(*a, **k):
        raise RuntimeError('no AVFoundation')
    monkeypatch.setattr(objc, 'loadBundle', boom)
    monkeypatch.setattr(permissions, '_AV_DEVICE', None)
    assert permissions.microphone_status() == 'unknown'


def test_microphone_status_loads_avfoundation_once_and_without_a_class_scan(monkeypatch):
    import objc

    loads = []

    class Device:
        @staticmethod
        def authorizationStatusForMediaType_(kind):
            assert kind == 'soun'
            return 2

    monkeypatch.setattr(objc, 'loadBundle', lambda *a, **k: loads.append(k))
    monkeypatch.setattr(objc, 'lookUpClass', lambda name: Device)
    monkeypatch.setattr(permissions, '_AV_DEVICE', None)
    assert [permissions.microphone_status() for _ in range(3)] == ['denied'] * 3
    assert len(loads) == 1 and loads[0].get('scan_classes') is False


def test_the_real_microphone_status_loads_the_framework_only_once(monkeypatch):
    """It was ~75 ms a call because every call loaded AVFoundation, on the main thread. Counting
    loads says the same as a stopwatch and does not fail on a busy machine."""
    import objc

    real, loads = objc.loadBundle, []
    monkeypatch.setattr(objc, 'loadBundle', lambda *a, **k: (loads.append(1), real(*a, **k))[1])
    monkeypatch.setattr(permissions, '_AV_DEVICE', None)
    for _ in range(6):
        permissions.microphone_status()
    assert len(loads) <= 1


# ---- config switch and menu ----

def test_permission_prompts_defaults_on_round_trips_and_old_files_load(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'CONFIG_DIR', tmp_path)
    monkeypatch.setattr(config, 'CONFIG_PATH', tmp_path / 'config.toml')
    assert config.Config.load().permission_prompts is True
    (tmp_path / 'config.toml').write_text('[hotkey]\nkey = "fn"\n')
    assert config.Config.load().permission_prompts is True
    cfg = config.Config.load()
    cfg.permission_prompts = False
    cfg.save()
    assert 'permission_prompts = false' in (tmp_path / 'config.toml').read_text()
    assert config.Config.load().permission_prompts is False


def test_update_row_is_in_settings_not_top():
    assert ('update', 'Check for Updates…') in [r for r in menutext.SETTINGS if r]
    assert 'update' not in [r[0] for r in menutext.TOP if r]
    assert '"update"' in (SRC / 'app.py').read_text()


# ---- Dictum.app: the window's Setup page is the onboarding; a terminal run keeps the dialogs ----

def _app_for_onboarding(monkeypatch, launcher, snapshot):
    from types import SimpleNamespace

    from dictum import app as app_mod

    shown, panes = [], []
    monkeypatch.setattr(app_mod, 'launcher_pid', lambda: 4242 if launcher else 0)
    monkeypatch.setattr(app_mod.dialogs, 'ask', lambda *a: shown.append(a) or 1)
    monkeypatch.setattr(app_mod.permissions, 'open_pane', panes.append)
    monkeypatch.setattr(app_mod.permissions, 'globe_conflict', lambda key: None)

    class Timer:
        def __init__(self, *a):
            pass

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(app_mod.rumps, 'Timer', Timer)
    fake = SimpleNamespace(_permission_snapshot=lambda: snapshot, config=SimpleNamespace(hotkey_key='fn'),
                           _turn_off_prompts=lambda: None, _offer_restart=lambda: shown.append('restart'))
    app_mod.DictumApp._start_onboarding(fake, Timer())
    return fake, shown, panes


def test_under_dictum_app_the_alert_dialogs_are_skipped(monkeypatch):
    fake, shown, panes = _app_for_onboarding(monkeypatch, True, Snapshot(False, False, False, 'denied'))
    assert shown == [] and panes == []
    assert not hasattr(fake, '_onboarding_poll')        # nothing is polled either


def test_from_a_terminal_the_alert_dialogs_still_show(monkeypatch):
    fake, shown, panes = _app_for_onboarding(monkeypatch, False, Snapshot(False, False, False, 'denied'))
    assert [t for t, _m, _b in shown] and 'Microphone' in shown[0][0]
    assert len(shown) == 3                                 # microphone, accessibility, input monitoring


def test_the_startup_accessibility_prompt_is_left_to_the_setup_page_under_dictum_app():
    src = (SRC / 'app.py').read_text()
    assert 'accessibility_trusted(prompt=launcher_pid() == 0)' in src


def test_the_globe_notice_still_comes_under_dictum_app(monkeypatch):
    r = Rig([ALL_OK], [], globe=FakeGlobe(1))
    r.ob.start_without_dialogs()
    assert r.shown == [] and len(r.notes) == 1 and 'globe key' in r.notes[0]
