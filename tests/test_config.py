import pytest

from dictum import config as config_mod
from dictum.config import Config


def patch_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")


def test_default_method_is_paste(monkeypatch, tmp_path):
    """Paste is the mode that is measured and tuned; live typing is opt-in."""
    patch_paths(monkeypatch, tmp_path)
    assert Config.load().injection_method == "paste"
    assert Config.load().injection_method == "paste"  # round-trips through the written file


def test_unknown_method_becomes_paste(monkeypatch, tmp_path):
    patch_paths(monkeypatch, tmp_path)
    (tmp_path / "config.toml").write_text('[injection]\nmethod = "telepathy"\n')
    assert Config.load().injection_method == "paste"


def test_claude_code_is_the_written_name_and_max_still_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    for spelled in ("claude-code", "max"):
        (tmp_path / "config.toml").write_text(
            f'[cleanup]\nbackend = "{spelled}"\npolish_backend = "{spelled}"\n')
        cfg = config_mod.Config.load()
        assert cfg.cleanup_backend == "max" and cfg.polish_backend == "max"
    cfg.save()
    text = (tmp_path / "config.toml").read_text()
    assert 'backend = "claude-code"' in text and 'polish_backend = "claude-code"' in text
    assert '"max"' not in text.split("[cleanup]")[1].split("max_model")[0]


def test_a_config_without_newer_lines_gets_todays_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    (tmp_path / "config.toml").write_text("[hotkey]\nkey = \"fn\"\n")
    cfg = config_mod.Config.load()
    assert cfg.cleanup_backend == "local"                 # nothing leaves the Mac by default
    assert cfg.cleanup_model == config_mod.API_MODEL == config_mod.Config().cleanup_model
    assert (cfg.stt_backend, cfg.stt_model) == ("fluid", config_mod.FLUID_MODEL)


def test_new_installs_get_fluid_speech_pro_and_existing_configs_keep_their_model(tmp_path, monkeypatch):
    patch_paths(monkeypatch, tmp_path)
    fresh = Config.load()                                      # first run: no file yet
    assert (fresh.stt_backend, fresh.stt_model) == ("fluid", config_mod.FLUID_MODEL)
    written = (tmp_path / "config.toml").read_text()
    assert 'backend = "fluid"' in written and f'model = "{config_mod.FLUID_MODEL}"' in written
    (tmp_path / "config.toml").write_text(
        '[stt]\nbackend = "parakeet"\nmodel = "mlx-community/parakeet-tdt-0.6b-v2"\n')
    kept = Config.load()                                       # an update never switches anyone's model
    assert (kept.stt_backend, kept.stt_model) == ("parakeet", "mlx-community/parakeet-tdt-0.6b-v2")


def test_the_mic_rests_by_default_and_keep_mic_on_round_trips(tmp_path, monkeypatch):
    patch_paths(monkeypatch, tmp_path)
    assert Config.load().keep_mic_on is False                  # macOS shows the mic only while in use
    (tmp_path / "config.toml").write_text("[audio]\nkeep_mic_on = true\n")
    cfg = Config.load()
    assert cfg.keep_mic_on is True
    cfg.save()
    assert "keep_mic_on = true" in (tmp_path / "config.toml").read_text()


def test_a_small_mac_starts_with_the_small_local_model():
    from dictum.config import LOCAL_MODEL, LOCAL_MODEL_SMALL, default_local_model

    assert default_local_model(8 * 2**30) == ""
    assert default_local_model(16 * 2**30) == LOCAL_MODEL_SMALL
    assert default_local_model(18 * 2**30) == LOCAL_MODEL_SMALL
    assert default_local_model(24 * 2**30) == LOCAL_MODEL
    assert default_local_model(64 * 2**30) == LOCAL_MODEL
    assert default_local_model() in (LOCAL_MODEL, LOCAL_MODEL_SMALL)


def test_a_chosen_local_model_is_kept_whatever_the_memory(tmp_path, monkeypatch):
    from dictum import config

    monkeypatch.setattr(config, "default_local_model", lambda memory_bytes=None: "small")
    cfg = config.Config.load()               # first run: written with this Mac's default
    assert cfg.local_model == "small"
    cfg.local_model = "gemma4:e4b-mlx"
    cfg.save()
    assert config.Config.load().local_model == "gemma4:e4b-mlx"


def test_learn_gate_and_notice_round_trip_and_bad_values_fall_back(tmp_path, monkeypatch):
    patch_paths(monkeypatch, tmp_path)
    config = config_mod
    cfg = config.Config.load()
    assert (cfg.learn_gate, cfg.learn_notice) == ("sound", "pill")
    cfg.learn_gate, cfg.learn_notice = "loose", "both"
    cfg.save()
    again = config.Config.load()
    assert (again.learn_gate, again.learn_notice) == ("loose", "both")
    config.CONFIG_PATH.write_text('[cleanup]\nlearn_gate = "nope"\nlearn_notice = "shout"\n')
    bad = config.Config.load()
    assert (bad.learn_gate, bad.learn_notice) == ("sound", "pill")


def test_reliability_keys_default_and_round_trip(tmp_path, monkeypatch):
    patch_paths(monkeypatch, tmp_path)
    cfg = Config.load()
    assert (cfg.crash_recovery, cfg.mic_warnings) == (True, True)
    assert (cfg.drop_near_silent, cfg.rescue_names) == (False, False)      # the two that change what lands
    (tmp_path / "config.toml").write_text(
        "[audio]\ncrash_recovery = false\nmic_warnings = false\ndrop_near_silent = true\n"
        "[cleanup]\nrescue_names = true\n")
    cfg = Config.load()
    assert (cfg.crash_recovery, cfg.mic_warnings, cfg.drop_near_silent, cfg.rescue_names) == (
        False, False, True, True)
    cfg.save()
    text = (tmp_path / "config.toml").read_text()
    for line in ("crash_recovery = false", "mic_warnings = false", "drop_near_silent = true",
                 "rescue_names = true"):
        assert line in text
    again = Config.load()
    assert (again.crash_recovery, again.drop_near_silent, again.rescue_names) == (False, True, True)


def test_ane_helper_and_locale_round_trip_and_are_documented_in_the_template(tmp_path):
    from dictum.config import Config

    cfg = Config()
    assert (cfg.stt_ane_helper, cfg.stt_locale, cfg.stt_backend) == ("", "", "fluid")
    cfg.stt_ane_helper, cfg.stt_locale, cfg.stt_backend = "/x/dictum-asr", "en-US", "parakeet-ane"
    cfg.save()
    back = Config.load()
    assert (back.stt_ane_helper, back.stt_locale, back.stt_backend) == ("/x/dictum-asr", "en-US", "parakeet-ane")
    text = config_mod.CONFIG_PATH.read_text()
    assert '"parakeet-ane"' in text and "ane_helper =" in text and "locale =" in text


def test_formatting_symbols_and_times_are_on_by_default_the_rest_off_and_round_trip(tmp_path, monkeypatch):
    from dictum import spoken

    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    cfg = Config.load()                                   # writes the template
    on = {"symbols", "times"}
    assert "paste mode only" in (tmp_path / "config.toml").read_text()      # live typing never runs the rules
    assert cfg.format_rules() == spoken.Rules(symbols=True, times=True)
    assert {n for n in spoken.RULE_NAMES if getattr(cfg.format_rules(), n)} == on
    text = (tmp_path / "config.toml").read_text()
    assert "[format]" in text and all(f"\n{n} = {str(n in on).lower()}" in text for n in spoken.RULE_NAMES)
    cfg.format_times = False
    cfg.format_technical = True
    cfg.save()
    again = Config.load()
    assert again.format_symbols and not again.format_times and again.format_technical and not again.format_lists
    assert not again.format_rules().times and again.format_rules().technical


def test_a_config_with_a_format_section_turns_those_rules_on(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    (tmp_path / "config.toml").write_text("[format]\nsymbols = true\nlists = true\n")
    r = Config.load().format_rules()
    assert r.symbols and r.lists and r.times and not r.email_layout     # times keeps its default
    from dictum import spoken

    (tmp_path / "config.toml").write_text("[format]\nsymbols = false\ntimes = false\n")
    assert not any(getattr(Config.load().format_rules(), n) for n in spoken.RULE_NAMES)


@pytest.mark.parametrize("value", ['"false"', "0", '"off"', '"No"'])
def test_a_hand_written_false_or_zero_in_format_means_off_even_for_the_rules_on_by_default(tmp_path, monkeypatch, value):
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    (tmp_path / "config.toml").write_text(f"[format]\nsymbols = {value}\ntimes = {value}\n")
    cfg = Config.load()
    assert cfg.format_symbols is False and cfg.format_times is False


def test_an_unreadable_format_value_keeps_the_default(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    (tmp_path / "config.toml").write_text('[format]\nsymbols = "maybe"\ndates = []\n')
    cfg = Config.load()
    assert cfg.format_symbols is True and cfg.format_dates is False


# ---- the whole file: every key round-trips, is documented, and a bad value falls back

import dataclasses  # noqa: E402
import logging  # noqa: E402
import re  # noqa: E402
import tomllib  # noqa: E402

NOT_DEFAULT = {      # a valid value other than the default, for settings with a fixed set of values
    "hotkey_key": "right_cmd", "command_key": "", "stt_backend": "parakeet-ane", "stt_quantize_bits": 4,
    "cleanup_level": "light", "ai_apps_level": "raw", "cleanup_backend": "max", "polish_backend": "max",
    "learn_gate": "loose", "learn_notice": "both", "style_personal": "excited", "style_work": "formal",
    "style_email": "very casual", "style_other": "casual", "injection_method": "live",
    "redo_unreadable": "clipboard", "overlay_theme": "mint", "pill_position": "top",
    "polish_unverified_apps": ["Zed", "Nova"],
    "apps": {"Code": {"level": "light"}, "com.apple.mail": {"level": "raw", "style": "formal"}},
    "input_device": 'Mic "Pro" \\ é\x7f',          # quotes, a backslash, non-ASCII and DEL survive
}


def every_key_changed() -> Config:
    cfg = Config()
    for f in dataclasses.fields(Config):
        old = getattr(cfg, f.name)
        if f.name in NOT_DEFAULT:
            new = NOT_DEFAULT[f.name]
        elif isinstance(old, bool):
            new = not old
        elif isinstance(old, int):
            new = old + 3
        elif isinstance(old, float):
            new = old + 0.25
        else:
            new = old + "-changed"
        assert new != old, f.name
        setattr(cfg, f.name, new)
    for name, file in (("dictionary_path", "words.txt"), ("instructions_path", "notes.md"),
                       ("stt_ane_helper", "dictum-asr")):       # files inside the test's own folder
        setattr(cfg, name, str(config_mod.CONFIG_DIR / file))
    return cfg


def test_a_config_with_every_key_changed_round_trips():
    cfg = every_key_changed()
    cfg.save()
    assert Config.load() == cfg
    # one line per setting ([apps] is one table), nothing else in the sections
    data = tomllib.loads(config_mod.CONFIG_PATH.read_text())
    written = sum(len(table) for name, table in data.items() if name != "apps")
    assert written == len(dataclasses.fields(Config)) - 1 and data["apps"] == cfg.apps


def test_every_line_of_the_file_says_what_it_does():
    Config().save()
    lines = config_mod.CONFIG_PATH.read_text().splitlines()
    assert lines[0].startswith("# Dictum's settings")
    sections = [ln for ln in lines if ln.startswith("[")]
    assert [s.split("]")[0] + "]" for s in sections] == [
        "[hotkey]", "[audio]", "[stt]", "[cleanup]", "[styles]", "[apps]", "[format]", "[injection]",
        "[history]", "[ui]"]
    in_apps = False
    for before, line in zip(lines, lines[1:]):
        if line.startswith("["):
            in_apps = line.startswith("[apps]")
            continue
        if re.match(r"\w+ = ", line) and not in_apps:
            assert "#" in line or before.startswith("#"), line


BAD = """\
[hotkey]
key = "caps_lock"
hold_threshold_ms = "180"
command_key = 5
hands_free = "yes"
hands_free_max_s = 0
raw_shift = 1
[audio]
input_device = 3
max_seconds = -1
keep_mic_on = "true"
crash_recovery = "false"
mic_warnings = 0
drop_near_silent = "on"
[stt]
backend = "whisper-xl"
model = ["x"]
quantize_bits = true
ane_helper = false
locale = 7
keep_warm_minutes = "ten"
[cleanup]
enabled = "no"
level = "extreme"
backend = "gpt"
local_model = 4
local_url = false
local_timeout_s = 0
skip_model_max_words = 2.5
drop_empty = "false"
ai_apps_level = 3
instructions_path = 1
max_model = 2
max_pool_size = 0
model = true
timeout_s = "4"
max_tokens = 0
dictionary_path = []
auto_learn = "sure"
learn_gate = "nope"
learn_notice = "shout"
raw_keeps_dictionary = "false"
read_screen = 1
rescue_names = "yes"
tag_files = 0
press_enter = "true"
live_polish = "y"
polish_while_talking = 1
polish_on_release = 0
polish_backend = "gpt"
polish_punctuation = "no"
polish_timeout_s = -4
polish_unverified_apps = "Code"
return_wait_cap_s = "3"
transform_timeout_s = 0
generate = "true"
generate_max_words = "lots"
generate_context_chars = -1
[styles]
personal = "shouty"
work = 1
email = "Formal "
other = false
[apps]
"Code" = "light"
[format]
symbols = "true"
times = 1
dates = "perhaps"
lists = 0
email_layout = "sometimes"
spoken_punctuation = []
technical = "false"
[injection]
method = "telepathy"
in_parts = "true"
restore_delay_ms = -5
edit_key_ms = "0"
chunked_insert = 1
[history]
enabled = "true"
keep_audio = -1
redo_unreadable = "print"
[ui]
overlay = "true"
overlay_theme = "neon"
overlay_words = 1
pill_position = "middle"
sounds = "loud"
mute_while_dictating = "no"
menu_stats = 0
permission_prompts = "false"
"""


def test_a_bad_value_anywhere_falls_back_to_its_default_with_a_warning(caplog):
    config_mod.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config_mod.CONFIG_PATH.write_text(BAD)
    keys = re.findall(r"^(\w+) = ", BAD, re.MULTILINE)
    with caplog.at_level(logging.WARNING, logger="dictum"):
        cfg = Config.load()
    assert cfg == Config()                    # every setting at its default
    warned = caplog.text
    missed = [k for k in keys if k not in ("Code",) and f".{k} " not in warned and f".{k}=" not in warned]
    assert missed == [] and "apps.Code" in warned


def test_a_file_with_unknown_or_misplaced_tables_still_loads():
    config_mod.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config_mod.CONFIG_PATH.write_text('cleanup = 5\nui = "x"\n[nonsense]\nx = 1\n[audio]\nnot_a_key = true\n')
    assert Config.load() == Config()


def test_the_choices_config_accepts_are_the_ones_the_app_knows():
    from dictum import hotkey, overlay
    from dictum.transcriber import make_transcriber

    assert set(config_mod.HOTKEYS) == set(hotkey.KEY_SPECS)
    assert set(config_mod.THEMES) == set(overlay.THEMES) and config_mod.POSITIONS == overlay.POSITIONS
    for backend in config_mod.STT_BACKENDS:          # each builds (nothing loads until a dictation)
        assert make_transcriber(backend, config_mod.FLUID_MODEL) is not None
    with pytest.raises(ValueError):
        make_transcriber("whisper-xl", config_mod.FLUID_MODEL)


# ---- a menu save keeps what the person wrote (U3) ---------------------------------------------

HAND_EDITED = '''# my notes
[hotkey]
key = "right_cmd"
my_future_key = 7

[cleanup]
level = "light"
cleanup_note = "kept"

[apps]
"com.microsoft.VSCode" = { level = "light" }
Messages = { style = "very casual" }

[my_own_section]
colour = "teal"
sizes = [1, 2]
nested = { a = 1, b = "two" }
'''


def test_saving_from_the_menu_keeps_values_apps_and_unknown_keys(monkeypatch, tmp_path):
    patch_paths(monkeypatch, tmp_path)
    (tmp_path / "config.toml").write_text(HAND_EDITED)
    cfg = Config.load()
    cfg.sounds = False                 # a menu switch
    cfg.save()
    import tomllib
    data = tomllib.loads((tmp_path / "config.toml").read_text())
    assert data["hotkey"]["key"] == "right_cmd" and data["hotkey"]["my_future_key"] == 7
    assert data["cleanup"]["level"] == "light" and data["cleanup"]["cleanup_note"] == "kept"
    assert data["apps"] == {"com.microsoft.VSCode": {"level": "light"}, "Messages": {"style": "very casual"}}
    assert data["my_own_section"] == {"colour": "teal", "sizes": [1, 2], "nested": {"a": 1, "b": "two"}}
    assert data["ui"]["sounds"] is False
    again = Config.load()
    again.save()                        # saving twice changes nothing
    assert tomllib.loads((tmp_path / "config.toml").read_text()) == data


def test_the_template_header_says_comments_are_rewritten():
    assert "comments" in config_mod._TEMPLATE.split("[hotkey]")[0]


# ---- [apps] written with an unquoted bundle ID (U4) -------------------------------------------

def test_an_unquoted_bundle_id_in_apps_is_accepted(monkeypatch, tmp_path):
    patch_paths(monkeypatch, tmp_path)
    (tmp_path / "config.toml").write_text(
        '[apps]\ncom.apple.Safari = "light"\ncom.apple.mail = { level = "raw", style = "formal" }\n'
        '"com.x.Y" = { level = "light" }\nbroken.thing = 5\n')
    assert Config.load().apps == {
        "com.apple.Safari": {"level": "light"},
        "com.apple.mail": {"level": "raw", "style": "formal"},
        "com.x.Y": {"level": "light"}}


def test_an_apps_entry_that_cannot_be_used_is_named_in_the_log(monkeypatch, tmp_path, caplog):
    patch_paths(monkeypatch, tmp_path)
    (tmp_path / "config.toml").write_text('[apps]\ncom.apple.Safari = 5\n')
    with caplog.at_level(logging.WARNING, logger="dictum"):
        assert Config.load().apps == {}
    assert "com.apple.Safari" in caplog.text


# ---- a syntax error in the file (U5) ----------------------------------------------------------

def test_a_syntax_error_starts_on_the_defaults_and_never_writes_the_file(monkeypatch, tmp_path):
    patch_paths(monkeypatch, tmp_path)
    broken = '[hotkey]\nkey = "fn"\n[cleanup\nlevel = "light"\n'
    (tmp_path / "config.toml").write_text(broken)
    cfg = Config.load()
    assert cfg.hotkey_key == "fn" and cfg.cleanup_level == "full"
    assert "line 3" in cfg.config_error
    told = []
    cfg.on_unsaved = lambda: told.append(1)
    cfg.sounds = False
    cfg.save()
    cfg.save()
    assert (tmp_path / "config.toml").read_text() == broken
    assert cfg.sounds is False and told == [1]       # applies to this run; the notice is said once


def test_a_syntax_error_is_in_dictum_check(monkeypatch, tmp_path, capsys):
    from dictum import doctor
    patch_paths(monkeypatch, tmp_path)
    (tmp_path / "config.toml").write_text('[hotkey\n')
    monkeypatch.setattr(doctor, "ollama_models", lambda url, timeout=1.0: None)
    monkeypatch.setattr(doctor, "claude_cli", lambda: None)
    monkeypatch.setattr(doctor, "mic_report", lambda cfg, test_clip=False: [])
    import dictum.asrhelper as ah
    monkeypatch.setattr(ah, "doctor_lines", lambda cfg: [])
    doctor.report()
    out = capsys.readouterr().out
    assert "config.toml" in out and "line 1" in out and "defaults" in out


def test_the_windows_app_set_refuses_while_the_file_cannot_be_read(monkeypatch, tmp_path):
    from dictum import appdata
    patch_paths(monkeypatch, tmp_path)
    (tmp_path / "config.toml").write_text('[hotkey\n')
    with pytest.raises(ValueError, match="syntax error"):
        appdata.set_setting("sounds", "false")
    assert (tmp_path / "config.toml").read_text() == '[hotkey\n'


def test_the_new_dictionary_file_does_not_say_claude_is_involved(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from dictum import app as app_mod
    cfg = Config()
    monkeypatch.setattr(Config, "dictionary_file", lambda self: tmp_path / "dict.txt")
    monkeypatch.setattr(app_mod.subprocess, "Popen", lambda *a, **k: None)
    app_mod.DictumApp.edit_dictionary(SimpleNamespace(config=cfg), None)
    first = (tmp_path / "dict.txt").read_text().splitlines()[0]
    assert "Claude corrects" not in first and "cleanup model" in first


def test_the_template_says_which_modes_the_format_rules_and_the_filler_guard_cover():
    from dictum.config import _TEMPLATE
    assert "not to live typing" in _TEMPLATE and "live typing has no such guard" in _TEMPLATE


def test_an_unreadable_file_starts_with_history_and_crash_recovery_off(monkeypatch, tmp_path, capsys):
    from dictum import doctor
    patch_paths(monkeypatch, tmp_path)
    broken = '[history]\nenabled = false\n[audio]\ncrash_recovery = false\n[hotkey\n'
    (tmp_path / "config.toml").write_text(broken)
    cfg = Config.load()
    assert cfg.config_error
    assert cfg.history_enabled is False and cfg.crash_recovery is False and cfg.spool_enabled is False
    cfg.save()
    assert (tmp_path / "config.toml").read_text() == broken          # never rewritten
    monkeypatch.setattr(doctor, "ollama_models", lambda url, timeout=1.0: None)
    monkeypatch.setattr(doctor, "claude_cli", lambda: None)
    monkeypatch.setattr(doctor, "mic_report", lambda cfg, test_clip=False: [])
    import dictum.asrhelper as ah
    monkeypatch.setattr(ah, "doctor_lines", lambda cfg: [])
    doctor.report()
    assert "History and crash recovery off" in capsys.readouterr().out


def test_a_readable_file_keeps_the_default_history_and_crash_recovery(monkeypatch, tmp_path):
    patch_paths(monkeypatch, tmp_path)
    (tmp_path / "config.toml").write_text("[ui]\nsounds = false\n")
    cfg = Config.load()
    assert cfg.history_enabled is True and cfg.crash_recovery is True


def test_an_unreadable_file_deletes_no_saved_dictation_or_recording_at_launch(monkeypatch, tmp_path):
    """History and crash recovery are off for that run only because the file can't be read, and
    the file may have them on: the launch cleanup that deletes everything when the user turned
    History or crash recovery off must leave what is saved alone (a typo must not wipe History)."""
    from types import SimpleNamespace

    import numpy as np

    from dictum import history as history_mod
    from dictum import spool as spool_mod
    from dictum.app import DictumApp
    patch_paths(monkeypatch, tmp_path)
    (tmp_path / "config.toml").write_text('[history]\nenabled = true\n[hotkey\n')
    cfg = Config.load()
    assert cfg.config_error and not cfg.history_enabled and not cfg.spool_enabled
    history_mod.History(keep_audio=5).add("Code", "raw words", "Final words.", np.zeros(8, dtype=np.float32))
    leftover = spool_mod.SPOOL_DIR / "rec-1700000000000-5.pcm"
    leftover.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    leftover.write_bytes(b"\0" * 64)
    me = SimpleNamespace(config=cfg, spool=None)     # app.py builds no Spool while it is off
    DictumApp._history_housekeeping(me)
    DictumApp._check_leftovers(me)
    assert (history_mod.HISTORY_DIR / "history.jsonl").exists()
    assert list(history_mod.HISTORY_DIR.glob("*.wav")) and leftover.exists()


def test_install_local_model_reads_the_file_and_never_writes_it(tmp_path):
    from dictum import config
    from dictum.config import install_local_model

    gb = 2**30
    assert install_local_model(8 * gb) == ("", "default") and not config.CONFIG_PATH.exists()
    config.CONFIG_PATH.parent.mkdir(parents=True)
    for text, mem, want in [('[cleanup]\nlocal_model = " gemma4:e2b-it-qat "\n', 8, ("gemma4:e2b-it-qat", "config")),
                            ('[cleanup]\nlocal_model = ""\n', 64, ("", "config")),
                            ('[hotkey]\nkey = "fn"\n', 32, ("gemma4:e4b-mlx", "default")),
                            ('[cleanup]\nlocal_model = 5\n', 16, ("gemma4:e2b-it-qat", "default")),
                            ('[cleanup\n', 64, ("gemma4:e4b-mlx", "unreadable"))]:
        config.CONFIG_PATH.write_text(text)
        assert install_local_model(mem * gb) == want
        assert config.CONFIG_PATH.read_text() == text


def test_a_hands_free_limit_above_840_seconds_is_cut_to_it_with_a_warning(caplog):
    config = config_mod
    config.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    for text, want in [("hands_free_max_s = 5000", 840), ("hands_free_max_s = 840", 840),
                       ("hands_free_max_s = 700", 700), ("hands_free_max_s = 0", 600)]:
        config.CONFIG_PATH.write_text(f"[hotkey]\n{text}\n")
        caplog.clear()
        with caplog.at_level("WARNING", logger="dictum"):
            assert Config.load().hands_free_max_s == want
        assert ("hotkey.hands_free_max_s" in caplog.text) == (text.endswith(("5000", " 0")))



def test_a_stale_config_does_not_undo_a_change_the_window_saved(tmp_path, monkeypatch):
    """The running app holds one Config for hours; the window saves through another process. A
    menu toggle in the app must keep the window's change and save only its own."""
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    Config().save()
    app_copy = Config.load()                     # the running app
    window = Config.load()                       # `dictum app-set`, another process
    window.sounds = not window.sounds
    window.save()
    app_copy.overlay = not app_copy.overlay      # a menu toggle in the app, later
    app_copy.save()
    final = Config.load()
    assert final.sounds == window.sounds and final.overlay == app_copy.overlay
    assert app_copy.sounds == window.sounds      # and the app's own copy picks it up


def test_a_save_keeps_the_previous_file_as_a_backup(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    Config().save()
    path = tmp_path / "config.toml"
    path.write_text(path.read_text() + "\n# my own note\n")
    cfg = Config.load()
    cfg.sounds = not cfg.sounds
    cfg.save()
    backup = tmp_path / config_mod.BACKUP_NAME
    assert "# my own note" in backup.read_text() and (backup.stat().st_mode & 0o777) == 0o600
