"""The Dictum window's two commands: one JSON read, and one validated setting change."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dictum import appdata
from dictum import config as config_mod
from dictum import history as history_mod
from dictum.config import Config


def test_every_window_setting_is_a_real_config_field_with_a_valid_default():
    cfg = Config()
    for key, (attr, options) in appdata.SETTINGS.items():
        value = getattr(cfg, attr)
        assert isinstance(value, bool) if options is None else value in options, key


def test_a_change_from_the_window_is_saved_through_the_config(tmp_path):
    appdata.set_setting("speech", "parakeet")
    appdata.set_setting("keep_mic_on", "true")
    cfg = Config.load()
    assert cfg.stt_backend == "parakeet" and cfg.keep_mic_on is True
    text = config_mod.CONFIG_PATH.read_text()
    assert 'backend = "parakeet"' in text and "keep_mic_on = true" in text


@pytest.mark.parametrize("key, value", [("speech", "whisper-xl"), ("keep_mic_on", "yes"),
                                        ("no_such_setting", "true")])
def test_a_bad_change_is_refused_and_nothing_is_written(key, value):
    Config.load()                                     # the file a first run writes
    before = config_mod.CONFIG_PATH.read_text()
    with pytest.raises(ValueError):
        appdata.set_setting(key, value)
    assert config_mod.CONFIG_PATH.read_text() == before


def test_a_value_set_by_hand_is_offered_so_the_window_never_misstates_it():
    cfg = Config(stt_backend="whispercpp")
    assert appdata.choices(cfg)["speech"] == ["fluid", "fluid-clean", "parakeet", "whispercpp"]


def test_the_speech_model_counts_as_downloaded_only_when_its_files_are(monkeypatch, tmp_path):
    import huggingface_hub
    cached = {("FluidVoice-Labs/fluid-speech-pro-mlx", "config.json"),
              ("FluidVoice-Labs/fluid-speech-pro-mlx", "model.8bit.safetensors")}
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda repo, name: "/cache/x" if (repo, name) in cached else None)
    fluid = "FluidVoice-Labs/fluid-speech-pro-mlx"
    assert appdata.downloaded("fluid", fluid, 8) is True
    assert appdata.downloaded("fluid", fluid, 4) is True           # loads the 8-bit weights
    assert appdata.downloaded("fluid", fluid, 0) is False          # full weights not there
    assert appdata.downloaded("fluid-clean", fluid, 8) is False    # its add-on not there
    assert appdata.downloaded("parakeet", "mlx-community/parakeet-tdt-0.6b-v2", 8) is False
    assert appdata.downloaded("parakeet", str(tmp_path), 8) is True   # a local folder
    assert appdata.downloaded("whispercpp", "large-v3-turbo", 8) is None


def test_recent_dictations_are_newest_first_and_skip_torn_lines(tmp_path):
    path = tmp_path / "history.jsonl"
    rows = [{"at": 1.0, "app": "Mail", "raw": "first raw", "final": "First."},
            {"at": 2.0, "app": "Code", "raw": "second", "final": ""},
            {"at": 3.0, "app": "Notes", "raw": "", "final": ""}]
    path.write_text("\n".join(json.dumps(r) for r in rows[:2]) + "\n{torn\n" + json.dumps(rows[2]) + "\n")
    got = appdata.recent(Config(), path)
    assert got == [{"at": 2.0, "app": "Code", "text": "second"},   # raw when nothing was fixed
                   {"at": 1.0, "app": "Mail", "text": "First."}]
    assert appdata.recent(Config(history_enabled=False), path) == []


def test_app_data_reads_everything_without_touching_the_real_files(monkeypatch, tmp_path):
    from dictum import doctor
    dictionary = tmp_path / "dictionary.txt"
    dictionary.write_text("Fastmail = fast mail\nKestrolon\n")
    cfg = Config(dictionary_path=str(dictionary))
    cfg.save()
    (tmp_path / "share").mkdir()
    (tmp_path / "share" / "history.jsonl").write_text(
        json.dumps({"at": 5.0, "app": "Mail", "raw": "hi", "final": "Hi."}) + "\n")
    monkeypatch.setattr(history_mod, "HISTORY_DIR", tmp_path / "share")
    monkeypatch.setattr(config_mod, "LOG_PATH", tmp_path / "dictum.log")
    monkeypatch.setattr(doctor, "ollama_models", lambda url, timeout=1.0: None)   # Ollama not running
    monkeypatch.setattr(doctor, "claude_cli", lambda: None)
    data = appdata.app_data()
    json.dumps(data)                                   # all of it serialises
    assert data["dictionary"] == [{"term": "Fastmail", "heard": ["fast mail"]},
                                  {"term": "Kestrolon", "heard": []}]
    assert data["recent"] == [{"at": 5.0, "app": "Mail", "text": "Hi."}]
    assert data["settings"]["speech"] == "fluid" and data["speech"]["name"] == "Fluid Speech Pro"
    assert data["cleanup"]["local"]["ready"] is False and "Ollama" in data["cleanup"]["local"]["detail"]
    assert data["stats"] is None or data["stats"]["dictations"] == 0


def test_app_set_refuses_from_the_command_line_with_a_reason(tmp_path):
    import dictum
    # The dictum under test, not whichever checkout the virtualenv's editable install names
    # (a shared .venv can point at another worktree that has no app-set yet).
    src = str(Path(dictum.__file__).resolve().parents[1])
    env_home = {"HOME": str(tmp_path), "PYTHONPATH": src}   # its own config, never the real one
    result = subprocess.run([sys.executable, "-m", "dictum", "app-set", "speech", "nope"],
                            capture_output=True, text=True, env=env_home, timeout=60)
    assert result.returncode != 0 and "not changed" in result.stderr
    assert not (tmp_path / ".config" / "dictum" / "config.toml").exists() or \
        'backend = "nope"' not in (tmp_path / ".config" / "dictum" / "config.toml").read_text()


def test_a_download_from_the_window_fetches_files_and_never_loads_the_model(monkeypatch):
    import huggingface_hub
    fetched = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda repo, allow_patterns: fetched.append((repo, allow_patterns)))
    assert appdata.download_speech(Config(stt_backend="parakeet")).startswith("downloaded")
    assert appdata.download_speech(Config(stt_backend="fluid-clean")).startswith("downloaded")
    assert fetched == [("mlx-community/parakeet-tdt-0.6b-v2", ["config.json", "model.safetensors"]),
                       ("FluidVoice-Labs/fluid-speech-pro-mlx",
                        ["config.json", "model.8bit.safetensors", "clean-mode.safetensors"])]
    assert appdata.download_speech(Config(stt_backend="whispercpp")).startswith("nothing")


def test_the_speech_picker_knows_which_models_need_a_download(monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda repo, name: "/c" if repo.startswith("FluidVoice") else None)
    options = appdata.speech(Config())["options"]
    assert options["fluid"]["downloaded"] is True and options["parakeet"]["downloaded"] is False
    assert options["parakeet"]["size_gb"] == 2.5


def test_every_new_setting_survives_the_window(monkeypatch):
    """A config using every setting the window has no row for yet still reads in app-data, and a
    change from the window keeps every one of them."""
    from dictum import doctor
    from test_config import every_key_changed

    monkeypatch.setattr(doctor, "ollama_models", lambda url, timeout=1.0: None)
    monkeypatch.setattr(doctor, "claude_cli", lambda: None)
    cfg = every_key_changed()
    cfg.save()
    data = appdata.app_data()
    json.dumps(data)
    assert data["settings"]["speech"] == "parakeet-ane"
    assert data["speech"]["name"] == "Parakeet on the Neural Engine" and data["speech"]["downloaded"] is None
    assert data["choices"]["speech"][-1] == "parakeet-ane"          # offered, so never misstated
    appdata.set_setting("sounds", "true")
    cfg.sounds = True
    assert Config.load() == cfg


def test_the_window_offers_the_settings_the_menu_has():
    for key in ("cleanup_level", "raw_shift", "generate", "pill_position", "crash_recovery",
                "mic_warnings", "menu_stats", "fmt_symbols", "fmt_times", "fmt_dates", "fmt_lists",
                "fmt_email_layout", "fmt_spoken_punctuation", "fmt_technical"):
        assert key in appdata.SETTINGS, key
    cfg = Config()
    assert appdata.choices(cfg)["cleanup_level"] == ["full", "light", "raw"]
    assert appdata.choices(cfg)["pill_position"] == ["bottom", "top"]
    assert appdata.settings(cfg)["fmt_times"] is cfg.format_times      # the default comes from Config


def test_a_formatting_switch_and_the_level_are_saved_through_the_config():
    appdata.set_setting("fmt_dates", "true")
    appdata.set_setting("cleanup_level", "light")
    appdata.set_setting("pill_position", "top")
    cfg = Config.load()
    assert cfg.format_dates is True and cfg.cleanup_level == "light" and cfg.pill_position == "top"
    with pytest.raises(ValueError):
        appdata.set_setting("cleanup_level", "heavy")


def _log_line(at, words):
    stamp = at.strftime("%Y-%m-%d %H:%M:%S,000")
    return f"{stamp} INFO dictation app=Notes gen=1 audio=2.0s total=0.5s clean=0.3s(local) chars={words * 5} words={words}\n"


def test_week_stats_reads_only_the_end_of_the_log_and_matches_the_whole_log(tmp_path, monkeypatch):
    from datetime import datetime, timedelta
    from dictum import stats
    now = datetime(2026, 11, 21, 12, 0, 0)
    log = tmp_path / "dictum.log"
    old = [_log_line(now - timedelta(days=30, minutes=i), 3) for i in range(2000, 0, -1)]
    recent = [_log_line(now - timedelta(days=3, minutes=i), 7) for i in range(50, 0, -1)]
    log.write_text("".join(old + recent) + "Traceback (most recent call last):\n  boom\n")
    monkeypatch.setattr(config_mod, "LOG_PATH", log)
    monkeypatch.setattr(history_mod, "HISTORY_DIR", tmp_path)
    read = []
    real = appdata.log_tail
    monkeypatch.setattr(appdata, "log_tail", lambda p, since, block=1 << 12: read.append(real(p, since, block)) or read[-1])
    got = appdata.week_stats(now)
    whole = json.loads(stats.report(log, tmp_path / "history.jsonl", now, 7, as_json=True))
    assert got["dictations"] == whole["dictations"] == 50
    assert got["wait"]["p50"] == whole["wait"]["p50"]
    assert len(read[0]) < 0.2 * 2050          # nowhere near the whole log


def test_the_readme_says_where_the_apps_error_log_is_and_how_to_remove_it():
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    assert "rm -f" in readme and readme.count("dictum-stderr.log") >= 2
    supervisor = (Path(__file__).resolve().parent.parent / "macapp" / "Supervisor.swift").read_text()
    assert "dictum-stderr.log" in supervisor.split("giveUp(")[1]      # the give-up message names it


def _edit_line(at, words, changed):
    stamp = at.strftime("%Y-%m-%d %H:%M:%S,000")
    return f"{stamp} INFO edit check app=Notes gen=1 words={words} changed={changed} seen=20s\n"


def test_week_stats_carry_the_streak_and_the_edit_rate_for_the_window(tmp_path, monkeypatch):
    from datetime import datetime, timedelta
    now = datetime(2026, 11, 21, 12, 0, 0)
    log = tmp_path / "dictum.log"
    lines = []
    for day in (2, 1, 0):          # today, yesterday and the day before
        at = now - timedelta(days=day, hours=1)
        lines += [_log_line(at, 7), _edit_line(at, 7, 0), _log_line(at + timedelta(minutes=1), 7),
                  _edit_line(at + timedelta(minutes=1), 7, 3)]
    log.write_text("".join(lines))
    monkeypatch.setattr(config_mod, "LOG_PATH", log)
    monkeypatch.setattr(history_mod, "HISTORY_DIR", tmp_path)
    got = appdata.week_stats(now)
    assert got["streak"] == {"current": 3, "longest": 3}
    assert got["edit_rate"]["checked"] == 6 and got["edit_rate"]["edited"] == 3
    assert got["edit_rate"]["rate"] == 0.5


def test_a_streak_longer_than_the_week_is_counted_from_the_older_log(tmp_path, monkeypatch):
    from datetime import datetime, timedelta
    now = datetime(2026, 11, 21, 12, 0, 0)
    log = tmp_path / "dictum.log"
    log.write_text("".join(_log_line(now - timedelta(days=d, hours=1), 5) for d in range(20, -1, -1)))
    monkeypatch.setattr(config_mod, "LOG_PATH", log)
    monkeypatch.setattr(history_mod, "HISTORY_DIR", tmp_path)
    assert appdata.week_stats(now)["streak"]["current"] == 21      # not stopped at the 8 days of the week's log


def test_app_data_says_whether_this_mac_has_a_cleanup_model(monkeypatch):
    from dictum import doctor

    monkeypatch.setattr(doctor, "claude_cli", lambda: None)
    assert appdata.app_data()["local_model"] == "gemma4:e4b-mlx"        # the 64 GB Mac conftest pins
    cfg = Config.load()
    cfg.local_model = ""
    cfg.save()
    assert appdata.app_data()["local_model"] == ""
