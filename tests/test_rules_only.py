"""A Mac with under 12 GB of memory cleans by rules alone: no model is chosen, loaded, warmed or
asked, and that is a working setup (D1, D4), not a problem."""
import pytest

from dictum import config, doctor, menutext
from dictum.config import LOCAL_MODEL, LOCAL_MODEL_SMALL, Config
from dictum.localclean import LocalCleaner

GB = 2**30


def _mac(monkeypatch, gb):
    monkeypatch.setattr(config, "physical_memory_bytes", lambda: gb * GB)


@pytest.mark.parametrize("gb, model", [(8, ""), (16, LOCAL_MODEL_SMALL), (24, LOCAL_MODEL), (64, LOCAL_MODEL)])
def test_a_new_config_picks_its_model_by_the_memory_of_the_mac(tmp_path, monkeypatch, gb, model):
    _mac(monkeypatch, gb)
    assert Config().local_model == model
    assert Config.load().local_model == model


def test_an_explicit_model_wins_on_an_8_gb_mac(tmp_path, monkeypatch):
    _mac(monkeypatch, 8)
    config.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CONFIG_PATH.write_text('[cleanup]\nlocal_model = "gemma4:e2b-it-qat"\n')
    cfg = Config.load()
    assert cfg.local_model == "gemma4:e2b-it-qat"
    assert doctor.cleanup_status(cfg, ["gemma4:e2b-it-qat"], None, False)["local"]["ready"] is True
    assert "rules" not in doctor.cleanup_status(cfg, ["gemma4:e2b-it-qat"], None, False)


def test_an_explicit_empty_model_means_none_on_a_big_mac_and_round_trips(tmp_path, monkeypatch):
    _mac(monkeypatch, 64)
    config.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CONFIG_PATH.write_text('[cleanup]\nlocal_model = ""\n')
    cfg = Config.load()
    assert cfg.local_model == ""
    cfg.save()
    assert Config.load().local_model == ""


def test_the_saved_template_says_what_an_empty_model_means(tmp_path, monkeypatch):
    _mac(monkeypatch, 8)
    Config.load().save()
    text = config.CONFIG_PATH.read_text()
    assert 'local_model = ""' in text and "rules only" in text and "ollama pull gemma4:e2b-it-qat" in text


def boom(*a, **k):
    raise AssertionError("a Mac with no model must never contact Ollama")


def test_a_cleaner_with_no_model_never_loads_warms_or_asks_ollama():
    import threading
    before = set(threading.enumerate())
    c = LocalCleaner("", urlopen=boom, terms=["Fastmail"])
    c.start()
    c.check()
    c.freshen()
    c.set_enabled(True)
    c.unload_now()
    assert c.clean("um we fixed it today and then went home after that", 2.0) is None
    assert c.transform("text", "make it formal", 2.0) is None
    assert c.generate("write hi", "", "", "", 2.0, 50) is None
    assert not c.ready()
    assert not [t for t in threading.enumerate() if t not in before and t.name.startswith("dictum-local")]


def test_the_menu_line_reads_rules_only_without_a_model():
    c = LocalCleaner("", urlopen=boom)
    assert c.status("rules only") == "Cleanup: rules only"
    assert c.status("Claude") == "Cleanup: Claude"
    assert menutext.cleanup_line(True, c.status("rules only")) == "Cleanup: rules only"


def test_no_model_notice_when_the_mac_has_no_model(monkeypatch):
    c = LocalCleaner("", urlopen=boom)
    told = []
    c.on_missing = lambda: told.append(1)
    c.check()
    assert not told and not c._missing


def lines(cfg, models=None):
    return "\n".join(doctor.cleanup_lines(cfg, models, None, False))


def test_dictum_check_presents_rules_only_as_a_working_setup(monkeypatch):
    _mac(monkeypatch, 8)
    out = lines(Config())
    assert "No AI cleanup is set up" not in out and "Ollama isn't running" not in out
    assert "Rules only is a working setup" in out
    assert "ollama pull gemma4:e2b-it-qat" in out and "local_model" in out


def test_the_rules_entry_is_ready_on_a_small_mac(monkeypatch):
    _mac(monkeypatch, 8)
    status = doctor.cleanup_status(Config(), None, None, False)
    assert status["rules"]["ready"] is True and "\n" not in status["rules"]["detail"]
    assert status["local"]["ready"] is False


def test_the_rules_entry_is_ready_when_ai_cleanup_is_turned_off():
    cfg = Config()
    cfg.cleanup_enabled = False
    status = doctor.cleanup_status(cfg, None, None, False)
    assert status["rules"]["ready"] is True and "off" in status["rules"]["detail"]


def test_a_big_mac_with_no_model_pulled_has_no_ready_entry():
    status = doctor.cleanup_status(Config(), [], None, False)
    assert Config().local_model == LOCAL_MODEL
    assert not any(v["ready"] for v in status.values())
    assert "rules" not in status
    assert "No AI cleanup is set up" in lines(Config(), [])


def test_a_ready_model_leaves_no_rules_entry():
    status = doctor.cleanup_status(Config(), [LOCAL_MODEL], None, False)
    assert status["local"]["ready"] and "rules" not in status


def test_the_windows_app_data_asks_ollama_nothing_on_a_small_mac(monkeypatch):
    """The window reads app-data every 15 s while it is open: with no model there is nothing to
    ask Ollama, as in `dictum check`, and the Setup page still gets its ready "rules" entry."""
    from dictum import appdata
    _mac(monkeypatch, 8)
    monkeypatch.setattr(doctor, "ollama_models", boom)
    monkeypatch.setattr(doctor, "claude_cli", lambda: None)
    cleanup = appdata.app_data()["cleanup"]
    assert cleanup["rules"]["ready"] is True
    assert not any(path["ready"] for name, path in cleanup.items() if name != "rules")


def test_the_windows_app_data_still_asks_ollama_when_a_model_is_set(monkeypatch):
    from dictum import appdata
    asked = []
    monkeypatch.setattr(doctor, "ollama_models", lambda url, timeout=1.0: asked.append(url) or [LOCAL_MODEL])
    monkeypatch.setattr(doctor, "claude_cli", lambda: None)
    cleanup = appdata.app_data()["cleanup"]
    assert asked and cleanup["local"]["ready"] is True and "rules" not in cleanup


# ---- a command only a model can do says so on a rules-only Mac, instead of blaming Ollama

def needs_a_model(note):
    return "needs a local cleanup model" in note and f"ollama pull {LOCAL_MODEL_SMALL}" in note \
        and "Ollama running" not in note


def test_the_rewrite_key_on_a_rules_only_mac_says_it_needs_a_model(monkeypatch, caplog):
    from test_polish_pipeline import command_setup
    caplog.set_level("INFO", logger="dictum")
    p, job, calls = command_setup(monkeypatch)
    p.config.local_model = ""
    p.cleaner.transform = boom
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and calls["copied"] == []
    assert len(calls["notes"]) == 1 and needs_a_model(calls["notes"][0])
    assert "result=no_model" in caplog.text


def test_writing_without_a_selection_on_a_rules_only_mac_says_it_needs_a_model(monkeypatch):
    from test_commands_generate import gen_setup
    p, job, calls = gen_setup(monkeypatch, local_model="")
    p.cleaner.generate = boom
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and len(calls["notes"]) == 1 and needs_a_model(calls["notes"][0])


def test_redo_on_a_rules_only_mac_says_it_needs_a_model(monkeypatch, tmp_path):
    from test_commands_redo import FINAL, Field, setup

    from dictum import redo
    env = setup(monkeypatch, tmp_path, Field(FINAL), local_model="")
    env.p.cleaner.transform = boom
    redo.run(env.p, "formal")
    assert env.pasted == [] and len(env.notes) == 1 and needs_a_model(env.notes[0])


def test_redo_on_a_rules_only_mac_still_asks_the_api_when_that_is_the_backend(monkeypatch, tmp_path):
    from test_commands_redo import FINAL, Field, setup

    from dictum import redo
    env = setup(monkeypatch, tmp_path, Field(FINAL), style_out=None, local_model="", cleanup_backend="api")
    asked = []
    env.p.cleaner._get_client = lambda: asked.append(1)       # no client: the API gives no answer
    redo.run(env.p, "formal")
    assert asked and not any(needs_a_model(n) for n in env.notes)


def test_with_a_model_set_a_failed_rewrite_still_asks_about_ollama(monkeypatch):
    from test_polish_pipeline import command_setup
    p, job, calls = command_setup(monkeypatch, out=None)
    assert p.config.local_model
    p._rewrite_selection(job)
    assert calls["notes"] == ["Couldn't rewrite that — is Ollama running?"]
