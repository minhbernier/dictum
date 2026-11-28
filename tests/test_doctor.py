import pytest

from dictum import doctor
from dictum.config import Config

CLAUDE_ON = {"cleanup_backend": "max"}       # Claude Code cleanup is opt-in


@pytest.fixture(autouse=True)
def claude_addon_installed(monkeypatch):
    monkeypatch.setattr(doctor, "claude_extra_installed", lambda module="claude_agent_sdk": True)


def lines(cfg=None, models=("gemma4:e4b-mlx",), claude="/usr/local/bin/claude", key=False):
    cfg = cfg or Config(**CLAUDE_ON)
    return "\n".join(doctor.cleanup_lines(cfg, None if models is None else list(models), claude, key))


def test_everything_ready_reads_ok():
    out = lines()
    assert doctor.line("local model", "OK (gemma4:e4b-mlx)") in out
    assert doctor.line("Claude Code", "OK if Claude Code is logged in") in out
    assert "No AI cleanup" not in out


def test_each_missing_piece_says_what_to_do():
    out = lines(models=None)
    assert "Ollama isn't running" in out and "https://ollama.com/download" in out
    assert "ollama pull gemma4:e4b-mlx" in out
    assert "ollama pull gemma4:e4b-mlx" in lines(models=("llama3",))
    assert "isn't installed" in lines(claude=None)
    assert doctor.line("API key", "none") in lines()


def test_nothing_set_up_explains_that_dictum_still_works():
    out = lines(models=None, claude=None)
    assert "No AI cleanup is set up" in out and "tidies it by rules" in out


def test_api_key_counts_only_when_the_api_backend_is_chosen():
    cfg = Config()
    cfg.cleanup_backend = "api"
    out = lines(cfg, models=None, claude=None, key=True)
    assert doctor.line("API key", "OK") in out and "No AI cleanup" not in out and 'backend is not "claude-code"' in out
    assert "not ready: no key" in lines(cfg, models=None, claude=None, key=False)
    out = lines(Config(), models=None, claude=None, key=True)  # default backend: the key is never used
    assert "found, not used" in out and "No AI cleanup is set up" in out


def test_local_only_backend_says_nothing_goes_to_a_cloud_model():
    cfg = Config()
    cfg.cleanup_backend = "local"
    out = lines(cfg, key=True)
    assert "nothing is sent to a cloud model" in out and doctor.line("local model", "OK") in out and "found, not used" in out


def test_an_untagged_model_matches_ollamas_latest_tag():
    cfg = Config()
    cfg.local_model = "llama3"
    assert doctor.line("local model", "OK (llama3)") in lines(cfg, models=("llama3:latest",))
    assert "ollama pull llama3" in lines(cfg, models=("llama3.1:latest",))


def test_switched_off_cleanup_is_reported():
    cfg = Config()
    cfg.cleanup_enabled = False
    assert "switched off" in lines(cfg)


def test_ollama_models_returns_none_when_nothing_answers():
    assert doctor.ollama_models("http://127.0.0.1:9", timeout=0.2) is None


def test_new_installs_keep_cleanup_on_the_mac():
    assert Config().cleanup_backend == "local"
    out = lines(Config())
    assert "nothing is sent to a cloud model" in out


def test_a_missing_claude_addon_says_how_to_add_it(monkeypatch):
    monkeypatch.setattr(doctor, "claude_extra_installed", lambda module="claude_agent_sdk": False)
    assert "uv sync --extra claude" in lines()
    api = Config(cleanup_backend="api")
    assert "uv sync --extra claude" in lines(api, key=True).split("API key")[1]


def test_dictionary_warning_starts_past_300_terms():
    assert doctor.dictionary_lines([]) == []
    assert doctor.dictionary_lines([f"Term{i}" for i in range(300)]) == []
    out = doctor.dictionary_lines([f"Term{i}" for i in range(301)])
    assert len(out) == 1 and out[0].startswith(doctor.line("dictionary", "301 terms"))
    assert "Edit Dictionary…" in out[0] and "`dictum teach TERM --remove`" in out[0]    # both exist


def test_comments_and_blank_lines_are_not_terms():
    lines_ = ["# header", "", "   "] + [f"T{i}" for i in range(300)]
    assert doctor.dictionary_lines(lines_) == []


def test_a_huge_dictionary_also_warns_about_the_prompt_size():
    out = doctor.dictionary_lines([f"Term{i}name = mis heard {i}" for i in range(2000)])
    assert len(out) == 2 and "2,000" not in out[0] and "2000 terms" in out[0] and "characters" in out[1]


def test_prompt_size_stays_in_a_sane_range():
    from dictum.maxclean import build_system
    terms = [f"Term{i}name = mis heard {i}, other{i}" for i in range(300)]
    assert 4000 < len(build_system(terms, mishearings=False)) < 9000
    assert 12000 < len(build_system(terms)) < 25000


def test_doctor_report_survives_an_unreadable_dictionary(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(doctor, "ollama_models", lambda url: None)
    monkeypatch.setattr(doctor, "claude_cli", lambda: None)
    monkeypatch.setattr(Config, "dictionary_terms", lambda self: (_ for _ in ()).throw(OSError("no")))
    monkeypatch.setattr(doctor, "mic_report", lambda cfg, test_clip=False: [])   # no device or volume read
    doctor.report()
    out = capsys.readouterr().out
    assert "\nCleanup\n" in out and not any(ln.startswith("dictionary ") for ln in out.splitlines())


def test_the_raw_level_is_reported_as_asking_no_model():
    assert "no model is asked" in lines(Config(cleanup_level="raw"))
    assert "no model is asked" not in lines(Config(cleanup_level="light"))


# ---- rules only is a working setup only when nothing else was chosen to clean

def test_no_model_with_the_api_backend_and_no_key_is_not_a_working_setup():
    cfg = Config(local_model="", cleanup_backend="api")
    status = doctor.cleanup_status(cfg, None, None, False)
    assert "rules" not in status and status["api"]["ready"] is False
    out = lines(cfg, models=None, claude=None)
    assert "Rules only is a working setup" not in out and "No AI cleanup is set up" in out


def test_no_model_with_the_claude_backend_and_no_claude_is_not_a_working_setup():
    cfg = Config(local_model="", cleanup_backend="max")
    assert "rules" not in doctor.cleanup_status(cfg, None, None, False)


def test_no_model_on_the_local_backend_is_rules_only_and_that_is_fine():
    cfg = Config(local_model="", cleanup_backend="local")
    assert doctor.cleanup_status(cfg, None, None, False)["rules"]["ready"] is True
    assert "Rules only is a working setup" in lines(cfg, models=None, claude=None)


def test_switched_off_cleanup_and_the_raw_level_are_rules_only_on_any_backend():
    assert doctor.cleanup_status(Config(cleanup_enabled=False, cleanup_backend="api"), None, None, False)["rules"]["ready"]
    assert doctor.cleanup_status(Config(cleanup_level="raw", cleanup_backend="api"), None, None, False)["rules"]["ready"]


def test_the_under_12_gb_wording_is_only_for_a_mac_with_under_12_gb(monkeypatch):
    from dictum import config

    cfg = Config(local_model="", cleanup_backend="local")
    monkeypatch.setattr(config, "physical_memory_bytes", lambda: 8 * 2**30)
    assert "under 12 GB" in doctor.rules_only_detail(cfg)
    monkeypatch.setattr(config, "physical_memory_bytes", lambda: 64 * 2**30)
    detail = doctor.rules_only_detail(cfg)
    assert "under 12 GB" not in detail and "local_model" in detail
