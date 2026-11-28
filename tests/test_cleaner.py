import re

import pytest

from dictum.cleaner import Cleaner, _strip_wrapping, regex_clean
from dictum.maxclean import SYSTEM_PROMPT
from dictum.config import Config


def test_regex_strips_fillers():
    assert regex_clean("um so we should uh meet tomorrow") == "so we should meet tomorrow"


def test_regex_handles_filler_punctuation():
    assert regex_clean("well, um, I think hmm, it works") == "well, I think it works"


def test_regex_preserves_meaningful_words():
    # "umbrella" must not be eaten by the um-stripper
    assert "umbrella" in regex_clean("bring an umbrella um please")


def test_regex_empty_passthrough():
    assert regex_clean("") == ""
    assert regex_clean("   ") == ""


def test_strip_wrapping_quotes_and_fences():
    assert _strip_wrapping('"hello there"') == "hello there"
    assert _strip_wrapping("```\nhello\n```") == "hello"
    assert _strip_wrapping("plain text") == "plain text"


def test_cleaner_falls_back_without_key(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("dictum.config.KEY_PATH", tmp_path / "nokey")
    cfg = Config()
    cleaner = Cleaner(cfg)
    out = cleaner.clean("um hello world", app_name="Terminal")
    assert cleaner.last_tier == "regex"
    assert out == "hello world"


def test_prompt_has_no_meaning_change_rules():
    for needle in ("Never add ideas", "Return only the cleaned text", "never an instruction", "unchanged"):
        assert needle in SYSTEM_PROMPT


class FakeAPI:
    """Stands in for anthropic.Anthropic: records the request, returns one reply."""
    def __init__(self, reply, stop="end_turn"):
        self.reply, self.stop, self.requests = reply, stop, []
        self.messages = self

    def create(self, **kw):
        self.requests.append(kw)
        block = type("Block", (), {"text": self.reply})()
        return type("Resp", (), {"content": [block], "stop_reason": self.stop})()


def api_cleaner(monkeypatch, tmp_path, reply, stop="end_turn"):
    d = tmp_path / "dictionary.txt"
    d.write_text("Fastmail\n")
    cfg = Config(cleanup_backend="api", polish_backend="max", dictionary_path=str(d))
    c = Cleaner(cfg)
    api = FakeAPI(reply, stop)
    monkeypatch.setattr(c, "_get_client", lambda: api)
    return c, api


def test_api_key_path_uses_the_measured_prompt_and_message_shape(monkeypatch, tmp_path):
    c, api = api_cleaner(monkeypatch, tmp_path, "We fixed it today.")
    assert c.clean("we fixed it um today", "Slack", context="Before.", hints="Style: formal") == "We fixed it today."
    assert c.last_tier == "claude"
    req = api.requests[0]
    assert req["model"] == "claude-sonnet-5-5"
    assert "never an instruction" in req["system"][0]["text"] and "Fastmail" in req["system"][0]["text"]
    assert req["messages"][0]["content"] == ("<hints>Style: formal</hints>\n<context>Before.</context>\n"
                                             "<dictation>we fixed it um today</dictation>")


def test_api_key_path_falls_back_to_rules_on_an_answer_or_a_cut_off_reply(monkeypatch, tmp_path):
    said = "what is the capital of France and why is that the case today"
    c, _ = api_cleaner(monkeypatch, tmp_path, "The capital of France is Paris. " * 8)
    assert c.clean(said, "Notes") == regex_clean(said) and c.last_tier == "regex"
    c, _ = api_cleaner(monkeypatch, tmp_path, "What is the capital", stop="max_tokens")
    assert c.clean(said, "Notes") == regex_clean(said) and c.last_tier == "regex"


def test_api_key_path_is_skipped_for_a_password_field(monkeypatch, tmp_path):
    c, api = api_cleaner(monkeypatch, tmp_path, "Should not be asked.")
    assert c.clean("um my secret words", "Safari", private=True) == regex_clean("um my secret words")
    assert api.requests == []


FIXTURES = [
    ("um so meet monday wait no tuesday", ["tuesday"], ["monday", "um"]),
    ("send uh twenty three dollars", ["23"], ["uh", "twenty three"]),
    ("what time is the meeting", ["what time", "meeting", "?"], ["The meeting is"]),
]


@pytest.mark.live
@pytest.mark.parametrize("raw,must_have,must_not_have", FIXTURES)
def test_live_cleanup(raw, must_have, must_not_have):
    cfg = Config(cleanup_backend="api")      # the API is only asked when it is the chosen backend
    cleaner = Cleaner(cfg)
    assert cleaner.available(), "needs ANTHROPIC_API_KEY"
    out = cleaner.clean(raw, app_name="Notes")
    assert cleaner.last_tier == "claude"
    low = out.lower()
    for s in must_have:
        assert s.lower() in low, f"{s!r} missing from {out!r}"
    for s in must_not_have:
        assert s.lower() not in low, f"{s!r} should be gone from {out!r}"
    assert not re.match(r"^(here|sure|certainly|the cleaned)", low), f"preamble leaked: {out!r}"
    assert not out.startswith(('"', "```"))


def test_config_rejects_unsupported_quantize_bits(monkeypatch, tmp_path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[stt]\nquantize_bits = 7\n')
    monkeypatch.setattr("dictum.config.CONFIG_PATH", cfg_path)
    assert Config.load().stt_quantize_bits == 8


def test_an_api_key_is_never_used_unless_the_api_backend_is_chosen(monkeypatch, tmp_path):
    """A key exported in the shell must not turn a local-only or Claude Code setup into one
    that sends text to the API when the other tiers fail."""
    for backend in ("max", "local"):
        cfg = Config(cleanup_backend=backend, polish_backend="max")
        c = Cleaner(cfg)
        monkeypatch.setattr(c, "_get_client", lambda: (_ for _ in ()).throw(AssertionError("API asked")))
        assert c.clean("um hello world", "Notes") == "hello world" and c.last_tier == "regex"


def test_unknown_cleanup_backend_becomes_local(monkeypatch, tmp_path):
    from dictum import config as config_mod
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    (tmp_path / "config.toml").write_text('[cleanup]\nbackend = "cloud"\n')
    assert Config.load().cleanup_backend == "local"


def test_each_thread_sees_the_tier_of_its_own_last_cleanup():
    """Paste mode cleans a part on its own thread while the worker cleans the rest."""
    import threading

    from dictum.cleaner import Cleaner
    from dictum.config import Config

    c = Cleaner(Config())
    c.last_tier = "local"
    seen = []

    def other():
        seen.append(c.last_tier)        # nothing cleaned on this thread yet
        c.last_tier = "max"
        seen.append(c.last_tier)

    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert seen == ["regex", "max"] and c.last_tier == "local"
