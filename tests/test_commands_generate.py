"""The command key with nothing selected writes text at the cursor (opt-in, local model only)."""

import pytest

import dictum.pipeline as pipeline_mod
from dictum import generate, injector, menutext
from dictum.config import Config
from test_localclean import FakeOllama, cleaner
from test_polish_pipeline import command_setup

REQUEST = "write a reply declining politely"
REPLY = "Thanks for the invite, but I can't make it this time."


# ---- pure ---------------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("what is the capital of france", True), ("write a reply declining politely", False),
    ("can you write a haiku", False), ("how do I fix this", True), ("who's coming tomorrow", True),
    ("how would you reply to this", False), ("draft a two line apology", False),
    ("say thanks and ask for the invoice", False), ("explain recursion", False),   # slips past: the model's NO_TEXT
])
def test_looks_like_question(text, expected):
    assert generate.looks_like_question(text) is expected


@pytest.mark.parametrize("text,expected", [
    ("make this shorter", True), ("translate this to spanish", True), ("fix it", True),
    ("please rewrite the selection", True), ("translate to Spanish", True),
    ("write a reply declining politely", False), ("make a list of three things", False),
    ("make a plan for it", False), ("say thanks", False),
])
def test_needs_selection(text, expected):
    assert generate.needs_selection(text) is expected


def test_clean_reply_strips_quotes_fences_and_a_preamble_line():
    assert generate.clean_reply('"Sounds good."') == "Sounds good."
    assert generate.clean_reply("```\nprint(1)\n```") == "print(1)"
    assert generate.clean_reply("Sure, here is the reply:\nSounds good.") == "Sounds good."
    assert generate.clean_reply("Sounds good.\nSee you.") == "Sounds good.\nSee you."


@pytest.mark.parametrize("out", [None, "", "  ", "NO_TEXT", "no_text.", "I'm sorry, I can't help with that.",
                                 "I cannot write that.", "As an AI, I do not know.", "I am unable to do that."])
def test_clean_reply_rejects(out):
    assert generate.clean_reply(out) is None


@pytest.mark.parametrize("out", ["Sorry, I missed your call.", "I can't make it Friday, sorry.", "I can't do Friday.",
                                 "I cannot wait to see you.", "I'm sorry for the delay."])
def test_clean_reply_keeps_real_apologies_and_declines(out):
    assert generate.clean_reply(out) == out


# ---- the local model call -----------------------------------------------------------------

def test_generate_sends_the_prompt_and_context_tags_only_to_the_local_url():
    fake = FakeOllama("Hello there.")
    assert cleaner(fake).generate(REQUEST, "Hi Sam,\n", "", "Mail - Sam", 5.0, 400) == "Hello there."
    body = fake.chats[0]
    assert body["messages"][0] == {"role": "system", "content": generate.GENERATE_SYSTEM}
    last = body["messages"][-1]["content"]
    assert f"<request>{REQUEST}</request>" in last and "<window>Mail - Sam</window>" in last
    assert "<before>Hi Sam,\n</before>" in last and "<after>" not in last
    assert body["options"]["num_predict"] == 400 and body["stream"] is False


def test_generate_returns_none_on_failure_cutoff_or_blank():
    import urllib.error
    assert cleaner(FakeOllama(fail=urllib.error.URLError("refused"))).generate("w", "", "", "", 5.0, 50) is None
    assert cleaner(FakeOllama("x", done="length")).generate("w", "", "", "", 5.0, 50) is None
    assert cleaner(FakeOllama("   ")).generate("w", "", "", "", 5.0, 50) is None


def test_the_cleaner_generates_locally_even_with_claude_as_the_backend():
    from dictum.cleaner import Cleaner

    class Local:
        def generate(self, *a):
            return "local text"

    class Boom:
        def __getattr__(self, name):
            raise AssertionError("Claude was asked")

    c = Cleaner(Config(cleanup_backend="max"), Boom(), Local())
    assert c.generate("w", "", "", "", 5.0, 50) == "local text"
    assert Cleaner(Config(), None, None).generate("w", "", "", "", 5.0, 50) is None


# ---- pipeline -----------------------------------------------------------------------------

def gen_setup(monkeypatch, reply=REPLY, request=REQUEST, field=("Hi Sam,\n", "", ""), **cfg):
    p, job, calls = command_setup(monkeypatch, selected="")
    p.transcriber.text = request
    p.config = Config(generate=True, **cfg)
    calls["generated"] = []

    def gen(req, before, after, title, timeout, max_tokens):
        calls["generated"].append((req, before, after, title, max_tokens))
        return reply

    p.cleaner.generate = gen
    p.cleaner.transform = lambda *a: pytest.fail("a selection rewrite was started")
    monkeypatch.setattr(pipeline_mod.injector, "field_state", lambda: field)
    monkeypatch.setattr(generate, "front_title", lambda: "Mail - Sam")
    return p, job, calls


def test_generate_off_is_exactly_todays_notice_and_nothing_else(monkeypatch):
    p, job, calls = command_setup(monkeypatch, selected="")
    p.cleaner.generate = lambda *a: pytest.fail("generation is off")
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and calls["copied"] == []
    assert calls["notes"] == ["Highlight some text first, then hold the key and say what to do"]


def test_generate_writes_at_the_cursor_with_the_context(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    p, job, calls = gen_setup(monkeypatch)
    p._rewrite_selection(job)
    assert calls["pasted"] == [REPLY]
    req, before, after, title, max_tokens = calls["generated"][0]
    assert (req, before, title) == (REQUEST, "Hi Sam,\n", "Mail - Sam") and max_tokens == 600
    assert "result=ok" in caplog.text and "declining" not in caplog.text and "invite" not in caplog.text


def test_the_text_before_the_cursor_is_cut_to_the_configured_size(monkeypatch):
    p, job, calls = gen_setup(monkeypatch, field=("x" * 5000, "y" * 3000, ""), generate_context_chars=100)
    p._rewrite_selection(job)
    assert calls["generated"][0][1] == "x" * 100 and calls["generated"][0][2] == "y" * 1000


def test_an_unreadable_field_still_writes_from_the_request_and_title(monkeypatch):
    p, job, calls = gen_setup(monkeypatch, field=None)
    monkeypatch.setattr(pipeline_mod.injector, "copy_selection", lambda: "")
    p._rewrite_selection(job)
    assert calls["pasted"] == [REPLY] and calls["generated"][0][1:4] == ("", "", "Mail - Sam")


def test_a_question_gets_a_notice_and_no_model_call(monkeypatch):
    p, job, calls = gen_setup(monkeypatch, request="what is the capital of france")
    p.cleaner.generate = lambda *a: pytest.fail("a question is not written")
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and "question" in calls["notes"][0]


def test_a_rewrite_request_with_nothing_selected_gets_the_highlight_notice(monkeypatch):
    p, job, calls = gen_setup(monkeypatch, request="make this shorter")
    p.cleaner.generate = lambda *a: pytest.fail("this wants a selection")
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and "Highlight" in calls["notes"][0]


@pytest.mark.parametrize("reply", ["NO_TEXT", "I'm sorry, I can't do that.", "", None])
def test_a_refusal_or_empty_reply_pastes_nothing(monkeypatch, reply):
    p, job, calls = gen_setup(monkeypatch, reply=reply)
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and calls["copied"] == [] and calls["notes"]


def test_a_reply_over_the_word_cap_goes_to_the_clipboard(monkeypatch):
    p, job, calls = gen_setup(monkeypatch, reply=" ".join(["word"] * 30), generate_max_words=20)
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and len(calls["copied"]) == 1 and "30 words" in calls["notes"][0]
    assert calls["generated"][0][4] == 20 * 2 + 100            # a runaway ends fast


@pytest.mark.parametrize("secure_at", ["start", "after_model"])
def test_a_password_field_reads_nothing_and_pastes_nothing(monkeypatch, secure_at):
    p, job, calls = gen_setup(monkeypatch)
    state = {"secure": secure_at == "start"}
    monkeypatch.setattr(injector, "secure_input_active", lambda: state["secure"])
    monkeypatch.setattr(pipeline_mod.injector, "field_state", lambda: pytest.fail("a field was read"))
    if secure_at == "after_model":
        monkeypatch.setattr(pipeline_mod.injector, "field_state", lambda: ("", "", ""))
        real = p.cleaner.generate

        def flip(*a):
            state["secure"] = True
            return real(*a)

        p.cleaner.generate = flip
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and calls["copied"] == []


def test_claude_is_never_asked_when_it_is_the_cleanup_backend(monkeypatch):
    p, job, calls = gen_setup(monkeypatch, cleanup_backend="max")

    class Boom:
        def __getattr__(self, name):
            raise AssertionError("Claude was asked")

    p.cleaner.max = Boom()
    p._rewrite_selection(job)
    assert calls["pasted"] == [REPLY]


def test_in_a_terminal_the_written_text_is_one_line(monkeypatch):
    p, job, calls = gen_setup(monkeypatch, reply="git add -A\ngit push")
    job = type(job)(audio=job.audio, app_name="Terminal", gen=job.gen)
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Terminal")
    p._rewrite_selection(job)
    assert calls["pasted"] == ["git add -A git push"]


def test_a_new_dictation_or_a_user_who_moved_on_gets_the_clipboard(monkeypatch):
    p, job, calls = gen_setup(monkeypatch)
    p.cleaner.generate = lambda *a: (p.state.bump_generation(), REPLY)[1]
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and calls["copied"] == [REPLY]
    p, job, calls = gen_setup(monkeypatch)

    def moved(*a):
        p.user_input_at = lambda: float("inf")
        return REPLY

    p.cleaner.generate = moved
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and calls["copied"] == [REPLY]


def test_generated_text_never_reaches_history(monkeypatch):
    p, job, calls = gen_setup(monkeypatch)
    p.history = type("H", (), {"add": lambda self, *a, **k: pytest.fail("generated text kept")})()
    p._rewrite_selection(job)
    assert calls["pasted"] == [REPLY]


def test_with_a_selection_the_rewrite_runs_and_generate_never_does(monkeypatch):
    p, job, calls = command_setup(monkeypatch, selected="Hello there friend.")
    p.config = Config(generate=True)
    p.cleaner.generate = lambda *a: pytest.fail("a selection means a rewrite")
    asked = []
    p.cleaner.transform = lambda s, r: (asked.append((s, r)), "Hola amigo.")[1]
    p.transcriber.text = "translate this to Spanish"
    p._rewrite_selection(job)
    assert asked == [("Hello there friend.", "translate this to Spanish")]     # the request goes verbatim
    assert calls["pasted"] == ["Hola amigo."]


def test_translate_is_a_plain_rewrite_for_the_local_model():
    fake = FakeOllama("Hola amigo.")
    assert cleaner(fake).transform("Hello there friend.", "translate this to Spanish", 5.0) == "Hola amigo."
    sent = fake.chats[0]["messages"][-1]["content"]
    assert "<selected>Hello there friend.</selected>" in sent and "translate this to Spanish" in sent


# ---- config / menu ------------------------------------------------------------------------

def test_generate_config_defaults_roundtrip(tmp_path, monkeypatch):
    from dictum import config as config_mod
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    cfg = Config.load()
    assert (cfg.generate, cfg.generate_max_words, cfg.generate_context_chars) == (False, 250, 2000)
    cfg.generate, cfg.generate_max_words, cfg.generate_context_chars = True, 99, 123
    cfg.save()
    again = Config.load()
    assert (again.generate, again.generate_max_words, again.generate_context_chars) == (True, 99, 123)


def test_menu_has_the_switch_and_the_writing_note():
    assert any(r and r[0] == "generate" for r in menutext.KEYS) and ("keys", "Keys") in menutext.SETTINGS
    assert "writing" in menutext.NOTES


# ---- pipeline review fixes ----------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "can you tell her I am running late", "could you thank Sam for the flowers", "can you ask him to send the invoice",
    "would you let them know the meeting moved to three", "do a quick thank you note for the team",
    "will you remind everyone about Friday",
])
def test_requests_that_ask_for_text_are_not_questions(text):
    assert generate.looks_like_question(text) is False
    assert generate.decide(text) == "write"


@pytest.mark.parametrize("text", ["what is the capital of france", "is paris the capital of france?",
                                  "how many days are in a leap year", "why is the sky blue"])
def test_real_questions_are_still_caught(text):
    assert generate.looks_like_question(text) is True


@pytest.mark.parametrize("chars", [0, -5])
def test_zero_context_chars_sends_no_field_text_at_all(monkeypatch, chars):
    p, job, calls = gen_setup(monkeypatch, field=("secret before", "secret after", ""), generate_context_chars=chars)
    p._rewrite_selection(job)
    req, before, after, title, _ = calls["generated"][0]
    assert (before, after) == ("", "") and req == REQUEST and calls["pasted"] == [REPLY]


def test_generate_asks_no_model_while_ai_cleanup_is_off(monkeypatch):
    p, job, calls = gen_setup(monkeypatch, cleanup_enabled=False)
    p.cleaner.generate = lambda *a: pytest.fail("AI Cleanup is off")
    p.cleaner._get_client = lambda: pytest.fail("the Claude client was built")
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and calls["copied"] == [] and calls["generated"] == []
    assert len(calls["notes"]) == 1 and "AI Cleanup is off" in calls["notes"][0]


def test_generate_asks_no_model_at_the_raw_level(monkeypatch):
    p, job, calls = gen_setup(monkeypatch, cleanup_level="raw")
    p.cleaner.generate = lambda *a: pytest.fail("raw asks no model")
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and "Raw" in calls["notes"][0]


def test_generate_asks_no_model_in_an_app_set_to_raw(monkeypatch):
    p, job, calls = gen_setup(monkeypatch, apps={"Code": {"level": "raw"}})
    p.cleaner.generate = lambda *a: pytest.fail("this app is raw")
    monkeypatch.setattr(pipeline_mod.control.focus, "bundle_id_of", lambda name: "")
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and "Raw" in calls["notes"][0]


@pytest.mark.parametrize("backend", ["local", "max", "api"])
def test_generate_never_builds_the_claude_cleaner_or_client(monkeypatch, backend):
    """The writing model is the local one whatever the cleanup backend is."""
    from dictum.cleaner import Cleaner

    class Boom:
        def __getattr__(self, name):
            raise AssertionError("Claude was reached")

    class Local:
        def generate(self, *a):
            return REPLY

    p, job, calls = gen_setup(monkeypatch, cleanup_backend=backend)
    p.cleaner = Cleaner(p.config, Boom(), Local())
    p.cleaner._get_client = Boom()
    p._rewrite_selection(job)
    assert calls["pasted"] == [REPLY]
