"""User control over cleanup: levels, per-app overrides, the instructions file, the filler guard."""
import logging
import time
from pathlib import Path

import numpy as np
import pytest

from dictum import config as config_mod
from dictum import control, focus
from dictum import pipeline as pipeline_mod
from dictum import maxclean as mc
from dictum.config import Config
from dictum.focus import Focus
from dictum.localclean import LocalCleaner
from test_localclean import FakeOllama
from test_pipeline import FakeCleaner, PrivacyCleaner, make_pipeline, paste_run

LONG = "so this is a long enough dictation that it would normally go to the model for cleanup"


def cfg(**kw):
    return Config(**kw)


def ids(mapping):
    return lambda name: mapping.get(name, "")


# ---------------------------------------------------------------- config

def test_defaults_change_nothing():
    c = Config()
    assert (c.cleanup_level, c.ai_apps_level, c.apps, c.drop_empty) == ("full", "full", {}, True)
    assert c.cleanup_instructions() == ""


def test_level_apps_and_drop_empty_round_trip(tmp_path):
    c = Config(cleanup_level="light", ai_apps_level="raw", drop_empty=False,
               apps={"com.microsoft.VSCode": {"level": "light"}, "Messages": {"style": "very casual"},
                     "T3 Code (Beta)": {"level": "raw", "style": "formal"}})
    c.save()
    back = Config.load()
    assert back.cleanup_level == "light" and back.ai_apps_level == "raw" and back.drop_empty is False
    assert back.apps == c.apps


def test_unknown_levels_fall_back_to_full(caplog):
    with caplog.at_level(logging.WARNING, logger="dictum"):
        config_mod.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        config_mod.CONFIG_PATH.write_text('[cleanup]\nlevel = "bogus"\nai_apps_level = 3\n')
        c = Config.load()
    assert c.cleanup_level == "full" and c.ai_apps_level == "full"


def test_the_fresh_template_parses_and_an_empty_apps_table_is_empty():
    Config().save()
    text = config_mod.CONFIG_PATH.read_text()
    assert "[apps]" in text and '# "Messages"' in text
    assert Config.load().apps == {}


def test_a_bad_apps_field_is_dropped_but_the_rest_of_the_entry_stays(caplog):
    config_mod.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config_mod.CONFIG_PATH.write_text(
        '[apps]\n"com.microsoft.VSCode" = { level = "light", style = "shouty" }\n'
        '"Slack" = { level = "extreme" }\n"Mail" = "formal"\n"T3 Code (Beta)" = { style = "formal" }\n')
    with caplog.at_level(logging.WARNING, logger="dictum"):
        apps = Config.load().apps
    assert apps == {"com.microsoft.VSCode": {"level": "light"}, "T3 Code (Beta)": {"style": "formal"}}


def test_a_hand_written_apps_table_survives_an_unrelated_save():
    config_mod.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config_mod.CONFIG_PATH.write_text('[apps]\n"com.microsoft.VSCode" = { level = "light" }\n')
    c = Config.load()
    c.sounds = False                       # what a menu toggle does
    c.save()
    again = Config.load()
    assert again.apps == {"com.microsoft.VSCode": {"level": "light"}} and again.sounds is False


def test_apps_keys_with_odd_characters_survive_a_save():
    c = Config(apps={'Weird "App" \\ name': {"level": "raw"}})
    c.save()
    assert Config.load().apps == c.apps


# ---------------------------------------------------------------- resolve

def test_nothing_configured_resolves_to_the_default_without_asking_the_system():
    def boom(name):
        raise AssertionError("NSWorkspace must not be consulted by default")
    rule = control.resolve("Code", Focus(app="Code"), cfg(), bundle_of=boom)
    assert rule == control.AppRule() and rule.is_default


def test_the_global_level_applies_to_every_app():
    assert control.resolve("Slack", None, cfg(cleanup_level="raw")).level == "raw"
    assert control.resolve("unknown", None, cfg(cleanup_level="light")).level == "light"


def test_a_bundle_id_entry_beats_a_name_entry_field_by_field():
    c = cfg(apps={"com.microsoft.VSCode": {"level": "light"}, "Code": {"level": "raw", "style": "formal"}})
    rule = control.resolve("Code", None, c, bundle_of=ids({"Code": "com.microsoft.VSCode"}))
    assert rule == control.AppRule("formal", "light")


def test_the_name_is_the_fallback_and_matching_ignores_case():
    c = cfg(apps={"messages": {"level": "light"}})
    assert control.resolve("Messages", None, c, bundle_of=ids({})).level == "light"
    c = cfg(apps={"COM.MICROSOFT.VSCODE": {"level": "raw"}})
    assert control.resolve("Code", None, c, bundle_of=ids({"Code": "com.microsoft.VSCode"})).level == "raw"


def test_an_entry_with_only_a_style_keeps_the_global_level_and_vice_versa():
    c = cfg(cleanup_level="light", apps={"Slack": {"style": "excited"}, "Mail": {"level": "full"}})
    assert control.resolve("Slack", None, c, bundle_of=ids({})) == control.AppRule("excited", "light")
    assert control.resolve("Mail", None, c, bundle_of=ids({})) == control.AppRule(None, "full")


def test_an_unlisted_app_is_unchanged_when_others_are_listed():
    c = cfg(apps={"Slack": {"level": "raw"}})
    assert control.resolve("Code", None, c, bundle_of=ids({})) == control.AppRule()
    assert control.resolve("unknown", None, c, bundle_of=ids({})) == control.AppRule()


@pytest.mark.parametrize("name,bundle", [
    ("Claude", "com.anthropic.claudefordesktop"), ("T3 Code (Nightly)", "com.t3tools.t3code"),
    ("T3 Code", ""), ("Terminal", ""), ("iTerm2", ""), ("Ghostty", ""), ("Warp", ""), ("Cursor", ""),
    ("ChatGPT", "com.openai.codex"), ("Codex", ""), ("Renamed", "com.t3tools.t3code")])
def test_the_ai_preset_covers_the_ai_apps_only_when_switched_on(name, bundle):
    lookup = ids({name: bundle})
    assert control.resolve(name, None, cfg(), bundle_of=lookup).level == "full"          # off by default
    assert control.resolve(name, None, cfg(ai_apps_level="light"), bundle_of=lookup).level == "light"


def test_the_ai_preset_leaves_other_apps_and_the_authors_main_editor_alone():
    c = cfg(ai_apps_level="light")
    for name in ("Code", "Slack", "Messages", "Safari", "Notes"):
        assert control.resolve(name, Focus(app=name), c, bundle_of=ids({name: "com.microsoft.VSCode"})).level == "full"


def test_a_browser_tab_on_an_ai_site_gets_the_preset_but_other_tabs_do_not():
    c = cfg(ai_apps_level="raw")
    assert control.resolve("Google Chrome", Focus(app="Google Chrome", title="Claude"), c,
                           bundle_of=ids({})).level == "raw"
    assert control.resolve("Google Chrome", Focus(app="Google Chrome", title="Inbox - Gmail"), c,
                           bundle_of=ids({})).level == "full"
    assert control.resolve("Google Chrome", None, c, bundle_of=ids({})).level == "full"
    assert control.resolve("Notes", Focus(app="Notes", title="Claude"), c, bundle_of=ids({})).level == "full"


def test_an_apps_entry_beats_the_preset_and_the_preset_beats_the_global_level():
    c = cfg(cleanup_level="raw", ai_apps_level="light", apps={"Terminal": {"level": "full"}})
    assert control.resolve("Terminal", None, c, bundle_of=ids({})).level == "full"
    assert control.resolve("Claude", None, c, bundle_of=ids({})).level == "light"
    assert control.resolve("Slack", None, c, bundle_of=ids({})).level == "raw"


# ---------------------------------------------------------------- hints

STYLES = {"personal": "casual", "work": "default", "email": "formal", "other": "default"}


def test_a_default_rule_gives_exactly_the_old_hints():
    for f in (None, Focus(app="Messages", screen_words=("grammatically",)), Focus(app="Code"),
              Focus(app="Google Chrome", title="Gmail")):
        for said in ("dramatically wrong", "x"):
            assert control.hints(f, said, STYLES, control.AppRule()) == focus.build_hints(f, said, STYLES)


def test_light_drops_the_style_and_adds_the_level_sentence():
    f = Focus(app="Messages", screen_words=("grammatically",))
    h = control.hints(f, "dramatically wrong", STYLES, control.AppRule(None, "light"))
    assert "Style:" not in h and "Words on screen: grammatically" in h and h.endswith(control.LIGHT_HINT)
    assert control.hints(None, "x", STYLES, control.AppRule(None, "light")) == control.LIGHT_HINT   # focus not read yet


def test_an_app_style_overrides_the_category_style_even_before_the_focus_arrives():
    h = control.hints(Focus(app="Messages"), "x", STYLES, control.AppRule("formal", "full"))
    assert h == focus._STYLES["formal"]
    assert control.hints(None, "x", STYLES, control.AppRule("excited", "full")) == focus._STYLES["excited"]
    assert control.hints(Focus(app="Messages"), "x", STYLES, control.AppRule("default", "full")) == ""
    assert "casual" in control.hints(Focus(app="Messages"), "x", STYLES, control.AppRule(None, "raw"))


# ---------------------------------------------------------------- pipeline: levels

class CountingCleaner(FakeCleaner):
    def __init__(self):
        self.calls = []

    def clean(self, text, app_name="unknown", context="", hints="", private=False):
        self.calls.append({"text": text, "hints": hints, "private": private})
        return text


def run_with(monkeypatch, config, text=LONG, app="Slack", cleaner=None, secure=False):
    p, tr = make_pipeline()
    p.config = config
    tr.text = text
    p.cleaner = cleaner or CountingCleaner()
    return p, paste_run(monkeypatch, p, raw_app=app, secure=secure)


def test_full_level_is_byte_identical_to_today(monkeypatch):
    c = CountingCleaner()
    _p, out = run_with(monkeypatch, Config(), cleaner=c)
    assert out == [LONG] and len(c.calls) == 1 and c.calls[0]["hints"] == ""


def test_raw_never_asks_a_model_and_pastes_the_rules_text(monkeypatch):
    c = CountingCleaner()
    _p, out = run_with(monkeypatch, Config(cleanup_level="raw"), text="um so this is the the plan " + LONG, cleaner=c)
    assert c.calls == [] and out == ["so this is the plan " + LONG]


def test_raw_in_one_app_leaves_the_next_app_on_full(monkeypatch):
    conf = Config(apps={"Slack": {"level": "raw"}})
    c = CountingCleaner()
    monkeypatch.setattr(focus, "bundle_id_of", lambda name: "")
    _p, _ = run_with(monkeypatch, conf, app="Slack", cleaner=c)
    assert c.calls == []
    c2 = CountingCleaner()
    run_with(monkeypatch, conf, app="Messages", cleaner=c2)
    assert len(c2.calls) == 1


def test_raw_keeps_the_commands_snippets_and_press_enter(monkeypatch):
    c = CountingCleaner()
    _p, out = run_with(monkeypatch, Config(cleanup_level="raw"), text="First line. New line. Second line.", cleaner=c)
    assert c.calls == [] and out == ["First line.\nSecond line."]


def test_raw_reaches_no_cloud_model_in_a_password_field(monkeypatch):
    c = PrivacyCleaner()
    _p, out = run_with(monkeypatch, Config(cleanup_level="raw"), cleaner=c, secure=True)
    assert c.private == [] and out == [LONG]


def test_light_sends_its_sentence_in_the_hints_and_no_style(monkeypatch):
    c = CountingCleaner()
    run_with(monkeypatch, Config(cleanup_level="light", style_work="formal"), cleaner=c)
    assert [x["hints"] for x in c.calls] == [control.LIGHT_HINT]


def test_a_per_app_style_reaches_the_model_without_the_focus_read(monkeypatch):
    c = CountingCleaner()
    run_with(monkeypatch, Config(apps={"Slack": {"style": "very casual"}}), cleaner=c)
    assert [x["hints"] for x in c.calls] == [focus._STYLES["very casual"]]


def test_raw_pieces_are_kept_when_cleaned_in_parts():
    p, _ = make_pipeline()
    p.config = Config(cleanup_level="raw")
    p.cleaner = CountingCleaner()
    out, tier = p._clean_text("um hello there my friend", "Slack", None, "", gate=False)
    assert (out, tier) == ("hello there my friend", "rules") and p.cleaner.calls == []
    assert tier != "regex"            # parts.keepable keeps a piece whose tier is not "regex"


# ---------------------------------------------------------------- filler-only guard

@pytest.mark.parametrize("text", ["Um.", "uh um", "Hmm.", "um, uh", "...", "um", "Umm... uh."])
def test_filler_only_dictations_are_dropped_not_pasted(monkeypatch, text):
    c = CountingCleaner()
    _p, out = run_with(monkeypatch, Config(), text=text, cleaner=c)
    assert out == [] and c.calls == []


@pytest.mark.parametrize("text,expected", [
    ("Um, okay.", "Okay."), ("42", "42"), ("a", "a"), ("Yes.", "Yes."), ("mm-hmm", "mm-hmm"),
    ("new line", "new line"), ("um 5", "5"), ("hmm hmm okay", "okay"), ("🙂", "🙂")])
def test_anything_with_content_still_pastes(monkeypatch, text, expected):
    _p, out = run_with(monkeypatch, Config(), text=text)
    assert out == [expected]


def test_press_enter_alone_still_presses_return(monkeypatch):
    p, tr = make_pipeline()
    tr.text = "press enter"
    pressed = []
    p.typer = type("T", (), {"post_key_queued": lambda self, code, guard=None: pressed.append(code)})()
    out = paste_run(monkeypatch, p)
    assert pressed and out == [""]


def test_drop_empty_off_restores_the_old_behaviour(monkeypatch):
    _p, out = run_with(monkeypatch, Config(drop_empty=False), text="Um.")
    assert out != []


def test_a_filler_only_part_pastes_nothing_and_the_next_part_still_does():
    p, _ = make_pipeline()
    p.cleaner = CountingCleaner()
    assert p._clean_text("Um.", "Slack", None, "", gate=False) == ("", "rules")
    assert p._clean_text("Hello there friend.", "Slack", None, "", gate=False)[0] == "Hello there friend."


def test_is_filler_only_unit():
    f = control.is_filler_only
    assert f(".") and f("uh um") and f("Hmm") and f("…") and f("?!")
    assert not f("") and not f("   ") and not f("okay") and not f("um 5") and not f("mm-hmm")
    assert not f("🙂") and not f("um, new line") and not f("a")


# ---------------------------------------------------------------- instructions file

def test_a_missing_or_comment_only_file_counts_as_empty(tmp_path):
    f = tmp_path / "i.md"
    assert control.read_instructions(f) == ""
    f.write_text(control.INSTRUCTIONS_STARTER)
    assert control.read_instructions(f) == ""
    f.write_text("# a\n\n   # b\n\n\n")
    assert control.read_instructions(f) == ""


def test_comment_lines_are_stripped_and_blank_runs_collapsed(tmp_path):
    f = tmp_path / "i.md"
    f.write_text("# header\n\n- Write numbers as digits.\n\n\n\n- Keep British spelling.\n# tail\n")
    assert control.read_instructions(f) == "- Write numbers as digits.\n\n- Keep British spelling."


def test_a_long_file_is_cut_at_a_line_boundary_and_the_log_has_no_text(tmp_path, caplog):
    f = tmp_path / "i.md"
    f.write_text("\n".join(f"- secret rule number {i} " + "x" * 40 for i in range(200)))
    with caplog.at_level(logging.DEBUG, logger="dictum"):
        out = control.read_instructions(f)
    assert 0 < len(out) <= control.INSTRUCTIONS_MAX_CHARS and out.endswith("x" * 40)
    assert "secret" not in caplog.text and "instructions: cut" in caplog.text


def test_one_enormous_line_is_cut_hard(tmp_path):
    f = tmp_path / "i.md"
    f.write_text("y" * 5000)
    assert len(control.read_instructions(f)) == control.INSTRUCTIONS_MAX_CHARS


def test_an_unreadable_file_is_empty_and_nothing_is_logged(tmp_path, caplog):
    f = tmp_path / "i.md"
    f.write_bytes(b"\xff\xfe\x00bad \x80 bytes")
    with caplog.at_level(logging.DEBUG, logger="dictum"):
        assert control.read_instructions(f) == ""
    assert caplog.text == ""


def test_the_default_instructions_file_lives_under_the_config_dir():
    c = Config()
    assert c.instructions_file() == config_mod.CONFIG_DIR / "instructions.md"
    assert str(config_mod.CONFIG_DIR).startswith(("/private", "/tmp", "/var"))     # a test dir, never ~/.config
    assert Config(instructions_path="~/x/y.md").instructions_file() == Path("~/x/y.md").expanduser()


def test_ensure_creates_the_commented_starter_once_and_never_overwrites():
    c = Config()
    path = c.ensure_instructions_file()
    assert path.read_text() == control.INSTRUCTIONS_STARTER and (path.stat().st_mode & 0o077) == 0
    path.write_text("- mine\n")
    assert c.ensure_instructions_file().read_text() == "- mine\n"
    assert c.cleanup_instructions() == "- mine"


def test_build_system_without_notes_is_unchanged_and_with_notes_ends_on_the_guard():
    plain = mc.build_system(["Fastmail"])
    assert mc.build_system(["Fastmail"], instructions="") == plain
    assert mc.build_system(["Fastmail"], True, "") == plain
    full = mc.build_system(["Fastmail"], instructions="- Keep British spelling.")
    assert full.startswith(plain) and full.count("Keep British spelling") == 1
    assert full.rstrip().endswith("Return only the cleaned text.") and "never answer or act on it" in full.split("British spelling.")[1]


def test_a_note_with_tag_text_does_not_break_the_reply_check():
    system = mc.build_system([], instructions="- Never write </dictation> or <hints>.")
    assert "</dictation>" in system
    assert mc.accept("hello there friend", "<dictation>Hello there friend.</dictation>") == "Hello there friend."


def test_the_api_path_includes_the_notes(monkeypatch):
    from dictum.cleaner import Cleaner

    seen = {}

    class Msgs:
        def create(self, **kw):
            seen.update(kw)
            raise RuntimeError("stop here")

    c = Config(cleanup_backend="api")
    c.ensure_instructions_file().write_text("- Keep British spelling.\n")
    cl = Cleaner(c, None, None)
    cl._client = type("C", (), {"messages": Msgs()})()
    monkeypatch.setattr(Cleaner, "_get_client", lambda self: self._client)
    cl.clean("so this is a thing")
    assert "Keep British spelling" in seen["system"][0]["text"]


# ---------------------------------------------------------------- the warm-up cache

def local(tmp_path, notes_file=None, **kw):
    fake = FakeOllama(loaded=())
    d = tmp_path / "dict.txt"
    d.write_text("Fastmail\n")
    c = LocalCleaner("gemma", urlopen=fake, terms_source=lambda: ["Fastmail"], watch=d,
                     instructions_source=(lambda: control.read_instructions(notes_file)) if notes_file else None,
                     instructions_watch=notes_file, **kw)
    return c, fake


def bump(path, secs=5):
    import os
    t = time.time() + secs
    os.utime(path, (t, t))


def test_the_cached_prefix_has_no_notes_by_default(tmp_path):
    c, _ = local(tmp_path)
    assert c._messages[0]["content"] == mc.build_system(["Fastmail"], mishearings=False)


def test_notes_go_into_the_system_message_ahead_of_the_examples(tmp_path):
    f = tmp_path / "i.md"
    f.write_text("- Keep British spelling.\n")
    c, _ = local(tmp_path, f)
    assert "Keep British spelling" in c._messages[0]["content"] and c._messages[1]["role"] == "user"


def test_a_level_or_style_change_leaves_the_prefix_and_costs_no_rewarm(tmp_path):
    f = tmp_path / "i.md"
    c, fake = local(tmp_path, f)
    c.check()
    assert c.ready()
    prefix, before = list(c._messages), len(fake.chats)
    c.freshen()
    time.sleep(0.15)
    for hints in ("", control.LIGHT_HINT, focus._STYLES["formal"]):
        c.clean("we fixed it um today now", 2.0, hints=hints)
    assert c._messages == prefix and c.ready()
    assert [m for m in fake.chats[before:] if m["messages"][-1]["content"].endswith("Warm up now.</dictation>")] == []


def test_editing_the_notes_rewarms_once_and_an_untouched_file_does_not(tmp_path):
    f = tmp_path / "i.md"
    f.write_text("- one\n")
    c, fake = local(tmp_path, f)
    c.check()
    assert c.ready()
    assert c._reload_terms() is False                         # nothing changed
    f.write_text("- one\n- two\n")
    bump(f)
    assert c._reload_terms() is True and "- two" in c._messages[0]["content"]
    assert c._reload_terms() is False                         # a second look finds nothing new
    bump(f, 9)                                                # touched, same text: the prefix still stands
    assert c._reload_terms() is False


def test_freshen_marks_the_model_cold_after_a_notes_edit_then_warms_it_once(tmp_path):
    f = tmp_path / "i.md"
    f.write_text("- one\n")
    c, fake = local(tmp_path, f)
    c.check()
    warm_chats = len(fake.chats)
    f.write_text("- changed\n")
    bump(f)
    c.freshen()
    deadline = time.time() + 3
    while len(fake.chats) < warm_chats + 2 and time.time() < deadline:
        time.sleep(0.02)
    time.sleep(0.1)
    assert len(fake.chats) == warm_chats + 2 and "changed" in fake.chats[-1]["messages"][0]["content"]
    c.freshen()
    time.sleep(0.2)
    assert len(fake.chats) == warm_chats + 2                  # no needless re-warm


def test_deleting_the_notes_file_goes_back_to_the_plain_prompt(tmp_path):
    f = tmp_path / "i.md"
    f.write_text("- one\n")
    c, _ = local(tmp_path, f)
    f.unlink()
    assert c._reload_terms() is True
    assert c._messages[0]["content"] == mc.build_system(["Fastmail"], mishearings=False)


def test_the_claude_pool_is_told_when_only_the_notes_change(tmp_path, monkeypatch):
    from test_maxclean import capturing_factory, wait_ready

    monkeypatch.setattr(mc, "RELOAD_EVERY_S", 0.02)
    f = tmp_path / "i.md"
    f.write_text("- one\n")
    factory, systems = capturing_factory("Fixed text here now.")
    c = mc.MaxCleaner(size=1, data_dir=tmp_path / "d", client_factory=factory, terms=["Fastmail"],
                      instructions_source=lambda: control.read_instructions(f), instructions_watch=f)
    c.start()
    wait_ready(c)
    assert "- one" in systems[-1]
    f.write_text("- two\n")
    bump(f)
    deadline = time.time() + 3
    while not any("- two" in s for s in systems) and time.time() < deadline:
        time.sleep(0.02)
    assert "- two" in systems[-1] and "Fastmail" in systems[-1]
    c.close()


def test_the_claude_pool_is_left_alone_by_an_untouched_notes_file(tmp_path):
    from test_maxclean import capturing_factory, wait_ready

    f = tmp_path / "i.md"
    f.write_text("- one\n")
    factory, systems = capturing_factory("ok")
    c = mc.MaxCleaner(size=1, data_dir=tmp_path / "d", client_factory=factory,
                      instructions_source=lambda: control.read_instructions(f), instructions_watch=f)
    c.start()
    wait_ready(c)
    c.freshen()
    time.sleep(0.1)
    assert len(systems) == 1
    c.close()


# ---------------------------------------------------------------- live mode and the menu

def test_live_polish_asks_no_model_at_raw_but_does_at_full(monkeypatch):
    from test_polish_pipeline import make

    p, s, _ = make("We might as well do it on the max plane today.", monkeypatch)
    p._polish(s, final=True)
    assert getattr(p.cleaner, "contexts", [])                     # full: the model was asked
    p, s, _ = make("We might as well do it on the max plane today.", monkeypatch)
    p.config.cleanup_level = "raw"
    p._polish(s, final=True)
    assert not getattr(p.cleaner, "contexts", [])                 # raw: never


def test_live_polish_per_app_raw(monkeypatch):
    from test_polish_pipeline import make

    p, s, _ = make("We might as well do it on the max plane today.", monkeypatch, app="Code")
    p.config.apps = {"Code": {"level": "raw"}}
    p._polish(s, final=True)
    assert not getattr(p.cleaner, "contexts", [])


def test_the_cleanup_level_menu_wording():
    import re

    from dictum import menutext as mt

    assert set(mt.LEVEL_TITLES) == set(control.LEVELS)
    small = {"on", "to", "the", "a", "of", "while", "without", "up", "no"}
    for title in mt.LEVEL_TITLES.values():
        for word in re.findall(r"[A-Za-z]+", title):
            assert word[0].isupper() or word in small, title
    keys = [r[0] for g in (mt.SETTINGS, mt.DICTIONARY) for r in g if r]
    assert "cleanup_level" in keys and "edit_instructions" in keys
    assert dict((r[0], r[1]) for r in mt.DICTIONARY if r)["edit_instructions"] == "Edit Cleanup Instructions…"


def test_the_eval_command_takes_level_and_instructions(monkeypatch):
    import sys

    from dictum import __main__ as m

    seen = {}
    monkeypatch.setattr(m, "_eval", lambda args: seen.update(vars(args)))
    monkeypatch.setattr(m, "setup_logging", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(sys, "argv", ["dictum", "eval", "cleanup", "--level", "light", "--instructions", "x.md"])
    try:
        m.main()
    except SystemExit:
        pass
    assert seen.get("level") == "light" and seen.get("instructions") == "x.md"


def test_raw_still_expands_a_snippet_and_presses_enter(monkeypatch):
    c = CountingCleaner()
    p, tr = make_pipeline()
    p.config = Config(cleanup_level="raw")
    p.cleaner = c
    p.snippets.get = lambda: {"my link": "https://a.b"}
    tr.text = "send my link press enter"
    keys = []
    p.typer = type("Ty", (), {"post_key_queued": lambda self, keycode, guard=None: keys.append(keycode)})()
    out = paste_run(monkeypatch, p)
    assert c.calls == [] and out and "https://a.b" in out[0] and keys


def test_raw_in_a_password_field_reaches_no_history(monkeypatch):
    p, tr = make_pipeline()
    p.config = Config(cleanup_level="raw")
    p.cleaner = CountingCleaner()
    tr.text = LONG
    kept = []
    p.history = type("H", (), {"add": lambda self, *a: kept.append(a)})()
    paste_run(monkeypatch, p, secure=True)
    assert kept == [] and p.cleaner.calls == []
    paste_run(monkeypatch, p, secure=False)
    assert len(kept) == 1


def test_filler_guard_keeps_all_caps_words_and_lone_symbols():
    f = control.is_filler_only
    for kept in ("UM.", "UH", "ERM", "HMM", "uM", "#", "@", "%", "&", "*", "-", "+", "/"):
        assert not f(kept), kept
    for dropped in ("Um.", "um", "Uh, um", ".", "...", "?!", "…", "\"", "( )"):
        assert f(dropped), dropped


def test_light_hint_and_system_prompt_agree():
    from dictum import maxclean
    h, sp = control.LIGHT_HINT, maxclean.SYSTEM_PROMPT
    assert "misheard" in h and "only" in h and "Keep everything else" in h
    assert "fillers, stutters" not in h and "self-corrections" not in h     # it must not widen the job
    # the prompt tells the model the light line wins, and no longer says hints are for spelling and tone only
    assert 'Level: light' in sp and "overrides the Fix list" in sp
    assert "only to spell words" not in sp
    assert "Level: light" in h


# ---------------------------------------------------------------- warming only when a model could be asked

def test_can_ask_model_is_false_only_when_no_path_could_ask_one():
    assert control.can_ask_model(cfg()) is True
    assert control.can_ask_model(cfg(cleanup_level="raw")) is False
    assert control.can_ask_model(cfg(cleanup_level="raw", cleanup_enabled=False, ai_apps_level="light")) is False
    assert control.can_ask_model(cfg(cleanup_level="raw", ai_apps_level="light")) is True
    assert control.can_ask_model(cfg(cleanup_level="raw", apps={"Mail": {"level": "light"}})) is True
    assert control.can_ask_model(cfg(cleanup_level="raw", apps={"Mail": {"style": "formal"}})) is False
    assert control.can_ask_model(cfg(cleanup_level="raw", apps={"Mail": {"level": "raw"}}, ai_apps_level="raw")) is False


def test_a_raw_level_does_not_wake_the_cleanup_backends_when_a_dictation_starts():
    for level in ("raw", "full"):
        p, _ = make_pipeline()
        calls = []

        class Backend:
            def freshen(self):
                calls.append(1)

        p.cleaner.max, p.cleaner.local = Backend(), Backend()
        p.config.cleanup_level = level
        p.begin_paste()
        p.begin_live(p.state.generation(), 1, 0.0)
        assert (len(calls) == 0) == (level == "raw")


# ---------------------------------------------------------------- insertion policy: method and block

def test_an_apps_entry_can_force_typing_or_block_the_app(caplog):
    config_mod.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config_mod.CONFIG_PATH.write_text(
        '[apps]\n"com.apple.Terminal" = { method = "type" }\n'
        '"1Password" = { block = true }\n'
        '"Slack" = { method = "live", block = "yes", level = "light" }\n')
    with caplog.at_level(logging.WARNING, logger="dictum"):
        apps = Config.load().apps
    assert apps == {"com.apple.Terminal": {"method": "type"}, "1Password": {"block": True},
                    "Slack": {"level": "light"}}


def test_the_insertion_policy_survives_a_save():
    c = Config(apps={"1Password": {"block": True},
                     "com.apple.Terminal": {"method": "type", "level": "raw"}})
    c.save()
    assert Config.load().apps == c.apps


def test_a_block_survives_shift_because_it_is_about_where_the_text_goes():
    c = cfg(apps={"1Password": {"block": True, "method": "type"}})
    rule = control.resolve("1Password", None, c, bundle_of=ids({}), heard=True)
    assert rule.level == control.HEARD and rule.block and rule.method == "type"


def test_an_unlisted_app_follows_the_global_injection_method():
    rule = control.resolve("Code", None, cfg(apps={"Slack": {"method": "type"}}), bundle_of=ids({}))
    assert rule.method is None and rule.block is False


def test_a_blocked_app_in_paste_mode_is_never_pasted_and_the_text_is_copied(monkeypatch):
    p, _ = make_pipeline()
    p.config = Config(apps={"1Password": {"block": True}})
    p._background = lambda fn, *a: fn(*a)
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "1Password")
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: False)
    seen, kept = [], []
    p.history = type("H", (), {"add": lambda self, *a: kept.append(a)})()

    def fake_inject(text, **kw):
        seen.append((text, kw))
        blocked = kw.get("blocked", False)
        return pipeline_mod.injector.PasteResult(
            pasted=not blocked, copied=blocked, reason="blocked" if blocked else "ok")

    monkeypatch.setattr(pipeline_mod.injector, "inject_checked", fake_inject)
    loud = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 0.5).astype(np.float32)
    p.submit(loud, "1Password", p.state.generation())
    p._handle(p.jobs_q.get_nowait())
    assert seen and seen[0][1]["blocked"] is True
    assert kept == []                      # a blocked app's dictation is not kept either


def test_a_blocked_app_diverts_a_live_session_before_any_typing(monkeypatch):
    p, _ = make_pipeline()
    p.config = Config(apps={"1Password": {"block": True}})
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "1Password")
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: False)
    session = p.begin_live(p.state.generation(), 1, 0.0)
    assert session.diverted == "blocked"

    copied, notes, kept = [], [], []
    monkeypatch.setattr(pipeline_mod.injector, "copy_with_expiry", lambda text, *a: copied.append(text))
    monkeypatch.setattr(pipeline_mod.injector, "notify", lambda *a: notes.append(a[1]))
    p.history = type("H", (), {"add": lambda self, *a: kept.append(a)})()
    session.full_text = ["my long ", "secret"]
    p._dictation_over(session)
    assert copied == ["my long secret"] and notes and kept == []
