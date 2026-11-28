"""Redo Last As: the last dictation again as Formal / Casual / Very Casual / Email / As Heard.
It replaces the old text only when the field read-back proves it is still there."""
import numpy as np
import pytest

import dictum.pipeline as pipeline_mod
from dictum import menutext, redo
from dictum.config import Config
from dictum.history import Entry, History
from dictum.pipeline import Pipeline
from dictum.state import AppState

FINAL = "Hello Sam, I will send the report tomorrow."
RAW = "um hello Sam I will send the report tomorrow"
STYLED = "Dear Sam, I shall send the report tomorrow."


# ---- find_span ----------------------------------------------------------------------------

def test_find_span_exact_at_the_end():
    before = "Notes:\n" + FINAL
    start, end = redo.find_span(before, FINAL)
    assert before[start:end] == FINAL and end == len(before)


def test_find_span_allows_trailing_whitespace_only():
    before = "x " + FINAL + " \n"
    start, end = redo.find_span(before, FINAL)
    assert before[start:end] == FINAL


def test_find_span_tolerates_changed_spacing():
    before = "Hi there. " + FINAL.replace(" ", " ", 1).replace("Sam,", "Sam,\n")
    span = redo.find_span(before, FINAL)
    assert span is not None and before[span[1]:].strip() == ""


def test_find_span_final_with_a_leading_space():
    before = "Thanks." + " " + FINAL
    span = redo.find_span(before, " " + FINAL)
    assert before[span[0]:span[1]] == FINAL


def test_find_span_none_when_one_word_was_edited():
    assert redo.find_span(FINAL.replace("report", "doc"), FINAL) is None


def test_find_span_none_for_a_single_word():
    assert redo.find_span("so yes", "yes") is None


def test_find_span_none_when_more_text_follows():
    assert redo.find_span(FINAL + " And then more.", FINAL) is None


def test_utf16_units_count_an_emoji_as_two():
    assert redo.utf16_len("a😀b") == 4 and redo.utf16_len("abc") == 3


# ---- acceptable ---------------------------------------------------------------------------

@pytest.mark.parametrize("out", ["", "   ", "Sure, here is the rewrite: Dear Sam", "I'm sorry, I can't do that.",
                                 "<selected>x</selected>", " ".join(["word"] * 80)])
def test_acceptable_rejects(out):
    assert not redo.acceptable(RAW, out)


def test_acceptable_accepts_a_normal_rewrite():
    assert redo.acceptable(RAW, STYLED)


def test_acceptable_allows_a_short_message_to_grow_into_an_email():
    assert redo.acceptable("sounds good", "Sounds good to me. Let me know if you need anything else from my side.")


# ---- the run ------------------------------------------------------------------------------

class Field:
    """A text field the injector reads and selects in, like Accessibility does."""

    def __init__(self, before, selected="", after="", honours_select=True):
        self.before, self.selected, self.after = before, selected, after
        self.honours_select = honours_select
        self.selects = []

    def state(self):
        return self.before, self.after, self.selected

    def select(self, location, length):
        self.selects.append((location, length))
        if self.honours_select:
            text = self.before + self.selected + self.after
            units = text.encode("utf-16-le")
            self.before = units[:2 * location].decode("utf-16-le")
            self.selected = units[2 * location:2 * (location + length)].decode("utf-16-le")
            self.after = units[2 * (location + length):].decode("utf-16-le")
        return True


class Env:
    pass


def setup(monkeypatch, tmp_path, field, app="Messages", style_out=STYLED, **cfg):
    state = AppState()
    state.ready = True
    config = Config(dictionary_path=str(tmp_path / "dictionary.txt"), **cfg)

    class Cleaner_:
        last_tier = "local"
        transforms = []

        def transform(self, selected, request):
            self.transforms.append((selected, request))
            return style_out

        def clean(self, *a, **k):
            raise AssertionError("redo never uses the cleanup prompt")

    history = History(tmp_path / "h", keep_audio=5)
    history.add("Messages", RAW, FINAL, np.ones(1600, dtype=np.float32))
    p = Pipeline(None, Cleaner_(), state, config)
    p.history = history
    p._rules = lambda text, found: text
    env = Env()
    env.p, env.history, env.field = p, history, field
    env.pasted, env.copied, env.notes = [], [], []
    inj = pipeline_mod.injector
    monkeypatch.setattr(inj, "field_state", lambda: field.state() if field is not None else None)
    monkeypatch.setattr(inj, "select_range", lambda l, n: field.select(l, n))
    monkeypatch.setattr(inj, "inject_checked",
                    lambda t, **k: env.pasted.append(t) or inj.PasteResult())
    monkeypatch.setattr(inj, "copy_only", env.copied.append)
    monkeypatch.setattr(inj, "notify", lambda *a: env.notes.append(a[1]))
    monkeypatch.setattr(inj, "frontmost_app", lambda: app)
    return env


def test_a_proven_field_gets_its_old_text_selected_then_replaced(monkeypatch, tmp_path):
    field = Field("Earlier note. " + FINAL)
    env = setup(monkeypatch, tmp_path, field)
    audio_before = env.history.recent(1)[0].audio
    redo.run(env.p, "formal")
    assert field.selects == [(redo.utf16_len("Earlier note. "), redo.utf16_len(FINAL))]
    assert env.pasted == [STYLED] and env.copied == []
    first = env.history.recent(1)[0]
    assert (first.raw, first.final, first.audio) == (RAW, STYLED, audio_before)


def test_the_unit_offsets_are_utf16_for_emoji_before_the_text(monkeypatch, tmp_path):
    field = Field("Hey 😀 " + FINAL)
    env = setup(monkeypatch, tmp_path, field)
    redo.run(env.p, "casual")
    assert field.selects[0][0] == redo.utf16_len("Hey 😀 ") and env.pasted


def test_the_model_starts_from_the_heard_words_not_the_last_style(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL))
    redo.run(env.p, "email")
    redo.run(env.p, "formal")
    sources = [s for s, _ in env.p.cleaner.transforms]
    assert sources == ["hello Sam I will send the report tomorrow"] * 2    # fillers gone, same words
    assert "email" in env.p.cleaner.transforms[0][1].lower()


def test_a_selection_the_user_made_is_replaced_without_selecting_anything(monkeypatch, tmp_path):
    field = Field("", selected="whatever the user picked")
    env = setup(monkeypatch, tmp_path, field)
    redo.run(env.p, "formal")
    assert field.selects == [] and env.pasted == [STYLED]


def test_when_the_selection_cannot_be_proven_the_caret_is_restored_and_it_pastes_at_the_cursor(monkeypatch, tmp_path):
    field = Field("Earlier. " + FINAL, honours_select=False)
    env = setup(monkeypatch, tmp_path, field)
    redo.run(env.p, "formal")
    assert field.selects[-1] == (redo.utf16_len("Earlier. " + FINAL), 0)      # caret put back
    assert env.pasted and any("left alone" in n for n in env.notes)


def test_an_unreadable_field_pastes_at_the_cursor_and_says_so(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, None, app="Code")
    monkeypatch.setattr(pipeline_mod.injector, "select_range", lambda *a: pytest.fail("no selecting"))
    redo.run(env.p, "formal")
    assert env.pasted == [STYLED] and any("still there" in n for n in env.notes)


def test_an_unreadable_field_with_the_clipboard_setting_pastes_nothing(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, None, app="Code", redo_unreadable="clipboard")
    redo.run(env.p, "formal")
    assert env.pasted == [] and env.copied == [STYLED]
    assert [e.final for e in env.history.recent(5)] == [FINAL]          # no new entry


def test_text_that_was_edited_by_hand_is_not_replaced(monkeypatch, tmp_path):
    field = Field(FINAL.replace("report", "doc"))
    env = setup(monkeypatch, tmp_path, field)
    redo.run(env.p, "formal")
    assert field.selects == [] and env.pasted == [" " + STYLED]     # at the cursor, spaced like a dictation


def test_a_password_field_at_the_start_does_nothing_at_all(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL))
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: True)
    monkeypatch.setattr(pipeline_mod.injector, "field_state", lambda: pytest.fail("no field read"))
    redo.run(env.p, "formal")
    assert env.p.cleaner.transforms == [] and env.pasted == [] and env.copied == []
    assert len(env.history.recent(5)) == 1


def test_a_password_field_appearing_after_the_model_pastes_nothing(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL))
    flag = {"secure": False}
    real = env.p.cleaner.transform

    def transform(s, r):
        flag["secure"] = True
        return real(s, r)

    env.p.cleaner.transform = transform
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: flag["secure"])
    redo.run(env.p, "formal")
    assert env.pasted == [] and env.copied == [] and len(env.history.recent(5)) == 1


def test_a_different_app_in_front_gets_the_text_on_the_clipboard(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL))
    fronts = iter(["Messages", "Slack", "Slack", "Slack"])
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: next(fronts))
    redo.run(env.p, "formal")
    assert env.pasted == [] and env.copied == [STYLED]


def test_no_model_reply_says_so_and_pastes_nothing(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL), style_out=None)
    redo.run(env.p, "formal")
    assert env.pasted == [] and any("Ollama" in n for n in env.notes)
    assert len(env.history.recent(5)) == 1 and env.p.state.status_text == ""


def test_a_runaway_reply_is_rejected(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL), style_out=" ".join(["blah"] * 200))
    redo.run(env.p, "formal")
    assert env.pasted == [] and env.notes


def test_as_heard_asks_no_model_and_only_applies_the_dictionary(monkeypatch, tmp_path):
    (tmp_path / "dictionary.txt").write_text("Dictum = zentriks\n")
    env = setup(monkeypatch, tmp_path, Field("x " + FINAL))
    env.history.add("Messages", "um the zentriks thing", "The zentriks thing.")
    env.p.cleaner.transform = lambda *a: pytest.fail("As Heard asks no model")
    env.field.before = "x The zentriks thing."
    redo.run(env.p, "raw")
    assert env.pasted == ["um the Dictum thing"]


def test_formal_never_reaches_claude_even_when_it_is_the_cleanup_backend(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL), cleanup_backend="max")

    class Boom:
        def __getattr__(self, name):
            raise AssertionError("Claude was asked")

    env.p.cleaner.max = Boom()
    env.p._get_client = Boom()
    redo.run(env.p, "formal")
    assert env.pasted == [STYLED]


def test_the_claude_api_is_asked_only_when_that_is_the_users_setting_and_never_for_a_password_field(monkeypatch, tmp_path):
    class Resp:
        stop_reason = "end_turn"
        content = [type("C", (), {"text": STYLED})()]

    class Client:
        calls = 0

        class messages:
            @staticmethod
            def create(**kw):
                Client.calls += 1
                return Resp

    env = setup(monkeypatch, tmp_path, Field(FINAL), style_out=None, cleanup_backend="api")
    env.p.cleaner._get_client = lambda: Client
    redo.run(env.p, "formal")
    assert Client.calls == 1 and env.pasted == [STYLED]
    assert redo.restyle(env.p, "x y z", "formal", private=True) is None
    local = setup(monkeypatch, tmp_path, Field(FINAL), style_out=None, cleanup_backend="local")
    local.p.cleaner._get_client = lambda: Client
    redo.run(local.p, "formal")
    assert Client.calls == 1 and local.pasted == []


def test_in_a_terminal_the_result_is_one_line(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, None, app="Terminal", style_out="Dear Sam,\nI shall send the report tomorrow.")
    redo.run(env.p, "email")
    assert env.pasted == ["Dear Sam, I shall send the report tomorrow."]


def test_no_history_says_so(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL))
    env.p.history = None
    redo.run(env.p, "formal")
    assert env.notes == ["No dictations yet"] and env.pasted == []


def test_the_log_line_has_no_dictated_text(monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO", logger="dictum")
    env = setup(monkeypatch, tmp_path, Field(FINAL))
    redo.run(env.p, "formal")
    assert "land=replace" in caplog.text and "Sam" not in caplog.text and "report" not in caplog.text


def test_the_pipeline_method_runs_it_off_the_calling_thread(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL))
    queued = []
    env.p._background = lambda fn, *a: queued.append((fn, a))
    env.p.redo_last("formal")
    assert queued == [(redo.run, (env.p, "formal"))] and env.pasted == []


# ---- history / menu / config --------------------------------------------------------------

def test_history_add_can_reuse_an_audio_file_without_writing_another(tmp_path):
    h = History(tmp_path / "h", keep_audio=5)
    h.add("Code", "raw one", "final one", np.ones(1600, dtype=np.float32))
    wavs = sorted((tmp_path / "h").glob("*.wav"))
    name = h.recent(1)[0].audio
    h.add("Code", "raw one", "final two", audio_name=name)
    assert sorted((tmp_path / "h").glob("*.wav")) == wavs
    assert [(e.final, e.audio) for e in h.recent(2)] == [("final two", name), ("final one", name)]
    assert h.load_audio(h.recent(1)[0]) is not None


def test_history_add_signature_still_works_for_old_callers(tmp_path):
    h = History(tmp_path / "h")
    h.add("Code", "raw", "final")
    assert h.recent(1)[0] == Entry(h.recent(1)[0].at, "Code", "raw", "final", "")


def test_the_menu_has_the_redo_submenu_in_title_case():
    assert any(r and r[0] == "redo" for r in menutext.RECENT_TAIL)      # the last row of Recent Dictations
    assert [r[1] for r in menutext.REDO if r] == ["Formal", "Casual", "Very Casual", "Email", "As Heard"]
    assert "restyling" in menutext.NOTES


def test_redo_unreadable_config_default_roundtrip_and_bad_value(tmp_path, monkeypatch):
    from dictum import config as config_mod
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    assert Config.load().redo_unreadable == "paste"
    cfg = Config.load()
    cfg.redo_unreadable = "clipboard"
    cfg.save()
    assert Config.load().redo_unreadable == "clipboard"
    (tmp_path / "config.toml").write_text('[history]\nredo_unreadable = "teleport"\n')
    assert Config.load().redo_unreadable == "paste"


def test_select_range_is_false_not_a_crash_when_accessibility_fails(monkeypatch):
    import ApplicationServices
    from dictum import injector
    monkeypatch.setattr(ApplicationServices, "AXUIElementCreateSystemWide",
                        lambda: (_ for _ in ()).throw(RuntimeError("no AX")))
    assert injector.select_range(0, 3) is False


# ---- review fixes -------------------------------------------------------------------------

@pytest.mark.parametrize("src,out", [
    ("okay sounds good see you at six", "Okay, sounds good. See you at six!"),
    ("sure I can do that tomorrow", "Sure, I can do that tomorrow."),
    ("of course happy to help with the move", "Of course, happy to help with the move."),
    ("here is the report you asked for", "Here is the report you asked for."),
    ("I'm sorry but I can't make it on Friday", "I'm sorry, but I can't make it on Friday."),
    ("I am unable to attend the meeting", "I am unable to attend the meeting."),
    ("certainly no problem", "Certainly, no problem."),
    ("I can't help with the move this weekend sorry", "I can't help with the move this weekend, sorry!"),
])
def test_acceptable_keeps_ordinary_messages_that_open_like_a_preamble_or_refusal(src, out):
    assert redo.acceptable(src, out)


@pytest.mark.parametrize("out", ["Sure, here is the rewrite:\nDear Sam", "Okay! Here's the formal version: Dear Sam",
                                 "I can't help with that request.", "I'm sorry, but I can't assist with that.",
                                 "As an AI, I do not have opinions."])
def test_acceptable_still_rejects_real_preambles_and_refusals(out):
    assert not redo.acceptable(RAW, out)


def test_a_new_dictation_during_the_restyle_sends_it_to_the_clipboard(monkeypatch, tmp_path):
    field = Field("Earlier. " + FINAL)
    env = setup(monkeypatch, tmp_path, field)
    real = env.p.cleaner.transform

    def bump(sel, req):
        env.p.state.bump_generation()
        return real(sel, req)
    env.p.cleaner.transform = bump
    redo.run(env.p, "formal")
    assert env.pasted == [] and env.copied == [STYLED] and field.selects == []
    assert any("moved on" in n for n in env.notes)


def test_typing_after_the_click_sends_it_to_the_clipboard_and_selects_nothing(monkeypatch, tmp_path):
    field = Field("Earlier. " + FINAL)
    env = setup(monkeypatch, tmp_path, field)
    env.p.user_input_at = lambda: float("inf")
    redo.run(env.p, "formal")
    assert env.pasted == [] and env.copied == [STYLED] and field.selects == []


def test_the_app_changing_before_the_model_returns_selects_nothing(monkeypatch, tmp_path):
    field = Field("Earlier. " + FINAL)
    env = setup(monkeypatch, tmp_path, field)
    apps = iter(["Messages"])
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: next(apps, "Slack"))
    redo.run(env.p, "formal")
    assert env.pasted == [] and env.copied == [STYLED] and field.selects == []


def test_the_app_changing_after_the_old_text_was_selected_puts_the_caret_back(monkeypatch, tmp_path):
    field = Field("Earlier. " + FINAL)
    env = setup(monkeypatch, tmp_path, field)
    apps = iter(["Messages", "Messages", "Messages"])       # start, after the model, then...
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: next(apps, "Slack"))
    redo.run(env.p, "formal")
    assert env.pasted == [] and env.copied == [STYLED]
    assert field.selected == "" and field.before == "Earlier. " + FINAL      # nothing left selected


def test_a_second_redo_while_one_runs_is_refused(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL))
    inner = []
    real = env.p.cleaner.transform

    def reenter(sel, req):
        redo.run(env.p, "casual")
        inner.append(list(env.notes))
        return real(sel, req)
    env.p.cleaner.transform = reenter
    redo.run(env.p, "formal")
    assert len(env.pasted) == 1 and any("Still working" in n for n in inner[0])
    redo.run(env.p, "formal")           # and the lock is released afterwards
    assert len(env.pasted) == 2


def test_a_redo_stops_a_running_edit_watch_from_learning_the_restyle(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL))

    class W:
        suspended = 0

        def suspend(self):
            self.suspended += 1
    env.p.edit_watcher = W()
    redo.run(env.p, "formal")
    assert env.p.edit_watcher.suspended == 1


def test_redo_entries_are_tagged_and_the_eval_and_stats_readers_skip_them(monkeypatch, tmp_path):
    import json
    from dictum import evalset, stats
    env = setup(monkeypatch, tmp_path, Field(FINAL))
    redo.run(env.p, "formal")
    newest = env.history.recent(1)[0]
    assert newest.kind == "redo:formal" and newest.final == STYLED
    assert [e.final for e in evalset.with_audio(env.history)] == [FINAL]
    assert evalset.history_pairs(env.history) == [(RAW, FINAL)]
    lines = (env.history.folder / "history.jsonl").read_text().splitlines()
    assert len(stats.parse_history(lines)) == 1
    assert "kind" not in json.loads(lines[0])           # a plain dictation's line is unchanged


# ---- pipeline review fixes: finishing, levels, crashes ------------------------------------

def _heard(monkeypatch, tmp_path, raw, **cfg):
    env = setup(monkeypatch, tmp_path, Field(""), **cfg)
    env.history.add("Messages", raw, "whatever", np.ones(1600, dtype=np.float32))
    del env.p._rules          # the real finishing code, snippets included
    env.p.snippets.get = lambda: {}
    return env


def test_a_restyle_is_finished_with_the_format_rules_like_a_dictation(monkeypatch, tmp_path):
    env = _heard(monkeypatch, tmp_path, "email john at gmail dot com for twenty dollars at three p m",
                 format_symbols=True, format_times=True, format_technical=True)
    seen = []
    env.p.cleaner.transform = lambda s, r: (seen.append(s), s)[1]
    redo.run(env.p, "casual")
    assert seen == ["email john at gmail dot com for $20 at three p m"]      # symbols run before the model
    assert env.pasted == ["email john@gmail.com for $20 at 3 p.m."]


def test_a_model_that_spells_the_rules_back_out_is_finished_again(monkeypatch, tmp_path):
    env = _heard(monkeypatch, tmp_path, "it costs twenty dollars at three p m", format_symbols=True, format_times=True)
    env.p.cleaner.transform = lambda s, r: "It costs twenty dollars at three p m."
    redo.run(env.p, "casual")
    assert env.pasted and "$20" in env.pasted[0] and "3 p.m." in env.pasted[0]


def test_a_spoken_press_enter_is_cut_and_a_redo_never_presses_return(monkeypatch, tmp_path):
    env = _heard(monkeypatch, tmp_path, "sounds good see you at noon press enter")
    seen = []
    env.p.typer = type("T", (), {"post_key_queued": lambda *a, **k: pytest.fail("a redo pressed a key")})()
    env.p.cleaner.transform = lambda s, r: (seen.append(s), s + ". Press enter.")[1]
    redo.run(env.p, "formal")
    assert seen == ["sounds good see you at noon"]          # not even sent to the model
    assert env.pasted and "enter" not in env.pasted[0].lower()


def test_snippets_still_expand_in_a_redo(monkeypatch, tmp_path):
    env = _heard(monkeypatch, tmp_path, "thanks my sig")
    env.p.snippets.get = lambda: {"my sig": "Best regards, Sam"}
    env.p.cleaner.transform = lambda s, r: "Thanks, my sig"
    redo.run(env.p, "formal")
    assert env.pasted == ["Thanks, Best regards, Sam"]


def _no_model(env):
    env.p.cleaner.transform = lambda *a: pytest.fail("a model was asked")
    env.p.cleaner._get_client = lambda: pytest.fail("the Claude client was built")
    env.p.cleaner.max = type("Boom", (), {"__getattr__": lambda s, n: pytest.fail("Claude was reached")})()


@pytest.mark.parametrize("cfg,words", [
    ({"cleanup_enabled": False}, "AI Cleanup is off"), ({"cleanup_level": "raw"}, "Raw"),
    ({"cleanup_enabled": False, "cleanup_backend": "api"}, "AI Cleanup is off"),
    ({"cleanup_level": "raw", "cleanup_backend": "api"}, "Raw"),
    ({"ai_apps_level": "raw", "apps": {"Messages": {"level": "raw"}}}, "Raw"),
])
def test_a_restyle_asks_no_model_when_cleanup_is_off_or_raw(monkeypatch, tmp_path, cfg, words):
    env = setup(monkeypatch, tmp_path, Field(FINAL), **cfg)
    monkeypatch.setattr(redo.control.focus, "bundle_id_of", lambda name: "")
    _no_model(env)
    redo.run(env.p, "formal")
    assert env.pasted == [] and env.copied == [] and len(env.notes) == 1 and words in env.notes[0]
    assert len(env.history.recent(5)) == 1 and env.p.state.status_text == ""


def test_local_only_never_builds_the_claude_client_even_when_the_local_model_fails(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL), style_out=None, cleanup_backend="local")
    env.p.cleaner._get_client = lambda: pytest.fail("the Claude client was built")
    assert redo.restyle(env.p, "some words here", "formal", private=False) is None
    redo.run(env.p, "formal")
    assert env.pasted == [] and any("Ollama" in n for n in env.notes)


def test_a_crash_anywhere_in_a_redo_ends_in_a_notice(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL))
    monkeypatch.setattr(pipeline_mod.injector, "field_state", lambda: (_ for _ in ()).throw(RuntimeError("AX")))
    redo.run(env.p, "formal")
    assert env.pasted == [] and any("Couldn't redo" in n for n in env.notes)
    assert env.p.state.status_text == "" and redo._busy.acquire(blocking=False)
    redo._busy.release()


def test_a_crash_inside_the_model_call_does_not_leave_the_pill_stuck(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path, Field(FINAL))
    env.p.cleaner.transform = lambda *a: (_ for _ in ()).throw(ValueError("boom"))
    redo.run(env.p, "formal")
    assert env.p.state.status_text == "" and any("Couldn't redo" in n for n in env.notes)
    redo.run(env.p, "raw")          # and the lock was released: the next one runs
    assert env.pasted


def test_redo_in_a_blocked_app_asks_no_model_and_pastes_nothing(monkeypatch, tmp_path):
    """An [apps] block holds for Redo Last As too, and is checked before the model call: the
    old text is not sent anywhere for a result that can't be used."""
    field = Field("Earlier note. " + FINAL)
    env = setup(monkeypatch, tmp_path, field, apps={"Messages": {"block": True}})
    before = len(env.history.recent(50))
    redo.run(env.p, "formal")
    assert env.p.cleaner.transforms == [] and env.pasted == []
    assert any("Blocked" in n for n in env.notes) and len(env.history.recent(50)) == before


def test_redo_types_where_an_app_says_type(monkeypatch, tmp_path):
    field = Field("Earlier note. " + FINAL)
    env = setup(monkeypatch, tmp_path, field, apps={"Messages": {"method": "type"}})
    calls = []
    inj = pipeline_mod.injector
    monkeypatch.setattr(inj, "inject_checked", lambda t, **k: calls.append((t, k)) or inj.PasteResult())
    redo.run(env.p, "formal")
    assert calls and calls[0][1].get("method") == "type" and not calls[0][1].get("blocked")
