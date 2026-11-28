"""Short-clip rescue from on-screen names: fixes, and (more important) everything that must NOT change."""
import logging
import time

import pytest

from dictum import normalize
from dictum import pipeline as pipeline_mod
from dictum import rescue
from dictum.config import Config
from dictum.focus import Focus
from dictum.pipeline import Pipeline
from dictum.state import AppState

UNKNOWN = {"lauren", "laurent", "aaron", "erin", "kelvan", "kelvin", "kelvon", "sian", "laurel"}


def spelled(word):           # the spell checker: ordinary words are right, these names are not
    return word.lower() not in UNKNOWN


class Cleaner:
    last_tier = "rules"

    def __init__(self):
        self.calls = []

    def clean(self, text, app_name="unknown", **extra):
        self.calls.append((text, dict(extra)))
        self.last_tier = "model"
        return text


def make(monkeypatch, rescue_on=True, tmp=None):
    monkeypatch.setattr(pipeline_mod, "spelled_right", spelled)
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: False)
    cfg = Config(rescue_names=rescue_on, dictionary_path=str(tmp / "none.txt") if tmp else "/nonexistent/x")
    return Pipeline(None, Cleaner(), AppState(), cfg)


def clean(p, raw, names=(), **kw):
    found = Focus(app="Messages", name_words=tuple(names)) if names is not None else None
    return p._clean_text(raw, "Messages", found, **kw)[0]


# ---- positive ----

def test_a_misheard_name_is_fixed_to_the_one_on_screen_and_the_model_is_skipped(monkeypatch):
    p = make(monkeypatch)
    assert clean(p, "Hey Lauren.", ["Laurent"]) == "Hey Laurent."
    assert p.cleaner.calls == []                     # needs_model said no: the model never ran
    assert p.cleaner.last_tier == "rules"


def test_a_correct_name_on_screen_also_skips_the_model(monkeypatch):
    p = make(monkeypatch)
    assert clean(p, "Hey Laurent.", ["Laurent"]) == "Hey Laurent."
    assert p.cleaner.calls == []
    off = make(monkeypatch, rescue_on=False)
    clean(off, "Hey Laurent.", ["Laurent"])
    assert off.cleaner.calls                          # without the rescue an unknown word goes to the model


def test_possessive_and_punctuation_are_kept(monkeypatch):
    p = make(monkeypatch)
    assert clean(p, "Lauren's phone.", ["Laurent"]) == "Laurent's phone."


def test_a_name_only_in_the_window_title_is_found():
    assert rescue.name_words("Chat with Laurent - Messages", "", "", "", (), "Messages") == ("Chat", "Laurent", "Messages")


def test_the_rules_alone_still_paste_the_rescued_text_when_no_model_is_there(monkeypatch):
    p = make(monkeypatch)
    p.config.cleanup_enabled = False
    assert clean(p, "Hey Lauren.", ["Laurent"]) == "Hey Laurent."    # the cleaner is the regex fallback here


# ---- negative: what must not change ----

DICTATIONS = ["Hey Lauren.", "Update the file.", "Thanks Aaron.", "Hello John.", "ok sounds good",
              "Can you send it to Erin.", "Yes.", "Tell Shaun I said hi.", "see you tomorrow",
              "I'll call Sian later."]
DISTRACTORS = ["Laurent", "Updates", "Erin", "Aaron", "Shaun", "Sean", "Kelvin", "Messages"]


@pytest.mark.parametrize("raw", DICTATIONS)
def test_flag_off_is_byte_identical_to_today(monkeypatch, raw):
    off = make(monkeypatch, rescue_on=False)
    base = make(monkeypatch, rescue_on=False)
    assert clean(off, raw, DISTRACTORS) == clean(base, raw, ())
    assert off.cleaner.calls == base.cleaner.calls


@pytest.mark.parametrize("raw", DICTATIONS)
def test_no_names_means_identical_output(monkeypatch, raw):
    on, off = make(monkeypatch), make(monkeypatch, rescue_on=False)
    assert clean(on, raw, ()) == clean(off, raw, ())
    assert on.cleaner.calls == off.cleaner.calls


def test_over_four_words_parts_and_reused_parts_are_untouched(monkeypatch):
    p = make(monkeypatch)
    five = "Hey Lauren how are you."
    assert clean(p, five, ["Laurent"]) == five
    assert clean(p, "Hey Lauren.", ["Laurent"], gate=False) == "Hey Lauren."     # a part, or reused parts
    assert p.cleaner.calls                                                        # the model was asked


def test_private_and_unread_focus_are_untouched(monkeypatch):
    p = make(monkeypatch)
    assert clean(p, "Hey Lauren.", ["Laurent"], private=True) == "Hey Lauren."
    assert clean(p, "Hey Lauren.", None) == "Hey Lauren."                         # no focus read
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: True)
    assert clean(p, "Hey Lauren.", ["Laurent"]) == "Hey Lauren."


def test_the_focus_read_in_another_app_gives_no_rescue(monkeypatch):
    p = make(monkeypatch)
    box = {"focus": Focus(app="Slack", name_words=("Laurent",))}
    assert p._focus_for(box, "Messages") is None


def test_an_ordinary_word_never_becomes_a_name(monkeypatch):
    p = make(monkeypatch)
    assert clean(p, "Update.", ["Updates"]) == "Update."


def test_both_the_name_said_and_a_near_one_on_screen_leave_it_alone(monkeypatch):
    p = make(monkeypatch)
    assert clean(p, "Hey Lauren.", ["Lauren", "Laurent"]) == "Hey Lauren."


def test_two_equally_near_names_leave_it_alone(monkeypatch):
    p = make(monkeypatch)
    assert clean(p, "Hey Kelvan.", ["Kelvin", "Kelvon"]) == "Hey Kelvan."


def test_a_nearest_name_wins_over_a_farther_one(monkeypatch):
    p = make(monkeypatch)
    assert clean(p, "Hey Lauren.", ["Laurel", "Laurent"]) == "Hey Laurent."      # 1/7 beats 1/6


def test_short_and_distant_names_are_left_alone(monkeypatch):
    p = make(monkeypatch)
    assert clean(p, "Hey Sean.", ["Sian"]) == "Hey Sean."          # under 5 letters
    assert clean(p, "Hey Aaron.", ["Erin"]) == "Hey Aaron."        # 3/5 away


def test_the_model_hints_and_extra_keys_are_unchanged(monkeypatch):
    long = "so this is a long enough dictation that it goes to the model for sure, Lauren"
    on, off = make(monkeypatch), make(monkeypatch, rescue_on=False)
    found = Focus(app="Messages", screen_words=("Laurent", "Laurel"), name_words=("Laurent",))
    on._clean_text(long, "Messages", found)
    off._clean_text(long, "Messages", found)
    assert on.cleaner.calls[0][1] == off.cleaner.calls[0][1]         # hints, context: byte for byte
    assert "name_words" not in on.cleaner.calls[0][1]


def test_the_log_has_a_count_and_never_a_word(monkeypatch, caplog):
    p = make(monkeypatch)
    caplog.set_level(logging.DEBUG, logger="dictum")
    clean(p, "Hey Lauren.", ["Laurent"])
    assert "rescue names=1" in caplog.text
    assert "Lauren" not in caplog.text and "Laurent" not in caplog.text


# ---- extraction ----

def test_only_title_case_alphabetic_words_of_four_or_more_letters():
    got = rescue.name_words("Notes", "camelCase snake_case ALLCAPS Bob Laurent's Jean-Luc Zoë José, Renée Hello.",
                            "", "", ("Parakeet", "NSView", "token_x"), "Messages")
    assert got == ("Notes", "Laurent", "José", "Renée", "Hello", "Parakeet")


def test_editors_and_terminals_contribute_no_ocr_words():
    for app in ("Code", "Terminal", "Ghostty"):
        got = rescue.name_words("Title", "Aaron wrote", "", "", ("Parakeet", "Sidebar"), app)
        assert got == ("Title", "Aaron")


def _word(i):
    letters = "abcdefghijklmnopqrstuvwxyz"
    return "Name" + letters[i % 26] + letters[i // 26 % 26] + letters[i // 676]


def test_names_are_capped_and_fast():
    ocr = tuple(_word(i) for i in range(800))
    t0 = time.perf_counter()
    got = rescue.name_words("", "", "", "", ocr, "Google Chrome")
    assert time.perf_counter() - t0 < 0.05
    assert len(got) == rescue.MAX_NAME_WORDS


def test_a_big_name_list_does_not_slow_a_short_dictation(monkeypatch):
    p = make(monkeypatch)
    names = [f"Person{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}" for i in range(150)]
    t0 = time.perf_counter()
    clean(p, "Hey Lauren.", names)
    assert time.perf_counter() - t0 < 0.1


def test_extend_terms_keeps_the_users_terms_first():
    assert rescue.extend_terms([("Laurent", ["lauren"])], ["laurent", "Aaron"]) == [("Laurent", ["lauren"]), ("Aaron", [])]


def test_normalize_is_untouched_by_the_extra_terms_for_ordinary_text():
    terms = rescue.extend_terms([], ["Laurent"])
    assert normalize.tidy("we should update", terms, spelled) == normalize.tidy("we should update", [], spelled)


# ---- review fixes: the names fix ONE misheard word and nothing else ----

def test_jargon_on_screen_never_joins_or_recases_dictated_words(monkeypatch):
    p = make(monkeypatch)
    for raw, names in [("Turn on dark mode.", ["Darkmode"]), ("Hit the web hook.", ["Webhook"]),
                       ("See yall.", ["Yall"]), ("Did my pull ups.", ["Pullups"])]:
        assert clean(p, raw, names) == raw


def test_a_lowercase_word_is_not_recased_and_the_model_is_still_asked(monkeypatch):
    p = make(monkeypatch)
    monkeypatch.setattr(pipeline_mod, "spelled_right", lambda w: w.lower() != "github" and spelled(w))
    out = clean(p, "Push it to github.", ["Github"])
    assert out == "Push it to github."
    assert p.cleaner.calls                      # "github" is an unknown word: the model decides


def test_a_name_that_was_not_used_does_not_hide_an_unknown_word_from_the_model(monkeypatch):
    p = make(monkeypatch)
    clean(p, "Hey Aaron.", ["Laurent"])         # Aaron is unknown to the spell checker, Laurent is unrelated
    assert p.cleaner.calls


def test_a_name_used_by_the_fix_skips_the_model_but_a_second_unknown_word_does_not(monkeypatch):
    p = make(monkeypatch)
    assert clean(p, "Hey Lauren.", ["Laurent"]) == "Hey Laurent."
    assert p.cleaner.calls == []
    clean(p, "Lauren and Aaron.", ["Laurent"])
    assert p.cleaner.calls


def test_the_pipeline_with_rescue_on_but_no_names_is_byte_identical_to_off(monkeypatch):
    on, off = make(monkeypatch), make(monkeypatch, rescue_on=False)
    for raw in ("Hey Lauren.", "Turn on dark mode.", "Push it to github."):
        assert clean(on, raw, []) == clean(off, raw, [])
    assert on.cleaner.calls == off.cleaner.calls


def test_a_word_opening_a_sentence_or_line_on_screen_is_not_a_name():
    got = rescue.name_words("", "Webhook failed. Laurent called\nPullups 3x10 with Aaron", "", "", (), "Messages")
    assert got == ("Webhook", "Aaron")      # the first word of a text is kept (it may be a slice); later openers are not
    assert "Pullups" not in got


def test_apply_names_reports_only_names_it_holds():
    fixed, held = rescue.apply_names("Hey Lauren.", ["Laurent", "Aaron"], spelled)
    assert (fixed, held) == ("Hey Laurent.", frozenset({"Laurent"}))
    assert rescue.apply_names("Hey there.", ["Laurent"], spelled) == ("Hey there.", frozenset())
