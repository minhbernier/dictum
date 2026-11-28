"""2026-11-12: no "..." ever, and "Tuesday. Actually, Wednesday." must replace Tuesday."""

import pytest

from dictum.live import TextAssembler, Word
from dictum.polish import reopen_start, takes_back, word_edit
from dictum.textrules import drop_ellipses

from test_polish_pipeline import make_talking


@pytest.mark.parametrize("raw, out", [
    ("so...", "so"),
    ("so... and then", "so and then"),
    ("wait...what", "wait what"),
    ("Hmm… okay.", "Hmm okay."),
    ("... and then", "and then"),
    ("really...?", "really?"),
    ("No dots here.", "No dots here."),
    ("U.S. and Dr. Smith.", "U.S. and Dr. Smith."),
    ("wait... [laughs]", "wait [laughs]"),
    ("Wait... -5", "Wait -5"),
    ("ok... \u00bfqu\u00e9", "ok \u00bfqu\u00e9"),
    ("One...\n\nTwo", "One\n\nTwo"),
    ("He said \"no\"... fine", "He said \"no\" fine"),
    ("1...5", "1...5"),
    ("foo(...args)", "foo(...args)"),
    ("items: [...]", "items: [...]"),
    ("x = ...", "x = ..."),
])
def test_drop_ellipses(raw, out):
    assert drop_ellipses(raw) == out


def test_live_typing_never_types_an_ellipsis():
    asm = TextAssembler()
    words = [Word("So", 0, 0), Word("...", 0, 0), Word("I", 0, 0), Word("think…", 0, 0),
             Word("maybe...", 0, 0), Word("yes.", 0, 0)]
    assert asm.render(words) == "So I think maybe yes."


@pytest.mark.parametrize("text", ["Actually, Wednesday.", "actually wednesday", " No, Priya.",
                                  "Wait, make it noon.", "I mean the blue one.", "Scratch that.",
                                  "Sorry, Thursday.", "Make that three."])
def test_takes_back(text):
    assert takes_back(text)


@pytest.mark.parametrize("text", ["Then we can go home.", "Nobody came.", "Waiting is fine.",
                                  "Actuallyx", "Indeed.", "No problem.", "No one came.",
                                  "Sorry about that.", "Rather than that, go.", "Wait for me."])
def test_not_takes_back(text):
    assert not takes_back(text)


GYM = "I'm gonna go to the gym on Tuesday. Actually, Wednesday."
GYM_FIXED = "I'm gonna go to the gym on Wednesday."


def test_reopen_reaches_back_one_sentence():
    start = GYM.index("Actually")
    assert reopen_start(GYM, start) == 0
    text = "Hey man. " + GYM
    assert reopen_start(text, text.index("Actually")) == len("Hey man. ")
    plain = "Hey man. Then we go."
    assert reopen_start(plain, plain.index("Then")) == plain.index("Then")
    assert reopen_start(GYM, 0) == 0


def test_word_only_mode_still_applies_the_correction():
    assert word_edit(GYM, GYM_FIXED, punctuation=False) == GYM_FIXED
    assert word_edit(GYM, GYM_FIXED, punctuation=True) == GYM_FIXED


def test_release_fix_reopens_a_closed_sentence_for_a_spoken_correction(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    p, s, _ = make_talking(monkeypatch, {GYM: GYM_FIXED})
    sent = []
    real = p.cleaner.polish
    p.cleaner.polish = lambda text, context="": sent.append(text) or real(text, context)
    s.full_text[:] = [GYM]
    s.screen = s.planned = GYM
    s.chars = len(GYM)
    s.polished_upto = GYM.index("Actually")      # sentence 1 was already fixed and closed
    p._polish(s, final=True)
    assert sent == [GYM]                          # the model saw both sentences
    assert s.screen == GYM_FIXED
    assert "reopen=" in caplog.text


def test_sentence_fix_while_talking_also_reopens(monkeypatch):
    text = GYM + " Then we eat"
    p, s, _ = make_talking(monkeypatch, {text: GYM_FIXED + " Then we eat"})
    s.full_text[:] = [text]
    s.screen = s.planned = text
    s.chars = len(text)
    s.polished_upto = text.index("Actually")
    s.chunk_end = text.index("Then")
    p._polish(s, final=False)
    assert s.screen == GYM_FIXED + " Then we eat"


def test_an_ellipsis_from_the_model_never_reaches_the_screen(monkeypatch):
    typed = "So I was thinking we could go to the store."
    p, s, _ = make_talking(monkeypatch, {typed: "So... I was thinking we could go to the store."})
    s.full_text[:] = [typed]
    s.screen = s.planned = typed
    s.chars = len(typed)
    s.polished_upto = 0
    p._polish(s, final=True)
    assert "..." not in s.screen and s.screen == typed
