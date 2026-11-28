"""Dictionary entries whose misheard form is an ordinary word the speaker may really have said
("berry" for Barry). The rules layer must leave those to a model that can read the sentence,
and must never swap one real word or name for another."""

import pytest

from dictum import normalize as nz
from dictum.localclean import mishearing_hints
from dictum.maxclean import parse_terms

TERMS = parse_terms(["Barry = berry", "Gemma = jemma", "Sonnet = to sauna, sonnit", "Fable", "Marcus",
                     "Fastmail = fast mail", "Greta Dorsch = Greta Dosh"])
KNOWN = {"berry", "sauna", "to", "fable", "sonnet", "gamma", "i", "ate", "a", "the", "ask", "send", "it", "wrote",
         "she", "picked", "from", "bush", "blueberry", "pie", "and", "picking", "trip", "skin", "was", "thin",
         "gordy", "open", "panel", "session", "tell", "model", "loaded"}


def is_word(w):
    return w.lower() in KNOWN


@pytest.mark.parametrize("text", [
    "I ate a berry.",
    "She picked a berry from the bush.",
    "Blueberry pie and a berry-picking trip.",
    "The berry's skin was thin.",
    "Berry Gordy wrote it.",
    "Ask berry to send it.",              # may be Barry: only a model can tell
    "a to sauna session",
    "I wrote a fable.",
    "I wrote a Fable.",
    "Open the gamma panel",
])
def test_rules_leave_an_ordinary_word_alone(text):
    assert nz.apply_dictionary(text, TERMS, is_word) == text
    assert nz.tidy(text, TERMS, is_word) == text


def test_a_made_up_form_of_a_term_that_is_not_ordinary_is_fixed():
    assert nz.apply_dictionary("Ask barry to send it.", TERMS, is_word) == "Ask Barry to send it."


def test_the_model_decides_when_an_ordinary_word_might_be_a_name():
    assert nz.needs_model("Ask berry to send it.", TERMS, is_word) == "mishearing"


def test_a_real_name_one_letter_off_a_term_is_not_flipped():
    terms = [("Marcus", [])]
    unknown = lambda w: False   # noqa: E731 - a spell checker that knows neither name
    assert nz.apply_dictionary("ask Markus about it", terms, unknown) == "ask Markus about it"


def test_a_lowercase_or_sentence_initial_near_miss_still_fixes():
    terms = [("Ollama", [])]
    unknown = lambda w: False   # noqa: E731
    assert nz.apply_dictionary("run olama now", terms, unknown) == "run Ollama now"
    assert nz.apply_dictionary("Olama is running", terms, unknown) == "Ollama is running"
    assert nz.apply_dictionary("It works. Olama is running", terms, unknown) == "It works. Ollama is running"
    assert nz.apply_dictionary("first line\nOlama is running", terms, unknown) == "first line\nOllama is running"


def test_a_sentence_initial_name_before_a_comma_is_left_alone():
    terms = [("Marcus", [])]
    unknown = lambda w: False   # noqa: E731
    for text in ("Markus, can you send it?", "Hey. Markus, can you send it?", "ok\nMarkus, are you here"):
        assert nz.apply_dictionary(text, terms, unknown) == text
    # pinned limit: with no comma the capital only marks the sentence start, so the near miss is still swapped
    assert nz.apply_dictionary("Markus said hi.", terms, unknown) == "Marcus said hi."


def test_a_capitalised_unknown_word_mid_sentence_is_left_not_guessed():
    # the cost of the rule: a missed fix, never a wrong word
    assert nz.apply_dictionary("we run Olama now", [("Ollama", [])], lambda w: False) == "we run Olama now"


def test_a_made_up_alias_that_is_also_a_name_is_replaced_by_design():
    # pinned limit: "Jemma" is the taught form for Gemma; the rules cannot know it is a person
    assert nz.apply_dictionary("Ask Jemma", TERMS, is_word) == "Ask Gemma"


def test_two_terms_sharing_an_alias_both_reach_the_model_once_each():
    terms = parse_terms(["Barry = berry", "Terry = berry"])
    assert nz.apply_dictionary("I ate a berry.", terms, is_word) == "I ate a berry."
    hint = mishearing_hints("I ate a berry.", terms)
    assert hint.count("may be Barry") == 1 and hint.count("may be Terry") == 1


def test_the_hint_names_only_the_alias_that_is_present():
    hint = mishearing_hints("I ate a berry with Barry.", TERMS)
    assert '"berry" may be Barry' in hint and "Greta" not in hint and "jemma" not in hint
