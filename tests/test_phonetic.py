import pytest

from dictum import phonetic as ph


@pytest.mark.parametrize("a, b", [
    ("Grafana", "gra fonna"), ("whisper", "wisper"), ("Barry", "berry"), ("Gemma", "jemma"),
    ("Cloudflare", "cloud flare"), ("Ollama", "olama"), ("Claude Code", "clawed code"),
    ("n8n", "n eight n"), ("SQL", "sequel"), ("Fastmail", "fast mail"), ("pytest", "pie test"),
])
def test_sound_alikes_share_a_key(a, b):
    assert ph.key(a) == ph.key(b)


@pytest.mark.parametrize("a, b", [("meeting", "standup"), ("send it", "dispatch"), ("shipped", "Vercel"),
                                  ("great", "fantastic1"), ("report", "Q3review")])
def test_different_words_score_low(a, b):
    assert ph.similarity(a, b) < 0.6


def test_digits_are_spoken():
    assert ph.key("n8n") == ph.key("n eight n") and ph.key("8") == ph.key("eight")


def test_text_that_rewrites_to_nothing_does_not_crash():
    for t in ("gh", "GH", "G H", "G.H.", "ghgh"):
        assert ph.key(t) == ""
        assert ph.similarity(t, "x") == 0.0


def test_empty_and_punctuation_only_input_is_safe():
    assert ph.key("") == "" and ph.key("...!?") == ""
    assert ph.similarity("", "x") == 0.0 and ph.similarity("x", "") == 0.0 and ph.similarity("", "") == 0.0


def test_non_ascii_names_do_not_raise():
    assert ph.key("Josè") == ph.key("Jose")
    assert ph.similarity("张伟", "x") == 0.0     # no ASCII letters left
    assert isinstance(ph.similarity("Björk", "Bjork"), float)
