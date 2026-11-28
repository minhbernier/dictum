import pytest

from dictum import normalize as nz

TERMS = [("Claude Code", ["clawed code", "claw code"]), ("GitHub", []), ("NotebookLM", []), ("Ollama", []),
         ("Sonnet", ["to sauna", "sonnit"]), ("VS Code", []), ("Fastmail", ["fast mail"]), ("Gemma", []),
         ("Zentrix", ["Zentriks"]), ("dictum", ["dick dum"])]
ORDINARY = {"sonnet", "sauna", "to", "gamma", "table", "open", "the", "code", "notebook", "hub", "mail", "fast", "claude"}


def is_word(w):
    return w in ORDINARY


@pytest.mark.parametrize("said, want", [
    ("Um, so I think we should, uh, ship it.", "So I think we should, ship it."),
    ("I want the the big one.", "I want the big one."),
    ("go go go faster", "go go go faster"),                       # said on purpose
    ("dot dot dot", "dot dot dot"),
    ("Mm-hmm, that works.", "Mm-hmm, that works."),
    ("Thank you, you should try it.", "Thank you, you should try it."),
    ("to to the the store", "to the store"),
    ("He said hmm. Then he left.", "He said. Then he left."),           # the full stop is the sentence's
    ("I think so, um.", "I think so."),
    ("I got into UM.", "I got into UM."),                               # a school, not a filler
    ("Meet at 5 p.m. tomorrow, um, ok", "Meet at 5 p.m. tomorrow, ok"),  # no capital it didn't have
    ("see e.g. the cat, um", "see e.g. the cat,"),
    ("It works. Um, so we ship.", "It works. So we ship."),             # the filler carried the capital
    ("No no, that is wrong.", "No no, that is wrong."),            # doubled on purpose
    ("She had had enough.", "She had had enough."),
    ("The umbrella is in the hmm drawer", "The umbrella is in the drawer"),
    ("hello there", "hello there"),
    ("Cut it to 5 mm.", "Cut it to 5 mm."),
    ("Take him to the ER now.", "Take him to the ER now."),
    ("Nothing to fix here.", "Nothing to fix here."),
])
def test_fillers_and_stutters(said, want):
    assert nz.strip_fillers(said) == want


@pytest.mark.parametrize("said, want", [
    ("open clawed code now", "open Claude Code now"),                 # taught mishearing
    ("push it to github.", "push it to GitHub."),                      # right word, wrong case
    ("put it in notebook lm, please", "put it in NotebookLM, please"),  # right word, wrong spacing
    ("ask olama about it", "ask Ollama about it"),                     # unknown word, nearly a term
    ("write a sonnet about it", "write a sonnet about it"),            # the term is also a real word
    ("the gamma value", "the gamma value"),                            # a real word near a term stays
    ("open the table", "open the table"),
    ("I went to sauna today", "I went to sauna today"),                # a taught phrase of real words
    ("ask sonnit to do it", "ask Sonnet to do it"),                    # one that is not
    ("send it on fast mail today", "send it on Fastmail today"),       # the term itself, said as two words
    ("open Zentriks and dick dum", "open Zentrix and dictum"),         # a made-up word can only be the term
    ("GitHub is fine", "GitHub is fine"),
    ("I love git. Hub time", "I love git. Hub time"),                  # never across a sentence break
    ("a git\n\nhub x", "a git\n\nhub x"),
    ("see github's repo", "see GitHub's repo"),
    ("  two  spaces and\ttabs stay ", "  two  spaces and\ttabs stay "),
    ("(vs code) works", "(VS Code) works"),
])
def test_dictionary(said, want):
    assert nz.apply_dictionary(said, TERMS, is_word) == want


def test_dictionary_without_a_spell_checker_only_fixes_the_case_and_spacing_of_multiword_terms():
    assert nz.apply_dictionary("ask olama on github", TERMS) == "ask olama on github"
    assert nz.apply_dictionary("clawed code in vs code", TERMS) == "clawed code in VS Code"


@pytest.mark.parametrize("said, app, want", [
    ("First point. New line. Second point.", "Notes", "First point.\nSecond point."),
    ("Intro, new paragraph, the body starts here", "Notes", "Intro,\n\nThe body starts here"),
    ("Add a new line of products.", "Notes", "Add a new line of products."),
    ("We need a new line here.", "Notes", "We need a new line here."),
    ("Groceries: bullet point milk. Bullet point eggs.", "Notes", "Groceries:\n- Milk.\n- Eggs."),
    ("ls. New line. pwd", "Terminal", "ls. pwd"),                      # never a line break in a shell
    ("new line", "Terminal", "new line"),                               # and never an empty paste
    ("Nothing spoken here.", "Notes", "Nothing spoken here."),
    ("hello new paragraph", "Notes", "hello new paragraph"),          # not its own clause: left as words
    ("hello new paragraph of text", "Notes", "hello new paragraph of text"),   # words: untouched, no capital added
    ("iPhone, new line, iPad", "Notes", "iPhone,\niPad"),                      # their own casing stays
    ("As discussed, next bullet we need X.", "Notes", "As discussed, next bullet we need X."),
    ("In the doc, bullet point two covers it.", "Notes", "In the doc, bullet point two covers it."),
])
def test_spoken_formatting(said, app, want):
    assert nz.format_commands(said, app) == want


@pytest.mark.parametrize("text, before, want", [
    ("And then we ship.", "We test it", " and then we ship."),         # continues a sentence
    ("And then we ship.", "We test it. ", "And then we ship."),        # starts one
    ("I think so.", "Well, ", "I think so."),                          # "I" stays capital
    ("GitHub is down.", "because ", "GitHub is down."),                 # so does a name
    ("Alice said yes.", "I met ", "Alice said yes."),
    ("Monday we go.", "On ", "Monday we go."),
    ("Hello there.", "Note:", " Hello there."),                         # after a colon the capital stays
    ("Hello.", "", "Hello."),                                          # unreadable field: untouched
    ("Next line.", "Title\n", "Next line."),
    ("Done.", "(", "Done."),
    ("then we left", 'He said "hi"', ' then we left'),                 # a closing quote is not an opener
    ("hi", 'He said "', "hi"),
])
def test_fit_to_cursor(text, before, want):
    assert nz.fit_to_cursor(text, before, ordinary=lambda w: w in {"and", "then", "hello", "next", "done"}) == want


@pytest.mark.parametrize("text, why", [
    ("Commit it and push.", ""),
    ("Send it Tuesday, no wait, Wednesday.", "self-correction"),
    ("It was, like, really slow.", "padding"),
    ("commit it and push", "unpunctuated"),
    ("I went to sauna today.", "mishearing"),                      # a taught phrase of real words
    ("Open the frobnitz panel.", "unknown word"),
    ("Open GitHub and Ollama.", ""),                               # dictionary names are known
    ("Is this right.", "question"),                                # a question that lost its mark
    ("One two three four five six seven eight nine ten eleven twelve thirteen.", "long"),
])
def test_needs_model(text, why):
    known = ORDINARY | {"commit", "it", "and", "push", "send", "tuesday", "wednesday", "no", "wait", "was", "like",
                        "really", "slow", "i", "went", "today", "panel", "is", "this", "right", "one", "two", "three", "four", "five",
                        "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen"}
    assert nz.needs_model(text, TERMS, lambda w: w in known, max_words=12) == why


def test_tidy_with_the_formatting_rules_off_is_byte_identical():
    from dictum.spoken import Rules

    samples = ["um so send twenty dollars comma okay", "the the cat dot dot dot", "Mm-hmm, fifteen percent off",
               "hello comma how are you question mark", "", "  padded  ", "meet at three p m"]
    for s in samples:
        assert nz.tidy(s) == nz.tidy(s, rules=Rules()) == nz.tidy(s, rules=None)


def test_tidy_runs_the_rules_that_come_before_the_model():
    from dictum.spoken import Rules

    on = Rules(symbols=True, spoken_punctuation=True)
    assert nz.tidy("um send twenty dollars comma okay", rules=on) == "send $20, okay"
    assert nz.tidy("send twenty dollars", rules=Rules(spoken_punctuation=True)) == "send twenty dollars"
    assert nz.tidy("dot dot dot", rules=on) == nz.tidy("dot dot dot")
    assert nz.tidy("Mm-hmm", rules=on) == nz.tidy("Mm-hmm")


@pytest.mark.parametrize("heard, kept", [
    ("Uh. Next one", "Next one"),
    ("Um. Okay, sure", "Okay, sure"),
    ("Um. Uh. Okay", "Okay"),
    ("it was good uh.", "it was good."),
    ("Wait uh... what", "Wait... what"),
    ("He said hmm. Then he left.", "He said. Then he left."),
    ("tidy: um. ok", "tidy: ok"),
    ("hmm? yes", "hmm? yes"),
    ("I think so. Hmm! Maybe", "I think so. Hmm! Maybe"),
])
def test_a_filler_that_is_a_whole_sentence_takes_its_full_stop_with_it(heard, kept):
    assert nz.strip_fillers(heard) == kept
