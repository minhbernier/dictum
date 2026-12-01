"""[cleanup] topic_terms: the subject on screen and its terms that sound like what was said."""

import time

import pytest

from dictum import config as config_mod
from dictum import control, focus, topics
from dictum.config import Config
from dictum.focus import Focus, build_hints

MATH_PAGE = ("Theorem 3. Let f be differentiable on (a, b). The derivative of sin x is cos x.\n"
             "Compute the integral and the eigenvalues of the matrix A.")
PLAIN = ("I think we should meet on Tuesday and talk about the serious problem with the launch. "
         "Send me the invoice and tell the vendor the meeting on Friday still works for us.")


@pytest.mark.parametrize("text, topic", [
    (MATH_PAGE, "mathematics"),
    ("∫ x^2 dx = x^3/3 + C   lim x→∞  ∑ n=1 ∞  √2  π θ", "mathematics"),          # a picture of formulas
    ("A block slides with friction. Find the torque and the angular momentum, the velocity, "
     "the acceleration and the kinetic energy.", "physics"),
    ("The molarity of the solution after titration: moles of sodium chloride react; acid base "
     "equilibrium.", "chemistry"),
])
def test_detects_the_subject_a_screen_is_full_of(text, topic):
    assert topics.detect(text) == topic


@pytest.mark.parametrize("text", [
    "",
    PLAIN,
    "def main(): vector = load(); matrix = range(3); function sum log base force lambda x: x → y",
    "The eigenvalue was mentioned once in this email about lunch.",                # one word is not a page
])
def test_no_subject_without_enough_of_it_on_screen(text):
    assert topics.detect(text) == ""


@pytest.mark.parametrize("said, heard, term", [
    ("find the icon value of the matrix", "icon value", "eigenvalue"),
    ("use the tailor series around zero", "tailor series", "Taylor series"),
    ("take the rhyme on sum from zero to one", "rhyme on sum", "Riemann sum"),
    ("apply low petals rule here", "low petals rule", "L'Hôpital's rule"),
    ("the eigen value is two", "eigen value", "eigenvalue"),
    ("the eigen vectors of a", "eigen vectors", "eigenvectors"),                  # the plural is kept
    ("the co sign of theta", "co sign", "cosine"),
    ("the hessian matrix", "hessian", "Hessian"),                                  # only the capital is owed
    ("cauchy schwarz inequality", "cauchy schwarz inequality", "Cauchy-Schwarz inequality"),   # the whole term
    ("the anti derivative of x squared", "anti derivative", "antiderivative"),
])
def test_a_misheard_math_term_is_offered(said, heard, term):
    assert (heard, term) in topics.mishearings(said, "mathematics")


def test_other_subjects_have_their_own_terms():
    assert ("new clio file", "nucleophile") in topics.mishearings("new clio file attacks", "chemistry")
    assert ("hamil tonian", "Hamiltonian") in topics.mishearings("the hamil tonian", "physics")
    assert topics.mishearings("the hamil tonian", "mathematics") == []


@pytest.mark.parametrize("said", [
    "the cosine of x",                    # already right, and "cosine of" is not offered either
    "use the Taylor series",
    "the tangent line",                   # a math word, never cotangent
    "a tangent conversation",
    "Matrix times the eigenvalue",
    "my second cousin signed it",         # cousin/cosine: one everyday word must be closer than that
])
def test_words_already_right_and_everyday_words_are_left_alone(said):
    assert topics.mishearings(said, "mathematics") == []


def test_ordinary_talk_on_a_math_screen_gets_almost_no_offers():
    assert len(topics.mishearings(PLAIN, "mathematics")) <= 1


def test_no_topic_no_offers_and_the_list_is_capped():
    assert topics.mishearings("find the icon value", "") == []
    assert topics.mishearings("find the icon value", "astrology") == []
    many = " and ".join(["the eigen value", "tailor series", "rhyme on sum", "co sign", "jacob ian",
                         "ortho normal", "la place transform", "by jective", "sir jective", "a symptote"])
    assert len(topics.mishearings(many, "mathematics")) == topics.MAX_HINT_TERMS


def test_overlapping_phrases_give_one_offer():
    found = topics.mishearings("the la place transform", "mathematics")
    assert found == [("la place transform", "Laplace transform")]


def test_a_long_dictation_stays_fast():
    start = time.perf_counter()
    topics.mishearings(" ".join([PLAIN] * 40), "mathematics")
    assert time.perf_counter() - start < 1.0


def test_hint_names_the_subject_and_how_to_use_the_terms():
    assert topics.hint("anything", "") == ""
    assert topics.hint("hello there", "mathematics") == "Topic on screen: mathematics."
    h = topics.hint("find the icon value", "mathematics")
    assert h.startswith("Topic on screen: mathematics. Possible mishearings of its terms: ")
    assert '"icon value" may be eigenvalue' in h and h.endswith("only if the sentence is about that.")


def test_build_hints_adds_the_topic_after_the_words_on_screen():
    found = Focus(app="Notes", screen_words=("grammatically",), topic="mathematics")
    h = build_hints(found, "dramatically the icon value", {})
    assert h.index("Words on screen: grammatically") < h.index("Topic on screen: mathematics.")
    assert '"icon value" may be eigenvalue' in h
    assert "Topic" not in build_hints(Focus(app="Notes", screen_words=("grammatically",)), "dramatically", {})


def test_an_app_rule_keeps_the_topic_hint():
    found = Focus(app="Notes", topic="mathematics")
    h = control.hints(found, "the icon value", {}, control.AppRule("formal", "light", None, False))
    assert '"icon value" may be eigenvalue' in h and h.endswith(control.LIGHT_HINT)


def test_capture_reads_the_topic_from_the_screen_and_the_setting_turns_it_off(monkeypatch):
    import sys
    import types

    class App:
        def localizedName(self): return "Preview"
        def processIdentifier(self): return 1
        def bundleURL(self): return None

    workspace = types.SimpleNamespace(frontmostApplication=lambda: App())
    appkit = types.SimpleNamespace(NSWorkspace=types.SimpleNamespace(sharedWorkspace=lambda: workspace))
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    from dictum import injector
    monkeypatch.setattr(injector, "secure_input_active", lambda: False)
    monkeypatch.setattr(injector, "field_state", lambda: None)
    monkeypatch.setattr(focus, "window_title", lambda pid: "lecture-4.png")
    monkeypatch.setattr(focus, "read_screen_text", lambda pid: MATH_PAGE)

    assert focus.capture().topic == "mathematics"
    assert "eigenvalues" in focus.capture().screen_words          # the OCR words still arrive
    assert focus.capture(topic_terms=False).topic == ""
    assert focus.capture(read_screen=False).topic == ""          # nothing read, nothing to go on


def test_topic_terms_setting_defaults_on_and_round_trips(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    assert Config.load().topic_terms is True
    (tmp_path / "config.toml").write_text("[cleanup]\ntopic_terms = false\n")
    cfg = Config.load()
    assert cfg.topic_terms is False
    cfg.save()
    assert "topic_terms = false" in (tmp_path / "config.toml").read_text()
    assert Config.load().topic_terms is False


# ---- what the blind review of the first version found


@pytest.mark.parametrize("said", [
    "taking partial derivatives",          # never antiderivative: an inflection of a math word
    "differentiate the function",          # never differentiable
    "icon. Value matters",                 # a full stop between them: not one phrase
    "icon 42 value",                       # nor with a number between
    "cosine's derivative",                 # a possessive of a term is already right
    "Cauchy-Schwarz's inequality",
])
def test_no_offer_for_inflections_split_phrases_or_possessives(said):
    assert topics.mishearings(said, "mathematics") == []


def test_what_was_said_is_quoted_as_it_stands_in_the_dictation():
    assert topics.mishearings("the eigen value 中文 here", "mathematics") == [("eigen value", "eigenvalue")]
    assert topics.mishearings("take the eigen  value", "mathematics") == [("eigen  value", "eigenvalue")]
    for said, _ in topics.mishearings("apply low petals rule, then the la place transform", "mathematics"):
        assert said in "apply low petals rule, then the la place transform"


def test_plurals_and_possessives_keep_their_endings():
    assert topics.mishearings("the rhyme on sums", "mathematics") == [("rhyme on sums", "Riemann sums")]
    assert topics.mishearings("the hessian's entries", "mathematics") == [("hessian's", "Hessian's")]


def test_the_longest_name_wins_and_a_repeat_is_listed_once():
    assert topics.mishearings("the Cauchy Schwarz inequality", "mathematics") == [
        ("Cauchy Schwarz inequality", "Cauchy-Schwarz inequality")]
    assert topics.mishearings("the eigen value and eigen value", "mathematics") == [("eigen value", "eigenvalue")]
    assert topics.mishearings("the eigen value", "mathematics", limit=0) == []


def test_a_huge_token_is_not_a_word():
    assert topics.mishearings("x" * 100_000 + " eigen value", "mathematics") == [("eigen value", "eigenvalue")]


def test_detection_edge_cases():
    assert topics.detect("∫ x² + √y ≤ π → ∞") == "mathematics"                  # notation alone, no words
    assert topics.detect("Hessian×Jacobian×Gaussian×Poisson") == "mathematics"   # operators separate words
    assert topics.detect("molarity atom bond ion") == topics.detect("molarity atoms bonds ions")  # counted once
    assert topics.detect("photon phonon lepton fermion isotope isomer benzene ketone") == "chemistry + physics"   # both
    assert topics.detect("Tensor, scalar, manifold and numerator. " + "Lunch today. " * 3000) == "mathematics"


def test_capture_judges_what_is_in_view_not_the_whole_document(monkeypatch):
    import sys
    import types

    class App:
        def localizedName(self): return "Notes"
        def processIdentifier(self): return 1
        def bundleURL(self): return None

    workspace = types.SimpleNamespace(frontmostApplication=lambda: App())
    monkeypatch.setitem(sys.modules, "AppKit", types.SimpleNamespace(
        NSWorkspace=types.SimpleNamespace(sharedWorkspace=lambda: workspace)))
    from dictum import injector
    monkeypatch.setattr(injector, "secure_input_active", lambda: False)
    monkeypatch.setattr(focus, "window_title", lambda pid: "Notes")
    monkeypatch.setattr(focus, "read_screen_text", lambda pid: "")
    far = "Tensor, scalar, manifold and numerator. " + "Lunch today. " * 1000
    monkeypatch.setattr(injector, "field_state", lambda: (far, "", ""))
    assert focus.capture().topic == ""                           # the math is far above the caret
    monkeypatch.setattr(injector, "field_state", lambda: ("Lunch. " * 1000 + MATH_PAGE, "", ""))
    assert focus.capture().topic == "mathematics"


# ---- the subject packs (topic_packs/*.txt) and the stricter match they need

def test_every_pack_file_loads_with_enough_terms():
    files = sorted(p for p in topics.PACK_DIR.glob("*.txt") if not p.name.startswith("_"))
    assert len(files) == len(topics.PACKS) >= 19
    for pack in topics.PACKS.values():
        assert len(pack.terms) >= 100 and pack.jargon and pack.common, pack.name
        assert not [t.text for t in pack.terms if any(c.isdigit() for c in t.text)], pack.name   # can't be sound-matched
    assert "mathematics" in topics.PACKS and "computer science" in topics.PACKS


def test_a_pack_file_needs_a_name_and_terms():
    pack = topics.read_pack("# a comment\nname: tea\nterms:\noolong; lapsang souchong\n# more\ngyokuro\ncommon:\nbrew steep\n")
    assert [t.text for t in pack.terms] == ["oolong", "lapsang souchong", "gyokuro"]
    assert pack.jargon == {"oolong", "gyokuro"} and pack.phrases == {"lapsang souchong"} and pack.common == {"brew", "steep"}
    with pytest.raises(ValueError):
        topics.read_pack("terms:\noolong\n")


@pytest.mark.parametrize("text, topic", [
    ("kubectl apply -f deploy.yaml; the Kubernetes pod restarts, check the nginx ingress and PostgreSQL "
     "replica, then memoization in the resolver", "computer science"),
    ("Patient presents with tachycardia and dyspnea; echocardiogram shows cardiomyopathy, rule out "
     "myocardial infarction and pericarditis", "medicine"),
    ("Sicilian Defense, Najdorf Variation: after the fianchetto White avoids zugzwang with a zwischenzug "
     "and wins the endgame with the bishop pair", "chess"),
])
def test_the_wider_subjects_are_detected(text, topic):
    assert topic in topics.names(topics.detect(text))


def test_a_screen_of_two_subjects_offers_the_terms_of_both():
    page = ("We fit a logistic regression and check heteroscedasticity and multicollinearity, apply a "
            "Bonferroni correction to each p-value, then train with backpropagation, softmax and dropout "
            "using stochastic gradient descent in PyTorch")
    topic = topics.detect(page)
    assert set(topics.names(topic)) == {"statistics", "machine learning"}
    found = dict(topics.mishearings("the bon ferrony step and then pie torch", topic))
    assert found == {"bon ferrony": "Bonferroni", "pie torch": "PyTorch"}
    assert topics.hint("the pie torch model", topic).startswith("Topic on screen: ")
    assert "may be PyTorch" in topics.hint("the pie torch model", topic)


@pytest.mark.parametrize("topic, said, term", [
    ("computer science", "terra form", "Terraform"),
    ("pharmacology", "semi glue tide", "semaglutide"),
    ("law", "habeas corpse", "habeas corpus"),
    ("chess", "zoog swang", "zugzwang"),
    ("physics", "shroud inger equation", "Schrödinger equation"),
    ("biology", "my toe con dria", "mitochondria"),
    ("electrical engineering", "the venn in", "Thévenin"),          # the name alone, from "Thévenin equivalent"
    ("mechanical engineering", "rain olds number", "Reynolds number"),
    ("psychology and neuroscience", "a mig dala", "amygdala"),
    ("mathematics", "oilers formula", "Euler's formula"),           # "formula" is one of the subject's own words
])
def test_misheard_terms_of_the_wider_subjects(topic, said, term):
    assert (said, term) in topics.mishearings(f"so we need {said} here", topic)


@pytest.mark.parametrize("topic, said", [
    ("astronomy", "can you send it"),                   # not Canopus: every word is an everyday one
    ("computer science", "it works as well"),           # not Haskell
    ("law", "I don't really know"),                     # not inter alia
    ("chemistry", "the information we need"),           # not "chair conformation": it starts differently
    ("machine learning", "the current situation"),      # not quantization
    ("medicine", "t squared over two"),                 # not tachycardia: the consonants alone are not enough
    ("mathematics", "a tangent to the curve"),          # not arctangent: the subject's own word
])
def test_everyday_phrases_are_not_terms(topic, said):
    assert topics.mishearings(said, topic) == []


# ---- words learned from earlier screens (seen.py)

def real_word(word):
    return word.lower() in {"settings", "grafted", "cube", "control", "graph", "anna"}


def test_a_learned_word_is_offered_with_or_without_a_subject():
    learned = ("Grafana", "kubectl", "Settinqs")
    assert topics.mishearings("open the graph anna board", "", learned, is_word=real_word) == [("graph anna", "Grafana")]
    assert topics.hint("open the graph anna board", "", learned, is_word=real_word) == (
        'Words seen on screen before that may have been misheard: "graph anna" may be Grafana. '
        "Replace one only if the sentence is about that.")
    both = topics.hint("the icon value in graph anna", "mathematics", learned, is_word=real_word)
    assert both == ('Topic on screen: mathematics. Possible mishearings of its terms: "icon value" may be eigenvalue. '
                    'Words seen on screen before that may have been misheard: "graph anna" may be Grafana. '
                    "Replace one only if the sentence is about that.")


def test_one_real_word_is_never_swapped_for_a_learned_one():
    learned = ("Settinqs", "Grafana")
    assert topics.mishearings("open settings", "", learned, is_word=real_word) == []        # a misread by the screen reader
    assert topics.mishearings("the grafted branch", "", learned, is_word=real_word) == []
    assert topics.mishearings("open graffana", "", learned, is_word=real_word) == [("graffana", "Grafana")]
    assert topics.hint("nothing like them here", "", learned, is_word=real_word) == ""


def test_build_hints_carries_the_learned_words():
    hints = build_hints(Focus(app="Notes", learned=("Grafana",)), "open the graph anna board", {})
    assert '"graph anna" may be Grafana' in hints


def test_capture_learns_from_the_screen_but_not_from_conversations(monkeypatch, tmp_path):
    import sys
    import types

    from dictum import injector, seen

    front = {"name": "Preview"}

    class App:
        def localizedName(self): return front["name"]
        def processIdentifier(self): return 1
        def bundleURL(self): return None

    workspace = types.SimpleNamespace(frontmostApplication=lambda: App())
    appkit = types.SimpleNamespace(NSWorkspace=types.SimpleNamespace(sharedWorkspace=lambda: workspace))
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setattr(injector, "secure_input_active", lambda: False)
    monkeypatch.setattr(injector, "field_state", lambda: None)
    monkeypatch.setattr(focus, "window_title", lambda pid: "notes")
    monkeypatch.setattr(focus, "read_screen_text", lambda pid: "the Grafana board and Zorblat")
    clock = [1000.0]
    store = seen.Seen(tmp_path / "seen.json", lambda w: w.lower() in {"board"}, clock=lambda: clock[0])
    monkeypatch.setattr(seen, "default", lambda: store)

    assert focus.capture().learned == ()                      # off unless asked for
    for _ in range(seen.MIN_SIGHTINGS):
        learned = focus.capture(learn_terms=True).learned
        clock[0] += seen.SIGHTING_GAP_S
    assert set(learned) == {"Grafana", "Zorblat"}

    front["name"] = "Messages"
    monkeypatch.setattr(focus, "read_screen_text", lambda pid: "Dinner with Wojciechowski")
    for _ in range(seen.MIN_SIGHTINGS + 1):
        learned = focus.capture(learn_terms=True).learned
        clock[0] += seen.SIGHTING_GAP_S
    assert "Wojciechowski" not in learned and "Grafana" in learned   # nothing learned there; what is known still helps


def test_learn_screen_terms_setting_defaults_on_and_round_trips(tmp_path, monkeypatch):
    monkeypatch.setattr(config_mod, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATH", tmp_path / "config.toml")
    assert Config.load().learn_screen_terms is True
    (tmp_path / "config.toml").write_text("[cleanup]\nlearn_screen_terms = false\n")
    cfg = Config.load()
    assert cfg.learn_screen_terms is False
    cfg.save()
    assert "learn_screen_terms = false" in (tmp_path / "config.toml").read_text()


# ---- what the blind review of the wider version found

@pytest.mark.parametrize("app, title, allowed", [
    ("Preview", "lecture-4.pdf", True),
    ("Code", "pipeline.py", True),
    ("Google Chrome", "Grafana dashboards - Google Chrome", True),
    ("Google Chrome", "", False),                               # a tab that can't be named
    ("Google Chrome", "WhatsApp", False),
    ("Safari", "(3) Inbox - someone@example.com - Gmail", False),
    ("Arc", "general | Acme Slack", False),
    ("Slack", "general", False),
    ("Microsoft Teams", "Chat", False),
    ("Messages", "", False),
    ("Thunderbird", "Inbox", False),
    ("Mail", "Inbox", False),
])
def test_conversations_and_mailboxes_are_never_learned_from(app, title, allowed):
    assert focus.learn_from(app, title) is allowed


def test_nothing_is_learned_when_the_window_changed_under_the_screenshot(monkeypatch, tmp_path):
    import sys
    import types

    from dictum import injector, seen

    class App:
        def localizedName(self): return "Google Chrome"
        def processIdentifier(self): return 1
        def bundleURL(self): return None

    workspace = types.SimpleNamespace(frontmostApplication=lambda: App())
    appkit = types.SimpleNamespace(NSWorkspace=types.SimpleNamespace(sharedWorkspace=lambda: workspace))
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setattr(focus, "enable_browser_accessibility", lambda pid: None)
    monkeypatch.setattr(injector, "field_state", lambda: None)
    monkeypatch.setattr(focus, "read_screen_text", lambda pid: "Dinner with Wojciechowski")
    clock = [1000.0]
    store = seen.Seen(tmp_path / "seen.json", lambda w: False, clock=lambda: clock[0])
    monkeypatch.setattr(seen, "default", lambda: store)

    titles = iter(["Design doc", "Inbox - Gmail"] * 10)        # the tab changed between the title and the picture
    monkeypatch.setattr(injector, "secure_input_active", lambda: False)
    monkeypatch.setattr(focus, "window_title", lambda pid: next(titles))
    for _ in range(seen.MIN_SIGHTINGS + 1):
        focus.capture(learn_terms=True)
        clock[0] += seen.SIGHTING_GAP_S
    assert store.terms() == ()

    secure = iter([False, True] * 10)                           # a password field took focus meanwhile
    monkeypatch.setattr(focus, "window_title", lambda pid: "Design doc")
    monkeypatch.setattr(injector, "secure_input_active", lambda: next(secure))
    for _ in range(seen.MIN_SIGHTINGS + 1):
        focus.capture(learn_terms=True)
        clock[0] += seen.SIGHTING_GAP_S
    assert store.terms() == ()


def test_exact_matches_keep_the_everyday_guards():
    assert topics.mishearings("I didn't want anyone to drop out of school", "machine learning") == []
    assert topics.mishearings("I couldn't make it", "", ("couldnt",), is_word=lambda w: True) == []
    assert topics.mishearings("open grafana", "", ("Grafana",), is_word=lambda w: True) == [("grafana", "Grafana")]
    assert topics.mishearings("the back propagation step", "machine learning") == [("back propagation", "backpropagation")]


def test_the_limit_is_named_and_any_callable_checks_words():
    assert topics.mishearings("the icon value", "mathematics", limit=1) == [("icon value", "eigenvalue")]
    with pytest.raises(TypeError):
        topics.mishearings("the icon value", "mathematics", (), 1)

    class Unhashable:
        __hash__ = None
        def __call__(self, word): return False

    assert topics.mishearings("open graffana", "", ("Grafana",), is_word=Unhashable()) == [("graffana", "Grafana")]


def test_a_long_dictation_with_many_learned_words_stays_fast():
    learned = tuple(f"Graf{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}na{chr(97 + i // 676 % 26)}" for i in range(1500))
    said = " ".join(["we opened graff anna and looked at the board"] * 28)     # ~250 words
    start = time.perf_counter()
    topics.mishearings(said, "chemistry + physics", learned, is_word=lambda w: True)
    assert time.perf_counter() - start < 1.0


def test_a_damaged_everyday_file_loses_the_list_not_the_app(monkeypatch, tmp_path):
    (tmp_path / "_everyday.txt").write_bytes(b"\xff\xfe bad")
    monkeypatch.setattr(topics, "PACK_DIR", tmp_path)
    assert topics._read_words("_everyday.txt") == frozenset()
