import pytest

from dictum.learn import Dictionary, EditWatcher, corrections

WORDS = {"the", "we", "took", "used", "their", "there", "meeting", "at", "this", "morning", "and", "sold",
         "walked", "wanted", "he", "to", "shop"}


def COMMON(word):
    return word.lower() in WORDS


def test_a_corrected_name_is_learned_with_what_it_was_heard_as():
    assert corrections("we used kuber netties this morning", "we used kubernetes this morning", set(), COMMON) == [
        ("kubernetes", "kuber netties")]
    assert corrections("built on sigh klone", "built on Cyclone", set(), COMMON) == [("Cyclone", "sigh klone")]


def test_grammar_rewrites_known_words_and_unrelated_swaps_are_not_learned():
    assert corrections("the meeting at there", "the meeting at their", set(), COMMON) == []
    assert corrections("he walked to the shop", "he wanted to the shop", set(), COMMON) == []
    assert corrections("we used netties", "we used kubernetes", {"kubernetes"}, COMMON) == []
    assert corrections("we took vitamins", "we took zzqqxx", set(), COMMON) == []
    assert corrections("we took a b c d", "we took totally different words here", set(), COMMON) == []
    assert corrections("same text", "same text", set(), COMMON) == []


def test_dictionary_add_then_undo_restores_the_terms(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("Fastmail\n")
    d = Dictionary(path)
    d.add([("kubernetes", "kuber netties")])
    assert "kubernetes = kuber netties" in path.read_text() and "kubernetes" in d.known()
    assert d.undo_last() == ["kubernetes = kuber netties"]
    assert "kubernetes" not in d.known() and "fastmail" in d.known()
    assert d.undo_last() == []


class Clock:
    def __init__(self):
        self.t = 0.0

    def sleep(self, s):
        self.t += s

    def __call__(self):
        return self.t


def watcher(tmp_path, readings, front="Notes", gen=1):
    path = tmp_path / "d.txt"
    path.write_text("")
    notes, clock, it = [], Clock(), iter(readings)

    def read():
        r = next(it, readings[-1])
        return None if r is None else (r, "", "")

    w = EditWatcher(Dictionary(path), read_field=read, frontmost=lambda: front, generation=lambda: gen,
                    notify=lambda *a: notes.append(a), is_word=COMMON, sleep=clock.sleep, clock=clock)
    return w, path, notes


SAID = "we used kuber netties this morning"
EDITED = "we used kubernetes this morning"


def test_watch_learns_an_edit_and_says_so(tmp_path):
    w, path, notes = watcher(tmp_path, [SAID, EDITED])
    w.watch(SAID, "Notes", 1)
    assert "kubernetes = kuber netties" in path.read_text()
    assert "kubernetes" in notes[0][1] and "Undo" in notes[0][1]


def test_watch_uses_the_last_reading_before_the_message_was_sent(tmp_path):
    w, path, _ = watcher(tmp_path, [SAID, EDITED, EDITED, "", ""])
    w.watch(SAID, "Notes", 1)
    assert "kubernetes" in path.read_text()


def test_watch_does_nothing_where_the_field_cant_be_read(tmp_path):
    w, path, notes = watcher(tmp_path, [None])
    w.watch(SAID, "Code", 1)
    assert path.read_text() == "" and notes == []


def test_watch_stops_at_a_new_dictation_or_another_app(tmp_path):
    w, path, _ = watcher(tmp_path, [SAID, EDITED], gen=2)
    w.watch(SAID, "Notes", 1)
    assert path.read_text() == ""
    w, path, _ = watcher(tmp_path, [SAID, EDITED], front="Slack")
    w.watch(SAID, "Notes", 1)
    assert path.read_text() == ""


def test_teach_adds_a_term_merges_mishearings_and_keeps_everything_else(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("# my words\nFastmail\nfiller = fiddler\n")
    d = Dictionary(path)
    assert d.teach("kubernetes", ["kube netties"]) == "kubernetes = kube netties"
    assert d.teach("Kubernetes", ["kuber net ease", "KUBE NETTIES"]) == "kubernetes = kube netties, kuber net ease"
    assert d.teach("filler", ["fiddlers"]) == "filler = fiddler, fiddlers"
    assert d.teach("Fastmail", []) == "Fastmail"
    text = path.read_text()
    assert text.startswith("# my words\nFastmail\nfiller = fiddler, fiddlers\n")
    assert text.count("kubernetes") == 1 and d.teach("new word", []) == "new word"


def test_teach_works_with_no_file_yet_and_remove_forgets_a_term(tmp_path):
    d = Dictionary(tmp_path / "sub/d.txt")
    assert d.teach("Terraform", []) == "Terraform"
    assert d.remove("terraform") and "terraform" not in d.known()
    assert not d.remove("terraform")


def test_the_macos_spell_checker_tells_vocabulary_from_ordinary_words():
    from dictum.learn import spelled_right
    assert spelled_right("wanted") and spelled_right("okay") and spelled_right("email")
    assert not spelled_right("zqxjkvbwp")   # not a real name: macOS learns those from your typing


# ---- the sound gate: learn mishearings, not rewrites

GOOD = [("castrol on", "Kestrolon"), ("cloud flare", "Cloudflare"), ("sigh klone", "Cyclone"),
        ("kuber netties", "kubernetes"), ("clawed", "Claude"), ("eye phone", "iPhone"),
        ("berry", "Barry"), ("jemma", "Gemma"), ("olama", "Ollama"),
        ("sequel", "SQL"), ("wisper", "Whisper")]
REWRITES = [("meeting", "standup"), ("send it", "dispatch"), ("shipped", "Vercel"), ("great", "fantastic1"),
            ("tomorrow", "tmrw"), ("thanks", "thx"), ("because", "bc")]
STUB = WORDS | {"tomorrow", "thanks", "because", "send", "it", "shipped", "great", "sequel", "berry"}


def stub(word):
    return word.lower() in STUB


@pytest.mark.parametrize("heard, new", GOOD)
def test_sound_alike_corrections_are_still_learned(heard, new):
    assert corrections(f"we use {heard} daily", f"we use {new} daily", set(), stub) == [(new, heard)]


@pytest.mark.parametrize("heard, new", REWRITES)
def test_rewrites_and_shorthand_are_not_learned(heard, new):
    assert corrections(f"we use {heard} daily", f"we use {new} daily", set(), stub) == []


@pytest.mark.parametrize("heard, new", [("tomorrow", "tmrw"), ("thanks", "thx"), ("because", "bc")])
def test_shorthand_is_refused_by_the_sound_gate_and_counted(heard, new):
    skipped = []
    assert corrections(f"we use {heard} daily", f"we use {new} daily", set(), stub, "sound", skipped) == []
    assert skipped == [1]


def test_gh_is_learned_and_does_not_crash_the_gate():
    assert corrections("use the G H CLI", "use the gh CLI", set(), stub) == [("gh", "G H")]
    assert corrections("install gee from brew", "install gh from brew", set(), stub) == []


THRESHOLD_ONLY = [("development", "dev"), ("application", "app"), ("repository", "repo")]


@pytest.mark.parametrize("heard, new", THRESHOLD_ONLY)
def test_the_sound_threshold_alone_refuses_these_and_loose_learns_them(heard, new):
    s = lambda w: w.lower() in {"development", "application", "repository", "we", "use", "daily"}
    assert corrections(f"we use {heard} daily", f"we use {new} daily", set(), s) == []
    assert corrections(f"we use {heard} daily", f"we use {new} daily", set(), s, "loose") == [(new, heard)]


def test_loose_gate_keeps_the_old_behaviour():
    assert corrections("see you tomorrow", "see you tmrw", set(), stub, "loose") == [("tmrw", "tomorrow")]
    assert corrections("see you tomorrow", "see you tmrw", set(), stub) == []


def test_an_uppercase_abbreviation_is_not_shorthand():
    assert corrections("we use sequel", "we use SQL", set(), stub) == [("SQL", "sequel")]


def test_watch_logs_only_a_count_of_skipped_edits(tmp_path, caplog):
    import logging
    said, edited = "see you tomorrow ok", "see you tmrw ok"
    w, path, notes = watcher(tmp_path, [said, edited])
    w.is_word = stub
    with caplog.at_level(logging.INFO, logger="dictum"):
        w.watch(said, "Notes", 1)
    assert path.read_text() == "" and notes == []
    assert "skipped 1 edit" in caplog.text and "tmrw" not in caplog.text and "tomorrow" not in caplog.text


# ---- the toast, and how a learned word is announced

def toasting(tmp_path, notice="pill", shown=True):
    toasts = []
    w, path, notes = watcher(tmp_path, [SAID, EDITED])
    w.notice = notice
    w.toast = lambda m: (toasts.append(m), shown)[1]
    return w, toasts, notes


def test_the_toast_replaces_the_banner_by_default(tmp_path):
    w, toasts, notes = toasting(tmp_path)
    w.watch(SAID, "Notes", 1)
    assert toasts == ["Learned 'kubernetes' · undo in the menu"] and notes == []


def test_the_banner_is_the_fallback_when_the_pill_cannot_show_it(tmp_path):
    w, toasts, notes = toasting(tmp_path, shown=False)
    w.watch(SAID, "Notes", 1)
    assert len(toasts) == 1 and len(notes) == 1 and "Undo" in notes[0][1]


@pytest.mark.parametrize("notice, n_toast, n_note", [("both", 1, 1), ("notification", 0, 1), ("off", 0, 0)])
def test_notice_choices(tmp_path, notice, n_toast, n_note):
    w, toasts, notes = toasting(tmp_path, notice)
    w.watch(SAID, "Notes", 1)
    assert (len(toasts), len(notes)) == (n_toast, n_note)


def test_nothing_is_announced_when_nothing_is_learned(tmp_path):
    w, toasts, notes = toasting(tmp_path)
    w.read_field = lambda: (SAID, "", "")
    w.watch(SAID, "Notes", 1)
    assert toasts == [] and notes == []
    w.read_field = lambda: None
    w.watch(SAID, "Code", 1)
    assert toasts == [] and notes == []


def test_the_toast_never_carries_the_dictated_sentence(tmp_path):
    w, toasts, notes = toasting(tmp_path, "both")
    w.watch(SAID, "Notes", 1)
    for text in [toasts[0], notes[0][1]]:
        assert "used" not in text and "morning" not in text and "netties" not in text


def test_a_toast_that_raises_falls_back_to_the_banner(tmp_path):
    w, _, notes = toasting(tmp_path)
    w.toast = lambda m: 1 / 0
    w.watch(SAID, "Notes", 1)
    assert len(notes) == 1


def test_undo_steps_back_one_learn_at_a_time(tmp_path):
    path = tmp_path / "d.txt"
    d = Dictionary(path)
    d.add([("Alpha", "al fa")])
    d.add([("Beta", "bay ta")])
    assert d.undo_last() == ["Beta = bay ta"] and "Alpha" in path.read_text() and "Beta" not in path.read_text()
    assert d.undo_last() == ["Alpha = al fa"]
    assert d.undo_last() == []


def test_undo_history_is_capped(tmp_path):
    d = Dictionary(tmp_path / "d.txt")
    for i in range(8):
        d.add([(f"Term{i}", f"heard{i}")])
    assert len(d.history) == 5 and d.last_added == ["Term7 = heard7"]


# ---- edit check: how many dictated words were changed by hand

from dictum.learn import changed_words  # noqa: E402


def test_changed_words_counts_edits_inside_the_dictation():
    s = "we used kuber netties this morning"
    assert changed_words(s, s) == 0
    assert changed_words("a b c d", "a x c d") == 1
    assert changed_words("hello there friend", "hello there, friend") == 1       # a comma counts
    assert changed_words("a b c d", "a b new c d") == 1                          # an insertion
    assert changed_words("a b c d", "a b") == 2                                  # the last two deleted
    assert changed_words("a b c d", "p q r s") == 4                              # a full rewrite
    assert changed_words("", "") == 0 and changed_words("", "abc") == 0 and changed_words("a b", "") == 2


def test_changed_words_ignores_what_is_typed_around_the_dictation():
    assert changed_words("a b c d", "a b c d and then more") == 0                 # kept typing after
    assert changed_words("a b c d", "earlier text a b c d") == 0                 # text before


def test_watch_logs_counts_only_never_the_words(tmp_path, caplog):
    caplog.set_level("INFO", logger="dictum")
    w, _path, _ = watcher(tmp_path, [SAID, EDITED])
    w.watch(SAID, "Notes", 1)
    assert "edit check app=Notes gen=1 words=6 changed=" in caplog.text
    assert " changed=0" not in caplog.text
    for word in ("netties", "kubernetes", "morning"):
        assert word not in caplog.text


def test_watch_logs_zero_when_untouched_and_nothing_when_unreadable(tmp_path, caplog):
    caplog.set_level("INFO", logger="dictum")
    w, _p, _ = watcher(tmp_path, [SAID, SAID, SAID, "", ""])
    w.watch(SAID, "Notes", 1)
    assert "changed=0" in caplog.text
    caplog.clear()
    w, _p, _ = watcher(tmp_path, [None])
    w.watch(SAID, "Code", 1)
    assert "edit check" not in caplog.text


def test_watch_does_not_count_words_typed_after_an_untouched_dictation(tmp_path, caplog):
    caplog.set_level("INFO", logger="dictum")
    said = "we should meet tomorrow at noon to go over the launch plan"
    for extra in (3, 9, 12, 30):
        caplog.clear()
        more = " ".join(f"w{i}" for i in range(extra))
        w, _p, _ = watcher(tmp_path, [said, said + " " + more])
        w.watch(said, "Notes", 1)
        assert "changed=0" in caplog.text, extra


def test_watch_still_counts_a_real_edit_with_words_typed_after(tmp_path, caplog):
    caplog.set_level("INFO", logger="dictum")
    said = "we should meet tomorrow at noon to go over the launch plan"
    more = " ".join(f"w{i}" for i in range(12))
    w, _p, _ = watcher(tmp_path, [said, said.replace("noon", "two") + " " + more])
    w.watch(said, "Notes", 1)
    assert "changed=1" in caplog.text


def test_select_all_and_delete_is_an_edit_but_sending_is_not(tmp_path, caplog):
    caplog.set_level("INFO", logger="dictum")
    for kind, expect in (("key:51", "changed=6"), ("key:117", "changed=6"), ("key:36", "changed=0"),
                         ("key:76", "changed=0"), ("mouse", "changed=0"), ("", "changed=0")):
        caplog.clear()
        w, _p, _ = watcher(tmp_path, [SAID, SAID, "", ""])
        w.last_input = lambda kind=kind: kind
        w.watch(SAID, "Notes", 1)
        assert expect in caplog.text, kind


# ---- N3: a hand-corrected number is never a dictionary entry

@pytest.mark.parametrize("said,fixed", [
    ("pay $5 today", "pay $50 today"), ("it is 5% off", "it is 50% off"),
    ("we launch in 2020", "we launch in 2021"), ("call me at 10:30", "call me at 10:35"),
    ("pay $20 now", "pay $20.50 now"), ("order 48213 now", "order 48231 now"),
    ("pay $1,200 now", "pay $1,250 now"), ("at 6:45 sharp", "at 6:15 sharp"),
    ("room 4 is free", "room 14 is free"), ("set x=5 now", "set x=50 now"),
    ("use mp3 files", "use mp4 files"),
])
def test_a_corrected_number_is_not_learned(said, fixed):
    for gate in ("sound", "loose"):
        assert corrections(said, fixed, set(), COMMON, gate) == []


def test_a_name_with_a_digit_is_still_learned():
    assert corrections("we use ec two daily", "we use ec2 daily", set(), COMMON) == [("ec2", "ec two")]


def test_the_dictionary_refuses_a_comma_or_equals_in_a_learned_pair(tmp_path):
    path = tmp_path / "d.txt"
    d = Dictionary(path)
    assert d.add([("1,250", "1,200"), ("x=50", "x=5"), ("a=b", "c"), ("Grafana", "gra fonna")]) == [
        ("Grafana", "gra fonna")]
    assert path.read_text().splitlines()[-1] == "Grafana = gra fonna"
    assert "1,250" not in path.read_text() and "x=50" not in path.read_text()
    assert d.history == [["Grafana = gra fonna"]]
    assert d.add([("1,250", "1,200")]) == [] and len(d.history) == 1


def test_the_watcher_writes_nothing_for_a_fixed_number(tmp_path):
    said = "pay $5 today and again tomorrow please"
    w, path, notes = watcher(tmp_path, [said, "pay $50 today and again tomorrow please"])
    w.watch(said, "Notes", 1)
    assert "50" not in path.read_text() and notes == []


# ---- N12: a word still being typed when the watch ends is not a correction

def watcher_ending_after(tmp_path, readings, polls):
    """A watcher whose generation changes (the next dictation starts) after `polls` polls."""
    path = tmp_path / "d.txt"
    path.write_text("")
    notes, clock, it, calls = [], Clock(), iter(readings), []

    def gen():
        calls.append(1)
        return 1 if len(calls) <= polls else 2

    w = EditWatcher(Dictionary(path), read_field=lambda: (next(it, readings[-1]), "", ""),
                    frontmost=lambda: "Notes", generation=gen, notify=lambda *a: notes.append(a),
                    is_word=COMMON, sleep=clock.sleep, clock=clock)
    return w, path, notes


HALF = "we used kuber netties this morning"


def test_a_half_typed_word_when_the_next_dictation_starts_is_not_learned(tmp_path):
    w, path, notes = watcher_ending_after(tmp_path, [HALF, HALF, "we used kubern this morning"], polls=2)
    w.watch(HALF, "Notes", 1)
    assert "kubern" not in path.read_text() and notes == []


def test_a_fix_made_and_sent_within_one_poll_is_learned(tmp_path):
    for readings in ([HALF, HALF, EDITED, None], [HALF, EDITED, None], [HALF, HALF, EDITED, EDITED, None]):
        w, path, _ = watcher(tmp_path, readings)
        w.watch(HALF, "Notes", 1)
        assert "kubernetes = kuber netties" in path.read_text(), readings


def test_a_fix_that_stayed_for_one_poll_is_learned_even_when_the_dictation_ends(tmp_path):
    w, path, _ = watcher_ending_after(tmp_path, [HALF, EDITED, EDITED], polls=2)
    w.watch(HALF, "Notes", 1)
    assert "kubernetes = kuber netties" in path.read_text()


def test_a_word_typed_in_two_steps_learns_only_the_final_one(tmp_path):
    w, path, _ = watcher_ending_after(tmp_path, [HALF, "we used kubern this morning", EDITED, EDITED], polls=3)
    w.watch(HALF, "Notes", 1)
    assert path.read_text().strip().splitlines()[-1] == "kubernetes = kuber netties"
    assert "kubern =" not in path.read_text()


def test_rewording_or_a_new_sentence_typed_after_the_dictation_is_not_learned(tmp_path):
    for later in ("we used kuber netties this morning and then we went home to rest",
                  "we used kuber netties this morning. Zanzibar next week",
                  "we sold kuber netties this evening"):
        w, path, notes = watcher(tmp_path, [HALF, later, later, later])
        w.watch(HALF, "Notes", 1)
        assert path.read_text() == "" and notes == [], later


def test_digit_shorthand_for_an_ordinary_word_is_not_learned():
    words = lambda w: w.lower() in {"great", "today", "before", "later", "we", "it", "was"}   # noqa: E731
    for said, fixed in (("it was great", "it was gr8"), ("see you today", "see you 2day"),
                        ("see you before", "see you b4"), ("see you later", "see you l8r")):
        assert corrections(said, fixed, set(), words) == [], fixed
    # the spoken form of a real name still teaches it
    assert corrections("we use n eight n", "we use n8n", set(), words) == []   # 3 spoken words: over MAX_WORDS
    assert corrections("we use ec two", "we use ec2", set(), words) == [("ec2", "ec two")]


# ---- undo: stale batches, and the notice choice

def test_undo_skips_a_batch_whose_lines_were_already_removed_by_hand(tmp_path):
    path = tmp_path / "d.txt"
    d = Dictionary(path)
    d.add([("Alpha", "al fa")])
    d.add([("Beta", "bay ta")])
    path.write_text(path.read_text().replace("Beta = bay ta\n", ""))      # the user deleted Beta's line
    assert d.undo_last() == ["Alpha = al fa"]           # not a silent no-op reported as "Beta"
    assert "Alpha" not in path.read_text()
    assert d.undo_last() == []


@pytest.mark.parametrize("notice, toasts, notes", [
    ("pill", 1, 0), ("both", 1, 1), ("notification", 0, 1), ("off", 0, 1)])
def test_undo_notice_follows_learn_notice(notice, toasts, notes):
    from dictum.learn import announce_undo
    shown, said = [], []
    announce_undo(["Beta = bay ta"], notice, lambda t: (shown.append(t), True)[1], lambda *a: said.append(a))
    assert (len(shown), len(said)) == (toasts, notes)


def test_undo_falls_back_to_the_banner_when_the_toast_is_refused():
    from dictum.learn import announce_undo
    said = []
    announce_undo(["Beta = bay ta"], "pill", lambda t: False, lambda *a: said.append(a))
    assert said == [("dictum", "Removed: Beta")]
    announce_undo([], "pill", lambda t: True, lambda *a: said.append(a))
    assert said[-1] == ("dictum", "No learned words to undo")
