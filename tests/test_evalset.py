import numpy as np

from dictum import evalset
from dictum.history import History


def history_with(tmp_path, clips):
    h = History(folder=tmp_path, keep_audio=50)
    for raw, final in clips:
        h.add("Code", raw, final, np.zeros(1600, dtype=np.float32))
    return h


def test_stt_run_scores_against_the_written_reference_when_there_is_one(tmp_path):
    h = history_with(tmp_path, [("a", "send it to Priya"), ("b", "open the settings file")])
    entries = evalset.with_audio(h)
    assert len(entries) == 2
    refs = {entries[0].audio: "open the settings page"}       # newest first
    heard = iter(["open the settings page", "send it to pria"])
    ticks = iter([0.0, 0.2, 1.0, 1.5])
    rows = evalset.run_stt(lambda audio: next(heard), h, entries, refs, clock=lambda: next(ticks))
    assert [r["ref_kind"] for r in rows] == ["written", "on-screen"]
    assert [r["took"] for r in rows] == [0.2, 0.5]
    s = evalset.stt_summary(rows)
    assert s["clips"] == 2 and s["ref_words"] == 8 and s["error_rate"] == 0.125 and s["written_refs"] == 1


def test_compare_lists_only_clips_whose_words_differ():
    a = [{"audio": "1.wav", "text": "Send it to Priya."}, {"audio": "2.wav", "text": "use past mail"}]
    b = [{"audio": "1.wav", "text": "send it to priya"}, {"audio": "2.wav", "text": "use Fastmail"}]
    out = evalset.compare(a, b)
    assert [r["audio"] for r in out] == ["2.wav"] and out[0]["diff"] == ["past mail -> fastmail"]


def test_cleanup_score_counts_text_that_needed_nothing_and_was_changed_anyway():
    pairs = [("um send it to Priya", "send it to Priya"),      # needs the filler gone
             ("open the settings file", "open the settings file")]   # needs nothing
    good = evalset.run_cleanup(lambda t: t.replace("um ", ""), pairs)
    assert good["exact"] == 2 and good["harmed"] == 0 and good["error_after"] == 0.0
    assert good["error_before"] == 0.125 and good["needed_nothing"] == 1
    bad = evalset.run_cleanup(lambda t: t.replace("file", "page"), pairs)
    assert bad["harmed"] == 1 and bad["exact"] == 0


def test_saved_rows_are_private_and_round_trip(tmp_path):
    path = tmp_path / "run.jsonl"
    evalset.write_rows(path, [{"audio": "1.wav", "text": "héllo"}])
    assert path.stat().st_mode & 0o777 == 0o600
    assert evalset.read_rows(path) == [{"audio": "1.wav", "text": "héllo"}]


def test_a_bare_dash_is_not_a_word_error():
    assert evalset.edits("a - b", "a b") == (0, 2)
    assert evalset.edits("send it to Priya", "send it two pria") == (2, 4)


# ---- the adversarial dictionary fixture (tests/fixtures)

def test_adversarial_fixture_is_well_formed_and_the_rules_never_harm_a_must_stay_row():
    from pathlib import Path

    from dictum import normalize
    from dictum.maxclean import parse_terms

    fx = Path(__file__).parent / "fixtures"
    rows = evalset.read_rows(fx / "adversarial_pairs.jsonl")
    assert 30 <= len(rows) <= 40
    assert all(r["raw"].strip() and r["final"].strip() for r in rows)
    terms = parse_terms([ln.strip() for ln in (fx / "adversarial_dictionary.txt").read_text().splitlines()
                         if ln.strip() and not ln.startswith("#")])
    assert {t for t, _ in terms} >= {"Barry", "Gemma", "Fastmail"}
    ordinary = {"berry", "sauna", "to", "fable", "sonnet", "gamma", "fast", "mail"}
    stay = [(r["raw"], r["final"]) for r in rows if r["raw"] == r["final"]]
    assert len(stay) >= 25
    res = evalset.run_cleanup(lambda t: normalize.tidy(t, terms, lambda w: w.lower() in ordinary), stay)
    assert res["harmed"] == 0
    flips = [(r["raw"], r["final"]) for r in rows if r["raw"] != r["final"]]
    assert flips and all(len(r["raw"].split()) >= 2 for r in rows)


def test_rescue_path_uses_other_dictations_names_as_distractors_and_changes_only_near_misses():
    def spelled(w):
        return w.lower() not in {"lauren", "laurent", "aaron"}

    pairs = [("hey lauren", "Hey Lauren."),                      # its own name: never a distractor for itself
             ("send it to laurent", "Send it to Laurent."),
             ("hey aaron how are you today my friend", "Hey Aaron, how are you today, my friend?")]
    clean = evalset.rescue_path(pairs, [], spelled)
    assert clean("hey lauren") == "hey Laurent"
    # Laurent is another dictation's name and 1/7 from Lauren: exactly the false positive this path exists to show
    tidy = evalset.rescue_path([], [], spelled)
    assert tidy("hey lauren") == "hey lauren"
    assert clean("hey aaron how are you today my friend") == "hey aaron how are you today my friend"   # over 4 words


def test_rescue_path_has_ocr_like_distractors_and_never_joins_or_recases():
    def spelled(w):
        return w.lower() not in {"darkmode", "github", "webhook", "yall"}

    clean = evalset.rescue_path([], [], spelled)
    for raw in ("turn on dark mode", "push it to github", "hit the web hook", "see yall"):
        assert clean(raw) == raw
