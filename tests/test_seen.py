"""[cleanup] learn_screen_terms: the unknown words of earlier screens (seen.py)."""

import json

from dictum import seen
from dictum.seen import MIN_SIGHTINGS, SIGHTING_GAP_S, Seen

ORDINARY = {"window", "settings", "meeting", "another", "people"}


def store(tmp_path, clock, known=lambda word: False):
    return Seen(tmp_path / "seen.json", lambda w: w.lower() in ORDINARY, known, clock=lambda: clock[0])


def sightings(s, clock, words, times, topics=()):
    for _ in range(times):
        s.observe(words, topics)
        clock[0] += SIGHTING_GAP_S


def test_a_word_is_learned_after_several_separate_sightings(tmp_path):
    clock = [1000.0]
    s = store(tmp_path, clock)
    sightings(s, clock, ["Grafana", "window"], MIN_SIGHTINGS - 1)
    assert s.terms() == ()
    sightings(s, clock, ["Grafana", "window"], 1)
    assert s.terms() == ("Grafana",)            # "window" is in any dictionary: never kept


def test_the_same_screen_moments_later_is_one_sighting(tmp_path):
    clock = [1000.0]
    s = store(tmp_path, clock)
    for _ in range(10):
        s.observe(["Grafana"])
        clock[0] += 5
    assert s.terms() == ()


def test_fewer_sightings_are_enough_while_its_subject_is_on_screen(tmp_path):
    clock = [1000.0]
    s = store(tmp_path, clock)
    sightings(s, clock, ["tirzepatide"], seen.MIN_SIGHTINGS_IN_TOPIC, ["pharmacology"])
    assert s.terms(["pharmacology"]) == ("tirzepatide",)
    assert s.terms() == () and s.terms(["chess"]) == ()


def test_only_plain_words_are_kept(tmp_path):
    clock = [1000.0]
    s = store(tmp_path, clock, known=lambda word: word == "eigenvalue")
    odd = ["getElementById", "README", "abc12345", "naïveté", "short", "x" * 30, "eigenvalue", "Kubernetes"]
    sightings(s, clock, odd, MIN_SIGHTINGS)
    assert s.terms() == ("Kubernetes",)         # no camelCase, capitals, digits, accents; nothing a pack has


def test_a_lowercase_sighting_drops_a_sentence_start_capital(tmp_path):
    clock = [1000.0]
    s = store(tmp_path, clock)
    sightings(s, clock, ["Kubectl"], 1)
    sightings(s, clock, ["kubectl"], MIN_SIGHTINGS)
    assert s.terms() == ("kubectl",)


def test_a_flood_of_unknown_words_is_capped_per_screen(tmp_path):
    clock = [1000.0]
    s = store(tmp_path, clock)
    flood = ["".join(chr(97 + (i // 26 ** k) % 26) for k in range(6)) + "zq" for i in range(500)]
    sightings(s, clock, flood, MIN_SIGHTINGS)
    assert 0 < len(s.terms()) <= seen.MAX_NEW_PER_SCREEN * MIN_SIGHTINGS


def test_words_are_forgotten_and_the_file_survives_a_restart(tmp_path):
    clock = [1000.0]
    s = store(tmp_path, clock)
    sightings(s, clock, ["Grafana"], MIN_SIGHTINGS)
    clock[0] += seen.SAVE_EVERY_S
    s.observe(["Zorblat"])                      # a change after the save interval writes the file
    saved = json.loads((tmp_path / "seen.json").read_text())
    assert saved["words"]["grafana"]["n"] == MIN_SIGHTINGS
    assert (tmp_path / "seen.json").stat().st_mode & 0o777 == 0o600
    again = store(tmp_path, clock)
    assert again.terms() == ("Grafana",)
    clock[0] += seen.FORGET_AFTER_S + 1
    again.observe(["Newword"])
    assert again.terms() == ()


def test_a_damaged_file_starts_again(tmp_path):
    (tmp_path / "seen.json").write_text("{not json")
    clock = [1000.0]
    s = store(tmp_path, clock)
    sightings(s, clock, ["Grafana"], MIN_SIGHTINGS)
    assert s.terms() == ("Grafana",)
    (tmp_path / "seen.json").write_text(json.dumps({"words": {"x": 3, "ok": {"as": 1}}}))
    assert store(tmp_path, clock).terms() == ()


# ---- what the blind review found

def test_an_old_word_is_not_offered_and_starts_again_when_seen(tmp_path):
    clock = [1000.0]
    s = store(tmp_path, clock)
    sightings(s, clock, ["Grafana"], MIN_SIGHTINGS)
    clock[0] += seen.FORGET_AFTER_S + 1
    assert s.terms() == ()                      # without anything new on screen
    s.observe(["Grafana"])
    assert s.terms() == ()                      # counted from one again


def test_deleting_the_file_forgets_at_once(tmp_path):
    clock = [1000.0]
    s = store(tmp_path, clock)
    sightings(s, clock, ["Grafana"], MIN_SIGHTINGS)
    clock[0] += seen.SAVE_EVERY_S
    s.observe(["Zorblat"])
    assert (tmp_path / "seen.json").exists() and s.terms() == ("Grafana",)
    (tmp_path / "seen.json").unlink()
    assert s.terms() == ()
    clock[0] += seen.SAVE_EVERY_S
    s.observe(["Another"])                      # nothing comes back with the next save
    assert s.terms() == ()


def test_a_single_sighting_is_not_written_to_disk(tmp_path):
    clock = [1000.0 + seen.SAVE_EVERY_S]
    s = store(tmp_path, clock)
    s.observe(["Wojciechowski"])
    assert json.loads((tmp_path / "seen.json").read_text())["words"] == {}


def test_only_well_formed_entries_are_read_back(tmp_path):
    entry = {"n": 5, "last": 1000.0, "topics": []}
    (tmp_path / "seen.json").write_text(json.dumps({"words": {
        "blue notebook": {**entry, "as": "Blue Notebook"},      # not a single word
        "grafana": {**entry, "as": "Grafana"},
        "zorblat": {**entry, "as": "Zorblat", "topics": [{}]},  # not subject names
        "other": {**entry, "as": "Mismatch"},
    }}))
    assert store(tmp_path, [1000.0]).terms() == ("Grafana",)


def test_a_failed_write_leaves_no_copy_behind(tmp_path, monkeypatch):
    clock = [1000.0 + seen.SAVE_EVERY_S]
    s = store(tmp_path, clock)
    monkeypatch.setattr(seen.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("disk full")))
    s.observe(["Grafana"])
    assert list(tmp_path.iterdir()) == []


def test_the_spell_checker_is_asked_without_holding_the_lock(tmp_path):
    clock = [1000.0]
    held = []
    s = Seen(tmp_path / "seen.json", lambda w: held.append(s._lock.locked()) or False, clock=lambda: clock[0])
    s.observe(["Grafana", "Zorblat"])
    assert held == [False, False]
