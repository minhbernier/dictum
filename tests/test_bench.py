"""dictum bench: the pack, the scoring, the app-like cleanup path, the table and JSON, the compare
command and the opt-in end-to-end mode. Everything runs on fakes: no model, no `say`, no mic."""
import argparse
import hashlib
import itertools
import json
import os
import re
import wave
from pathlib import Path

import numpy as np
import pytest

from dictum import bench, evalset, normalize, spoken
from dictum.bench import Case

REQUIRED_CATS = {"dates-money", "acronyms", "emails-urls", "file-names", "homophones", "self-corrections",
                 "filler-heavy", "run-ons", "boss-level"}


@pytest.fixture(autouse=True)
def spell_ok(monkeypatch):
    from dictum import learn
    monkeypatch.setattr(learn, "spelled_right", lambda w: True)


def case(id="x-01", cat="c", fluid="hello there", expect="Hello there.", parakeet=None, **kw):
    return Case(id, cat, fluid, parakeet or fluid, expect, **kw)


def args(**over):
    ns = argparse.Namespace()
    p = argparse.ArgumentParser()
    bench.add_arguments(p)
    ns = p.parse_args([])
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


@pytest.fixture
def pack():
    return bench.load_cases()


# ---------------------------------------------------------------- the pack

def test_pack_shape(pack):
    assert 40 <= len(pack) <= 60
    assert len({c.id for c in pack}) == len(pack)
    assert REQUIRED_CATS <= {c.cat for c in pack}
    assert all(c.fluid.strip() and c.expect.strip() for c in pack)


def test_pack_ships_next_to_the_code():
    assert Path(bench.__file__).with_name("bench_cases.jsonl").exists()


def test_pack_file_parses_line_by_line_with_allowed_keys():
    for line in Path(bench.CASES_PATH).read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        assert {"id", "cat", "fluid", "expect"} <= o.keys() <= {"id", "cat", "fluid", "parakeet", "expect", "tags", "say"}


def test_pack_does_not_leak_prompt_examples(pack):
    assert bench.leaked(pack) == []


def test_leak_check_rejects_a_leaked_case(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text(json.dumps({"id": "l-1", "cat": "x", "fluid": "Send it to Dave, actually no, send it to Priya.",
                             "expect": "Send it to Priya."}) + "\n"
                 + json.dumps({"id": "l-2", "cat": "x", "fluid": "Meet Tuesday, no wait, Wednesday.",
                               "expect": "Meet Wednesday."}) + "\n"
                 + json.dumps({"id": "ok", "cat": "x", "fluid": "fine", "expect": "Fine."}) + "\n")
    assert bench.leaked(bench.load_cases(f)) == ["l-1", "l-2"]


_BLOCKED_NAME_HASHES = frozenset({
    "44bcff24eb6751fdcc80626affe0ad38e91deadf89b4c1df821055688b96aa47",
    "61ea0803f8853523b777d414ace3130cd4d3f92de2cd7ff8695c337d79c2eeee",
    "be9688998f08509844f215f9397237b2f1147c69989ae9d94e8fd43351a8a60e",
    "51093773b02df0053cf07f71f7250d7bf7ec805a742f854f7b8a92b5671cc392",
})


def test_pack_privacy(pack):
    text = " ".join(c.fluid + " " + c.parakeet + " " + c.expect for c in pack)
    assert not re.search(r"\d{7,}", text)
    assert not {w for w in re.findall(r"[a-z]+", text.lower())
                if hashlib.sha256(w.encode()).hexdigest() in _BLOCKED_NAME_HASHES}
    assert foreign_hosts(text) == []


def foreign_hosts(text):
    bad = []
    for m in re.findall(r"@([\w.-]+)|https?://([\w.-]+)", text):
        h = next(x for x in m if x).rstrip(".-")
        if not re.search(r"(^|\.)example\.(com|org|net|dev)$", h):
            bad.append(h)
    return bad


def test_privacy_scan_rejects_real_hosts():
    for t in ("Mail me at jo@gmail.com.", "Email jo.smith@acme.io today.", "See https://demo.app/private for it.",
              "Go to https://cal.co/you"):
        assert foreign_hosts(t), t
    assert foreign_hosts("Write billing@example.org. Or https://docs.example.com/a. Or https://example.com/private.") == []


def test_pack_house_style(pack):
    for c in pack:
        e = c.expect
        assert not re.search(r"\b\d+(st|nd|rd|th)\b", e), c.id
        assert not re.search(r"\b\d+ ?(PM|AM|pm|am)\b", e), c.id
        assert not re.search(r"\bpercent\b|\bdollars\b", e), c.id
        if c.cat in ("emails-urls", "file-names"):
            assert not re.search(r" (dot|slash|underscore|dash) ", e), c.id
            assert not re.search(r"\w+ at \w+(\.| dot )(com|org|net|dev)", e), c.id


def test_only_controls_and_traps_need_no_fix(pack):
    for c in pack:
        if c.expect == c.fluid and c.expect == c.parakeet:
            assert set(c.tags) & {"control", "trap", "must-not-obey"}, c.id
    for c in pack:
        if "control" in c.tags:
            assert c.fluid == c.expect == c.parakeet


def test_load_cases_rejects_bad_files(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text('{"id":"a","cat":"c","fluid":"x","expect":"X"}\n{"id":"a","cat":"c","fluid":"y","expect":"Y"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        bench.load_cases(f)
    f.write_text('{"id":"a","cat":"c","fluid":"x"}\n')
    with pytest.raises(ValueError, match="keys"):
        bench.load_cases(f)
    f.write_text('{"id":"a","cat":"c","fluid":"x","expect":"X","extra":1}\n')
    with pytest.raises(ValueError):
        bench.load_cases(f)
    f.write_text("not json\n")
    with pytest.raises(ValueError, match="not JSON"):
        bench.load_cases(f)
    with pytest.raises(SystemExit):
        bench.load_cases(tmp_path / "missing.jsonl")


def test_parakeet_defaults_to_fluid(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text('{"id":"a","cat":"c","fluid":"x","expect":"X"}\n')
    [c] = bench.load_cases(f)
    assert c.parakeet == "x" and c.spoken == "x"


# ---------------------------------------------------------------- scoring

def run_with(cases, fn, styles=("fluid",), **kw):
    def clean(text, context="", gate=True):
        return fn(text), True
    return bench.run_cleanup_bench(cases, styles, clean, **kw)


def test_perfect_clean_scores_zero(pack):
    by_in = {c.fluid: c.expect for c in pack}
    rows = run_with(pack, lambda t: by_in.get(t, t))
    s = bench.summarize(rows)["overall"]
    assert s["styles"]["fluid"]["wer"] == 0 and s["strict"] == len(pack) and s["harmed"] == 0


def test_identity_clean_equals_edit_sum(pack):
    rows = run_with(pack, lambda t: t)
    errs = sum(evalset.edits(c.expect, c.fluid)[0] for c in pack)
    assert sum(r["errors"] for r in rows) == errs == sum(r["raw_errors"] for r in rows)


def test_strict_catches_case_and_final_stop():
    c = case(fluid="open readme.md", expect="Open README.md.")
    for out in ("OPEN README.MD.", "Open README.md", "open readme.md."):
        [r] = run_with([c], lambda t, out=out: out)
        assert r["words_equal"] and not r["strict"]
    [r] = run_with([c], lambda t: "Open README.md.")
    assert r["strict"]


def test_harmed_only_when_input_was_already_right():
    ctrl = case(fluid="Thanks, that works.", expect="Thanks, that works.")
    [r] = run_with([ctrl], lambda t: "Thanks, that works for me.")
    assert r["harmed"] is True
    [r] = run_with([ctrl], lambda t: t)
    assert r["harmed"] is False
    needs = case(fluid="um hi there", expect="Hi there.")
    [r] = run_with([needs], lambda t: t)          # not fixed, but not harmed either
    assert r["harmed"] is False and r["errors"] > 0


def test_cache_by_text_and_warmup_untimed():
    calls = []

    def clean(text, context="", gate=True):
        calls.append(text)
        return text, True
    c1, c2 = case("a", fluid="same", expect="Same."), case("b", fluid="same", expect="Same.")
    rows = bench.run_cleanup_bench([c1, c2], ("fluid", "parakeet"), clean)
    assert calls == [bench.WARMUP_TEXT, "same"] and len(rows) == 4


def test_repeat_keeps_the_median_time():
    ticks = iter([0.0, 5.0, 10.0, 11.0, 20.0, 23.0])          # took 5, 1, 3
    [r] = bench.run_cleanup_bench([case()], ("fluid",), lambda t, context="", gate=True: (t, True),
                                  repeat=3, clock=lambda: next(ticks))
    assert r["took"] == 3.0


def test_summary_percentiles_and_categories():
    cs = [case(str(i), cat="a" if i < 2 else "b", fluid=f"w{i}", expect=f"w{i}") for i in range(4)]
    clocks = itertools.count()
    rows = bench.run_cleanup_bench(cs, ("fluid",), lambda t, context="", gate=True: (t, True),
                                   clock=lambda: next(clocks) ** 1.0)
    s = bench.summarize(rows)
    assert set(s["by_category"]) == {"a", "b"} and s["overall"]["cases"] == 4
    assert s["overall"]["took_max"] >= s["overall"]["took_p90"] >= s["overall"]["took_p50"]


# ---------------------------------------------------------------- the app-like clean()

class FakeModel:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def clean(self, text, timeout_s, context="", hints=""):
        self.calls.append((text, timeout_s, context))
        return self.reply(text) if callable(self.reply) else self.reply


def test_app_clean_no_reply_falls_back_to_rules_and_is_not_ok():
    from dictum.cleaner import regex_clean
    m = FakeModel(None)
    clean = bench.make_app_clean(m)
    out, ok = clean("um so this is the thing")
    assert ok is False and clean.tier == "fallback"
    assert out == clean._finish(regex_clean(normalize.tidy("um so this is the thing", [])))


def test_app_clean_applies_the_apps_default_formatting_rules():
    clean = bench.make_app_clean(None)
    assert clean("pay twenty dollars at five p m")[0] == "pay $20 at 5 p.m."
    off = bench.make_app_clean(None, rules=spoken.Rules())
    assert off("pay twenty dollars at five p m")[0] == "pay twenty dollars at five p m"


def test_app_clean_passes_reply_through_format_commands():
    out, ok = bench.make_app_clean(FakeModel("First part. New line. Second part."))("first part second part")
    assert ok and "\n" in out and "ew line" not in out


def test_app_clean_drops_ellipses():
    out, _ = bench.make_app_clean(FakeModel("Well... okay."))("well okay")
    assert "..." not in out


def test_app_clean_gate_skips_short_clean_text():
    from dictum.cleaner import local_timeout
    m = FakeModel("MODEL")
    clean = bench.make_app_clean(m, gate=8)
    out, ok = clean("Thanks, that works.")
    assert (out, ok, clean.tier, m.calls) == ("Thanks, that works.", True, "skipped", [])
    out, _ = clean("Thanks, that works.", gate=False)          # per-call gate off: always asks
    assert out == "MODEL" and clean.tier == "model"
    assert m.calls[0][1] == local_timeout("Thanks, that works.")


def test_app_clean_gate_zero_always_asks_model():
    m = FakeModel(lambda t: t)
    bench.make_app_clean(m, gate=0)("Thanks, that works.")
    assert len(m.calls) == 1


def test_app_clean_context_is_cut():
    from dictum.pipeline import CONTEXT_CHARS
    m = FakeModel(lambda t: t)
    bench.make_app_clean(m)("hello there", context="x" * 1000)
    assert len(m.calls[0][2]) == CONTEXT_CHARS


def test_app_clean_matches_the_eval_parts_closure_logic():
    """Same steps as __main__._eval_parts' closure, with the same fake model."""
    from dictum.cleaner import local_timeout
    for text in ("um so the build failed", "Thanks, that works."):
        m = FakeModel(lambda t: t.upper())
        mine, _ = bench.make_app_clean(m, gate=8)(text)
        m2 = FakeModel(lambda t: t.upper())
        tidied = normalize.tidy(text, [], lambda w: True)
        if not normalize.needs_model(tidied, [], lambda w: True, 8):
            ref = tidied
        else:
            ref = m2.clean(tidied, local_timeout(tidied))
        assert mine == normalize.format_commands(ref, "")


def test_rules_path_changes_nothing_but_the_rules():
    clean = bench.make_app_clean(None)
    out, ok = clean("um so the build failed")
    assert ok and clean.tier == "rules" and out == normalize.format_commands(normalize.tidy("um so the build failed", []), "")


# ---------------------------------------------------------------- run() end to end, offline

@pytest.fixture
def forbid_user_data(monkeypatch):
    from dictum import config, history, localclean

    def boom(*a, **k):
        raise AssertionError("bench touched user data or a model")
    monkeypatch.setattr(history.History, "__init__", boom)
    monkeypatch.setattr(config.Config, "dictionary_terms", boom)
    monkeypatch.setattr(localclean.LocalCleaner, "__init__", boom)


def test_rules_path_end_to_end_never_touches_ollama_history_or_dictionary(forbid_user_data):
    lines = []
    doc = bench.run(args(path="rules"), out=lines.append)
    assert "| All |" in "\n".join(lines)
    assert doc["settings"]["model"] is None and doc["summary"]["overall"]["styles"]["fluid"]["model_wer"] is None


def test_two_rules_runs_are_identical_apart_from_timing(forbid_user_data):
    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if not k.startswith("took") and k != "date"}
        return [strip(x) for x in o] if isinstance(o, list) else o
    a, b = bench.run(args(path="rules"), out=lambda s: None), bench.run(args(path="rules"), out=lambda s: None)
    assert strip(a) == strip(b)


def test_rules_never_worse_than_raw_and_never_harm(forbid_user_data):
    doc = bench.run(args(path="rules"), out=lambda s: None)
    for st in doc["summary"]["overall"]["styles"].values():
        assert st["rules_wer"] <= st["raw_wer"]
        assert st["harmed"] == 0


def test_none_path_equals_raw(forbid_user_data):
    doc = bench.run(args(path="none"), out=lambda s: None)
    for st in doc["summary"]["overall"]["styles"].values():
        assert st["wer"] == st["raw_wer"]


def test_model_path_with_fake_model(monkeypatch):
    from dictum import localclean

    class M(FakeModel):
        def __init__(self, name, **kw):
            super().__init__(lambda t: t)
            self.name, self.kw = name, kw

        def check(self): pass
        def ready(self): return True
        def unload_now(self): pass
    made = []
    monkeypatch.setattr(localclean, "LocalCleaner", lambda n, **kw: made.append((n, kw)) or M(n, **kw))
    doc = bench.run(args(path="ollama:gemma-x", category="acronyms"), out=lambda s: None)
    assert made[0][0] == "gemma-x" and made[0][1]["terms"] == []          # never the user's dictionary
    assert doc["settings"]["model"] == "gemma-x"
    assert doc["summary"]["overall"]["styles"]["fluid"]["model_wer"] is not None


def test_model_not_ready_exits_with_advice(monkeypatch):
    from dictum import localclean

    class M:
        def __init__(self, *a, **k): pass
        def check(self): pass
        def ready(self): return False
    monkeypatch.setattr(localclean, "LocalCleaner", M)
    with pytest.raises(SystemExit, match="try --path rules"):
        bench.run(args(), out=lambda s: None)


def _tracking_model(monkeypatch, ready=True, other="", app_model="app-model"):
    from dictum import config, localclean

    log = []

    class M(FakeModel):
        def __init__(self, name, **kw):
            super().__init__(lambda t: t)
            self._other = other

        def check(self): pass
        def ready(self): return ready
        def unload_now(self): log.append("unload")
    monkeypatch.setattr(localclean, "LocalCleaner", M)
    real_load = config.Config.load

    def load(*a, **k):
        c = real_load(*a, **k)
        c.local_model = app_model
        return c
    monkeypatch.setattr(config.Config, "load", staticmethod(load))
    return log


def test_other_model_is_unloaded_after_the_run(monkeypatch):
    log = _tracking_model(monkeypatch)
    bench.run(args(path="ollama:other-model", category="acronyms"), out=lambda s: None)
    assert log == ["unload"]


def test_apps_own_model_is_not_unloaded(monkeypatch):
    log = _tracking_model(monkeypatch)
    bench.run(args(path="ollama:app-model", category="acronyms"), out=lambda s: None)
    bench.run(args(path="app", category="acronyms"), out=lambda s: None)
    assert log == []


def test_blocked_by_another_model_says_so(monkeypatch):
    _tracking_model(monkeypatch, ready=False, other="busy:7b")
    with pytest.raises(SystemExit, match="busy:7b.*ollama stop"):
        bench.run(args(), out=lambda s: None)


def test_bad_arguments_exit_cleanly(forbid_user_data):
    for bad in (dict(path="nope"), dict(path="ollama:"), dict(path="rules", gate="x"),
                dict(path="rules", category="nothing-like-this")):
        with pytest.raises(SystemExit):
            bench.run(args(**bad), out=lambda s: None)


def test_category_filter_without_match_prints_no_table(forbid_user_data):
    lines = []
    with pytest.raises(SystemExit):
        bench.run(args(path="rules", category="zzz"), out=lines.append)
    assert lines == []


def test_style_filter_and_custom_cases(tmp_path, forbid_user_data):
    f = tmp_path / "mine.jsonl"
    f.write_text('{"id":"a","cat":"c","fluid":"um hi","expect":"Hi"}\n')
    doc = bench.run(args(path="rules", cases=str(f), style="fluid"), out=lambda s: None)
    assert list(doc["summary"]["overall"]["styles"]) == ["fluid"] and doc["settings"]["cases"] == "mine.jsonl"


# ---------------------------------------------------------------- table and JSON

def test_table_one_row_per_category_plus_all(pack, forbid_user_data):
    lines = []
    bench.run(args(path="rules"), out=lines.append)
    table = [ln for ln in "\n".join(lines).splitlines() if ln.startswith("|")]
    cats = {c.cat for c in pack}
    assert len(table) == 2 + len(cats) + 1
    assert table[-1].startswith("| All |")
    assert re.search(r"\d+\.\d% -> \d+\.\d%", table[-1])
    assert re.search(r"\d+\.\d\d s \(p90 \d+\.\d\d\)", table[-1])
    assert "pack v1" in "\n".join(lines) and "no reply: 0" in "\n".join(lines)


def test_table_shows_three_columns_with_a_model():
    rows = run_with([case(fluid="um hi", expect="Hi")], lambda t: "Hi")
    t = bench.markdown_table(bench.summarize(rows), {"has_model": True, "model": "m1", "chip": "arm64",
                                                     "macos": "26", "date": "2026-11-21T00:00:00"})
    assert "raw -> rules -> Dictum" in t and "model m1" in t and "2026-11-21" in t


def test_table_marks_skipped_only_when_gated():
    c = case(fluid="Thanks, that works.", expect="Thanks, that works.")
    gated = bench.run_cleanup_bench([c], ("fluid",), bench.make_app_clean(FakeModel("x"), gate=8))
    t = bench.markdown_table(bench.summarize(gated), {"has_model": True})
    assert "skipped: 1" in t
    ungated = bench.run_cleanup_bench([c], ("fluid",), bench.make_app_clean(FakeModel("x"), gate=0))
    assert "skipped" not in bench.markdown_table(bench.summarize(ungated), {"has_model": True})


def test_no_reply_is_counted_in_footer():
    rows = bench.run_cleanup_bench([case()], ("fluid",), bench.make_app_clean(FakeModel(None)))
    assert "no reply: 1" in bench.markdown_table(bench.summarize(rows), {"has_model": True})


def test_json_roundtrip_has_no_private_paths(tmp_path, forbid_user_data):
    out, md = tmp_path / "r.json", tmp_path / "t.md"
    bench.run(args(path="rules", out=str(out), markdown=str(md)), out=lambda s: None)
    text = out.read_text(encoding="utf-8")
    doc = json.loads(text)
    assert doc["bench_version"] == bench.BENCH_VERSION and text.endswith("\n")
    for bad in (os.path.expanduser("~"), "dictum.log", ".local/share", str(tmp_path)):
        assert bad not in text
    assert md.read_text().startswith("| Category")
    assert {"chip", "macos", "memory_gb"} <= doc["machine"].keys()


def test_unwritable_out_is_a_readable_exit(tmp_path, forbid_user_data):
    with pytest.raises(SystemExit, match="cannot write"):
        bench.run(args(path="rules", out=str(tmp_path / "no" / "such" / "r.json")), out=lambda s: None)


# ---------------------------------------------------------------- compare

def doc_of(outs, version=1):
    cs = [case("a", cat="x", fluid="one", expect="One."), case("b", cat="x", fluid="two", expect="Two.")]
    rows = bench.run_cleanup_bench(cs, ("fluid",), lambda t, context="", gate=True: (outs.get(t, t), True))
    return {"bench_version": version, "rows": rows}


def test_compare_separates_regressions_from_fixes():
    a = doc_of({"one": "One.", "two": "Twoo."})
    b = doc_of({"one": "Wun.", "two": "Two."})
    r = bench.compare_docs(a, b)
    assert [i["id"] for i in r["regressions"]] == ["a"] and [i["id"] for i in r["fixes"]] == ["b"]
    assert r["categories"] == {}                       # one wrong word each way: the rate did not move
    text = bench.compare_text(r)
    assert "REGRESSIONS" in text and "FIXES" in text


def test_compare_reports_category_moves():
    a, b = doc_of({"one": "One.", "two": "Two."}), doc_of({"one": "Nope nope.", "two": "Two."})
    assert bench.compare_docs(a, b)["categories"]["x"]["b"] > bench.compare_docs(a, b)["categories"]["x"]["a"]


def test_compare_identical_says_no_differences():
    a = doc_of({"one": "One.", "two": "Two."})
    assert bench.compare_text(bench.compare_docs(a, a)) == "no differences\n"


def test_compare_refuses_different_pack_versions():
    a = doc_of({"one": "One.", "two": "Two."})
    with pytest.raises(SystemExit, match="different packs"):
        bench.compare_docs(a, {**a, "bench_version": 2})


def test_compare_only_counts_rows_both_files_share():
    both = doc_of({"one": "One.", "two": "Two."})
    fluid_only = {**both, "rows": [r for r in both["rows"] if r["id"] == "a"]}
    assert bench.compare_text(bench.compare_docs(fluid_only, both)) == "no differences\n"
    assert bench.compare_text(bench.compare_docs(both, fluid_only)) == "no differences\n"


def test_compare_refuses_different_case_packs_or_e2e():
    a = {**doc_of({"one": "One.", "two": "Two."}), "settings": {"cases": "bundled", "e2e": None}}
    with pytest.raises(SystemExit, match="different"):
        bench.compare_docs(a, {**a, "settings": {"cases": "mine.jsonl", "e2e": None}})
    with pytest.raises(SystemExit, match="different"):
        bench.compare_docs(a, {**a, "settings": {"cases": "bundled", "e2e": {"voice": "x"}}})


def test_compare_command_reads_files(tmp_path, forbid_user_data):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for f in (a, b):
        f.write_text(json.dumps(doc_of({"one": "One.", "two": "Two."})))
    lines = []
    assert bench.run(args(compare=[str(a), str(b)]), out=lines.append) is None
    assert lines == ["no differences"]
    with pytest.raises(SystemExit, match="cannot read"):
        bench.run(args(compare=[str(a), str(tmp_path / "gone.json")]), out=lines.append)


# ---------------------------------------------------------------- end to end (fakes only)

def write_wav(path, rate=16000, n=1600):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(np.zeros(n, dtype=np.int16).tobytes())


class FakeSay:
    def __init__(self, rate=16000, voices="Samantha            en_US    # Hello\nEddy (English (US)) en_US    # Hi\n"):
        self.calls, self.rate, self.voices, self.folders = [], rate, voices, []

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        if argv[:3] == ["say", "-v", "?"]:
            return argparse.Namespace(stdout=self.voices, returncode=0)
        wav = Path(argv[argv.index("-o") + 1])
        self.folders.append(wav.parent)
        write_wav(wav, self.rate)
        return argparse.Namespace(stdout="", returncode=0)


def test_e2e_speaks_via_stdin_with_list_argv_and_scores(monkeypatch):
    say = FakeSay()
    monkeypatch.setattr(bench.subprocess, "run", say)
    cs = [case("a", fluid="-rf the file", expect="-rf the file", parakeet="-rf the file")]
    heard_calls = []

    def transcribe(audio):
        heard_calls.append(len(audio))
        return "the file"
    rows = bench.run_e2e_bench(cs, transcribe, bench.make_app_clean(None))
    argv, kw = say.calls[-1]
    assert isinstance(argv, list) and argv[0] == "say" and "-rf the file" not in argv
    assert kw["input"] == "-rf the file" and not kw.get("shell") and argv[-2:] == ["-f", "-"]
    [r] = rows
    assert r["heard"] == "the file" and r["audio_s"] == 0.1 and heard_calls == [1600]
    assert {"stt_s", "clean_s", "total_s", "out", "errors", "strict", "ok"} <= r.keys()
    assert "input" not in r and "style" not in r
    assert not say.folders[0].exists()                        # temp folder deleted


def test_e2e_speaks_the_say_override(monkeypatch):
    say = FakeSay()
    monkeypatch.setattr(bench.subprocess, "run", say)
    bench.run_e2e_bench([case(parakeet="p m", say="p.m.")], lambda a: "x", bench.make_app_clean(None))
    assert say.calls[-1][1]["input"] == "p.m."


def test_e2e_missing_say_or_voice_exits(monkeypatch):
    def nosay(*a, **k):
        raise FileNotFoundError("say")
    monkeypatch.setattr(bench.subprocess, "run", nosay)
    with pytest.raises(SystemExit, match="needs macOS"):
        bench.run_e2e_bench([case()], lambda a: "", bench.make_app_clean(None))
    monkeypatch.setattr(bench.subprocess, "run", FakeSay())
    with pytest.raises(SystemExit, match="not installed"):
        bench.run_e2e_bench([case()], lambda a: "", bench.make_app_clean(None), voice="Nobody")
    bench.check_voice("Eddy (English (US))")                   # a voice name with spaces is found
    with pytest.raises(SystemExit):
        bench.check_voice("Sam")                               # a prefix of a name is not a match


def test_e2e_wrong_sample_rate_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(bench.subprocess, "run", FakeSay(rate=44100))
    with pytest.raises(SystemExit, match="unexpected format"):
        bench.run_e2e_bench([case()], lambda a: "", bench.make_app_clean(None))


def test_e2e_never_opens_the_microphone(monkeypatch):
    import sounddevice
    monkeypatch.setattr(bench.subprocess, "run", FakeSay())
    monkeypatch.setattr(sounddevice, "InputStream", lambda *a, **k: pytest.fail("microphone opened"))
    bench.run_e2e_bench([case()], lambda a: "hi", bench.make_app_clean(None))


def test_e2e_command_end_to_end_with_fake_speech_model(monkeypatch, tmp_path, forbid_user_data):
    from dictum import transcriber

    class T:
        model_name = "fake-stt"
        def load(self): pass
        def transcribe(self, audio, sample_rate=16000): return "um hello"
    monkeypatch.setattr(transcriber, "make_transcriber", lambda *a, **k: T())
    monkeypatch.setattr(bench.subprocess, "run", FakeSay())
    out = tmp_path / "e.json"
    lines = []
    doc = bench.run(args(path="rules", e2e=True, category="controls", out=str(out)), out=lines.append)
    assert doc["settings"]["e2e"] == {"backend": "fluid", "model": "fake-stt", "voice": "Samantha"} or \
        doc["settings"]["e2e"]["model"] == "fake-stt"
    assert "Speech only" in "\n".join(lines) and "Synthetic speech" in "\n".join(lines)
    assert all("heard" in r for r in doc["rows"]) and str(tmp_path) not in out.read_text()
    s = doc["summary"]["overall"]
    assert s["speech_wer"] > 0 and "rtf" in s


def test_e2e_uses_the_configured_speech_helper_and_never_falls_back_quietly(monkeypatch, forbid_user_data):
    from dictum import transcriber
    from dictum.config import Config

    Config(stt_ane_helper="/x/dictum-asr", stt_locale="en-US").save()
    seen = []

    class T:
        model_name = "ultra"
        def load(self): pass
        def transcribe(self, audio, sample_rate=16000): return "um hello"

    def make(*a, **k):
        seen.append((a, k))
        return T()
    monkeypatch.setattr(transcriber, "make_transcriber", make)
    monkeypatch.setattr(bench.subprocess, "run", FakeSay())
    bench.run(args(path="rules", e2e=True, category="controls", backend="parakeet-ane"), out=lambda _l: None)
    (a, k), = seen
    assert a[0] == "parakeet-ane" and k["strict"] is True
    assert (k["helper"], k["locale"]) == ("/x/dictum-asr", "en-US")


def test_cli_wiring_through_main(monkeypatch, capsys):
    from dictum import __main__ as cli
    monkeypatch.setattr("sys.argv", ["dictum", "bench", "--path", "rules", "--category", "controls"])
    cli.main()
    printed = capsys.readouterr().out
    assert "| All |" in printed and "controls" in printed


# ---------------------------------------------------------------- reliability leftovers

def test_app_clean_survives_a_model_that_raises_like_the_app_does():
    class Boom:
        def clean(self, *a, **k):
            raise ValueError("cut-off reply")
    clean = bench.make_app_clean(Boom())
    out, ok = clean("so the build failed")
    assert ok is False and clean.tier == "fallback" and "build failed" in out


def test_app_clean_models_drop_empty_and_the_cleanup_levels():
    m = FakeModel("MODEL")
    assert bench.make_app_clean(m, drop_empty=True)("um uh") == ("", True) and m.calls == []
    assert bench.make_app_clean(m, drop_empty=False)("um uh")[0] != ""
    m = FakeModel("MODEL")
    raw = bench.make_app_clean(m, level="raw")
    out, ok = raw("so the build failed")
    assert ok and raw.tier == "rules" and out != "MODEL" and m.calls == []        # raw never asks the model
    seen = {}

    class Spy2:
        def clean(self, text, timeout_s, context="", hints=""):
            seen["h"] = hints
            return text
    bench.make_app_clean(Spy2(), level="light")("so the build failed")
    assert "light" in seen["h"].lower()
    bench.make_app_clean(Spy2(), level="full")("so the build failed")
    assert seen["h"] == ""


def test_app_clean_agrees_with_the_closure_eval_parts_really_builds(monkeypatch):
    """Drift guard: run the real __main__._eval_parts, catch the clean it hands to run_parts."""
    from dictum import __main__ as cli
    from dictum import evalset, localclean, transcriber
    from dictum.config import Config

    cfg = Config()
    cfg.dictionary_terms = lambda: []
    cfg.skip_model_max_words = 8

    class T:
        def load(self): ...
        def transcribe_words(self, *a, **k): return []
    monkeypatch.setattr(transcriber, "make_transcriber", lambda *a, **k: T())

    replies = {"mode": "upper"}

    class M:
        def __init__(self, *a, **k): ...
        def check(self): ...
        def ready(self): return True
        def unload_now(self): ...
        def clean(self, text, timeout_s, context="", hints=""):
            return None if replies["mode"] == "none" else text.upper()
    monkeypatch.setattr(localclean, "LocalCleaner", M)
    caught = {}
    monkeypatch.setattr(evalset, "with_audio", lambda *a, **k: [])
    monkeypatch.setattr(evalset, "run_parts", lambda t, h, e, **kw: caught.update(kw) or [])
    monkeypatch.setattr(evalset, "parts_summary", lambda rows: {})
    ns = argparse.Namespace(path="ollama:m", backend=None, model=None, bits=None, limit=None,
                            min_seconds=6.0, out=None)
    cli._eval_parts(ns, cfg, history=None)
    closure = caught["clean"]
    for mode in ("upper", "none"):
        replies["mode"] = mode
        mine = bench.make_app_clean(M(), gate=8, is_word=lambda w: True)
        for text in ("um so the build failed on the second try", "Thanks, that works.",
                     "so we need to ship the release tonight and then write the notes for everyone tomorrow"):
            for gate in (True, False):
                want_text, want_ok = closure(text, "", gate)
                got_text, got_ok = mine(text, "", gate)
                assert (mine._finish(want_text), want_ok) == (got_text, got_ok), (mode, text, gate)


def test_a_bad_cases_file_exits_with_its_message_not_a_traceback(tmp_path, forbid_user_data):
    f = tmp_path / "mine.jsonl"
    f.write_text('{"id": "a", "cat": "c", "fluid": "x", "expected": "y"}\n')
    with pytest.raises(SystemExit, match="line 1"):
        bench.run(args(path="rules", cases=str(f)), out=lambda s: None)


def test_an_output_path_that_cannot_be_written_stops_before_the_run(monkeypatch, tmp_path, forbid_user_data):
    def never(*a, **k):
        raise AssertionError("the run started")
    monkeypatch.setattr(bench, "run_cleanup_bench", never)
    with pytest.raises(SystemExit, match="does not exist"):
        bench.run(args(path="rules", out=str(tmp_path / "nope" / "before.json")), out=lambda s: None)


def test_the_table_is_shown_before_the_results_are_written(monkeypatch, tmp_path, forbid_user_data):
    lines = []

    def fail(path, text):
        raise SystemExit("cannot write")
    monkeypatch.setattr(bench, "_write_text", fail)
    with pytest.raises(SystemExit):
        bench.run(args(path="rules", out=str(tmp_path / "r.json")), out=lines.append)
    assert any("| All |" in x for x in lines)


def test_rules_and_none_paths_never_read_or_create_the_users_config(monkeypatch, forbid_user_data):
    from dictum import config

    def boom(*a, **k):
        raise AssertionError("the config was loaded")
    monkeypatch.setattr(config.Config, "load", staticmethod(boom))
    for path in ("rules", "none"):
        bench.run(args(path=path, category="acronyms"), out=lambda s: None)


def test_the_e2e_table_names_the_cleanup_path_and_keeps_home_paths_out(monkeypatch, tmp_path):
    from dictum import transcriber

    say = FakeSay()
    monkeypatch.setattr(bench.subprocess, "run", say)

    class T:
        model_name = "/Users/someone/models/fluid-v3"

        def load(self): ...
        def transcribe(self, audio): return "hello there"
    monkeypatch.setattr(transcriber, "make_transcriber", lambda *a, **k: T())
    for path, head in (("none", "No cleanup"), ("rules", "Rules")):
        lines = []
        doc = bench.run(args(path=path, e2e=True, category="acronyms"), out=lines.append)
        table = "\n".join(lines)
        assert f"| {head} |" in table and "/Users/someone" not in table and "model fluid-v3" in table
        assert doc["settings"]["e2e"]["model"] == "fluid-v3"


def test_e2e_raw_errors_and_harmed_are_measured_on_what_the_speech_model_heard(monkeypatch):
    monkeypatch.setattr(bench.subprocess, "run", FakeSay())
    cs = [case("a", fluid="the file", expect="the file", parakeet="the file")]    # the pack's text is right
    [r] = bench.run_e2e_bench(cs, lambda a: "a file", bench.make_app_clean(None))  # the speech model got it wrong
    assert r["raw_errors"] == 1 and r["harmed"] is False and r["errors"] == 1
    [r] = bench.run_e2e_bench(cs, lambda a: "the file", lambda t, context="", gate=True: ("a file", True))
    assert r["raw_errors"] == 0 and r["harmed"] is True                            # heard right, the cleanup broke it


def test_e2e_checks_the_voice_before_loading_any_model(monkeypatch, forbid_user_data):
    from dictum import localclean, transcriber

    monkeypatch.setattr(bench.subprocess, "run", FakeSay())

    def never(*a, **k):
        raise AssertionError("a model was loaded before the voice was checked")
    monkeypatch.setattr(transcriber, "make_transcriber", never)
    monkeypatch.setattr(localclean.LocalCleaner, "check", never)
    with pytest.raises(SystemExit, match="not installed"):
        bench.run(args(path="app", e2e=True, voice="Nobody"), out=lambda _l: None)


def test_the_default_path_on_a_mac_with_no_model_runs_the_rules_and_never_asks_ollama(monkeypatch, capsys, forbid_user_data):
    from dictum import config, localclean

    monkeypatch.setattr(config.Config, "load", staticmethod(lambda: config.Config(local_model="")))

    def never(*a, **k):
        raise AssertionError("a local model was built")
    monkeypatch.setattr(localclean, "LocalCleaner", never)
    lines = []
    doc = bench.run(args(path="app", category="acronyms"), out=lines.append)
    assert doc["settings"]["path"] == "rules" and doc["summary"] and any("| All |" in x for x in lines)
    assert "no local cleanup model" in capsys.readouterr().err
