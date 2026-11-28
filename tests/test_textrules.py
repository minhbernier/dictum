import os
import subprocess

from dictum.textrules import (
    ProjectFiles,
    Snippets,
    expand_snippets,
    parse_snippets,
    press_enter_start,
    tag_files,
)


def test_press_enter_only_counts_at_the_very_end():
    t = "Fix the bug. Press enter."
    assert t[:press_enter_start(t)] == "Fix the bug."
    t = "ship it, press enter"
    assert t[:press_enter_start(t)] == "ship it"
    assert press_enter_start("Press Enter") == 0
    assert press_enter_start("you press enter and it sends the message") is None
    assert press_enter_start("depress enter") is None
    assert press_enter_start("") is None


def test_press_enter_in_a_sentence_about_the_key_is_just_text():
    for t in ("Remind them to press enter.", "don't press enter", "then you press enter", "and press enter."):
        assert press_enter_start(t) is None
    t = "Fix the bug press enter"
    assert t[:press_enter_start(t)] == "Fix the bug"


def test_parse_snippets_skips_comments_and_keeps_equals_in_the_expansion():
    assert parse_snippets("# my thing = no\nmy link = https://a.b/?x=1\nbad line\n = x\ny =\n") == {
        "my link": "https://a.b/?x=1"}


def test_expand_snippets_matches_whole_phrases_ignoring_capitals_longest_first():
    s = {"my email": "a@b.co", "my work email": "w@b.co"}
    assert expand_snippets("Send it to My Email.", s) == "Send it to a@b.co."
    assert expand_snippets("use my work email now", s) == "use w@b.co now"
    assert expand_snippets("army emailed me", s) == "army emailed me"
    assert expand_snippets("nothing here", {}) == "nothing here"


def test_snippets_file_reloads_when_edited_and_survives_deletion(tmp_path):
    f = tmp_path / "s.txt"
    s = Snippets(f)
    assert s.get() == {}
    s.ensure_file()
    assert s.get() == {}          # only the header
    f.write_text("hi there = Hello!\n")
    os.utime(f, (5, 5))
    assert s.get() == {"hi there": "Hello!"}
    f.unlink()
    assert s.get() == {"hi there": "Hello!"}


FILES = {"pipeline.py": "src/dictum/pipeline.py", "test_polish_pipeline.py": "tests/test_polish_pipeline.py",
         "dictionary-sync.md": "docs/dictionary-sync.md"}


def test_tag_files_from_spoken_and_written_names():
    assert tag_files("look at pipeline dot py please", FILES) == "look at @src/dictum/pipeline.py please"
    assert tag_files("Check pipeline.py.", FILES) == "Check @src/dictum/pipeline.py."
    assert tag_files("run test polish pipeline dot py now", FILES) == "run @tests/test_polish_pipeline.py now"
    assert tag_files("see dictionary sync dot md", FILES) == "see @docs/dictionary-sync.md"


def test_tag_files_leaves_everything_else_alone():
    assert tag_files("I went to the store. Then home.", FILES) == "I went to the store. Then home."
    assert tag_files("the other dot py file", FILES) == "the other dot py file"
    assert tag_files("already @src/dictum/pipeline.py and src/dictum/pipeline.py", FILES) == \
        "already @src/dictum/pipeline.py and src/dictum/pipeline.py"
    assert tag_files("pipeline dot py", {}) == "pipeline dot py"


def test_project_files_drop_ambiguous_names_and_cache_and_survive_git_failing(tmp_path):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "a/x.py\nb/x.py\nc/y.py\n", "")

    now = [0.0]
    pf = ProjectFiles(run=run, clock=lambda: now[0])
    assert pf.index(tmp_path) == {"y.py": "c/y.py"}
    pf.index(tmp_path)
    assert len(calls) == 1
    now[0] = 61.0
    pf.index(tmp_path)
    assert len(calls) == 2

    def broken(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)

    assert ProjectFiles(run=broken).index(tmp_path) == {}
