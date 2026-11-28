import json
from pathlib import Path

from dictum import focus
from dictum.focus import (
    Focus,
    app_style,
    build_hints,
    editor_workspaces,
    project_from_title,
    sound_alikes,
)


def test_sound_alikes_finds_what_a_word_was_misheard_from():
    on_screen = ("grammatically", "fillers", "Parakeet", "bananas", "the")
    assert sound_alikes("It's dramatically incorrect, no fiddlers", on_screen) == ["grammatically", "fillers"]
    assert sound_alikes("the parakeet model", on_screen) == ["Parakeet"]      # capital only


def test_sound_alikes_ignores_exact_short_and_unrelated_words_and_an_empty_screen():
    assert sound_alikes("Parakeet bananas the cat", ("Parakeet", "bananas", "the", "car")) == []
    assert sound_alikes("anything at all", ()) == []


def test_hints_cap_the_words_sent():
    many = tuple(f"wordy{i:03d}" for i in range(200))
    said = " ".join(f"wordz{i:03d}" for i in range(200))
    assert len(sound_alikes(said, many)) == focus.MAX_HINT_WORDS


def test_app_style_by_category():
    styles = {"personal": "casual", "work": "default", "email": "formal", "other": "default"}
    assert "casual" in app_style("Messages", "", styles)
    assert app_style("Slack", "", styles) == ""
    assert "formal" in app_style("Mail", "", styles)
    assert "formal" in app_style("Google Chrome", "Inbox - Gmail", styles)
    assert app_style("Code", "x — y", styles) == ""


def test_build_hints_combines_style_and_words_and_is_empty_without_focus():
    styles = {"personal": "very casual"}
    h = build_hints(Focus(app="Messages", screen_words=("grammatically",)), "dramatically wrong", styles)
    assert "lowercase" in h and "Words on screen: grammatically" in h
    assert build_hints(None, "x", styles) == ""
    assert build_hints(Focus(app="Code"), "x", styles) == ""


def test_project_from_a_vs_code_title(tmp_path):
    (tmp_path / "dictum").mkdir()
    spaces = [tmp_path / "other", tmp_path / "dictum"]
    assert project_from_title("pipeline.py — dictum", spaces) == tmp_path / "dictum"
    assert project_from_title("node — dictum — Visual Studio Code", spaces) == tmp_path / "dictum"
    assert project_from_title("node — nowhere", spaces) is None
    assert project_from_title("other", spaces) is None            # listed but gone from disk


def test_editor_workspaces_reads_the_most_recent_window_first(tmp_path):
    store = tmp_path / "Code/User/globalStorage"
    store.mkdir(parents=True)
    (store / "storage.json").write_text(json.dumps({
        "windowsState": {"lastActiveWindow": {"folder": "file:///Users/m/My%20Stuff"},
                         "openedWindows": [{"folder": "file:///Users/m/b"}, {}]},
        "profileAssociations": {"workspaces": {"file:///Users/m/b": "x", "vscode-remote://y": "x",
                                               "file:///Users/m/c": "x"}},
    }))
    assert editor_workspaces("Code", tmp_path) == [Path("/Users/m/My Stuff"), Path("/Users/m/b"), Path("/Users/m/c")]
    assert editor_workspaces("Messages", tmp_path) == []
    assert editor_workspaces("Cursor", tmp_path) == []            # never installed


def test_unique_words_keeps_order_and_drops_short_tokens():
    assert focus.unique_words("to Dictum, the dictum Dictum x2 don't") == ("Dictum", "the", "dictum", "don't")


def test_an_electron_app_is_told_once_to_show_its_text_fields(tmp_path, monkeypatch):
    """Electron hides its fields from Accessibility until asked (AXManualAccessibility): without
    it the text before the cursor reads as nothing and a second dictation loses its space."""
    app = tmp_path / "T3 Code.app"
    (app / focus.ELECTRON_FRAMEWORK).mkdir(parents=True)
    native = tmp_path / "Notes.app"
    native.mkdir()
    monkeypatch.setattr(focus, "_electron_pids", {})
    monkeypatch.setattr(focus, "_electron_enabled", set())
    asked = []
    monkeypatch.setattr(focus, "enable_electron_accessibility", lambda pid: asked.append(pid) or True)
    assert focus._electron_ready(101, str(app)) is True       # first time: switched on now
    assert focus._electron_ready(101, str(app)) is False      # already on: not asked again
    assert focus._electron_ready(202, str(native)) is False   # not Electron: never asked
    assert focus._electron_ready(303, None) is False
    assert asked == [101]


def test_an_app_that_refuses_the_switch_is_asked_again_next_time(tmp_path, monkeypatch):
    app = tmp_path / "Slack.app"
    (app / focus.ELECTRON_FRAMEWORK).mkdir(parents=True)
    monkeypatch.setattr(focus, "_electron_pids", {})
    monkeypatch.setattr(focus, "_electron_enabled", set())
    answers = iter([False, True])
    monkeypatch.setattr(focus, "enable_electron_accessibility", lambda pid: next(answers))
    assert focus._electron_ready(7, str(app)) is False
    assert focus._electron_ready(7, str(app)) is True
