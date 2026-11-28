"""The app categories live in one place (focus.py), and the order in which [apps], [cleanup]
ai_apps_level, [cleanup] level, Shift, [styles] and [format] apply is the one written there."""
import ast
import re
from pathlib import Path

import pytest

from dictum import control, focus, normalize, spoken
from dictum.config import Config
from test_pipeline import FakeCleaner, make_pipeline, paste_run

SRC = Path(focus.__file__).parent


# ---------------------------------------------------------------- one list per category

def test_no_other_module_keeps_an_app_list_of_its_own():
    pattern = re.compile(r"(^|_)(APPS|APP_NAMES|BUNDLES|BROWSERS|TERMINALS|EDITORS|T3_CODE)$|^(AI|EMAIL)_TITLES$")
    own = []
    for path in SRC.glob("*.py"):
        if path.name == "focus.py":
            continue
        for node in ast.parse(path.read_text()).body:
            targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
            own += [f"{path.name}:{t.id}" for t in targets
                    if isinstance(t, ast.Name) and pattern.search(t.id)]
    assert own == []
    assert normalize.TERMINALS is focus.TERMINALS


def test_the_categories_agree_with_each_other():
    for app in focus.TERMINALS:
        assert focus.is_terminal(app) and focus.is_technical(app) and focus.is_ai_app(app)
        assert not spoken.allows_line_breaks(app)
    for app in focus.EDITORS:
        assert focus.is_editor(app) and focus.is_technical(app)
    for app in focus.T3_CODE:
        assert focus.is_technical(app) and focus.is_ai_app(app)
    assert focus.EMAIL_APPS <= focus.EMAIL_LAYOUT_APPS and focus.EMAIL_LAYOUT_APPS - focus.EMAIL_APPS == {"Airmail"}
    assert not focus.is_ai_app("Code", "com.microsoft.VSCode")       # VS Code is left out on purpose


def test_what_was_already_shipped_did_not_move():
    # [styles] categories and the polish default are today's lists exactly; only the new
    # features' lists were joined up.
    styles = {"personal": "casual", "work": "formal", "email": "excited", "other": "very casual"}
    assert {app: focus.style_kind(app) for app in ("Messages", "Instagram", "Slack", "Teams", "Mail",
                                                     "Mimestream", "Airmail", "Code", "Notes")} == {
        "Messages": "personal", "Instagram": "personal", "Slack": "work", "Teams": "work", "Mail": "email",
        "Mimestream": "email", "Airmail": "other", "Code": "other", "Notes": "other"}
    assert focus.style_kind("Notes", "Inbox - Superhuman") == "email"      # any window titled like mail
    assert "formal" not in focus.app_style("Airmail", "", styles)
    assert focus.UNVERIFIED_APPS == ("Code", "Cursor", "Terminal", "iTerm2", "Ghostty", "Warp", "Zed")
    assert Config().polish_unverified_apps == list(focus.UNVERIFIED_APPS)


@pytest.mark.parametrize("app,title,expected", [
    ("Mail", "", True), ("Airmail", "", True), ("Mimestream", "", True),
    ("Safari", "Inbox - Gmail", True), ("Brave Browser", "Outlook", True), ("Google Chrome", "Slack", False),
    ("Code", "Gmail notes.md", False), ("Notes", "Outlook", False)])
def test_where_email_layout_may_add_line_breaks(app, title, expected):
    assert focus.is_email(app, title) is expected


# ---------------------------------------------------------------- the order, strongest first

def ids(table):
    return lambda name: table.get(name, "")


CFG = Config(cleanup_level="light", ai_apps_level="raw",
             apps={"Terminal": {"level": "full"}, "Claude": {"style": "formal"},
                   "Notes": {"level": "light", "style": "excited"},
                   "com.example.notes": {"level": "raw", "style": "casual"}})
BUNDLES = ids({"Notes": "com.example.notes"})


@pytest.mark.parametrize("app,title,heard,expected", [
    ("Terminal", "", True, control.AppRule(None, control.HEARD)),   # Shift beats everything
    ("Terminal", "", False, control.AppRule(None, "full")),         # an [apps] level beats the preset
    ("Claude", "", False, control.AppRule("formal", "raw")),        # an [apps] style keeps the preset's level
    ("kitty", "", False, control.AppRule(None, "raw")),             # every terminal is an ai app
    ("Notes", "", False, control.AppRule("casual", "raw")),         # bundle ID entry over the name entry
    ("Google Chrome", "Claude", False, control.AppRule(None, "raw")),   # an ai site in a browser tab
    ("Google Chrome", "Inbox", False, control.AppRule(None, "light")),  # [cleanup] level last
    ("Slack", "", False, control.AppRule(None, "light")),
])
def test_level_order(app, title, heard, expected):
    assert control.resolve(app, focus.Focus(app=app, title=title), CFG, BUNDLES, heard=heard) == expected


def test_style_order():
    styles = {"personal": "casual", "work": "default", "email": "formal", "other": "default"}
    messages = focus.Focus(app="Messages")
    assert control.hints(messages, "x", styles, control.AppRule()) == focus._STYLES["casual"]
    assert control.hints(messages, "x", styles, control.AppRule("excited")) == focus._STYLES["excited"]
    assert control.hints(messages, "x", styles, control.AppRule("excited", "light")) == control.LIGHT_HINT


def test_format_rules_follow_their_own_app_categories_at_every_level(monkeypatch):
    class Echo(FakeCleaner):
        def clean(self, text, app_name="unknown", **kw):
            return text

    def paste(cfg, app, shift=False):
        p, tr = make_pipeline()
        p.config, p.cleaner, tr.text = cfg, Echo(), said
        p.state.raw = shift
        return paste_run(monkeypatch, p, raw_app=app)

    rules = dict(format_symbols=True, format_technical=True)
    said = "um pay twenty dollars and rename user underscore id"
    for level in control.LEVELS:            # an [apps] level never turns a rule on or off
        cfg = Config(**rules, apps={"kitty": {"level": level}, "Notes": {"level": level}})
        assert paste(cfg, "kitty") == ["pay $20 and rename user_id"]           # a terminal is technical
        assert paste(cfg, "Notes") == ["pay $20 and rename user underscore id"]
    assert paste(Config(**rules), "kitty", shift=True) == [said]               # as heard: no rule at all
