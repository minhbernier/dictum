import re
from pathlib import Path

from dictum import menutext as mt


def rows(*groups):
    return [r for g in groups for r in g if r is not None]


# Top rows that show only some of the time (menutext.SOMETIMES). Without them the menu has the
# ten rows it always had; with all of them showing it is full, so a new row belongs in a submenu.
#   open_window   only when Dictum.app started this process (top_rows)
#   week_status   only with [ui] menu_stats on, once the log has something to count
#   recover       only while a recording can be recovered ([audio] crash_recovery)
SOMETIMES = {"open_window", "week_status", "recover"}
FULL = 13                  # every top row showing
ALWAYS = ["status", "cleanup_status", "recent", "paste_last", "copy_raw", "retry", "live", "cleanup",
          "dictionary", "settings"]
EVERY_GROUP = (mt.TOP, mt.RECENT_TAIL, mt.REDO, mt.DICTIONARY, mt.SETTINGS, mt.KEYS, mt.FORMATTING,
               mt.FORMATTING_FOOTER)
APP_SRC = (Path(mt.__file__).parent / "app.py").read_text()   # app.py needs AppKit: read, don't import


def test_header_says_what_dictum_is_doing_in_plain_words():
    assert mt.header("idle") == "Ready" and mt.header("recording") == "Listening…"
    assert mt.header("processing") == "Finishing…" and mt.header("loading").startswith("Loading")
    assert mt.header("idle", "cancelled") == "Cancelled"
    assert mt.header("idle", "error — see log") == "Something went wrong (see the log)"
    assert mt.header("idle", "some new note") == "Some new note"        # an unknown note is still shown
    assert mt.header("no-such-phase") == ""


def test_cleanup_line():
    assert mt.cleanup_line(True, "Cleanup: on this Mac") == "Cleanup: on this Mac"
    assert mt.cleanup_line(False, "Cleanup: on this Mac") == "Cleanup: off"
    assert mt.cleanup_line(True, "Cleanup: on this Mac", "light") == "Cleanup: on this Mac"
    assert mt.cleanup_line(True, "Cleanup: on this Mac", "raw") == "Cleanup: rules only (Raw level)"
    assert mt.cleanup_line(False, "Cleanup: on this Mac", "raw") == "Cleanup: off"
    assert "self.config.cleanup_level,\n            self.config.cleanup_backend)" in APP_SRC                     # the app passes the level


def test_the_menu_is_short_and_every_row_is_named_once():
    top = rows(mt.TOP)
    assert mt.SOMETIMES == SOMETIMES and mt.TOP_CAP == 11
    assert [r[0] for r in top if r[0] not in SOMETIMES] == ALWAYS        # one glance long
    assert len(ALWAYS) <= mt.TOP_CAP and len(top) == FULL
    keys = [r[0] for r in rows(*EVERY_GROUP)]
    assert len(keys) == len(set(keys))
    titles = [r[1] for r in rows(*EVERY_GROUP) if r[1]]
    assert len(titles) == len(set(titles))
    small = {"on", "to", "the", "a", "of", "while", "without", "up", "for"}
    for title in [*titles, mt.QUIT]:                                    # Title Case, as macOS menus are
        for word in re.findall(r"[A-Za-z]+", title):
            assert word[0].isupper() or word in small, title
    assert all(sym for key, _title, sym in top if key not in ("status", "cleanup_status", "week_status"))


def test_every_row_has_a_handler_in_the_app():
    # the Formatting rows share one handler, toggle_format (see its own tests below)
    for key in [r[0] for r in rows(mt.TOP, mt.RECENT_TAIL, mt.REDO, mt.DICTIONARY, mt.SETTINGS, mt.KEYS)]:
        assert f'"{key}"' in APP_SRC, key


def test_every_submenu_is_filled_by_the_app():
    for key, group in (("dictionary", "DICTIONARY"), ("redo", "REDO"), ("settings", "SETTINGS"),
                       ("keys", "KEYS")):
        assert f'fill(items["{key}"], menutext.{group})' in APP_SRC, key
    assert 'fill(items["formatting"], menutext.FORMATTING + menutext.FORMATTING_FOOTER)' in APP_SRC
    for key in ("theme", "position", "cleanup_level"):                    # the radio submenus
        assert f'items["{key}"].add(item)' in APP_SRC, key


def test_every_status_note_the_app_sets_has_menu_wording():
    src_dir = Path(mt.__file__).parent
    notes = set()
    for name in ("controller.py", "pipeline.py", "redo.py", "generate.py"):
        notes |= set(re.findall(r'status_text = "([^"]+)"', (src_dir / name).read_text()))
    assert notes and notes <= set(mt.NOTES), notes - set(mt.NOTES)


def test_the_rows_that_show_only_sometimes_are_hidden_by_the_app():
    src = (Path(mt.__file__).parent / "app.py").read_text()
    assert "menutext.top_rows(launcher_pid() > 0)" in src                # Open Dictum…
    assert "self.week_item.hidden = not week" in src                     # the stats line
    assert "self.recover_item._menuitem.setHidden_(not has)" in src     # Recover Last Recording


def test_open_dictum_shows_only_when_there_is_a_window_to_open():
    with_window = mt.top_rows(True)
    without = mt.top_rows(False)
    assert ("open_window", "Open Dictum…", "macwindow") in with_window
    assert all(r is None or r[0] != "open_window" for r in without)
    for menu in (with_window, without):
        assert menu[0] is not None and menu[-1] is None or menu[-1] is not None
        assert not any(a is None and b is None for a, b in zip(menu, menu[1:]))   # no doubled divider


def test_the_launcher_is_trusted_only_as_this_process_s_parent(monkeypatch):
    import os

    from dictum.app import launcher_pid
    monkeypatch.delenv("DICTUM_LAUNCHER_PID", raising=False)
    assert launcher_pid() == 0                           # run from a terminal: no window to open
    monkeypatch.setenv("DICTUM_LAUNCHER_PID", str(os.getppid()))
    assert launcher_pid() == os.getppid()
    monkeypatch.setenv("DICTUM_LAUNCHER_PID", "1")       # any other process is never signalled
    assert launcher_pid() == 0
    monkeypatch.setenv("DICTUM_LAUNCHER_PID", "not a pid")
    assert launcher_pid() == 0


def test_week_line_wording():
    assert mt.week_line(0, 0, 0, True) == "Past 7 days: no dictations yet"
    assert mt.week_line(10005, 3 * 3600, 0, True) == "Past 7 days: 10,005 words · about 3 h 00 min saved"
    assert mt.week_line(10005, 3 * 3600, 5, False).startswith("Past 7 days: about 10,000 words")
    assert mt.week_line(120, 20, 0, True) == "Past 7 days: 120 words"                 # under half a minute: not shown
    assert "streak" not in mt.week_line(500, 600, 2, True) and "3-day streak" in mt.week_line(500, 600, 3, True)


def test_the_stats_row_is_a_top_row_and_app_refresh_never_reads_files():
    assert "week_status" in [r[0] for r in rows(mt.TOP)] and "week_status" in SOMETIMES
    assert ("position", "Indicator Position") in [r for r in mt.SETTINGS if r]
    src = (Path(mt.__file__).parent / "app.py").read_text()
    body = src[src.index("    def refresh(self, _timer)"):src.index("    def _maybe_digest")]
    assert not re.search(r"\bopen\(|\.read\(|\.stat\(|read_text|refresh\((config_mod\.)?LOG_PATH", body)
    assert "threading.Thread(target=self._run_digest" in src                          # the read is on a thread
    assert "config.menu_stats" in body


def test_recover_row_follows_retry_and_the_top_menu_is_full():
    keys = [r[0] for r in rows(mt.TOP)]
    assert keys.index("recover") == keys.index("retry") + 1
    assert dict((r[0], r[1]) for r in rows(mt.TOP))["recover"] == "Recover Last Recording"
    assert len(rows(mt.TOP)) == FULL          # no room left: other rows belong in Settings
def test_the_formatting_menu_has_one_switch_per_rule_and_each_is_wired():
    from dictum import spoken
    from dictum.config import Config

    assert [k for k, _ in mt.FORMATTING] == ["fmt_" + n for n in spoken.RULE_NAMES]
    assert ("formatting", "Formatting") in mt.SETTINGS
    cfg = Config()
    for key, _title in mt.FORMATTING:
        assert getattr(cfg, "format_" + key[4:]) is (key in ("fmt_symbols", "fmt_times"))   # only these two start on
    src = (Path(mt.__file__).parent / "app.py").read_text()
    assert "def toggle_format" in src and 'fill(items["formatting"], menutext.FORMATTING + menutext.FORMATTING_FOOTER)' in src


def test_toggle_format_flips_the_attribute_the_state_and_saves():
    import ast
    import types

    src = (Path(mt.__file__).parent / "app.py").read_text()        # app.py needs AppKit: lift the method out
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "toggle_format")
    ns = {"menutext": mt}
    exec(compile(ast.Module([fn], []), "app.py", "exec"), ns)
    saved = []
    cfg = types.SimpleNamespace(save=lambda: saved.append(1), format_symbols=False, format_dates=False)
    app = types.SimpleNamespace(config=cfg)
    title = dict(mt.FORMATTING)["fmt_symbols"]
    item = types.SimpleNamespace(title=title, state=False)
    ns["toggle_format"](app, item)
    assert cfg.format_symbols is True and item.state is True and saved == [1] and cfg.format_dates is False
    ns["toggle_format"](app, item)
    assert cfg.format_symbols is False and item.state is False and saved == [1, 1]
    ns["toggle_format"](app, types.SimpleNamespace(title="nope", state=False))
    assert saved == [1, 1]


def test_redo_last_as_ends_the_recent_dictations_submenu_through_every_rebuild():
    import rumps

    from dictum.app import fill_recent

    assert "redo" not in [r[0] for r in rows(mt.TOP)]
    assert mt.RECENT_TAIL == (None, ("redo", "Redo Last As", "wand.and.stars"))
    recent, redo = rumps.MenuItem("Recent Dictations"), rumps.MenuItem("Redo Last As")
    for _key, title in rows(mt.REDO):
        redo.add(rumps.MenuItem(title, callback=lambda _item: None))
    tail = [None, redo]

    def shown():
        return [str(i.title()) or "---" for i in recent._menu.itemArray()]

    fill_recent(recent, [], tail)
    assert shown() == ["Redo Last As"]                      # no divider while there is no list
    fill_recent(recent, ["one", "two  words\n"], tail)
    assert shown() == ["one", "two words", "---", "Redo Last As"]
    fill_recent(recent, ["three", "one", "two words"], tail)   # history changed: rebuilt
    last = recent._menu.itemArray()[-1]
    assert shown() == ["three", "one", "two words", "---", "Redo Last As"] and last is redo._menuitem
    assert [str(i.title()) for i in last.submenu().itemArray()] == [r[1] for r in rows(mt.REDO)]
    assert "tail = [None if row is None else make(*row) for row in menutext.RECENT_TAIL]" in APP_SRC
    assert "fill_recent(self.recent_menu, [], tail)" in APP_SRC and "self._recent_tail)" in APP_SRC


def test_the_key_switches_share_a_submenu_in_settings():
    assert ("keys", "Keys") in mt.SETTINGS
    assert [r[0] for r in mt.KEYS] == ["raw_shift", "generate"]
    assert "Raw" not in dict(mt.KEYS)["raw_shift"]          # "As Heard", not the raw cleanup level


def test_the_app_builds_exactly_the_layout_menutext_describes(monkeypatch):
    """_build_menu on real rumps items (no running app): every submenu filled, in order."""
    import types

    import rumps

    from dictum import app as app_mod
    from dictum import focus
    from dictum.config import Config

    monkeypatch.setattr(focus, "screen_access", lambda: False)
    monkeypatch.delenv("DICTUM_LAUNCHER_PID", raising=False)
    built = app_mod.DictumApp.__new__(app_mod.DictumApp)
    built._menu = rumps.rumps.Menu()
    built.config, built.spool = Config(), None
    built.local_cleaner = types.SimpleNamespace(enabled=True)
    built._build_menu()

    def tree(nsmenu):
        return [("---" if i.isSeparatorItem() else
                 (str(i.title()), tree(i.submenu()) if i.submenu() is not None else None))
                for i in nsmenu.itemArray()]

    submenus = {
        "recent": tuple(r for r in mt.RECENT_TAIL if r),     # no history yet: no list, so no divider
        "redo": mt.REDO, "dictionary": mt.DICTIONARY, "settings": mt.SETTINGS, "keys": mt.KEYS,
        "formatting": mt.FORMATTING + mt.FORMATTING_FOOTER, "cleanup_level": tuple(mt.LEVEL_TITLES.items()),
        "theme": tuple(app_mod.THEME_TITLES.items()), "position": tuple(app_mod.POSITION_TITLES.items()),
    }

    def expect(rows_):
        return ["---" if r is None else (r[1], expect(submenus[r[0]]) if r[0] in submenus else None)
                for r in rows_]

    assert tree(built._menu._menu) == expect(mt.top_rows(False))
    assert built.recover_item._menuitem.isHidden()               # nothing to recover


def test_a_small_estimated_total_is_shown_as_it_is():
    from dictum.menutext import week_line
    assert week_line(49, 0, 0, False) == "Past 7 days: 49 words"
    assert week_line(1, 0, 0, False) == "Past 7 days: 1 word"
    assert week_line(250, 0, 0, False).startswith("Past 7 days: about ")
    assert week_line(10005, 0, 0, True) == "Past 7 days: 10,005 words"


def test_the_cleanup_line_says_when_claude_is_a_backup():
    assert mt.cleanup_line(True, "Cleanup: on this Mac", "full", "max") == "Cleanup: on this Mac, Claude if slow"
    assert mt.cleanup_line(True, "Cleanup: on this Mac, loads when you dictate", "full", "api").endswith("Claude if slow")
    assert mt.cleanup_line(True, "Cleanup: on this Mac", "full", "local") == "Cleanup: on this Mac"
    assert mt.cleanup_line(True, "Cleanup: on this Mac", "raw", "max") == "Cleanup: rules only (Raw level)"


def test_the_formatting_menu_ends_with_a_disabled_line_about_live_typing():
    footer = [r for r in mt.FORMATTING_FOOTER if r]
    assert footer == [("fmt_live_note", "Live Typing Skips These Rules")]
    assert mt.FORMATTING_FOOTER[0] is None                                 # set off by a divider
    assert footer[0][0] not in [k for k, _ in mt.FORMATTING]              # not a switch: no handler, no state
    assert "fmt_live_note" not in APP_SRC.replace('("fmt_live_note"', "")  # the app gives it no handler
