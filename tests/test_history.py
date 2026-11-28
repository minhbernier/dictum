import pytest
import numpy as np

from dictum.history import History


def make(tmp_path, **kw):
    now = [1000.0]

    def clock():
        now[0] += 1
        return now[0]

    return History(tmp_path / "h", clock=clock, **kw)


def test_add_and_recent_newest_first_and_private_files(tmp_path):
    h = make(tmp_path)
    h.add("Code", "raw one", "Final one.")
    h.add("Slack", "raw two", "Final two.")
    assert [e.final for e in h.recent()] == ["Final two.", "Final one."]
    assert h.recent(1)[0].app == "Slack" and h.version == 2
    assert (tmp_path / "h").stat().st_mode & 0o777 == 0o700
    assert (tmp_path / "h/history.jsonl").stat().st_mode & 0o777 == 0o600


def test_empty_is_skipped_and_a_torn_line_loses_nothing_else(tmp_path):
    h = make(tmp_path)
    h.add("Code", "  ", "")
    assert h.recent() == [] and h.version == 0
    h.add("Code", "good", "good")
    with open(tmp_path / "h/history.jsonl", "a") as f:
        f.write('{"at": 1, "app"\n')
    assert [e.raw for e in h.recent()] == ["good"]


def test_audio_round_trips_and_only_the_newest_are_kept(tmp_path):
    h = make(tmp_path, keep_audio=2)
    audio = np.array([0.0, 0.5, -0.5], dtype=np.float32)
    for i in range(3):
        h.add("Code", f"r{i}", f"f{i}", audio)
    assert len(list((tmp_path / "h").glob("*.wav"))) == 2
    newest, _, oldest = h.recent(3)
    assert np.allclose(h.load_audio(newest), audio, atol=1e-3)
    assert h.load_audio(oldest) is None                # its recording was pruned


def test_no_audio_when_turned_off_and_trim_keeps_recent_entries(tmp_path):
    h = make(tmp_path, keep_audio=0, keep_entries=2)
    for i in range(6):
        h.add("Code", f"r{i}", f"f{i}", np.zeros(4, dtype=np.float32))
    assert not list((tmp_path / "h").glob("*.wav"))
    assert h.recent(1)[0].final == "f5" and len(h.recent(100)) <= 4


# ---- dictum history

import json  # noqa: E402
import time  # noqa: E402

from dictum import history as hist  # noqa: E402


def entries():
    now = 1_800_000_000.0
    return [hist.Entry(now - 10, "Code", "raw one", "Final one"),
            hist.Entry(now - 86400 * 2, "T3 Code (Nightly)", "raw two", "Final two\nsecond line"),
            hist.Entry(now - 86400 * 10, "Slack", "only raw", "")], now


def test_search_filters_and_keeps_newest_first():
    es, now = entries()
    assert [e.raw for e in hist.search(es)] == ["raw one", "raw two", "only raw"]
    assert [e.raw for e in hist.search(es, text="FINAL")] == ["raw one", "raw two"]
    assert [e.raw for e in hist.search(es, text="raw one")] == []                  # shown text is the final
    assert [e.raw for e in hist.search(es, text="raw one", raw=True)] == ["raw one"]
    assert [e.raw for e in hist.search(es, text="only")] == ["only raw"]           # no final: raw is shown
    assert [e.app for e in hist.search(es, app="code")] == ["Code"]                # equality, not substring
    assert [e.app for e in hist.search(es, app="t3 code (nightly)")] == ["T3 Code (Nightly)"]
    assert [e.raw for e in hist.search(es, since=now - 86400 * 3)] == ["raw one", "raw two"]
    assert [e.raw for e in hist.search(es, limit=1)] == ["raw one"]
    assert hist.search(es, text="final", app="Slack") == [] and hist.search([]) == []


def test_render_indents_keeps_newlines_and_strips_control_characters():
    es, _ = entries()
    out = hist.render(es[:2])
    assert out.count("\n\n") == 1 and "  Final two\n  second line" in out
    assert out.splitlines()[0].endswith("  Code")
    evil = [hist.Entry(0.0, "App\x1b[31m", "r", "a\x1b[2Jb\x07c\rd")]
    shown = hist.render(evil)
    assert "\x1b" not in shown and "\x07" not in shown and "\r" not in shown
    assert hist.render(es, raw=True).count("raw") == 3


def run_cli(monkeypatch, tmp_path, argv, rows=None):
    import sys

    from dictum import __main__ as cli

    monkeypatch.setattr(hist, "HISTORY_DIR", tmp_path / "h")
    if rows is not None:
        (tmp_path / "h").mkdir(exist_ok=True)
        (tmp_path / "h" / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + "{torn")
    monkeypatch.setattr(sys, "argv", ["dictum", "history", *argv])
    cli.main()


ROWS = [{"at": time.time() - 5, "app": "Code", "raw": "hello world", "final": "Hello, world.", "audio": ""},
        {"at": time.time() - 3 * 86400, "app": "Slack", "raw": "other thing", "final": "Other thing.", "audio": ""}]


def test_cli_prints_matches_to_stdout_and_logs_nothing(monkeypatch, tmp_path, capsys, caplog):
    caplog.set_level("DEBUG")
    run_cli(monkeypatch, tmp_path, ["--search", "hello"], ROWS)
    out = capsys.readouterr()
    assert "Hello, world." in out.out and "Other" not in out.out and out.err == ""
    run_cli(monkeypatch, tmp_path, ["--app", "Slack", "--raw"])
    assert "other thing" in capsys.readouterr().out
    run_cli(monkeypatch, tmp_path, ["--days", "1"])
    assert "Other" not in capsys.readouterr().out
    assert "hello" not in caplog.text.lower() and "Hello" not in caplog.text
    assert not [f for f in (tmp_path / "h").iterdir() if f.name != "history.jsonl"]     # wrote nothing


def test_cli_no_match_and_no_history_exit_cleanly_on_stderr(monkeypatch, tmp_path, capsys):
    run_cli(monkeypatch, tmp_path, ["--search", "zzz"], ROWS)
    out = capsys.readouterr()
    assert out.out == "" and "No matching dictations." in out.err
    run_cli(monkeypatch, tmp_path, ["--app", "Nope"])
    assert "Apps in your history: Code, Slack" in capsys.readouterr().err
    monkeypatch.setattr(hist, "HISTORY_DIR", tmp_path / "missing")
    import sys

    from dictum import __main__ as cli
    monkeypatch.setattr(sys, "argv", ["dictum", "history"])
    cli.main()
    assert "No saved dictations" in capsys.readouterr().err
    assert not (tmp_path / "missing").exists()                                     # reading creates nothing


def test_cli_rejects_bad_arguments(monkeypatch, tmp_path):
    for argv in (["--limit", "0"], ["--days", "0"], ["--search", ""], ["--limit", "10001"]):
        with pytest.raises(SystemExit) as e:
            run_cli(monkeypatch, tmp_path, argv, ROWS)
        assert e.value.code == 2


def test_app_filter_survives_a_null_app_and_the_app_list_is_cleaned(monkeypatch, tmp_path, capsys):
    es = [hist.Entry(1.0, None, "r", "f"), hist.Entry(2.0, "Code", "r", "f")]
    assert [e.app for e in hist.search(es, app="code")] == ["Code"]
    rows = [{"at": time.time(), "app": None, "raw": "r", "final": "f", "audio": ""},
            {"at": time.time(), "app": "Evil\x1b]52;c;ZWNobw==\x07App", "raw": "r", "final": "f", "audio": ""}]
    run_cli(monkeypatch, tmp_path, ["--app", "Nope"], rows)
    err = capsys.readouterr().err
    assert "\x1b" not in err and "\x07" not in err and "Apps in your history: Evil" in err


# ---- turning history off must not leave the old dictations and recordings behind ----

def _filled(tmp_path, n=3):
    h = make(tmp_path, keep_audio=5)
    audio = np.array([0.0, 0.5, -0.5], dtype=np.float32)
    for i in range(n):
        h.add("Code", f"raw {i}", f"Final {i}.", audio)
    return h


def test_clear_deletes_the_rows_and_every_recording_but_not_other_files(tmp_path):
    from dictum import history as hist

    h = _filled(tmp_path)
    (tmp_path / "h/spool").mkdir()
    (tmp_path / "h/spool/rec-1-2.pcm").write_bytes(b"x")
    assert hist.clear(tmp_path / "h") == 4          # 3 recordings and the rows file
    assert h.recent() == []
    assert not list((tmp_path / "h").glob("*.wav")) and not (tmp_path / "h/history.jsonl").exists()
    assert (tmp_path / "h/spool/rec-1-2.pcm").exists()
    assert hist.clear(tmp_path / "h") == 0          # nothing left: a no-op, no error
    assert hist.clear(tmp_path / "never-made") == 0


def test_keep_audio_zero_or_lower_deletes_old_recordings_at_once(tmp_path):
    from dictum import history as hist

    _filled(tmp_path, 4)
    assert hist.trim_audio(2, tmp_path / "h") == 2
    assert len(list((tmp_path / "h").glob("*.wav"))) == 2
    assert hist.trim_audio(0, tmp_path / "h") == 2
    assert not list((tmp_path / "h").glob("*.wav"))
    assert len(make(tmp_path).recent()) == 4        # the rows stay; their recordings are just gone


def test_turning_history_off_in_the_window_deletes_what_was_saved(tmp_path):
    from dictum import appdata, history as hist

    _filled(tmp_path / "x")
    (hist.HISTORY_DIR).mkdir(parents=True, exist_ok=True)
    h = hist.History(keep_audio=3)
    h.add("Code", "my secret project codename", "My secret project codename.", np.zeros(8, dtype=np.float32))
    assert (hist.HISTORY_DIR / "history.jsonl").exists()
    appdata.set_setting("history", "false")
    assert not (hist.HISTORY_DIR / "history.jsonl").exists()
    assert not list(hist.HISTORY_DIR.glob("*.wav"))


def test_turning_history_on_or_changing_another_setting_deletes_nothing(tmp_path):
    from dictum import appdata, history as hist

    h = hist.History(keep_audio=3)
    h.add("Code", "keep me", "Keep me.", np.zeros(8, dtype=np.float32))
    appdata.set_setting("history", "true")
    appdata.set_setting("sounds", "false")
    assert (hist.HISTORY_DIR / "history.jsonl").exists() and list(hist.HISTORY_DIR.glob("*.wav"))


def test_the_launch_cleanup_with_history_off_deletes_old_history_and_with_it_on_trims_audio(tmp_path):
    from types import SimpleNamespace

    from dictum import history as hist
    from dictum.app import DictumApp

    h = hist.History(keep_audio=5)
    for i in range(4):
        h.add("Code", f"raw {i}", f"Final {i}.", np.zeros(8, dtype=np.float32))
    DictumApp._history_housekeeping(SimpleNamespace(config=SimpleNamespace(history_enabled=True, history_keep_audio=1)))
    assert len(list(hist.HISTORY_DIR.glob("*.wav"))) == 1 and (hist.HISTORY_DIR / "history.jsonl").exists()
    DictumApp._history_housekeeping(SimpleNamespace(config=SimpleNamespace(history_enabled=False, history_keep_audio=1)))
    assert not list(hist.HISTORY_DIR.glob("*.wav")) and not (hist.HISTORY_DIR / "history.jsonl").exists()


def test_dictum_history_clear_deletes_everything_saved(tmp_path, monkeypatch, capsys):
    from dictum import __main__ as cli, history as hist

    h = hist.History(keep_audio=3)
    h.add("Code", "x y", "X y.", np.zeros(8, dtype=np.float32))
    monkeypatch.setattr("sys.argv", ["dictum", "history", "--clear"])
    cli.main()
    assert "Deleted" in capsys.readouterr().out
    assert not (hist.HISTORY_DIR / "history.jsonl").exists() and not list(hist.HISTORY_DIR.glob("*.wav"))
