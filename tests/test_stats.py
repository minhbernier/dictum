import json
from datetime import datetime, timedelta

import pytest

from dictum import stats

NOW = datetime(2026, 11, 20, 18, 0, 0)

PASTE_OLD = ("2026-11-20 17:06:20,786 INFO dictation app=Code gen=4 audio=19.2s wait=0.00s stt=0.51s "
             "clean=0.94s(local) total=1.65s chars=382")
PASTE_NEW = ("2026-11-20 17:10:00,100 INFO dictation app=Messages gen=5 audio=4.0s wait=0.00s stt=0.30s "
             "clean=0.10s(rules) total=0.50s chars=40 words=8 parts=1 passes=3")
LIVE = ("2026-11-20 17:23:45,236 INFO live app=T3 Code (Nightly) gen=8 audio=17.2s passes=41 first_word=2.21s "
        "commit_lag_p50=1.00s pass_p50=0.08s pass_max=0.21s final_pass=0.07s total=0.13s chars=315 diverted=None")
POLISH = ("2026-11-20 17:23:45,832 INFO polish release app=T3 Code (Nightly) gen=8 tier=local llm=0.64s "
          "result=unverifiable edits=2 keys=433 apply=0ms del=8 ins=1 drain_wait=0.00s since_release=0.73s")
PASTE_LANDED = ("2026-11-20 17:12:00,000 INFO dictation app=Slack gen=6 audio=3.0s wait=0.00s stt=0.2s "
                "clean=0.1s(local) total=0.9s chars=30 words=6 landed=0.62s")


def line(ts, app="Code", gen=1, audio=5.0, total=1.0, tier="local"):
    return (f"{ts} INFO dictation app={app} gen={gen} audio={audio}s wait=0.00s stt=0.1s "
            f"clean=0.1s({tier}) total={total}s chars=10")


def test_old_and_new_paste_formats_parse():
    ds = stats.parse_log([PASTE_OLD, PASTE_NEW])
    assert [(d.kind, d.app, d.audio, d.wait, d.tier) for d in ds] == [
        ("paste", "Code", 19.2, 1.65, "local"), ("paste", "Messages", 4.0, 0.5, "rules")]
    assert ds[0].at == datetime(2026, 11, 20, 17, 6, 20, 786000)


def test_app_names_with_spaces_and_parentheses():
    ds = stats.parse_log([line("2026-11-20 10:00:00,000", app="T3 Code (Nightly)")])
    assert ds[0].app == "T3 Code (Nightly)"


def test_landed_is_read_from_paste_lines_only():
    ds = stats.parse_log([PASTE_LANDED, PASTE_NEW, LIVE])
    assert ds[0].landed == 0.62
    assert ds[1].landed is None and ds[2].landed is None    # older build, and live has no paste


def test_live_line_takes_wait_and_tier_from_its_polish_line():
    (d,) = stats.parse_log([LIVE, POLISH])
    assert (d.kind, d.wait, d.tier, d.audio) == ("live", 0.73, "local", 17.2)


def test_live_line_without_polish_uses_its_own_total_and_no_tier():
    (d,) = stats.parse_log([LIVE])
    assert (d.wait, d.tier) == (0.13, None)


def test_polish_more_than_30s_later_does_not_match():
    late = POLISH.replace("17:23:45,832", "17:24:30,000")
    (d,) = stats.parse_log([LIVE, late])
    assert d.wait == 0.13


def test_gen_reuse_after_restart_matches_nearest_following_polish():
    first = LIVE
    again = LIVE.replace("2026-11-20 17:23:45,236", "2026-11-20 19:00:00,000")
    polish2 = POLISH.replace("17:23:45,832", "19:00:00,900").replace("since_release=0.73s", "since_release=2.00s")
    ds = stats.parse_log([first, again, polish2])
    assert [d.wait for d in ds] == [0.13, 2.0]          # the old one keeps its own total
    assert [d.tier for d in ds] == [None, "local"]


def test_malformed_lines_never_crash():
    junk = ["", "garbage", "2026-11-20 17:00:00,000 INFO dictation app=Code gen=x audio=1s",
            "2026-13-45 99:99:99,000 INFO dictation app=A gen=1 audio=1.0s total=1.0s",
            "2026-11-20 17:00:00,000 INFO dictation app=A gen=1 audio=oops total=1.0s",
            "2026-11-20 17:00:00,000 INFO live app=A gen=1 audio=1.0s", "\x00\xff", PASTE_OLD]
    assert len(stats.parse_log(junk)) == 1


def test_history_words_and_torn_lines():
    rows = [json.dumps({"at": 1.0e9, "app": "A", "raw": "one two", "final": "one two three", "audio": ""}),
            json.dumps({"at": 1.0e9, "app": "A", "raw": "just raw", "final": ""}),
            '{"at": 12', "not json", json.dumps({"app": "no at"}), json.dumps([1, 2])]
    assert [h.words for h in stats.parse_history(rows)] == [3, 2]


def test_percentile_nearest_rank():
    v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert stats.percentile(v, 50) == 5.0
    assert stats.percentile(v, 90) == 9.0
    assert stats.percentile(v, 99) == 10.0
    assert stats.percentile([4.2], 50) == 4.2


def many(n, **kw):
    base = NOW - timedelta(hours=2)
    return [stats.Dictation(base + timedelta(minutes=i), "paste", kw.get("app", "Code"),
                            kw.get("audio", 5.0), kw.get("wait", 1.0 + i / 100), kw.get("tier", "local"))
            for i in range(n)]


def test_p99_omitted_under_20_dictations_and_present_at_20():
    assert stats.compute(many(19), [], NOW, 7)["wait"]["p99"] is None
    assert stats.compute(many(20), [], NOW, 7)["wait"]["p99"] == 1.19


def test_window_cutoff():
    old = stats.Dictation(NOW - timedelta(days=8), "paste", "A", 1.0, 1.0, "local")
    inside = stats.Dictation(NOW - timedelta(days=6), "paste", "A", 1.0, 1.0, "local")
    assert stats.compute([old, inside], [], NOW, 7)["dictations"] == 1
    assert stats.compute([old, inside], [], NOW, None)["dictations"] == 2


def test_tier_and_length_breakdowns():
    t = NOW - timedelta(hours=1)
    ds = [stats.Dictation(t, "paste", "A", 3.0, 0.5, "local"), stats.Dictation(t, "paste", "A", 3.0, 0.7, "local"),
          stats.Dictation(t, "paste", "B", 12.0, 2.0, "max"), stats.Dictation(t, "live", "B", 30.0, 5.0, "regex"),
          stats.Dictation(t, "live", "B", 30.0, 6.0, None)]
    s = stats.compute(ds, [], NOW, 7)
    assert s["counts"] == {"paste": 3, "live": 2}
    assert {k: v["count"] for k, v in s["cleaned_by"].items()} == {"local": 2, "max": 1, "regex": 1}
    assert s["cleaned_by"]["local"]["fraction"] == 0.5          # unknown tier is left out of the share
    assert [(b["label"], b["count"], b["p50"]) for b in s["by_length"]] == [
        ("under 10 s", 2, 0.5), ("10-25 s", 1, 2.0), ("25 s+", 2, 5.0)]
    assert s["top_apps"][0] == {"app": "B", "count": 3}
    assert s["wait"]["under_1s"] == 0.4 and s["wait"]["over_2s"] == 0.4


def saved_for(ds, words):
    """History entries as the app writes them: just after each dictation's log line, same app."""
    return [stats.Saved(d.at + timedelta(seconds=0.5), words, d.app) for d in ds]


def test_words_per_minute_and_time_saved_come_from_dictations_in_both_sources():
    # 10 dictations 3 days ago with no history (a password field, an old build), 10 today with history
    today = many(10, audio=6.0, wait=1.0)
    ds = today + [stats.Dictation(NOW - timedelta(days=3, minutes=i), "paste", "A", 60.0, 1.0, "local")
                  for i in range(10)]
    s = stats.compute(ds, saved_for(today, 30), NOW, 7)
    assert s["dictations"] == 20 and s["with_word_count"] == 10
    assert s["words"] == 300 and s["talking_seconds"] == 660.0
    assert s["words_per_minute"] == 300.0                       # 300 words over the 60 s they took
    assert s["history"]["reaches_window_start"] is False
    # 300 words at 40 wpm = 450 s, minus the 60 s talking and 10 s waiting they took
    assert s["time_saved_seconds"] == pytest.approx(380.0)
    text = stats.render(s)
    assert "history only reaches back to Nov 20" in text and "about 6 min" in text


def test_a_deleted_log_does_not_inflate_the_rate():
    """History reaching back further than the log: words without a log line don't count toward
    words per minute, and the report says where the log starts."""
    recent = many(4, audio=30.0, wait=1.0)
    older = [stats.Saved(NOW - timedelta(days=5, minutes=i), 75, "Code") for i in range(20)]
    s = stats.compute(recent, older + saved_for(recent, 75), NOW, 7)
    assert s["words_per_minute"] == pytest.approx(150.0)
    assert s["log"]["reaches_window_start"] is False
    assert "the log only reaches back to Nov 20" in stats.render(s)


def test_time_saved_floored_at_zero():
    ds = many(1, audio=60.0, wait=30.0)
    s = stats.compute(ds, saved_for(ds, 5), NOW, 7)
    assert s["time_saved_seconds"] == 0.0


def test_paste_latency_is_reported_per_app_slowest_first():
    t = NOW - timedelta(hours=1)
    ds = [stats.Dictation(t, "paste", "Slack", 3.0, 0.8, "local", landed=0.6),
          stats.Dictation(t, "paste", "Slack", 3.0, 0.9, "local", landed=0.7),
          stats.Dictation(t, "paste", "Cursor", 3.0, 1.4, "local", landed=1.2),
          stats.Dictation(t, "paste", "Cursor", 3.0, 1.5, "local", landed=1.4),
          stats.Dictation(t, "paste", "Notes", 3.0, 1.0, "local", landed=0.5)]
    s = stats.compute(ds, [], NOW, 7)
    assert s["landed"]["count"] == 5 and s["landed"]["p50"] == 0.7 and s["landed"]["p90"] == 1.4
    assert s["landed"]["apps"] == [{"app": "Cursor", "count": 2, "p50": 1.2},
                                   {"app": "Slack", "count": 2, "p50": 0.6}]   # one sample is not a rate
    assert ("Text lands   p50 0.7 s \u00b7 p90 1.4 s \u00b7 slowest Cursor 1.2 s (2) \u00b7 "
            "Slack 0.6 s (2)") in stats.render(s)


def test_render_plain_output():
    ds = many(25, audio=8.0, wait=0.8)
    hist = [stats.Saved(NOW - timedelta(days=7) + timedelta(seconds=10), 0, "Notes"), *saved_for(ds, 20)]
    text = stats.render(stats.compute(ds, hist, NOW, 7))
    assert text.splitlines()[0] == "Last 7 days (Nov 13 – Nov 20)"
    for want in ("Dictations   25  (paste 25, live 0)", "Words        500  · 150 a minute while talking",
                 "p50", "p99", "Cleaned by   this Mac 100%", "Top apps     Code 25"):
        assert want in text
    assert "history only" not in text


def test_json_shape():
    ds = many(20)
    out = json.loads(stats.report("/nope/log", "/nope/hist", NOW, 7, as_json=True))
    assert out == {"days": 7, "typing_wpm": 40.0, "dictations": 0}
    s = json.loads(json.dumps(stats.compute(ds, [stats.Saved(NOW - timedelta(hours=3), 9)] * 20, NOW, 7)))
    assert set(s) >= {"days", "typing_wpm", "dictations", "window", "counts", "wait", "by_length",
                      "cleaned_by", "top_apps", "history", "span", "words", "talking_seconds",
                      "words_per_minute", "time_saved_seconds"}
    assert s["window"] == {"start": "2026-11-13", "end": "2026-11-20"}
    assert set(s["wait"]) == {"p50", "p90", "p99", "under_1s", "over_2s"}


def test_empty_and_missing_files(tmp_path):
    assert stats.report(tmp_path / "no.log", tmp_path / "no.jsonl", NOW, 7) == "No dictations in the last 7 days."
    (tmp_path / "e.log").write_text("")
    assert "No dictations found." == stats.report(tmp_path / "e.log", tmp_path / "no.jsonl", NOW, None)


def test_report_end_to_end_with_files(tmp_path):
    log, hist = tmp_path / "d.log", tmp_path / "history.jsonl"
    log.write_text(f"{PASTE_OLD}\n{LIVE}\n{POLISH}\njunk" + "\n")
    hist.write_text(json.dumps({"at": datetime(2026, 11, 20, 17, 0).timestamp(), "app": "Code",
                                "raw": "a b", "final": "a b c d", "audio": ""}) + "\n{torn")
    text = stats.report(log, hist, NOW, 7)
    assert "Dictations   2  (paste 1, live 1)" in text
    assert "Words        4" in text
    assert "this Mac 100%" in text
    assert "a b c" not in text                       # dictated text is never printed



def test_history_coverage_is_judged_from_the_whole_history(tmp_path):
    """History reaching back before the window must not print the 'only reaches back' note, and
    the first dictation in the span keeps its talking time though its history entry came later."""
    from datetime import datetime, timedelta

    from dictum import stats

    now = datetime(2026, 11, 20, 18, 0, 0)
    log = [f"{(now - timedelta(days=d)):%Y-%m-%d %H:%M:%S},000 INFO dictation app=Code gen=1 audio=10.0s "
           f"wait=0.00s stt=0.10s clean=0.30s(local) total=0.50s chars=100" for d in (10, 2, 1)]
    hist = [json.dumps({"at": (now - timedelta(days=d)).timestamp() + 0.002, "app": "Code", "raw": "x",
                        "final": " ".join(["word"] * 25), "audio": ""}) for d in (10, 2, 1)]
    s = stats.compute(stats.parse_log(log), stats.parse_history(hist), now, 7)
    assert s["history"]["reaches_window_start"] is True
    assert s["words"] == 50 and s["talking_seconds"] == 20.0
    assert "only reaches back" not in stats.render(s)
    short = stats.compute(stats.parse_log(log), stats.parse_history(hist[1:]), now, None)
    assert short["history"]["reaches_window_start"] is False      # --all, and history starts after the log
    assert "only reaches back" in stats.render(short)


def test_one_day_reads_naturally():
    s = stats.compute(many(3), [], NOW, 1)
    assert stats.render(s).startswith("Last day (")
    assert stats.render(stats.compute([], [], NOW, 1)) == "No dictations in the last day."


def test_days_must_be_sensible():
    import argparse

    from dictum.__main__ import _days

    assert _days("7") == 7
    for bad in ("0", "-3", "800000"):
        with pytest.raises(argparse.ArgumentTypeError):
            _days(bad)


def test_the_log_note_shows_without_any_history():
    ds = [stats.Dictation(NOW - timedelta(days=2) + timedelta(minutes=i), "paste", "Code", 5.0, 1.0, "local")
          for i in range(3)]
    text = stats.render(stats.compute(ds, [], NOW, 7))
    assert "the log only reaches back to Nov 18" in text


# ---- edit checks, streak, menu digest

from datetime import date  # noqa: E402

EDIT = "2026-11-20 17:30:00,000 INFO edit check app=Code gen=3 words=12 changed=2 seen=30s"


def edit(ts, changed=0, seen=30, app="Code", words=10):
    return f"{ts} INFO edit check app={app} gen=1 words={words} changed={changed} seen={seen}s"


def test_edit_check_lines_parse_and_never_become_dictations():
    (c,) = stats.parse_edit_checks([EDIT, "garbage", "2026-11-20 17:30:00 INFO edit check app=X gen=1 words=a"])
    assert (c.app, c.words, c.changed, c.seen) == ("Code", 12, 2, 30.0)
    assert stats.parse_log([EDIT]) == []


def test_edit_rate_counts_only_checks_watched_long_enough():
    ds = stats.parse_log([line(f"2026-11-20 1{i}:00:00,000") for i in range(5)])
    checks = stats.parse_edit_checks([edit("2026-11-20 10:00:00", 0), edit("2026-11-20 11:00:00", 3),
                                      edit("2026-11-20 12:00:00", 0, seen=2),     # left too fast: not counted
                                      edit("2026-11-01 12:00:00", 5)])            # outside the window
    r = stats.compute(ds, [], NOW, 7, edit_checks=checks)["edit_rate"]
    assert (r["checked"], r["edited"], r["rate"], r["coverage"]) == (2, 1, 0.5, 2 / 5)
    assert "Edited after 50% of 2 checked dictations (measured for 40% of your dictations" in stats.render(
        stats.compute(ds, [], NOW, 7, edit_checks=checks))


def test_no_edit_checks_says_not_measured_and_json_has_no_rate():
    ds = stats.parse_log([line("2026-11-20 10:00:00,000")])
    s = stats.compute(ds, [], NOW, 7)
    assert "edit_rate" not in s and "Edited after not measured yet" in stats.render(s)


def test_streak_runs():
    d = date(2026, 11, 20)
    day = timedelta(days=1)
    assert stats.streak(set(), d) == (0, 0)
    assert stats.streak({d}, d) == (1, 1)
    assert stats.streak({d, d - day, d - 2 * day}, d) == (3, 3)
    assert stats.streak({d, d - 2 * day, d - 3 * day}, d) == (1, 2)             # a gap yesterday
    assert stats.streak({d - day, d - 2 * day}, d) == (2, 2)                    # not broken before today's first
    assert stats.streak({d - 2 * day}, d) == (0, 1)                             # two days ago: broken
    assert stats.streak({d, d - day, d - 5 * day, d - 6 * day, d - 7 * day, d - 8 * day}, d) == (2, 4)
    assert stats.streak({date(2026, 12, 31), date(2027, 1, 1), date(2027, 1, 2)}, date(2027, 1, 2)) == (3, 3)
    assert stats.streak({date(2028, 2, 28), date(2028, 2, 29), date(2028, 3, 1)}, date(2028, 3, 1)) == (3, 3)


def test_compute_streak_uses_every_day_not_the_window_and_ignores_the_future():
    ds = [stats.Dictation(NOW - timedelta(days=i), "paste", "Code", 1, 1, None) for i in range(1, 400)]
    ds.append(stats.Dictation(NOW + timedelta(days=1), "paste", "Code", 1, 1, None))   # clock skew
    s = stats.compute(ds, [], NOW, 7)
    assert s["streak"] == {"current": 399, "longest": 399}
    assert "Streak       399 days in a row (longest 399)" in stats.render(s)
    old = stats.compute(ds[:3], [], NOW + timedelta(days=30), 90)
    assert old["streak"] == {"current": 0, "longest": 3} and "Streak" in stats.render(old)


def test_render_omits_a_dull_streak():
    ds = stats.parse_log([line("2026-11-10 10:00:00,000")])
    s = stats.compute(ds, [], NOW, 30)
    assert s["streak"] == {"current": 0, "longest": 1} and "Streak" not in stats.render(s)


def test_chunked_parsing_matches_whole_parsing_even_when_a_pair_is_split():
    lines = [PASTE_OLD, PASTE_NEW, LIVE, POLISH, line("2026-11-20 17:30:00,000")]
    whole = stats.parse_log(lines)
    p = stats.LogParser()
    for ln in lines:
        p.feed([ln])
    assert p.dictations == whole
    assert [d.chars for d in whole[:2]] == [382, 40] and whole[1].words == 8 and whole[0].words is None


def log_line(day, words=10, audio=5.0, wait=1.0, app="Code", new=True):
    tail = f" words={words}" if new else ""
    return (f"{day:%Y-%m-%d %H:%M:%S},000 INFO dictation app={app} gen=1 audio={audio}s wait=0.00s stt=0.1s "
            f"clean=0.1s(local) total={wait}s chars={words * 6}{tail}\n")


def write(path, *lines):
    with open(path, "ab") as f:
        for ln in lines:
            f.write(ln if isinstance(ln, bytes) else ln.encode())


def test_digest_line_for_a_week_of_dictations(tmp_path):
    path = tmp_path / "dictum.log"
    for i in range(5):
        write(path, log_line(NOW - timedelta(days=i, hours=1), words=2001))
    write(path, log_line(NOW - timedelta(days=20), words=99999))                 # outside the 7 days
    d = stats.LogDigest()
    line = d.refresh(path, NOW)
    assert line.startswith("Past 7 days: 10,005 words") and "saved" in line and "5-day streak" in line
    assert line == d.line


def test_digest_estimates_old_lines_and_says_so(tmp_path):
    path = tmp_path / "dictum.log"
    write(path, log_line(NOW - timedelta(hours=1), words=1000, new=False))        # chars only: 6000 / 5.9
    assert stats.LogDigest().refresh(path, NOW).startswith("Past 7 days: about 1,000 words")


def test_digest_empty_missing_and_unreadable_logs_never_raise(tmp_path):
    d = stats.LogDigest()
    assert d.refresh(tmp_path / "nope.log", NOW) == "Past 7 days: no dictations yet"
    d = stats.LogDigest()
    assert d.refresh(tmp_path, NOW) == ""                                         # a folder: unreadable, no line
    path = tmp_path / "x.log"
    write(path, b"\xff\xfe not utf8 \x00\n", b"Traceback (most recent call last):\n")
    assert stats.LogDigest().refresh(path, NOW) == "Past 7 days: no dictations yet"


def test_digest_reads_only_what_was_appended_and_waits_for_a_whole_line(tmp_path):
    path = tmp_path / "dictum.log"
    write(path, log_line(NOW - timedelta(hours=3), words=100))
    d = stats.LogDigest()
    d.refresh(path, NOW)
    first = d._pos
    assert first == path.stat().st_size
    full = log_line(NOW - timedelta(hours=1), words=100)
    write(path, full[:30])                                                         # torn: not consumed
    d.refresh(path, NOW)
    assert d._pos == first and d.line.startswith("Past 7 days: 100 words")
    write(path, full[30:])
    d.refresh(path, NOW)
    assert d._pos == path.stat().st_size and d.line.startswith("Past 7 days: 200 words")


def test_digest_starts_over_when_the_log_shrinks_and_drops_old_days(tmp_path):
    path = tmp_path / "dictum.log"
    write(path, log_line(NOW - timedelta(days=100), words=50), log_line(NOW - timedelta(days=61), words=50),
          log_line(NOW - timedelta(days=1), words=500))
    d = stats.LogDigest()
    d.refresh(path, NOW)
    assert len(d._parser.dictations) == 1
    path.write_bytes(log_line(NOW - timedelta(hours=1), words=7).encode())
    assert d.refresh(path, NOW).startswith("Past 7 days: 7 words")
    # a dictation kept in memory is dropped once it is older than the horizon
    later = NOW + timedelta(days=70)
    write(path, log_line(later, words=3))
    d.refresh(path, later)
    assert len(d._parser.dictations) == 1


def test_digest_joins_a_live_line_and_its_polish_line_across_refreshes(tmp_path):
    path = tmp_path / "dictum.log"
    live = ("2026-11-20 17:23:45,236 INFO live app=Code gen=8 audio=17.2s passes=41 first_word=2.21s "
            "commit_lag_p50=1.00s pass_p50=0.08s pass_max=0.21s final_pass=0.07s total=0.13s chars=315 "
            "words=50 diverted=None\n")
    pol = ("2026-11-20 17:23:45,832 INFO polish release app=Code gen=8 tier=local llm=0.64s result=ok edits=2 "
           "keys=433 apply=0ms del=8 ins=1 drain_wait=0.00s since_release=0.73s\n")
    write(path, live)
    d = stats.LogDigest()
    d.refresh(path, NOW)
    write(path, pol)
    d.refresh(path, NOW)
    (x,) = d._parser.dictations
    assert (x.kind, x.wait, x.tier, x.words) == ("live", 0.73, "local", 50)


def test_digest_time_saved_is_never_negative(tmp_path):
    path = tmp_path / "dictum.log"
    write(path, log_line(NOW - timedelta(hours=1), words=3, audio=60.0, wait=30.0))
    assert "saved" not in stats.LogDigest().refresh(path, NOW)


def test_digest_is_fast_on_a_big_log_and_incremental_after(tmp_path):
    import time

    path = tmp_path / "dictum.log"
    base = NOW - timedelta(days=3)
    with open(path, "wb") as f:
        for i in range(200_000):
            f.write(log_line(base + timedelta(seconds=i // 10), words=5).encode())
            if i % 3 == 0:
                f.write(b"2026-11-20 10:00:00,000 DEBUG something else entirely\n")
    d = stats.LogDigest()
    t0 = time.monotonic()
    d.refresh(path, NOW)
    assert time.monotonic() - t0 < 20
    write(path, log_line(NOW - timedelta(minutes=1)))
    t0 = time.monotonic()
    d._update(path, NOW)                     # the I/O cost is what this claim is about
    assert time.monotonic() - t0 < 0.5
    d.refresh(path, NOW)


def test_digest_skips_an_absurdly_long_line(tmp_path):
    path = tmp_path / "dictum.log"
    write(path, b"x" * 200_000 + b"\n", log_line(NOW - timedelta(hours=1), words=9))
    assert stats.LogDigest().refresh(path, NOW).startswith("Past 7 days: 9 words")
