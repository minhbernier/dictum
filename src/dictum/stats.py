"""`dictum stats`: how fast and how much, read from the app log and the dictation history.

Nothing here runs in the app and nothing is written. The log gives timings (what the user feels
after letting go of the key); the history gives the words. Not every logged dictation is in the
history (password fields, empty live dictations, old builds), and the history keeps only the newest
few hundred, so words per minute and time saved come from dictations found in both: each history
entry is paired with its own log line.

The functions are pure (lines or entries in, numbers out, `now` passed in) so tests need no real
files. `report` is the one thin entry point that reads the two files. The dictated text itself is
only ever counted, never printed.
"""
from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path

LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:,\d+)?) INFO (dictation|live|polish release|edit check) (.*)$")
APP_GEN = re.compile(r"app=(.+?) gen=(\d+)(.*)$")
POLISH_MATCH_S = 30.0       # a polish line belongs to a live line only if it follows within this long

TIER_LABELS = {"local": "this Mac", "max": "Claude", "claude": "Claude API",
               "rules": "no model needed", "regex": "no model available",
               "raw": "pasted as heard"}
BUCKETS = (("under 10 s", 0.0, 10.0), ("10-25 s", 10.0, 25.0), ("25 s+", 25.0, math.inf))


@dataclass(frozen=True)
class Dictation:
    at: datetime
    kind: str               # "paste" or "live"
    app: str
    audio: float            # seconds of speech
    wait: float             # seconds from key release to text on screen
    tier: str | None        # how it was cleaned, when the log says
    chars: int | None = None    # counts the log line carries (newer builds); never the text
    words: int | None = None
    landed: float | None = None # paste only: release → the app actually read the text (newer builds)


@dataclass(frozen=True)
class EditCheck:
    at: datetime
    app: str
    words: int              # words dictated
    changed: int            # of them changed by hand afterwards (a lower bound)
    seen: float             # seconds the field was watched


@dataclass(frozen=True)
class Saved:
    at: datetime
    words: int
    app: str = ""


def _num(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def _stamp(text: str) -> datetime | None:
    try:
        return datetime.strptime(text.replace(",", "."), "%Y-%m-%d %H:%M:%S.%f" if "," in text
                                 else "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


class LogParser:
    """Dictations from log lines, fed in chunks. It keeps the live lines still waiting for their
    polish line, so a pair split across two chunks (the menu digest reads only what was appended)
    still joins up."""

    def __init__(self) -> None:
        self.dictations: list[Dictation] = []
        self._waiting: dict[tuple[str, int], int] = {}      # (app, gen) -> index of the live line

    def drop_before(self, cutoff: datetime) -> None:
        """Forget dictations older than `cutoff` (the log is never rotated, so it grows for ever)."""
        n = 0
        while n < len(self.dictations) and self.dictations[n].at < cutoff:
            n += 1
        if n:
            del self.dictations[:n]
            self._waiting = {k: i - n for k, i in self._waiting.items() if i >= n}

    def feed(self, lines) -> LogParser:
        out, waiting = self.dictations, self._waiting
        for raw in lines:
            try:
                m = LINE.match(raw.rstrip("\n"))
                if not m:
                    continue
                at, kind, body = _stamp(m.group(1)), m.group(2), m.group(3)
                ag = APP_GEN.search(body)
                if at is None or ag is None:
                    continue
                app, gen, rest = ag.group(1), int(ag.group(2)), ag.group(3)
                if kind == "edit check":
                    continue                            # parse_edit_checks reads these
                if kind == "polish release":
                    i = waiting.pop((app, gen), None)
                    since = _num(r"\bsince_release=([\d.]+)s", rest)
                    tier = re.search(r"\btier=(\w+)", rest)
                    if i is not None and since is not None and 0 <= (at - out[i].at).total_seconds() <= POLISH_MATCH_S:
                        out[i] = replace(out[i], wait=since, tier=tier.group(1) if tier else None)
                    continue
                audio, total = _num(r"\baudio=([\d.]+)s", rest), _num(r"\btotal=([\d.]+)s", rest)
                if audio is None or total is None:
                    continue
                chars, words = _num(r"\bchars=(\d+)", rest), _num(r"\bwords=(\d+)", rest)
                counts = {"chars": None if chars is None else int(chars), "words": None if words is None else int(words)}
                if kind == "dictation":
                    t = re.search(r"\bclean=[\d.]+s\((\w+)\)", rest)
                    out.append(Dictation(at, "paste", app, audio, total, t.group(1) if t else None,
                                         landed=_num(r"\blanded=([\d.]+)s", rest), **counts))
                else:
                    waiting[(app, gen)] = len(out)
                    out.append(Dictation(at, "live", app, audio, total, None, **counts))
            except (ValueError, IndexError, AttributeError):
                continue                                # a malformed line never stops the report
        return self


def parse_log(lines) -> list[Dictation]:
    """Dictations from log lines, oldest first. A live line has no tier and its own `total` is only
    the tail of the work, so it takes the wait and tier from the polish release line that follows
    for the same app and gen. gen restarts at 1 when the app restarts, so a later live line with the
    same key replaces the earlier one still waiting, and a polish line only matches the nearest one."""
    return LogParser().feed(lines).dictations


def parse_edit_checks(lines) -> list[EditCheck]:
    """The `edit check` lines: how many dictated words were changed by hand after the paste."""
    out: list[EditCheck] = []
    for raw in lines:
        try:
            m = LINE.match(raw.rstrip("\n"))
            if not m or m.group(2) != "edit check":
                continue
            at, ag = _stamp(m.group(1)), APP_GEN.search(m.group(3))
            if at is None or ag is None:
                continue
            rest = ag.group(3)
            words, changed, seen = (_num(r"\bwords=(\d+)", rest), _num(r"\bchanged=(\d+)", rest),
                                    _num(r"\bseen=([\d.]+)s", rest))
            if words is None or changed is None or seen is None:
                continue
            out.append(EditCheck(at, ag.group(1), int(words), int(changed), seen))
        except (ValueError, IndexError, AttributeError):
            continue
    return out


def streak(days: set[date], today: date) -> tuple[int, int]:
    """(current, longest) run of consecutive days. The current run counts back from today, or from
    yesterday when today has no dictation yet, so it isn't shown as broken before the first one."""
    if not days:
        return 0, 0
    day = today if today in days else today - timedelta(days=1)
    current = 0
    while day in days:
        current += 1
        day -= timedelta(days=1)
    longest = run = 0
    prev = None
    for d in sorted(days):
        run = run + 1 if prev is not None and d - prev == timedelta(days=1) else 1
        longest = max(longest, run)
        prev = d
    return current, longest


def parse_history(lines) -> list[Saved]:
    """(time, word count) per saved dictation. Torn or odd lines are skipped."""
    out: list[Saved] = []
    for raw in lines:
        try:
            row = json.loads(raw)
            if row.get("kind"):
                continue      # a restyle of a dictation already counted
            text = row.get("final") or row.get("raw") or ""
            out.append(Saved(datetime.fromtimestamp(float(row["at"])), len(str(text).split()),
                             str(row.get("app") or "")))
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError):
            continue
    return out


HISTORY_LAG_S = 30.0   # how long after its log line a dictation's history entry may be written


def percentile(sorted_values: list[float], p: float) -> float:
    """Nearest-rank: the smallest value with at least p percent of the values at or below it."""
    return sorted_values[max(math.ceil(p / 100 * len(sorted_values)), 1) - 1]


def pair(dictations: list[Dictation], saved: list[Saved]) -> list[tuple[Dictation, Saved]]:
    """Each history entry with its own log line: the latest unpaired dictation of the same app
    logged up to HISTORY_LAG_S before it (or a moment after: live mode can save first)."""
    by_app: dict[str, list[Dictation]] = {}
    for d in sorted(dictations, key=lambda d: d.at):
        by_app.setdefault(d.app, []).append(d)
    used: set[int] = set()
    out = []
    for h in sorted(saved, key=lambda h: h.at):
        for d in reversed(by_app.get(h.app, [])):
            gap = (h.at - d.at).total_seconds()
            if gap > HISTORY_LAG_S:
                break
            if gap >= -2.0 and id(d) not in used:
                used.add(id(d))
                out.append((d, h))
                break
    return out


MIN_SEEN_S = 4.0   # an edit check counts as "not edited" only if the field was watched this long


def compute(dictations: list[Dictation], history: list[Saved], now: datetime, days: int | None,
            typing_wpm: float = 40.0, edit_checks=()) -> dict:
    """Every number the report shows. `days=None` means no window."""
    start = None if days is None else now - timedelta(days=days)
    ds = [d for d in dictations if d.at <= now and (start is None or d.at >= start)]
    hist = [h for h in history if h.at <= now and (start is None or h.at >= start)]
    res: dict = {"days": days, "typing_wpm": typing_wpm, "dictations": len(ds)}
    # The streak looks at every day on record, not only the window.
    active = {d.at.date() for d in dictations if d.at <= now} | {h.at.date() for h in history if h.at <= now}
    if active:
        cur, longest = streak(active, now.date())
        res["streak"] = {"current": cur, "longest": longest}
    if not ds and not hist:
        return res
    checks = [c for c in edit_checks if c.at <= now and (start is None or c.at >= start) and c.seen >= MIN_SEEN_S]
    if checks:
        edited = sum(c.changed > 0 for c in checks)
        res["edit_rate"] = {"checked": len(checks), "edited": edited, "rate": edited / len(checks),
                            "coverage": min(len(checks) / len(ds), 1.0) if ds else None}
    first = min([d.at for d in ds] + [h.at for h in hist])
    res["window"] = {"start": (start or first).date().isoformat(), "end": now.date().isoformat()}
    res["counts"] = {"paste": sum(d.kind == "paste" for d in ds), "live": sum(d.kind == "live" for d in ds)}

    waits = sorted(d.wait for d in ds)
    if waits:
        n = len(waits)
        res["wait"] = {"p50": percentile(waits, 50), "p90": percentile(waits, 90),
                       "p99": percentile(waits, 99) if n >= 20 else None,
                       "under_1s": sum(w < 1.0 for w in waits) / n, "over_2s": sum(w > 2.0 for w in waits) / n}
        res["by_length"] = []
        for label, lo, hi in BUCKETS:
            ws = sorted(d.wait for d in ds if lo <= d.audio < hi)
            res["by_length"].append({"label": label, "count": len(ws), "p50": percentile(ws, 50) if ws else None})
        tiers = Counter(d.tier for d in ds if d.tier in TIER_LABELS)
        total = sum(tiers.values())
        res["cleaned_by"] = {t: {"count": tiers[t], "fraction": tiers[t] / total} for t in TIER_LABELS if tiers[t]}
        res["top_apps"] = [{"app": a, "count": c} for a, c in Counter(d.app for d in ds).most_common(3)]
        landed = sorted(d.landed for d in ds if d.landed is not None)
        if landed:
            per_app: dict[str, list[float]] = {}
            for d in ds:
                if d.landed is not None:
                    per_app.setdefault(d.app, []).append(d.landed)
            slowest = sorted(((a, sorted(v)) for a, v in per_app.items() if len(v) >= 2),
                             key=lambda av: -percentile(av[1], 50))[:5]
            res["landed"] = {"count": len(landed), "p50": percentile(landed, 50), "p90": percentile(landed, 90),
                             "apps": [{"app": a, "count": len(v), "p50": percentile(v, 50)} for a, v in slowest]}

    lag = timedelta(seconds=HISTORY_LAG_S)
    # The first line of the whole log and the oldest entry of the whole history: either may start
    # after the window does (a log can be deleted; history keeps a few hundred).
    first_log = min((d.at for d in dictations), default=None)
    oldest_all = min((h.at for h in history if h.at <= now), default=None)
    if first_log is not None:
        log_since = start if start is not None else min(x for x in (oldest_all, first_log) if x is not None)
        res["log"] = {"start": first_log.date().isoformat(), "reaches_window_start": first_log <= log_since + lag}
    if hist:
        oldest = oldest_all
        words = sum(h.words for h in hist)
        pairs = pair(ds, hist)
        p_words = sum(h.words for _d, h in pairs)
        p_talk = sum(d.audio for d, _h in pairs)
        p_wait = sum(d.wait for d, _h in pairs)
        since = start if start is not None else min(x for x in (oldest, first_log) if x is not None)
        res["history"] = {"start": oldest.date().isoformat(), "end": max(h.at for h in hist).date().isoformat(),
                          "reaches_window_start": oldest <= since + lag}
        res["span"] = {"start": max(since, oldest).date().isoformat(), "end": now.date().isoformat()}
        res["words"] = words
        res["talking_seconds"] = sum(d.audio for d in ds)
        res["with_word_count"] = len(pairs)
        res["words_per_minute"] = p_words / (p_talk / 60) if p_talk > 0 else None
        # Typing these words at typing_wpm, less the talking and waiting it took instead, at the
        # rate measured on the paired dictations.
        res["time_saved_seconds"] = (max(words * (60 / typing_wpm - (p_talk + p_wait) / p_words), 0.0)
                                     if p_words and typing_wpm > 0 else None)
    return res


def duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes >= 60:
        return f"{minutes // 60} h {minutes % 60:02d} min"
    return f"{minutes} min" if minutes or seconds >= 30 else f"{round(seconds)} s"


def _day(iso: str) -> str:
    d = datetime.fromisoformat(iso)
    return f"{d:%b} {d.day}"


def render(s: dict) -> str:
    """The plain-text report."""
    if not s["dictations"] and "words" not in s:
        if s["days"] is None:
            return "No dictations found."
        return "No dictations in the last day." if s["days"] == 1 else f"No dictations in the last {s['days']} days."
    w = s["window"]
    title = "All time" if s["days"] is None else "Last day" if s["days"] == 1 else f"Last {s['days']} days"
    out = [f"{title} ({_day(w['start'])} \u2013 {_day(w['end'])})"]
    c = s.get("counts", {"paste": 0, "live": 0})
    out.append(f"  Dictations   {s['dictations']:,}  (paste {c['paste']:,}, live {c['live']:,})")
    if "words" in s:
        wpm = f"  \u00b7 {s['words_per_minute']:.0f} a minute while talking" if s["words_per_minute"] else ""
        out.append(f"  Words        {s['words']:,}{wpm}")
        out.append(f"  Talking      {duration(s['talking_seconds'])}")
        if s["time_saved_seconds"] is not None:
            out.append(f"  Time saved   about {duration(s['time_saved_seconds'])} against typing at "
                       f"{s['typing_wpm']:g} wpm")
    if "wait" in s:
        t = s["wait"]
        p99 = f" \u00b7 p99 {t['p99']:.1f} s" if t["p99"] is not None else ""
        out.append(f"  Wait after letting go   p50 {t['p50']:.1f} s \u00b7 p90 {t['p90']:.1f} s{p99}")
        out.append(f"  Under 1 s    {t['under_1s']:.0%} of dictations  (over 2 s: {t['over_2s']:.0%})")
        out.append("  By length    " + " \u00b7 ".join(
            f"{b['label']}: p50 {b['p50']:.1f} s ({b['count']})" for b in s["by_length"] if b["count"]))
        if s["cleaned_by"]:
            out.append("  Cleaned by   " + " \u00b7 ".join(
                f"{TIER_LABELS[k]} {v['fraction']:.0%}" for k, v in s["cleaned_by"].items()))
        out.append("  Top apps     " + " \u00b7 ".join(f"{a['app']} {a['count']}" for a in s["top_apps"]))
        l = s.get("landed")
        if l:
            slow = " \u00b7 ".join(f"{a['app']} {a['p50']:.1f} s ({a['count']})" for a in l["apps"])
            out.append(f"  Text lands   p50 {l['p50']:.1f} s \u00b7 p90 {l['p90']:.1f} s"
                       + (f" \u00b7 slowest {slow}" if slow else ""))
    e = s.get("edit_rate")
    if e:
        cov = f" (measured for {e['coverage']:.0%} of your dictations; an app that hides its text can't be checked)" \
            if e["coverage"] is not None else ""
        out.append(f"  Edited after {e['rate']:.0%} of {e['checked']:,} checked dictations{cov}")
    elif s["dictations"]:
        out.append("  Edited after not measured yet (needs [cleanup] auto_learn = true and an app that exposes its text)")
    k = s.get("streak")
    if k and (k["current"] > 0 or k["longest"] >= 2):
        out.append(f"  Streak       {k['current']} day{'s' if k['current'] != 1 else ''} in a row (longest {k['longest']})")
    if "history" in s and not s["history"]["reaches_window_start"]:
        out.append(f"(history only reaches back to {_day(s['history']['start'])}, so words cover "
                   f"{_day(s['span']['start'])} \u2013 {_day(s['span']['end'])})")
    if "log" in s and s["log"]["start"] and not s["log"]["reaches_window_start"]:
        out.append(f"(the log only reaches back to {_day(s['log']['start'])}, so timings start there)")
    if "history" not in s and s["dictations"]:
        out.append("(no saved dictation history in this window, so word counts are unavailable)")
    return "\n".join(out)


def _read(path: Path) -> list[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.readlines()
    except OSError:
        return []


def report(log_path: Path, history_path: Path, now: datetime, days: int | None = 7,
           typing_wpm: float = 40.0, as_json: bool = False) -> str:
    """Read both files (a missing one is just empty) and return the text or JSON to print."""
    log_lines = _read(Path(log_path))
    stats = compute(parse_log(log_lines), parse_history(_read(Path(history_path))),
                    now, days, typing_wpm, parse_edit_checks(log_lines))
    return json.dumps(stats, indent=1) if as_json else render(stats)


DIGEST_DAYS = 60                # how far back the menu digest keeps dictations (the streak shows up to this)
DIGEST_LINE_MAX = 65536         # a longer log line is not one of ours; it is skipped unread
_KEEP = (b" INFO dictation ", b" INFO live ", b" INFO polish release ")


class LogDigest:
    """The menu's "Past 7 days" line, read from the log without ever re-reading it.

    refresh() runs on a background thread: the first call streams the whole log once, later calls
    read only the bytes appended since (it starts over if the log shrank). `line` is a plain str the
    main thread only reads. Counts only: the log holds no dictated text and this never opens the
    history file. A missing or unreadable log never raises."""

    def __init__(self, typing_wpm: float = 40.0) -> None:
        self.typing_wpm = typing_wpm
        self.line = ""
        self._pos = 0
        self._parser = LogParser()
        self._lock = threading.Lock()

    def refresh(self, path: Path, now: datetime) -> str:
        with self._lock:
            ok = self._update(Path(path), now)
            if ok:
                self.line = self._line(now)
            return self.line

    def _update(self, path: Path, now: datetime) -> bool:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            self._pos, self._parser = 0, LogParser()
            return True                                  # no log yet: nothing dictated
        except OSError:
            return False
        if size < self._pos:                             # truncated or replaced: start over
            self._pos, self._parser = 0, LogParser()
        cutoff = now - timedelta(days=DIGEST_DAYS)
        floor = cutoff.strftime("%Y-%m-%d").encode()
        keep: list[str] = []
        pos = self._pos
        try:
            with open(path, "rb") as f:
                f.seek(pos)
                while True:
                    raw = f.readline(DIGEST_LINE_MAX)
                    if not raw:
                        break
                    if not raw.endswith(b"\n"):
                        if len(raw) < DIGEST_LINE_MAX:
                            break                        # a half-written last line: wait for the rest
                        while raw and not raw.endswith(b"\n"):      # an absurdly long line: skip it
                            raw = f.readline(DIGEST_LINE_MAX)
                        pos = f.tell()
                        continue
                    pos += len(raw)
                    if raw[:10] < floor or not any(k in raw for k in _KEEP):
                        continue
                    keep.append(raw.decode("utf-8", errors="replace"))
        except OSError:
            return False
        self._pos = pos
        self._parser.feed(keep)
        self._parser.drop_before(cutoff)
        return True

    def _line(self, now: datetime) -> str:
        from .menutext import week_line

        ds = self._parser.dictations
        week = [d for d in ds if now - timedelta(days=7) <= d.at <= now]
        exact, words = True, 0
        for d in week:
            if d.words is not None:
                words += d.words
            else:
                exact = False
                if d.chars:
                    words += round(d.chars / CHARS_PER_WORD)
        busy = sum(d.audio + d.wait for d in week)
        saved = max(words * 60 / self.typing_wpm - busy, 0.0) if self.typing_wpm > 0 else 0.0
        cur, _longest = streak({d.at.date() for d in ds if d.at <= now}, now.date())
        return week_line(words, saved, cur, exact)


CHARS_PER_WORD = 5.9   # for a log line from before the log carried a word count
