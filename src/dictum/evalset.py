"""Replay saved dictations, so a speech model or a cleanup path is judged on the user's own
speech and not on a public benchmark. Nothing here runs in the app.

    dictum eval stt --out a.jsonl                 # every kept recording through the current model
    dictum eval stt --backend fluid --out b.jsonl
    dictum eval compare a.jsonl b.jsonl           # where the two disagree: what to write references from
    dictum eval cleanup --path regex              # saved raw text through a cleanup path, scored against
                                                  # what ended up on screen
    dictum eval parts --path ollama:MODEL         # long recordings replayed at speaking pace: cut into
                                                  # parts while "talking", against one piece on release
"""
from __future__ import annotations

import difflib
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Callable

from .history import Entry, History
from .live import norm


def words(text: str) -> list[str]:
    return [w for w in (norm(x) for x in text.split()) if any(c.isalnum() for c in w)]


def edits(ref: str, hyp: str) -> tuple[int, int]:
    """(word errors, reference words): summed over clips this is the usual corpus error rate.
    Counted on words() for both, so a bare dash or quote is not a word on either side."""
    r, h = words(ref), words(hyp)
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1], len(r)


def _p90(sorted_values: list[float]) -> float:
    return sorted_values[int((len(sorted_values) - 1) * 0.9)]


def diffs(ref: str, hyp: str) -> list[str]:
    """The differing word runs, as 'reference -> heard'."""
    a, b = words(ref), words(hyp)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return [f"{' '.join(a[i1:i2]) or '-'} -> {' '.join(b[j1:j2]) or '-'}"
            for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]


def with_audio(history: History, limit: int | None = None) -> list[Entry]:
    kept = [e for e in history.recent(100_000) if not e.kind and e.audio and (history.folder / e.audio).exists()]
    return kept[:limit] if limit else kept


def run_stt(transcribe: Callable, history: History, entries: list[Entry], refs: dict[str, str],
            clock: Callable[[], float] = time.perf_counter) -> list[dict]:
    rows = []
    for e in entries:
        audio = history.load_audio(e)
        if audio is None:
            continue
        t0 = clock()
        text = transcribe(audio)
        took = clock() - t0
        ref = refs.get(e.audio)
        rows.append({"audio": e.audio, "seconds": round(len(audio) / 16000, 2), "took": round(took, 3),
                     "text": text, "ref": ref if ref is not None else e.final,
                     "ref_kind": "written" if ref is not None else "on-screen"})
    return rows


def stt_summary(rows: list[dict]) -> dict:
    if not rows:
        return {"clips": 0}
    errs, total = map(sum, zip(*(edits(r["ref"], r["text"]) for r in rows)))
    took = sorted(r["took"] for r in rows)
    return {"clips": len(rows), "audio_s": round(sum(r["seconds"] for r in rows), 1),
            "error_rate": round(errs / total, 4) if total else 0.0, "ref_words": total,
            "took_p50": round(statistics.median(took), 3), "took_p90": _p90(took),
            "took_max": took[-1], "written_refs": sum(r["ref_kind"] == "written" for r in rows)}


def compare(a: list[dict], b: list[dict]) -> list[dict]:
    """Clips where two runs heard different words."""
    other = {r["audio"]: r for r in b}
    return [{"audio": r["audio"], "a": r["text"], "b": other[r["audio"]]["text"],
             "diff": diffs(r["text"], other[r["audio"]]["text"])}
            for r in a if r["audio"] in other and words(r["text"]) != words(other[r["audio"]]["text"])]


def run_cleanup(clean: Callable[[str], str], pairs: list[tuple[str, str]]) -> dict:
    """pairs = (raw, final). 'harmed' = raw was already what ended up on screen, and the path
    changed its words anyway: the failure a cleanup path must not have."""
    before = after = total = exact = harmed = untouched = 0
    took = []
    for raw, final in pairs:
        t0 = time.perf_counter()
        out = clean(raw)
        took.append(time.perf_counter() - t0)
        e0, n = edits(final, raw)
        e1, _ = edits(final, out)
        before, after, total = before + e0, after + e1, total + n
        exact += words(out) == words(final)
        if e0 == 0:
            untouched += 1
            harmed += e1 > 0
    took.sort()
    return {"pairs": len(pairs), "error_before": round(before / total, 4) if total else 0.0,
            "error_after": round(after / total, 4) if total else 0.0,
            "exact": exact, "needed_nothing": untouched, "harmed": harmed,
            "took_p50": round(statistics.median(took), 3) if took else 0.0,
            "took_p90": round(_p90(took), 3) if took else 0.0}


def history_pairs(history: History, limit: int | None = None) -> list[tuple[str, str]]:
    pairs = [(e.raw, e.final) for e in history.recent(100_000) if not e.kind and e.raw.strip() and e.final.strip()]
    return pairs[:limit] if limit else pairs


def rescue_path(pairs: list[tuple[str, str]], terms, is_word) -> Callable[[str], str]:
    """A cleanup path for `dictum eval cleanup --path rescue`: the rules (tidy) with names added
    as dictionary terms for dictations of up to RESCUE_MAX_WORDS words, as [cleanup] rescue_names
    does. Saved history has no screen words, so the names are distractors: the Title-case words
    of the OTHER saved dictations' final text. Every change it makes against `--path tidy` on
    the same frozen pairs is a false positive to review."""
    from collections import Counter

    from . import normalize
    from .rescue import RESCUE_MAX_WORDS, _names, apply_names

    # What a screen holds besides names: UI words, jargon and compounds in Title case.
    ocr_like = ("Darkmode", "Webhook", "Github", "Pullups", "Sidebar", "Dashboard", "Frontend",
                "Backend", "Timeline", "Notebook", "Username", "Checkbox", "Okta", "Zoomed")
    counts = Counter(w for _raw, final in pairs for w in set(_names(final, skip_starts=True)))
    own = {raw: set(_names(final, skip_starts=True)) for raw, final in pairs}

    def clean(raw: str) -> str:
        if len(raw.split()) > RESCUE_MAX_WORDS:
            return normalize.tidy(raw, terms, is_word)
        mine = own.get(raw, set())
        others = [*(w for w, n in counts.items() if n - (w in mine) > 0), *ocr_like]
        return apply_names(normalize.tidy(raw, terms, is_word), others, is_word)[0]

    return clean


def run_parts(transcriber, history: History, entries: list[Entry], *, min_seconds: float = 6.0,
              clean: Callable[[str, str, bool], tuple[str, bool]] | None = None,
              clock: Callable[[], float] = time.perf_counter) -> list[dict]:
    """Each kept recording of at least min_seconds, replayed as paste mode in parts would have
    heard it (parts.simulate), and in one piece. clean(text, context, gate) -> (cleaned text,
    whether the model cleaned it), timed here, gives the cleanup time and the text each way.

    The wait after release follows the app: parts are cleaned one after another, each from the
    moment it was cut off; on release the whole recording is transcribed, parts not started by
    then are dropped, the one being cleaned is waited for (up to WAIT_PARTS_S), parts.plan_reuse
    decides what is kept, and the rest is cleaned. Not modelled: passes and cleanups share the GPU
    in the app but are timed one after the other here, so the real gain may be a little smaller."""
    from . import parts as parts_mod

    rows = []
    for e in entries:
        audio = history.load_audio(e)
        if audio is None or len(audio) < min_seconds * 16000:
            continue
        sim = parts_mod.simulate(transcriber, audio, clock=clock)
        row = {"audio": e.audio, **sim, "final": e.final}
        if clean is not None:
            def timed(text: str, context: str = "", gate: bool = False) -> tuple[str, bool, float]:
                t0 = clock()
                out, ok = clean(text, context, gate)
                return out, ok, clock() - t0

            whole_out, _ok, whole_clean = timed(sim["whole"], gate=True)
            close_at = sim["released_at"] + sim["whole_stt_s"]       # where the app closes the session
            busy, outs = 0.0, []
            for k, (raw, cut_t) in enumerate(zip(sim["parts"], sim["cut_times"])):
                begin = max(cut_t, busy)
                if begin >= close_at:
                    outs.append((None, False, begin))                # never started: dropped at release
                    continue
                out, ok, took = timed(raw, " ".join(sim["parts"][:k]))
                busy = begin + took
                outs.append((out, ok and busy <= close_at + parts_mod.WAIT_PARTS_S, busy))
            # As _reuse_parts: wait for the part being cleaned only if it could still be kept.
            best, _ = parts_mod.plan_reuse(sim["whole"], sim["parts"],
                                           [ok or done > close_at for _o, ok, done in outs])
            in_flight = [done for _o, _ok, done in outs[:best] if done > close_at]
            ready = min(max(in_flight, default=close_at), close_at + parts_mod.WAIT_PARTS_S)
            k, rest = parts_mod.plan_reuse(sim["whole"], sim["parts"],
                                           [ok and done <= ready for _o, ok, done in outs])
            pieces = [parts_mod.with_end_mark(sim["parts"][i], outs[i][0]) if (i < k - 1 or rest) else outs[i][0]
                      for i in range(k)]
            rest_out, text_at = "", ready
            if rest and not k:
                # Nothing kept: the app cleans exactly what one piece does. Timing it again here
                # would only measure the model's cache of the call just made (it read 0.2-0.4 s fast).
                rest_out, text_at = whole_out, ready + whole_clean
            elif rest:
                rest_out, _ok, took = timed(rest, " ".join(pieces))
                text_at = ready + took
            parts_text = " ".join(x for x in (*pieces, rest_out) if x)
            row.update({
                "reused": k, "rest": rest, "part_failed": sum(1 for o, ok, _d in outs if o is not None and not ok),
                "whole_clean_s": round(whole_clean, 3), "whole_text": whole_out, "parts_text": parts_text,
                "wait_whole_s": round(sim["whole_stt_s"] + whole_clean, 3),
                "wait_parts_s": round(text_at - sim["seconds"], 3),
                "differ": edits(whole_out, parts_text),
                "clean_whole_vs_final": edits(e.final, whole_out), "clean_parts_vs_final": edits(e.final, parts_text),
            })
        rows.append(row)
    return rows


def parts_summary(rows: list[dict]) -> dict:
    """differ = word differences between the text cleaned in parts and the text cleaned in one
    piece (the raw words are the same either way). *_vs_final = word error rate against what
    ended up on screen, which was cleaned in one piece, so it leans toward one piece."""
    if not rows:
        return {"recordings": 0}

    def rate(key: str) -> float:
        errs, total = map(sum, zip(*(r[key] for r in rows)))
        return round(errs / total, 4) if total else 0.0

    def p(values: list[float], q: float) -> float:
        """Nearest rank, as `dictum stats` counts."""
        values = sorted(values)
        return round(values[max(math.ceil(q * len(values)), 1) - 1], 3)

    out = {"recordings": len(rows), "audio_s": round(sum(r["seconds"] for r in rows), 1),
           "with_parts": sum(bool(r["parts"]) for r in rows), "with_reuse": sum(r["reused"] > 0 for r in rows),
           "parts": sum(len(r["parts"]) for r in rows), "reused": sum(r["reused"] for r in rows),
           "gave_up": sum(r["gave_up"] for r in rows),
           "late_p50": p([r["late_s"] for r in rows], 0.5), "late_p90": p([r["late_s"] for r in rows], 0.9),
           "pass_max": max(r["pass_max"] for r in rows)}
    if "wait_whole_s" in rows[0]:
        long = [r for r in rows if r["seconds"] >= 20]
        out.update({"wait_whole_p50": p([r["wait_whole_s"] for r in rows], 0.5),
                    "wait_whole_p90": p([r["wait_whole_s"] for r in rows], 0.9),
                    "wait_parts_p50": p([r["wait_parts_s"] for r in rows], 0.5),
                    "wait_parts_p90": p([r["wait_parts_s"] for r in rows], 0.9),
                    "long_recordings": len(long),
                    "long_wait_whole_p50": p([r["wait_whole_s"] for r in long], 0.5) if long else None,
                    "long_wait_parts_p50": p([r["wait_parts_s"] for r in long], 0.5) if long else None,
                    "differ_rate": rate("differ"),
                    "clean_whole_vs_final": rate("clean_whole_vs_final"),
                    "clean_parts_vs_final": rate("clean_parts_vs_final")})
    return out


def read_rows(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path: str | Path, rows: list[dict]) -> None:
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # the user's own words:
    try:                                                                   # never readable by others
        os.fchmod(fd, 0o600)
        os.write(fd, data)
    finally:
        os.close(fd)
