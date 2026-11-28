"""`dictum bench`: a public, repeatable benchmark of the cleanup stage (and, opt-in, of the whole
speech-to-text-to-cleanup chain) on a pack of original sentences that ships with Dictum.

    dictum bench                          # the local model, as the app runs it (needs Ollama)
    dictum bench --path rules             # rules only: offline, deterministic, no model
    dictum bench --path ollama:MODEL      # compare local models
    dictum bench --e2e                    # macOS `say` -> the speech model -> cleanup
    dictum bench --compare a.json b.json  # which cases got better or worse between two runs

Nothing here runs in the app. It never reads the user's history, dictionary, log or recordings:
the dictionary is empty, so a run depends on the pack, the model and the machine only. Nothing
leaves the Mac. Every sentence in the pack is invented.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# Bump when a case's `expect` (or the scoring) changes, so old results are not compared with new.
BENCH_VERSION = 1
CASES_PATH = Path(__file__).with_name("bench_cases.jsonl")
STYLES = ("fluid", "parakeet")
WARMUP_TEXT = "Please remind me to water the plants on Sunday."       # not in the pack
_ALLOWED_KEYS = {"id", "cat", "fluid", "parakeet", "expect", "tags", "say"}
_REQUIRED_KEYS = {"id", "cat", "fluid", "expect"}


# ---------------------------------------------------------------- the pack

@dataclass(frozen=True)
class Case:
    id: str
    cat: str
    fluid: str                   # what Fluid Speech Pro would write: digits, punctuated
    parakeet: str                # what Parakeet would write: spelled out ('twenty first', 'p m')
    expect: str
    tags: tuple[str, ...] = ()
    say: str = ""                # --e2e: the text to speak when the parakeet text would be mangled

    def text(self, style: str) -> str:
        return self.fluid if style == "fluid" else self.parakeet

    @property
    def spoken(self) -> str:
        return self.say or self.parakeet


def load_cases(path: str | Path | None = None) -> list[Case]:
    """The bundled pack, or a file of the same shape (one JSON object per line)."""
    src = Path(path) if path else CASES_PATH
    try:
        lines = src.read_text(encoding="utf-8").splitlines()
    except OSError as e:
        raise SystemExit(f"cannot read the case file {src.name}: {e.strerror or e}")
    cases: list[Case] = []
    seen: set[str] = set()
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except ValueError:
            raise ValueError(f"{src.name} line {n}: not JSON")
        if not isinstance(o, dict) or not _REQUIRED_KEYS <= o.keys() or not o.keys() <= _ALLOWED_KEYS:
            raise ValueError(f"{src.name} line {n}: keys must include {sorted(_REQUIRED_KEYS)} "
                             f"and be among {sorted(_ALLOWED_KEYS)}")
        if o["id"] in seen:
            raise ValueError(f"{src.name} line {n}: duplicate id {o['id']}")
        seen.add(o["id"])
        cases.append(Case(o["id"], o["cat"], o["fluid"], o.get("parakeet") or o["fluid"], o["expect"],
                          tuple(o.get("tags", ())), o.get("say", "")))
    return cases


def leaked(cases: list[Case]) -> list[str]:
    """Ids of cases whose input is one of the prompt's own examples: a pack that repeats them
    would flatter any prompt tuned on them."""
    from . import localclean, maxclean

    known = {" ".join(said.lower().split()) for said, _fixed in localclean.EXAMPLES}
    phrases = ("tuesday, no wait, wednesday", "i think, i feel like it", "ohello")
    prompt = maxclean.SYSTEM_PROMPT.lower()
    out = []
    for c in cases:
        for text in (c.fluid, c.parakeet):
            low = " ".join(text.lower().split())
            if low in known or any(p in low and p in prompt for p in phrases):
                out.append(c.id)
                break
    return out


# ---------------------------------------------------------------- the app's cleanup path

class AppClean:
    """The cleanup the app does to one dictation, then what is pasted: rules (normalize.tidy),
    the short-dictation gate, the local model with the app's time limit, the rules' text when
    the model gives no reply, then drop_ellipses and spoken line-break commands.

    clean(text, context="", gate=True) -> (text, ok). ok is False when the model gave no reply
    (the app would paste the rules' text). `tier` after a call: rules | skipped | model | fallback.
    The dictionary is empty on purpose: a run must not depend on one person's words.
    Compatible with evalset.run_parts' clean argument."""

    def __init__(self, model=None, gate: int = 0, is_word: Callable[[str], bool] | None = None,
                 rules=None, *, level: str = "full", drop_empty: bool = False) -> None:
        from .config import Config
        self.rules = rules if rules is not None else Config().format_rules()     # the app's defaults
        self.model = model
        self.gate = gate
        self._is_word = is_word
        self.level = level              # [cleanup] level: raw never asks the model, light adds the app's hint
        self.drop_empty = drop_empty    # [cleanup] drop_empty: only fillers -> nothing to paste ("")
        self.tier = "rules"

    def _spelled(self, word: str) -> bool:
        if self._is_word is not None:
            return self._is_word(word)
        from . import learn
        return learn.spelled_right(word)

    def _finish(self, text: str) -> str:
        from . import normalize, spoken
        from .textrules import drop_ellipses
        return spoken.finish(normalize.format_commands(drop_ellipses(text), ""), self.rules, "", "", "")

    def __call__(self, text: str, context: str = "", gate: bool = True) -> tuple[str, bool]:
        from . import normalize
        from .cleaner import local_timeout, regex_clean
        from .pipeline import CONTEXT_CHARS

        from . import control

        tidied = normalize.tidy(text, [], self._spelled, self.rules)
        if self.drop_empty and control.is_filler_only(tidied):
            self.tier = "rules"
            return "", True
        if self.model is None or not control.asks_model(self.level):
            self.tier = "rules"
            return self._finish(tidied), True
        if gate and self.gate and not normalize.needs_model(tidied, [], self._spelled, self.gate):
            self.tier = "skipped"
            return self._finish(tidied), True
        extra = {"hints": control.LIGHT_HINT} if self.level == "light" else {}
        try:
            out = self.model.clean(tidied, local_timeout(tidied), context=context[-CONTEXT_CHARS:], **extra)
        except Exception:  # noqa: BLE001 - as the app's Cleaner: a backend never takes the run down
            out = None
        if out is None:
            self.tier = "fallback"
            return self._finish(regex_clean(tidied)), False
        self.tier = "model"
        return self._finish(out), True


def make_app_clean(model=None, gate: int = 0, is_word: Callable[[str], bool] | None = None,
                   rules=None, **kw) -> AppClean:
    return AppClean(model, gate, is_word, rules, **kw)


def raw_clean(text: str, context: str = "", gate: bool = True) -> tuple[str, bool]:
    return text, True


# ---------------------------------------------------------------- scoring

def score_row(case: Case, style: str, out: str, took: float, ok: bool, tier: str = "") -> dict:
    from . import evalset

    text = case.text(style)
    errors, ref_words = evalset.edits(case.expect, out)
    in_errors, _ = evalset.edits(case.expect, text)
    return {"id": case.id, "cat": case.cat, "style": style, "input": text, "expect": case.expect,
            "out": out, "errors": errors, "ref_words": ref_words, "raw_errors": in_errors,
            "words_equal": evalset.words(out) == evalset.words(case.expect),
            "strict": out.split() == case.expect.split(),
            # harmed: the input already had the right words and the path made them wrong
            "harmed": in_errors == 0 and errors > 0,
            "took": round(took, 4), "ok": ok, "tier": tier, "tags": list(case.tags)}


def run_cleanup_bench(cases: list[Case], styles: tuple[str, ...] | list[str], clean, *, rules=None,
                      repeat: int = 1, clock: Callable[[], float] = time.perf_counter) -> list[dict]:
    """One untimed warm-up, then each distinct input once (temperature 0: asking twice gives
    the same text); with repeat > 1 each is timed that many times and the median kept.
    `rules` (default: the app's rules, no model) fills rules_errors for every row."""
    from . import evalset

    rules = rules or make_app_clean(None)
    clean(WARMUP_TEXT)
    cache: dict[str, tuple[str, bool, str, float]] = {}
    rows = []
    for case in cases:
        for style in styles:
            text = case.text(style)
            if text not in cache:
                times = []
                for _ in range(max(1, repeat)):
                    t0 = clock()
                    out, ok = clean(text)
                    times.append(clock() - t0)
                cache[text] = (out, ok, getattr(clean, "tier", ""), statistics.median(times))
            out, ok, tier, took = cache[text]
            row = score_row(case, style, out, took, ok, tier)
            row["rules_errors"] = evalset.edits(case.expect, rules(text)[0])[0]
            rows.append(row)
    return rows


def _nearest_rank(values: list[float], q: float) -> float:
    values = sorted(values)
    return round(values[max(math.ceil(q * len(values)), 1) - 1], 4) if values else 0.0


def _block(rows: list[dict], has_model: bool) -> dict:
    by_style: dict[str, dict] = {}
    for style in STYLES:
        part = [r for r in rows if r.get("style") == style]
        if not part:
            continue
        words = sum(r["ref_words"] for r in part) or 1
        by_style[style] = {
            "rows": len(part), "ref_words": sum(r["ref_words"] for r in part),
            "raw_wer": round(sum(r["raw_errors"] for r in part) / words, 4),
            "rules_wer": round(sum(r["rules_errors"] for r in part) / words, 4),
            "model_wer": round(sum(r["errors"] for r in part) / words, 4) if has_model else None,
            "wer": round(sum(r["errors"] for r in part) / words, 4),
            "strict": sum(r["strict"] for r in part), "harmed": sum(r["harmed"] for r in part),
            "no_reply": sum(not r["ok"] for r in part),
            "skipped": sum(r["tier"] == "skipped" for r in part)}
    took = [r["took"] for r in rows]
    return {"cases": len({r["id"] for r in rows}), "rows": len(rows), "styles": by_style,
            "strict": sum(r["strict"] for r in rows), "harmed": sum(r["harmed"] for r in rows),
            "no_reply": sum(not r["ok"] for r in rows), "skipped": sum(r["tier"] == "skipped" for r in rows),
            "took_p50": _nearest_rank(took, 0.5), "took_p90": _nearest_rank(took, 0.9),
            "took_max": max(took, default=0.0)}


def summarize(rows: list[dict], has_model: bool = True) -> dict:
    cats: dict[str, list[dict]] = {}
    for r in rows:
        cats.setdefault(r["cat"], []).append(r)
    return {"overall": _block(rows, has_model),
            "by_category": {c: _block(rs, has_model) for c, rs in cats.items()}}


# ---------------------------------------------------------------- table

def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def _cell(block: dict, style: str, has_model: bool) -> str:
    s = block["styles"].get(style)
    if s is None:
        return "-"
    parts = [_pct(s["raw_wer"]), _pct(s["rules_wer"])]
    if has_model:
        parts.append(_pct(s["model_wer"]))
    return " -> ".join(parts)


def markdown_table(summary: dict, meta: dict | None = None) -> str:
    """README-ready. meta: path, model, machine, date, bench_version (for the footer)."""
    meta = meta or {}
    has_model = bool(meta.get("has_model", True))
    overall = summary["overall"]
    styles = [s for s in STYLES if s in overall["styles"]]
    heads = ["Category", "Cases"] + [f"{s.capitalize()}-style: raw -> rules" + (" -> Dictum" if has_model else "")
                                     for s in styles] + ["Exact", "Median time"]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]

    def row(name: str, b: dict, last_col: str) -> str:
        cells = [name, str(b["cases"])] + [_cell(b, s, has_model) for s in styles]
        cells += [f"{b['strict']}/{b['rows']}", last_col]
        return "| " + " | ".join(cells) + " |"

    for cat, b in summary["by_category"].items():
        lines.append(row(cat, b, f"{b['took_p50']:.2f} s"))
    lines.append(row("All", overall, f"{overall['took_p50']:.2f} s (p90 {overall['took_p90']:.2f})"))
    foot = ["Words wrong against the expected text (lower is better)",
            "Exact = identical to the expected text including capitals and punctuation"]
    if meta:
        bits = [f"model {meta['model']}" if meta.get("model") else f"path {meta.get('path', '')}".strip(),
                meta.get("chip", ""), f"macOS {meta['macos']}" if meta.get("macos") else "",
                f"pack v{meta.get('bench_version', BENCH_VERSION)}", meta.get("date", "")[:10]]
        foot.append(", ".join(b for b in bits if b))
    foot.append(f"no reply: {overall['no_reply']}" + (f", skipped: {overall['skipped']}" if overall["skipped"] else ""))
    return "\n".join(lines) + "\n\n" + "; ".join(foot) + "\n"


def e2e_summary(rows: list[dict]) -> dict:
    from . import evalset

    def block(rs: list[dict]) -> dict:
        words = sum(r["ref_words"] for r in rs) or 1
        heard = sum(evalset.edits(r["expect"], r["heard"])[0] for r in rs)
        stt = sum(r["stt_s"] for r in rs)
        return {"cases": len(rs), "speech_wer": round(heard / words, 4),
                "wer": round(sum(r["errors"] for r in rs) / words, 4),
                "strict": sum(r["strict"] for r in rs), "no_reply": sum(not r["ok"] for r in rs),
                "rtf": round(sum(r["audio_s"] for r in rs) / stt, 2) if stt > 0 else None,
                "total_p50": _nearest_rank([r["total_s"] for r in rs], 0.5),
                "total_p90": _nearest_rank([r["total_s"] for r in rs], 0.9)}

    cats: dict[str, list[dict]] = {}
    for r in rows:
        cats.setdefault(r["cat"], []).append(r)
    return {"overall": block(rows), "by_category": {c: block(rs) for c, rs in cats.items()}}


def e2e_table(summary: dict, meta: dict | None = None) -> str:
    meta = meta or {}
    label = {"none": "No cleanup", "rules": "Rules"}.get(str(meta.get("path", "")).partition(":")[0], "Dictum")
    heads = ["Category", "Cases", "Speech only", label, "Exact", "Median time"]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for name, b in [*summary["by_category"].items(), ("All", summary["overall"])]:
        lines.append(f"| {name} | {b['cases']} | {_pct(b['speech_wer'])} | {_pct(b['wer'])} | "
                     f"{b['strict']}/{b['cases']} | {b['total_p50']:.2f} s |")
    o = summary["overall"]
    foot = ["Synthetic speech is clean, evenly paced and has no real disfluencies: this checks the chain "
            "end to end, it is not a word error rate for a human voice",
            f"speech model real-time factor {o['rtf']}x" if o["rtf"] else "",
            ", ".join(x for x in (f"voice {meta.get('voice')}" if meta.get("voice") else "",
                                  f"model {meta['model']}" if meta.get("model") else "",
                                  f"cleanup {meta['cleanup']}" if meta.get("cleanup") else "",
                                  f"macOS {meta['macos']}" if meta.get("macos") else "",
                                  f"pack v{meta.get('bench_version', BENCH_VERSION)}") if x),
            f"no reply: {o['no_reply']}"]
    return "\n".join(lines) + "\n\n" + "; ".join(f for f in foot if f) + "\n"


# ---------------------------------------------------------------- end to end (opt-in)

def check_voice(voice: str) -> None:
    """`say -v ?` lists voices and makes no sound. Exit with a clear message when `say` is
    missing (not macOS) or the voice is not installed."""
    try:
        r = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        raise SystemExit("--e2e needs macOS `say`, which was not found on this machine")
    except subprocess.SubprocessError as e:
        raise SystemExit(f"could not list voices with `say -v ?`: {e}")
    names = [ln.lower() for ln in (r.stdout or "").splitlines()]
    v = voice.lower()
    if not any(ln.startswith(v) and (len(ln) == len(v) or ln[len(v)].isspace()) for ln in names):
        raise SystemExit(f"the voice {voice!r} is not installed; run `say -v ?` to list voices")


def speak(text: str, voice: str, folder: str) -> Path:
    """Render text to a 16 kHz mono WAV. The text goes in on stdin, never as an argument, so a
    line that starts with '-' cannot become a flag. Argv is a list: no shell."""
    wav = Path(folder) / "say.wav"
    try:
        subprocess.run(["say", "-v", voice, "-o", str(wav), "--file-format=WAVE",
                        "--data-format=LEI16@16000", "-f", "-"],
                       input=text, text=True, check=True, timeout=60)
    except FileNotFoundError:
        raise SystemExit("--e2e needs macOS `say`, which was not found on this machine")
    except subprocess.SubprocessError as e:
        raise SystemExit(f"`say` failed: {e}")
    return wav


def run_e2e_bench(cases: list[Case], transcribe: Callable, clean, *, voice: str = "Samantha",
                  clock: Callable[[], float] = time.perf_counter) -> list[dict]:
    """Once per case: speak its text, hear it with the configured speech model, clean it.
    Only the speech pass and the cleanup are timed, not the voice. Audio lives in a temp
    folder that is deleted; nothing but pack text reaches the result."""
    from . import evalset
    from .transcriber import load_wav

    check_voice(voice)
    clean(WARMUP_TEXT)
    rows = []
    for case in cases:
        with tempfile.TemporaryDirectory(prefix="dictum-bench-") as folder:
            wav = speak(case.spoken, voice, folder)
            try:
                audio = load_wav(wav)
            except (AssertionError, OSError, EOFError) as e:
                raise SystemExit(f"`say` wrote audio in an unexpected format ({e}); "
                                 "expected 16 kHz mono 16-bit WAV")
        t0 = clock()
        heard = transcribe(audio)
        stt_s = clock() - t0
        t1 = clock()
        out, ok = clean(heard)
        clean_s = clock() - t1
        row = score_row(case, "parakeet", out, clean_s, ok, getattr(clean, "tier", ""))
        row.pop("style"), row.pop("input"), row.pop("took")
        # score_row measured the pack's text; here the input to the cleanup is what the speech model heard
        row["raw_errors"] = evalset.edits(case.expect, heard)[0]
        row["harmed"] = row["raw_errors"] == 0 and row["errors"] > 0
        row.update({"audio_s": round(len(audio) / 16000, 3), "stt_s": round(stt_s, 4),
                    "clean_s": round(clean_s, 4), "total_s": round(stt_s + clean_s, 4), "heard": heard})
        rows.append(row)
    return rows


# ---------------------------------------------------------------- compare two results

def _wer_by_cat(rows: list[dict]) -> dict[str, float]:
    tot: dict[str, list[int]] = {}
    for r in rows:
        t = tot.setdefault(r["cat"], [0, 0])
        t[0] += r["errors"]
        t[1] += r["ref_words"]
    return {c: (e / n if n else 0.0) for c, (e, n) in tot.items()}


def compare_docs(a: dict, b: dict) -> dict:
    """Categories where the error rate moved and the cases that changed, regressions (right in
    a, wrong in b) apart from fixes. 'right' = exactly the expected text."""
    from . import evalset

    if a.get("bench_version") != b.get("bench_version"):
        raise SystemExit(f"these results use different packs (v{a.get('bench_version')} and "
                         f"v{b.get('bench_version')}); they cannot be compared")
    sa, sb = a.get("settings") or {}, b.get("settings") or {}
    for field in ("cases", "e2e"):
        if field in sa and field in sb and (sa[field] != sb[field] if field == "cases"
                                            else bool(sa[field]) != bool(sb[field])):
            raise SystemExit(f"these results used different {field} settings; they cannot be compared")
    key = lambda r: (r["id"], r.get("style", ""))                  # noqa: E731
    rb = {key(r): r for r in b["rows"]}
    regress, fixes, other = [], [], []
    for ra in a["rows"]:
        r2 = rb.get(key(ra))
        if r2 is None or r2["out"] == ra["out"]:
            continue
        item = {"id": ra["id"], "style": ra.get("style", ""), "expect": ra["expect"], "a": ra["out"],
                "b": r2["out"], "diff": evalset.diffs(ra["expect"], r2["out"])}
        (regress if ra["strict"] and not r2["strict"] else fixes if r2["strict"] and not ra["strict"]
         else other).append(item)
    shared = {key(r) for r in a["rows"]} & set(rb)
    wa = _wer_by_cat([r for r in a["rows"] if key(r) in shared])
    wb = _wer_by_cat([r for r in b["rows"] if key(r) in shared])
    moved = {c: {"a": round(wa[c], 4), "b": round(wb[c], 4)} for c in wa
             if c in wb and round(wa[c], 4) != round(wb[c], 4)}
    return {"categories": moved, "regressions": regress, "fixes": fixes, "other": other}


def compare_text(result: dict) -> str:
    if not (result["categories"] or result["regressions"] or result["fixes"] or result["other"]):
        return "no differences\n"
    out = []
    for c, m in result["categories"].items():
        out.append(f"{c}: {_pct(m['a'])} -> {_pct(m['b'])} words wrong")
    for title, key in (("REGRESSIONS (right before, wrong now)", "regressions"),
                       ("FIXES (wrong before, right now)", "fixes"), ("CHANGED (still not exact)", "other")):
        if result[key]:
            out.append(f"\n{title}")
            for i in result[key]:
                out.append(f"  {i['id']} {i['style']}\n    expect: {i['expect']}\n    A: {i['a']}\n    B: {i['b']}")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- command line

def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--path", default="app", help="app (the local model, as the app runs it) | rules (no model, "
                   "offline) | none (no cleanup) | ollama:MODEL")
    p.add_argument("--style", choices=["fluid", "parakeet", "both"], default="both")
    p.add_argument("--category", help="only these categories, comma separated")
    p.add_argument("--cases", help="a case file of your own (same shape as the bundled pack)")
    p.add_argument("--gate", default="0", help="0 (default: ask the model every time, so the table does not "
                   "depend on this Mac's spell checker) | cfg (the app's short-dictation shortcut) | N words")
    p.add_argument("--level", choices=["full", "light", "raw"], default="full",
                   help="the [cleanup] level to model: raw asks no model, light adds the light hint")
    p.add_argument("--drop-empty", action="store_true",
                   help="model [cleanup] drop_empty: a dictation of only fillers gives nothing")
    p.add_argument("--repeat", type=int, default=1, help="time each input this many times, keep the median")
    p.add_argument("--e2e", action="store_true", help="macOS `say` -> speech model -> cleanup (loads a second "
                   "speech model copy)")
    p.add_argument("--voice", default="Samantha", help="e2e: the `say` voice")
    p.add_argument("--backend", help="e2e: speech backend (default: the configured one)")
    p.add_argument("--model", help="e2e: speech model (default: the configured one)")
    p.add_argument("--bits", type=int, help="e2e: quantize bits (default: the configured value)")
    p.add_argument("--out", help="write the results as JSON here")
    p.add_argument("--markdown", help="write the table here ('-' = stdout, the default)")
    p.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"), help="compare two --out files and stop")


def _machine() -> dict:
    try:
        mem = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30)
    except (ValueError, OSError, AttributeError):
        mem = None
    return {"chip": platform.machine(), "macos": platform.mac_ver()[0], "memory_gb": mem}


def _write_text(path: str, text: str) -> None:
    try:
        Path(path).write_text(text, encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"cannot write {Path(path).name}: {e.strerror or e}")


def _check_writable(path: str | None) -> None:
    """Before a long run: an output path that cannot be written must not throw the run away."""
    if not path or path == "-":
        return
    p = Path(path)
    parent = p.parent if str(p.parent) else Path(".")
    if not parent.is_dir():
        raise SystemExit(f"cannot write {p.name}: the folder {parent} does not exist")
    if not os.access(p if p.exists() else parent, os.W_OK):
        raise SystemExit(f"cannot write {p.name}: not allowed")


def _shareable_model(name: str) -> str:
    """A speech model given as a path is recorded by its last part: results are meant to be shared."""
    return Path(name).name if name.startswith(("/", "~", ".")) or os.sep in name and Path(name).exists() else name


def _read_doc(path: str) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"cannot read results from {Path(path).name}: {e}")


def _gate(value: str, cfg) -> int:
    if value == "cfg":
        return cfg.skip_model_max_words
    try:
        n = int(value)
    except ValueError:
        raise SystemExit("--gate is 0, cfg or a number of words")
    if n < 0:
        raise SystemExit("--gate is 0, cfg or a number of words")
    return n


def run(args, out: Callable[[str], None] = print, now: datetime.datetime | None = None) -> dict | None:
    """The whole command. Returns the JSON document (None for --compare)."""
    if args.compare:
        out(compare_text(compare_docs(_read_doc(args.compare[0]), _read_doc(args.compare[1]))).rstrip("\n"))
        return None
    _check_writable(args.out)
    _check_writable(args.markdown)
    try:
        cases = load_cases(args.cases)
    except ValueError as e:
        raise SystemExit(str(e))
    if args.category:
        want = {c.strip() for c in args.category.split(",") if c.strip()}
        cases = [c for c in cases if c.cat in want]
        if not cases:
            raise SystemExit(f"no cases in category {args.category!r}")
    styles = STYLES if args.style == "both" else (args.style,)
    if args.e2e:
        check_voice(args.voice)     # before any model loads: a missing voice must not cost a warm-up
    from .config import Config

    kind, _, name = args.path.partition(":")
    if kind not in ("app", "rules", "none", "ollama") or (kind == "ollama" and not name):
        raise SystemExit("--path is app | rules | none | ollama:MODEL")
    # The user's config is read (and a first-run template written) only when something needs it:
    # the offline rules and none paths work on a Mac that has never run Dictum.
    needs_config = kind in ("app", "ollama") or args.e2e or args.gate == "cfg"
    cfg = Config.load() if needs_config else Config()
    if kind == "app" and not cfg.local_model:
        # a Mac with no cleanup model (rules only, the default under 12 GB) has nothing for the
        # app path to ask, and Ollama is never contacted there: measure what the app does there
        print("note: no local cleanup model on this Mac ([cleanup] local_model is empty), so this "
              "runs --path rules, which is what the app does here.", file=sys.stderr)
        kind, args.path = "rules", "rules"
    gate = _gate(args.gate, cfg)
    model_name = None
    model = None
    if kind in ("app", "ollama"):
        from .localclean import LocalCleaner

        model_name = name or cfg.local_model
        model = LocalCleaner(model_name, url=cfg.local_url, terms=[], warm_at_start=True)
        model.check()
        if not model.ready():
            other = getattr(model, "_other", "")
            if other:
                raise SystemExit(f"Ollama has {other} loaded; the bench stands aside for it as the app does. "
                                 f"Quit what uses it or run `ollama stop {other}`.")
            raise SystemExit("ollama model not ready; try --path rules")
    try:
        clean = raw_clean if kind == "none" else make_app_clean(model, gate, level=args.level,
                                                                  drop_empty=args.drop_empty)
        has_model = model is not None
        machine = _machine()
        stamp = (now or datetime.datetime.now(datetime.timezone.utc)).isoformat(timespec="seconds")
        settings = {"path": args.path, "model": model_name, "gate": gate, "repeat": args.repeat,
                    "styles": list(styles), "cases": Path(args.cases).name if args.cases else "bundled", "e2e": None}
        meta = {"has_model": has_model, "path": args.path, "model": model_name, "bench_version": BENCH_VERSION,
                "date": stamp, **machine}
        if args.e2e:
            from .transcriber import make_transcriber

            print("WARNING: loads a second speech model copy; on a small Mac quit Dictum first.", file=sys.stderr)
            backend, smodel = args.backend or cfg.stt_backend, args.model or cfg.stt_model
            bits = cfg.stt_quantize_bits if args.bits is None else args.bits
            # strict: a missing or failing dictum-asr helper stops the run, as in `dictum eval stt`,
            # so Fluid's numbers are never reported under the parakeet-ane or apple label
            t = make_transcriber(backend, smodel, quantize_bits=bits,
                                 helper=cfg.stt_ane_helper, locale=cfg.stt_locale, strict=True)
            t.load()
            smodel = _shareable_model(getattr(t, "model_name", smodel))
            rows = run_e2e_bench(cases, t.transcribe, clean, voice=args.voice)
            summary = e2e_summary(rows)
            settings["e2e"] = {"backend": backend, "model": smodel, "voice": args.voice}
            table = e2e_table(summary, {**meta, "voice": args.voice, "model": smodel,
                                        "cleanup": model_name or ("none" if kind == "none" else "rules")})
        else:
            rows = run_cleanup_bench(cases, styles, clean, repeat=args.repeat)
            summary = summarize(rows, has_model)
            table = markdown_table(summary, meta)
        doc = {"bench_version": BENCH_VERSION, "date": stamp, "machine": machine, "settings": settings,
               "summary": summary, "rows": rows}
        if not (args.markdown and args.markdown != "-"):
            out(table.rstrip("\n"))        # shown first: a failed write below must not hide a finished run
        if args.out:
            _write_text(args.out, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        if args.markdown and args.markdown != "-":
            _write_text(args.markdown, table)
        return doc
    finally:
        if model is not None and model_name != cfg.local_model:
            model.unload_now()      # not the app's own model: do not leave it blocking the app
