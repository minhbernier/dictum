"""CLI: every milestone is testable from the terminal without the GUI.

Subcommands are thin sync wrappers around the same objects the app uses.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time


WINDOW_COMMANDS = ("app-data", "app-set")   # what the Dictum window runs; not listed in --help


def build_parser(argv: list[str] | None = None) -> argparse.ArgumentParser:
    """`dictum --help`: the everyday commands first, then the two that measure, then the
    developer tools. The Dictum window's two commands are left out of the list."""
    parser = argparse.ArgumentParser(
        prog="dictum", description="Local hold-to-talk dictation. With no command, starts the menu-bar app.")
    sub = parser.add_subparsers(dest="cmd", metavar="COMMAND", title="commands")
    sub.add_parser("run", help="start the menu-bar app (what plain `dictum` does)")
    p = sub.add_parser("check", help="check the permissions, the globe key, cleanup, the speech helper "
                       "and the microphone")
    p.add_argument("--mic", action="store_true", help="also record 3 seconds and report the input level")
    p = sub.add_parser("teach", help="teach a word and what it gets misheard as; applies on the next "
                       "dictation, no restart")
    p.add_argument("term")
    p.add_argument("heard", nargs="*", help="what the speech engine wrote instead")
    p.add_argument("--remove", action="store_true", help="forget the term")
    p = sub.add_parser("stats", help="how many dictations, how fast they landed, how much time saved "
                       "(counts only)")
    p.add_argument("--days", type=_days, default=7, help="window in days, 1 to 36500 (default 7)")
    p.add_argument("--all", action="store_true", help="no window: everything in the log")
    p.add_argument("--json", action="store_true", help="print one JSON object instead of text")
    p.add_argument("--typing-wpm", type=float, default=40.0, help="your typing speed, for time saved")
    p = sub.add_parser("history", help="search your saved dictations (printed here only; nothing is logged)")
    p.add_argument("--search", type=_nonempty, metavar="TEXT", help="only dictations containing this text")
    p.add_argument("--app", type=_nonempty, metavar="NAME", help="only dictations into this app (its exact name)")
    p.add_argument("--days", type=_days, help="only the last N days")
    p.add_argument("--raw", action="store_true", help="show the text before fixes")
    p.add_argument("--limit", type=_limit, default=20, help="most to show, 1 to 10000 (default 20)")
    p.add_argument("--clear", action="store_true", help="delete every saved dictation and kept recording")
    p = sub.add_parser("meetings", help="list local meetings and read their transcripts (nothing is uploaded)")
    p.add_argument("action", nargs="?", choices=("list", "show", "rm"), default="list")
    p.add_argument("id", nargs="?", help="meeting id for show and rm")
    p.add_argument("--yes", action="store_true", help="delete without asking (rm)")
    p = sub.add_parser("levels", help="how loud your kept recordings are, to tune the microphone warnings")
    p.add_argument("--days", type=_days, default=None, help="only the last N days (default: all kept recordings)")
    p = sub.add_parser("update", help="update this copy of Dictum from its git remote (only when you run it)")
    p.add_argument("--check", action="store_true", help="only say whether an update is available")
    p.add_argument("--yes", action="store_true", help="update without asking")
    p = sub.add_parser("warmup", help="download the speech model and load it once")
    p.add_argument("--download-only", action="store_true",
                   help="fetch the files without loading the model (safe while Dictum runs)")
    p = sub.add_parser("setup-ane", help="download the model of the parakeet-ane speech backend (the only "
                       "step of it that uses the network)")
    p.add_argument("--apple", action="store_true", help="Apple's speech engine instead (macOS 26)")
    p = sub.add_parser("eval", help="replay your saved dictations to compare speech models and cleanup paths")
    p.add_argument("what", choices=["stt", "cleanup", "compare", "parts"])
    p.add_argument("files", nargs="*", help="compare: two --out files")
    p.add_argument("--backend", help="stt: speech backend (default: the configured one)")
    p.add_argument("--model", help="stt: model name (default: the configured one)")
    p.add_argument("--bits", type=int, help="stt: quantize bits (default: the configured value)")
    p.add_argument("--refs", help="stt: JSON file of {wav name: reference transcript}")
    p.add_argument("--path", default="regex", help="cleanup: none | regex | fillers | tidy | rescue | max[:MODEL] | "
                   "ollama:MODEL (the model paths run the rules first, as the app does)")
    p.add_argument("--pairs", help="cleanup: a frozen set written by --freeze, so runs are comparable")
    p.add_argument("--freeze", help="cleanup: write the current saved dictations here and stop")
    p.add_argument("--sample", type=int, help="cleanup: an evenly spread sample of N saved dictations")
    p.add_argument("--gate", type=int, default=0, help="cleanup: skip the model up to this many words, as the app does")
    p.add_argument("--limit", type=int, help="newest N only")
    p.add_argument("--min-seconds", type=float, default=6.0, help="parts: only recordings at least this long")
    p.add_argument("--out", help="write one JSON line per clip (stt) or per dictation (cleanup) here")
    p.add_argument("--dictionary", help="cleanup: use this dictionary file instead of your own")
    p.add_argument("--prompt", help="cleanup, max path: a file whose text replaces the system prompt, to score a rewrite")
    from .control import LEVELS
    p.add_argument("--level", choices=LEVELS, default="full",
                   help="cleanup, model paths: the cleanup level to score (light adds its hint, raw never asks the model)")
    p.add_argument("--instructions", help="cleanup, model paths: a cleanup-instructions file to score, as the app would read it")
    p = sub.add_parser("bench", help="benchmark the cleanup stage on a public test pack (--e2e: the whole chain)")
    if (sys.argv[1:] if argv is None else argv)[:1] == ["bench"]:
        from . import bench     # only `dictum bench` pays for (or can break on) the bench module

        bench.add_arguments(p)
    # developer tools
    p = sub.add_parser("transcribe", help="developer: transcribe a 16 kHz mono WAV")
    p.add_argument("wav")
    p = sub.add_parser("clean", help="developer: run the cleanup on a piece of text")
    p.add_argument("text")
    p.add_argument("--app", default="Terminal")
    p = sub.add_parser("live-check", help="developer: replay a WAV through live typing and report WER and lag")
    p.add_argument("wav")
    p.add_argument("--min-new", type=float, default=0.4)
    p.add_argument("--left", type=float, default=2.0)
    sub.add_parser("probe-hotkey", help="developer: print what the hotkey state machine sees for fn and right ⌘")
    p = sub.add_parser("paste-test", help="developer, types into the focused app: paste text after a delay")
    p.add_argument("text")
    p.add_argument("--delay", type=float, default=3.0)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("type-demo", help="developer, types into the focused app: type text at speech pace")
    p.add_argument("text")
    p.add_argument("--delay", type=float, default=3.0)
    p.add_argument("--wps", type=float, default=2.5)
    p = sub.add_parser("edit-demo", help="developer, types into the focused app: type a sentence, then fix "
                       "it in place as live typing does")
    p.add_argument("--delay", type=float, default=4.0)
    p.add_argument("--key-ms", type=float, default=None, help="pause per key (default: config)")
    p.add_argument("--chunked", action="store_true", help="type fixes 20 chars per event (default: config)")
    # For the Dictum window (macapp/): one JSON read, and one validated setting change. Without a
    # help line argparse leaves them out of the list.
    sub.add_parser("app-data")
    p = sub.add_parser("app-set")
    p.add_argument("key")
    p.add_argument("value")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    cmd = args.cmd or "run"

    if cmd == "teach":        # before any other import: this runs from other tools, and must be quick
        from .config import Config
        from .learn import Dictionary

        dictionary = Dictionary(Config.load().dictionary_file())
        if args.remove:
            print("removed" if dictionary.remove(args.term) else "not in the dictionary")
        else:
            try:
                print(dictionary.teach(args.term, args.heard))
            except ValueError as e:
                sys.exit(f"not taught: {e}")
        return

    if cmd == "app-data":
        import json

        from .appdata import app_data

        print(json.dumps(app_data(), ensure_ascii=False))
        return

    if cmd == "app-set":
        from .appdata import set_setting

        try:
            set_setting(args.key, args.value)
        except ValueError as e:
            sys.exit(f"not changed: {e}")
        return

    if cmd == "update":       # before the heavy imports, like teach: it must be quick
        from . import update

        sys.exit(update.run_cli(update.repo_root(), check_only=args.check, yes=args.yes))

    if cmd == "run":
        from .app import run_app

        run_app()

    elif cmd == "check":
        from . import permissions

        from .config import Config

        ok = permissions.check_all(hotkey=Config.load().hotkey_key)
        from . import doctor

        doctor.report(mic=args.mic)
        sys.exit(0 if ok else 1)

    elif cmd == "setup-ane":
        from . import asrhelper
        from .config import Config

        cfg = Config.load()
        stt_model = cfg.stt_model.lower()
        model = stt_model if stt_model in asrhelper.ANE_MODELS else asrhelper.ANE_MODEL
        apple = args.apple or cfg.stt_backend == "apple"
        sys.exit(asrhelper.setup_helper(model, cfg.stt_ane_helper, apple=apple, locale=cfg.stt_locale))

    elif cmd == "probe-hotkey":
        _probe()

    elif cmd == "transcribe":
        from .config import Config
        from .transcriber import load_wav, make_transcriber

        cfg = Config.load()
        t = make_transcriber(cfg.stt_backend, cfg.stt_model, quantize_bits=cfg.stt_quantize_bits,
                             helper=cfg.stt_ane_helper, locale=cfg.stt_locale)
        audio = load_wav(args.wav)
        t0 = time.monotonic()
        t.load()
        t_load = time.monotonic() - t0
        t0 = time.monotonic()
        text = t.transcribe(audio)
        print(f"[load {t_load:.1f}s, transcribe {time.monotonic() - t0:.2f}s]")
        print(text)

    elif cmd == "clean":
        from .cleaner import Cleaner, regex_clean
        from .config import Config

        cfg = Config.load()
        cleaner = Cleaner(cfg)
        t0 = time.monotonic()
        out = cleaner.clean(args.text, app_name=args.app)
        print(f"[tier={cleaner.last_tier}, {time.monotonic() - t0:.2f}s]")
        print(out)
        if cleaner.last_tier != "regex":
            print(f"[regex tier would give]\n{regex_clean(args.text)}")

    elif cmd == "paste-test":
        from .config import Config
        from .injector import inject

        cfg = Config.load()
        if not args.dry_run:
            print(f"focus the target app — pasting in {args.delay:.0f}s…")
            time.sleep(args.delay)
        ops = inject(args.text, method=cfg.injection_method,
                     restore_delay_ms=cfg.restore_delay_ms, dry_run=args.dry_run)
        print("\n".join(ops))

    elif cmd == "live-check":
        _live_check(args)

    elif cmd == "eval":
        _eval(args)

    elif cmd == "bench":
        from . import bench

        bench.run(args)

    elif cmd == "stats":
        _stats(args)

    elif cmd == "history":
        _history(args)

    elif cmd == "meetings":
        _meetings(args)

    elif cmd == "levels":
        from . import micquality
        from .config import Config
        from .history import History

        print(micquality.levels_summary(micquality.collect_levels(
            History(keep_audio=Config.load().history_keep_audio), args.days)))

    elif cmd == "type-demo":
        _type_demo(args)
    elif cmd == "edit-demo":
        _edit_demo(args)

    elif cmd == "warmup" and args.download_only:
        from .appdata import download_speech
        from .config import Config

        print(download_speech(Config.load()))

    elif cmd == "warmup":
        from .config import Config
        from .transcriber import make_transcriber

        cfg = Config.load()
        t = make_transcriber(cfg.stt_backend, cfg.stt_model, quantize_bits=cfg.stt_quantize_bits,
                             helper=cfg.stt_ane_helper, locale=cfg.stt_locale)
        print(f"loading {getattr(t, 'model_name', cfg.stt_model)} (downloads on first run)…")
        t0 = time.monotonic()
        t.load()
        print(f"model ready in {time.monotonic() - t0:.1f}s")


def _stats(args) -> None:
    from datetime import datetime

    from . import stats
    from .config import LOG_PATH
    from .history import HISTORY_DIR

    print(stats.report(LOG_PATH, HISTORY_DIR / "history.jsonl", datetime.now(),
                       None if args.all else args.days, args.typing_wpm, args.json))


def _history(args) -> None:
    """Print saved dictations that match. Read-only and silent: nothing is logged or written, and
    the text goes to this terminal only."""
    from . import history as hist

    if args.clear:
        print(f"Deleted {hist.clear()} saved file(s): your dictations and kept recordings.")
        return
    h = hist.History(hist.HISTORY_DIR, keep_audio=0)
    entries = h.recent(10 ** 6)
    if not entries:
        print("No saved dictations (history may be off: [history] enabled)", file=sys.stderr)
        return
    since = time.time() - args.days * 86400 if args.days else None
    found = hist.search(entries, text=args.search, app=args.app, since=since, limit=args.limit, raw=args.raw)
    if not found:
        print("No matching dictations.", file=sys.stderr)
        if args.app:
            print("Apps in your history: " + ", ".join(sorted({hist._CONTROL.sub(" ", str(e.app)) for e in entries if e.app})), file=sys.stderr)
        return
    print(hist.render(found, raw=args.raw))


def _meetings(args) -> None:
    """Read meeting folders on this Mac. Nothing is uploaded and nothing is inserted anywhere."""
    from . import meetings as mtg

    store = mtg.Meetings()
    if args.action == "list":
        rows = store.list()
        if not rows:
            print("No meetings yet.", file=sys.stderr)
            return
        for m in rows:
            dur = f"{m.duration_s:.0f}s" if m.duration_s is not None else "?"
            partial = " (partial)" if m.is_partial else ""
            print(f"{m.id}  {m.source:6s}  {m.status:12s}  {dur:>6s}  {m.transcript_lines} lines{partial}")
        return
    if not args.id:
        sys.exit(f"give a meeting id: dictum meetings {args.action} <id>")
    if args.action == "show":
        try:
            m = store.load_meta(args.id)
        except (OSError, ValueError) as exc:
            sys.exit(f"no such meeting: {exc}")
        print(f"{m.id}  {m.source}  {m.status}  {m.duration_s or 0:.0f}s")
        if m.error:
            print(f"error: {m.error}")
        records = store.load_transcript(args.id)
        if not records:
            print("(no transcript yet)")
        for rec in records:
            print(f"[{rec.start_s:7.1f}s] {rec.text}")
        return
    if not args.yes:
        try:
            answer = input(f"Delete meeting {args.id}? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("not deleted")
            return
    try:
        deleted = store.rm(args.id)
    except ValueError as exc:
        sys.exit(f"not deleted: {exc}")
    print("deleted" if deleted else "no such meeting")


def _eval(args) -> None:
    import json

    from . import evalset
    from .config import Config
    from .history import History

    cfg = Config.load()
    history = History(keep_audio=cfg.history_keep_audio)
    if args.what == "compare":
        if len(args.files) != 2:
            sys.exit("eval compare needs two files written by `eval stt --out`")
        a, b = (evalset.read_rows(f) for f in args.files)
        rows = evalset.compare(a, b)
        for r in rows:
            print(f"\n{r['audio']}\n  A: {r['a']}\n  B: {r['b']}\n  {'; '.join(r['diff'])}")
        print(f"\n{len(rows)} of {len(a)} clips differ")
        return
    if args.what == "cleanup":
        from . import normalize
        from .cleaner import regex_clean
        from .learn import spelled_right
        from .control import LIGHT_HINT, asks_model
        from .maxclean import parse_terms

        dict_lines = cfg.dictionary_terms()
        if args.dictionary:
            try:
                dict_lines = [t.strip() for t in open(args.dictionary, encoding="utf-8").read().splitlines()
                              if t.strip() and not t.startswith("#")]
            except OSError as e:
                sys.exit(f"cannot read --dictionary {args.dictionary}: {e}")
        terms = parse_terms(dict_lines)
        paths = {"none": lambda t: t, "regex": regex_clean,
                 "fillers": normalize.strip_fillers,
                 "tidy": lambda t: normalize.tidy(t, terms, spelled_right)}
        if args.freeze:
            evalset.write_rows(args.freeze, [{"raw": r, "final": f} for r, f in evalset.history_pairs(history, args.limit)])
            print(f"froze {len(evalset.read_rows(args.freeze))} dictations to {args.freeze}")
            return
        pairs = ([(r["raw"], r["final"]) for r in evalset.read_rows(args.pairs)] if args.pairs
                 else evalset.history_pairs(history, args.limit))
        if args.sample and args.sample < len(pairs):
            step = len(pairs) / args.sample
            pairs = [pairs[int(i * step)] for i in range(args.sample)]
        paths["rescue"] = evalset.rescue_path(pairs, terms, spelled_right)   # tidy + on-screen names as distractors
        kind, _, name = args.path.partition(":")
        closer = None
        notes = ""
        if args.instructions:
            from pathlib import Path

            from .control import read_instructions

            notes = read_instructions(Path(args.instructions).expanduser())
            if not notes:
                sys.exit(f"--instructions {args.instructions}: nothing there (missing, unreadable or only comments)")
        level_hints = {"light": LIGHT_HINT}.get(args.level, "")
        if kind in ("max", "ollama"):
            failed = [0]
            if kind == "max":
                from .config import claude_extra_installed

                if not claude_extra_installed("claude_agent_sdk"):
                    sys.exit("--path max needs the Claude add-on: uv sync --extra claude")
                from . import maxclean
                from .maxclean import MaxCleaner

                if args.prompt:
                    try:
                        maxclean.SYSTEM_PROMPT = open(args.prompt, encoding="utf-8").read().rstrip("\n") + "\n"
                    except OSError as e:
                        sys.exit(f"cannot read --prompt {args.prompt}: {e}")

                model = MaxCleaner(name or cfg.max_model, size=1, terms_source=lambda: dict_lines,
                                   instructions_source=(lambda: notes) if notes else None)
                model.start()
                deadline = time.monotonic() + 60
                while not model.ready() and time.monotonic() < deadline:
                    time.sleep(0.2)
                closer = model.close
            else:
                from .localclean import LocalCleaner

                model = LocalCleaner(name or cfg.local_model, url=cfg.local_url, terms=dict_lines,
                                     instructions_source=(lambda: notes) if notes else None)
                model.check()                      # loads it
                closer = model.unload_now
            if not model.ready():
                sys.exit(f"{args.path} did not become ready")

            def through_model(text: str) -> str:
                tidied = normalize.tidy(text, terms, spelled_right)
                if args.gate and not normalize.needs_model(tidied, terms, spelled_right, args.gate):
                    return tidied
                if not asks_model(args.level):     # the app asks no model at this level
                    return tidied
                out = model.clean(tidied, 20.0, **({"hints": level_hints} if level_hints else {}))
                if out is None:                    # timeout or a rejected reply: the app pastes the rules' text
                    failed[0] += 1
                    return tidied
                return out
            paths[args.path] = through_model
        if args.path not in paths:
            sys.exit(f"unknown cleanup path {args.path!r}; have {', '.join(paths)}, max[:MODEL], ollama:MODEL")
        outs: list[str] = []

        def recorded(text: str) -> str:
            outs.append(paths[args.path](text))
            return outs[-1]

        try:
            result = evalset.run_cleanup(recorded, pairs)
        finally:
            if closer is not None:
                closer()
        if args.out:
            evalset.write_rows(args.out, [{"raw": r, "final": f, "out": o} for (r, f), o in zip(pairs, outs)])
        if kind in ("max", "ollama"):
            result["no_reply"] = failed[0]
        print(json.dumps({"path": args.path, **result}, indent=1))
        return
    from .transcriber import make_transcriber

    if args.what == "parts":
        _eval_parts(args, cfg, history)
        return
    backend, model = args.backend or cfg.stt_backend, args.model or cfg.stt_model
    bits = cfg.stt_quantize_bits if args.bits is None else args.bits
    t = make_transcriber(backend, model, quantize_bits=bits,
                         helper=cfg.stt_ane_helper, locale=cfg.stt_locale, strict=True)
    try:
        t.load()
        refs = json.loads(open(args.refs, encoding="utf-8").read()) if args.refs else {}
        rows = evalset.run_stt(t.transcribe, history, evalset.with_audio(history, args.limit), refs)
    except RuntimeError as e:      # a measurement never silently mixes in another engine
        sys.exit(f"eval stt stopped: {e}")
    if args.out:
        evalset.write_rows(args.out, rows)
    model = getattr(t, "model_name", model)     # the one actually loaded
    print(json.dumps({"backend": backend, "model": model, "bits": bits, **evalset.stt_summary(rows)}, indent=1))


def _nonempty(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return value


def _limit(value: str) -> int:
    n = int(value)
    if not 1 <= n <= 10000:
        raise argparse.ArgumentTypeError("--limit must be between 1 and 10000")
    return n


def _days(value: str) -> int:
    n = int(value)
    if not 1 <= n <= 36500:
        raise argparse.ArgumentTypeError("--days must be between 1 and 36500 (or use --all)")
    return n


def _eval_parts(args, cfg, history) -> None:
    """Long recordings replayed at speaking pace, cut into parts as paste mode would, against one
    piece. --path ollama:MODEL also cleans both ways with that local model (rules first and the
    short-dictation gate, as the app does) and estimates the wait after release each way."""
    import json

    from . import evalset, normalize
    from .learn import spelled_right
    from .maxclean import parse_terms
    from .transcriber import make_transcriber

    kind, _, name = args.path.partition(":")
    if kind != "ollama" and args.path != "regex":
        sys.exit("eval parts: --path is regex (no cleanup) or ollama:MODEL")
    t = make_transcriber(args.backend or cfg.stt_backend, args.model or cfg.stt_model,
                         quantize_bits=cfg.stt_quantize_bits if args.bits is None else args.bits,
                         helper=cfg.stt_ane_helper, locale=cfg.stt_locale, strict=True)
    if not hasattr(t, "transcribe_words"):
        sys.exit("eval parts needs a speech model with word timings (fluid or parakeet), as the app does")
    print("WARNING: loads a second speech model copy; on a small Mac quit Dictum first.")
    t.load()
    clean, closer = None, None
    failed = [0]
    if kind == "ollama":
        from .cleaner import local_timeout, regex_clean
        from .localclean import LocalCleaner
        from .pipeline import CONTEXT_CHARS

        terms = parse_terms(cfg.dictionary_terms())
        model = LocalCleaner(name or cfg.local_model, url=cfg.local_url, terms=cfg.dictionary_terms())
        model.check()
        if not model.ready():
            sys.exit(f"{args.path} did not become ready")
        closer = model.unload_now

        def clean(text: str, context: str = "", gate: bool = True) -> tuple[str, bool]:
            """As the app cleans one piece: rules, the short-dictation gate (whole dictations
            only), the local model with the app's time limit, and the rules' text if it fails
            (False: the app would not keep such a part)."""
            tidied = normalize.tidy(text, terms, spelled_right)
            limit = cfg.skip_model_max_words
            if gate and limit and not normalize.needs_model(tidied, terms, spelled_right, limit):
                return tidied, True
            out = model.clean(tidied, local_timeout(tidied), context=context[-CONTEXT_CHARS:])
            if out is None:
                failed[0] += 1
                return regex_clean(tidied), False
            return out, True
    try:
        rows = evalset.run_parts(t, history, evalset.with_audio(history, args.limit),
                                 min_seconds=args.min_seconds, clean=clean)
    finally:
        if closer is not None:
            closer()
    if args.out:
        evalset.write_rows(args.out, rows)
    print(json.dumps({"backend": args.backend or cfg.stt_backend, "path": args.path,
                      **evalset.parts_summary(rows), "no_reply": failed[0]}, indent=1))


def _live_check(args) -> None:
    import numpy as np

    from . import live
    from .config import Config
    from .transcriber import load_wav, make_transcriber

    print("WARNING: loads a second model copy — on an 8 GB Mac quit dictum first.")
    cfg = Config.load()
    t = make_transcriber(cfg.stt_backend, cfg.stt_model, quantize_bits=cfg.stt_quantize_bits,
                             helper=cfg.stt_ane_helper, locale=cfg.stt_locale)
    t.load()
    audio = load_wav(args.wav)
    res = live.simulate(t, audio, min_new_s=args.min_new, left_context_s=args.left)
    p50, p95 = live.lag_stats(res["full_words"], res["words"], res["release_t"])
    dur = len(audio) / live.SR
    before = [w for w in res["words"] if w[1] < res["release_t"]]
    pct = 100 * len(before) / max(len(res["words"]), 1)
    print(f"full: {res['full']}\nlive: {res['live']}")
    print(f"WER live vs full: {live.wer(res['full'], res['live']) * 100:.1f}%")
    print(f"commit lag p50/p95: {p50:.2f}s / {p95:.2f}s (virtual clock)")
    first = res["words"][0][1] if res["words"] else float("nan")
    print(f"first word at {first:.2f}s, audio {dur:.1f}s, release->final {res['release_to_final_s']:.2f}s")
    ps = res["pass_s"]
    print(f"passes {res['passes']}, pass compute p50 {np.percentile(ps, 50):.2f}s max {max(ps):.2f}s")
    print(f"{pct:.0f}% of words committed before release")


def _type_demo(args) -> None:
    """MANUAL ONLY: posts real keystrokes into whatever app is focused."""
    from . import injector
    from .live import LiveSession, TextAssembler, Word
    from .typer import Typer

    done = threading.Event()
    typer = Typer(on_session_end=lambda s: done.set())
    typer.start()
    print(f"focus the target app — typing in {args.delay:.0f}s…")
    time.sleep(args.delay)
    session = LiveSession(0, 0, time.monotonic(), injector.frontmost_app())
    asm = TextAssembler()
    for i, word in enumerate(args.text.split()):
        text = asm.render([Word(word, 0.0, 0.0)])
        session.full_text.append(text)
        typer.feed(session, text)
        time.sleep(1.0 / args.wps)
    session.finished.set()
    typer.end(session)
    done.wait(60)


EDIT_DEMO_TYPED = ("What type of jacket should I use in Colorado weather? Specifically Denver. "
                   "During the winter month. For free diving and spearfishing. So I was thinking. "
                   "We could go to the store. And then maybe grab some food after.")
EDIT_DEMO_FIXED = ("What type of jacket should I use in Colorado weather, specifically Denver, "
                   "during the winter months for freediving and spearfishing? So I was thinking "
                   "we could go to the store and then maybe grab some food after.")


def _edit_demo(args) -> None:
    """MANUAL ONLY: posts real keystrokes into whatever app is focused."""
    from . import injector
    from .config import Config
    from .live import LiveSession
    from .polish import edit_keys, key_count, plan_edits
    from .typer import Typer

    cfg = Config.load()
    key_s = (args.key_ms if args.key_ms is not None else cfg.edit_key_ms) / 1000
    chunked = args.chunked or cfg.chunked_insert
    typer = Typer(edit_key_s=key_s, chunked_insert=chunked)
    typer.start()
    print(f"focus a scratch text field — typing in {args.delay:.0f}s…")
    time.sleep(args.delay)
    session = LiveSession(0, 0, time.monotonic(), injector.frontmost_app())
    typer._insert(EDIT_DEMO_TYPED)                    # fast, so the demo is about the fix
    session.screen = EDIT_DEMO_TYPED
    time.sleep(1.0)
    edits = plan_edits(EDIT_DEMO_TYPED, EDIT_DEMO_FIXED)
    ops = edit_keys(EDIT_DEMO_TYPED, edits)
    done, box = threading.Event(), []
    t0 = time.monotonic()
    first = edits[0].start
    typer.replace(session, edits, region_start=first, region=EDIT_DEMO_TYPED[first:edits[-1].end],
                  snap_len=len(EDIT_DEMO_TYPED), abort=lambda: None,
                  on_done=lambda r: (box.append(r), done.set()))
    done.wait(30)
    ms = (time.monotonic() - t0) * 1000
    print(f"result={box[0] if box else 'timeout'} edits={len(edits)} keys={key_count(ops)} "
          f"apply={ms:.0f}ms key_ms={key_s * 1000:g} chunked={chunked}")
    print("the field should now read exactly:")
    print(EDIT_DEMO_FIXED)


def _probe() -> None:
    """Watch BOTH candidate hotkeys so the fallback key is validated before
    anything is built on fn."""
    import queue
    import threading

    from .controller import Controller
    from .hotkey import HotkeyListener
    from .recorder import NoopRecorder
    from .state import AppState

    print("probe: hold/tap fn and right-cmd; fn+arrow must print COMBO not RECORDING. Ctrl-C to quit.")
    threads = []
    for key in ("fn", "right_cmd"):
        events_q: queue.Queue = queue.Queue()
        state = AppState()
        state.ready = True
        state.sounds_enabled = False
        listener = HotkeyListener(events_q, key=key)
        ok = listener.start()
        print(f"[{key}] tap={'OK' if ok else 'FAILED — grant Input Monitoring'}")
        if not ok:
            continue

        def on_job(audio, app, gen, key=key) -> None:
            print(f"[{key}] RELEASE → job: {len(audio) / 16000:.2f}s audio, app={app}, gen={gen}")

        ctl = Controller(events_q, NoopRecorder(), on_job, state,
                         forward_keydowns=listener.forward_keydowns)
        _patch_probe_logging(ctl, key)
        th = threading.Thread(target=ctl.run, daemon=True)
        th.start()
        threads.append(th)
    if not threads:
        sys.exit(1)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nbye")


def _patch_probe_logging(ctl, key: str) -> None:
    """Wrap state transitions with prints without touching controller code."""
    armed, combo, recording = ctl._armed, ctl._combo, ctl._recording

    def _armed_p(pressed_at):
        print(f"[{key}] ARMED")
        return armed(pressed_at)

    def _combo_p():
        print(f"[{key}] COMBO — discarded")
        return combo()

    def _recording_p(started_at):
        print(f"[{key}] RECORDING")
        return recording(started_at)

    ctl._armed, ctl._combo, ctl._recording = _armed_p, _combo_p, _recording_p


if __name__ == "__main__":
    main()
