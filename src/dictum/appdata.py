"""What the Dictum window (macapp/) shows and changes.

`dictum app-data` prints everything the window shows as one JSON object, and
`dictum app-set KEY VALUE` changes one setting through Config. The window never reads or
writes Dictum's files itself, so the rules for them stay in one place: here and in the
modules this calls. Everything apart from app-set only reads.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path

from . import config as config_mod
from .config import Config, speech_model
from .control import LEVELS
from .overlay import POSITIONS
from .spoken import RULE_NAMES

# Window key -> (Config attribute, the values it may take; None = on/off).
SETTINGS: dict[str, tuple[str, tuple[str, ...] | None]] = {
    "hotkey": ("hotkey_key", ("fn", "right_cmd")),
    "typing": ("injection_method", ("paste", "live")),
    "hands_free": ("hands_free", None),
    "press_enter": ("press_enter", None),
    "speech": ("stt_backend", ("fluid", "fluid-clean", "parakeet")),
    "cleanup": ("cleanup_enabled", None),
    "cleanup_backend": ("cleanup_backend", ("local", "max", "api")),
    "in_parts": ("paste_in_parts", None),
    "read_screen": ("read_screen", None),
    "overlay": ("overlay", None),
    "overlay_words": ("overlay_words", None),
    "theme": ("overlay_theme", ("aurora", "ember", "mint", "mono")),
    "sounds": ("sounds", None),
    "mute": ("mute_while_dictating", None),
    "keep_mic_on": ("keep_mic_on", None),
    "history": ("history_enabled", None),
    "cleanup_level": ("cleanup_level", LEVELS),
    "raw_shift": ("raw_shift", None),
    "generate": ("generate", None),
    "pill_position": ("pill_position", POSITIONS),
    "crash_recovery": ("crash_recovery", None),
    "mic_warnings": ("mic_warnings", None),
    "menu_stats": ("menu_stats", None),
    # the spoken-formatting rules; each is a [format] switch, on or off as the file says
    **{f"fmt_{name}": (f"format_{name}", None) for name in RULE_NAMES},
}
SPEECH_NAMES = {
    "fluid": "Fluid Speech Pro",
    "fluid-clean": "Fluid Speech Pro, without fillers",
    "parakeet": "Parakeet (English)",
    "parakeet-ane": "Parakeet on the Neural Engine",      # set in the config file; `dictum setup-ane`
    "apple": "Apple's speech engine",                      # likewise, macOS 26
    "whispercpp": "Whisper",
}
SPEECH_SIZES_GB = {"fluid": 0.8, "fluid-clean": 0.8, "parakeet": 2.5}
RECENT = 100


def settings(cfg: Config) -> dict:
    return {key: getattr(cfg, attr) for key, (attr, _) in SETTINGS.items()}


def choices(cfg: Config) -> dict[str, list[str]]:
    """The values each picker offers. A value set by hand in the config file is offered too,
    so the window never shows a setting as something it isn't."""
    out = {}
    for key, (attr, options) in SETTINGS.items():
        if options is not None:
            current = getattr(cfg, attr)
            out[key] = list(options) + ([current] if current not in options else [])
    return out


def set_setting(key: str, value: str) -> None:
    """One validated change, saved to the config file. Raises ValueError for an unknown key
    or a value the setting doesn't take; nothing is written then."""
    if key not in SETTINGS:
        raise ValueError(f"unknown setting {key!r}")
    attr, options = SETTINGS[key]
    if options is None and value not in ("true", "false"):
        raise ValueError(f"{key} takes true or false")
    if options is not None and value not in options:
        raise ValueError(f"{key} takes one of: {', '.join(options)}")
    cfg = Config.load()
    if cfg.config_error:
        raise ValueError(f"not saved: config.toml has a syntax error ({cfg.config_error}); fix it, then try again")
    setattr(cfg, attr, value == "true" if options is None else value)
    cfg.save()
    if key == "history" and value == "false":     # off means nothing stays on this Mac
        from . import history
        history.clear()


def speech_files(backend: str, bits: int) -> list[str] | None:
    """The files a speech backend loads from its Hugging Face repository (None: not from one)."""
    if backend in ("fluid", "fluid-clean"):
        # its repository has 8-bit and full weights only; any other width loads the 8-bit ones
        files = ["config.json", "model.safetensors" if bits == 0 else "model.8bit.safetensors"]
        return files + (["clean-mode.safetensors"] if backend == "fluid-clean" else [])
    if backend == "parakeet":
        return ["config.json", "model.safetensors"]
    return None


def downloaded(backend: str, model: str, bits: int) -> bool | None:
    """Whether the speech model's files are on this Mac (None: can't tell, e.g. Whisper)."""
    if Path(model).expanduser().exists():
        return True
    files = speech_files(backend, bits)
    if files is None:
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    return all(isinstance(try_to_load_from_cache(model, name), str) for name in files)


def stay_offline(backend: str, model: str, bits: int) -> bool:
    """Once the speech model is on this Mac, loading it must not ask huggingface.co anything
    (that sends the IP address and the model name, and would fetch a newer revision of the
    weights unasked). The launcher app already runs with HF_HUB_OFFLINE=1; this does the same for a
    terminal run. huggingface_hub reads the variable once when it is imported, so its own
    constant is set as well. A model that is not downloaded yet stays online: warmup needs it."""
    if downloaded(backend, model, bits) is not True:
        return False
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub import constants

    constants.HF_HUB_OFFLINE = True
    return True


def download_speech(cfg: Config) -> str:
    """Fetch the configured speech model's files without loading it, so the running Dictum
    is never joined by a second copy in memory. Returns what happened, in a few words."""
    model = speech_model(cfg.stt_backend, cfg.stt_model)
    files = speech_files(cfg.stt_backend, cfg.stt_quantize_bits)
    if files is None or Path(model).expanduser().exists():
        return f"nothing to download for {cfg.stt_backend}"
    from huggingface_hub import snapshot_download

    snapshot_download(model, allow_patterns=files)
    return f"downloaded {model}"


def speech(cfg: Config) -> dict:
    model = speech_model(cfg.stt_backend, cfg.stt_model)
    # every model the picker offers, so the window can say which one would need a download
    options = {backend: {"downloaded": downloaded(backend, speech_model(backend, cfg.stt_model),
                                                  cfg.stt_quantize_bits),
                         "size_gb": SPEECH_SIZES_GB.get(backend)}
               for backend in choices(cfg)["speech"]}
    return {"backend": cfg.stt_backend, "name": SPEECH_NAMES.get(cfg.stt_backend, cfg.stt_backend),
            "model": model, "size_gb": SPEECH_SIZES_GB.get(cfg.stt_backend),
            "downloaded": downloaded(cfg.stt_backend, model, cfg.stt_quantize_bits), "options": options}


def dictionary(cfg: Config) -> list[dict]:
    from .maxclean import parse_terms

    return [{"term": term, "heard": heard} for term, heard in parse_terms(cfg.dictionary_terms())]


def recent(cfg: Config, history_path: Path | None = None, n: int = RECENT) -> list[dict]:
    """The latest dictations, newest first: when, in which app, and what ended up on screen."""
    if not cfg.history_enabled:
        return []
    if history_path is None:
        from .history import HISTORY_DIR
        history_path = HISTORY_DIR / "history.jsonl"
    try:
        lines = history_path.read_bytes().splitlines()
    except OSError:
        return []
    out: list[dict] = []
    for line in reversed(lines):
        if len(out) == n:
            break
        try:
            entry = json.loads(line)
            text = (entry.get("final") or entry.get("raw") or "").strip()
            if text:
                out.append({"at": float(entry["at"]), "app": str(entry.get("app", "")), "text": text})
        except (ValueError, TypeError, KeyError, AttributeError):
            continue      # one torn line must not lose the rest
    return out


def log_tail(path: Path, since: datetime, block: int = 1 << 20) -> list[str]:
    """The lines of the log from `since` on (a little more is fine), read from the end. The log
    is never rotated, so reading all of it every few seconds would cost more each month."""
    from . import stats

    try:
        with open(path, "rb") as f:
            pos = f.seek(0, 2)
            data = b""
            while pos > 0:
                step = min(block, pos)
                pos -= step
                f.seek(pos)
                data = f.read(step) + data
                lines = data.split(b"\n")
                complete = lines[1:] if pos > 0 else lines      # the first line may be cut in half
                for raw in complete:
                    m = stats.LINE.match(raw.decode("utf-8", "replace"))
                    stamp = stats._stamp(m.group(1)) if m else None
                    if stamp is not None:
                        if stamp < since:
                            return [x.decode("utf-8", "replace") for x in complete]
                        break               # the oldest line of ours here is inside the window: read on
            return [x.decode("utf-8", "replace") for x in data.split(b"\n")]
    except OSError:
        return []


def week_stats(now: datetime | None = None) -> dict | None:
    """The past seven days, from the end of the log and the history, with the current streak and
    the share of dictations edited by hand afterwards (when the log has edit checks). The streak
    needs more than the week's log only once it is a week long: then the log is read back as far
    as the menu's own streak goes (stats.DIGEST_DAYS), so it is never cut off at the week."""
    from . import stats
    from .history import HISTORY_DIR

    now = now or datetime.now()
    try:
        lines = log_tail(config_mod.LOG_PATH, now - timedelta(days=7, minutes=1))
        saved = stats.parse_history(stats._read(HISTORY_DIR / "history.jsonl"))
        result = stats.compute(stats.parse_log(lines), saved, now, 7, 40.0, stats.parse_edit_checks(lines))
        if result.get("streak", {}).get("current", 0) >= 7:
            wide = log_tail(config_mod.LOG_PATH, now - timedelta(days=stats.DIGEST_DAYS))
            days = {d.at.date() for d in stats.parse_log(wide) if d.at <= now}
            days |= {h.at.date() for h in saved if h.at <= now}
            current, longest = stats.streak(days, now.date())
            result["streak"] = {"current": current, "longest": longest}
        return json.loads(json.dumps(result))
    except Exception:  # noqa: BLE001 - the window shows everything else without stats
        return None


def version() -> str:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as package_version

    try:
        return package_version("dictum")
    except PackageNotFoundError:
        return "0.1.0"


def app_data() -> dict:
    from . import doctor

    cfg = Config.load()
    # no local model (rules only, the default under 12 GB): nothing to ask Ollama, as in `dictum check`
    models = doctor.ollama_models(cfg.local_url, timeout=0.5) if cfg.local_model else None
    return {
        "version": version(),
        "settings": settings(cfg),
        "choices": choices(cfg),
        "speech": speech(cfg),
        "local_model": cfg.local_model,    # "" = no model on this Mac: cleanup is by rules only
        "cleanup": doctor.cleanup_status(cfg, models, doctor.claude_cli(), Config.api_key() is not None),
        "dictionary": dictionary(cfg),
        "recent": recent(cfg),
        "stats": week_stats(),
        "generated_at": time.time(),
    }
