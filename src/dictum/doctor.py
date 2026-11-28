"""`dictum check` after the permissions (permissions.check_all): cleanup, the speech helper and
the microphone, one section each, every line as `label : what is so` (line()).

Dictum works with none of the cleanup paths (speech-to-text and the rule-based tidying are local
and need nothing), so this part never fails the check. It tells a new user what they have and
what to do."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .config import LOCAL_MODEL_SMALL, Config, claude_extra_installed, default_local_model

LABEL_W = 19        # every line of `dictum check`: "label" padded to this, then " : "


def line(label: str, text: str) -> str:
    return f"{label:<{LABEL_W}} : {text}"


def ollama_models(url: str, timeout: float = 1.0) -> list[str] | None:
    """Names of the models Ollama has pulled, or None if it isn't answering."""
    try:
        from .localclean import local_urlopen

        with local_urlopen(url.rstrip("/") + "/api/tags", timeout=timeout) as r:
            return [str(m.get("name", "")) for m in json.load(r).get("models", [])]
    except Exception:  # noqa: BLE001 - not running, not Ollama, or an odd reply: all "not answering"
        return None


def has_model(name: str, models: list[str]) -> bool:
    """Ollama lists an untagged model as "name:latest"."""
    return name in models or (":" not in name and f"{name}:latest" in models)


def claude_cli() -> str | None:
    from .maxclean import claude_bin

    path = claude_bin()
    return path if Path(path).is_file() and os.access(path, os.X_OK) else None


def rules_only_detail(cfg: Config) -> str:
    """One line for a setup that cleans by rules alone, and how to add a model later."""
    add = (f"To add a model: run `ollama pull {LOCAL_MODEL_SMALL}` and put its name in "
           "[cleanup] local_model in config.toml.")
    rules = "text is tidied by rules (fillers, your dictionary, formatting)"
    if not cfg.cleanup_enabled:
        return f"AI cleanup is off: {rules}"
    if cfg.cleanup_level == "raw":
        return f"the Raw level asks no model: {rules}"
    why = ("That is the setup for a Mac with under 12 GB of memory." if default_local_model() == ""
           else "[cleanup] local_model is empty in config.toml.")
    return f"no local model: {rules}. {why} {add}"


def rules_intended(cfg: Config) -> bool:
    """Rules alone are the intended setup: AI Cleanup is off, the level is Raw, or there is no
    local model and nothing else was chosen to clean (a Claude or API backend with no model is a
    setup that still needs something, so it is reported as one)."""
    return (not cfg.cleanup_enabled or cfg.cleanup_level == "raw"
            or (not cfg.local_model and cfg.cleanup_backend == "local"))


def cleanup_status(cfg: Config, models: list[str] | None, claude: str | None,
                   has_key: bool) -> dict[str, dict]:
    """Each cleanup path: whether it is ready, and what to tell the user about it. "rules" is
    there, ready, whenever rules alone are the intended setup (no local model, AI Cleanup off, or
    the Raw level): that is a working setup, not a problem."""
    ready = []
    if not cfg.local_model:
        local = rules_only_detail(cfg)
    elif cfg.polish_backend != "local":
        local = 'off ([cleanup] polish_backend is not "local")'
    elif models is None:
        local = (f"not ready: Ollama isn't running (nothing answers at {cfg.local_url}). "
                 f"Install it from https://ollama.com/download if you haven't, open it, then run `ollama pull {cfg.local_model}`")
    elif not has_model(cfg.local_model, models):
        local = f"not ready: run `ollama pull {cfg.local_model}`"
    else:
        local = f"OK ({cfg.local_model})"
        ready.append("local")
    if cfg.cleanup_backend != "max":
        sub = 'off ([cleanup] backend is not "claude-code")'
        if cfg.cleanup_backend == "local":
            sub = 'off ([cleanup] backend = "local": nothing is sent to a cloud model)'
    elif not claude_extra_installed("claude_agent_sdk"):
        sub = "not ready: the Claude add-on isn't installed (`uv sync --extra claude`)"
    elif claude is None:
        sub = "not ready: the `claude` command (Claude Code) isn't installed"
    else:
        sub = f"OK if Claude Code is logged in ({claude})"
        ready.append("claude")
    if cfg.cleanup_backend == "api":
        key = "OK" if has_key else "not ready: no key in ANTHROPIC_API_KEY or ~/.config/dictum/anthropic_key"
        if has_key and not claude_extra_installed("anthropic"):
            key = "not ready: the Claude add-on isn't installed (`uv sync --extra claude`)"
        elif has_key:
            ready.append("api")
    else:
        key = ("found, not used" if has_key else "none") + ' (only used when [cleanup] backend = "api")'
    status = {"local": {"ready": "local" in ready, "detail": local},
              "claude": {"ready": "claude" in ready, "detail": sub},
              "api": {"ready": "api" in ready, "detail": key}}
    if rules_intended(cfg):
        status["rules"] = {"ready": True, "detail": rules_only_detail(cfg)}
    return status


def cleanup_lines(cfg: Config, models: list[str] | None, claude: str | None, has_key: bool) -> list[str]:
    """One line per cleanup path, then what to do if none is ready."""
    status = cleanup_status(cfg, models, claude, has_key)
    ready = [name for name, path in status.items() if path["ready"] and name != "rules"]
    lines = [line("local model", status["local"]["detail"]),
             line("Claude Code", status["claude"]["detail"]),
             line("API key", status["api"]["detail"])]
    if not cfg.cleanup_enabled:
        lines.append("→ AI cleanup is switched off in the config; text is tidied by rules only.")
    elif cfg.cleanup_level == "raw":
        lines.append('→ [cleanup] level is "raw": no model is asked; text is tidied by rules only.')
    elif not cfg.local_model and not ready and rules_intended(cfg):
        lines.append("→ Rules only is a working setup: Dictum types what you say and tidies it by "
                     "rules (fillers, your dictionary, spoken punctuation).")
    elif not ready:
        lines.append("→ No AI cleanup is set up. Dictum still types what you say and tidies it by rules "
                     "(fillers, your dictionary, spoken punctuation).\n  For full cleanup set up one of: "
                     "a local model in Ollama, a logged-in Claude Code, or an Anthropic API key. "
                     "See the README.")
    return lines


DICTIONARY_WARN_TERMS = 300         # past this, every dictation carries a lot of names
DICTIONARY_PROMPT_CHARS = 24000     # about 7k tokens: near the local model's 8192-token window


def dictionary_lines(lines: list[str]) -> list[str]:
    """A warning when the dictionary is big, else []. `lines` are the dictionary file's lines
    (comments and blanks are not terms). Only a printed note: nothing about the output changes."""
    entries = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    n = len(entries)
    if n <= DICTIONARY_WARN_TERMS:
        return []
    with_aliases = sum(1 for ln in entries if "=" in ln and ln.partition("=")[2].strip())
    out = [line("dictionary", f"{n} terms ({with_aliases} with misheard forms). Past about "
                f"{DICTIONARY_WARN_TERMS}, every dictation carries all of them (the local model reads "
                "every term; Claude Code, if you turn it on, every misheard form too), which slows "
                "cleanup and makes a wrong swap likelier. Remove what you no longer say: menu > "
                "Dictionary > Edit Dictionary…, or `dictum teach TERM --remove`.")]
    from .maxclean import build_system

    size = len(build_system(entries, mishearings=False))
    if size > DICTIONARY_PROMPT_CHARS:
        out.append(line("prompt size", f"about {size:,} characters with these terms; past about "
                        f"{DICTIONARY_PROMPT_CHARS:,} the local model may silently drop the start of its prompt."))
    return out


def mic_report(cfg: Config, test_clip: bool = False) -> list[str]:
    """The input device and what may hurt accuracy. Reads the device list and the system input
    volume; opens the microphone only when asked to record a test clip (`dictum check --mic`)."""
    from . import micquality
    from .recorder import pick_input_device

    try:
        import sounddevice as sd

        idx = pick_input_device(cfg.input_device)
        info = sd.query_devices(idx if idx is not None else sd.default.device[0])
        name, rate = str(info["name"]), float(info["default_samplerate"])
    except Exception:  # noqa: BLE001 - no audio devices, or PortAudio unavailable
        return [line("input device", "unknown (could not read the audio devices)")]
    level, failed = None, ""
    if test_clip:
        print("\nSay a sentence for 3 seconds…")
        try:
            level = micquality.measure(micquality.record_test_clip(idx))
        except Exception as e:  # noqa: BLE001
            failed = line("input level", f"could not record a test clip ({e})")
    lines = micquality.mic_lines(name, micquality.input_kind(name, idx, rate), rate,
                                 micquality.input_volume(), cfg.keep_mic_on, level)
    return lines + [failed] if failed else lines


def section(title: str, lines: list[str]) -> None:
    """A heading and its lines, after a blank line; nothing at all when there are no lines."""
    if lines:
        print(f"\n{title}")
        for text in lines:
            print(text)


def report(mic: bool = False) -> None:
    """The sections after Permissions: Cleanup (with the dictionary's size), Speech (only for the
    backends that need the dictum-asr helper) and Microphone."""
    cfg = Config.load()
    if cfg.config_error:
        section("Settings file", [line("config.toml", f"can't be read: {cfg.config_error}."),
                                  line("", "Dictum is running on the defaults, with History and crash recovery off "
                                       "for this run, and will not change the file until the mistake is fixed.")])
    models = ollama_models(cfg.local_url) if cfg.local_model else None    # no model: nothing to ask Ollama
    lines = cleanup_lines(cfg, models, claude_cli(), Config.api_key() is not None)
    try:
        lines += dictionary_lines(cfg.dictionary_terms())
    except Exception:  # noqa: BLE001 - an unreadable dictionary never fails the check
        pass
    section("Cleanup", lines)
    from .asrhelper import doctor_lines

    section("Speech", doctor_lines(cfg))
    section("Microphone", mic_report(cfg, test_clip=mic))
