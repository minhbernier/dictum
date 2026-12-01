"""Config: TOML at ~/.config/dictum/config.toml, auto-created with defaults."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import tempfile
import tomllib
import copy
import fcntl
from dataclasses import dataclass, field, fields
from pathlib import Path

from . import control
from . import spoken
from .focus import UNVERIFIED_APPS      # the default of [cleanup] polish_unverified_apps
from .overlay import POSITIONS, THEMES

log = logging.getLogger("dictum")

CONFIG_DIR = Path("~/.config/dictum").expanduser()
CONFIG_PATH = CONFIG_DIR / "config.toml"
KEY_PATH = CONFIG_DIR / "anthropic_key"
# The config file names its other files with "~", as a person would. The defaults are read from
# CONFIG_DIR (dictionary_file(), instructions_file(), snippets_file()), so a test that moves
# CONFIG_DIR never reads the real ones. Other modules look these paths up here when they use
# them (config.LOG_PATH, not a copy taken at import), for the same reason.
DEFAULT_DICTIONARY_PATH = "~/.config/dictum/dictionary.txt"
DEFAULT_INSTRUCTIONS_PATH = "~/.config/dictum/instructions.md"
LOG_PATH = Path("~/Library/Logs/dictum.log").expanduser()
# The config file says "claude-code"; the code calls that backend "max" (its first name, after
# the Claude Max plan). Both spellings load; the file is always written with the clear one.
BACKEND_SPELLINGS = {"claude-code": "max"}
API_MODEL = "claude-sonnet-5-5"        # [cleanup] model: the api backend's model
FLUID_MODEL = "FluidVoice-Labs/fluid-speech-pro-mlx"   # [stt] model: the default backend's model
PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"
WHISPER_MODEL = "large-v3-turbo"


_ANE_NAMES = ("ultra", "v3", "v2")     # [stt] model values of the parakeet-ane backend (asrhelper.ANE_MODELS)


def speech_model(backend: str, model: str) -> str:
    """The model a speech backend really loads. When someone changes only the [stt] backend
    line, the model line still names the old backend's model: each backend then uses its own
    default instead of failing to load it. A local file or folder is always kept."""
    name, local = model.lower(), Path(model).exists()
    if backend == "parakeet":
        return PARAKEET_MODEL if ("fluid" in name or name in _ANE_NAMES) and not local else model
    if backend in ("fluid", "fluid-clean"):
        return model if ("fluid" in name or local) and name not in _ANE_NAMES else FLUID_MODEL
    if backend == "whispercpp":
        return WHISPER_MODEL if "fluid" in name or "parakeet" in name or name in _ANE_NAMES else model
    return model


# [cleanup] local_model: the memory of this Mac decides what a new install starts with. Under
# 12 GB there is no local model, only the rules (fillers, dictionary, formatting): Dictum with
# its speech model uses about 1.3 GB, and a cleanup model next to it makes a small Mac swap. From
# 12 to 24 GB it is LOCAL_MODEL_SMALL (about 4.3 GB loaded), from 24 GB LOCAL_MODEL (measured
# 9.8 GB loaded). Measured 2026-11-21 on 520 of the author's saved dictations, words still wrong
# after cleanup: rules only 10.9%, LOCAL_MODEL_SMALL 10.2%, LOCAL_MODEL 9.1%; on an 8 GB Mac the
# small model's gain is not worth the swapping. Qwen 3.5 2B and 4B made the text worse than none.
# A local_model written in config.toml always wins, even for a smaller or a bigger Mac.
LOCAL_MODEL = "gemma4:e4b-mlx"
LOCAL_MODEL_SMALL = "gemma4:e2b-it-qat"
# The most a hands-free recording may be set to run. The window's restart waits for a dictation
# for 15 minutes (macapp/Supervisor.swift maxBusyWait) and a recording longer than that would be cut off.
HANDS_FREE_MAX_LIMIT_S = 840
RULES_ONLY_BYTES = 12 * 2**30
SMALL_MAC_BYTES = 24 * 2**30


def physical_memory_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError):
        return None


def default_local_model(memory_bytes: int | None = None) -> str:
    """The local cleanup model a new install starts with, by how much memory this Mac has:
    "" (no model, rules only) under 12 GB."""
    if memory_bytes is None:
        memory_bytes = physical_memory_bytes()
        if memory_bytes is None:
            return LOCAL_MODEL
    if memory_bytes < RULES_ONLY_BYTES:
        return ""
    return LOCAL_MODEL if memory_bytes >= SMALL_MAC_BYTES else LOCAL_MODEL_SMALL


def install_local_model(memory_bytes: int | None = None) -> tuple[str, str]:
    """What scripts/install.sh sets up, as (model, source): the [cleanup] local_model in an
    existing config.toml if it has one ("" = rules only), else the memory default. source is
    "config", "default" or "unreadable" (the file can't be parsed, so the default applies).
    Only reads: it never creates or rewrites the file, which load() does for a missing one."""
    try:
        with open(CONFIG_PATH, "rb") as f:
            raw = tomllib.load(f)
    except FileNotFoundError:
        return default_local_model(memory_bytes), "default"
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError):
        return default_local_model(memory_bytes), "unreadable"
    table = raw.get("cleanup")
    value = table.get("local_model") if isinstance(table, dict) else None
    if isinstance(value, str):
        return value.strip(), "config"
    return default_local_model(memory_bytes), "default"


def claude_extra_installed(module: str = "claude_agent_sdk") -> bool:
    """The Claude libraries are an optional extra (`uv sync --extra claude`): claude_agent_sdk
    for the claude-code backend, anthropic for the api backend."""
    import importlib.util

    return importlib.util.find_spec(module) is not None


def _spelled(backend: str) -> str:
    """How a backend is written in the config file."""
    return next((name for name, code in BACKEND_SPELLINGS.items() if code == backend), backend)


def _config_file(setting: str, default: str, name: str) -> Path:
    """A file the config names: its default spelling means CONFIG_DIR / name."""
    return CONFIG_DIR / name if setting == default else Path(setting).expanduser()


def snippets_file() -> Path:
    """snippets.txt (textrules.Snippets): no config key, always in CONFIG_DIR."""
    return CONFIG_DIR / "snippets.txt"


# The values a setting may take. Anything else in the file is logged and replaced by the default
# (Config.load), so a typo never stops Dictum from starting.
HOTKEYS = ("fn", "right_cmd", "right_option")      # hotkey.KEY_SPECS
STT_BACKENDS = ("fluid", "fluid-clean", "parakeet", "parakeet-ane", "apple", "whispercpp")   # make_transcriber
QUANTIZE_BITS = {0, 2, 3, 4, 5, 6, 8}  # what mlx nn.quantize accepts; 0 = off
CLEANUP_BACKENDS = {"max", "api", "local"}
POLISH_BACKENDS = {"local", "max"}
INJECTION_METHODS = {"live", "paste", "type"}
REDO_UNREADABLE = {"paste", "clipboard"}
LEARN_GATES = ("sound", "loose")
LEARN_NOTICES = ("pill", "notification", "both", "off")

# The file a first run writes: every setting with its default and what it does, in the order a
# dictation goes through them. Config.save() fills it in, so the file always lists every key.
_TEMPLATE = """\
# Dictum's settings: every one, with its default and what it does. Change a value, save, then
# pick Quit in the menu and start Dictum again. The menu's switches change this file themselves
# and apply at once; each rewrites the whole file, keeping every value you set (your [apps]
# entries and any keys or sections Dictum doesn't know too) but not comments you add: they are
# rewritten. A line you delete comes back with its default, and a value Dictum can't use is
# replaced by the default (the log says which). If this file has a typing mistake Dictum can't
# read, it starts on the defaults, says so with the line number, and leaves the file alone.

[hotkey]
key = {hotkey_key}                # the key you hold to dictate: "fn" | "right_cmd"
hold_threshold_ms = {hold_threshold_ms}         # a shorter press is a tap (fn shortcuts, a double-tap), not a dictation
command_key = {command_key}       # hold it and say how to rewrite the selected text; "" = off
hands_free = {hands_free}             # double-tap the key to record without holding it, tap to stop
hands_free_max_s = {hands_free_max_s}         # a hands-free recording stops after this many seconds (at most 840)
raw_shift = {raw_shift}         # hold Shift with the key to paste that one dictation exactly as heard: no cleanup, no snippets (see raw_keeps_dictionary)

[audio]
input_device = {input_device}     # "auto" pins the built-in MacBook mic; or a device's name
max_seconds = {max_seconds}               # a held recording stops after this many seconds
keep_mic_on = {keep_mic_on}       # true = the mic never rests between dictations (macOS then shows it in use all the time)
mic_warnings = {mic_warnings}   # tell me once per session when the mic is very quiet, is a Bluetooth device, or the first word may be cut off
drop_near_silent = {drop_near_silent}   # true = a clip that is almost silent is not typed even if the speech model heard words there (it makes up words on silence)
# While you talk the recording is also kept in a private file (~/.local/share/dictum/spool),
# removed once the text has landed, so after a crash the menu offers Recover Last Recording.
# Never for password fields. false = the recording stays in memory only. Also off while
# [history] enabled = false: with History off no audio outlasts its dictation.
crash_recovery = {crash_recovery}

[stt]
# The speech model. "fluid" (Fluid Speech Pro, 25 languages) | "fluid-clean" (it also drops
# fillers) | "parakeet" (English) | "parakeet-ane" (Parakeet on the Neural Engine through the
# optional dictum-asr helper, so a busy GPU doesn't slow speech) | "apple" (Apple's own engine,
# macOS 26 only) | "whispercpp". Run `dictum warmup` after changing it.
backend = {stt_backend}
model = {stt_model}   # if this names a model for a different backend, the backend above uses its own
quantize_bits = {stt_quantize_bits}           # 8 = half the RAM, same words; 0 = full bf16
ane_helper = {stt_ane_helper}           # parakeet-ane and apple only: path to the dictum-asr helper; empty = look next to the app, then in asr/.build
locale = {stt_locale}           # apple only: e.g. "en-US"; empty = your Mac's language
keep_warm_minutes = {keep_warm_minutes}       # after a dictation, keep the model out of swap this long; 0 = off

[cleanup]
# What cleans up what you said, and how much. The rules run first (fillers, stutters, your
# dictionary, spoken commands, any [format] rule you turn on); a model is asked only when
# something is left to fix, at the level below. Shift with the key skips all of it (raw_shift).
enabled = {cleanup_enabled}       # false = no model at all (the menu's AI Cleanup switch); the rules still run
level = {cleanup_level}           # "full" (grammar and wording) | "light" (the model fixes misheard words only and keeps everything else) | "raw" (never a model: fillers, spoken commands, [format] rules, snippets and the dictionary)
backend = {cleanup_backend}      # "local" (never a cloud model) | "claude-code" (your own logged-in Claude Code, as backup to the local model) | "api" (ANTHROPIC_API_KEY)
local_model = {local_model}       # the Ollama model that cleans on this Mac; "" = none, the rules only (the start under 12 GB of memory). Add one with `ollama pull gemma4:e2b-it-qat`, then put its name here
local_url = {local_url}       # where Ollama answers; while it is this Mac, no text leaves it
local_timeout_s = {local_timeout_s}         # live typing: how long the local model gets before Claude is asked
skip_model_max_words = {skip_model_max_words}   # paste mode: a dictation this short with nothing to fix is pasted without waiting for a model; 0 = always ask
drop_empty = {drop_empty}         # paste mode: a dictation of only fillers is dropped instead of pasting a lone "."; live typing has no such guard (words are typed while you talk, and taking them back out is not safe)
ai_apps_level = {ai_apps_level}   # the level for AI chat and coding apps (Claude, ChatGPT, Cursor, T3 Code, terminals); "full" = off; [apps] entries win
instructions_path = {instructions_path}   # your own notes added to the cleaning prompt (max 1500 characters; with Claude as the backend they go to Claude like the dictionary); a missing file = none
# Claude, only with backend "claude-code" or "api"
max_model = {max_model}       # the claude-code backend's model
max_pool_size = {max_pool_size}         # warm sessions kept (~150 MB each); 2 = no gap when one recycles
model = {cleanup_model}           # the api backend's model
timeout_s = {timeout_s}               # paste mode: how long Claude may take
max_tokens = {max_tokens}             # the api backend's longest reply
# Your words
dictionary_path = {dictionary_path}   # names and terms, one per line (menu: Dictionary > Edit Dictionary…)
auto_learn = {auto_learn}       # add words you correct by hand to the dictionary (only where the field can be read)
learn_gate = {learn_gate}   # "sound": learn a corrected word only if it sounds like what was heard (so rewrites aren't learned) | "loose": spelling similarity only
learn_notice = {learn_notice}   # how a learned word is announced: "pill" (a toast beside the pill; a notification when the pill is off) | "notification" | "both" | "off"
raw_keeps_dictionary = {raw_keeps_dictionary}   # a dictation pasted as heard (Shift with the key, or Redo Last As > As Heard) still gets your dictionary's spellings; false = exactly the transcript. The "raw" level always uses the dictionary: it is one of its rules
read_screen = {read_screen}      # OCR the front window for spelling hints (needs Screen Recording; only words that sound like what you said reach the fixing model)
rescue_names = {rescue_names}   # short dictations (up to 4 words): fix a misheard name to the spelling visible in the window title, the field or on screen (needs read_screen for on-screen words); never in password fields
topic_terms = {topic_terms}     # when the window is about a technical subject (math, physics, chemistry, programming, medicine, law, finance and a dozen more; read from the field, the title and the read_screen OCR, so a picture of a formula counts), that subject's terms that sound like what you said go to the fixing model as possible mishearings ("icon value" may be eigenvalue), even when the term isn't on screen
learn_screen_terms = {learn_screen_terms}     # remember the unknown words seen in your windows (a product, a drug, a library, a surname) once they have shown up on three separate occasions, and offer them the same way from then on. Kept in ~/.local/share/dictum/seen-terms.json on this Mac; messaging and mail apps are never read for it
tag_files = {tag_files}        # in VS Code-family editors, a project file's name becomes @path
press_enter = {press_enter}      # saying "press enter" as the last words sends the message
# Live typing ([injection] method = "live")
live_polish = {live_polish}       # after release, swap misheard typed words for fixed ones
polish_while_talking = {polish_while_talking}   # also fix each finished sentence while the key is still held
polish_on_release = {polish_on_release}   # fix the last sentence after release (a Return pressed meanwhile waits for it)
polish_backend = {polish_backend}     # "local" (a small model in Ollama first, ~0.5 s; stands aside for other models, then Claude if backend allows it) | "claude-code" (Claude only, ~1.4 s)
polish_punctuation = {polish_punctuation}   # also apply grammar/punctuation/capital fixes (false = words only)
polish_timeout_s = {polish_timeout_s}        # how long Claude may take for a fix
polish_unverified_apps = {polish_unverified_apps}   # fixed although their field can't be read back: they don't autocorrect, so what was typed is there
return_wait_cap_s = {return_wait_cap_s}   # a Return pressed after release never waits longer than this for a fix
# The rewrite key ([hotkey] command_key)
transform_timeout_s = {transform_timeout_s}     # how long the local model may take to rewrite a selection
generate = {generate}      # with nothing selected, write new text at the cursor from what you say (local model only)
generate_max_words = {generate_max_words}   # a longer written reply goes to the clipboard instead of being pasted
generate_context_chars = {generate_context_chars}   # how many characters before the cursor the writing model may read (local model only); 0 = none: it sees no text from the field, before or after the cursor

[styles]    # tone per kind of app: "default" | "formal" | "casual" | "very casual" | "excited"
personal = {style_personal}    # Messages, WhatsApp, Discord...
work = {style_work}            # Slack, Teams
email = {style_email}          # Mail, Gmail...
other = {style_other}          # everything else, Claude Code included

[apps]      # per app, by bundle ID or app name; wins over [styles], level and ai_apps_level: {{ style = "default|formal|casual|very casual|excited", level = "full|light|raw", method = "paste|type", block = true }}
{apps_block}

[format]    # spoken formatting, all English, all run on this Mac; symbols and times are on, the rest off until you turn them on (Settings > Formatting); they apply in paste mode only (and to Retry and Recover), not to live typing, which types the words as heard
symbols = {format_symbols}   # "twenty dollars" -> "$20", "fifteen percent" -> "15%", "fifteen point nine" -> "15.9"
times = {format_times}   # "three p m" -> "3 p.m."
dates = {format_dates}   # "november twenty first" -> "November 21"
lists = {format_lists}   # "first, a. second, b. third, c." (or one, two, three) -> a numbered list; never in a terminal
email_layout = {format_email_layout}   # in Mail, Outlook, Spark... (and Gmail or Outlook in a browser) a greeting and a sign-off get their own lines
spoken_punctuation = {format_spoken_punctuation}   # say "comma", "question mark", "quote ... unquote" to type them
technical = {format_technical}   # "main dot py" -> main.py, "john at gmail dot com" -> john@gmail.com; in code apps and terminals "user underscore id" -> user_id

[injection]
method = {injection_method}       # "paste" (on release) | "live" (types as you talk; experimental) | "type"
in_parts = {paste_in_parts}          # paste mode: finished sentences are transcribed and cleaned while you talk, so a long message lands sooner
restore_delay_ms = {restore_delay_ms}   # how long the clipboard holds the text before it is put back; unrelated to hold_threshold_ms
edit_key_ms = {edit_key_ms}          # live typing: pause per arrow/backspace when fixing words in place (0 = one burst)
chunked_insert = {chunked_insert}     # live typing: up to 20 chars per key event (some apps keep only the first)

[history]
enabled = {history_enabled}       # keep past dictations in ~/.local/share/dictum (this Mac only)
keep_audio = {history_keep_audio}        # recordings kept for "Retry Last Recording"; 0 = none
redo_unreadable = {redo_unreadable}   # menu "Redo Last As" where Dictum can't read the field (VS Code, terminals): "paste" at the cursor | "clipboard" only

[ui]
overlay = {overlay}     # a floating pill on screen while you hold the key (see pill_position)
overlay_theme = {overlay_theme}   # the pill's bar colours: "aurora" | "ember" | "mint" | "mono"
overlay_words = {overlay_words}   # paste mode: show the words heard so far beside the pill (never in a password field)
pill_position = {pill_position}   # where the pill sits on the screen under the mouse: "bottom" | "top" (the words and toasts then show below it)
sounds = {sounds}         # a sound when recording starts and stops
mute_while_dictating = {mute_while_dictating}   # mute other audio while you dictate
menu_stats = {menu_stats}   # show "Past 7 days: words and time saved" in the menu (counts only, read from the log every 5 minutes)
permission_prompts = {permission_prompts}   # on launch, explain each missing macOS permission and offer its System Settings pane; false = never ask
"""


def _template_keys() -> dict[str, set[str]]:
    """The sections and keys the template writes: {section: {key, ...}}."""
    known: dict[str, set[str]] = {}
    section = ""
    for line in _TEMPLATE.splitlines():
        if m := re.match(r"\[(\w+)\]", line):
            section = m.group(1)
            known[section] = set()
        elif section and (m := re.match(r"(\w+) = ", line)):
            known[section].add(m.group(1))
    return known


def _toml_key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else json.dumps(key, ensure_ascii=False)


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(x) for x in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(v)}" for k, v in value.items()) + " }"
    return json.dumps(value.isoformat() if hasattr(value, "isoformat") else str(value))   # dates, times


BACKUP_NAME = "config.toml.bak"


def _keep_backup(new_text: str) -> None:
    """The file as it was before this save, as config.toml.bak next to it: a save rewrites the
    file from the template, so comments written by hand don't survive it, and this is where
    they can be copied back from. Only when the save changes something."""
    try:
        old = CONFIG_PATH.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return
    if old == new_text:
        return
    backup = CONFIG_PATH.with_name(BACKUP_NAME)
    try:
        fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(old)
        backup.chmod(0o600)          # an older .bak may have been made with other bits
    except OSError:
        log.warning("could not keep %s", BACKUP_NAME)


def _with_unknown_settings(text: str) -> str:
    """The new file text plus what the person wrote that Dictum has no setting for (a key of a
    newer or older version, their own notes in a table): read from the file as it is now, put
    back into its own section, so a menu switch never deletes it."""
    try:
        old = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return text
    known = _template_keys()
    extra: dict[str, dict] = {}
    for name, table in old.items():
        if name == "apps" or not isinstance(table, dict):
            continue
        left = {k: v for k, v in table.items() if k not in known.get(name, ())}
        if left:
            extra[name] = left
    if not extra:
        return text
    out: list[str] = []
    section = ""

    def flush() -> None:
        for k, v in extra.pop(section, {}).items():
            out.append(f"{_toml_key(k)} = {_toml_value(v)}")

    for line in text.splitlines():
        if line.startswith("[") and (m := re.match(r"\[(\w+)\]", line)):
            flush()
            section = m.group(1)
        out.append(line)
    flush()
    for name, table in extra.items():       # sections this version has none of
        out.append(f"\n[{_toml_key(name)}]")
        out.extend(f"{_toml_key(k)} = {_toml_value(v)}" for k, v in table.items())
    merged = "\n".join(out) + "\n"
    try:
        tomllib.loads(merged)
    except tomllib.TOMLDecodeError:
        log.warning("config: could not keep the unknown settings in config.toml; writing without them")
        return text
    return merged


class _Values:
    """The parsed file, read one setting at a time. Each getter returns the default, and logs the
    key and the reason, for a value of the wrong type or outside its choices."""

    def __init__(self, raw: dict) -> None:
        self.raw = raw

    def get(self, section: str, key: str | None = None, default=None):
        table = self.raw.get(section, {})
        if key is None:
            return table
        return table.get(key, default) if isinstance(table, dict) else default

    def _bad(self, section: str, key: str, value, why: str, default):
        log.warning("config: %s.%s = %r %s; using %r", section, key, value, why, default)
        return default

    def flag(self, section: str, key: str, default: bool) -> bool:
        value = self.get(section, key, default)
        return value if isinstance(value, bool) else self._bad(section, key, value, "is not true or false", default)

    def switch(self, section: str, key: str, default: bool) -> bool:
        """A true/false setting that is on by default for some keys, so a hand-written "false" or 0
        must still mean off: it is read as the person meant it (and warned about), not replaced
        by the default."""
        value = self.get(section, key, default)
        if isinstance(value, bool):
            return value
        word = str(value).strip().lower() if isinstance(value, (str, int)) else ""
        if word in ("0", "false", "no", "off"):
            read = False
        elif word in ("1", "true", "yes", "on"):
            read = True
        else:
            return self._bad(section, key, value, "is not true or false", default)
        log.warning("config: %s.%s = %r is not true or false; read as %s", section, key, value, str(read).lower())
        return read

    def number(self, section: str, key: str, default, minimum: float = 0, maximum: float | None = None):
        """An int for an int default, a float (an int is fine) for a float one; never true/false.
        Above `maximum` the value is cut to it (with a warning), not replaced by the default."""
        value = self.get(section, key, default)
        kinds = (int,) if isinstance(default, int) else (int, float)
        if isinstance(value, bool) or not isinstance(value, kinds):
            return self._bad(section, key, value, "is not a number", default)
        if value < minimum:
            return self._bad(section, key, value, f"is below {minimum:g}", default)
        if maximum is not None and value > maximum:
            return self._bad(section, key, value, f"is above {maximum:g}", type(default)(maximum))
        return type(default)(value)

    def text(self, section: str, key: str, default: str) -> str:
        value = self.get(section, key, default)
        return value if isinstance(value, str) else self._bad(section, key, value, "is not text", default)

    def choice(self, section: str, key: str, default, choices):
        value = self.get(section, key, default)
        if type(value) is type(default) and value in choices:
            return value
        shown = ", ".join(repr(c) for c in sorted(choices, key=str))
        return self._bad(section, key, value, f"is not one of {shown}", default)

    def names(self, section: str, key: str, default: list[str]) -> list[str]:
        value = self.get(section, key, default)
        if isinstance(value, list) and all(isinstance(x, str) for x in value):
            return list(value)
        return self._bad(section, key, value, "is not a list of app names", default)

    def backend(self, key: str, default: str, choices, safe: str) -> str:
        """[cleanup] backend or polish_backend: "claude-code" is the written name of "max"."""
        value = self.text("cleanup", key, default)
        value = BACKEND_SPELLINGS.get(value, value)
        if value in choices:
            return value
        log.warning("config: cleanup.%s = %r is unknown; using %r (%s)", key, value, _spelled(default), safe)
        return default


@dataclass
class Config:
    # Not settings (no annotation, so not dataclass fields): set by load() and the app.
    config_error = ""        # why config.toml could not be read; "" = it was
    on_unsaved = None        # called once when a menu change can't be saved because of that
    _told_unsaved = False
    _on_disk = None          # the settings as load() read them, so save() can tell what changed here

    hotkey_key: str = "fn"
    hold_threshold_ms: int = 180
    input_device: str = "auto"
    max_seconds: int = 90
    keep_mic_on: bool = False
    crash_recovery: bool = True
    mic_warnings: bool = True
    drop_near_silent: bool = False
    stt_backend: str = "fluid"
    stt_model: str = FLUID_MODEL
    stt_quantize_bits: int = 8
    stt_ane_helper: str = ""
    stt_locale: str = ""
    keep_warm_minutes: float = 10.0
    cleanup_enabled: bool = True
    cleanup_model: str = API_MODEL
    timeout_s: float = 4.0
    max_tokens: int = 500
    skip_model_max_words: int = 8
    dictionary_path: str = DEFAULT_DICTIONARY_PATH
    injection_method: str = "paste"
    restore_delay_ms: int = 180
    edit_key_ms: float = 0.0
    chunked_insert: bool = False
    paste_in_parts: bool = True
    sounds: bool = True
    overlay: bool = True
    overlay_theme: str = "aurora"
    overlay_words: bool = True
    permission_prompts: bool = True
    pill_position: str = "bottom"
    menu_stats: bool = True
    cleanup_backend: str = "local"   # nothing leaves the Mac unless the user turns Claude on
    max_model: str = "claude-sonnet-5-5"
    max_pool_size: int = 2
    live_polish: bool = True
    polish_while_talking: bool = True
    polish_on_release: bool = True
    polish_backend: str = "local"
    local_model: str = field(default_factory=lambda: default_local_model())   # looked up when called
    local_url: str = "http://127.0.0.1:11434"
    local_timeout_s: float = 1.5
    return_wait_cap_s: float = 3.0
    polish_punctuation: bool = True
    polish_timeout_s: float = 4.0
    polish_unverified_apps: list = field(default_factory=lambda: list(UNVERIFIED_APPS))
    press_enter: bool = True
    read_screen: bool = True
    rescue_names: bool = False
    topic_terms: bool = True
    learn_screen_terms: bool = True
    tag_files: bool = True
    style_personal: str = "casual"
    style_work: str = "default"
    style_email: str = "formal"
    style_other: str = "default"
    command_key: str = "right_option"
    hands_free: bool = True
    hands_free_max_s: int = 600
    transform_timeout_s: float = 30.0
    auto_learn: bool = True
    learn_gate: str = "sound"
    learn_notice: str = "pill"
    history_enabled: bool = True
    history_keep_audio: int = 20
    mute_while_dictating: bool = False
    cleanup_level: str = "full"
    ai_apps_level: str = "full"
    instructions_path: str = DEFAULT_INSTRUCTIONS_PATH
    drop_empty: bool = True
    apps: dict = field(default_factory=dict)
    format_symbols: bool = True
    format_times: bool = True
    format_dates: bool = False
    format_lists: bool = False
    format_email_layout: bool = False
    format_spoken_punctuation: bool = False
    format_technical: bool = False
    raw_shift: bool = False
    raw_keeps_dictionary: bool = True
    generate: bool = False
    generate_max_words: int = 250
    generate_context_chars: int = 2000
    redo_unreadable: str = "paste"

    @classmethod
    def load(cls) -> Config:
        """The config file's settings. A missing file is written with the defaults. A missing
        line gets its default, and so does a value of the wrong type or outside its choices,
        with a warning in the log naming the key: a typo never stops Dictum from starting."""
        if not CONFIG_PATH.exists():
            cfg = cls()
            cfg.save()
            return cfg
        try:
            with open(CONFIG_PATH, "rb") as f:
                raw = tomllib.load(f)
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
            # Start on the defaults, and never write the file while it can't be read: it is the
            # person's own, and a rewrite would erase what they were in the middle of typing.
            cfg = cls()
            cfg.config_error = f"{e}"
            # The file may have turned these off: keep nothing on disk that it may have refused.
            cfg.history_enabled = False
            cfg.crash_recovery = False
            log.error("config.toml can't be read (%s); starting on the defaults, with History and "
                      "crash recovery off for this run", e)
            return cfg
        v = _Values(raw)
        cfg = cls(
            hotkey_key=v.choice("hotkey", "key", "fn", HOTKEYS),
            hold_threshold_ms=v.number("hotkey", "hold_threshold_ms", 180),
            command_key=v.choice("hotkey", "command_key", "right_option", ("", *HOTKEYS)),
            hands_free=v.flag("hotkey", "hands_free", True),
            hands_free_max_s=v.number("hotkey", "hands_free_max_s", 600, minimum=1, maximum=HANDS_FREE_MAX_LIMIT_S),
            raw_shift=v.flag("hotkey", "raw_shift", False),
            input_device=v.text("audio", "input_device", "auto"),
            max_seconds=v.number("audio", "max_seconds", 90, minimum=1),
            keep_mic_on=v.flag("audio", "keep_mic_on", False),
            crash_recovery=v.flag("audio", "crash_recovery", True),
            mic_warnings=v.flag("audio", "mic_warnings", True),
            drop_near_silent=v.flag("audio", "drop_near_silent", False),
            stt_backend=v.choice("stt", "backend", "fluid", STT_BACKENDS),
            stt_model=v.text("stt", "model", FLUID_MODEL),
            stt_quantize_bits=v.choice("stt", "quantize_bits", 8, QUANTIZE_BITS),
            stt_ane_helper=v.text("stt", "ane_helper", ""),
            stt_locale=v.text("stt", "locale", ""),
            keep_warm_minutes=v.number("stt", "keep_warm_minutes", 10.0),
            cleanup_enabled=v.flag("cleanup", "enabled", True),
            cleanup_level=control.clean_level(v.get("cleanup", "level"), "cleanup.level"),
            cleanup_backend=v.backend("backend", "local", CLEANUP_BACKENDS,
                                      "nothing is sent to a cloud model"),
            local_model=v.text("cleanup", "local_model", default_local_model()).strip(),
            local_url=v.text("cleanup", "local_url", "http://127.0.0.1:11434"),
            local_timeout_s=v.number("cleanup", "local_timeout_s", 1.5, minimum=0.1),
            skip_model_max_words=v.number("cleanup", "skip_model_max_words", 8),
            drop_empty=v.flag("cleanup", "drop_empty", True),
            ai_apps_level=control.clean_level(v.get("cleanup", "ai_apps_level"), "cleanup.ai_apps_level"),
            instructions_path=v.text("cleanup", "instructions_path", DEFAULT_INSTRUCTIONS_PATH),
            max_model=v.text("cleanup", "max_model", "claude-sonnet-5-5"),
            max_pool_size=v.number("cleanup", "max_pool_size", 2, minimum=1),
            cleanup_model=v.text("cleanup", "model", API_MODEL),
            timeout_s=v.number("cleanup", "timeout_s", 4.0, minimum=0.1),
            max_tokens=v.number("cleanup", "max_tokens", 500, minimum=1),
            dictionary_path=v.text("cleanup", "dictionary_path", DEFAULT_DICTIONARY_PATH),
            auto_learn=v.flag("cleanup", "auto_learn", True),
            learn_gate=v.choice("cleanup", "learn_gate", "sound", LEARN_GATES),
            learn_notice=v.choice("cleanup", "learn_notice", "pill", LEARN_NOTICES),
            raw_keeps_dictionary=v.flag("cleanup", "raw_keeps_dictionary", True),
            read_screen=v.flag("cleanup", "read_screen", True),
            rescue_names=v.flag("cleanup", "rescue_names", False),
            topic_terms=v.flag("cleanup", "topic_terms", True),
            learn_screen_terms=v.flag("cleanup", "learn_screen_terms", True),
            tag_files=v.flag("cleanup", "tag_files", True),
            press_enter=v.flag("cleanup", "press_enter", True),
            live_polish=v.flag("cleanup", "live_polish", True),
            polish_while_talking=v.flag("cleanup", "polish_while_talking", True),
            polish_on_release=v.flag("cleanup", "polish_on_release", True),
            polish_backend=v.backend("polish_backend", "local", POLISH_BACKENDS, "the local model fixes first"),
            polish_punctuation=v.flag("cleanup", "polish_punctuation", True),
            polish_timeout_s=v.number("cleanup", "polish_timeout_s", 4.0, minimum=0.1),
            polish_unverified_apps=v.names("cleanup", "polish_unverified_apps", list(UNVERIFIED_APPS)),
            return_wait_cap_s=v.number("cleanup", "return_wait_cap_s", 3.0),
            transform_timeout_s=v.number("cleanup", "transform_timeout_s", 30.0, minimum=0.1),
            generate=v.flag("cleanup", "generate", False),
            generate_max_words=v.number("cleanup", "generate_max_words", 250, minimum=1),
            generate_context_chars=v.number("cleanup", "generate_context_chars", 2000),
            style_personal=v.choice("styles", "personal", "casual", control.STYLE_NAMES),
            style_work=v.choice("styles", "work", "default", control.STYLE_NAMES),
            style_email=v.choice("styles", "email", "formal", control.STYLE_NAMES),
            style_other=v.choice("styles", "other", "default", control.STYLE_NAMES),
            apps=control.parse_apps(v.get("apps")),
            **{f"format_{n}": v.switch("format", n, getattr(cls, f"format_{n}")) for n in spoken.RULE_NAMES},
            injection_method=v.choice("injection", "method", "paste", tuple(sorted(INJECTION_METHODS))),
            paste_in_parts=v.flag("injection", "in_parts", True),
            restore_delay_ms=v.number("injection", "restore_delay_ms", 180),
            edit_key_ms=v.number("injection", "edit_key_ms", 0.0),
            chunked_insert=v.flag("injection", "chunked_insert", False),
            history_enabled=v.flag("history", "enabled", True),
            history_keep_audio=v.number("history", "keep_audio", 20),
            redo_unreadable=v.choice("history", "redo_unreadable", "paste", tuple(sorted(REDO_UNREADABLE))),
            overlay=v.flag("ui", "overlay", True),
            overlay_theme=v.choice("ui", "overlay_theme", "aurora", tuple(THEMES)),
            overlay_words=v.flag("ui", "overlay_words", True),
            pill_position=v.choice("ui", "pill_position", "bottom", POSITIONS),
            sounds=v.flag("ui", "sounds", True),
            mute_while_dictating=v.flag("ui", "mute_while_dictating", False),
            menu_stats=v.flag("ui", "menu_stats", True),
            permission_prompts=v.flag("ui", "permission_prompts", True),
        )
        cfg._on_disk = cfg._settings()
        return cfg

    def _settings(self) -> dict:
        return {f.name: copy.deepcopy(getattr(self, f.name)) for f in fields(self)}

    def _take_newer_from_disk(self) -> None:
        """Before a save from a long-lived Config (the running app's): every setting this copy
        did not change since it was loaded takes what the file says now. Whole settings: a table
        like [apps] changed on both sides keeps this copy's version of it. The window changes the
        file in another process (`dictum app-set`); without this, the next menu toggle in the app
        wrote its stale copy back and undid that change."""
        if self._on_disk is None or not CONFIG_PATH.exists():
            return
        disk = type(self).load()
        if disk.config_error:
            return
        now = disk._settings()
        for name, was in self._on_disk.items():
            if getattr(self, name) == was and now.get(name, was) != was:
                setattr(self, name, now[name])

    @property
    def spool_enabled(self) -> bool:
        """The crash-recovery spool runs only when asked for and only while History is on: with
        History off no audio may outlast its dictation, and a kept recording does."""
        return self.crash_recovery and self.history_enabled

    def save(self) -> None:
        if self.config_error:
            log.warning("config.toml can't be read (%s): this change applies to this run only", self.config_error)
            if self.on_unsaved and not self._told_unsaved:
                self._told_unsaved = True
                self.on_unsaved()
            return
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        try:
            CONFIG_DIR.chmod(0o700)  # mkdir mode is umask-masked / ignored if dir exists
        except OSError:
            pass
        # One writer at a time, app and window alike: the merge below and the replace at the end
        # happen under the same lock, so a save from the other process can't land between them.
        lock = os.open(CONFIG_DIR / ".config.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._save_locked()
        finally:
            os.close(lock)

    def _save_locked(self) -> None:
        self._take_newer_from_disk()
        text = _TEMPLATE.format(
            hotkey_key=json.dumps(self.hotkey_key, ensure_ascii=False),
            hold_threshold_ms=self.hold_threshold_ms,
            input_device=json.dumps(self.input_device, ensure_ascii=False),
            max_seconds=self.max_seconds,
            keep_mic_on=str(self.keep_mic_on).lower(),
            crash_recovery=str(self.crash_recovery).lower(),
            mic_warnings=str(self.mic_warnings).lower(),
            drop_near_silent=str(self.drop_near_silent).lower(),
            stt_backend=json.dumps(self.stt_backend, ensure_ascii=False),
            stt_model=json.dumps(self.stt_model, ensure_ascii=False),
            stt_quantize_bits=self.stt_quantize_bits,
            stt_ane_helper=json.dumps(self.stt_ane_helper, ensure_ascii=False),
            stt_locale=json.dumps(self.stt_locale, ensure_ascii=False),
            keep_warm_minutes=self.keep_warm_minutes,
            cleanup_enabled=str(self.cleanup_enabled).lower(),
            cleanup_model=json.dumps(self.cleanup_model, ensure_ascii=False),
            timeout_s=self.timeout_s,
            max_tokens=self.max_tokens,
            skip_model_max_words=self.skip_model_max_words,
            dictionary_path=json.dumps(self.dictionary_path, ensure_ascii=False),
            injection_method=json.dumps(self.injection_method, ensure_ascii=False),
            restore_delay_ms=self.restore_delay_ms,
            edit_key_ms=self.edit_key_ms,
            chunked_insert=str(self.chunked_insert).lower(),
            paste_in_parts=str(self.paste_in_parts).lower(),
            sounds=str(self.sounds).lower(),
            overlay=str(self.overlay).lower(),
            overlay_theme=json.dumps(self.overlay_theme, ensure_ascii=False),
            overlay_words=str(self.overlay_words).lower(),
            permission_prompts=str(self.permission_prompts).lower(),
            pill_position=json.dumps(self.pill_position, ensure_ascii=False),
            menu_stats=str(self.menu_stats).lower(),
            cleanup_backend=json.dumps(_spelled(self.cleanup_backend), ensure_ascii=False),
            max_model=json.dumps(self.max_model, ensure_ascii=False),
            max_pool_size=self.max_pool_size,
            live_polish=str(self.live_polish).lower(),
            polish_while_talking=str(self.polish_while_talking).lower(),
            polish_on_release=str(self.polish_on_release).lower(),
            polish_backend=json.dumps(_spelled(self.polish_backend), ensure_ascii=False),
            local_model=json.dumps(self.local_model, ensure_ascii=False),
            local_url=json.dumps(self.local_url, ensure_ascii=False),
            local_timeout_s=self.local_timeout_s,
            return_wait_cap_s=self.return_wait_cap_s,
            polish_punctuation=str(self.polish_punctuation).lower(),
            polish_timeout_s=self.polish_timeout_s,
            polish_unverified_apps=json.dumps(list(self.polish_unverified_apps), ensure_ascii=False),
            press_enter=str(self.press_enter).lower(),
            read_screen=str(self.read_screen).lower(),
            rescue_names=str(self.rescue_names).lower(),
            topic_terms=str(self.topic_terms).lower(),
            learn_screen_terms=str(self.learn_screen_terms).lower(),
            tag_files=str(self.tag_files).lower(),
            style_personal=json.dumps(self.style_personal, ensure_ascii=False),
            style_work=json.dumps(self.style_work, ensure_ascii=False),
            style_email=json.dumps(self.style_email, ensure_ascii=False),
            style_other=json.dumps(self.style_other, ensure_ascii=False),
            command_key=json.dumps(self.command_key, ensure_ascii=False),
            hands_free=str(self.hands_free).lower(),
            hands_free_max_s=self.hands_free_max_s,
            transform_timeout_s=self.transform_timeout_s,
            auto_learn=str(self.auto_learn).lower(),
            learn_gate=json.dumps(self.learn_gate, ensure_ascii=False),
            learn_notice=json.dumps(self.learn_notice, ensure_ascii=False),
            history_enabled=str(self.history_enabled).lower(),
            history_keep_audio=self.history_keep_audio,
            mute_while_dictating=str(self.mute_while_dictating).lower(),
            cleanup_level=json.dumps(self.cleanup_level, ensure_ascii=False),
            ai_apps_level=json.dumps(self.ai_apps_level, ensure_ascii=False),
            instructions_path=json.dumps(self.instructions_path, ensure_ascii=False),
            drop_empty=str(self.drop_empty).lower(),
            apps_block=control.apps_block(self.apps),
            **{f"format_{n}": str(getattr(self, f"format_{n}")).lower() for n in spoken.RULE_NAMES},
            raw_shift=str(self.raw_shift).lower(),
            raw_keeps_dictionary=str(self.raw_keeps_dictionary).lower(),
            generate=str(self.generate).lower(),
            generate_max_words=self.generate_max_words,
            generate_context_chars=self.generate_context_chars,
            redo_unreadable=json.dumps(self.redo_unreadable, ensure_ascii=False),
        ).replace("\x7f", "\\u007f")
        text = _with_unknown_settings(text)
        # Commit only a complete, durable TOML document. A failed save must not
        # truncate the working config and prevent the next launch.
        fd, name = tempfile.mkstemp(prefix=".config-", suffix=".tmp", dir=CONFIG_PATH.parent)
        os.close(fd)
        tmp = Path(name)
        try:
            with tmp.open("w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            _keep_backup(text)
            os.replace(tmp, CONFIG_PATH)
        finally:
            tmp.unlink(missing_ok=True)
        self._on_disk = self._settings()

    def format_rules(self) -> spoken.Rules:
        """Which spoken-formatting rules are on (all off by default)."""
        return spoken.Rules(**{n: getattr(self, f"format_{n}") for n in spoken.RULE_NAMES})

    def styles(self) -> dict[str, str]:
        return {"personal": self.style_personal, "work": self.style_work,
                "email": self.style_email, "other": self.style_other}

    def dictionary_file(self) -> Path:
        """The dictionary: [cleanup] dictionary_path, the default read from CONFIG_DIR."""
        return _config_file(self.dictionary_path, DEFAULT_DICTIONARY_PATH, "dictionary.txt")

    def dictionary_terms(self) -> list[str]:
        path = self.dictionary_file()
        if not path.exists():
            return []
        return [t.strip() for t in path.read_text().splitlines() if t.strip() and not t.startswith("#")]

    def instructions_file(self) -> Path:
        """The cleanup instructions: [cleanup] instructions_path, the default read from CONFIG_DIR."""
        return _config_file(self.instructions_path, DEFAULT_INSTRUCTIONS_PATH, "instructions.md")

    def cleanup_instructions(self) -> str:
        """The user's notes for the cleaning prompt; '' for a missing, unreadable or
        comment-only file, so the prompt stays what it is without one."""
        return control.read_instructions(self.instructions_file())

    def ensure_instructions_file(self) -> Path:
        return control.ensure_instructions(self.instructions_file())

    @staticmethod
    def api_key() -> str | None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if key:
            return key
        if KEY_PATH.exists():
            mode = stat.S_IMODE(KEY_PATH.stat().st_mode)
            if mode & 0o077:  # group/world-readable secret — tighten in place
                try:
                    KEY_PATH.chmod(0o600)
                    log.warning("anthropic_key was %o (group/world-readable); tightened to 0600", mode)
                except OSError:
                    log.warning("anthropic_key is %o (group/world-readable) and could not be tightened", mode)
            return KEY_PATH.read_text().strip() or None
        return None
