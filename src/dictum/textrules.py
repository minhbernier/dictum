"""Exact, model-free text rules run on a dictation: spoken "press enter", snippets, and
file names turned into @path mentions. A model may reword these; a rule can't."""

from __future__ import annotations

import logging
import re
import subprocess
import time
from pathlib import Path

log = logging.getLogger("dictum")

SNIPPETS_HEADER = """\
# Say the phrase on the left, get the text on the right. One per line:
#   my calendar link = https://cal.com/you
# Pick phrases you wouldn't say by accident; matching ignores capitals.
# Saved edits apply on the next dictation. Line breaks can't be typed: a Return would send.
"""

# Same shape as Wispr Flow's: only at the very end of a dictation, so saying "press enter"
# mid-sentence stays text. Also takes the comma or space before it, not a sentence's period.
_PRESS_ENTER = re.compile(r"[\s,]*\bpress enter\s*[.!?,;:-]*\s*$", re.IGNORECASE)
# Right before it, these make it a sentence about the key, not an order to press it.
_DESCRIBING = {"don't", "dont", "not", "never", "to", "and", "or", "then", "you", "i", "we", "they",
               "he", "she", "should", "can", "could", "will", "would", "must", "might", "just", "please"}


_ELLIPSIS = re.compile(r"[ \t]*(?:\.{3,}|\u2026)[ \t]*")
_WORDISH = "'\"\u2019\u201d"            # a word, or a quote just closed, before the dots
_CLOSING = ".,;:!?)]}\"'\u2019\u201d\n"


def drop_ellipses(text: str) -> str:
    """Nobody dictating means to type "...", so a
    pause the speech model or the fixing model wrote as "..." or "\u2026" after a word becomes
    one space, or nothing at an edge, a line break or before punctuation. Dots after anything
    but a word ("1...5", "foo(...args)", "[...]", "x = ...") are code or a range: kept."""
    if "..." not in text and "\u2026" not in text:
        return text

    def swap(m: re.Match[str]) -> str:
        prev = text[m.start() - 1] if m.start() else ""
        nxt = text[m.end()] if m.end() < len(text) else ""
        if prev and prev != "\n" and not (prev.isalpha() or prev in _WORDISH):
            return m.group()
        if prev in ("", "\n") or not nxt or nxt in _CLOSING:
            return ""
        return " "
    return _ELLIPSIS.sub(swap, text)


def press_enter_start(text: str) -> int | None:
    """Offset where a trailing spoken "press enter" begins in text, or None."""
    m = _PRESS_ENTER.search(text)
    if m is None:
        return None
    before = text[:m.start()].split()
    if before and before[-1].lower() in _DESCRIBING:
        return None
    return m.start()


def parse_snippets(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        phrase, sep, expansion = line.partition("=")
        phrase, expansion = phrase.strip(), expansion.strip()
        if sep and phrase and expansion and not line.lstrip().startswith("#"):
            out[phrase] = expansion
    return out


def expand_snippets(text: str, snippets: dict[str, str]) -> str:
    """Longest phrase first, so "my work email" wins over "my email"."""
    if not snippets:
        return text
    by_phrase = {k.lower(): v for k, v in snippets.items()}
    pattern = "|".join(re.escape(k) for k in sorted(by_phrase, key=len, reverse=True))
    return re.sub(rf"(?<![\w@/])(?:{pattern})(?!\w)",
                  lambda m: by_phrase[m.group().lower()], text, flags=re.IGNORECASE)


class Snippets:
    """snippets.txt (config.snippets_file() unless given), re-read when its mtime changes.
    A missing file means no snippets."""

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            from .config import snippets_file

            path = snippets_file()
        self.path = path
        self._mtime: float | None = None
        self._snippets: dict[str, str] = {}

    def get(self) -> dict[str, str]:
        try:
            mtime = self.path.stat().st_mtime
            if mtime != self._mtime:
                self._snippets = parse_snippets(self.path.read_text())
                self._mtime = mtime
        except (OSError, UnicodeDecodeError):
            pass                       # gone or mid-save: keep what we have
        return self._snippets

    def ensure_file(self) -> Path:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(SNIPPETS_HEADER)
        return self.path


FILES_TTL_S = 60.0
FILES_TIMEOUT_S = 1.0
MAX_SPOKEN_WORDS = 5   # "test polish pipeline dot py" is test_polish_pipeline.py
_SPOKEN_FILE = re.compile(
    rf"((?:[\w-]+ ){{0,{MAX_SPOKEN_WORDS - 1}}}[\w-]+)(?: dot |\.)([a-z0-9]{{1,5}})\b", re.IGNORECASE)


class ProjectFiles:
    """Tracked files of a project, by lowercase file name. Ambiguous names are left out:
    a wrong @path is worse than none."""

    def __init__(self, run=subprocess.run, clock=time.monotonic) -> None:
        self._run = run
        self._clock = clock
        self._cache: dict[Path, tuple[float, dict[str, str]]] = {}

    def index(self, root: Path) -> dict[str, str]:
        hit = self._cache.get(root)
        if hit is not None and self._clock() - hit[0] < FILES_TTL_S:
            return hit[1]
        by_name: dict[str, str] = {}
        ambiguous: set[str] = set()
        try:
            out = self._run(["/usr/bin/git", "-C", str(root), "ls-files", "--cached"],
                            capture_output=True, text=True, timeout=FILES_TIMEOUT_S, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        for rel in out.splitlines():
            name = rel.rsplit("/", 1)[-1].lower()
            if name in by_name:
                ambiguous.add(name)
            by_name[name] = rel
        for name in ambiguous:
            del by_name[name]
        self._cache[root] = (self._clock(), by_name)
        return by_name


def tag_files(text: str, by_name: dict[str, str]) -> str:
    """Spoken or written names of tracked files become @path mentions. Only a name that
    exists in the project changes, so ordinary "dot" and full stops are safe."""
    if not by_name:
        return text

    def swap(m: re.Match[str]) -> str:
        if text[max(0, m.start() - 1):m.start()] in ("@", "/"):
            return m.group()       # already a mention or a path
        words, ext = m.group(1).split(" "), m.group(2).lower()
        for n in range(len(words)):       # the longest run of words that names a real file
            tail = words[n:]
            for joiner in ("_", "-", ""):
                rel = by_name.get(f"{joiner.join(tail)}.{ext}".lower())
                if rel is not None:
                    return " ".join([*words[:n], f"@{rel}"])
        return m.group()

    return _SPOKEN_FILE.sub(swap, text)
