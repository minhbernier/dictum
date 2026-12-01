"""Words learned from the screen ([cleanup] learn_screen_terms).

The words the speech model gets wrong are the ones no dictionary has: a product, a drug, a
library, a surname. They are on screen long before they are dictated. Each time a dictation
starts, the unknown words in the window are counted here; one seen on several separate
occasions is kept, and from then on it is offered to the fixing model whenever something
dictated sounds like it (topics.py), on screen or not.

Only single words are kept, with a count, the time last seen and the subjects they were seen
under, and only once a word has been seen twice. Nothing else about the screen is stored,
messaging and mail apps are never read for this (focus.learn_from), and the file stays on
this Mac: delete it to forget everything, at once."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path

log = logging.getLogger("dictum")

FILE = "seen-terms.json"
SIGHTING_GAP_S = 600.0       # the same screen ten seconds later is the same sighting
MIN_SIGHTINGS = 3            # one sighting can be a typo or a misread by the screen reader
MIN_SIGHTINGS_IN_TOPIC = 2   # enough while the subject it was seen under is on screen again
FORGET_AFTER_S = 60 * 86400.0
MAX_KEPT = 4000
MAX_OFFERED = 1500           # bounds the search for sound-alikes in topics.py
MAX_NEW_PER_SCREEN = 40      # a screen of code is not a vocabulary
MAX_CHECKS_PER_SCREEN = 150  # spell-checker calls; the rest wait for the next dictation
MAX_REMEMBERED_WORDS = 20_000
MIN_LETTERS, MAX_LETTERS = 6, 24
SAVE_EVERY_S = 60.0


def _candidate(word: str) -> bool:
    """A plain word or a capitalised one: no camelCase, no ALL CAPS, no digits."""
    return (MIN_LETTERS <= len(word) <= MAX_LETTERS and word.isascii() and word.isalpha()
            and (word.islower() or (word[0].isupper() and word[1:].islower())))


class Seen:
    def __init__(self, path: Path, is_word: Callable[[str], bool],
                 known: Callable[[str], bool] = lambda word: False,
                 clock: Callable[[], float] = time.time) -> None:
        self.path = path
        self._is_word = is_word     # a word any dictionary has: the speech model knows it too
        self._known = known         # already a term of some subject
        self._clock = clock
        self._lock = threading.Lock()
        self._words: dict[str, dict] | None = None      # lower-case word -> {"as", "n", "last", "topics"}
        self._ordinary: set[str] = set()                # checked and found to be real words
        self._saved_at = 0.0
        self._on_disk = False                           # the file was there when last read or written
        self._offered: dict[str, tuple[str, ...]] = {}

    @staticmethod
    def _valid(key: object, entry: object) -> bool:
        return (isinstance(key, str) and isinstance(entry, dict) and isinstance(entry.get("as"), str)
                and _candidate(entry["as"]) and entry["as"].lower() == key
                and isinstance(entry.get("n"), int) and isinstance(entry.get("last"), (int, float))
                and isinstance(entry.get("topics"), list) and all(isinstance(t, str) for t in entry["topics"]))

    def _load(self) -> dict[str, dict]:
        """The words, read from the file once. A file deleted since (to forget everything)
        empties them."""
        if self._words is not None and self._on_disk and not self.path.exists():
            self._words, self._on_disk = {}, False
            self._offered.clear()
        if self._words is None:
            self._words = {}
            try:
                stored = json.loads(self.path.read_text(encoding="utf-8")).get("words", {})
                self._words = {k: v for k, v in stored.items() if self._valid(k, v)}
                self._on_disk = True
            except FileNotFoundError:
                pass
            except (OSError, ValueError, AttributeError):
                log.exception("seen: %s could not be read; starting again", self.path)
        return self._words

    def _forget_old(self, now: float) -> None:
        kept = self._words or {}
        for key in [k for k, v in kept.items() if now - v["last"] > FORGET_AFTER_S]:
            del kept[key]
            self._offered.clear()

    def _save(self, now: float) -> None:
        """Writes the words seen at least twice: one sighting is not worth a line on disk."""
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                os.fchmod(f.fileno(), 0o600)        # a file left by an earlier failure keeps its old mode otherwise
                json.dump({"version": 1, "words": {k: v for k, v in (self._words or {}).items() if v["n"] >= 2}},
                          f, ensure_ascii=False)
            os.replace(tmp, self.path)
            self._saved_at, self._on_disk = now, True
        except OSError:
            log.exception("seen: %s could not be written", self.path)
            try:
                tmp.unlink()
            except OSError:
                pass

    def observe(self, words: Iterable[str], topic_names: Iterable[str] = ()) -> None:
        """Count the unknown words of one screen. `topic_names`: the subjects it is about."""
        names = sorted(set(topic_names))
        now = self._clock()
        with self._lock:
            kept = self._load()
            self._forget_old(now)
            changed, unknown = False, []
            for word in dict.fromkeys(words):
                if not _candidate(word):
                    continue
                key = word.lower()
                entry = kept.get(key)
                if entry is None:
                    if (len(unknown) < MAX_CHECKS_PER_SCREEN and key not in self._ordinary
                            and not self._known(key)):
                        unknown.append(word)
                elif now - entry["last"] >= SIGHTING_GAP_S:
                    entry["n"] += 1
                    entry["last"] = now
                    entry["topics"] = sorted(set(entry["topics"]) | set(names))
                    if word.islower():
                        entry["as"] = word      # the capital was only the start of a sentence
                    changed = True
        # the spell checker is asked without the lock: terms() for another dictation must not wait on it
        verdicts = [(word, self._is_word(word)) for word in unknown]
        with self._lock:
            kept = self._load()
            added = 0
            for word, ordinary in verdicts:
                key = word.lower()
                if ordinary:
                    if len(self._ordinary) < MAX_REMEMBERED_WORDS:
                        self._ordinary.add(key)
                elif key not in kept and added < MAX_NEW_PER_SCREEN:
                    kept[key] = {"as": word, "n": 1, "last": now, "topics": names}
                    added += 1
                    changed = True
            if not changed:
                return
            if len(kept) > MAX_KEPT:
                for key in sorted(kept, key=lambda k: kept[k]["last"])[:len(kept) - MAX_KEPT]:
                    del kept[key]
            self._offered.clear()
            if now - self._saved_at >= SAVE_EVERY_S:
                self._save(now)

    def terms(self, topic_names: Iterable[str] = ()) -> tuple[str, ...]:
        """The learned words to listen for now, the latest seen first."""
        names = frozenset(topic_names)
        cache_key = "\n".join(sorted(names))
        with self._lock:
            kept = self._load()
            self._forget_old(self._clock())
            if cache_key not in self._offered:
                ready = [v for v in kept.values()
                         if v["n"] >= MIN_SIGHTINGS
                         or (v["n"] >= MIN_SIGHTINGS_IN_TOPIC and names & set(v["topics"]))]
                ready.sort(key=lambda v: -v["last"])
                self._offered[cache_key] = tuple(v["as"] for v in ready[:MAX_OFFERED])
            return self._offered[cache_key]


_default: Seen | None = None
_default_lock = threading.Lock()


def default() -> Seen:
    """The store the app uses, next to the history."""
    global _default
    with _default_lock:
        if _default is None:
            from . import history, topics
            from .learn import spelled_right

            _default = Seen(history.HISTORY_DIR / FILE, spelled_right, topics.is_term)
        return _default
