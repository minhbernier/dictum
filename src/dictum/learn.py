"""Learn the words the user corrects by hand. After a dictation, watch the field for a
while; when they swap a word for one like it, the new spelling joins the dictionary with
what it was heard as. Only runs where Accessibility can read the field, so not in the
VS Code terminal or Claude Code panel."""

from __future__ import annotations

import difflib
import logging
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

from . import phonetic
from .overlay import toast_text

log = logging.getLogger("dictum")

WATCH_S = 60.0
POLL_S = 2.0
SAME_FIELD = 0.5        # below this the field no longer holds the dictation: sent or cleared
SIMILAR = 0.35          # a correction, not a different thought; sound-alikes can spell far apart
MAX_WORDS = 2           # a correction is a word or two; more is rewriting
MAX_LEARNED = 4         # per dictation, as in Wispr Flow
SOUND_MIN = 0.6         # learn_gate "sound": how alike the two must sound, or be spelled
UNDO_DEPTH = 5          # learned batches "undo" can step back through
LEARNED_HEADER = "# learned from your corrections"
_STRIP = re.compile(r"^[^\w@]+|[^\w]+$")


_SPELL_LOCK = threading.Lock()   # NSSpellChecker is not thread-safe; paste mode in parts cleans on two threads


def spelled_right(word: str) -> bool:
    """macOS's spell checker. Knows "wanted" and "okay", which a 1934 word list didn't (a
    review run learned "wanted = walked" that way), and not "Grafana". It adapts to what is
    typed on this Mac, so a word used a lot stops counting: that misses a word, never harms one."""
    from AppKit import NSSpellChecker

    with _SPELL_LOCK:
        checker = NSSpellChecker.sharedSpellChecker()
        miss, _ = checker.checkSpellingOfString_startingAt_language_wrap_inSpellDocumentWithTag_wordCount_(
            word, 0, "en", False, 0, None)
    return miss.length == 0


def _clean(words: list[str]) -> str:
    return " ".join(_STRIP.sub("", w) for w in words).strip()


def _worth_learning(term: str, is_word: Callable[[str], bool]) -> bool:
    """Names and jargon only. Fixing "there" to "their" is grammar, not vocabulary, and
    learning it would silently rewrite every later "there"."""
    return any(any(c.isdigit() for c in w) or not is_word(w) for w in term.split())


_NUMBER_MARKS = "$%,.:-+\u00a3\u20ac"


def _is_number_edit(heard: str, new: str) -> bool:
    """A corrected figure ("$5" to "$50", "2020" to "2021", "10:30" to "10:35", "mp3" to "mp4"):
    a number is a fact about one sentence, never a spelling to remember. Learning it would rewrite
    every later "5" or "2020" the user dictates."""
    def bare(w: str) -> bool:
        return all(c.isdigit() or c in _NUMBER_MARKS for c in w)
    if bare(heard) or bare(new):
        return True
    letters = lambda w: "".join(c.lower() for c in w if c.isalpha())      # noqa: E731
    digits = lambda w: "".join(c for c in w if c.isdigit())               # noqa: E731
    return letters(heard) == letters(new) and digits(heard) != digits(new)


def _sounds_alike(heard: str, new: str, is_word: Callable[[str], bool]) -> bool:
    """A mishearing, not a rewrite: the two sound alike (or are spelled alike), and `new` is not
    a shorthand for an ordinary word ("tmrw", "thx"). Sound-alikes "sigh klone" / "Cyclone" pass
    though they spell far apart; "meeting" -> "standup" does not."""
    letters = difflib.SequenceMatcher(None, heard.lower(), new.lower()).ratio()
    if max(phonetic.similarity(heard, new), letters) < SOUND_MIN:
        return False
    # "tmrw", "thx" (no vowels) and "gr8", "2day", "b4" (a digit standing for a sound) for a word
    # heard on its own. "n8n" for the spoken "n eight n" is a name: the heard side is not one word.
    mixed = bool(re.search(r"\d", new)) and bool(re.search(r"[a-z]", new))
    shorthand = (new.islower() and (mixed or not re.search(r"[aeiou]", new)) and " " not in heard
                 and is_word(heard.lower()))
    return not shorthand


def corrections(dictated: str, current: str, known: set[str],
                is_word: Callable[[str], bool] = spelled_right, gate: str = "sound",
                skipped: list[int] | None = None) -> list[tuple[str, str]]:
    """[(new spelling, what was dictated)] for hand edits worth keeping. gate "sound" (default)
    also refuses an edit that neither sounds nor is spelled like what was heard; "loose" is the
    old spelling-similarity test only. `skipped`, if given, gets the count of edits the sound
    test refused appended (counts only: never the words)."""
    a, b = dictated.split(), current.split()
    out: list[tuple[str, str]] = []
    matcher = difflib.SequenceMatcher(a=[_clean([w]).lower() for w in a],
                                      b=[_clean([w]).lower() for w in b], autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "replace" or i2 - i1 > MAX_WORDS or j2 - j1 > MAX_WORDS:
            continue
        heard, new = _clean(a[i1:i2]), _clean(b[j1:j2])
        if not heard or not new or new.lower() in known:
            continue
        if difflib.SequenceMatcher(None, heard.lower(), new.lower()).ratio() < SIMILAR:
            continue
        if _is_number_edit(heard, new):
            continue
        if not _worth_learning(new, is_word):
            continue
        if gate != "loose" and not _sounds_alike(heard, new, is_word):
            if skipped is not None:
                skipped.append(1)
            continue
        out.append((new, heard))
    return out[:MAX_LEARNED]


MAX_ENTRY_CHARS = 80


def check_entry(term: str, heard: list[str]) -> None:
    """A dictionary line is `term = misheard, misheard`. `dictum teach` is called by other tools,
    so refuse anything that would write a second line or a different term than asked for."""
    if not term or term.startswith("#"):
        raise ValueError("the term is empty or starts with #")
    if "=" in term:
        raise ValueError("the term can't contain '='")
    for s in (term, *heard):
        if any(ord(ch) < 32 or ch == "\x7f" for ch in s):
            raise ValueError("no line breaks or control characters")
        if len(s) > MAX_ENTRY_CHARS:
            raise ValueError(f"longer than {MAX_ENTRY_CHARS} characters")
    if any("=" in h or "," in h for h in heard):
        raise ValueError("a misheard version can't contain '=' or ','")


def changed_words(dictated: str, current: str) -> int:
    """How many of the dictated words were changed, removed or had words put between them.
    Raw tokens, so adding a full stop or a capital counts. Words typed before or after the
    dictation are not counted. 0 means untouched."""
    a, b = dictated.split(), current.split()
    blocks = [m for m in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_matching_blocks() if m.size]
    if not blocks:
        return len(a)
    changed = blocks[0].a + (len(a) - (blocks[-1].a + blocks[-1].size))
    for cur, nxt in zip(blocks, blocks[1:]):
        changed += max(nxt.a - (cur.a + cur.size), nxt.b - (cur.b + cur.size))
    return changed


class Dictionary:
    """Appends learned lines to the dictionary file, and can take the last batch back out."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.history: list[list[str]] = []   # one batch per learn, newest last, so undo can repeat

    @property
    def last_added(self) -> list[str]:
        return self.history[-1] if self.history else []

    def known(self) -> set[str]:
        try:
            lines = self.path.read_text().splitlines()
        except OSError:
            return set()
        return {ln.partition("=")[0].strip().lower() for ln in lines if ln.strip() and not ln.startswith("#")}

    def add(self, pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """Writes the pairs that make a valid line (see check_entry) and returns those; a comma or
        '=' in a learned word would split into aliases that rewrite ordinary text."""
        ok = []
        for new, heard in pairs:
            try:
                check_entry(new, [heard])
            except ValueError:
                continue
            ok.append((new, heard))
        if not ok:
            return []
        pairs = ok
        with self._lock:
            lines = [f"{new} = {heard}" for new, heard in pairs]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            text = self.path.read_text() if self.path.exists() else ""
            if LEARNED_HEADER not in text:
                text = text.rstrip("\n") + f"\n\n{LEARNED_HEADER}\n" if text else f"{LEARNED_HEADER}\n"
            self.path.write_text(text + "\n".join(lines) + "\n")
            self.history = [*self.history, lines][-UNDO_DEPTH:]
        return pairs

    def teach(self, term: str, heard: list[str]) -> str:
        """Add a term, or give an existing one more mishearings. Returns the line it ends up as.
        Raises ValueError for input that would break the `term = misheard, misheard` format."""
        term = term.strip()
        heard = [h.strip() for h in heard if h.strip()]
        check_entry(term, heard)
        with self._lock:
            lines = self.path.read_text().splitlines() if self.path.exists() else []
            for i, line in enumerate(lines):
                name, _, aliases = line.partition("=")
                if line.startswith("#") or name.strip().lower() != term.lower():
                    continue
                said = [a.strip() for a in aliases.split(",") if a.strip()]
                said += [h for h in heard if h.lower() not in {a.lower() for a in said}]
                lines[i] = name.strip() + (" = " + ", ".join(said) if said else "")
                self.path.write_text("\n".join(lines) + "\n")
                return lines[i]
            line = term + (" = " + ", ".join(heard) if heard else "")
            if LEARNED_HEADER not in lines:
                lines += ["", LEARNED_HEADER] if lines else [LEARNED_HEADER]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("\n".join([*lines, line]) + "\n")
            return line

    def remove(self, term: str) -> bool:
        with self._lock:
            lines = self.path.read_text().splitlines() if self.path.exists() else []
            keep = [ln for ln in lines
                    if ln.startswith("#") or ln.partition("=")[0].strip().lower() != term.strip().lower()]
            if len(keep) == len(lines):
                return False
            self.path.write_text("\n".join(keep) + "\n")
            return True

    def undo_last(self) -> list[str]:
        """Takes the newest learned batch out of the file. A batch whose lines are already gone
        (removed by hand, or by Remove) is dropped without being reported as undone."""
        with self._lock:
            while self.history:
                batch = self.history.pop()
                try:
                    lines = self.path.read_text().splitlines()
                except OSError:
                    return []
                present = [ln for ln in batch if ln in lines]
                if not present:
                    continue
                keep = [ln for ln in lines if ln not in present]
                self.path.write_text("\n".join(keep) + "\n")
                return present
            return []


def announce_undo(undone: list[str], notice: str, toast: Callable[[str], bool], notify) -> None:
    """Say what Undo Last Learned Words did, the way the user chose (learn_notice): the pill toast
    for "pill" and "both", the banner for "both", "notification", "off" (an Undo click always answers) and
    whenever the toast was not shown."""
    names = [u.partition(" = ")[0] for u in undone]
    shown = False
    if names and notice in ("pill", "both"):
        try:
            shown = bool(toast(toast_text(names, "Removed", "")))
        except Exception:  # noqa: BLE001 - a toast failure falls back to the banner
            shown = False
    if shown and notice != "both":
        return
    notify("dictum", "Removed: " + ", ".join(names) if names else "No learned words to undo")


class EditWatcher:
    def __init__(self, dictionary: Dictionary, *, read_field, frontmost, generation, notify,
                 is_word: Callable[[str], bool] = spelled_right, watch_s: float = WATCH_S, poll_s: float = POLL_S,
                 sleep=time.sleep, clock=time.monotonic, gate: str = "sound",
                 toast: Callable[[str], None] | None = None, notice: str = "pill",
                 last_input: Callable[[], str] = lambda: "") -> None:
        self.dictionary = dictionary
        self.last_input = last_input    # () -> what the last key or click was ("key:36", "mouse", "")
        self.read_field = read_field    # () -> (before, after, selected) or None
        self.frontmost = frontmost
        self.generation = generation
        self.notify = notify
        self.is_word = is_word
        self.watch_s, self.poll_s = watch_s, poll_s
        self.sleep, self.clock = sleep, clock
        self.gate = gate
        self.toast = toast          # (text) -> None: the pill's toast, from any thread
        self.notice = notice        # "pill" | "notification" | "both" | "off"
        self.epoch = 0                  # bumped by suspend(): running watches stop at their last reading

    def suspend(self) -> None:
        """Dictum is about to rewrite the text itself (Redo Last As): a watch running now must
        not take that rewrite for the user's own correction."""
        self.epoch += 1

    def start(self, dictated: str, app: str, gen: int) -> None:
        threading.Thread(target=self._guarded, args=(dictated, app, gen),
                         name="dictum-learn", daemon=True).start()

    def _guarded(self, dictated: str, app: str, gen: int) -> None:
        try:
            self.watch(dictated, app, gen)
        except Exception:
            log.exception("learn failed")

    def _region(self, dictated: str, base: int | None = None) -> tuple[str, list[str]] | None:
        """(the part of the field that is the dictation now, all the field's words), or None
        if it can't be read or the dictation is gone from it."""
        state = self.read_field()
        if state is None:
            return None
        words = "".join(state).split()
        extra = max(0, len(words) - base) if base is not None else 0   # typed after: must not push the dictation out of view
        tail = " ".join(words[-(len(dictated.split()) + 8 + extra):])
        if difflib.SequenceMatcher(None, dictated, tail, autojunk=False).ratio() < SAME_FIELD:
            return None
        return tail, words

    def watch(self, dictated: str, app: str, gen: int) -> None:
        got = self._region(dictated)
        if got is None:
            return               # nothing to read in this app, or already sent
        last, words = got
        before_last = last          # the reading before `last`: an edit counts once both show it
        base = len(words)
        started = self.clock()
        deadline = started + self.watch_s
        epoch = self.epoch
        cleared = False
        while self.clock() < deadline:
            self.sleep(self.poll_s)
            if self.generation() != gen or self.frontmost() != app or self.epoch != epoch:
                break
            now = self._region(dictated, base)
            if now is None:      # sent or cleared: the last good reading is the answer
                cleared = True
                break
            before_last = last
            last, words = now
        # Numbers only, never the words. A lower bound: a fix made and sent within one poll reads as none.
        changed = len(dictated.split()) if cleared and self._deleted() else changed_words(dictated, last)
        log.info("edit check app=%s gen=%d words=%d changed=%d seen=%.0fs", app, gen, len(dictated.split()),
                 changed, self.clock() - started)
        skipped: list[int] = []
        known = self.dictionary.known()
        found = corrections(dictated, last, known, self.is_word, self.gate, skipped)
        if found and not cleared:
            # A word still being typed when the watch ends (the next dictation, an app switch, the
            # deadline) is not a correction: keep only what the poll before also saw. Not when the
            # field was cleared: fixing a word and sending within a poll or two is the usual way to
            # correct a dictation, and the reading just before a send is what was sent.
            settled = corrections(dictated, before_last, known, self.is_word, self.gate)
            found = [p for p in found if p in settled]
        if skipped:
            log.info("learn: skipped %d edit(s) that don't sound alike", len(skipped))
        found = self.dictionary.add(found) if found else []
        if found:
            log.info("learn: added %d word(s) app=%s", len(found), app)
            self.announce([new for new, _ in found])

    def _deleted(self) -> bool:
        """The field went empty because the person removed the text (select all, then Delete or
        cut), not because the message was sent: sending is a Return or a click on a button."""
        kind = self.last_input() or ""
        return kind.startswith("key:") and kind not in ("key:36", "key:76")     # Return, keypad Enter

    def announce(self, learned: list[str]) -> None:
        """Tell the user, in the way they chose. The pill toast needs the pill; without one
        (no toast callback, or the pill is off) the macOS banner is used, as before."""
        shown = False
        if self.notice in ("pill", "both") and self.toast is not None:
            try:
                shown = bool(self.toast(toast_text(learned)))
            except Exception:  # noqa: BLE001 - a toast failure falls back to the banner
                shown = False
        if self.notice == "both" or (self.notice == "notification") or (self.notice == "pill" and not shown):
            self.notify("dictum", "Added " + ", ".join(learned)
                        + " to your dictionary. Undo it in the dictum menu.")
