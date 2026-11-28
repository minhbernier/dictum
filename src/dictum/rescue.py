"""Short-clip rescue from on-screen names ([cleanup] rescue_names, off by default).

A one-to-four word dictation such as "Hey Lauren." skips the model when nothing in it looks
wrong, so a name the speech engine spelled differently from the one on screen ("Laurent")
reaches the field as heard. Here the names that are verified on screen (window title, the
field's own text, the words OCR read) are handed to the existing dictionary rules as extra
terms for that one dictation. No new matcher: normalize.apply_dictionary already refuses to
change an ordinary word, a word under 5 letters, or a word with two equally near candidates,
and leaves a dictated word that is itself on screen alone. The model's prompt and hints are
untouched, and nothing from the screen goes anywhere new."""

from __future__ import annotations

import re

RESCUE_MAX_WORDS = 4        # only a short dictation: a longer one has a model's eye on it anyway
MAX_NAME_WORDS = 150
MIN_NAME_LEN = 4
_EDGES = "\"'()[]{}<>.,!?;:“”‘’*`"
_POSSESSIVE = re.compile(r"['’]s$")


def _names(text: str, *, skip_starts: bool = False) -> list[str]:
    """Title-case alphabetic words of 4+ letters, in order. ALLCAPS, camelCase, snake_case and
    hyphenated tokens are not names, which removes most code identifiers. Unicode-aware.
    skip_starts: a word right after a sentence end, or opening a later line, is Title-case
    because of its place ("Webhook failed", "Pullups 3x10"), so it is not taken as a name."""
    out = []
    start = False
    for n, line in enumerate(text.splitlines() or [text]):
        start = start or (n > 0)
        for token in line.split():
            w = _POSSESSIVE.sub("", token.strip(_EDGES))
            if (len(w) >= MIN_NAME_LEN and w.isalpha() and w[0].isupper() and w[1:].islower()
                    and not (skip_starts and start)):
                out.append(w)
            start = token[-1] in ".!?:"
    return out


def name_words(title: str, before: str, after: str, selected: str, ocr_words, app: str) -> tuple[str, ...]:
    """Candidate names, window title first. On-screen (OCR) words are left out for an editor
    or a terminal: their screens are code and command output, not people."""
    from . import focus

    sources = [(title, False), (before, True), (after, True), (selected, True)]
    if not (focus.is_editor(app) or focus.is_terminal(app)):
        sources.append((" ".join(ocr_words), True))
    seen: dict[str, None] = {}
    for source, skip in sources:
        for w in _names(source, skip_starts=skip):
            seen.setdefault(w, None)
    return tuple(seen)[:MAX_NAME_WORDS]


def apply_names(text: str, names, is_word) -> tuple[str, frozenset[str]]:
    """(text, names it now holds). Only the fuzzy fix: ONE dictated word that the spell checker
    rejects, 5+ letters, within normalize.FUZZY_MAX of exactly one nearest name, becomes that
    name. It never joins two dictated words into a name and never only changes the case of a
    word ("github" stays), so jargon and compounds on screen cannot rewrite ordinary speech.
    The returned names are the ones the text holds exactly as spelled on screen (rewritten to,
    or said that way): only those may count as known words for the model gate."""
    from .normalize import FUZZY_MAX, FUZZY_MIN_LEN, _edit_distance

    cands = [n for n in dict.fromkeys(names) if " " not in n]
    if not cands or not text.strip():
        return text, frozenset()
    held: set[str] = set()
    by_exact = set(cands)

    def fix(m: re.Match) -> str:
        body = m.group(0)
        if body in by_exact:
            held.add(body)
            return body
        if len(body) < FUZZY_MIN_LEN or not body.isalpha() or is_word(body.lower()):
            return body
        near = sorted((_edit_distance(body.lower(), t.lower()) / max(len(body), len(t)), t)
                      for t in cands if abs(len(t) - len(body)) <= 2)
        near = [x for x in near if x[0] <= FUZZY_MAX]
        if not near or near[0][0] == 0:                 # nothing near, or only a recasing
            return body
        if len(near) > 1 and near[0][0] == near[1][0]:  # two equally near names
            return body
        held.add(near[0][1])
        return near[0][1]

    return re.sub(r"(?<![\w'\u2019])[^\W\d_]+(?![\w])", fix, text), frozenset(held)


def extend_terms(terms: list[tuple[str, list[str]]], names) -> list[tuple[str, list[str]]]:
    """Dictionary terms plus names, as terms with no spoken forms (for the model gate's known
    words). The user's own terms keep priority."""
    have = {t.lower() for t, _ in terms}
    return [*terms, *((w, []) for w in names if w.lower() not in have)]


def count_changes(a: str, b: str) -> int:
    """How many words differ between two spellings of the same short text. For the log: a
    count, never the words."""
    x, y = a.split(), b.split()
    return sum(p != q for p, q in zip(x, y)) + abs(len(x) - len(y))
