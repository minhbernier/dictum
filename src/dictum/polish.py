"""Live mode's after-release fix-up: swap typed words for corrected ones.

Live typing never backspaces while fn is held. After release, the typed text goes
to the cleaner and only the characters that changed are edited in place: the caret
walks left to each change (arrow keys), fixes it, and walks back to the end. The
user sees a word flicker, never the message deleted and retyped.

By default the whole correction is applied: words, grammar, punctuation and
capitals. With punctuation=False only word changes (plus mid-sentence proper-noun
capitals) are applied and the punctuation and case already on screen are kept.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from typing import NamedTuple

_TOKEN = re.compile(r"\S+")
_STRIP = re.compile(r"[^\w']+")
MAX_CHANGED_FRACTION = 0.4   # more new words than this (of typed, or half the reply) = a rewrite: skip
MAX_REMOVED_FRACTION = 0.75  # dropping filler, repeats and false starts may remove this much
MAX_EDIT_KEYS = 2500          # arrows + backspaces + typed chars; more = skip the fix
MERGE_GAP = 2                 # changes this close are one edit (retyping the gap is cheaper)


def _norm(token: str) -> str:
    return _STRIP.sub("", token).lower()


def word_edit(typed: str, cleaned: str, punctuation: bool = True) -> str | None:
    """`typed` corrected by `cleaned`: all of it, or only word-level changes when
    punctuation=False.

    Returns None when the reply is too different to be a fix (judged on words only,
    so added commas and capitals never count). Returns `typed` when nothing changed."""
    t_tok = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(typed)]
    c_tok = [m.group() for m in _TOKEN.finditer(cleaned)]
    a = [_norm(t[2]) for t in t_tok]
    b = [_norm(c) for c in c_tok]
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    ops = [op for op in matcher.get_opcodes() if op[0] != "equal"]
    # Deleting is how filler, repeats and self-corrections go (2026-11-01: a correct
    # cleanup that dropped 44% of the words was skipped), so only new words mark a rewrite.
    added = sum(j2 - j1 for _, _i1, _i2, j1, j2 in ops)
    removed = sum(i2 - i1 for _, i1, i2, _j1, _j2 in ops)
    if (added > max(2, MAX_CHANGED_FRACTION * len(a)) or added > max(2, 0.5 * len(b))
            or removed > max(2, MAX_REMOVED_FRACTION * len(a))):
        return None
    if punctuation:
        # typed's own spacing: live typing joins words with single spaces
        trail = typed[len(typed.rstrip()):]
        return " ".join(c_tok) + trail if c_tok else typed
    # (typed i1, typed i2, replacement text); applied from the end so offsets stay valid
    edits = [(i1, i2, " ".join(c_tok[j1:j2])) for _, i1, i2, j1, j2 in ops]
    for tag, i1, i2, j1, _j2 in matcher.get_opcodes():
        if tag != "equal":
            continue
        for k in range(i2 - i1):
            i, j = i1 + k, j1 + k
            proper = _proper_noun_case(t_tok[i][2], c_tok[j], c_tok[j - 1] if j else None)
            if proper is not None:
                edits.append((i, i + 1, proper))
    if not edits:
        return typed
    out = typed
    for i1, i2, new in sorted(edits, reverse=True):
        if i1 < i2:                               # replace or delete typed words i1..i2-1
            start, end = t_tok[i1][0], t_tok[i2 - 1][1]
            if not new:                           # deletion: also drop one neighbouring space
                if end < len(out) and out[end] == " ":
                    end += 1
                elif start > 0 and out[start - 1] == " ":
                    start -= 1
            out = out[:start] + new + out[end:]
        elif i1 < len(t_tok):                     # pure insertion before typed word i1
            pos = t_tok[i1][0]
            out = out[:pos] + new + " " + out[pos:]
        else:
            out = out.rstrip() + " " + new
    return out


def _proper_noun_case(typed_tok: str, clean_tok: str, prev_clean: str | None) -> str | None:
    """typed_tok re-capitalised when the cleaner capitalised it mid-sentence (a proper
    noun such as Max or Fastmail), keeping the typed punctuation. Else None."""
    tc, cc = _STRIP.sub("", typed_tok), _STRIP.sub("", clean_tok)
    if not tc or tc == cc or tc.lower() != cc.lower():
        return None
    if not (cc[0].isupper() and tc[0].islower()):
        return None
    if prev_clean is None or prev_clean.endswith((".", "!", "?", ":")):
        return None                               # sentence start: style, not a fix
    return typed_tok.replace(tc, cc, 1)


class Edit(NamedTuple):
    start: int    # typed[start:end] becomes insert
    end: int
    insert: str


def plan_edits(typed: str, target: str) -> list[Edit]:
    """The smallest in-place edits turning `typed` into `target`, left to right."""
    m = difflib.SequenceMatcher(a=typed, b=target, autojunk=False)
    spans: list[list[int]] = []                   # [i1, i2, j1, j2]
    for tag, i1, i2, j1, j2 in m.get_opcodes():
        if tag == "equal":
            continue
        if spans and i1 - spans[-1][1] <= MERGE_GAP and j1 - spans[-1][3] <= MERGE_GAP:
            spans[-1][1], spans[-1][3] = i2, j2
        else:
            spans.append([i1, i2, j1, j2])
    return [Edit(i1, i2, target[j1:j2]) for i1, i2, j1, j2 in spans]


def edit_keys(typed: str, edits: list[Edit]) -> list[tuple[str, int | str]]:
    """Key ops applying `edits` with the caret starting and ending at the end of the
    text: ("left", n), ("del", n), ("text", s), ("right", n). Right to left, so the
    offsets of the edits still to do never move."""
    ops: list[tuple[str, int | str]] = []
    caret, length = len(typed), len(typed)
    for e in reversed(edits):
        if caret > e.end:
            ops.append(("left", caret - e.end))
        if e.end > e.start:
            ops.append(("del", e.end - e.start))
        if e.insert:
            ops.append(("text", e.insert))
        caret = e.start + len(e.insert)
        length += len(e.insert) - (e.end - e.start)
    if length > caret:
        ops.append(("right", length - caret))
    return ops


def apply_edits(text: str, edits: list[Edit]) -> str:
    for e in reversed(edits):
        text = text[:e.start] + e.insert + text[e.end:]
    return text


def moved_offset(pos: int, edits: list[Edit]) -> int:
    """Where offset `pos` of the text lands once `edits` are applied (an edit that spans
    pos moves it to that edit's end)."""
    out = pos
    for e in edits:
        if e.end <= pos:
            out += len(e.insert) - (e.end - e.start)
        elif e.start < pos:
            out += e.start + len(e.insert) - pos
    return out


_SENTENCE_END = re.compile(r"[.?!]+\s+(?=\S)")
OPEN_TAIL_WORDS = 6   # no sentence end at all: keep this many newest words open


def open_sentence_start(text: str) -> int | None:
    """Offset where the sentence still being spoken begins: just after the last .?! that
    has words after it. With none, a long run keeps its newest OPEN_TAIL_WORDS words open.
    None = nothing closed yet."""
    last = None
    for m in _SENTENCE_END.finditer(text):
        last = m.end()
    if last is not None:
        return last
    words = list(_TOKEN.finditer(text))
    if len(words) >= 2 * OPEN_TAIL_WORDS + 12:
        return words[-OPEN_TAIL_WORDS].start()
    return None


# A sentence opening with one of these takes back something in the sentence before it:
# "I'm going to the gym on Tuesday. Actually, Wednesday." That earlier sentence may already
# be fixed and closed, so the fix has to reopen it or the correction is typed as words.
_TAKES_BACK = re.compile(
    r"^[\s\"'(,.-]*(?:(?:no+|nope|wait|sorry|oops)[,.!]|actually\b|i mean\b|i meant\b|"
    r"scratch that\b|strike that\b|or rather\b|make (?:that|it)\b|correction\b|"
    r"change (?:that|it) to\b)",
    re.IGNORECASE)


def takes_back(text: str) -> bool:
    """`text` starts with a spoken self-correction aimed at what came before it."""
    return _TAKES_BACK.match(text) is not None


def reopen_start(text: str, start: int) -> int:
    """Where a fix of text[start:] should begin: `start`, or the start of the sentence
    before it when text[start:] opens by taking part of that sentence back."""
    if start <= 0 or not takes_back(text[start:]):
        return start
    prev = open_sentence_start(text[:start].rstrip())    # where that closed sentence began
    return 0 if prev is None else min(prev, start)


def key_count(ops: list[tuple[str, int | str]]) -> int:
    return sum(len(v) if k == "text" else v for k, v in ops)  # type: ignore[arg-type]


def deleted_inserted(edits: list[Edit]) -> tuple[int, int]:
    return sum(e.end - e.start for e in edits), sum(len(e.insert) for e in edits)


def safe_to_delete(span: str) -> bool:
    """One backspace or arrow moves one grapheme, but the edits count code points. They
    only agree for plain text: no emoji (non-BMP), joiners, variation selectors or
    combining marks anywhere the caret walks over or deletes."""
    for ch in span:
        if ord(ch) > 0xFFFF or ch in "\u200d\ufe0e\ufe0f" or unicodedata.combining(ch):
            return False
    return True
