"""Text fixes that need no model, so they cost milliseconds and can never invent a word.

What the other dictation apps do before (or instead of) asking a model, sized to what the
saved dictations show goes wrong: doubled words (51 of 522), fillers (12), dictionary names
in the wrong case or spelling, spoken line breaks. Run order in the pipeline:

    speech -> tidy() -> [model, only if needs_model()] -> format_commands() -> fit_to_cursor()
"""
from __future__ import annotations

import re
from typing import Callable

from .focus import TERMINALS      # the one list of terminals (focus.py's app categories)

# Not "mm" (millimetres), "er" (the ER) or "hm": each is also something people mean.
FILLERS = ("um", "umm", "uh", "uhh", "uhm", "erm", "hmm")
# Lowercase or Capitalised only: "UM" is a school. Not next to a hyphen: "mm-hmm" is an answer.
# Takes the comma after it, never the full stop: that belongs to the sentence.
_FILLER = re.compile(r"(?:(?<=^)|(?<=[\s,]))(?:%s)\b(?!-)(?:,|(?P<stop>[.!?](?![.\w])))?[ \t]*"
                     % "|".join(f for w in FILLERS for f in (w, w.capitalize())))
# A repeated word is a stutter only for words nobody repeats on purpose. Measured on 517
# saved dictations: collapsing any word broke "dot dot dot", "no no", "yo yo yo" and "thank
# you, you should", so the list is short and a comma between the two stops the match.
_STUTTER_WORDS = ("the", "a", "an", "to", "of", "and", "i")
_STUTTER = re.compile(r"\b(%s)(?: \1\b)+" % "|".join(_STUTTER_WORDS), re.IGNORECASE)
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([,.!?;:])")
_SPACES = re.compile(r"[ \t]{2,}")


def strip_fillers(text: str) -> str:
    """Text with nothing to remove comes back exactly as it was."""
    if not (_FILLER.search(text) or _STUTTER.search(text)):
        return text
    parts, last, raise_next = [], 0, False
    for m in _FILLER.finditer(text):
        chunk = text[last:m.start()]
        if raise_next and chunk:
            chunk = chunk[0].upper() + chunk[1:]
        parts.append(chunk)
        so_far = "".join(parts).rstrip()
        stop = m.group("stop")
        if stop in ("?", "!") and m.group().lower().startswith("hm"):
            parts.append(m.group())                      # "hmm?" asks something: it stays
            raise_next, last = False, m.end()
            continue
        opens = not so_far or so_far[-1] in ".!?"        # the filler starts a sentence
        if stop and not opens and so_far[-1] not in ":;-\u2014(":
            parts.append(text[m.start("stop"):m.end()])  # "he said hmm. Then": the stop and its space stay
        elif stop and not opens:
            parts.append(" ")                            # "tidy: um. ok": no stop after the colon
        # a filler that opened a sentence carried its capital, or was a whole sentence ("Uh. Next"):
        # the next word takes the capital over
        raise_next = opens and (m.group()[0].isupper() or bool(m.group("stop")))
        last = m.end()
    tail = text[last:]
    if raise_next and tail:
        tail = tail[0].upper() + tail[1:]
    out = _STUTTER.sub(r"\1", "".join(parts) + tail)
    out = _SPACE_BEFORE_PUNCT.sub(r"\1", out)
    out = re.sub(r",(?=[.!?])", "", out)             # "so, um." left "so,."
    out = _SPACES.sub(" ", out).strip()
    return out or text.strip()


def _key(s: str) -> str:
    return re.sub(r"[\s\-_.]", "", s).lower()


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ambiguous_alias(alias: str, is_word: Callable[[str], bool]) -> bool:
    """Made only of correctly spelled ordinary words ("to sauna", "shop on"): it may be meant
    as itself. One made-up word in it ("Zentriks", "dick dum") and it can only be the term."""
    parts = re.findall(r"[^\W\d_]+", alias)
    return bool(parts) and all(is_word(w.lower()) for w in parts)


def _starts_sentence(tokens: list[str], words: list[int], w: int) -> bool:
    """words[w] is the first word of the text, of a line, or after . ! ?"""
    if w == 0:
        return True
    gap = tokens[words[w] - 1] if words[w] - 1 > words[w - 1] else ""
    return "\n" in gap or tokens[words[w - 1]][-1] in ".!?"


FUZZY_MAX = 0.18          # edit distance / length; Handy's default for the same job
FUZZY_MIN_LEN = 5         # shorter words are too close to each other to guess


def apply_dictionary(text: str, terms: list[tuple[str, list[str]]],
                     is_word: Callable[[str], bool] = lambda w: True) -> str:
    """Dictionary terms written the way the dictionary has them. Three passes, safest first:
    1. a taught mishearing with a made-up word in it ("Zentriks") becomes its term. One made
       only of ordinary words ("to sauna" for "to Sonnet") is right some of the time, so a
       model that can read the sentence decides (needs_model() sends it there);
    2. a term said right but spaced or cased wrong ("github", "notebook lm") is rewritten,
       unless the term is also an ordinary word ("Sonnet", "Fable"), which only a model
       can tell apart;
    3. a word the spell checker doesn't know that is nearly a term ("Olama") becomes it.
    is_word(w) = w is a correctly spelled ordinary word; the default (everything is) turns
    passes 2's ordinary-word guard and pass 3 off, which is the safe direction."""
    if not terms or not text.strip():
        return text
    out = text
    for term, heard in sorted(terms, key=lambda t: -max((len(a) for a in t[1]), default=0)):
        for alias in sorted(heard, key=len, reverse=True):
            if ambiguous_alias(alias, is_word):
                continue
            out = re.sub(r"(?<!\w)%s(?!\w)" % re.escape(alias), lambda m: term, out, flags=re.IGNORECASE)
    by_key = {_key(t): t for t, _ in terms if not (" " not in t and is_word(t.lower()))}
    longest = max((len(t.split()) for t, _ in terms), default=1) + 1
    tokens = re.findall(r"\s+|[^\s]+", out)
    words = [i for i, t in enumerate(tokens) if not t.isspace()]
    done: list[str] = []
    w = 0
    while w < len(words):
        swapped = False
        for n in range(min(longest, len(words) - w), 0, -1):
            span = tokens[words[w]:words[w + n - 1] + 1]
            # one phrase only: plain spaces between its words, and no word but the last
            # may end a clause ("I love AI. Studio time" is not "AI Studio")
            if n > 1 and (any(t.isspace() and not re.fullmatch(r"[ \t]+", t) for t in span)
                          or any(t[-1] in ".,!?;:" for t in span[:-1] if not t.isspace())):
                continue
            core = "".join(span)
            lead = re.match(r"^[\"'(\[]*", core).group()
            trail = re.search(r"(?:['\u2019]s)?[\"')\].,!?;:]*$", core[len(lead):]).group()
            body = core[len(lead):len(core) - len(trail)] if trail else core[len(lead):]
            term = by_key.get(_key(body))
            if (term is None and n == 1 and len(body) >= FUZZY_MIN_LEN and body.isalpha() and not is_word(body.lower())
                    and not (body[0].isupper() and (not _starts_sentence(tokens, words, w)
                                                    or trail.startswith(",")))):   # a name, or "Markus, can you..."
                near = [(t, _edit_distance(body.lower(), t.lower()) / max(len(body), len(t)))
                        for t, _ in terms if " " not in t and abs(len(t) - len(body)) <= 2]
                near = [x for x in near if x[1] <= FUZZY_MAX]
                if len(near) == 1 or (near and sorted(d for _, d in near)[0] < sorted(d for _, d in near)[1]):
                    term = min(near, key=lambda x: x[1])[0]
            if term is not None and body != term:
                done.append(lead + term + trail)
                swapped = True
            elif term is not None:
                done.append(core)
                swapped = True
            if swapped:
                if w + n < len(words):
                    done.append(tokens[words[w + n - 1] + 1] if words[w + n - 1] + 1 < words[w + n] else "")
                w += n
                break
        if not swapped:
            done.append(tokens[words[w]])
            if w + 1 < len(words):
                done.append("".join(tokens[words[w] + 1:words[w + 1]]))
            w += 1
    lead_ws = tokens[0] if tokens and tokens[0].isspace() else ""
    tail_ws = tokens[-1] if tokens and tokens[-1].isspace() else ""
    return lead_ws + "".join(done) + tail_ws


def tidy(text: str, terms: list[tuple[str, list[str]]] = (), is_word: Callable[[str], bool] = lambda w: True,
         rules=None) -> str:
    """Everything that is safe before a model sees the text. rules (spoken.Rules) switches on
    the spoken-formatting rules that run here; None or all off changes nothing."""
    text = strip_fillers(text)
    if rules is not None:
        from . import spoken
        text = spoken.pre(text, rules)
    return apply_dictionary(text, list(terms), is_word)


# ---- spoken formatting, after the model (a model deletes "new line" as filler)

# Only as its own clause: at the start or after punctuation, and followed by punctuation or
# the end. "a new line of products" and "add a new line here" stay words. A bullet has to
# open a sentence: "as discussed, next bullet we need X" is talk about one.
_BREAK = re.compile(r"(?:^|(?<=[.,!?;:]))[ \t]*new (line|paragraph)[ \t]*(?:[.,!?;:][ \t]*|$)", re.IGNORECASE)
_BULLET = re.compile(r"(?:^|(?<=[.!?:\n\x00]))[ \t]*(?:bullet point|next bullet)[,:]?[ \t]+", re.IGNORECASE)
_MARK = "\x00"            # right after a break this function made
# Line breaks run a command; Esc, Ctrl-O and the other control keys can too, or end a
# bracketed paste early. Tab stays: it only completes.
_TERMINAL_KEYS = re.compile(r"\s*[\x00-\x08\x0a-\x1f\x7f]+\s*")


def terminal_safe(text: str, app: str) -> str:
    """In a terminal app every line break or control key becomes a space, whoever wrote the
    text: a cleanup model, a snippet or a voice rewrite."""
    if app in TERMINALS and _TERMINAL_KEYS.search(text):
        return _TERMINAL_KEYS.sub(" ", text).strip()
    return text


def format_commands(text: str, app: str = "") -> str:
    """"new line", "new paragraph" and "bullet point" become what they name. In a terminal a
    pasted line break can run a command, so there they become a space. Text with no command
    in it comes back exactly as it was, except that a terminal never gets a line break,
    whoever wrote it (a cleanup model could be talked into adding one)."""
    text = terminal_safe(text, app)
    if _MARK in text or not (_BREAK.search(text) or _BULLET.search(text)):
        return text
    if app in TERMINALS:
        out = _SPACES.sub(" ", _BULLET.sub(" ", _BREAK.sub(" ", text))).strip()
        return out or text
    out = _BREAK.sub(lambda m: ("\n\n" if m.group(1).lower() == "paragraph" else "\n") + _MARK, text)
    out = _BULLET.sub("\n- " + _MARK, out)
    out = re.sub(r"[ \t]+\n", "\n", out)
    # the word after a break starts a line: capital, unless it has its own casing (iPhone)
    out = re.sub(_MARK + r"(-? ?)" + _MARK + "?([a-z])(?![a-z]*[A-Z])", lambda m: m.group(1) + m.group(2).upper(), out)
    out = out.replace(_MARK, "")
    out = re.sub(r"\n{3,}", "\n\n", out).strip("\n").strip()
    return out or text


# ---- fitting the text to what is already in the field

_OPENERS = "([{\u201c\u2018/@#"
_KEEP_CAPITAL = re.compile(r"^(I|I'[a-z]+)\b")


def _opens(tail: str) -> bool:
    """The field ends with something text follows directly: a bracket, or a quote that opens."""
    last = tail[-1]
    if last in _OPENERS:
        return True
    return last in "\"'" and (len(tail) == 1 or tail[-2].isspace() or tail[-2] in "([{")


def fit_to_cursor(text: str, before: str, ordinary: Callable[[str], bool] = lambda w: False) -> str:
    """A dictation that continues a sentence already in the field gets a space in front, and
    loses its capital only when its first word is an ordinary word (ordinary("then") is True,
    ordinary("monday") and ordinary("alice") are not, so names and days keep theirs). After a
    colon the capital stays. Nothing changes when the field can't be read (before == "")."""
    if not text or not before:
        return text
    tail = before.rstrip(" \t")
    if not tail or tail.endswith("\n"):
        return text
    last = tail[-1]
    out = text
    first = out.split(None, 1)[0].strip("\"'.,!?;:") if out.split() else ""
    if ((last.isalnum() or last in ",;") and first.isalpha() and first[:1].isupper() and first[1:].islower()
            and not _KEEP_CAPITAL.match(out) and ordinary(first.lower())):
        k = out.index(first)
        out = out[:k] + first[0].lower() + out[k + 1:]
    if before[-1] not in " \t\n" and not _opens(tail) and not out.startswith("\n"):
        out = " " + out
    return out


# ---- does this dictation need a model at all?

# Anywhere in the text, not only at its start (polish._TAKES_BACK is anchored there). Common
# words like "actually" send plenty of fine sentences to the model: the safe direction.
_SELF_CORRECTION = re.compile(
    r"\b(?:no,? wait|wait,? no|scratch that|strike that|i mean|i meant|or rather|actually|sorry|"
    r"correction|make (?:that|it)|change (?:that|it) to|never ?mind|nope|oops|let me rephrase|rather)\b",
    re.IGNORECASE)


def corrects_itself(text: str) -> bool:
    """The text has a cue that takes something back or restates it ("no wait", "actually",
    "I mean", "never mind"...). Paste mode in parts keeps such words with what they correct."""
    return _SELF_CORRECTION.search(text) is not None


# Spoken padding a model removes and a rule can't safely ("I like it", "you know the one").
_PADDING = re.compile(r"\b(?:like|you know|basically|literally|kind of|sort of|i guess|or something|or whatever)\b",
                      re.IGNORECASE)
_ASKS = re.compile(r"(?:is|are|was|were|do|does|did|can|could|should|would|will|what|why|how|when|where|who|which)\b",
                   re.IGNORECASE)
GATE_MAX_WORDS = 12


def needs_model(text: str, terms: list[tuple[str, list[str]]] = (),
                is_word: Callable[[str], bool] = lambda w: True, max_words: int = GATE_MAX_WORDS) -> str:
    """Why a model should look at this already-tidied text, or "" when it can be pasted as it
    is. About half of saved dictations needed no word changed, and waiting on a model for
    those is most of the delay. When unsure the answer is yes: a wrong "no" costs polish,
    never content."""
    stripped = text.strip()
    words = stripped.split()
    if not words:
        return ""
    if len(words) > max_words:
        return "long"
    if _SELF_CORRECTION.search(stripped):
        return "self-correction"
    if _PADDING.search(stripped):
        return "padding"
    if not (stripped[0].isupper() or stripped[0].isdigit()) or stripped[-1] not in ".!?":
        return "unpunctuated"
    if stripped[-1] == "." and _ASKS.match(stripped.rsplit(". ", 1)[-1] if ". " in stripped else stripped):
        return "question"
    lowered = stripped.lower()
    for term, heard in terms:
        for alias in heard:
            if re.search(r"(?<!\w)%s(?!\w)" % re.escape(alias.lower()), lowered):
                return "mishearing"
    known = {w.lower() for term, _ in terms for w in term.split()}
    for raw in words:
        w = raw.strip("\"'()[]{}.,!?;:")
        if w.isalpha() and len(w) > 2 and not w.isupper() and w.lower() not in known and not is_word(w.lower()):
            return "unknown word"
    if any(len(s.split()) > 28 for s in re.split(r"(?<=[.!?])\s+", stripped)):
        return "run-on"
    return ""
