"""The subject on screen, and its vocabulary ([cleanup] topic_terms).

When the front window is full of one technical subject (a page of calculus, a physics
problem set, a chemistry lab), the words being dictated are probably that subject's too, and
the speech model mishears its jargon as everyday words: "icon value" for eigenvalue, "tailor
series" for Taylor series. The term said is usually not on screen, so "Words on screen" can't
help. Each pack below lists a subject's jargon; the terms that sound like what was just said
go to the fixing model as possible mishearings, and it decides from the sentence.

Detection needs several of the subject's words in the window (read by focus.capture: the
field, the title, and the OCR of the window, so a picture of a formula counts). The screen's
text is used for the count and dropped; only the subject's name and the matched terms leave
this module.

A pack holds jargon only. An everyday word that is also a term ("limit", "series", "field")
is heard right already, and listing it would offer it for every word that rhymes."""

from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import phonetic

log = logging.getLogger("dictum")

MIN_POINTS = 8            # how much of a subject must be on screen: a jargon word is 2, a common one 1
MAX_SYMBOL_POINTS = 6     # what notation adds to the words; = and ^ are not counted (code has them)
STRONG_NOTATION = 5       # this many different math symbols decide it alone: a picture of formulas has no words
MAX_DETECT_CHARS = 20_000
MAX_TOKEN_CHARS = 40      # nothing longer is a spoken word
# A term heard as several words ("icon value", "rhyme on sum") is rarely an accident. One whole
# everyday word next to a term ("cousin"/"cosine", "radiant"/"radian") often is, so it must be closer.
SOUNDS_ALIKE = 0.8        # "icon value"/"eigenvalue" 0.8, "rhyme on sum"/"Riemann sum" 1.0
CLEAR_SOUND = 0.86        # below this the spelling must vouch for it too:
SPELLED_ALIKE = 0.72      # "icon value" is spelled 0.74 like eigenvalue, "tacky cardia" 0.91 like tachycardia
ALIKE = 1.5               # sound + spelling: "icon value" 1.54, "rhyme on sum" 1.6, "stoy key ometry" 1.61
SHORT_SOUNDS_ALIKE = 1.0  # four consonants or fewer ("voir dear"/"voir dire", "keens ian"/"Keynesian") must
SHORT_ALIKE = 1.7         # agree fully: there are few of them to disagree
LONGER_RUN = 0.08         # what each further word adds: "dike stras algorithm" is the whole term, not the name in it
ONE_WORD_SPELLED = 0.86   # "jacobean"/"Jacobian" 0.875, "cousin"/"cosine" 0.83 (left alone)
EXACT = 3.0               # the score of a term said letter for letter: above any likeness
MIN_SOUND_KEY = 4         # shorter consonant skeletons match half the dictionary, so the spelling decides:
FEW_SOUNDS_SPELLED = 0.8  # "co sign"/"cosine" 0.83
FULL_SOUND_KEY = 5
MIN_TERM_LETTERS = 6      # a shorter term is one letter from an everyday word ("prime"/"crime")
MAX_RUN_WORDS = 4         # a term is heard as up to this many words ("my toe con dria")
MAX_HINT_TERMS = 8
MAX_DICTATED_WORDS = 250  # bounds the search on a very long dictation: the end is what is being fixed
MAX_TOPICS = 2            # a page of regression is statistics and machine learning
SECOND_TOPIC_SHARE = 0.6  # the second subject must be nearly as present as the first
TOPIC_JOIN = " + "
LETTERS_APART = 4         # one word with more letters than this that the term lacks (or the reverse) is never it
SOUNDS_APART = 4          # the same for the sounds of a phrase: with a few thousand terms most are skipped on this
PACK_DIR = Path(__file__).parent / "topic_packs"
EVERYDAY_FILE = "_everyday.txt"

_SYMBOLS = frozenset("∫∑∏√∞≤≥≠≈±∂∇∈∉⊂⊆∪∩∀∃⇒⇔→αβγδεθλμπσφψωΔΣΩ")
_LATEX = re.compile(r"\\(?:frac|int|sum|sqrt|lim|alpha|beta|theta|lambda|pi|partial|nabla|begin\{)")
_TOKEN = re.compile(r"[a-z]+")
_NOT_LETTER = re.compile(r"[\W\d_]")
_SAID = re.compile(r"[^\W\d_][\w'’-]*")
_POSSESSIVE = re.compile(r"['’]s$")


def _letters(text: str) -> str:
    """Lowercase ASCII letters only: how two spellings are compared."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", plain)


def _canon(word: str) -> str:
    """One form for a word and its plural, so "atoms" and "atom" count once."""
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


@dataclass(frozen=True)
class Term:
    text: str       # as it should be written
    letters: str
    sound: str
    mask: int       # which letters it has, and which sounds: a cheap first test (see _near)
    sound_mask: int
    onset: str      # the sound it starts with


def _mask(letters: str) -> int:
    bits = 0
    for c in letters:
        bits |= 1 << (ord(c) - 48)      # sound keys hold a-z and "0" (th)
    return bits


@lru_cache(maxsize=4096)
def _sound(letters: str) -> str:
    """phonetic.key with every opening vowel written the same: "icon" and "eigen" start alike."""
    key = phonetic.key(letters)
    return ("a" + key[1:]) if key[:1] in ("a", "e", "i", "o", "u") else key


_ONSETS = {"s": "k", "j": "g"}     # "shroud inger"/"Schrödinger", "jif"/"gif": heard as each other


def _onset(sound: str) -> str:
    """The first sound, every vowel counting as the same one: a mishearing keeps how the
    term starts ("icon value"/"eigenvalue", "tailor"/"Taylor"), a chance likeness often
    doesn't ("the information"/"chair conformation")."""
    return _ONSETS.get(sound[:1], sound[:1])      # _sound writes every opening vowel as "a"


@lru_cache(maxsize=8192)
def _term(text: str) -> Term:
    letters = _letters(text)
    sound = _sound(letters)
    return Term(text, letters, sound, _mask(letters), _mask(sound), _onset(sound))


def _read_words(name: str) -> frozenset[str]:
    try:
        lines = (PACK_DIR / name).read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        log.exception("topics: %s could not be read", name)
        return frozenset()
    return frozenset(w for line in lines if not line.startswith("#") for w in line.split())


EVERYDAY: frozenset[str] = _read_words(EVERYDAY_FILE)
_ENDINGS = ("s", "es", "ed", "d", "ing", "ly", "er", "est")


@lru_cache(maxsize=8192)
def _everyday(word: str) -> bool:
    """A word nearly every sentence uses, in any of its common forms."""
    if word in EVERYDAY:
        return True
    return any(word.endswith(e) and (word[:-len(e)] in EVERYDAY or word[:-len(e)] + "e" in EVERYDAY)
               for e in _ENDINGS)


@dataclass(frozen=True)
class _Vocabulary:
    """Terms to look for in a dictation: a subject's, or the ones learned from the screen."""
    source: str                             # the subject, or "" for learned words
    by_letters: dict[str, Term]
    by_length: dict[int, tuple[Term, ...]]  # the ones long enough to match by sound
    common: frozenset[str]                  # a phrase holding one of these is left alone


def _vocabulary(source: str, terms: tuple[Term, ...], common: frozenset[str] = frozenset()) -> _Vocabulary:
    lengths: dict[int, list[Term]] = {}
    for term in terms:
        if len(term.letters) >= MIN_TERM_LETTERS:
            lengths.setdefault(len(term.letters), []).append(term)
    return _Vocabulary(source, {t.letters: t for t in terms},
                       {n: tuple(ts) for n, ts in lengths.items()}, common)


@dataclass(frozen=True)
class Pack:
    name: str                   # as the fixing model reads it: "mathematics"
    terms: tuple[Term, ...]
    jargon: frozenset[str]      # one-word terms: each marks the subject (2 points), as _canon writes them
    phrases: frozenset[str]     # longer terms, also 2 points each when the screen has the whole phrase
    common: frozenset[str]      # everyday words it also uses (1 point each), as _canon writes them
    vocabulary: _Vocabulary


def _phrase(text: str) -> tuple[str, ...]:
    return tuple(_canon(w) for w in (_letters(p) for p in re.split(r"[\s-]+", text)) if w)


def _eponym(term: str) -> str | None:
    """The name a longer term starts with, said on its own as often as in full: "Bonferroni"
    from "Bonferroni correction", "Dijkstra" from "Dijkstra's algorithm"."""
    first, _, rest = term.partition(" ")
    name = _POSSESSIVE.sub("", first).rstrip("'’")
    if not rest or not name[:1].isupper() or not name[1:].islower() or not name.isalpha():
        return None
    return name if len(name) >= MIN_TERM_LETTERS and not _everyday(name.lower()) else None


def _pack(name: str, listed: list[str], common: list[str]) -> Pack:
    listed = listed + [e for e in map(_eponym, listed) if e]
    terms = tuple(_term(t) for t in dict.fromkeys(listed))
    weak = frozenset(_canon(w) for w in common)
    words = [_phrase(t.text) for t in terms]
    jargon = frozenset(w[0] for w in words if len(w) == 1 and len(w[0]) >= MIN_TERM_LETTERS and w[0] not in weak)
    phrases = frozenset(" ".join(w) for w in words if 1 < len(w) <= MAX_RUN_WORDS)
    return Pack(name, terms, jargon, phrases, weak, _vocabulary(name, terms, weak))


def read_pack(text: str) -> Pack:
    """A pack file (topic_packs/FORMAT.md): a name, the terms, the everyday words."""
    name, section = "", ""
    parts: dict[str, list[str]] = {"terms": [], "common": []}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("name:"):
            name = line[5:].strip()
        elif line in ("terms:", "common:"):
            section = line[:-1]
        elif section == "terms":
            parts["terms"] += [t.strip() for t in line.split(";") if t.strip()]
        elif section == "common":
            parts["common"] += line.lower().split()
    if not name or not parts["terms"]:
        raise ValueError("a pack needs a name and terms")
    return _pack(name, parts["terms"], parts["common"])


def _load_packs() -> dict[str, Pack]:
    packs = {}
    for path in sorted(PACK_DIR.glob("[!_]*.txt")):
        try:
            pack = read_pack(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.exception("topics: %s could not be read", path.name)    # one bad file loses one subject
            continue
        packs[pack.name] = pack
    return packs


PACKS: dict[str, Pack] = _load_packs()
MATH = "mathematics"      # the one subject notation alone can decide


def _points(pack: Pack, words: frozenset[str], phrases: frozenset[str], symbols: int) -> int:
    jargon = len(pack.jargon & words) + len(pack.phrases & phrases)
    if jargon == 0 and symbols < 2:    # everyday words alone ("force", "base", "vector") prove nothing
        return 0
    return 2 * jargon + len(pack.common & words) + min(symbols, MAX_SYMBOL_POINTS)


def _screen_words(text: str) -> list[str]:
    spaced = _NOT_LETTER.sub(" ", text)     # before accents fold: "Hessian×Jacobian" is two words
    plain = unicodedata.normalize("NFKD", spaced).encode("ascii", "ignore").decode().lower()
    return [_canon(w) for w in _TOKEN.findall(plain)]


def detect(text: str) -> str:
    """The subject this screen is full of ("mathematics"), two when it is full of both
    ("statistics + machine learning"), or "" when there is too little of any."""
    text = text[:MAX_DETECT_CHARS]
    if not text:
        return ""
    ordered = _screen_words(text)
    words = frozenset(ordered)
    phrases = frozenset(" ".join(ordered[i:i + n]) for n in range(2, MAX_RUN_WORDS + 1)
                        for i in range(len(ordered) - n + 1))
    symbols = len(_SYMBOLS & set(text)) + len(set(_LATEX.findall(text)))
    scores: dict[str, int] = {}
    for pack in PACKS.values():
        # notation is shared by every subject; only mathematics may be decided by it
        scores[pack.name] = _points(pack, words, phrases, symbols if pack.name == MATH else 0)
    if symbols >= STRONG_NOTATION and MATH in scores:
        scores[MATH] = max(scores[MATH], MIN_POINTS)
    ranked = sorted(scores.items(), key=lambda s: (-s[1], s[0]))
    top = ranked[0][1] if ranked else 0
    if top < MIN_POINTS:
        return ""
    return TOPIC_JOIN.join(name for name, points in ranked[:MAX_TOPICS]
                           if points >= MIN_POINTS and points >= SECOND_TOPIC_SHARE * top)


@lru_cache(maxsize=1)
def _every_term() -> frozenset[str]:
    return frozenset(letters for pack in PACKS.values() for letters in pack.vocabulary.by_letters)


def is_term(word: str) -> bool:
    """Whether some subject already lists this word (seen.py doesn't learn those)."""
    return _letters(word) in _every_term()


def names(topic: str) -> list[str]:
    """The subjects in what detect() returned."""
    return [pack.name for pack in _packs(topic)]


def _packs(topic: str) -> list[Pack]:
    return [PACKS[name] for name in topic.split(TOPIC_JOIN) if name in PACKS]


@dataclass(frozen=True)
class _Run:
    """Up to MAX_RUN_WORDS words said one after another with only spaces between them."""
    start: int          # word positions, end exclusive
    end: int
    text: str           # the dictation's own characters, so the model finds it in the text
    core: str           # the same without a closing possessive: what is compared
    letters: str
    possessive: str     # "'s" as it was said, or ""
    words: tuple[str, ...]


def _runs(dictated: str) -> list[_Run]:
    said = list(_SAID.finditer(dictated))[-MAX_DICTATED_WORDS:]
    usable = [bool(_letters(m.group())) and len(m.group()) <= MAX_TOKEN_CHARS for m in said]
    out = []
    for i, first in enumerate(said):
        for j in range(i, min(i + MAX_RUN_WORDS, len(said))):
            # a number, a full stop or a word in another script ends the phrase
            if not usable[j] or (j > i and dictated[said[j - 1].end():said[j].start()].strip()):
                break
            text = dictated[first.start():said[j].end()]
            owned = _POSSESSIVE.search(text)
            core = text[:owned.start()] if owned else text
            out.append(_Run(i, j + 1, text, core, _letters(core), owned.group() if owned else "",
                            tuple(_canon(_letters(m.group())) for m in said[i:j + 1])))
    return out


def _already_right(written: str, term: str) -> bool:
    """Said and written the same; a capital is only owed where the term has one (Taylor)."""
    return written == term or (written.lower() == term.lower() and term == term.lower())


def _ratio(a: str, b: str, cutoff: float) -> float:
    """difflib's ratio, or 0.0 below the cutoff (the cheap upper bounds are tried first)."""
    m = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if m.real_quick_ratio() < cutoff or m.quick_ratio() < cutoff:
        return 0.0
    ratio = m.ratio()
    return ratio if ratio >= cutoff else 0.0


def _score(letters: str, sound: str, one_word: bool, term: Term) -> float:
    """How likely these letters are a mishearing of the term: 0, or spelling and sound together
    (up to 2). Several words must sound like the term and be spelled something like it: with
    thousands of terms, one or the other alone happens by chance ("current situation" is
    spelled like quantization, "t squared" has the consonants of tachycardia). One word must
    be nearly the term's spelling."""
    if abs(len(letters) - len(term.letters)) > max(2, len(term.letters) // 3):
        return 0.0
    if one_word:
        spelled = _ratio(letters, term.letters, ONE_WORD_SPELLED)
        return 1.0 + spelled if spelled else 0.0
    if len(sound) < MIN_SOUND_KEY or len(term.sound) < MIN_SOUND_KEY:
        spelled = _ratio(letters, term.letters, FEW_SOUNDS_SPELLED)   # too few sounds to compare
        return 1.0 + spelled if spelled else 0.0
    short = min(len(sound), len(term.sound)) < FULL_SOUND_KEY
    sounds = _ratio(sound, term.sound, SHORT_SOUNDS_ALIKE if short else SOUNDS_ALIKE)
    if not sounds:
        return 0.0
    spelled = _ratio(letters, term.letters, (SHORT_ALIKE if short else ALIKE) - sounds)
    if not spelled or (sounds < CLEAR_SOUND and spelled < SPELLED_ALIKE):
        return 0.0
    return sounds + spelled


def _exact(run: _Run, by_letters: dict[str, Term]) -> str | None:
    """The term this run is letter for letter ("eigen value", "hessian", "eigen vectors"), as
    it should be written here, or None."""
    term = by_letters.get(run.letters)
    if term is not None:
        return term.text
    if run.letters.endswith("s"):
        term = by_letters.get(run.letters[:-1])
        if term is not None:
            return term.text + "s"
    return None


def _near(mask: int, sound_mask: int, one_word: bool, term: Term) -> bool:
    """Whether the two share enough letters (one word) or sounds to be worth comparing in full."""
    if one_word:
        return (mask ^ term.mask).bit_count() <= LETTERS_APART
    return (sound_mask ^ term.sound_mask).bit_count() <= SOUNDS_APART


def _closest(run: _Run, vocabulary: _Vocabulary) -> tuple[float, str] | None:
    """The term this run sounds most like, and how much; a plural is offered as a plural."""
    forms = [(run.letters, "")]
    if run.letters.endswith("s") and not run.possessive:
        forms.append((run.letters[:-1], "s"))           # "rhyme on sums" is Riemann sums
    one_word = run.end - run.start == 1
    best: tuple[float, str] | None = None
    for letters, plural in forms:
        sound = _sound(letters)
        mask, sound_mask, onset = _mask(letters), _mask(sound), _onset(sound)
        for length, terms in vocabulary.by_length.items():
            if abs(len(letters) - length) > max(2, length // 3):
                continue
            for term in terms:
                if (term.onset != onset or not _near(mask, sound_mask, one_word, term)
                        or (plural and term.letters.endswith("s"))):
                    continue
                score = _score(letters, sound, one_word, term)
                if score and (best is None or score > best[0]):
                    best = (score, term.text + plural)
    return best


@lru_cache(maxsize=4)
def _learned(words: tuple[str, ...]) -> _Vocabulary:
    return _vocabulary("", tuple(_term(w) for w in words))


def _is_word(word: str) -> bool:
    """macOS's spell checker; when it can't be asked, every word counts as a real one."""
    try:
        from .learn import spelled_right

        return spelled_right(word)
    except Exception:  # noqa: BLE001 - no AppKit: offer nothing learned for a single word
        return True


@lru_cache(maxsize=8)
def _found(dictated: str, topic: str, learned: tuple[str, ...], limit: int,
           is_word: Callable[[str], bool]) -> tuple[tuple[str, str, str], ...]:
    """(what was said, the term it may be, the subject it is from or "" for a learned word)."""
    vocabularies = [p.vocabulary for p in _packs(topic)]
    if learned:
        vocabularies.append(_learned(learned))
    if not vocabularies or not dictated or limit <= 0:
        return ()
    runs = _runs(dictated)
    scored: list[tuple[float, _Run, str, str]] = []
    claimed: set[int] = set()
    # First the runs that are a term letter for letter, the longest first ("Cauchy Schwarz"
    # before "Cauchy"). Written right ("cosine", "Taylor series", "cosine's") they are settled:
    # nothing is offered for them or for a longer phrase around them ("cosine of"). Written
    # wrong ("eigen value", "hessian") they are the surest fix.
    for run in sorted(runs, key=lambda r: r.start - r.end):
        span = set(range(run.start, run.end))
        if span & claimed:
            continue
        several = len(span) > 1
        if several and all(_everyday(_letters(w)) for w in run.core.split()):
            continue                    # "drop out of school" is not dropout
        for vocabulary in vocabularies:
            term = _exact(run, vocabulary.by_letters)
            # one word is a learned word only when it is that word: "couldn't" is not "couldnt"
            if term is None or (not vocabulary.source and not several and run.core.lower() != term.lower()):
                continue
            claimed |= span
            if not _already_right(run.core, term):
                scored.append((EXACT + len(span) / 100, run, term + run.possessive, vocabulary.source))
            break
    tried: dict[tuple[str, bool, bool, int], tuple[float, str] | None] = {}   # a phrase said twice is searched once
    for run in runs:
        if len(run.letters) < MIN_TERM_LETTERS - 2 or claimed & set(range(run.start, run.end)):
            continue
        plain = [_everyday(_letters(w)) for w in run.core.split()]
        if all(plain):                                              # "can you" is not Canopus
            continue
        one_word = run.end - run.start == 1
        best: tuple[float, str, str] | None = None
        for vocabulary in vocabularies:
            # nor is a phrase of everyday words and the subject's own: "a tangent" is never
            # arctangent, "partial derivatives" never antiderivative
            if all(p or w in vocabulary.common for p, w in zip(plain, run.words)):
                continue
            # A learned word has no subject to vouch for it: one real word said alone stays
            # as it is ("settings" is not the "Settinqs" the screen reader once saw).
            if not vocabulary.source and one_word and is_word(run.core):
                continue
            key = (run.letters, bool(run.possessive), one_word, id(vocabulary))
            if key not in tried:
                tried[key] = _closest(run, vocabulary)
            near = tried[key]
            if near is not None and (best is None or near[0] > best[0]):
                best = (near[0] + LONGER_RUN * (run.end - run.start - 1), near[1], vocabulary.source)
        if best is not None:
            scored.append((best[0], run, best[1] + run.possessive, best[2]))
    scored.sort(key=lambda s: (-s[0], s[1].end - s[1].start, s[1].start))   # ties: the fewest words
    taken: set[int] = set()
    out: list[tuple[str, str, str]] = []
    for _, run, term, source in scored:
        span = set(range(run.start, run.end))
        if span & taken:
            continue
        taken |= span           # every place it was said is settled, though the hint lists it once
        if not any((run.text, term) == o[:2] for o in out) and len(out) < limit:
            out.append((run.text, term, source))
    return tuple(out)


def _find(dictated: str, topic: str, learned: tuple[str, ...], limit: int,
          is_word: Callable[[str], bool]) -> tuple[tuple[str, str, str], ...]:
    try:
        return _found(dictated, topic, tuple(learned), limit, is_word)
    except TypeError:       # an is_word that can't be a cache key
        return _found.__wrapped__(dictated, topic, tuple(learned), limit, is_word)


def mishearings(dictated: str, topic: str, learned: tuple[str, ...] = (), *, limit: int = MAX_HINT_TERMS,
                is_word: Callable[[str], bool] = _is_word) -> list[tuple[str, str]]:
    """(what was said, the term it may be) for the terms that sound like part of the
    dictation, best first: the terms of the subject on screen, and the words learned from
    earlier screens (seen.py). What was said is quoted as it stands in the dictation. A
    phrase that is already one of the terms is left alone, and overlapping phrases give one
    entry."""
    return [(said, term) for said, term, _ in _find(dictated, topic, learned, limit, is_word)]


def hint(dictated: str, topic: str, learned: tuple[str, ...] = (), *,
         is_word: Callable[[str], bool] = _is_word) -> str:
    """The line for the fixing model; "" when there is no subject on screen and nothing
    learned sounds like what was said."""
    names = [p.name for p in _packs(topic)]
    found = _find(dictated, topic, learned, MAX_HINT_TERMS, is_word)
    line = f"Topic on screen: {', '.join(names)}." if names else ""
    for label, pairs in ((" Possible mishearings of its terms: ", [f for f in found if f[2]]),
                         (" Words seen on screen before that may have been misheard: ",
                          [f for f in found if not f[2]])):
        if pairs:
            line += label + "; ".join(f'"{said}" may be {term}' for said, term, _ in pairs) + "."
    if found:
        line += " Replace one only if the sentence is about that."
    return line.strip()
