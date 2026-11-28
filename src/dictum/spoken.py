"""Spoken formatting: what a dictation says it wants written a certain way. Pure text in, text
out, no model, no network, nothing logged. Seven rules, each behind its own switch in the
[format] section of the config. symbols and times are on by default, the other five off until
the user turns them on:

    symbols             "twenty dollars" -> "$20", "fifteen percent" -> "15%", "fifteen point nine" -> "15.9"
    times               "three p m" -> "3 p.m."
    dates               "november twenty first" -> "November 21"
    lists               "first, a. second, b. third, c." -> a numbered list
    email_layout        a greeting and a sign-off on their own lines, in mail apps
    spoken_punctuation  "comma", "question mark", "quote ... unquote" typed as the marks
    technical           "main dot py" -> main.py, "john at gmail dot com" -> john@gmail.com

Where each one runs (pipeline.py): pre() before the model (symbols, spoken_punctuation: the
model then sees real marks), finish() after it (everything but technical, because it needs the
model's sentence breaks), technical() last, right before snippets. With every switch off each
entry point returns its text untouched. `python -m dictum.spoken --diff FILE` shows what the
rules would have changed in saved dictations; it prints and saves nothing.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, fields
from pathlib import Path

from . import focus      # the app categories: terminals, technical apps, where mail is written


@dataclass(frozen=True)
class Rules:
    symbols: bool = False
    times: bool = False
    dates: bool = False
    lists: bool = False
    email_layout: bool = False
    spoken_punctuation: bool = False
    technical: bool = False

    @classmethod
    def from_names(cls, names: str) -> Rules:
        wanted = [n.strip() for n in names.split(",") if n.strip()]
        bad = [n for n in wanted if n not in RULE_NAMES]
        if bad:
            raise ValueError(f"unknown rule {bad[0]!r}; the rules are {', '.join(RULE_NAMES)}")
        return cls(**{n: True for n in wanted})


RULE_NAMES = tuple(f.name for f in fields(Rules))


def allows_line_breaks(app: str) -> bool:
    """False in a terminal, where normalize.terminal_safe turns every line break into a space."""
    return not focus.is_terminal(app)


# ---------------------------------------------------------------- entry points

def pre(text: str, rules: Rules | None) -> str:
    """Before the model (and after the filler rules)."""
    if rules is None:
        return text
    if rules.spoken_punctuation:
        text = spoken_punctuation(text)
    if rules.symbols:
        text = write_symbols(text)
    return text


def finish(text: str, rules: Rules | None, app: str = "", title: str = "", before: str = "") -> str:
    """After the model and the spoken line-break commands, before the text is fitted to the cursor."""
    if rules is None:
        return text
    if rules.symbols:
        text = write_symbols(text)
    if rules.times:
        text = write_times(text)
    if rules.dates:
        text = write_dates(text)
    if rules.lists:
        text = spoken_list(text, app)
        if text.startswith("1. ") and "\n" in text:    # a list after text on the same line starts its own line
            tail = before.rstrip(" \t")
            if tail and not tail.endswith("\n"):
                text = "\n" + text
    if rules.email_layout:
        text = email_layout(text, app, title, before)
    return text


def technical(text: str, rules: Rules | None, app: str = "") -> str:
    """After everything else, before snippets and @file tags."""
    if rules is None or not rules.technical:
        return text
    return write_technical(text, app)


# ---------------------------------------------------------------- number words

_ONES = {w: i for i, w in enumerate("one two three four five six seven eight nine".split(), 1)}
_TEENS = {w: 10 + i for i, w in enumerate(
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 20 + 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALES = {"thousand": 10 ** 3, "million": 10 ** 6, "billion": 10 ** 9}
_DIGIT_WORDS = {"zero": "0", "oh": "0", **{w: str(v) for w, v in _ONES.items()}}
_NUMBER_WORDS = (set(_ONES) | set(_TEENS) | set(_TENS) | set(_SCALES) | {"hundred", "zero"})
_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?|[A-Za-z]+")
_NUM_TAIL = re.compile(r"(?:\b(?:%s)|\d)[ \t-]+$" % "|".join(sorted(_NUMBER_WORDS)), re.IGNORECASE)


def _cardinal(words: list[str]) -> tuple[int, int] | None:
    """(value, words used) of the English cardinal number the list starts with, or None.
    "twenty twenty" is 20 (the second twenty starts another number), "five six" is 5."""
    n = len(words)
    if not n:
        return None
    if words[0] == "zero":
        return 0, 1
    total = cur = 0
    last = None
    prev_scale = 10 ** 12
    j = 0
    if words[0] == "a" and n > 1 and (words[1] == "hundred" or words[1] in _SCALES):
        cur, last, j = 1, "ones", 1
    while j < n:
        w = words[j]
        if w == "and" and last in ("hundred", "scale") and j + 1 < n and (
                words[j + 1] in _ONES or words[j + 1] in _TEENS or words[j + 1] in _TENS):
            j += 1
            continue
        if w in _ONES and last in (None, "hundred", "scale", "tens"):
            cur, last = cur + _ONES[w], "ones"
        elif w in _TEENS and last in (None, "hundred", "scale"):
            cur, last = cur + _TEENS[w], "teen"
        elif w in _TENS and last in (None, "hundred", "scale"):
            cur, last = cur + _TENS[w], "tens"
        elif w == "hundred" and last in ("ones", "teen", "tens") and 0 < cur < 100:
            cur, last = cur * 100, "hundred"
        elif w in _SCALES and last is not None and cur > 0 and _SCALES[w] < prev_scale:
            total += cur * _SCALES[w]
            cur, last, prev_scale = 0, "scale", _SCALES[w]
        else:
            break
        j += 1
    if last is None:
        return None
    return total + cur, j


class _Tok:
    __slots__ = ("s", "e", "w")

    def __init__(self, s: int, e: int, w: str) -> None:
        self.s, self.e, self.w = s, e, w


def _tokens(text: str) -> list[_Tok]:
    return [_Tok(m.start(), m.end(), m.group().lower()) for m in _TOKEN.finditer(text)]


def _gap(text: str, a: _Tok, b: _Tok) -> str:
    return text[a.e:b.s]


def _spaced(text: str, a: _Tok, b: _Tok) -> bool:
    g = _gap(text, a, b)
    return bool(g) and g.strip(" \t") == ""


def _joined(text: str, a: _Tok, b: _Tok) -> bool:
    """Next to each other inside one number: a space or a hyphen between."""
    g = _gap(text, a, b)
    return bool(g) and (g.strip(" \t") == "" or g == "-")


def _is_number_tok(t: _Tok) -> bool:
    return t.w in _NUMBER_WORDS or t.w[0].isdigit()


class _Amount:
    def __init__(self, shown: str, end: int, spelled: bool, value: int | None, decimals: int) -> None:
        self.shown, self.end, self.spelled, self.value, self.decimals = shown, end, spelled, value, decimals


def _group(digits: str) -> str:
    return f"{int(digits):,}" if re.fullmatch(r"\d{4,}", digits) else digits


def _amount(text: str, toks: list[_Tok], i: int) -> _Amount | None:
    t = toks[i]
    if t.w[0].isdigit():
        if i > 0 and _joined(text, toks[i - 1], t) and _is_number_tok(toks[i - 1]):
            return None
        frac = len(t.w.split(".")[1]) if "." in t.w else 0
        return _Amount(_group(t.w) if "," not in t.w and "." not in t.w else t.w, i + 1, False,
                       int(t.w.replace(",", "")) if "." not in t.w else None, frac)
    run = [t.w]
    k = i + 1
    while k < len(toks) and k - i < 30 and _joined(text, toks[k - 1], toks[k]) and not toks[k].w[0].isdigit():
        run.append(toks[k].w)
        k += 1
    got = _cardinal(run)
    if got is None:
        return None
    value, used = got
    end = i + used
    if i > 0 and _joined(text, toks[i - 1], t) and _is_number_tok(toks[i - 1]):
        return None
    shown, decimals = f"{value:,}", 0
    # "fifteen point nine": number, "point", then single digit words
    if (end < len(toks) and toks[end].w == "point" and _spaced(text, toks[end - 1], toks[end])):
        k = end + 1
        digits = ""
        words = []
        while k < len(toks) and toks[k].w in _DIGIT_WORDS and _spaced(text, toks[k - 1], toks[k]):
            digits += _DIGIT_WORDS[toks[k].w]
            words.append(toks[k].w)
            k += 1
        prev = toks[i - 1].w if i > 0 else ""
        if prev == "at" and _spaced(text, toks[i - 1], t):
            digits = ""                                 # "at one point two people": not a decimal
        elif words == ["oh"] and prev not in ("version", "v"):
            digits = ""
        if digits:
            shown, decimals, end, value = f"{shown}.{digits}", len(digits), k, None
            # "two point five point one": a version number, every "point" a dot. No unit can
            # follow it (decimals past 2 keep it out of money).
            while (end + 1 < len(toks) and toks[end].w == "point" and _spaced(text, toks[end - 1], toks[end])
                   and toks[end + 1].w in _DIGIT_WORDS and _spaced(text, toks[end], toks[end + 1])):
                k = end + 1
                more = ""
                while k < len(toks) and toks[k].w in _DIGIT_WORDS and _spaced(text, toks[k - 1], toks[k]):
                    more += _DIGIT_WORDS[toks[k].w]
                    k += 1
                shown, decimals, end = f"{shown}.{more}", 99, k
    return _Amount(shown, end, True, value, decimals)


def _cap(s: str) -> str:
    """Uppercase the first letter only of an all-lowercase first word (iOS, eBay stay as spoken)."""
    m = re.match(r"[A-Za-z]+", s)
    if m and m.group().islower():
        return s[0].upper() + s[1:]
    return s


_BEFORE_GUARD = set("_/@$€£.-")
_AFTER_GUARD = set("_/@-")


def _clear(text: str, start: int, end: int) -> bool:
    """Not inside a code identifier, a path, an address or a longer number."""
    if start > 0 and (text[start - 1].isalnum() or text[start - 1] in _BEFORE_GUARD):
        return False
    if end < len(text):
        c = text[end]
        if c.isalnum() or c in _AFTER_GUARD:
            return False
        if c == "." and end + 1 < len(text) and text[end + 1].isalnum():
            return False
    return True


# ---------------------------------------------------------------- 1. symbols

def write_symbols(text: str) -> str:
    """A number followed by dollars, euros, pounds sterling or percent becomes the symbol form;
    a spoken decimal becomes digits. Bare numbers never change."""
    toks = _tokens(text)
    edits: list[tuple[int, int, str]] = []
    i = 0
    while i < len(toks):
        a = _amount(text, toks, i) if ((toks[i].w in _NUMBER_WORDS or toks[i].w[0].isdigit()
                                        or toks[i].w == "a") and not _after_point(text, toks, i)) else None
        if a is None:
            i += 1
            continue
        j = a.end
        done = None
        if j < len(toks) and _spaced(text, toks[j - 1], toks[j]):
            u = toks[j].w
            if u == "percent":
                if toks[i].w != "a":                    # "a hundred percent sure" is an idiom, left as spoken
                    done = (a.shown + "%", j + 1)
            elif u in ("dollars", "dollar"):
                if (u == "dollars" or a.value == 1) and a.decimals in (0, 2):
                    done = ("$" + a.shown, j + 1)
                    cents = _cents(text, toks, j + 1) if a.decimals == 0 else None
                    if cents:
                        done = (f"${a.shown}.{cents[0]:02d}", cents[1])
            elif u in ("euros", "euro") and a.spelled and (u == "euros" or a.value == 1) and a.decimals in (0, 2):
                done = ("€" + a.shown, j + 1)
            elif u == "pounds" and j + 1 < len(toks) and toks[j + 1].w == "sterling" \
                    and _spaced(text, toks[j], toks[j + 1]) and a.decimals in (0, 2):
                done = ("£" + a.shown, j + 2)
        if done is not None and _range_tail(text, toks, i, money=done[0][0] in "$€£"):
            done = None                              # "five and $10", "five to 10%": a half-converted range
        if done is not None and done[0][0] == "$" and _year_dollars(toks, i, a):
            done = None                              # "in 2020 dollars" is a year's money, not $2,020
        if done is None and a.spelled and a.decimals:
            done = (a.shown, j)                      # a spoken decimal needs no unit
        if done is None:
            i = j
            continue
        repl, stop = done
        start, end = toks[i].s, toks[stop - 1].e
        if _clear(text, start, end):
            edits.append((start, end, repl))
        i = stop
    for s, e, r in reversed(edits):
        text = text[:s] + r + text[e:]
    return text


_RANGE_JOIN = {"to", "and", "or", "through", "till", "until"}
_YEAR_LEAD = {"in", "to", "constant", "real", "nominal", "chained", "of"}


def _range_tail(text: str, toks: list[_Tok], i: int, money: bool = False) -> bool:
    """The number at toks[i] ends a range whose first number is a spelled number word
    ("between five and ten dollars"): converting only the last would mix words and digits.
    With money, a first number in plain digits counts too ("between 5 and 10 dollars" stays as
    spoken, not "5 and $10"), unless it already carries a symbol ("$5 and 10 dollars")."""
    if i < 2 or toks[i - 1].w not in _RANGE_JOIN or not _spaced(text, toks[i - 2], toks[i - 1]):
        return False
    first = toks[i - 2]
    if money and first.w[0].isdigit() and not (first.s > 0 and text[first.s - 1] in "$€£"):
        return _spaced(text, toks[i - 1], toks[i])
    return first.w in _NUMBER_WORDS and _spaced(text, toks[i - 1], toks[i])


def _after_point(text: str, toks: list[_Tok], i: int) -> bool:
    """The number at toks[i] is the digits of a spoken decimal that starts with "point" ("point five",
    "point oh five"): with no number before the point there is nothing to write as 0.5 safely, and
    converting the digits alone would leave "point 5%" or "point $5"."""
    k = i - 1
    while k >= 0 and toks[k].w in _DIGIT_WORDS and _spaced(text, toks[k], toks[k + 1]):
        k -= 1
    return k >= 0 and toks[k].w == "point" and _spaced(text, toks[k], toks[k + 1])


def _year_dollars(toks: list[_Tok], i: int, a: _Amount) -> bool:
    return (a.value is not None and 1900 <= a.value <= 2100 and i > 0 and toks[i - 1].w in _YEAR_LEAD)


# What may follow a bare cents number ("two dollars fifty for the coffee"). Anything else
# ("five dollars twenty times", "five dollars and ten to spare") is a number of its own.
_CENTS_NEXT = frozenset({"for", "each", "per", "total", "tax", "please", "plus"})


def _cents(text: str, toks: list[_Tok], k: int) -> tuple[int, int] | None:
    """The cents after "dollars": (cents, index after them). "and fifty cents", "fifty cents",
    "and fifty-five cents", "and 50 cents", and a bare 10-99 the way prices are said ("two
    dollars fifty", "five dollars and twenty") when nothing follows for it to count."""
    if k >= len(toks) or not _spaced(text, toks[k - 1], toks[k]):
        return None
    m = k
    if toks[m].w == "and":
        m += 1
        if m >= len(toks) or not _spaced(text, toks[m - 1], toks[m]):
            return None
    start = m
    if toks[m].w[0].isdigit():
        if not re.fullmatch(r"\d{1,2}", toks[m].w):
            return None
        value, m = int(toks[m].w), m + 1
    else:
        run = [toks[m].w]
        m += 1
        while m < len(toks) and m - start < 3 and _joined(text, toks[m - 1], toks[m]) \
                and not toks[m].w[0].isdigit() and toks[m].w not in ("cents", "cent"):
            run.append(toks[m].w)
            m += 1
        got = _cardinal(run)
        if got is None:
            return None
        value, m = got[0], start + got[1]
    if not 1 <= value <= 99:
        return None
    if m < len(toks) and toks[m].w in ("cents", "cent") and _spaced(text, toks[m - 1], toks[m]):
        return value, m + 1
    if value < 10:                         # "five dollars one": not how a price is said
        return None
    if m < len(toks) and _spaced(text, toks[m - 1], toks[m]) and toks[m].w not in _CENTS_NEXT:
        return None                        # "five dollars twenty times": twenty counts the times
    return value, m


# ---------------------------------------------------------------- 2. times and dates

_HOUR_W = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
_MIN_W = (r"(?:oh|zero)[ -](?:one|two|three|four|five|six|seven|eight|nine)"
          r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
          r"|(?:twenty|thirty|forty|fifty)(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?")
_TIME = re.compile(
    r"(?<![\w/_.@:-])(?P<h>(?i:%s)|1[0-2]|[1-9])"
    r"(?:(?::(?P<md>\d\d))|[ \t]+(?P<mw>(?i:%s)))?"
    r"[ \t]?(?P<mer>[AaPp]\.[Mm]\.?|[AaPp][ ][Mm]|[Pp][Mm]|AM|am)(?![\w@/-])" % (_HOUR_W, _MIN_W))
_WORD_VALUE = {**{w: i for i, w in enumerate(_HOUR_W.split("|"), 1)}, **_TEENS, **_TENS, **_ONES}


def _words_value(words: str) -> int:
    parts = [p for p in re.split(r"[ -]", words.lower()) if p]
    if parts[0] in ("oh", "zero"):
        return _WORD_VALUE[parts[1]]
    return sum(_WORD_VALUE[p] for p in parts)


_BARE_MER = re.compile(r"[Pp][Mm]|AM")
_TIME_CUE = re.compile(r"\b(?:at|by|around|until|till|from|after|before|past|since)[ \t]+$", re.IGNORECASE)
_AM_CUE = re.compile(r"\b(?:at|around)[ \t]+$", re.IGNORECASE)
_DIGIT_RANGE_CUE = re.compile(r"\b(?:to|and|through|or)[ \t]+$", re.IGNORECASE)     # "between 2 and 3 pm"
_RANGE_AFTER = re.compile(r"[ \t]+(?:to|and|or|through)[ \t]+(?:1[0-2]|[1-9])(?::\d\d)?[ \t]?"
                          r"(?:[AaPp]\.[Mm]\.?|[Pp][Mm]|AM|am)(?![\w@/-])")     # "3 PM to 4 PM"
_RANGE_BEFORE = re.compile(r"\b(?:%s)[ \t]+(?:to|and|or|through|till|until)[ \t]+$"
                           % "|".join(sorted(_NUMBER_WORDS)), re.IGNORECASE)


def write_times(text: str) -> str:
    """"3 p.m." (lower case, dots) from "three p m", "3PM", "3:30pm", "eleven forty five pm."."""
    def sub(m: re.Match) -> str | None:
        before = text[:m.start()]
        if _NUM_TAIL.search(before):
            return None                                  # "twenty one p m" is not "twenty 1 p.m."
        if _RANGE_BEFORE.search(before):
            return None                                  # "between two and three pm": all or nothing
        gap = text[m.end("h"):m.start("mer")]
        if m.group("mer") == "am":
            # Lower-case "am" is also the verb, so only a digit hour said as a time: with minutes
            # ("by 7:30 am"), in a range ("9 am to 5 pm"), or after "at"/"around" ("at 9 am").
            # "it takes 3 am", "5 am I right" and "from 5 am I" stay as spoken.
            if not (m.group("h").isdigit() and (m.group("md") or _AM_CUE.search(before)
                                                or _DIGIT_RANGE_CUE.search(before)
                                                or _RANGE_AFTER.match(text, m.end()))):
                return None
        if _BARE_MER.fullmatch(m.group("mer")) and not (m.group("md") or m.group("mw")) and (
                m.group("h").isalpha() or gap) and not (_TIME_CUE.search(before) or (
                    m.group("h").isdigit() and (_DIGIT_RANGE_CUE.search(before)
                                                or _RANGE_AFTER.match(text, m.end())))):
            return None                                  # "two PM candidates", "one PM yesterday": the role
        h = m.group("h")
        try:                                             # a look-alike letter (dotless i, long s) matches the
            hour = int(h) if h.isdigit() else _WORD_VALUE[h.lower()]   # case-insensitive regex but is no word
            if m.group("md") is not None:
                mins = f":{m.group('md')}"
            elif m.group("mw"):
                mins = f":{_words_value(m.group('mw')):02d}"
            else:
                mins = ""
        except KeyError:
            return None
        return f"{hour}{mins} {m.group('mer')[0].lower()}.m."

    out, pos = [], 0
    for m in _TIME.finditer(text):
        repl = sub(m)
        if repl is None:
            continue
        end = m.end()
        if not m.group("mer").endswith(".") and text[end:end + 1] == "." and not text[end + 1:end + 2].isalnum():
            end += 1                                     # "pm." closes the sentence: one period
        out.append(text[pos:m.start()])
        out.append(repl)
        pos = end
    out.append(text[pos:])
    return "".join(out)


_MONTHS = "january february march april may june july august september october november december".split()
_ORD_UNITS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
              "eighth": 8, "ninth": 9}
_ORD_WORDS = {**_ORD_UNITS, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
              "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
              "nineteenth": 19, "twentieth": 20, "thirtieth": 30}
_ORD_PATTERN = (r"(?:twenty|thirty)[ -](?:%s)|%s" % ("|".join(_ORD_UNITS), "|".join(_ORD_WORDS)))
_DATE = re.compile(
    r"(?<![\w/_.@-])(?P<mo>(?i:%s))(?P<mid>[ \t]+(?i:the)[ \t]+|[ \t]+)"
    r"(?P<day>(?i:%s)|\d{1,2}(?:st|nd|rd|th))(?![\w-])" % ("|".join(_MONTHS), _ORD_PATTERN))
_MONTH_LEAD = {"on", "by", "until", "till", "before", "from", "since", "in", "through", "of", "after"}
# "I'll march first thing", "June second guess": the ordinal belongs to the next word
_ORD_NEXT = {"thing", "time", "place", "aid", "base", "class", "degree", "impression", "step", "hand",
             "half", "guess", "thoughts", "opinion", "gear", "choice", "floor", "person", "party", "graders", "grader"}
_NEXT_WORD = re.compile(r"[ \t]+([A-Za-z]+)")
_PREV_WORD = re.compile(r"([A-Za-z']+)[ \t]+$")


def _day_value(day: str) -> int | None:
    d = day.lower()
    if d[0].isdigit():
        n = int(re.match(r"\d+", d).group())
        return n if 1 <= n <= 31 else None
    parts = re.split(r"[ -]", d)
    try:
        n = _TENS[parts[0]] + _ORD_UNITS[parts[1]] if len(parts) == 2 else _ORD_WORDS[parts[0]]
    except KeyError:                                     # a look-alike letter: not a day
        return None
    return n if 1 <= n <= 31 else None


def write_dates(text: str) -> str:
    """"November 21" from "november twenty first" and "november 21st"; no ordinal suffix."""
    def sub(m: re.Match) -> str:
        n = _day_value(m.group("day"))
        mo = m.group("mo")
        if n is None:
            return m.group(0)
        if mo.lower() in ("may", "march") and not mo[0].isupper():
            prev = _PREV_WORD.search(text[:m.start()])
            if not prev or prev.group(1).lower() not in _MONTH_LEAD:
                return m.group(0)
        if m.group("day").lower() in ("first", "second"):
            nxt = _NEXT_WORD.match(text, m.end())
            if nxt and nxt.group(1).lower() in _ORD_NEXT:
                return m.group(0)
        return f"{mo.capitalize()} {n}"
    return _DATE.sub(sub, text)


# ---------------------------------------------------------------- 3. lists

_LIST_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
             "eighth": 8, "ninth": 9, "tenth": 10}
_LIST_ORDLY = {"firstly": 1, "secondly": 2, "thirdly": 3, "fourthly": 4, "fifthly": 5, "sixthly": 6,
               "seventhly": 7, "eighthly": 8, "ninthly": 9, "tenthly": 10}
_LIST_CARD = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
              "nine": 9, "ten": 10}
_MARKER = re.compile(
    r"(?:^|(?<=[.!?:]))\s*(?P<mark>%s|(?:number|item|step)\s+(?:%s)|%s|%s)(?P<sep>[,:.—-])(?=\s|$)" % (
        "|".join(_LIST_ORDLY), "|".join(_LIST_CARD), "|".join(_LIST_ORD), "|".join(_LIST_CARD)),
    re.IGNORECASE)
_ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "prof", "st", "vs", "etc", "e.g", "i.e", "jr", "sr", "no", "a.m", "p.m", "u.s", "u.k", "inc", "approx"}
_NARRATIVE = re.compile(r"(?:i|we|he|she|they)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?]+(?=\s+\S)")


def _marker_value(mark: str) -> tuple[str, int]:
    low = mark.lower().split()
    if len(low) == 2:
        return low[0], _LIST_CARD[low[1]]
    w = low[0]
    if w in _LIST_ORDLY:
        return "ordly", _LIST_ORDLY[w]
    if w in _LIST_ORD:
        return "ord", _LIST_ORD[w]
    return "card", _LIST_CARD[w]


def _first_sentence(item: str) -> tuple[str, str]:
    for m in _SENTENCE_END.finditer(item):
        word = re.search(r"([\w.]+)$", item[:m.start()])
        if word and word.group(1).lower().rstrip(".") in _ABBREVIATIONS:
            continue
        if item[m.end():].lstrip()[:1].islower():
            continue                                    # "3 p.m. tomorrow": the sentence goes on
        return item[:m.end()].strip(), item[m.end():].strip()
    return item.strip(), ""


def spoken_list(text: str, app: str = "") -> str:
    """"First, a. Second, b. Third, c." (or one/two/three, number one.., step one..) becomes
    "1. A.\\n2. B.\\n3. C.". Needs three markers in order with a separator after each, so
    "One of the best days" and a lone "First ... Second" stay prose. Never in a terminal."""
    if "\n" in text or not allows_line_breaks(app):
        return text
    marks = []
    for m in _MARKER.finditer(text):
        try:
            kind, value = _marker_value(m.group("mark"))
        except KeyError:                                 # a look-alike letter: not a marker
            continue
        marks.append((kind, value, m.start(), m.end()))
    run: list[tuple[str, int, int, int]] = []
    for idx, mk in enumerate(marks):
        if mk[1] != 1:
            continue
        cand = [mk]
        for nxt in marks[idx + 1:]:
            if nxt[0] == mk[0] and nxt[1] == len(cand) + 1:
                cand.append(nxt)
            else:
                break
        if len(cand) >= 3:
            run = cand
            break
    if not run:
        return text
    items = []
    for k, mk in enumerate(run):
        stop = run[k + 1][2] if k + 1 < len(run) else len(text)
        items.append(text[mk[3]:stop].strip())
    tail = ""
    items[-1], tail = _first_sentence(items[-1])
    if any(not it or not any(c.isalnum() for c in it) for it in items):
        return text
    if sum(1 for it in items if _NARRATIVE.match(it)) * 2 > len(items):
        return text
    lead = text[:run[0][2]].strip()
    lines = [f"{n}. {_cap(it)}" for n, it in enumerate(items, 1)]
    out = "\n".join(([lead] if lead else []) + lines)
    return out + ("\n\n" + tail if tail else "")


# ---------------------------------------------------------------- 4. email layout

_NAME = r"[A-Z][\w'’-]*"
_GREETING = re.compile(
    r"(?P<g>(?:(?:Hi|Hello|Hey|Dear)[ \t]+(?:(?:Dr|Mr|Mrs|Ms|Prof)\.?[ \t]+)?%(n)s(?:[ \t]+%(n)s)?"
    r"|(?:Hi|Hello|Hey),?[ \t]+(?:all|team|everyone|folks|there)"
    r"|Good[ \t]+(?:morning|afternoon|evening)(?:[ \t]+%(n)s)?))"
    r"(?P<mark>[,!])[ \t]*(?P<rest>\S.*)\Z" % {"n": _NAME}, re.DOTALL)
_SURE_SIGNOFFS = ("Best regards", "Kind regards", "Warm regards", "Best wishes", "Regards", "Sincerely",
                  "Many thanks")
_SIGNOFF = re.compile(
    r"(?<=[.!?])[ \t]+(?P<s>Best regards|Kind regards|Warm regards|Best wishes|Regards|Sincerely|Cheers|Best|"
    r"Many thanks|Thanks|Thank you)(?P<comma>[ \t]*,)?(?:[ \t]*(?P<name>%(n)s(?:[ \t]+%(n)s)?))?[ \t]*\.?[ \t]*\Z"
    % {"n": _NAME})


def email_layout(text: str, app: str, title: str = "", before: str = "") -> str:
    """In a mail app, at the start of an empty message: a greeting and a sign-off each get
    their own lines. Anything unsure stays as it was."""
    if "\n" in text or before.strip() or not focus.is_email(app, title) or not allows_line_breaks(app):
        return text
    out = text
    g = _GREETING.match(out)
    if g:
        rest = g.group("rest")
        out = f"{g.group('g')}{g.group('mark')}\n\n{_cap(rest)}"
    s = _SIGNOFF.search(out)
    if s:
        name = (s.group("name") or "").strip()
        sure = s.group("s") in _SURE_SIGNOFFS
        if name == "I":
            name = ""
        body = out[:s.start()].rstrip()
        if body and ((name and s.group("comma")) or sure):
            out = f"{body}\n\n{s.group('s')},"
            if name:
                out += f"\n{name}"
    return out


# ---------------------------------------------------------------- 5. spoken punctuation

_PCMD = re.compile(
    r"(?<![\w/@-])(?P<cmd>question mark|exclamation (?:point|mark)|full stop|period|comma|semicolon)(?![\w/@-])",
    re.IGNORECASE)
_MARKS = {"question mark": "?", "exclamation point": "!", "exclamation mark": "!", "full stop": ".",
          "period": ".", "comma": ",", "semicolon": ";"}
_PREV_STOP = set("""a an the this that these those my your his her our their its no each every any some same
whole final last oxford missing extra use using add insert put type typed say said called word with without of
trailing dangling stray double big huge trial grace time billing waiting class school in javascript typescript
first second third fourth fifth sixth seventh eighth ninth tenth probation reporting grading lunch""".split())
_NUM_NEXT = set("zero one two three four five six seven eight nine ten eleven twelve".split())
_NEXT_STOP = set("splice splices separated key symbol button character after before instead of in".split())
_LAST_WORD = re.compile(r"([\w'’-]+)$")
_QUOTE = re.compile(r"(?<![\w/@-])(?:open quote|quote)[ \t]+(?P<in>.{1,200}?)[ \t]*,?[ \t]+"
                    r"(?:close quote|end quote|unquote)(?![\w/@-])", re.IGNORECASE)
_PAREN = re.compile(r"(?<![\w/@-])open paren(?:thesis)?[ \t]+(?P<in>.{1,200}?)[ \t]+"
                    r"close paren(?:thesis)?(?![\w/@-])", re.IGNORECASE)


_QUOTE_PREV_STOP = set("a an the this that these those my your his her our their its no each every any some same".split())


def _prev_ok(before: str) -> bool:
    m = _LAST_WORD.search(before.rstrip())
    return bool(m) and m.group(1).lower() not in _QUOTE_PREV_STOP


def _pairs(text: str) -> str:
    def quote(m: re.Match) -> str:
        if m.start() and not _prev_ok(text[:m.start()]):
            return m.group(0)
        return '"%s"' % m.group("in").strip(" ,")

    text = _QUOTE.sub(quote, text)
    return _PAREN.sub(lambda m: "(%s)" % m.group("in").strip(), text)


def _punct_at(text: str, m: re.Match) -> tuple[str, int] | None:
    mark = _MARKS.get(re.sub(r"\s+", " ", m.group("cmd").lower()))
    if mark is None:                                     # a look-alike letter: not a command
        return None
    before = text[:m.start()].rstrip()
    core = before.rstrip(",;:")
    ended = core[-1:] in (".", "?", "!") and bool(core)
    word_src = core.rstrip(".?!") if ended else core
    lw = _LAST_WORD.search(word_src)
    if not lw or lw.group(1).lower() in _PREV_STOP:
        return None
    absorbed = re.match(r"[.,;:!?]*", text[m.end():])
    rest = text[m.end() + absorbed.end():]
    nxt = re.match(r"\s*([\w'’-]+)", rest)
    if nxt and nxt.group(1).lower() in _NEXT_STOP:
        return None
    if nxt and mark == "." and (nxt.group(1).lower() in _NUM_NEXT or nxt.group(1).isdigit()):
        return None                                     # "in period three"
    if ended:
        if mark in "?!" and not rest.strip():           # "how are you. Question mark." -> "how are you?"
            return word_src + mark, len(word_src) + 1
        return None
    head = word_src + mark
    tail = rest.lstrip()
    if tail and mark in ".?!":
        tail = _cap(tail)
    return head + (" " + tail if tail else ""), len(head)


def spoken_punctuation(text: str) -> str:
    """"comma", "question mark", "exclamation point", "period", "full stop", "semicolon",
    "quote ... unquote" and "open paren ... close paren" typed as the marks. A command word
    counts only where it follows a real word that is not an article or a verb of mention,
    and does not lead into "splice", "of" and the like."""
    text = _pairs(text)
    pos = 0
    while True:
        m = _PCMD.search(text, pos)
        if m is None:
            return text
        got = _punct_at(text, m)
        if got is None:
            pos = m.end()
        else:
            text, pos = got


# ---------------------------------------------------------------- 6. technical words

_TECH_STOP = set("""the a an this that my your our its any every one me you him her us them it we i he she they
these those some both other no more each their his her old new remaining
home work noon midnight night least most once all what where here there look looking meet meeting available
arrive arrived reach call at on in to of for and or but is are was be""".split()) | set(_ONES) | set(_TEENS) | {
    "hundred", "thousand", "zero"}
_EXTS = ("py js ts tsx jsx json md txt toml yaml yml sh swift html css csv pdf png jpg sql lock cfg ini").split()
_TLDS = "com org net io dev ai app co edu gov me us uk ca de".split()
_PROVIDERS = {"gmail", "googlemail", "outlook", "hotmail", "yahoo", "icloud", "proton", "protonmail", "live",
              "aol", "msn", "fastmail", "hey"}
_CUES = re.compile(r"(?:e-?mail|mail|contact|cc|bcc|reach me at|reach out to|email me at)[ \t]+$", re.IGNORECASE)
_W = r"[A-Za-z0-9]+"
_SEP = r"(?:dot|underscore|dash)"
_B = r"(?<![\w/_.@'’-])"
_FILE = re.compile(
    r"%s(?P<name>%s(?:[ \t]+(?:underscore|dash)[ \t]+%s)*)[ \t]+dot[ \t]+(?P<ext>%s)(?![\w@/-])(?!\.\w)"
    % (_B, _W, _W, "|".join(_EXTS)), re.IGNORECASE)
_EMAIL = re.compile(
    r"%s(?P<user>%s(?:[ \t]+%s[ \t]+%s)*)[ \t]+at[ \t]+(?P<domain>%s(?:[ \t]+dot[ \t]+%s)*)"
    r"[ \t]+dot[ \t]+(?P<tld>%s)(?![\w@/-])(?!\.\w)" % (_B, _W, _SEP, _W, _W, _W, "|".join(_TLDS)),
    re.IGNORECASE)
_URL = re.compile(
    r"%s(?P<www>www[ \t]+dot[ \t]+)?(?P<label>%s(?:[ \t]+dot[ \t]+%s)*)[ \t]+dot[ \t]+(?P<tld>%s)"
    r"(?P<path>(?:[ \t]+slash[ \t]+[A-Za-z0-9_-]+)*)(?![\w@/-])(?!\.\w)"
    % (_B, _W, _W, "|".join(_TLDS)), re.IGNORECASE)
_SNAKE = re.compile(r"%s(?P<chain>[A-Za-z0-9]+(?:[ \t]+underscore[ \t]+[A-Za-z0-9]+)+)(?![\w@/-])" % _B)
_SNAKE_VERB_BEFORE = set("to will would can should and also they we which that this you i please then must "
                         "might could shall let just".split())
_SNAKE_DET_AFTER = set("the a an this that those these it its my your his her their our".split())
_FLAG = re.compile(r"%s(?:dash[ \t]+dash)[ \t]+(?P<flag>[A-Za-z][A-Za-z0-9-]*)(?![\w@/-])" % _B, re.IGNORECASE)
_NEXT_WORD_ANY = re.compile(r"[ \t]+([A-Za-z]+)")


def _spoken_join(s: str) -> str:
    out = re.sub(r"[ \t]+underscore[ \t]+", "_", s, flags=re.IGNORECASE)
    out = re.sub(r"[ \t]+dash[ \t]+", "-", out, flags=re.IGNORECASE)
    return re.sub(r"[ \t]+dot[ \t]+", ".", out, flags=re.IGNORECASE)


def _email_sub(text: str):
    def sub(m: re.Match) -> str:
        user, domain = m.group("user"), m.group("domain")
        first = user.split()[0].lower()
        if first in _TECH_STOP:
            return m.group(0)
        provider = domain.lower() in _PROVIDERS
        own_sep = bool(re.search(r"\b(?:dot|underscore|dash)\b|\d", user, re.IGNORECASE))
        cue = bool(_CUES.search(text[:m.start()]))
        if not (provider or own_sep or cue):
            return m.group(0)
        return (_spoken_join(user) + "@" + _spoken_join(domain) + "." + m.group("tld")).lower()
    return sub


def write_technical(text: str, app: str = "") -> str:
    """File names, e-mail addresses and web addresses from their spoken form, and in code
    apps snake_case names and --flags. Each pattern needs an anchor (a known extension, a mail
    provider, a spoken separator or a cue word) so that "at the dot com bubble" stays words."""
    text = _EMAIL.sub(_email_sub(text), text)

    def file_sub(m: re.Match) -> str:
        if m.group("name").split()[-1].lower() in _TECH_STOP:
            return m.group(0)
        nxt = _NEXT_WORD_ANY.match(text, m.end())
        if nxt and nxt.group(1).lower() in ("file", "files", "script", "scripts", "extension", "extensions"):
            return m.group(0)
        return _spoken_join(m.group("name")) + "." + m.group("ext").lower()

    text = _FILE.sub(file_sub, text)

    def url_sub(m: re.Match) -> str:
        if m.group("label").split()[0].lower() in _TECH_STOP:
            return m.group(0)
        if re.search(r"\bat[ \t]+$", text[:m.start()], re.IGNORECASE):
            return m.group(0)               # "sales at acme dot com": an address we did not trust
        if m.group("tld").lower() == "net" and not (m.group("www") or m.group("path")):
            return m.group(0)               # "use dot net": the framework, not a host
        host = _spoken_join(m.group("label")) + "." + m.group("tld")
        path = "".join("/" + p for p in re.findall(r"slash[ \t]+([A-Za-z0-9_-]+)", m.group("path"), re.IGNORECASE))
        return ((m.group("www") and "www.") or "") + host + path

    text = _URL.sub(url_sub, text)
    if focus.is_technical(app):
        def snake(m: re.Match) -> str:
            words = re.split(r"[ \t]+underscore[ \t]+", m.group("chain"))
            nxt = _NEXT_WORD_ANY.match(text, m.end())
            if words[0].lower() in _SNAKE_VERB_BEFORE or (nxt and nxt.group(1).lower() in _SNAKE_DET_AFTER) \
                    or words[-1].lower() in _SNAKE_DET_AFTER:
                return m.group(0)
            return "_".join(words)
        text = _SNAKE.sub(snake, text)
        text = _FLAG.sub(lambda m: "--" + m.group("flag"), text)
    return text


# ---------------------------------------------------------------- the diff tool

_PRE_RULES = ("symbols", "spoken_punctuation")


def _apply_one(name: str, entry: dict) -> tuple[str, str]:
    """(before, after) for one saved dictation under one rule. The rules that run ahead of the
    model are tried on what was said, the rest on what ended up on screen."""
    raw, final, app = entry.get("raw", ""), entry.get("final", ""), entry.get("app", "")
    one = Rules(**{name: True})
    title = "Gmail" if name == "email_layout" and app in focus.BROWSERS else ""   # no tab title is saved: worst case
    if name in _PRE_RULES:
        from . import normalize
        raw = normalize.strip_fillers(raw)        # the pipeline strips "um" before these rules run
        after = pre(raw, one)
        if after != raw:
            return raw, after
        if name == "symbols":
            return final, finish(final, one, app)
        return raw, raw
    if name == "technical":
        return final, technical(final, one, app)
    return final, finish(final, one, app, title)


def diff_history(path, names: list[str] | None = None, examples: int = 20) -> dict:
    names = list(names or RULE_NAMES)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if (isinstance(row, dict) and isinstance(row.get("raw", ""), str)
                    and isinstance(row.get("final", ""), str) and not row.get("kind")):   # kind: a restyle, not a dictation
                rows.append(row)
    result = {}
    for name in names:
        changed, shown, by_app = 0, [], {}
        for row in rows:
            before, after = _apply_one(name, row)
            tally = by_app.setdefault(row.get("app", "") or "?", [0, 0])
            tally[1] += 1
            if after != before:
                changed += 1
                tally[0] += 1
                if len(shown) < examples:
                    shown.append((row.get("app", ""), before, after))
        result[name] = {"total": len(rows), "changed": changed, "examples": shown, "by_app": by_app}
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dictum.spoken",
                                 description="Show what the formatting rules would change in saved dictations "
                                             "(terminal only, nothing is saved).")
    ap.add_argument("--diff", metavar="FILE", required=True, help="a history.jsonl file")
    ap.add_argument("--rules", default="", help="comma-separated; default all: " + ", ".join(RULE_NAMES))
    args = ap.parse_args(argv)
    try:
        chosen = Rules.from_names(args.rules)
        names = [n for n in RULE_NAMES if getattr(chosen, n)] if args.rules.strip() else list(RULE_NAMES)
        res = diff_history(Path(args.diff).expanduser(), names)
    except (OSError, ValueError) as e:
        print(f"cannot diff: {e}", file=sys.stderr)
        return 2
    print("Notes: live-typing dictations are saved like paste ones but the rules never run on them, so they are "
          "counted here although they would not change; a browser's tab title is not saved, so email_layout "
          "assumes a Gmail tab for every browser row (a worst case).")
    for name, r in res.items():
        print(f"\n== {name}: {r['changed']} of {r['total']} dictations would change")
        print("  by app: " + ", ".join(f"{a} {c}/{t}" for a, (c, t) in sorted(r["by_app"].items(), key=lambda kv: -kv[1][1])))
        for app, before, after in r["examples"]:
            print(f"  [{app or '?'}]\n    before: {before!r}\n    after:  {after!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
