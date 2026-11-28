"""A small sound-alike key, pure Python (no dependency). Two spellings with the same key are
said alike: "gra fonna" and "Grafana", "wisper" and "Whisper". English-centric and rough on
purpose: it is only used to tell a mishearing from a rewrite when learning from a hand edit."""

from __future__ import annotations

import difflib
import re
import unicodedata

_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_INITIAL = [("kn", "n"), ("gn", "n"), ("wr", "r"), ("ps", "s"), ("x", "s")]
_REWRITES = [("ough", "o"), ("augh", "af"), ("gh", ""), ("ph", "f"), ("ck", "k"), ("sch", "sk"),
             ("tch", "ch"), ("dg", "j"), ("tion", "xn"), ("sion", "xn"), ("th", "0"), ("sh", "x"),
             ("ch", "x"), ("qu", "kw"), ("wh", "w")]


def key(text: str) -> str:
    """The consonant skeleton of how `text` sounds ('' if it has no letters or digits)."""
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    s = "".join(_DIGITS[int(c)] if c.isdigit() else c for c in s)
    s = re.sub(r"[^a-z]", "", s)
    if not s:
        return ""
    for old, new in _INITIAL:
        if s.startswith(old):
            s = new + s[len(old):]
            break
    s = re.sub(r"mb$", "m", s)
    for old, new in _REWRITES:
        s = s.replace(old, new)
    s = s.replace("q", "k").replace("z", "s").replace("x", "ks").replace("v", "f")
    s = re.sub(r"c(?=[eiy])", "s", s).replace("c", "k")
    s = re.sub(r"g(?=[eiy])", "j", s)
    if not s:
        return ""
    first, rest = s[0], re.sub(r"[aeiouyhw]", "", s[1:])
    out = (first if first not in "yhw" else "") + rest
    return re.sub(r"(.)\1+", r"\1", out)


def similarity(a: str, b: str) -> float:
    """0..1: how alike two spellings sound. 0.0 if either has no letters."""
    ka, kb = key(a), key(b)
    if not ka or not kb:
        return 0.0
    return difflib.SequenceMatcher(None, ka, kb, autojunk=False).ratio()
