"""As heard: one dictation pasted exactly as the speech model heard it (Shift held with the
hotkey, or Redo Last As > As Heard; control.HEARD). No filler removal, no model, no spoken
formatting, no snippets. The only change is the user's own dictionary spellings, which are exact
swaps that can never invent a word, and which `[cleanup] raw_keeps_dictionary = false` switches
off. Not the same as the "raw" cleanup level, which runs all the rules (the dictionary included,
always) and only leaves out the model: see control.py."""

from __future__ import annotations

from .learn import spelled_right
from .maxclean import parse_terms
from .normalize import apply_dictionary


def heard_text(raw: str, config) -> str:
    """What was heard, with the dictionary's spellings when the config keeps them."""
    if getattr(config, "raw_keeps_dictionary", True):
        terms = parse_terms(config.dictionary_terms())
        return apply_dictionary(raw, terms, spelled_right)
    return raw
