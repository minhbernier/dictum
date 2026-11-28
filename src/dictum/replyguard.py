"""What a model reply must not look like: an assistant refusal. Shared by Redo Last As and
Write (generate). A polite message the user dictated ("I'm sorry, but I can't make it Friday")
is not one: only a refusal to help or do the task is, i.e. the verb ends the sentence or is
followed by "that" / "this" / "your request"."""

import re

_ACT = (r"(?:assist|comply|fulfill|help|write|do)(?: with)?(?: you)?(?: (?:that|this))?(?: request)?"
        r"\s*(?:[.!,]|$)")
REFUSAL = re.compile(
    rf"^\s*(?:i can(?:'|\u2019)?t {_ACT}|i cannot {_ACT}|"
    rf"i(?:'m| am) sorry,? (?:but )?i (?:can(?:'|\u2019)?t|cannot|won't) {_ACT}|"
    rf"i(?:'m| am) (?:unable|not able) to {_ACT}|as an ai\b)",
    re.IGNORECASE)
