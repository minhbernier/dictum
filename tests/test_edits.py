import random

from dictum.polish import Edit, deleted_inserted, edit_keys, key_count, plan_edits


class FakeScreen:
    """A text field: caret, arrows, backspace, typing."""

    def __init__(self, text: str):
        self.text, self.caret = text, len(text)

    def run(self, ops):
        for kind, v in ops:
            if kind == "left":
                assert v <= self.caret
                self.caret -= v
            elif kind == "right":
                assert self.caret + v <= len(self.text)
                self.caret += v
            elif kind == "del":
                assert v <= self.caret
                self.text = self.text[: self.caret - v] + self.text[self.caret :]
                self.caret -= v
            else:
                self.text = self.text[: self.caret] + v + self.text[self.caret :]
                self.caret += len(v)
        return self


def apply(typed, target):
    ops = edit_keys(typed, plan_edits(typed, target))
    screen = FakeScreen(typed).run(ops)
    assert screen.text == target and screen.caret == len(target)
    return ops


def test_only_the_changed_word_is_touched():
    ops = apply("on the max plane today and then more words here.",
                "on the Max plan today and then more words here.")
    deleted = sum(v for k, v in ops if k == "del")
    assert deleted <= 6                     # not the ~40-char tail the old rewrite deleted


def test_stray_period_becomes_a_comma_in_place():
    ops = apply("use in Colorado weather. Specifically Denver during winter",
                "use in Colorado weather, specifically Denver during winter")
    assert [k for k, _ in ops] == ["left", "del", "text", "right"]


def test_no_change_no_keys():
    assert edit_keys("same", plan_edits("same", "same")) == []


def test_edit_at_the_end_needs_no_arrows():
    ops = apply("going to the store", "going to the store.")
    assert ops == [("text", ".")]


def test_close_changes_merge():
    edits = plan_edits("a b. C d", "a b, c d")
    assert len(edits) == 1 and edits[0] == Edit(3, 6, ", c")


def test_key_count_and_totals():
    edits = plan_edits("the max plane", "the Max plan")
    ops = edit_keys("the max plane", edits)
    d, i = deleted_inserted(edits)
    assert key_count(ops) == sum(v for k, v in ops if k != "text") + i and d >= 1


WORDS = "so I was like going to the store and then maybe grab food after Denver weather".split()


def _mutate(rng, words):
    out = []
    for w in words:
        r = rng.random()
        if r < 0.08:
            continue                                     # dropped word
        if r < 0.16:
            w = w.capitalize()
        elif r < 0.24:
            w += rng.choice([",", ".", "?"])
        elif r < 0.30:
            w = rng.choice(WORDS)                        # misheard
        out.append(w)
        if rng.random() < 0.05:
            out.append(rng.choice(WORDS))                # inserted word
    return " ".join(out)


def test_property_random_corrections():
    rng = random.Random(7)
    for _ in range(2000):
        words = [rng.choice(WORDS) for _ in range(rng.randint(1, 40))]
        typed = _mutate(rng, words)
        target = _mutate(rng, words)
        ops = apply(typed, target)
        edits = plan_edits(typed, target)
        if edits:
            walk = max(len(typed), len(target)) - edits[0].start
            d, i = deleted_inserted(edits)
            assert key_count(ops) <= 2 * walk + d + i


def test_open_sentence_start():
    from dictum.polish import open_sentence_start
    assert open_sentence_start("one two. Three four") == len("one two. ")
    assert open_sentence_start("one two? Three. Four five") == len("one two? Three. ")
    assert open_sentence_start("all done.") is None              # nothing spoken after it
    assert open_sentence_start("no stop at all here") is None
    long = " ".join(f"w{i}" for i in range(30))
    assert long[open_sentence_start(long):] == "w24 w25 w26 w27 w28 w29"


def test_moved_offset():
    from dictum.polish import moved_offset
    edits = [Edit(2, 4, "xyz"), Edit(10, 12, "")]
    assert moved_offset(8, edits) == 9            # after a +1 edit
    assert moved_offset(3, edits) == 5            # inside an edit: lands at its end
    assert moved_offset(20, edits) == 19
