from dictum.polish import safe_to_delete, word_edit


def test_misheard_words_replaced_typed_punctuation_kept():
    typed = "We might as well do it on the max plane with Sonit, as fast as possible."
    cleaned = "We might as well do it on the Max plan with Sonnet, as fast as possible."
    assert word_edit(typed, cleaned, punctuation=False) == "We might as well do it on the Max plan with Sonnet, as fast as possible."


def test_punctuation_and_case_only_changes_ignored():
    typed = "this is much faster. much better and it works"
    cleaned = "This is much faster. Much better, and it works."
    assert word_edit(typed, cleaned, punctuation=False) == typed


def test_first_words_fixed():
    typed = "Blood low, test, test. Oh, it works."
    cleaned = "Hello, test, test. Oh, it works."
    assert word_edit(typed, cleaned) == "Hello, test, test. Oh, it works."


def test_fillers_deleted_cleanly():
    typed = "Okay so um the plan is to uh finish it"
    cleaned = "Okay so the plan is to finish it"
    assert word_edit(typed, cleaned) == "Okay so the plan is to finish it"


def test_self_correction():
    typed = "finish the dashboard on Tuesday, no wait, Wednesday."
    cleaned = "finish the dashboard on Wednesday."
    assert word_edit(typed, cleaned) == "finish the dashboard on Wednesday."


def test_rewrite_rejected():
    typed = "check the harbor sync and see if anything sold today"
    cleaned = "Please verify whether any items have been purchased recently on the store"
    assert word_edit(typed, cleaned) is None


def test_proper_noun_capitalised_mid_sentence_only():
    typed = "check harbor sync. then fastmail sent"
    cleaned = "Check Harbor Sync. Then Fastmail sent."
    # mid-sentence capitals applied; sentence-start ones ("Check", "Then") ignored
    assert word_edit(typed, cleaned, punctuation=False) == "check Harbor Sync. then Fastmail sent"


def test_full_mode_applies_grammar_punctuation_and_case():
    typed = "ohello hello. testing in vs code can you start correcting the grammar"
    cleaned = "Oh, hello, hello. Testing in VS Code. Can you start correcting the grammar?"
    assert word_edit(typed, cleaned) == cleaned


def test_full_mode_punctuation_only_change_is_applied():
    typed = "this is much faster. much better and it works"
    cleaned = "This is much faster. Much better, and it works."
    assert word_edit(typed, cleaned) == cleaned


def test_full_mode_keeps_trailing_space_and_unchanged():
    assert word_edit("we did it. ", "We did it.") == "We did it. "
    assert word_edit("We did it.", "We did it.") == "We did it."


def test_full_mode_still_rejects_rewrites():
    typed = "check the harbor sync and see if anything sold today"
    cleaned = "Please verify whether any items have been purchased recently on the store"
    assert word_edit(typed, cleaned) is None


def test_safe_to_delete():
    assert safe_to_delete("plane today.")
    assert not safe_to_delete("ok 👍🏽")            # non-BMP + skin tone
    assert not safe_to_delete("cafe\u0301")         # combining accent
    assert not safe_to_delete("\u2764\ufe0f")       # variation selector


def test_heavy_filler_and_repeat_removal_is_a_fix_not_a_rewrite():
    # 2026-11-01: Sonnet's clean reply was skipped because >40% of the words went
    typed = ("Oh, i say whisper flow would simply like delete the tuesday and just like replace "
             "it with Wednesday and just like replace it with Wednesday in that situation.")
    cleaned = "Whisper Flow would simply delete the Tuesday and replace it with Wednesday in that situation."
    assert word_edit(typed, cleaned) == cleaned


def test_a_reply_that_mostly_deletes_but_adds_new_words_is_still_a_rewrite():
    typed = "so like I was thinking we could you know go to the store later maybe or something"
    cleaned = "Let's purchase groceries this evening."
    assert word_edit(typed, cleaned) is None
