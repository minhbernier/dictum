from pathlib import Path

import dictum.pipeline as pipeline_mod
from dictum.config import Config
from dictum.pipeline import Pipeline
from dictum.state import AppState, Phase

from dictum.polish import Edit, edit_keys
from test_edits import FakeScreen


class FakeMax:
    def __init__(self, reply):
        self.reply = reply

    def clean(self, text, timeout_s):
        return self.reply


class PolishCleaner:
    last_tier = "max"

    def __init__(self, reply):
        self.max = FakeMax(reply)

    def clean(self, text, app_name="unknown", private=False):
        return text

    def polish(self, text, context=""):
        self.contexts = getattr(self, "contexts", []) + [context]
        return self.max.clean(text, 4.0)


class FakeTyper:
    def __init__(self):
        self.replaced = []

    def replace(self, session, edits, *, region_start, region, snap_len, from_end=False,
                abort, on_done):
        """Records what the screen reads after the edits, keyed the way the typer would."""
        if abort():
            on_done("aborted")
            return
        shift = len(session.screen) - snap_len if from_end else 0
        assert session.screen[region_start + shift:][:len(region)] == region
        moved = [Edit(e.start + shift, e.end + shift, e.insert) for e in edits]
        self.ops = edit_keys(session.screen, moved)
        session.screen = session.planned = FakeScreen(session.screen).run(self.ops).text
        self.replaced.append(session.screen)
        on_done("ok")


TYPED = "We might as well do it on the max plane today."


def make(reply, monkeypatch, user_input_at=0.0, app="Code", before=None):
    state = AppState()
    state.ready = True
    typer = FakeTyper()
    p = Pipeline(None, PolishCleaner(reply), state, Config(), typer=typer,
                 user_input_at=lambda: user_input_at)
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: app)
    monkeypatch.setattr(pipeline_mod.injector, "text_before_caret", lambda: before)
    s = p.begin_live(state.generation(), 1, 10.0)
    p.jobs_q.get_nowait()
    s.full_text.append(TYPED)
    s.screen = s.planned = TYPED
    s.chars = len(TYPED)
    s.first_char_at = 10.5
    s.drained.set()                 # typing already finished, unless a test says otherwise
    return p, s, typer


def test_final_pass_queues_polish_and_typing_end_keeps_pill_up(monkeypatch):
    p, s, _ = make("x", monkeypatch)
    p.state.phase = Phase.PROCESSING
    p._live_final(s)                # queued at the final pass, before the typer drains
    p._live_done(s)
    assert p.state.phase == Phase.IDLE and p.state.polishing
    assert p.polish_q.get_nowait() is s
    p.state.polish_finished()
    assert not p.state.polishing


def test_polish_swaps_only_changed_words(monkeypatch, caplog):
    p, s, typer = make("We might as well do it on the Max plan today.", monkeypatch)
    caplog.set_level("INFO", logger="dictum")
    p._polish(s, final=True)
    assert typer.replaced == ["We might as well do it on the Max plan today."]
    assert sum(v for k, v in typer.ops if k == "del") <= 2           # only the changed letters
    assert "result=ok" in caplog.text and "plane" not in caplog.text   # no dictated text in logs


def test_polish_skipped_after_user_input(monkeypatch, caplog):
    p, s, typer = make("We might as well do it on the Max plan today.", monkeypatch, user_input_at=11.0)
    caplog.set_level("INFO", logger="dictum")
    p._polish(s, final=True)
    assert typer.replaced == [] and "result=touched" in caplog.text


def test_polish_skipped_when_new_dictation_started(monkeypatch, caplog):
    p, s, typer = make("We might as well do it on the Max plan today.", monkeypatch)
    p.state.bump_generation()
    caplog.set_level("INFO", logger="dictum")
    p._polish(s, final=True)
    assert typer.replaced == [] and "result=touched" in caplog.text


def test_touched_log_names_the_input_and_when(monkeypatch, caplog):
    p, s, _ = make("We might as well do it on the Max plan today.", monkeypatch, user_input_at=11.0)
    p.user_input_kind = lambda: "mouse"
    s.released_at = 12.5            # the click came 1.5 s before fn was released
    caplog.set_level("INFO", logger="dictum")
    p._polish(s, final=True)
    assert "result=touched" in caplog.text and "touch=mouse@-1.50s" in caplog.text


def test_touched_log_new_dictation(monkeypatch, caplog):
    p, s, _ = make("We might as well do it on the Max plan today.", monkeypatch)
    p.state.bump_generation()
    caplog.set_level("INFO", logger="dictum")
    p._polish(s, final=True)
    assert "touch=new_dictation" in caplog.text


def test_untouched_log_has_no_touch_field(monkeypatch, caplog):
    p, s, _ = make("We might as well do it on the Max plan today.", monkeypatch)
    caplog.set_level("INFO", logger="dictum")
    p._polish(s, final=True)
    assert "touch=" not in caplog.text


def test_polish_no_reply_and_unchanged(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    p, s, typer = make(None, monkeypatch)
    p._polish(s, final=True)
    p2, s2, typer2 = make(TYPED, monkeypatch)
    p2._polish(s2, final=True)
    assert typer.replaced == typer2.replaced == []
    assert "result=no_reply" in caplog.text and "result=unchanged" in caplog.text


def test_punctuation_fix_applied_by_default_and_skipped_when_off(monkeypatch):
    p, s, typer = make("We might as well do it on the max plane, today.", monkeypatch)
    p._polish(s, final=True)
    assert typer.replaced == ["We might as well do it on the max plane, today."]
    assert typer.ops == [("left", 7), ("text", ","), ("right", 7)]
    p2, s2, typer2 = make("We might as well do it on the max plane, today.", monkeypatch)
    p2.config.polish_punctuation = False
    p2._polish(s2, final=True)
    assert typer2.replaced == []


def test_diverted_or_short_sessions_not_polished(monkeypatch):
    p, s, _ = make("x", monkeypatch)
    s.diverted = "focus"
    assert not p._should_polish(s, TYPED)
    s.diverted = None
    assert not p._should_polish(s, "ok then")
    assert p._should_polish(s, TYPED)


FIXED = "We might as well do it on the Max plan today."


def test_screen_read_back_must_end_with_typed(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    p, s, typer = make(FIXED, monkeypatch, app="Notes", before="Dear Sam, " + TYPED)
    p._polish(s, final=True)
    assert len(typer.replaced) == 1                       # verified: the screen ends with it
    p2, s2, typer2 = make(FIXED, monkeypatch, app="Notes", before="Dear Sam, We might as well do it")
    p2._polish(s2, final=True)
    assert typer2.replaced == [] and "result=screen_mismatch" in caplog.text


def test_unreadable_screen_only_trusted_in_terminals_and_editors(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    p, s, typer = make(FIXED, monkeypatch, app="Slack", before=None)
    p._polish(s, final=True)
    assert typer.replaced == [] and "result=unverifiable" in caplog.text
    p2, s2, typer2 = make(FIXED, monkeypatch, app="Code", before=None)
    p2._polish(s2, final=True)
    assert len(typer2.replaced) == 1


def test_stale_session_never_sent_to_model(monkeypatch):
    p, s, _ = make(FIXED, monkeypatch, user_input_at=11.0)
    sent = []
    p.cleaner.polish = lambda text, ctx="": sent.append(text) or FIXED
    p._polish(s, final=True)
    assert sent == []


def test_failed_replace_rescues_text_to_clipboard_and_stops_fixing(monkeypatch):
    p, s, _ = make(FIXED, monkeypatch)

    class PartialTyper:
        def replace(self, session, edits, **kw):
            kw["on_done"]("error")

    p.typer = PartialTyper()
    copied, notes = [], []
    monkeypatch.setattr(pipeline_mod.injector, "copy_only", copied.append)
    monkeypatch.setattr(pipeline_mod.injector, "notify", lambda *a: notes.append(a))
    p._polish(s, final=True)
    assert copied == [FIXED] and notes and s.polish_dead


def test_emoji_in_deleted_span_skips(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    typed = "the max plane 👍🏽 today."
    p, s, typer = make("the Max plan 👍🏽 today.", monkeypatch)
    s.full_text[:] = [typed]
    s.screen = s.planned = typed
    s.chars = len(typed)
    p._polish(s, final=True)
    assert typer.replaced == [] and "result=emoji_span" in caplog.text


class FakeHold:
    def __init__(self):
        self.calls, self.sent_early_gen = [], None

    def open(self, gen, *, replay=None):
        self.calls.append(("open", gen))

    def finish(self, gen=None, reason="done"):
        self.calls.append(("finish", gen))


def test_hold_opens_on_release_and_finishes_after_polish_loop_item(monkeypatch):
    p, s, _ = make(FIXED, monkeypatch)
    p.enter_hold = FakeHold()
    p.on_release(s)
    assert p.enter_hold.calls == [("open", s.gen)]
    p.polish_q.put(s)
    p.polish_q.put(None)  # None.gen ends the loop after the first item
    try:
        p._polish_loop()
    except AttributeError:
        pass
    assert ("finish", s.gen) in p.enter_hold.calls


def test_no_hold_when_polish_disabled_and_finish_when_not_polished(monkeypatch):
    p, s, _ = make(FIXED, monkeypatch)
    p.enter_hold = FakeHold()
    p.config.live_polish = False
    p.on_release(s)
    assert p.enter_hold.calls == []
    p._live_done(s)
    assert p.enter_hold.calls == [("finish", s.gen)]


def test_polish_aborts_when_cap_already_released_the_return(monkeypatch, caplog):
    p, s, typer = make(FIXED, monkeypatch)
    p.enter_hold = FakeHold()
    p.enter_hold.sent_early_gen = s.gen
    caplog.set_level("INFO", logger="dictum")
    p._polish(s, final=True)
    assert typer.replaced == [] and "result=touched" in caplog.text


def test_new_dictation_releases_hold(monkeypatch):
    p, s, _ = make(FIXED, monkeypatch)
    p.enter_hold = FakeHold()
    p.begin_live(p.state.generation(), 2, 20.0)
    assert ("finish", None) in p.enter_hold.calls


def test_partial_log_names_the_input(monkeypatch, caplog):
    p, s, _ = make(FIXED, monkeypatch)
    times = iter([0.0, 0.0, 13.1])     # untouched for the checks, then a key mid-rewrite

    class PartialTyper:
        def replace(self, session, edits, **kw):
            kw["on_done"]("partial" if kw["abort"]() else "ok")

    p.typer = PartialTyper()
    p.user_input_at = lambda: next(times, 13.1)
    p.user_input_kind = lambda: "tap_reenabled"
    s.released_at = 12.5
    monkeypatch.setattr(pipeline_mod.injector, "copy_only", lambda t: None)
    monkeypatch.setattr(pipeline_mod.injector, "notify", lambda *a: None)
    caplog.set_level("INFO", logger="dictum")
    p._polish(s, final=True)
    assert "result=partial" in caplog.text and "touch=tap_reenabled@+0.60s" in caplog.text


# ---- fixing sentences while still talking

S1 = "So I was thinking we could go to the store and then maybe grab food."
S1_TYPED = "So I was thinking. We could go to the store and then maybe grab food."
S2_TYPED = " Then we can head home and watch a movie"
S2 = " Then we can head home and watch a movie."


class MapMax:
    def __init__(self, replies):
        self.replies = replies

    def clean(self, text, timeout_s, context=""):
        return self.replies.get(text)


def make_talking(monkeypatch, replies):
    p, s, typer = make(None, monkeypatch)
    p.cleaner.max = MapMax(replies)
    p.cleaner.polish = lambda text, context="": p.cleaner.max.clean(text, 4.0, context)
    s.full_text[:] = [S1_TYPED]
    s.screen = s.planned = S1_TYPED
    s.chars = len(S1_TYPED)
    return p, s, typer


def test_a_fix_is_queued_once_there_is_an_open_sentence_after_enough_words(monkeypatch):
    p, s, _ = make_talking(monkeypatch, {})
    p._typer_idle(s)                                   # nothing spoken after the period yet
    assert p.chunk_q.empty()
    s.screen = s.planned = S1_TYPED + " Then we"
    p._typer_idle(s)
    assert p.chunk_q.get_nowait() is s and s.chunk_end == len(S1_TYPED) + 1
    p._typer_idle(s)                                   # already in flight: not again
    assert p.chunk_q.empty()
    s.chunk_idle.set()
    s.finished.set()                                   # released: the release fix owns it
    p._typer_idle(s)
    assert p.chunk_q.empty()


def test_sentence_fix_applies_before_the_open_sentence_then_release_sends_the_rest(
        monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    rest = S2_TYPED.strip()
    p, s, _ = make_talking(monkeypatch, {S1_TYPED + S2_TYPED: S1 + S2, rest: S2.strip()})
    sent = []
    real = p.cleaner.polish
    p.cleaner.polish = lambda text, context="": sent.append((text, context)) or real(text, context)
    s.screen = s.planned = S1_TYPED + S2_TYPED
    p._typer_idle(s)
    p.chunk_q.get_nowait()
    p._polish(s, final=False)
    assert s.screen == S1 + S2_TYPED                   # the open sentence is left for later
    assert s.polished_upto == len(S1) + 1
    s.chunk_end = None
    s.chunk_idle.set()
    p._polish(s, final=True)
    assert s.screen == S1 + S2
    assert sent[1] == (rest, S1)                       # only the rest, sentence 1 as context
    assert "polish sentence" in caplog.text and "polish release" in caplog.text


def test_a_pause_period_at_the_open_sentence_can_still_be_joined_away(monkeypatch):
    typed = "What type of jacket should I use in Colorado weather, specifically Denver? During the winter"
    fixed = "What type of jacket should I use in Colorado weather, specifically Denver, during the winter"
    p, s, _ = make_talking(monkeypatch, {typed: fixed})
    s.screen = s.planned = typed
    p._typer_idle(s)
    p.chunk_q.get_nowait()
    p._polish(s, final=False)
    assert s.screen == fixed                           # "? D" -> ", d" spans the boundary
    assert s.screen[s.polished_upto:] == "uring the winter"


def test_a_failed_fix_stops_further_fixes(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    p, s, _ = make_talking(monkeypatch, {S1_TYPED: S1})
    s.polish_dead = True
    p._typer_idle(s)
    assert p.chunk_q.empty()
    p._polish(s, final=True)
    assert s.screen == S1_TYPED and "result=dead" in caplog.text


def test_a_failed_sentence_fix_waits_for_a_new_sentence_then_gives_up(monkeypatch):
    p, s, _ = make_talking(monkeypatch, {})            # no reply: every fix fails
    s.screen = s.planned = S1_TYPED + " Then we"
    p._typer_idle(s)
    p.chunk_q.get_nowait()
    p._polish(s, final=False)
    s.chunk_idle.set()
    s.chunk_end = None
    assert s.chunk_fails == 1
    s.screen += " can head"                            # same sentences, just more words
    p._typer_idle(s)
    assert p.chunk_q.empty()
    s.screen += " home. And then"                      # a new sentence closed: one more try
    p._typer_idle(s)
    p.chunk_q.get_nowait()
    p._polish(s, final=False)
    s.chunk_idle.set()
    s.screen += " more words here. And more"
    p._typer_idle(s)                                   # two failures: done for this session
    assert p.chunk_q.empty()


def test_release_fix_skips_when_a_sentence_fix_is_still_running(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    monkeypatch.setattr(pipeline_mod, "RELEASE_WAIT_S", 0.01)
    p, s, typer = make_talking(monkeypatch, {S1_TYPED: S1})
    s.chunk_idle.clear()
    p._polish(s, final=True)
    assert typer.replaced == [] and "result=sentence_busy" in caplog.text


def test_while_talking_a_lagging_app_still_passes_the_screen_check(monkeypatch):
    typed = S1_TYPED + " Then we"
    p, s, _ = make_talking(monkeypatch, {typed: S1 + " Then we"})
    monkeypatch.setattr(pipeline_mod.injector, "text_before_caret", lambda: "Hi. " + typed[:-3])
    p.config.polish_unverified_apps = []
    s.screen = s.planned = typed
    p._typer_idle(s)
    p.chunk_q.get_nowait()
    p._polish(s, final=False)
    assert s.screen == S1 + " Then we"                 # the app hadn't shown "we" yet: fine


def test_release_fix_asks_the_cleaner_before_typing_ends_then_applies(monkeypatch, caplog):
    import threading
    caplog.set_level("INFO", logger="dictum")
    p, s, typer = make("We might as well do it on the Max plan today.", monkeypatch)
    s.screen, s.chars = TYPED[:20], 20          # the last words are still being typed
    s.drained.clear()
    s.released_at = 0.0
    asked = threading.Event()
    real = p.cleaner.polish
    p.cleaner.polish = lambda text, context="": asked.set() or real(text, context)
    t = threading.Thread(target=p._polish, args=(s, True))
    t.start()
    assert asked.wait(2.0)                      # the reply is being fetched during typing
    assert typer.replaced == []
    s.screen, s.chars = TYPED, len(TYPED)
    s.drained.set()
    t.join(2.0)
    assert typer.replaced == ["We might as well do it on the Max plan today."]
    assert "result=ok" in caplog.text and "since_release=" in caplog.text


def test_release_fix_skips_when_typing_stopped_short(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    p, s, typer = make("We might as well do it on the Max plan today.", monkeypatch)
    s.screen, s.chars = TYPED[:20], 20          # diverted: the rest never got typed
    s.diverted = "focus"
    p._polish(s, final=True)
    assert typer.replaced == [] and "result=private" in caplog.text    # a diverted session never asks the model


def test_final_pass_does_not_queue_a_fix_for_a_cancelled_session(monkeypatch):
    p, s, _ = make("x", monkeypatch)
    s.cancel()
    p._live_final(s)
    assert p.polish_q.empty() and not s.release_queued


def test_release_fix_off_still_fixes_sentences_while_talking(monkeypatch):
    # 2026-11-01: live_polish = false turned every fix off; polish_on_release is the
    # switch for just the after-release fix that holds Return.
    p, s, _ = make_talking(monkeypatch, {})
    p.config.polish_on_release = False
    s.screen = s.planned = S1_TYPED + " Then we"
    p._typer_idle(s)
    assert p.chunk_q.get_nowait() is s
    p.state.phase = Phase.PROCESSING
    p._live_final(s)
    assert p.polish_q.empty() and not s.release_queued


def test_a_local_model_alone_is_enough_to_polish(monkeypatch):
    p, s, _ = make("We might as well do it on the Max plan today.", monkeypatch)
    p.cleaner.local, p.cleaner.max = p.cleaner.max, None
    p.cleaner.polish = lambda text, context="": p.cleaner.local.clean(text, 4.0)
    p.state.phase = Phase.PROCESSING
    p._live_final(s)
    assert p.polish_q.get_nowait() is s


# ---- spoken "press enter"

ENTER_TYPED = "We might as well do it on the max plane today. Press enter."


def enter_session(reply, monkeypatch, **kw):
    p, s, typer = make(reply, monkeypatch, **kw)
    s.full_text[:] = [ENTER_TYPED]
    s.screen = s.planned = ENTER_TYPED
    s.chars = len(ENTER_TYPED)
    keys = []
    typer.post_key_queued = lambda key, *, guard=None: keys.append(key) if guard is None or guard() else None
    return p, s, typer, keys


def test_press_enter_fixes_the_text_removes_the_command_and_sends(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    seen = []
    p, s, typer, keys = enter_session("We might as well do it on the Max plan today.", monkeypatch)
    real = p.cleaner.polish
    p.cleaner.polish = lambda text, context="": (seen.append(text), real(text, context))[1]
    p._polish(s, final=True)
    p._press_enter(s)
    assert seen == ["We might as well do it on the max plane today."]    # the model never sees it
    assert s.screen == "We might as well do it on the Max plan today."
    assert keys == [36] and "press_enter app=Code" in caplog.text and "result=ok" in caplog.text


def test_press_enter_still_sends_when_the_fix_fails(monkeypatch):
    p, s, _, keys = enter_session(None, monkeypatch)
    p._polish(s, final=True)
    p._press_enter(s)
    assert s.screen == "We might as well do it on the max plane today." and keys == [36]


def test_press_enter_alone_clears_the_words_and_sends(monkeypatch):
    p, s, _, keys = enter_session(None, monkeypatch)
    s.full_text[:] = ["Press enter."]
    s.screen = s.planned = "Press enter."
    s.chars = 12
    p.state.phase = Phase.PROCESSING
    p._live_final(s)                                # queued although under the 3-word minimum
    assert p.polish_q.get_nowait() is s
    p._polish(s, final=True)
    p._press_enter(s)
    assert s.screen == "" and keys == [36]


def test_press_enter_does_nothing_if_the_user_touched_anything(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    p, s, _, keys = enter_session(None, monkeypatch, user_input_at=11.0)
    p._press_enter(s)
    assert keys == [] and s.screen == ENTER_TYPED and "result=touched" in caplog.text


def test_press_enter_never_sends_into_another_app_or_unverifiable_text(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    p, s, _, keys = enter_session(None, monkeypatch)
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Slack")
    p._press_enter(s)
    assert keys == [] and "result=focus_changed" in caplog.text
    p, s, _, keys = enter_session(None, monkeypatch, app="Google Chrome")
    s.app_name = "Google Chrome"
    p._press_enter(s)
    assert keys == [] and "result=unverifiable" in caplog.text
    p, s, _, keys = enter_session(None, monkeypatch, before="something else entirely")
    p._press_enter(s)
    assert keys == [] and "result=screen_mismatch" in caplog.text


def test_press_enter_doesnt_double_send_a_return_already_held(monkeypatch):
    p, s, _, keys = enter_session(None, monkeypatch)

    class Hold:
        sent_early_gen = None

        def holding(self, gen):
            return True

    p.enter_hold = Hold()
    p._press_enter(s)
    assert s.screen == "We might as well do it on the max plane today." and keys == []


def test_press_enter_can_be_turned_off(monkeypatch):
    p, s, _, keys = enter_session(None, monkeypatch)
    p.config.press_enter = False
    p._press_enter(s)
    assert keys == [] and s.screen == ENTER_TYPED


# ---- rules and hints in a fix

def test_snippets_and_file_tags_apply_even_with_no_reply_from_the_model(monkeypatch):
    from dictum.focus import Focus
    p, s, _ = make(None, monkeypatch)
    p.snippets.get = lambda: {"my link": "https://a.b"}
    p.project_files.index = lambda root: {"pipeline.py": "src/dictum/pipeline.py"}
    s.focus = Focus(project=Path("/x"))
    text = "Open pipeline dot py and send my link to them."
    s.full_text[:] = [text]
    s.screen = s.planned = text
    s.chars = len(text)
    p._polish(s, final=True)
    assert s.screen == "Open @src/dictum/pipeline.py and send https://a.b to them."


def test_hints_and_field_text_reach_the_cleaner(monkeypatch):
    from dictum.focus import Focus
    p, s, _ = make("We might as well do it on the Max plan today.", monkeypatch)
    got = {}
    p.cleaner.polish = lambda text, context="", hints="": got.update(context=context, hints=hints) or text
    s.focus = Focus(app="Messages", before="Earlier in the field.", screen_words=("plain", "Max"))
    p._polish(s, final=True)
    assert got["context"] == "Earlier in the field."
    assert "Style: casual" in got["hints"] and "plain" in got["hints"]


def test_focus_read_failure_never_breaks_a_dictation(monkeypatch, caplog):
    p, s, _ = make("x", monkeypatch)

    def broken(read_screen=True):
        raise RuntimeError("no AX")

    p.capture_focus = broken
    p._read_focus(s)
    assert s.focus is None and "focus read failed" in caplog.text


# ---- rewriting the selected text by voice

class Transcriber:
    def __init__(self, text):
        self.text = text

    def transcribe(self, audio):
        return self.text


def command_setup(monkeypatch, out="Shorter.", selected="A long selected sentence."):
    import numpy as np

    from dictum.pipeline import CommandJob
    p, _, _ = make(None, monkeypatch)
    p._background = lambda fn, *a: fn(*a)     # run inline: the test reads the result
    p.transcriber = Transcriber("make it shorter")
    p.cleaner.transform = lambda s, r: (out if s == selected and r == "make it shorter" else None)
    calls = {"pasted": [], "copied": [], "notes": []}
    inj = pipeline_mod.injector
    monkeypatch.setattr(inj, "field_state", lambda: ("", "", selected))
    monkeypatch.setattr(inj, "copy_selection", lambda: "")
    monkeypatch.setattr(inj, "inject_checked",
                    lambda t, **k: calls["pasted"].append(t) or inj.PasteResult())
    monkeypatch.setattr(inj, "copy_only", calls["copied"].append)
    monkeypatch.setattr(inj, "notify", lambda *a: calls["notes"].append(a[1]))
    monkeypatch.setattr(pipeline_mod, "too_quiet", lambda a: False)
    job = CommandJob(audio=np.zeros(8, dtype=np.float32), app_name="Code", gen=p.state.generation())
    return p, job, calls


def test_command_pastes_the_rewrite_over_the_selection(monkeypatch, caplog):
    caplog.set_level("INFO", logger="dictum")
    p, job, calls = command_setup(monkeypatch)
    p._rewrite_selection(job)
    assert calls["pasted"] == ["Shorter."] and "result=ok" in caplog.text
    assert "selected" not in caplog.text                # no dictated text in logs


def test_command_falls_back_to_cmd_c_when_accessibility_cant_read(monkeypatch):
    p, job, calls = command_setup(monkeypatch)
    monkeypatch.setattr(pipeline_mod.injector, "field_state", lambda: None)
    monkeypatch.setattr(pipeline_mod.injector, "copy_selection", lambda: "A long selected sentence.")
    p._rewrite_selection(job)
    assert calls["pasted"] == ["Shorter."]


def test_command_ignores_the_whole_line_vs_code_copies_with_no_selection(monkeypatch):
    p, job, calls = command_setup(monkeypatch)
    monkeypatch.setattr(pipeline_mod.injector, "field_state", lambda: None)
    monkeypatch.setattr(pipeline_mod.injector, "copy_selection", lambda: "the line under the caret\n")
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and "Highlight" in calls["notes"][0]


def test_command_runs_off_the_worker_so_it_cant_hold_up_the_next_dictation(monkeypatch):
    p, job, calls = command_setup(monkeypatch)
    queued = []
    p._background = lambda fn, *a: queued.append(fn)
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and queued == [p._finish_rewrite]


def test_a_new_dictation_during_a_rewrite_gets_it_on_the_clipboard_not_pasted(monkeypatch):
    p, job, calls = command_setup(monkeypatch)
    p.cleaner.transform = lambda s, r: (p.state.bump_generation(), "Shorter.")[1]
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and calls["copied"] == ["Shorter."]


def test_command_without_a_selection_says_so(monkeypatch):
    p, job, calls = command_setup(monkeypatch, selected="")
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and "Highlight" in calls["notes"][0]


def test_command_never_pastes_after_the_user_moved_on(monkeypatch):
    p, job, calls = command_setup(monkeypatch)
    def moved_during_transform(*args):
        p.user_input_at = lambda: float("inf")
        return "Shorter."
    p.cleaner.transform = moved_during_transform
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and calls["copied"] == ["Shorter."]
    p, job, calls = command_setup(monkeypatch)
    def switched_during_transform(*args):
        monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Slack")
        return "Shorter."
    p.cleaner.transform = switched_during_transform
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and calls["copied"] == ["Shorter."]


def test_command_with_no_model_tells_the_user(monkeypatch):
    p, job, calls = command_setup(monkeypatch, out=None)
    p._rewrite_selection(job)
    assert calls["pasted"] == [] and "Ollama" in calls["notes"][0]


# ---- after a dictation

class Recorder:
    def __init__(self):
        self.added, self.watched = [], []

    def add(self, *a):
        self.added.append(a)

    def start(self, *a):
        self.watched.append(a)


def test_a_finished_dictation_goes_to_history_and_the_edit_watcher(monkeypatch):
    p, s, _ = make(None, monkeypatch)
    rec = Recorder()
    p.history = p.edit_watcher = rec
    s.final_audio = None
    p._dictation_over(s)
    assert rec.added[0][:3] == ("Code", TYPED, TYPED) and rec.watched == [(TYPED, "Code", s.gen)]


def test_cancelled_is_not_kept_and_a_sent_message_isnt_watched(monkeypatch):
    p, s, _ = make(None, monkeypatch)
    rec = Recorder()
    p.history = p.edit_watcher = rec
    s.final_audio = None
    s.cancel()
    p._dictation_over(s)
    assert rec.added == []
    p, s, _, _ = enter_session(None, monkeypatch)
    rec = Recorder()
    p.history = p.edit_watcher = rec
    s.final_audio = None
    p._dictation_over(s)
    assert len(rec.added) == 1 and rec.watched == []


def test_a_password_field_dictation_is_never_kept(monkeypatch):
    p, s, _ = make(None, monkeypatch)
    rec = Recorder()
    p.history = p.edit_watcher = rec
    s.final_audio = None
    s.diverted = "secure"
    p._dictation_over(s)
    assert rec.added == [] and rec.watched == []


def test_a_hidden_live_session_is_never_kept_but_a_normal_one_is(monkeypatch):
    p, s, _ = make(None, monkeypatch)
    rec = Recorder()
    p.history = p.edit_watcher = rec
    s.final_audio = None
    s.hidden = True                      # started in a password field, even if the typer had not diverted yet
    p._dictation_over(s)
    assert rec.added == [] and rec.watched == []
    s.hidden = False
    p._dictation_over(s)
    assert len(rec.added) == 1


def test_paste_mode_never_presses_return_in_a_password_field(monkeypatch):
    import numpy as np

    from dictum.pipeline import Job
    p, _, typer = make(None, monkeypatch)
    keys = []
    typer.post_key_queued = lambda key, *, guard=None: keys.append(key) if guard is None or guard() else None
    p.transcriber = Transcriber("my secret press enter")
    monkeypatch.setattr(pipeline_mod, "too_quiet", lambda a: False)
    monkeypatch.setattr(pipeline_mod.injector, "inject_checked",
                    lambda t, **k: pipeline_mod.injector.PasteResult())
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: True)
    audio = np.zeros(8, dtype=np.float32)
    p._process(Job(audio=audio, app_name="Code", gen=p.state.generation()))
    assert keys == []
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: False)
    p._process(Job(audio=audio, app_name="Code", gen=p.state.generation()))
    assert keys == [36]


def test_a_two_word_snippet_expands_though_too_short_for_a_model(monkeypatch):
    p, s, _ = make(None, monkeypatch)
    p.snippets.get = lambda: {"my link": "https://a.b"}
    s.full_text[:] = ["my link"]
    s.screen = s.planned = "my link"
    s.chars = 7
    p.state.phase = Phase.PROCESSING
    p.config.polish_on_release = False
    p._live_final(s)
    assert p.polish_q.get_nowait() is s
    asked = []
    p.cleaner.polish = lambda *a, **k: asked.append(a)
    p._polish(s, final=True)
    assert s.screen == "https://a.b" and asked == []


def test_a_broken_history_never_reaches_the_typer_thread(monkeypatch, caplog):
    p, s, _ = make(None, monkeypatch)

    class Broken:
        def add(self, *a):
            raise OSError("disk full")

    p.history = Broken()
    s.final_audio = None
    p._dictation_over(s)
    assert "after-dictation hook failed" in caplog.text


def test_retry_puts_the_new_text_on_the_clipboard(monkeypatch):
    import numpy as np

    from dictum.pipeline import RetryJob
    p, _, _ = make("Fixed words.", monkeypatch)
    p._background = lambda fn, *a: fn(*a)
    p.transcriber = Transcriber("fixed words")
    copied, notes = [], []
    monkeypatch.setattr(pipeline_mod.injector, "copy_only", copied.append)
    monkeypatch.setattr(pipeline_mod.injector, "notify", lambda *a: notes.append(a[1]))
    p._handle(RetryJob(audio=np.zeros(8, dtype=np.float32)))
    assert copied == ["Fixed words."] and notes


def test_a_click_before_any_text_was_typed_doesnt_cost_the_fixes(monkeypatch):
    p, s, typer = make("We might as well do it on the Max plan today.", monkeypatch, user_input_at=10.3)
    p._polish(s, final=True)
    assert typer.replaced == ["We might as well do it on the Max plan today."]


def test_begin_live_marks_a_session_started_in_a_password_field_hidden(monkeypatch):
    p, _, _ = make(None, monkeypatch)
    rec = Recorder()
    p.history = p.edit_watcher = rec
    p.capture_focus = None
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: True)
    s = p.begin_live(5, 5, 0.0)
    s.final_audio = None
    s.screen = s.planned = "hunter two"
    s.full_text[:] = ["hunter two"]
    p._dictation_over(s)                  # the typer never diverted: focus moved on
    assert s.hidden and rec.added == [] and rec.watched == []
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: False)
    s = p.begin_live(6, 6, 0.0)
    s.final_audio = None
    s.screen = s.planned = "hello there"
    s.full_text[:] = ["hello there"]
    p._dictation_over(s)
    assert not s.hidden and len(rec.added) == 1


def _retry(monkeypatch, level):
    import numpy as np

    from dictum.pipeline import RetryJob
    p, _, _ = make("CLAUDE: rewrite", monkeypatch)
    p.config.cleanup_level = level
    p._background = lambda fn, *a: fn(*a)
    p.transcriber = Transcriber("um so this is what I said")
    asked = []
    orig = p.cleaner.polish
    p.cleaner.polish = lambda *a, **k: (asked.append(k), orig(*a, **k))[1]
    copied = []
    monkeypatch.setattr(pipeline_mod.injector, "copy_only", copied.append)
    monkeypatch.setattr(pipeline_mod.injector, "notify", lambda *a: None)
    p._handle(RetryJob(audio=np.zeros(8, dtype=np.float32)))
    return copied, asked


def test_retry_at_raw_asks_no_model(monkeypatch):
    copied, asked = _retry(monkeypatch, "raw")
    assert asked == [] and copied == ["so this is what I said"]


def test_retry_at_light_sends_the_light_hint(monkeypatch):
    from dictum import control
    _copied, asked = _retry(monkeypatch, "light")
    assert asked == [{"hints": control.LIGHT_HINT}]


def test_retry_at_full_sends_no_hint(monkeypatch):
    _copied, asked = _retry(monkeypatch, "full")
    assert asked == [{}]


def test_a_fix_waiting_on_the_model_is_dropped_when_shift_goes_down(monkeypatch, caplog):
    for final in (True, False):
        p, s, typer = make("We might as well do it on the Max plan today.", monkeypatch)
        ask = p.cleaner.max.clean
        p.cleaner.max.clean = lambda text, timeout_s, ask=ask, s=s: (setattr(s, "raw", True), ask(text, timeout_s))[1]
        s.chunk_end = len(TYPED)
        caplog.set_level("INFO", logger="dictum")
        p._polish(s, final=final)
        assert typer.replaced == [] and s.screen == TYPED
        assert "result=as_heard" in caplog.text


# ---- a password field: the words never reach a model, even before the typer has diverted ----

class SpyMax(FakeMax):
    def __init__(self):
        super().__init__("never")
        self.sent = []

    def clean(self, text, timeout_s):
        self.sent.append(text)
        return self.reply


def _hidden(monkeypatch, secure_now=False):
    p, s, _ = make("x", monkeypatch)
    spy = p.cleaner.max = SpyMax()
    s.hidden = True                  # begin_live saw secure input at the press
    s.diverted = None                # the typer has not run yet
    s.chars = 0
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: secure_now)
    return p, s, spy


def test_a_hidden_session_that_is_not_diverted_yet_is_not_polished_or_queued(monkeypatch):
    p, s, spy = _hidden(monkeypatch)
    assert not p._should_polish(s, "correct horse battery staple", typed_yet=False)
    p._live_final(s)
    assert not s.release_queued and p.polish_q.empty()
    assert spy.sent == []


def test_a_hidden_session_never_reaches_the_model_even_if_it_is_queued(monkeypatch):
    p, s, spy = _hidden(monkeypatch)
    s.full_text[:] = ["correct horse battery staple"]
    s.screen = s.planned = "correct horse battery staple"
    p._polish(s, final=True)
    assert spy.sent == []


def test_secure_input_on_at_release_stops_a_session_that_was_not_hidden_at_press(monkeypatch):
    p, s, spy = _hidden(monkeypatch, secure_now=True)
    s.hidden = False
    p._live_final(s)
    p._polish(s, final=True)
    assert spy.sent == [] and p.polish_q.empty()
    assert p._chunk_ready(s) is None


def test_a_hidden_session_gets_no_snippets_or_press_enter_either(monkeypatch):
    p, s, spy = _hidden(monkeypatch)
    p.config.press_enter = True
    s.full_text[:] = ["correct horse battery staple press enter"]
    p._live_final(s)
    assert not s.release_queued


def test_a_normal_session_is_still_polished(monkeypatch):
    p, s, spy = _hidden(monkeypatch)
    s.hidden = False
    s.full_text[:] = ["correct horse battery staple"]
    assert p._should_polish(s, "correct horse battery staple", typed_yet=False)
