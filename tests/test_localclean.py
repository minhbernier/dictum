import io
import json
import urllib.error

from dictum.cleaner import Cleaner
from dictum.config import Config
from dictum.localclean import LocalCleaner


class FakeOllama:
    def __init__(self, reply="Fixed text here.", loaded=("gemma",), fail=None, done="stop", extra=None):
        self.reply, self.loaded, self.fail, self.done = reply, list(loaded), fail, done
        self.extra = extra or {}
        self.chats, self.unloads = [], []

    def __call__(self, req, timeout=None):
        if self.fail:
            raise self.fail
        if req.full_url.endswith("/api/ps"):
            return io.BytesIO(json.dumps({"models": [{"name": n} for n in self.loaded]}).encode())
        body = json.loads(req.data)
        if req.full_url.endswith("/api/generate"):
            self.unloads.append(body)
            self.loaded = [n for n in self.loaded if n != body["model"]]
            return io.BytesIO(b"{}")
        self.chats.append(body)
        if body["model"] not in self.loaded:   # as measured: one model at a time
            self.loaded = [body["model"]]
        return io.BytesIO(json.dumps({"message": {"content": self.reply},
                                      "done_reason": self.done,
                                      **self.extra}).encode())


def cleaner(fake, **kw):
    return LocalCleaner("gemma", terms=["Fastmail"], urlopen=fake, **kw)


def test_clean_sends_prompt_examples_then_the_dictation_and_keeps_the_model_loaded():
    fake = FakeOllama("We fixed it today now.")
    assert cleaner(fake).clean("we fixed it um today now", 2.0, context="before", hints="App: Code") \
        == "We fixed it today now."
    body = fake.chats[0]
    assert body["keep_alive"] == "1800s" and body["stream"] is False and body["think"] is False
    assert "Fastmail" in body["messages"][0]["content"]
    last = body["messages"][-1]["content"]
    assert last == ("<hints>App: Code</hints>\n<context>before</context>\n"
                    "<dictation>we fixed it um today now</dictation>")


def test_clean_returns_none_on_failure_and_on_an_off_script_or_cut_off_reply():
    said = "we fixed it um today and then went home after that"
    c = cleaner(FakeOllama(fail=urllib.error.URLError("refused")))
    c._loaded = True
    assert c.clean(said, 2.0) is None and not c.ready()     # stops being tried until it reloads
    timing_out = FakeOllama(reply="x")
    c = cleaner(timing_out)
    c._loaded = True
    real = timing_out.__call__
    def only_ps_works(req, timeout=None):
        if req.full_url.endswith("/api/ps"):
            return real(req, timeout)
        raise TimeoutError()
    c._urlopen = only_ps_works
    c.enabled = True
    assert c.clean(said, 2.0) is None and c.ready()         # too slow is not unloaded: no re-warm
    assert cleaner(FakeOllama(fail=TimeoutError())).clean(said, 2.0) is None
    assert cleaner(FakeOllama("Sure! " + "Here is a long explanation. " * 9)).clean(said, 2.0) is None
    assert cleaner(FakeOllama("We fixed it today.", done="length")).clean(said, 2.0) is None


def test_ready_only_after_the_model_answered_with_the_real_prompt():
    fake = FakeOllama(loaded=())
    c = cleaner(fake)
    assert not c.ready()
    c.check()
    assert c.ready() and "Fastmail" in fake.chats[0]["messages"][0]["content"]
    assert c.status() == "Cleanup: on this Mac"


def test_start_really_runs_the_checks_even_with_a_dictionary_file(tmp_path):
    # 2026-11-01: self._watch (the path) shadowed a method of that name, so nothing ever ran
    import time
    d = tmp_path / "dict.txt"
    d.write_text("Fastmail\n")
    fake = FakeOllama(loaded=())
    c = LocalCleaner("gemma", urlopen=fake, terms_source=lambda: ["Fastmail"], watch=d)
    c.start()
    deadline = time.monotonic() + 2.0
    while not c.ready() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert c.ready()


def test_ollama_down_means_not_ready_and_the_menu_says_so():
    c = cleaner(FakeOllama(fail=urllib.error.URLError("refused")))
    c.check()
    assert not c.ready() and "isn't running" in c.status()


# ---- never costing another Ollama user anything

def test_never_loads_while_another_model_is_loaded():
    fake = FakeOllama(loaded=("qwen3.6:35b-mlx",))
    c = cleaner(fake)
    c.check()
    assert not c.ready() and fake.chats == [] and fake.loaded == ["qwen3.6:35b-mlx"]
    assert c.status() == "Cleanup: Claude (qwen3.6 is using Ollama)"


def test_a_fix_never_throws_out_a_model_that_just_loaded():
    fake = FakeOllama(reply="We fixed it today now.", loaded=("gemma",))
    c = cleaner(fake)
    c.check()
    assert c.ready()
    fake.loaded = ["qwen"]                   # another job started since the last check
    assert c.clean("we fixed it um today now", 2.0) is None
    assert fake.loaded == ["qwen"] and not c.ready()


def test_stands_aside_when_another_model_appears_and_comes_back_after():
    fake = FakeOllama(loaded=())
    c = cleaner(fake)
    c.check()
    fake.loaded = ["gemma", "qwen"]          # both, if Ollama ever allows it: free the memory
    c.check()
    assert not c.ready() and fake.unloads and fake.loaded == ["qwen"]
    fake.loaded = []                         # the other job's model expired
    c.check()
    assert c.ready() and fake.loaded == ["gemma"]


def test_gives_the_memory_back_after_idling_and_reloads_on_the_next_dictation(monkeypatch):
    now = [0.0]
    fake = FakeOllama(loaded=())
    c = cleaner(fake, clock=lambda: now[0])
    c.check()
    assert c.ready()
    now[0] = 1801.0
    c.check()
    assert not c.ready() and fake.loaded == [] and "when you dictate" in c.status()
    c.check()                                # stays unloaded with nobody dictating
    assert fake.loaded == []
    c._last_dictation = now[0]               # what freshen() does
    c.check()
    assert c.ready() and fake.loaded == ["gemma"]


def test_idle_never_unloads_a_model_another_job_is_using():
    now = [0.0]
    fake = FakeOllama(loaded=())
    c = cleaner(fake, clock=lambda: now[0])
    c.check()                                # Dictum loads it
    now[0] = 1801.0
    c.check()                                # idle: gives back what it loaded, once
    assert len(fake.unloads) == 1 and fake.loaded == []
    fake.loaded = ["gemma"]                  # an overnight job loads the same model
    c.check()
    c.check()
    assert len(fake.unloads) == 1 and fake.loaded == ["gemma"] and not c.ready()
    c._last_dictation = now[0]               # dictating again: use it where it is
    c.check()
    assert c.ready() and len(fake.unloads) == 1


def test_a_model_this_app_never_loaded_is_left_alone_when_idle():
    now = [0.0]
    fake = FakeOllama(loaded=("gemma",))     # loaded by something else before Dictum started
    c = cleaner(fake, clock=lambda: now[0])
    now[0] = 1801.0
    c.check()
    assert fake.unloads == [] and fake.loaded == ["gemma"]


def test_a_model_evicted_and_reloaded_by_another_job_is_no_longer_this_apps():
    now = [0.0]
    fake = FakeOllama(loaded=())
    c = cleaner(fake, clock=lambda: now[0])
    c.check()                                # Dictum loads it
    assert c.ready()
    fake.loaded = ["qwen"]                   # Ollama evicts it for another model
    c.check()
    now[0] = 1801.0
    fake.loaded = ["gemma"]                  # a job loads it while Dictum is idle
    c.check()
    assert fake.unloads == [] and fake.loaded == ["gemma"]


def test_dictating_on_a_model_another_job_loaded_does_not_make_it_this_apps():
    now = [0.0]
    fake = FakeOllama(loaded=("gemma",))     # an overnight job already has it loaded
    c = cleaner(fake, clock=lambda: now[0])
    c.check()                                # Dictum uses it where it is
    assert c.ready()
    now[0] = 1801.0
    c.check()                                # idle: still the job's, so it stays
    c.unload_now()                           # and quitting leaves it too
    assert fake.unloads == [] and fake.loaded == ["gemma"]


def test_quitting_gives_back_a_model_this_app_loaded_even_after_a_failed_fix():
    fake = FakeOllama(loaded=())
    c = cleaner(fake)
    c.check()
    c._loaded = False                        # what a timed-out fix leaves behind
    c.unload_now()
    assert len(fake.unloads) == 1 and fake.loaded == []


def test_paste_mode_never_loads_the_model_at_startup():
    fake = FakeOllama(loaded=())
    c = cleaner(fake, warm_at_start=False)
    c.check()
    assert fake.chats == [] and fake.loaded == [] and not c.ready()
    c.freshen()                              # only live typing calls this
    c.check()
    assert c.ready()


def test_the_switch_unloads_at_once_and_loads_again():
    fake = FakeOllama(loaded=())
    c = cleaner(fake)
    c.check()
    c.enabled = False
    c.check()
    assert not c.ready() and fake.loaded == [] and c.status("rules only") == "Cleanup: rules only (local model is off)"
    c.enabled = True
    c.check()
    assert c.ready() and c.status() == "Cleanup: on this Mac"


def test_a_rewrite_uses_the_model_already_loaded_so_nothing_is_thrown_out():
    fake = FakeOllama("Shorter.", loaded=("qwen",))
    assert cleaner(fake).transform("a long one", "shorter", 5.0) == "Shorter."
    assert fake.chats[0]["model"] == "qwen" and fake.loaded == ["qwen"]


def test_an_edited_dictionary_reaches_the_prompt(tmp_path):
    d = tmp_path / "dict.txt"
    d.write_text("Fastmail\n")
    terms = ["Fastmail"]
    c = LocalCleaner("gemma", urlopen=FakeOllama(), terms_source=lambda: list(terms), watch=d)
    assert not c._reload_terms()
    terms.append("Terraform")
    d.write_text("Fastmail\nTerraform\n")
    import os
    os.utime(d, (1, 1))
    assert c._reload_terms() and "Terraform" in c._messages[0]["content"]
    assert ("Terraform", []) in c._terms


class Backend:
    def __init__(self, reply, ready=True):
        self.reply, self.is_ready, self.calls = reply, ready, []

    def ready(self):
        return self.is_ready

    def clean(self, text, timeout_s, context="", hints="", quiet=False):
        self.calls.append((text, timeout_s, context, hints))
        return self.reply


def test_polish_prefers_a_loaded_local_model_and_falls_back_to_sonnet():
    config = Config()
    local, sonnet = Backend("from local"), Backend("from sonnet")
    c = Cleaner(config, sonnet, local)
    assert c.polish("text") == "from local" and c.last_polish_tier == "local" and not sonnet.calls
    assert local.calls[0][1] == config.local_timeout_s
    local.reply = None                       # failed or too slow
    assert c.polish("text", "ctx") == "from sonnet" and c.last_polish_tier == "max"
    local.reply, local.is_ready = "from local", False   # not loaded: not even asked
    n = len(local.calls)
    assert c.polish("text") == "from sonnet" and len(local.calls) == n
    assert Cleaner(config, None, local).polish("text") is None     # no fallback left


def test_paste_cleanup_asks_the_local_model_first_and_sonnet_when_it_cannot():
    from dictum.cleaner import local_timeout

    config = Config(cleanup_backend="max")
    local, sonnet = Backend("from local"), Backend("from sonnet")
    c = Cleaner(config, sonnet, local)
    assert c.clean("some text", "Code") == "from local" and c.last_tier == "local" and not sonnet.calls
    assert local.calls[0][1] == local_timeout("some text")
    local.reply = None                       # too slow, or an off-script reply
    assert c.clean("some text", "Code") == "from sonnet" and c.last_tier == "max"
    local.reply, local.is_ready = "from local", False    # another model is loaded: not even asked
    n = len(local.calls)
    assert c.clean("some text", "Code") == "from sonnet" and len(local.calls) == n
    assert local_timeout("word " * 200) == 4.0 and local_timeout("hi") < 1.5    # longer text, longer leash


def test_transform_sends_selection_and_request_and_handles_failure():
    fake = FakeOllama("Shorter.")
    assert cleaner(fake).transform("a long sentence", "make it shorter", 5.0) == "Shorter."
    assert "<selected>a long sentence</selected>" in fake.chats[0]["messages"][-1]["content"]
    assert "<request>make it shorter</request>" in fake.chats[0]["messages"][-1]["content"]
    assert cleaner(FakeOllama(fail=TimeoutError())).transform("x", "y", 5.0) is None
    assert cleaner(FakeOllama("  ")).transform("x", "y", 5.0) is None


# ---- a small model's worst habit: reaching for the wrong dictionary entry

TERMS = ["Kubernetes = cooper netties, cube netties", "Greta Dorsch = Greta Dosh", "Fastmail"]


def test_only_the_mishearings_in_this_dictation_are_sent():
    fake = FakeOllama("We run it every morning on stage.")
    c = LocalCleaner("gemma", terms=TERMS, urlopen=fake)
    c.clean("We run cooper netties every morning on stage.", 2.0)
    body = fake.chats[0]["messages"]
    assert "Greta Dosh" not in body[0]["content"] and "cooper netties" not in body[0]["content"]
    assert '"cooper netties" may be Kubernetes' in body[-1]["content"]
    assert "Greta Dosh" not in body[-1]["content"]
    c.clean("Nothing like that in this one at all.", 2.0)
    assert "<hints>" not in fake.chats[1]["messages"][-1]["content"]


def test_a_dictionary_name_out_of_nowhere_is_rejected_so_sonnet_gets_it():
    said = "We run cooper netties every morning on staging."
    c = LocalCleaner("gemma", terms=TERMS, urlopen=FakeOllama("We run Greta Dorsch every morning on staging."))
    assert c.clean(said, 2.0) is None


def test_justified_dictionary_terms_pass():
    from dictum.localclean import invents_term
    from dictum.maxclean import parse_terms
    t = parse_terms(TERMS)
    assert invents_term("We run cooper netties daily", "We run Kubernetes daily", t) is None   # a known mishearing
    assert invents_term("sent it on fast mail", "sent it on Fastmail", t) is None             # sounds like it
    assert invents_term("sent it on Fastmail", "Sent it on Fastmail.", t) is None             # already said
    assert invents_term("I sent it on the app", "I sent it on Fastmail", t) == "Fastmail"     # from nowhere


def test_sonnet_only_gets_the_time_the_local_model_left():
    """The two tiers share one budget: a slow local try must not add its wait to Sonnet's."""
    import time as _time

    from dictum import cleaner as cleaner_mod

    class SlowLocal(Backend):
        def clean(self, text, timeout_s, context="", hints=""):
            _time.sleep(0.2)
            return super().clean(text, timeout_s, context, hints)

    config = Config(cleanup_backend="max")
    local, sonnet = SlowLocal(None), Backend("from sonnet")
    c = Cleaner(config, sonnet, local)
    assert c.clean("some text", "Code") == "from sonnet"
    assert config.timeout_s - 2.0 < sonnet.calls[0][1] <= config.timeout_s - 0.2
    config.timeout_s = 1.6                                   # nearly used up: Sonnet keeps a floor
    c.clean("some text", "Code")
    assert sonnet.calls[-1][1] == cleaner_mod.max_floor("some text")
    long = "word " * 200                                     # more text, a higher floor
    c.clean(long, "Code")
    assert sonnet.calls[-1][1] == 1.6                        # but never past the configured timeout
    assert cleaner_mod.max_floor(long) > 5
    config.timeout_s = 0.5                                   # a short timeout he set is respected
    c.clean("some text", "Code")
    assert sonnet.calls[-1][1] <= 0.5
    local.is_ready = False                                   # local not asked: no floor at all
    c.clean("some text", "Code")
    assert sonnet.calls[-1][1] == 0.5
    local.is_ready = True
    quick = Cleaner(Config(cleanup_backend="max"), sonnet, None)                  # no local tier: the full budget
    quick.clean("some text", "Code")
    assert abs(sonnet.calls[-1][1] - Config().timeout_s) < 0.05


def test_warm_up_sends_a_second_shape_so_the_shared_prefix_is_cached():
    """2026-11-20: Ollama's MLX runner keeps a cache snapshot near the end of a prompt and at
    the point where a new prompt left the cached one. After one warm-up the only snapshot sat
    past the point where a real dictation (hints and context first) departs, so the first
    dictation redid all ~2,000 tokens, took 2 s, timed out and went to Sonnet: 4.0 s in all."""
    fake = FakeOllama(loaded=())
    c = cleaner(fake)
    c._last_dictation = c._clock()
    c.check()
    assert c.ready() and len(fake.chats) == 2
    first, second = (b["messages"][-1]["content"] for b in fake.chats)
    assert first.startswith("<dictation>") and second.startswith("<hints>")
    assert fake.chats[0]["messages"][:-1] == fake.chats[1]["messages"][:-1]


class StallingOllama(FakeOllama):
    """Answers chats, but the "what is loaded" call times out (a Mac deep in swap)."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.stall = True

    def __call__(self, req, timeout=None):
        if self.stall and req.full_url.endswith("/api/ps"):
            raise TimeoutError()
        return super().__call__(req, timeout)


def test_a_slow_status_call_does_not_mark_the_model_unloaded():
    """Under memory pressure /api/ps took up to 1 s against a 0.5 s limit. Each timeout marked
    the model unloaded, so it was warmed again and dictations went to Sonnet meanwhile."""
    fake = StallingOllama()
    c = cleaner(fake)
    c._last_dictation = c._clock()
    fake.stall = False
    c.check()
    assert c.ready()
    warmups = len(fake.chats)
    fake.stall = True
    # the check a moment ago got an answer, so a slow answer now is not a reason to skip
    assert c.clean("we fixed it um today now", 2.0) == "Fixed text here."
    warmups = len(fake.chats)
    c.check()
    c.check()
    assert c.ready() and len(fake.chats) == warmups          # two slow answers: not warmed again
    c.check()
    assert not c.ready()                                     # three in a row: treat Ollama as down
    fake.stall = False
    c.check()
    assert c.ready()


def test_a_slow_status_call_still_stands_aside_for_a_model_seen_a_moment_ago():
    fake = StallingOllama(loaded=("gemma", "qwen"))
    c = cleaner(fake)
    c._last_dictation = c._clock()
    fake.stall = False
    c.check()                                                # sees qwen: stands aside
    fake.stall = True
    c._loaded = True
    assert c.clean("we fixed it um today now", 2.0) is None and fake.chats == []


def test_a_slow_local_model_is_raced_by_sonnet_and_the_first_good_answer_wins(monkeypatch):
    import time as _time

    from dictum import cleaner as cleaner_mod

    class Slow(Backend):
        def __init__(self, reply, delay):
            super().__init__(reply)
            self.delay = delay

        def clean(self, text, timeout_s, context="", hints=""):
            _time.sleep(self.delay)
            return super().clean(text, timeout_s, context, hints)

    monkeypatch.setattr(cleaner_mod, "hedge_after", lambda text: 0.05)
    local, sonnet = Slow("from local", 1.0), Slow("from sonnet", 0.1)
    c = Cleaner(Config(cleanup_backend="max"), sonnet, local)
    t0 = _time.perf_counter()
    assert c.clean("some text", "Code") == "from sonnet" and c.last_tier == "max"
    assert _time.perf_counter() - t0 < 0.7                   # did not wait for the local model
    local, sonnet = Slow("from local", 0.1), Slow("from sonnet", 2.0)
    c = Cleaner(Config(cleanup_backend="max"), sonnet, local)
    assert c.clean("some text", "Code") == "from local" and c.last_tier == "local"
    assert len(sonnet.calls) <= 1                            # asked as well, at most once
    local, sonnet = Slow(None, 0.15), Slow(None, 0.2)        # neither answers: regex, no hang
    c = Cleaner(Config(cleanup_backend="max"), sonnet, local)
    c.clean("um some text", "Code")
    assert c.last_tier == "regex" and len(sonnet.calls) == 1     # and Sonnet is not asked twice

    class Broken(Backend):
        def clean(self, text, timeout_s, context="", hints=""):
            raise RuntimeError("boom")

    c = Cleaner(Config(cleanup_backend="max"), Slow("from sonnet", 0.0), Broken(None))    # a crash counts as no answer
    assert c.clean("some text", "Code") == "from sonnet"
    c = Cleaner(Config(cleanup_backend="max"), None, Slow(None, 0.05))            # no Sonnet at all: regex, no hang
    c.clean("um some text", "Code")
    assert c.last_tier == "regex"
    off = Config()
    off.cleanup_backend = "api"                              # Sonnet tier switched off: never raced
    sonnet = Slow("from sonnet", 0.0)
    c = Cleaner(off, sonnet, Slow(None, 0.05))
    c.clean("um some text", "Code")
    assert not sonnet.calls
    monkeypatch.setattr(cleaner_mod, "hedge_after", lambda text: 5.0)
    local, sonnet = Slow("from local", 0.05), Slow("from sonnet", 0.0)
    c = Cleaner(Config(cleanup_backend="max"), sonnet, local)
    assert c.clean("some text", "Code") == "from local" and not sonnet.calls   # quick: Sonnet never asked


def test_a_model_this_app_loaded_stays_its_own_when_the_second_warm_up_fails():
    """Ownership is settled by the request that loaded it; a failed second request must not
    leave a model nobody will ever unload."""
    fake = FakeOllama(loaded=())
    c = cleaner(fake)
    c._last_dictation = c._clock()
    real = fake.__call__
    def second_chat_fails(req, timeout=None):
        if req.full_url.endswith("/api/chat") and len(fake.chats) == 1:
            raise TimeoutError()
        return real(req, timeout)
    c._urlopen = second_chat_fails
    c.check()
    assert not c.ready() and fake.loaded == ["gemma"]
    c.unload_now()
    assert fake.loaded == []


def test_two_slow_status_calls_in_a_row_send_the_dictation_to_sonnet():
    """Nobody knows what is loaded then, and a request could throw out another job's model."""
    fake = StallingOllama()
    c = cleaner(fake)
    c._last_dictation = c._clock()
    fake.stall = False
    c.check()
    n = len(fake.chats)
    fake.stall = True
    c.check()                                                # the 5 s check got no answer either
    assert c.clean("we fixed it um today now", 2.0) is None and len(fake.chats) == n
    assert c.ready()                                         # but the model is not marked unloaded


def test_text_for_a_password_field_never_goes_to_a_cloud_model(monkeypatch):
    from dictum import cleaner as cleaner_mod

    config = Config()
    local, sonnet = Backend(None), Backend("from sonnet")
    c = Cleaner(config, sonnet, local)
    monkeypatch.setattr(c, "_get_client", lambda: (_ for _ in ()).throw(AssertionError("API asked")))
    assert c.clean("um my secret words", "Safari", private=True) == cleaner_mod.regex_clean("um my secret words")
    assert c.last_tier == "regex" and not sonnet.calls and len(local.calls) == 1
    local.reply = "My secret words."                        # the local model may: nothing leaves the Mac
    assert c.clean("um my secret words", "Safari", private=True) == "My secret words." and not sonnet.calls
    local.is_ready = False
    assert c.clean("um my secret words", "Safari", private=True) == cleaner_mod.regex_clean("um my secret words")
    assert not sonnet.calls


def test_hints_with_a_300_term_dictionary_carry_only_the_aliases_present():
    terms = [f"Term{i}name = misheard{i}, other{i}" for i in range(300)] + ["Barry = berry"]
    fake = FakeOllama("I ate a berry.")
    c = LocalCleaner("gemma", terms=terms, urlopen=fake)
    c.clean("I ate a berry.", 2.0)
    system, user = fake.chats[0]["messages"][0]["content"], fake.chats[0]["messages"][-1]["content"]
    assert all(f"Term{i}name" in system for i in (0, 150, 299))        # every name is in the prompt
    assert "misheard5" not in system and "other299" not in system      # no alias is
    assert '"berry" may be Barry' in user and "misheard" not in user


def test_a_berry_to_barry_flip_is_not_caught_by_the_invented_term_guard():
    """Documented limit: 'Barry' is justified by the alias 'berry' being in the text, so the
    guard passes it. Whether the model flips a real 'berry' is an eval question, not a rule."""
    from dictum.localclean import invents_term
    from dictum.maxclean import parse_terms
    t = parse_terms(["Barry = berry"])
    assert invents_term("I ate a berry.", "I ate a Barry.", t) is None


STATS = {"load_duration": 5_000_000, "prompt_eval_count": 410, "prompt_eval_duration": 120_000_000,
         "eval_count": 31, "eval_duration": 310_000_000}


def test_ollamas_own_timings_are_kept_and_logged_as_numbers_only(caplog):
    said = "we fixed secretword um today now"
    fake = FakeOllama("We fixed secretword today now.", extra=STATS)
    c = cleaner(fake)
    with caplog.at_level("INFO"):
        assert c.clean(said, 2.0) == "We fixed secretword today now."
    assert c.last_stats == STATS
    line = next(r.getMessage() for r in caplog.records if "prompt=" in r.getMessage())
    assert "prompt=410 tok/120ms" in line and "out=31 tok/310ms" in line and "in_words=6" in line
    assert "secretword" not in caplog.text and "Fixed text" not in caplog.text


def test_missing_or_odd_timing_fields_change_nothing():
    plain = cleaner(FakeOllama("We fixed it today now."))
    assert plain.clean("we fixed it um today now", 2.0) == "We fixed it today now."
    assert plain.last_stats == {k: None for k in STATS}
    odd = cleaner(FakeOllama("We fixed it today now.", extra={"prompt_eval_count": "many", "eval_duration": None,
                                                              "eval_count": True}))
    assert odd.clean("we fixed it um today now", 2.0) == "We fixed it today now."
    assert odd.last_stats["prompt_eval_count"] is None and odd.last_stats["eval_count"] is None


def test_a_cut_off_reply_is_still_refused_with_timings_present():
    c = cleaner(FakeOllama("We fixed", done="length", extra=STATS))
    assert c.clean("we fixed it um today now", 2.0) is None


def test_timings_do_not_change_what_clean_returns():
    said = "we fixed it um today now"
    assert cleaner(FakeOllama("We fixed it today now.", extra=STATS)).clean(said, 2.0) == \
        cleaner(FakeOllama("We fixed it today now.")).clean(said, 2.0)


# ---- a model that was never pulled (N2)

class NotPulled(FakeOllama):
    def __call__(self, req, timeout=None):
        if req.full_url.endswith("/api/chat"):
            self.chats.append(1)
            raise urllib.error.HTTPError(req.full_url, 404, "model not found", {}, io.BytesIO(b""))
        return super().__call__(req, timeout)


def test_a_model_that_was_never_pulled_is_said_once_and_retried_rarely(caplog):
    now = [0.0]
    told = []
    fake = NotPulled(loaded=())
    c = cleaner(fake, clock=lambda: now[0])
    c.on_missing = lambda: told.append(1)
    for _ in range(100):                      # 100 checks, 5 s apart
        c.check()
        now[0] += 5
    assert told == [1]
    assert len(fake.chats) <= 4               # the first try, then about one per 3 minutes
    assert c.status("rules only") == "Cleanup: rules only (run: ollama pull gemma)"
    assert not Cleaner(Config(), None, c).available()
    assert sum("not ready" in r.message or "not pulled" in r.message for r in caplog.records) <= 1


def test_quiet_local_cleanup_logs_no_length_or_token_count(caplog):
    said = "correct horse battery staple um today now"
    c = cleaner(FakeOllama("Correct horse battery staple today now.", extra=STATS))
    with caplog.at_level("INFO"):
        assert c.clean(said, 2.0, quiet=True) == "Correct horse battery staple today now."
        cut = cleaner(FakeOllama("x", extra={**STATS, "done_reason": "length"}))
        assert cut.clean(said, 2.0, quiet=True) is None
    assert "prompt=" not in caplog.text and "in_words" not in caplog.text and "len " not in caplog.text


def test_a_private_cleanup_asks_the_local_model_quietly(monkeypatch):
    from dictum.cleaner import Cleaner
    from dictum.config import Config

    seen = []

    class Local:
        def ready(self):
            return True

        def clean(self, text, timeout_s, context="", hints="", quiet=False):
            seen.append(quiet)
            return "Fine."

    c = Cleaner(Config(), local=Local())
    c.clean("so this is a long enough dictation to go to the model", private=True)
    c.clean("so this is a long enough dictation to go to the model", private=False)
    assert seen == [True, False]


def test_a_model_this_app_loaded_stays_this_apps_across_a_window_restart():
    fake = FakeOllama(loaded=())
    first = cleaner(fake)
    first.check()                            # this Dictum loaded it
    first.hand_over()                        # a window restart (SIGTERM): it stays loaded
    assert fake.loaded == ["gemma"]
    second = cleaner(fake)                   # the new process finds it loaded...
    second.check()
    second.unload_now()                      # ...and a real Quit still gives it back
    assert len(fake.unloads) == 1 and fake.loaded == []


def test_a_model_another_job_loaded_is_not_handed_over():
    fake = FakeOllama(loaded=("gemma",))
    first = cleaner(fake)
    first.check()
    first.hand_over()                        # nothing to hand over: it was never this app's
    second = cleaner(fake)
    second.check()
    second.unload_now()
    assert fake.unloads == [] and fake.loaded == ["gemma"]


def test_a_handover_is_for_the_same_model_and_only_once(monkeypatch):
    fake = FakeOllama(loaded=())
    first = cleaner(fake)
    first.check()
    first.hand_over()
    other = LocalCleaner("another", urlopen=FakeOllama(loaded=("another",)))
    other.check()
    other.unload_now()                       # a different model is not covered
    assert other._urlopen.unloads == []
    cleaner(fake).check()                    # the first new process takes it...
    third = cleaner(fake)
    third.check()
    third.unload_now()                       # ...so a later one does not inherit it twice
    assert fake.unloads == []


def test_a_real_quit_clears_a_handover_that_is_left():
    fake = FakeOllama(loaded=())
    c = cleaner(fake)
    c.check()
    c.hand_over()
    c.unload_now()
    again = cleaner(FakeOllama(loaded=("gemma",)))
    again.check()
    again.unload_now()
    assert again._urlopen.unloads == []


def test_a_handover_note_is_taken_by_one_process_only():
    fake = FakeOllama(loaded=())
    first = cleaner(fake)
    first.check()
    first.hand_over()                        # a window restart
    second, third = cleaner(fake), cleaner(fake)   # the new Dictum, then say a `dictum bench` run
    second.check()
    third.check()
    third.unload_now()
    assert fake.unloads == []                # not the bench's to give back
    second.unload_now()                      # the new Dictum's real Quit
    assert len(fake.unloads) == 1 and fake.loaded == []


def test_a_restart_before_the_new_process_could_ask_ollama_still_hands_the_model_over():
    fake = FakeOllama(loaded=())
    first = cleaner(fake)
    first.check()
    first.hand_over()
    second = cleaner(fake)                   # took the note, but restarted again before its first check
    fake.fail = OSError("Ollama busy")       # (or its first check got no answer)
    second.check()
    fake.fail = None
    second.hand_over()
    third = cleaner(fake)
    third.check()
    third.unload_now()                       # a real Quit still gives it back
    assert len(fake.unloads) == 1 and fake.loaded == []
