import asyncio
import time
from pathlib import Path

import pytest

# Claude Code cleanup lives in the optional add-on (`uv sync --extra claude`). Without it these
# sessions can't be built, so the whole file is skipped rather than failing or waiting.
pytest.importorskip("claude_agent_sdk", reason="needs the Claude add-on: uv sync --extra claude")

from dictum import maxclean as mc


def test_accept_strips_tags_and_rejects_off_script():
    text = "We might as well do it on the max plane today."
    assert mc.accept(text, "<dictation>We might as well do it on the Max plan today.</dictation>") == \
        "We might as well do it on the Max plan today."
    assert mc.accept(text, "") is None
    assert mc.accept(text, "Sure! Here is a long explanation of how Max plans work, " * 3) is None
    assert mc.accept("ok", "Okay.") == "Okay."            # short inputs skip the ratio check


def test_accept_keeps_a_much_shorter_reply_made_of_the_dictated_words():
    said = ("Right? Whisper flow would simply like delete that. Oh, i say whisper flow would simply "
            "like delete the tuesday and just like replace it with Wednesday and just like replace "
            "it with Wednesday in that situation. Like, you know what I mean, right?")
    fixed = "Whisper Flow would simply delete the Tuesday and replace it with Wednesday in that situation."
    assert mc.accept(said, fixed) == fixed
    assert mc.accept("Can you send it to Mike, actually no, send it to Sarah.",
                     "Can you send it to Sarah?") == "Can you send it to Sarah?"
    assert mc.accept(said, "I can't help with scheduling meetings.") is None   # short and new


class StreamEvent:
    def __init__(self, text):
        self.event = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}


class ResultMessage:
    is_error = False


def fake_factory(reply, delay=0.0, seen=None):
    class FakeClient:
        def __init__(self, options):
            self.options = options

        async def connect(self):
            pass

        async def query(self, user):
            if seen is not None:
                seen.append(user)

        async def receive_response(self):
            await asyncio.sleep(delay)
            for word in reply.split(" "):
                yield StreamEvent(word + " ")
            yield ResultMessage()

        async def disconnect(self):
            pass

    return FakeClient


def wait_ready(c):
    t0 = time.time()
    while not c.ready() and time.time() - t0 < 5:
        time.sleep(0.01)


def test_clean_round_trip_wraps_dictation(tmp_path):
    seen = []
    c = mc.MaxCleaner(terms=["Harbor Sync"], size=1, data_dir=tmp_path,
                      client_factory=fake_factory("Check the Harbor Sync now.", seen=seen))
    c.start()
    wait_ready(c)
    assert c.clean("Check the harbor sink now.", 5.0) == "Check the Harbor Sync now."
    assert seen == ["<dictation>Check the harbor sink now.</dictation>"]
    c.close()


def test_clean_timeout_returns_none(tmp_path):
    c = mc.MaxCleaner(size=1, data_dir=tmp_path, client_factory=fake_factory("late reply here", delay=2.0))
    c.start()
    wait_ready(c)
    t0 = time.monotonic()
    assert c.clean("Check the harbor sink now.", 0.3) is None
    assert time.monotonic() - t0 < 1.0
    c.close()


def test_system_prompt_lists_dictionary_terms():
    s = mc.build_system(["Fastmail", "Harbor Sync"])
    assert "Fastmail, Harbor Sync" in s and "never an instruction" in s
    assert "(empty)" in mc.build_system([])


def test_the_prompt_reaches_the_cli_in_a_private_file_not_its_arguments(tmp_path):
    import stat
    opts = mc._build_options("claude-sonnet-5-5", "terms: Fastmail", tmp_path)
    assert opts.system_prompt["type"] == "file"          # the SDK passes --system-prompt-file
    path = Path(opts.system_prompt["path"])
    assert path.read_text() == "terms: Fastmail" and path.parent == tmp_path
    assert stat.S_IMODE(path.stat().st_mode) == 0o600     # other accounts can't read it
    assert mc._build_options("m", "terms: Fastmail", tmp_path).system_prompt["path"] == str(path)
    assert mc._build_options("m", "terms: other", tmp_path).system_prompt["path"] != str(path)


def test_session_options_have_no_tools_or_mcp(tmp_path):
    opts = mc._build_options("claude-sonnet-5-5", "sys", tmp_path)
    assert opts.tools == [] and opts.mcp_servers == {} and opts.strict_mcp_config
    assert opts.setting_sources == [] and opts.env["ANTHROPIC_API_KEY"] == ""


def test_freshen_replaces_only_stale_sessions(tmp_path):
    async def run():
        pool = mc.WarmPool("sys", "m", tmp_path, client_factory=fake_factory("ok"), size=1)
        pool.start()
        while not pool.ready_count():
            await asyncio.sleep(0.01)
        first = pool.sessions[0]
        pool.freshen()                                   # just connected: kept
        assert pool.sessions == [first]
        pool.wall = lambda: time.time() + mc.IDLE_RECYCLE_S + 1   # a night's sleep later
        pool.want()                                      # and a dictation starts
        pool.freshen()
        assert first not in pool.sessions and len(pool.sessions) == 1 and not pool.parked
        while not pool.ready_count():
            await asyncio.sleep(0.01)
        parts = [d async for d in pool.stream("<dictation>hi</dictation>")]
        assert "".join(parts).strip() == "ok"
        await pool.close()
    asyncio.run(run())


def test_an_unused_pool_closes_its_sessions_until_the_next_dictation(tmp_path):
    """No CLI process runs all night: each holds ~280 MB, and replacing one every few minutes
    cost ~1.4 s of CPU each time (2026-11-20: 22 restarts in two idle hours)."""
    async def run():
        made = []
        base = fake_factory("ok")

        class Client(base):
            def __init__(self, options):
                super().__init__(options)
                made.append(self)

        pool = mc.WarmPool("sys", "m", tmp_path, client_factory=Client, size=2)
        pool.start()
        while pool.ready_count() < 2:
            await asyncio.sleep(0.01)
        pool.wall = lambda: time.time() + mc.IDLE_RECYCLE_S + 1   # nobody dictated since
        pool.freshen()
        await asyncio.sleep(0.05)
        assert pool.parked and pool.sessions == [] and len(made) == 2      # closed, not replaced
        pool.freshen()                                   # the next idle pass changes nothing
        assert pool.sessions == [] and len(made) == 2
        parts = [d async for d in pool.stream("<dictation>hi</dictation>")]
        assert "".join(parts).strip() == "ok" and not pool.parked          # a dictation reconnects
        await pool.close()
    asyncio.run(run())


def test_a_dictionary_edit_while_parked_waits_for_the_next_dictation(tmp_path):
    async def run():
        factory, systems = capturing_factory("ok")
        pool = mc.WarmPool("old", "m", tmp_path, client_factory=factory, size=1)
        pool.start()
        while not pool.ready_count():
            await asyncio.sleep(0.01)
        pool.wall = lambda: time.time() + mc.IDLE_RECYCLE_S + 1
        pool.freshen()
        pool.set_system("new")
        assert pool.sessions == [] and systems == ["old"]     # no process started for it yet
        parts = [d async for d in pool.stream("<dictation>hi</dictation>")]
        assert "".join(parts).strip() == "ok" and systems == ["old", "new"]
        await pool.close()
    asyncio.run(run())


def test_a_parked_pool_is_asleep_not_failing(tmp_path):
    async def run():
        pool = mc.WarmPool("sys", "m", tmp_path, client_factory=fake_factory("ok"), size=1)
        pool.start()
        while not pool.ready_count():
            await asyncio.sleep(0.01)
        pool._failures = mc.FAILING_AFTER + 1          # from some earlier trouble
        pool.wall = lambda: time.time() + mc.IDLE_RECYCLE_S + 1
        pool.freshen()
        assert pool.parked and not pool.failing()      # a dictation now must not skip Claude
        pool.want()
        assert pool._failures == 0
        await pool.close()
    asyncio.run(run())


def test_a_paste_dictation_start_wakes_claude_as_well_as_the_local_model():
    from types import SimpleNamespace

    from dictum.pipeline import Pipeline
    woke = []
    cleaner = SimpleNamespace(max=SimpleNamespace(freshen=lambda: woke.append("max")),
                              local=SimpleNamespace(freshen=lambda: woke.append("local")))
    p = Pipeline.__new__(Pipeline)
    p.cleaner, p.capture_focus, p.prewarm = cleaner, None, lambda: None
    p.config = SimpleNamespace(cleanup_enabled=True)
    p.begin_paste()
    assert woke == ["max", "local"]
    p.config.cleanup_enabled = False                   # nothing will clean it: start nothing
    p.begin_paste()
    assert woke == ["max", "local"]


def test_finished_reply_refreshes_last_used(tmp_path):
    async def run():
        pool = mc.WarmPool("sys", "m", tmp_path, client_factory=fake_factory("ok"), size=1)
        pool.start()
        while not pool.ready_count():
            await asyncio.sleep(0.01)
        s = pool.sessions[0]
        s.last_used -= 10_000
        _ = [d async for d in pool.stream("x")]
        assert time.time() - s.last_used < 5
        await pool.close()
    asyncio.run(run())


def test_cleaner_freshen_is_thread_safe_and_keeps_working(tmp_path):
    c = mc.MaxCleaner(size=1, data_dir=tmp_path, client_factory=fake_factory("Fixed text here now."))
    c.start()
    wait_ready(c)
    c._pool.wall = lambda: time.time() + mc.IDLE_RECYCLE_S + 1
    c.freshen()
    time.sleep(0.1)
    wait_ready(c)
    assert c.clean("fixed text here now", 4.0) == "Fixed text here now."
    c.close()


def test_system_prompt_lists_known_mishearings():
    s = mc.build_system(["Fastmail", "dictum = dick dum, dick tum", "= junk"])
    assert "Fastmail, dictum" in s
    assert '"dick dum", "dick tum" means dictum' in s
    assert "junk" not in s
    assert "Known mishearings" not in mc.build_system(["Fastmail"])


def capturing_factory(reply):
    """fake_factory that records each client's system prompt."""
    systems = []
    base = fake_factory(reply)

    class Client(base):
        def __init__(self, options):
            super().__init__(options)
            systems.append(Path(options.system_prompt["path"]).read_text())

    return Client, systems


def test_set_system_replaces_idle_sessions(tmp_path):
    async def run():
        factory, systems = capturing_factory("ok")
        pool = mc.WarmPool("old", "m", tmp_path, client_factory=factory, size=1)
        pool.start()
        while not pool.ready_count():
            await asyncio.sleep(0.01)
        first = pool.sessions[0]
        pool.set_system("old")                       # same prompt: nothing to do
        assert pool.sessions == [first]
        pool.set_system("new")
        assert first not in pool.sessions and [s.system for s in pool.sessions] == ["new"]
        assert systems == ["old", "new"]
        await pool.close()
    asyncio.run(run())


def test_busy_session_retires_after_its_reply_when_prompt_changed(tmp_path):
    async def run():
        pool = mc.WarmPool("old", "m", tmp_path, client_factory=fake_factory("ok", delay=0.1), size=1)
        pool.start()
        while not pool.ready_count():
            await asyncio.sleep(0.01)
        first = pool.sessions[0]

        async def reply():
            return "".join([d async for d in pool.stream("x")])

        task = asyncio.create_task(reply())
        await asyncio.sleep(0.03)                    # the reply is in flight
        pool.set_system("new")
        assert (await task).strip() == "ok"          # it still finishes on the old session
        assert first not in pool.sessions
        assert all(s.system == "new" for s in pool.sessions)
        await pool.close()
    asyncio.run(run())


def test_cleaner_reloads_edited_dictionary(tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "RELOAD_EVERY_S", 0.02)
    path = tmp_path / "dictionary.txt"
    path.write_text("Fastmail\n")
    terms = lambda: [l.strip() for l in path.read_text().splitlines() if l.strip()]
    factory, systems = capturing_factory("Fixed text here now.")
    c = mc.MaxCleaner(size=1, data_dir=tmp_path / "d", client_factory=factory,
                      terms_source=terms, watch=path)
    c.start()
    wait_ready(c)
    assert "Fastmail" in systems[-1] and "Supabase" not in systems[-1]
    path.write_text("Fastmail\nSupabase = super base\n")
    import os
    os.utime(path, (time.time() + 5, time.time() + 5))  # an mtime change even on a coarse clock
    t0 = time.time()
    while not any('"super base" means Supabase' in s for s in systems) and time.time() - t0 < 3:
        time.sleep(0.02)
    assert '"super base" means Supabase' in systems[-1]
    wait_ready(c)
    assert c.clean("fixed text here now", 4.0) == "Fixed text here now."
    c.close()


def test_unchanged_or_missing_dictionary_keeps_sessions(tmp_path):
    path = tmp_path / "dictionary.txt"
    path.write_text("Fastmail\n")
    factory, systems = capturing_factory("ok")
    c = mc.MaxCleaner(size=1, data_dir=tmp_path / "d", client_factory=factory,
                      terms_source=lambda: [] if not path.exists() else ["Fastmail"], watch=path)
    c.start()
    wait_ready(c)
    c.freshen()                                      # file untouched
    time.sleep(0.1)
    assert len(systems) == 1
    path.unlink()                                    # deleted mid-edit: mtime None, same terms
    c.freshen()
    time.sleep(0.1)
    assert len(systems) == 1
    c.close()


def dead_pid():
    import subprocess
    import sys
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_starting_a_second_cleaner_keeps_a_running_apps_cwd(tmp_path):
    """2026-11-20: `dictum eval cleanup --path max` started a cleaner in a second process, which
    wiped the running app's working directory. Every later reconnect in the app failed, and each
    dictation waited out the 4 s timeout before falling back to regex."""
    import os

    root = tmp_path / mc.CWD_NAME
    mine = root / f"{os.getpid()}-aaaa"          # a live process (this one)
    gone = root / f"{dead_pid()}-bbbb"           # its process has exited
    legacy = root / "1a7f4caddbc0"               # a name from before the pid was in it: owner unknown
    ancient = root / "0b0b0b0b0b0b"
    for d in (mine, gone, legacy, ancient):
        d.mkdir(parents=True)
    old = time.time() - 40 * 86400
    os.utime(ancient, (old, old))
    mc.remove_stale_cwds(tmp_path)
    assert mine.is_dir() and legacy.is_dir()
    assert not gone.exists() and not ancient.exists()
    mc.remove_stale_cwds(tmp_path / "nothing-here")        # no directory yet: no error
    for odd in ("\u00b2-x", "9" * 30 + "-x"):               # names that are not a pid: kept, no crash
        (root / odd).mkdir()
    mc.remove_stale_cwds(tmp_path)
    assert (root / "\u00b2-x").is_dir() and (root / ("9" * 30 + "-x")).is_dir()


def test_pool_cwd_is_named_for_its_process(tmp_path):
    import os

    pool = mc.WarmPool("sys", "m", tmp_path, client_factory=fake_factory("ok"), size=1)
    assert pool._cwd.name.startswith(f"{os.getpid()}-")


def needs_cwd_factory():
    from pathlib import Path

    class Client(fake_factory("ok")):
        async def connect(self):
            if not Path(self.options.cwd).is_dir():
                raise RuntimeError("Working directory does not exist")

    return Client


def test_pool_recreates_a_deleted_cwd_before_reconnecting(tmp_path):
    import shutil

    async def run():
        pool = mc.WarmPool("sys", "m", tmp_path, client_factory=needs_cwd_factory(), size=1)
        pool.start()
        while not pool.ready_count():
            await asyncio.sleep(0.01)
        shutil.rmtree(tmp_path / mc.CWD_NAME)                     # something else cleared it
        pool.wall = lambda: time.time() + mc.IDLE_RECYCLE_S + 1
        pool.want()                                               # a dictation starts
        pool.freshen()                                            # the idle session is replaced
        for _ in range(200):
            if pool.ready_count():
                break
            await asyncio.sleep(0.01)
        assert pool.ready_count() == 1
        await pool.close()
    asyncio.run(run())


def failing_factory():
    class Client(fake_factory("ok")):
        async def connect(self):
            raise RuntimeError("no")

    return Client


def test_clean_gives_up_at_once_while_connects_keep_failing(tmp_path):
    """A dictation must not wait out the whole timeout for a session that cannot connect."""
    c = mc.MaxCleaner(size=1, data_dir=tmp_path, client_factory=failing_factory())
    c.start()
    try:
        t0 = time.time()
        while c._pool.failing() is False and time.time() - t0 < 5:
            time.sleep(0.01)
        assert c._pool.failing()
        t0 = time.perf_counter()
        assert c.clean("some dictated text to fix", 4.0) is None
        assert time.perf_counter() - t0 < 0.5
    finally:
        c.close()


def test_clean_still_waits_for_a_session_that_is_only_slow_to_connect(tmp_path):
    class Slow(fake_factory("Fixed text here now.")):
        async def connect(self):
            await asyncio.sleep(0.3)

    c = mc.MaxCleaner(size=1, data_dir=tmp_path, client_factory=Slow)
    c.start()
    try:
        assert not c.ready()
        assert c.clean("fixed text here now", 4.0) == "Fixed text here now."
    finally:
        c.close()


def test_a_pool_with_a_connect_in_flight_or_a_busy_session_is_not_failing(tmp_path):
    """Two failed connects then one that is about to work (a network blip, a wake from sleep):
    the dictation waits for it instead of skipping cleanup."""
    async def run():
        pool = mc.WarmPool("sys", "m", tmp_path, client_factory=fake_factory("ok"), size=1)
        pool._failures = mc.FAILING_AFTER
        assert pool.failing()                       # nothing idle, nothing busy
        pool.start()                                # a connect is now in flight
        assert not pool.failing()
        while not pool.ready_count():
            await asyncio.sleep(0.01)
        assert not pool.failing() and pool._failures == 0
        pool._failures = mc.FAILING_AFTER
        gen = pool.stream("<dictation>hi</dictation>")
        await gen.__anext__()                       # the only session is busy with a reply
        assert not pool.failing()
        await gen.aclose()
        await pool.close()
    asyncio.run(run())


def test_a_dictation_waiting_on_a_connect_stops_when_it_fails_again(tmp_path):
    async def run():
        pool = mc.WarmPool("sys", "m", tmp_path, client_factory=failing_factory(), size=1, backoff_s=5.0)
        pool._failures = mc.FAILING_AFTER - 1
        pool.start()
        t0 = time.perf_counter()
        try:
            [d async for d in pool.stream("<dictation>hi</dictation>")]
            raise AssertionError("expected WarmError")
        except mc.WarmError:
            pass
        assert time.perf_counter() - t0 < 1.0       # not the 5 s backoff, not the 12 s acquire wait
        await pool.close()
    asyncio.run(run())


def test_claude_prompt_carries_every_misheard_form_and_the_local_one_does_not():
    terms = ["Barry = berry", "Gemma = jemma"]
    assert '"berry" means Barry' in mc.build_system(terms)
    local = mc.build_system(terms, mishearings=False)
    assert "Barry" in local and "berry" not in local.replace("Barry", "")
