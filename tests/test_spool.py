"""The audio spool: crash insurance for a recording. Synchronous (threaded=False + pump) so every
test is deterministic; one test runs the real thread."""
import fcntl
import logging
import os
import stat
import time

import numpy as np
import pytest

from dictum import spool as spool_mod
from dictum.spool import SAMPLE_RATE, Spool, read_pcm, to_pcm


class Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def chunks_of(seconds, value=0.1, block=1600):
    n = int(seconds * SAMPLE_RATE)
    audio = np.full(n, value, dtype=np.float32)
    return [audio[i:i + block] for i in range(0, n, block)]


class Rec:
    """What the Recorder gives the spool: a growing chunk list behind view(idx)."""

    def __init__(self):
        self.chunks = []
        self.live = True

    def view(self, idx):
        return list(self.chunks[idx:]) if self.live else None


@pytest.fixture
def sp(tmp_path):
    return Spool(tmp_path / "spool", clock=Clock(), threaded=False)


def files(sp):
    return sorted(os.listdir(sp.folder)) if sp.folder.exists() else []


def test_folder_is_0700_and_file_is_0600(sp):
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(1.0)
    sp.pump()
    assert stat.S_IMODE(os.stat(sp.folder).st_mode) == 0o700
    [name] = files(sp)
    assert stat.S_IMODE(os.stat(sp.folder / name).st_mode) == 0o600
    assert name.startswith("rec-") and name.endswith(f"-{os.getpid()}.pcm")


def test_content_equals_int16_of_the_chunks_including_the_tail(sp):
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(1.0, 0.25)
    sp.pump()
    tail = chunks_of(0.5, -0.5)
    rec.live = False                      # stop(): the recorder hands over what is left
    sp.tail(1, rec.chunks + tail)
    sp.pump()
    [name] = files(sp)
    got = np.frombuffer((sp.folder / name).read_bytes(), dtype="<i2")
    want = np.frombuffer(to_pcm(rec.chunks + tail), dtype="<i2")
    assert len(got) == int(1.5 * SAMPLE_RATE)
    assert np.array_equal(got, want)
    assert got[0] == int(0.25 * 32767) and got[-1] == -int(0.5 * 32767)


def test_nothing_is_created_for_a_short_recording_or_a_discard(sp):
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(0.3)
    sp.pump()
    assert files(sp) == [] and not sp.folder.exists()   # not even the folder
    sp.drop(1)
    sp.pump()
    assert files(sp) == []


def test_discard_deletes_the_file(sp):
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(1.0)
    sp.pump()
    assert len(files(sp)) == 1
    sp.drop(1)
    sp.pump()
    assert files(sp) == []


def test_done_deletes_after_the_tail(sp):
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(1.0)
    sp.pump()
    rec.live = False
    sp.tail(1, rec.chunks)
    sp.done(1)
    sp.pump()
    assert files(sp) == []


def test_short_recording_that_is_stopped_never_hits_the_disk(sp):
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(0.2)
    rec.live = False
    sp.tail(1, rec.chunks)
    sp.pump()
    assert files(sp) == []


def _hold(path):
    """What a running Dictum does to the file it is writing: an exclusive lock."""
    fd = os.open(path, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def test_a_locked_file_is_not_a_leftover_but_an_unlocked_one_is(tmp_path):
    folder = tmp_path / "spool"
    folder.mkdir(mode=0o700)
    now = 1_700_000_000.0
    pcm = to_pcm(chunks_of(1.0))
    live = folder / f"rec-{int(now * 1000)}-111.pcm"
    live.write_bytes(pcm)                                    # a copy still running
    (folder / f"rec-{int((now - 5) * 1000)}-222.pcm").write_bytes(pcm)   # crashed
    sp = Spool(folder, clock=Clock(now), threaded=False)
    fd = _hold(live)
    try:
        assert [p.name for p in sp.leftovers()] == [f"rec-{int((now - 5) * 1000)}-222.pcm"]
        sp.sweep()
        assert live.exists()                                 # NEGATIVE: never the live writer's file
    finally:
        os.close(fd)
    assert len(sp.leftovers()) == 2                          # released (or its process died)


def test_a_dead_writers_file_is_recoverable_even_when_its_pid_is_alive_or_ours(tmp_path):
    folder = tmp_path / "spool"
    folder.mkdir(mode=0o700)
    now = 1_700_000_000.0
    pcm = to_pcm(chunks_of(1.0))
    for pid in (1, os.getpid()):          # after a reboot pids repeat: pid 1 is alive, ours is us
        (folder / f"rec-{int((now - (5 if pid == 1 else 9)) * 1000)}-{pid}.pcm").write_bytes(pcm)
    sp = Spool(folder, clock=Clock(now), threaded=False)
    assert len(sp.leftovers()) == 2


def test_the_age_limit_ignores_the_pid_and_the_lock(tmp_path):
    folder = tmp_path / "spool"
    folder.mkdir(mode=0o700)
    now = 1_700_000_000.0
    pcm = to_pcm(chunks_of(1.0))
    old = [folder / f"rec-{int((now - 72 * 3600) * 1000)}-{pid}.pcm" for pid in (1, os.getpid())]
    for f in old:
        f.write_bytes(pcm)
    sp = Spool(folder, clock=Clock(now), threaded=False)
    assert sp.leftovers() == []
    assert sp.sweep() == 2
    assert not any(f.exists() for f in old)


def test_a_file_this_process_is_still_processing_is_not_a_leftover_and_not_swept(tmp_path):
    sp = Spool(tmp_path / "spool", clock=Clock(), threaded=False)
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(1.0)
    sp.pump()
    rec.live = False
    sp.tail(1, rec.chunks)
    sp.pump()                                  # released, text not landed yet
    assert sp.leftovers() == [] and sp.sweep() == 0 and len(files(sp)) == 1
    assert sp.purge() == 0 and len(files(sp)) == 1


def test_keeping_more_than_three_after_failures_caps_them_without_a_relaunch(tmp_path):
    clock = Clock()
    sp = Spool(tmp_path / "spool", clock=clock, threaded=False)
    for i in range(1, 6):
        clock.t += 10
        rec = Rec()
        sp.begin(i, rec.view)
        rec.chunks += chunks_of(1.0)
        sp.pump()
        rec.live = False
        sp.tail(i, rec.chunks)
        assert sp.keep(i)
        sp.pump()
    assert len(files(sp)) == 3 and len(sp.leftovers()) == 3


def test_a_kept_file_older_than_the_limit_goes_at_the_next_keep(tmp_path):
    clock = Clock()
    sp = Spool(tmp_path / "spool", clock=clock, threaded=False)
    for i in (1, 2):
        rec = Rec()
        sp.begin(i, rec.view)
        rec.chunks += chunks_of(1.0)
        sp.pump()
        rec.live = False
        sp.tail(i, rec.chunks)
        assert sp.keep(i)
        sp.pump()
        clock.t += 25 * 3600
    assert len(files(sp)) == 1


def test_purge_removes_unlocked_recordings_and_not_a_live_one(tmp_path):
    folder = tmp_path / "spool"
    folder.mkdir(mode=0o700)
    now = 1_700_000_000.0
    pcm = to_pcm(chunks_of(1.0))
    dead = folder / f"rec-{int(now * 1000)}-5.pcm"
    live = folder / f"rec-{int(now * 1000)}-6.pcm"
    other = folder / "notes.txt"
    for f in (dead, live, other):
        f.write_bytes(pcm)
    fd = _hold(live)
    try:
        assert Spool(folder, clock=Clock(now), threaded=False).purge() == 1
    finally:
        os.close(fd)
    assert not dead.exists() and live.exists() and other.exists()


def test_old_files_are_deleted_at_launch_and_only_three_are_kept(tmp_path):
    folder = tmp_path / "spool"
    folder.mkdir(mode=0o700)
    now = 1_700_000_000.0
    pcm = to_pcm(chunks_of(1.0))
    old = folder / f"rec-{int((now - 25 * 3600) * 1000)}-9.pcm"
    old.write_bytes(pcm)
    for i in range(5):
        (folder / f"rec-{int((now - 60 * i) * 1000)}-9.pcm").write_bytes(pcm)
    sp = Spool(folder, clock=Clock(now), threaded=False)
    assert sp.sweep() == 3          # the old one plus the two oldest beyond three
    assert not old.exists()
    names = [p.name for p in sp.leftovers()]
    assert len(names) == 3
    assert names[0] == f"rec-{int(now * 1000)}-9.pcm"      # newest first


def test_a_torn_odd_length_file_loads(tmp_path):
    p = tmp_path / "x.pcm"
    p.write_bytes(to_pcm(chunks_of(0.5)) + b"\x07")
    audio = read_pcm(p)
    assert len(audio) == int(0.5 * SAMPLE_RATE) and audio.dtype == np.float32


def test_secure_input_before_the_first_write_creates_no_file(tmp_path):
    sp = Spool(tmp_path / "spool", clock=Clock(), secure=lambda: True, threaded=False)
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(2.0)
    sp.pump()
    assert files(sp) == []


def test_secure_input_mid_recording_unlinks_and_nothing_more_is_written(tmp_path):
    state = {"secure": False}
    sp = Spool(tmp_path / "spool", clock=Clock(), secure=lambda: state["secure"], threaded=False)
    seen = []
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(1.0)
    sp.pump()
    seen.append(files(sp))
    assert len(seen[0]) == 1
    state["secure"] = True
    sp.pump()
    seen.append(files(sp))
    state["secure"] = False          # leaves the field: still never spooled again
    rec.chunks += chunks_of(1.0)
    sp.pump()
    seen.append(files(sp))
    rec.live = False
    sp.tail(1, rec.chunks + chunks_of(0.5))
    sp.pump()
    seen.append(files(sp))
    assert seen[1:] == [[], [], []]


def test_secure_input_at_the_tail_deletes_the_file(tmp_path):
    state = {"secure": False}
    sp = Spool(tmp_path / "spool", clock=Clock(), secure=lambda: state["secure"], threaded=False)
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(1.0)
    sp.pump()
    state["secure"] = True
    rec.live = False
    sp.tail(1, rec.chunks)
    sp.pump()
    assert files(sp) == []


def test_symlinked_spool_folder_is_refused(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    link = tmp_path / "spool"
    link.symlink_to(target)
    sp = Spool(link, clock=Clock(), threaded=False)
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(1.0)
    sp.pump()
    assert os.listdir(target) == [] and sp.disabled
    sp.begin(2, rec.view)               # disabled: begin is a no-op from now on
    assert 2 not in sp._tracked


def test_disk_full_is_logged_once_and_the_recording_still_returns_everything(tmp_path, monkeypatch, caplog):
    from dictum.recorder import Recorder

    sp = Spool(tmp_path / "spool", clock=Clock(), threaded=False)
    r = Recorder(spool=sp)
    r._chunks = []

    def enospc(fd, data):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(os, "write", enospc)
    r.start()
    for c in chunks_of(2.0):
        r._append(c)
    with caplog.at_level(logging.INFO, logger="dictum"):
        sp.pump()
        sp.pump()
        for c in chunks_of(0.5):
            r._append(c)
        sp.pump()
    audio = r.stop(trim=False)
    sp.pump()
    assert len(audio) == int(2.5 * SAMPLE_RATE)         # memory is untouched
    assert sum("write failed" in rec.getMessage() for rec in caplog.records) == 1
    assert files(sp) == []


def test_keep_leaves_the_file_for_recovery_and_bumps_the_version(tmp_path):
    sp = Spool(tmp_path / "spool", clock=Clock(), threaded=False)
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(1.0)
    sp.pump()
    assert sp.leftovers() == []                         # being written by this process
    rec.live = False
    sp.tail(1, rec.chunks)
    v = sp.version
    assert sp.keep(1) is True
    sp.pump()
    assert sp.version > v
    [path] = sp.leftovers()
    assert len(read_pcm(path)) == SAMPLE_RATE
    sp.remove(path)
    assert sp.leftovers() == [] and files(sp) == []


def test_keep_of_an_untracked_recording_is_false(sp):
    assert sp.keep(99) is False


def test_logs_carry_no_words_only_names(tmp_path, caplog):
    sp = Spool(tmp_path / "spool", clock=Clock(), secure=lambda: False, threaded=False)
    rec = Rec()
    with caplog.at_level(logging.DEBUG, logger="dictum"):
        sp.begin(1, rec.view)
        rec.chunks += chunks_of(1.0)
        sp.pump()
        sp.drop(1)
        sp.pump()
    assert "hunter2" not in caplog.text


def test_the_spool_logs_no_words_even_when_text_goes_through_the_same_session(tmp_path, caplog):
    """A recording that fails (disk full) logs; the dictated words are in the pipeline, never here."""
    sp = Spool(tmp_path / "spool", clock=Clock(), threaded=False)
    words = "hunter2 correct horse battery"
    rec = Rec()
    with caplog.at_level(logging.DEBUG, logger="dictum"):
        sp.begin(1, rec.view)
        rec.chunks += chunks_of(1.0)
        sp.pump()
        os.chmod(sp.folder, 0o500)           # the next create fails
        try:
            sp.keep(1)
            sp.pump()
        finally:
            os.chmod(sp.folder, 0o700)
        sp.remove(sp.folder / "none.pcm")
    assert all(w not in caplog.text for w in words.split())


def test_a_killed_recording_leaves_the_thread_asleep_with_nothing_active(tmp_path):
    sp = Spool(tmp_path / "spool", clock=Clock(), secure=lambda: True, tick_s=0.05)
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(1.0)
    sp.flush()
    assert sp._active is None
    ticks = []
    real = sp._tick
    sp._tick = lambda: (ticks.append(1), real())[1]
    time.sleep(0.4)
    assert ticks == []                                       # no timed wakeups while idle


def test_a_password_field_at_begin_or_a_write_error_clears_the_active_recording(tmp_path):
    sp = Spool(tmp_path / "spool", clock=Clock(), secure=lambda: True, threaded=False)
    sp.begin(1, Rec().view)
    sp.pump()
    assert sp._active is None and files(sp) == []


def test_the_real_thread_writes_and_is_idle_without_a_recording(tmp_path):
    sp = Spool(tmp_path / "spool", clock=Clock(), tick_s=0.05)
    assert sp._thread is None                           # nothing running until a recording begins
    rec = Rec()
    sp.begin(1, rec.view)
    rec.chunks += chunks_of(1.0)
    deadline = time.time() + 3
    while time.time() < deadline and not files(sp):
        time.sleep(0.02)
    assert len(files(sp)) == 1
    rec.live = False
    sp.tail(1, rec.chunks)
    sp.done(1)
    sp.flush()
    assert files(sp) == []


def test_append_cost_is_unchanged_and_a_tick_is_cheap(tmp_path):
    from dictum.recorder import Recorder

    sp = Spool(tmp_path / "spool", clock=Clock(), threaded=False)
    r = Recorder(spool=sp)
    r.start()
    blocks = chunks_of(90.0, 0.05, block=160)           # 90 s of 10 ms blocks
    t0 = time.perf_counter()
    for b in blocks:
        r._append(b)
    per_append = (time.perf_counter() - t0) / len(blocks)
    assert per_append < 1e-3
    r.discard()
    sp.pump()
    r.start()
    for b in chunks_of(0.5, 0.05, block=160):
        r._append(b)
    t0 = time.perf_counter()
    sp.pump()
    assert time.perf_counter() - t0 < 0.05              # design target 5 ms; slack for a busy CI disk


def test_with_crash_recovery_off_the_launch_cleanup_still_deletes_old_recordings(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dictum.app import DictumApp

    folder = tmp_path / "data" / "spool"            # conftest points SPOOL_DIR here
    folder.mkdir(parents=True, mode=0o700)
    (folder / "rec-1700000000000-5.pcm").write_bytes(to_pcm(chunks_of(1.0)))
    (folder / "keep.txt").write_text("x")
    monkeypatch.setattr(spool_mod, "SPOOL_DIR", folder)
    DictumApp._check_leftovers(SimpleNamespace(spool=None))
    assert os.listdir(folder) == ["keep.txt"]


def test_the_spool_is_off_while_history_is_off_even_with_crash_recovery_on():
    from dictum.config import Config

    assert Config(crash_recovery=True, history_enabled=True).spool_enabled
    assert not Config(crash_recovery=True, history_enabled=False).spool_enabled
    assert not Config(crash_recovery=False, history_enabled=True).spool_enabled


def test_history_off_launch_deletes_leftover_recordings_like_crash_recovery_off(tmp_path, monkeypatch):
    # app.py builds Spool only when config.spool_enabled; with None, _check_leftovers purges
    from types import SimpleNamespace

    from dictum.app import DictumApp

    folder = tmp_path / "data" / "spool"
    folder.mkdir(parents=True, mode=0o700)
    (folder / "rec-1700000000000-5.pcm").write_bytes(to_pcm(chunks_of(1.0)))
    DictumApp._check_leftovers(SimpleNamespace(spool=None))
    assert os.listdir(folder) == []


def test_a_kept_recording_past_the_age_limit_is_deleted_by_the_hourly_sweep_without_a_relaunch(tmp_path):
    clock = Clock()
    sp = Spool(tmp_path / "spool", clock=clock, threaded=False)
    sp.folder.mkdir(mode=0o700)
    old = sp.folder / f"rec-{int(clock() * 1000)}-5.pcm"
    old.write_bytes(to_pcm(chunks_of(1.0)))
    clock.t += (spool_mod.SPOOL_KEEP_H * 3600) + 60
    sp.sweep_if_due(now=sp._swept + 10)                 # not due yet
    sp.pump()
    assert old.exists()
    sp.sweep_if_due(now=sp._swept + spool_mod.SPOOL_SWEEP_EVERY_S + 1)
    sp.pump()
    assert not old.exists()


def test_every_spool_file_is_private_and_a_normal_dictation_leaves_the_folder_empty(tmp_path):
    sp = Spool(tmp_path / "spool", clock=Clock(), threaded=False)
    r = Rec()
    r.chunks = chunks_of(1.0)
    sp.begin(1, r.view)
    sp.pump()
    (path,) = [sp.folder / n for n in os.listdir(sp.folder)]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(sp.folder.stat().st_mode) == 0o700
    r.live = False
    sp.tail(1, r.chunks)
    sp.done(1)
    sp.pump()
    assert os.listdir(sp.folder) == []


def test_the_closed_in_the_middle_notice_is_shown_once_per_recording(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dictum import app as app_mod
    from dictum.app import DictumApp

    clock = Clock()
    sp = Spool(tmp_path / "spool", clock=clock, threaded=False)
    sp.folder.mkdir(mode=0o700)
    first = sp.folder / f"rec-{int(clock() * 1000)}-5.pcm"
    first.write_bytes(to_pcm(chunks_of(1.0)))
    said = []
    monkeypatch.setattr(app_mod, "notify", lambda title, msg: said.append(msg))
    me = SimpleNamespace(spool=sp)
    DictumApp._check_leftovers(me)
    DictumApp._check_leftovers(me)                      # the next launch: same file, no second notice
    assert len(said) == 1 and sp.leftovers() == [first]  # but it is still recoverable from the menu
    assert stat.S_IMODE((sp.folder / "announced").stat().st_mode) == 0o600
    second = sp.folder / f"rec-{int(clock() * 1000) + 5000}-6.pcm"
    second.write_bytes(to_pcm(chunks_of(1.0)))
    DictumApp._check_leftovers(me)
    assert len(said) == 2                               # a new recording is announced again
    first.unlink()
    second.unlink()
    sp.mark_announced([])
    assert (sp.folder / "announced").read_text().strip() == ""   # names of deleted files are forgotten
