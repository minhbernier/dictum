"""Adversarial cases: no real keys, microphones, models, or user files."""
import queue
import threading

import numpy as np
import pytest
import Quartz

from dictum import config, injector, recorder
from dictum.hotkey import HotkeyListener
from dictum.live import LiveSession
from dictum.polish import Edit
from dictum.typer import DELETE_KEYCODE, LEFT_KEYCODE, Typer
from dictum.enterhold import EnterHold
from dictum.history import History
from test_polish_pipeline import command_setup, enter_session, make


@pytest.mark.parametrize('value', ['Mic "USB"', r'Mic\external', 'a\nb', '漢字 🎤'])
def test_config_strings_round_trip(tmp_path, monkeypatch, value):
    monkeypatch.setattr(config, 'CONFIG_DIR', tmp_path)
    monkeypatch.setattr(config, 'CONFIG_PATH', tmp_path / 'config.toml')
    cfg = config.Config(input_device=value, dictionary_path=value)
    cfg.save()
    loaded = config.Config.load()
    assert loaded.input_device == value
    assert loaded.dictionary_path == value


def test_old_audio_callback_cannot_contaminate_next_recording(monkeypatch, request):
    callbacks = []
    class Stream:
        def __init__(self, **kw):
            callbacks.append(kw['callback'])
        def start(self):
            pass
        def stop(self):
            pass
        def close(self):
            pass
    monkeypatch.setattr(recorder, 'pick_input_device', lambda _: None)
    monkeypatch.setattr(recorder.sd, 'InputStream', Stream)
    r = recorder.Recorder()
    r.open()
    request.addfinalizer(r.close)     # its watchdog must not outlive the fake stream
    r.start()
    copying, resume = threading.Event(), threading.Event()
    class Samples:
        def __getitem__(self, _):
            return self
        def copy(self):
            copying.set()
            assert resume.wait(2), 'test barrier timed out'
            return np.ones(16, dtype=np.float32)
    thread = threading.Thread(target=callbacks[0], args=(Samples(), 16, None, None))
    thread.start()
    try:
        assert copying.wait(2)
        r.discard()
        r.start()
    finally:
        resume.set()
        thread.join(2)
    assert not thread.is_alive()
    assert r.available(r.rec_id) == 0, 'previous recording leaked into the next one'


def test_polish_click_during_short_caret_walk_never_deletes():
    posted, touched, results = [], [False], []
    class Poster:
        def post_key(self, code):
            posted.append(code)
            if code == LEFT_KEYCODE:
                touched[0] = True
        def post(self, text):
            posted.append(text)
    s = LiveSession(1, 1, 0, 'App')
    s.screen = s.planned = 'bad rest'
    t = Typer(Poster(), sleep=lambda _: None, secure_check=lambda: False,
              front_app=lambda: 'App')
    t._replace(s, [Edit(0, 3, 'good')], 0, 'bad', len(s.screen), False,
               lambda: 'mouse' if touched[0] else None, results.append)
    assert DELETE_KEYCODE not in posted, 'deleted after user moved the caret'
    assert s.screen == 'bad rest'


def test_live_typing_stops_when_focus_changes_inside_a_word():
    posted, front = [], ['App']
    class Poster:
        def post(self, text):
            posted.append(text)
            front[0] = 'Other'
    s = LiveSession(1, 1, 0, 'App')
    t = Typer(Poster(), sleep=lambda _: None, secure_check=lambda: False,
              front_app=lambda: front[0])
    t.feed(s, 'passwordlikeunbrokentext')
    t._type_chunk(s, t._q.get_nowait()[2])
    assert posted == ['p'], 'continued typing into another app until a word boundary'
    assert s.diverted == 'focus'
    assert t._backlog() == 0


@pytest.mark.parametrize('operation', ['paste', 'type'])
def test_nonlive_injection_does_not_look_like_user_input(monkeypatch, operation):
    posted = []
    monkeypatch.setattr(Quartz, 'CGEventPost', lambda tap, event: posted.append(event))
    monkeypatch.setattr(injector.time, 'sleep', lambda _: None)
    if operation == 'paste':
        injector._post_cmd_v()
    else:
        injector._type_text('hello 👋')
    listener = HotkeyListener(queue.Queue())
    listener._down = True
    for event in posted:
        listener._callback(None, Quartz.CGEventGetType(event), event, None)
    assert posted
    assert listener.last_user_input == 0
    assert listener.events_q.empty(), 'our synthetic text was treated as an fn combo'


@pytest.mark.parametrize('changed', ['focus', 'generation', 'input', 'secure'])
def test_rewrite_checks_ownership_before_reading_selection(monkeypatch, changed):
    p, job, calls = command_setup(monkeypatch)
    read, transformed = [], []
    p._selected_text = lambda app: (read.append(app), 'private unrelated selection')[1]
    p.cleaner.transform = lambda *args: transformed.append(args)
    monkeypatch.setattr(injector, 'secure_input_active', lambda: changed == 'secure')
    if changed == 'focus':
        monkeypatch.setattr(injector, 'frontmost_app', lambda: 'Other')
    elif changed == 'generation':
        p.state.bump_generation()
    elif changed == 'input':
        p.user_input_at = lambda: job.released_at + 1
    p._finish_rewrite(job, 'make shorter', 0)
    assert not read, 'read selection after the original target was no longer valid'
    assert not transformed
    assert not calls['pasted']


@pytest.mark.parametrize('changed', ['focus', 'input', 'secure', 'generation', 'cancel'])
@pytest.mark.parametrize('late', [False, True])
def test_held_return_rechecks_target_when_the_key_is_posted(monkeypatch, changed, late):
    p, s, _ = make('corrected text', monkeypatch)
    posted = []
    class Poster:
        def post_key(self, code):
            posted.append(code)
    t = Typer(Poster())
    p.typer = t
    hold = p.enter_hold = EnterHold(t.post_key_queued, cap_s=60)
    monkeypatch.setattr(injector, 'secure_input_active', lambda: False)
    p.on_release(s)
    assert hold.swallow(36)
    try:
        if late:
            hold.finish(s.gen)
        if changed == 'focus':
            monkeypatch.setattr(injector, 'frontmost_app', lambda: 'Other')
        elif changed == 'secure':
            monkeypatch.setattr(injector, 'secure_input_active', lambda: True)
        elif changed == 'input':
            p.user_input_at = lambda: 100
        elif changed == 'generation':
            p.state.bump_generation()
        else:
            s.cancel()
        hold.finish(s.gen)
        get = t._q.get
        t._q.get = lambda: get(block=False)
        with pytest.raises(queue.Empty):
            t._run()
        assert posted == [], 'held Return submitted into a changed target'
    finally:
        hold.finish()


@pytest.mark.parametrize('mode', ['live', 'paste'])
def test_spoken_return_checks_focus_after_waiting_in_queue(monkeypatch, mode):
    from dictum.pipeline import Job
    p, s, fake, _ = enter_session(None, monkeypatch)
    posted = []
    class Poster:
        def post_key(self, code):
            posted.append(code)
    t = Typer(Poster())
    fake.post_key_queued = t.post_key_queued
    monkeypatch.setattr(injector, 'secure_input_active', lambda: False)
    if mode == 'live':
        p._press_enter(s)
    else:
        p.transcriber = type('STT', (), {'transcribe': lambda self, a: 'Hello, press enter'})()
        monkeypatch.setattr(injector, 'inject_checked', lambda *a, **kw: injector.PasteResult())
        p._process(Job(np.ones(16000, dtype=np.float32), 'Code', p.state.generation()))
    assert not t._q.empty()
    monkeypatch.setattr(injector, 'frontmost_app', lambda: 'Other')
    get = t._q.get
    t._q.get = lambda: get(block=False)
    with pytest.raises(queue.Empty):
        t._run()
    assert posted == []


def test_history_same_millisecond_preserves_both_recordings(tmp_path):
    h = History(tmp_path, clock=lambda: 1000.0)
    a, b = np.full(16, .25, dtype=np.float32), np.full(16, -.5, dtype=np.float32)
    h.add('App', 'one', 'one', a)
    h.add('App', 'two', 'two', b)
    second, first = h.recent()
    assert first.audio != second.audio
    np.testing.assert_allclose(h.load_audio(first), a, atol=1e-4)
    np.testing.assert_allclose(h.load_audio(second), b, atol=1e-4)


def test_history_bad_utf8_line_does_not_hide_valid_entries(tmp_path):
    h = History(tmp_path)
    h.add('App', 'good', 'good')
    with (tmp_path / 'history.jsonl').open('ab') as f:
        f.write(b'{"raw": "\xff"}\n')
    assert [e.raw for e in h.recent()] == ['good']


def test_config_interrupted_write_preserves_previous_file(tmp_path, monkeypatch):
    import io
    monkeypatch.setattr(config, 'CONFIG_DIR', tmp_path)
    path = tmp_path / 'config.toml'
    monkeypatch.setattr(config, 'CONFIG_PATH', path)
    config.Config().save()
    before = path.read_bytes()
    real_open = io.open
    class InterruptedFile:
        def __init__(self, f):
            self.f = f
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.f.close()
        def write(self, text):
            self.f.write(text[:10])
            self.f.flush()
            raise OSError('simulated disk-full write')
    def interrupt(file, mode='r', *args, **kwargs):
        f = real_open(file, mode, *args, **kwargs)
        return InterruptedFile(f) if 'w' in mode else f
    monkeypatch.setattr(io, 'open', interrupt)
    with pytest.raises(OSError):
        config.Config(overlay=False).save()
    assert path.read_bytes() == before


@pytest.mark.parametrize('reason', ['done', 'cap'])
def test_held_return_still_sends_once_to_unchanged_target(monkeypatch, reason):
    p, s, _ = make('corrected text', monkeypatch)
    posted = []
    class Poster:
        def post_key(self, code):
            posted.append(code)
    t = p.typer = Typer(Poster())
    hold = p.enter_hold = EnterHold(t.post_key_queued, cap_s=60)
    monkeypatch.setattr(injector, 'secure_input_active', lambda: False)
    p.on_release(s)
    assert hold.swallow(36)
    hold.finish(s.gen, reason=reason)
    hold.finish(s.gen)
    get = t._q.get
    t._q.get = lambda: get(block=False)
    with pytest.raises(queue.Empty):
        t._run()
    assert posted == [36]
