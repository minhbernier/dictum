"""Release hardening: local means local, terminals get no line breaks or control keys from any
source, text meant for a password field never stays on the clipboard, `dictum teach` keeps the
dictionary's format, and a missing Claude add-on is reported."""
import http.server
import threading

import numpy as np
import pytest

import dictum.pipeline as pipeline_mod
from dictum import doctor, normalize
from dictum.cleaner import Cleaner
from dictum.config import Config
from dictum.learn import Dictionary
from dictum.pipeline import CommandJob, Job, Pipeline
from dictum.state import AppState


def test_the_local_model_is_reached_directly_even_with_a_proxy_set(monkeypatch):
    class Tags(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"models": [{"name": "gemma4:e4b-mlx"}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Tags)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
            monkeypatch.setenv(name, "http://127.0.0.1:9")      # a proxy that would see the text
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        url = f"http://127.0.0.1:{server.server_port}"
        assert doctor.ollama_models(url) == ["gemma4:e4b-mlx"]
    finally:
        server.shutdown()


@pytest.mark.parametrize("app", sorted(normalize.TERMINALS))
def test_a_terminal_never_gets_a_line_break_from_the_model(app):
    assert normalize.format_commands("git status\nrm -rf build", app) == "git status rm -rf build"
    assert "\n" not in normalize.format_commands("one new line two\r\nthree", app)


def test_other_apps_keep_line_breaks():
    assert normalize.format_commands("Dear Sam,\nthanks", "Mail") == "Dear Sam,\nthanks"


@pytest.mark.parametrize("app", sorted(normalize.TERMINALS))
def test_a_terminal_never_gets_a_control_key_from_anyone(app):
    # Esc can end a bracketed paste early, Ctrl-O runs the line in zsh, a line break anywhere
    assert normalize.terminal_safe("ls\x1b[201~\nrm -rf build", app) == "ls [201~ rm -rf build"
    assert normalize.terminal_safe("cd src\x0f", app) == "cd src"
    assert normalize.terminal_safe("a\tb", app) == "a\tb"             # Tab only completes
    assert normalize.terminal_safe("\r\n", app) == ""
    assert normalize.terminal_safe("Dear Sam,\nthanks", "Mail") == "Dear Sam,\nthanks"


def dictation(monkeypatch, tmp_path, app, said="hello there", clean_hook=None):
    state = AppState()
    state.ready = True
    state.bump_generation()
    cfg = Config(dictionary_path=str(tmp_path / "dictionary.txt"), skip_model_max_words=0)

    class Transcriber:
        def transcribe(self, audio, sample_rate=16000):
            return said

    class Cleaner_:
        last_tier = "local"

        def clean(self, text, app_name="unknown", **kw):
            if clean_hook:
                clean_hook(kw)
            return text

    p = Pipeline(Transcriber(), Cleaner_(), state, cfg)
    p._rules = lambda text, found: text
    out = {"pasted": [], "copied": [], "expiring": []}
    inj = pipeline_mod.injector
    monkeypatch.setattr(inj, "inject_checked",
                    lambda text, **kw: out["pasted"].append(text) or inj.PasteResult())
    monkeypatch.setattr(inj, "copy_only", out["copied"].append)
    monkeypatch.setattr(inj, "copy_with_expiry", lambda text, *a: out["expiring"].append(text))
    monkeypatch.setattr(inj, "notify", lambda *a: None)
    monkeypatch.setattr(inj, "frontmost_app", lambda: app)
    monkeypatch.setattr(inj, "secure_input_active", lambda: False)
    job = Job(audio=np.ones(16000, dtype=np.float32), app_name=app, gen=state.generation())
    return p, job, out


def test_a_snippet_with_a_line_break_is_pasted_on_one_line_in_a_terminal(monkeypatch, tmp_path):
    p, job, out = dictation(monkeypatch, tmp_path, "Terminal")
    p._rules = lambda text, found: "cd site\nmake deploy"          # the user's own snippet
    p._process(job)
    assert out["pasted"] == ["cd site make deploy"]
    p, job, out = dictation(monkeypatch, tmp_path, "Notes")
    p._rules = lambda text, found: "cd site\nmake deploy"
    p._process(job)
    assert out["pasted"] == ["cd site\nmake deploy"]               # other apps keep it


def test_a_voice_rewrite_in_a_terminal_comes_back_on_one_line(monkeypatch, tmp_path):
    p, _, out = dictation(monkeypatch, tmp_path, "Terminal")
    p.cleaner.transform = lambda selected, request: "git add -A\ngit push"
    monkeypatch.setattr(pipeline_mod.injector, "field_state", lambda: ("", "", "git add ."))
    job = CommandJob(audio=np.ones(16000, dtype=np.float32), app_name="Terminal",
                     gen=p.state.generation())
    p._finish_rewrite(job, "push it too", 0.0)
    assert out["pasted"] == ["git add -A git push"]


def test_text_meant_for_a_password_field_never_stays_on_the_clipboard(monkeypatch, tmp_path):
    now = {"secure": True, "front": "Safari"}

    def switched_app_meanwhile(kw):
        assert kw.get("private")                  # it was a password field when cleaned
        now.update(secure=False, front="Messages")

    p, job, out = dictation(monkeypatch, tmp_path, "Safari", clean_hook=switched_app_meanwhile)
    monkeypatch.setattr(pipeline_mod.injector, "secure_input_active", lambda: now["secure"])
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: now["front"])
    p._process(job)
    assert out["expiring"] and out["copied"] == [] and out["pasted"] == []
    p, job, out = dictation(monkeypatch, tmp_path, "Safari")        # an ordinary field: kept
    monkeypatch.setattr(pipeline_mod.injector, "frontmost_app", lambda: "Messages")
    p._process(job)
    assert out["copied"] and out["expiring"] == []


@pytest.mark.parametrize("term, heard", [
    ("evil\nline", []),
    ("a = b", []),
    ("# comment", []),
    ("", ["x"]),
    ("ok", ["one, two"]),
    ("ok", ["x = y"]),
    ("ok", ["tab\there"]),
    ("x" * 81, []),
])
def test_teach_refuses_what_would_break_the_dictionary(tmp_path, term, heard):
    d = Dictionary(tmp_path / "dictionary.txt")
    with pytest.raises(ValueError):
        d.teach(term, heard)
    assert not (tmp_path / "dictionary.txt").exists()


def test_teach_still_takes_ordinary_terms(tmp_path):
    d = Dictionary(tmp_path / "dictionary.txt")
    assert d.teach("Kubernetes", [" cooper netties ", ""]) == "Kubernetes = cooper netties"


def test_api_backend_without_the_addon_is_not_available(monkeypatch):
    import dictum.cleaner as cleaner_mod
    monkeypatch.setattr(Config, "api_key", staticmethod(lambda: "sk-test"))
    monkeypatch.setattr(cleaner_mod, "claude_extra_installed", lambda module="claude_agent_sdk": False)
    assert not Cleaner(Config(cleanup_backend="api")).available()
    monkeypatch.setattr(cleaner_mod, "claude_extra_installed", lambda module="claude_agent_sdk": True)
    assert Cleaner(Config(cleanup_backend="api")).available()


def test_paste_last_sanitises_terminal_text_and_honours_app_rules(monkeypatch):
    import threading
    from types import SimpleNamespace
    from dictum import app as app_mod

    calls = []
    done = threading.Event()

    def fake_inject(text, **kw):
        calls.append((text, kw))
        done.set()

    monkeypatch.setattr(app_mod, "inject", fake_inject)

    # 1. Terminal strips newlines/control chars
    monkeypatch.setattr(app_mod, "frontmost_app", lambda: "Terminal")
    stub = SimpleNamespace(
        config=Config(),
        _last_entry=lambda: SimpleNamespace(final="echo hi\nrm -rf /", raw="echo hi"),
    )
    app_mod.DictumApp.paste_last(stub, None)
    assert done.wait(2)
    assert "\n" not in calls[-1][0] and calls[-1][1]["blocked"] is False

    # 2. [apps] block and method are honoured
    done.clear()
    monkeypatch.setattr(app_mod, "frontmost_app", lambda: "1Password")
    stub.config = Config(apps={"1Password": {"block": True, "method": "type"}})
    app_mod.DictumApp.paste_last(stub, None)
    assert done.wait(2)
    assert calls[-1][1]["blocked"] is True and calls[-1][1]["method"] == "type"
