"""Retry Last Recording and Recover Last Recording finish their text as a dictation does:
the [format] rules, a spoken "press enter" cut off (never pressed), snippets."""
import numpy as np
import pytest

from dictum.config import Config
from dictum.pipeline import RecoverJob, RetryJob
from test_spool_pipeline import Tr, make, spooled

SAID = "email john at gmail dot com for twenty dollars at three p m press enter"
FINISHED = "email john@gmail.com for $20 at 3 p.m."


def _on(p):
    p.config = Config(format_symbols=True, format_times=True, format_technical=True)
    p.snippets.get = lambda: {}


def _retry(p, text=SAID):
    p.transcriber = Tr(text)
    p._handle(RetryJob(audio=np.zeros(8, dtype=np.float32)))


@pytest.mark.parametrize("level", ["full", "light", "raw"])
def test_retry_finishes_like_a_dictation_at_every_level(monkeypatch, level):
    p, out = make(monkeypatch)
    _on(p)
    p.config.cleanup_level = level
    p.cleaner.polish = lambda text, **k: text            # a model that echoes its input
    _retry(p)
    assert out["copied"] == [FINISHED]


def test_retry_with_the_cleanup_off_still_applies_the_rules(monkeypatch):
    p, out = make(monkeypatch)
    _on(p)
    p.config.cleanup_enabled = False
    p.cleaner.polish = lambda text, **k: None
    _retry(p)
    assert out["copied"] == [FINISHED]


def test_retry_expands_snippets_and_cuts_the_spoken_enter_with_default_settings(monkeypatch):
    p, out = make(monkeypatch)
    p.snippets.get = lambda: {"my sig": "Best regards, Sam"}
    p.config.cleanup_level = "raw"
    _retry(p, "Send the report to the team. New paragraph. Thanks, my sig. Press enter.")
    assert out["copied"] == ["Send the report to the team.\n\nThanks, Best regards, Sam."]


def test_retry_of_only_fillers_leaves_the_clipboard_alone(monkeypatch):
    p, out = make(monkeypatch)
    p.config.cleanup_level = "raw"
    _retry(p, "Um.")
    assert out["copied"] == [] and any("only filler" in n for n in out["notes"])


def test_recover_finishes_like_a_dictation_and_saves_the_finished_text(monkeypatch, tmp_path):
    p, out = make(monkeypatch, text=SAID)
    _on(p)
    p.spool, path = spooled(tmp_path)
    kept = []
    p.history = type("H", (), {"add": lambda self, app, raw, final, audio: kept.append(final)})()
    p._handle(RecoverJob(str(path)))
    assert out["copied"] == [FINISHED] and kept == [FINISHED]


def test_recover_with_default_settings_expands_snippets_and_cuts_the_enter(monkeypatch, tmp_path):
    p, out = make(monkeypatch, text="Send the report to the team. New paragraph. Thanks, my sig. Press enter.")
    p.snippets.get = lambda: {"my sig": "Best regards, Sam"}
    p.spool, path = spooled(tmp_path)
    p._handle(RecoverJob(str(path)))
    assert out["copied"] == ["Send the report to the team.\n\nThanks, Best regards, Sam."]


def test_neither_path_ever_presses_return(monkeypatch, tmp_path):
    p, out = make(monkeypatch, text=SAID)
    p.typer = type("T", (), {"post_key_queued": lambda *a, **k: pytest.fail("pressed a key")})()
    p.cleaner.polish = lambda text, **k: text
    p.spool, path = spooled(tmp_path)
    p._handle(RecoverJob(str(path)))
    _retry(p)
    assert len(out["copied"]) == 2 and all("enter" not in c for c in out["copied"])
