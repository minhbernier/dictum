"""One place decides how much a dictation is cleaned (control.resolve). Shift held with the key
(commands' raw mode, the "heard" level) wins over an [apps] entry, the AI-apps preset and
[cleanup] level (control), and the [format] rules (formatting) run only where cleanup runs.
These pin how the three groups fit together."""
import logging

from dictum import control, menutext, spoken
from dictum.config import Config
from test_pipeline import FakeCleaner, make_pipeline, paste_run

EVERY_RULE = {f"format_{n}": True for n in spoken.RULE_NAMES}


class NoModel(FakeCleaner):
    def clean(self, *a, **k):
        raise AssertionError("no cleanup model may be asked")

    polish = transform = clean


def dictate(monkeypatch, config, said, app="Notes", shift=False):
    """One paste-mode dictation; shift=True is Shift held with the key (Pipeline.submit reads
    AppState.raw on the controller thread)."""
    p, tr = make_pipeline()
    p.config = config
    tr.text = said
    p.cleaner = NoModel()
    p.state.raw = shift
    return paste_run(monkeypatch, p, raw_app=app)


def test_shift_wins_over_every_configured_level_and_only_an_apps_entry_is_read():
    asked = []
    configs = (Config(), Config(cleanup_level="raw"), Config(cleanup_level="light"))
    for cfg in configs:
        rule = control.resolve("Notes", None, cfg, bundle_of=lambda n: asked.append(n) or "", heard=True)
        assert rule == control.AppRule(None, control.HEARD)
    assert asked == []          # nothing configured to read: no lookup at all
    # With [apps] entries the block and the method are read even under Shift: they say where the
    # text may go, and "as heard" must not type into an app the user blocked. The level stays HEARD.
    rule = control.resolve("Notes", None, Config(apps={"Notes": {"level": "full", "style": "formal",
                                                               "block": True}}),
                           bundle_of=lambda n: "", heard=True)
    assert rule.level == control.HEARD and rule.block
    assert control.resolve("Notes", None, Config(cleanup_level="raw")).level == "raw"    # without Shift


def test_heard_is_never_a_config_value(caplog):
    with caplog.at_level(logging.WARNING, logger="dictum"):
        assert control.clean_level("heard", "cleanup.level") == "full"
    assert control.HEARD not in control.LEVELS and control.HEARD not in menutext.LEVEL_TITLES
    assert control.NO_MODEL == {"raw", control.HEARD}


def test_shift_at_the_raw_level_still_pastes_exactly_as_heard(monkeypatch):
    # the raw level removes fillers and runs spoken commands; Shift keeps every word
    said = "Um, first line. New line. Second line."
    assert dictate(monkeypatch, Config(cleanup_level="raw"), said) == ["First line.\nSecond line."]
    assert dictate(monkeypatch, Config(cleanup_level="raw"), said, shift=True) == [said]


def test_a_shift_dictation_of_only_fillers_is_pasted_not_dropped(monkeypatch):
    # drop_empty belongs to cleanup: without Shift "Um." is dropped, with it what was heard lands
    assert dictate(monkeypatch, Config(cleanup_level="raw"), "Um.") == []
    assert dictate(monkeypatch, Config(), "Um.", shift=True) == ["Um."]


def test_no_formatting_rule_touches_a_shift_dictation(monkeypatch):
    said = "send twenty dollars at three p m to john at gmail dot com"
    assert dictate(monkeypatch, Config(**EVERY_RULE), said, app="Code", shift=True) == [said]


def test_the_raw_level_runs_the_formatting_rules_and_asks_no_model(monkeypatch):
    # raw = rules only; the [format] rules are rules: before the model's place and after it
    out = dictate(monkeypatch, Config(cleanup_level="raw", format_symbols=True, format_technical=True),
                  "um send twenty dollars and open main dot py", app="Code")
    assert out == ["send $20 and open main.py"]


def test_formatting_runs_the_same_with_and_without_a_level_change(monkeypatch):
    class Echo(FakeCleaner):
        def clean(self, text, app_name="unknown", **kw):
            return text

    for level in ("full", "light"):
        p, tr = make_pipeline()
        p.config = Config(cleanup_level=level, format_times=True)
        tr.text = "meet at three p m tomorrow please"
        p.cleaner = Echo()
        assert paste_run(monkeypatch, p) == ["meet at 3 p.m. tomorrow please"]


def test_a_live_fix_asks_no_model_once_shift_is_down(monkeypatch):
    from test_polish_pipeline import make
    p, s, typer = make("A model's rewrite of the whole sentence.", monkeypatch)
    asked = []
    p.cleaner.polish = lambda *a, **k: asked.append(a) or "A model's rewrite of the whole sentence."
    s.raw = True                       # Shift pressed after this sentence fix was queued
    p._polish(s, final=True)
    assert asked == [] and typer.replaced == []
    s.raw = False
    p._polish(s, final=True)
    assert asked                       # the same session without Shift is fixed as before


def test_one_check_decides_whether_a_model_may_be_asked():
    assert [control.asks_model(level) for level in (*control.LEVELS, control.HEARD)] == [True, True, False, False]


def test_the_raw_level_always_spells_the_dictionary_and_as_heard_only_when_kept(monkeypatch):
    # Deliberate, and said so in the config file: raw_keeps_dictionary is about dictations pasted
    # as heard; the raw level is all the rules, and the dictionary is one of them.
    Config().dictionary_file().parent.mkdir(parents=True, exist_ok=True)
    Config().dictionary_file().write_text("Kestrolon = kestrolone\n")     # one made-up word: an exact swap
    said = "um ask kestrolone"
    for keeps in (True, False):
        cfg = Config(cleanup_level="raw", raw_keeps_dictionary=keeps)
        assert dictate(monkeypatch, cfg, said) == ["ask Kestrolon"]
        assert dictate(monkeypatch, cfg, said, shift=True) == ["um ask Kestrolon" if keeps else said]
    from dictum import config as config_mod
    assert 'The "raw" level always uses the dictionary' in config_mod._TEMPLATE
