"""What a stranger sees first in a terminal: `dictum --help` and `dictum check`."""
import inspect
import re

import pytest

from dictum import __main__ as cli
from dictum import asrhelper, doctor, micquality, permissions, recorder
from dictum.config import Config

DEVELOPER = ["transcribe", "clean", "live-check", "probe-hotkey", "paste-test", "type-demo", "edit-demo"]


def listed():
    sub = next(a for a in cli.build_parser()._actions if a.dest == "cmd")
    return sub, [(a.dest, a.help) for a in sub._choices_actions]


def test_help_lists_each_command_once_with_a_line_saying_what_it_does(capsys):
    with pytest.raises(SystemExit) as done:
        cli.build_parser().parse_args(["--help"])
    out = capsys.readouterr().out
    sub, commands = listed()
    names = [name for name, _help in commands]
    assert done.value.code == 0 and "SUPPRESS" not in out
    assert names == [c for c in sub.choices if c not in cli.WINDOW_COMMANDS]      # all but the window's
    assert all(help_ and len(help_) <= 110 for _name, help_ in commands)
    assert re.findall(r"^    (\S+)\s{2,}\S", out, re.MULTILINE) == names         # in this order
    # everyday commands, then the two that measure, then the developer tools
    assert names[:2] == ["run", "check"] and names[-len(DEVELOPER):] == DEVELOPER
    assert names.index("bench") == len(names) - len(DEVELOPER) - 1
    assert all(dict(commands)[name].startswith("developer") for name in DEVELOPER)
    assert not any(dict(commands)[name].startswith("developer") for name in names[:-len(DEVELOPER)])


def test_the_window_commands_still_run_and_every_listed_command_has_a_branch():
    sub, commands = listed()
    assert set(cli.WINDOW_COMMANDS) <= set(sub.choices)
    body = inspect.getsource(cli.main)
    for name in sub.choices:
        assert f'cmd == "{name}"' in body or name == "run", name


def test_dictum_check_reads_in_sections_with_one_label_column(monkeypatch, capsys):
    Config(stt_backend="parakeet-ane").save()
    monkeypatch.setattr(permissions, "accessibility_trusted", lambda prompt=False: True)
    monkeypatch.setattr(permissions, "input_monitoring_granted", lambda: False)
    monkeypatch.setattr(permissions, "microphone_ok", lambda: (True, ""))
    monkeypatch.setattr(permissions, "microphone_status", lambda: "granted")
    monkeypatch.setattr(permissions, "globe_key_setting",
                        lambda: permissions.GlobeState(2, "Show Emoji & Symbols", True))
    monkeypatch.setattr(doctor, "ollama_models", lambda url, timeout=1.0: ["gemma4:e4b-mlx"])
    monkeypatch.setattr(doctor, "claude_cli", lambda: None)
    monkeypatch.setattr(asrhelper, "find_helper", lambda configured="": None)
    monkeypatch.setattr(recorder, "pick_input_device", lambda pref="auto": 1)
    monkeypatch.setattr("sounddevice.query_devices",
                        lambda *a, **k: {"name": "MacBook Pro Microphone", "default_samplerate": 48000.0})
    monkeypatch.setattr(micquality, "input_volume", lambda: 70)
    monkeypatch.setattr(micquality, "input_kind", lambda *a, **k: "built-in")

    assert permissions.check_all(hotkey="fn") is False          # input monitoring is missing
    doctor.report()
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert [ln for ln in lines if ln in ("Permissions", "Cleanup", "Speech", "Microphone")] == [
        "Permissions", "Cleanup", "Speech", "Microphone"]
    labelled = [ln for ln in lines if " : " in ln and not ln.startswith(("→", " "))]
    assert len(labelled) >= 11 and {ln.index(" : ") for ln in labelled} == {doctor.LABEL_W}
    permissions_part = out.split("\nCleanup\n")[0]
    # the globe key sits with the permissions; what to do about both comes after all the lines
    assert (permissions_part.index("globe key") < permissions_part.index("python binary")
            < permissions_part.index("→ System Settings → Privacy & Security → Input Monitoring")
            < permissions_part.index("→ System Settings → Keyboard"))
    assert "the app that runs dictum" in permissions_part and "the same app" not in permissions_part
    assert sum(ln.startswith("microphone ") for ln in lines) == 1     # one meaning per label


@pytest.mark.parametrize("argv", [["run"], ["teach", "Kubernetes"], ["app-set", "a", "b"], ["update", "--check"], ["--help"]])
def test_commands_other_than_bench_never_import_the_bench_module(argv):
    """`dictum run` must not break, and teach / app-set / update must not slow down, on bench."""
    import subprocess
    import sys
    code = ("import sys; from dictum import __main__ as m; m.build_parser(%r)\n"
            "sys.exit(1 if 'dictum.bench' in sys.modules else 0)" % (argv,))
    import os
    env = dict(os.environ)
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0


def test_meetings_cli_lists_and_shows_a_fabricated_meeting(capsys):
    from dictum import meetings as mtg

    store = mtg.Meetings()
    mid = store.start()
    store.append_transcript(mid, [mtg.TranscriptRecord(0.0, 1.0, None, "hello there")])
    store.stop(mid)
    cli._meetings(cli.build_parser().parse_args(["meetings", "list"]))
    listed = capsys.readouterr().out
    assert mid in listed and "1 lines" in listed and "hello" not in listed
    cli._meetings(cli.build_parser().parse_args(["meetings", "show", mid]))
    assert "hello there" in capsys.readouterr().out
    cli._meetings(cli.build_parser().parse_args(["meetings", "rm", mid, "--yes"]))
    assert capsys.readouterr().out.strip() == "deleted" and store.list() == []
    cli._meetings(cli.build_parser().parse_args(["meetings", "rm", mid, "--yes"]))
    assert capsys.readouterr().out.strip() == "no such meeting"


def test_bench_still_gets_its_arguments():
    args = cli.build_parser(["bench"]).parse_args(["bench", "--e2e"])
    assert args.cmd == "bench" and args.e2e


@pytest.mark.parametrize("argv", [["transcribe", "x.wav"], ["warmup"], ["live-check", "x.wav"]])
def test_transcribe_warmup_and_live_check_pass_the_configured_helper_and_locale(monkeypatch, argv):
    from dictum import transcriber

    seen = {}

    def fake(backend, model, quantize_bits=8, **kw):
        seen.update(kw)
        raise SystemExit(0)

    monkeypatch.setattr(transcriber, "make_transcriber", fake)
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: Config(
        stt_backend="apple", stt_ane_helper="/x/dictum-asr", stt_locale="fr-FR")))
    monkeypatch.setattr("sys.argv", ["dictum", *argv])
    with pytest.raises(SystemExit):
        cli.main()
    assert seen.get("helper") == "/x/dictum-asr" and seen.get("locale") == "fr-FR"
