"""scripts/install.sh run for real under /bin/bash (3.2), with every outside program replaced by a
stub on PATH that logs its calls. Nothing here touches the real home folder, network or Ollama."""
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/install.sh'
REAL_GIT = '/usr/bin/git'


def _exe(path: Path, body: str) -> None:
    path.write_text('#!/bin/bash\n' + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


BUILD_APP = '''#!/bin/bash
echo "build-app $*" >> "$STUB_LOG"
[ -z "$STUB_BUILD_FAIL" ] || { echo "error: value of type 'NSApplication' has no member 'activate'" >&2; exit 1; }
mkdir -p "$HOME/Applications/Dictum.app/Contents/MacOS"
cat > "$HOME/Applications/Dictum.app/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict><key>DictumRepo</key><string>$(pwd)</string></dict></plist>
PL
'''


@pytest.fixture
def world(tmp_path):
    """A bare 'origin', a stub PATH, a fake HOME. Returns a runner."""
    origin = tmp_path / 'origin.git'
    seed = tmp_path / 'seed'
    subprocess.run([REAL_GIT, 'init', '-q', '--bare', '-b', 'main', str(origin)], check=True)
    subprocess.run([REAL_GIT, 'clone', '-q', str(origin), str(seed)], check=True, capture_output=True)
    (seed / 'scripts').mkdir()
    (seed / 'macapp').mkdir()
    (seed / 'macapp/Dictum.swift').write_text('// v1\n')
    (seed / 'pyproject.toml').write_text('[project]\nname = "dictum"\n')
    (seed / 'scripts/build-app.sh').write_text(BUILD_APP)
    (seed / 'scripts/build-app.sh').chmod(0o755)
    for cmd in (['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'one'], ['push', '-q', 'origin', 'HEAD:main']):
        subprocess.run([REAL_GIT, '-C', str(seed), *cmd], check=True, capture_output=True)
    stubs = tmp_path / 'stubs'
    stubs.mkdir()
    home = tmp_path / 'home'
    home.mkdir()
    log = tmp_path / 'calls.log'
    log.write_text('')
    _exe(stubs / 'git', f'echo "git $*" >> "$STUB_LOG"\nexec {REAL_GIT} "$@"\n')
    # With STUB_CLT_MARKER set, the Command Line Tools are missing until `xcode-select --install`
    # has run (it creates the marker), as on a clean Mac.
    _exe(stubs / 'xcode-select',
         'echo "xcode-select $*" >> "$STUB_LOG"\n'
         '[ -n "$STUB_CLT_MARKER" ] || exit 0\n'
         '[ "$1" = --install ] && { touch "$STUB_CLT_MARKER"; exit 0; }\n'
         '[ -e "$STUB_CLT_MARKER" ]\n')
    _exe(stubs / 'swiftc', '[ -z "$STUB_SWIFTC_BROKEN" ] || exit 1\n'
                           'echo "$STUB_SWIFT"\nexit 0\n')
    _exe(stubs / 'uname', 'case "$1" in -s) echo Darwin;; -m) echo "${STUB_ARCH:-arm64}";; esac\n')
    _exe(stubs / 'sw_vers', 'echo "${STUB_MACOS:-15.1}"\n')
    _exe(stubs / 'id', 'echo "${STUB_UID:-501}"\n')
    _exe(stubs / 'sysctl', '[ "$*" = "-in hw.optional.arm64" ] && { [ -n "$STUB_ARM64_UNDER_ROSETTA" ] && echo 1; exit 0; }\n'
                           '[ "$*" = "-n hw.memsize" ] && [ -n "$STUB_MEM_GB" ] && echo $((STUB_MEM_GB * 1073741824)) || exit 1\n')
    _exe(stubs / 'sudo', 'echo "sudo $*" >> "$STUB_LOG"\nexit 1\n')
    _exe(stubs / 'open', 'echo "open $*" >> "$STUB_LOG"\n')
    _exe(stubs / 'pgrep', 'exit 1\n')
    _exe(stubs / 'sleep', 'exit 0\n')
    _exe(stubs / 'curl',
         'case "$*" in\n'
         '  *api/version*) [ -n "$STUB_OLLAMA_VERSION" ] && echo "{\\"version\\":\\"$STUB_OLLAMA_VERSION\\"}" || exit 22;;\n'
         '  *api/tags*) echo "{\\"models\\":[$STUB_TAGS]}";;\n'
         '  *astral.sh*) echo "curl-uv-install" >> "$STUB_LOG"; echo "echo uv installed";;\n'
         '  *) echo "curl $*" >> "$STUB_LOG"; exit 22;;\n'
         'esac\n')
    _exe(stubs / 'uv',
         'echo "uv $*" >> "$STUB_LOG"\n'
         'mkdir -p .venv/bin\n'
         'cat > .venv/bin/python <<PYX\n#!/bin/bash\necho "python \\$*" >> "$STUB_LOG"\n'
         '[ "\\$1" = -c ] && [ -n "\\$STUB_REAL_PY" ] && exec "\\$STUB_REAL_PY" -c "import sys; sys.path.insert(0, \'\\$STUB_SRC\')"$\'\\n\'"\\$2" "\\${@:3}"\n'
         '[ "\\$1" = -c ] && { [ -n "\\$STUB_PY_FAIL" ] && exit 1; echo "\\${STUB_MODEL-gemma4:e4b-mlx}"; }\n'
         '[ "\\$3" = warmup ] && [ -n "\\$STUB_WARMUP_FAIL" ] && { echo "huggingface_hub.errors.LocalEntryNotFoundError" >&2; exit 1; }\n'
         'exit 0\nPYX\n'
         'chmod +x .venv/bin/python\n'
         'printf "#!/bin/bash\\n" > .venv/bin/dictum; chmod +x .venv/bin/dictum\n')
    _exe(stubs / 'ollama', 'echo "ollama $*" >> "$STUB_LOG"\n[ -z "$STUB_PULL_FAIL" ] || exit 1\n')
    ollama_marker = stubs / 'ollama'
    script = tmp_path / 'bin' / 'install.sh'          # outside any checkout: default dir is ~/dictum
    script.parent.mkdir()
    script.write_text(SCRIPT.read_text())

    def run(*args, env=None, ollama=True, interpreter='/bin/bash', answer=None):
        if not ollama and ollama_marker.exists():
            ollama_marker.unlink()
        e = {'HOME': str(home), 'PATH': f'{stubs}:/usr/bin:/bin', 'STUB_LOG': str(log),
             'DICTUM_REPO_URL': str(origin), 'STUB_OLLAMA_VERSION': '0.32.1', 'STUB_TAGS': '',
             'LANG': 'C', 'DICTUM_OLLAMA_APP': str(tmp_path / 'no-ollama-app')}
        e.update(env or {})
        if answer is not None:
            return _at_a_terminal([interpreter, str(script), *args], e, answer, tmp_path)
        return subprocess.run([interpreter, str(script), *args], env=e, capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, start_new_session=True)    # no controlling tty

    run.log = lambda: log.read_text().splitlines()
    run.home, run.origin, run.tmp, run.stubs, run.script = home, origin, tmp_path, stubs, script
    return run


def _at_a_terminal(argv, env, answer, tmp_path):
    """The installer as a person runs it: a terminal (a pty) is its /dev/tty, where ask() puts each
    question, and every question gets `answer`. The result's .tty is what that terminal showed."""
    import os
    import re
    import select
    import time

    master, slave = os.openpty()
    out, err = tmp_path / 'tty-stdout', tmp_path / 'tty-stderr'
    with open(out, 'wb') as o, open(err, 'wb') as e:
        p = subprocess.Popen(argv, env=env, stdin=slave, stdout=o, stderr=e, start_new_session=True)
    os.close(slave)
    seen, answered = b'', 0
    deadline = time.monotonic() + 120
    try:
        while p.poll() is None and time.monotonic() < deadline:
            if select.select([master], [], [], 0.05)[0]:
                try:
                    seen += os.read(master, 4096)
                except OSError:
                    break
            if len(re.findall(rb'\[(?:Y/n|y/N)\] ', seen)) > answered:
                os.write(master, answer.encode() + b'\n')
                answered += 1
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
        os.close(master)
    done = subprocess.CompletedProcess(argv, p.returncode, out.read_text(), err.read_text())
    done.tty = seen.decode(errors='replace')
    return done


def test_script_parses_under_macos_bash_3_2():
    assert subprocess.run(['/bin/bash', '-n', str(SCRIPT)]).returncode == 0
    ver = subprocess.run(['/bin/bash', '--version'], capture_output=True, text=True).stdout
    assert 'version 3.' in ver or 'version 5' in ver
    assert SCRIPT.read_text().startswith('#!/bin/bash')


def test_no_sudo_anywhere_but_messages(world):
    for line in SCRIPT.read_text().splitlines():
        if 'sudo' in line:
            assert line.lstrip().startswith('#') or 'No sudo' in line or 'with sudo' in line, line


def test_dry_run_prints_the_plan_and_creates_nothing(world):
    r = world('--dry-run', '--yes')
    assert r.returncode == 0, r.stderr
    for n in range(1, 10):
        assert f'\n    {n}. ' in r.stdout
    assert 'Dry run' in r.stdout
    assert list(world.home.iterdir()) == []
    assert world.log() == []


def test_full_run_order_and_no_sudo(world):
    r = world('--yes')
    assert r.returncode == 0, r.stdout + r.stderr
    log = world.log()
    first_git = next(i for i, l in enumerate(log) if l.startswith('git '))
    assert next(i for i, l in enumerate(log) if l.startswith('xcode-select -p')) < first_git
    assert not any(l.startswith('sudo') for l in log)
    assert (world.home / 'dictum/.git').is_dir()
    assert 'uv sync' in log and 'uv sync --extra claude' not in log
    assert log.index('uv sync') < log.index('python -m dictum warmup')
    assert 'ollama pull gemma4:e4b-mlx' in log
    assert any(l.startswith('open ') and 'Dictum.app' in l for l in log)
    assert 'build-app --install' in log


def _head(world):
    return subprocess.run([REAL_GIT, '-C', str(world.home / 'dictum'), 'rev-parse', 'HEAD'],
                          capture_output=True, text=True).stdout.strip()


def test_second_run_makes_no_mutating_calls(world):
    assert world('--yes', env={'STUB_TAGS': '{"name":"gemma4:e4b-mlx"}'}).returncode == 0
    mark = len(world.log())
    head = _head(world)
    r = world('--yes', env={'STUB_TAGS': '{"name":"gemma4:e4b-mlx"}'})
    assert r.returncode == 0, r.stdout + r.stderr
    again = world.log()[mark:]
    assert 'build-app --install' not in again           # the launcher is not rebuilt: grants survive
    assert not any(l.startswith('git clone') for l in again)
    assert _head(world) == head                           # the up-to-date merge moved nothing
    assert [l for l in again if l.startswith('uv sync')] == ['uv sync']     # no extra added or lost on the way
    assert not any(l.startswith('ollama pull') for l in again)
    assert not any(l.startswith('curl-uv') for l in again)


@pytest.mark.parametrize('version,pulls', [('0.30.9', False), ('0.9.0', False), ('0.31.0', True), ('0.32.1', True)])
def test_ollama_version_gate(world, version, pulls):
    r = world('--yes', env={'STUB_OLLAMA_VERSION': version})
    assert r.returncode == 0, r.stdout + r.stderr
    assert any(l.startswith('ollama pull') for l in world.log()) is pulls
    if not pulls:
        assert '0.31' in r.stdout


def test_model_already_pulled_is_not_pulled_again(world):
    r = world('--yes', env={'STUB_TAGS': '{"name":"gemma4:e4b-mlx"}'})
    assert r.returncode == 0
    assert not any(l.startswith('ollama pull') for l in world.log())
    assert 'already pulled' in r.stdout


def test_no_tty_and_no_yes_skips_the_pull_but_still_warms_up(world):
    r = world()
    assert r.returncode == 0, r.stdout + r.stderr
    log = world.log()
    assert not any(l.startswith('ollama pull') for l in log)
    assert 'python -m dictum warmup' in log
    assert not any('register-login' in l for l in log)


def test_no_model_flag(world):
    world('--yes', '--no-model')
    assert not any(l.startswith('ollama pull') for l in world.log())


def test_missing_ollama_continues(world):
    r = world('--yes', ollama=False)
    assert r.returncode == 0
    assert 'ollama.com/download' in r.stdout
    assert 'python -m dictum warmup' in world.log()


def test_dirty_checkout_is_not_updated_and_run_continues(world):
    assert world('--yes').returncode == 0
    d = world.home / 'dictum'
    (d / 'pyproject.toml').write_text('[project]\nname = "dictum"\n# local edit\n')
    mark = len(world.log())
    r = world('--yes')
    assert r.returncode == 0
    assert not any(l.startswith('git -C') and ' merge ' in l for l in world.log()[mark:])
    assert 'local changes' in r.stdout
    assert '# local edit' in (d / 'pyproject.toml').read_text()
    assert 'python -m dictum warmup' in world.log()[mark:]


def test_a_folder_that_is_not_dictum_is_never_touched(world):
    d = world.home / 'dictum'
    d.mkdir()
    (d / 'precious.txt').write_text('mine')
    r = world('--yes')
    assert r.returncode != 0
    assert (d / 'precious.txt').read_text() == 'mine' and [p.name for p in d.iterdir()] == ['precious.txt']
    other = world.tmp / 'other'
    subprocess.run([REAL_GIT, 'init', '-q', str(other)], check=True)
    subprocess.run([REAL_GIT, '-C', str(other), 'remote', 'add', 'origin', 'https://example.com/x/y.git'], check=True)
    assert world('--yes', '--dir', str(other)).returncode != 0
    assert not (other / '.venv').exists()


def test_launcher_rebuilt_only_when_macapp_changes(world):
    assert world('--yes').returncode == 0
    d = world.home / 'dictum'
    stamp = (d / 'build/.launcher-tree').read_text().strip()
    assert stamp == subprocess.run([REAL_GIT, '-C', str(d), 'rev-parse', 'HEAD:macapp'], capture_output=True, text=True).stdout.strip()
    # a non-launcher commit upstream: stamp equal -> no rebuild
    seed = world.tmp / 'seed'
    (seed / 'README.md').write_text('x')
    for cmd in (['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'two'], ['push', '-q', 'origin', 'HEAD:main']):
        subprocess.run([REAL_GIT, '-C', str(seed), *cmd], check=True, capture_output=True)
    mark = len(world.log())
    assert world('--yes').returncode == 0
    assert (d / 'README.md').exists()                      # it did update the code
    assert 'build-app --install' not in world.log()[mark:]
    # a launcher change: stamp differs -> rebuilt
    (seed / 'macapp/Dictum.swift').write_text('// v2\n')
    for cmd in (['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'three'], ['push', '-q', 'origin', 'HEAD:main']):
        subprocess.run([REAL_GIT, '-C', str(seed), *cmd], check=True, capture_output=True)
    mark = len(world.log())
    assert world('--yes').returncode == 0
    assert 'build-app --install' in world.log()[mark:]


def test_running_app_is_never_replaced_silently(world):
    assert world('--yes').returncode == 0
    (world.stubs / 'pgrep').write_text('#!/bin/bash\nexit 0\n')
    seed = world.tmp / 'seed'
    (seed / 'macapp/Dictum.swift').write_text('// v9\n')
    for cmd in (['add', '-A'], ['-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-qm', 'x'], ['push', '-q', 'origin', 'HEAD:main']):
        subprocess.run([REAL_GIT, '-C', str(seed), *cmd], check=True, capture_output=True)
    mark = len(world.log())
    r = world('--yes')
    assert 'build-app --install' not in world.log()[mark:]
    assert 'quit it' in r.stdout


def test_refuses_root_intel_and_old_macos(world):
    assert world('--yes', env={'STUB_UID': '0'}).returncode != 0
    assert world('--yes', env={'STUB_ARCH': 'x86_64'}).returncode != 0
    assert world('--yes', env={'STUB_MACOS': '13.6'}).returncode != 0
    assert not (world.home / 'dictum').exists()
    assert not any(l.startswith(('git', 'uv')) for l in world.log())


def test_a_terminal_under_rosetta_on_an_apple_silicon_mac_is_told_how_to_fix_it(world):
    r = world('--yes', env={'STUB_ARCH': 'x86_64', 'STUB_ARM64_UNDER_ROSETTA': '1'})
    assert r.returncode == 1
    assert 'Rosetta' in r.stderr and 'arch -arm64' in r.stderr and 'Apple Silicon Mac (this one' not in r.stderr
    assert not (world.home / 'dictum').exists() and not any(l.startswith(('git', 'uv')) for l in world.log())


def test_a_real_intel_mac_still_gets_the_intel_message(world):
    r = world('--yes', env={'STUB_ARCH': 'x86_64'})
    assert r.returncode == 1 and 'needs an Apple Silicon Mac (this one reports x86_64)' in r.stderr and 'Rosetta' not in r.stderr


def test_login_item_only_on_request(world):
    world('--yes')
    assert not any('register-login' in l for l in world.log())
    (world.home / 'Applications/Dictum.app/Contents/MacOS').mkdir(parents=True, exist_ok=True)
    app = world.home / 'Applications/Dictum.app/Contents/MacOS'
    _exe(app / 'Dictum', 'echo "dictum-app $*" >> "$STUB_LOG"\n')
    r = world('--yes', '--login', '--no-model')
    assert r.returncode == 0, r.stdout + r.stderr
    log = world.log()
    assert 'dictum-app --register-login' in log
    assert any(l.startswith('open ') and 'Dictum.app' in l for l in log)       # and the app still opens


def test_checkout_in_place_is_used_when_run_from_one(world, tmp_path):
    co = world.tmp / 'mycheckout'
    subprocess.run([REAL_GIT, 'clone', '-q', str(world.origin), str(co)], check=True, capture_output=True)
    (co / 'scripts').mkdir(exist_ok=True)
    (co / 'scripts/install.sh').write_text(SCRIPT.read_text())
    world.script.write_text((co / 'scripts/install.sh').read_text())
    r = subprocess.run(['/bin/bash', str(co / 'scripts/install.sh'), '--dry-run'], capture_output=True, text=True,
                       env={'HOME': str(world.home), 'PATH': f'{world.stubs}:/usr/bin:/bin', 'STUB_LOG': str(world.tmp / 'calls.log')})
    assert r.returncode == 0 and str(co) in r.stdout


def _site(world, *names):
    sp = world.home / 'dictum/.venv/lib/python3.14/site-packages'
    for n in names:
        (sp / n).mkdir(parents=True, exist_ok=True)


@pytest.mark.parametrize('pkgs,flags', [
    (('claude_agent_sdk',), ['--extra claude']),
    (('pywhispercpp',), ['--extra whisper']),
    (('anthropic', 'pywhispercpp'), ['--extra claude', '--extra whisper']),
])
def test_rerun_keeps_installed_extras(world, pkgs, flags):
    assert world('--yes', '--no-model').returncode == 0
    _site(world, *pkgs)
    mark = len(world.log())
    assert world('--yes', '--no-model').returncode == 0
    sync = [l for l in world.log()[mark:] if l.startswith('uv sync')]
    assert len(sync) == 1 and all(f in sync[0] for f in flags)


def test_fresh_install_has_no_extras(world):
    world('--yes', '--no-model')
    assert [l for l in world.log() if l.startswith('uv sync')] == ['uv sync']


def test_trailing_slash_and_symlinked_dir_do_not_rebuild_launcher(world):
    d = world.tmp / 'code' / 'dictum'
    assert world('--yes', '--no-model', '--dir', str(d)).returncode == 0
    mark = len(world.log())
    assert world('--yes', '--no-model', '--dir', str(d) + '/').returncode == 0
    link = world.tmp / 'link'
    link.symlink_to(d.parent)
    assert world('--yes', '--no-model', '--dir', str(link / 'dictum')).returncode == 0
    assert 'build-app --install' not in world.log()[mark:]


def test_failed_pull_does_not_stop_the_install(world):
    r = world('--yes', env={'STUB_PULL_FAIL': '1'})
    assert r.returncode == 0, r.stdout + r.stderr
    log = world.log()
    assert 'ollama pull gemma4:e4b-mlx' in log and 'python -m dictum warmup' in log
    assert any(l.startswith('open ') and 'Dictum.app' in l for l in log)
    assert 'download failed' in r.stdout and '--no-model' in r.stdout


def test_failed_login_registration_still_opens_the_app(world):
    app = world.home / 'Applications/Dictum.app/Contents/MacOS'
    app.mkdir(parents=True)
    _exe(app / 'Dictum', 'exit 1\n')
    r = world('--yes', '--login', '--no-model')
    assert r.returncode == 0, r.stdout + r.stderr
    assert any(l.startswith('open ') and 'Dictum.app' in l for l in world.log())


def test_ollama_app_location_is_overridable_so_tests_never_reach_the_real_one():
    assert 'DICTUM_OLLAMA_APP' in SCRIPT.read_text()


def test_dictum_command_is_put_on_path(world):
    r = world('--yes')
    assert r.returncode == 0, r.stdout + r.stderr
    link = world.home / '.local/bin/dictum'
    assert link.is_symlink() and link.resolve() == (world.home / 'dictum/.venv/bin/dictum').resolve()
    # a real file of the same name is never replaced
    link.unlink()
    link.write_text('mine')
    assert world('--yes').returncode == 0
    assert link.read_text() == 'mine' and not link.is_symlink()


def test_a_failed_speech_model_download_still_opens_the_app_and_says_where_to_retry(world):
    r = world('--yes', '--no-model', env={'STUB_WARMUP_FAIL': '1'})
    assert r.returncode == 0, r.stdout + r.stderr
    assert any(l.startswith('open ') and 'Dictum.app' in l for l in world.log())
    assert 'speech model did not download' in r.stdout and 'Setup' in r.stdout and 'run this script again' in r.stdout
    assert 'Dictum is installed' in r.stdout
    assert world('--yes', '--no-model').returncode == 0      # the network is back: a plain re-run finishes


@pytest.mark.parametrize('flag', ['--help', '-h'])
@pytest.mark.parametrize('how', ['path', 'stdin-bash', 'stdin-bin-bash'])
def test_help_prints_the_usage_however_the_script_is_run(world, flag, how, tmp_path):
    env = {'HOME': str(world.home), 'PATH': f'{world.stubs}:/usr/bin:/bin', 'STUB_LOG': str(tmp_path / 'calls.log'), 'LANG': 'C'}
    if how == 'path':
        r = subprocess.run(['/bin/bash', str(world.script), flag], env=env, capture_output=True, text=True)
    else:
        shell = 'bash' if how == 'stdin-bash' else '/bin/bash'
        r = subprocess.run(f'cat "{world.script}" | {shell} -s -- {flag}', shell=True, env=env,
                           capture_output=True, text=True, cwd=str(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert '--dir PATH' in r.stdout and '--no-model' in r.stdout and r.stderr == ''
    assert r.stdout.isprintable() or '\n' in r.stdout and '\x00' not in r.stdout
    assert world.log() == []                                  # printing help changes nothing


def test_the_closing_text_gives_commands_that_work_and_no_blanket_globe_instruction(world):
    r = world('--yes', '--no-model')
    out = r.stdout
    assert 'uv run dictum check' in out and 'uv run dictum update' in out and 'cd ' in out
    assert 'Dictum tells you' in out                          # the globe key is mentioned only as conditional
    assert '\n`dictum check`' not in out and 'or   dictum update' not in out


def test_a_small_mac_pulls_no_model_and_says_why_and_how_to_add_one(world):
    r = world('--yes', env={'STUB_MODEL': ''})
    assert r.returncode == 0, r.stdout + r.stderr
    log = world.log()
    assert not any(l.startswith('ollama') for l in log)
    assert 'python -m dictum warmup' in log and any(l.startswith('open ') for l in log)
    assert 'under 12 GB' in r.stdout and 'ollama pull gemma4:e2b-it-qat' in r.stdout and 'local_model' in r.stdout


def test_a_small_mac_without_ollama_is_not_told_to_install_it(world):
    r = world('--yes', env={'STUB_MODEL': ''}, ollama=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'Ollama is not installed' not in r.stdout and 'under 12 GB' in r.stdout


def test_a_failed_model_lookup_is_not_mistaken_for_a_small_mac(world):
    r = world('--yes', env={'STUB_PY_FAIL': '1'})
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'ollama pull gemma4:e4b-mlx' in world.log()


def test_old_command_line_tools_stop_the_install_with_a_pointer_to_software_update(world):
    r = world('--yes', env={'STUB_SWIFT': 'Apple Swift version 5.8.1 (swiftlang-5.8.0.124.5)'})
    assert r.returncode == 1
    assert 'Software Update' in r.stderr and 'Command Line Tools' in r.stderr
    assert not any(l.startswith(('uv ', 'build-app', 'git ')) for l in world.log())


def test_new_enough_command_line_tools_pass(world):
    r = world('--yes', env={'STUB_SWIFT': 'Apple Swift version 6.1.2 (swiftlang-6.1.2.1.2)'})
    assert r.returncode == 0, r.stdout + r.stderr
    r = world('--yes', env={'STUB_SWIFT': 'swift-driver version: 1.87.3 Apple Swift version 5.9 (swiftlang-5.9.0.128.2)'})
    assert r.returncode == 0, r.stdout + r.stderr


def test_a_launcher_that_does_not_build_says_what_to_do_and_stops(world):
    r = world('--yes', env={'STUB_BUILD_FAIL': '1'})
    assert r.returncode == 1
    assert 'did not build' in r.stderr and 'Command Line Tools' in r.stderr and 'Software Update' in r.stderr
    assert 'python -m dictum warmup' not in world.log()


# ---- K2: the model step follows [cleanup] local_model in an existing config.toml

REAL_PY = sys.executable


def _model_step(out):
    """The installer's own output for step 6 (the plan above it also mentions 12 GB)."""
    return out.split('[6] ')[1].split('[7] ')[0]


def _real_lookup(world, mem_gb, config=None):
    """The real dictum.config lookup (not a stub), on a Mac the stubbed sysctl says has mem_gb."""
    if config is not None:
        (world.home / '.config/dictum').mkdir(parents=True)
        (world.home / '.config/dictum/config.toml').write_text(config)
    return {'STUB_REAL_PY': REAL_PY, 'STUB_SRC': str(SCRIPT.parents[1] / 'src'), 'STUB_MEM_GB': str(mem_gb)}


def test_an_explicit_model_in_config_wins_even_on_an_8_gb_mac(world):
    env = _real_lookup(world, 8, '[cleanup]\nlocal_model = "gemma4:e2b-it-qat"\n')
    r = world('--yes', env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'ollama pull gemma4:e2b-it-qat' in world.log() and 'under 12 GB' not in _model_step(r.stdout)


def test_an_explicit_small_model_on_a_32_gb_mac_is_not_offered_the_big_one(world):
    env = _real_lookup(world, 32, '[cleanup]\nlocal_model = "gemma4:e2b-it-qat"\n')
    r = world('--yes', env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'ollama pull gemma4:e2b-it-qat' in world.log() and 'e4b' not in r.stdout


def test_an_explicit_empty_model_on_a_64_gb_mac_pulls_nothing_and_asks_nothing(world):
    env = _real_lookup(world, 64, '[cleanup]\nlocal_model = ""\n')
    r = world('--yes', env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert not any(l.startswith('ollama') for l in world.log())
    step = _model_step(r.stdout)
    assert 'is empty' in step and 'under 12 GB' not in step and 'Ollama is not installed' not in step


def test_an_explicit_model_that_is_already_pulled_is_not_pulled_again(world):
    env = _real_lookup(world, 8, '[cleanup]\nlocal_model = "mymodel:1b"\n')
    r = world('--yes', env={**env, 'STUB_TAGS': '{"name":"mymodel:1b"}'})
    assert 'mymodel:1b is already pulled' in r.stdout and 'ollama pull mymodel:1b' not in world.log()


def test_no_config_or_no_cleanup_section_uses_the_memory_default(world):
    r = world('--yes', env=_real_lookup(world, 16))
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'ollama pull gemma4:e2b-it-qat' in world.log()


def test_a_config_that_cannot_be_parsed_falls_back_to_the_memory_default_and_says_so(world):
    text = '[cleanup\nlocal_model = "x"\n'
    env = _real_lookup(world, 64, text)
    r = world('--yes', env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "can't be read" in _model_step(r.stdout) and 'ollama pull gemma4:e4b-mlx' in world.log()
    assert (world.home / '.config/dictum/config.toml').read_text() == text      # never rewritten


def test_the_model_step_never_creates_the_config_file(world):
    r = world('--yes', env=_real_lookup(world, 64))
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (world.home / '.config').exists()


# ---- the 12 to 24 GB path, and a Mac with no Command Line Tools

def test_a_mid_size_mac_pulls_the_small_model_and_never_offers_the_big_one(world):
    r = world('--yes', env={'STUB_MODEL': 'gemma4:e2b-it-qat'})
    assert r.returncode == 0, r.stdout + r.stderr
    log = world.log()
    assert 'ollama pull gemma4:e2b-it-qat' in log and not any('e4b' in l for l in log if l.startswith('ollama'))


def test_a_mid_size_mac_with_the_small_model_already_pulled_pulls_nothing(world):
    r = world('--yes', env={'STUB_MODEL': 'gemma4:e2b-it-qat', 'STUB_TAGS': '{"name":"gemma4:e2b-it-qat"}'})
    assert 'gemma4:e2b-it-qat is already pulled' in r.stdout
    assert not any(l.startswith('ollama pull') for l in world.log())
    r = world('--yes', env={'STUB_MODEL': 'gemma4:e2b-it-qat', 'STUB_TAGS': '{"name":"gemma4:e4b-mlx"}'})
    assert 'ollama pull gemma4:e2b-it-qat' in world.log()        # the other model's tag is not this one's


def test_a_clean_mac_opens_the_tools_installer_waits_for_it_and_goes_on(world, tmp_path):
    marker = tmp_path / 'clt-installed'
    r = world('--yes', env={'STUB_CLT_MARKER': str(marker)})
    assert r.returncode == 0, r.stdout + r.stderr
    log = world.log()
    assert 'xcode-select --install' in log
    assert log.index('xcode-select --install') < next(i for i, l in enumerate(log) if l.startswith('git '))
    assert 'installed' in r.stdout


def test_old_tools_installed_just_now_stop_the_install_too(world, tmp_path):
    r = world('--yes', env={'STUB_CLT_MARKER': str(tmp_path / 'clt'),
                            'STUB_SWIFT': 'Apple Swift version 5.8.1 (swiftlang-5.8.0.124.5)'})
    assert r.returncode == 1 and 'Software Update' in r.stderr
    assert 'xcode-select --install' in world.log() and not any(l.startswith(('uv ', 'git ')) for l in world.log())


def test_tools_that_installed_but_cannot_compile_say_so(world, tmp_path):
    r = world('--yes', env={'STUB_CLT_MARKER': str(tmp_path / 'clt'), 'STUB_SWIFTC_BROKEN': '1'})
    assert r.returncode == 1 and 'swiftc does not work' in r.stderr
    assert 'xcode-select --install' in world.log() and not any(l.startswith(('uv ', 'git ')) for l in world.log())


# ---- the pull question, as a person at a terminal sees it

def test_the_pull_question_gives_the_size_of_the_two_models_it_knows_and_no_guess_for_another(world):
    for model, mem, said in [('gemma4:e4b-mlx', 64, 'Pull gemma4:e4b-mlx, about 9.5 GB? [Y/n]'),
                             ('gemma4:e2b-it-qat', 16, 'Pull gemma4:e2b-it-qat, about 4.3 GB? [Y/n]'),
                             ('mymodel:70b', 64, 'Pull mymodel:70b? [Y/n]')]:
        config = world.home / '.config/dictum/config.toml'
        if config.exists():
            config.unlink()
        r = world(env=_real_lookup(world, mem, None if model.startswith('gemma4') else
                                   f'[cleanup]\nlocal_model = "{model}"\n'), answer='n')
        assert r.returncode == 0, r.stdout + r.stderr
        assert said in r.tty, r.tty
        assert f"skipped; run 'ollama pull {model}' later" in r.stdout
        assert 'Start Dictum when you log in? [y/N]' in r.tty


def test_an_explicit_untagged_model_that_ollama_lists_as_latest_is_already_pulled(world):
    # Ollama lists `ollama pull mymodel` as mymodel:latest, as doctor.has_model and the app read it
    env = _real_lookup(world, 64, '[cleanup]\nlocal_model = "mymodel"\n')
    r = world('--yes', env={**env, 'STUB_TAGS': '{"name":"mymodel:latest"}'})
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'mymodel is already pulled' in r.stdout and not any(l.startswith('ollama pull') for l in world.log())


def test_the_rosetta_message_says_what_to_type_for_the_piped_install(world):
    # the README's install command is `curl ... | bash`: there is no script file to name
    r = world('--yes', env={'STUB_ARCH': 'x86_64', 'STUB_ARM64_UNDER_ROSETTA': '1'})
    assert '| arch -arm64 bash' in r.stderr and '<this script>' not in r.stderr
