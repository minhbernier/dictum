"""dictum update, against REAL git repositories in tmp_path (a bare origin and clones). No network."""
import subprocess
from pathlib import Path

import pytest

from dictum import update

GIT = '/usr/bin/git'


def git(cwd, *args):
    return subprocess.run([GIT, '-C', str(cwd), '-c', 'user.name=t', '-c', 'user.email=t@t', *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def commit(repo, name, text='x', msg=None):
    (Path(repo) / name).parent.mkdir(parents=True, exist_ok=True)
    (Path(repo) / name).write_text(text)
    git(repo, 'add', '-A')
    git(repo, 'commit', '-qm', msg or f'change {name}')


@pytest.fixture
def pair(tmp_path):
    """origin (bare), the user's clone, and a second clone that plays the author pushing."""
    origin = tmp_path / 'origin.git'
    subprocess.run([GIT, 'init', '-q', '--bare', '-b', 'main', str(origin)], check=True)
    author = tmp_path / 'author'
    subprocess.run([GIT, 'clone', '-q', str(origin), str(author)], check=True, capture_output=True)
    commit(author, 'a.txt', '1', 'first')
    git(author, 'push', '-q', 'origin', 'HEAD:main')
    mine = tmp_path / 'mine'
    subprocess.run([GIT, 'clone', '-q', str(origin), str(mine)], check=True, capture_output=True)

    def push(name='b.txt', msg=None, text='x'):
        commit(author, name, text, msg)
        git(author, 'push', '-q', 'origin', 'HEAD:main')

    return mine, origin, push


class Spy:
    """Stands in for subprocess.run: real git, recorded and faked uv / build-app."""
    def __init__(self, uv_ok=True):
        self.calls, self.envs, self.uv_ok = [], [], uv_ok

    def __call__(self, argv, **kw):
        self.calls.append(list(argv))
        self.envs.append(kw.get('env'))
        name = Path(argv[0]).name
        if name == 'uv':
            return subprocess.CompletedProcess(argv, 0 if self.uv_ok else 1, '', 'boom')
        if name == 'build-app.sh':
            return subprocess.CompletedProcess(argv, 0, '', '')
        return subprocess.run(argv, **kw)


def test_up_to_date(pair):
    mine, *_ = pair
    s = update.check(mine)
    assert s.kind == 'up_to_date' and s.behind == 0


def test_behind_counts_and_subjects_capped(pair):
    mine, _, push = pair
    push('b.txt', msg='second')
    s = update.check(mine)
    assert (s.kind, s.behind, s.subjects) == ('behind', 1, ['second'])
    for i in range(12):
        push(f'f{i}.txt', msg=f'c{i}')
    s = update.check(mine)
    assert s.behind == 13 and len(s.subjects) == 10


def test_apply_fast_forwards(pair, monkeypatch):
    mine, origin, push = pair
    push()
    monkeypatch.setattr(update, 'claude_extra_installed', lambda m='x': False)
    monkeypatch.setattr(update, 'find_uv', lambda: '/x/uv')
    spy = Spy()
    r = update.apply(mine, update.check(mine), run=spy)
    assert r.ok and r.restart_needed
    assert git(mine, 'rev-parse', 'HEAD') == git(origin, 'rev-parse', 'main')
    assert (mine / 'b.txt').exists()


def test_dirty_tracked_file_refuses_and_is_untouched(pair):
    mine, _, push = pair
    push()
    (mine / 'a.txt').write_text('mine!')
    s = update.check(mine)
    assert s.kind == 'dirty'
    assert (mine / 'a.txt').read_text() == 'mine!'
    r = update.apply(mine, s, run=Spy())
    assert not r.ok and (mine / 'a.txt').read_text() == 'mine!'


def test_untracked_file_alone_is_allowed(pair):
    mine, _, push = pair
    push()
    (mine / 'notes.txt').write_text('n')
    assert update.check(mine).kind == 'behind'


def test_diverged_refuses(pair):
    mine, _, push = pair
    commit(mine, 'local.txt', 'l')
    push()
    head = git(mine, 'rev-parse', 'HEAD')
    s = update.check(mine)
    assert s.kind == 'diverged' and (s.ahead, s.behind) == (1, 1)
    assert not update.apply(mine, s, run=Spy()).ok
    assert git(mine, 'rev-parse', 'HEAD') == head


def test_ahead_only_changes_nothing(pair):
    mine, *_ = pair
    commit(mine, 'local.txt')
    s = update.check(mine)
    assert s.kind == 'ahead'
    assert not update.apply(mine, s, run=Spy()).ok


def test_detached_head_refuses(pair):
    mine, *_ = pair
    git(mine, 'checkout', '-q', '--detach')
    assert update.check(mine).kind == 'detached'


def test_no_upstream_refuses(pair):
    mine, *_ = pair
    git(mine, 'checkout', '-q', '-b', 'topic')
    assert update.check(mine).kind == 'no_upstream'


def test_not_a_git_checkout(tmp_path):
    s = update.check(tmp_path)
    assert s.kind == 'not_git' and 'not a git checkout' in s.message
    # It names the install command the README leads with, by its real URL.
    assert update.INSTALL_COMMAND in s.message
    assert 'scripts/install.sh' in s.message
    assert update.INSTALL_COMMAND in (Path(__file__).parent.parent / 'README.md').read_text()


def test_worktree_style_git_file_is_accepted(pair, tmp_path):
    mine, *_ = pair
    wt = tmp_path / 'wt'
    git(mine, 'worktree', 'add', '-q', '-b', 'wtb', str(wt), 'origin/main')
    git(wt, 'branch', '-q', '--set-upstream-to=origin/main')
    assert (wt / '.git').is_file()
    assert update.check(wt).kind == 'up_to_date'


def test_unreachable_remote_is_offline_and_nothing_changes(pair):
    mine, origin, _ = pair
    head = git(mine, 'rev-parse', 'HEAD')
    subprocess.run(['/bin/mv', str(origin), str(origin) + '.gone'], check=True)
    s = update.check(mine)
    assert s.kind == 'offline' and 'nothing changed' in s.message
    assert git(mine, 'rev-parse', 'HEAD') == head


def test_git_never_prompts_for_credentials(pair):
    mine, *_ = pair
    spy = Spy()
    update.check(mine, run=spy)
    assert spy.calls and all(e and e.get('GIT_TERMINAL_PROMPT') == '0' for e in spy.envs)


def test_launcher_rebuilt_only_when_macapp_changed(pair, monkeypatch):
    mine, _, push = pair
    monkeypatch.setattr(update, 'find_uv', lambda: '/x/uv')
    monkeypatch.setattr(update, 'claude_extra_installed', lambda m='x': False)
    push('docs/x.md')
    spy = Spy()
    r = update.apply(mine, update.check(mine), run=spy)
    assert r.ok and not r.launcher_rebuilt
    assert not any(Path(c[0]).name == 'build-app.sh' for c in spy.calls)
    (mine / 'scripts').mkdir(exist_ok=True)
    push('macapp/Dictum.swift', 'swift')
    spy = Spy()
    r = update.apply(mine, update.check(mine), run=spy)
    assert r.launcher_rebuilt
    assert any(Path(c[0]).name == 'build-app.sh' and c[1:] == ['--install'] for c in spy.calls)
    assert (mine / 'build/.launcher-tree').read_text().strip() == git(mine, 'rev-parse', 'HEAD:macapp')


@pytest.mark.parametrize('installed', [True, False])
def test_uv_sync_extra_only_when_the_addon_is_installed(pair, monkeypatch, installed):
    mine, _, push = pair
    push()
    monkeypatch.setattr(update, 'claude_extra_installed', lambda m='x': installed and m != 'pywhispercpp')
    monkeypatch.setattr(update, 'find_uv', lambda: '/x/uv')
    spy = Spy()
    update.apply(mine, update.check(mine), run=spy)
    uv = next(c for c in spy.calls if Path(c[0]).name == 'uv')
    assert (uv[1:] == ['sync', '--locked', '--extra', 'claude']) is installed
    assert uv[1:4] == ['sync', '--locked', '--extra'] or uv[1:] == ['sync', '--locked']


def test_uv_failure_keeps_new_code_and_names_both_commits(pair, monkeypatch):
    mine, _, push = pair
    old = git(mine, 'rev-parse', '--short', 'HEAD')
    push()
    monkeypatch.setattr(update, 'claude_extra_installed', lambda m='x': False)
    monkeypatch.setattr(update, 'find_uv', lambda: '/x/uv')
    r = update.apply(mine, update.check(mine), run=Spy(uv_ok=False))
    new = git(mine, 'rev-parse', '--short', 'HEAD')
    assert not r.ok and old in r.message and new in r.message and 'uv sync' in r.message
    assert git(mine, 'rev-parse', '--short', 'HEAD') == new


def test_missing_uv_is_explained(pair, monkeypatch):
    mine, _, push = pair
    push()
    monkeypatch.setattr(update, 'find_uv', lambda: None)
    r = update.apply(mine, update.check(mine), run=Spy())
    assert not r.ok and 'uv' in r.message


def test_state_that_changed_since_the_click_is_rechecked(pair):
    mine, _, push = pair
    push()
    s = update.check(mine)
    (mine / 'a.txt').write_text('edited after the click')
    assert not update.apply(mine, s, run=Spy()).ok
    assert (mine / 'a.txt').read_text() == 'edited after the click'


# ---- wording (pure) ----

def test_dialog_wording_per_status():
    behind = update.UpdateStatus('behind', behind=2, subjects=['one', 'two'], remote='https://github.com/x/y.git')
    title, msg, buttons = update.dialog_for(behind)
    assert '2' in title and 'one' in msg and 'two' in msg and 'github.com/x/y' in msg
    assert buttons == ['Update Now', 'Not Now']
    many = update.UpdateStatus('behind', behind=30, subjects=[f's{i}' for i in range(30)], remote='r')
    assert update.dialog_for(many)[1].count('\n') < 20 and 's10' not in update.dialog_for(many)[1]
    assert 'up to date' in update.dialog_for(update.UpdateStatus('up_to_date'))[0].lower()


@pytest.mark.parametrize('kind', ['dirty', 'diverged', 'not_git', 'no_upstream', 'detached', 'offline', 'ahead', 'error'])
def test_refused_statuses_never_offer_update_now(kind):
    s = update.UpdateStatus(kind, message='explained')
    title, msg, buttons = update.dialog_for(s)
    assert buttons == ['OK'] and 'explained' in msg


def test_dirty_message_names_a_count_not_files(pair):
    mine, *_ = pair
    (mine / 'secret-name.txt').write_text('x')
    git(mine, 'add', 'secret-name.txt')
    s = update.check(mine)
    assert s.kind == 'dirty' and 'secret-name' not in s.message and '1' in s.message


def test_remote_credentials_are_not_shown():
    assert update.clean_url('https://user:tok@github.com/a/b.git') == 'https://github.com/a/b.git'
    assert update.clean_url('git@github.com:a/b.git') == 'git@github.com:a/b.git'


# ---- restart + CLI ----

def test_restart_command_only_under_the_launcher(monkeypatch):
    monkeypatch.setattr(update, '_parent_command', lambda pid: '/Users/x/Applications/Dictum.app/Contents/MacOS/Dictum')
    argv = update.restart_command(4242)
    assert argv[:2] == ['/bin/sh', '-c'] and argv[-1] == '4242' and 'open' in argv[2]
    monkeypatch.setattr(update, '_parent_command', lambda pid: '/bin/zsh')
    assert update.restart_command(4242) is None


def test_cli_check_changes_nothing(pair, capsys):
    mine, _, push = pair
    push()
    head = git(mine, 'rev-parse', 'HEAD')
    assert update.run_cli(mine, check_only=True, yes=False, interactive=False) == 0
    assert git(mine, 'rev-parse', 'HEAD') == head
    assert 'update' in capsys.readouterr().out.lower()


def test_cli_needs_yes_without_a_terminal(pair, capsys):
    mine, _, push = pair
    push()
    head = git(mine, 'rev-parse', 'HEAD')
    assert update.run_cli(mine, check_only=False, yes=False, interactive=False) == 2
    assert '--yes' in capsys.readouterr().out and git(mine, 'rev-parse', 'HEAD') == head


def test_cli_refusal_exit_code(tmp_path):
    assert update.run_cli(tmp_path, check_only=False, yes=True, interactive=False) == 1


def test_cli_up_to_date_is_zero(pair):
    assert update.run_cli(pair[0], check_only=False, yes=True, interactive=False) == 0


def test_update_module_imports_no_cocoa():
    src = (Path(update.__file__)).read_text()
    for banned in ('AppKit', 'rumps', 'Quartz', 'objc'):
        assert f'import {banned}' not in src and f'from {banned}' not in src


@pytest.mark.parametrize('installed,flags', [
    ({'pywhispercpp'}, ['--extra', 'whisper']),
    ({'claude_agent_sdk'}, ['--extra', 'claude']),
    ({'anthropic', 'pywhispercpp'}, ['--extra', 'claude', '--extra', 'whisper']),
    (set(), []),
])
def test_apply_keeps_every_installed_extra(pair, monkeypatch, installed, flags):
    mine, _, push = pair
    push()
    monkeypatch.setattr(update, 'claude_extra_installed', lambda m='x': m in installed)
    monkeypatch.setattr(update, 'find_uv', lambda: '/x/uv')
    spy = Spy()
    assert update.apply(mine, update.check(mine), run=spy).ok
    assert next(c for c in spy.calls if c[0] == '/x/uv') == ['/x/uv', 'sync', '--locked', *flags]


def test_apply_takes_exactly_the_commit_the_check_showed(pair, monkeypatch):
    mine, origin, push = pair
    monkeypatch.setattr(update, 'claude_extra_installed', lambda m='x': False)
    monkeypatch.setattr(update, 'find_uv', lambda: '/x/uv')
    push('b.txt', msg='shown')
    s = update.check(mine)
    shown = git(origin, 'rev-parse', 'main')
    assert s.target == shown
    push('c.txt', msg='pushed after the check, never shown')      # the remote moves on
    spy = Spy()
    r = update.apply(mine, s, run=spy)
    assert r.ok
    assert git(mine, 'rev-parse', 'HEAD') == shown
    assert not (mine / 'c.txt').exists()
    assert not any('fetch' in c for c in spy.calls), 'apply must not contact the remote'


def test_apply_without_a_check_result_refuses(pair):
    mine, _, push = pair
    push()
    head = git(mine, 'rev-parse', 'HEAD')
    assert not update.apply(mine, None, run=Spy()).ok
    assert git(mine, 'rev-parse', 'HEAD') == head


def test_apply_refuses_when_head_moved_since_the_check(pair):
    mine, _, push = pair
    push()
    s = update.check(mine)
    commit(mine, 'local.txt', 'l')
    head = git(mine, 'rev-parse', 'HEAD')
    assert not update.apply(mine, s, run=Spy()).ok
    assert git(mine, 'rev-parse', 'HEAD') == head


def test_apply_refuses_a_target_that_is_not_a_fast_forward(pair):
    mine, _, push = pair
    push()
    s = update.check(mine)
    s.target = '0' * 40
    head = git(mine, 'rev-parse', 'HEAD')
    assert not update.apply(mine, s, run=Spy()).ok
    assert git(mine, 'rev-parse', 'HEAD') == head


def test_nothing_checks_for_updates_by_itself():
    """The network is touched by the update check only when the user clicked Check for Updates or
    ran `dictum update`: the only callers of check() are those two paths, and nothing runs it
    from a timer or at launch."""
    import re
    from pathlib import Path

    src = Path(update.__file__).parent
    callers = set()
    for path in src.glob("*.py"):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"\b(updater|update)\.(check|apply|run_cli)\(|(?<![\w.])check\(repo|(?<![\w.])run_cli\(", line) \
                    and not line.lstrip().startswith(("def ", "#")):
                callers.add((path.name, line.strip()))
    assert callers == {
        ("app.py", "status = updater.check(updater.repo_root())"),
        ("app.py", "result = updater.apply(updater.repo_root(), status)"),
        ("__main__.py", "sys.exit(update.run_cli(update.repo_root(), check_only=args.check, yes=args.yes))"),
        ("update.py", "status = check(repo)"),
    }
    app_src = (src / "app.py").read_text()
    # the click handler is the only way in: no timer, no thread started at launch calls it
    assert app_src.count("self.check_updates") == 1 and '"update": self.check_updates' in app_src


@pytest.mark.parametrize('output, ad_hoc', [
    (("installed /x/Dictum.app\ndesignated => identifier \"a\" and certificate leaf = H\"ab\"\n"
      "signed with this Mac's Dictum certificate, so macOS keeps the permissions when it is rebuilt\n"), False),
    ('signed with your certificate (Mine)\n', False),
    ('signed with ad-hoc (DICTUM_SIGN_IDENTITY=-): macOS asks for the permissions again after each rebuild\n', True),
    ("signed with ad-hoc, because this Mac's Dictum certificate could not be made: macOS asks again\n", True),
    ('installed /x/Dictum.app\n', True),          # no line saying how: warn, to be safe
    ('', True),
])
def test_the_ad_hoc_warning_follows_what_the_build_said(output, ad_hoc):
    assert update._signed_ad_hoc(output) is ad_hoc


class BuildSays(Spy):
    """A Spy whose build-app.sh succeeds and prints how it signed."""
    def __init__(self, said):
        super().__init__()
        self.said = said

    def __call__(self, argv, **kw):
        if Path(argv[0]).name == 'build-app.sh':
            self.calls.append(list(argv))
            self.envs.append(kw.get('env'))
            return subprocess.CompletedProcess(argv, 0, f'installed x\n{self.said}\n', '')
        return super().__call__(argv, **kw)


@pytest.mark.parametrize('said, warned', [
    ("signed with this Mac's Dictum certificate, so macOS keeps the permissions when it is rebuilt", False),
    ("signed with ad-hoc, because this Mac's Dictum certificate could not be made: macOS asks again", True),
])
def test_an_update_that_rebuilds_the_launcher_says_whether_macos_will_ask_again(pair, monkeypatch, said, warned):
    """"Ad-hoc, so macOS will ask for permissions again" must follow the signature the build made:
    not after one signed with this Mac's Dictum certificate, always after an ad-hoc one."""
    mine, _, push = pair
    monkeypatch.setattr(update, 'find_uv', lambda: '/x/uv')
    monkeypatch.setattr(update, 'claude_extra_installed', lambda m='x': False)
    (mine / 'scripts').mkdir(exist_ok=True)
    push('macapp/Dictum.swift', 'swift')
    r = update.apply(mine, update.check(mine), run=BuildSays(said))
    assert r.ok and r.launcher_rebuilt
    assert ('ad-hoc signature' in r.message) is warned, r.message


@pytest.mark.parametrize("url", ["http://github.com/x/dictum.git", "git://example.com/dictum.git",
                                 "HTTP://user:pw@host/dictum"])
def test_an_unencrypted_remote_is_refused(url):
    assert update._PLAINTEXT_REMOTE.match(update.clean_url(url))


@pytest.mark.parametrize("url", ["https://github.com/x/dictum.git", "git@github.com:x/dictum.git",
                                 "ssh://git@github.com/x/dictum.git", "/Users/me/mirror/dictum"])
def test_https_ssh_and_a_local_folder_are_fine(url):
    assert not update._PLAINTEXT_REMOTE.match(update.clean_url(url))


def test_check_refuses_to_update_from_an_unencrypted_remote(pair):
    mine, _, push = pair
    push()
    import subprocess
    subprocess.run(["git", "-C", str(mine), "remote", "set-url", "origin", "http://example.invalid/dictum.git"],
                   check=True)
    status = update.check(mine)
    assert status.kind == "error" and "unencrypted" in status.message
