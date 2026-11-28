"""scripts/signing-key.sh: this Mac's own Dictum signing certificate.

A fake `security` keeps the keychain state in files and a fake openssl writes stand-in files, so
these tests never create a real keychain or change the real keychain search list. The one test
that does use the real tools is opt-in (DICTUM_REAL_KEYCHAIN_TEST=1) and puts the list back.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/signing-key.sh'
SHA1 = 'C0FFEE' + '0' * 34
LOGIN = '/Users/someone/Library/Keychains/login.keychain-db'

FAKE_SECURITY = r'''#!/bin/bash
state="$FAKE_STATE"
echo "security $*" >> "$state/log"
cmd="$1"; shift
case "$cmd" in
  find-certificate)
    kc="${@: -1}"
    if [ "$1" = "-a" ]; then                      # every certificate in the keychain
      [ -f "$kc.cert" ] || [ -f "$kc.othercert" ] || exit 44
      echo 'keychain: "'"$kc"'"'; exit 0
    fi
    [ -f "$kc.cert" ] || exit 44
    echo "SHA-256 hash: $(printf 'A%.0s' {1..64})"
    echo "SHA-1 hash: $(cat "$kc.cert")" ;;
  list-keychains)
    if [ "$3" = "-s" ]; then shift 3; : > "$state/list"; for k in "$@"; do echo "$k" >> "$state/list"; done
    else [ -n "$FAIL_LIST" ] && exit 1; while IFS= read -r k; do echo "    \"$k\""; done < "$state/list"; fi ;;
  create-keychain)
    kc="${@: -1}"; [ -n "$FAIL_CREATE" ] && exit 1
    touch "$kc"; echo "$kc" >> "$state/list" ;;
  import)
    [ -n "$FAIL_IMPORT" ] && exit 1
    kc=""; while [ $# -gt 0 ]; do [ "$1" = "-k" ] && kc="$2"; shift; done
    echo "$FAKE_SHA1" > "$kc.cert" ;;
  delete-keychain)
    kc="${@: -1}"; rm -f "$kc" "$kc.cert" "$kc.othercert"
    grep -vxF "$kc" "$state/list" > "$state/list.new" || true; mv "$state/list.new" "$state/list" ;;
  set-keychain-settings|unlock-keychain|set-key-partition-list) ;;
  *) echo "unexpected security $cmd" >&2; exit 9 ;;
esac
'''

FAKE_OPENSSL = r'''#!/bin/bash
echo "openssl $*" >> "$FAKE_STATE/log"
prev=""
for a in "$@"; do
  case "$prev" in -keyout|-out) echo stand-in > "$a"; [ "$prev" = -keyout ] && echo "$a" > "$FAKE_STATE/keyfile" ;; -config) cp "$a" "$FAKE_STATE/cert.cnf" ;; esac
  prev="$a"
done
[ "$1" = rand ] && echo 0123456789abcdef0123456789abcdef
exit 0
'''


@pytest.fixture
def world(tmp_path):
    state = tmp_path / 'state'
    bin_dir = tmp_path / 'bin'
    state.mkdir()
    bin_dir.mkdir()
    (state / 'list').write_text(LOGIN + '\n')
    for name, body in (('security', FAKE_SECURITY), ('openssl', FAKE_OPENSSL)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    keychain = tmp_path / 'Library/Keychains/dictum-signing.keychain-db'
    keychain.parent.mkdir(parents=True)

    class World:
        kc = keychain

        def run(self, **extra):
            env = {k: v for k, v in os.environ.items() if k != 'DICTUM_SIGNING_KEYCHAIN'}
            env.update({'PATH': f'{bin_dir}:/usr/bin:/bin', 'HOME': str(tmp_path),
                        'FAKE_STATE': str(state), 'FAKE_SHA1': SHA1,
                        'DICTUM_OPENSSL': str(bin_dir / 'openssl'), **extra})
            return subprocess.run([str(SCRIPT)], capture_output=True, text=True, env=env, timeout=30, check=False)

        def log(self):
            return (state / 'log').read_text().splitlines() if (state / 'log').exists() else []

        def search_list(self):
            return (state / 'list').read_text().splitlines()

        def set_search_list(self, paths):
            (state / 'list').write_text(''.join(p + '\n' for p in paths))

        def keyfile(self):
            return Path((state / 'keyfile').read_text().strip())

        def cnf(self):
            return (state / 'cert.cnf').read_text()

    return World()


def test_the_first_run_makes_the_certificate_and_prints_only_its_sha1(world):
    r = world.run()
    assert r.returncode == 0, r.stderr
    assert r.stdout == SHA1 + '\n'
    log = world.log()
    assert f'security create-keychain -p  {world.kc}' in log           # no password, on purpose
    imp = next(line for line in log if line.startswith('security import'))
    assert '-T /usr/bin/codesign' in imp
    assert any(line.startswith('security set-key-partition-list -S apple-tool:,apple:,codesign:') for line in log)
    assert world.search_list() == [LOGIN, str(world.kc)]


def test_the_certificate_is_for_code_signing_only(world):
    world.run()
    cnf = world.cnf()
    assert 'extendedKeyUsage = critical, codeSigning' in cnf
    assert 'basicConstraints = critical, CA:false' in cnf
    assert 'CN = Dictum Local Signing' in cnf


def test_the_private_key_file_is_gone_after_the_run(world):
    world.run()
    assert not world.keyfile().exists()
    assert not world.keyfile().parent.exists()


def test_a_second_run_reuses_the_certificate(world):
    world.run()
    mark = len(world.log())
    r = world.run()
    again = world.log()[mark:]
    assert r.stdout == SHA1 + '\n'
    assert not any(line.split()[1] in ('create-keychain', 'import') for line in again), again
    assert not any(line.startswith('openssl') for line in again)
    assert any(line.startswith('security unlock-keychain') for line in again)
    assert world.search_list() == [LOGIN, str(world.kc)]


def test_a_keychain_taken_off_the_search_list_is_put_back_and_the_rest_kept(world):
    """codesign only looks in keychains on the search list. Putting ours back keeps every other
    entry, in order, including a path with a space in it."""
    world.run()
    other = '/Users/someone/My Keys/other.keychain-db'
    world.set_search_list([LOGIN, other])
    r = world.run()
    assert r.returncode == 0, r.stderr
    assert world.search_list() == [LOGIN, other, str(world.kc)]


def test_a_failed_import_leaves_no_keychain_behind_and_prints_nothing(world):
    r = world.run(FAIL_IMPORT='1')
    assert r.returncode == 1 and r.stdout == ''
    assert 'could not import' in r.stderr
    assert not world.kc.exists()
    assert f'security delete-keychain {world.kc}' in world.log()
    assert world.search_list() == [LOGIN]


def test_a_half_made_keychain_at_dictums_path_is_made_again(world):
    """A run killed between create-keychain and the import leaves a keychain with no certificate.
    Left alone, every later build would fall back to ad-hoc for good."""
    world.kc.write_text('left by a killed run')
    r = world.run()
    assert r.returncode == 0 and r.stdout == SHA1 + '\n', r.stderr
    log = world.log()
    assert log.index(f'security delete-keychain {world.kc}') < log.index(f'security create-keychain -p  {world.kc}')


def test_a_keychain_at_dictums_path_holding_other_certificates_is_never_deleted(world):
    world.kc.write_text('someone else made this')
    Path(str(world.kc) + '.othercert').write_text('theirs')
    r = world.run()
    assert r.returncode == 1 and r.stdout == ''
    assert 'security delete-keychain' in r.stderr                       # tells you how, never does it
    assert world.kc.exists()
    assert not any(line.startswith('security delete-keychain') for line in world.log())


def test_a_keychain_elsewhere_without_the_certificate_is_never_deleted(world, tmp_path):
    other = tmp_path / 'elsewhere.keychain-db'
    other.write_text('not made by Dictum')
    r = world.run(DICTUM_SIGNING_KEYCHAIN=str(other))
    assert r.returncode == 1 and r.stdout == ''
    assert other.exists()
    assert not any(line.split()[1] in ('delete-keychain', 'create-keychain') for line in world.log())


def test_a_keychain_that_cannot_be_created_prints_nothing(world):
    r = world.run(FAIL_CREATE='1')
    assert r.returncode == 1 and r.stdout == ''
    assert not any(line.startswith('security import') for line in world.log())


def test_an_empty_search_list_is_never_replaced_by_dictums_keychain_alone(world):
    """Setting the list to Dictum's keychain alone would hide the login keychain from every app.
    (Making the keychain adds it to the list by itself, as the real create-keychain does, so this
    is about a later run.)"""
    world.run()
    world.set_search_list([])
    r = world.run()
    assert r.returncode == 1 and r.stdout == ''
    assert world.search_list() == []
    assert not any(line.startswith('security list-keychains -d user -s') for line in world.log())


def test_a_search_list_that_cannot_be_read_is_never_changed(world):
    r = world.run(FAIL_LIST='1')
    assert r.returncode == 1 and r.stdout == ''
    assert world.search_list() == [LOGIN]
    assert not any(line.startswith('security list-keychains -d user -s') for line in world.log())


def test_the_keychain_listed_through_a_symlink_is_not_added_twice(world, tmp_path):
    world.run()
    link = tmp_path / 'link'
    link.symlink_to(world.kc.parent)
    world.set_search_list([LOGIN, str(link / world.kc.name)])
    mark = len(world.log())
    r = world.run()
    assert r.returncode == 0, r.stderr
    assert not any(line.startswith('security list-keychains -d user -s') for line in world.log()[mark:])


def test_codesign_is_given_the_key_on_every_run(world):
    """The partition list is set again each time, so a run killed before that step can't leave
    codesign asking for a password later."""
    world.run()
    mark = len(world.log())
    world.run()
    assert any(line.startswith('security set-key-partition-list') for line in world.log()[mark:])


@pytest.mark.skipif(os.environ.get('DICTUM_REAL_KEYCHAIN_TEST') != '1',
                    reason='uses the real security and codesign tools; set DICTUM_REAL_KEYCHAIN_TEST=1')
def test_real_tools_a_rebuilt_app_keeps_the_same_signing_requirement(tmp_path):
    """What TCC compares: the designated requirement. With this certificate it names the
    certificate, not the build, so it stays the same when the app is rebuilt."""
    before = subprocess.run(['security', 'list-keychains', '-d', 'user'], capture_output=True, text=True, check=False).stdout
    keychain = tmp_path / 'dictum-signing-test.keychain-db'
    try:
        env = {**os.environ, 'DICTUM_SIGNING_KEYCHAIN': str(keychain)}
        sha1 = subprocess.run([str(SCRIPT)], capture_output=True, text=True, env=env, timeout=60, check=True).stdout.strip()
        app = tmp_path / 'T.app'
        (app / 'Contents/MacOS').mkdir(parents=True)
        (app / 'Contents/Info.plist').write_text(
            '<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict>'
            '<key>CFBundleIdentifier</key><string>app.dictum.SignTest</string>'
            '<key>CFBundleExecutable</key><string>T</string></dict></plist>')
        requirements = []
        for binary in ('/usr/bin/true', '/usr/bin/false'):       # two different "builds"
            shutil.copy(binary, app / 'Contents/MacOS/T')
            subprocess.run(['codesign', '--force', '--sign', sha1, '--identifier', 'app.dictum.SignTest', str(app)],
                           check=True, capture_output=True, timeout=60)
            out = subprocess.run(['codesign', '-d', '-r-', str(app)], capture_output=True, text=True, check=False).stderr
            out += subprocess.run(['codesign', '-d', '-r-', str(app)], capture_output=True, text=True, check=False).stdout
            requirements.append(next(line for line in out.splitlines() if line.startswith('designated')))
        assert requirements[0] == requirements[1]
        assert f'certificate leaf = H"{sha1.lower()}"' in requirements[0]
    finally:
        subprocess.run(['security', 'delete-keychain', str(keychain)], capture_output=True, check=False)
        after = subprocess.run(['security', 'list-keychains', '-d', 'user'], capture_output=True, text=True, check=False).stdout
        if after != before:
            paths = [line.strip().strip('"') for line in before.splitlines() if line.strip()]
            subprocess.run(['security', 'list-keychains', '-d', 'user', '-s', *paths], check=True)
