"""Exercise the shell control flow with all build/install mutations replaced by spies."""
from pathlib import Path
import subprocess
import tempfile

# Every helper below replaces scripts/signing-key.sh, so no test ever creates a real keychain or
# changes the keychain search list. A plain build must not ask for the key at all.
NO_KEY_SPY = 'function dictum_signing_key(){ print -u2 -r -- "SIGNING-KEY-ASKED"; return 1; }'
FAKE_SHA1 = 'AB' * 20
KEY_SPY = f'function dictum_signing_key(){{ print -u2 -r -- "SIGNING-KEY-ASKED"; print -r -- {FAKE_SHA1}; }}'
# The icon step runs the app the build has just made, so every helper replaces it too.
ICON_SPY = 'function dictum_make_icon(){ print -r -- "MAKE-ICON"; }'
SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/build-app.sh'


def _tree(tmp, leftover=None):
    """build-app.sh copied into an empty folder, which is where every helper runs it, so no run
    sees the checkout's own build/ or scripts/build.local.env. 2026-11-23 these tests ran the
    script inside the real checkout: swiftc (a spy) built nothing, so the icon step ran the
    build/Dictum.app an earlier build had left there, a Nov 20 app that did not know
    --make-icon. It started a second Dictum next to the live one and the go-live run stalled.
    With `leftover` the tree gets such an app, which writes to that file if it is ever run."""
    root = Path(tmp) / 'tree'
    (root / 'scripts').mkdir(parents=True)
    (root / 'macapp').mkdir()
    (root / 'macapp/App.swift').write_text('')      # swiftc is a spy; the glob only needs a match
    (root / 'asr').mkdir()                          # so the helper build (a spy too) can cd there
    (root / 'scripts/build-app.sh').write_text(SCRIPT.read_text())
    if leftover:
        app = root / 'build/Dictum.app/Contents/MacOS/Dictum'
        app.parent.mkdir(parents=True)
        app.write_text(f"#!/bin/sh\necho \"$*\" >> '{leftover}'\n")
        app.chmod(0o755)
    return root / 'scripts/build-app.sh'


def _run(args, env_line='', swift='print -r -- "SWIFT $*"', key_spy=NO_KEY_SPY, tmp=None, leftover=None):
    """`source build-app.sh <args>` from a copy in an empty folder (see _tree), with every build,
    copy, remove, signing and icon step replaced by a spy. Returns the finished process."""
    spies = f'''
{env_line}
function rm(){{ print -r -- "REMOVE $*"; }}
function mkdir(){{ :; }}
function cp(){{ print -r -- "COPY $*"; }}
function mv(){{ :; }}
function swiftc(){{ :; }}
function swift(){{ {swift}; }}
function codesign(){{ print -r -- "CODESIGN $*"; print designated; }}
function python3(){{ cat >/dev/null; }}
{key_spy}
{ICON_SPY}
source "$1" {args}
'''
    with tempfile.TemporaryDirectory() as own:
        script = _tree(tmp or own, leftover)
        return subprocess.run(['/bin/zsh', '-c', spies, 'audit-build', str(script)],
                              capture_output=True, text=True, check=True)


def test_default_build_does_not_replace_installed_app():
    out = run_build()
    assert '/Applications/Dictum.app' not in out, out


def test_every_build_makes_the_icon_before_it_signs_the_app():
    out = run_build()
    assert out.count('MAKE-ICON') == 1 and out.index('MAKE-ICON') < out.index('CODESIGN --force'), out


def test_an_app_an_earlier_build_left_in_build_is_never_run(tmp_path):
    ran = tmp_path / 'ran'
    run_build(leftover=ran)
    run_install(_installed_app(tmp_path, with_helper=True), leftover=ran)
    run_isolated(tmp_path, leftover=ran)
    assert not ran.exists(), ran.read_text()


def test_the_app_is_built_from_every_swift_file_for_macos_14():
    """The SDK's default target is the build Mac's own macOS: 2026-11-21 the installed launcher
    said minos 26.0, so it could not open on the macOS 14 and 15 the README promises."""
    script = (Path(__file__).resolve().parents[1] / 'scripts/build-app.sh').read_text()
    assert '-target arm64-apple-macos14.0' in script and 'macapp/*.swift' in script
    plist = (Path(__file__).resolve().parents[1] / 'macapp/Info.plist').read_text()
    assert '<string>14.0</string>' in plist and 'CFBundleIconFile' in plist


def run_build(env_line='', swift='print -r -- "SWIFT $*"', leftover=None):
    return _run('""', env_line, swift, leftover=leftover).stdout


def test_default_build_never_touches_swiftpm_or_the_helper():
    out = run_build()
    assert 'SWIFT' not in out and 'dictum-asr' not in out, out


def test_helper_is_built_and_signed_before_the_app_only_when_asked_for():
    out = run_build('export DICTUM_BUILD_ANE=1')
    assert 'SWIFT build -c release --arch arm64' in out
    # Find the two signing lines by what they sign, not by the identity or bundle id, which
    # DICTUM_SIGN_IDENTITY and DICTUM_BUNDLE_ID in the environment may change.
    sign = [line for line in out.splitlines() if line.startswith('CODESIGN --force')]
    helper = next(i for i, line in enumerate(sign) if 'dictum-asr' in line)
    app = next(i for i, line in enumerate(sign) if line.endswith(' build/Dictum.app'))
    assert helper < app, sign
    assert '/Applications/Dictum.app' not in out


def test_the_speech_helper_lives_outside_the_launcher_sources():
    """`dictum update` (update.LAUNCHER_PATHS) and install.sh (the HEAD:macapp stamp) rebuild the
    app whenever anything under macapp/ changes, and macOS then forgets an ad-hoc signed app's
    permissions. The optional dictum-asr helper is not part of the app unless asked for, so a
    change to it must never count as a launcher change."""
    from dictum import update

    root = Path(__file__).resolve().parents[1]
    assert 'macapp' in update.LAUNCHER_PATHS
    assert (root / 'asr/Package.swift').exists() and not list((root / 'macapp').rglob('Package.swift'))
    assert '(cd asr && swift build' in (root / 'scripts/build-app.sh').read_text()


def test_the_helper_bundle_carries_fluidaudios_licence():
    out = run_build('export DICTUM_BUILD_ANE=1')
    assert 'COPY asr/.build/checkouts/FluidAudio/LICENSE' in out and 'FluidAudio-LICENSE' in out
    assert 'FluidAudio-LICENSE' not in run_build()


def test_a_failed_helper_build_still_builds_and_signs_the_app():
    out = run_build('export DICTUM_BUILD_ANE=1', swift='return 1')
    assert 'dictum-asr' not in out and 'FluidAudio-LICENSE' not in out
    assert any(x.endswith('build/Dictum.app') for x in out.splitlines() if x.startswith('CODESIGN'))


def test_the_helper_package_builds_with_xcode_16_and_the_apple_engine_is_guarded():
    asr = Path(__file__).resolve().parents[1] / 'asr'
    old, new = (asr / 'Package.swift').read_text(), (asr / 'Package@swift-6.2.swift').read_text()
    assert old.startswith('// swift-tools-version: 6.0') and 'traits' not in old.replace('`traits: []`', '')
    assert new.startswith('// swift-tools-version: 6.2') and 'traits: []' in new
    apple = (asr / 'Sources/dictum-asr/AppleEngine.swift').read_text()
    assert '#if compiler(>=6.2)' in apple and 'func makeAppleEngine' in apple.split('#else')[1]


def _installed_app(tmp_path, with_helper):
    macos = tmp_path / 'Applications/Dictum.app/Contents/MacOS'
    macos.mkdir(parents=True)
    (macos / 'Dictum').write_text('x')
    if with_helper:
        (macos / 'dictum-asr').write_text('#!/bin/sh\n')
        (macos / 'dictum-asr').chmod(0o755)
    return f'export HOME={tmp_path}; export DICTUM_TEST_INSTALL=1'


def run_install(env_line, swift='print -r -- "SWIFT $*"', leftover=None):
    """Like run_build, but `--install`: every copy, remove and codesign is a spy."""
    return _run('--install', env_line, swift, KEY_SPY, leftover=leftover).stdout


def test_an_install_over_an_app_that_has_the_helper_keeps_it_without_the_network(tmp_path):
    out = run_install(_installed_app(tmp_path, with_helper=True))
    assert f'COPY {tmp_path}/Applications/Dictum.app/Contents/MacOS/dictum-asr build/Dictum.app/Contents/MacOS/dictum-asr' in out
    assert 'SWIFT' not in out                       # carried over, not rebuilt: no SwiftPM fetch
    helper, app = _signing_order(out)               # signed as <bundle ID>.asr, before the app
    assert helper < app


def test_an_install_over_an_app_without_the_helper_adds_none(tmp_path):
    out = run_install(_installed_app(tmp_path, with_helper=False))
    assert 'dictum-asr' not in out and 'SWIFT' not in out


def test_a_build_that_is_not_an_install_never_copies_the_installed_helper(tmp_path):
    out = run_build(_installed_app(tmp_path, with_helper=True))
    assert 'dictum-asr' not in out


def _signing_order(out):
    """(helper, app): where the helper's and the app's codesign calls come, found by what they
    sign, not by the identity, which DICTUM_SIGN_IDENTITY in the environment may set. The
    helper is signed as the app's bundle ID plus .asr."""
    sign = [line.split() for line in out.splitlines() if line.startswith('CODESIGN --force')]
    app = next(i for i, words in enumerate(sign) if words[-1] == 'build/Dictum.app')
    helper = next(i for i, words in enumerate(sign) if words[-1].endswith('/dictum-asr'))
    ident = lambda words: words[words.index('--identifier') + 1]      # noqa: E731
    assert ident(sign[helper]) == ident(sign[app]) + '.asr', sign
    return helper, app


def test_a_carried_over_helper_keeps_its_licence(tmp_path):
    env = _installed_app(tmp_path, with_helper=True)
    resources = tmp_path / 'Applications/Dictum.app/Contents/Resources'
    resources.mkdir()
    (resources / 'FluidAudio-LICENSE').write_text('Apache-2.0')
    out = run_install(env)
    assert f'COPY {resources}/FluidAudio-LICENSE build/Dictum.app/Contents/Resources/FluidAudio-LICENSE' in out


def test_a_failed_helper_rebuild_on_install_keeps_the_installed_helper(tmp_path):
    out = run_install(_installed_app(tmp_path, with_helper=True) + '; export DICTUM_BUILD_ANE=1', swift='return 1')
    assert f'COPY {tmp_path}/Applications/Dictum.app/Contents/MacOS/dictum-asr build/Dictum.app/Contents/MacOS/dictum-asr' in out
    helper, app = _signing_order(out)
    assert helper < app


def test_a_helper_rebuilt_on_install_replaces_the_installed_copy(tmp_path):
    out = run_install(_installed_app(tmp_path, with_helper=True) + '; export DICTUM_BUILD_ANE=1')
    assert 'COPY asr/.build/arm64-apple-macosx/release/dictum-asr build/Dictum.app/Contents/MacOS/dictum-asr' in out
    assert f'COPY {tmp_path}/Applications/Dictum.app/Contents/MacOS/dictum-asr' not in out


def run_isolated(tmp_path, args='--install', env_line='', key_spy=KEY_SPY, leftover=None):
    """With HOME in tmp_path and, like every helper, no scripts/build.local.env (a real
    checkout's own file) to choose the identity. Returns the finished process (stdout and stderr)."""
    return _run(args, f'export HOME={tmp_path}\n{env_line}', ':', key_spy, tmp_path, leftover)


def _identities(out):
    """The identity of every codesign --force call (the word after --sign)."""
    return [line.split()[line.split().index('--sign') + 1]
            for line in out.splitlines() if line.startswith('CODESIGN --force')]


def test_an_install_without_a_certificate_signs_with_this_macs_dictum_certificate(tmp_path):
    """A stranger's install: no build.local.env. An ad-hoc signature changes with every build,
    and macOS then forgets the Microphone, Accessibility and Input Monitoring grants."""
    r = run_isolated(tmp_path, env_line='export DICTUM_BUILD_ANE=1')
    ids = _identities(r.stdout)
    assert len(ids) == 2 and set(ids) == {FAKE_SHA1}, r.stdout      # the helper and the app
    assert "signed with this Mac's Dictum certificate" in r.stdout
    assert r.stderr.count('SIGNING-KEY-ASKED') == 1


def test_a_build_that_is_not_an_install_asks_for_no_certificate(tmp_path):
    r = run_isolated(tmp_path, args='""', key_spy=NO_KEY_SPY)
    assert set(_identities(r.stdout)) == {'-'} and 'SIGNING-KEY-ASKED' not in r.stderr


def test_an_explicit_ad_hoc_choice_is_kept_and_makes_no_certificate(tmp_path):
    r = run_isolated(tmp_path, env_line='export DICTUM_SIGN_IDENTITY=-', key_spy=NO_KEY_SPY)
    assert set(_identities(r.stdout)) == {'-'} and 'SIGNING-KEY-ASKED' not in r.stderr
    assert 'signed with ad-hoc (DICTUM_SIGN_IDENTITY=-)' in r.stdout


def test_your_own_certificate_is_used_and_no_other_is_made(tmp_path):
    r = run_isolated(tmp_path, env_line='export DICTUM_SIGN_IDENTITY=Mine', key_spy=NO_KEY_SPY)
    assert set(_identities(r.stdout)) == {'Mine'} and 'SIGNING-KEY-ASKED' not in r.stderr


def test_a_certificate_that_cannot_be_made_signs_ad_hoc_and_says_so(tmp_path):
    r = run_isolated(tmp_path, key_spy='function dictum_signing_key(){ return 1; }')
    assert set(_identities(r.stdout)) == {'-'}
    assert "signed with ad-hoc, because this Mac's Dictum certificate could not be made" in r.stdout


def test_anything_but_a_fingerprint_from_the_key_helper_is_never_used(tmp_path):
    r = run_isolated(tmp_path, key_spy='function dictum_signing_key(){ print -r -- "an error message"; }')
    assert set(_identities(r.stdout)) == {'-'}, r.stdout
