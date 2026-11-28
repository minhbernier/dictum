#!/bin/zsh
# Build + sign Dictum.app locally. Installation requires --install.
# The app must be signed with a certificate that stays the same, or macOS forgets the
# Microphone, Accessibility and Input Monitoring grants at every rebuild (an ad-hoc signature
# changes with each build). With --install and no certificate of your own, it is signed with
# this Mac's Dictum certificate, which scripts/signing-key.sh makes once (free, no Apple account).
# To use your own certificate, set DICTUM_SIGN_IDENTITY (and optionally DICTUM_BUNDLE_ID) in the
# environment or in scripts/build.local.env (untracked); DICTUM_SIGN_IDENTITY=- signs ad-hoc.
# A build without --install (CI, a look at the app) signs ad-hoc and touches no keychain.
set -euo pipefail
cd "${0:A:h}/.."

INSTALL=0
case "${1:-}" in
  "") ;;
  --install) INSTALL=1 ;;
  *) print -u2 'Usage: scripts/build-app.sh [--install]'; exit 2 ;;
esac

[[ -f scripts/build.local.env ]] && source scripts/build.local.env
# Tests define dictum_signing_key before sourcing this file, so they never touch a keychain.
(( $+functions[dictum_signing_key] )) || dictum_signing_key() { scripts/signing-key.sh; }
IDENTITY="${DICTUM_SIGN_IDENTITY:-}"
SIGNED_WITH="your certificate ($IDENTITY)"
[[ "$IDENTITY" == "-" ]] && SIGNED_WITH="ad-hoc (DICTUM_SIGN_IDENTITY=-): macOS asks for the permissions again after each rebuild"
if [[ -z "$IDENTITY" ]]; then
    IDENTITY=-
    SIGNED_WITH="ad-hoc"
    if (( INSTALL )); then
        if key="$(dictum_signing_key)" && [[ "$key" =~ '^[0-9A-Fa-f]{40}$' ]]; then
            IDENTITY="$key"
            SIGNED_WITH="this Mac's Dictum certificate, so macOS keeps the permissions when it is rebuilt"
        else
            SIGNED_WITH="ad-hoc, because this Mac's Dictum certificate could not be made: macOS asks for the permissions again after each rebuild"
        fi
    fi
fi
BUNDLE_ID="${DICTUM_BUNDLE_ID:-app.dictum.Dictum}"
APP=build/Dictum.app
DEST="$HOME/Applications/Dictum.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS"
cp macapp/Info.plist "$APP/Contents/Info.plist"
python3 - "$APP/Contents/Info.plist" "$PWD" "$BUNDLE_ID" <<'PY'
import plistlib
import sys
from pathlib import Path
path = Path(sys.argv[1])
with path.open('rb') as f:
    info = plistlib.load(f)
info['DictumRepo'] = sys.argv[2]
info['CFBundleIdentifier'] = sys.argv[3]
with path.open('wb') as f:
    plistlib.dump(info, f)
PY
# arm64 and macOS 14: what the README and Info.plist promise (the SDK default is the build Mac's macOS)
swiftc -O -target arm64-apple-macos14.0 -o "$APP/Contents/MacOS/Dictum" macapp/*.swift
# The app draws its own icon. Tests define dictum_make_icon before sourcing this file, so they
# never run an app: with swiftc a spy, the one in build/ would be what an earlier build left.
(( $+functions[dictum_make_icon] )) || dictum_make_icon() {
    local iconset
    iconset="$(mktemp -d)/AppIcon.iconset"
    "$APP/Contents/MacOS/Dictum" --make-icon "$iconset"
    mkdir -p "$APP/Contents/Resources"
    iconutil -c icns -o "$APP/Contents/Resources/AppIcon.icns" "$iconset"
    rm -rf "${iconset:h}"
}
dictum_make_icon
# Optional speech helper for [stt] backend = "parakeet-ane" / "apple". Off unless asked for:
# SwiftPM fetches FluidAudio (pinned in asr/Package.swift), so this step needs the network.
# The helper lives outside macapp/ on purpose: a change there rebuilds the app on `dictum update`.
# An --install over an app that already has the helper keeps that helper (see below).
HELPER_BUILT=0
if [[ -n "${DICTUM_BUILD_ANE:-}" ]]; then
    # The helper needs the Swift 6.2 toolchain (Xcode 26). Without it the app is still built and
    # signed, only without a new helper, and dictation keeps using Fluid Speech Pro (or, on an
    # --install, the helper the installed app already has: see below).
    if (cd asr && swift build -c release --arch arm64); then
        cp asr/.build/arm64-apple-macosx/release/dictum-asr "$APP/Contents/MacOS/dictum-asr"
        codesign --force --sign "$IDENTITY" --identifier "${BUNDLE_ID}.asr" "$APP/Contents/MacOS/dictum-asr"
        # FluidAudio (Apache-2.0) is linked into the helper: its licence travels with the binary.
        mkdir -p "$APP/Contents/Resources"
        cp asr/.build/checkouts/FluidAudio/LICENSE "$APP/Contents/Resources/FluidAudio-LICENSE" \
            || echo "warning: FluidAudio's LICENSE was not copied into the bundle" >&2
        HELPER_BUILT=1
    else
        echo "speech helper not built (it needs Xcode 26 / Swift 6.2); the app is built without a new one" >&2
    fi
fi
if (( ! HELPER_BUILT && INSTALL )) && [[ -x "$DEST/Contents/MacOS/dictum-asr" ]]; then
    # The installed app already has the helper (an update, install.sh run again, or a helper
    # rebuild that just failed): carry it over as it is, with its licence and with no network.
    # Rebuild it with DICTUM_BUILD_ANE=1 to pick up newer helper code.
    cp "$DEST/Contents/MacOS/dictum-asr" "$APP/Contents/MacOS/dictum-asr"
    codesign --force --sign "$IDENTITY" --identifier "${BUNDLE_ID}.asr" "$APP/Contents/MacOS/dictum-asr"
    if [[ -f "$DEST/Contents/Resources/FluidAudio-LICENSE" ]]; then
        mkdir -p "$APP/Contents/Resources"
        cp "$DEST/Contents/Resources/FluidAudio-LICENSE" "$APP/Contents/Resources/FluidAudio-LICENSE"
    fi
fi
codesign --force --sign "$IDENTITY" --identifier "$BUNDLE_ID" "$APP"
codesign --verify --strict "$APP"

if (( ! INSTALL )); then
    echo "built $PWD/$APP (not installed)"
    exit 0
fi

mkdir -p "$HOME/Applications"
rm -rf "$DEST.new"
cp -R "$APP" "$DEST.new"     # copy beside it first: a failed copy never leaves no app at all
rm -rf "$DEST"
mv "$DEST.new" "$DEST"
echo "installed $DEST"
codesign -d -r- "$DEST" 2>&1 | grep designated
echo "signed with $SIGNED_WITH"
