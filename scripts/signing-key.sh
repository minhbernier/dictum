#!/bin/zsh
# Make this Mac's own Dictum signing certificate (once), unlock it, and print its SHA-1.
#
# macOS ties the Microphone, Accessibility and Input Monitoring grants to the app's signing
# requirement. An ad-hoc signature changes with every build, so each rebuild of the launcher made
# macOS ask for them again. A certificate that stays the same keeps them. A paid Apple Developer ID
# does that, and so does a self-signed certificate made on this Mac, at no cost: Dictum is built
# on the Mac it runs on, so nothing here needs Apple's notarization.
#
# The certificate and its private key live in their own keychain,
# ~/Library/Keychains/dictum-signing.keychain-db, which has no password. Programs running as you
# can sign with the key, which gives them nothing they lack: they can already use Dictum's
# permissions by changing Dictum's files, including the packages in its .venv that git doesn't
# track. No trust settings are added, so macOS never trusts the certificate for anything else.
#
# stdout: the certificate's SHA-1 (codesign takes it as the identity) and nothing else.
# Exit 1, with a note on stderr and nothing on stdout, when it can't; the caller signs ad-hoc.
set -euo pipefail
umask 077

DEFAULT_KEYCHAIN="$HOME/Library/Keychains/dictum-signing.keychain-db"
KEYCHAIN="${DICTUM_SIGNING_KEYCHAIN:-$DEFAULT_KEYCHAIN}"
NAME="Dictum Local Signing"
# macOS's own LibreSSL: Homebrew's OpenSSL 3 writes .p12 files that `security import` can't read.
OPENSSL="${DICTUM_OPENSSL:-/usr/bin/openssl}"

note() { print -u2 -r -- "signing-key: $*"; }
cert_sha1() {
    security find-certificate -c "$NAME" -Z "$KEYCHAIN" 2>/dev/null | sed -n 's/^SHA-1 hash: //p' | head -n 1
}
any_certificate() { [[ -n "$(security find-certificate -a "$KEYCHAIN" 2>/dev/null || true)" ]]; }
search_list() {
    security list-keychains -d user | sed -e 's/^[[:space:]]*"//' -e 's/"[[:space:]]*$//'
}

tmp=""
created=0
cleanup() {
    local code=$?
    [[ -n "$tmp" ]] && rm -rf "$tmp"
    # Never leave a half-made keychain behind: the next build would find it and give up.
    if (( code != 0 && created )); then security delete-keychain "$KEYCHAIN" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP      # so Ctrl-C still runs cleanup (the private key file goes too)

# A keychain at Dictum's own path with no certificate at all is one a killed run left half-made.
# Make it again. Anything else that isn't ours is left alone.
if [[ -e "$KEYCHAIN" && "$KEYCHAIN" == "$DEFAULT_KEYCHAIN" && -z "$(cert_sha1 || true)" ]] && ! any_certificate; then
    note "making $KEYCHAIN again: an earlier run left it without its certificate"
    security delete-keychain "$KEYCHAIN" >/dev/null 2>&1 || rm -f "$KEYCHAIN"
fi

if [[ ! -e "$KEYCHAIN" ]]; then
    tmp="$(mktemp -d)"
    cat > "$tmp/cert.cnf" <<EOF
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = $NAME
[ext]
basicConstraints = critical, CA:false
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
subjectKeyIdentifier = hash
EOF
    "$OPENSSL" req -x509 -newkey rsa:2048 -nodes -days 7300 -config "$tmp/cert.cnf" \
        -keyout "$tmp/key.pem" -out "$tmp/cert.pem" >/dev/null 2>&1 \
        || { note "openssl could not make the certificate"; exit 1; }
    pass="$("$OPENSSL" rand -hex 16)"     # only protects the .p12 on its way into the keychain
    "$OPENSSL" pkcs12 -export -inkey "$tmp/key.pem" -in "$tmp/cert.pem" -name "$NAME" \
        -out "$tmp/id.p12" -passout "pass:$pass" >/dev/null 2>&1 \
        || { note "openssl could not package the certificate"; exit 1; }
    security create-keychain -p "" "$KEYCHAIN" >/dev/null 2>&1 \
        || { note "could not create $KEYCHAIN"; exit 1; }
    created=1
    security set-keychain-settings "$KEYCHAIN" || { note "could not turn off locking for $KEYCHAIN"; exit 1; }
    security unlock-keychain -p "" "$KEYCHAIN" || { note "could not unlock $KEYCHAIN"; exit 1; }
    # -T and the partition list (set below, on every run) let codesign use the key without a prompt.
    security import "$tmp/id.p12" -k "$KEYCHAIN" -P "$pass" -T /usr/bin/codesign >/dev/null 2>&1 \
        || { note "could not import the certificate into $KEYCHAIN"; exit 1; }
    rm -rf "$tmp"; tmp=""
fi

sha1="$(cert_sha1 || true)"
if [[ -z "$sha1" ]]; then
    note "$KEYCHAIN has no \"$NAME\" certificate. Delete it with: security delete-keychain $KEYCHAIN"
    exit 1
fi

# codesign only finds identities in keychains on the user's search list. Change that list only
# when it read back cleanly and has something in it: setting it to Dictum's keychain alone would
# hide the login keychain from every app.
if ! listing="$(search_list)"; then
    note "could not read the keychain search list"; exit 1
fi
current=("${(@f)listing}")
current=(${current:#})
if (( ${#current} == 0 )); then
    note "the keychain search list came back empty, so it was left alone"; exit 1
fi
on_list=0
for k in "${current[@]}"; do [[ "${k:A}" == "${KEYCHAIN:A}" ]] && on_list=1; done
if (( ! on_list )); then
    security list-keychains -d user -s "${current[@]}" "$KEYCHAIN" \
        || { note "could not add $KEYCHAIN to the keychain search list"; exit 1; }
fi
security unlock-keychain -p "" "$KEYCHAIN" || { note "could not unlock $KEYCHAIN"; exit 1; }
# Every run, not only the first: a run killed between the import and this step would otherwise
# leave codesign asking for a password.
security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "" "$KEYCHAIN" >/dev/null 2>&1 \
    || { note "could not let codesign use the key"; exit 1; }
print -r -- "$sha1"
