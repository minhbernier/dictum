#!/bin/bash
# Install Dictum: one command, no sudo, safe to run again.
#
#   curl -fsSL https://raw.githubusercontent.com/minhbernier/dictum/main/scripts/install.sh | bash
#
# Prefer to read it first?  curl -fsSLO <that URL> && less install.sh && bash install.sh
#
# Options (after `bash -s --` when piped):  --dir PATH   --yes   --no-model   --login   --dry-run
# Environment: DICTUM_DIR, DICTUM_REPO_URL, DICTUM_YES=1
#
# Written for macOS's own bash 3.2: no associative arrays, no ${x,,}, no mapfile.
set -euo pipefail

REPO_URL="${DICTUM_REPO_URL:-https://github.com/minhbernier/dictum.git}"
DIR="${DICTUM_DIR:-}"
YES="${DICTUM_YES:-0}"
PULL_MODEL=1
LOGIN=0
DRY=0
MIN_OLLAMA="0.31.0"
OLLAMA_URL="http://127.0.0.1:11434"
CLT_POLL_S="${DICTUM_CLT_POLL_S:-5}"
APP="$HOME/Applications/Dictum.app"
OLLAMA_APP="${DICTUM_OLLAMA_APP:-/Applications/Ollama.app}"

say()  { printf '%s\n' "$*"; }
step() { printf '\n[%s] %s\n' "$1" "$2"; }
ok()   { printf '    ok, %s\n' "$*"; }
warn() { printf '    note: %s\n' "$*"; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

have_tty() { { : </dev/tty; } 2>/dev/null; }

# ask "question" y|n  -> 0 for yes. With --yes only the default-yes questions are accepted;
# with no terminal and no --yes the answer is always no (optional steps are skipped).
ask() {
    local question="$1" default="$2" reply=""
    if [ "$YES" = 1 ]; then [ "$default" = y ]; return; fi
    have_tty || return 1
    if [ "$default" = y ]; then printf '    %s [Y/n] ' "$question" >/dev/tty; else printf '    %s [y/N] ' "$question" >/dev/tty; fi
    read -r reply </dev/tty || return 1
    case "$reply" in
        [Yy]*) return 0 ;;
        [Nn]*) return 1 ;;
        *) [ "$default" = y ] ;;
    esac
}

# Printed here, not read back from the script file: piped through bash, $0 is not that file.
usage() {
    cat <<'USAGE'
Install Dictum in one command. Never run it with sudo. It is safe to run again.

  curl -fsSL https://raw.githubusercontent.com/minhbernier/dictum/main/scripts/install.sh | bash

Prefer to read it first?  curl -fsSLO <that URL> && less install.sh && bash install.sh

Options (after `bash -s --` when piped):  --dir PATH   --yes   --no-model   --login   --dry-run
Environment: DICTUM_DIR, DICTUM_REPO_URL, DICTUM_YES=1
USAGE
}

# version_ge A B: A >= B as version numbers (so 0.9.0 is older than 0.31.0).
version_ge() { [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -n 1)" = "$2" ]; }

# The launcher needs Swift 5.9 and the macOS 14 SDK: Command Line Tools 15 or later. Tools
# installed for macOS 12 or 13 survive an upgrade to 14 and still pass "swiftc works".
MIN_SWIFT="5.9"
swift_too_old() {
    local v
    v="$(swiftc --version 2>/dev/null | sed -n 's/.*Swift version \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
    [ -n "$v" ] && ! version_ge "$v" "$MIN_SWIFT"
}
die_old_tools() {
    die "the Command Line Tools on this Mac are too old to build Dictum's launcher (it needs Swift $MIN_SWIFT or later). Open System Settings > General > Software Update, install the newer Command Line Tools, then run this command again. If none is offered, remove /Library/Developer/CommandLineTools yourself, run xcode-select --install, then run this again."
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dir) [ $# -ge 2 ] || die "--dir needs a path"; DIR="$2"; shift 2 ;;
        --yes|-y) YES=1; shift ;;
        --no-model) PULL_MODEL=0; shift ;;
        --login) LOGIN=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1" ;;
    esac
done

# Run from inside a checkout (not piped): use that checkout.
if [ -z "$DIR" ]; then
    here="${BASH_SOURCE[0]:-}"
    if [ -n "$here" ] && [ -f "$here" ]; then
        top="$(cd "$(dirname "$here")/.." 2>/dev/null && pwd || true)"
        if [ -n "$top" ] && [ -f "$top/pyproject.toml" ] && grep -q '^name = "dictum"' "$top/pyproject.toml"; then
            DIR="$top"
        fi
    fi
fi
[ -n "$DIR" ] || DIR="$HOME/dictum"

step 0 "The plan"
cat <<PLAN
    1. Xcode Command Line Tools (needed for git and to build the launcher)
    2. uv, the Python tool Dictum uses (installed in ~/.local/bin)
    3. Dictum's code, cloned or updated in $DIR
    4. Dictum's Python environment (uv sync)
    5. The launcher, $APP (only built or rebuilt when it must be)
    6. Ollama and the cleanup model (about 9.5 GB; 4.3 GB with under 24 GB of memory; none with
       under 12 GB, where Dictum cleans by rules alone)
    7. The speech model (about 0.8 GB, downloaded once)
    8. Optional: start Dictum at login
    9. Open Dictum
    No sudo. Nothing is written outside your home folder, except what Apple's installer
    and Ollama's installer do themselves when you run them.
PLAN

[ "$(uname -s)" = Darwin ] || die "Dictum runs on macOS only."
if [ "$(uname -m)" != arm64 ]; then
    # An M-series Mac reports x86_64 to a Terminal (or shell) running under Rosetta, and
    # everything the installer then builds would be for Intel.
    if [ "$(sysctl -in hw.optional.arm64 2>/dev/null || true)" = 1 ]; then
        die "this Terminal runs under Rosetta, so it reports x86_64, but the Mac is Apple Silicon. Turn off \"Open using Rosetta\" in Terminal's Get Info (Finder, Applications, Utilities), open a new window and run the install command again, or end it with | arch -arm64 bash in place of | bash (for a downloaded copy: arch -arm64 bash install.sh)."
    fi
    die "Dictum needs an Apple Silicon Mac (this one reports $(uname -m))."
fi
macos="$(sw_vers -productVersion)"
version_ge "$macos" 14 || die "Dictum needs macOS 14 or later (this is $macos)."
[ "$(id -u)" != 0 ] || die "Do not run this as root or with sudo. It only needs your own account."

if [ "$DRY" = 1 ]; then
    say ""
    say "Dry run: nothing was changed."
    exit 0
fi

step 1 "Xcode Command Line Tools"
if xcode-select -p >/dev/null 2>&1 && swiftc --version >/dev/null 2>&1; then
    swift_too_old && die_old_tools
    ok "already done"
else
    say "    opening Apple's installer; click Install in the window that appears"
    xcode-select --install >/dev/null 2>&1 || true
    waited=0
    until xcode-select -p >/dev/null 2>&1; do
        if [ "$waited" -ge 1200 ]; then die "finish the Command Line Tools installer, then run this command again."; fi
        sleep "$CLT_POLL_S"; waited=$((waited + CLT_POLL_S))
    done
    swiftc --version >/dev/null 2>&1 || die "swiftc does not work: reinstall the Command Line Tools (Software Update, or remove /Library/Developer/CommandLineTools yourself and run xcode-select --install), then run this again."
    swift_too_old && die_old_tools
    ok "installed"
fi

step 2 "uv"
export PATH="$HOME/.local/bin:$PATH"
if command -v uv >/dev/null 2>&1; then
    ok "already done"
else
    say "    installing uv from astral.sh (it adds ~/.local/bin to your shell profile)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    command -v uv >/dev/null 2>&1 || die "uv did not install; see https://docs.astral.sh/uv/"
    ok "installed"
fi

step 3 "Dictum's code in $DIR"
if [ ! -e "$DIR" ]; then
    GIT_TERMINAL_PROMPT=0 git clone "$REPO_URL" "$DIR" || die "could not clone $REPO_URL (the repository may still be private)."
    ok "cloned"
else
    [ -d "$DIR/.git" ] || [ -f "$DIR/.git" ] || die "$DIR exists and is not a Dictum checkout; leaving it alone. Use --dir with another path."
    origin="$(git -C "$DIR" remote get-url origin 2>/dev/null || true)"
    case "$origin" in
        *minhbernier/dictum*) ;;
        *) if [ "${origin%.git}" != "${REPO_URL%.git}" ] || [ -z "$origin" ]; then
               die "$DIR is a git folder but not Dictum's; leaving it alone. Use --dir with another path."
           fi ;;
    esac
    if [ -n "$(git -C "$DIR" status --porcelain --untracked-files=no)" ]; then
        warn "you have local changes in $DIR, so it was not updated"
    elif GIT_TERMINAL_PROMPT=0 git -C "$DIR" fetch --quiet origin 2>/dev/null; then
        if git -C "$DIR" merge --ff-only --quiet '@{u}' 2>/dev/null; then
            ok "up to date"
        else
            warn "could not fast-forward $DIR (it has commits of its own or no upstream); left as it is"
        fi
    else
        warn "could not reach the remote; using the copy you have"
    fi
fi

# uv sync is exact: it removes extras it is not given. Keep the add-ons this checkout already has.
DIR="$(cd "$DIR" && pwd -P)"
has_pkg() { local d; for d in "$DIR"/.venv/lib/python*/site-packages/"$1"; do [ -e "$d" ] && return 0; done; return 1; }
EXTRA_FLAGS=""
if has_pkg claude_agent_sdk || has_pkg anthropic; then EXTRA_FLAGS="$EXTRA_FLAGS --extra claude"; fi
if has_pkg pywhispercpp; then EXTRA_FLAGS="$EXTRA_FLAGS --extra whisper"; fi

step 4 "Python environment"
# shellcheck disable=SC2086
( cd "$DIR" && uv sync $EXTRA_FLAGS )
ok "synced${EXTRA_FLAGS:+ (kept:$EXTRA_FLAGS)}"
PY="$DIR/.venv/bin/python"
# `dictum check`, `dictum update` and friends are typed in a terminal: put the command where
# the shell already looks (uv's folder). A file of that name that is not ours stays.
if [ -x "$DIR/.venv/bin/dictum" ] && { [ -L "$HOME/.local/bin/dictum" ] || [ ! -e "$HOME/.local/bin/dictum" ]; }; then
    mkdir -p "$HOME/.local/bin" && ln -sf "$DIR/.venv/bin/dictum" "$HOME/.local/bin/dictum" || true
fi

step 5 "Launcher"
tree="$(git -C "$DIR" rev-parse HEAD:macapp 2>/dev/null || echo unknown)"
stamp="$(cat "$DIR/build/.launcher-tree" 2>/dev/null || true)"
installed_repo=""
[ -d "$APP" ] && installed_repo="$(/usr/bin/plutil -extract DictumRepo raw "$APP/Contents/Info.plist" 2>/dev/null || true)"
if [ -d "$APP" ] && [ "$tree" = "$stamp" ] && [ "$installed_repo" = "$DIR" ]; then
    ok "already done"
elif pgrep -f 'Dictum.app/Contents/MacOS/Dictum' >/dev/null 2>&1; then
    warn "Dictum is running; quit it from its menu, then run this again to update the launcher"
else
    if ! ( cd "$DIR" && scripts/build-app.sh --install ); then
        die "the launcher did not build (the errors are above). If they mention Swift or the macOS SDK, update the Command Line Tools in Software Update, then run this command again."
    fi
    mkdir -p "$DIR/build"
    printf '%s\n' "$tree" > "$DIR/build/.launcher-tree"
    ok "built"
fi

step 6 "Ollama and the cleanup model"
# What to set up: an explicit [cleanup] local_model in an existing config.toml wins ("" = rules
# only); otherwise the memory of this Mac decides (under 12 GB: no model, 12 to 24 GB: the small
# one). Reading the file never creates or changes it. An empty answer is a decision; only a
# failed lookup falls back to the big model.
model=""; rules_only=0; model_source=default
mem="$(sysctl -n hw.memsize 2>/dev/null || true)"
case "$mem" in ''|*[!0-9]*) mem="" ;; esac
if lookup="$("$PY" -c 'import sys; from dictum.config import install_local_model; m, s = install_local_model(int(sys.argv[1]) if len(sys.argv) > 1 else None); print(m); print(s)' $mem 2>/dev/null)"; then
    { IFS= read -r model || true; IFS= read -r model_source || true; } <<EOF_LOOKUP
$lookup
EOF_LOOKUP
    [ -n "$model" ] || rules_only=1
else
    model="gemma4:e4b-mlx"
fi
if [ "$model_source" = unreadable ]; then
    warn "~/.config/dictum/config.toml can't be read, so the memory of this Mac decides the model (fix the file; this changes nothing in it)"
fi
if [ "$rules_only" = 1 ]; then
    if [ "$model_source" = config ]; then
        ok "no cleanup model: [cleanup] local_model in ~/.config/dictum/config.toml is empty"
    else
        ok "no cleanup model: this Mac has under 12 GB of memory, and a model next to Dictum would make it swap"
    fi
    say "    Dictum cleans by rules (fillers, your dictionary, formatting); on the dictations we measured, a"
    say "    small model fixed only a few more words than the rules."
    say "    To add one later: install Ollama, run 'ollama pull gemma4:e2b-it-qat', and put that name in"
    say "    [cleanup] local_model in ~/.config/dictum/config.toml."
else
ollama_bin=""
if command -v ollama >/dev/null 2>&1; then ollama_bin="$(command -v ollama)"
elif [ -x "$OLLAMA_APP/Contents/Resources/ollama" ]; then ollama_bin="$OLLAMA_APP/Contents/Resources/ollama"; fi
if [ -z "$ollama_bin" ]; then
    warn "Ollama is not installed: get it at https://ollama.com/download"
    if command -v brew >/dev/null 2>&1; then
        if ask "Install it now with 'brew install --cask ollama'?" n; then brew install --cask ollama || warn "brew could not install it"; fi
    fi
    command -v ollama >/dev/null 2>&1 && ollama_bin="$(command -v ollama)"
    [ -n "$ollama_bin" ] || say "    Dictum works with rules-only cleanup until Ollama is installed; run this again after."
fi
if [ -n "$ollama_bin" ]; then
    api_version() { curl -fsS --noproxy 127.0.0.1 --max-time 2 "$OLLAMA_URL/api/version" 2>/dev/null | sed -n 's/.*"version" *: *"\([^"]*\)".*/\1/p'; }
    ov="$(api_version || true)"
    if [ -z "$ov" ]; then
        if [ -d "$OLLAMA_APP" ]; then open -a Ollama >/dev/null 2>&1 || true
        else nohup "$ollama_bin" serve >/dev/null 2>&1 & fi
        n=0
        while [ -z "$ov" ] && [ "$n" -lt 15 ]; do sleep 2; n=$((n + 1)); ov="$(api_version || true)"; done
    fi
    [ -n "$ov" ] || ov="$("$ollama_bin" --version 2>/dev/null | sed -n 's/.*\([0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1 || true)"
    if [ -z "$ov" ]; then
        warn "could not tell which version of Ollama is installed; skipping the model download"
    elif ! version_ge "$ov" "$MIN_OLLAMA"; then
        warn "update Ollama (the MLX models need $MIN_OLLAMA or later; you have $ov); skipping the model download"
    elif [ "$PULL_MODEL" != 1 ]; then
        ok "model download skipped (--no-model)"
    else
        tags="$(curl -fsS --noproxy 127.0.0.1 --max-time 3 "$OLLAMA_URL/api/tags" 2>/dev/null || true)"
        case "$tags" in
            *"\"name\":\"$model\""*|*"\"name\":\"$model:latest\""*) ok "$model is already pulled" ;;   # an untagged name is listed as name:latest
            *)
                case "$model" in   # a model named in config.toml by hand: its size is not known here
                    gemma4:e4b-mlx) size=", about 9.5 GB" ;;
                    gemma4:e2b-it-qat) size=", about 4.3 GB" ;;
                    *) size="" ;;
                esac
                if ask "Pull $model$size?" y; then
                    if "$ollama_bin" pull "$model"; then ok "pulled $model"
                    else warn "the model download failed; run 'ollama pull $model' later, or re-run with --no-model"; fi
                else say "    skipped; run 'ollama pull $model' later for AI cleanup"; fi ;;
        esac
    fi
fi
fi

step 7 "Speech model (about 0.8 GB, once)"
if ! "$PY" -m dictum warmup; then
    # The speech model can also be fetched from the app: Setup > Speech model > Download.
    warn "the speech model did not download (offline, or the disk is full?). Open Dictum and use Setup > Speech model > Download, or run this script again."
fi

step 8 "Start at login"
if [ "$LOGIN" = 1 ] || ask "Start Dictum when you log in?" n; then
    if "$APP/Contents/MacOS/Dictum" --register-login; then ok "registered"
    else warn "could not register Dictum to start at login; do it later from its menu"; fi
else
    ok "skipped"
fi

step 9 "Open Dictum"
open "$APP"
cat <<DONE

Dictum is installed. It will ask for Microphone, Accessibility and Input Monitoring.
If Dictum tells you the globe key is set to something else, set System Settings > Keyboard >
"Press the globe key to" > Do Nothing.
To check your setup from a terminal:  cd $DIR && uv run dictum check
(it reports the terminal's permissions, not the app's)

Update:    menu bar > Settings > Check for Updates...   or   cd $DIR && uv run dictum update
Uninstall: see the README.
DONE
