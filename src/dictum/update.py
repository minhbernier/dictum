"""Update Dictum from its git remote, only when asked (`dictum update`, or the menu item).

Pure logic with no Cocoa import, so the CLI, the menu and the tests share it. Nothing here runs
by itself: no timer, no check at launch. The network is touched only by check(), which the user
starts. Only the upstream the checkout already follows is ever used.

Refuses, and changes nothing, when the folder is not a git checkout, HEAD is detached, there is
no upstream, there are local changes to tracked files, or the history diverged. A fast-forward
is the only kind of update it makes.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .config import claude_extra_installed

MAX_SUBJECTS = 10
FETCH_TIMEOUT_S = 30
SYNC_TIMEOUT_S = 600
LAUNCHER_COMMAND_SUFFIX = "Dictum.app/Contents/MacOS/Dictum"
LAUNCHER_PATHS = ("macapp", "scripts/build-app.sh")
# The README's install command, quoted when a copy that is not a git checkout cannot update itself.
INSTALL_COMMAND = "curl -fsSL https://raw.githubusercontent.com/minhbernier/dictum/main/scripts/install.sh | bash"
STAMP = Path("build/.launcher-tree")      # the same stamp scripts/install.sh keeps

EXTRAS = {"claude": ("claude_agent_sdk", "anthropic"), "whisper": ("pywhispercpp",)}

REFUSED = {"dirty", "diverged", "not_git", "no_upstream", "detached", "offline", "ahead", "error"}


@dataclass
class UpdateStatus:
    kind: str                     # up_to_date | behind | ahead | diverged | dirty | not_git | no_upstream | detached | offline | error
    behind: int = 0
    ahead: int = 0
    subjects: list[str] = field(default_factory=list)
    remote: str = ""
    old_head: str = ""
    target: str = ""              # the full sha of the upstream commit the check saw (when behind)
    message: str = ""


@dataclass
class UpdateResult:
    ok: bool
    message: str
    launcher_rebuilt: bool = False
    restart_needed: bool = False
    new_head: str = ""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _git_bin() -> str:
    return shutil.which("git") or "/usr/bin/git"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"     # a private or moved repository must fail, never wait for a password
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return env


def _git(repo: Path, *args: str, timeout: float = 15, run=subprocess.run):
    """CompletedProcess, or None when git is missing or too slow."""
    try:
        return run([_git_bin(), "-C", str(repo), *args], capture_output=True, text=True,
                   timeout=timeout, env=_env())
    except (OSError, subprocess.SubprocessError):
        return None


def _out(proc) -> str:
    return (proc.stdout or "").strip() if proc is not None and proc.returncode == 0 else ""


_PLAINTEXT_REMOTE = re.compile(r"(?i)^(?:http|git|ftp)://")


def clean_url(url: str) -> str:
    """The remote as shown to the user, without any user:password in it."""
    return re.sub(r"^(\w+://)[^/@]+@", r"\1", url.strip())


def _subject(text: str) -> str:
    text = "".join(ch for ch in text if ch.isprintable())
    return text[:100]


def check(repo: Path | str, run=subprocess.run) -> UpdateStatus:
    repo = Path(repo)
    if not (repo / ".git").exists():
        return UpdateStatus("not_git", message="This copy of Dictum is not a git checkout, so it cannot "
                            "update itself. Move this folder out of the way (or use --dir with a new path) "
                            "and install it again with the one-line command at the top of the "
                            f"README: {INSTALL_COMMAND}")
    head = _git(repo, "rev-parse", "HEAD", run=run)
    if head is None or head.returncode != 0:
        return UpdateStatus("error", message="Could not read this copy of Dictum with git. Nothing changed.")
    old = head.stdout.strip()
    probe = _git(repo, "symbolic-ref", "-q", "HEAD", run=run)
    if probe is None or probe.returncode != 0:
        return UpdateStatus("detached", old_head=old, message="This copy is not on a branch (detached HEAD), "
                            "so it will not update itself. Nothing changed.")
    upstream = _out(_git(repo, "rev-parse", "--abbrev-ref", "@{u}", run=run))
    if not upstream:
        return UpdateStatus("no_upstream", old_head=old, message="This branch does not follow a remote branch, "
                            "so there is nothing to update from. Nothing changed.")
    dirty = _out(_git(repo, "status", "--porcelain", "--untracked-files=no", run=run))
    if dirty:
        n = len(dirty.splitlines())
        return UpdateStatus("dirty", old_head=old, message=f"You have changes to {n} file{'s' if n != 1 else ''} "
                            "in this copy of Dictum, so it was not updated. Commit or undo them first.")
    remote_name = upstream.split("/", 1)[0]
    remote = clean_url(_out(_git(repo, "remote", "get-url", remote_name, run=run)))
    if _PLAINTEXT_REMOTE.match(remote):
        # Anyone on the network could hand over other code, and it is built and run with
        # Dictum's microphone and Accessibility access. https, ssh and a local folder are fine.
        return UpdateStatus("error", old_head=old, remote=remote,
                            message=f"The remote is unencrypted ({remote.split(':', 1)[0]}://), so Dictum "
                            "will not update from it. Switch it to https or ssh. Nothing changed.")
    fetched = _git(repo, "fetch", "--quiet", remote_name, timeout=FETCH_TIMEOUT_S, run=run)
    if fetched is None or fetched.returncode != 0:
        return UpdateStatus("offline", old_head=old, remote=remote,
                            message="Could not reach the remote, so nothing changed.")
    counts = _out(_git(repo, "rev-list", "--left-right", "--count", "HEAD...@{u}", run=run)).split()
    if len(counts) != 2:
        return UpdateStatus("error", old_head=old, remote=remote, message="Could not compare with the remote. Nothing changed.")
    ahead, behind = int(counts[0]), int(counts[1])
    base = dict(ahead=ahead, behind=behind, remote=remote, old_head=old)
    if ahead and behind:
        return UpdateStatus("diverged", message="Your copy has changes of its own and the remote has moved on, "
                            "so it will not update itself. Update it by hand.", **base)
    if ahead:
        return UpdateStatus("ahead", message="Your copy is ahead of the remote. There is nothing to update.", **base)
    if not behind:
        return UpdateStatus("up_to_date", message="Dictum is up to date.", **base)
    target = _out(_git(repo, "rev-parse", "@{u}^{commit}", run=run))
    if not target:
        return UpdateStatus("error", old_head=old, remote=remote, message="Could not read the remote's newest commit. Nothing changed.")
    subjects = _out(_git(repo, "log", "--format=%s", f"-{MAX_SUBJECTS}", f"{old}..{target}", run=run)).splitlines()
    return UpdateStatus("behind", subjects=[_subject(s) for s in subjects[:MAX_SUBJECTS]], target=target, **base)


def find_uv() -> str | None:
    for candidate in (shutil.which("uv"), str(Path.home() / ".local/bin/uv"), "/opt/homebrew/bin/uv", "/usr/local/bin/uv"):
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def _short(repo: Path, rev: str, run) -> str:
    return _out(_git(repo, "rev-parse", "--short", rev, run=run)) or rev[:7]


def apply(repo: Path | str, status: UpdateStatus | None = None, run=subprocess.run) -> UpdateResult:
    """Fast-forward to exactly the commit the check showed, sync the Python environment and
    rebuild the launcher if it changed. It never fetches: what the user was shown is what they
    get. It refuses, and changes nothing, when there is no check result, or this copy moved on
    since the check (new commits, changes to tracked files, a branch switch), or that commit is
    not a fast-forward of HEAD."""
    repo = Path(repo)
    if status is None or status.kind != "behind" or not status.target or not status.old_head:
        return UpdateResult(False, "There is no update check to apply. Run the check again. Nothing changed.")
    old, target = status.old_head, status.target
    head = _out(_git(repo, "rev-parse", "HEAD", run=run))
    on_branch = _git(repo, "symbolic-ref", "-q", "HEAD", run=run)
    if head != old or on_branch is None or on_branch.returncode != 0:
        return UpdateResult(False, "This copy of Dictum changed since the check. Run the check again. Nothing changed.")
    if _out(_git(repo, "status", "--porcelain", "--untracked-files=no", run=run)):
        return UpdateResult(False, "You have changes in this copy of Dictum, so it was not updated. "
                            "Commit or undo them first.")
    have = _git(repo, "cat-file", "-e", f"{target}^{{commit}}", run=run)
    fast = _git(repo, "merge-base", "--is-ancestor", old, target, run=run)
    if have is None or have.returncode != 0 or fast is None or fast.returncode != 0:
        return UpdateResult(False, "The update is no longer a plain fast-forward from this copy. "
                            "Run the check again. Nothing changed.")
    merged = _git(repo, "merge", "--ff-only", "--quiet", target, timeout=60, run=run)
    if merged is None or merged.returncode != 0:
        return UpdateResult(False, "Could not fast-forward to the remote. Nothing changed.")
    new = _out(_git(repo, "rev-parse", "HEAD", run=run))
    new_short, old_short = _short(repo, new, run), _short(repo, old, run)

    uv = find_uv()
    if uv is None:
        return UpdateResult(False, f"Updated the code to {new_short}, but uv was not found. Run `uv sync` in {repo}. "
                            f"The previous commit was {old_short}.", new_head=new_short, restart_needed=True)
    # --locked: exactly the versions (and hashes) in uv.lock. Plain sync re-resolves when the
    # lock and pyproject disagree, and would fetch and build whatever PyPI has that day.
    cmd = [uv, "sync", "--locked"]
    for extra, modules in EXTRAS.items():      # uv sync is exact: keep every add-on the user has
        if any(claude_extra_installed(m) for m in modules):
            cmd += ["--extra", extra]
    stale_lock = False
    try:
        synced = run(cmd, cwd=str(repo), capture_output=True, text=True, timeout=SYNC_TIMEOUT_S, env=dict(os.environ))
        ok = synced.returncode == 0
        stale_lock = not ok and "lock" in (getattr(synced, "stderr", "") or "").lower()
    except (OSError, subprocess.SubprocessError):
        ok = False
    if not ok:
        why = (" because uv.lock doesn't match pyproject.toml in that commit (it needs `uv lock` upstream)"
               if stale_lock else "")
        return UpdateResult(False, f"Updated the code to {new_short} but uv sync failed{why}. Run `uv sync` in {repo}, "
                            f"or go back to the previous commit, {old_short}.", new_head=new_short, restart_needed=True)

    rebuilt, note = False, ""
    changed = _out(_git(repo, "diff", "--name-only", old, new, "--", *LAUNCHER_PATHS, run=run))
    if changed:
        script = repo / "scripts/build-app.sh"
        try:
            built = run([str(script), "--install"], cwd=str(repo), capture_output=True, text=True,
                        timeout=SYNC_TIMEOUT_S, env=dict(os.environ))
            rebuilt = built.returncode == 0
        except (OSError, subprocess.SubprocessError):
            rebuilt = False
        if rebuilt:
            tree = _out(_git(repo, "rev-parse", "HEAD:macapp", run=run))
            try:
                (repo / STAMP).parent.mkdir(parents=True, exist_ok=True)
                (repo / STAMP).write_text(tree + "\n")
            except OSError:
                pass
            if _signed_ad_hoc(getattr(built, "stdout", "") or ""):
                note = " The launcher was rebuilt with an ad-hoc signature, so macOS will ask for permissions again."
            else:
                note = " The launcher was rebuilt."
        else:
            note = " The launcher could not be rebuilt; run scripts/build-app.sh --install."
    return UpdateResult(True, f"Updated to {new_short}.{note}", launcher_rebuilt=rebuilt,
                        restart_needed=True, new_head=new_short)


def _signed_ad_hoc(build_output: str) -> bool:
    """Whether the build that just ran signed the launcher ad-hoc, which makes macOS forget its
    permission grants. build-app.sh --install ends by saying how it signed ("signed with …"); that
    is read here rather than guessed from settings. No such line counts as ad-hoc, to be safe."""
    said = [line for line in build_output.splitlines() if line.startswith("signed with ")]
    return not said or said[-1].startswith("signed with ad-hoc")


# ---- wording ----

def dialog_for(status: UpdateStatus) -> tuple[str, str, list[str]]:
    """(title, message, buttons) for a check result. Only 'behind' offers to update."""
    if status.kind == "up_to_date":
        return "Dictum is up to date", "You have the newest version.", ["OK"]
    if status.kind == "behind":
        n = status.behind
        title = f"{n} update{'s' if n != 1 else ''} available"
        lines = [f"- {s}" for s in status.subjects[:MAX_SUBJECTS]]
        if n > len(lines):
            lines.append(f"...and {n - len(lines)} more")
        body = "What changed:\n" + "\n".join(lines) + f"\n\nFrom: {status.remote}\n" \
            "The update runs the new code with Dictum's permissions."
        return title, body, ["Update Now", "Not Now"]
    return "Dictum was not updated", status.message or "Nothing changed.", ["OK"]


def result_dialog(result: UpdateResult, under_launcher: bool) -> tuple[str, str, list[str]]:
    if not result.ok:
        return "Update problem", result.message, ["OK"]
    if under_launcher:
        return "Dictum was updated", result.message + " Restart Dictum now?", ["Restart", "Later"]
    return "Dictum was updated", result.message + " Quit Dictum from the menu and start it again.", ["OK"]


# ---- restart ----

def _parent_command(pid: int) -> str:
    try:
        out = subprocess.run(["/bin/ps", "-o", "comm=", "-p", str(pid)], capture_output=True, text=True, timeout=3)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def under_launcher(ppid: int | None = None) -> bool:
    return _parent_command(os.getppid() if ppid is None else ppid).endswith(LAUNCHER_COMMAND_SUFFIX)


def restart_command(parent_pid: int) -> list[str] | None:
    """The detached helper that waits for the launcher to exit, then opens the app again. Only
    when this process was started by the launcher; a terminal run cannot be restarted from here."""
    if not under_launcher(parent_pid):
        return None
    script = 'while kill -0 "$1" 2>/dev/null; do sleep 0.2; done; /usr/bin/open "$HOME/Applications/Dictum.app"'
    return ["/bin/sh", "-c", script, "sh", str(parent_pid)]


def start_restart_helper() -> bool:
    argv = restart_command(os.getppid())
    if argv is None:
        return False
    subprocess.Popen(argv, start_new_session=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True


# ---- CLI ----

def run_cli(repo: Path | str, check_only: bool, yes: bool, interactive: bool | None = None, ask=input) -> int:
    """0 up to date or updated, 1 refused or failed, 2 needs --yes."""
    if interactive is None:
        interactive = sys.stdin.isatty()
    status = check(repo)
    if status.kind == "up_to_date":
        print("Dictum is up to date.")
        return 0
    if status.kind != "behind":
        print(status.message)
        return 1
    title, body, _ = dialog_for(status)
    print(f"{title}\n{body}")
    if check_only:
        return 0
    if not yes:
        if not interactive:
            print("Not updating: pass --yes to update without being asked.")
            return 2
        if ask("Update now? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Not updated.")
            return 0
    result = apply(repo, status)
    print(result.message)
    if result.ok:
        print("Restart Dictum to use the new version." if under_launcher()
              else "Quit Dictum and start it again to use the new version. "
                   "(Run from a terminal, macOS may ask for permissions again after uv sync.)")
    return 0 if result.ok else 1
