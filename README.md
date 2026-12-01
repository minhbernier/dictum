# Dictum

[![tests](https://github.com/minhbernier/dictum/actions/workflows/tests.yml/badge.svg)](https://github.com/minhbernier/dictum/actions/workflows/tests.yml)

Hold a key, speak, release. Clean text lands in whatever app has focus.

![Dictum in 19 seconds: hold fn, speak, and clean text lands in the app you are in](docs/demo.gif)

[Watch it with sound](docs/demo.mp4) (19 seconds).

Dictum is a free, open-source dictation app for Apple Silicon Macs, in the style of Wispr Flow.
Speech recognition runs on your Mac, and so does the cleanup step. Rules remove fillers and
stutters, apply your dictionary and spoken formatting, and keep the speech model's own punctuation.
On a Mac with 12 GB or more, a local model also applies self-corrections and fixes grammar and
misheard words. By default nothing you say leaves your Mac. Claude can be switched on as a backup
cleaner if you want it.

![The Dictum pill: idle, speaking, a word just ended, finishing](docs/pill.png)

## What it does

- **Hold `fn` to dictate.** Release and the text is pasted where your cursor is. `Esc` cancels.
  Double-tap `fn` to record hands-free, tap again to stop.
- **Cleans up what you said.** "um so meet Monday, wait no, Tuesday" becomes "Meet Tuesday."
  with a cleanup model (rules alone keep "wait no, Tuesday"). Fillers and stutters go either way;
  with a model, self-corrections and false starts go too. Your words and tone stay.
- **Learns your vocabulary.** A dictionary file holds names and terms, plus what the speech model
  mishears them as. Fix a word by hand after dictating and Dictum can add it for you.
- **Knows where it is typing.** It reads the text before your cursor to get spacing and capitals
  right, matches tone to the app (casual in Messages, formal in Mail), and can read words on
  screen to spell them the way they appear.
- **Spoken formatting.** "new line", "new paragraph", "bullet point", and "press enter" as your
  last words to send a message. Formatting rules turn "twenty dollars" into `$20` and "three p m"
  into `3 p.m.` (both on by default), and five more you can switch on (see
  [Spoken formatting](#spoken-formatting)).
- **Rewrite by voice.** Select text, hold right Option, and say what to change. With nothing
  selected it can write new text from what you say (off until you turn it on). Both need a local
  cleanup model, which a Mac under 12 GB does not set up by default.
- **Snippets, `@file` tags in code editors, a history of past dictations, retry of the last
  recording, and recovery of a recording after a crash.**
- **Long messages land a little sooner.** While you talk, finished sentences are cleaned up, so
  when you let go only the rest is left to clean. On the author's replays the text came out the
  same, and the time saved varied with the recording.
- **See what it heard.** The words appear above the pill as you speak.
- **Live typing (beta).** Words appear while you are still holding the key.
- **25 European languages**, detected automatically.

## Requirements

- A Mac with **Apple Silicon** and **macOS 14 (Sonoma) or later**. The speech models run on MLX,
  which needs both. Intel Macs are not supported. If the installer says your Terminal runs under
  Rosetta, the Mac is fine: turn off "Open using Rosetta" in Terminal's Get Info, or end the
  install command with `| arch -arm64 bash` in place of `| bash`.
- An internet connection for the install, for the one-time model downloads and for updates.
  Dictating needs none.
- The Xcode Command Line Tools 15 or later (Swift 5.9 or later), to build the launcher. The install
  script gets them for you, and stops with a pointer to Software Update if yours are older.

**Memory decides the default cleanup.** Dictum looks at how much memory your Mac has when it first
sets up, and picks the cleanup for you. A setting you write in `config.toml` always wins over this.

| Mac memory | Default cleanup | What the cleanup model takes in memory | Words still wrong after cleanup |
|---|---|---|---|
| Under 12 GB | Rules only: no local model (fillers, dictionary, formatting) | nothing; Dictum with its speech model uses about 1.3 GB | 10.9% |
| 12 GB up to 24 GB | `gemma4:e2b-it-qat` | about 4.3 GB | 10.2% |
| 24 GB or more | `gemma4:e4b-mlx` | about 9.8 GB (measured) | 9.1% |

The last column is from the author's 520 saved dictations: the share of words still wrong after
cleanup. On a small Mac the small model's gain is not worth the swapping it causes, so a Mac under
12 GB runs rules only, and Dictum never loads, warms or asks a local model there. That is a
working setup, not a fault: the menu's cleanup line reads "Cleanup: rules only", and `dictum check`
and the window's Setup page present rules only as a working setup, with one line on how to add a
model if you want one. The rewrite key, Write Without a Selection and Redo Last As need a model:
on such a Mac they say so and change nothing. The install script pulls no model there. To use the
small model anyway: install Ollama 0.31 or later, run `ollama pull gemma4:e2b-it-qat`, set
`[cleanup] local_model = "gemma4:e2b-it-qat"` in `~/.config/dictum/config.toml`, and restart
Dictum. Qwen 3.5 2B and 4B made the text worse than no model. The small model has only been timed
on the author's M5 Pro (0.45 s typical). Nobody has run Dictum on a Mac with 8 or 16 GB yet.

**Disk.** About 0.8 GB for the speech model, about 0.8 GB for Dictum's Python environment, and
the cleanup model if you use one: about 4.3 GB for `gemma4:e2b-it-qat`, about 9.5 GB for
`gemma4:e4b-mlx`. Add 2.5 GB if you also try Parakeet. Ollama and the Command Line Tools take
their own space.

For AI cleanup beyond rules, pick one of the three options under [Cleanup](#cleanup). Dictum works
without any of them.

## Install

On an Apple Silicon Mac with macOS 14 or later, paste this into Terminal:

```sh
curl -fsSL https://raw.githubusercontent.com/minhbernier/dictum/main/scripts/install.sh | bash
```

It prints its plan first, never uses `sudo`, and is safe to run again. Nothing in it needs an
Apple developer account: the app is built and signed on your own Mac, so there is no download
for macOS to block ([Signing](#signing) says how). When it finishes, Dictum
opens its window. Its Setup page has an Allow… button for each permission. [What the script does, step by step](#what-the-install-script-does)
is below, with the sizes and what needs the network. To read the script before you run it, see
[Read it first](#read-it-first). To do it by hand, see [Installing by hand](#installing-by-hand).

Commands: after the install script, `dictum …` works in a new terminal (see step 4 below).
Commands that start with `uv` or `scripts/` run from Dictum's folder: `cd ~/dictum` first (or the
folder you chose with `--dir`).

Dictum has only been run on the author's own Mac (an M5 Pro with 64 GB of memory, macOS 26) so far.
The install script, the Mac sizes in the [memory table](#requirements) and everything on a smaller
Mac are tested with stand-ins, not on real machines. If something fails on yours, please
[open an issue](https://github.com/minhbernier/dictum/issues/new?template=bug_report.md). Reports
from other Macs are welcome.

### What the install script does

`scripts/install.sh` runs these steps in order. A step with nothing to do says so ("already done",
"up to date", "already pulled") and the script moves on. Nothing is written outside your home folder, except what Apple's and Ollama's own
installers do when you run them.

| Step | What happens | Network |
|---|---|---|
| 0. The plan | Prints the steps. Checks for macOS, Apple Silicon, macOS 14+, and that you are not root. `--dry-run` stops here and changes nothing. | no |
| 1. Command Line Tools | Opens Apple's installer. Click Install in the window that appears; the script waits. Needed for `git` and to build the launcher. Tools too old to build it (Swift older than 5.9, from before Command Line Tools 15) stop the script with a pointer to Software Update. | Apple |
| 2. uv | Installs [uv](https://docs.astral.sh/uv/) into `~/.local/bin` with its own installer (it adds that folder to your shell profile). Skipped if you have it. | astral.sh |
| 3. Dictum's code | Clones this repository into `~/dictum` (`--dir` changes the place). If the folder is already a Dictum checkout, it fast-forwards it. It leaves a folder alone that has your local changes, or is not Dictum. | github.com |
| 4. Python environment | `uv sync`: downloads Python and the dependencies (about 0.8 GB), keeping any add-on (`claude`, `whisper`) you already had. Links `~/.local/bin/dictum`, so `dictum check` and `dictum update` work in a new terminal when `~/.local/bin` is on your PATH (uv's installer adds it; a uv from Homebrew does not). Otherwise use `cd ~/dictum && uv run dictum …`. | PyPI |
| 5. The launcher | Builds `~/Applications/Dictum.app` with the Command Line Tools and signs it with a certificate it makes for this Mac the first time, so macOS keeps your permission grants when an update rebuilds the app (see [Signing](#signing)). It is rebuilt only when its code changed. If Dictum is running, it tells you to quit it and run the script again. If the build fails, the script stops and says what to update. | no |
| 6. Ollama and the cleanup model | Looks for [Ollama](https://ollama.com) 0.31 or later, offers to install it with Homebrew if you have that, starts it, then asks before pulling the model for your memory size (about 9.5 GB or 4.3 GB; see the [table](#requirements)). **On a Mac under 12 GB it skips this step**: no model is pulled and Ollama is not looked for or started. It says why, and how to add a model later. If `~/.config/dictum/config.toml` already has `[cleanup] local_model`, that wins over the memory size: a name is the model it pulls (if missing), and `""` means rules only, with no pull and no Ollama prompt. It only reads that file (a file it cannot parse is reported, and the memory default is used). | Ollama |
| 7. The speech model | `dictum warmup` downloads it once (about 0.8 GB). If this fails, the script goes on, and the Setup page in the window can download it. | Hugging Face |
| 8. Start at login | Asks, default no. `--login` says yes. | no |
| 9. Open Dictum | Opens the app. | no |

Options go after `bash -s --` when you pipe the script:

```sh
curl -fsSL https://raw.githubusercontent.com/minhbernier/dictum/main/scripts/install.sh | bash -s -- --yes --login
```

| Option | Effect |
|---|---|
| `--dir PATH` | Put Dictum's code in `PATH` instead of `~/dictum` (also `DICTUM_DIR`). |
| `--yes` | Answer each question with its default: pull the cleanup model (where one is chosen) yes; install Ollama with Homebrew and start at login no. |
| `--no-model` | Do not pull a cleanup model. |
| `--login` | Start Dictum at login. |
| `--dry-run` | Print the plan and the checks, change nothing. |
| `--help` | Print the options. Works when piped too. |

With no terminal and no `--yes` (for example when run by another tool), the optional steps are
skipped.

### Read it first

```sh
curl -fsSLO https://raw.githubusercontent.com/minhbernier/dictum/main/scripts/install.sh
less install.sh
bash install.sh
```

### Installing by hand

1. The Command Line Tools, if you don't have them. Run `xcode-select --install`, click Install
   and wait until it finishes.
2. uv, if you don't have it. Run `curl -LsSf https://astral.sh/uv/install.sh | sh`, then open a
   new terminal (or run `source ~/.local/bin/env`).
3. The rest:

```sh
git clone https://github.com/minhbernier/dictum.git
cd dictum
uv sync                  # add --extra claude if you want Claude cleanup
uv run dictum warmup     # downloads the speech model once (0.8 GB)
uv run dictum check      # says which permissions and cleanup options are missing; opens the mic for a moment, so macOS may ask about your terminal
scripts/build-app.sh --install        # builds Dictum.app into ~/Applications
open ~/Applications/Dictum.app
```

For a local cleanup model, install [Ollama](https://ollama.com) 0.31 or later and run
`ollama pull gemma4:e4b-mlx` (24 GB or more) or `ollama pull gemma4:e2b-it-qat` (12 to 24 GB).
`uv run dictum` starts the menu-bar app from the terminal instead of Dictum.app; then macOS gives
the permissions to your terminal.

### One-time macOS settings

1. System Settings → Keyboard → **Press 🌐 key to: Do Nothing**. Combinations like fn+arrows
   keep working. If this is set to something else, `dictum check` says so, and Dictum shows one
   notification.
2. System Settings → Privacy & Security: allow **Dictum** (or your terminal, if you run Dictum
   from one) under **Microphone**, **Accessibility** and **Input Monitoring**. **Screen Recording**
   is optional: it lets Dictum read words on screen to spell names correctly. Microphone and
   Input Monitoring work only after Dictum restarts. Dictum.app opens its window by itself while
   a permission is missing, and restarts Dictum by itself once Microphone, Accessibility and Input
   Monitoring are all allowed while that window is open. After allowing Screen Recording, click
   Restart Dictum at the bottom of the Setup page (from a terminal run, quit and start it again).
   Run from a terminal, Dictum shows a dialog for each permission instead. Don't Ask Again, or
   `[ui] permission_prompts = false`, stops those dialogs.

`dictum check` tells you what is still missing. Run from a terminal it reports the terminal's
permissions, not the app's; the window's Setup page shows the app's.

## Cleanup

Speech-to-text gives you raw words. Cleanup turns them into text you would have typed. Rules run
first: fillers, stutters, your dictionary, spoken commands, formatting. A dictation of 8 words or
fewer that the rules leave clean is pasted without a model (`[cleanup] skip_model_max_words`);
anything longer, or with something left to fix, goes to the model. There are three ways to run
the model step, and `dictum check` shows which are ready:

| Option | What you need | Typical time | What leaves your Mac |
|---|---|---|---|
| Local model (the default on 12 GB or more) | [Ollama](https://ollama.com) 0.31 or later, running, and the model `dictum check` names: `ollama pull gemma4:e4b-mlx` (about 9.5 GB on disk, about 9.8 GB in memory) on a Mac with 24 GB or more, `ollama pull gemma4:e2b-it-qat` (about 4.3 GB) on one with 12 to 24 GB | 0.4-0.5 s | Nothing |
| Claude Code | `cd ~/dictum && uv sync --extra claude`, then quit and start Dictum again, and the `claude` command installed and logged in to your own Claude account | 1.4 s | See [Privacy](#privacy) |
| Anthropic API | `cd ~/dictum && uv sync --extra claude`, then quit and start Dictum again; an API key in `~/.config/dictum/anthropic_key` (see below); and `[cleanup] backend = "api"` (the window: Settings > Cleanup runs > On this Mac, then the Claude API). Dictum.app does not see variables from your shell profile, so `ANTHROPIC_API_KEY` works only when you run Dictum from a terminal | not measured | See [Privacy](#privacy) |

`[cleanup] backend` in the config picks whether a cloud model may be asked at all:

- `"local"` (default): no cloud model is ever asked. The local model cleans up, and rules do it
  when the local model is not set up.
- `"claude-code"`: the local model is asked first, and Claude Code as well if the local model
  is slow, fails, or is not loaded. Whichever answers first is used. Dictum runs the `claude`
  command you already have, signed in with your own account, so your Claude plan's terms
  apply to this use. (`"max"` is the old name for this setting and still works.)
- `"api"`: the local model is asked first, and the Anthropic API with your key when the local
  model fails or is not loaded.

With no model set up (`local_model = ""`, the normal state of a Mac under 12 GB), text is tidied
by rules alone: fillers removed, dictionary terms fixed, spoken formatting applied. The menu's
second line then reads "Cleanup: rules only", and Dictum asks Ollama nothing. If a model is
chosen but not pulled yet, you get one notice at launch with the exact `ollama pull` command, the
menu says "Cleanup: rules only (run: ollama pull ...)", and Dictum looks again every 3 minutes. If
Ollama isn't installed or running, the menu says "Cleanup: rules only (Ollama isn't running)" and
`dictum check` says how to install it. Once Ollama runs and the model is pulled, Dictum picks it up
within seconds, with no restart. While another Ollama model is loaded, Dictum leaves it alone and
the menu names it; rules (or Claude, if on) clean until it is gone. The menu's second line is
"Cleanup: on this Mac" when the local model works, adds ", Claude if slow" when a Claude backend
is on, and says "Cleanup: off" when AI Cleanup is off. With the Raw level (below) it says
"Cleanup: rules only (Raw level)".

Times were measured on one M5 Pro with 64 GB, on the author's own dictations. A Mac with less
memory will be slower with the local model; the Claude options do not depend on your hardware.

To store the API key without it touching your shell history, copy it and run:

```sh
(umask 077; pbpaste > ~/.config/dictum/anthropic_key)
```

then clear the clipboard (`pbcopy < /dev/null`) and restart Dictum.

### How much cleanup

`[cleanup] level` (menu: Settings → Cleanup Level):

- `"full"` (default): the normal cleanup, with grammar and wording.
- `"light"` (Light (Misheard Words Only)): the rules still remove fillers and stutters. The model
  then fixes only misheard or misspelled words and keeps everything else as you said it, including
  grammar, punctuation and self-corrections.
- `"raw"` (Raw (No AI)): no model is asked. Rules only: fillers, stutters, your dictionary, spoken
  commands, the `[format]` rules, snippets and file tags. At this level the cleanup model and the Claude sessions stay
  unloaded until you pick a level that asks one.

`[cleanup] ai_apps_level` sets the level for AI chat and coding apps (Claude, ChatGPT, Codex,
Cursor, T3 Code, every terminal app: Terminal, iTerm2, Ghostty, Warp, kitty, Alacritty, WezTerm,
and browser tabs titled Claude or ChatGPT).
VS Code is not included; add it under `[apps]`. `"full"` means no special level.

`[apps]` gives one app its own level, style and insertion policy. The key is the app's bundle ID or
its name (a bundle ID wins; case is ignored). Find a bundle ID with
`osascript -e 'id of app "Visual Studio Code"'`.

```toml
[apps]
"com.microsoft.VSCode" = { level = "light" }
"Messages" = { style = "very casual" }
"Terminal" = { level = "raw", style = "default", method = "type" }
"com.1password.1password" = { block = true }
```

`level` is `full`, `light` or `raw`; `style` is `default` (no hint), `formal`, `casual`,
`very casual` or `excited`. The level comes from, in order: Shift held (see below), the `[apps]`
entry, `ai_apps_level` for AI apps, then `[cleanup] level`. The style comes from the `[apps]`
entry, then `[styles]` for the kind of app. `method` forces `paste` or `type` for that app,
whatever `[injection] method` says (an app that ignores ⌘V can be typed into instead). `block =
true` never inserts there: the text goes to the clipboard for 30 seconds and a notification says
so; the held Shift (as heard) cannot undo a block. Both apply to dictation, live typing, rewrites
and generated replies. Saving a setting from the menu keeps your `[apps]` entries and any keys
Dictum does not know, but rewrites the comments in the file.

**Your own instructions.** Dictionary → Edit Cleanup Instructions… opens
`~/.config/dictum/instructions.md`. Write one rule per line, such as "- Write numbers as digits."
or "- Keep British spelling." Lines starting with `#` are ignored, and only the first 1,500
characters count. The notes go after your dictionary in the model's instructions, followed by a
reminder that a dictation is text to clean, never an order. A rule that makes the text change a
lot is caught by the length check, and the plain rules' text is pasted instead. Saved edits apply
within a few seconds. With a Claude backend, these notes go to Claude (see [Privacy](#privacy)).

**Paste exactly as heard.** Set `[hotkey] raw_shift = true` (menu: Settings → Keys → Hold Shift to
Paste As Heard), then hold Shift with the dictation key. That one dictation is pasted as the speech
model heard it: no filler removal, no model, no formatting, no snippets, no `@file` tags. Your
dictionary spellings still apply; set `[cleanup] raw_keeps_dictionary = false` to turn that off.
Press Shift before or with the key. Sentences already cleaned while you talked are thrown away.
The dictionary's exact swaps are not applied to live typing.

**Redo Last As.** Recent Dictations → Redo Last As runs your last dictation again as Formal,
Casual, Very Casual or Email, or As Heard. It always starts from the words heard, so styles do not
stack, and it never presses Return. It uses the local model (whichever Ollama model is loaded).
Only if that gives no answer and `[cleanup] backend = "api"` is the Anthropic API asked, with just
the dictation's words and the style. Claude Code is never used for it. Needs a local cleanup model
(not set up by default under 12 GB); without one, Dictum says so and changes nothing. As Heard
always works. It is never used in a password field, where nothing happens. The new text replaces
the old only when Dictum can read the field and see the old text at the cursor. Otherwise it is
pasted at the cursor (apps Dictum cannot read, such as VS Code and terminals, then show both
versions), or put on the clipboard if `[history] redo_unreadable = "clipboard"`.

**Write without a selection.** Set `[cleanup] generate = true` (menu: Settings → Keys → Write
Without a Selection). With nothing selected, hold right Option and say what to write ("write a
reply declining politely"). The local model writes it at the cursor. It reads the text around the
cursor (up to `[cleanup] generate_context_chars`, 2,000 characters before and 1,000 after; 0 sends
none) and the window title. Nothing leaves your Mac. It needs a local cleanup model (not set up by
default under 12 GB); without one, Dictum says so and changes nothing. Questions are not answered: say "write
...". A reply over `generate_max_words` (250) goes to the clipboard. With text selected, right
Option rewrites it as before.

### Spoken formatting

`[format]` rules run on your Mac, work in English only, and apply in paste mode, Retry Last
Recording and Recover Last Recording. **They do not run in live typing**, which types the words
as heard; the Formatting menu ends with a line that says so. Switch each in Settings →
Formatting, or in the config's `[format]` section. A change applies to your next dictation.
`symbols` and `times` are on by default; the other five are off.

| Key | What it does |
|---|---|
| `symbols` (Money, Percent, Decimals; on) | "twenty dollars" → `$20`, "two thousand four hundred fifty dollars" → `$2,450`, "fifteen percent" → `15%`, "fifteen point nine" → `15.9`, "five pounds sterling" → `£5`. Only a number followed by a unit changes, so "one of the best" and "five pounds of rice" stay. "A hundred percent sure" stays as you said it. A year before "dollars" after "in" or "to" ("in 2020 dollars") is not turned into money, but "the TV was 1999 dollars" becomes `$1,999`. |
| `times` (Times; on) | "three p m", "3PM", "3:30pm" → `3 p.m.`, `3:30 p.m.` A bare "PM" after a spaced hour needs minutes or a cue word (at, by, around, until, from, after, before...), so "Dinner is seven PM" stays as spoken. |
| `dates` (Dates) | "november twenty first", "november 21st" → `November 21` |
| `lists` (Numbered Lists) | "First, a. Second, b. Third, c." (or one/two/three, "number one", "step one") → a numbered list. Needs three items in order; never in a terminal. |
| `email_layout` (Email Greeting, Sign-Off) | In Mail, Outlook, Spark, Superhuman and Airmail (and Gmail or Outlook in a browser), at the start of an empty message, a greeting such as "Hi Sam," and a sign-off such as "Best, Sam" get their own lines. |
| `spoken_punctuation` (Spoken Punctuation) | Say "comma", "question mark", "exclamation point", "period", "semicolon", "quote ... unquote" or "open paren ... close paren" to type them. "A comma splice" and "a period of time" stay words. |
| `technical` (File Names, Emails, Web Addresses) | "main dot py" → `main.py`, "john at gmail dot com" → `john@gmail.com`, "example dot com slash pricing" → `example.com/pricing`. In code apps (Code, Cursor, Xcode, terminals, T3 Code) "user underscore id" → `user_id` and "dash dash verbose" → `--verbose`. |

A range whose first number is a spelled number ("between two and 3 p.m.") is left as spoken
rather than half converted, and so is a money range in digits ("between 5 and 10 dollars", not
"5 and $10"). A time range in digits converts at both ends ("3 PM to 4 PM" → `3 p.m. to 4 p.m.`).
A decimal said with nothing before "point" ("point five percent") is left as spoken; say "zero
point five percent" for `0.5%`. A dictation of only fillers ("um", "uh um") is dropped instead of
pasting a lone ".", in paste mode (`[cleanup] drop_empty`, on by default). Live typing has no such guard.

To see what the rules would do to your saved dictations before you turn them on (prints to the
terminal, saves nothing):

```sh
uv run python -m dictum.spoken --diff ~/.local/share/dictum/history.jsonl --rules times,lists
```

## Speech models

`[stt] backend` in the config picks the model:

- `fluid` (default): Fluid Speech Pro. 25 European languages detected automatically, numbers
  written as digits. About 0.1 s for a typical dictation once loaded. A 0.8 GB download.
- `fluid-clean`: the same model with its add-on that drops fillers and repeated words inside the
  model itself.
- `parakeet`: NVIDIA Parakeet TDT 0.6B v2 on Apple MLX. English only, the same speed. A 2.5 GB
  download.
- `whispercpp`: any Whisper model, after `uv sync --extra whisper` (add `--extra claude` in the
  same command if you also use Claude: a plain `uv sync` removes extras it isn't given). Name the
  Whisper model in `[stt] model`; `large-v3-turbo` is used otherwise.
- `parakeet-ane` and `apple`: optional, through a helper app; see below.

Changing the `backend` line is enough: if the `model` line names another backend's model, the
new backend uses its own. Then run `uv run dictum warmup` once so the new model is downloaded:
the launcher app runs offline. In the window, the speech model picker downloads the model first,
and goes back to the old setting if the download fails. If Dictum.app quits (or the Mac sleeps or
crashes) before the download has finished, its next launch puts the old model back and says so,
unless the model got there after all.

On the author's own recordings Fluid Speech Pro and Parakeet v2 came out about even for English
(10.4% and 11.1% of words different from a Whisper large-v3 reference, 32 clips), at the same
speed. Live typing was built on Parakeet and has had much less use on Fluid Speech Pro.

Fluid Speech Pro by FluidVoice. Built on NVIDIA Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra.
Licensed CC BY 4.0. Its loader is vendored unmodified from the model's own repository, with its
notice and licence, in `src/dictum/vendor/`.

### The Neural Engine speech helper (optional)

By default speech runs on the GPU through MLX. If the GPU is busy (a local model, a video render),
speech can slow down. The optional `dictum-asr` helper runs Parakeet on the Apple Neural Engine
instead, a separate chip.

1. Quit Dictum, then `cd ~/dictum && DICTUM_BUILD_ANE=1 scripts/build-app.sh --install`. It needs
   the network once (Swift Package Manager fetches FluidAudio, Apache-2.0) and **Xcode 26**
   (Swift 6.2) to compile. Without it the app is still built, with no helper, and Dictum keeps
   Fluid Speech Pro. The app is signed with the same certificate as before, so it keeps its
   permissions (unless you sign ad-hoc; see [Signing](#signing)).
2. Set `[stt] backend = "parakeet-ane"` and, if you want another than `ultra` (the default),
   `[stt] model = "v3"` or `"v2"`.
3. `dictum setup-ane` downloads that model. Apart from the build, this is the only step that uses
   the network; Dictum never downloads anything while you dictate. Restart Dictum.

`[stt] backend = "apple"` uses Apple's SpeechAnalyzer through the same helper, on macOS 26 only.
Set `[stt] locale` (for example `"en-US"`; empty is your Mac's language); it does not detect
languages. Run `dictum setup-ane --apple` once to install Apple's model (a download from Apple).

If the helper or model is missing, Dictum logs why and keeps dictating with Fluid Speech Pro.
`dictum check` shows whether the helper is found. The helper is not the same model as Fluid Speech
Pro: compare with `dictum eval stt` on your own recordings before relying on it. An install or an
update keeps the helper you already have, and its FluidAudio licence (shipped in the app as
`Contents/Resources/FluidAudio-LICENSE`), even when a rebuild of it fails. Run the build above
again to refresh it.

## Using it

- **Dictate:** hold `fn`, speak, release. A held recording stops at 90 seconds (`[audio]
  max_seconds`) and what you said up to then is pasted. For longer messages use hands-free, which
  runs up to 10 minutes (`[hotkey] hands_free_max_s`, 600 s by default; a value above 840 s is
  cut to 840, so a recording never outlasts the window's 15-minute restart wait).
- **Cancel:** `Esc` while recording. Once you let go, the dictation lands even if you start
  the next one before it appears; they paste in the order you spoke them.
- **Hands-free:** double-tap `fn`, speak, tap once to stop.
- **Rewrite a selection:** select text, hold right Option, say the change ("make this shorter").
  This uses the local model. Needs a local cleanup model (not set up by default under 12 GB);
  without one, Dictum says so and changes nothing.
- **Teach a word:** menu → Dictionary → Edit Dictionary…, one term per line, optionally with
  what it gets misheard as: `Kubernetes = cooper netties, cuber net ease`. Or from a terminal:
  `dictum teach "Kubernetes" "cooper netties"`. It applies on the next dictation. A word you
  fix by hand after dictating is added for you (`[cleanup] auto_learn`) only if it sounds like
  what Dictum heard, so a rewrite is not learned; a number you change is never learned. The
  announcement is a short toast by the pill (`learn_notice`). Dictionary → Undo Last Learned Words
  steps back through the last 5 words learned since Dictum last started (a restart, including one
  after a window setting change, clears it). Older ones: Edit Dictionary… or
  `dictum teach TERM --remove`.
- **Menu-bar icon.** It shows the state (loading, idle, recording, finishing). The menu, top to
  bottom:
  - two status lines (what Dictum is doing, and what cleans the next dictation), and "Past 7 days:
    10,005 words · about 3 h saved · 5-day streak" when `[ui] menu_stats` is on (counts only)
  - **Open Dictum…**, when Dictum.app started this run
  - **Recent Dictations** (click one to copy it), ending with **Redo Last As**
  - **Paste Last Dictation**, **Copy Last Without Fixes**, **Retry Last Recording**, and
    **Recover Last Recording** (only after a crash or a failure)
  - **Live Typing (Beta)** and **AI Cleanup** switches
  - **Dictionary**: Edit Dictionary…, Undo Last Learned Words, Edit Snippets…, Edit Cleanup Instructions…
  - **Settings**: Clean Up on This Mac, Clean Up While Talking, Read Words on Screen, Cleanup Level,
    Formatting, Keys (Hold Shift to Paste As Heard, Write Without a Selection), On-Screen Indicator,
    Show Words While Talking, Indicator Colour (Aurora, Ember, Mint, White), Indicator Position
    (Bottom, Top), Sounds, Mute Audio While Dictating, Open Config File…, Open Log…, and
    **Check for Updates…**
  - **Quit Dictum**

  Recent Dictations, Paste Last, Copy Last Without Fixes, Retry and Redo Last As work from History
  and do nothing while it is off. Retry Last Recording runs your last kept recording through again
  and puts the new text on your clipboard.
- **How much you dictate:** `dictum stats` shows the last 7 days: words, how fast the text
  landed, how long a paste took to reach each app (the slowest apps first; measured from the key
  release to the app reading the text, without the clipboard-restore pause afterwards), what
  cleaned it, how many dictations you fixed by hand afterwards (a lower bound; needs `auto_learn`
  and an app that exposes its text), your streak of days, and roughly how much typing it saved
  (`--days 30`, `--all`, `--json`). It only counts; it never prints what you said.
- **Search your history:** `dictum history --search TEXT` (also `--app`, `--days`, `--raw`,
  `--limit`) prints your saved dictations to your terminal, newest first. `dictum history --clear`
  deletes every saved dictation and kept recording. See [Privacy](#privacy).
- **Microphone:** `dictum check` lists the input device, its sample rate and the system volume;
  `dictum check --mic` also records 3 seconds and reports speech and noise levels. `dictum levels`
  shows how loud your kept recordings are and how often the start of one looks clipped. Dictum
  tells you, at most once per session per cause and device, when the mic is very quiet (three
  quiet clips in a row), is a Bluetooth headset, isn't the device `[audio] input_device` names, or
  a clip was almost silent although the model wrote words. A slow-waking mic is only logged
  (`dictum levels` counts clipped starts). If your first word gets cut off, set
  `[audio] keep_mic_on = true`. These notices never contain what you said, and
  `[audio] mic_warnings = false` turns them off.

### Crash recovery

While you hold the key, Dictum also writes the audio to a private file. It is deleted as soon as
the text has landed, the clip is dropped, or you press Esc. If Dictum crashes, is quit mid-recording,
or the speech or cleanup step fails, the file stays and Dictum tells you. Choose **Recover Last
Recording** and the text goes on your clipboard (never pasted: after a crash it is unknown which
window is in front), and the recording joins Recent Dictations so Retry works. Details on where it
lives and how long it stays are under [Privacy](#privacy).

## The Dictum app

Dictum.app is a small Mac app that owns the macOS permissions, keeps Dictum running in the menu
bar (restarting it if it crashes) and can start it at login. Open it from the Applications folder inside your home folder (`~/Applications`), from Spotlight,
or with the menu bar's **Open Dictum…**, and it shows a window:

- **Home:** whether Dictum is on, how to use it, and your last 7 days: dictations, words, words
  per minute, the time saved over typing, your streak of days in a row, and how often you edited a
  pasted dictation by hand. The streak counts the days that have a dictation in the log or the
  history; once it is a week long, the log is read back up to 60 days for it. The edit share shows
  only when the log has edit checks, which need `[cleanup] auto_learn` and an app whose text
  Dictum can read back.
- **Setup:** each macOS permission with an Allow button, the globe key setting, the speech model
  with a download button, and which cleanup is ready. A Mac that runs rules only (no model with
  cleanup kept on this Mac, AI Cleanup off, or the Raw level) shows a Rules only row marked Ready;
  with no model, it carries the one line on how to add one. With no model and Claude Code or the
  API chosen in Cleanup runs, there is no Rules only row: that backend is meant to clean, and Setup
  shows a problem until it is ready. Cleanup counts as a problem on the Setup badge and page only
  when no cleanup path is ready.
- **Settings:** the common settings as switches and pickers, in the sections Dictation, Speech,
  Cleanup, Formatting, Indicator, sound and menu, and Privacy. Formatting says that Live Typing
  skips those rules. On a Mac with no cleanup model (cleanup kept on this Mac), Cleanup says that it
  runs by rules only and that the Full and Light levels and reading words on screen only take effect
  once a model is added (see Setup). A change restarts Dictum in the
  background, and **never interrupts a dictation**: if one is in progress (from the key going
  down until its text is pasted, dropped or left on the clipboard), the restart waits until it is
  over, for at most 15 minutes, since hands-free dictation runs 10 by default and at most 14. Then the app asks Dictum to
  quit. A dictation you had already released that is still being finished then gets up to 10
  seconds to be pasted, and the app stops Dictum by force only if it is still running 15 seconds
  after it was asked. A voice rewrite (the rewrite key) or Redo Last As in progress is not waited
  for. The restart keeps the cleanup model loaded, so the next dictation does not wait for it.
- **Dictionary** and **History:** add or remove words, and search and copy past dictations.

It opens by itself the first time, and whenever a permission is missing. Once Microphone,
Accessibility and Input Monitoring are all allowed while the window is open, it restarts Dictum by
itself so they take effect. Otherwise it starts quietly in the menu bar. A bare Python process
started by launchd gets a silent microphone, which is why Dictum runs as this app's child. The
install script builds and starts it for you. By hand:

```sh
cd ~/dictum
scripts/build-app.sh --install        # builds and copies Dictum.app to ~/Applications
open ~/Applications/Dictum.app        # first run: grant the permissions to "Dictum"
~/Applications/Dictum.app/Contents/MacOS/Dictum --register-login     # start at login
```

This needs the Xcode command-line tools (`xcode-select --install`). The app exits when you pick
Quit. The speech model must already be downloaded (`dictum warmup`, or the Setup page),
because the app runs Dictum offline.

### Signing

macOS ties the Microphone, Accessibility and Input Monitoring grants to how an app is signed. An
ad-hoc signature changes with every build, so macOS would forget the grants each time an update
rebuilds the app. That is why `scripts/build-app.sh --install` signs it with a certificate made
for this Mac. The first time, `scripts/signing-key.sh` creates a self-signed certificate named
"Dictum Local Signing" in a keychain of its own, `~/Library/Keychains/dictum-signing.keychain-db`,
and every later build uses it. It costs nothing and needs no Apple account. Apple's paid
Developer ID is for apps people download ready-made, and Dictum is built on your Mac instead. The
keychain has no password on purpose (see [Security notes](#security-notes)), and the certificate
is not trusted for anything else.

To use a certificate of your own instead, put `DICTUM_SIGN_IDENTITY="Its name"` in
`~/dictum/scripts/build.local.env` (not tracked by git). One from Keychain Access > Certificate
Assistant > Create a Certificate… with Certificate Type set to Code Signing works.
`DICTUM_SIGN_IDENTITY=-` signs ad-hoc, and then macOS asks for the permissions after every
rebuild. If the certificate can't be made, the build signs ad-hoc and says so. When the
signature changes, for example on the first build with a new certificate, macOS asks for the
permissions one last time.

## Meetings (groundwork, not usable yet)

Dictum is getting a local meeting recorder: start it, talk, stop it, and get a transcript and a
summary that never leave your Mac. No bot joins the call and nothing is uploaded. **You cannot
record a meeting yet.** What is in the code today is the base it will stand on:

- **The meeting store** (`src/dictum/meetings.py`). One folder per meeting under
  `~/.config/dictum/meetings/`, holding the audio (`mic.pcm`), the transcript
  (`transcript.jsonl`) and a small `meta.json`. Folders are readable only by you. Audio and
  transcript are append-only and `meta.json` is replaced in one step, so a crash mid-meeting
  leaves a partial meeting you can still read, not a broken one.
- **Long-audio transcription** (`src/dictum/meetings_transcribe.py`). It reads the recording in
  chunks with a little overlap, so an hour of audio is never held in memory, and merges the
  chunks into one transcript with a timestamp per line. It needs word timings, so it works with
  the Fluid and Parakeet speech models and not with whisper.cpp.
- **Three commands.** `dictum meetings list`, `dictum meetings show <id>` and
  `dictum meetings rm <id>` (asks first; `--yes` skips the question). Until recording exists,
  `list` prints "No meetings yet."

Not built yet: recording from the menu, the summary, importing a transcript from a file, the
other side of a call (system audio) and telling speakers apart. The first version will record
the microphone only and say so.

Tested with stand-ins only: no real recording has been through it. The chunk length, the overlap
and the timing tolerances are first guesses, to be replaced after measuring on real recordings.
Known rough edges: a meeting whose chunks disagree at a boundary by more than the tolerance
fails as a whole instead of keeping the rest, and running the transcription again with `force`
appends a second copy of the transcript.

A meeting is a file, never a dictation: nothing here types or pastes into an app.

## Updating

Dictum never checks for updates by itself. Choose **Settings → Check for Updates…** in the menu,
or run `dictum update` in a terminal (`--check` only looks, `--yes` skips the question). Either
one asks the remote what changed and shows its address and the new commits' subjects. If you say
yes, **it applies exactly the commit it showed**, even if the remote moved in the meantime: it
fast-forwards your copy to that commit, runs `uv sync` (keeping the add-ons you have), and
rebuilds the launcher only if `macapp/` or the build script changed. Your installed speech helper
is kept. Then restart Dictum (the menu offers it).

It refuses, and changes nothing, if you have local changes to tracked files, your copy has commits
of its own, it is on no branch, the branch follows no remote, or the folder is not a git checkout.
For the last case, move that folder out of the way (or use `--dir` with a new path) and run the
install command at the top of this page again. A rebuilt launcher keeps its permissions, unless
you chose ad-hoc signing (see [Signing](#signing)).

Running the install script again also updates the checkout, but without listing the commits or
asking first: it fast-forwards to whatever the remote has then. Quit Dictum first, or it skips
rebuilding the launcher.

By hand: `cd ~/dictum && git pull --ff-only && uv sync` (add `--extra claude` and/or
`--extra whisper` for the add-ons you use), quit Dictum from its menu and start it again. Rebuild
the launcher with `scripts/build-app.sh --install` only when `macapp/` or `scripts/build-app.sh`
changed.

## Uninstalling

Quit Dictum from its menu first, then:

```sh
~/Applications/Dictum.app/Contents/MacOS/Dictum --unregister-login   # if you set up start at login
rm -rf ~/Applications/Dictum.app ~/.config/dictum ~/.local/share/dictum ~/.cache/dictum
rm -f ~/Library/Logs/dictum.log ~/Library/Logs/dictum-launcher.log ~/Library/Logs/dictum-stderr.log
defaults delete app.dictum.Dictum                  # the app's saved window and first-run settings
security delete-keychain ~/Library/Keychains/dictum-signing.keychain-db   # the app's signing certificate
[ -L ~/.local/bin/dictum ] && rm ~/.local/bin/dictum        # the command the install script linked
rm -rf ~/dictum                                    # the checkout (or the folder you chose with --dir)
rm -rf ~/.cache/huggingface/hub/models--mlx-community--parakeet-tdt-0.6b-v2 \
       ~/.cache/huggingface/hub/models--FluidVoice-Labs--fluid-speech-pro-mlx
ollama rm gemma4:e4b-mlx      # if you pulled it
ollama rm gemma4:e2b-it-qat    # if you pulled it
```

What each part removes:

- `Dictum.app` and the login item (`--unregister-login`; you can also remove it in System Settings
  → General → Login Items).
- `~/.config/dictum`: your settings, dictionary, snippets, cleanup instructions and API key file
  (and `meetings/`, once meetings can be recorded).
- `~/.local/share/dictum`: your history, kept recordings and any crash-recovery recording.
- `~/.cache/dictum`: Claude Code's scratch folders, when you used that option.
- The three logs, and the app's saved preferences (`defaults delete`).
- The keychain holding the certificate the app was signed with (see [Signing](#signing)).
  `security delete-keychain` also takes it off your keychain list. Skip this line if you signed
  with a certificate of your own.
- `~/.local/bin/dictum`, the command the install script linked, so a terminal no longer finds a
  dangling `dictum`. (`~/.local/bin/uv`, if the install script installed uv, is yours to keep.)
- The Hugging Face cache folders hold the speech models. Delete only the ones you downloaded.
  If you ran `dictum setup-ane`, delete its model folders in
  `~/Library/Application Support/FluidAudio/Models` (other apps built on FluidAudio use that folder
  too). Apple's speech model is managed by macOS.
- `ollama rm` frees the cleanup models. If nothing else uses Ollama, you can also delete
  Ollama.app and `~/.ollama` (or `brew uninstall --cask ollama` if the install script installed it).

Then remove Dictum (or your terminal) from the Privacy & Security lists, or reset them with
`tccutil reset All app.dictum.Dictum`. uv, the Command Line Tools and Homebrew are yours to keep or remove.

## Config

`~/.config/dictum/config.toml` is written on first run with every setting and a comment on each.
The menu's switches write it for you and apply at once; a value you edit by hand needs a restart
(pick Quit in the menu and start Dictum again). A value Dictum cannot use (the wrong type, or not
one of the choices) is replaced by the default, and the log says which key. The ones people
change most:

- `[hotkey] key`: `fn` or `right_cmd` (use `right_cmd` on a keyboard without a fn/🌐 key).
- `[hotkey] command_key`: the rewrite key, `right_option` by default; `""` turns it off.
- `[hotkey] raw_shift`, `[cleanup] generate`: what Shift and the rewrite key do (above).
- `[stt] backend`: the speech model, above.
- `[cleanup] backend`, `local_model`: how cleanup runs, above. A new install picks `local_model`
  by your Mac's memory (see the [table](#requirements)), and what you write here always wins, on
  any Mac. `local_model = ""` means no local model: rules only.
- `[cleanup] polish_backend`: `"local"` lets the local model clean; the menu's Settings → Clean Up
  on This Mac switches it, and off means rules only (or Claude, if a Claude backend is on).
- `[cleanup] level`, `ai_apps_level`, `instructions_path`, and the `[apps]` table: how much
  cleanup, above.
- `[cleanup] auto_learn`, `learn_gate` (`"sound"` by default; `"loose"` tests spelling only),
  `learn_notice` (`"pill"`, `"notification"`, `"both"`, `"off"`), `rescue_names` (up to 4 words:
  fix a misheard name to a spelling visible in the window title, the field or on screen; off by
  default).
- `[cleanup] topic_terms` (on by default): when the window you dictate into is about a technical
  subject, the terms of that subject that sound like what you said are offered to the cleanup
  model as possible mishearings, so "icon value" can come out as eigenvalue, "semi glue tide" as
  semaglutide and "habeas corpse" as habeas corpus, even when the term itself isn't on screen.
  19 subjects, about 5,300 terms: mathematics, statistics, physics, chemistry, biology, medicine,
  pharmacology, exercise science, psychology and neuroscience, computer science, machine
  learning, electrical and mechanical engineering, economics, finance and accounting, law,
  astronomy, chess and music theory. A window about two of them gets both. The subject is read
  from the field, the window title and the `read_screen` OCR, so a picture of a formula counts.
  This hint itself carries only the subject's name and the matched terms. Each subject is a
  plain text file in `src/dictum/topic_packs/` (format in `FORMAT.md` there); add a term or a
  whole subject by editing one.
- `[cleanup] learn_screen_terms` (on by default): Dictum also learns the words no list has. An
  unknown word (a product, a library, a drug, a surname) that shows up in your windows on three
  separate occasions is remembered, and from then on it is offered the same way whenever
  something you say sounds like it. Only single words are kept, with a count, the time last
  seen and the subjects they were seen under, in `~/.local/share/dictum/seen-terms.json` on this
  Mac; delete the file to forget them. Messaging, meeting and mail apps, their sites in a browser
  tab, and password fields are never read for this.
- `[format]`: the seven spoken formatting rules, above.
- `[injection] method`: `paste` (default), `live`, or `type`. `type` types the text on release
  instead of pasting it.
- `[injection] in_parts`: paste mode cleans finished sentences while you talk (default `true`;
  also in Settings as Clean Up While Talking). The words are always transcribed from the whole
  recording when you let go, so this changes only when the cleanup happens.
- `[styles]`: tone per kind of app.
- `[audio] crash_recovery`, `mic_warnings`, `drop_near_silent`, `keep_mic_on`.
- `[ui] overlay_theme`: `aurora`, `ember`, `mint` or `mono` (shown as White in the menu).
- `[ui] pill_position`: `bottom` (default) or `top`. At the top, the words and toasts show below
  the pill.
- `[ui] overlay_words`: show the words heard so far above the pill (default `true`; never shown
  while you type into a password field).
- `[ui] menu_stats`, `permission_prompts`.
- `[history] enabled`, `keep_audio`: see [Privacy](#privacy).

If the file has a typing mistake Dictum cannot read at all (a TOML syntax error), it starts on the
defaults, tells you which line, and never rewrites the file while it cannot be read. For that run,
History and crash recovery are off, so nothing is kept on disk that your file may have turned off;
what was saved before stays as it is until the file can be read again. `dictum check` shows the
error too. Fix the line and restart.

## Privacy

Short version: audio never leaves your Mac, text leaves it only if you switch Claude on, and
Dictum has no telemetry.

**What leaves your Mac**

- Audio never leaves your Mac. Speech recognition is local.
- With the default `[cleanup] backend = "local"`, text never leaves your Mac either, as long as
  `[cleanup] local_url` points at your own Mac and the model runs on it: an Ollama cloud model (a
  tag ending in `-cloud`) sends the text to Ollama's servers. Dictum reaches Ollama directly,
  never through a proxy.
- Only with `"claude-code"` or `"api"` switched on does Claude receive text. With "claude-code"
  it is asked whenever the local model hasn't answered within about 0.6 s, fails or isn't loaded.
  With "api" it is asked when the local model fails, times out or isn't loaded. Each time it
  receives: the dictated text, the text just before your cursor, any on-screen words that sound
  like what you said, the app's tone (the style line), your dictionary (every term and every
  misheard form), and your cleanup instructions (comment lines dropped, the first 1,500
  characters), so keep nothing private in them. With "claude-code", live typing's fixes, Retry
  Last Recording and Recover Last Recording can go to Claude Code too. With "api", Recover Last
  Recording and Redo Last As can go to the API (Redo sends only the words and the style you
  picked). Nothing is sent from a password field. The local model sees every term name in your dictionary but only the misheard forms that
  appear in what you just said. The rule-based tidying sends nothing anywhere.
- `dictum eval cleanup --path max` sends your saved dictations to Claude Code, and only when you
  run it. `dictum bench` uses only the local model or the rules, so nothing leaves your Mac. The
  rewrite key and Write Without a Selection use the local model only.
- No telemetry, no crash reports, no analytics.

**Every network call Dictum can make, and when**

| What | When | Where |
|---|---|---|
| Update check | Only when you choose Check for Updates… or run `dictum update`. There is no automatic check. | `git fetch` from your checkout's own remote (github.com by default) |
| Applying an update | Only after you say yes. | `uv sync` downloads from PyPI. The new launcher build needs no network (unless you build the speech helper). |
| Speech model download | `dictum warmup`, the Setup page's Download button, `dictum setup-ane`, the install script, or any command that loads a speech model not yet on disk (`dictum eval stt --backend …`, `dictum bench --e2e`), only when the model is not on disk yet. Once it is, every load is offline. The `whispercpp` backend fetches its own model. | huggingface.co (Apple, for `setup-ane --apple`) |
| Ollama | Every few seconds while Dictum runs (what is loaded), and for each cleanup. Never with no local model (`local_model = ""`, the default under 12 GB). | `[cleanup] local_url`, default `http://127.0.0.1:11434`, on your Mac |
| Claude | Only with `"claude-code"` or `"api"`, never from a password field. With "claude-code", the `claude` sessions start when Dictum starts and reconnect at the next dictation after 10 idle minutes. | The `claude` command you logged in, or the Anthropic API |
| The install script | When you run it. | Apple (Command Line Tools), astral.sh (uv), github.com, PyPI, Hugging Face, and, if you agree, Homebrew and Ollama's downloads |
| Speech helper build | Only with `DICTUM_BUILD_ANE=1`. | Swift Package Manager fetches FluidAudio from GitHub |

**What is kept on disk, where, and for how long**

- **History.** Past dictations (what was heard, what ended up on screen, the app and the time) in
  `~/.local/share/dictum/history.jsonl`: the last 500 (the file is cut back once it passes 1,000
  lines). Kept recordings (WAV, for Retry and `dictum eval`): the last `[history] keep_audio` (20).
  The folder is readable only by you. It is on by default. Dictations typed into password fields
  are never kept.
- **Turning History off deletes what is saved.** `[history] enabled = false` (or the Keep a
  history of dictations switch in the window) deletes every saved dictation and recording when you
  switch it off, and again at each launch while it is off. It also turns off the crash-recovery
  recording below (in the window, the Keep the last recording until it's pasted switch then reads
  off and cannot be turned on). Lowering `keep_audio` deletes the extra recordings the next time
  Dictum starts; `0` keeps none.
  `dictum history --clear` deletes every saved dictation and kept recording at once. It does not
  touch a crash-recovery recording (Recover Last Recording, or the 24-hour limit, removes that),
  and the menu's Recent Dictations list stays until your next dictation or a restart.
- **The crash-recovery recording.** On by default, and only while History is on. While you talk,
  the audio is also written to `~/.local/share/dictum/spool` (folder readable only by you, 16 kHz
  mono, file names that hold only a time and a process number). Nothing is written for a recording
  under 0.4 s. The file is deleted when the text has been pasted or typed, when you cancel, and at
  once (never created, or deleted mid-recording) while macOS reports secure input. Only a
  dictation that failed leaves its file. Left files are deleted after **Recover Last Recording**
  succeeds, after 24 hours at the latest (checked at launch, after each failure, and hourly while
  Dictum runs), and only the newest 3 are kept. Command-key (rewrite) recordings are never saved.
  `[audio] crash_recovery = false` means memory only. Your disk's encryption (FileVault) is what
  protects these files at rest.
- **Learned words.** The dictionary (`~/.config/dictum/dictionary.txt`) holds the words you add
  and the ones Dictum learns when you fix a dictation by hand. They stay until you remove them
  (Dictum app → Dictionary, or `dictum teach TERM --remove`). Dictionary → Undo Last Learned Words
  steps back the last 5 learned since Dictum last started. `auto_learn = false` turns learning off.
  When a learned word is announced as a macOS notification (`learn_notice` `"notification"` or
  `"both"`, the pill off, or a toast cut short), the notification shows the word and macOS keeps it
  in its notification history. Use `learn_notice = "pill"` with the pill on, or `"off"`, to avoid
  that.
- **Logs.** `~/Library/Logs/dictum.log` records counts and timings, such as `chars=` and `words=`
  and how long each step took, plus app names and errors. It never records the words you said.
  It is not rotated, so delete it whenever you like. `~/Library/Logs/dictum-stderr.log` holds the
  errors and warnings Python prints when it starts or crashes, which can include a piece of an
  error message; it starts over once it passes 1 MB. `~/Library/Logs/dictum-launcher.log` holds
  the app's own restarts.
- **Other files.** `~/.config/dictum` also has your settings, snippets and (if you made it) the API
  key file. `~/.cache/dictum` holds the working folders of the Claude Code option.
  Everything Dictum keeps is deleted by the [uninstall](#uninstalling) steps.

**Password fields.** While macOS reports secure input (most password fields, or an app that has
turned secure keyboard entry on), text is not sent to a cloud model (in paste mode or live typing),
not kept in history, not learned from, not shown above the pill, and left on the clipboard for 30
seconds instead of pasted. No recording is spooled, and the log records no length for it.

**The microphone** is on only while you dictate and for 30 seconds after (3 seconds after a tap
or an fn shortcut such as fn+arrow, and for about 3 seconds each time Dictum starts), so macOS
shows it in use only then.
`[audio] keep_mic_on = true` keeps it on all the time instead. Dictum turns that on by itself if
turning the microphone off or back on ever gets stuck inside macOS audio (see Known limits).

## Security notes

- Dictum.app (or your terminal, while you run Dictum from one) holds the Microphone,
  Accessibility and Input Monitoring permissions, and Screen Recording if you allowed it. It runs
  the Python code in your clone and its `.venv` with them. Anything that can change files there
  can use those permissions, so keep the clone in your own home folder and install only what you
  trust into its environment. An update runs new code with those permissions, which is why it
  shows you what changed and asks first.
- The app's signing keychain (`~/Library/Keychains/dictum-signing.keychain-db`, see
  [Signing](#signing)) has no password, so any program running as you can sign with its key, or
  copy it. That adds no meaningful access. A program running as you can already use Dictum's
  permissions by changing Dictum's files, including the Python packages in `.venv`, which git
  doesn't track. The certificate is only worth something on this Mac, where macOS remembers what
  you allowed. A password would add a prompt to every build and protect nothing more.
- Saying "press enter" as your last words sends Return after the text. If you dictate near
  other audio, or into terminals, you may want `[cleanup] press_enter = false`.
- In terminal apps (Terminal, iTerm2, Ghostty, Warp, kitty, Alacritty and WezTerm) Dictum never
  pastes a line break or another control key, whether a model, a snippet or a voice rewrite
  produced it, so pasted text can't run a command on its own. A terminal inside an editor, such
  as the one in VS Code, looks like the editor to Dictum and isn't covered.
- Found a security problem? Please report it privately, as described in [SECURITY.md](SECURITY.md).

## Measuring it on your own voice

Dictum can replay your saved dictations through a different model or cleanup path and score the
result, so a change can be judged on your speech instead of on a benchmark:

```sh
uv run dictum eval stt --out fluid.jsonl                        # replay kept recordings
uv run dictum eval stt --backend parakeet --out parakeet.jsonl  # the same recordings through another model
uv run dictum eval compare fluid.jsonl parakeet.jsonl           # where the two models heard different words
uv run dictum eval cleanup --path max --sample 80               # score a cleanup path against what ended up on screen
uv run dictum eval cleanup --path ollama:gemma4:e4b-mlx --level light   # score one cleanup level
uv run dictum eval parts --path ollama:gemma4:e4b-mlx           # long recordings cut into parts as you talk, against one piece
```

`--path max` replays through Claude Code, so it sends your saved dictations to Claude. It only
runs when you run it. `eval cleanup --dictionary FILE` scores against a dictionary file instead
of yours, and `--instructions FILE` scores a cleanup-instructions file.

### Public benchmark

`dictum bench` scores the cleanup stage on a pack of 58 invented sentences that ships with Dictum
(dates and money, acronyms, emails and URLs, file names, homophones, self-corrections,
filler-heavy speech, run-ons, dictation aimed at an AI, already-clean controls, and one hard
case). Each sentence is scored twice, as Fluid Speech Pro would write it and as Parakeet would.
It uses no personal data and never reads your history, dictionary or log.

```sh
uv run dictum bench                               # the local model, as the app runs it (Ollama must be running);
                                                  # on a Mac with no local model it runs the rules path, as the app does there
uv run dictum bench --path rules                  # rules only: offline, no model, same result every run
uv run dictum bench --path ollama:gemma4:e2b-it-qat   # compare local models
uv run dictum bench --e2e                         # macOS `say` -> speech model -> cleanup (loads a second speech model copy)
uv run dictum bench --out a.json                  # save the results; later: dictum bench --compare a.json b.json
uv run dictum bench --cases mine.jsonl            # your own sentences, same format as src/dictum/bench_cases.jsonl
```

The tables below show the share of words wrong against the expected text (lower is better) for the raw
input, after Dictum's rules, and after the local model. "Exact" counts outputs identical to the
expected text, including capitals and punctuation. The footer says how many model calls got no reply.

Limits, honestly: the inputs are hand-written approximations of what the two speech models write,
not captured transcripts. `--e2e` uses synthetic speech, which is clean and evenly paced and has
no real "um"s, so it checks the whole chain and is not a word error rate for a human voice. Times
depend on your Mac, and the footer records chip, macOS, model and pack version so tables are only
compared like for like. Pair it with `dictum eval cleanup` on your own saved dictations: the
public pack cannot judge your own style.

| Category | Cases | Fluid-style: raw -> rules -> Dictum | Parakeet-style: raw -> rules -> Dictum | Exact | Median time |
|---|---|---|---|---|---|
| dates-money | 9 | 5.6% -> 1.4% -> 1.4% | 61.1% -> 19.4% -> 16.7% | 11/18 | 0.17 s |
| acronyms | 5 | 4.8% -> 4.8% -> 0.0% | 88.1% -> 88.1% -> 0.0% | 10/10 | 0.14 s |
| emails-urls | 6 | 45.2% -> 45.2% -> 19.4% | 148.4% -> 148.4% -> 61.3% | 6/12 | 0.15 s |
| file-names | 5 | 20.0% -> 20.0% -> 16.7% | 150.0% -> 150.0% -> 30.0% | 5/10 | 0.16 s |
| homophones | 6 | 18.8% -> 18.8% -> 3.1% | 18.8% -> 18.8% -> 3.1% | 8/12 | 0.16 s |
| self-corrections | 8 | 56.0% -> 54.0% -> 0.0% | 74.0% -> 56.0% -> 2.0% | 15/16 | 0.15 s |
| filler-heavy | 7 | 40.5% -> 26.6% -> 5.1% | 40.5% -> 26.6% -> 5.1% | 4/14 | 0.14 s |
| run-ons | 4 | 1.9% -> 1.9% -> 1.9% | 1.9% -> 1.9% -> 1.9% | 2/8 | 0.29 s |
| prompts-for-ai | 4 | 5.0% -> 0.0% -> 0.0% | 5.0% -> 0.0% -> 0.0% | 8/8 | 0.14 s |
| controls | 3 | 0.0% -> 0.0% -> 0.0% | 0.0% -> 0.0% -> 0.0% | 6/6 | 0.13 s |
| boss-level | 1 | 69.6% -> 60.9% -> 21.7% | 187.0% -> 113.0% -> 52.2% | 0/2 | 0.45 s |
| All | 58 | 20.9% -> 17.5% -> 4.4% | 53.2% -> 41.0% -> 10.8% | 75/116 | 0.16 s (p90 0.32) |

Words wrong against the expected text (lower is better); Exact = identical to the expected text including capitals and punctuation; model gemma4:e4b-mlx, arm64, macOS 26.6, pack v1, 2026-11-21; no reply: 0

Rules only (what a Mac under 12 GB gets):

| Category | Cases | Fluid-style: raw -> rules | Parakeet-style: raw -> rules | Exact | Median time |
|---|---|---|---|---|---|
| dates-money | 9 | 5.6% -> 1.4% | 61.1% -> 19.4% | 10/18 | 0.00 s |
| acronyms | 5 | 4.8% -> 4.8% | 88.1% -> 88.1% | 0/10 | 0.00 s |
| emails-urls | 6 | 45.2% -> 45.2% | 148.4% -> 148.4% | 3/12 | 0.00 s |
| file-names | 5 | 20.0% -> 20.0% | 150.0% -> 150.0% | 2/10 | 0.00 s |
| homophones | 6 | 18.8% -> 18.8% | 18.8% -> 18.8% | 0/12 | 0.00 s |
| self-corrections | 8 | 56.0% -> 54.0% | 74.0% -> 56.0% | 4/16 | 0.00 s |
| filler-heavy | 7 | 40.5% -> 26.6% | 40.5% -> 26.6% | 0/14 | 0.00 s |
| run-ons | 4 | 1.9% -> 1.9% | 1.9% -> 1.9% | 0/8 | 0.00 s |
| prompts-for-ai | 4 | 5.0% -> 0.0% | 5.0% -> 0.0% | 6/8 | 0.00 s |
| controls | 3 | 0.0% -> 0.0% | 0.0% -> 0.0% | 6/6 | 0.00 s |
| boss-level | 1 | 69.6% -> 60.9% | 187.0% -> 113.0% | 0/2 | 0.00 s |
| All | 58 | 20.9% -> 17.5% | 53.2% -> 41.0% | 31/116 | 0.00 s (p90 0.00) |

Words wrong against the expected text (lower is better); Exact = identical to the expected text including capitals and punctuation; path rules, arm64, macOS 26.6, pack v1, 2026-11-21; no reply: 0

## Development

```sh
uv run pytest                 # fast and offline; never opens the mic or types into an app
uv run pytest -m slow         # loads the real speech model
uv run pytest -m live         # calls the Anthropic API (about $0.01; needs --extra claude and ANTHROPIC_API_KEY)
.venv/bin/python scripts/render-overlay.py /tmp/pill.png aurora   # draw the pill without dictating
```

Other debugging commands: `dictum transcribe file.wav`, `dictum clean "text"` (the API backend or the filler regex only; use `dictum eval cleanup` or `dictum bench` to see the app's real cleanup),
`dictum probe-hotkey`, `dictum paste-test "text" --delay 3`, `dictum live-check clip.wav`.

**The busy file.** Dictum.app starts Dictum with `DICTUM_BUSY_FILE` set to a file in the app's
temporary folder. While a dictation is in progress (from the key going down until its text is
pasted, dropped or left on the clipboard; Retry and Recover too), Dictum keeps that file with its
own PID in it. It removes the file at startup and at exit, and with the variable unset it writes
nothing. Before a settings restart the app waits while the file exists and holds the running
Dictum's PID, for at most 15 minutes, then sends SIGTERM. On SIGTERM, a dictation that was already
released gets up to 10 seconds (`SIGTERM_GRACE_S` in `app.py`) to be transcribed, cleaned and
pasted before Dictum exits; the app sends SIGKILL only if Dictum is still running 15 seconds
after the SIGTERM. The rewrite key and Redo Last As do not hold the file. When the app itself
quits (⌘Q, the Dock, logging out) it sends SIGINT instead, which Dictum treats as Quit Dictum in
its menu: it gives the cleanup model back, after the same wait of up to 10 seconds for a dictation
already released (a second signal quits at once). Ctrl-C in a terminal quits at once.

## Known limits

- Apple Silicon and macOS 14 or later only. The speech models run on MLX.
- Run only on one Mac so far (an M5 Pro, 64 GB). Smaller Macs, other chips and other macOS
  versions have not been tried.
- Password fields: macOS blocks the paste. The text is left on the clipboard for 30 seconds
  and a notification tells you.
- A ⌘V no app reads (no text field, an app that ignores synthetic keys) counts as a failed paste:
  the text stays on your clipboard and a notification says so. Dictum does not send the Return it
  would have sent after a successful paste, and it does not start watching a field that never got
  the text. Set `method = "type"` for that app under `[apps]` if it ignores ⌘V.
- Recording uses the built-in MacBook microphone by default. On a Mac without one, or with another
  name for it, Dictum uses the system's default input; set `[audio] input_device` to a device's
  name to choose. Recording through AirPods switches them to a low-quality call mode and pauses
  your audio.
- Live typing is in beta, and has had much less use on the default Fluid Speech Pro model than
  on Parakeet. Its fixes are applied only where Dictum can read the text field back, or in apps
  listed in `[cleanup] polish_unverified_apps` (code editors and terminals by default). The
  `[format]` rules, the filler-only guard and the dictionary's exact swaps do not apply to it. Its
  model fixes still read your dictionary. Snippets and `@file` tags do apply.
- After the microphone has rested, it takes a moment to come back on when you press the key. If
  the start of your first word gets cut off, set `[audio] keep_mic_on = true`.
- On some Macs, turning the microphone off or back on between dictations can get stuck inside
  macOS audio, and every dictation after that would record nothing. Dictum notices within 20 seconds, says so,
  switches on Keep the microphone on between dictations and restarts itself (about half a
  minute). Run from a terminal, it tells you to restart it instead.
- Under heavy memory pressure macOS swaps the models out, and the first dictation after a quiet
  spell is slower.
- Dictum gives the cleanup model's memory back after 30 minutes without a dictation. The next
  dictation starts loading it again, and a short one may be cleaned by rules only (or Claude) while
  it loads. Quitting Dictum (Quit Dictum in the menu, ⌘Q in the window, the Dock, logging out, or
  Ctrl-C in a terminal) gives back a model it loaded as it quits. A model another program had loaded
  is never unloaded. A settings change in the window restarts Dictum and keeps the model loaded
  for the new process, which still gives it back when you quit.
- Speech recognition handles 25 European languages, but the cleanup instructions ask for correct
  written English, and the `[format]` rules are English only. For other languages, check the
  results or use Cleanup Level > Light or Raw (in `[apps]` per app if you switch languages by app).
- The optional Neural Engine helper needs Xcode 26 to build, and the `apple` speech engine needs
  macOS 26.
- The Python package name `dictum` on PyPI belongs to an unrelated project, so install from this
  repository, not with `pip install dictum`.

## Credits

- Speech: [Fluid Speech Pro](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-mlx) by
  FluidVoice (CC BY 4.0) and [NVIDIA Parakeet TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2),
  both running through [parakeet-mlx](https://github.com/senstella/parakeet-mlx).
- The product idea follows Wispr Flow. Several behaviours were learned from reading the
  open-source dictation apps FluidVoice, VoiceInk, Handy, OpenWhispr and FreeFlow. No code was
  taken from those apps; the one vendored file is the Fluid Speech Pro loader from the model's
  own repository, as described above.
- Music in the demo video: Sascha Ende ([ende.app](https://ende.app)), CC BY 4.0.

## Licence

MIT. See [LICENSE](LICENSE). The vendored Fluid Speech Pro loader is CC BY 4.0 and keeps its own
notice and licence in `src/dictum/vendor/`.
