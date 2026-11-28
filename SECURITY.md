# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue. Open this repository's
**Security** tab and choose **Report a vulnerability**. GitHub shows the report only to you and
the maintainer. If that button is missing, open an issue that only asks for a private contact,
with no details.

Include what you found, the steps to reproduce it, your Mac model and macOS version, and the
commit you are on (`git -C ~/dictum rev-parse --short HEAD`, or the folder you installed into). The
output of `dictum check` helps too.

Dictum is a one-person project, so a reply can take a few days. Fixes go to `main`. There are no
release branches or older versions to patch. You will be credited in the published advisory
unless you would rather not be.

## What counts

Dictum.app (or your terminal, if you run Dictum from one) holds the Microphone, Accessibility
and Input Monitoring permissions, and Screen Recording if you allowed it. Problems worth
reporting include:

- another app, a web page or a file making Dictum record, type, paste or press keys while you
  are not dictating;
- dictated text landing in a different app or field than the one you dictated into, or a
  dictation or voice rewrite making a terminal app run a command;
- audio, dictated text, clipboard contents or words read from the screen reaching another
  computer while `[cleanup] backend = "local"` and `local_url` points at your own Mac, or being
  kept on disk anywhere the README's Uninstalling section doesn't list (apart from files you ask
  for, such as `dictum eval --out`), or kept on disk after you turned History off or lowered
  `keep_audio` (turning History off deletes what was saved);
- text in a field where macOS reports secure input (most password fields), or dictated into
  one, being read, kept in history, sent to a cloud model or left on the clipboard for more
  than 30 seconds;
- the microphone staying on (macOS's mic indicator) more than 30 seconds after you stopped
  dictating, while `[audio] keep_mic_on` is off;
- the log (`~/Library/Logs/dictum.log`) holding the words you said. It keeps counts and timings
  (`chars=`, `words=`, durations) and app names, never the text itself, and no length at all for a
  password field;
- the Anthropic API key ending up in the log, the history or the clipboard;
- `dictum update` or Check for Updates applying anything other than the commit it showed you, or
  contacting the network when you did not run it (Dictum has no automatic update check);
- a way for code other than Dictum's own to use the permissions granted to Dictum.app.

## What doesn't

- Attacks that need access which is already enough on its own: an admin account, or an app that
  already holds Accessibility or can change the files in your Dictum folder (see Security notes
  in the README). That includes using or copying the key in the installer's password-less
  signing keychain, which needs a program already running as you.
- What Claude does with text after you switched Claude cleanup on. Report problems in Claude
  itself to Anthropic.
- Vulnerabilities in a dependency, unless Dictum uses it in an unsafe way. Report those to the
  dependency's maintainers.

## The optional speech helper

`dictum-asr` (asr/) is built only with `DICTUM_BUILD_ANE=1 scripts/build-app.sh` and used only when
`[stt] backend` is `"parakeet-ane"` or `"apple"`. Its one dependency, FluidAudio (Apache-2.0), is pinned to an
exact release tag; review its diff before bumping it. The helper never downloads anything while you
dictate: apart from building it, `dictum setup-ane` is the only step that uses the network (Hugging Face for the
Parakeet model, Apple for `--apple`). It receives audio on stdin, writes only protocol lines to stdout, and its stderr
carries counts and timings, never dictated text. It stops when Dictum closes its stdin.
