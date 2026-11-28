---
name: Bug report
about: Something in Dictum doesn't work as described
labels: bug
---

**What happened, and what you expected**


**Steps to reproduce**
1.
2.

**`dictum check` output**
Run `dictum check` in Terminal (`cd ~/dictum && uv run dictum check` if the command is not found).
It shows your home folder's path and your microphone's name (which may include your name); edit
those out if you like.
```
paste it here
```

**The end of the log**
Run `tail -n 60 ~/Library/Logs/dictum.log` and paste the result. The log holds counts and
timings (`chars=`, `words=`, how long each step took), app names and errors, never the words you
said. Read it before pasting anyway.
```
paste it here
```

**Your Mac**
- Model and memory (for example M2, 16 GB). Dictum has only been run on an M5 Pro with 64 GB, so
  a smaller Mac is useful news:
- macOS version:
- How you installed it (the install script, or by hand) and the commit (`git -C ~/dictum rev-parse --short HEAD`):
- `[stt] backend` and `[cleanup] backend` from `~/.config/dictum/config.toml`:
- Paste or live typing:
