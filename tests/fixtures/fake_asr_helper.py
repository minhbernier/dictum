"""A stand-in for the dictum-asr helper that speaks the same protocol, with no model.

Protocol: one ready line on stdout, then per request a JSON header line
{"id":N,"n":SAMPLES,"offset":SECONDS} followed by n little-endian float32 bytes; one JSON
reply line per request. {"ping":1,"id":N} is the keep-warm call. Diagnostic lines on stderr
start with "dictum-asr:". FAKE_ASR_MODE picks a misbehaviour; FAKE_ASR_STATE is a file that
remembers a first run across respawns."""
import json
import os
import sys

mode = os.environ.get("FAKE_ASR_MODE", "normal")
state = os.environ.get("FAKE_ASR_STATE", "")

if mode == "no-model":
    print("dictum-asr: model ultra is not downloaded", file=sys.stderr, flush=True)
    sys.exit(3)
if mode == "noisy":
    print("SECRET-DICTATED-WORDS", file=sys.stderr, flush=True)
    print("dictum-asr: load 12ms", file=sys.stderr, flush=True)
if mode == "slow-start":
    import time
    time.sleep(60)

out = sys.stdout
out.write(json.dumps({"ready": True, "argv": sys.argv[1:], "load_ms": 5}) + "\n")
out.flush()

stdin = sys.stdin.buffer
while True:
    line = stdin.readline()
    if not line:
        break                      # parent went away: exit, never linger
    head = json.loads(line)
    if "ping" in head:
        out.write(json.dumps({"id": head["id"], "ms": 1}) + "\n")
        out.flush()
        continue
    n = head["n"]
    data = b""
    while len(data) < n * 4:
        chunk = stdin.read(n * 4 - len(data))
        if not chunk:
            sys.exit(0)
        data += chunk
    if mode == "die-always":
        sys.exit(1)
    if mode == "die-first" and not os.path.exists(state):
        open(state, "w").close()
        sys.exit(1)
    if mode == "error":
        out.write(json.dumps({"id": head["id"], "text": "", "words": [], "ms": 0, "error": True}) + "\n")
        out.flush()
        continue
    if mode == "hang":
        import time
        time.sleep(60)
    off = head.get("offset", 0.0)
    words = [{"w": "Hello,", "s": off, "e": off + 0.2}, {"w": f"n{n}.", "s": off + 0.3, "e": off + 0.5}]
    out.write(json.dumps({"id": head["id"], "text": f"Hello, n{n}.", "words": words, "ms": 3}) + "\n")
    out.flush()
