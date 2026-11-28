"""Stands in for `python -m dictum <command>` in the window app's tests: reads and writes only
the folder in DICTUM_TEST_DIR (see tests/test_macapp.py). No speech model, no Ollama."""
import json
import os
import sys
import time

D = os.environ["DICTUM_TEST_DIR"]


def read(name, default=""):
    try:
        return open(os.path.join(D, name)).read().strip()
    except OSError:
        return default


def write(name, text):
    with open(os.path.join(D, name), "w") as f:
        f.write(text)


def log(line):
    with open(os.path.join(D, "events.log"), "a") as f:
        f.write(line + "\n")


args = sys.argv[1:]
if args[:2] == ["-m", "dictum"]:
    args = args[2:]
cmd = args[0]
if cmd == "app-data":
    data = json.load(open(os.path.join(D, "appdata.json")))
    speech = read("config_speech", "fluid")
    have = read("parakeet_downloaded") == "1"
    data["speech"]["backend"] = speech
    data["settings"]["speech"] = speech
    if speech == "parakeet":
        data["speech"]["downloaded"] = have
    data["speech"]["options"]["parakeet"]["downloaded"] = have
    print(json.dumps(data))
elif cmd == "app-set":
    key, value = args[1], args[2]
    pending = "yes" if os.path.exists(os.path.join(D, "pending.json")) else "no"
    log(f"call app-set {key} {value} pending={pending}")
    if key == "speech":
        write("config_speech", value)
elif cmd == "warmup":
    speech = read("config_speech", "fluid")
    log(f"call warmup speech={speech} offline={os.environ.get('HF_HUB_OFFLINE', '')}")
    time.sleep(float(read("download_secs", "0")))
    if os.path.exists(os.path.join(D, "download_fail")):
        sys.exit(1)
    if speech == "parakeet":
        write("parakeet_downloaded", "1")
else:
    log(f"call {' '.join(args)}")
