#!/bin/sh
# MANUAL demo: types a sample sentence into the focused app. Never run from an agent.
echo "Click into a TextEdit window — typing starts in 4s. Watch the pacing."
exec "$(dirname "$0")/../.venv/bin/python" -m dictum type-demo "Every fast engine hums; I can quietly fan a few chairs near Anne, then check her new frame before the fifth freight car ends our ride home at noon." --delay 4
