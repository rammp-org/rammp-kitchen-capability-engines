#!/bin/bash
# The touchscreen's floating buttons, on the robot's computer (README.md):
#   start.sh <go_home image> [docker run options for the robot's DDS] | start.sh stop
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
run=/tmp/home_button
if [ "${1:-}" = --window ]; then # keeps the window up when the screen (X) restarts
  while :; do
    DISPLAY=:0 python3 "$here/button.py" --socket "$run/sock" >"$run/button.log" 2>&1 || true
    sleep 2
  done
fi
image=${1:?usage: start.sh <go_home image> [docker options] | stop}
docker rm -f home_button_link >/dev/null 2>&1 || true
pkill -f "$here/start.sh --window" || true
pkill -f "$here/button.py" || true
[ "$image" = stop ] && exit 0
shift
mkdir -p "$run"
docker run -d --name home_button_link --network host --ipc host --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -v "$here:/home_button:ro" -v "$run:$run" "$@" \
  "$image" python3 /home_button/link.py "$run/sock"
setsid nohup "$here/start.sh" --window >/dev/null 2>&1 </dev/null &
