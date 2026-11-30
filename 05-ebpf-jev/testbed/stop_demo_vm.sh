#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
tm=(tmux -S "$PWD/runs/.demo.tmux")
exec 9>runs/.demo-launch.lock
flock 9
"${tm[@]}" has-session -t =jev 2>/dev/null || exit 0
run=$(cat runs/.demo-current)
touch "$run/stop"
for ((i=0;i<100;i++)); do
    "${tm[@]}" list-panes -t jev -F '#{pane_current_command}' 2>/dev/null | grep -q qemu || break
    sleep .1
done
"${tm[@]}" kill-session -t =jev 2>/dev/null || true
