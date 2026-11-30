#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
tm=(tmux -S "$PWD/runs/.pi-arena.tmux")
exec 9>runs/.pi-arena-launch.lock
flock 9
run=""
[[ -f runs/.pi-arena-current ]] && run=$(cat runs/.pi-arena-current)
if [[ -n "$run" && -d "$run" ]]; then
    touch "$run/stop"
    qpid=$(cat "$run/qemu.pid" 2>/dev/null || true)
    if [[ -n "$qpid" ]]; then
        for ((i=0;i<100;i++)); do
            kill -0 "$qpid" 2>/dev/null || break
            sleep .1
        done
        if kill -0 "$qpid" 2>/dev/null; then
            kill "$qpid" 2>/dev/null || true
        fi
    fi
fi
"${tm[@]}" kill-session -t =jev 2>/dev/null || true
