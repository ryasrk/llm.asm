#!/bin/bash
set -eu
cd "$(dirname "$0")/.."

tm=(tmux -S "$PWD/runs/.pi-swarm.tmux")
mkdir -p runs
exec 9>runs/.pi-swarm-launch.lock
flock 9

"${tm[@]}" kill-session -t =jev-swarm 2>/dev/null || true

run=""
[[ -f runs/.pi-swarm-current ]] && run=$(cat runs/.pi-swarm-current)
if [[ -n "$run" && -d "$run" ]]; then
    mpid=$(cat "$run/mux.pid" 2>/dev/null || true)
    if [[ -n "$mpid" ]] && kill -0 "$mpid" 2>/dev/null; then
        kill -TERM "$mpid" 2>/dev/null || true
        for ((i=0; i<40; i++)); do
            kill -0 "$mpid" 2>/dev/null || break
            sleep 0.1
        done
        kill -KILL "$mpid" 2>/dev/null || true
    fi

    touch "$run/stop"
    qpid=$(cat "$run/qemu.pid" 2>/dev/null || true)
    if [[ -n "$qpid" ]] && kill -0 "$qpid" 2>/dev/null; then
        for ((i=0; i<120; i++)); do
            kill -0 "$qpid" 2>/dev/null || break
            sleep 0.1
        done
        if kill -0 "$qpid" 2>/dev/null; then
            kill -TERM "$qpid" 2>/dev/null || true
            sleep 0.5
            kill -KILL "$qpid" 2>/dev/null || true
        fi
    fi
fi

echo "Stopped pi-swarm KVM and tmux session (inference servers on :18100..:18103 left running)."
