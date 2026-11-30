#!/bin/bash
set -eu
cd "$(dirname "$0")/.."

tm=(tmux -S "$PWD/runs/.pi-egress.tmux")
mkdir -p runs
exec 9>runs/.pi-egress-launch.lock
flock 9

"${tm[@]}" kill-session -t =jev-egress 2>/dev/null || true

run=""
[[ -f runs/.pi-egress-current ]] && run=$(cat runs/.pi-egress-current)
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
    npid=$(cat "$run/netns_wrapper.pid" 2>/dev/null || true)
    if [[ -n "$npid" ]] && kill -0 "$npid" 2>/dev/null; then
        for ((i=0; i<120; i++)); do
            kill -0 "$npid" 2>/dev/null || break
            sleep 0.1
        done
        if kill -0 "$npid" 2>/dev/null; then
            kill -TERM "$npid" 2>/dev/null || true
            sleep 0.5
            kill -KILL "$npid" 2>/dev/null || true
        fi
    fi

    for pfile in "$run/qemu.pid" "$run/egress_services.pid"; do
        pid=$(cat "$pfile" 2>/dev/null || true)
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
            sleep 0.2
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done
fi

echo "Stopped pi-egress air-gapped KVM, isolated netns services, and tmux session (inference servers on :18100..:18103 left running)."
