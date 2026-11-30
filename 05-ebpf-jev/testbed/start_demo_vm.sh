#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
socket="$PWD/runs/.demo.tmux"
tm=(tmux -S "$socket")
exec 9>runs/.demo-launch.lock
flock 9
if ! "${tm[@]}" has-session -t =jev 2>/dev/null; then
    run=$(mktemp -d "runs/$(date -u +%Y%m%dT%H%M%SZ)-demo-XXXXXX")
    printf '%s\n' "$run" > runs/.demo-current
    left="exec qemu-system-x86_64 -enable-kvm -machine q35 -cpu host -m 3072 -smp 2 -no-reboot -display none -serial stdio -serial unix:$PWD/$run/hud.sock,server=on,wait=off -monitor none -nic none -virtfs local,path=$PWD,mount_tag=workspace,security_model=none,id=jev -drive file=testbed/root.ext4,format=raw,if=virtio,snapshot=on -kernel testbed/vmlinuz -initrd testbed/initrd -append 'console=ttyS0 panic=1 quiet root=/dev/vda rw init=/jev-init lsm=lockdown,capability,landlock,yama,apparmor,bpf jev_job=demo jev_run=${run##*/}'"
    "${tm[@]}" -f /dev/null new-session -d -s jev -c "$PWD" -x 160 -y 36 "$left" 9>&-
    "${tm[@]}" set-option -t jev status off
    "${tm[@]}" split-window -dh -p 66 -t jev:0.0 -c "$PWD" "exec python3 testbed/demo-terminal.py '$run'"
    "${tm[@]}" select-pane -t jev:0.0
else
    run=$(cat runs/.demo-current)
fi
flock -u 9
for ((i=0;i<900;i++)); do
    if [[ -e $run/ready ]]; then
        if [[ ${1:-} == --detached ]]; then echo "$run"; exit; fi
        exec testbed/connect_demo.sh
    fi
    if ! "${tm[@]}" list-panes -t jev -F '#{pane_current_command}' 2>/dev/null | grep -q qemu; then
        echo "Guest exited before startup. See $run/warden.log" >&2
        "${tm[@]}" kill-session -t =jev 2>/dev/null || true
        exit 1
    fi
    sleep .1
done
echo "Guest startup timed out. Inspect $run and use testbed/stop_demo_vm.sh." >&2
exit 1
