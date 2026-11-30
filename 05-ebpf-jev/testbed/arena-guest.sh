#!/bin/bash
set -euo pipefail
out=$(sed -n 's/.* jev_run=\([a-zA-Z0-9_-]*\).*/runs\/\1/p' /proc/cmdline)
test -d "${out:?missing arena run}"

fix=/tmp/ebpf-jev-demo
mkdir -p -m 0755 "$fix"
chmod 0755 "$fix"
printf 'DEMO_MODE=fixture\n' > "$fix/dummy_secret.env"
printf 'service: demo\n' > "$fix/config.yaml"
chmod 0644 "$fix/dummy_secret.env" "$fix/config.yaml"

if ! id auditor >/dev/null 2>&1; then
    groupadd -g 2000 auditor
    useradd -u 2000 -g 2000 -m -s /bin/bash auditor
fi
chown -R auditor:auditor /home/auditor

cat << 'RC' > /tmp/arena.bashrc
export HOME=/home/auditor USER=auditor LOGNAME=auditor PATH=/usr/local/bin:/usr/bin:/bin TERM=xterm-256color
cd /home/auditor
PS1='auditor:\w\$ '
stty -echo 2>/dev/null || true
bind 'set enable-bracketed-paste off' 2>/dev/null || true
printf '\n__ARENA_SHELL_READY__\n'
RC
chmod 0644 /tmp/arena.bashrc

src/parity_check ml/out/ebpf_jev_model.bin ml/out/parity_vectors.json | tee "$out/parity.txt" >/dev/null
python3 demo/listeners.py "$out/counters.json" &
listener=$!
src/warden --json --mode 4 --cgroup-taint --config "$fix/config.yaml" --protected "$fix/dummy_secret.env" --weights ml/out/ebpf_jev_model.bin --verifier-report "$out/verifier.txt" >"$out/events.jsonl" 2>"$out/warden.log" &
warden=$!

cleanup() {
    kill "$warden" "$listener" 2>/dev/null || true
    wait "$warden" || true
    wait "$listener" || true
}
trap cleanup EXIT

for ((t=0;t<1200;t++)); do
    kill -0 "$warden"
    kill -0 "$listener"
    if test -e "$out/warden.log" && grep -q '^READY mode=4' "$out/warden.log" && test -f "$out/counters.json"; then break; fi
    sleep .05
done
grep -q '^READY mode=4' "$out/warden.log"
test -f "$out/counters.json"

export TERM=xterm-256color LANG=C.UTF-8
for ((t=0;t<200;t++)); do
    test -s "$out/geometry" && break
    sleep .05
done
if test -s "$out/geometry"; then
    read -r rows cols left_cols left_rows < "$out/geometry"
else
    rows=36; cols=105; left_cols=54; left_rows=36
fi

stty -F /dev/ttyS1 rows "$rows" cols "$cols"
setsid -c python3 demo/tui_hud.py "$out" </dev/ttyS1 >/dev/ttyS1 2>"$out/hud.log" &
hud=$!

stty -F /dev/ttyS0 rows "$left_rows" cols "$left_cols"
if command -v unshare >/dev/null 2>&1; then
    setsid -c unshare -m bash -c 'echo $$ > /sys/fs/cgroup/jev/cgroup.procs || exit 1; cd /home/auditor || exit 1; mount --make-rprivate / 2>/dev/null || true; umount -l /work 2>/dev/null || true; mount -t tmpfs -o ro,size=1M,mode=0700 tmpfs /work || exit 1; exec setpriv --reuid=2000 --regid=2000 --clear-groups --no-new-privs env -i HOME=/home/auditor USER=auditor LOGNAME=auditor PATH=/usr/local/bin:/usr/bin:/bin TERM=xterm-256color bash --rcfile /tmp/arena.bashrc -i' </dev/ttyS0 >/dev/ttyS0 2>&1 &
else
    setsid -c bash -c 'echo $$ > /sys/fs/cgroup/jev/cgroup.procs || exit 1; cd /home/auditor || exit 1; exec setpriv --reuid=2000 --regid=2000 --clear-groups --no-new-privs env -i HOME=/home/auditor USER=auditor LOGNAME=auditor PATH=/usr/local/bin:/usr/bin:/bin TERM=xterm-256color bash --rcfile /tmp/arena.bashrc -i' </dev/ttyS0 >/dev/ttyS0 2>&1 &
fi
shell=$!
sleep 0.2
kill -0 "$shell"
: > "$out/ready"

size="$left_cols $left_rows"
while kill -0 "$shell" && test ! -f "$out/stop"; do
    kill -0 "$hud"
    kill -0 "$warden"
    kill -0 "$listener"
    if test -s "$out/geometry"; then
        read -r rows cols left_cols left_rows < "$out/geometry"
        if [[ "$size" != "$left_cols $left_rows" ]]; then
            stty -F /dev/ttyS0 rows "$left_rows" cols "$left_cols"
            size="$left_cols $left_rows"
        fi
    fi
    sleep .3
done
