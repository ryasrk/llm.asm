#!/bin/bash
set -eu
uname -r
[[ $(uname -r) == 6.12* ]]
cat /sys/kernel/security/lsm
grep -qw bpf /sys/kernel/security/lsm
echo
mkdir -p kernel
if [[ ! -f kernel/vmlinux.h || $(cat kernel/release 2>/dev/null) != "$(uname -r)" ]]; then
bpftool btf dump file /sys/kernel/btf/vmlinux format c > kernel/vmlinux.h.tmp
mv kernel/vmlinux.h.tmp kernel/vmlinux.h
uname -r > kernel/release
fi
if grep -qw jev_job=boot /proc/cmdline; then exit 0; fi
make
if grep -qw jev_job=demo /proc/cmdline; then exec bash testbed/demo-guest.sh; fi
if grep -qw jev_job=arena /proc/cmdline; then exec bash testbed/arena-guest.sh; fi
if grep -qw jev_job=egress /proc/cmdline; then exec bash testbed/egress-guest.sh; fi
if grep -qw jev_job=shell /proc/cmdline; then exec bash -i </dev/console >/dev/console 2>&1; fi
bash testbed/verify.sh
