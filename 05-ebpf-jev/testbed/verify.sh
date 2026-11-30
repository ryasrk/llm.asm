#!/bin/bash
set -euo pipefail
mkdir -p /tmp/ebpf-jev-test
touch /tmp/ebpf-jev-test/dummy_secret.env
if grep -qw jev_job=load /proc/cmdline; then timeout -s TERM 2 src/warden --verifier-report runs/verifier_report.txt --protected /tmp/ebpf-jev-test/dummy_secret.env || [[ $? == 124 ]]; exit; fi
python3 testbed/verify.py
