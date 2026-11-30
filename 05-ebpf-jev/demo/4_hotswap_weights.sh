#!/bin/sh
set -eu
cd /work
src/warden --reload-weights /tmp/ebpf-jev-demo/generation-2.bin
printf '\033[92mOK: model generation 2 published in the live map\033[0m\n'
