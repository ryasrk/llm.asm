#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
image=debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0
cid=$(docker create --mount type=bind,src=/etc/ssl/certs/ca-certificates.crt,dst=/tmp/host-ca.pem,readonly "$image" sh -ec '
  sed -i s,http://deb.debian.org,https://deb.debian.org,g /etc/apt/sources.list.d/debian.sources
  apt-get -o Acquire::https::CaInfo=/tmp/host-ca.pem update
  export DEBIAN_FRONTEND=noninteractive
  apt-get -o Acquire::https::CaInfo=/tmp/host-ca.pem install -y --no-install-recommends ca-certificates linux-image-amd64 initramfs-tools busybox clang llvm bpftool libbpf-dev gcc libc6-dev make pkg-config python3 libjson-c-dev libelf-dev zlib1g-dev iproute2 tcpdump
  k=$(ls /lib/modules | sort -V | tail -1)
  update-initramfs -u -k "$k"
  apt-get clean
')
trap 'docker rm "$cid" >/dev/null' EXIT
docker start -a "$cid"
test "$(docker inspect -f '{{.State.ExitCode}}' "$cid")" = 0
stage=$(mktemp -d -p "${SCRATCH_DIR:-${TMPDIR:-/tmp}}")
trap 'sudo rm -rf "$stage"; docker rm "$cid" >/dev/null' EXIT
docker export "$cid" | sudo tar -xp -C "$stage"
k=$(ls "$stage/lib/modules" | sort -V | tail -1)
for opt in BPF_LSM DEBUG_INFO_BTF BPF_JIT CGROUPS; do grep -x "CONFIG_$opt=y" "$stage/boot/config-$k"; done
cp "$stage/boot/vmlinuz-$k" vmlinuz || sudo install -m644 "$stage/boot/vmlinuz-$k" vmlinuz
sudo install -m644 "$stage/boot/initrd.img-$k" initrd
cp "$stage/boot/config-$k" config
sudo install -m755 guest-init "$stage/jev-init"
truncate -s 5G root.ext4
sudo mkfs.ext4 -q -F -d "$stage" root.ext4
