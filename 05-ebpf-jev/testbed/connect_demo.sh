#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
exec tmux -S "$PWD/runs/.demo.tmux" attach-session -t =jev
