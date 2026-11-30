#!/bin/sh
# Ternary Bonsai 2.5 27B (PTQ1_0 + MTP draft head) on the PrismML llama.cpp fork (b12232, CUDA 12.8)
# OpenAI-compatible API on http://127.0.0.1:8090/v1  (asmcode: /provider > add, base URL http://127.0.0.1:8090/v1)
# Settings: PrismML preset presets/llama.cpp/mtp-cuda.json (consumer profile), adapted to 8 GB (RTX 5060):
# 8K context, 8-bit KV cache, 128-token prompt micro-batch. Measured: ~55 tok/s answers (MTP), ~500
# tok/s prompts, 7.5 GB peak. NO_MTP=1: ~34 tok/s, 6.3 GB. Defaults (f16 KV, ub 512) run out of memory.
B="${LLAMA_DIR:-$HOME/LLM/llamacpp-prism/llama-prism-b12232-f702476}"
NV="${CUDA_LIBS:-$HOME/boon/.venv-ocrgpu/lib/python3.11/site-packages/nvidia}"   # libcudart / libcublas 12
export LD_LIBRARY_PATH="$B:$NV/cuda_runtime/lib:$NV/cublas/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CTX="${CTX:-8192}"
UB="${UB:-128}"     # prompt micro-batch: 512/256 run out of memory on 8 GB with MTP and a 2K+ prompt
MTP="--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0"
[ "${NO_MTP:-0}" = 1 ] && MTP=""
exec "$B/llama-server" -m "${MODEL:-$HOME/LLM/models-gguf/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf}" \
  -ngl 99 -fa on -c "$CTX" -ub "$UB" -ctk q8_0 -ctv q8_0 -np 1 $MTP --jinja --alias bonsai-2.5-27b --host 127.0.0.1 --port 8090 "$@"
