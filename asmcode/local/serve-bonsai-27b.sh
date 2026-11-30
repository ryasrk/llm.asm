#!/bin/sh
# Ternary Bonsai 2.5 27B (PTQ1_0 + MTP draft head) on the PrismML llama.cpp fork (b12232, CUDA 12.8)
# OpenAI-compatible API on http://127.0.0.1:8090/v1  (asmcode: /provider > add, base URL http://127.0.0.1:8090/v1)
# Settings: PrismML preset presets/llama.cpp/mtp-cuda.json (consumer profile), adapted to 8 GB (RTX 5060):
# 8K context, 8-bit KV cache, 128-token prompt micro-batch. Measured: ~55 tok/s answers (MTP), ~500
# tok/s prompts, 7.5 GB peak. NO_MTP=1: ~34 tok/s, 6.3 GB. Defaults (f16 KV, ub 512) run out of memory.
# Largest context that fits 8 GB (context filled with real text, 2026-12-01; answer speed at full context):
#   default (MTP, q8 KV)          CTX=16384                    16K  peak 7.85 GB  21 tok/s
#   MTP, q4 KV                    CTX=32768 KV=q4_0            32K  peak 7.87 GB  32 tok/s
#   no MTP, q8 KV                 CTX=32768 NO_MTP=1           32K  peak 7.61 GB  30 tok/s
#   no MTP, q4 KV                 CTX=65536 KV=q4_0 NO_MTP=1   64K  peak 7.68 GB  22 tok/s
#   no MTP, q4 KV (ceiling)       CTX=81920 KV=q4_0 NO_MTP=1   80K  peak 7.89 GB  24 tok/s, 200 s to read 81K
#   MTP, q8 KV at 24K runs out of memory. The model itself is trained for 262,144 tokens.
B="${LLAMA_DIR:-$HOME/LLM/llamacpp-prism/llama-prism-b12232-f702476}"
NV="${CUDA_LIBS:-$HOME/boon/.venv-ocrgpu/lib/python3.11/site-packages/nvidia}"   # libcudart / libcublas 12
export LD_LIBRARY_PATH="$B:$NV/cuda_runtime/lib:$NV/cublas/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CTX="${CTX:-8192}"
KV="${KV:-q8_0}"    # KV cache type: q8_0 or q4_0 (q4_0 doubles the context that fits)
UB="${UB:-128}"     # prompt micro-batch: 512/256 run out of memory on 8 GB with MTP and a 2K+ prompt
MTP="--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0"
[ "${NO_MTP:-0}" = 1 ] && MTP=""
exec "$B/llama-server" -m "${MODEL:-$HOME/LLM/models-gguf/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf}" \
  -ngl 99 -fa on -c "$CTX" -ub "$UB" -ctk "$KV" -ctv "$KV" -np 1 $MTP --jinja --alias bonsai-2.5-27b --host 127.0.0.1 --port 8090 "$@"
