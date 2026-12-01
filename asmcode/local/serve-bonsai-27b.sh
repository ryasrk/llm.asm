#!/bin/sh
# Ternary Bonsai 2.5 27B (PTQ1_0 + MTP draft head) on the PrismML llama.cpp fork (b12232, CUDA 12.8)
# OpenAI-compatible API on http://127.0.0.1:8090/v1  (asmcode: /provider > add, base URL http://127.0.0.1:8090/v1)
# Settings: PrismML preset presets/llama.cpp/mtp-cuda.json (consumer profile), adapted to 8 GB (RTX 5060):
# 16K context, 8-bit KV cache, 128-token prompt micro-batch, 2K MTP draft window. Measured: ~55 tok/s answers (MTP), ~500
# tok/s prompts, 7.5 GB peak. NO_MTP=1: ~34 tok/s, 6.3 GB. Defaults (f16 KV, ub 512) run out of memory.
# Profiles that fit 8 GB (context filled with real text, answer speed at FULL context, 2026-12-01;
# research: llm.asm docs/research/2026-12-context-27b.md). KL = mean KL divergence vs an f16 cache.
#   default: CTX=16384                    MTP, q8 KV   16K  ~38 tok/s  KL 0.0008 (lossless)  most margin
#   CTX=20480                             MTP, q8 KV   20K   38 tok/s  KL 0.0008             peak 7.87 GB
#   CTX=40960 KV=q4_0                     MTP, q4 KV   40K   36 tok/s  KL 0.0047             peak 7.85 GB
#   CTX=81920 KV=q4_0 NO_MTP=1            q4 KV        80K   24 tok/s  KL 0.0047             peak 7.89 GB
# MTP drafts keep only the last DRAFT_WINDOW positions (--spec-draft-window): +39% speed at 16K and
# less memory. Avoid mixed K/V types (no fast flash-attention kernel: -23% at 16K) and pq2_0m (KL 0.04-0.11).
B="${LLAMA_DIR:-$HOME/LLM/llamacpp-prism/llama-prism-b12232-f702476}"
NV="${CUDA_LIBS:-$HOME/boon/.venv-ocrgpu/lib/python3.11/site-packages/nvidia}"   # libcudart / libcublas 12
export LD_LIBRARY_PATH="$B:$NV/cuda_runtime/lib:$NV/cublas/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
CTX="${CTX:-16384}"
KV="${KV:-q8_0}"    # KV cache type: q8_0 or q4_0 (q4_0 doubles the context that fits)
UB="${UB:-128}"     # prompt micro-batch: 512/256 run out of memory on 8 GB with MTP and a 2K+ prompt
MTP="--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0 --spec-draft-window ${DRAFT_WINDOW:-2048}"
[ "${NO_MTP:-0}" = 1 ] && MTP=""
exec "$B/llama-server" -m "${BONSAI_GGUF:-${MODEL:-$HOME/LLM/models-gguf/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf}}" \
  --cache-ram "${CACHE_RAM:-1024}" -ngl 99 -fa on -c "$CTX" -ub "$UB" -ctk "$KV" -ctv "$KV" -np 1 $MTP --jinja --alias bonsai-2.5-27b --host 127.0.0.1 --port 8090 "$@"
