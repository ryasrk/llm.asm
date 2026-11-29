---
tag: int8-tensor-core-mma
target: matmul_t2q_mma
outcome: win
evidence: SIMT dp4a matmul ~2 Tmac/s -> mma.sync.m16n8k32 ~17 Tmac/s; prefill ~1.5k -> ~5.5k tok/s
source: manual
date: 2026-11-29
---
Batched prefill matmul moved from dp4a (4 rows/warp, 8 tokens/block) to int8 mma.sync m16n8k32 tiles. Pre-decoding codes in the SIMT kernel did not help; tensor cores did.
