---
tag: cta-weight-tile-l2-prefetch
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: test_ptx ALL PASS (bit-exact, same rel_err as base); median_ratio 1.011 (8 rounds, win_frac 0.625, noisy 0.99-1.11), then 1.002 (16 rounds, win_frac 0.56; 637.4 -> 643.2 us median). Neutral: page locality of the weight stream does not limit this kernel (~100 GB/s, the per-layer weights are small next to L2, and the per-stage mma and epilogue work dominates). Diff saved at /tmp/s0-arc1_tile_prefetch.diff; generator restored.
source: 20261129-215337-matmul_t2q_mma3/s0-arc1
date: 2026-11-29
---
Each matmul_t2q_mma3 CTA reads its 64-row weight tile as one 32 B sector per row per K stage, which reopens the same GDDR7 pages every stage; streaming the whole contiguous tile (64 x stride bytes) into L2 once at kernel start, in address order as 128 B lines, should turn the scattered sector misses into sequential bursts and make the stage loads L2 hits.

Change: After the stage-0 loads (non-glu path only), all 256 threads loop prefetch.global.L2 over the CTA's weight tile [W + row0*stride, + min(64, M-row0)*stride) in 128 B steps; no math change.

Decision: scope
