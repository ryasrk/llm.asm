---
tag: l2-evict-policy-mma3-operands
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: both ALL PASS (bit-exact). Evict policies: median_ratio 0.998 (8 rounds, win_frac 0.375, 653.8 -> 656.6 us). L2::256B on weights: median_ratio 0.994 (8 rounds, win_frac 0.375). Both within noise: one layer's working set per call (weights <= 3 MB + activations <= 1.5 MB at n=256) already fits in the 32 MB L2, so eviction priority and fetch size have nothing to fix; the kernel is not DRAM-bandwidth bound (100 GB/s).
source: 20261129-174539-matmul_t2q_mma3/s0-arc0
date: 2026-11-29
---
Marking matmul_t2q_mma3's weight-code/scale loads L2::evict_first and its heavily re-read activation loads (xq, xs; re-read by every M tile) L2::evict_last via createpolicy + .L2::cache_hint keeps the activations resident against the weight stream, so stage loads stall less.

Change: Added createpolicy.fractional evict_first/evict_last policies and .L2::cache_hint on the stage's ld.global loads (mma3 only, pol flag); second variant instead added the .L2::256B prefetch-size hint to the weight-code and scale loads. Neither kept; generator restored.

Decision: scope
