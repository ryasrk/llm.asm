---
tag: cross-wave-l2-prefetch
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: median_ratio 1.005 (8 rounds), 1.018 (8 rounds), 0.970 (16 rounds); tests ALL PASS bit-exact. Neutral within noise.
source: 20261129-125654-matvec_t2q/s0-arc
date: 2026-11-29
---
At 60 registers only 4*26=104 blocks are resident, so qkv (128) and gate/up (192) run a DRAM-bound tail wave; having each first-wave block prefetch.global.L2 the 32 rows of block ctaid+4*%nsmid would move the tail wave's weight traffic into wave 1 and let the tail hit L2.

Change: Inserted a prologue in matvec_t2q where all 256 threads issue prefetch.global.L2 over the target block's contiguous rows*stride bytes (128B lines, guarded by nctaid and M); kernel math untouched (bit-exact, ALL PASS). sm_80 target rules out cp.async.bulk.prefetch.

Decision: scope
