---
tag: register-double-buffer-k-loop-family-exh
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: not benchmarked; reported no gain early as the instructions ask when the family is already covered. The other lessons' DRAM-resident ratios for this family were 0.95-1.02.
source: 20261129-173519-matvec_t2q/s1-inv0
date: 2026-11-29
---
Prefetching the next K step's weights/activations while computing the current one would hide DRAM latency in matvec_t2q, but every variant of that idea for this kernel already has a measured neutral or loss result.

Change: None. The generator is unchanged. Variants already covered by lessons: register double buffering of the next step (software-pipelining-the-k-loop), hoisting all rows' loads (hoist-weight-loads), L2 prefetch of later steps (intra-warp-k-step-l2-prefetch, cross-wave-l2-prefetch), and shared-memory staging (cp-async-weight-staging, warp-span-coalesced). With K=2048 each warp does one step, so there is no next step to overlap; only down (K=6144, 3 steps) could benefit, and that case was measured neutral.

Decision: scope
