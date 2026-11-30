---
tag: cp-async-double-buffered-activation-stag
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: test_ptx ALL PASS, test output byte-identical to base (bit-exact). (a) median_ratio 0.950 (8 rounds, win_frac 0.0, 655.6 -> 678.3 us); (b) 0.953 (8 rounds, win_frac 0.125, 627.5 -> 646.8 us). Consistently ~5% slower. A likely cause is the doubled sB (48 KB smem/CTA) shrinking the L1 carveout, plus the cp.async address overhead. The register-prefetch path already hides the activation latency. Generator restored; diff saved at /tmp/s0-arc0_cpasync_xq.diff.
source: 20261129-215337-matmul_t2q_mma3/s0-arc0
date: 2026-11-29
---
Copying each K stage's int8 activations (16 KB, the bulk of the stage) global->shared with cp.async.cg into a double-buffered sB, with no register staging, would separate the loads from the mma work and free 16 prefetch registers, so stage loads would stall less.

Change: In matmul_t2q_mma3 only (not glu, which would go over 48 KB of static smem), xq was moved from ld.global.v4 + st.shared register prefetch to cp.async.cg 16B x4 per thread into sB[2]. ldmatrix B reads from the current buffer. Two placements: (a) issue s+1 after the barrier and wait_group 0; (b) issue s+1 at the top of stage s and wait_group 1. Codes and scales still go through registers because they need decoding or transposing.

Decision: scope
