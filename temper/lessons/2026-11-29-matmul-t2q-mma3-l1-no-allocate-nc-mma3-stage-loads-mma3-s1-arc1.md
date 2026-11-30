---
tag: l1-no-allocate-nc-mma3-stage-loads
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: test_ptx ALL PASS (bit-exact, same rel_err); median_ratio 0.988 (8 rounds, win_frac 0.125, 635.6 -> 641.9 us) -> neutral/slightly slower. Generator restored.
source: 20261129-215337-matmul_t2q_mma3/s1-arc1
date: 2026-11-29
---
matmul_t2q_mma3 stages every K step's weight codes, scales, activations and x-scales through registers into shared memory, so loading them with ld.global.nc.L1::no_allocate (activations were plain ld.global) keeps them out of L1, which has no reuse inside the CTA, and could cut L1 tag/fill work on the load path.

Change: In matmul_t2q_mma3's loads() (shared with glu) all four stage loads became ld.global.nc.L1::no_allocate (codes, scales, xs, xq); no math or addressing changed.

Decision: scope
