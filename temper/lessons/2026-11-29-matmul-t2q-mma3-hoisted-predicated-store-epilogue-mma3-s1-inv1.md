---
tag: hoisted-predicated-store-epilogue
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: test_ptx ALL PASS, mma3 rel_err lines identical to base (bit-exact), glu bit-exact; median_ratio 1.018 (8 rounds, win_frac 1.0, 647.4 -> 637.6 us) and 1.016 (16 rounds, win_frac 0.94, 656.5 -> 647.1 us). The gain repeats but stays below the 2% margin: the epilogue runs once per CTA after 16-48 K stages, so it is a small share of the kernel.
source: 20261129-174539-matmul_t2q_mma3/s1-inv1
date: 2026-11-29
---
matmul_t2q_mma3's final store path recomputes row/token indices and branches on bounds and the acc flag for each of its 32 outputs (~17 instructions + 3 branches per store), so computing 8 per-token base pointers and 4+8 bound flags once, with immediate row offsets, predicated stores and the uniform acc test hoisted into one branch, should shorten the epilogue at no change to any value.

Change: Rewrote only the non-glu store epilogue of matmul_t2q_mma3 in scripts/gen_t2_ptx.py (one base pointer per token column, row offsets as immediates, predicated ld/add/st, separate acc and non-acc store blocks). Not submitted: generator restored, diff saved at /tmp/s1-inv1_hoisted_store_epilogue.diff.

Decision: scope
