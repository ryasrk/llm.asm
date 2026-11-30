---
tag: decode-warps-fewer-activation-chunks
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: test_ptx ALL PASS, output identical to base (bit-exact); median_ratio 0.955 (8 rounds, win_frac 0.125, 634.4 -> 665.6 us) -> slower.
source: 20261129-215337-matmul_t2q_mma3/s0-inv0
date: 2026-11-29
---
In matmul_t2q_mma3 only warps 0-3 decode the stage's weight codes before the barrier, so giving them 2 of the stage's 16B xq load/store chunks and warps 4-7 the other 6 (instead of 4 each) should shorten the decode warps' critical path to each barrier, with no change to the math.

Change: Re-mapped the per-stage xq chunks (UB 4 -> 2 for tid < 128, 6 predicated for tid >= 128, +8 pq registers); the fragment, mma and epilogue code is unchanged. Restored afterwards (diff in /tmp/s0-inv0_xq_split.diff).

Decision: scope
