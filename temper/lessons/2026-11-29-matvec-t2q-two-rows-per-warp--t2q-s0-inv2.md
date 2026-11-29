---
tag: two-rows-per-warp
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: tests ALL PASS (bit-exact); median_ratio 0.978 (8 rounds, win_frac 0.25, base 94.0 us vs cand 95.6 us), i.e. neutral or slightly slower.
source: 20261129-173519-matvec_t2q/s0-inv2
date: 2026-11-29
---
Halving rows per warp (R=4 -> R=2, geometry 32 -> 16 rows per 256-thread block) doubles the number of independent warps and blocks, with fewer registers per thread, so more 128-bit weight loads are in flight per SM than with R=4, without the overhead that made one-row-per-warp slower.

Change: matvec_t2q generated with R=2 and matvec_t2q_geom = {16, 256}; per-row arithmetic is unchanged (bit-exact). Reverted because it did not help.

Decision: scope
