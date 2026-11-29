---
tag: one-row-per-warp
target: matvec_t2q
outcome: loss
evidence: class tolerance; matvec_t2q x0.971 (90.1->93.5 us); KL 2.24e-04 vs 2.24e-04
source: 20261129-172757-matvec_t2q/s0-inv0
date: 2026-11-29
---
With R=4 rows per warp the total number of warps is only M/4 and each one lives for a single 512-byte step, so one row per warp (8 rows per 256-thread block, grid 4x larger) puts 4x as many independent warps and more DRAM loads in flight per SM, at a lower register count, with no change to any row's arithmetic.

Change: matvec_t2q is now generated with R=1 instead of R=4, and the geometry contract is now matvec_t2q_geom = {8, 256} instead of {32, 256}. Each row's lane slices, fma order and butterfly are unchanged, so the output is bit-identical.

Decision: no win: kernel regression, no kernel speedup above margin
