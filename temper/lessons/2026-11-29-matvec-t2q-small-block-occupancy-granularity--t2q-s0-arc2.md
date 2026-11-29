---
tag: small-block-occupancy-granularity
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: tests ALL PASS (bit-exact); 64 threads: median_ratio 1.015 (8 rounds), 1.009 (16 rounds); 128 threads: 1.009 (16 rounds). Neutral, below the 2% margin. Generator restored.
source: 20261129-173519-matvec_t2q/s0-arc2
date: 2026-11-29
---
At 60 registers an SM holds 32 warps as 4 blocks of 256 threads, and a block's slot is only freed when all 8 of its short-lived warps finish; 64- or 128-thread blocks (same 4 rows per warp, same registers) free slots warp-pair by warp-pair, so new DRAM loads start sooner and the tail wave is finer-grained.

Change: Only the geometry contract changed: matvec_t2q_geom = {8, 64} (and {16, 128} as a variant). The kernel already maps rows from %ntid.x, so the row-to-warp mapping and the results stay the same.

Decision: scope
