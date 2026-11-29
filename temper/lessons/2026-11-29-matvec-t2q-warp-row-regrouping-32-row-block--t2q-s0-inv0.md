---
tag: warp-row-regrouping-32-row-block
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: Both passed the tests bit-exact (ALL PASS). R=2/512 threads: median_ratio 1.022 (8 rounds, per-round 0.82-1.91), then 0.952 (16 rounds; 85.3 -> 93.0 us). R=8/128 threads: 0.996 (16 rounds; 86.5 -> 86.3 us). So R=2 is slower and R=8 is neutral.
source: 20261129-173519-matvec_t2q/s0-inv0
date: 2026-11-29
---
Keeping 32 rows per block but changing how many rows each warp owns (2 rows/warp in 512-thread blocks for more and shorter-lived warps, or 8 rows/warp in 128-thread blocks for more 16B weight loads in flight per thread) would hide DRAM latency better while every row's per-lane fma chain and butterfly stay bit-identical.

Change: Tried two settings and reverted both: emit(matvec_t2q(.., R=2)) with geometry {32,512}, and R=8 with geometry {32,128}. Nothing else changed.

Decision: scope
