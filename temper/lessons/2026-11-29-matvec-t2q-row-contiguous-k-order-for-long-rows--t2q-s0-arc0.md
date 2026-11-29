---
tag: row-contiguous-k-order-for-long-rows
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: tests ALL PASS (bit-exact, mv_t2q_6144 rel_err 1.05e-07 as before); median_ratio 1.027 (8 rounds, noisy: 0.79-1.16), 0.984 and 0.959 (16 rounds each) -> neutral/slightly slower. Only the 2048x6144 shape (~25% of bytes) uses the new path, and locality within a row does not limit it; the per-row reloads and the 4 serialized row round trips per warp (instead of 3) cancel any gain.
source: 20261129-173519-matvec_t2q/s0-arc0
date: 2026-11-29
---
For K > 2048 (down proj, 1920 B rows) walking each warp's rows one after another and issuing all <=3 K steps of a row at once makes each row's contiguous ~2 KB code+scale span (about one GDDR7 page) a single burst, instead of 512 B pieces of 4 rows spread 1920 B apart and reopened over 3 serialized steps; this should give better DRAM row-buffer locality.

Change: Added a K > 2048 path to matvec_t2q: loop over rows outside and K steps inside (up to 3 steps' 16 B code + 4 B scale loads issued predicated before any math, activations reloaded per row from L1/L2). Each lane's per-row fma order is unchanged; the K <= 2048 path is textually identical to the base.

Decision: scope
