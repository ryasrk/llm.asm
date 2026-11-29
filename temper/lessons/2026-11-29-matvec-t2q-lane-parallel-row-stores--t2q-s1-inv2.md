---
tag: lane-parallel-row-stores
target: matvec_t2q
outcome: loss
evidence: class exact; matvec_t2q x0.892 (86.2->89.8 us); KL 2.49e-04 vs 2.49e-04
source: 20261129-173519-matvec_t2q/s1-inv2
date: 2026-11-29
---
After the full butterfly every lane holds all R row sums, so letting lane r do row r's (acc) load-add-store runs the R read-modify-writes in parallel, instead of lane 0 doing R serially dependent global round trips (store/load aliasing on the same out pointer), which shortens each short-lived warp's tail.

Change: matvec_t2q epilogue only: lanes >= R and rows >= M return; lane r picks %a{r} with a selp chain and does one predicated acc load + add + st.global.f32. The butterfly and every float op are unchanged (bit-identical).

Decision: no win: kernel regression, no kernel speedup above margin
