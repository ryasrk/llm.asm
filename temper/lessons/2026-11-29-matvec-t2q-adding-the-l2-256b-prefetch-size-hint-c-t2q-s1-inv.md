---
tag: adding-the-l2-256b-prefetch-size-hint
target: matvec_t2q
outcome: neutral
evidence: class exact; matvec_t2q x0.987 (95.6->100.8 us); KL 1.48e-04 vs 1.48e-04
source: 20261129-122028-matvec_t2q/s1-inv
date: 2026-11-29
---
Adding the `.L2::256B` prefetch-size hint to the streamed weight-code and scale loads in matvec_t2q would make each L2 miss fetch 256B from DRAM, so a warp's 512B-per-row stream needs fewer, larger DRAM transactions and gets closer to copy bandwidth.

Change: One line in matvec_t2q: the weight load qualifier string `wl` now appends `.L2::256B` to the existing `ld.global.nc` code (v4.u32) and scale (v2.b16) loads. The arithmetic is untouched, so results are bit-identical.

Decision: no win: no kernel speedup above margin
