---
tag: warp-span-coalesced-v4-weight-load
target: matvec_t2q
outcome: neutral
evidence: class tolerance; matvec_t2q x0.984 (82.3->82.7 us); KL 2.49e-04 vs 2.49e-04
source: 20261129-173519-matvec_t2q/s0-inv1
date: 2026-11-29
---
For K=2048 with contiguous rows (stride 640) a warp's 4 rows are one contiguous 2560-byte span, so loading it as 32 lanes x 5 fully coalesced 128-bit loads (codes and scales together, staged through 2.5 KB of per-warp shared memory) replaces 4 v4 code loads + 4 scattered 4-byte scale loads per lane with 5 wide loads that cover whole contiguous 512-byte segments, giving fewer, larger memory requests.

Change: matvec_t2q gets a fast path (K==2048, stride==640, all R rows < M, W 16B-aligned, R%4==0): 5 ld.global.nc.v4 per lane over the warp's row span -> st.shared.v4 -> bar.warp.sync -> per-row ld.shared codes/scales, same dp4a/float math and order (bit-identical); other shapes (down proj K=6144, tails) use the unchanged loop. Adds 20 KB static shared per block.

Decision: no win: no kernel speedup above margin
