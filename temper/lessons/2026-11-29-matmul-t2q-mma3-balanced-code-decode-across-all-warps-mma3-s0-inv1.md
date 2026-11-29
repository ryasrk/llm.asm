---
tag: balanced-code-decode-across-all-warps
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: test_ptx ALL PASS (mma3 rel_err unchanged, glu bit-exact); median_ratio 1.003 (8 rounds, win_frac 0.5, base 642.3 us vs cand 641.4 us) -> neutral. Base is 176 regs = 1 block (8 warps)/SM, so the split-K-across-warps variants (more accumulators per warp) cannot fit and were not tried; the decode imbalance is not what limits the kernel. Diff saved at /tmp/s0-inv1_balanced_decode.diff; generator restored.
source: 20261129-174539-matmul_t2q_mma3/s0-inv1
date: 2026-11-29
---
In matmul_t2q_mma3 (64x128 tile, 256 threads) only warps 0-3 load and decode the stage's 2-bit weight codes (16 B -> 64 int8 each) before the barrier while warps 4-7 wait, so spreading it over all 8 warps (8 code bytes and 32 decoded values per thread) should shorten the critical path to each stage's bar.sync.

Change: Code loader mapping changed from 2 threads/row x 16 B (predicated, 128 threads) to 4 threads/row x 8 B (ld.global.nc.v2, all 256 threads, no predicate), each storing 2 x 16 B decoded words to sA; same smem layout, so results are bit-identical (also applies to matmul_t2q_glu).

Decision: scope
