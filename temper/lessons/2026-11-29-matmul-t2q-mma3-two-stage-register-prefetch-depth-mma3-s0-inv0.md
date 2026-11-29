---
tag: two-stage-register-prefetch-depth
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: tests ALL PASS and bit-identical (test output identical to base); median_ratio 1.007 (8 rounds, win_frac 0.875) and 1.011 (16 rounds, win_frac 0.94), so about +1%: it repeats but stays below the 2% margin. Load latency is not the limit; at 1 block/SM the mma plus per-32 fac epilogue work dominates. Generator restored; the candidate is saved at /tmp/s0-inv0_gen_prefetch2.py.
source: 20261129-174539-matmul_t2q_mma3/s0-inv0
date: 2026-11-29
---
matmul_t2q_mma3 (176 regs, 1 block/SM = 8 warps) has only one stage of global loads in flight under each stage's mma work, so a second register prefetch set that issues stage s+2's code/scale/activation loads under stage s's compute should hide more DRAM/L2 latency with no change to the math.

Change: Added a second set of prefetch registers (%pwb/%pqb/%phb/%pxb) and unrolled the K loop by 2, alternating sets: prologue loads stages 0 and 1, and each iteration stores set s%2 to shared, then issues stage s+2's loads into it before compute (same for matmul_t2q_glu, which shares the code). Registers 176 -> 178, no spills, smem unchanged.

Decision: scope
