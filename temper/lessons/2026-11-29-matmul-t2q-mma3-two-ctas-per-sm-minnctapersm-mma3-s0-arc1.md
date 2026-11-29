---
tag: two-ctas-per-sm-minnctapersm
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: all variants ALL PASS, bit-identical. 128 regs + 64 B spill: median_ratio 0.845 (8 rounds, win_frac 0). With (a): 0.855. (b) did not change regs or spill, because ptxas already uses 32-bit shared addresses. (c) gave a 32 B spill and 0.735. (a) alone at 176 regs / 1 CTA/SM: 1.004 (neutral).
source: 20261129-174539-matmul_t2q_mma3/s0-arc1
date: 2026-11-29
---
matmul_t2q_mma3 uses 176 registers (1 CTA = 8 warps per SM); forcing 2 CTAs/SM with .maxntid 256 + .minnctapersm 2 (<=128 regs, smem 2x30 KB fits) would double the warps per SM that hide global-load and barrier latency, without changing any math.

Change: Added `.maxntid 256,1,1 / .minnctapersm 2` to matmul_t2q_mma3 only. Then also tried three register cuts: (a) int->float per mma tile right after its mma, so the 32 int accumulators are short-lived; (b) 32-bit .shared pointers; (c) dropping the next-stage register prefetch. Generator restored.

Decision: scope
