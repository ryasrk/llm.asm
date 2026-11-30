---
tag: mma-epilogue-software-pipeline
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: test_ptx ALL PASS (mma3 rel_err as base, glu bit-exact); median_ratio 1.002 (8 rounds, win_frac 0.625) and 1.002 (16 rounds, win_frac 0.69) -> neutral; ptxas evidently already overlaps the mma with the epilogue (PTX regs are virtual). Smem double buffering to drop a barrier is not possible: 2x30 KB exceeds the 48 KB static limit and the launch has no dynamic smem.
source: 20261129-215337-matmul_t2q_mma3/s1-inv1
date: 2026-11-29
---
In matmul_t2q_mma3's fac path, issuing the ldmatrix+mma of 32-block kb+1 into a second int accumulator bank before the float fac epilogue of kb would hide tensor-core latency under the FMA work.

Change: compute() for fac/g32 alternated %ia/%ib int banks and emitted epilogue_fac(kb-1) after mma(kb) (same float order, bit-exact); not kept, generator restored, diff saved at /tmp/s1-inv1_mma_epilogue_pipeline.diff.

Decision: scope
