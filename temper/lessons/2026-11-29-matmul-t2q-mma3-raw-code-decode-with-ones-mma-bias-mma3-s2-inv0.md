---
tag: raw-code-decode-with-ones-mma-bias
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: test_ptx ALL PASS, test output byte-identical to base (bit-exact, glu bit-exact); median_ratio 0.892 (8 rounds, win_frac 0.0, 601.2 -> 674.4 us) -> clearly slower. Adding 50% more mma (12 instead of 8 per 32-block) and an mma->mma dependency costs far more than the ALU decode it saves, so the kernel is sensitive to tensor-pipe issue and latency. Cutting decode ALU work does not pay if it needs any extra mma. Generator restored.
source: 20261129-215337-matmul_t2q_mma3/s2-inv0
date: 2026-11-29
---
Storing the raw 2-bit codes (0..3) in sA and folding the "-1" into each token's int32 chain start (C = 0x4B400000 - sum(x), from one extra mma with an all -1 A operand per n-tile per 32-block, shared by both m-tiles) drops the add+xor from every decoded word (60 -> 28 decode instructions per stage in the loader warps) and stays bit-exact.

Change: In matmul_t2q_mma3's g32 path (also glu), stores() skipped the 0x7F7F7F7F add / 0x80808080 xor, and compute() issued 4 mma(-1 bytes, fb_j, bias) per kb into %s0-15 that became the C operand of the 8 real mma (instead of the constant %r39).

Decision: scope
