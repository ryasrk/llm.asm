---
tag: u8-code-mma-with-negsum-chain-start
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: test_ptx ALL PASS, output byte-identical to base (bit-exact); median_ratio 0.856 (8 rounds, win_frac 0.0, 665.0 -> 783.8 us) -> clearly slower. +50% mma.sync issue costs ~14%, so the tensor-core / mma issue path is a real share of this kernel and the decode ALU work is not; do not add mma work to save integer ALU work. Diff saved at /tmp/s2-arc1_u8_code_mma.diff; generator restored.
source: 20261129-215337-matmul_t2q_mma3/s2-arc1
date: 2026-11-29
---
Storing the raw 2-bit codes c in {0,1,2} as u8 A operands (mma .u8.s8) and folding the -sum(q) correction into the int32 chain start (one extra s8 mma of all -1 bytes per n-tile per 32-block, shared by both m-tiles) removes the add+xor from every decoded weight word, shortening the decode warps' path to each barrier, and the int32 dot stays exact.

Change: In matmul_t2q_mma3 (g32 path, so glu too) stores() skipped the add 0x7F7F7F7F / xor 0x80808080, and compute() ran, per kb and n-tile j, mma.s8.s8(-1 bytes, B_j, 0x4B400000) -> %cc, then the two mma.u8.s8 with C = %cc (12 mma per kb instead of 8).

Decision: scope
