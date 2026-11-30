---
tag: vectorized-permuted-xscale-smem-loads
target: matmul_t2q_mma3
outcome: win
evidence: class exact; matmul_t2q_glu x0.988 (805.0->765.2 us); matmul_t2q_mma3 x1.023 (628.0->615.0 us); KL 1.67e-04 vs 1.67e-04
source: 20261129-215337-matmul_t2q_mma3/s0-inv1
date: 2026-11-29
---
In matmul_t2q_mma3's per-32 fac epilogue each lane reads its 8 activation scales (tokens 32wn+8j+2t+{0,1}) with 4 ld.shared.v2 per 32-block; permuting the sXs token layout so those 8 floats are contiguous lets 2 conflict-free ld.shared.v4 replace them, cutting shared-load instructions in the inner loop.

Change: In matmul_t2q_mma3 (fac path, also used by matmul_t2q_glu) the token-scale store slot is permuted to 32wn+8t+2j+e (computed once in the prologue), the lane's read base becomes 32wn+8t, and epilogue_fac uses 2 ld.shared.v4.f32 per kb instead of 4 v2; the math and its order are unchanged.

Decision: win
