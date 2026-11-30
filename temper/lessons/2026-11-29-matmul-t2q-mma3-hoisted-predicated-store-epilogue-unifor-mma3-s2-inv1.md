---
tag: hoisted-predicated-store-epilogue-unifor
target: matmul_t2q_mma3
outcome: neutral
evidence: class exact; matmul_t2q_mma3 x1.016 (657.1->644.1 us); KL 1.67e-04 vs 1.67e-04
source: 20261129-215337-matmul_t2q_mma3/s2-inv1
date: 2026-11-29
---
matmul_t2q_mma3's final store path recomputes indices and branches on bounds and the acc flag for each of its 32 outputs; computing 8 token pointers and 4+8 bound flags once, taking one uniform branch on acc, and using predicated loads/stores with immediate row offsets (+32*q bytes) cuts the epilogue to about 2-4 instructions per output.

Change: Replaced the per-output store block of the non-glu epilogue in matmul_t2q_mma3 (scripts/gen_t2_ptx.py) with hoisted row/token bases, %pr<4>/%pt<8> bound predicates, 8 per-token 64-bit base pointers, and two fully predicated store sequences (acc != 0: ld+add+st; acc == 0: st), chosen by one bra.uni. Math and add order are unchanged; glu untouched.

Decision: no win: no kernel speedup above margin
