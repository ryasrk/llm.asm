---
tag: epilogue-fusion
target: matmul_t2q_glu
outcome: win
evidence: gate+up+silu_q in one kernel: removes f32 gate/up buffers and a kernel; pp512 11.07k -> 12.16k with the other fusions
source: manual
date: 2026-11-29
---
Interleave gate and up rows of the same channels in one block so SiLU(gate)*up and the int8 quantization happen in the epilogue. Bit-identical to mma3 gate + mma3 up + silu_q.
