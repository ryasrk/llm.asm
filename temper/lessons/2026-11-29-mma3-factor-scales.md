---
tag: factor-weight-scale
target: matmul_t2q_mma3
outcome: win
evidence: per-32 epilogue 640 us -> 563 us per layer (n=256): weight scale applied once per 128-group
source: manual
date: 2026-11-29
---
When the 4 block scales of a 128-group are equal (PQ2_0), sum float(int dot) * x_scale over the group and apply the weight scale once with one fma. Exact int->float via the 2^23 bias trick. Tolerance class (summation order), KL unchanged within noise.
