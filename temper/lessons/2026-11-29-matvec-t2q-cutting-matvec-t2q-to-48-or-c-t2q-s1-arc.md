---
tag: cutting-matvec-t2q-to-48-or
target: matvec_t2q
outcome: loss
evidence: class exact; matvec_t2q x0.976 (75.3->76.8 us); KL 1.48e-04 vs 1.48e-04
source: 20261129-122028-matvec_t2q/s1-arc
date: 2026-11-29
---
Cutting matvec_t2q to <=48 (or 40) registers without spilling, by loading the activations one 32-block at a time after hoisting all 4 rows' weight loads, would raise residency from 4 to 5-6 blocks/SM so qkv (128 blocks) fits in one wave and more DRAM loads are in flight.

Change: Kept the per-row summation order (b0 then b1, so results are bit-identical), hoisted all rows' 16B code + 4B scale loads, staged activations 8 registers at a time, and added .maxnreg 48 (spill-free, 48 regs).

Decision: no win: kernel regression, no kernel speedup above margin
