---
tag: transposed-warp-reduction
target: matvec_t2q
outcome: neutral
evidence: class exact; x1.278 only with weights warm in L2 (51.5 us = 305 GB/s, above DRAM); from DRAM five measurements x0.968-1.043, median x1.021 -> ~+2%, at the 2% margin
source: 20261129-115639-matvec_t2q/s0-arc
date: 2026-11-29
---
With K=2048 each warp does only one load/compute step, so the 20-shuffle serial epilogue (5 butterfly steps x 4 rows, then lane 0 storing 4 rows one after another) is a real share of each warp's short life; a transposed butterfly cuts it to 6 shuffles and 4 parallel stores without changing any float sum.

Change: matvec_t2q (R=4) epilogue: xor-16 step ships 2 rows, xor-8 ships 1, then xor 4/2/1 on one value; this is the same per-row xor-16,8,4,2,1 tree (fadd commutes, so bit-identical), and lanes 0/8/16/24 each store one row with the same M bound and acc handling. Other R variants keep the old epilogue.

Decision: win

Correction (same day): the first Temper benchmark reused one 15.7 MB weight set, which fits the 32 MB L2. Re-measured with the inputs rotated over 144 MB (DRAM-resident, as in real decode), the gain disappears: decode matvecs are DRAM-bound, so the reduction tail does not matter there.

Later the same day, with replicated DRAM-resident measurements: x1.032, x1.021, x1.043 (plus the earlier x1.01, x0.968). A small real gain of about 2% is likely; worth re-testing together with other epilogue or load-side changes.
