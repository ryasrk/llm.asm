---
tag: hoist-weight-loads
target: matvec_t2q
outcome: neutral
evidence: class exact; x1.178 with weights warm in L2; from DRAM x1.018 / x1.013 (below the 2% margin)
source: 20261129-115639-matvec_t2q/s0-inv
date: 2026-11-29
---
Issuing all 4 rows' 16B weight-code and scale loads at the top of each K step, before the activation loads and dp4a math, puts every DRAM request of the step in flight at once instead of row by row, hiding more latency at no extra register cost.

Change: Split the matvec_t2q loop body into wload() (all R rows' ld.global.nc codes+scales into per-row registers) followed by compute() (activation loads, block sums, dp4a in the original order), so the arithmetic and summation order are unchanged (bit-identical).

Decision: no win: end-to-end regression
