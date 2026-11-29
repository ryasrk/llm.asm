---
tag: cp-async-weight-staging
target: matvec_t2q
outcome: loss
evidence: class exact; matvec_t2q x0.956 (93.1->92.4 us); KL 2.24e-04 vs 2.24e-04
source: 20261129-172757-matvec_t2q/s0-arc0
date: 2026-11-29
---
Staging each lane's weight codes (16B, cp.async.cg) and scales (4B, cp.async.ca) for all 4 rows through private shared-memory slots puts the whole step's weight stream in flight before the activation loads without holding registers, and lets the next K step of row r be issued as soon as row r is read, overlapping DRAM latency with compute.

Change: In matvec_t2q only (cpa=True): an 80 B/lane shared slot (20 KB/block), prologue cp.async of step 0 for all rows, cp.async.wait_all after the activation loads, ld.shared instead of ld.global.nc for codes/scales, and per-row cp.async of the next step right after the row's slot is read. Arithmetic is unchanged; no barriers are needed because every lane reads only its own slot.

Decision: no win: kernel regression, no kernel speedup above margin, end-to-end regression
