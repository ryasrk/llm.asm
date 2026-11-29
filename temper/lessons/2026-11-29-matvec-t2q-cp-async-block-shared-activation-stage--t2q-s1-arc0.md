---
tag: cp-async-block-shared-activation-stage
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: tests ALL PASS with the same rel_err as base (bit-exact path: mv_t2q_2048 1.15e-07, mv_t2q_6144 1.05e-07); median_ratio 0.922 (8 rounds), 1.142, 1.037, 0.993 (16 rounds each), 1.022 (24 rounds). The median of the runs is ~1.02, at the 2% margin and not consistent, so it is noise. Generator restored; the candidate is saved at /tmp/s1-arc0_gen_cpasync_act.py.
source: 20261129-173519-matvec_t2q/s1-arc0
date: 2026-11-29
---
All 8 warps of a matvec_t2q block walk the same K steps, so staging each step's activations (2 KB xq + 256 B xs) once per block in shared memory with cp.async.cg, while every lane's 4-row weight loads are already in flight, should take the 8x-duplicated L2 activation loads off the weight stream's critical path.

Change: matvec_t2q: block-uniform K loop; threads 0-143 cp.async the step's xq/xs into a 2304 B XOR-swizzled (bank-conflict-free) shared stage, all rows' weight codes/scales are loaded before cp.async.wait_group 0 + bar.sync, and the dp4a math reads q from ld.shared (early-exit ret removed, since clamped rows are never stored); the arithmetic is unchanged.

Decision: scope
