---
tag: dp4a-chain-seeded-with-neg-block-sum
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: tests ALL PASS (mv_t2q_2048 rel_err 1.15e-07, mv_t2q_6144 1.05e-07, same as base); median_ratio 1.027 (12 rounds, win_frac 0.75, very noisy 0.62-1.50), then 1.013 (16 rounds, win_frac 0.5; base 81.3 us vs cand 84.2 us median) -> neutral, below the 2% margin. Like in-place-mask-dp4a-code-decode, cutting integer ALU work does not show while decode is DRAM-bound.
source: 20261129-173519-matvec_t2q/s1-inv1
date: 2026-11-29
---
Seeding each row's dp4a chain with the negated activation block sum (computed once per step, shared by all rows) instead of 0 removes the per-row `sub.s32 dt, dt, sq` (8 instructions per warp step at R=4), bit-exactly, shortening the short-lived warps' compute phase.

Change: In matvec_t2q only: one `neg.s32 %nsq{b}` per 32-block after the sum-of-q dp4a chain; the first code dp4a uses %nsq{b} as its accumulator and the per-row sub.s32 is dropped (integer math, bit-identical). Generator restored afterwards.

Decision: scope
