---
tag: l2-evict-last-activations
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: tests ALL PASS (bit-exact); median_ratio 0.962 (8 rounds, very noisy 0.64-1.19), 0.998 (16 rounds, win_frac 0.5) -> neutral. The activations (4-12 KB) already stay in L2 without a hint; decode is limited by the DRAM weight stream.
source: 20261129-173519-matvec_t2q/s0-arc1
date: 2026-11-29
---
Marking matvec_t2q's activation loads (xq, xs), which every block re-reads, as evict_last in L2 (createpolicy.fractional.L2::evict_last + .L2::cache_hint) keeps them resident against the 18 MB weight stream so the activation loads that come before each step's weight loads stall less.

Change: In matvec_t2q only: one createpolicy.fractional.L2::evict_last.b64 before the K loop and .L2::cache_hint with that policy on the four xq v4 loads and the xs v2 load; weights unchanged. Reverted.

Decision: scope
