---
tag: pre-barrier-next-stage-load-issue
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: test_ptx ALL PASS (mma3 rel_err same as base, glu bit-exact); median_ratio 0.983 (8 rounds, win_frac 0.125, 624.6 -> 636.4 us) and 0.989 (8 rounds, win_frac 0.25, 620.4 -> 631.8 us). Slightly slower: barrier wait time is not where load latency shows, and the earlier issue likely lengthens register live ranges and the decode warps' critical path. Generator restored.
source: 20261129-215337-matmul_t2q_mma3/s1-inv0
date: 2026-11-29
---
Issuing stage s+1's global loads (weight codes, scales, xq) right after stage s's shared-memory stores, before the first bar.sync instead of after it, puts them in flight while the code-decoding warps finish and the CTA waits at the barrier, so more loads are outstanding per SM.

Change: In matmul_t2q_mma3 (shared with glu) the loop's loads("%r44") and its last-stage guard moved ahead of the post-store bar.sync; math, data and barriers are unchanged.

Decision: scope
