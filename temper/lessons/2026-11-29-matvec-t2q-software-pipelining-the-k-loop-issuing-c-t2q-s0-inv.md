---
tag: software-pipelining-the-k-loop-issuing
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: median_ratio 0.987 (8 rounds), 0.976 and 0.978 (12 rounds each), i.e. neutral/slightly slower from DRAM; tests ALL PASS.
source: 20261129-122028-matvec_t2q/s0-inv
date: 2026-11-29
---
Software-pipelining the K loop (issuing step i+1's weight-code and scale loads for all 4 rows before step i's dp4a math) would overlap DRAM round-trips for multi-step rows (down proj, K=6144: 3 serialized steps per warp).

Change: Tried a double-buffered weight-register prologue/loop in matvec_t2q (predicated next-step loads, mov rotation, unchanged summation order so bit-identical; ALL PASS); generator reverted to HEAD because it did not help.

Decision: scope
