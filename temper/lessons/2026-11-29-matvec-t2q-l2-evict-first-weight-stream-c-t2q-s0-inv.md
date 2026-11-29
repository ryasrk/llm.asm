---
tag: l2-evict-first-weight-stream
target: matvec_t2q
outcome: neutral
evidence: class exact; matvec_t2q x1.005 (86.7->85.1 us); KL 1.41e-04 vs 1.41e-04
source: 20261129-125654-matvec_t2q/s0-inv
date: 2026-11-29
---
Marking matvec_t2q's streamed weight codes and scales evict_first in L2 (createpolicy + .L2::cache_hint) stops the 18 MB weight stream from displacing the activations and output lines that are reused, so weight misses stall less.

Change: In matvec_t2q only: a createpolicy.fractional.L2::evict_first.b64 at kernel start and .L2::cache_hint with that policy on the two ld.global.nc weight loads (codes v4.u32, scales v2.b16); math is unchanged, so results are bit-identical.

Decision: no win: no kernel speedup above margin
