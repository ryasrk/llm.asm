---
tag: two-ctas-per-sm-register-diet
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: test_ptx ALL PASS, PASS lines identical to base (bit-exact). Spill at 128 regs: 192 B with m-half-outer order (worse than the 88 B of the directive alone), 72 B after the address diet, 32 B after dropping the xq/scale prefetch; it never reached 0 (the judge rejects any spill). The 32 B-spill / 2 CTA version: median_ratio 0.946 (8 rounds, win_frac 0.125, 696.1 -> 740.0 us).
source: 20261129-215337-matmul_t2q_mma3/s2-arc0
date: 2026-11-29
---
Cutting matmul_t2q_mma3's live registers (fewer 64-bit address registers, 16 instead of 32 live int accumulators, no register prefetch of xq/scales) would let .maxntid 256 + .minnctapersm 2 fit 2 CTAs/SM at 128 registers without spills, and a second CTA would hide load and barrier latency better than the register prefetch.

Change: Explored only (generator restored, diff at /tmp/s2-arc0_2cta_lowreg.diff). mma3 only: .minnctapersm 2 directive, xq source pointers as 32-bit offsets, sB stores from one base with immediates, kb-outer/m-half-inner mma order (same per-element float order), xq and scale loads moved from the prefetch to store time, so only the code words are prefetched.

Decision: scope
