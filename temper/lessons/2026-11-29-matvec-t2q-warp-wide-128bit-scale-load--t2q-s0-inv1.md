---
tag: warp-wide-128bit-scale-load
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: median_ratio 1.090 (8 rounds, very noisy: per-round 0.84-1.81), then 0.998 and 0.990 (16 rounds each) -> neutral. The per-lane accesses (16B codes, 64B activations, 4B coalesced scales) were already fully coalesced 128B segments, so wider scale loads do not change the DRAM sectors fetched.
source: 20261129-172757-matvec_t2q/s0-inv1
date: 2026-11-29
---
Replacing the four per-row 4-byte v2.b16 scale loads per step with one warp-wide 128-bit load (lane 8r+j loads 16B of row r's 128B step scales, staged through 512B of shared memory per warp, each lane then reads its 4B per row with ld.shared) cuts the scale-stream global load instructions 4x and sends full 16B-per-lane requests, which should lift DRAM efficiency.

Change: Tried in matvec_t2q only (gated on K % 2048 == 0 so the loop is warp-uniform; per-lane v2.b16 loads remain the fallback), bit-identical (matvec rel_err 4.60e-07 / 4.55e-07, same as base; ALL PASS). Reverted because it gave no gain.

Decision: scope
