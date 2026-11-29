---
tag: matvec-t2q-uses-60-registers-4
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: N=5 median_ratio 1.051 (8 rounds), then 0.999 and 1.017 (16 rounds); N=6 0.992 (8 rounds), 0.983 (16 rounds). Neutral within noise; the extra occupancy is cancelled by the spills and does not help DRAM-resident decode.
source: 20261129-122028-matvec_t2q/s0-arc
date: 2026-11-29
---
matvec_t2q uses 60 registers (4 blocks/SM = 104 resident blocks on 26 SMs), so the 128- and 192-block launches run in two waves; forcing 5-6 blocks/SM with .maxntid 256 + .minnctapersm should shorten the tail wave and keep more DRAM requests in flight.

Change: Tried adding `.maxntid 256,1,1` / `.minnctapersm N` (N=5 -> 48 regs, 40 B spill; N=6 -> 40 regs, 80 B spill) to matvec_t2q; code otherwise unchanged (bit-exact, ALL PASS). Reverted: generator left unchanged.

Decision: scope
