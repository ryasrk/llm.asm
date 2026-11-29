---
tag: in-place-mask-dp4a-code-decode
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: tests ALL PASS (matvec rel_err 4.60e-07, same as base); registers unchanged at 60; median_ratio 0.976 (8 rounds), 1.032, 1.031 (12), 1.007, 1.015 (16) -> ~+1.5%, below the 2% margin. Decode stays DRAM-bound, so cutting ALU work does not show.
source: 20261129-125654-matvec_t2q/s1-arc
date: 2026-11-29
---
Decoding the 2-bit codes by masking them in place (w & (0x03030303<<2m), no shift) and dividing the dp4a chain by 4 between fields, with the chain seeded at -64*sum(q), cuts ALU work per row by about 8 of 23 instructions per 32-block, and that shortens each short-lived warp's compute phase between DRAM rounds.

Change: matvec_t2q only: per 32-block the chain runs fields m=3..0 with masked operands and shr.s32 by 2 between fields; the 0x01010101 correction is folded into the chain seed (sq*-64), which drops the sub. The integer dot is exact, so the output is bit-identical.

Decision: scope
