---
tag: pdl-mma3-weight-loads-before-griddep-wai
target: matmul_t2q_mma3
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: not benchmarked; the default-build output would be byte-identical to base (ratio 1.0 by construction)
source: 20261129-215337-matmul_t2q_mma3/s1-arc0
date: 2026-11-29
---
Issuing matmul_t2q_mma3's stage-0 weight code/scale loads (which never depend on the previous kernel) before griddepcontrol.wait, with launch_dependents early, would overlap its prologue with the previous kernel's tail.

Change: None submitted; generator unchanged. griddepcontrol is sm_90+ and illegal in the default `.target sm_80` PTX, and only does something when the host launches with programmatic stream serialization (the `make gpu-pdl` build, where scripts/pdl_ptx.py already inserts wait+launch_dependents at the top of every kernel). The judge's standalone benchmark launches the default build without PDL, so a PDL=1-only placement change cannot show there, and in the default build all that is left is an early L2 prefetch of the CTA's weights, which cta-weight-tile-l2-prefetch already measured as neutral (1.011 / 1.002).

Decision: scope
