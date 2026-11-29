---
tag: pdl-early-weight-prefetch
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: not benchmarked. In the default build and the standalone bench the only part left is the early L2 prefetch of the warp's own rows, and that was already measured neutral or slower (intra-warp-k-step-l2-prefetch 0.949/0.980, cross-wave-l2-prefetch ~1.0). The earlier PDL build gave about +2% decode end to end. Generator unchanged.
source: 20261129-173519-matvec_t2q/s1-arc2
date: 2026-11-29
---
Overlapping matvec_t2q with the previous kernel (griddepcontrol.launch_dependents early, weight prefetch.global.L2 before griddepcontrol.wait) would hide launch gaps and start the DRAM weight stream earlier.

Change: None submitted. The generator already has this as the PDL=1 variant (prefetch loop, then griddepcontrol.wait/launch_dependents). It only works in `make gpu-pdl`, because the default host (shared/gpu.asm, not PDL) and the probe bench do not set the programmatic-stream-serialization launch attribute. Turning PDL on needs host changes, which are out of scope. Also, griddepcontrol is sm_90+ and the default module has to stay .target sm_80.

Decision: scope
