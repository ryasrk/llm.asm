---
tag: l1-no-allocate
target: matvec_t2q
outcome: neutral
evidence: ld.global.nc.L1::no_allocate on weights: no measurable decode change
source: manual
date: 2026-11-29
---
Variant hook MV_VARIANTS=R,noalloc in the generator.
