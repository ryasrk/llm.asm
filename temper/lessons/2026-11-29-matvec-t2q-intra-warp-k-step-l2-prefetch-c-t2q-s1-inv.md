---
tag: intra-warp-k-step-l2-prefetch
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: prefetch: tests ALL PASS bit-exact; median_ratio 0.949 and 0.980 (16 rounds each) -> slower. ld.global.nc activations: median_ratio 0.975 (8 rounds), 1.001 (16 rounds) -> neutral. Base measured ~80-88 us/call in this bench (~205-225 GB/s, already close to the 253 GB/s copy rate).
source: 20261129-125654-matvec_t2q/s1-inv
date: 2026-11-29
---
For K > 2048 (down proj, K=6144, 3 serialized 512-byte steps per warp at only ~2.5 blocks/SM) issuing prefetch.global.L2 for all later K steps' codes and scales of the warp's 4 rows at kernel start would put the whole row stream in flight in one DRAM round trip without holding extra registers.

Change: Added a prologue loop in matvec_t2q before the K loop that prefetches (prefetch.global.L2) the code and scale addresses of steps 1..n-1 for all R rows (no-op for K=2048); also separately tried ld.global.nc for the xq/xs activation loads.

Decision: scope
