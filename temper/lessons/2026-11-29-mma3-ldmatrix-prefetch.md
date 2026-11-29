---
tag: ldmatrix-register-prefetch
target: matmul_t2q_mma3
outcome: win
evidence: 64x128 tiles + ldmatrix.x4 fragments + next-K-stage global loads issued before the current stage's mma; pp512 7.3k -> ~11.8k tok/s (with per-128 scales)
source: manual
date: 2026-11-29
---
Larger tiles (32*WM rows x 32*WN tokens, 2x4 warps) plus ldmatrix and register prefetch of the next stage. Shared row stride 144 bytes avoids bank conflicts.
