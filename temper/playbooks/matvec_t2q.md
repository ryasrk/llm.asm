# Playbook: matvec_t2q

<!-- temper consolidate: 2026-11-29, method: claude -p --model sonnet, cost $0.13, lessons: 28 for this target + 0 related -->

Consolidated from the lesson files in temper/lessons/ (cited in brackets); every number below occurs in the cited lessons. The raw lessons follow in the prompt and win when they disagree.

## What worked
- Transposed warp reduction (matvec_t2q R=4 epilogue, bit-identical, 6 shuffles and 4 parallel stores instead of the 20-shuffle serial epilogue) was recorded as a win with x1.278 only with weights warm in L2 (51.5 us = 305 GB/s, above DRAM). From DRAM it measured x0.968-1.043, median x1.021, ~+2%, at the 2% margin. [2026-11-29-matvec-t2q-transposed-warp-reduction-c-t2q-s0-arc.md]
- Its correction: the DRAM-resident re-measurement first showed the gain disappearing, and later replicated runs gave x1.032, x1.021, x1.043 (plus earlier x1.01, x0.968). A small real gain of about 2% is likely but not firmly established. [2026-11-29-matvec-t2q-transposed-warp-reduction-c-t2q-s0-arc.md]

## Exhausted (measured, no gain)
- **L2 hints and load qualifiers:** `L1::no_allocate` on weights gave no measurable decode change. [2026-11-28-matvec-noalloc.md]
- `.L2::256B` prefetch-size hint on code and scale loads: x0.987 (95.6->100.8 us), no kernel speedup above margin. [2026-11-29-matvec-t2q-adding-the-l2-256b-prefetch-size-hint-c-t2q-s1-inv.md]
- evict_first on the weight stream: x1.005 (86.7->85.1 us), no speedup above margin. [2026-11-29-matvec-t2q-l2-evict-first-weight-stream-c-t2q-s0-inv.md]
- evict_last on xq/xs: 0.962, 0.998. The activations (4-12 KB) already stay in L2 and decode is limited by the DRAM weight stream. [2026-11-29-matvec-t2q-l2-evict-last-activations--t2q-s0-arc1.md]
- **L2 prefetch:** cross-wave prefetch of the tail wave's rows: 1.005, 1.018, 0.970, neutral within noise. [2026-11-29-matvec-t2q-cross-wave-l2-prefetch-c-t2q-s0-arc.md]
- Intra-warp prefetch of later K steps: 0.949 and 0.980 (slower). ld.global.nc for activations: 0.975, 1.001 (neutral). [2026-11-29-matvec-t2q-intra-warp-k-step-l2-prefetch-c-t2q-s1-inv.md]
- PDL with weight prefetch: ~+2% decode (274 -> 280 median), within noise. It stays opt-in as `make gpu-pdl`. [2026-11-29-pdl.md]
- PDL revisited (not benchmarked): the default host and probe bench don't set the launch attribute, host changes are out of scope, and griddepcontrol is sm_90+ while the default module must stay sm_80. [2026-11-29-matvec-t2q-pdl-early-weight-prefetch--t2q-s1-arc2.md]
- **Load ordering and K-loop pipelining:** hoisting all rows' loads gave x1.178 warm in L2 but only x1.018 / x1.013 from DRAM (below margin; end-to-end regression). [2026-11-29-matvec-t2q-hoist-weight-loads-c-t2q-s0-inv.md]
- Register double-buffering of the next K step: 0.987, 0.976, 0.978, neutral/slightly slower. [2026-11-29-matvec-t2q-software-pipelining-the-k-loop-issuing-c-t2q-s0-inv.md]
- The whole next-step prefetch/double-buffer family is covered (follow-up not benchmarked). With K=2048 each warp does one step, so there is nothing to overlap. [2026-11-29-matvec-t2q-register-double-buffer-k-loop-family-exh--t2q-s1-inv0.md]
- **Shared-memory staging:** cp.async weight staging: x0.956 (93.1->92.4 us), kernel and end-to-end regression. [2026-11-29-matvec-t2q-cp-async-weight-staging--t2q-s0-arc0.md]
- Block-shared cp.async activation stage: 0.922, 1.142, 1.037, 0.993, 1.022; median ~1.02, inconsistent, treated as noise. [2026-11-29-matvec-t2q-cp-async-block-shared-activation-stage--t2q-s1-arc0.md]
- **Wider or coalesced loads:** warp-span v4 weight load through shared memory: x0.984 (82.3->82.7 us). [2026-11-29-matvec-t2q-warp-span-coalesced-v4-weight-load--t2q-s0-inv1.md]
- Warp-wide 128-bit scale load: 1.090 (very noisy), then 0.998, 0.990. Accesses were already fully coalesced, so the DRAM sectors fetched don't change. [2026-11-29-matvec-t2q-warp-wide-128bit-scale-load--t2q-s0-inv1.md]
- **Access order and locality:** warp-interleaved row mapping: 0.935, 1.048, 1.042, 0.998. Each block already streams one contiguous 20 KB region. [2026-11-29-matvec-t2q-warp-interleaved-row-mapping--t2q-s0-arc1.md]
- Row-contiguous K order for K > 2048: 1.027, 0.984, 0.959. Within-row locality isn't the limit, and per-row reloads and 4 serialized row round trips cancel any gain. [2026-11-29-matvec-t2q-row-contiguous-k-order-for-long-rows--t2q-s0-arc0.md]
- **Rows per warp:** R=1 lost, x0.971 (90.1->93.5 us). [2026-11-29-matvec-t2q-one-row-per-warp--t2q-s0-inv0.md]
- R=2 with {16, 256}: 0.978, neutral or slightly slower. [2026-11-29-matvec-t2q-two-rows-per-warp--t2q-s0-inv2.md]
- 32-row blocks: R=2/512 threads gave 1.022 then 0.952 (slower); R=8/128 threads gave 0.996 (neutral). [2026-11-29-matvec-t2q-warp-row-regrouping-32-row-block--t2q-s0-inv0.md]
- **Occupancy and block size:** .minnctapersm N=5 (48 regs, 40 B spill): 1.051, 0.999, 1.017. N=6 (40 regs, 80 B spill): 0.992, 0.983. Spills cancel the extra occupancy. [2026-11-29-matvec-t2q-matvec-t2q-uses-60-registers-4-c-t2q-s0-arc.md]
- Spill-free .maxnreg 48: x0.976 (75.3->76.8 us), regression. [2026-11-29-matvec-t2q-cutting-matvec-t2q-to-48-or-c-t2q-s1-arc.md]
- 64-thread blocks: 1.015, 1.009; 128-thread blocks: 1.009, all below margin. [2026-11-29-matvec-t2q-small-block-occupancy-granularity--t2q-s0-arc2.md]
- **ALU cuts:** in-place-mask decode was ~+1.5%, below margin, because decode stays DRAM-bound. [2026-11-29-matvec-t2q-in-place-mask-dp4a-code-decode-c-t2q-s1-arc.md]
- Seeding the dp4a chain with the negated block sum: 1.027 (very noisy), 1.013, neutral. [2026-11-29-matvec-t2q-dp4a-chain-seeded-with-neg-block-sum--t2q-s1-inv1.md]
- int8 mma / prmt decode (analysis only, not run): N=1 wastes 7/8 of mma columns and needs re-tiling; prmt cannot extract 2-bit fields. The kernel runs at 163 GB/s with idle ALUs. [2026-11-29-matvec-t2q-int8-mma-matvec-decode--t2q-s1-arc1.md]
- **Epilogue stores:** lane-parallel row stores lost, x0.892 (86.2->89.8 us), kernel and end-to-end regression. [2026-11-29-matvec-t2q-lane-parallel-row-stores--t2q-s1-inv2.md]

## Open directions
- Re-test the transposed reduction together with other epilogue or load-side changes. [2026-11-29-matvec-t2q-transposed-warp-reduction-c-t2q-s0-arc.md]
- PDL's repeatable-looking but within-noise ~+2% decode would need host launch-attribute changes (out of scope for the kernel proposer). [2026-11-29-pdl.md] [2026-11-29-matvec-t2q-pdl-early-weight-prefetch--t2q-s1-arc2.md]
- Any new idea should target the DRAM weight stream, since ALU savings and activation caching did not show. [2026-11-29-matvec-t2q-in-place-mask-dp4a-code-decode-c-t2q-s1-arc.md] [2026-11-29-matvec-t2q-l2-evict-last-activations--t2q-s0-arc1.md]
- Headroom may be limited: one bench had base at ~80-88 us/call (~205-225 GB/s) against a 253 GB/s copy rate. [2026-11-29-matvec-t2q-intra-warp-k-step-l2-prefetch-c-t2q-s1-inv.md]

## Measurement pitfalls
- Reusing one 15.7 MB weight set fits the 32 MB L2 and inflates gains. Rotate inputs over 144 MB so they are DRAM-resident, as in real decode. [2026-11-29-matvec-t2q-transposed-warp-reduction-c-t2q-s0-arc.md]
- Warm-L2 speedups can vanish from DRAM: hoisting showed x1.178 warm against x1.018 / x1.013. [2026-11-29-matvec-t2q-hoist-weight-loads-c-t2q-s0-inv.md]
- Short runs are very noisy (per-round 0.82-1.91 at 8 rounds). Replicate with more rounds. [2026-11-29-matvec-t2q-warp-row-regrouping-32-row-block--t2q-s0-inv0.md]
- A high first reading can collapse on repeat: 1.090, then 0.998 and 0.990. [2026-11-29-matvec-t2q-warp-wide-128bit-scale-load--t2q-s0-inv1.md]
- A printed ratio and its us pair can point different ways (x0.956 with 93.1->92.4 us), so don't judge from the us pair alone. [2026-11-29-matvec-t2q-cp-async-weight-staging--t2q-s0-arc0.md]
