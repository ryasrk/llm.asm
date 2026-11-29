---
tag: warp-interleaved-row-mapping
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: tests ALL PASS (bit-exact); median_ratio 0.935 (8 rounds), 1.048, 1.042, 0.998 (16 rounds each). That is noise around 1.0 with no consistent gain. Each block already streams one contiguous 20 KB region, so reordering accesses inside the block doesn't change DRAM efficiency.
source: 20261129-172757-matvec_t2q/s0-arc1
date: 2026-11-29
---
Mapping warp w of a block to rows base+w, base+8+w, base+16+w, base+24+w (instead of 4 consecutive rows per warp) makes the block's 8 warps hit one contiguous 5 KB span (8 adjacent rows x 640 B) at each row step instead of 8 separate 640 B pieces 2.5 KB apart, which should give GDDR7 longer contiguous bursts and better DRAM page locality.

Change: Added an `il` option to matvec_t2q in scripts/gen_t2_ptx.py: row r = ctaid*nwarps*R + r*nwarps + warp (mad with %ntid/32), used for both the weight row pointers and the output stores. Same per-row arithmetic, so the output is bit-identical. Geometry is unchanged (32 rows, 256 threads).

Decision: scope
