---
tag: int8-mma-matvec-decode
target: matvec_t2q
outcome: neutral
evidence: explored by the proposer, not submitted; its measurement: not run; lessons show that cutting ALU work in this DRAM-bound kernel does not move the DRAM-resident timing (in-place-mask decode +1.5%, transposed reduction +2%, hoisting +1.5%), and this kernel runs at 163 GB/s with idle ALUs.
source: 20261129-173519-matvec_t2q/s1-arc1
date: 2026-11-29
---
Replacing the per-row dp4a chain of matvec_t2q with int8 mma.sync.m16n8k32 (weights as A fragments, the one activation column as B) or a prmt/lop3 byte decode would cut the inner-loop instruction count, and the int32 dot stays exact, so results stay bit-identical.

Change: None submitted; generator left unchanged. Analysis only: with N=1, mma.sync wastes 7/8 of its columns, and it would need a 16-row A tile per warp (today R=4), which means re-tiling and a shared-memory transpose of the 2-bit codes. The prmt/lop3 decode variants reduce to the in-place-mask decode (measured ~+1.5%, below margin) or to the shr+and the kernel already uses, because prmt selects whole bytes and cannot pull out 2-bit fields.

Decision: scope
