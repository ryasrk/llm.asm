# Temper: a self-evolving kernel harness for llm.asm

Status: milestone 1 built (`temper/`). Tracked as R10 in [ROADMAP.md](ROADMAP.md). Background:
[research/2026-11-landscape.md](research/2026-11-landscape.md) sections 2-4.

The name comes from tempering steel: heat, test, keep only what holds.

## Usage

```bash
PY=~/LLM/.venv/bin/python
$PY -m temper selftest                      # verify the harness itself with replays (no LLM, ~10 min)
$PY -m temper gate                          # judge your working-copy scripts/gen_t2_ptx.py vs HEAD
$PY -m temper run --target matvec_t2q --steps 2 --model opus --budget 5
$PY -m temper lessons [--prune]
```

Runs live in `~/LLM/temper-runs/<run-id>/` (`run.log`, `report.md`, `cand/<id>/verdict.json`,
`patch.diff`, `prompt.txt`, `proposer.log`). Kept changes are commits on branch `temper/<run-id>`;
nothing is merged into `main` automatically.

## Implementation (temper/)

| file | role |
|---|---|
| `judge.py` | gate pipeline + measurement + win decision (trusted; runs from the main repo) |
| `probe.py` | GPU subprocess: kernel resources, hidden differential tests, interleaved A/B kernel timing |
| `e2e.py` | engine-binary checks: KL vs the FP32 (`-DNO_T2`) reference, greedy tokens, tok/s A/B |
| `tree.py` | git worktrees, scope check, bwrap-sandboxed generator, PTX entry/signature parsing |
| `build.py` | builds `asm-llm-gpu` variants in the judge tree with a given PTX include |
| `proposer.py` | `ClaudeProposer` (headless Claude Code in bwrap, writes only its worktree), `ReplayProposer` |
| `loop.py` | a run: branch, steps of invariant + architecture candidates, compose, confirm, keep, reflect |
| `lessons.py` + `lessons/` | evidence library (seeded from this repo's manual kernel history), pruning |
| `knowledge/sm120.md` | architecture pack given to every proposer |
| `replays.py` | self-test: a known win and negative cases the judge must decide correctly |

Gates in order (cheapest first): scope, generate (sandbox), static (same entries and parameter
lists, at least one kernel changed), resources (no new spills, max threads >= launch block), unit
(`test_ptx.py` from the judge tree), hidden (secret-seeded random shapes vs the base kernel,
canaries, classifies `exact` / `tolerance`), greedy (exact class: identical tokens), kl (24 prompts
screening, 120 before keeping; a bit-exact change instead proves byte-identical logits on 120
prompts). Then kernel A/B (12 interleaved rounds, win = median ratio >= 1.02 and faster in >= 75% of
rounds, no changed kernel slower than 0.98) and end-to-end A/B on the metrics the changed kernels can
affect (decode for `matvec_t2q`, prefill for the prefill kernels; no metric below 0.95; re-measured
longer when the kernel wins but the end-to-end check disagrees).

**Noise handling.** Kernel wins must replicate: a kernel that clears the margin is measured again in
a fresh process with twice the rounds and must clear it both times. The end-to-end guard compares both
best-of-N and medians and rejects only when both show a regression: the GPU flips between two clock
states ~25% apart (the same binary measured 307-383 tok/s decode), which moves one estimator, while a
real regression moves both. Proposers record measured negative results as lessons (`result: no gain`).

**Benchmark inputs are DRAM-resident.** The kernel A/B replicates its inputs into enough independent
sets to exceed 4x the 32 MB L2 and rotates through them, like the engine's 28 layers of distinct
weights. The first version reused one set (15.7 MB for decode), which fits in L2.

## Results log

- **Run 1** (2026-11-29, `matvec_t2q`, Claude Opus, 2 candidates, $0.98): the architecture candidate
  (transposed warp reduction: 6 shuffles instead of 20, bit-exact) measured x1.28 and was kept; the
  invariant candidate (hoist all rows' weight loads) measured x1.18. **Both were artifacts of the
  warm-L2 benchmark**: 51.5 us for 15.7 MB is 305 GB/s, above what the memory can deliver (253 GB/s
  copy). From DRAM they measure x1.01 / x0.97 and x1.02 / x1.01. Fixed by the DRAM-resident
  benchmark; the patch is now self-test case `neg-l2-artifact`, the branch was deleted and both lessons
  corrected. Real decode matvec runs at ~165 GB/s, so there is headroom, but it is in DRAM
  efficiency, not in the reduction. (With replicated measurements later: the reduction gives ~+2%
  from DRAM, at the margin; the self-test now only asserts it never shows the x1.28 artifact.)
- **Run 2** (`matvec_t2q`, 2 steps, $2.93): nothing kept. Measured and recorded as lessons: K-loop
  software pipelining x0.98, `.minnctapersm` occupancy (spills) ~x1.00, `.L2::256B` hint ~x1.01,
  48-register budget x0.997. Proposer conclusion: occupancy and register budget do not limit the
  kernel from DRAM. Exposed two judge weaknesses, both fixed: e2e decode noise (bimodal clocks) and
  single-measurement wins at the margin.

## Goal

An agent loop that improves llm.asm's GPU kernels (`scripts/gen_t2_ptx.py` ->
`shared/kernels_t2.ptx.inc`) and only keeps changes that are provably correct, accurate and faster,
while building a library of transformation lessons.

What the published systems lack and Temper has:

- hand-written PTX for a whole inference engine, not isolated PyTorch operators;
- an accuracy gate on real model outputs (KL over wikitext prompts), not only token matching (AMK)
  or behavioural contrast (Harness2);
- hard verifiers in a Harness2-style propose/compose loop;
- anti-reward-hacking by construction (KernelBench-Verified, SOL-ExecBench lessons).

## Loop

1. **Propose.** The agent edits one kernel generator function. Two candidates per step, as in
   Harness2:
   - *invariant*: a general technique (register prefetch, fusion, vectorized loads, tiling);
   - *architecture*: an sm_120-specific change (`ldmatrix`, mma shapes, smem layout, PDL).
   Each request carries an architecture knowledge pack (PTXBench: without one, models rarely use the
   requested instructions): measured peaks (int8 mma 69.5 Tmac/s, f16->f32 18, f16->f16 36, bf16 18,
   f32x2 no gain), WSL2 caveats, the int8 layout and scale rules, past lessons.
2. **Gates** (read-only to the agent, run in order, cheapest first):
   1. PTX JIT compiles (`cuModuleLoadData`), register / smem use reported.
   2. `scripts/test_ptx.py`: bit-exact where the kernel claims it, tolerance otherwise; plus a hidden
      shape set the agent never sees.
   3. Resource gate: no increase in peak VRAM; register spills flagged.
   4. `scripts/prefill_kl.py` against the `-DNO_T2` FP32 reference: mean KL within noise of the
      current production kernels (per-build noise is ~4e-4 KL, so compare over 120 prompts and
      require no top-1 regression beyond near-ties).
   5. `scripts/regress.py` (golden tokens, batched vs per-token prefill, PPL).
3. **Measure.** `scripts/bench_kernels.py` + end-to-end prefill (512 / 1500 / 4096) and decode.
   This laptop GPU is noisy: interleaved A/B runs, median of N, win only above a margin
   (start at 2%).
4. **Compose / keep or revert.** A composer merges compatible winners, or keeps the current kernel.
   Every kept change cites its gate and benchmark numbers. Losers are recorded too.
5. **Reflect.** Lessons that held up go into `temper/lessons/` (one file per lesson, with evidence and
   the hardware it was measured on). The library is pruned: lessons contradicted by later evidence
   are removed.

## Safety and anti-gaming

- The agent works in a git worktree; only `scripts/gen_t2_ptx.py` (and an optional scratch file)
  are writable. Tests, KL script, benchmark, reference builds and models are read-only.
- No network during runs (Harness2's executor downloaded its rubric).
- Hidden test shapes and hidden KL prompts rotate per round.
- Scores count memory and registers, not just time; identity / copy-the-reference outputs fail the
  bit-exact and KL gates by construction.
- A human approves promotion to `main`.

## Backends

- Proposer: any strong coding model (Claude Code / Codex), or llm.asm itself through `/v1/responses`
  (R2) for cheap local experiments.
- Seed data: this repo's history of manual kernel work (matmul_t2q -> mma -> mma3 -> fac -> glu,
  attention FP32 -> TC f16, per-128 rejected for accuracy) as the first lessons.

## First milestone

1. `temper/run.py`: worktree, gate runner, A/B benchmark with margin, JSON report per candidate.
2. Reproduce one known manual win automatically (e.g. glu fusion) from a pre-fusion checkpoint.
3. One open-ended round on decode `matvec_t2q`.

Success = the loop never promotes a change that fails a gate, and finds at least one real (>2%,
repeatable) win humans had not made.
