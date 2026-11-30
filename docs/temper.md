# Temper: a self-evolving kernel harness for llm.asm

Status: milestone 1 built (`temper/`). Tracked as R10 in [ROADMAP.md](ROADMAP.md). Background:
[research/2026-11-landscape.md](research/2026-11-landscape.md) sections 2-4.

The name comes from tempering steel: heat, test, keep only what holds.

## Usage

```bash
PY=~/LLM/.venv/bin/python
$PY -m temper chat --target matmul_t2q_mma3      # interactive agent on any model (/model, /provider, /memory); /judge gates, /keep is yours
$PY -m temper tui                           # terminal UI: runs, live logs, GPU temp, job lock; start / stop / promote
$PY -m temper selftest                      # verify the harness itself with replays (no LLM, ~25 min)
$PY -m temper gate                          # judge your working-copy scripts/gen_t2_ptx.py vs HEAD
$PY -m temper run --target matvec_t2q --steps 2 --model opus --budget 5
$PY -m temper run --target matvec_t2q --k 2 --mode parallel --steps 2 --budget 3 --max-cost 20
$PY -m temper lessons [--prune]
```

Runs live in `~/LLM/temper-runs/<run-id>/` (`run.log`, `report.md`, `tree.json`,
`cand/<id>/verdict.json`, `patch.diff`, `delta.diff`, `prompt.txt`, `proposer.log`). Kept changes are
commits on branch `temper/<run-id>`; nothing is merged into `main` automatically.

Run options (Harness2 semantics for `--k` / `--mode`):

| option | meaning |
|---|---|
| `--k K` | proposers per flavor per step (K invariant + K architecture candidates; default 1) |
| `--mode parallel` | a step's K x flavors proposers run concurrently; finished proposals are judged one at a time as they arrive |
| `--mode sequential` | K successive steps of one proposer per flavor, each starting from the last kept change (default; with `--k 1` this is plain `--steps`) |
| `--steps N` | search steps (sequential mode runs N x K steps) |
| `--max-parallel P` | at most P proposers at once (default 3) |
| `--budget USD` | limit per proposer call (`claude --max-budget-usd`) |
| `--max-cost USD` | cap on the summed proposer cost of the whole run |

## Workflow (temper/workflow.py)

Four commands on top of runs. None of them merges or pushes anything.

```bash
$PY -m temper status                       # all runs + totals; --run ID for one run; --json; --all incl. self-tests
$PY -m temper promote RUN                  # plan only; add --yes to execute (GPU, ~15-25 min)
$PY -m temper campaign c.json --dry-run    # allocation plan from the evidence so far; without --dry-run it spends
$PY -m temper consolidate --target matvec_t2q   # temper/playbooks/<target>.md (LLM if available, else deterministic)
$PY -m temper.test_workflow                # tests: status on the real runs, bandit, promote plan, playbook checks
```

**status** reads every run directory and tolerates old runs (no `tree.json`, no `cost_usd`, no
angles; cost is then summed from the proposals, steps from the candidate ids). Per run: target, date,
steps, candidates, proposer cost, kept wins with commit and kernel ratios, near-misses still on the
frontier, an outcome histogram and the branch. Outcomes: `kept` (the commit is still on the run's
branch), `withdrawn` (kept once, branch deleted since: run 1's L2 artifact), `near`, `explored` (the
proposer measured its idea, found no gain and restored the generator), `no-win`, `rejected:<gate>`,
`win-unconfirmed` (failed the 120-prompt gate), `proposer-error`, `skipped`. The summary has total
cost, cost per kept win, attempts and distinct ideas per target and hit rates (win or near-miss per
attempt) per proposer spec, flavor and angle. `--run` adds the candidate table, the search tree and
the lesson files the run wrote.

**promote RUN [--onto REV] [--yes]** is the human-approved path from `temper/<run>` to a local
`promote/<run>` branch. The plan (no `--yes`) lists the kept commits not yet in REV (default
`main`) and checks with `git merge-tree` that they apply. With `--yes`: a fresh worktree of REV
(`<run>/promote/ws`), `cherry-pick -x` of every kept commit, scope check, then the full judge against
REV's generator (`Judge.evaluate` + `confirm`: every gate, kernel A/B with replication, end-to-end
A/B, 120-prompt identity or KL). One deviation from a run's decision: the judge replicates kernel
*wins* but rejects on a single measurement of a *regression* of any changed kernel; promote measures
such a regression twice more (fresh processes, 2x rounds) and overturns it only if both clear
1 - margin and the change otherwise won (correct, replicated kernel win, no end-to-end regression).
Then it regenerates `shared/kernels_t2.ptx.inc` with the sandboxed generator (it must equal the judged
one), runs `make inference gpu gpu-kv8 gpu-kv16 gpu-pdl`, `scripts/test_ptx.py` and
`scripts/regress.py` in that worktree (GPU lock shared), and only if everything passed creates
`promote/<run>`: the cherry-picked commits plus one commit with the regenerated include and a
progress-log line in `docs/ROADMAP.md`. It prints the `git merge --ff-only` command for the human.
All evidence (plan, verdict, gates, ratios, replications, build, test and regress results, earlier
attempts) goes to `<run>/promotion.json`; the log to `<run>/promote/promote.log`.

**campaign CONFIG.json [--dry-run]** spends one total budget over (target, proposer) arms:

```json
{"name": "prefill", "targets": ["matmul_t2q_mma3", "matvec_t2q", "attn_prefill_tcq"],
 "proposers": ["claude-code:opus", "codex"], "max_cost": 30, "per_run_max_cost": 6, "budget": 2,
 "k": 2, "steps": 1, "mode": "parallel", "max_parallel": 3,
 "bandit": {"gamma": 0.95, "prior": [0.5, 0.5], "min_rate": 0.12, "exhaust_rounds": 2, "seed": 0}}
```

Each round runs one `temper run` (subprocess, `--max-cost` = the per-run cap or what is left) on the
arm picked by Thompson sampling on hits per dollar; the evidence (`status` over every run, so history
counts) is re-read after each round. Reward per attempt: kept win 1, near-miss up to 0.5 in proportion
to how close it came to the margin (x1.016 -> 0.4, x1.005 -> 0.125), otherwise 0. The posterior is
Beta(Jeffreys prior + discounted hits / misses), discount 0.95 per attempt so an arm can dry up. An
arm is *exhausted* (never picked) when its last `exhaust_rounds` runs had no win or near-miss and the
90% upper credible hit rate is below `min_rate`; the campaign stops when the budget is spent or every
arm is exhausted. On today's evidence `matvec_t2q` (26 attempts, last near-miss x1.005 three runs ago)
is exhausted (upper bound 0.105) and `matmul_t2q_mma3` is not (0.219); an untried target gets
most of the first rounds. Until `temper run` accepts `--proposer`, every spec falls back to Claude
Code (the campaign says so in its output and in `campaign.json`). Output:
`~/LLM/temper-runs/campaign-<time>-<name>/campaign.json` (every decision with its reason and the arm
statistics it was based on), `summary.md`, `round<N>.log`.

**consolidate [--target K] [--spec S] [--no-llm]** is sleep-time compute for the lesson library: it
turns the per-attempt lesson files of a target (plus related ones of the same kernel family) into a
compact playbook `temper/playbooks/<target>.md` with four sections: what worked (with numbers), what is
exhausted and why (by technique family), open directions, measurement pitfalls. Every bullet cites
lesson files. An LLM writes it when one is available (`providers.complete(spec, ...)`, else
`claude -p --max-budget-usd` with `--max-usd`, default $0.50); the draft is **validated**: every number
in it must occur in the source lessons (citations, identifiers like `sm_120` / `ld.shared.v4` and list
markers are not numbers) and every cited file must exist. A failing draft gets one repair round with the
problems listed; if it still fails, the deterministic summary (which only quotes lesson evidence) is
written instead. `proposer.render()` puts the playbook in front of the raw lesson summary (which stays,
as the evidence and for lessons newer than the playbook). First use (`matvec_t2q`, Claude Sonnet): the first
invocation's draft was rejected for citing a lesson file that does not exist ($0.17, deterministic
fallback written; the repair round was added after that), the second invocation's draft passed ($0.13).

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
| `search.py` | parallel proposers and search: angles, run budget, scheduler, search tree / frontier |
| `lessons.py` + `lessons/` | evidence library (seeded from this repo's manual kernel history), pruning |
| `knowledge/sm120.md` | architecture pack given to every proposer |
| `replays.py` | self-test: a known win and negative cases the judge must decide correctly, plus the parallel scenario |
| `workflow.py` | `status`, `promote`, `campaign` (bandit allocator), `consolidate` (playbooks) |
| `test_workflow.py` | tests for workflow.py (no GPU, no LLM spend) |
| `chat.py` + `test_chat.py` | interactive agent session: any OpenAI-compatible / Anthropic / custom / local llm.asm / Claude Code main model, optional async memory model with a grounding check, context compaction |
| `test_gpu_guard.py` | tests for the job lock, serial GPU lock, thermal guard and cooldown (no GPU) |
| `playbooks/` | consolidated per-target playbooks, included in proposer prompts |
| `searchtest.py` | self-test cases `search-logic` (no GPU) and `parallel-frontier` (replay proposers in parallel) |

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

## Parallel proposers and search (search.py)

Following Harness2 (K invariant + K domain candidates per step, probed in parallel, then composed)
and Kernel Forge / tree-search kernel agents (explore several optimization paths, expand the
promising ones). Proposer time (an LLM session, 2-7 min) dominates; judging is 2-5 min of mostly GPU
time, so the two are pipelined.

- **One judge, many proposers.** In parallel mode every proposer of a step gets its own worktree and
  sandbox and runs in its own thread (at most `--max-parallel`). Finished proposals go into a queue;
  the main thread, the only one that talks to the (not thread-safe) judge, evaluates them one at a
  time in completion order while the others are still working. The readers-writer flock on
  `~/LLM/.gpu.lock` keeps timing clean: benchmarks (judge and proposers) take it exclusive; tests and
  engine runs take it shared only with `TEMPER_GPU_PARALLEL=1`, otherwise exclusive too (see
  "GPU load and heat"); proposers are told the matching `flock` form. Within a step every candidate is judged against the same base; the
  step then composes the winners (each winner's `delta.diff` relative to the step's starting point,
  applied together), confirms the best with the full KL / identity gate and keeps it.
- **Diversity.** With K > 1 each proposer gets an *angle*: a technique family of its flavor
  (invariant: memory-level parallelism, work split, vectorized access, latency hiding, instruction
  diet, reduction / epilogue; architecture: cache operators, occupancy / registers, cp.async, instruction
  choice, DRAM locality, launch overlap). Families not used earlier in the run and not matched by a
  lesson tag with a no-gain outcome (`neutral`, `loss`, `invalid`) for this target come first; the
  prompt names the angle and lists the other in-flight proposers' angles ("do not try their ideas").
- **Search tree.** `tree.json` records every evaluated candidate under the node it was expanded from.
  The frontier holds the run's current best (the newest kept change, or the root) and up to 4
  *near-misses*: candidates that passed every correctness gate with a kernel ratio above 1.0 but no
  win (in practice: below the 2% margin, or not replicated). Each step expands the frontier node with
  the highest priority = kernel ratio vs the best - 0.01 x expansions (the best counts as 1.0); a
  near-miss leaves the frontier after 2 expansions. Expanding a near-miss rebases its patch onto the
  current best as a detached commit; the proposers start there and are told so. The judge still
  compares their result with the run's best (its patch contains the near-miss too), so nothing is
  kept unless it is a win against the best. A keep makes older near-misses stale (they were measured
  against a base that is no longer the best). The motivating case is run 1's transposed warp
  reduction: correct and ~+2% from DRAM, right at the margin, worth combining with a load-side change
  rather than forgetting. `report.md` renders the tree.
- **Budget.** `--max-cost` caps the summed proposer `cost_usd` of the run. A proposer reserves its
  `--budget` before it starts (capped at what is left, never below $0.25), so concurrent proposers
  cannot overshoot together; the proposer is started with the granted amount as `--max-budget-usd`.
  Proposers that cannot fit are skipped (`failed: budget`), later steps are not started.
- **Self-test.** `search-logic` checks angle choice, budget reservation, the scheduler's completion
  order and bound, and the frontier rules without the GPU. `parallel-frontier` runs a real run with
  three replay proposers in one step (the known factor-scales win, the same win plus an edited
  verifier, a no-op; delays of 1 / 4 / 8 s): they must run concurrently, be judged in completion order
  with the first judgement (minutes) overlapping the still-running proposers, the win must be kept
  and the other two rejected at scope and static. Then a near-miss
  is placed on the frontier and step 1 must expand it: one child builds on it (its judged patch must
  contain the near-miss, nothing kept), one restores its starting point (reported as no change, not
  judged).

## GPU load and heat

On 2026-11-29 a run, a self-test and a promote overlapped for hours and held this laptop GPU at
74 °C / 99 %. Since then (all in `util.py`, knobs in `config.py`, tests in `test_gpu_guard.py`):

| guard | default | env |
|---|---|---|
| **job lock** `~/LLM/.temper-job.lock`: one `run` / `selftest` / `gate` / `promote --yes` at a time; a second one waits and prints who holds it (`pid, command, since`). Child processes (a campaign's `temper run` rounds) inherit it. | on | `TEMPER_NO_JOB_LOCK=1` |
| **serial GPU**: tests and engine runs take the GPU lock exclusive, so parallel proposers queue for the GPU instead of loading it together (they still think in parallel) | on | `TEMPER_GPU_PARALLEL=1` |
| **thermal guard**: whoever takes the GPU lock exclusive first waits while the GPU is >= 80 °C, until 70 °C (max 15 min); checked at most every 5 s via `nvidia-smi` | 80 / 70 °C | `TEMPER_GPU_MAX_TEMP` (0 = off), `TEMPER_GPU_RESUME_TEMP`, `TEMPER_GPU_COOL_MAX_S` |
| **cooldown** between search steps and between campaign rounds, then the thermal check | 30 s | `TEMPER_COOLDOWN_S` |

The thermal guard also helps the measurements: a throttling GPU makes A/B ratios noisy.

## Providers / cloud LLMs (providers.py, agent.py)

Any model can be the proposer. `temper run --proposer SPEC` takes a model spec or a comma list;
the proposers of a step get the specs in turn (round-robin, in slot order), and every candidate's
`verdict.json` (`proposal.provider`, `model`, `spec`) and report row records which one proposed it.
The default `claude-code:opus` is the original behaviour; `--model M` is an alias for
`--proposer claude-code:M`. `temper providers [--check]` lists every family, whether its key or CLI is
present (`--check`: also a free models-list request to the endpoint) and the pricing table.

```bash
$PY -m temper providers --check
$PY -m temper run --target matvec_t2q --proposer codex --k 1 --steps 1 --mode parallel --flavors invariant
$PY -m temper run --target matvec_t2q --k 2 --mode parallel \
    --proposer claude-code:opus,codex,openrouter:deepseek/deepseek-chat --budget 3 --max-cost 20
```

| spec | what runs | key (environment only) |
|---|---|---|
| `claude-code[:model]` | Claude Code CLI headless in bwrap (`ClaudeProposer`) | the CLI's login |
| `codex[:model]` | OpenAI Codex CLI `codex exec --json` in the same bwrap sandbox (`CodexProposer`) | `codex login` (ChatGPT) |
| `anthropic:<model>` | Messages API, tool use, prompt caching | `ANTHROPIC_API_KEY` |
| `openai:<model>` | Chat Completions with tools | `OPENAI_API_KEY` |
| `gemini:<model>` | Google's OpenAI-compatible endpoint | `GEMINI_API_KEY` |
| `openrouter:<vendor/model>` | OpenRouter (reports the real cost per call) | `OPENROUTER_API_KEY` |
| `deepseek:` `groq:` `mistral:` `xai:` `together:<model>` | their OpenAI-compatible APIs | `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `MISTRAL_API_KEY`, `XAI_API_KEY`, `TOGETHER_API_KEY` |
| `local:<model>@<base_url>` | any OpenAI-compatible server: llm.asm's `scripts/server.py`, vLLM, llama.cpp | `LOCAL_API_KEY` (optional) |

`TEMPER_<PROVIDER>_BASE_URL` overrides an endpoint (proxies, tests). Keys are read from the
environment only, never written or logged, and redacted from every error message; tool subprocesses
run with secret-looking variables removed from their environment.

**API specs run the agent loop** (`agent.py`, `ApiProposer`): the model gets the same task prompt as
every other proposer (`proposer.render`) plus tools instead of a shell: `read_file`, `grep`,
`edit_generator(old, new)` (exact, unique match; the generator is the only editable file),
`restore_generator`, `run_unit_tests` (regenerate + `test_ptx.py` under `flock -s`), `run_bench`
(the prompt's A/B command under the exclusive `flock`), `write_notes`, `finish`. The loop runs in the
Temper process (it needs the network); every path is resolved and must stay inside the candidate
worktree, and the GPU tools run in bwrap with a read-only root, the worktree writable, a private
`/tmp` and no network. Limits: the granted budget (from `--budget` / `--max-cost`), `--max-turns`
(default 60), tool output truncated to 12k characters. The transcript is `cand/<id>/proposer.log`.

**Errors.** 429 / 5xx / timeouts are retried with exponential backoff (`Retry-After` honoured).
401 / 403 / 402 and exhausted quota are fatal: the proposal is not judged and the run halts like on a
usage limit. Codex errors that mention a usage limit or authentication are fatal too.

**Cost.** `temper/pricing.json` holds USD per million input / output / cached tokens for common
models. *Verify these numbers against the provider pricing pages* before relying on a run's cost:
the Anthropic rows come from Anthropic's model table, most others were entered from memory and are
marked so. A model missing from the table counts as $0 with a warning, so `--max-cost` cannot stop
it (only `--max-turns` does). `local:` is always free. OpenRouter's reported cost wins over the
table. Codex with a ChatGPT login reports tokens but no price: its `cost_usd` is 0 and the proposal
says `cost_basis: chatgpt-login: tokens only, no price`.

**Codex sandbox.** Codex runs with `--dangerously-bypass-approvals-and-sandbox` inside bwrap: bwrap
is the confinement (read-only filesystem except the worktree, its gitdir, `~/.codex` and the GPU
lock; the run's secret dirs hidden), exactly as Claude Code runs with `bypassPermissions`. Codex's
own Linux sandbox would have to nest inside bwrap and would block the GPU devices and the shared lock
file outside the workspace. `--ephemeral` keeps the attempts out of the user's Codex history.

**Privacy.** A proposer sends repository code (the generator, any file it reads) and the task prompt
(architecture pack, lessons, timings) to the chosen provider. Use `local:` to keep everything on
the machine.

Tests: `$PY -m temper.test_providers` (mock Anthropic / OpenAI servers: agent loop, cost
accounting, budget stop, max turns, path confinement, 401 fatal, 429 retry, key redaction, the bwrap
tool sandbox), `--gpu` (real unit tests through the sandbox), `--live-local` (llm.asm's
`scripts/server.py` with the CPU build and SmolLM2-135M as a `local:` provider).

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
- **Run 3** (`matvec_t2q`, first parallel run: `--k 2 --mode parallel --steps 1 --budget 2
  --max-cost 6`, $1.98, 5.3 min wall for 4 proposers): angles work-split, vectorized-access,
  async-copy, dram-locality (memory-level parallelism, latency hiding, cache operators and occupancy
  were skipped as already tried without gain). Peak 3 proposers at once, the 4th started when the
  budget reservation allowed. Nothing kept: one row per warp x0.971, cp.async weight staging x0.956
  (both correct), 128-bit scale loads and warp-interleaved row mapping measured ~x1.00 by their
  proposers and not submitted. All four recorded as lessons.
- **Run 4** (`matvec_t2q`, parallel k=3 x 2 flavors x 2 steps, $5.60): nothing kept; 12 ideas
  (row regrouping R=2/R=8 with matching geometry, coalesced loads, L2 hints, occupancy, cp.async
  staging, int8 mma for decode, PDL prefetch, instruction diet) all within noise or slower. Per-shape
  DRAM measurement: small matvecs reach ~100 GB/s, large ~200-270, so the remaining decode levers are
  kernel fusion (gate+up: ~6 us/layer) and per-shape geometry (~3-4%), both host-level.
- **Run 5** (`matmul_t2q_mma3`, parallel k=2, $4.09): nothing kept. The kernel runs at ~20 Tmac/s
  (29% of the 69.5 Tmac/s int8 peak) with 176 registers = 1 block/SM; deeper prefetch (+1%,
  repeatable), a hoisted epilogue (+1.6-1.8%, repeatable), 2 blocks/SM (spills, x0.85) and L2 hints did
  not clear the margin. Step 1 was cut short by the account usage limit: the harness now treats proposer
  API errors as non-attempts (not judged, no lesson) and halts the run instead of launching more.
- **Run 6** (`matmul_t2q_mma3`, parallel k=2 x 3 steps, $7.52): **first kept win.** Permuting the
  shared-memory layout of the activation scales lets each lane read its 8 scales with 2 `ld.shared.v4`
  instead of 4 `v2` loads in the fac epilogue: bit-exact (identical logits on 120 prompts), mma3 x1.023,
  replicated x1.024, glu x0.988 (within noise), end-to-end prefill within noise (~1% expected). Commit
  `72815af` on branch `temper/20261129-215337-matmul_t2q_mma3`. A hoisted store epilogue was submitted as
  a near-miss (bit-exact, x1.016 repeatable) for later composition. Still ruled out: 2 blocks/SM via a
  128-register diet (spills).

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

1. **Propose.** The agent edits one kernel generator function. 2K candidates per step (K per
   flavor, `--k`, run in parallel with `--mode parallel`; see above), as in Harness2:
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
