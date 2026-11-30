# llm.asm engineering practices

How work is done on this repo. Learned the hard way on the GPU backend; applies to every task in
[ROADMAP.md](ROADMAP.md). When a rule is broken for a reason, note the reason in the progress log.

## 1. Accuracy comes first

- **Speed never buys accuracy.** A faster kernel that raises KL is rejected (per-128 activation
  scales: +2.4x KL for ~3% speed, not shipped). Find the speed elsewhere (fusion, factoring), not
  by quantizing harder.
- **Every change states its accuracy class** and is tested at that level:
  - *bit-exact* vs the kernel(s) it replaces (fusions, re-tilings, batching) -> `test_ptx.py` must
    compare with `==`, not a tolerance;
  - *tolerance* (different arithmetic, e.g. f16 attention) -> relative error vs a float64 NumPy
    reference, plus a KL check;
  - *new approximation* (KV quantization, new activation format) -> full accuracy suite (§3).
- **Reference builds:** `-DNO_T2` GPU build = FP32-activation reference (matches the CPU FP32 build to
  ~5e-6, 100x faster). CPU `asm-llm-ref` = ground truth when in doubt.
- **KL noise floor:** two builds that differ only in rounding already differ by ~4e-4 KL per prompt
  (a rounding flip changes int8 quantization downstream). Never judge on a few prompts: use 120
  prompts (`prefill_kl.py`), compare means, and inspect every top-1 flip (near-ties are ok if the
  reference top-2 gap is tiny).

## 2. Measuring speed

- **This GPU is noisy** (laptop, WSL2). Single-kernel timings vary a lot between runs; judge by
  end-to-end tok/s.
- **A/B interleaved:** alternate old and new builds in the same session, several runs each, report
  medians. Claim a win only above ~2% and only if it repeats.
- **One job on the GPU at a time.** A concurrent KL run or benchmark corrupts both. Wait for it.
- **Freeze binaries for long runs:** copy to `build/kl-<name>` before a long KL/PPL job; rebuilding
  `build/asm-llm-gpu` mid-run silently invalidates results.
- **Profile before optimizing:** cut the pipeline with switches (`PROF_PF_NOMM`, `PROF_PF_NOATTN`,
  `PROF_PF_NOSMALL`) to find where time actually goes. Launch overhead was suspected and was not the
  bottleneck.
- **Know the hardware ceilings** (sm_120, measured): int8 mma 69.5 Tmac/s, f16 mma f32-acc 18,
  f16 f16-acc 36, bf16 18, f32x2 no faster than scalar FP32 (~7 T FMA/s).
- Benchmarks always state model, context lengths, KV variant, GPU, and llama.cpp version when
  compared.

## 3. Test suite before every commit

```bash
../.venv/bin/python scripts/test_ptx.py        # system python lacks numpy
python3 scripts/test_arch.py
python3 scripts/regress.py                     # golden tokens, batched vs per-token, PPL, kernels, arch
```

For accuracy-relevant changes additionally:

- `scripts/prefill_kl.py` (120 prompts) vs the `-DNO_T2` reference;
- `scripts/ppl_eval.py` wikitext-2 20x512 (and 2x4096 for KV/context work);
- batched vs `--seq-prefill` at long context (same greedy continuation, KL recorded).

Golden files are re-recorded only when the change is understood (e.g. f16 attention rounding) and the
reason goes in the commit message.

## 4. Kernels

- Generated PTX lives in `scripts/gen_t2_ptx.py`; never hand-edit `shared/kernels_t2.ptx.inc`
  (regenerate: `python3 scripts/gen_t2_ptx.py > shared/kernels_t2.ptx.inc`).
- Every new kernel gets a NumPy test in `test_ptx.py` before it is wired into `gpu.asm`.
- Keep the old path behind a build flag (`-DNO_MMA3`, `-DNO_TC_ATTN`, `-DNO_T2`, ...) for
  comparisons until the new one has been in production a while.
- Experimental variants go behind env hooks in the generator (`MMA3=...`, `MV_VARIANTS`), not into
  the production PTX.
- Check eligibility at load time and fall back cleanly (e.g. repack flag bit 1 when weight scales are
  not 128-group-constant).
- WSL2: kernels writing host-mapped memory fail with LAUNCH_FAILED; use device buffers + async copies.
- ptxas quirks: f16x2 immediates must be in registers.

## 5. Host / environment

- `/tmp` is a 3.9 GB RAM tmpfs: big logits dumps go to `~/LLM/eval/tmp`.
- Never `pkill -f` a pattern that also appears in the same shell command (kills the shell).
- Temporary builds (`build/kl-*`, `build/prof-*`) are deleted when the experiment ends.
- Shared directories (`~/LLM/temper-runs`, worktrees) may belong to another live process or agent:
  clean up only what you own (`python -m temper clean` skips live runs). A blanket cleanup loop
  once deleted a parallel agent's running self-test.
- GPU: every GPU command runs under `flock ~/LLM/.gpu.lock cmd` (exclusive), one at a time and never
  in the background. Timing needs an idle GPU or the measurements are wrong, and this laptop GPU
  overheats under overlapping jobs (74 °C / 99 % for hours on 2026-11-29). Only one heavy job (a
  Temper run, self-test, promote, long eval) at a time; Temper enforces this itself (job lock,
  thermal guard: `docs/temper.md` on the `harness` branch).

## 6. Git and docs

- Commit and push only when the user asks. Author ryasrk; no AI co-author/attribution lines.
- One logical change per commit; message lists what changed and the measured effect.
- Never commit models, build outputs or secrets.
- Docs move with the code: `GPU.md` / `README.md` numbers updated in the same change that moves them;
  stale claims are re-measured or removed, not left.
- `docs/ROADMAP.md`: update the task status and add a progress-log line for every meaningful step.

## 7. Research and new ideas

- Read the primary source (paper / repo), not only blog summaries; mark unverified numbers.
- Check novelty before calling something new (search existing work, note the closest one).
- Estimate memory and cost on paper first (e.g. the 128K KV table) before building.
- Prototype accuracy cheaply first (`scripts/quant_sim.py`-style NumPy simulation) before writing
  kernels.
- Record results, including failed experiments, in the progress log so they are not repeated.

## 8. Agents and automation (Temper and similar)

- Verifiers are read-only to the agent; hidden test shapes and prompts rotate.
- No network during agent runs.
- Score includes memory and registers, not just time.
- A human approves promotion to `main`.
