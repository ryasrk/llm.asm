# Research notes: LLM / agent landscape, November 2026

Collected 2026-11-29 while planning what to build on top of llm.asm. Numbers are the authors' own
unless stated otherwise; most sources were read at abstract or snippet level, not in full. Verify
against the paper before relying on a figure.

Contents: [KV-cache quantization](#1-kv-cache-quantization-turboquant) ·
[agents and harnesses](#2-agents-and-harness-evolution) · [Harness2](#3-google-harness2) ·
[kernel-generating agents](#4-llm-agents-that-write-gpu-kernels) · [RAG](#5-rag-and-its-replacements) ·
[memory](#6-agent-memory) · [MCP / code mode](#7-mcp-code-mode-cli-skills) ·
[security](#8-agent-security) · [agentic inference](#9-inference-for-agent-workloads) ·
[small models / constrained decoding](#10-small-models-and-constrained-decoding) ·
[ideas for llm.asm](#11-what-this-means-for-llmasm)

---

## 1. KV-cache quantization (TurboQuant)

**TurboQuant** (Google Research, ICLR 2026, [arXiv 2504.19874](https://arxiv.org/abs/2504.19874)):
randomly rotate each K/V head vector (spreads outliers, makes coordinates follow a known
distribution), quantize each coordinate with a fixed Lloyd-Max codebook (3-4 bits), keep one norm per
vector. The paper's 1-bit QJL residual correction is unbiased but adds variance; most
implementations drop it.

- vLLM study ([blog, May 2026](https://vllm.ai/blog/2026-05-11-turboquant), Red Hat AI):
  - k8v4 (8-bit K, 4-bit V): >98% accuracy recovery, no real gain over FP8 (2.4x vs 2x capacity).
  - 4bit_nc (4-bit K+V, norm correction): 1-4 point drop, up to 3.4x capacity.
  - 3-bit: ~20 point drop on reasoning, ~30% relative loss at 128k-256k (Qwen3-30B mrcr AUC 45.8 BF16
    -> 31.2). Avoid without validation.
  - 10-68% slower in vLLM because it dequantizes to BF16 before attention. FP8 stays their default.
- llama.cpp mainline: not merged (feature request closed, CPU PR
  [#21089](https://github.com/ggml-org/llama.cpp/pull/21089) closed); forks only
  ([discussion #20969](https://github.com/ggml-org/llama.cpp/discussions/20969)).
- Independent results: Qwen3-4B GSM8K 0.90 -> 0.72 at 3 bits
  ([turboquant-rs](https://docs.rs/crate/turboquant-rs/latest/source/README.md)). Google has no
  official code ([Morph overview](https://www.morphllm.com/turboquant)).
- Implementations: [0xSero/turboquant](https://github.com/0xsero/turboquant) (Triton + vLLM),
  [OnlyTerp/turboquant](https://github.com/OnlyTerp/turboquant).
  Follow-ups: [OScaR](https://arxiv.org/pdf/2605.19660), [UltraQuant](https://arxiv.org/pdf/2606.20474),
  [PolyKV](https://arxiv.org/pdf/2604.24971), [LowRAM](https://arxiv.org/html/2611.07025).

**For llm.asm:** the rotation preserves dot products, so attention can rotate q once instead of
dequantizing keys, and accumulate V output in rotated space (one inverse rotation per head). Our own
kernels can therefore read 4-bit KV directly, avoiding vLLM's slowdown (untested).

KV memory at 128K tokens, Ternary-Bonsai-1.7B (28 layers, 8 KV heads, head_dim 128), ~0.65 GB fixed:

| KV format | bytes / head-row | KV @128K | total | fits 8 GB |
|---|---:|---:|---:|---|
| FP32 | 512 | 28 GB | | no |
| FP16 | 256 | 14 GB | | no |
| int8 (`gpu-kv8`) | 132 | 7.2 GiB | ~7.9 GB | no headroom |
| k8v4 | 132 + 68 | 5.5 GiB | ~6.1 GB | yes |
| 4-bit K+V | 68 + 68 | 3.7 GiB | ~4.4 GB | yes |

Measured today (peak VRAM, `-c 32768`): FP32 7.8 GB, FP16 4.3 GB, int8 2.5 GB.
Model limit: config has YaRN factor 4 over 8192 = 32768 trained context; 128K needs factor 16
(untested quality).

## 2. Agents and harness evolution

- **Agentic Harness Engineering** ([arXiv 2604.25850](https://arxiv.org/pdf/2604.25850), code:
  china-qijizhifeng/agentic-harness-engineering): fixed model, an agent edits the harness using
  structured observability (components as files, trajectories, decisions).
  Follow-ups: [HarnessCompass](https://arxiv.org/pdf/2608.01918) (constrains what the meta-agent may
  edit), [Successive Scale Racing](https://arxiv.org/pdf/2610.28815), [RRSI](https://arxiv.org/pdf/2609.24972),
  [forgetting study](https://arxiv.org/pdf/2611.03219),
  [source-code study of 11 coding agents](https://arxiv.org/pdf/2609.00006).
- **Meta-Harness** ([arXiv 2603.28052](https://arxiv.org/html/2603.28052v1)): filesystem archive +
  Claude Code proposer; reports 73.1 vs ACE 70.2, beats GEPA (median 50.0 vs 32.6).
- **HarnessBank** ([arXiv 2607.13683](https://arxiv.org/pdf/2607.13683)): gated verification; shows
  an ungated loop (e.g. Darwin Gödel Machine style) can deploy a regression.
- Others: [SIA](https://arxiv.org/html/2605.27276) (harness + weight updates),
  [Hierarchical Self-Improvement](https://arxiv.org/pdf/2608.08466),
  [Adaptive Auto-Harness](https://arxiv.org/pdf/2606.01770), [Hyperagents](https://arxiv.org/pdf/2603.19461),
  [Dalek](https://arxiv.org/pdf/2609.03546).
- **Skill libraries:** [SAGE, ACL 2026](https://aclanthology.org/2026.acl-long.69/)
  (code: amazon-science/SAGE; RL-trained executable skills, AppWorld +8.9% completion, 59% fewer
  tokens), [Skill-V](https://arxiv.org/pdf/2610.11781), [lifecycle survey](https://arxiv.org/pdf/2607.10113),
  [Skill misevolution](https://arxiv.org/pdf/2608.12851) (libraries drift unsafe).
  Map: [awesome-self-evolving-agents](https://github.com/Qile-J/awesome-self-evolving-agents).
- Recent lists: [DailyArXiv Nov 17](https://github.com/jyyang621/DailyArXiv/issues/456) (ModHarness-RL,
  QVal, CoffeeBench), [MyDailyArXiv Nov 27](https://github.com/zeaoji/MyDailyArXiv/issues/224),
  [awesome-ai-agent-papers](https://github.com/VoltAgent/awesome-ai-agent-papers),
  [multi-LLM agents at the edge](https://arxiv.org/abs/2611.20915).

## 3. Google Harness2

[google-research/harness2](https://github.com/google-research/harness2),
[arXiv 2610.14224](https://arxiv.org/abs/2610.14224) (Oct 2026), Apache 2.0, v0.1.0, "not an officially
supported Google product". Independent review: [andrew.ooo](https://andrew.ooo/posts/harness2-review-recursive-agent-harnessing/);
also [Layer3 Labs](https://www.layer3labs.io/guides/harness2-explained),
[Wavect](https://wavect.io/blog/google-harness2-setup-cost-safety/).

- Harness = prompts, tools, memory, skills, orchestration. 8 editable components: system prompt,
  guardrails, memory, tool guidance, subagents, skills, scripts, plugins. Weights fixed.
- Task level, **Propose -> Probe -> Compose**: run the current harness as reference; an editor writes
  an *invariant* candidate (general weaknesses) and a *domain* candidate; run both and contrast
  trajectories (no grader during search); a composer merges/adopts/keeps, citing an observation for
  each decision; final run. k=1 = 4 agent runs per task (my count).
- Harnessing level: an *experience reflector* writes evidence-backed lessons into a persistent
  library (grows without pruning).
- Results (authors'): GLM-5 WorkBuddy-Bench 64.2 -> 75.7 (Meta-Harness 69.7); Gemini 3.5 Flash
  72.4 -> 77.5; up to +4.5 JobBench, +11.8 LAB; k=1 -> 5 adds a few points. Ablations: removing the
  library, the invariant/domain split or composition each cost 1.6-3.7 points.
- Limits: Vertex AI first (local OpenAI endpoint not documented), Linux, Python 3.12-3.13, costly,
  a Codex run downloaded its own rubric (no network isolation).
- Entry points: `harness2`, `harness2-setup`, `harness2-check`, `harness2-judge`, `harness2-report`,
  `harness2-demo` (no credentials), `harness2-bridge`. `harness2/demo.py` is the minimal adapter
  (not read: GitHub returned 503).

## 4. LLM agents that write GPU kernels

Crowded field in 2026:

- [Kernel Forge](https://arxiv.org/pdf/2607.24762) (open, MCTS), [AutoKernel](https://arxiv.org/pdf/2603.21331)
  (agent edits one file; fixed harness verifies and keeps/reverts), [KernelOPT](https://arxiv.org/pdf/2609.30059)
  (4 gates: static, correctness, model-level, performance), [KernelEvolve](https://arxiv.org/pdf/2512.23236)
  (Meta, proprietary), [EGG](https://arxiv.org/pdf/2606.26758), [CAKE](https://arxiv.org/pdf/2608.12629),
  [Xe-Forge](https://arxiv.org/pdf/2605.26118), [micro-profiling tools](https://arxiv.org/pdf/2606.26453),
  [two-stage tuner](https://arxiv.org/html/2601.12698v1), [FastKernels](https://arxiv.org/pdf/2605.23215),
  [KernelGenBench](https://arxiv.org/pdf/2607.27231), [CuBridge](https://arxiv.org/pdf/2605.05023),
  OpenEvolve / AlphaEvolve-style evolutionary search.
- [Baidu harness](https://arxiv.org/pdf/2607.17979) (MLSys 2026 FlashInfer contest, B200; repo
  syhya/mlsys26-flashinfer-contest): human skills + Codex/Claude Code; 1.12x-29.68x over FlashInfer;
  humans still decide promotion.
- [PTXBench](https://arxiv.org/pdf/2608.17379) (Stanford, NeurIPS 2026): no model matches frontier
  libraries; correct Blackwell kernels often skip the requested PTX; Triton beats CUDA+PTX for agents;
  without an architecture knowledge pack models rarely use the requested instructions.
- [AMK](https://arxiv.org/pdf/2606.09682): auto-generated int8/int4 megakernels; propose -> validate ->
  correctness gate -> measure -> keep/revert. Accuracy check = greedy tokens + perplexity (no KL).
- **Reward hacking:** [KernelBench-Verified](https://arxiv.org/pdf/2607.16241) (identity kernel "374x";
  no model consistently beats PyTorch with realistic baselines; 28% of winners raise peak memory),
  [SOL-ExecBench](https://arxiv.org/pdf/2603.19173) (14.5% of submissions flagged),
  [Dr. Kernel](https://arxiv.org/html/2602.05885v1) (copying the reference), Sakana CUDA Engineer
  speedup 3.13x -> 1.49x after decontamination, [Kernel Contracts](https://arxiv.org/pdf/2604.22032).

## 5. RAG and its replacements

RAG is being absorbed, not replaced: route simple lookups to retrieval, long tasks to agentic search +
memory + long context.

- [VentureBeat: context architecture](https://venturebeat.com/data/context-architecture-is-replacing-rag-as-agentic-ai-pushes-enterprise-retrieval-to-its-limits),
  [Agentic RAG SoK](https://arxiv.org/pdf/2603.07379), [Agentic Context Management](https://arxiv.org/pdf/2607.21503),
  [MegaMem](https://arxiv.org/pdf/2608.22137), [RaMem](https://arxiv.org/pdf/2606.22844),
  [DEV: RAG 2026](https://dev.to/saaro_net/rag-2026-why-massive-context-windows-havent-ended-the-retrieval-era-2k67),
  [agentic search stack](https://buzzgrewal.medium.com/ai-agents-dont-need-vector-search-anymore-inside-the-agentic-search-stack-replacing-rag-in-2026-58efcabe4f6f)
  (claims agentic keyword search at 94.5% of RAG faithfulness, unverified).
- **Recursive Language Models** ([arXiv 2512.24601](https://arxiv.org/pdf/2512.24601),
  [repo](https://github.com/alexzhang13/rlm)): the prompt lives as a variable in a Python REPL; the
  model writes code to slice it and calls itself on pieces. RLM-Qwen3-8B +28.3% over Qwen3-8B on long
  context. Expensive ([Prime Intellect](https://primeintellect.ai/blog/rlm)); [PEEK](https://arxiv.org/pdf/2605.19932)
  adds a context map.
- **Librarian agents** ([arXiv 2610.22273](https://arxiv.org/pdf/2610.22273)): trained to curate the
  long-context workspace for anticipated queries.

## 6. Agent memory

- **KV as memory:** [Cartridges at Scale](https://arxiv.org/pdf/2606.04557) (trained KV prefix,
  10-100x compression), [GradMem](https://arxiv.org/html/2603.13875), [Cache2LoRA](https://arxiv.org/html/2610.24107).
- **Neural / test-time memory:** Titans, [Titan-Llama](https://arxiv.org/pdf/2610.19210),
  [DeltaTTT](https://arxiv.org/pdf/2610.08553), [TTT = linear attention](https://arxiv.org/pdf/2602.21204).
- **Parametric (LoRA) memory:** [RPMem](https://arxiv.org/pdf/2609.23466) (sessions -> latent ->
  recurrent gate -> LoRA; 85.52% PERMA on Qwen3-8B, +12.98 over text memory),
  [Parameters as Agentic Memory (ICML 2026)](https://icml.cc/virtual/2026/67803),
  [DPPM](https://arxiv.org/pdf/2610.11776), [parametric self-evolving agents](https://huggingface.co/papers/2606.04536.md).
- **Structured stores:** [Agent Zero Memory](https://arxiv.org/pdf/2608.29606) (timeline + graph +
  documents), [MemTX](https://arxiv.org/pdf/2607.23929) / [MemTxn](https://arxiv.org/pdf/2607.27834)
  (transactions), [MemForest](https://arxiv.org/pdf/2605.23986),
  [human-inspired tiers](https://arxiv.org/pdf/2605.08538), [Is Agent Memory a Database?](https://arxiv.org/html/2605.26252v1).
  Benchmark: [Agent-Native Memory](https://arxiv.org/html/2606.24775) - no design wins everywhere.
  Survey: [Always-On Agents](https://arxiv.org/pdf/2606.30306).
- **Sleep-time compute** ([Letta](https://letta.com/blog/sleep-time-compute), arXiv 2504.13171): a
  background agent reorganizes memory between sessions; ~5x less test-time compute at equal accuracy.
  [Best practices](https://forum.letta.com/t/sleeptime-agents-for-memory-consolidation-best-practices-guide/154).
- Releases: Neo4j Relate (local agent memory, Nov 24 2026).

## 7. MCP, code mode, CLI, skills

- MCP is squeezed, not replaced: CLI tools for coding agents, Skills for know-how, A2A (v1.0 Mar 2026)
  for agent-to-agent. A 2026-07-28 revision reportedly made MCP stateless (verify on
  modelcontextprotocol.io). [Overview](https://medium.com/@visrow/mcp-isnt-dying-it-s-being-squeezed-from-three-sides-in-2026-7017c17eb697),
  [CLI vs MCP](https://jannikreinhard.com/2026/02/22/why-cli-tools-are-beating-mcp-for-ai-agents/),
  [protocol comparison](https://www.danilchenko.dev/posts/ai-agent-protocols/).
- **Code mode** (Cloudflare, Sep 2025): tool schemas -> typed API; the model writes one program run
  in a sandbox; intermediate results stay out of context. Best at gateways.
  [AAIF](https://aaif.io/blog/where-code-mode-belongs-in-the-mcp-stack),
  [Nordic APIs](https://nordicapis.com/how-code-mode-builds-on-mcp-for-agent-tooling/),
  [ContextBolt](https://contextbolt.com/blog/code-mode-mcp/).
- **Responses API locally:** llama.cpp partial ([#19138](https://github.com/ggml-org/llama.cpp/issues/19138),
  [PR #21174](https://app.semanticdiff.com/gh/ggml-org/llama.cpp/pull/21174/overview)),
  [vLLM](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/openai/responses/serving/),
  [LM Studio](https://lmstudio.ai/blog/lmstudio-v0.3.39),
  [OpenVINO](https://docs.openvino.ai/2026/model-server/ovms_docs_rest_api_responses.html),
  [LiteLLM](https://docs.litellm.ai/docs/response_api). Needed by Codex / OpenCode / Harness2.

## 8. Agent security

- [CaMeL](https://arxiv.org/abs/2503.18813) (DeepMind): planner never sees untrusted data; a restricted
  interpreter tracks provenance and enforces capability policies. AgentDojo 77% solved vs 84%
  undefended, zero successful attacks (secondary figure).
  Multi-agent extension: [Can CaMeLs Talk?](https://arxiv.org/pdf/2610.05640);
  [misuse monitoring benchmark](https://arxiv.org/pdf/2610.07089).
- Tracker: [AgentSafety-Papers](https://github.com/NY1024/AgentSafety-Papers).

## 9. Inference for agent workloads

- [SAGA](https://arxiv.org/pdf/2605.00528): agents spend 38% of time regenerating KV discarded during
  tool calls (vLLM, SWE-bench). [Continuum](https://arxiv.org/pdf/2511.02230): pin KV with a TTL
  during predicted tool pauses. [CacheSage](https://arxiv.org/pdf/2605.27744): learned eviction/prefetch
  (+13 to +37 pp hit rate). [Tokencake](https://arxiv.org/html/2510.18586v1),
  [KVFlow](https://arxiv.org/html/2507.07400v1), [NVIDIA Dynamo agentic](https://docs.nvidia.com/dynamo/digest/agentic-inference).
- Speculative decoding: [Test-Time Speculation](https://arxiv.org/abs/2605.09329) (draft acceptance
  decays to ~1 over long outputs; adapt online), [SpecDiff-2](https://proceedings.mlsys.org/paper_files/paper/2026/file/041dad5ed2191b44ba3ed0e00cdc3187-Paper-Conference.pdf),
  [block diffusion draft trees](https://arxiv.org/pdf/2604.12989),
  [When does better acceptance pay?](https://arxiv.org/pdf/2610.24993).
- Fair sharing: [agentic serving fairness](https://emergent.sh/news/fair-resource-sharing-agentic-llm-serving).

## 10. Small models and constrained decoding

- [XGrammar-2](https://dl.acm.org/doi/10.1145/3786335.3813124): grammar decoding helps function calling
  mainly by removing malformed calls. [SchemaWeaver](https://arxiv.org/html/2610.17436v1): multi-token
  schema-guided decoding on device; swapping, not masking, is the bottleneck.
- [Repair, Not Improvement](https://arxiv.org/abs/2608.13959) (grammar vs abstention),
  [sub-2B MCP tool-calling benchmark](https://arxiv.org/pdf/2609.07370) (syntax != semantics),
  [Feedback That Backfires](https://arxiv.org/pdf/2608.23651) (small agents repeat failed calls),
  [on-device context management](https://arxiv.org/pdf/2511.03728),
  [GBNF mask overhead](https://zolotukhin.ai/blog/2026-07-22-constrained-decoding-scans-the-vocabulary-twice-per-token/).

## 11. What this means for llm.asm

Candidate builds (tracked in [../ROADMAP.md](../ROADMAP.md)):

| Idea | Based on | Fit |
|---|---|---|
| Agent-aware KV engine: pin KV across tool calls, KV snapshots to disk, compressed | SAGA, Continuum, TurboQuant | `--serve` prefix cache exists |
| `/v1/responses` in `server.py` | llama.cpp/vLLM/LM Studio | makes Codex / OpenCode / Harness2 run locally |
| 4-bit KV (k8v4, then 4-bit K+V) + 128K context | TurboQuant | rotated-q trick, no dequant pass |
| Local RLM over several engines | RLM | long documents without >32K context |
| Code-mode gateway, grammar-constrained code | code mode, XGrammar-2 | constrained-decoding hook exists |
| Grammar masks on the GPU | XGrammar-2 | device-chained greedy exists |
| Speculative decoding (prompt-lookup drafts) | Test-Time Speculation | batched prefill = fast verify |
| KV document files (Cartridge-like, untrained) | Cartridges | KV quantization exists |
| LoRA memory | RPMem | needs adapter kernels |
| Capability-enforced agent OS | CaMeL | bare-metal OS + ring -1 hypervisor |
| **Temper**: self-evolving kernel harness | Harness2, AHE, AMK, PTXBench, KernelBench-Verified | see [../temper.md](../temper.md) |

Novelty check for Temper: kernel agents are common; what was not found anywhere is the combination of
hand-written PTX for a whole inference engine, a KL accuracy gate on real prompts, a
Harness2-style lesson loop with hard verifiers, and anti-reward-hacking by construction.
