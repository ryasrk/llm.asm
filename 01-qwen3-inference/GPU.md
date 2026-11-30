# llm.asm on the GPU

`build/asm-llm-gpu` is the same NASM program as `build/asm-llm`, with the forward pass running as
hand-written PTX kernels on an NVIDIA GPU. The host side is pure NASM too, talking to the GPU
through the CUDA **driver** API (`libcuda.so.1`), so no CUDA toolkit, runtime or compiler is
needed: the driver JIT-compiles the PTX at start-up.

It runs dense Qwen3-style models with Q8_0 weights, and has a dedicated 2-bit path for ternary
models (Ternary-Bonsai), which is where it is fastest.

## Requirements

- NVIDIA GPU with compute capability 8.0 or newer (Ampere, Ada, Hopper, Blackwell), and a driver
  that provides `libcuda.so.1`. WSL2 works (the library lives in `/usr/lib/wsl/lib`).
- `nasm` and `ld` to build. Python 3 with `numpy` (+ `tokenizers` for the server and the
  evaluation scripts) for the tooling.
- Model shape: `head_dim == 128`; `dim`, `q_dim` and `hidden_dim` multiples of 512 (Qwen3-1.7B, 4B,
  8B and Ternary-Bonsai satisfy this). Other shapes run on the CPU build.

## Build

```bash
make gpu          # build/asm-llm-gpu   (FP32 KV cache, the default)
make gpu-kv8      # build/asm-llm-gpu-kv8  (int8 KV cache: 4x less KV memory, much faster long-context decode)
make gpu-kv16     # build/asm-llm-gpu-kv16 (FP16 KV cache: half the attention memory, slightly less exact)
make gpu-test     # PTX kernel unit tests against NumPy (needs a GPU, no toolkit)
# CUDA_LIBDIR=/path/to/dir-with-libcuda.so.1 make gpu   (default: /usr/lib/wsl/lib)
```

## Models

```bash
# Ternary-Bonsai (GGUF Q2_0 / PQ2_0, e.g. prism-ml/Ternary-Bonsai-1.7B-gguf) -> .asmbin
python3 scripts/gguf_q2_to_asmbin.py --gguf Ternary-Bonsai-1.7B-Q2_0.gguf \
    --tokenizer tokenizer.json --out models/tb17-q8_0.asmbin
# Any HF checkpoint (safetensors, BF16/F16/F32) -> Q8_0 .asmbin
python3 scripts/export_weights.py --model-dir path/to/hf-model --out model.asmbin
```

The exporters read the model's config: tied or untied LM head, QK-norm present (Qwen3) or not
(Llama-style models), YaRN RoPE scaling, end-of-turn token ids and the context length. The loader
validates every header field and section of a `.asmbin` against the file before using it.
If every matrix is ternary (`{-127, 0, +127}` in Q8_0 terms), the GPU repacks the weights to
2 bits at load time and uses int8 activations (the same scheme as the CPU `FAST_Q8=1` build).

## Run

```bash
./build/asm-llm-gpu -m models/tb17-q8_0.asmbin -p "Explain how a CPU cache works." -n 256
./build/asm-llm-gpu -m models/tb17-q8_0.asmbin --system "Answer in one sentence." -p "Why is the sky blue?"
./build/asm-llm-gpu -m models/tb17-q8_0.asmbin --chat              # multi-turn, KV cache kept
./build/asm-llm-gpu -m models/tb17-q8_0.asmbin -c 16384 ...         # longer context (up to 32768)
```

Extra flags of interest: `--temp`, `--topp`, `--seed`, `--think`, `--raw`, `--tokens <ids>`,
`--dump-logits <file>`, `--dump-all-logits <file>` (every prompt position),
`--seq-prefill` (token-by-token prefill, the reference for the batched one), `--serve` (below).

## OpenAI-compatible server

```bash
python3 scripts/server.py --model models/tb17-q8_0.asmbin --tokenizer tokenizer.json \
    --engines 2 --ctx 4096 --port 8080 [--api-key KEY] [--chat-template qwen3|chatml|llama3]
```

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Hello!"}], "stream": true}'
```

- `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /health`.
- Streaming (SSE), `stop`, `seed`, `temperature` / `top_p`, `repetition_penalty`, `logprobs` and
  `top_logprobs` (<= 20), `max_tokens`, usage with `cached_tokens`.
- Qwen3 template with system prompts, `tools` / `tool_choice`, `tool_calls` in the reply and `tool`
  messages back, and `chat_template_kwargs.enable_thinking` (reasoning in `reasoning_content`).
- `response_format: {"type": "json_object"}` (or `json_schema`) constrains the output to one valid
  JSON object with grammar-guided decoding; a schema is given to the model as an instruction.
- Each engine is one `asm-llm-gpu --serve` process holding the model and its own KV cache
  (about 2 GB of VRAM at a 4K context for Ternary-Bonsai-1.7B). Requests go to a free engine,
  preferably the one whose cache shares the longest prefix with the prompt, so a multi-turn chat
  only prefills the new turn. An engine that dies is restarted.
- `--bin build/asm-llm` (with `--threads`) serves from the CPU build instead.

### Responses API (`/v1/responses`)

For clients that only speak the OpenAI Responses API (Codex CLI, OpenCode, ...). A request is
translated to the same chat path as `/v1/chat/completions` (same template, sampling, JSON grammar).

```bash
curl -s localhost:8080/v1/responses -H 'Content-Type: application/json' -d '{
  "instructions": "Be brief.", "input": "Hello!", "max_output_tokens": 64, "stream": true}'
```

- `POST /v1/responses`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}`.
- `input`: a string, or items: messages (`user` / `assistant` / `system` / `developer`, content a
  string or `input_text` / `output_text` parts), `function_call`, `function_call_output`
  (and `custom_tool_call` / `custom_tool_call_output`); `reasoning` items are skipped.
  `instructions` and every system / developer message are joined into the one system prompt.
- `tools` (flat `{"type": "function", "name", "description", "parameters"}`; non-function tools
  are ignored), `tool_choice` (`auto` / `none` / `required` / `{"type": "function", "name"}`).
  With `required` or a named function the call is grammar-constrained (a single or named tool:
  only its arguments object is generated), so it is always a well-formed `function_call`.
- `max_output_tokens`, `temperature`, `top_p` (also `seed`, `stop`, `repetition_penalty`),
  `text.format` `json_object` / `json_schema` (JSON mode above), `reasoning` (any effort except
  `none` / `minimal` turns on Qwen3 thinking; returned as a `reasoning` item with `summary_text`),
  `metadata`, `store`, `previous_response_id`.
- Output: `message` items with `output_text` parts, `function_call` items (`call_id`, `name`,
  `arguments`), `output_text`, `usage` (`input_tokens`, `output_tokens`, `total_tokens`,
  `input_tokens_details.cached_tokens`, `output_tokens_details.reasoning_tokens`).
  `status` is `incomplete` with `incomplete_details.reason = "max_output_tokens"` when cut off.
- `stream: true`: SSE with typed events (`event:` + `data:`, each with `sequence_number`):
  `response.created`, `response.in_progress`, `response.output_item.added`,
  `response.content_part.added`, `response.output_text.delta`, `response.output_text.done`,
  `response.content_part.done`, `response.output_item.done` (reasoning items:
  `response.reasoning_summary_part.added`, `response.reasoning_summary_text.delta` / `.done`,
  `response.reasoning_summary_part.done`; function calls: `response.function_call_arguments.delta`
  / `.done`), then `response.completed` (or `response.incomplete` / `response.failed`).
- Responses are kept in memory (`--max-stored-responses`, default 256, oldest dropped) unless
  `store: false`; `previous_response_id` prepends the stored conversation (its `instructions` do not
  carry over, as in the OpenAI API), and the KV prefix cache makes the continuation cheap.
- Not supported: images / files in the input, built-in tools, `background`, `include`,
  `truncation: "auto"` (a prompt over the context is a 400), and streaming a stored response.
- Tests (CPU build + SmolLM2-135M, no GPU): `python3 scripts/test_server_responses.py`.

Codex CLI (`~/.codex/config.toml`, or a separate `CODEX_HOME`); its prompt is about 6.5K tokens, so
use `--ctx 8192` or more:

```toml
model = "tb17"                      # any name; the server serves its one model
model_reasoning_effort = "minimal"  # thinking off: small models put tool calls inside <think>
model_provider = "llmasm"

[model_providers.llmasm]
name = "llm.asm"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
```

The engine protocol (`--serve`) is documented at the top of `01-qwen3-inference/serve.asm`.

KV-cache snapshots: `SAVE <path>` writes the engine's conversation state (cached token ids + the KV
rows of those positions only, in the build's KV format) to a file, `LOAD <path>` restores it in
any engine with the same model and KV format, so an agent's context survives a tool call, an
engine restart or a move to another engine without being re-prefilled; the continuation is
bit-identical to an engine that never stopped (`scripts/test_snapshot.py`). Snapshots are
validated like `.asmbin` files (model hash, dims, format, exact size, token ids, checksum).
Ternary-Bonsai-1.7B, 2000-token prefix, LOAD from the page cache (best of 3):

| build | snapshot | SAVE | LOAD | prefill of the same prefix |
|---|---:|---:|---:|---:|
| `asm-llm-gpu` (f32 KV) | 437.5 MB (224 KB/token) | 270 ms | 73 ms | 218 ms |
| `asm-llm-gpu-kv16` | 218.8 MB (112 KB/token) | 161 ms | 41 ms | 805 ms |
| `asm-llm-gpu-kv8` | 112.8 MB (58 KB/token) | 129 ms | 22 ms | 207 ms |

`python3 scripts/test_snapshot.py --bench 2000` reproduces the table.

## Performance

Ternary-Bonsai-1.7B, RTX 5060 Laptop GPU (8 GB, sm_120) under WSL2. llama.cpp is the PrismML fork
(`prism-b12232`, CUDA 12.8) with `llama-bench`, same weights and GPU.

| | llm.asm | llama.cpp |
|---|---:|---:|
| decode, short context | ~345 tok/s | 286 tok/s |
| decode at 1500 tokens of context | ~275 tok/s | 242 tok/s |
| prefill, 512 token prompt | **~12,200 tok/s** (int8 KV ~12,400) | 8942 tok/s (pp512) |
| prefill, 1500 tokens | ~9,950 tok/s (int8 KV ~10,250) | |
| prefill, 4096 tokens | ~8,100 tok/s (int8 KV ~9,000) | |
| prefill, 8000 tokens | ~5,650 tok/s (int8 KV ~6,950) | |

Single-kernel timings on this laptop GPU vary a lot between runs; compare end-to-end numbers.

**Sampling** (`--temp > 0`, the server's default 0.7 / top-p 0.8) runs on the GPU too: `sample_tp`
follows `argmax` inside the CUDA graphs and keeps device-side token chaining. It is bit-exact with the
CPU `sample_top_p` (same f32 operations in the same order, same xorshift64* stream: identical tokens
for a seed, `scripts/test_ptx.py` checks 200 random cases). Decode tok/s, 256 tokens (2026-12-01):

| | greedy | sampling, CPU (before) | sampling, GPU |
|---|---:|---:|---:|
| FP32 KV, short context | 384 | 302 | **367** |
| int8 KV, short context | 375 | 287 | **357** |
| int8 KV, 2.3K tokens of context | 322 | 251 | **309** |

Requests with a repetition penalty or logprobs, `--dump-all-logits` and top-p >= 0.99999 still sample
on the CPU from the full logits.

KV cache variants (decode tok/s, same model and GPU):

| KV cache | short context | 1,500 tokens | 8,000 tokens | KV memory per 4K context | PPL 20x512 / 2x4096 |
|---|---:|---:|---:|---:|---:|
| FP32 (`make gpu`) | 378 | 253 | 117 | 0.94 GB | 20.0709 / 19.6077 |
| FP16 (`make gpu-kv16`) | 375 | 301 | 146 | 0.47 GB | |
| int8 (`make gpu-kv8`) | 367 | **333** | **217** | **0.24 GB** | 20.0529 / 19.6594 |

With `-DKV8`, K (after RoPE) and V are stored as int8 rows with one f32 scale each (`kv_quant8`);
decode attention (`attn_dec8`) quantizes the query heads to int8 once per 256-step chunk and
computes q.k with `dp4a`, and the prefill flash attention dequantizes its K/V tiles.

## Accuracy

wikitext-2 test, 20 chunks of 512 tokens, scored like `llama-perplexity` (`scripts/ppl_eval.py`):

| | PPL |
|---|---:|
| llama.cpp, F16 GGUF (unquantized ternary weights) | 20.0816 |
| llama.cpp, PQ2_0 | 20.0751 |
| llm.asm GPU (2-bit weights, int8 activations, YaRN) | 20.0709 |

The int8 activations cost ~0.05% PPL against llm.asm's FP32-activation CPU build (mean KL 1.9e-4,
top-1 agreement 99.2%).

Batched prefill (`scripts/prefill_kl.py`: last-position logits of 120 wikitext prompts of 64-2000
tokens vs the FP32 reference; a `-DNO_T2` GPU build is that reference, 100x faster than the CPU
one): mean KL 2.5e-4 with the tensor-core kernels, 2.2e-4 with the previous ones (the same within
sampling noise). Quantizing prefill activations per 128 instead of per 32 was measured at 5.3e-4,
so it is not used; `scripts/quant_sim.py` simulates such schemes in NumPy.

## Tests

```bash
python3 scripts/test_ptx.py      # every kernel vs NumPy; batched kernels bit-exact vs per-token
python3 scripts/test_arch.py     # tied/untied, QK-norm, ternary, YaRN tiny models vs the NumPy reference
python3 scripts/regress.py       # golden tokens, batched vs per-token prefill, PPL, kernels, arch [--fuzz]
python3 scripts/fuzz_asmbin.py --bin build/asm-llm --tokenizer tokenizer.json   # corrupted files never crash
python3 scripts/ppl_eval.py --bin build/asm-llm-gpu --model m.asmbin --tokenizer tokenizer.json --text wiki.test.raw
```

`compute-sanitizer` (from the `nvidia-cuda-sanitizer-api-cu12` wheel, no toolkit needed) can be run
on the binary like on any CUDA program: `compute-sanitizer --tool memcheck ./build/asm-llm-gpu ...`.

## How it works

- `shared/gpu.asm`: CUDA driver calls, weight upload, ternary repack, buffers, and the forward pass
  as a sequence of kernel launches. Decode replays CUDA graphs; greedy decoding is chained on the
  device (the GPU feeds its own argmax back, the host only reads 8-byte results).
- `shared/kernels.ptx` (hand-written) and `shared/kernels_t2.ptx.inc` (generated by
  `scripts/gen_t2_ptx.py`): embedding, RMSNorm (+ int8 quantization), matvecs (Q8_0 x FP32,
  2-bit x int8 with `dp4a`), QK-norm + RoPE + KV store, split-K GQA attention, argmax.
- Prefill runs the prompt in batches of up to 256 tokens on tensor cores:
  - matmuls: `matmul_t2q_mma3` (`mma.sync.m16n8k32` int8, 64 rows x 128 tokens per block,
    `ldmatrix` fragments, the next K stage's global loads issued before the current stage's
    mma). Activations keep their per-32 scales (the decode quantization, so no accuracy is
    lost); the repack checks that each 128-group of a weight row shares one scale (true for
    PQ2_0 ternary models), which lets the kernel apply the weight scale once per 128 and only
    the activation scale per 32-block (int32 -> float via the exact 2^23 bias trick).
    Otherwise `matmul_t2q_mma` (64 x 64 tiles) is used.
  - `matmul_t2q_glu`: gate and up rows of the same hidden channels in one block, so SiLU(gate)
    * up and its int8 quantization happen in the matmul epilogue (no f32 gate/up buffers, no
    separate `silu_q`).
  - attention: `attn_prefill_tcq` / `attn_prefill_tcq8` (int8 KV), FlashAttention-2 style on f16
    `mma.sync.m16n8k16` with f32 accumulation: Q fragments in registers, 64-key K/V tiles
    converted to f16 in shared memory, online softmax in registers, output written already
    quantized for the O projection.
  These kernels are bit-identical to the unfused sequence they replace (`scripts/test_ptx.py`),
  except the f16 attention (relative error ~5e-4 per output, no measurable KL change).
  Per-token kernels take the token index from `blockIdx.y`, so decode runs them unchanged with
  one token. `-DNO_MMA3` / `-DNO_TC_ATTN` builds keep the previous matmul / FP32 attention for
  comparisons; `scripts/bench_kernels.py` times the prefill kernels alone.
- `01-qwen3-inference/serve.asm`: the `--serve` engine (prefix cache, stop strings, repetition
  penalty, logprobs, constrained-decoding hook). `scripts/server.py`: the HTTP front end.

## Limitations

- One GPU per engine; parallel requests use several engines (each with its own KV cache), not
  batched decoding inside one engine.
- Dense Qwen3 / Llama-style attention only: hybrid linear-attention models (Qwen3.5, Bonsai 2)
  and attention biases (Qwen2) are not supported. GGUF input is converted once to `.asmbin`
  (ternary Q2_0 / PQ2_0 GGUFs; other models via their HF checkpoint).
- Measured on one GPU (RTX 5060 Laptop, WSL2).
