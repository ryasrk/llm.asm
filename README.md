# llm.asm

**Complete LLM projects written in 100% pure x86-64 NASM assembly.**
Zero C, zero C++, zero Rust, zero libc, zero libm, zero runtime dependencies on the CPU.

Assembled directly with `nasm` and linked with `ld`. Every math kernel (`expf`, `sincosf`, `RMSNorm`, `RoPE`, `SiLU`, `Softmax`), AVX2+FMA+F16C GEMM/GEMV engine, BPE tokenizer, `clone()`/`futex()` thread pool, bare-metal SMP kernel, analytical backward pass, AdamW optimizer, and live Unicode Braille TUI is hand-written x86-64 assembly (`20,588` lines across `shared/` and projects 1-3).

The inference engine also has an **NVIDIA GPU backend** (`make gpu`): hand-written PTX kernels driven from NASM through the CUDA driver API (`libcuda.so.1`, no CUDA toolkit), with a 2-bit path for ternary models, int8 tensor-core prefill, and an **OpenAI-compatible server** — see [01-qwen3-inference/GPU.md](01-qwen3-inference/GPU.md).

## The Projects

| Project | Binary | Size | Deps | Key Numbers |
|---|---|---:|---:|---|
| **[01-qwen3-inference/](01-qwen3-inference/)** | `build/asm-llm` | **22,008 B** *(21,336 B `FAST_Q8=0`)* | **0** | Pure x86-64 NASM static Linux ELF running `Qwen/Qwen3-0.6B` and other dense Qwen3 / Llama-style models (Q8_0, built-in BPE tokenizer, GQA + optional QK-Norm + RoPE / YaRN + SwiGLU, tied or untied LM head, single-shot, `--chat` multi-turn KV-cache REPL, `--serve` engine). **`FAST_Q8=1` (default):** **126.8 tok/s** decode at 40T (**20.7 tok/s** at 1T), **+18% to +36% faster than `llama.cpp` CPU (`Q8_0`) across 1..40T**, **`0.99965`** cosine & **64/64** exact greedy tokens vs PyTorch FP32. |
| **[01-qwen3-inference/GPU.md](01-qwen3-inference/GPU.md)** | `build/asm-llm-gpu` | **1,160,440 B** *(PTX included)* | `libcuda.so.1` | Same engine on an NVIDIA GPU. **Ternary-Bonsai-1.7B** on an RTX 5060 Laptop: **~345 tok/s** decode (**+21%** vs `llama.cpp` 286 tok/s, same GPU and weights), **~12,200 tok/s** prefill at 512 tokens (**+36%** vs `llama.cpp` 8,942 tok/s), wikitext-2 PPL **20.07** (F16 reference 20.08). OpenAI-compatible server with streaming, tools, JSON mode and logprobs. |
| **[02-baremetal-os/](02-baremetal-os/)** | `build/asm-llm-os.elf` | **28,956 B** | **0** | Pure x86-64 NASM bootable bare-metal `Qwen3-0.6B` OS with no Linux or Windows. Multiboot 1 -> Long Mode -> AVX2/FMA/F16C -> ACPI/APIC SMP -> VGA + PS/2 + COM1 multi-turn KV-cache chat (`/clear`, `/think`, `/bench`). **74–94 ms** boot, **134.9 tok/s** KVM EPYC (**23.7 tok/s** 1 vCPU, **136.6 tok/s** peak), **55.4 tok/s** live on Proxmox Xeon E5-2670 v3 with **0 GB** disk. |
| **[03-minigpt-train/](03-minigpt-train/)** | `build/asm-gpt-train` | **33,376 B** | **0** | Pure x86-64 NASM FP32 Mini-GPT trainer and sampler. Register-blocked `6x16` AVX2+FMA SGEMM, full analytical backward pass (**`1.0000000000`** cosine across all 21 gradient tensors vs PyTorch CPU), decoupled AdamW, **27,662 train tok/s**, live 80x24 Braille TUI, `val_loss 4.19 -> 1.51` on TinyShakespeare in 4 min. |
| **[04-ring1-kernel-surgeon/](04-ring1-kernel-surgeon/)** | `04-ring1-kernel-surgeon/build/surgeon.elf` | **75,424 B** | **0** *(freestanding NASM + zero-libc C)* | Bare-metal Type-1 AMD SVM hypervisor (`Ring -1`) running beneath unmodified Linux `5.15` (`Ring 0`) with an embedded **MiniCPM5-2B `Q4_K_M`** engine across 24 LAPIC SMP cores, NPT memory isolation, live `efifb` HUD, static x86-64 patch validator, and single-level KVM verifier RL. **97.54% pass@1** (`119/122` unseen test scenarios, `0%` dangerous continues) vs **16.39%** base. |

---

## Head-to-Head CPU Decode Benchmark: `llm.asm` vs `llama.cpp` (`Qwen3-0.6B Q8_0`)

Measured on the same machine (**AMD EPYC 7642**, 47C online, 256 MiB L3, DDR4, CPU-only `-ngl 0`), same model (`Qwen3-0.6B Q8_0`: `613.66 MiB` `.asmbin` v2 FP16-scale vs `604.15 MiB` GGUF `Q8_0`), `34` prompt tokens / `64` generated tokens, `3`-run average:

| Threads | `llm.asm` (`FAST_Q8=0`, FP32 act) | `llama.cpp` (`Q8_0`, `-ngl 0`) | **`llm.asm` (`FAST_Q8=1`)** | **vs `llama.cpp`** | **Bare-Metal OS KVM (`FAST_Q8=1`)** |
|---:|---:|---:|---:|---:|---:|
| **1** | 7.18 tok/s | 16.63 tok/s | **20.70 tok/s** | **1.24x (+24.5%)** | **23.67 tok/s** |
| **4** | 28.12 tok/s | 51.08 tok/s | **69.24 tok/s** | **1.36x (+35.6%)** | **78.89 tok/s** |
| **8** | 53.09 tok/s | 80.79 tok/s | **103.64 tok/s** | **1.28x (+28.3%)** | **118.08 tok/s** |
| **16** | 77.50 tok/s | 103.03 tok/s | **121.86 tok/s** | **1.18x (+18.3%)** | **134.94 tok/s** |
| **24** | 91.88 tok/s | 104.11 tok/s | **123.72 tok/s** | **1.19x (+18.8%)** | **132.90 tok/s** |
| **32** | 96.63 tok/s | 103.82 tok/s | **122.51 tok/s** | **1.18x (+18.0%)** | **133.75 tok/s** |
| **40** | 98.50 tok/s | 105.08 tok/s | **125.86 tok/s** *(peak 126.81)* | **1.20x (+19.8%)** | — |

*(Note: `llama.cpp` uses batched GEMM for prompt prefill `pp34`, whereas `llm.asm` runs token-by-token GEMV. For autoregressive decode `tg64`, `llm.asm` (`FAST_Q8=1`) combines INT8xINT8 AVX2 `vpmaddubsw`/`vpmaddwd`, `.asmbin` v2 FP16 block scales (`F16C vcvtph2ps`), monotonic next-row prefetch, contiguous head-major KV-cache, and parallel GQA attention — beating `llama.cpp` by +18%..+36% across 1..40 threads while producing bit-exact deterministic outputs across all thread counts. The bare-metal OS gains another ~10% from 2 MiB huge-page identity mapping.)*

---

## GPU Benchmark: `llm.asm` vs `llama.cpp` (`Ternary-Bonsai-1.7B`, RTX 5060 Laptop GPU)

Same weights (`prism-ml/Ternary-Bonsai-1.7B`, 2-bit ternary), same GPU (RTX 5060 Laptop, 8 GB, WSL2), `llama.cpp` = PrismML fork `prism-b12232` (CUDA 12.8, `llama-bench`):

| | **`llm.asm` (`make gpu`)** | `llama.cpp` |
|---|---:|---:|
| Decode, short context | **~345 tok/s** | 286 tok/s |
| Decode at 1,500 tokens of context | **~275 tok/s** | 242 tok/s |
| Prefill, 512 token prompt | **~12,200 tok/s** (int8 KV ~12,400) | 8,942 tok/s |
| Prefill, 4,096 token prompt | **~8,100 tok/s** (int8 KV ~9,000) | |
| wikitext-2 perplexity (20 x 512) | **20.0709** | 20.0751 (F16 reference: 20.0816) |

*(Decode: device-chained CUDA graphs with 2-bit x int8 `dp4a` matvecs. Prefill: 256-token batches through int8 tensor-core matmuls (`mma.sync.m16n8k32`, `ldmatrix`, per-32 activation scales kept for accuracy), a fused gate/up + SiLU + int8-quantize kernel, and FlashAttention-2 style f16 tensor-core attention; batched-prefill KL vs the FP32 reference 2.5e-4 over 120 wikitext prompts. Details and reproduction: [GPU.md](01-qwen3-inference/GPU.md).)*

---

## Live Output & Visual Proof

### Phase 2: Booting Qwen3-0.6B Directly on Bare Metal (QEMU KVM, 16 vCPUs)

![Bare-Metal Qwen3-0.6B OS VGA Console](assets/baremetal-vga.png)

### Phase 2: Running Live on a Proxmox VE VM (0 GB Disk, Intel Xeon E5-2670 v3, 12 Cores)

![Running on Real Proxmox VE VM (0 GB Disk, Intel Xeon KVM)](assets/proxmox-vm250-vga.png)

### Phase 3: Pure-Assembly Live 80x24 UTF-8 Braille TUI (`build/asm-gpt-train`)

```text
╭──────────────────────────────────────────────────────────────────────────────╮
│ asm-gpt-train │ 100% Pure x86-64 Assembly (Zero libc, AVX2+FMA)              │
│ L=6 D=192 H=6 FF=512 V=65 │ params=2681664 │ B=16 T=128 │ threads=20         │
├──────────────────────────────────────────────────────────────────────────────┤
│ Loss Curve (0..400)    ⣿⣿⣿ train   ◆ val    best_val=1.8399                  │
│ 4.34 ┤◆   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │⡇                                                                      │
│ 3.61 ┤⢱   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │ ⢱                                                                     │
│ 2.87 ┤· ⠣⣀·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │    ⠑⠢⠤⣀◆                                                              │
│ 2.14 ┤·   ·   ·⠉⠉⠑⠒⠒⠢⠤⠤◆⠤⣀⣀⣀⡀⣀⣀◆  ·   · ◆ ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │                      ⠈  ⠉⠉⠉⠊⠉⠊⠒⠊⠒⠊⠒⠔⠒⠢⠤⠤⠔⠢◆⠤⠤⠤⢄⣀⣀⢄◆⣀⣀⣀⣀⡀⣀⣀⢀◆⡀ ⡀⢀   ⣀◆ │
│ 1.40 ┤·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ⠈  ⠁⠁⠈⠉⠈⠁⠉⠉⠉·⠈ │
│      └step 0 ───────────────────────── 200 ────────────────────────── 400    │
├──────────────────────────────────────────────────────────────────────────────┤
│ Step 400/400 [████████████████████████████] 100% │ elapsed 35.2s             │
│ loss=1.6604  val=1.8399  best=1.8399  gnorm=0.53  lr=0.000200  25470 tok/s   │
├─ Live Sample (step 400) ─────────────────────────────────────────────────────┤
│ ROMEO:                                                                       │
│ Nay, to lond, in if as my kears, some with death.                            │
│                                                                              │
│ DUKE VINCENTIO:                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
```

---

## Quick Start

Clone the repo and build everything with `make all`:

```bash
git clone https://github.com/alesha-pro/llm.asm.git
cd llm.asm
make all
```

### 1. Run Qwen3-0.6B Inference in 22 KB (`01-qwen3-inference/`)

```bash
# Export compact .asmbin v2 (FP16 block scales, 613.66 MiB; or --scale-dtype fp32 for legacy v1)
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16
# Build with FAST_Q8=1 (default: INT8xINT8 AVX2 + parallel GQA) or FAST_Q8=0 (exact FP32 activations)
make inference FAST_Q8=1
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 128 -t 16
# Or start an interactive multi-turn chat preserving the KV-cache across turns:
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat -t 16
```

Full step-by-step setup, model download, CLI flags, and benchmarks: **[01-qwen3-inference/README.md](01-qwen3-inference/README.md)**.

### 1b. Run on an NVIDIA GPU, serve an OpenAI-compatible API (`make gpu`)

Hand-written PTX kernels driven from NASM through the CUDA driver API (no CUDA toolkit needed),
with a 2-bit path for ternary models: Ternary-Bonsai-1.7B decodes at ~345 tok/s and prefills at
~12,200 tok/s (512 tokens) on an RTX 5060 Laptop GPU (llama.cpp: 286 and 8,942 tok/s on the same
GPU and weights).

```bash
make gpu
python3 scripts/gguf_q2_to_asmbin.py --gguf Ternary-Bonsai-1.7B-Q2_0.gguf --tokenizer tokenizer.json --out models/tb17.asmbin
./build/asm-llm-gpu -m models/tb17.asmbin -p "Explain how a CPU cache works." -n 256
python3 scripts/server.py --model models/tb17.asmbin --tokenizer tokenizer.json --port 8080   # /v1/chat/completions, /v1/responses
```

Build, models, server features (chat completions + Responses API, streaming, tools, JSON mode, logprobs), benchmarks and tests:
**[01-qwen3-inference/GPU.md](01-qwen3-inference/GPU.md)**.

### 2. Boot Bare-Metal Qwen3-0.6B OS in 29 KB (`02-baremetal-os/`)

```bash
make os FAST_Q8=1
make os-run MODEL=models/qwen3-0.6b-q8_0.asmbin SMP=16
# Or build a bootable BIOS+UEFI ISO for QEMU / Proxmox VE:
make os-iso MODEL=models/qwen3-0.6b-q8_0.asmbin
```

Full QEMU KVM, bootable ISO, and 0 GB disk Proxmox VE deployment guide: **[02-baremetal-os/README.md](02-baremetal-os/README.md)**.

### 3. Train Mini-GPT from Scratch in 33 KB (`03-minigpt-train/`)

Zero Python required to train or run inference:

```bash
mkdir -p data checkpoints && curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt
make train
./build/asm-gpt-train --data data/tinyshakespeare.txt --steps 400 --seq 128 -t 16 --save checkpoints/shakespeare.ckpt
```

Full training, live Braille TUI, checkpoint chat loop, and PyTorch gradient check guide: **[03-minigpt-train/README.md](03-minigpt-train/README.md)**.

### 4. Live-Patch Linux Ring 0 Crashes from Ring `-1` (`04-ring1-kernel-surgeon/`)

```bash
cd 04-ring1-kernel-surgeon
make hv                                # Build 75 KB freestanding Ring -1 AMD SVM hypervisor (surgeon.elf)
python3 verifier/kvm_verifier.py --selftest
```

Full architecture, QEMU nested-SVM + VNC demo, SFT/GRPO training, and KVM verifier guide: **[04-ring1-kernel-surgeon/README.md](04-ring1-kernel-surgeon/README.md)**.

---

## Repository Layout

```text
llm.asm/
├── LICENSE                        # MIT License
├── Makefile                       # Single build file: inference, os, os-iso, train, all, check
├── README.md                      # You are here
├── docs/                          # ROADMAP.md (tasks + log), PRACTICES.md, research/ (Temper harness: `harness` branch)
├── assets/
│   ├── baremetal-vga.png          # QEMU KVM 80x25 VGA text-mode capture (EPYC 7642, 16 cores)
│   └── proxmox-vm250-vga.png      # Real Proxmox VE 0 GB disk VM capture (Xeon E5-2670 v3, 12 cores)
├── shared/                        # Pure x86-64 NASM core reused across phases
│   ├── constants.inc              # Linux syscalls, .asmbin v1/v2 header, runtime context offsets
│   ├── syscalls.asm               # Raw Linux syscalls + string/number formatting helpers
│   ├── math.asm                   # AVX2/SSE2 expf, sincosf, FP64 RoPE, RMSNorm, Softmax, SiLU, argmax, top-p
│   ├── matmul.asm                 # FAST_Q8=1 INT8xINT8 AVX2+F16C & FAST_Q8=0 Q8_0xFP32 matmul, dequant, dot, saxpy
│   ├── threads.asm                # Zero-libc Linux clone() + hybrid spin/futex thread pool (matmul + GQA attn)
│   ├── tokenizer.asm              # Fibonacci-hashed BPE encoder, UTF-8 decoder, Qwen3 chat template (+ system turn)
│   ├── transformer.asm            # Forward pass (v1/v2 auto-detect, .asmbin validation, YaRN, untied head, parallel GQA)
│   ├── gpu.asm                    # GPU backend: CUDA driver API host, graphs, batched prefill (make gpu)
│   ├── kernels.ptx                # Hand-written PTX kernels
│   └── kernels_t2.ptx.inc         # Generated PTX: 2-bit/int8 matvec, tensor-core matmul, attention
├── 01-qwen3-inference/            # Phase 1: 22 KB static Linux ELF inference engine + --chat + --serve
│   ├── README.md
│   ├── GPU.md                     # GPU backend + OpenAI-compatible server
│   ├── main.asm
│   ├── serve.asm                  # --serve engine for scripts/server.py
│   └── test_math.asm
├── 02-baremetal-os/               # Phase 2: 29 KB bare-metal bootable LLM OS (4,167 lines)
│   ├── README.md
│   ├── boot.asm                   # Multiboot 1 -> 4-level paging -> Long Mode -> AVX2/FMA -> IDT
│   ├── drivers.asm                # COM1 115200, 80x25 Color VGA, PS/2 keyboard, PIT+RDTSC, ACPI poweroff
│   ├── kernel.asm                 # Kernel entrypoint, CPUID banner, cmdline parser, multi-turn chat REPL
│   ├── linker.ld                  # Bare-metal linker script at 0x00100000
│   ├── os_constants.inc           # Hardware, Multiboot 1, Local APIC, and SMP constants
│   ├── runtime.asm                # Multiboot mmap bump allocator + bare-metal formatting runtime
│   └── smp.asm                    # ACPI MADT + 16->32->64 AP trampoline + INIT-SIPI-SIPI spin-barrier
├── 03-minigpt-train/              # Phase 3: 33 KB Mini-GPT trainer + inference engine (7,977 lines)
│   ├── README.md
│   ├── train_constants.inc        # Training context offsets, SGEMM flags, .gptckpt format
│   ├── sgemm.asm                  # Thread pool + register-blocked 6x16 AVX2+FMA FP32 SGEMM (NN/TN/NT)
│   ├── kernels.asm                # Forward/backward RMSNorm, RoPE, Causal MHA, SwiGLU, CE, AdamW, PRNG
│   ├── model.asm                  # Arena layout, deterministic init, full fwd/bwd pass, sampler
│   ├── tui.asm                    # ioctl(TCGETS) TTY detect + flicker-free 80x24 ANSI/Braille TUI
│   └── main.asm                   # CLI, auto char-vocab, 90/10 split, .gptckpt I/O, train/sample loop
├── 04-ring1-kernel-surgeon/       # Phase 4: Ring -1 AMD SVM hypervisor + MiniCPM5-2B live kernel patcher
│   ├── README.md
│   ├── ARCHITECTURE.md            # Physical memory map, NPT isolation, SVM intercepts
│   ├── Makefile                   # Builds surgeon.elf, surgeon_crash.ko, initramfs, UEFI ISO
│   ├── hv/                        # Bare-metal Ring -1 hypervisor (NASM + freestanding zero-libc C)
│   ├── guest/                     # Ring 0 fault-injection test module (crash_mod) & KVM verifier module (bench_mod)
│   ├── dataset/                   # 48-pilot & 600-scenario corpus + DeepSeek distillation script
│   ├── verifier/                  # 3-tier single-level QEMU/KVM + Capstone safety verifier
│   ├── training/                  # MiniCPM5-2B LoRA SFT, KVM-verified GRPO, eval, TensorBoard logger
│   ├── dashboard/                 # Live FastAPI training & verifier telemetry dashboard
│   └── scripts/                   # Initramfs/ISO builders, QEMU/VNC demos, GGUF/.r1m packers
└── scripts/
    ├── export_weights.py          # Offline HuggingFace checkpoint -> .asmbin (Q8_0) converter
    ├── gguf_q2_to_asmbin.py       # Ternary GGUF (Q2_0 / PQ2_0) -> .asmbin
    ├── server.py                  # OpenAI-compatible HTTP server over asm-llm(-gpu) --serve engines
    ├── gen_t2_ptx.py              # Generates shared/kernels_t2.ptx.inc
    ├── test_ptx.py                # GPU kernel unit tests (libcuda via ctypes)
    ├── test_arch.py               # Architecture-variant tests vs the NumPy reference
    ├── regress.py                 # End-to-end regression suite (tests/golden.json)
    ├── fuzz_asmbin.py             # Corrupted-model loader fuzzing
    ├── ppl_eval.py                # llama-perplexity-compatible PPL / KL evaluation
    ├── prefill_kl.py              # Batched-prefill KL vs an FP32 reference build
    ├── bench_kernels.py           # Times the GPU prefill kernels alone
    ├── quant_sim.py               # NumPy simulation of activation-quantization schemes
    ├── mkiso.sh                   # Bootable BIOS+UEFI hybrid GRUB Multiboot 1 ISO builder
    ├── test_math.py               # Automated SIMD & math kernel unit test driver
    ├── verify_ref.py              # Independent NumPy Q8_0 + PyTorch FP32 parity harness
    ├── verify_os.py               # Phase 2 parity, SMP determinism, KVM benchmark & VGA capture suite
    └── verify_train_ref.py        # Phase 3 per-tensor PyTorch CPU grad-check & AdamW trajectory suite
```

---

## System Requirements

- **CPU:** x86-64 with **AVX2 + FMA + F16C** (Intel Haswell / AMD Excavator or newer).
- **Build tools:** `nasm` and GNU `binutils` (`ld`, `objcopy`).
  ```bash
  sudo apt install nasm binutils
  ```
- **Phase 1 & 3 runtime:** Any Linux x86-64 kernel. Zero shared libraries (`readelf -d` reports no dynamic section); the GPU build links only `libcuda.so.1`.
- **Phase 2 runtime (optional):** `qemu-system-x86_64` with KVM, or any x86-64 hypervisor/bare-metal machine (Proxmox VE, VirtualBox, real hardware). Building bootable ISOs uses `grub-mkrescue` (`grub-pc-bin`, `grub-efi-amd64-bin`, `mtools`, `xorriso`).
- **GPU build (optional):** an NVIDIA GPU (compute capability >= 8.0) and its driver (`libcuda.so.1`); no CUDA toolkit. See [GPU.md](01-qwen3-inference/GPU.md).
- **Offline tooling (optional):** `python3` + `numpy` (+ `tokenizers` for `scripts/server.py` and the evaluation scripts) only for one-time `Qwen3-0.6B` `.asmbin` export and reference verification (`torch` + `transformers` only if running PyTorch parity checks).

---

## Architecture & Verification Summary

Every phase is built on the same engineering rules: no runtime libraries, deterministic parallel partitioning, and numerical verification against independent Python/PyTorch references.

- **Shared assembly core (`shared/`):** Phase 2 compiles the exact same `math.asm`, `matmul.asm`, `tokenizer.asm`, and `transformer.asm` with `-DBARE_METAL` (swapping Linux `mmap`/`clone`/`write` for physical Multiboot modules, APIC spin-barriers, and VGA+COM1 drivers). Phase 3 reuses `syscalls.asm` and `math.asm`.
- **Phase 1 verification:** All math/SIMD kernels pass unit tests within `1e-7..1e-6` (`init_rope_freqs` FP64 `< 5e-14`) for both `FAST_Q8=1` and `FAST_Q8=0` across v1 FP32 and v2 FP16 scale formats. `FAST_Q8=1` matches PyTorch FP32 `Qwen3-0.6B` with `cosine = 0.9996517` and **64/64 exact greedy tokens** (`FAST_Q8=0` matches the Python Q8_0 reference with `cosine = 1.000000000`). Bit-exact deterministic from `1T` to `40T`.
- **GPU backend verification:** 198 PTX kernel tests against NumPy (batched prefill kernels bit-exact vs the per-token ones), 7 tiny-model architecture variants (tied / untied, with / without QK-norm, ternary, YaRN) against the NumPy reference, golden greedy outputs, batched vs per-token prefill up to 12K tokens (KL `9e-5`, identical greedy continuation), 470 corrupted `.asmbin` files rejected without a crash, and wikitext-2 perplexity within `0.05%` of the CPU FP32-activation build — all in `scripts/regress.py` (16/16 checks) and CI.
- **Phase 2 verification:** **100% token-exact and byte-for-byte identical** to Phase 1 across 5 test prompts (English, Russian UTF-8, arithmetic, `--think` mode), multi-turn KV-cache recall + `/clear`, and across `1..32` KVM vCPUs (`134.9 tok/s` at 16 vCPUs). Verified on both QEMU KVM (AMD EPYC 7642) and a real Proxmox VE VM (Intel Xeon E5-2670 v3, 0 GB disk, BIOS GRUB ISO).
- **Phase 3 verification:** Verified against PyTorch FP32 CPU on all **21 parameter tensors** (`worst max_abs_diff = 3.35e-8`, `min cosine_sim = 1.0000000000`), 10-step AdamW + cosine LR + grad-clip trajectory (`max_loss_diff = 4.77e-7`), and bit-exact determinism across `1T`, `8T`, and `16T`.
- **Phase 4 verification (`04-ring1-kernel-surgeon/`):** MiniCPM5-2B GRPO achieves **`97.54%` pass@1 (`119/122`)** on unseen held-out fault scenarios (`16.39%` base) with **`0%` dangerous continues** under the 3-tier QEMU/KVM verifier, and runs end-to-end inside Ring `-1` (`75 KB` `surgeon.elf`, 24 LAPIC SMP cores, 2 GiB read-only NVDIMM unmapped in AMD NPT) to live-patch `#PF`/`#DE`/`#UD`, delegate `extable`, and freeze `lock_held` faults.

See each project's README for full tables, memory layouts, and reproduction steps:
- [01-qwen3-inference/README.md](01-qwen3-inference/README.md)
- [02-baremetal-os/README.md](02-baremetal-os/README.md)
- [03-minigpt-train/README.md](03-minigpt-train/README.md)
- [04-ring1-kernel-surgeon/README.md](04-ring1-kernel-surgeon/README.md)

---

## License

MIT License. See [LICENSE](LICENSE).
