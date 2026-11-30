; ============================================================================
; gpu.asm — CUDA backend for llm.asm (pure x86-64 NASM host + hand-written PTX)
;
; The host side talks to the NVIDIA driver through libcuda.so.1 (Driver API,
; dynamically linked; no libc / libcudart / nvcc). shared/kernels.ptx and
; shared/kernels_t2.ptx.inc are embedded with incbin and JIT-compiled by the
; driver at startup.
;
;   void gpu_init(void)      : called at the end of model_init (exits on error)
;   void gpu_forward(tok, pos, compute_logits) : same contract as
;                              transformer_forward, except that logits stay on
;                              the GPU: the greedy token is computed on-device
;   uint64 gpu_argmax_result() : token of the last logits pass (greedy, or sampled
;                              on the GPU after gpu_sample_begin enabled it)
;   int gpu_sample_begin(xmm0 temp, xmm1 topp, rdi rng, esi host) : per generation;
;                              uploads {1/temp, 1-topp, enable, rng} for sample_tp,
;                              which runs after argmax (also in the graphs) and replaces
;                              the token when enabled. Returns enable. Bit-exact with
;                              the CPU sample_top_p (same float ops, same xorshift64*).
;   void gpu_fetch_logits()    : copy full logits into CTX_BUF_LOGITS (pinned),
;                              only when sampling / dumping needs them
;   gpu_pipe_start(tok, pos, limit) / gpu_pipe_next() / gpu_pipe_end():
;                              greedy decoding with device-side token chaining.
;                              A third graph ends with `advance`, which feeds the
;                              argmax back into the state and writes {tok, tag}
;                              to a device ring; each queued step is followed by
;                              an async 8-byte copy of its slot into pinned
;                              memory that the host polls. PIPE_AHEAD steps stay
;                              queued, so the GPU never waits for the host.
;                              (WSL2 cannot write host-mapped memory from kernels,
;                              hence the copies.)
;
; Execution model: the whole forward pass (~260 kernels) is captured once into
; two CUDA graphs (with / without the LM head). Per token the host only writes
; {tok, pos} into a pinned ring slot, enqueues an 8-byte async copy into the
; device "state" buffer that every position-dependent kernel reads, and
; launches one graph. Build with -DNO_GRAPH to launch kernels directly instead.
;
; Ternary fast path: if every Q8_0 weight is in {-127, 0, +127} (a ternary model
; such as Ternary-Bonsai exported to .asmbin), the matrices are repacked on the
; GPU into 2-bit codes, the Q8_0 copy is freed, and all matvecs read ~3.2x
; fewer bytes. Activations are then quantized to int8 per 32-block (same scheme
; as the CPU FAST_Q8=1 path) and the matvecs run on dp4a. Otherwise (Q8_0
; models) the exact FP32-activation kernels are used.
;
; KV cache: FP32 by default (same precision as the CPU path). -DKV8: int8 rows
; with one f32 scale each (4x less memory and attention traffic; attn_dec8 /
; attn_prefill8 / kv_quant8). Build with -DKV16
; for an FP16 cache: half the attention traffic (~6% faster at ~1300 tokens of
; context on an RTX 5060 Laptop) but ~25x larger KL vs the CPU logits.
;
; Requirements: .asmbin v2 (fp16 scales), head_dim == 128, and dim / q_dim /
; hidden_dim multiples of 512 (true for Qwen3-0.6B/1.7B/4B), max_seq <= 16384.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern cuInit
extern cuDeviceGet
extern cuDevicePrimaryCtxRetain
extern cuDevicePrimaryCtxSetFlags_v2
extern cuCtxSetCurrent
extern cuModuleLoadData
extern cuModuleGetFunction
extern cuModuleGetGlobal_v2
extern cuMemAlloc_v2
extern cuMemFree_v2
extern cuMemAllocHost_v2
extern cuMemcpyHtoD_v2
extern cuMemcpyDtoH_v2
extern cuMemcpyHtoDAsync_v2
extern cuMemcpyDtoHAsync_v2
extern cuMemcpyDtoDAsync_v2
extern cuMemsetD32_v2
extern cuLaunchKernel
%ifdef PDL
extern cuLaunchKernelEx
%endif
extern cuStreamCreate
extern cuStreamSynchronize
extern cuStreamBeginCapture_v2
extern cuStreamEndCapture
extern cuGraphInstantiateWithFlags
extern cuGraphLaunch

extern g_ctx
extern compute_rope_cs
extern sys_mmap_anon
extern sys_munmap
extern sys_exit_group
extern write_cstr
extern write_u64

global gpu_init
global gpu_forward
global gpu_fetch_logits
global gpu_argmax_result
global gpu_sample_begin
global gpu_pipe_start
global gpu_pipe_next
global gpu_pipe_end
global gpu_prefill

; Kernel indices into fn_handles / fn_names
%define K_EMBED     0
%define K_RMSNORM   1
%define K_MATVEC    2
%define K_QKROPE    3
%define K_ATTNG     4
%define K_ATTNC     5
%define K_SILU      6
%define K_REPACK    7
%define K_MVT2Q     8
%define K_EMBT2     9
%define K_ARGMAX    10
%define K_RMSQ      11
%define K_SILUQ     12
%define K_ATTNCQ    13
%define K_ATTNG16   14
%define K_ADVANCE   15
%define K_MMT2Q     16
%define K_ATTNPF    17
%define K_QUANTQ    18
%define K_KVQ8      19
%define K_ADEC8     20
%define K_APF8      21
%define K_MMA3      22
%define K_ATTNTCQ   23
%define K_ATTNTCQ8  24
%define K_GLU       25
%define K_SAMPLE    26
%define N_KERNELS   27

%define N_KPARAMS   16
%define RING_SLOTS  32768               ; pinned {tok,pos} slots, indexed by pos (max context)
%define CAPTURE_RELAXED 2
%define PIPE_SLOTS  1024                ; {tok, tag} ring, 8B slots (device + pinned copy)
%define PIPE_AHEAD  4                   ; decode steps queued ahead of the host
%ifndef SCHED_FLAGS
%define SCHED_FLAGS 4                   ; CU_CTX_SCHED_BLOCKING_SYNC (1 = SPIN, 0 = AUTO)
%endif

; On CUDA error (eax != 0): report "<rc> at step <id>" and exit.
%macro CK 1
    test    eax, eax
    jz      %%ok
    mov     ecx, %1
    jmp     gpu_die
%%ok:
%endmacro

; Kernel parameter slot <- register / immediate
%macro KP 2
    mov     qword [kp + (%1) * 8], %2
%endmacro

; Kernel parameter slot <- memory qword
%macro KPM 2
    mov     rax, %2
    mov     [kp + (%1) * 8], rax
%endmacro

; Kernel parameter slot <- norms layer base (r13) + offset variable
%macro KPN 2
    mov     rax, r13
    add     rax, [%2]
    mov     [kp + (%1) * 8], rax
%endmacro

; LAUNCH kernel_idx, grid, block   (grid/block: reg32 other than esi/edi/r8d, or imm)
%macro LAUNCH 3
    mov     esi, %2
    mov     r8d, %3
    mov     rdi, [fn_handles + (%1) * 8]
    call    gpu_launch
%endmacro

; LAUNCHY kernel_idx, gridX, gridY, block  (gridY = token count of a prefill batch)
%macro LAUNCHY 4
    mov     dword [g_gridy], %3
    LAUNCH  %1, %2, %4
    mov     dword [g_gridy], 1
%endmacro

; Allocate device buffer: DALLOC var, size_reg
%macro DALLOC 2
    lea     rdi, [%1]
    mov     rsi, %2
    call    cuMemAlloc_v2
    CK      20
%endmacro

; rax = K/4 + K/16 (ternary row stride) for K in %1 (clobbers rcx)
%macro T2STRIDE 1
    mov     rax, %1
    mov     rcx, rax
    shr     rax, 2
    shr     rcx, 4
    add     rax, rcx
%endmacro

section .text

; ----------------------------------------------------------------------------
; void gpu_init(void)  — g_ctx must be fully initialized (incl. inv_freq)
; ----------------------------------------------------------------------------
gpu_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 16B aligned for calls
    lea     rbx, [rel g_ctx]

    ; --- Shape requirements ---
    xor     eax, eax
    dec     eax                         ; rc = -1 for shape errors
    mov     ecx, 90
    cmp     dword [rbx + CTX_FP16_SCALES], 1
    jne     gpu_die
    mov     ecx, 91
    cmp     qword [rbx + CTX_HEAD_DIM], 128
    jne     gpu_die
    mov     ecx, 92
    test    qword [rbx + CTX_DIM], 511
    jnz     gpu_die
    test    qword [rbx + CTX_Q_DIM], 511
    jnz     gpu_die
    test    qword [rbx + CTX_HIDDEN_DIM], 511
    jnz     gpu_die
    mov     ecx, 93
    cmp     qword [rbx + CTX_MAX_SEQ], RING_SLOTS
    ja      gpu_die

    ; --- Driver, context, module, stream ---
    xor     edi, edi
    call    cuInit
    CK      1
    lea     rdi, [g_dev]
    xor     esi, esi
    call    cuDeviceGet
    CK      2
    ; block (not spin) while waiting for the GPU: same speed here, no busy CPU core
    mov     edi, [g_dev]
    mov     esi, SCHED_FLAGS
    call    cuDevicePrimaryCtxSetFlags_v2
    CK      16
    lea     rdi, [g_cuctx]
    mov     esi, [g_dev]
    call    cuDevicePrimaryCtxRetain
    CK      3
    mov     rdi, [g_cuctx]
    call    cuCtxSetCurrent
    CK      4
    lea     rdi, [g_mod]
    lea     rsi, [ptx_src]
    call    cuModuleLoadData
    CK      5

    xor     r12d, r12d
.fn_lp:
    lea     rdi, [fn_handles + r12 * 8]
    mov     rsi, [g_mod]
    lea     rax, [fn_names]
    mov     rdx, [rax + r12 * 8]
    call    cuModuleGetFunction
    CK      6
    inc     r12
    cmp     r12, N_KERNELS
    jb      .fn_lp

    ; Launch-geometry contract: the generator may declare matvec_t2q's geometry as a module
    ; global `.u32 matvec_t2q_geom[2] = {rows_per_block, threads}` (scripts/gen_t2_ptx.py).
    ; Absent or invalid -> the defaults {32, 256}.
    lea     rdi, [g_geom_ptr]
    lea     rsi, [g_geom_bytes]
    mov     rdx, [g_mod]
    lea     rcx, [s_mv_geom]
    call    cuModuleGetGlobal_v2
    test    eax, eax
    jnz     .geom_done
    cmp     qword [g_geom_bytes], 8
    jb      .geom_done
    lea     rdi, [g_geom_tmp]
    mov     rsi, [g_geom_ptr]
    mov     edx, 8
    call    cuMemcpyDtoH_v2
    CK      18
    mov     eax, [g_geom_tmp]           ; rows per block: 1..1024
    mov     ecx, [g_geom_tmp + 4]       ; threads: 32..1024, multiple of 32
    test    eax, eax
    jz      .geom_done
    cmp     eax, 1024
    ja      .geom_done
    cmp     ecx, 32
    jb      .geom_done
    cmp     ecx, 1024
    ja      .geom_done
    test    ecx, 31
    jnz     .geom_done
    mov     [g_mv_rows], eax
    mov     [g_mv_threads], ecx
.geom_done:

    lea     rdi, [g_stream]
    xor     esi, esi
    call    cuStreamCreate
    CK      9

    ; kernel parameter pointer table
    xor     ecx, ecx
    lea     rdx, [kp]
.kp_lp:
    lea     rax, [rdx + rcx * 8]
    mov     [kp_ptrs + rcx * 8], rax
    inc     ecx
    cmp     ecx, N_KPARAMS
    jb      .kp_lp

    ; --- Derived shapes ---
    mov     rax, [rbx + CTX_DIM]
    mov     rcx, rax
    shr     rcx, 4
    add     rax, rcx
    mov     [g_dstride], rax            ; dim + dim/16
    mov     rax, [rbx + CTX_Q_DIM]
    mov     rcx, rax
    shr     rcx, 4
    add     rax, rcx
    mov     [g_qstride], rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    mov     rcx, rax
    shr     rcx, 4
    add     rax, rcx
    mov     [g_hstride], rax

    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    mov     [g_mqkv], rax               ; q_dim + 2*kv_dim

    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [g_gqa], rax

    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vsqrtss xmm0, xmm0, xmm0
    vmovss  xmm1, [rel f_one]
    vdivss  xmm1, xmm1, xmm0
    vmovss  [g_scale], xmm1

    mov     rax, [rbx + CTX_MAX_SEQ]
    add     rax, 63
    shr     rax, 6
    mov     [g_nch], rax                ; 64-step attention chunks

    ; --- Per-layer byte offsets (mirror export_weights.py layout) ---
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     [g_off_qn], rax             ; after input_layernorm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [g_off_kn], rax
    add     rax, rcx
    mov     [g_off_post], rax
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [g_norm_bytes], rax         ; 4 norm vectors per layer
    add     rax, 63
    and     rax, -64
    mov     [g_off_qkv], rax            ; q|k|v contiguous
    mov     rcx, [g_mqkv]
    imul    rcx, [g_dstride]
    add     rax, rcx
    add     rax, 63
    and     rax, -64
    mov     [g_off_o], rax
    mov     rcx, [rbx + CTX_DIM]
    imul    rcx, [g_qstride]
    add     rax, rcx
    add     rax, 63
    and     rax, -64
    mov     [g_off_gu], rax             ; gate|up contiguous
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx
    imul    rcx, [g_dstride]
    add     rax, rcx
    add     rax, 63
    and     rax, -64
    mov     [g_off_down], rax

    ; --- Upload all weights (embed .. final norm) in one copy ---
    mov     rax, [rbx + CTX_MMAP_BASE]
    add     rax, [rbx + CTX_MMAP_SIZE]
    sub     rax, [rbx + CTX_EMB_PTR]
    mov     [g_wsize], rax
    DALLOC  g_dw, rax
    mov     rdi, [g_dw]
    mov     rsi, [rbx + CTX_EMB_PTR]
    mov     rdx, [g_wsize]
    call    cuMemcpyHtoD_v2
    CK      7
    mov     rax, [g_dw]
    sub     rax, [rbx + CTX_EMB_PTR]
    mov     [g_delta], rax              ; device = host + delta
    add     rax, [rbx + CTX_LM_HEAD_PTR]
    mov     [g_dlmh], rax               ; Q8 LM head on the device

    ; --- Compact norm buffer: per layer [in | q_norm | k_norm | post], then final ---
    mov     rax, [g_norm_bytes]
    add     rax, 255
    and     rax, -256
    mov     [g_nstride], rax
    mov     r12, rax
    imul    r12, [rbx + CTX_N_LAYERS]
    mov     [g_off_fnorm], r12
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    add     r12, rax
    DALLOC  g_dnorm, r12
    xor     r14d, r14d
.norm_lp:
    cmp     r14, [rbx + CTX_N_LAYERS]
    jae     .norm_done
    mov     rdi, r14
    imul    rdi, [g_nstride]
    add     rdi, [g_dnorm]
    mov     rsi, r14
    imul    rsi, [rbx + CTX_LAYER_STRIDE]
    add     rsi, [rbx + CTX_LAYERS_PTR]  ; host layer base (norms come first)
    mov     rdx, [g_norm_bytes]
    call    cuMemcpyHtoD_v2
    CK      10
    inc     r14
    jmp     .norm_lp
.norm_done:
    mov     rdi, [g_dnorm]
    add     rdi, [g_off_fnorm]
    mov     rsi, [rbx + CTX_FINAL_NORM_PTR]
    mov     rdx, [rbx + CTX_DIM]
    shl     rdx, 2
    call    cuMemcpyHtoD_v2
    CK      11

    ; --- Ternary repack; on success the Q8 copy is freed ---
%ifndef NO_T2                           ; (-DNO_T2: Q8 x FP32 path only, an accuracy reference)
    call    gpu_try_ternary
%endif
    cmp     dword [g_t2], 0
    je      .acts
    mov     rdi, [g_dw]
    call    cuMemFree_v2
    CK      12
    mov     qword [g_dw], 0

    ; --- Activation buffers ---
.acts:
    mov     r12, [rbx + CTX_DIM]
    shl     r12, 2
    DALLOC  g_dx, r12
    DALLOC  g_dxb, r12
    mov     r12, [g_mqkv]
    shl     r12, 2
    DALLOC  g_dqkv, r12
    mov     r12, [rbx + CTX_Q_DIM]
    shl     r12, 2
    DALLOC  g_datt, r12
    mov     r12, [rbx + CTX_HIDDEN_DIM]
    shl     r12, 3
    DALLOC  g_dgu, r12
    mov     r12, [rbx + CTX_VOCAB_SIZE]
    shl     r12, 2
    DALLOC  g_dlogits, r12
    mov     r12, [rbx + CTX_N_HEADS]
    imul    r12, [g_nch]
    imul    r12, 528                    ; 132 floats per (head, chunk)
    DALLOC  g_dpart, r12
    DALLOC  g_dstate, 16
    mov     r12, [rbx + CTX_HIDDEN_DIM]
    add     r12, [rbx + CTX_Q_DIM]      ; >= max K
    DALLOC  g_dxq, r12
    DALLOC  g_dxs, r12                  ; (only K/32*4 needed)

    ; Batched-prefill buffers (ternary path only). Capacity: 256 tokens; with
    ; the split-K attention (KV16 builds, gqa not dividing 32) fewer for long
    ; contexts so its partials stay <= 64 MB.
    cmp     dword [g_t2], 0
    je      .no_batch
    mov     qword [g_pf_tq], 0
%ifndef KV16
    mov     eax, 32
    xor     edx, edx
    div     qword [g_gqa]
    test    edx, edx
    jnz     .pb_split
    mov     [g_pf_tq], rax              ; flash-attention prefill: no partials needed
%ifndef NO_TC_ATTN                      ; (-DNO_TC_ATTN: SIMT flash attention)
    shl     qword [g_pf_tq], 1          ; attn_prefill_tc(8): 64 query rows per block
%endif
    mov     eax, 256
    jmp     .pb_lo
.pb_split:
%endif
    mov     rcx, [rbx + CTX_N_HEADS]
    imul    rcx, [g_nch]
    imul    rcx, 528                    ; partial bytes per token
    mov     eax, 64 << 20
    xor     edx, edx
    div     rcx
    cmp     rax, 256
    jbe     .pb_hi
    mov     eax, 256
.pb_hi:
    and     rax, -8
    cmp     rax, 8
    jae     .pb_lo
    mov     eax, 8
.pb_lo:
    mov     [g_pb], rax
    mov     r12, rax
    imul    r12, [rbx + CTX_DIM]
    shl     r12, 2
    DALLOC  g_dbx, r12
    mov     r12, [g_pb]
    imul    r12, [g_mqkv]
    shl     r12, 2
    DALLOC  g_dbqkv, r12
    mov     r12, [g_pb]
    imul    r12, [rbx + CTX_HIDDEN_DIM]
    shl     r12, 2
    DALLOC  g_dbg, r12
    DALLOC  g_dbu, r12
    mov     r12, [rbx + CTX_HIDDEN_DIM]
    add     r12, [rbx + CTX_Q_DIM]      ; >= max K
    imul    r12, [g_pb]
    DALLOC  g_dbxq, r12
    DALLOC  g_dbxs, r12
    mov     rax, [g_dbxq]
    mov     [g_mm_xq], rax
    mov     rax, [g_dbxs]
    mov     [g_mm_xs], rax
    mov     r12, [rbx + CTX_HIDDEN_DIM]
    imul    r12, [g_pb]
    DALLOC  g_dbxq2, r12                ; fused gate/up output: [pb][hidden] int8
    DALLOC  g_dbxs2, r12                ;   and its scales (only /8 needed)
    mov     r12d, 528                   ; (placeholder when flash attention is used)
    cmp     qword [g_pf_tq], 0
    jne     .pb_part
    mov     r12, [rbx + CTX_N_HEADS]
    imul    r12, [g_nch]
    imul    r12, 528
    imul    r12, [g_pb]
.pb_part:
    DALLOC  g_dbpart, r12
    mov     r12, [g_pb]
    shl     r12, 3
    DALLOC  g_dbstate, r12
    ; weight scales constant over each 128-group (checked by the repack): the prefill
    ; matmul factors them out of its per-32 scaling (matmul_t2q_mma3)
%ifndef NO_MMA3                         ; (-DNO_MMA3: matmul_t2q_mma everywhere, for comparisons)
    test    dword [g_hflag], 2
    jnz     .no_batch
    mov     dword [g_mma3], 1
%endif
.no_batch:

    ; KV cache: [layer][kv_h][max_seq][head_dim], f32 (default), f16 (-DKV16)
    ; or int8 with one f32 scale per row (-DKV8)
%ifdef KV8
    mov     dword [g_kv16], 2
    xor     ecx, ecx
%elifdef KV16
    mov     dword [g_kv16], 1
    mov     ecx, 1
%else
    mov     dword [g_kv16], 0
    mov     ecx, 2
%endif
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, cl
    mov     [g_kvl], rax                ; bytes per layer
    mov     r12, rax
    imul    r12, [rbx + CTX_N_LAYERS]
    DALLOC  g_dkc, r12
    DALLOC  g_dvc, r12
    ; decode attention chunking (combine kernels): 64 steps, or 256 for attn_dec8
    mov     rax, [g_nch]
    mov     [g_cnch], rax
    mov     qword [g_cshift], 6
%ifdef KV8
    mov     rax, [rbx + CTX_MAX_SEQ]
    add     rax, 255
    shr     rax, 8
    mov     [g_cnch], rax
    mov     qword [g_cshift], 8
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_N_KV_HEADS]
    shl     rax, 2
    mov     [g_ksl], rax                ; scale bytes per layer
    mov     r12, rax
    imul    r12, [rbx + CTX_N_LAYERS]
    DALLOC  g_dks, r12
    DALLOC  g_dvs, r12
%endif

    ; Pinned {tok, pos} ring for async state uploads
    lea     rdi, [g_ring]
    mov     esi, RING_SLOTS * 8
    call    cuMemAllocHost_v2
    CK      13
    ; pinned host logits (replaces the arena buffer) + pinned argmax result
    lea     rdi, [rbx + CTX_BUF_LOGITS]
    mov     rsi, [rbx + CTX_VOCAB_SIZE]
    shl     rsi, 2
    call    cuMemAllocHost_v2
    CK      14
    lea     rdi, [g_pin_am]
    mov     esi, 64
    call    cuMemAllocHost_v2
    CK      15
    DALLOC  g_dargmax, 64
    ; GPU sampling: config {1/temp, 1-topp, enable, rng} + two vocab-sized scratch arrays
    DALLOC  g_dscfg, 32
    mov     r12, [rbx + CTX_VOCAB_SIZE]
    shl     r12, 2
    DALLOC  g_dsp, r12
    DALLOC  g_dsidx, r12
    lea     rdi, [g_pin_scfg]
    mov     esi, 64
    call    cuMemAllocHost_v2
    CK      15
    mov     rdi, [g_pin_scfg]           ; enable = 0 until gpu_sample_begin
    xor     eax, eax
    mov     ecx, 8
    rep     stosq
    mov     rdi, [g_dscfg]
    mov     rsi, [g_pin_scfg]
    mov     edx, 32
    call    cuMemcpyHtoD_v2
    CK      16
    lea     rdi, [g_pipe_ring]
    mov     esi, PIPE_SLOTS * 8
    call    cuMemAllocHost_v2
    CK      17
    DALLOC  g_dpipe_ring, PIPE_SLOTS * 8
    mov     rdi, [g_pipe_ring]          ; tags := 0xFFFFFFFF (never a valid tag)
    mov     ecx, PIPE_SLOTS * 2
    mov     eax, -1
    rep     stosd
    lea     rdi, [g_pin_start]
    mov     esi, 64
    call    cuMemAllocHost_v2
    CK      19

    ; --- RoPE table [max_seq][cos(half) | sin(half)] built with the CPU's FP64 path ---
    mov     r14, [rbx + CTX_MAX_SEQ]
    imul    r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; table bytes
    DALLOC  g_dcs, r14
    mov     rdi, r14
    call    sys_mmap_anon
    mov     ecx, 21
    test    rax, rax
    js      gpu_die
    mov     r15, rax
    mov     r13, [rbx + CTX_HEAD_DIM]
    shl     r13, 2                      ; row bytes
    xor     r12d, r12d                  ; pos
.cs_lp:
    cmp     r12, [rbx + CTX_MAX_SEQ]
    jae     .cs_done
    mov     rdi, r12
    imul    rdi, r13
    add     rdi, r15                    ; cos_out
    mov     rsi, r13
    shr     rsi, 1
    add     rsi, rdi                    ; sin_out
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1
    mov     r8, r12
    call    compute_rope_cs
    inc     r12
    jmp     .cs_lp
.cs_done:
    mov     rdi, [g_dcs]
    mov     rsi, r15
    mov     rdx, r14
    call    cuMemcpyHtoD_v2
    CK      8
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap

%ifndef NO_GRAPH
    ; --- Capture the two forward graphs ---
    xor     edi, edi
    lea     rsi, [g_gexec0]
    call    gpu_capture
    mov     edi, 1
    lea     rsi, [g_gexec1]
    call    gpu_capture
    mov     edi, 2
    lea     rsi, [g_gexec2]
    call    gpu_capture
%endif

    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; KV-cache snapshots (serve.asm SAVE / LOAD). Self-contained: only reads the
; KV allocation variables above and copies on g_stream.
;
; rax = gpu_kv_desc(rdi = out[8 qwords]): waits for g_stream, then fills
;   [0] K cache device base   [8] V cache device base   [16] bytes per layer
;   [24] format (0 = f32, 1 = f16, 2 = int8 + f32 row scales)
;   [32] K scales base  [40] V scales base  [48] scale bytes per layer (int8 only, else 0)
;   [56] pinned staging buffer (allocated once), [64] its size: max(KV_STAGE_MIN,
;   max_seq * head_dim * 4) bytes, so one head's rows of a layer always fit
; Returns 0 or the CUresult.
; ----------------------------------------------------------------------------
%define KV_STAGE_MIN (64 << 20)
global gpu_kv_desc
global gpu_kv_copy
global gpu_kv_sync
gpu_kv_desc:
    push    rbx
    mov     rbx, rdi
    mov     rdi, [g_stream]
    call    cuStreamSynchronize
    test    eax, eax
    jnz     .ret
    cmp     qword [g_kv_stage], 0
    jne     .have_stage
    lea     rax, [rel g_ctx]
    mov     rsi, [rax + CTX_MAX_SEQ]
    imul    rsi, [rax + CTX_HEAD_DIM]
    shl     rsi, 2
    mov     eax, KV_STAGE_MIN
    cmp     rsi, rax
    cmovb   rsi, rax
    mov     [g_kv_stage_sz], rsi
    lea     rdi, [g_kv_stage]
    call    cuMemAllocHost_v2
    test    eax, eax
    jnz     .ret
.have_stage:
    mov     rax, [g_dkc]
    mov     [rbx], rax
    mov     rax, [g_dvc]
    mov     [rbx + 8], rax
    mov     rax, [g_kvl]
    mov     [rbx + 16], rax
    mov     eax, [g_kv16]
    mov     [rbx + 24], rax
    xor     eax, eax
    mov     [rbx + 32], rax
    mov     [rbx + 40], rax
    mov     [rbx + 48], rax
%ifdef KV8
    mov     rax, [g_dks]
    mov     [rbx + 32], rax
    mov     rax, [g_dvs]
    mov     [rbx + 40], rax
    mov     rax, [g_ksl]
    mov     [rbx + 48], rax
%endif
    mov     rax, [g_kv_stage]
    mov     [rbx + 56], rax
    mov     rax, [g_kv_stage_sz]
    mov     [rbx + 64], rax
    xor     eax, eax
.ret:
    pop     rbx
    ret

; rax = gpu_kv_copy(rdi = dst, rsi = src, rdx = bytes, ecx = 0: device -> host,
; 1: host -> device, 3: host -> device without waiting). Ordered on g_stream;
; complete on return unless async (then gpu_kv_sync before the host buffer is
; reused). Pinned host buffers: no kernel ever touches host memory.
; Returns 0 or the CUresult.
gpu_kv_copy:
    push    rbx
    mov     ebx, ecx
    mov     rcx, [g_stream]
    test    ebx, ebx
    jnz     .h2d
    call    cuMemcpyDtoHAsync_v2
    jmp     .sync
.h2d:
    call    cuMemcpyHtoDAsync_v2
.sync:
    test    eax, eax
    jnz     .ret
    test    ebx, 2
    jnz     .ret
    mov     rdi, [g_stream]
    call    cuStreamSynchronize
.ret:
    pop     rbx
    ret

; rax = gpu_kv_sync(): wait for the queued snapshot copies
gpu_kv_sync:
    sub     rsp, 8
    mov     rdi, [g_stream]
    call    cuStreamSynchronize
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; gpu_capture(edi = mode 0/1/2 (see gpu_enqueue), rsi = &CUgraphExec out)
; ----------------------------------------------------------------------------
gpu_capture:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    mov     r12, rsi
    mov     rdi, [g_stream]
    mov     esi, CAPTURE_RELAXED
    call    cuStreamBeginCapture_v2
    CK      60
    mov     edi, ebx
    call    gpu_enqueue
    mov     rdi, [g_stream]
    lea     rsi, [g_graph]
    call    cuStreamEndCapture
    CK      61
    mov     rdi, r12
    mov     rsi, [g_graph]
    xor     edx, edx
    call    cuGraphInstantiateWithFlags
    CK      62
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void gpu_forward(uint32 token_id, uint64 pos, int compute_logits)
; ----------------------------------------------------------------------------
gpu_forward:
    push    rbx
    push    rbp
    push    r12
    sub     rsp, 16                     ; 3 pushes + 16 + ret = 48 (aligned)
    lea     rbx, [rel g_ctx]
    mov     rbp, rdx                    ; compute_logits

    ; ring slot <- {tok, pos}; async copy to the device state buffer
    mov     rax, rsi
    and     eax, RING_SLOTS - 1
    mov     r12, [g_ring]
    lea     r12, [r12 + rax * 8]
    mov     [r12], edi
    mov     [r12 + 4], esi
    mov     rdi, [g_dstate]
    mov     rsi, r12
    mov     edx, 8
    mov     rcx, [g_stream]
    call    cuMemcpyHtoDAsync_v2
    CK      31

%ifdef NO_GRAPH
    mov     edi, ebp
    call    gpu_enqueue
%else
    mov     rdi, [g_gexec0]
    test    rbp, rbp
    jz      .launch
    mov     rdi, [g_gexec1]
.launch:
    mov     rsi, [g_stream]
    call    cuGraphLaunch
    CK      32
%endif

    test    rbp, rbp
    jz      .done
    mov     rdi, [g_stream]
    call    cuStreamSynchronize          ; argmax result is now in g_pin_am
    CK      33
    mov     dword [g_logits_dirty], 1
.done:
    add     rsp, 16
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; eax = gpu_prefill(rdi = u32 *tokens, rsi = n, rdx = pos0)
; Batched prefill (ternary path only): the n tokens go through the layers in
; batches of up to g_pb tokens, so every weight matrix is read once per batch
; instead of once per token; then the LM head runs for the last token only.
; Every kernel does the same arithmetic as the per-token path (see
; scripts/test_ptx.py "b_*" tests), so KV cache, logits and argmax end up
; bit-identical to n gpu_forward calls. Returns 0 without doing anything when
; the model is not ternary (caller falls back to per-token prefill), else 1.
; Requires pos0 + n <= max_seq.
; ----------------------------------------------------------------------------
gpu_prefill:
    xor     eax, eax
    cmp     dword [g_t2], 0
    je      .ret0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r12, rdi                    ; tokens
    mov     r13, rsi                    ; remaining
    mov     r14, rdx                    ; pos
.batch:
    test    r13, r13
    jz      .head
    mov     r15, [g_pb]
    cmp     r15, r13
    jbe     .bn_ok
    mov     r15, r13
.bn_ok:
    mov     [g_bn], r15
    ; pinned ring slots pos .. pos+bn-1 <- {tok, pos} (contiguous: pos < RING_SLOTS)
    mov     rdi, [g_ring]
    xor     ecx, ecx
.fill:
    cmp     rcx, r15
    jae     .filled
    mov     eax, [r12 + rcx * 4]
    lea     rdx, [r14 + rcx]
    mov     [rdi + rdx * 8], eax
    mov     [rdi + rdx * 8 + 4], edx
    inc     rcx
    jmp     .fill
.filled:
    lea     rsi, [rdi + r14 * 8]
    mov     rdi, [g_dbstate]
    lea     rdx, [r15 * 8]
    mov     rcx, [g_stream]
    call    cuMemcpyHtoDAsync_v2
    CK      70
    call    enq_prefill_batch
    lea     r12, [r12 + r15 * 4]
    add     r14, r15
    sub     r13, r15
    jmp     .batch

.head:
    ; x of the last token -> g_dx, then final norm + tied LM head + argmax
    mov     rax, [g_bn]
    dec     rax
    imul    rax, [rbx + CTX_DIM]
    shl     rax, 2
    mov     rsi, [g_dbx]
    add     rsi, rax
    mov     rdi, [g_dx]
    mov     rdx, [rbx + CTX_DIM]
    shl     rdx, 2
    mov     rcx, [g_stream]
    call    cuMemcpyDtoDAsync_v2
    CK      71
    KPM     0, [g_dx]
    mov     rax, [g_dnorm]
    add     rax, [g_off_fnorm]
    KP      1, rax
    KPM     2, [g_dxq]
    KPM     3, [g_dxs]
    KPM     4, [rbx + CTX_DIM]
    mov     eax, [rbx + CTX_RMS_EPS]
    KP      5, rax
    LAUNCH  K_RMSQ, 1, 256
    mov     rdi, [g_thead]
    mov     rsi, [g_dlogits]
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
    mov     rcx, [rbx + CTX_DIM]
    xor     r8d, r8d
    call    mv_t2q
    KPM     0, [g_dlogits]
    KPM     1, [rbx + CTX_VOCAB_SIZE]
    KPM     2, [g_dargmax]
    LAUNCH  K_ARGMAX, 1, 1024
    KPM     0, [g_dlogits]
    KPM     1, [rbx + CTX_VOCAB_SIZE]
    KPM     2, [g_dscfg]
    KPM     3, [g_dargmax]
    KPM     4, [g_dsp]
    KPM     5, [g_dsidx]
    LAUNCH  K_SAMPLE, 1, 1024           ; no-op unless gpu_sample_begin enabled sampling
    mov     rdi, [g_pin_am]
    mov     rsi, [g_dargmax]
    mov     edx, 4
    mov     rcx, [g_stream]
    call    cuMemcpyDtoHAsync_v2
    CK      72
    mov     rdi, [g_stream]
    call    cuStreamSynchronize
    CK      73
    mov     dword [g_logits_dirty], 1
    mov     eax, 1
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.ret0:
    ret

; ----------------------------------------------------------------------------
; enq_prefill_batch: all layers for the g_bn tokens whose {tok, pos} are in
; g_dbstate (token index = gridY of the per-token kernels).
; ----------------------------------------------------------------------------
enq_prefill_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     r15, [g_bn]
    mov     qword [g_in_batch], 1

    ; embedding rows -> bx
    KPM     0, [g_temb]
    T2STRIDE [rbx + CTX_DIM]
    KP      1, rax
    KPM     2, [g_dbstate]
    KPM     3, [rbx + CTX_DIM]
    KPM     4, [g_dbx]
    mov     rax, [rbx + CTX_DIM]
    add     eax, 255
    shr     eax, 8
    LAUNCHY K_EMBT2, eax, r15d, 256

    xor     r14d, r14d                  ; layer
.layer_lp:
    cmp     r14, [rbx + CTX_N_LAYERS]
    jae     .done
    mov     rax, r14
    imul    rax, [g_nstride]
    add     rax, [g_dnorm]
    mov     [g_nl_cur], rax
    mov     rax, r14
    imul    rax, [g_tl_stride]
    add     rax, [g_dt]
    mov     [g_tl_cur], rax
    mov     rax, r14
    imul    rax, [g_kvl]
    mov     rcx, [g_dkc]
    add     rcx, rax
    mov     [g_kc_l], rcx
    mov     rcx, [g_dvc]
    add     rcx, rax
    mov     [g_vc_l], rcx
%ifdef KV8
    mov     rax, r14
    imul    rax, [g_ksl]
    mov     rcx, [g_dks]
    add     rcx, rax
    mov     [g_ks_l], rcx
    mov     rcx, [g_dvs]
    add     rcx, rax
    mov     [g_vs_l], rcx
%endif

    ; bxq = quant(rmsnorm(bx, input_layernorm))
    KPM     0, [g_dbx]
    KPM     1, [g_nl_cur]
    KPM     2, [g_dbxq]
    KPM     3, [g_dbxs]
    KPM     4, [rbx + CTX_DIM]
    mov     eax, [rbx + CTX_RMS_EPS]
    KP      5, rax
%ifndef PROF_PF_NOSMALL
    LAUNCHY K_RMSQ, 1, r15d, 256
%endif

    ; bqkv = Wqkv . bxq
    mov     rdi, [g_tl_cur]
    mov     rsi, [g_dbqkv]
    mov     rdx, [g_mqkv]
    mov     rcx, [rbx + CTX_DIM]
    xor     r8d, r8d
    mov     r9, rdx
    call    mm_t2b

    ; QK-norm + RoPE + KV store for every token of the batch
    KPM     0, [g_dbqkv]
    mov     rax, [g_nl_cur]
    add     rax, [g_off_qn]
    KP      1, rax
    mov     rax, [g_nl_cur]
    add     rax, [g_off_kn]
    KP      2, rax
    KPM     3, [g_dcs]
    KPM     4, [g_dbstate]
    KPM     5, [rbx + CTX_N_HEADS]
    KPM     6, [rbx + CTX_N_KV_HEADS]
    KPM     7, [rbx + CTX_HEAD_DIM]
    mov     eax, [rbx + CTX_RMS_EPS]
    KP      8, rax
    KPM     9, [g_kc_l]
    KPM     10, [g_vc_l]
    KPM     11, [rbx + CTX_MAX_SEQ]
    mov     eax, [g_kv16]
    KP      12, rax
    mov     eax, [rbx + CTX_QK_NORM]
    KP      13, rax
    mov     rax, [rbx + CTX_N_HEADS]
    add     rax, [rbx + CTX_N_KV_HEADS]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     ecx, 1
    mov     ebp, ecx
%ifndef PROF_PF_NOSMALL
    LAUNCHY K_QKROPE, eax, r15d, ebp
%endif
%ifdef KV8
    call    enq_kvq8
%endif

    ; causal attention: token y attends to positions <= its own pos
%ifdef PROF_PF_NOATTN
    jmp     .attn_done                  ; (profiling builds only)
%endif
    cmp     qword [g_pf_tq], 0
    je      .attn_split
    ; flash attention over the batch. Tensor-core kernels write the output quantized
    ; (int8 + per-32 scales in bxq/bxs); the SIMT ones write f32 to g_dbg, then quant_q
    KPM     0, [g_dbqkv]
    KPM     1, [g_kc_l]
    KPM     2, [g_vc_l]
%ifdef NO_TC_ATTN
    KPM     3, [g_dbg]
%else
    KPM     3, [g_dbxq]
%endif
    KPM     4, [g_dbstate]
    KPM     5, [rbx + CTX_MAX_SEQ]
    KPM     6, [g_gqa]
    mov     eax, [g_scale]
    KP      7, rax
    KP      8, r15
    KPM     9, [rbx + CTX_N_HEADS]
    mov     rax, r15
    add     rax, [g_pf_tq]
    dec     rax
    xor     edx, edx
    div     qword [g_pf_tq]             ; query tiles
    mov     ecx, [rbx + CTX_N_KV_HEADS]
    mov     rdx, [g_dbxs]               ; (not KPM: it would clobber the grid size in rax)
%ifdef KV8
    mov     [kp + 12 * 8], rdx
    mov     rdx, [g_ks_l]
    mov     [kp + 10 * 8], rdx
    mov     rdx, [g_vs_l]
    mov     [kp + 11 * 8], rdx
%ifdef NO_TC_ATTN
    LAUNCHY K_APF8, eax, ecx, 128
%else
    LAUNCHY K_ATTNTCQ8, eax, ecx, 128
%endif
%elifdef NO_TC_ATTN
    LAUNCHY K_ATTNPF, eax, ecx, 128
%else
    mov     [kp + 10 * 8], rdx
    LAUNCHY K_ATTNTCQ, eax, ecx, 128
%endif
%ifdef NO_TC_ATTN
    KPM     0, [g_dbg]
    KPM     1, [g_dbxq]
    KPM     2, [g_dbxs]
    mov     rax, [rbx + CTX_Q_DIM]
    imul    rax, r15
    KP      3, rax
    add     eax, 255
    shr     eax, 8
%ifndef PROF_PF_NOSMALL
    LAUNCH  K_QUANTQ, eax, 256
%endif
%endif
    jmp     .attn_done
.attn_split:
%ifdef KV8
    mov     rdi, [g_dbqkv]
    mov     rsi, [g_dbpart]
    mov     rdx, [g_dbstate]
    call    set_dec8_params
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [g_cnch]
    LAUNCHY K_ADEC8, eax, r15d, 256
%else
    KPM     0, [g_dbqkv]
    KPM     1, [g_kc_l]
    KPM     2, [g_vc_l]
    KPM     3, [g_dbpart]
    KPM     4, [g_dbstate]
    KPM     5, [rbx + CTX_MAX_SEQ]
    KPM     6, [g_gqa]
    mov     eax, [g_scale]
    KP      7, rax
    KPM     8, [g_nch]
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [g_nch]
    cmp     dword [g_kv16], 0
    jne     .a16
    LAUNCHY K_ATTNG, eax, r15d, 128
    jmp     .a_done
.a16:
    LAUNCHY K_ATTNG16, eax, r15d, 128
.a_done:
%endif
    KPM     0, [g_dbpart]
    KPM     1, [g_dbxq]
    KPM     2, [g_dbxs]
    KPM     3, [g_dbstate]
    KPM     4, [g_cnch]
    KPM     5, [g_cshift]
    mov     rax, [rbx + CTX_N_HEADS]
    LAUNCHY K_ATTNCQ, eax, r15d, 128
.attn_done:

    ; bx += Wo . bxq
    mov     rdi, [g_tl_cur]
    add     rdi, [g_toff_o]
    mov     rsi, [g_dbx]
    mov     rdx, [rbx + CTX_DIM]
    mov     rcx, [rbx + CTX_Q_DIM]
    mov     r8d, 1
    mov     r9, rdx
    call    mm_t2b

    ; bxq = quant(rmsnorm(bx, post_attention_layernorm))
    KPM     0, [g_dbx]
    mov     rax, [g_nl_cur]
    add     rax, [g_off_post]
    KP      1, rax
    KPM     2, [g_dbxq]
    KPM     3, [g_dbxs]
    KPM     4, [rbx + CTX_DIM]
    mov     eax, [rbx + CTX_RMS_EPS]
    KP      5, rax
%ifndef PROF_PF_NOSMALL
    LAUNCHY K_RMSQ, 1, r15d, 256
%endif

    cmp     dword [g_mma3], 0
    je      .gu_split
    ; bxq2 = quant(silu(Wgate . bxq) * (Wup . bxq)) in one kernel (matmul_t2q_glu)
    mov     rax, [g_tl_cur]
    add     rax, [g_toff_gu]
    KP      0, rax
    KPM     1, [g_dbxq]
    KPM     2, [g_dbxs]
    KPM     3, [g_dbxq2]
    KPM     4, [rbx + CTX_HIDDEN_DIM]
    KPM     5, [rbx + CTX_DIM]
    T2STRIDE [rbx + CTX_DIM]
    KP      6, rax
    KP      7, 0
    KP      8, r15
    KPM     9, [rbx + CTX_HIDDEN_DIM]
    KPM     10, [g_dbxs2]
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shr     eax, 5                      ; 32 channels per block -> gridY
    mov     dword [g_gridy], eax
    lea     esi, [r15d + 127]
    shr     esi, 7                      ; 128 tokens per block
    mov     r8d, 256
    mov     rdi, [fn_handles + K_GLU * 8]
    call    gpu_launch
    mov     dword [g_gridy], 1
    mov     rax, [g_dbxq2]
    mov     [g_mm_xq], rax
    mov     rax, [g_dbxs2]
    mov     [g_mm_xs], rax
    jmp     .gu_done
.gu_split:
    ; gate and up as two matmuls into separate [pb][hidden] buffers
    mov     rdi, [g_tl_cur]
    add     rdi, [g_toff_gu]
    mov     rsi, [g_dbg]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    mov     rcx, [rbx + CTX_DIM]
    xor     r8d, r8d
    mov     r9, rdx
    call    mm_t2b
    T2STRIDE [rbx + CTX_DIM]
    imul    rax, [rbx + CTX_HIDDEN_DIM]
    mov     rdi, [g_tl_cur]
    add     rdi, [g_toff_gu]
    add     rdi, rax                    ; up rows follow the gate rows
    mov     rsi, [g_dbu]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    mov     rcx, [rbx + CTX_DIM]
    xor     r8d, r8d
    mov     r9, rdx
    call    mm_t2b

    ; bxq = quant(silu(gate) * up), flat over bn * hidden
    KPM     0, [g_dbg]
    KPM     1, [g_dbu]
    KPM     2, [g_dbxq]
    KPM     3, [g_dbxs]
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    imul    rax, r15
    KP      4, rax
    add     eax, 255
    shr     eax, 8
%ifndef PROF_PF_NOSMALL
    LAUNCH  K_SILUQ, eax, 256
%endif

.gu_done:
    ; bx += Wdown . bxq (bxq2 after the fused gate/up)
    mov     rdi, [g_tl_cur]
    add     rdi, [g_toff_down]
    mov     rsi, [g_dbx]
    mov     rdx, [rbx + CTX_DIM]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     r8d, 1
    mov     r9, rdx
    call    mm_t2b
    mov     rax, [g_dbxq]
    mov     [g_mm_xq], rax
    mov     rax, [g_dbxs]
    mov     [g_mm_xs], rax

    inc     r14
    jmp     .layer_lp
.done:
    mov     qword [g_in_batch], 0
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; mm_t2b(rdi = ternary W, rsi = out, rdx = M, rcx = K, r8 = accumulate, r9 = ldo)
; g_bn activation vectors from g_dbxq / g_dbxs
; ----------------------------------------------------------------------------
mm_t2b:
%ifdef PROF_PF_NOMM
    ret                                 ; (profiling builds only: prefill without matmuls)
%endif
    push    rbx
    mov     [kp + 0 * 8], rdi
    mov     rax, [g_mm_xq]              ; activations: bxq/bxs (bxq2/bxs2 for the down projection)
    mov     [kp + 1 * 8], rax
    mov     rax, [g_mm_xs]
    mov     [kp + 2 * 8], rax
    mov     [kp + 3 * 8], rsi
    mov     [kp + 4 * 8], rdx
    mov     [kp + 5 * 8], rcx
    mov     [kp + 7 * 8], r8
    mov     rax, [g_bn]
    mov     [kp + 8 * 8], rax
    mov     [kp + 9 * 8], r9
    T2STRIDE rcx
    mov     [kp + 6 * 8], rax           ; K/4 + K/16
    lea     ebx, [edx + 63]
    shr     ebx, 6                      ; row tiles (64 rows) -> gridY
    mov     ecx, 6                      ; matmul_t2q_mma: 64 tokens, 128 threads
    mov     r8d, 128
    mov     rdi, [fn_handles + K_MMT2Q * 8]
    cmp     dword [g_mma3], 0
    je      .mm_k
    mov     ecx, 7                      ; matmul_t2q_mma3: 128 tokens, 256 threads
    mov     r8d, 256
    mov     rdi, [fn_handles + K_MMA3 * 8]
.mm_k:
    mov     eax, 1
    shl     eax, cl
    dec     eax
    add     eax, [g_bn]
    shr     eax, cl                     ; token tiles -> gridX
    mov     dword [g_gridy], ebx
    mov     esi, eax
    call    gpu_launch
    mov     dword [g_gridy], 1
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void gpu_pipe_start(edi = tok, rsi = pos, rdx = limit)
; Start device-chained greedy decoding: the forward for `tok` at `pos` and every
; following position < limit will be computed without host round trips.
; ----------------------------------------------------------------------------
gpu_pipe_start:
    push    rbx
    inc     dword [g_pipe_epoch]
    and     dword [g_pipe_epoch], 0xFF
    mov     rax, [g_pin_start]
    mov     [rax], edi
    mov     [rax + 4], esi
    mov     ecx, [g_pipe_epoch]
    mov     [rax + 8], ecx
    mov     dword [rax + 12], 0
    mov     [g_pipe_next_pos], rsi      ; next result we will read
    mov     [g_pipe_launch_pos], rsi    ; next position to launch
    mov     [g_pipe_limit], rdx
    mov     dword [g_pipe_active], 1
    mov     rdi, [g_dstate]
    mov     rsi, rax
    mov     edx, 16
    mov     rcx, [g_stream]
    call    cuMemcpyHtoDAsync_v2
    CK      70
    mov     ebx, PIPE_AHEAD
.fill:
    call    pipe_launch_one
    dec     ebx
    jnz     .fill
    pop     rbx
    ret

; launch one more decode step (+ async copy of its ring slot) if below the limit
pipe_launch_one:
    push    rbx
    mov     rax, [g_pipe_launch_pos]
    cmp     rax, [g_pipe_limit]
    jae     .skip
    mov     ebx, eax
    and     ebx, PIPE_SLOTS - 1
    shl     ebx, 3                      ; slot byte offset
    inc     qword [g_pipe_launch_pos]
    mov     rdi, [g_gexec2]
    mov     rsi, [g_stream]
    call    cuGraphLaunch
    CK      71
    mov     rdi, [g_pipe_ring]
    add     rdi, rbx
    mov     rsi, [g_dpipe_ring]
    add     rsi, rbx
    mov     edx, 8
    mov     rcx, [g_stream]
    call    cuMemcpyDtoHAsync_v2
    CK      73
.skip:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 gpu_pipe_next(void) — next greedy token (spins on the mapped ring),
; then tops up the queue by one decode step.
; ----------------------------------------------------------------------------
gpu_pipe_next:
    push    rbx
    mov     rax, [g_pipe_next_pos]
    mov     ecx, eax
    and     ecx, PIPE_SLOTS - 1
    shl     ecx, 3
    add     rcx, [g_pipe_ring]          ; slot
    mov     edx, eax
    and     edx, 0xFFFFFF
    mov     eax, [g_pipe_epoch]
    shl     eax, 24
    or      edx, eax                    ; expected tag
.wait:
    mov     rax, [rcx]                  ; one 8-byte read: {tok, tag}
    mov     r8, rax
    shr     r8, 32
    cmp     r8d, edx
    je      .ready
    pause
    jmp     .wait
.ready:
    mov     ebx, eax                    ; token
    inc     qword [g_pipe_next_pos]
    call    pipe_launch_one
    mov     eax, ebx
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void gpu_pipe_end(void) — drain queued decode steps (if a pipeline ran)
; ----------------------------------------------------------------------------
gpu_pipe_end:
    cmp     dword [g_pipe_active], 0
    je      .ret
    sub     rsp, 8
    mov     dword [g_pipe_active], 0
    mov     rdi, [g_stream]
    call    cuStreamSynchronize
    CK      72
    add     rsp, 8
.ret:
    ret

; ----------------------------------------------------------------------------
; int gpu_sample_begin(xmm0 = temp, xmm1 = topp, rdi = rng state, esi = host) -> eax
; Per generation: enable GPU sampling when temp > 0, no host sampling is needed
; (penalty / logprobs / per-position logits) and 1 - topp > 1e-5 (otherwise the
; CPU path samples the full CDF). Uploads the config synchronously (the stream is
; idle between generations). Same float ops as sample_top_p: inv = 1/temp, 1-topp.
; ----------------------------------------------------------------------------
gpu_sample_begin:
    push    rbx
    mov     rbx, [g_pin_scfg]
    xor     eax, eax
    test    esi, esi
    jnz     .set
    vxorps  xmm2, xmm2, xmm2
    vucomiss xmm0, xmm2
    jbe     .set                        ; greedy
    vmovss  xmm3, [f_one]
    vsubss  xmm4, xmm3, xmm1            ; 1 - topp
    vucomiss xmm4, [f_tiny_g]
    jbe     .set                        ; full-CDF sampling stays on the CPU
    vdivss  xmm3, xmm3, xmm0            ; 1 / temp
    vmovss  [rbx], xmm3
    vmovss  [rbx + 4], xmm4
    mov     [rbx + 16], rdi
    mov     eax, 1
.set:
    mov     [rbx + 8], eax
    mov     [g_dev_sample], eax
    mov     rdi, [g_dscfg]
    mov     rsi, rbx
    mov     edx, 24
    call    cuMemcpyHtoD_v2
    CK      17
    mov     eax, [g_dev_sample]
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 gpu_argmax_result(void) — greedy token from the last logits pass
; ----------------------------------------------------------------------------
gpu_argmax_result:
    mov     rax, [g_pin_am]
    mov     eax, [rax]
    ret

; ----------------------------------------------------------------------------
; void gpu_fetch_logits(void) — copy logits to CTX_BUF_LOGITS if not yet done
; ----------------------------------------------------------------------------
gpu_fetch_logits:
    cmp     dword [g_logits_dirty], 0
    je      .ret
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_BUF_LOGITS]
    mov     rsi, [g_dlogits]
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
    shl     rdx, 2
    call    cuMemcpyDtoH_v2
    CK      30
    mov     dword [g_logits_dirty], 0
    pop     rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; gpu_enqueue(edi = mode): enqueue one full forward pass on g_stream.
;   mode 0: layers only (prefill)      1: + LM head, argmax -> pinned result
;   mode 2: + LM head, argmax -> advance (device-side greedy chaining)
; All per-token values come from the device state buffer, so this sequence can
; be captured once and replayed.
; ----------------------------------------------------------------------------
gpu_enqueue:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel g_ctx]
    mov     ebp, edi                    ; compute_logits

    ; Embedding row -> x
    cmp     dword [g_t2], 0
    je      .emb_q8
    KPM     0, [g_temb]
    T2STRIDE [rbx + CTX_DIM]
    KP      1, rax
    mov     r12d, K_EMBT2
    jmp     .emb_go
.emb_q8:
    KPM     0, [g_dw]
    KPM     1, [g_dstride]
    mov     r12d, K_EMBED
.emb_go:
    KPM     2, [g_dstate]
    KPM     3, [rbx + CTX_DIM]
    KPM     4, [g_dx]
    mov     rax, [rbx + CTX_DIM]
    add     eax, 255
    shr     eax, 8
    mov     esi, eax
    mov     r8d, 256
    mov     rdi, [fn_handles + r12 * 8]
    call    gpu_launch

    xor     r14d, r14d                  ; layer
.layer_lp:
    cmp     r14, [rbx + CTX_N_LAYERS]
    jae     .layers_done
    mov     rax, r14
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbx + CTX_LAYERS_PTR]
    add     rax, [g_delta]
    mov     [g_ql_cur], rax             ; Q8 layer base (Q8 path only)
    mov     rax, r14
    imul    rax, [g_nstride]
    add     rax, [g_dnorm]
    mov     [g_nl_cur], rax             ; norm vectors of this layer
    mov     rax, r14
    imul    rax, [g_tl_stride]
    add     rax, [g_dt]
    mov     [g_tl_cur], rax             ; ternary layer base (t2 path only)
    mov     rax, r14
    imul    rax, [g_kvl]
    mov     rcx, [g_dkc]
    add     rcx, rax
    mov     [g_kc_l], rcx
    mov     rcx, [g_dvc]
    add     rcx, rax
    mov     [g_vc_l], rcx
%ifdef KV8
    mov     rax, r14
    imul    rax, [g_ksl]
    mov     rcx, [g_dks]
    add     rcx, rax
    mov     [g_ks_l], rcx
    mov     rcx, [g_dvs]
    add     rcx, rax
    mov     [g_vs_l], rcx
%endif
    cmp     dword [g_t2], 0
    je      .lq8
    call    enq_layer_t2
    jmp     .lnext
.lq8:
    call    enq_layer_q8
.lnext:
    inc     r14
    jmp     .layer_lp

.layers_done:
    test    ebp, ebp
    jz      .done
    mov     rax, [g_dnorm]
    add     rax, [g_off_fnorm]
    mov     r13, rax                    ; final norm
    cmp     dword [g_t2], 0
    je      .head_q8

    ; final norm (quantized) + tied ternary LM head
    KPM     0, [g_dx]
    KP      1, r13
    KPM     2, [g_dxq]
    KPM     3, [g_dxs]
    KPM     4, [rbx + CTX_DIM]
    mov     eax, [rbx + CTX_RMS_EPS]
    KP      5, rax
    LAUNCH  K_RMSQ, 1, 256
    mov     rdi, [g_thead]
    mov     rsi, [g_dlogits]
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
%ifdef PROF_NOHEAD
    mov     edx, 64                     ; (profiling: LM head reduced to 64 rows)
%endif
    mov     rcx, [rbx + CTX_DIM]
    xor     r8d, r8d
    call    mv_t2q
    jmp     .argmax

.head_q8:
    KPM     0, [g_dx]
    KP      1, r13
    KPM     2, [g_dxb]
    KPM     3, [rbx + CTX_DIM]
    mov     eax, [rbx + CTX_RMS_EPS]
    KP      4, rax
    LAUNCH  K_RMSNORM, 1, 256
    mov     rdi, [g_dlmh]               ; LM head (= embedding table when tied)
    mov     rsi, [g_dxb]
    mov     rdx, [g_dlogits]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8, [rbx + CTX_DIM]
    xor     r9d, r9d
    call    mv_q8

.argmax:
    ; greedy token on the GPU, 4 bytes back to pinned memory
    KPM     0, [g_dlogits]
    KPM     1, [rbx + CTX_VOCAB_SIZE]
    KPM     2, [g_dargmax]
    LAUNCH  K_ARGMAX, 1, 1024
    KPM     0, [g_dlogits]
    KPM     1, [rbx + CTX_VOCAB_SIZE]
    KPM     2, [g_dscfg]
    KPM     3, [g_dargmax]
    KPM     4, [g_dsp]
    KPM     5, [g_dsidx]
    LAUNCH  K_SAMPLE, 1, 1024           ; no-op unless gpu_sample_begin enabled sampling
    cmp     ebp, 2
    je      .advance
    mov     rdi, [g_pin_am]
    mov     rsi, [g_dargmax]
    mov     edx, 4
    mov     rcx, [g_stream]
    call    cuMemcpyDtoHAsync_v2
    CK      34
    jmp     .done
.advance:
    KPM     0, [g_dstate]
    KPM     1, [g_dargmax]
    KPM     2, [g_dpipe_ring]
    KP      3, PIPE_SLOTS - 1
    LAUNCH  K_ADVANCE, 1, 32

.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Attention block shared by both paths: QK-norm + RoPE + KV store, then the
; GQA-grouped split-K partials. (combine is path specific)
; ----------------------------------------------------------------------------
enq_attention:
    push    rbx
    lea     rbx, [rel g_ctx]
    KPM     0, [g_dqkv]
    mov     rax, [g_nl_cur]
    add     rax, [g_off_qn]
    KP      1, rax
    mov     rax, [g_nl_cur]
    add     rax, [g_off_kn]
    KP      2, rax
    KPM     3, [g_dcs]
    KPM     4, [g_dstate]
    KPM     5, [rbx + CTX_N_HEADS]
    KPM     6, [rbx + CTX_N_KV_HEADS]
    KPM     7, [rbx + CTX_HEAD_DIM]
    mov     eax, [rbx + CTX_RMS_EPS]
    KP      8, rax
    KPM     9, [g_kc_l]
    KPM     10, [g_vc_l]
    KPM     11, [rbx + CTX_MAX_SEQ]
    mov     eax, [g_kv16]
    KP      12, rax
    mov     eax, [rbx + CTX_QK_NORM]
    KP      13, rax
    mov     rax, [rbx + CTX_N_HEADS]
    add     rax, [rbx + CTX_N_KV_HEADS]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     ecx, 1
    LAUNCH  K_QKROPE, eax, ecx

%ifdef KV8
    call    enq_kvq8                    ; (gridY = 1: the current token)
    mov     rdi, [g_dqkv]
    mov     rsi, [g_dpart]
    mov     rdx, [g_dstate]
    call    set_dec8_params
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [g_cnch]
    LAUNCH  K_ADEC8, eax, 256
    pop     rbx
    ret
%endif
    KPM     0, [g_dqkv]
    KPM     1, [g_kc_l]
    KPM     2, [g_vc_l]
    KPM     3, [g_dpart]
    KPM     4, [g_dstate]
    KPM     5, [rbx + CTX_MAX_SEQ]
    KPM     6, [g_gqa]
    mov     eax, [g_scale]
    KP      7, rax
    KPM     8, [g_nch]
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [g_nch]
    cmp     dword [g_kv16], 0
    jne     .a16
    LAUNCH  K_ATTNG, eax, 128
    pop     rbx
    ret
.a16:
    LAUNCH  K_ATTNG16, eax, 128
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; One layer, ternary weights x int8 activations (dp4a)
; ----------------------------------------------------------------------------
enq_layer_t2:
    push    rbx
    lea     rbx, [rel g_ctx]

    ; xq = quant(rmsnorm(x, input_layernorm))
    KPM     0, [g_dx]
    KPM     1, [g_nl_cur]
    KPM     2, [g_dxq]
    KPM     3, [g_dxs]
    KPM     4, [rbx + CTX_DIM]
    mov     eax, [rbx + CTX_RMS_EPS]
    KP      5, rax
    LAUNCH  K_RMSQ, 1, 256

    ; qkv = Wqkv . xq
    mov     rdi, [g_tl_cur]
    mov     rsi, [g_dqkv]
    mov     rdx, [g_mqkv]
    mov     rcx, [rbx + CTX_DIM]
    xor     r8d, r8d
    call    mv_t2q

%ifndef PROF_NOATTN                     ; (profiling builds only: wrong results)
    call    enq_attention

    ; xq = quant(attention output)
    KPM     0, [g_dpart]
    KPM     1, [g_dxq]
    KPM     2, [g_dxs]
    KPM     3, [g_dstate]
    KPM     4, [g_cnch]
    KPM     5, [g_cshift]
    mov     rax, [rbx + CTX_N_HEADS]
    LAUNCH  K_ATTNCQ, eax, 128
%endif

    ; x += Wo . xq
    mov     rdi, [g_tl_cur]
    add     rdi, [g_toff_o]
    mov     rsi, [g_dx]
    mov     rdx, [rbx + CTX_DIM]
    mov     rcx, [rbx + CTX_Q_DIM]
    mov     r8d, 1
    call    mv_t2q

    ; xq = quant(rmsnorm(x, post_attention_layernorm))
%ifndef PROF_NOSMALL
    KPM     0, [g_dx]
    mov     rax, [g_nl_cur]
    add     rax, [g_off_post]
    KP      1, rax
    KPM     2, [g_dxq]
    KPM     3, [g_dxs]
    KPM     4, [rbx + CTX_DIM]
    mov     eax, [rbx + CTX_RMS_EPS]
    KP      5, rax
    LAUNCH  K_RMSQ, 1, 256
%endif

    ; gate|up = Wgu . xq
    mov     rdi, [g_tl_cur]
    add     rdi, [g_toff_gu]
    mov     rsi, [g_dgu]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    add     rdx, rdx
    mov     rcx, [rbx + CTX_DIM]
    xor     r8d, r8d
    call    mv_t2q

    ; xq = quant(silu(gate) * up)
%ifndef PROF_NOSMALL
    KPM     0, [g_dgu]
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2
    add     rax, [g_dgu]
    KP      1, rax
    KPM     2, [g_dxq]
    KPM     3, [g_dxs]
    KPM     4, [rbx + CTX_HIDDEN_DIM]
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    add     eax, 255
    shr     eax, 8
    LAUNCH  K_SILUQ, eax, 256
%endif

    ; x += Wdown . xq
    mov     rdi, [g_tl_cur]
    add     rdi, [g_toff_down]
    mov     rsi, [g_dx]
    mov     rdx, [rbx + CTX_DIM]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    mov     r8d, 1
    call    mv_t2q
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; One layer, Q8_0 weights x FP32 activations (exact path)
; ----------------------------------------------------------------------------
enq_layer_q8:
    push    rbx
    lea     rbx, [rel g_ctx]

    KPM     0, [g_dx]
    KPM     1, [g_nl_cur]
    KPM     2, [g_dxb]
    KPM     3, [rbx + CTX_DIM]
    mov     eax, [rbx + CTX_RMS_EPS]
    KP      4, rax
    LAUNCH  K_RMSNORM, 1, 256

    mov     rdi, [g_ql_cur]
    add     rdi, [g_off_qkv]
    mov     rsi, [g_dxb]
    mov     rdx, [g_dqkv]
    mov     rcx, [g_mqkv]
    mov     r8, [rbx + CTX_DIM]
    xor     r9d, r9d
    call    mv_q8

    call    enq_attention

    KPM     0, [g_dpart]
    KPM     1, [g_datt]
    KPM     2, [g_dstate]
    KPM     3, [g_cnch]
    KPM     4, [g_cshift]
    mov     rax, [rbx + CTX_N_HEADS]
    LAUNCH  K_ATTNC, eax, 128

    mov     rdi, [g_ql_cur]
    add     rdi, [g_off_o]
    mov     rsi, [g_datt]
    mov     rdx, [g_dx]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_Q_DIM]
    mov     r9d, 1
    call    mv_q8

    KPM     0, [g_dx]
    mov     rax, [g_nl_cur]
    add     rax, [g_off_post]
    KP      1, rax
    KPM     2, [g_dxb]
    KPM     3, [rbx + CTX_DIM]
    mov     eax, [rbx + CTX_RMS_EPS]
    KP      4, rax
    LAUNCH  K_RMSNORM, 1, 256

    mov     rdi, [g_ql_cur]
    add     rdi, [g_off_gu]
    mov     rsi, [g_dxb]
    mov     rdx, [g_dgu]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx
    mov     r8, [rbx + CTX_DIM]
    xor     r9d, r9d
    call    mv_q8

    KPM     0, [g_dgu]
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2
    add     rax, [g_dgu]
    KP      1, rax
    KPM     2, [rbx + CTX_HIDDEN_DIM]
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    add     eax, 255
    shr     eax, 8
    LAUNCH  K_SILU, eax, 256

    mov     rdi, [g_ql_cur]
    add     rdi, [g_off_down]
    mov     rsi, [g_dgu]
    mov     rdx, [g_dx]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8, [rbx + CTX_HIDDEN_DIM]
    mov     r9d, 1
    call    mv_q8
    pop     rbx
    ret

%ifdef KV8
; ----------------------------------------------------------------------------
; enq_kvq8: int8-quantize the current layer's K / V rows written by qk_rope
; (token count = g_gridy of the caller's batch: 1 in decode, g_bn in prefill)
; ----------------------------------------------------------------------------
enq_kvq8:
    push    rbx
    lea     rbx, [rel g_ctx]
    cmp     qword [g_in_batch], 0
    jne     .batch
    KPM     0, [g_dqkv]
    KPM     5, [g_dstate]
    mov     r9d, 1
    jmp     .go
.batch:
    KPM     0, [g_dbqkv]
    KPM     5, [g_dbstate]
    mov     r9, [g_bn]
.go:
    KPM     1, [g_kc_l]
    KPM     2, [g_vc_l]
    KPM     3, [g_ks_l]
    KPM     4, [g_vs_l]
    KPM     6, [rbx + CTX_N_HEADS]
    KPM     7, [rbx + CTX_N_KV_HEADS]
    KPM     8, [rbx + CTX_MAX_SEQ]
    mov     rax, [rbx + CTX_N_KV_HEADS]
    add     eax, eax
    LAUNCHY K_KVQ8, eax, r9d, 128
    pop     rbx
    ret

; set_dec8_params(rdi = q/qkv, rsi = partials, rdx = state): attn_dec8 arguments
set_dec8_params:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     [kp + 0 * 8], rdi
    KPM     1, [g_kc_l]
    KPM     2, [g_vc_l]
    KPM     3, [g_ks_l]
    KPM     4, [g_vs_l]
    mov     [kp + 5 * 8], rsi
    mov     [kp + 6 * 8], rdx
    KPM     7, [rbx + CTX_MAX_SEQ]
    KPM     8, [g_gqa]
    mov     eax, [g_scale]
    KP      9, rax
    KPM     10, [g_cnch]
    pop     rbx
    ret
%endif

; ----------------------------------------------------------------------------
; mv_t2q(rdi = ternary W, rsi = out, rdx = M, rcx = K, r8 = accumulate)
; activations from g_dxq / g_dxs
; ----------------------------------------------------------------------------
mv_t2q:
    sub     rsp, 8
    mov     [kp + 0 * 8], rdi
    mov     rax, [g_dxq]
    mov     [kp + 1 * 8], rax
    mov     rax, [g_dxs]
    mov     [kp + 2 * 8], rax
    mov     [kp + 3 * 8], rsi
    mov     [kp + 4 * 8], rdx
    mov     [kp + 5 * 8], rcx
    mov     [kp + 7 * 8], r8
    T2STRIDE rcx
    mov     [kp + 6 * 8], rax           ; K/4 + K/16
    mov     eax, edx                    ; grid = ceil(M / rows per block) (geometry contract)
    add     eax, [g_mv_rows]
    dec     eax
    xor     edx, edx
    div     dword [g_mv_rows]
    LAUNCH  K_MVT2Q, eax, [g_mv_threads]
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; mv_q8(rdi = Q8 W, rsi = x, rdx = out, rcx = M, r8 = K, r9 = accumulate)
; ----------------------------------------------------------------------------
mv_q8:
    sub     rsp, 8
    mov     [kp + 0 * 8], rdi
    mov     [kp + 1 * 8], rsi
    mov     [kp + 2 * 8], rdx
    mov     [kp + 3 * 8], rcx
    mov     [kp + 4 * 8], r8
    mov     rax, r8
    shr     rax, 4
    add     rax, r8
    mov     [kp + 5 * 8], rax           ; K + K/16
    mov     [kp + 6 * 8], r9
    lea     eax, [ecx + 7]
    shr     eax, 3                      ; 8 rows per block
    LAUNCH  K_MATVEC, eax, 256
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; t2_repack(rdi = Q8 src, rsi = t2 dst, rdx = M, rcx = K)  (flag in g_dflag)
; ----------------------------------------------------------------------------
t2_repack:
    sub     rsp, 8
    mov     [kp + 0 * 8], rdi
    mov     [kp + 1 * 8], rsi
    mov     [kp + 2 * 8], rdx
    mov     [kp + 3 * 8], rcx
    mov     rax, rcx
    shr     rax, 4
    add     rax, rcx
    mov     [kp + 4 * 8], rax           ; Q8 stride K + K/16
    mov     rax, [g_dflag]
    mov     [kp + 5 * 8], rax
    imul    rdx, rcx
    shr     rdx, 5                      ; total 32-blocks
    lea     rax, [rdx + 255]
    shr     rax, 8
    LAUNCH  K_REPACK, eax, 256
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; gpu_try_ternary: repack every matrix to 2-bit; set g_t2 if all were ternary.
; ----------------------------------------------------------------------------
gpu_try_ternary:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rbx, [rel g_ctx]

    T2STRIDE [rbx + CTX_DIM]
    mov     r12, rax                    ; dim-K stride
    T2STRIDE [rbx + CTX_Q_DIM]
    mov     r13, rax                    ; q_dim-K stride
    T2STRIDE [rbx + CTX_HIDDEN_DIM]
    mov     r14, rax                    ; hidden-K stride

    ; per-layer ternary layout: qkv | o | gate,up | down (each 256B aligned)
    mov     rax, [g_mqkv]
    imul    rax, r12
    add     rax, 255
    and     rax, -256
    mov     [g_toff_o], rax
    mov     rcx, [rbx + CTX_DIM]
    imul    rcx, r13
    add     rax, rcx
    add     rax, 255
    and     rax, -256
    mov     [g_toff_gu], rax
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx
    imul    rcx, r12
    add     rax, rcx
    add     rax, 255
    and     rax, -256
    mov     [g_toff_down], rax
    mov     rcx, [rbx + CTX_DIM]
    imul    rcx, r14
    add     rax, rcx
    add     rax, 255
    and     rax, -256
    mov     [g_tl_stride], rax

    imul    rax, [rbx + CTX_N_LAYERS]
    mov     [g_temb_off], rax
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    imul    rcx, r12
    add     rax, rcx
    mov     rdx, [rbx + CTX_LM_HEAD_PTR]
    cmp     rdx, [rbx + CTX_EMB_PTR]
    je      .tot_ok
    add     rax, rcx                    ; + untied LM head
.tot_ok:
    mov     r15, rax                    ; total bytes

    lea     rdi, [g_dt]
    mov     rsi, r15
    call    cuMemAlloc_v2
    test    eax, eax
    jnz     .no_t2                      ; not enough VRAM: stay on Q8
    mov     rax, [g_dt]
    add     rax, [g_temb_off]
    mov     [g_temb], rax
    mov     [g_thead], rax
    mov     rdx, [rbx + CTX_LM_HEAD_PTR]
    cmp     rdx, [rbx + CTX_EMB_PTR]
    je      .head_set
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    imul    rcx, r12
    add     rax, rcx
    mov     [g_thead], rax              ; untied head right after the embedding
.head_set:

    lea     rdi, [g_dflag]
    mov     esi, 4
    call    cuMemAlloc_v2
    CK      50
    mov     rdi, [g_dflag]
    xor     esi, esi
    mov     edx, 1
    call    cuMemsetD32_v2
    CK      51

    xor     r14d, r14d                  ; layer
.rp_lp:
    cmp     r14, [rbx + CTX_N_LAYERS]
    jae     .rp_emb
    mov     r12, r14
    imul    r12, [rbx + CTX_LAYER_STRIDE]
    add     r12, [rbx + CTX_LAYERS_PTR]
    add     r12, [g_delta]              ; Q8 layer base (device)
    mov     r13, r14
    imul    r13, [g_tl_stride]
    add     r13, [g_dt]                 ; t2 layer base

    mov     rdi, r12
    add     rdi, [g_off_qkv]
    mov     rsi, r13
    mov     rdx, [g_mqkv]
    mov     rcx, [rbx + CTX_DIM]
    call    t2_repack
    mov     rdi, r12
    add     rdi, [g_off_o]
    mov     rsi, r13
    add     rsi, [g_toff_o]
    mov     rdx, [rbx + CTX_DIM]
    mov     rcx, [rbx + CTX_Q_DIM]
    call    t2_repack
    mov     rdi, r12
    add     rdi, [g_off_gu]
    mov     rsi, r13
    add     rsi, [g_toff_gu]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    add     rdx, rdx
    mov     rcx, [rbx + CTX_DIM]
    call    t2_repack
    mov     rdi, r12
    add     rdi, [g_off_down]
    mov     rsi, r13
    add     rsi, [g_toff_down]
    mov     rdx, [rbx + CTX_DIM]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    call    t2_repack
    inc     r14
    jmp     .rp_lp
.rp_emb:
    mov     rdi, [g_dw]
    mov     rsi, [g_temb]
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
    mov     rcx, [rbx + CTX_DIM]
    call    t2_repack
    mov     rax, [g_thead]
    cmp     rax, [g_temb]
    je      .rp_done
    mov     rdi, [g_dlmh]
    mov     rsi, [g_thead]
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
    mov     rcx, [rbx + CTX_DIM]
    call    t2_repack
.rp_done:

    ; read back the "not ternary" flag (stream sync, then blocking copy)
    mov     rdi, [g_stream]
    call    cuStreamSynchronize
    CK      53
    lea     rdi, [g_hflag]
    mov     rsi, [g_dflag]
    mov     edx, 4
    call    cuMemcpyDtoH_v2
    CK      52
    test    dword [g_hflag], 1              ; bit 1 (scales not 128-grouped) is used later
    jnz     .free_t2
    mov     dword [g_t2], 1
    mov     edi, 2
    lea     rsi, [msg_t2]
    call    write_cstr
    jmp     .ret
.free_t2:
    mov     rdi, [g_dt]
    call    cuMemFree_v2
.no_t2:
    mov     dword [g_t2], 0
    mov     qword [g_dt], 0
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; gpu_launch(rdi = CUfunction, esi = gridX, r8d = blockX) on g_stream, kp params
; ----------------------------------------------------------------------------
gpu_launch:
%ifdef PDL
    ; cuLaunchKernelEx with programmatic stream serialization: the kernel may be
    ; dispatched before the previous one finishes (it waits in griddepcontrol.wait)
    sub     rsp, 136                    ; CUlaunchConfig (56 B) + one CUlaunchAttribute (72 B)
    mov     [rsp + 0], esi              ; gridDimX
    mov     eax, [g_gridy]
    mov     [rsp + 4], eax              ; gridDimY
    mov     dword [rsp + 8], 1          ; gridDimZ
    mov     [rsp + 12], r8d             ; blockDimX
    mov     dword [rsp + 16], 1
    mov     dword [rsp + 20], 1
    mov     dword [rsp + 24], 0         ; sharedMemBytes
    mov     dword [rsp + 28], 0
    mov     rax, [g_stream]
    mov     [rsp + 32], rax             ; hStream
    lea     rax, [rsp + 56]
    mov     [rsp + 40], rax             ; attrs
    mov     qword [rsp + 48], 1         ; numAttrs
    mov     qword [rsp + 56], 6         ; CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    mov     qword [rsp + 64], 1         ; value.programmaticStreamSerializationAllowed = 1
    xor     eax, eax
    mov     [rsp + 72], rax
    mov     [rsp + 80], rax
    mov     [rsp + 88], rax
    mov     [rsp + 96], rax
    mov     [rsp + 104], rax
    mov     [rsp + 112], rax
    mov     [rsp + 120], rax
    mov     rsi, rdi                    ; f
    lea     rdi, [rsp]                  ; &config
    lea     rdx, [kp_ptrs]
    xor     ecx, ecx
    call    cuLaunchKernelEx
    CK      40
    add     rsp, 136
    ret
%endif
    sub     rsp, 56                     ; 5 stack args, keeps 16B alignment
    mov     edx, [g_gridy]              ; gridY (1 except in batched prefill)
    mov     ecx, 1                      ; gridZ
    mov     r9d, 1                      ; blockY
    mov     qword [rsp], 1              ; blockZ
    mov     qword [rsp + 8], 0          ; sharedMemBytes
    mov     rax, [g_stream]
    mov     [rsp + 16], rax             ; hStream
    lea     rax, [kp_ptrs]
    mov     [rsp + 24], rax             ; kernelParams
    mov     qword [rsp + 32], 0         ; extra
    call    cuLaunchKernel
    CK      40
    add     rsp, 56
    ret

; ----------------------------------------------------------------------------
; gpu_die: eax = CUresult, ecx = step id. Prints and exits(1).
; ----------------------------------------------------------------------------
gpu_die:
    and     rsp, -16
    mov     r12d, eax
    mov     r13d, ecx
    ; rc -1: the model / context does not fit the GPU build (steps 90..93)
    cmp     r12d, -1
    jne     .cuda
    lea     rsi, [msg_shape90]
    cmp     r13d, 90
    je      .shape
    lea     rsi, [msg_shape91]
    cmp     r13d, 91
    je      .shape
    lea     rsi, [msg_shape92]
    cmp     r13d, 92
    je      .shape
    lea     rsi, [msg_shape93]
    cmp     r13d, 93
    jne     .cuda
.shape:
    mov     edi, 2
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.cuda:
    cmp     r12d, 2                     ; CUDA_ERROR_OUT_OF_MEMORY
    jne     .generic
    mov     edi, 2
    lea     rsi, [msg_oom]
    call    write_cstr
.generic:
    mov     edi, 2
    lea     rsi, [msg_err]
    call    write_cstr
    mov     edi, 2
    movsxd  rsi, r12d
    call    write_u64
    mov     edi, 2
    lea     rsi, [msg_step]
    call    write_cstr
    mov     edi, 2
    mov     esi, r13d
    call    write_u64
    mov     edi, 2
    lea     rsi, [msg_nl]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

section .data
g_mv_rows:      dd 32                   ; matvec_t2q launch geometry (see the geometry contract)
g_mv_threads:   dd 256
align 4
g_gridy:    dd 1
g_mma3:     dd 0                        ; prefill matmuls use matmul_t2q_mma3

section .rodata
s_mv_geom:  db "matvec_t2q_geom", 0
align 4
f_one:      dd 1.0
f_tiny_g:   dd 1.0e-5                   ; = shared/math.asm f_tiny (top-p cutoff for the full CDF)
msg_err:    db "[asm-llm-gpu] CUDA error ", 0
msg_shape90: db "[asm-llm-gpu] unsupported model: the GPU build needs an .asmbin v2 (fp16 scales)", 10, 0
msg_shape91: db "[asm-llm-gpu] unsupported model: the GPU build needs head_dim 128 (use build/asm-llm on the CPU)", 10, 0
msg_shape92: db "[asm-llm-gpu] unsupported model: the GPU build needs dim, q_dim and hidden_dim multiples of 512 (use build/asm-llm)", 10, 0
msg_shape93: db "[asm-llm-gpu] context too long: the GPU build supports -c <= 32768", 10, 0
msg_oom:    db "[asm-llm-gpu] out of GPU memory: lower -c (the KV cache is 4 B x 2 x layers x kv_dim per token; 2 B with make gpu-kv16)", 10, 0
msg_step:   db " at step ", 0
msg_nl:     db 10, 0
msg_t2:     db "[asm-llm-gpu] ternary weights detected: using 2-bit kernels", 10, 0
s_embed:    db "embed", 0
s_rmsnorm:  db "rmsnorm", 0
s_matvec:   db "matvec_q8", 0
s_qkrope:   db "qk_rope", 0
s_attng:    db "attn_part_g", 0
s_attnc:    db "attn_combine", 0
s_silu:     db "silu_mul", 0
s_repack:   db "q8_to_t2", 0
s_mvt2q:    db "matvec_t2q", 0
s_rmsq:     db "rmsnorm_q", 0
s_siluq:    db "silu_q", 0
s_attncq:   db "attn_combine_q", 0
s_attng16:  db "attn_part_g16", 0
s_advance:  db "advance", 0
s_embt2:    db "embed_t2", 0
s_argmax:   db "argmax", 0
s_mmt2q:    db "matmul_t2q_mma", 0     ; int8 tensor cores (matmul_t2q = dp4a reference)
s_attnpf:   db "attn_prefill", 0
s_quantq:   db "quant_q", 0
s_kvq8:     db "kv_quant8", 0
s_adec8:    db "attn_dec8", 0
s_apf8:     db "attn_prefill8", 0
s_mma3:     db "matmul_t2q_mma3", 0
s_attntcq:  db "attn_prefill_tcq", 0
s_attntcq8: db "attn_prefill_tcq8", 0
s_glu:      db "matmul_t2q_glu", 0
s_sample:   db "sample_tp", 0
align 8
fn_names:   dq s_embed, s_rmsnorm, s_matvec, s_qkrope, s_attng, s_attnc, s_silu
            dq s_repack, s_mvt2q, s_embt2, s_argmax, s_rmsq, s_siluq, s_attncq, s_attng16, s_advance
            dq s_mmt2q, s_attnpf, s_quantq, s_kvq8, s_adec8, s_apf8
            dq s_mma3
            dq s_attntcq, s_attntcq8, s_glu
            dq s_sample
%ifdef PDL
ptx_src:    incbin "kernels_pdl.ptx"            ; scripts/pdl_ptx.py (sm_90+, griddepcontrol)
%else
ptx_src:    incbin "kernels.ptx"
            incbin "kernels_t2.ptx.inc"
%endif
            db 0

section .bss
alignb 8
g_dev:      resd 2
g_cuctx:    resq 1
g_mod:      resq 1
g_geom_ptr:   resq 1
g_geom_bytes: resq 1
g_geom_tmp:   resd 2
g_stream:   resq 1
g_graph:    resq 1
g_gexec0:   resq 1
g_gexec1:   resq 1
g_gexec2:   resq 1
g_pipe_ring: resq 1
g_dpipe_ring: resq 1
g_pin_start: resq 1
g_pipe_next_pos: resq 1
g_pipe_launch_pos: resq 1
g_pipe_limit: resq 1
g_pipe_epoch: resd 1
g_pipe_active: resd 1
g_ring:     resq 1
g_pin_am:   resq 1
g_dargmax:  resq 1
g_logits_dirty: resd 2
fn_handles: resq N_KERNELS
g_dscfg:    resq 1
g_dsp:      resq 1
g_dsidx:    resq 1
g_pin_scfg: resq 1
g_dev_sample: resd 2
kp:         resq N_KPARAMS
kp_ptrs:    resq N_KPARAMS

g_dstride:  resq 1
g_qstride:  resq 1
g_hstride:  resq 1
g_mqkv:     resq 1
g_gqa:      resq 1
g_scale:    resq 1
g_nch:      resq 1
g_off_qn:   resq 1
g_off_kn:   resq 1
g_off_post: resq 1
g_norm_bytes: resq 1
g_off_qkv:  resq 1
g_off_o:    resq 1
g_off_gu:   resq 1
g_off_down: resq 1

g_wsize:    resq 1
g_dw:       resq 1
g_delta:    resq 1
g_dnorm:    resq 1
g_nstride:  resq 1
g_off_fnorm: resq 1
g_dx:       resq 1
g_dxb:      resq 1
g_dqkv:     resq 1
g_datt:     resq 1
g_dgu:      resq 1
g_dlogits:  resq 1
g_dpart:    resq 1
g_dstate:   resq 1
g_dxq:      resq 1
g_dxs:      resq 1
g_nl_cur:   resq 1
g_ql_cur:   resq 1
g_dcs:      resq 1
g_dkc:      resq 1
g_dvc:      resq 1
g_kvl:      resq 1
g_kc_l:     resq 1
g_vc_l:     resq 1

g_t2:       resd 2
g_kv16:     resd 2
g_hflag:    resd 2
g_dflag:    resq 1
g_dt:       resq 1
g_temb:     resq 1
g_temb_off: resq 1
g_tl_stride: resq 1
g_tl_cur:   resq 1
g_toff_o:   resq 1
g_toff_gu:  resq 1
g_toff_down: resq 1
g_thead:    resq 1                      ; ternary LM head (= g_temb when tied)
g_dlmh:     resq 1                      ; Q8 LM head on the device (= g_dw when tied)
g_pb:       resq 1                      ; prefill batch capacity (tokens)
g_bn:       resq 1                      ; tokens in the current prefill batch
g_dbx:      resq 1                      ; [pb][dim] residual stream
g_dbqkv:    resq 1                      ; [pb][q|k|v]
g_dbg:      resq 1                      ; [pb][hidden] gate
g_dbu:      resq 1                      ; [pb][hidden] up
g_dbxq:     resq 1                      ; [pb][K] int8 activations
g_dbxs:     resq 1                      ; [pb][K/32] scales
g_dbxq2:    resq 1                      ; [pb][hidden] int8 (fused gate/up output)
g_dbxs2:    resq 1
g_mm_xq:    resq 1                      ; mm_t2b activation inputs
g_mm_xs:    resq 1
g_dbpart:   resq 1                      ; [pb][nh][nch] attention partials
g_dbstate:  resq 1                      ; [pb] {tok, pos}
g_pf_tq:    resq 1                      ; attn_prefill tokens per block (32/gqa), 0 = unused
g_cnch:     resq 1                      ; decode attention chunks (partials per head)
g_cshift:   resq 1                      ; log2 of the chunk length (6, or 8 with KV8)
g_in_batch: resq 1                      ; enq_prefill_batch is enqueuing
g_dks:      resq 1                      ; KV8: per-row K scales [layer][kvh][max_seq]
g_dvs:      resq 1
g_ksl:      resq 1
g_ks_l:     resq 1
g_vs_l:     resq 1
g_kv_stage: resq 1                      ; pinned staging buffer of gpu_kv_desc (snapshots)
g_kv_stage_sz: resq 1
