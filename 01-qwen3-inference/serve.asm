; ============================================================================
; serve.asm — `--serve`: a persistent engine speaking a line protocol on
; stdin/stdout, for scripts/server.py (OpenAI-compatible HTTP front end).
;
; The model stays loaded; consecutive requests reuse the KV cache of their
; common token prefix (only the new suffix is prefilled).
;
; Engine -> client (stdout):
;   READY <max_seq> <vocab>
;   P <n_cached> <n_prompt>                      prefix-cache hit, before generation
;   T <id>                                       one per generated token
;   T <id> <lp> <k> <id_1> <lp_1> ... <id_k> <lp_k>   with logprobs (lp in 1e-6 nats)
;   E <reason> <n_gen> <prefill_us> <decode_us>  reason: eos | length | stop | ctx
;   X <message>                                  request rejected (engine keeps running)
; Client -> engine (stdin), one request:
;   G <max_tokens> <temp_milli> <top_p_milli> <seed> <rep_penalty_milli> <lp> <n_stop> <n_prompt>
;   <n_stop lines: stop string as hex bytes (<= 64 bytes each, <= 8 strings)>
;   <n_prompt comma-separated token ids>
;   lp: 0 = no logprobs, 1 + k = logprob of the chosen token plus the top k (k <= 20)
;   <constrained> (optional 9th field, 0/1): before every token the engine prints
;     C <n> <id_1> <logit_1> ... <id_n> <logit_n>   (top 64 by penalized logit, logits in 1e-6)
;   and reads back "S <id>": the token to emit (the client enforces a grammar).
; Other commands: R (drop the KV prefix cache), Q (quit),
;   SAVE <path>   write a snapshot of the conversation state (cached ids + their KV rows)
;     -> SAVED <n_pos> <file_bytes> <us>
;   LOAD <path>   restore one (same model and KV format; any -c >= n_pos); the next G reuses
;     the restored prefix exactly as if it had just been computed
;     -> LOADED <n_pos> <file_bytes> <us>
;   (path = rest of the line; errors -> X <message>. A LOAD rejected on its header leaves
;   the engine as it was; one failing in the payload (short read, checksum) drops the
;   prefix cache, as R. File format: see "KV-cache snapshots" below.)
;
; Generation itself is run_tokens (main.asm) with hooks: serve_emit replaces
; the text output, serve_pick replaces token selection when a repetition
; penalty or logprobs need the host logits.
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx
extern run_tokens
extern g_chat_pos
extern opt_max_tok
extern opt_temp
extern opt_topp
extern opt_rng
extern g_serve
extern g_host_sample
extern g_stop_reason
extern g_n_gen
extern tm_prefill_start
extern tm_prefill_end
extern tm_decode_start
extern tm_decode_end
extern sys_write_all
extern sys_mmap_anon
extern sys_exit_group
extern argmax_f32
extern sample_top_p
extern softmax_avx2
extern log_f64
extern sys_openat_ro
extern sys_openat_wr
extern sys_close
extern sys_fstat
extern sys_clock_ns
%ifdef GPU
extern gpu_fetch_logits
extern gpu_kv_desc
extern gpu_kv_copy
extern gpu_kv_sync
%endif

global serve_main
global serve_emit
global serve_pick

%define RD_BUF      65536
%define LINE_MAX    (1 << 20)           ; request lines (token CSV) up to 1 MB
%define MAX_STOPS   8
%define STOP_MAX    64
%define WIN_MAX     128
%define MAX_TOPLP   20
%define TOPK        64                  ; candidates sent in constrained mode

section .text

; ----------------------------------------------------------------------------
; serve_main(): never returns (exits on Q / EOF)
; ----------------------------------------------------------------------------
serve_main:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbp, [rel g_ctx]
    mov     dword [rel g_serve], 1

    ; buffers: request line, prompt ids, cached ids, seen list (+bitmap)
    mov     rdi, LINE_MAX
    call    sys_mmap_anon
    mov     [rel s_line], rax
    mov     rdi, [rbp + CTX_MAX_SEQ]
    shl     rdi, 2
    add     rdi, 4096
    call    sys_mmap_anon
    mov     [rel s_req], rax
    mov     rdi, [rbp + CTX_MAX_SEQ]
    shl     rdi, 2
    add     rdi, 4096
    call    sys_mmap_anon
    mov     [rel s_cache], rax
    mov     rdi, [rbp + CTX_MAX_SEQ]
    add     rdi, MAX_GEN_TOKENS
    shl     rdi, 2
    call    sys_mmap_anon
    mov     [rel s_seen], rax
    mov     rdi, [rbp + CTX_VOCAB_SIZE]
    shr     rdi, 3
    add     rdi, 64
    call    sys_mmap_anon
    mov     [rel s_bitmap], rax
    mov     qword [rel s_cache_len], 0

    ; READY <max_seq> <vocab>
    lea     rdi, [rel s_out]
    lea     rsi, [rel str_ready]
    call    put_str
    mov     rsi, [rbp + CTX_MAX_SEQ]
    call    put_u64
    mov     byte [rdi], ' '
    inc     rdi
    mov     rsi, [rbp + CTX_VOCAB_SIZE]
    call    put_u64
    call    out_line

.req_lp:
    call    read_line                   ; rax = len or -1
    test    rax, rax
    js      .quit
    mov     rsi, [rel s_line]
    movzx   eax, byte [rsi]
    cmp     al, 'Q'
    je      .quit
    cmp     al, 'R'
    je      .reset
    cmp     al, 'G'
    je      .gen
    test    al, al
    jz      .req_lp                     ; empty line
    mov     eax, [rsi]
    lea     rdi, [rsi + 4]              ; path = rest of the line after one space
    cmp     byte [rdi], 0
    je      .snap_cmd                   ; (no path: rejected by snap_save / snap_load)
    cmp     byte [rdi], ' '
    jne     .unknown
    inc     rdi
.snap_cmd:
    cmp     eax, 'SAVE'
    jne     .not_save
    call    snap_save
    jmp     .req_lp
.not_save:
    cmp     eax, 'LOAD'
    jne     .unknown
    call    snap_load
    jmp     .req_lp
.unknown:
    lea     rsi, [rel err_cmd]
    call    out_error
    jmp     .req_lp
.reset:
    mov     qword [rel s_cache_len], 0
    jmp     .req_lp

.gen:
    ; --- header fields
    mov     rdi, [rel s_line]
    inc     rdi
    lea     rsi, [rel s_fields]
    mov     qword [rel s_fields + 8*8], 0   ; constrained (optional)
    mov     edx, 9
    call    parse_fields                ; rax = number of fields
    cmp     rax, 8
    jb      .bad_hdr
    mov     rax, [rel s_fields + 0*8]   ; max_tokens
    cmp     rax, MAX_GEN_TOKENS
    jbe     .mt_ok
    mov     eax, MAX_GEN_TOKENS
.mt_ok:
    mov     [rel opt_max_tok], rax
    vcvtsi2ss xmm0, xmm0, qword [rel s_fields + 1*8]
    vdivss  xmm0, xmm0, [rel f_1000]
    vmovss  [rel opt_temp], xmm0
    vcvtsi2ss xmm0, xmm0, qword [rel s_fields + 2*8]
    vdivss  xmm0, xmm0, [rel f_1000]
    vmovss  [rel opt_topp], xmm0
    mov     rax, [rel s_fields + 3*8]
    test    rax, rax
    jnz     .seed_ok
    mov     eax, 1                      ; xorshift state must be non-zero
.seed_ok:
    mov     [rel opt_rng], rax
    vcvtsi2ss xmm0, xmm0, qword [rel s_fields + 4*8]
    vdivss  xmm0, xmm0, [rel f_1000]
    vmovss  [rel s_penalty], xmm0
    mov     rax, [rel s_fields + 5*8]
    cmp     rax, MAX_TOPLP + 1
    ja      .bad_hdr
    mov     [rel s_lp_mode], rax
    mov     rax, [rel s_fields + 6*8]
    cmp     rax, MAX_STOPS
    ja      .bad_hdr
    mov     [rel s_nstop], rax
    mov     r12, [rel s_fields + 7*8]   ; n_prompt
    ; host-side selection needed for a penalty != 1 or logprobs
    xor     eax, eax
    cmp     qword [rel s_fields + 4*8], 1000
    setne   al
    cmp     qword [rel s_lp_mode], 0
    setne   cl
    or      al, cl
    mov     rdx, [rel s_fields + 8*8]
    cmp     rdx, 1
    ja      .bad_hdr
    mov     [rel s_constrained], rdx
    or      eax, edx
    mov     [rel g_host_sample], eax

    ; --- stop strings (hex)
    xor     ebx, ebx
.stop_lp:
    cmp     rbx, [rel s_nstop]
    jae     .stops_done
    call    read_line
    test    rax, rax
    js      .quit
    mov     rdi, [rel s_line]
    mov     rsi, rbx
    shl     rsi, 6                      ; * STOP_MAX
    lea     rcx, [rel s_stops]
    add     rsi, rcx
    call    hex_decode                  ; rax = bytes or -1
    test    rax, rax
    jle     .bad_stop
    lea     rcx, [rel s_stop_len]
    mov     [rcx + rbx*8], rax
    inc     rbx
    jmp     .stop_lp
.stops_done:

    ; --- prompt ids
    call    read_line
    test    rax, rax
    js      .quit
    mov     rdi, [rel s_line]
    mov     rsi, [rel s_req]
    mov     rdx, [rbp + CTX_MAX_SEQ]
    call    parse_ids                   ; rax = count, -1 on a bad / out-of-vocab id
    test    rax, rax
    js      .bad_ids
    cmp     rax, r12
    jne     .bad_count
    test    r12, r12
    jz      .bad_count
    cmp     r12, [rbp + CTX_MAX_SEQ]
    jae     .too_long

    ; --- longest common prefix with the cached sequence (keep >= 1 token to prefill)
    mov     rsi, [rel s_req]
    mov     rdi, [rel s_cache]
    mov     rcx, [rel s_cache_len]
    xor     r13d, r13d
.lcp_lp:
    cmp     r13, rcx
    jae     .lcp_done
    cmp     r13, r12
    jae     .lcp_done
    mov     eax, [rsi + r13*4]
    cmp     eax, [rdi + r13*4]
    jne     .lcp_done
    inc     r13
    jmp     .lcp_lp
.lcp_done:
    cmp     r13, r12
    jb      .lcp_ok
    lea     r13, [r12 - 1]
.lcp_ok:
    mov     r14, r12
    sub     r14, r13                    ; tokens to prefill
    cmp     r14, MAX_PROMPT_TOKENS
    ja      .too_long
    ; copy the suffix into the prompt buffer, start at pos = lcp
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, [rel s_req]
    lea     rsi, [rsi + r13*4]
    mov     rcx, r14
    rep     movsd
    mov     [rel g_chat_pos], r13

    ; P <n_cached> <n_prompt>
    lea     rdi, [rel s_out]
    mov     word [rdi], 'P '
    add     rdi, 2
    mov     rsi, r13
    call    put_u64
    mov     byte [rdi], ' '
    inc     rdi
    mov     rsi, r12
    call    put_u64
    call    out_line

    ; seen-token set := prompt ids (repetition penalty, HF semantics)
    call    seen_clear
    xor     ebx, ebx
.seen_lp:
    cmp     rbx, r12
    jae     .seen_done
    mov     rax, [rel s_req]
    mov     edi, [rax + rbx*4]
    call    seen_add
    inc     rbx
    jmp     .seen_lp
.seen_done:
    mov     qword [rel s_win_len], 0
    mov     dword [rel g_stop_reason], STOP_LENGTH

    mov     rdi, r14
    call    run_tokens

    ; --- cache := prompt ids + generated ids, valid up to g_chat_pos
    mov     rdi, [rel s_cache]
    mov     rsi, [rel s_req]
    mov     rcx, r12
    rep     movsd
    mov     rax, [rel g_chat_pos]
    mov     rcx, rax
    sub     rcx, r12                    ; generated tokens with KV (may be <= 0)
    jle     .cache_set
    mov     rsi, [rbp + CTX_BUF_GEN]
    rep     movsd
.cache_set:
    cmp     rax, r12
    jae     .cache_len_ok
    mov     rax, r12                    ; (never fewer than the prompt)
.cache_len_ok:
    mov     [rel s_cache_len], rax

    ; E <reason> <n_gen> <prefill_us> <decode_us>
    lea     rdi, [rel s_out]
    mov     word [rdi], 'E '
    add     rdi, 2
    mov     eax, [rel g_stop_reason]
    lea     rcx, [rel reason_tab]
    mov     rsi, [rcx + rax*8]
    call    put_str
    mov     byte [rdi], ' '
    inc     rdi
    mov     rsi, [rel g_n_gen]
    call    put_u64
    mov     byte [rdi], ' '
    inc     rdi
    mov     rax, [rel tm_prefill_end]
    sub     rax, [rel tm_prefill_start]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rsi, rax
    call    put_u64
    mov     byte [rdi], ' '
    inc     rdi
    mov     rax, [rel tm_decode_end]
    sub     rax, [rel tm_decode_start]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rsi, rax
    call    put_u64
    call    out_line
    jmp     .req_lp

.bad_hdr:
    lea     rsi, [rel err_hdr]
    jmp     .reject
.bad_stop:
    lea     rsi, [rel err_stop]
    jmp     .reject
.bad_ids:
    lea     rsi, [rel err_ids]
    jmp     .reject
.bad_count:
    lea     rsi, [rel err_count]
    jmp     .reject
.too_long:
    lea     rsi, [rel err_long]
.reject:
    call    out_error
    jmp     .req_lp

.quit:
    xor     edi, edi
    call    sys_exit_group

; ----------------------------------------------------------------------------
; eax = serve_emit(edi = token id): print the T line, extend the stop window.
; Returns 1 when a stop string has just been completed.
; ----------------------------------------------------------------------------
serve_emit:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    call    seen_add

    lea     rdi, [rel s_out]
    mov     word [rdi], 'T '
    add     rdi, 2
    mov     esi, r12d
    call    put_u64
    cmp     qword [rel s_lp_mode], 0
    je      .line
    mov     byte [rdi], ' '
    inc     rdi
    mov     rsi, [rel s_lp_chosen]
    call    put_i64
    mov     byte [rdi], ' '
    inc     rdi
    mov     rsi, [rel s_lp_mode]
    dec     rsi
    call    put_u64
    xor     ebx, ebx
.alt_lp:
    mov     rax, [rel s_lp_mode]
    dec     rax
    cmp     rbx, rax
    jae     .line
    mov     byte [rdi], ' '
    inc     rdi
    lea     rax, [rel s_lp_ids]
    mov     esi, [rax + rbx*4]
    call    put_u64
    mov     byte [rdi], ' '
    inc     rdi
    lea     rax, [rel s_lp_vals]
    mov     rsi, [rax + rbx*8]
    call    put_i64
    inc     rbx
    jmp     .alt_lp
.line:
    call    out_line

    ; append the token's bytes to the stop window, test every stop string
    xor     r15d, r15d                  ; matched
    cmp     qword [rel s_nstop], 0
    je      .ret
    lea     rax, [rel g_ctx]
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     r13d, [rcx + r12*4]         ; start
    mov     r14d, [rcx + r12*4 + 4]     ; end
    mov     rbx, [rax + CTX_TOK_BYTES_PTR]
.byte_lp:
    cmp     r13, r14
    jae     .ret
    movzx   eax, byte [rbx + r13]
    inc     r13
    mov     rcx, [rel s_win_len]
    cmp     rcx, WIN_MAX
    jb      .win_room
    ; keep the last STOP_MAX - 1 bytes
    lea     rsi, [rel s_win + WIN_MAX - STOP_MAX + 1]
    lea     rdi, [rel s_win]
    mov     ecx, STOP_MAX - 1
    rep     movsb
    mov     ecx, STOP_MAX - 1
.win_room:
    lea     rdx, [rel s_win]
    mov     [rdx + rcx], al
    inc     rcx
    mov     [rel s_win_len], rcx
    ; does the window end with stop k?
    xor     r8d, r8d
.stop_k:
    cmp     r8, [rel s_nstop]
    jae     .byte_lp
    lea     rax, [rel s_stop_len]
    mov     r9, [rax + r8*8]            ; L
    cmp     r9, rcx
    ja      .stop_next
    lea     rsi, [rel s_win]
    add     rsi, rcx
    sub     rsi, r9                     ; window tail
    mov     rdi, r8
    shl     rdi, 6
    lea     rax, [rel s_stops]
    add     rdi, rax
    xor     r10d, r10d
.cmp_lp:
    cmp     r10, r9
    jae     .matched
    movzx   eax, byte [rsi + r10]
    cmp     al, [rdi + r10]
    jne     .stop_next
    inc     r10
    jmp     .cmp_lp
.stop_next:
    inc     r8
    jmp     .stop_k
.matched:
    mov     r15d, 1
.ret:
    mov     eax, r15d
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; rax = serve_pick(): next token from the host logits, with the repetition
; penalty applied (logit / p if > 0, else * p, once per distinct id seen in the
; prompt or output) and the logprobs of the (penalized) distribution recorded.
; ----------------------------------------------------------------------------
serve_pick:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbp, [rel g_ctx]
%ifdef GPU
    call    gpu_fetch_logits
%endif
    mov     r12, [rbp + CTX_BUF_LOGITS]
    mov     r13, [rbp + CTX_VOCAB_SIZE]

    vmovss  xmm2, [rel s_penalty]
    vucomiss xmm2, [rel f_one_s]
    je      .no_pen
    vxorps  xmm3, xmm3, xmm3
    mov     rsi, [rel s_seen]
    mov     rcx, [rel s_nseen]
    xor     ebx, ebx
.pen_lp:
    cmp     rbx, rcx
    jae     .no_pen
    mov     eax, [rsi + rbx*4]
    vmovss  xmm0, [r12 + rax*4]
    vucomiss xmm0, xmm3
    jbe     .pen_neg
    vdivss  xmm0, xmm0, xmm2
    jmp     .pen_st
.pen_neg:
    vmulss  xmm0, xmm0, xmm2
.pen_st:
    vmovss  [r12 + rax*4], xmm0
    inc     rbx
    jmp     .pen_lp
.no_pen:
    cmp     qword [rel s_constrained], 0
    je      .unconstrained
    call    constrained_pick            ; rax = token chosen by the client
    jmp     .picked
.unconstrained:

    vmovss  xmm0, [rel opt_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    ja      .sample
    mov     rdi, r12
    mov     rsi, r13
    call    argmax_f32
    jmp     .picked
.sample:
    mov     rdi, r12
    mov     rsi, [rbp + CTX_BUF_PROBS]
    mov     rdx, r13
    vmovss  xmm1, [rel opt_topp]
    lea     rcx, [rel opt_rng]
    call    sample_top_p
.picked:
    mov     r14, rax                    ; chosen token
    cmp     qword [rel s_lp_mode], 0
    je      .ret

    ; logprobs: probs := softmax(logits); ln p of the chosen and the top k
    mov     rdi, [rbp + CTX_BUF_PROBS]
    mov     rsi, r12
    mov     rcx, r13
    rep     movsd
    mov     rdi, [rbp + CTX_BUF_PROBS]
    mov     rsi, r13
    call    softmax_avx2
    mov     r15, [rbp + CTX_BUF_PROBS]
    vmovss  xmm0, [r15 + r14*4]
    call    lp_micro
    mov     [rel s_lp_chosen], rax
    xor     ebx, ebx
.top_lp:
    mov     rax, [rel s_lp_mode]
    dec     rax
    cmp     rbx, rax
    jae     .ret
    mov     rdi, r15
    mov     rsi, r13
    call    argmax_f32
    lea     rcx, [rel s_lp_ids]
    mov     [rcx + rbx*4], eax
    mov     r12, rax
    vmovss  xmm0, [r15 + r12*4]
    call    lp_micro
    lea     rcx, [rel s_lp_vals]
    mov     [rcx + rbx*8], rax
    mov     dword [r15 + r12*4], 0xBF800000   ; -1.0: excluded from the next pass
    inc     rbx
    jmp     .top_lp
.ret:
    mov     rax, r14
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; rax = constrained_pick(): top-TOPK of the (penalized) host logits in one pass
; (sorted insertion, descending), print "C n id logit ...", read "S <id>".
; An unreadable / invalid answer falls back to the best candidate.
; ----------------------------------------------------------------------------
constrained_pick:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     rax, [rel g_ctx]
    mov     r12, [rax + CTX_BUF_LOGITS]
    mov     r13, [rax + CTX_VOCAB_SIZE]
    lea     r14, [rel s_top_ids]
    lea     r15, [rel s_top_val]
    xor     ebx, ebx                    ; filled
    xor     ecx, ecx                    ; i
.scan:
    cmp     rcx, r13
    jae     .scanned
    vmovss  xmm0, [r12 + rcx*4]
    cmp     rbx, TOPK
    jb      .insert
    vucomiss xmm0, [r15 + (TOPK-1)*4]
    jbe     .next                       ; not better than the current last
    mov     ebx, TOPK - 1               ; drop the last
.insert:
    mov     rdx, rbx                    ; shift smaller entries down
.shift:
    test    rdx, rdx
    jz      .place
    vmovss  xmm1, [r15 + rdx*4 - 4]
    vucomiss xmm0, xmm1
    jbe     .place
    vmovss  [r15 + rdx*4], xmm1
    mov     eax, [r14 + rdx*4 - 4]
    mov     [r14 + rdx*4], eax
    dec     rdx
    jmp     .shift
.place:
    vmovss  [r15 + rdx*4], xmm0
    mov     [r14 + rdx*4], ecx
    inc     rbx
.next:
    inc     rcx
    jmp     .scan
.scanned:
    ; C <n> id logit ...
    lea     rdi, [rel s_out]
    mov     word [rdi], 'C '
    add     rdi, 2
    mov     rsi, rbx
    call    put_u64
    xor     r12d, r12d
.c_lp:
    cmp     r12, rbx
    jae     .c_done
    mov     byte [rdi], ' '
    inc     rdi
    mov     esi, [r14 + r12*4]
    call    put_u64
    mov     byte [rdi], ' '
    inc     rdi
    vmovss  xmm0, [r15 + r12*4]
    vcvtss2sd xmm0, xmm0, xmm0
    vmulsd  xmm0, xmm0, [rel d_1e6s]
    vcvtsd2si rsi, xmm0
    call    put_i64
    inc     r12
    jmp     .c_lp
.c_done:
    call    out_line
    call    read_line
    mov     eax, [r14]                  ; fallback: best candidate
    mov     rsi, [rel s_line]
    cmp     word [rsi], 'S '
    jne     .ret
    lea     rdi, [rsi + 2]
    lea     rsi, [rel s_pick]
    mov     edx, 1
    call    parse_fields
    mov     rcx, rax
    mov     eax, [r14]
    cmp     rcx, 1
    jne     .ret
    mov     rdx, [rel s_pick]
    cmp     rdx, r13
    jae     .ret
    mov     eax, edx
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; rax = round(ln(max(xmm0, 1e-30)) * 1e6) as int64
lp_micro:
    sub     rsp, 8
    vcvtss2sd xmm0, xmm0, xmm0
    vmaxsd  xmm0, xmm0, [rel d_tiny]
    call    log_f64
    vmulsd  xmm0, xmm0, [rel d_1e6s]
    vcvtsd2si rax, xmm0
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; seen-token set (bitmap + list)
; ----------------------------------------------------------------------------
seen_clear:
    mov     rsi, [rel s_seen]
    mov     rdx, [rel s_bitmap]
    mov     rcx, [rel s_nseen]
    xor     eax, eax
.lp:
    test    rcx, rcx
    jz      .done
    dec     rcx
    mov     eax, [rsi + rcx*4]
    btr     [rdx], rax
    jmp     .lp
.done:
    mov     qword [rel s_nseen], 0
    ret

; seen_add(edi = id)
seen_add:
    mov     eax, edi
    mov     rdx, [rel s_bitmap]
    bts     [rdx], rax
    jc      .ret
    mov     rsi, [rel s_seen]
    mov     rcx, [rel s_nseen]
    mov     [rsi + rcx*4], eax
    inc     rcx
    mov     [rel s_nseen], rcx
.ret:
    ret

; ----------------------------------------------------------------------------
; KV-cache snapshots: SAVE <path> / LOAD <path>
;
; File (little-endian): a 128-byte header, then the payload
;   u32 cached token ids [n]
;   K rows, then V rows: for layer l, for kv head h: rows of positions [0, n)
;     (head_dim elements each: f32, f16 or int8 = the engine's KV format)
;   int8 only: K row scales, then V row scales (f32), same l / h / pos order
; Header: 0 magic "ASKV", 4 version, 8 KV format (0 f32, 1 f16, 2 int8),
;   12 header bytes (128), 16 dim, 20 hidden_dim, 24 n_layers, 28 n_heads,
;   32 n_kv_heads, 36 head_dim, 40 vocab (u32 each), 44 zero,
;   48 u64 model hash (FNV-1a of the .asmbin header + the first 64 KB of the
;   layer weights), 56 u64 n, 64 u64 payload bytes, 72 u64 payload checksum,
;   80..127 zero.
; The rows are copied from / to the engine's own cache (device memory through
; a pinned staging buffer in the GPU builds); positions >= n are not touched.
; ----------------------------------------------------------------------------
%define SNAP_MAGIC      0x564B5341      ; "ASKV"
%define SNAP_VERSION    1
%define SNAP_HDR        128
%define SNAP_MHASH_MAX  65536
%define SYS_pwrite64    18
%define HASH_P          0x9E3779B97F4A7C15

; snap_save(rdi = path): writes the snapshot, prints "SAVED ..." or "X ..."
snap_save:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; path
    mov     r14, -1                     ; fd
    lea     r15, [rel err_snap_path]
    cmp     byte [r12], 0
    je      .fail
    call    sys_clock_ns
    mov     r13, rax                    ; t0
    call    snap_prepare
    mov     r15, rax
    test    rax, rax
    jnz     .fail
    mov     rdi, [rel s_cache_len]
    call    snap_header
    mov     rdi, r12
    call    sys_openat_wr
    lea     r15, [rel err_snap_create]
    test    rax, rax
    js      .fail
    mov     r14, rax
    mov     [rel s_sfd], rax
    mov     qword [rel s_sdir], 0
    mov     edi, r14d
    lea     rsi, [rel s_hdr]
    mov     edx, SNAP_HDR
    call    sys_write_all
    lea     r15, [rel err_snap_write]
    test    rax, rax
    jnz     .fail
    call    hash_init
    mov     rdi, [rel s_cache]
    call    snap_payload
    mov     r15, rax
    test    rax, rax
    jnz     .fail
    call    hash_final
    mov     [rel s_hdr + 72], rax
    mov     edi, r14d                   ; header again, with the checksum
    lea     rsi, [rel s_hdr]
    mov     edx, SNAP_HDR
    xor     r10d, r10d
    mov     eax, SYS_pwrite64
    syscall
    lea     r15, [rel err_snap_write]
    cmp     rax, SNAP_HDR
    jne     .fail
    mov     rdi, r14
    mov     r14, -1
    call    sys_close
    lea     r15, [rel err_snap_write]
    test    rax, rax
    jnz     .fail
    lea     rsi, [rel str_saved]
    call    snap_report
    jmp     .ret
.fail:
    test    r14, r14
    js      .no_fd
    mov     rdi, r14
    call    sys_close
.no_fd:
    mov     rsi, r15
    call    out_error
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; snap_load(rdi = path): validates and restores a snapshot, prints "LOADED ..."
; or "X ...". Errors found in the header leave the engine untouched; a payload
; that fails afterwards (short read, checksum) drops the prefix cache (as R).
snap_load:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE
    mov     r12, rdi
    mov     r14, -1
    lea     r15, [rel err_snap_path]
    cmp     byte [r12], 0
    je      .fail
    call    sys_clock_ns
    mov     r13, rax
    call    snap_prepare
    mov     r15, rax
    test    rax, rax
    jnz     .fail
    mov     rdi, r12
    call    sys_openat_ro
    lea     r15, [rel err_snap_open]
    test    rax, rax
    js      .fail
    mov     r14, rax
    mov     [rel s_sfd], rax
    mov     qword [rel s_sdir], 1
    mov     rdi, r14
    mov     rsi, rsp
    call    sys_fstat
    lea     r15, [rel err_snap_open]
    test    rax, rax
    jnz     .fail
    mov     rbx, [rsp + STAT_ST_SIZE]   ; file size
    lea     r15, [rel err_snap_trunc]
    cmp     rbx, SNAP_HDR
    jb      .fail
    lea     rdi, [rel s_fhdr]
    mov     esi, SNAP_HDR
    call    snap_read
    mov     r15, rax
    test    rax, rax
    jnz     .fail
    ; --- header checks (nothing has been modified yet)
    lea     r15, [rel err_snap_magic]
    cmp     dword [rel s_fhdr], SNAP_MAGIC
    jne     .fail
    cmp     dword [rel s_fhdr + 4], SNAP_VERSION
    jne     .fail
    cmp     dword [rel s_fhdr + 12], SNAP_HDR
    jne     .fail
    lea     r15, [rel err_snap_ctx]
    mov     rdi, [rel s_fhdr + 56]      ; n
    lea     rax, [rel g_ctx]
    cmp     rdi, [rax + CTX_MAX_SEQ]
    ja      .fail
    call    snap_header                 ; expected header for this n
    lea     r15, [rel err_snap_model]
    lea     rsi, [rel s_fhdr]
    lea     rdi, [rel s_hdr]
    mov     ecx, 16                     ; dims, heads, vocab: bytes 16..43
.dim_lp:
    mov     eax, [rsi + rcx]
    cmp     eax, [rdi + rcx]
    jne     .fail
    add     ecx, 4
    cmp     ecx, 44
    jb      .dim_lp
    mov     rax, [rsi + 48]
    cmp     rax, [rdi + 48]
    jne     .fail
    lea     r15, [rel err_snap_fmt]
    mov     eax, [rsi + 8]
    cmp     eax, [rdi + 8]
    jne     .fail
    lea     r15, [rel err_snap_magic]
    cmp     dword [rsi + 44], 0         ; reserved fields must be zero
    jne     .fail
    mov     ecx, 80
.res_lp:
    cmp     qword [rsi + rcx], 0
    jne     .fail
    add     ecx, 8
    cmp     ecx, SNAP_HDR
    jb      .res_lp
    lea     r15, [rel err_snap_trunc]
    mov     rax, [rsi + 64]
    cmp     rax, [rdi + 64]
    jne     .fail
    add     rax, SNAP_HDR
    cmp     rax, rbx                    ; exact file size
    jne     .fail
    ; --- token ids into s_req, every id < vocab
    call    hash_init
    mov     rdi, [rel s_req]
    mov     rsi, [rel s_fhdr + 56]
    shl     rsi, 2
    call    snap_read
    mov     r15, rax
    test    rax, rax
    jnz     .fail
    lea     rax, [rel g_ctx]
    mov     rdx, [rax + CTX_VOCAB_SIZE]
    mov     rsi, [rel s_req]
    mov     rcx, [rel s_fhdr + 56]
    lea     r15, [rel err_snap_ids]
.id_lp:
    test    rcx, rcx
    jz      .ids_ok
    dec     rcx
    mov     eax, [rsi + rcx*4]
    cmp     rax, rdx
    jae     .fail
    jmp     .id_lp
.ids_ok:
    mov     rdi, [rel s_req]
    mov     rsi, [rel s_fhdr + 56]
    shl     rsi, 2
    call    hash_update
    ; --- KV rows: from here on a failure drops the cache
    mov     qword [rel s_cache_len], 0
    xor     edi, edi                    ; (tokens already read)
    call    snap_payload
    mov     r15, rax
    test    rax, rax
    jnz     .fail
    call    hash_final
    lea     r15, [rel err_snap_sum]
    cmp     rax, [rel s_fhdr + 72]
    jne     .fail
    mov     rdi, [rel s_cache]
    mov     rsi, [rel s_req]
    mov     rcx, [rel s_fhdr + 56]
    rep     movsd
    mov     rax, [rel s_fhdr + 56]
    mov     [rel s_cache_len], rax
    mov     rdi, r14
    call    sys_close
    lea     rsi, [rel str_loaded]
    call    snap_report
    jmp     .ret
.fail:
    test    r14, r14
    js      .no_fd
    mov     rdi, r14
    call    sys_close
.no_fd:
    mov     rsi, r15
    call    out_error
.ret:
    add     rsp, STAT_SIZE
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; snap_report(rsi = "SAVED " / "LOADED ", r13 = t0): "<word> <n> <file bytes> <us>"
snap_report:
    lea     rdi, [rel s_out]
    call    put_str
    mov     rsi, [rel s_hdr + 56]
    call    put_u64
    mov     byte [rdi], ' '
    inc     rdi
    mov     rsi, [rel s_hdr + 64]
    add     rsi, SNAP_HDR
    call    put_u64
    mov     byte [rdi], ' '
    inc     rdi
    push    rdi
    call    sys_clock_ns
    pop     rdi
    sub     rax, r13
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rsi, rax
    call    put_u64
    jmp     out_line

; ----------------------------------------------------------------------------
; rax = snap_prepare(): describe the engine's KV cache (s_desc, s_rowb,
; s_rstride, s_hstride, s_dev, s_stage). 0 or an error message.
; ----------------------------------------------------------------------------
snap_prepare:
    push    rbx
    lea     rbx, [rel g_ctx]
%ifdef GPU
    lea     rdi, [rel s_desc]
    call    gpu_kv_desc
    test    eax, eax
    jnz     .cuda
    mov     rcx, [rel s_desc + 24]      ; format: element = 4 >> format bytes
    mov     eax, 4
    shr     eax, cl
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rel s_rowb], rax
    mov     [rel s_rstride], rax
    imul    rax, [rbx + CTX_MAX_SEQ]
    mov     [rel s_hstride], rax
    mov     rax, [rel s_desc + 56]
    mov     [rel s_stage], rax
    mov     rax, [rel s_desc + 64]
    mov     [rel s_ssize], rax
    mov     qword [rel s_spos], 0
    mov     qword [rel s_dev], 1
%else
    mov     rax, [rbx + CTX_BUF_K_CACHE]
    mov     [rel s_desc], rax
    mov     rax, [rbx + CTX_BUF_V_CACHE]
    mov     [rel s_desc + 8], rax
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rel s_desc + 16], rax
    xor     eax, eax
    mov     [rel s_desc + 24], rax      ; f32
    mov     [rel s_desc + 48], rax
    mov     [rel s_dev], rax
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     [rel s_rowb], rax
%if FAST_Q8
    mov     [rel s_rstride], rax        ; cache[l][kv_h][pos][head_dim]
    imul    rax, [rbx + CTX_MAX_SEQ]
    mov     [rel s_hstride], rax
%else
    mov     [rel s_hstride], rax        ; cache[l][pos][kv_h][head_dim]
    mov     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rel s_rstride], rax
    cmp     qword [rel s_stage], 0      ; rows are gathered into a staging buffer
    jne     .ok
    mov     rdi, [rbx + CTX_MAX_SEQ]
    imul    rdi, [rbx + CTX_HEAD_DIM]
    shl     rdi, 2
    call    sys_mmap_anon
    test    rax, rax
    js      .nomem
    mov     [rel s_stage], rax
%endif
%endif
.ok:
    xor     eax, eax
    pop     rbx
    ret
%ifdef GPU
.cuda:
    lea     rax, [rel err_snap_cuda]
    pop     rbx
    ret
%elif FAST_Q8 == 0
.nomem:
    lea     rax, [rel err_snap_mem]
    pop     rbx
    ret
%endif

; snap_header(rdi = n): s_hdr := the header this engine writes for n positions
; (checksum 0)
snap_header:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12, rdi
    lea     rbx, [rel g_ctx]
    lea     rdi, [rel s_hdr]
    mov     ecx, SNAP_HDR / 8
    xor     eax, eax
    rep     stosq
    mov     dword [rel s_hdr], SNAP_MAGIC
    mov     dword [rel s_hdr + 4], SNAP_VERSION
    mov     rax, [rel s_desc + 24]
    mov     [rel s_hdr + 8], eax
    mov     dword [rel s_hdr + 12], SNAP_HDR
    mov     rax, [rbx + CTX_DIM]
    mov     [rel s_hdr + 16], eax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    mov     [rel s_hdr + 20], eax
    mov     rax, [rbx + CTX_N_LAYERS]
    mov     [rel s_hdr + 24], eax
    mov     rax, [rbx + CTX_N_HEADS]
    mov     [rel s_hdr + 28], eax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    mov     [rel s_hdr + 32], eax
    mov     rax, [rbx + CTX_HEAD_DIM]
    mov     [rel s_hdr + 36], eax
    mov     rax, [rbx + CTX_VOCAB_SIZE]
    mov     [rel s_hdr + 40], eax
    call    model_hash
    mov     [rel s_hdr + 48], rax
    mov     [rel s_hdr + 56], r12
    ; payload = n * (4 + 2 * layers * kv_heads * (row bytes [+ 4 int8 scale]))
    mov     rax, [rel s_rowb]
    cmp     qword [rel s_desc + 24], 2
    jne     .no_sc
    add     rax, 4
.no_sc:
    imul    rax, [rbx + CTX_N_LAYERS]
    imul    rax, [rbx + CTX_N_KV_HEADS]
    add     rax, rax
    add     rax, 4
    imul    rax, r12
    mov     [rel s_hdr + 64], rax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; rax = model_hash(): FNV-1a 64 over the .asmbin header and the first
; SNAP_MHASH_MAX bytes of the layer weights (computed once)
model_hash:
    mov     rax, [rel s_mhash]
    test    rax, rax
    jnz     .ret
    lea     rcx, [rel g_ctx]
    mov     rsi, [rcx + CTX_MMAP_BASE]
    mov     rax, 0xCBF29CE484222325
    mov     r8, 0x100000001B3
    mov     edx, HEADER_BYTES
    call    .fnv
    mov     rdx, [rsi + HDR_OFF_LAYERS]
    mov     r9, [rcx + CTX_MMAP_SIZE]
    sub     r9, rdx                     ; bytes from the layers to the end (validated)
    add     rsi, rdx
    mov     edx, SNAP_MHASH_MAX
    cmp     r9, rdx
    cmovb   rdx, r9
    call    .fnv
    or      rax, 1                      ; never 0 (= not computed)
    mov     [rel s_mhash], rax
.ret:
    ret
.fnv:                                   ; rax = hash, rsi = bytes, rdx = count; rsi kept
    xor     r10d, r10d
.fnv_lp:
    cmp     r10, rdx
    jae     .fnv_done
    movzx   r11d, byte [rsi + r10]
    xor     rax, r11
    imul    rax, r8
    inc     r10
    jmp     .fnv_lp
.fnv_done:
    ret

; ----------------------------------------------------------------------------
; rax = snap_payload(rdi = token ids or 0): transfer the payload in the
; direction s_sdir (0 save, 1 load) through s_sfd, hashing every byte.
; n = s_hdr + 56. 0 or an error message.
; ----------------------------------------------------------------------------
snap_payload:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbp, [rel g_ctx]
    test    rdi, rdi
    jz      .kv
    mov     rsi, [rel s_hdr + 56]
    mov     edx, 4
    mov     ecx, 4
    xor     r8d, r8d
    call    xfer_seg
    test    rax, rax
    jnz     .ret
.kv:
    ; rows: t in {K, V}, layer l, head h
    xor     r12d, r12d                  ; t
.t_lp:
    lea     rax, [rel s_desc]
    mov     r15, [rax + r12*8]          ; K / V base
    xor     r13d, r13d                  ; l
.l_lp:
    cmp     r13, [rbp + CTX_N_LAYERS]
    jae     .t_next
    mov     rbx, r13
    imul    rbx, [rel s_desc + 16]
    add     rbx, r15                    ; layer base
    xor     r14d, r14d                  ; h
.h_lp:
    cmp     r14, [rbp + CTX_N_KV_HEADS]
    jae     .l_next
    mov     rdi, r14
    imul    rdi, [rel s_hstride]
    add     rdi, rbx
    mov     rsi, [rel s_hdr + 56]
    mov     rdx, [rel s_rowb]
    mov     rcx, [rel s_rstride]
    mov     r8, [rel s_dev]
    call    xfer_seg
    test    rax, rax
    jnz     .ret
    inc     r14
    jmp     .h_lp
.l_next:
    inc     r13
    jmp     .l_lp
.t_next:
    inc     r12
    cmp     r12, 2
    jb      .t_lp
    ; int8: row scales, [layer][kv_h][max_seq] f32
    cmp     qword [rel s_desc + 24], 2
    jne     .done
    xor     r12d, r12d
.st_lp:
    lea     rax, [rel s_desc + 32]
    mov     r15, [rax + r12*8]
    xor     r13d, r13d
.sl_lp:
    cmp     r13, [rbp + CTX_N_LAYERS]
    jae     .st_next
    mov     rbx, r13
    imul    rbx, [rel s_desc + 48]
    add     rbx, r15
    xor     r14d, r14d
.sh_lp:
    cmp     r14, [rbp + CTX_N_KV_HEADS]
    jae     .sl_next
    mov     rdi, r14
    imul    rdi, [rbp + CTX_MAX_SEQ]
    lea     rdi, [rbx + rdi*4]
    mov     rsi, [rel s_hdr + 56]
    mov     edx, 4
    mov     ecx, 4
    mov     r8, [rel s_dev]
    call    xfer_seg
    test    rax, rax
    jnz     .ret
    inc     r14
    jmp     .sh_lp
.sl_next:
    inc     r13
    jmp     .sl_lp
.st_next:
    inc     r12
    cmp     r12, 2
    jb      .st_lp
.done:
%ifdef GPU
    call    gpu_kv_sync                 ; (async uploads of LOAD)
    test    eax, eax
    jz      .ret
    lea     rax, [rel err_snap_cuda]
    jmp     .ret
%endif
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; rax = xfer_seg(rdi = address, rsi = rows, rdx = row bytes, rcx = row stride,
; r8 = 1 if device memory): one segment of rows * row bytes in the file, hashed.
; Device or strided rows go through s_stage. 0 or an error message.
xfer_seg:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; address
    mov     r13, rdx                    ; row bytes
    mov     r14, rcx                    ; row stride
    mov     r15, rsi                    ; rows
    imul    rsi, rdx
    mov     rbx, rsi                    ; bytes
    xor     eax, eax
    test    rbx, rbx
    jz      .ret
    mov     [rel s_xdev], r8
    mov     rax, r12                    ; buffer: direct when host + contiguous
    test    r8, r8
    jnz     .staged
    cmp     r13, r14
    je      .buf
.staged:
    mov     rax, [rel s_stage]
.buf:
    mov     [rel s_xbuf], rax
    cmp     qword [rel s_sdir], 0
    jne     .load
    ; --- save: (device -> stage | gather) -> hash -> write
    cmp     qword [rel s_xdev], 0
    je      .s_host
%ifdef GPU
    mov     rdi, [rel s_xbuf]
    mov     rsi, r12
    mov     rdx, rbx
    xor     ecx, ecx
    call    gpu_kv_copy
    test    eax, eax
    jnz     .cuda
%endif
    jmp     .s_hash
.s_host:
    cmp     r13, r14
    je      .s_hash
    mov     rdi, [rel s_xbuf]           ; gather strided rows
    mov     rsi, r12
    call    .rows_gather
.s_hash:
    mov     rdi, [rel s_xbuf]
    mov     rsi, rbx
    call    hash_update
    mov     rdi, [rel s_sfd]
    mov     rsi, [rel s_xbuf]
    mov     rdx, rbx
    call    sys_write_all
    test    rax, rax
    jnz     .werr
    jmp     .ret
.load:
%ifdef GPU
    ; device: the staging buffer is a ring of async uploads, so reading the next
    ; segment overlaps the copy of the previous ones; full ring -> wait for all
    cmp     qword [rel s_xdev], 0
    je      .l_read
    mov     rax, [rel s_spos]
    add     rax, rbx
    cmp     rax, [rel s_ssize]
    jbe     .l_room
    call    gpu_kv_sync
    test    eax, eax
    jnz     .cuda
    mov     qword [rel s_spos], 0
.l_room:
    mov     rax, [rel s_stage]
    add     rax, [rel s_spos]
    mov     [rel s_xbuf], rax
    add     [rel s_spos], rbx
.l_read:
%endif
    mov     rdi, [rel s_xbuf]
    mov     rsi, rbx
    call    snap_read
    test    rax, rax
    jnz     .ret
    mov     rdi, [rel s_xbuf]
    mov     rsi, rbx
    call    hash_update
    cmp     qword [rel s_xdev], 0
    je      .l_host
%ifdef GPU
    mov     rdi, r12
    mov     rsi, [rel s_xbuf]
    mov     rdx, rbx
    mov     ecx, 3                      ; host -> device, async
    call    gpu_kv_copy
    test    eax, eax
    jnz     .cuda
%endif
    xor     eax, eax
    jmp     .ret
.l_host:
    xor     eax, eax
    cmp     r13, r14
    je      .ret
    mov     rdi, r12                    ; scatter into strided rows
    mov     rsi, [rel s_xbuf]
    call    .rows_scatter
    xor     eax, eax
    jmp     .ret
.werr:
    lea     rax, [rel err_snap_write]
    jmp     .ret
%ifdef GPU
.cuda:
    lea     rax, [rel err_snap_cuda]
%endif
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.rows_gather:                           ; rdi = dense dst, rsi = strided src
    mov     r9, r15
.g_lp:
    mov     r10, rsi
    mov     rcx, r13
    rep     movsb
    lea     rsi, [r10 + r14]
    dec     r9
    jnz     .g_lp
    ret
.rows_scatter:                          ; rdi = strided dst, rsi = dense src
    mov     r9, r15
.c_lp:
    mov     r10, rdi
    mov     rcx, r13
    rep     movsb
    lea     rdi, [r10 + r14]
    dec     r9
    jnz     .c_lp
    ret

; rax = snap_read(rdi = buffer, rsi = bytes): read exactly that many bytes from
; s_sfd. 0 or err_snap_trunc.
snap_read:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
.lp:
    xor     eax, eax
    test    r12, r12
    jz      .ret
    mov     rdi, [rel s_sfd]
    mov     rsi, rbx
    mov     rdx, r12
    mov     eax, 0x40000000             ; <= 1 GB per read
    cmp     rdx, rax
    cmova   rdx, rax
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .lp
    test    rax, rax
    jle     .short
    add     rbx, rax
    sub     r12, rax
    jmp     .lp
.short:
    lea     rax, [rel err_snap_trunc]
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Payload checksum: 4 lanes of h = rol(h + w, 31) * P over 8-byte words
; (the tail of a call goes to lane 0), folded by hash_final. Save and load
; split the stream identically (one call per segment).
; ----------------------------------------------------------------------------
hash_init:
    mov     rax, 0x243F6A8885A308D3
    mov     [rel s_hl], rax
    mov     rax, 0x13198A2E03707344
    mov     [rel s_hl + 8], rax
    mov     rax, 0xA4093822299F31D0
    mov     [rel s_hl + 16], rax
    mov     rax, 0x082EFA98EC4E6C89
    mov     [rel s_hl + 24], rax
    ret

hash_update:                            ; rdi = buffer, rsi = bytes (multiple of 4)
    mov     r8, [rel s_hl]
    mov     r9, [rel s_hl + 8]
    mov     r10, [rel s_hl + 16]
    mov     r11, [rel s_hl + 24]
    mov     rdx, HASH_P
.blk:
    cmp     rsi, 32
    jb      .words
    add     r8, [rdi]
    add     r9, [rdi + 8]
    add     r10, [rdi + 16]
    add     r11, [rdi + 24]
    rol     r8, 31
    rol     r9, 31
    rol     r10, 31
    rol     r11, 31
    imul    r8, rdx
    imul    r9, rdx
    imul    r10, rdx
    imul    r11, rdx
    add     rdi, 32
    sub     rsi, 32
    jmp     .blk
.words:
    cmp     rsi, 8
    jb      .dword
    add     r8, [rdi]
    rol     r8, 31
    imul    r8, rdx
    add     rdi, 8
    sub     rsi, 8
    jmp     .words
.dword:
    cmp     rsi, 4
    jb      .st
    mov     eax, [rdi]
    add     r8, rax
    rol     r8, 31
    imul    r8, rdx
.st:
    mov     [rel s_hl], r8
    mov     [rel s_hl + 8], r9
    mov     [rel s_hl + 16], r10
    mov     [rel s_hl + 24], r11
    ret

hash_final:                             ; rax = checksum
    mov     rdx, HASH_P
    mov     rax, [rel s_hl]
    rol     rax, 17
    add     rax, [rel s_hl + 8]
    imul    rax, rdx
    rol     rax, 17
    add     rax, [rel s_hl + 16]
    imul    rax, rdx
    rol     rax, 17
    add     rax, [rel s_hl + 24]
    imul    rax, rdx
    mov     rcx, rax
    shr     rcx, 29
    xor     rax, rcx
    ret

; ----------------------------------------------------------------------------
; Buffered stdin line reader into s_line (NUL-terminated, '\r' dropped).
; rax = length, or -1 on EOF with nothing read. Over-long lines are cut.
; ----------------------------------------------------------------------------
read_line:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12, [rel s_line]
    xor     ebx, ebx
.next:
    mov     rax, [rel rd_pos]
    cmp     rax, [rel rd_len]
    jb      .have
    xor     edi, edi
    lea     rsi, [rel rd_buf]
    mov     edx, RD_BUF
    mov     eax, SYS_read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .next
    test    rax, rax
    jle     .eof
    mov     [rel rd_len], rax
    mov     qword [rel rd_pos], 0
    xor     eax, eax
.have:
    lea     rcx, [rel rd_buf]
    movzx   ecx, byte [rcx + rax]
    inc     rax
    mov     [rel rd_pos], rax
    cmp     cl, 10
    je      .done
    cmp     cl, 13
    je      .next
    cmp     rbx, LINE_MAX - 1
    jae     .next
    mov     [r12 + rbx], cl
    inc     rbx
    jmp     .next
.eof:
    test    rbx, rbx
    jnz     .done
    mov     rax, -1
    jmp     .ret
.done:
    mov     byte [r12 + rbx], 0
    mov     rax, rbx
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; rax = parse_fields(rdi = text, rsi = u64 out[], rdx = max): space-separated
; unsigned decimals; -1 on a non-digit field.
parse_fields:
    xor     eax, eax                    ; count
.skip:
    cmp     byte [rdi], ' '
    jne     .field
    inc     rdi
    jmp     .skip
.field:
    cmp     byte [rdi], 0
    je      .ret
    cmp     rax, rdx
    jae     .bad
    xor     ecx, ecx
    xor     r8d, r8d                    ; digits seen
.dig:
    movzx   r9d, byte [rdi]
    sub     r9d, '0'
    cmp     r9d, 9
    ja      .end_num
    imul    rcx, rcx, 10
    add     rcx, r9
    inc     rdi
    inc     r8d
    jmp     .dig
.end_num:
    test    r8d, r8d
    jz      .bad
    movzx   r9d, byte [rdi]
    cmp     r9d, ' '
    je      .store
    test    r9d, r9d
    jnz     .bad
.store:
    mov     [rsi + rax*8], rcx
    inc     rax
    jmp     .skip
.bad:
    mov     rax, -1
.ret:
    ret

; rax = parse_ids(rdi = csv, rsi = u32 out[], rdx = max): -1 on a malformed
; list, too many ids or an id >= vocab
parse_ids:
    lea     r10, [rel g_ctx]
    mov     r10, [r10 + CTX_VOCAB_SIZE]
    xor     eax, eax
    cmp     byte [rdi], 0
    je      .ret
.num:
    cmp     rax, rdx
    jae     .bad
    xor     ecx, ecx
    xor     r8d, r8d
.dig:
    movzx   r9d, byte [rdi]
    sub     r9d, '0'
    cmp     r9d, 9
    ja      .end
    imul    rcx, rcx, 10
    add     rcx, r9
    cmp     rcx, r10
    jae     .bad
    inc     rdi
    inc     r8d
    jmp     .dig
.end:
    test    r8d, r8d
    jz      .bad
    mov     [rsi + rax*4], ecx
    inc     rax
    movzx   r9d, byte [rdi]
    test    r9d, r9d
    jz      .ret
    cmp     r9d, ','
    jne     .bad
    inc     rdi
    jmp     .num
.bad:
    mov     rax, -1
.ret:
    ret

; rax = hex_decode(rdi = hex text, rsi = out[STOP_MAX]): byte count, -1 if bad
hex_decode:
    xor     eax, eax
.lp:
    movzx   ecx, byte [rdi]
    test    ecx, ecx
    jz      .ret
    cmp     rax, STOP_MAX
    jae     .bad
    call    .nib
    js      .bad
    mov     edx, ecx
    shl     edx, 4
    movzx   ecx, byte [rdi + 1]
    call    .nib
    js      .bad
    or      edx, ecx
    mov     [rsi + rax], dl
    inc     rax
    add     rdi, 2
    jmp     .lp
.bad:
    mov     rax, -1
.ret:
    ret
.nib:                                   ; ecx = char -> nibble, SF set if invalid
    cmp     ecx, '0'
    jb      .inv
    cmp     ecx, '9'
    jbe     .dec
    or      ecx, 0x20
    cmp     ecx, 'a'
    jb      .inv
    cmp     ecx, 'f'
    ja      .inv
    sub     ecx, 'a' - 10
    test    ecx, ecx
    ret
.dec:
    sub     ecx, '0'
    test    ecx, ecx
    ret
.inv:
    mov     ecx, -1
    test    ecx, ecx
    ret

; ----------------------------------------------------------------------------
; Output helpers: rdi = write cursor (advanced), line flushed by out_line
; ----------------------------------------------------------------------------
put_str:                                ; rsi = NUL-terminated string
.lp:
    mov     al, [rsi]
    test    al, al
    jz      .ret
    mov     [rdi], al
    inc     rdi
    inc     rsi
    jmp     .lp
.ret:
    ret

put_u64:                                ; rsi = value
    mov     rax, rsi
    lea     r8, [rel s_num + 24]
    mov     r9, r8
    mov     ecx, 10
.lp:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     r8
    mov     [r8], dl
    test    rax, rax
    jnz     .lp
.cp:
    cmp     r8, r9
    jae     .ret
    mov     al, [r8]
    mov     [rdi], al
    inc     rdi
    inc     r8
    jmp     .cp
.ret:
    ret

put_i64:                                ; rsi = signed value
    test    rsi, rsi
    jns     put_u64
    mov     byte [rdi], '-'
    inc     rdi
    neg     rsi
    jmp     put_u64

; out_line: append '\n' at rdi and write s_out .. rdi to stdout
out_line:
    mov     byte [rdi], 10
    inc     rdi
    lea     rsi, [rel s_out]
    mov     rdx, rdi
    sub     rdx, rsi
    mov     edi, 1
    jmp     sys_write_all

; out_error(rsi = message): "X <message>"
out_error:
    lea     rdi, [rel s_out]
    mov     word [rdi], 'X '
    add     rdi, 2
    call    put_str
    jmp     out_line

section .rodata
align 4
f_1000:     dd 1000.0
f_one_s:    dd 1.0
align 8
d_tiny:     dq 1.0e-30
d_1e6s:     dq 1.0e6
str_ready:  db "READY ", 0
r_eos:      db "eos", 0
r_length:   db "length", 0
r_stop:     db "stop", 0
r_ctx:      db "ctx", 0
align 8
reason_tab: dq r_eos, r_length, r_stop, r_ctx   ; STOP_* order
err_cmd:    db "unknown command", 0
err_hdr:    db "bad G header (8 or 9 unsigned fields; lp <= 21, n_stop <= 8, constrained <= 1)", 0
err_stop:   db "bad stop string (hex, 1..64 bytes)", 0
err_ids:    db "bad prompt token list (or id >= vocab)", 0
err_count:  db "prompt token count does not match the header (or is 0)", 0
err_long:   db "prompt does not fit the context", 0
str_saved:  db "SAVED ", 0
str_loaded: db "LOADED ", 0
err_snap_path:   db "SAVE / LOAD need a file path", 0
err_snap_create: db "cannot create the snapshot file", 0
err_snap_write:  db "writing the snapshot failed", 0
err_snap_open:   db "cannot open the snapshot file", 0
err_snap_trunc:  db "snapshot truncated or wrong size", 0
err_snap_magic:  db "not a KV snapshot (bad magic, version or header)", 0
err_snap_model:  db "snapshot was made with a different model", 0
err_snap_fmt:    db "snapshot KV format (f32 / f16 / int8) differs from this engine's", 0
err_snap_ctx:    db "snapshot does not fit the context (-c)", 0
err_snap_ids:    db "snapshot has a token id >= vocab", 0
err_snap_sum:    db "snapshot checksum mismatch (prefix cache dropped)", 0
err_snap_cuda:   db "CUDA error during the snapshot copy", 0
err_snap_mem:    db "out of memory for the snapshot staging buffer", 0

section .bss
alignb 8
s_line:      resq 1
s_req:       resq 1
s_cache:     resq 1
s_cache_len: resq 1
s_seen:      resq 1
s_nseen:     resq 1
s_bitmap:    resq 1
s_fields:    resq 9
s_constrained: resq 1
s_pick:      resq 1
s_top_ids:   resd TOPK
s_top_val:   resd TOPK
s_nstop:     resq 1
s_stop_len:  resq MAX_STOPS
s_lp_mode:   resq 1
s_lp_chosen: resq 1
s_lp_vals:   resq MAX_TOPLP
s_lp_ids:    resd MAX_TOPLP
s_penalty:   resd 1
s_win_len:   resq 1
rd_pos:      resq 1
rd_len:      resq 1
s_num:       resb 32
s_stops:     resb MAX_STOPS * STOP_MAX
s_win:       resb WIN_MAX
s_out:       resb 4096                ; longest line: C with 64 candidates (~1.4 KB)
rd_buf:      resb RD_BUF
alignb 8
s_desc:      resq 9                   ; KV: K, V, layer bytes, format, K/V scales, scale layer bytes, stage + size
s_ssize:     resq 1
s_spos:      resq 1
s_rowb:      resq 1
s_rstride:   resq 1
s_hstride:   resq 1
s_dev:       resq 1
s_stage:     resq 1
s_sfd:       resq 1
s_sdir:      resq 1
s_xdev:      resq 1
s_xbuf:      resq 1
s_mhash:     resq 1
s_hl:        resq 4
s_hdr:       resb SNAP_HDR
s_fhdr:      resb SNAP_HDR
