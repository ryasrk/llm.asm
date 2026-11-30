#!/usr/bin/env python3
"""
Unit-test shared/kernels.ptx against numpy references, using only libcuda via ctypes
(no CUDA toolkit needed: the driver JIT-compiles the PTX).

  python3 scripts/test_ptx.py [path/to/kernels.ptx]
"""

import ctypes as C
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_weights import quantize_matrix_q8_0_row_split  # noqa: E402

cu = C.CDLL("libcuda.so.1")


def chk(rc, what):
    if rc != 0:
        name = C.c_char_p()
        cu.cuGetErrorName(rc, C.byref(name))
        raise RuntimeError(f"{what} failed: {rc} {name.value}")


class GPU:
    def __init__(self, ptx_path):
        chk(cu.cuInit(0), "cuInit")
        dev = C.c_int()
        chk(cu.cuDeviceGet(C.byref(dev), 0), "cuDeviceGet")
        self.ctx = C.c_void_p()
        chk(cu.cuDevicePrimaryCtxRetain(C.byref(self.ctx), dev), "PrimaryCtxRetain")
        chk(cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
        ptx = b"".join(open(x, "rb").read() for x in ptx_path) + b"\0"
        log = C.create_string_buffer(16384)
        opts = (C.c_int * 2)(5, 6)  # CU_JIT_ERROR_LOG_BUFFER, _SIZE_BYTES
        vals = (C.c_void_p * 2)(C.cast(log, C.c_void_p), C.c_void_p(16384))
        self.mod = C.c_void_p()
        rc = cu.cuModuleLoadDataEx(C.byref(self.mod), ptx, 2, opts, vals)
        if rc:
            print(log.value.decode())
        chk(rc, "cuModuleLoadDataEx")
        self.fn = {}

    def geom(self, name, default=(32, 256)):
        """Launch geometry a kernel declares as `<name>_geom = {rows_per_block, threads}` (the
        host reads the same global; see shared/gpu.asm)."""
        if not hasattr(self, "_geom"):
            self._geom = {}
        if name not in self._geom:
            p, n = C.c_uint64(), C.c_size_t()
            if cu.cuModuleGetGlobal_v2(C.byref(p), C.byref(n), self.mod, (name + "_geom").encode()) == 0 and n.value >= 8:
                v = (C.c_uint32 * 2)()
                chk(cu.cuMemcpyDtoH_v2(v, p, C.c_size_t(8)), "geom")
                self._geom[name] = (int(v[0]), int(v[1]))
            else:
                self._geom[name] = default
        return self._geom[name]

    def mv_launch(self, M, *args):
        rows, threads = self.geom("matvec_t2q")
        self.launch("matvec_t2q", (M + rows - 1) // rows, threads, *args)

    def f(self, name):
        if name not in self.fn:
            h = C.c_void_p()
            chk(cu.cuModuleGetFunction(C.byref(h), self.mod, name.encode()), f"get {name}")
            self.fn[name] = h
        return self.fn[name]

    def alloc(self, nbytes):
        p = C.c_uint64()
        chk(cu.cuMemAlloc_v2(C.byref(p), C.c_size_t(nbytes)), "cuMemAlloc")
        return p.value

    def up(self, arr):
        arr = np.ascontiguousarray(arr)
        p = self.alloc(max(arr.nbytes, 4))
        chk(cu.cuMemcpyHtoD_v2(C.c_uint64(p), arr.ctypes.data_as(C.c_void_p), C.c_size_t(arr.nbytes)), "HtoD")
        return p

    def down(self, p, shape, dtype=np.float32):
        out = np.empty(shape, dtype=dtype)
        chk(cu.cuMemcpyDtoH_v2(out.ctypes.data_as(C.c_void_p), C.c_uint64(p), C.c_size_t(out.nbytes)), "DtoH")
        return out

    def launch(self, name, grid, block, *args):
        objs = []
        for a in args:
            if isinstance(a, float):
                objs.append(C.c_float(a))
            elif isinstance(a, tuple) and a[0] == "u64":
                objs.append(C.c_uint64(a[1]))
            else:
                objs.append(C.c_uint32(a))
        params = (C.c_void_p * len(objs))(*[C.cast(C.pointer(o), C.c_void_p) for o in objs])
        gx, gy = grid if isinstance(grid, tuple) else (grid, 1)
        chk(cu.cuLaunchKernel(self.f(name), gx, gy, 1, block, 1, 1, 0, None, params, None), f"launch {name}")
        chk(cu.cuCtxSynchronize(), f"sync {name}")


P = lambda p: ("u64", p)  # noqa: E731
rng = np.random.default_rng(0)


def report(name, got, ref, tol):
    err = np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-12)
    ok = err < tol
    print(f"  {'PASS' if ok else 'FAIL'} {name:10s} rel_err={err:.2e}")
    return ok


def deq(packed, M, K):
    raw = np.frombuffer(packed, dtype=np.uint8).reshape(M, K + K // 16)
    q = raw[:, :K].view(np.int8).astype(np.float32)
    s = raw[:, K:].copy().view("<f2").astype(np.float32)
    return q * np.repeat(s, 32, axis=1)


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def main():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared")
    ptx = sys.argv[1:] or [os.path.join(here, "kernels.ptx"), os.path.join(here, "kernels_t2.ptx.inc")]
    g = GPU(ptx)
    ok = True

    # embed + matvec
    M, K = 45, 2048
    W = rng.standard_normal((M, K)).astype(np.float32)
    packed = quantize_matrix_q8_0_row_split(W)
    Wd = deq(packed, M, K)
    dW = g.up(np.frombuffer(packed, dtype=np.uint8))
    stride = K + K // 16
    dout = g.alloc(K * 4)
    dstate = g.up(np.array([7, 0], np.uint32))
    g.launch("embed", K // 256, 256, P(dW), stride, P(dstate), K, P(dout))
    ok &= report("embed", g.down(dout, K), Wd[7], 1e-6)

    x = rng.standard_normal(K).astype(np.float32)
    dx = g.up(x)
    y0 = rng.standard_normal(M).astype(np.float32)
    dy = g.up(y0)
    g.launch("matvec_q8", (M + 7) // 8, 256, P(dW), P(dx), P(dy), M, K, stride, 0)
    ok &= report("matvec", g.down(dy, M), Wd @ x, 1e-5)
    dy = g.up(y0)
    g.launch("matvec_q8", (M + 7) // 8, 256, P(dW), P(dx), P(dy), M, K, stride, 1)
    ok &= report("matvec+acc", g.down(dy, M), y0 + Wd @ x, 1e-5)

    # rmsnorm (3 vectors)
    for n in (128, 2048):
        xs = rng.standard_normal((3, n)).astype(np.float32)
        w = rng.standard_normal(n).astype(np.float32)
        dxs, dw, do = g.up(xs), g.up(w), g.alloc(xs.nbytes)
        g.launch("rmsnorm", 3, 256, P(dxs), P(dw), P(do), n, 1e-6)
        ok &= report(f"rmsnorm{n}", g.down(do, xs.shape), rms(xs, w, 1e-6), 1e-5)

    # qk_rope
    nh, nkv, hd, pos, maxseq = 16, 8, 128, 5, 32
    half = hd // 2
    qkv = rng.standard_normal((nh + 2 * nkv) * hd).astype(np.float32)
    qn = rng.standard_normal(hd).astype(np.float32)
    kn = rng.standard_normal(hd).astype(np.float32)
    inv = 1e6 ** (-np.arange(half) * 2.0 / hd)
    ang = np.arange(maxseq)[:, None] * inv[None, :]
    cs = np.concatenate([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32)
    dqkv, dqn, dkn, dcs = g.up(qkv), g.up(qn), g.up(kn), g.up(cs)
    kc0 = np.zeros((nkv, maxseq, hd), np.float32)
    dkc, dvc = g.up(kc0), g.up(kc0)
    dstate = g.up(np.array([0, pos], np.uint32))
    g.launch("qk_rope", nh + nkv, half, P(dqkv), P(dqn), P(dkn), P(dcs), P(dstate), nh, nkv, hd, 1e-6, P(dkc), P(dvc), maxseq, 0, 1)
    heads = qkv[: (nh + nkv) * hd].reshape(nh + nkv, hd)
    normed = np.concatenate([rms(heads[:nh], qn, 1e-6), rms(heads[nh:], kn, 1e-6)])
    a, b = normed[:, :half], normed[:, half:]
    c, s = cs[pos, :half], cs[pos, half:]
    rot = np.concatenate([a * c - b * s, b * c + a * s], axis=1)
    got = g.down(dqkv, qkv.shape)
    ok &= report("qk_rope", got[: (nh + nkv) * hd].reshape(nh + nkv, hd), rot, 1e-5)
    ok &= report("v_untouch", got[(nh + nkv) * hd:], qkv[(nh + nkv) * hd:], 1e-7)
    ok &= report("kcache", g.down(dkc, kc0.shape)[:, pos], rot[nh:], 1e-5)
    ok &= report("vcache", g.down(dvc, kc0.shape)[:, pos], qkv[(nh + nkv) * hd:].reshape(nkv, hd), 1e-7)
    dqkv = g.up(qkv)
    kc16 = np.zeros((nkv, maxseq, hd), np.float16)
    dkc, dvc = g.up(kc16), g.up(kc16)
    g.launch("qk_rope", nh + nkv, half, P(dqkv), P(dqn), P(dkn), P(dcs), P(dstate), nh, nkv, hd, 1e-6, P(dkc), P(dvc), maxseq, 1, 1)
    ok &= report("kcache16", g.down(dkc, kc16.shape, np.float16)[:, pos].astype(np.float32), rot[nh:].astype(np.float16).astype(np.float32), 1e-7)
    ok &= report("vcache16", g.down(dvc, kc16.shape, np.float16)[:, pos].astype(np.float32), qkv[(nh + nkv) * hd:].reshape(nkv, hd).astype(np.float16).astype(np.float32), 1e-7)
    # qk_norm = 0 (Llama-style): rotation only
    dqkv, dkc, dvc = g.up(qkv), g.up(kc0), g.up(kc0)
    g.launch("qk_rope", nh + nkv, half, P(dqkv), P(dqn), P(dkn), P(dcs), P(dstate), nh, nkv, hd, 1e-6, P(dkc), P(dvc), maxseq, 0, 0)
    a, b = heads[:, :half], heads[:, half:]
    rot0 = np.concatenate([a * c - b * s, b * c + a * s], axis=1)
    ok &= report("qk_rope_nonorm", g.down(dqkv, qkv.shape)[: (nh + nkv) * hd].reshape(nh + nkv, hd), rot0, 1e-6)

    # silu_mul
    n = 6144
    gg = rng.standard_normal(n).astype(np.float32) * 4
    uu = rng.standard_normal(n).astype(np.float32)
    dg, du = g.up(gg), g.up(uu)
    g.launch("silu_mul", n // 256, 256, P(dg), P(du), n)
    ok &= report("silu_mul", g.down(dg, n), gg / (1 + np.exp(-gg)) * uu, 1e-5)

    # ternary: q8_to_t2 repack + matvec_t2
    for (M, K) in ((37, 2048), (21, 6144)):
        T = rng.integers(-1, 2, size=(M, K)).astype(np.float32)
        T[0, :128] = 0  # an all-zero group -> zero scales
        T[1, :32] = 0   # a zero leader block: takes its group's scale, flag stays clear
        gs = np.abs(rng.standard_normal((M, K // 128))).astype(np.float32) + 0.01
        W = T * np.repeat(gs, 128, axis=1)
        packed = quantize_matrix_q8_0_row_split(W)
        Wd = deq(packed, M, K)
        dW = g.up(np.frombuffer(packed, dtype=np.uint8))
        tstride = K // 4 + K // 16
        dT = g.alloc(M * tstride)
        dflag = g.up(np.zeros(1, np.uint32))
        nblk = M * K // 32
        g.launch("q8_to_t2", (nblk + 255) // 256, 256, P(dW), P(dT), M, K, K + K // 16, P(dflag))
        ok &= report(f"t2flag{K}", g.down(dflag, 1, np.uint32).astype(np.float32), np.zeros(1, np.float32), 0.5)
        x = rng.standard_normal(K).astype(np.float32)
        y0 = rng.standard_normal(M).astype(np.float32)
        dx, dy = g.up(x), g.up(y0)
        dstate, demb = g.up(np.array([3, 0], np.uint32)), g.alloc(K * 4)
        g.launch("embed_t2", (K + 255) // 256, 256, P(dT), tstride, P(dstate), K, P(demb))
        ok &= report(f"emb_t2_{K}", g.down(demb, K), Wd[3], 1e-6)
    # non-ternary must raise the flag
    W = rng.standard_normal((8, 2048)).astype(np.float32)
    dW = g.up(np.frombuffer(quantize_matrix_q8_0_row_split(W), dtype=np.uint8))
    dT, dflag = g.alloc(8 * 640), g.up(np.zeros(1, np.uint32))
    g.launch("q8_to_t2", 2, 256, P(dW), P(dT), 8, 2048, 2176, P(dflag))
    f = int(g.down(dflag, 1, np.uint32)[0])
    print(f"  {'PASS' if f == 3 else 'FAIL'} nonternary flag={f}")  # bit 0 not ternary, bit 1 not 128-grouped
    ok &= f == 3

    # argmax with ties (first index must win)
    for n in (151669, 1000, 5):
        v = rng.standard_normal(n).astype(np.float32)
        v[n // 3] = v[n // 2] = v[-1] = 9.0
        dv, dout = g.up(v), g.alloc(4)
        g.launch("argmax", 1, 1024, P(dv), n, P(dout))
        got = int(g.down(dout, 1, np.uint32)[0])
        good = got == int(np.argmax(v))
        print(f"  {'PASS' if good else 'FAIL'} argmax{n} got={got} want={int(np.argmax(v))}")
        ok &= good

    # sample_tp: GPU temperature + top-p sampling == the CPU sample_top_p (shared/math.asm), token
    # and RNG state, over random distributions (NumPy model of the exact f32 op sequence)
    def f32(x):
        return np.float32(x)

    def fma32(a, b, c):   # a*b is exact in f64; the f64 add + f32 round double-rounds only in rare ties
        return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(np.float32)

    def cpu_exp(y):       # fast_expf_avx2
        lo, hi = f32(-87.3365447504000), f32(88.3762626647949)
        mask = y >= lo
        y1 = np.minimum(np.maximum(y, lo), hi)
        k = np.rint((y1 * f32(1.4426950408889634)).astype(np.float32)).astype(np.float32)
        r = fma32(-k, np.full_like(k, f32(0.693359375)), y1)
        r = fma32(-k, np.full_like(k, f32(-0.000212194440)), r)
        pc = np.full_like(r, f32(0.0013888889225199819))
        for c in (0.008333333767950535, 0.0416666679084301, 0.1666666716337204, 0.5, 1.0, 1.0):
            pc = fma32(pc, r, np.full_like(r, f32(c)))
        scale = ((k.astype(np.int32) + 127) << 23).astype(np.int32).view(np.float32)
        return np.where(mask, (pc * scale).astype(np.float32), f32(0))

    def seqsum(v):        # float32, strictly in order
        return np.cumsum(v.astype(np.float32), dtype=np.float32)[-1] if len(v) else f32(0)

    def cpu_sample(logits, temp, topp, state):
        n = len(logits)
        inv_t = f32(1) / f32(temp)
        x = (logits * inv_t).astype(np.float32)
        e = cpu_exp((x - x.max()).astype(np.float32))
        n8 = n // 8
        s = [seqsum(e[j:8 * n8:8]) for j in range(8)]
        t = [f32(s[k] + s[k + 4]) for k in range(4)]
        tot = f32(f32(t[0] + t[1]) + f32(t[2] + t[3]))
        for v in e[8 * n8:]:
            tot = f32(tot + v)
        inv = f32(1) / tot
        pr = (e * inv).astype(np.float32)
        thr = f32(pr.max() * (f32(1) - f32(topp)))
        kept = np.nonzero(pr >= thr)[0]
        ks = seqsum(pr[kept])
        M64 = (1 << 64) - 1
        x64 = state
        x64 ^= x64 >> 12
        x64 = (x64 ^ (x64 << 25)) & M64
        x64 ^= x64 >> 27
        u = f32(f32(((x64 * 0x2545F4914F6CDD1D) & M64) >> 40) * f32(2.0 ** -24))
        target = f32(u * ks)
        cum = np.cumsum(pr[kept], dtype=np.float32)
        hit = np.nonzero(cum >= target)[0]
        return int(kept[hit[0]] if len(hit) else kept[-1]), x64

    bad = 0
    trials = 0
    for n in (151936, 151669, 1000, 37):
        dl, dP, dI, dout = g.alloc(4 * n), g.alloc(4 * n), g.alloc(4 * n), g.alloc(4)
        for trial in range(40 if n > 1000 else 60):
            kind = trial % 4
            v = rng.standard_normal(n).astype(np.float32) * f32([3.0, 8.0, 0.3, 15.0][kind])
            if kind == 3:
                v[rng.integers(0, n, 3)] = v.max()          # ties at the top
            temp = float(f32([0.7, 1.0, 0.3, 1.3][trial % 4]))
            topp = float(f32([0.8, 0.95, 0.5, 0.9, 0.999][trial % 5]))
            state = int(rng.integers(1, 2 ** 63))
            cfg = np.zeros(4, np.float32)
            cfg[0], cfg[1] = f32(1) / f32(temp), f32(1) - f32(topp)
            raw = bytearray(cfg.tobytes()) + bytearray(8)
            raw[8:12] = (1).to_bytes(4, "little")
            raw[16:24] = state.to_bytes(8, "little")
            dcfg = g.up(np.frombuffer(bytes(raw), np.uint8))
            chk(cu.cuMemcpyHtoD_v2(C.c_uint64(dl), v.ctypes.data_as(C.c_void_p), C.c_size_t(4 * n)), "HtoD")
            g.launch("sample_tp", 1, 1024, P(dl), n, P(dcfg), P(dout), P(dP), P(dI))
            got = int(g.down(dout, 1, np.uint32)[0])
            gstate = int(g.down(dcfg, 3, np.uint64)[2])
            want, wstate = cpu_sample(v, temp, topp, state)
            trials += 1
            if got != want or gstate != wstate:
                bad += 1
                if bad <= 5:
                    print(f"  FAIL sample_tp n={n} trial={trial} got {got} want {want} state ok={gstate == wstate}")
    print(f"  {'PASS' if not bad else 'FAIL'} sample_tp == CPU sample_top_p (token + RNG): {trials - bad}/{trials}")
    ok &= bad == 0
    # disabled: argmax result untouched
    dcfg0 = g.up(np.zeros(8, np.uint32))
    dvv = g.up(np.arange(1000, dtype=np.float32))
    dres = g.up(np.array([123456], np.uint32))
    g.launch("sample_tp", 1, 1024, P(dvv), 1000, P(dcfg0), P(dres), P(g.alloc(4000)), P(g.alloc(4000)))
    keep = int(g.down(dres, 1, np.uint32)[0]) == 123456
    print(f"  {'PASS' if keep else 'FAIL'} sample_tp disabled leaves the argmax token")
    ok &= keep
    if os.environ.get("SAMPLE_BENCH"):
        import time
        n = 151936
        dl, dP, dI, dout = g.up(rng.standard_normal(n).astype(np.float32) * 3), g.alloc(4 * n), g.alloc(4 * n), g.alloc(4)
        raw = bytearray(np.array([1 / 0.7, 0.2], np.float32).tobytes()) + bytearray(16)
        raw[8:12] = (1).to_bytes(4, "little"); raw[16:24] = (42).to_bytes(8, "little")
        dcfg = g.up(np.frombuffer(bytes(raw), np.uint8))
        for _ in range(5):
            g.launch("sample_tp", 1, 1024, P(dl), n, P(dcfg), P(dout), P(dP), P(dI))
        t0 = time.perf_counter()
        for _ in range(100):
            g.launch("sample_tp", 1, 1024, P(dl), n, P(dcfg), P(dout), P(dP), P(dI))
        print(f"  sample_tp: {(time.perf_counter() - t0) * 1e4:.1f} us per call incl. launch+sync (n={n})")

    # ---------------- int8 activation path ----------------
    def cpu_quant(v):
        """CPU FAST_Q8 quantization (f32 semantics), returns (q int8 linear, scales)."""
        b = v.astype(np.float32).reshape(-1, 32)
        amax = np.max(np.abs(b), axis=1).astype(np.float32)
        sc = (amax * np.float32(0.007874015748031496)).astype(np.float32)
        inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
        q = np.clip(np.rint((b * inv[:, None]).astype(np.float32)), -127, 127).astype(np.int8)
        return q.reshape(-1), sc

    perm = np.array([(j >> 4) * 16 + (j & 3) * 4 + ((j & 15) >> 2) for j in range(32)])

    def interleave(q):
        out = np.empty_like(q).reshape(-1, 32)
        out[:, perm] = q.reshape(-1, 32)
        return out.reshape(-1)

    def deinterleave(qi):
        return qi.reshape(-1, 32)[:, perm].reshape(-1)

    def check_q(name, dq, ds, n, ref_vals, exact=True):
        global_ok = True
        qg = deinterleave(g.down(dq, n, np.int8))
        sg = g.down(ds, n // 32)
        qr, sr = cpu_quant(ref_vals)
        if exact:
            good = np.array_equal(qg, qr) and np.array_equal(sg, sr)
            detail = f"q_mismatch={int(np.sum(qg != qr))} s_maxdiff={np.max(np.abs(sg - sr)):.1e}"
        else:
            good = np.max(np.abs(qg.astype(int) - qr.astype(int))) <= 1 and np.allclose(sg, sr, rtol=1e-5)
            detail = f"max|dq|={np.max(np.abs(qg.astype(int) - qr.astype(int)))}"
        print(f"  {'PASS' if good else 'FAIL'} {name:10s} {detail}")
        return good

    n = 2048
    xs_ = rng.standard_normal(n).astype(np.float32)
    w = rng.standard_normal(n).astype(np.float32)
    dxs_, dw, dq, ds = g.up(xs_), g.up(w), g.alloc(6144), g.alloc(6144 // 32 * 4)
    g.launch("rmsnorm_q", 1, 256, P(dxs_), P(dw), P(dq), P(ds), n, 1e-6)
    ref = (xs_ / np.sqrt(np.mean(xs_.astype(np.float64) ** 2) + 1e-6) * w).astype(np.float32)
    ok &= check_q("rmsnorm_q", dq, ds, n, ref, exact=False)

    n = 6144
    gg = (rng.standard_normal(n) * 3).astype(np.float32)
    uu = rng.standard_normal(n).astype(np.float32)
    dg, du = g.up(gg), g.up(uu)
    g.launch("silu_q", n // 256, 256, P(dg), P(du), P(dq), P(ds), n)
    ok &= check_q("silu_q", dq, ds, n, (gg / (1 + np.exp(-gg)) * uu).astype(np.float32), exact=False)

    # matvec_t2q against an exact integer reference
    for (M, K) in ((37, 2048), (21, 6144)):
        T = rng.integers(-1, 2, size=(M, K)).astype(np.float32)
        gs = np.abs(rng.standard_normal((M, K // 128))).astype(np.float32) + 0.01
        W = T * np.repeat(gs, 128, axis=1)
        packed = quantize_matrix_q8_0_row_split(W)
        raw = np.frombuffer(packed, dtype=np.uint8).reshape(M, K + K // 16)
        wq = raw[:, :K].view(np.int8).astype(np.int64)
        wsc = raw[:, K:].copy().view("<f2").astype(np.float32)
        dW = g.up(np.frombuffer(packed, dtype=np.uint8))
        tstride = K // 4 + K // 16
        dT, dflag = g.alloc(M * tstride), g.up(np.zeros(1, np.uint32))
        g.launch("q8_to_t2", (M * K // 32 + 255) // 256, 256, P(dW), P(dT), M, K, K + K // 16, P(dflag))
        x = rng.standard_normal(K).astype(np.float32)
        q, sc = cpu_quant(x)
        dxq, dxsc = g.up(interleave(q)), g.up(sc)
        y0 = rng.standard_normal(M).astype(np.float32)
        dy = g.up(y0)
        g.mv_launch(M, P(dT), P(dxq), P(dxsc), P(dy), M, K, tstride, 1)
        dots = (wq.reshape(M, -1, 32) * q.astype(np.int64).reshape(-1, 32)[None]).sum(axis=2)
        ref = y0 + (dots.astype(np.float64) * (wsc * sc[None, :]).astype(np.float64)).sum(axis=1)
        ok &= report(f"mv_t2q_{K}", g.down(dy, M), ref.astype(np.float32), 2e-6)

    # GQA-grouped attention (gqa 2 and 4) + quantizing combine
    for nh_, nkv_ in ((16, 8), (32, 8)):
        gqa = nh_ // nkv_
        maxseq = 256
        nch = maxseq // 64
        kc = rng.standard_normal((nkv_, maxseq, hd)).astype(np.float16).astype(np.float32)
        vc = rng.standard_normal((nkv_, maxseq, hd)).astype(np.float16).astype(np.float32)
        dkc, dvc = g.up(kc), g.up(vc)
        dkc16, dvc16 = g.up(kc.astype(np.float16)), g.up(vc.astype(np.float16))
        dpart, dout = g.alloc(nh_ * nch * 528), g.alloc(nh_ * hd * 4)
        scale = 1.0 / np.sqrt(hd)
        for pos in (0, 63, 64, 255):
            qh = (rng.standard_normal((nh_, hd)) * 3).astype(np.float32)
            dqh, dstate = g.up(qh), g.up(np.array([0, pos], np.uint32))
            ref = np.zeros((nh_, hd), np.float32)
            for h in range(nh_):
                kv = h // gqa
                s_ = kc[kv, : pos + 1] @ qh[h] * scale
                p_ = np.exp(s_ - s_.max()); p_ /= p_.sum()
                ref[h] = p_ @ vc[kv, : pos + 1]
            for kname, k_, v_ in (("attn_part_g", dkc, dvc), ("attn_part_g16", dkc16, dvc16)):
                g.launch(kname, nkv_ * nch, 128, P(dqh), P(k_), P(v_), P(dpart), P(dstate), maxseq, gqa, float(scale), nch)
                g.launch("attn_combine", nh_, 128, P(dpart), P(dout), P(dstate), nch, 6)
                ok &= report(f"{'A16' if '16' in kname else 'A32'}G{gqa}@{pos}", g.down(dout, (nh_, hd)), ref, 1e-5)
        g.launch("attn_combine_q", nh_, 128, P(dpart), P(dq), P(ds), P(dstate), nch, 6)
        ok &= check_q(f"comb_q{gqa}", dq, ds, nh_ * hd, ref.reshape(-1), exact=False)

    # ---------------- batched prefill (grid.y = token): bit-identical to per-token ----------------
    def same(name, got, ref):
        good = np.array_equal(got, ref)
        extra = "" if good else f" mismatches={int(np.sum(got != ref))}/{got.size}"
        print(f"  {'PASS' if good else 'FAIL'} {name:14s} bit-exact{extra}")
        return good

    N = 13
    # embed_t2
    K = 2048
    Tm = rng.integers(-1, 2, size=(50, K)).astype(np.float32)
    packed = quantize_matrix_q8_0_row_split(Tm * 0.01)
    dW = g.up(np.frombuffer(packed, dtype=np.uint8))
    tstride = K // 4 + K // 16
    dT, dflag = g.alloc(50 * tstride), g.up(np.zeros(1, np.uint32))
    g.launch("q8_to_t2", (50 * K // 32 + 255) // 256, 256, P(dW), P(dT), 50, K, K + K // 16, P(dflag))
    toks = rng.integers(0, 50, N).astype(np.uint32)
    st = np.stack([toks, np.arange(N, dtype=np.uint32) + 100], axis=1).astype(np.uint32)
    dst = g.up(st)
    db = g.alloc(N * K * 4)
    g.launch("embed_t2", ((K + 255) // 256, N), 256, P(dT), tstride, P(dst), K, P(db))
    ref = np.empty((N, K), np.float32)
    d1 = g.alloc(K * 4)
    for i in range(N):
        g.launch("embed_t2", (K + 255) // 256, 256, P(dT), tstride, P(dst + 8 * i), K, P(d1))
        ref[i] = g.down(d1, K)
    ok &= same("b_embed_t2", g.down(db, (N, K)), ref)

    # rmsnorm_q
    for n in (2048, 6144):
        xb = rng.standard_normal((N, n)).astype(np.float32)
        w = rng.standard_normal(n).astype(np.float32)
        dxb, dw = g.up(xb), g.up(w)
        dqb, dsb = g.alloc(N * n), g.alloc(N * n // 8)
        g.launch("rmsnorm_q", (1, N), 256, P(dxb), P(dw), P(dqb), P(dsb), n, 1e-6)
        dq1, ds1 = g.alloc(N * n), g.alloc(N * n // 8)
        for i in range(N):
            g.launch("rmsnorm_q", 1, 256, P(dxb + i * n * 4), P(dw), P(dq1 + i * n), P(ds1 + i * n // 8), n, 1e-6)
        ok &= same(f"b_rmsnorm_q{n}", g.down(dqb, N * n, np.int8), g.down(dq1, N * n, np.int8))
        ok &= same(f"b_rms_scale{n}", g.down(dsb, N * n // 32), g.down(ds1, N * n // 32))

    # matmul_t2q vs matvec_t2q, several N / M / K, acc and ldo != M
    for (M, K) in ((37, 2048), (21, 6144), (200, 2048), (130, 4096)):
        Tm = rng.integers(-1, 2, size=(M, K)).astype(np.float32)
        gs = np.abs(rng.standard_normal((M, K // 128))).astype(np.float32) + 0.01
        packed = quantize_matrix_q8_0_row_split(Tm * np.repeat(gs, 128, axis=1))
        dW = g.up(np.frombuffer(packed, dtype=np.uint8))
        tstride = K // 4 + K // 16
        dT, dflag = g.alloc(M * tstride), g.up(np.zeros(1, np.uint32))
        g.launch("q8_to_t2", (M * K // 32 + 255) // 256, 256, P(dW), P(dT), M, K, K + K // 16, P(dflag))
        for n_tok in (1, 8, 13, 70, 130):
            xq_all, xs_all = [], []
            for i in range(n_tok):
                q, sc = cpu_quant(rng.standard_normal(K).astype(np.float32))
                xq_all.append(interleave(q)); xs_all.append(sc)
            dxq, dxsc = g.up(np.concatenate(xq_all)), g.up(np.concatenate(xs_all))
            for acc in (0, 1):
                ldo = M + 3
                y0 = rng.standard_normal(n_tok * ldo).astype(np.float32)
                dyb, dy1 = g.up(y0), g.up(y0)
                g.launch("matmul_t2q", ((n_tok + 7) // 8, (M + 31) // 32), 256,
                         P(dT), P(dxq), P(dxsc), P(dyb), M, K, tstride, acc, n_tok, ldo)
                for i in range(n_tok):
                    g.mv_launch(M, P(dT), P(dxq + i * K), P(dxsc + i * K // 8),
                             P(dy1 + i * ldo * 4), M, K, tstride, acc)
                ok &= same(f"b_mm{M}x{K}n{n_tok}a{acc}", g.down(dyb, n_tok * ldo), g.down(dy1, n_tok * ldo))
                dym = g.up(y0)
                g.launch("matmul_t2q_mma", ((n_tok + 63) // 64, (M + 63) // 64), 128,
                         P(dT), P(dxq), P(dxsc), P(dym), M, K, tstride, acc, n_tok, ldo)
                ok &= report(f"mma{M}x{K}n{n_tok}a{acc}", g.down(dym, n_tok * ldo), g.down(dy1, n_tok * ldo), 1e-6)

    # qk_rope + attention + combine_q for N tokens at consecutive positions
    nh, nkv, hd, maxseq = 16, 8, 128, 256
    nch, gqa, mq = maxseq // 64, nh // nkv, (nh + 2 * nkv) * hd
    inv = 1e6 ** (-np.arange(hd // 2) * 2.0 / hd)
    ang = np.arange(maxseq)[:, None] * inv[None, :]
    dcs = g.up(np.concatenate([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32))
    dqn, dkn = g.up(rng.standard_normal(hd).astype(np.float32)), g.up(rng.standard_normal(hd).astype(np.float32))
    kc0 = rng.standard_normal((nkv, maxseq, hd)).astype(np.float32)
    for p0, kv16 in ((0, 0), (57, 0), (120, 1)):
        qkv = rng.standard_normal((N, mq)).astype(np.float32)
        st = np.stack([np.zeros(N, np.uint32), np.arange(N, dtype=np.uint32) + p0], axis=1).astype(np.uint32)
        dst = g.up(st)
        kc = kc0.astype(np.float16) if kv16 else kc0
        res = []
        for batched in (True, False):
            dqkv, dkc, dvc = g.up(qkv), g.up(kc), g.up(kc)
            dpart = g.alloc(N * nh * nch * 528)
            dqo, dso = g.alloc(N * nh * hd), g.alloc(N * nh * hd // 8)
            aname = "attn_part_g16" if kv16 else "attn_part_g"
            if batched:
                g.launch("qk_rope", (nh + nkv, N), hd // 2, P(dqkv), P(dqn), P(dkn), P(dcs), P(dst), nh, nkv, hd, 1e-6, P(dkc), P(dvc), maxseq, kv16, 1)
                g.launch(aname, (nkv * nch, N), 128, P(dqkv), P(dkc), P(dvc), P(dpart), P(dst), maxseq, gqa, float(1 / np.sqrt(hd)), nch)
                g.launch("attn_combine_q", (nh, N), 128, P(dpart), P(dqo), P(dso), P(dst), nch, 6)
            else:
                for i in range(N):  # all K/V first (batched order), then attention per token
                    g.launch("qk_rope", nh + nkv, hd // 2, P(dqkv + i * mq * 4), P(dqn), P(dkn), P(dcs), P(dst + 8 * i), nh, nkv, hd, 1e-6, P(dkc), P(dvc), maxseq, kv16, 1)
                for i in range(N):
                    g.launch(aname, nkv * nch, 128, P(dqkv + i * mq * 4), P(dkc), P(dvc), P(dpart), P(dst + 8 * i), maxseq, gqa, float(1 / np.sqrt(hd)), nch)
                    g.launch("attn_combine_q", nh, 128, P(dpart), P(dqo + i * nh * hd), P(dso + i * nh * hd // 8), P(dst + 8 * i), nch, 6)
            kdt = np.float16 if kv16 else np.float32
            res.append((g.down(dqkv, (N, mq)), g.down(dkc, kc.shape, kdt), g.down(dvc, kc.shape, kdt),
                        g.down(dqo, N * nh * hd, np.int8), g.down(dso, N * nh * hd // 32)))
        tag = f"@{p0}{'h' if kv16 else ''}"
        for nm, a_, b_ in zip(("qkv", "kc", "vc", "attn_q", "attn_s"), res[0], res[1]):
            ok &= same(f"b_{nm}{tag}", a_, b_)

    # flash-attention prefill vs float64 causal reference
    for nh_, nkv_, N_, p0, maxseq in ((16, 8, 13, 0, 256), (16, 8, 70, 57, 256), (32, 8, 40, 100, 256), (16, 8, 248, 1300, 2048)):
        gqa_ = nh_ // nkv_
        mq_ = (nh_ + 2 * nkv_) * hd
        qkv_ = rng.standard_normal((N_, mq_)).astype(np.float32)
        kc_ = rng.standard_normal((nkv_, maxseq, hd)).astype(np.float32)
        vc_ = rng.standard_normal((nkv_, maxseq, hd)).astype(np.float32)
        kc_[:, p0 + N_:] = np.nan  # rows not yet written must never leak in
        vc_[:, p0 + N_:] = np.nan
        st_ = np.stack([np.zeros(N_, np.uint32), np.arange(N_, dtype=np.uint32) + p0], axis=1).astype(np.uint32)
        dqkv_, dkc_, dvc_, dst_ = g.up(qkv_), g.up(kc_), g.up(vc_), g.up(st_)
        dout_ = g.alloc(N_ * nh_ * hd * 4)
        sc_ = 1.0 / np.sqrt(hd)
        tq = 32 // gqa_
        g.launch("attn_prefill", ((N_ + tq - 1) // tq, nkv_), 128, P(dqkv_), P(dkc_), P(dvc_), P(dout_), P(dst_),
                 maxseq, gqa_, float(sc_), N_, nh_)
        ref = np.zeros((N_, nh_, hd))
        for n_ in range(N_):
            L = p0 + n_ + 1
            for h in range(nh_):
                kv = h // gqa_
                s_ = kc_[kv, :L].astype(np.float64) @ qkv_[n_, h * hd:(h + 1) * hd] * sc_
                pr = np.exp(s_ - s_.max()); pr /= pr.sum()
                ref[n_, h] = pr @ vc_[kv, :L]
        ok &= report(f"attnpf{gqa_}n{N_}@{p0}", g.down(dout_, (N_, nh_, hd)), ref.astype(np.float32), 2e-6)
        # tensor-core version (f16 operands: ~1e-3 relative)
        dout2 = g.alloc(N_ * nh_ * hd * 4)
        tq2 = 64 // gqa_
        g.launch("attn_prefill_tc", ((N_ + tq2 - 1) // tq2, nkv_), 128, P(dqkv_), P(dkc_), P(dvc_), P(dout2), P(dst_),
                 maxseq, gqa_, float(sc_), N_, nh_)
        ok &= report(f"attntc{gqa_}n{N_}@{p0}", g.down(dout2, (N_, nh_, hd)), ref.astype(np.float32), 4e-3)
        # quantizing epilogue == quant_q of the f32 output (bit-exact)
        nq = N_ * nh_ * hd
        dqa, dsa, dqb, dsb = g.alloc(nq), g.alloc(nq // 8), g.alloc(nq), g.alloc(nq // 8)
        g.launch("quant_q", (nq + 255) // 256, 256, P(dout2), P(dqa), P(dsa), nq)
        g.launch("attn_prefill_tcq", ((N_ + tq2 - 1) // tq2, nkv_), 128, P(dqkv_), P(dkc_), P(dvc_), P(dqb), P(dst_),
                 maxseq, gqa_, float(sc_), N_, nh_, P(dsb))
        ok &= same(f"attntcq{gqa_}n{N_}@{p0}", np.concatenate([g.down(dqb, nq, np.int8).view(np.uint8), g.down(dsb, nq // 32).view(np.uint8)]),
                   np.concatenate([g.down(dqa, nq, np.int8).view(np.uint8), g.down(dsa, nq // 32).view(np.uint8)]))
    # ---------------- int8 KV cache (KV8 builds) ----------------
    def q8row(x):  # per-row int8 with scale amax/127 (kv_quant8 / attn_dec8 Q semantics)
        am = np.abs(x).max(axis=-1, keepdims=True).astype(np.float32)
        sc = (am * np.float32(0.007874015748031496)).astype(np.float32)
        inv = np.where(am > 0, np.float32(127.0) / np.where(am > 0, am, 1), 0).astype(np.float32)
        return np.clip(np.rint(x * inv), -127, 127).astype(np.int8), sc[..., 0]

    nh, nkv, hd, maxseq, N = 16, 8, 128, 512, 5
    mq = (nh + 2 * nkv) * hd
    qkv = (rng.standard_normal((N, mq)) * 2).astype(np.float32)
    st = np.stack([np.zeros(N, np.uint32), np.arange(N, dtype=np.uint32) + 300], axis=1).astype(np.uint32)
    dkc8, dvc8 = g.up(np.zeros((nkv, maxseq, hd), np.int8)), g.up(np.zeros((nkv, maxseq, hd), np.int8))
    dks, dvs = g.up(np.zeros((nkv, maxseq), np.float32)), g.up(np.zeros((nkv, maxseq), np.float32))
    g.launch("kv_quant8", (2 * nkv, N), 128, P(g.up(qkv)), P(dkc8), P(dvc8), P(dks), P(dvs), P(g.up(st)), nh, nkv, maxseq)
    kq, ksc = q8row(qkv[:, nh * hd:(nh + nkv) * hd].reshape(N, nkv, hd))
    vq, vsc = q8row(qkv[:, (nh + nkv) * hd:].reshape(N, nkv, hd))
    kc8g, ksg = g.down(dkc8, (nkv, maxseq, hd), np.int8), g.down(dks, (nkv, maxseq))
    good = (np.array_equal(kc8g[:, 300:300 + N], kq.transpose(1, 0, 2)) and np.array_equal(ksg[:, 300:300 + N], ksc.T)
            and np.array_equal(g.down(dvc8, (nkv, maxseq, hd), np.int8)[:, 300:300 + N], vq.transpose(1, 0, 2))
            and np.array_equal(g.down(dvs, (nkv, maxseq))[:, 300:300 + N], vsc.T))
    print(f"  {'PASS' if good else 'FAIL'} kv_quant8      bit-exact")
    ok &= good

    # attn_dec8 (+ combine, shift 8) and attn_prefill8 against float64 references on the int8 cache
    for nh_, nkv_ in ((16, 8), (32, 8)):
        gqa = nh_ // nkv_
        maxseq = 1024
        kc8 = rng.integers(-127, 128, (nkv_, maxseq, hd)).astype(np.int8)
        vc8 = rng.integers(-127, 128, (nkv_, maxseq, hd)).astype(np.int8)
        ks_ = (np.abs(rng.standard_normal((nkv_, maxseq))) * 0.02 + 0.001).astype(np.float32)
        vs_ = (np.abs(rng.standard_normal((nkv_, maxseq))) * 0.02 + 0.001).astype(np.float32)
        kf = kc8.astype(np.float64) * ks_[..., None]
        vf = vc8.astype(np.float64) * vs_[..., None]
        dk, dv, dks, dvs = g.up(kc8), g.up(vc8), g.up(ks_), g.up(vs_)
        scale = 1.0 / np.sqrt(hd)
        nch8 = maxseq // 256
        mq_ = (nh_ + 2 * nkv_) * hd
        for pos in (0, 255, 256, 700):
            qkv = (rng.standard_normal(mq_) * 3).astype(np.float32)
            qh = qkv[:nh_ * hd].reshape(nh_, hd)
            qq, qs = q8row(qh)
            dqkv, dstate = g.up(qkv), g.up(np.array([0, pos], np.uint32))
            dpart, dout = g.alloc(nh_ * nch8 * 528), g.alloc(nh_ * hd * 4)
            g.launch("attn_dec8", nkv_ * nch8, 256, P(dqkv), P(dk), P(dv), P(dks), P(dvs), P(dpart), P(dstate),
                     maxseq, gqa, float(scale), nch8)
            g.launch("attn_combine", nh_, 128, P(dpart), P(dout), P(dstate), nch8, 8)
            ref = np.zeros((nh_, hd))
            for h in range(nh_):
                kv = h // gqa
                s_ = kf[kv, :pos + 1] @ (qq[h].astype(np.float64) * qs[h]) * scale
                p_ = np.exp(s_ - s_.max()); p_ /= p_.sum()
                ref[h] = p_ @ vf[kv, :pos + 1]
            ok &= report(f"dec8G{gqa}@{pos}", g.down(dout, (nh_, hd)), ref.astype(np.float32), 2e-5)
        # prefill over the int8 cache: exact dequantized K/V (no Q quantization)
        N_, p0 = 40, 600
        qkv = (rng.standard_normal((N_, mq_)) * 3).astype(np.float32)
        st_ = np.stack([np.zeros(N_, np.uint32), np.arange(N_, dtype=np.uint32) + p0], axis=1).astype(np.uint32)
        dout = g.alloc(N_ * nh_ * hd * 4)
        tq = 32 // gqa
        g.launch("attn_prefill8", ((N_ + tq - 1) // tq, nkv_), 128, P(g.up(qkv)), P(dk), P(dv), P(dout), P(g.up(st_)),
                 maxseq, gqa, float(scale), N_, nh_, P(dks), P(dvs))
        ref = np.zeros((N_, nh_, hd))
        for n_ in range(N_):
            L = p0 + n_ + 1
            for h in range(nh_):
                kv = h // gqa
                s_ = kf[kv, :L] @ qkv[n_, h * hd:(h + 1) * hd] * scale
                p_ = np.exp(s_ - s_.max()); p_ /= p_.sum()
                ref[n_, h] = p_ @ vf[kv, :L]
        ok &= report(f"prefill8G{gqa}", g.down(dout, (N_, nh_, hd)), ref.astype(np.float32), 5e-6)  # + dequant rounding
        tq2 = 64 // gqa
        dout2 = g.alloc(N_ * nh_ * hd * 4)
        g.launch("attn_prefill_tc8", ((N_ + tq2 - 1) // tq2, nkv_), 128, P(g.up(qkv)), P(dk), P(dv), P(dout2), P(g.up(st_)),
                 maxseq, gqa, float(scale), N_, nh_, P(dks), P(dvs))
        ok &= report(f"attntc8G{gqa}", g.down(dout2, (N_, nh_, hd)), ref.astype(np.float32), 4e-3)
        nq = N_ * nh_ * hd
        dqa, dsa, dqb, dsb = g.alloc(nq), g.alloc(nq // 8), g.alloc(nq), g.alloc(nq // 8)
        g.launch("quant_q", (nq + 255) // 256, 256, P(dout2), P(dqa), P(dsa), nq)
        g.launch("attn_prefill_tcq8", ((N_ + tq2 - 1) // tq2, nkv_), 128, P(g.up(qkv)), P(dk), P(dv), P(dqb), P(g.up(st_)),
                 maxseq, gqa, float(scale), N_, nh_, P(dks), P(dvs), P(dsb))
        ok &= same(f"attntcq8G{gqa}", np.concatenate([g.down(dqb, nq, np.int8).view(np.uint8), g.down(dsb, nq // 32).view(np.uint8)]),
                   np.concatenate([g.down(dqa, nq, np.int8).view(np.uint8), g.down(dsa, nq // 32).view(np.uint8)]))

    x_ = (rng.standard_normal(13 * 2048) * 2).astype(np.float32)
    dq_, ds_ = g.alloc(x_.size), g.alloc(x_.size // 8)
    g.launch("quant_q", (x_.size + 255) // 256, 256, P(g.up(x_)), P(dq_), P(ds_), x_.size)
    ok &= check_q("quant_q", dq_, ds_, x_.size, x_, exact=True)

    # ---------------- matmul_t2q_mma3 (128-grouped weight scales, per-32 activations) ----------------
    for (M, K) in ((37, 2048), (200, 6144), (130, 4096)):
        Tm = rng.integers(-1, 2, size=(M, K)).astype(np.float32)
        Tm[3, 128:160] = 0  # zero leader block of a group
        gs = np.abs(rng.standard_normal((M, K // 128))).astype(np.float32) + 0.01
        packed = quantize_matrix_q8_0_row_split(Tm * np.repeat(gs, 128, axis=1))
        raw = np.frombuffer(packed, dtype=np.uint8).reshape(M, K + K // 16)
        wq = raw[:, :K].view(np.int8).astype(np.int64)
        wsc = raw[:, K:].copy().view("<f2").astype(np.float64).reshape(M, -1, 4).max(axis=2)  # group scale
        dW = g.up(np.frombuffer(packed, dtype=np.uint8))
        tstride = K // 4 + K // 16
        dT, dflag = g.alloc(M * tstride), g.up(np.zeros(1, np.uint32))
        g.launch("q8_to_t2", (M * K // 32 + 255) // 256, 256, P(dW), P(dT), M, K, K + K // 16, P(dflag))
        for n_tok in (1, 13, 130, 257):
            xq_all, xs_all, q_lin = [], [], []
            for i in range(n_tok):
                q, sc = cpu_quant((rng.standard_normal(K) * 2).astype(np.float32))
                xq_all.append(interleave(q)); xs_all.append(sc); q_lin.append(q)
            ql = np.stack(q_lin).astype(np.int64)                         # [n][K]
            xsb = np.stack(xs_all).astype(np.float64)                     # [n][K/32]
            dots = np.einsum("mbk,nbk->nmb", wq.reshape(M, -1, 32), ql.reshape(n_tok, -1, 32))
            wsb = np.repeat(wsc, 4, axis=1)                               # [M][K/32]
            for acc in (0, 1):
                ldo = M + 3
                y0 = rng.standard_normal(n_tok * ldo).astype(np.float32)
                dy = g.up(y0)
                g.launch("matmul_t2q_mma3", ((n_tok + 127) // 128, (M + 63) // 64), 256,
                         P(dT), P(g.up(np.concatenate(xq_all))), P(g.up(np.concatenate(xs_all))), P(dy),
                         M, K, tstride, acc, n_tok, ldo)
                ref = y0.reshape(n_tok, ldo).astype(np.float64) * acc
                ref[:, :M] += (dots * (wsb[None] * xsb[:, None, :])).sum(axis=2)
                ref = np.where(np.arange(ldo)[None] < M, ref, y0.reshape(n_tok, ldo))
                ok &= report(f"mma3_{M}x{K}n{n_tok}a{acc}", g.down(dy, n_tok * ldo).reshape(n_tok, ldo),
                             ref.astype(np.float32), 2e-6)

    # matmul_t2q_glu (gate/up + silu_q fused) == mma3 gate, mma3 up, silu_q (bit-exact)
    for (M, K, n_tok) in ((64, 2048, 13), (192, 2048, 130), (96, 4096, 257)):
        Tm = rng.integers(-1, 2, size=(2 * M, K)).astype(np.float32)
        gs = np.abs(rng.standard_normal((2 * M, K // 128))).astype(np.float32) * 0.05 + 0.001
        packed = quantize_matrix_q8_0_row_split(Tm * np.repeat(gs, 128, axis=1))
        tstride = K // 4 + K // 16
        dT, dflag = g.alloc(2 * M * tstride), g.up(np.zeros(1, np.uint32))
        g.launch("q8_to_t2", (2 * M * K // 32 + 255) // 256, 256, P(g.up(np.frombuffer(packed, dtype=np.uint8))), P(dT),
                 2 * M, K, K + K // 16, P(dflag))
        xq_all, xs_all = [], []
        for i in range(n_tok):
            q, sc = cpu_quant((rng.standard_normal(K) * 2).astype(np.float32))
            xq_all.append(interleave(q)); xs_all.append(sc)
        dxq, dxs = g.up(np.concatenate(xq_all)), g.up(np.concatenate(xs_all))
        dg_, du_ = g.alloc(n_tok * M * 4), g.alloc(n_tok * M * 4)
        grid = ((n_tok + 127) // 128, (M + 63) // 64)
        g.launch("matmul_t2q_mma3", grid, 256, P(dT), P(dxq), P(dxs), P(dg_), M, K, tstride, 0, n_tok, M)
        g.launch("matmul_t2q_mma3", grid, 256, P(dT + M * tstride), P(dxq), P(dxs), P(du_), M, K, tstride, 0, n_tok, M)
        dqa, dsa, dqb, dsb = g.alloc(n_tok * M), g.alloc(n_tok * M // 8), g.alloc(n_tok * M), g.alloc(n_tok * M // 8)
        g.launch("silu_q", (n_tok * M + 255) // 256, 256, P(dg_), P(du_), P(dqa), P(dsa), n_tok * M)
        g.launch("matmul_t2q_glu", ((n_tok + 127) // 128, M // 32), 256, P(dT), P(dxq), P(dxs), P(dqb), M, K, tstride, 0,
                 n_tok, M, P(dsb))
        ok &= same(f"glu{M}x{K}n{n_tok}", np.concatenate([g.down(dqb, n_tok * M, np.int8).view(np.uint8), g.down(dsb, n_tok * M // 32).view(np.uint8)]),
                   np.concatenate([g.down(dqa, n_tok * M, np.int8).view(np.uint8), g.down(dsa, n_tok * M // 32).view(np.uint8)]))

    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
