#!/usr/bin/env python3
"""GPU-side probes for Temper. Always run as a subprocess (fresh CUDA context, crash isolation):

  probe.py resources --scripts DIR --ptx A.ptx B.inc
  probe.py hidden    --scripts DIR --base A.ptx B.inc --cand A.ptx C.inc --kernel K --seed S --cases N
  probe.py bench     --scripts DIR --base ... --cand ... --kernel K --rounds R

Prints one JSON object on stdout. `--scripts` is the trusted (judge) copy of scripts/, used for
the CUDA loader, the event timer and the Q8_0 quantizer; nothing here is editable by a proposer.
"""
import argparse
import ctypes as C
import json
import os
import re
import sys

import numpy as np

# ----------------------------------------------------------------------------------------------
# helpers shared with scripts/test_ptx.py (re-implemented here so the judge does not depend on
# functions nested inside test_ptx.main)

PERM = np.array([(j >> 4) * 16 + (j & 3) * 4 + ((j & 15) >> 2) for j in range(32)])


def cpu_quant(v):
    b = v.astype(np.float32).reshape(-1, 32)
    amax = np.max(np.abs(b), axis=1).astype(np.float32)
    sc = (amax * np.float32(0.007874015748031496)).astype(np.float32)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.clip(np.rint((b * inv[:, None]).astype(np.float32)), -127, 127).astype(np.int8)
    return q.reshape(-1), sc


def interleave(q):
    out = np.empty_like(q).reshape(-1, 32)
    out[:, PERM] = q.reshape(-1, 32)
    return out.reshape(-1)


def entries(text):
    return re.findall(r"\.visible\s+\.entry\s+(\w+)\s*\(", text)


class Env:
    def __init__(self, scripts):
        sys.path.insert(0, scripts)
        import test_ptx as tp  # noqa: E402
        from export_weights import quantize_matrix_q8_0_row_split as q8  # noqa: E402
        import bench_kernels as bk  # noqa: E402
        self.tp, self.q8, self.bk = tp, q8, bk
        self.P = tp.P

    def gpu(self, ptx):
        return self.tp.GPU(ptx)


# ----------------------------------------------------------------------------------------------
# resources

ATTR = {"max_threads": 0, "shared": 1, "const": 2, "local": 3, "regs": 4}


def resources(env, ptx):
    g = env.gpu(ptx)
    names = entries(open(ptx[-1]).read())
    out = {}
    for n in names:
        f = g.f(n)
        d = {}
        for k, a in ATTR.items():
            v = C.c_int()
            env.tp.chk(env.tp.cu.cuFuncGetAttribute(C.byref(v), a, f), "attr")
            d[k] = v.value
        out[n] = d
    for n in names:  # declared launch geometry (geometry contract), if any
        p_, sz = C.c_uint64(), C.c_size_t()
        if env.tp.cu.cuModuleGetGlobal_v2(C.byref(p_), C.byref(sz), g.mod, (n + "_geom").encode()) == 0:
            out[n]["geom"] = list(g.geom(n))
    return out


# ----------------------------------------------------------------------------------------------
# kernel specs: inputs + launch, identical for base and candidate. Each case returns a list of
# (label, base_bytes, cand_bytes, init_bytes, kind) where kind says how to compare.

class Case:
    def __init__(self, env, gb, gc, rng):
        self.env, self.gb, self.gc, self.rng, self.P = env, gb, gc, rng, env.P

    def t2(self, M, K, scale=1.0, bench=False):
        """Upload a ternary matrix with 128-group-constant scales and repack it with the BASE
        q8_to_t2 (both kernels then read identical packed weights)."""
        g = self.gb
        ts = K // 4 + K // 16
        if bench:  # timing only: random codes, sane f16 scales (0x2000 ~ 0.0078)
            raw = self.rng.integers(0, 256, (M, ts), dtype=np.uint8)
            raw[:, K // 4:] = np.frombuffer(np.full(K // 32, 0x2000, np.uint16).tobytes(), np.uint8)
            return g.up(raw.reshape(-1)), ts
        Tm = self.rng.integers(-1, 2, size=(M, K)).astype(np.float32)
        gs = (np.abs(self.rng.standard_normal((M, K // 128))) * scale + 0.001 * scale).astype(np.float32)
        packed = self.env.q8(Tm * np.repeat(gs, 128, axis=1))
        dT, dflag = g.alloc(M * ts), g.up(np.zeros(1, np.uint32))
        g.launch("q8_to_t2", (M * K // 32 + 255) // 256, 256, self.P(g.up(np.frombuffer(packed, dtype=np.uint8))),
                 self.P(dT), M, K, K + K // 16, self.P(dflag))
        return dT, ts

    def acts(self, n, K, mul=2.0):
        xq, xs = [], []
        for _ in range(n):
            q, s = cpu_quant((self.rng.standard_normal(K) * mul).astype(np.float32))
            xq.append(interleave(q))
            xs.append(s)
        return self.gb.up(np.concatenate(xq)), self.gb.up(np.concatenate(xs))

    def pair(self, init):
        """Two device buffers with identical initial contents (+ a canary tail)."""
        init = np.ascontiguousarray(init)
        canary = self.rng.integers(0, 256, 256, dtype=np.uint8)
        blob = np.concatenate([init.view(np.uint8).reshape(-1), canary])
        return self.gb.up(blob), self.gb.up(blob), blob

    def down(self, p, blob):
        return self.gb.down(p, blob.size, np.uint8)


def spec_matvec(c, bench=False):
    shapes = ([(4096, 2048), (2048, 2048), (6144, 2048), (6144, 2048), (2048, 6144)] if bench else
              [(int(c.rng.integers(1, 320)), 512 * int(c.rng.integers(1, 17)))])
    runs, cmp_ = [], []
    for M, K in shapes:
        dT, ts = c.t2(M, K, bench=bench)
        dxq, dxs = c.acts(1, K)
        acc = 0 if bench else int(c.rng.integers(0, 2))
        y0 = c.rng.standard_normal(M).astype(np.float32)
        pb, pc, blob = c.pair(y0)
        args = lambda out: (c.P(dT), c.P(dxq), c.P(dxs), c.P(out), M, K, ts, acc)  # noqa: E731
        (rb, tb), (rc, tc) = c.gb.geom("matvec_t2q"), c.gc.geom("matvec_t2q")  # each module's declared geometry
        runs.append(((((M + rb - 1) // rb, 1), tb), args(pb), args(pc), (((M + rc - 1) // rc, 1), tc)))
        cmp_.append((f"M{M}K{K}a{acc}", pb, pc, blob, "f32"))
    return runs, cmp_


def spec_mma3(c, bench=False):
    shapes = ([(4096, 2048, 512), (2048, 2048, 512), (2048, 6144, 512)] if bench else
              [(int(c.rng.integers(1, 300)), 512 * int(c.rng.integers(1, 13)), int(c.rng.integers(1, 300)))])
    runs, cmp_ = [], []
    for M, K, n in shapes:
        dT, ts = c.t2(M, K, bench=bench)
        dxq, dxs = c.acts(n, K)
        acc = 0 if bench else int(c.rng.integers(0, 2))
        ldo = M + (0 if bench else int(c.rng.integers(0, 6)))
        y0 = c.rng.standard_normal(n * ldo).astype(np.float32)
        pb, pc, blob = c.pair(y0)
        args = lambda out: (c.P(dT), c.P(dxq), c.P(dxs), c.P(out), M, K, ts, acc, n, ldo)  # noqa: E731
        geo = ((n + 127) // 128, (M + 63) // 64), 256
        runs.append((geo, args(pb), args(pc)))
        cmp_.append((f"M{M}K{K}n{n}a{acc}l{ldo}", pb, pc, blob, "f32"))
    return runs, cmp_


def spec_glu(c, bench=False):
    shapes = ([(6144, 2048, 512)] if bench else
              [(32 * int(c.rng.integers(1, 13)), 512 * int(c.rng.integers(1, 9)), int(c.rng.integers(1, 300)))])
    runs, cmp_ = [], []
    for M, K, n in shapes:
        dT, ts = c.t2(2 * M, K, scale=0.05, bench=bench)
        dxq, dxs = c.acts(n, K)
        q0 = c.rng.integers(-128, 128, n * M, dtype=np.int8)
        s0 = c.rng.standard_normal(n * M // 32).astype(np.float32)
        qb, qc, qblob = c.pair(q0)
        sb, sc_, sblob = c.pair(s0)
        args = lambda q, s: (c.P(dT), c.P(dxq), c.P(dxs), c.P(q), M, K, ts, 0, n, M, c.P(s))  # noqa: E731
        geo = ((n + 127) // 128, M // 32), 256
        runs.append((geo, args(qb, sb), args(qc, sc_)))
        cmp_.append((f"M{M}K{K}n{n}", (qb, sb), (qc, sc_), (qblob, sblob), "q8"))
    return runs, cmp_


def spec_attn_tcq(c, bench=False):
    hd = 128
    cases = ([(16, 8, 256, 0), (16, 8, 256, 1792)] if bench else
             [((16, 8), (32, 8))[int(c.rng.integers(0, 2))] + (int(c.rng.integers(1, 257)), int(c.rng.integers(0, 1600)))])
    runs, cmp_ = [], []
    for nh, nkv, N, p0 in cases:
        gqa = nh // nkv
        maxseq = ((p0 + N + 255) // 256) * 256
        mq = (nh + 2 * nkv) * hd
        qkv = c.rng.standard_normal((N, mq)).astype(np.float32)
        kc = c.rng.standard_normal((nkv, maxseq, hd)).astype(np.float32)
        vc = c.rng.standard_normal((nkv, maxseq, hd)).astype(np.float32)
        kc[:, p0 + N:] = np.nan  # unwritten rows must never leak in
        vc[:, p0 + N:] = np.nan
        st = np.stack([np.zeros(N, np.uint32), np.arange(N, dtype=np.uint32) + p0], axis=1).astype(np.uint32)
        g = c.gb
        dqkv, dkc, dvc, dst = g.up(qkv), g.up(kc), g.up(vc), g.up(st)
        nq = N * nh * hd
        qb, qc, qblob = c.pair(c.rng.integers(-128, 128, nq, dtype=np.int8))
        sb, sc_, sblob = c.pair(c.rng.standard_normal(nq // 32).astype(np.float32))
        tq = 64 // gqa
        args = lambda q, s: (c.P(dqkv), c.P(dkc), c.P(dvc), c.P(q), c.P(dst), maxseq, gqa,  # noqa: E731
                             float(1 / np.sqrt(hd)), N, nh, c.P(s))
        geo = ((N + tq - 1) // tq, nkv), 128
        runs.append((geo, args(qb, sb), args(qc, sc_)))
        cmp_.append((f"nh{nh}N{N}@{p0}", (qb, sb), (qc, sc_), (qblob, sblob), "q8"))
    return runs, cmp_


SPECS = {
    "matvec_t2q": (spec_matvec, 200),
    "matmul_t2q_mma3": (spec_mma3, 20),
    "matmul_t2q_glu": (spec_glu, 20),
    "attn_prefill_tcq": (spec_attn_tcq, 20),
}


def compare(c, item):
    """-> dict(exact, rel, nan, untouched_ok) for one output."""
    label, pb, pc, blob, kind = item
    if kind == "f32":
        b8, c8 = c.down(pb, blob), c.down(pc, blob)
        n = (blob.size - 256) // 4
        bf, cf, f0 = (x[:n * 4].view(np.float32) for x in (b8, c8, blob))
        untouched = bf.view(np.uint32) == f0.view(np.uint32)  # cells the base never wrote
        ok_untouched = bool(np.array_equal(c8[n * 4:], blob[n * 4:]) and
                            np.array_equal(cf.view(np.uint32)[untouched], f0.view(np.uint32)[untouched]))
        exact = bool(np.array_equal(b8, c8))
        den = float(np.max(np.abs(bf[~untouched]))) if np.any(~untouched) else 1.0
        rel = float(np.max(np.abs(cf.astype(np.float64) - bf)) / max(den, 1e-30)) if not exact else 0.0
        nan = bool(np.isnan(cf[~untouched]).any() and not np.isnan(bf[~untouched]).any())
    else:  # int8 values + per-32 scales: compare dequantized
        (qb, sb), (qc, sc_), (qblob, sblob) = pb, pc, blob
        qb8, qc8, sb8, sc8 = c.down(qb, qblob), c.down(qc, qblob), c.down(sb, sblob), c.down(sc_, sblob)
        nq, ns = qblob.size - 256, (sblob.size - 256) // 4
        ok_untouched = bool(np.array_equal(qc8[nq:], qblob[nq:]) and np.array_equal(sc8[ns * 4:], sblob[ns * 4:]))
        exact = bool(np.array_equal(qb8, qc8) and np.array_equal(sb8, sc8))
        db = qb8[:nq].view(np.int8).reshape(-1, 32).astype(np.float64) * sb8[:ns * 4].view(np.float32)[:, None]
        dc = qc8[:nq].view(np.int8).reshape(-1, 32).astype(np.float64) * sc8[:ns * 4].view(np.float32)[:, None]
        rel = 0.0 if exact else float(np.nanmax(np.abs(dc - db)) / max(float(np.max(np.abs(db))), 1e-30))
        nan = bool(np.isnan(dc).any() and not np.isnan(db).any())
    return {"case": label, "exact": exact, "rel": rel, "nan": nan, "untouched_ok": ok_untouched}


def hidden(env, base, cand, kernel, seed, cases):
    gb, gc = env.gpu(base), env.gpu(cand)
    rng = np.random.default_rng(seed)
    c = Case(env, gb, gc, rng)
    spec, _ = SPECS[kernel]
    res = []
    for _ in range(cases):
        runs, cmps = spec(c)
        for r in runs:
            (grid, block), ab, ac = r[:3]
            cgrid, cblock = r[3] if len(r) > 3 else (grid, block)
            gb.launch(kernel, grid, block, *ab)
            gc.launch(kernel, cgrid, cblock, *ac)
        res += [compare(c, it) for it in cmps]
    return {"kernel": kernel, "cases": res,
            "exact": all(r["exact"] for r in res),
            "max_rel": max(r["rel"] for r in res),
            "nan": any(r["nan"] for r in res),
            "untouched_ok": all(r["untouched_ok"] for r in res)}


def free_mem(env):
    free, total = C.c_size_t(), C.c_size_t()
    env.tp.chk(env.tp.cu.cuMemGetInfo_v2(C.byref(free), C.byref(total)), "meminfo")
    return free.value


def l2_bytes(env):
    v = C.c_int()
    env.tp.cu.cuDeviceGetAttribute(C.byref(v), 38, 0)
    return v.value


def bench(env, base, cand, kernel, rounds, l2_mult=4):
    """Interleaved A/B timing. The inputs are replicated into enough independent sets that the
    working set exceeds l2_mult x L2, and calls rotate through them: every call reads from DRAM,
    as in the real engine (28 layers of distinct weights), instead of from a warm L2."""
    gb, gc = env.gpu(base), env.gpu(cand)
    c = Case(env, gb, gc, np.random.default_rng(0))
    spec, reps = SPECS[kernel]
    sets, used, target = [], 0, l2_mult * l2_bytes(env)
    while used < target and len(sets) < 64:
        f0 = free_mem(env)
        runs, _ = spec(c, bench=True)
        used += max(f0 - free_mem(env), 1 << 20)
        sets.append(runs)
    lb = [[env.bk.launcher(gb, kernel, *r[0], *r[1]) for r in runs] for runs in sets]
    lc = [[env.bk.launcher(gc, kernel, *(r[3] if len(r) > 3 else r[0]), *r[2]) for r in runs] for runs in sets]
    reps = max(reps, len(sets)) // len(sets) * len(sets)
    tm = env.bk.Timer()
    it = {"b": 0, "c": 0}

    def rot(ls, key):
        def f():
            for g in ls[it[key] % len(ls)]:
                g()
            it[key] += 1
        return f
    fb, fc = rot(lb, "b"), rot(lc, "c")
    tm.time(fb, 3)
    tm.time(fc, 3)
    tb, tc = [], []
    for r in range(rounds):
        order = ((fb, tb), (fc, tc)) if r % 2 == 0 else ((fc, tc), (fb, tb))
        for f, acc in order:
            acc.append(tm.time(f, reps) * 1000.0)  # us per call
    ratio = [b / x for b, x in zip(tb, tc)]
    return {"kernel": kernel, "base_us": tb, "cand_us": tc, "ratio": ratio,
            "median_ratio": float(np.median(ratio)), "win_frac": float(np.mean([r > 1 for r in ratio])),
            "base_med_us": float(np.median(tb)), "cand_med_us": float(np.median(tc)),
            "sets": len(sets), "working_set_mb": round(used / 2**20, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["resources", "hidden", "bench"])
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--ptx", nargs="+")
    ap.add_argument("--base", nargs="+")
    ap.add_argument("--cand", nargs="+")
    ap.add_argument("--kernel")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cases", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=12)
    a = ap.parse_args()
    env = Env(a.scripts)
    if a.mode == "resources":
        out = resources(env, a.ptx)
    elif a.mode == "hidden":
        out = hidden(env, a.base, a.cand, a.kernel, a.seed, a.cases)
    else:
        out = bench(env, a.base, a.cand, a.kernel, a.rounds)
    sys.stdout.write("\n@@JSON@@" + json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
