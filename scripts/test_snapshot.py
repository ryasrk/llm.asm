#!/usr/bin/env python3
"""
KV-cache snapshot tests for the --serve engine (SAVE <path> / LOAD <path>).

  python3 scripts/test_snapshot.py                    # every build in build/ that exists
  python3 scripts/test_snapshot.py --bins asm-llm     # one build
  python3 scripts/test_snapshot.py --bench 2000       # + snapshot size, SAVE / LOAD time vs prefill

For each build: engine A runs a first request, SAVEs, then runs a follow-up request whose prompt
extends the cached tokens (an agent turn: previous context + tool output). Engine B is a fresh
process that LOADs the snapshot and runs the same follow-up. The follow-up's prefix-cache hit, its
generated tokens (greedy, then sampled with logprobs) and its next-token logits (--dump-logits,
raw f32 bytes) must be bit-identical. Negative tests: nonexistent path, wrong model (header hash,
and a real snapshot of another model when one is at hand), wrong KV format (header field, and a
snapshot of another GPU build), truncated / extended / corrupted files, bad magic, too long for
the context; the engine must answer "X ..." and keep serving.

GPU engines run under `flock -s ~/LLM/.gpu.lock` (shared, one lock per engine process; the --bench
timing engines take it exclusive; --no-lock when the caller already holds it, e.g. from regress.py).
Snapshots and logits go to build/ (not /tmp).
"""
import argparse, os, random, shutil, struct, subprocess, sys, tempfile, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOCK = os.path.expanduser("~/LLM/.gpu.lock")
GPU_BINS = ("asm-llm-gpu", "asm-llm-gpu-kv8", "asm-llm-gpu-kv16")
FMT = {"asm-llm": 0, "asm-llm-ref": 0, "asm-llm-gpu": 0, "asm-llm-gpu-kv16": 1, "asm-llm-gpu-kv8": 2}


THREADS = 4
LOCKED = True                                   # wrap GPU engines in flock (off: --no-lock)


class Engine:
    def __init__(self, binary, model, ctx, dump=None, exclusive=False):
        cmd = [binary, "-m", model, "--serve", "-c", str(ctx), "-t", str(THREADS)]
        if dump:
            cmd += ["--dump-logits", dump]
        if os.path.basename(binary) in GPU_BINS and LOCKED:
            cmd = ["flock"] + ([] if exclusive else ["-s"]) + [LOCK] + cmd   # shared: correctness only
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, bufsize=1)
        line = self.p.stdout.readline()
        if not line.startswith("READY"):
            raise RuntimeError(f"engine failed to start: {line!r} {self.p.stderr.read()[-400:]}")
        self.max_seq = int(line.split()[1])

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def cmd(self, s):
        self.send(s)
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited")
        return line.split()

    def gen(self, ids, max_tokens=12, temp=0, top_p=1000, seed=1, lp=0):
        self.p.stdin.write(f"G {max_tokens} {temp} {top_p} {seed} 1000 {lp} 0 {len(ids)}\n"
                           + ",".join(map(str, ids)) + "\n")
        self.p.stdin.flush()
        cached, toks, lines = None, [], []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            f = line.split()
            if f[0] == "P":
                cached = int(f[1])
            elif f[0] == "T":
                toks.append(int(f[1]))
                lines.append(line)
            elif f[0] == "E":
                return dict(cached=cached, toks=toks, lines=lines, reason=f[1], n_gen=int(f[2]),
                            prefill_us=int(f[3]), decode_us=int(f[4]))
            elif f[0] == "X":
                raise RuntimeError("rejected: " + line)

    def close(self):
        try:
            self.p.stdin.write("Q\n")
            self.p.stdin.flush()
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


def prompt(n, seed):
    r = random.Random(seed)
    return [r.randrange(1000, 30000) for _ in range(n)]


class Checks:
    def __init__(self):
        self.res = []

    def __call__(self, name, ok, detail=""):
        self.res.append((name, ok))
        print(f"  {'PASS' if ok else 'FAIL'} {name:44s} {detail}")


def read(p):
    with open(p, "rb") as f:
        return f.read()


def write(p, b):
    with open(p, "wb") as f:
        f.write(b)


def roundtrip(chk, bname, binary, model, tmp, ctx, n1):
    """SAVE in engine A, LOAD in a fresh engine B: the follow-up must be bit-identical."""
    snap, la, lb = (os.path.join(tmp, f"{bname}.{x}") for x in ("askv", "a.logits", "b.logits"))
    p1 = prompt(n1, 1)
    a = Engine(binary, model, ctx, dump=la)
    try:
        r1 = a.gen(p1, max_tokens=12)
        s = a.cmd(f"SAVE {snap}")
        cached = p1 + r1["toks"][:max(r1["n_gen"] - 1, 0)]
        chk(f"{bname}/save", s[0] == "SAVED" and int(s[1]) == len(cached) and int(s[2]) == os.path.getsize(snap),
            " ".join(s))
        p2 = cached + prompt(37, 2)              # previous context + "tool output"
        ra = a.gen(p2, max_tokens=16)
        logits_a = read(la)
        rs_a = a.gen(p2 + ra["toks"][:-1] + prompt(5, 3), max_tokens=12, temp=700, top_p=900, seed=42, lp=4)
    finally:
        a.close()
    b = Engine(binary, model, ctx, dump=lb)
    try:
        s = b.cmd(f"LOAD {snap}")
        chk(f"{bname}/load", s[0] == "LOADED" and int(s[1]) == len(cached), " ".join(s))
        rb = b.gen(p2, max_tokens=16)
        logits_b = read(lb)
        rs_b = b.gen(p2 + ra["toks"][:-1] + prompt(5, 3), max_tokens=12, temp=700, top_p=900, seed=42, lp=4)
    finally:
        b.close()
    chk(f"{bname}/prefix_hit", ra["cached"] == rb["cached"] == len(cached), f"{ra['cached']} / {rb['cached']}")
    chk(f"{bname}/tokens_greedy", ra["toks"] == rb["toks"] and len(ra["toks"]) > 0, f"{len(ra['toks'])} tokens")
    chk(f"{bname}/logits_bitexact", logits_a == logits_b and len(logits_a) > 0, f"{len(logits_a)} bytes")
    chk(f"{bname}/tokens_sampled_lp", rs_a["lines"] == rs_b["lines"], f"{len(rs_a['lines'])} T lines with logprobs")
    return snap


def negatives(chk, bname, binary, model, tmp, ctx, snap, foreign):
    good = read(snap)
    hdr = bytearray(good[:128])
    n = struct.unpack_from("<Q", hdr, 56)[0]

    def patched(off, fmt, val):
        h = bytearray(good)
        struct.pack_into(fmt, h, off, val)
        return bytes(h)

    bad = os.path.join(tmp, f"{bname}.bad.askv")
    cases = [
        ("nonexistent", None, "cannot open"),
        ("empty_file", b"", "truncated"),
        ("header_only_part", good[:64], "truncated"),
        ("truncated", good[:-100], "truncated"),
        ("extended", good + b"\0" * 8, "truncated"),
        ("bad_magic", patched(0, "<I", 0x12345678), "not a KV snapshot"),
        ("bad_version", patched(4, "<I", 99), "not a KV snapshot"),
        ("wrong_model_hash", patched(48, "<Q", struct.unpack_from("<Q", hdr, 48)[0] ^ 0x10), "different model"),
        ("wrong_model_dims", patched(24, "<I", struct.unpack_from("<I", hdr, 24)[0] + 1), "different model"),
        ("wrong_kv_format", patched(8, "<I", (FMT[bname] + 1) % 3), "KV format"),
        ("too_long", patched(56, "<Q", 1 << 40), "does not fit"),
        ("n_mismatch", patched(56, "<Q", max(n - 1, 0)), "truncated"),
        ("reserved_nonzero", patched(100, "<I", 1), "not a KV snapshot"),
        ("corrupt_kv", good[:-7] + bytes([good[-7] ^ 1]) + good[-6:], "checksum"),
        ("corrupt_token", patched(128, "<I", 1 << 30), "token id"),
        ("bad_checksum", patched(72, "<Q", struct.unpack_from("<Q", hdr, 72)[0] ^ 1), "checksum"),
    ]
    for fb, fpath in foreign:
        cases.append((f"foreign_{fb}", read(fpath), "different model" if fb.startswith("model") else "KV format"))
    e = Engine(binary, model, ctx)
    try:
        ids = prompt(40, 9)
        e.gen(ids, max_tokens=4)
        for name, data, want in cases:
            path = os.path.join(tmp, "does-not-exist", "x.askv")
            if data is not None:
                write(bad, data)
                path = bad
            s = e.cmd(f"LOAD {path}")
            msg = " ".join(s)
            ok = s[0] == "X" and want in msg
            r = e.gen(ids, max_tokens=4)          # still serving; header errors keep the cache
            dropped = want in ("checksum",)
            ok = ok and r["cached"] == (0 if dropped else len(ids) - 1)
            chk(f"{bname}/neg_{name}", ok, msg[:70] + f" | next P {r['cached']}")
            e.gen(ids, max_tokens=4)
        for c in ("LOAD", "SAVE", "LOAD ", "SAVE "):
            s = e.cmd(c)
            chk(f"{bname}/neg_cmd_{c.strip().lower()}{'_sp' if c.endswith(' ') else ''}", s[0] == "X", " ".join(s))
        s = e.cmd(f"SAVE {os.path.join(tmp, 'does-not-exist', 'x.askv')}")
        chk(f"{bname}/neg_save_unwritable", s[0] == "X" and "cannot create" in " ".join(s), " ".join(s))
        e.gen(ids, max_tokens=2)
    finally:
        e.close()
    if os.path.exists(bad):
        os.remove(bad)


def bench(binary, model, tmp, ctx, n):
    snap = os.path.join(tmp, "bench.askv")
    ids = prompt(n, 7)
    a = Engine(binary, model, ctx, exclusive=True)   # timing: exclusive lock
    try:
        a.gen(ids[:8], max_tokens=1)            # warm-up
        a.send("R")
        pf = a.gen(ids, max_tokens=1)["prefill_us"]
        a.send("R")
        pf2 = a.gen(ids, max_tokens=1)["prefill_us"]
        s = a.cmd(f"SAVE {snap}")
    finally:
        a.close()
    b = Engine(binary, model, ctx, exclusive=True)
    try:
        loads = []
        for _ in range(3):
            l = b.cmd(f"LOAD {snap}")
            loads.append(int(l[3]))
        r = b.gen(ids + [1000], max_tokens=1)
    finally:
        b.close()
    os.remove(snap)
    return dict(n=int(s[1]), bytes=int(s[2]), save_us=int(s[3]), load_us=min(loads), loads=loads,
                prefill_us=min(pf, pf2), cached=r["cached"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bins", default=",".join(("asm-llm", "asm-llm-ref") + GPU_BINS))
    ap.add_argument("--cpu-model", default=os.path.join(ROOT, "models", "smollm2-135m-q8_0.asmbin"))
    ap.add_argument("--gpu-model", default=os.path.join(ROOT, "models", "tb17-q8_0-yarn.asmbin"))
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--n1", type=int, default=300, help="first prompt length (> one GPU prefill batch)")
    ap.add_argument("--bench", type=int, default=0, help="prefix length for the SAVE / LOAD vs prefill timing")
    ap.add_argument("--skip-neg", action="store_true")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads per engine (spinning pools hate oversubscription)")
    ap.add_argument("--no-lock", action="store_true",
                    help="do not take ~/LLM/.gpu.lock per GPU engine (the caller already holds it)")
    a = ap.parse_args()
    global THREADS, LOCKED
    THREADS, LOCKED = a.threads, not a.no_lock
    bins = [b for b in a.bins.split(",") if os.path.exists(os.path.join(ROOT, "build", b))]
    if not bins:
        sys.exit("no engine binaries in build/")
    chk = Checks()
    tmp = tempfile.mkdtemp(dir=os.path.join(ROOT, "build"))
    snaps = {}
    try:
        for b in bins:
            model = a.gpu_model if b in GPU_BINS else a.cpu_model
            if not os.path.exists(model):
                print(f"{b}: model {model} not found, skipped")
                continue
            print(f"{b} ({os.path.basename(model)})")
            snaps[b] = roundtrip(chk, b, os.path.join(ROOT, "build", b), model, tmp, a.ctx, a.n1)
        for b in snaps:                         # same model + KV format, other memory layout / device
            for o in snaps:
                if o != b and (o in GPU_BINS) == (b in GPU_BINS) and FMT[o] == FMT[b]:
                    model = a.gpu_model if b in GPU_BINS else a.cpu_model
                    e = Engine(os.path.join(ROOT, "build", b), model, a.ctx)
                    try:
                        s = e.cmd(f"LOAD {snaps[o]}")
                        resaved = os.path.join(tmp, "resaved.askv")
                        e.cmd(f"SAVE {resaved}")        # LOAD + SAVE through another layout: same bytes
                        same = read(resaved) == read(snaps[o])
                        r = e.gen(prompt(a.n1, 1) + [1000], max_tokens=2)
                    finally:
                        e.close()
                    chk(f"{b}/cross_load_{o}", s[0] == "LOADED" and same and r["cached"] == a.n1,
                        f"{' '.join(s)} | re-SAVE identical {same} | next P {r['cached']}")
        for b in snaps if not a.skip_neg else ():
            model = a.gpu_model if b in GPU_BINS else a.cpu_model
            print(f"{b}: invalid snapshots")
            foreign = []
            for o, p in snaps.items():          # snapshots of the other model / another KV format
                if (o in GPU_BINS) != (b in GPU_BINS) and FMT[o] == FMT[b]:
                    foreign.append((f"model_{o}", p))
                elif (o in GPU_BINS) == (b in GPU_BINS) and FMT[o] != FMT[b]:
                    foreign.append((f"format_{o}", p))
            negatives(chk, b, os.path.join(ROOT, "build", b), model, tmp, a.ctx, snaps[b], foreign)
        if a.bench:
            print(f"\nbench: {a.bench}-token prefix (LOAD from the page cache; best of 3)")
            print(f"  {'build':18s} {'snapshot':>10s} {'B/token':>8s} {'SAVE ms':>8s} {'LOAD ms':>8s} "
                  f"{'prefill ms':>10s} {'speedup':>8s}")
            for b in snaps:
                model = a.gpu_model if b in GPU_BINS else a.cpu_model
                r = bench(os.path.join(ROOT, "build", b), model, tmp, a.ctx, a.bench)
                print(f"  {b:18s} {r['bytes'] / 2**20:8.1f}MB {r['bytes'] // r['n']:8d} {r['save_us'] / 1e3:8.1f} "
                      f"{r['load_us'] / 1e3:8.1f} {r['prefill_us'] / 1e3:10.1f} {r['prefill_us'] / r['load_us']:7.2f}x"
                      f"   (prefix hit {r['cached']}, LOAD runs {[x // 1000 for x in r['loads']]} ms)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    bad = [n for n, ok in chk.res if not ok]
    print(f"\n{len(chk.res) - len(bad)}/{len(chk.res)} snapshot checks passed" + (f"; failed: {bad}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
