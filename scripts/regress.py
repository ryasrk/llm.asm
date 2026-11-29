#!/usr/bin/env python3
"""
End-to-end regression suite for the llm.asm inference binaries.

  python3 scripts/regress.py                 # run every check that has its inputs
  python3 scripts/regress.py --update        # re-record tests/golden.json (after an intended change)

Checks (each binary that exists in build/ is tested):
  golden   greedy token ids for fixed prompts == tests/golden.json (exact; per binary, since CPU
           and GPU builds round differently). A prompt longer than one prefill batch is included.
  prefill  GPU batched prefill vs the per-token path on the same prompt: KL of the last logits
           < 1e-3 and the same argmax (they differ only by int8 rounding noise, KL ~2e-4).
  ppl      wikitext-2 perplexity over a few 512-token chunks within --ppl-tol of the recorded value.
  kernels  scripts/test_ptx.py (GPU kernel unit tests).
  arch     scripts/test_arch.py (tied/untied, QK-norm, ternary, YaRN tiny models vs NumPy).
  snapshot scripts/test_snapshot.py (--serve SAVE / LOAD: bit-identical continuation after a restart,
           invalid snapshot files rejected).
  fuzz     scripts/fuzz_asmbin.py (corrupted model files never crash the loader); --fuzz to enable.
Exit status 0 only if every check that ran passed.
"""
import argparse, json, math, os, subprocess, sys, tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GOLDEN = os.path.join(ROOT, "tests", "golden.json")
PY = sys.executable

PROMPTS = {
    "chat_short": ["-p", "Explain how a CPU cache works.", "-n", "48"],
    "chat_think": ["-p", "What is 17 * 23?", "--think", "-n", "48"],
    "raw": ["--raw", "-p", "The quick brown fox", "-n", "32"],
    # > 256 tokens: the GPU prefill runs it as two batches
    "long": ["--raw", "--tokens", ",".join(str(1000 + (i * 7919) % 50000) for i in range(300)), "-n", "32"],
}


def run(binary, model, args, timeout=900):
    r = subprocess.run([binary, "-m", model, "--print-tokens", "-t", str(os.cpu_count()), *args],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{os.path.basename(binary)} {' '.join(args[:3])}: exit {r.returncode}\n{r.stderr[-500:]}")
    gen = [ln for ln in r.stderr.splitlines() if ln.startswith("GEN_TOKENS:")]
    return [int(x) for x in gen[0].split(":", 1)[1].split(",") if x] if gen else []


def lp(x):
    x = x.astype(np.float64)
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "tb17-q8_0-yarn.asmbin"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "models", "tb17-q2", "tokenizer.json"))
    ap.add_argument("--wikitext", default=os.path.expanduser("~/LLM/eval/data/wikitext-2-raw/wiki.test.raw"))
    ap.add_argument("--ppl-chunks", type=int, default=4)
    ap.add_argument("--ppl-tol", type=float, default=0.005, help="relative tolerance of the PPL check")
    ap.add_argument("--update", action="store_true", help="record new golden values instead of checking")
    ap.add_argument("--fuzz", action="store_true", help="also run the .asmbin fuzzer (~2 min)")
    ap.add_argument("--skip", default="", help="comma-separated checks to skip")
    a = ap.parse_args()
    skip = set(filter(None, a.skip.split(",")))

    bins = {n: os.path.join(ROOT, "build", n) for n in ("asm-llm-gpu", "asm-llm-gpu-kv8", "asm-llm")}
    bins = {n: p for n, p in bins.items() if os.path.exists(p)}
    if not os.path.exists(a.model):
        sys.exit(f"model not found: {a.model}")
    model_key = os.path.basename(a.model)
    golden = json.load(open(GOLDEN)) if os.path.exists(GOLDEN) else {}
    gm = golden.setdefault(model_key, {})
    results = []

    def record(check, ok, detail):
        results.append((check, ok))
        print(f"  {'PASS' if ok else 'FAIL'} {check:28s} {detail}")

    tmp = tempfile.mkdtemp(dir=os.path.join(ROOT, "build"))  # not /tmp: logits dumps are large
    try:
        # ---- golden tokens
        if "golden" not in skip:
            print("golden token ids")
            for bname, bpath in bins.items():
                for pname, args in PROMPTS.items():
                    toks = run(bpath, a.model, args)
                    key = f"{bname}/{pname}"
                    if a.update:
                        gm[key] = toks
                        record(key, True, f"recorded {len(toks)} tokens")
                    elif key not in gm:
                        record(key, False, "no golden value (run with --update)")
                    else:
                        want = gm[key]
                        n = next((i for i, (x, y) in enumerate(zip(toks, want)) if x != y), min(len(toks), len(want)))
                        ok = toks == want
                        record(key, ok, "identical" if ok else f"diverges at token {n}/{len(want)}")

        # ---- batched vs per-token prefill (GPU)
        if "prefill" not in skip and "asm-llm-gpu" in bins:
            print("GPU batched prefill vs per-token prefill")
            ids = PROMPTS["long"][2]
            n = len(ids.split(","))
            b_last, s_all = os.path.join(tmp, "b.bin"), os.path.join(tmp, "s.bin")
            g = bins["asm-llm-gpu"]
            subprocess.run([g, "-m", a.model, "--raw", "--tokens", ids, "-n", "1", "--dump-logits", b_last],
                           capture_output=True, check=True)
            subprocess.run([g, "-m", a.model, "--raw", "--tokens", ids, "-n", "1", "--dump-all-logits", s_all],
                           capture_output=True, check=True)
            b = np.fromfile(b_last, np.float32)
            s = np.fromfile(s_all, np.float32).reshape(n, -1)[-1]
            A, B = lp(s), lp(b)
            kl = float((np.exp(A) * (A - B)).sum())
            record("prefill/kl_last", kl < 1e-3 and s.argmax() == b.argmax(),
                   f"KL={kl:.2e} argmax {s.argmax()}/{b.argmax()}")
            os.remove(s_all)

        # ---- perplexity
        if "ppl" not in skip and os.path.exists(a.wikitext):
            print(f"perplexity (wikitext-2, {a.ppl_chunks} x 512)")
            for bname, bpath in bins.items():
                r = subprocess.run([PY, os.path.join(ROOT, "scripts", "ppl_eval.py"), "--bin", bpath, "--model", a.model,
                                    "--tokenizer", a.tokenizer, "--text", a.wikitext, "--chunks", str(a.ppl_chunks),
                                    "--tmpdir", tmp], capture_output=True, text=True)
                line = [ln for ln in r.stdout.splitlines() if "PPL =" in ln]
                if r.returncode != 0 or not line:
                    record(f"{bname}/ppl", False, (r.stderr or r.stdout)[-300:])
                    continue
                ppl = float(line[0].split("PPL =")[1].split()[0])
                key = f"{bname}/ppl{a.ppl_chunks}"
                if a.update:
                    gm[key] = ppl
                    record(key, True, f"recorded {ppl:.4f}")
                elif key not in gm:
                    record(key, False, f"{ppl:.4f}, no golden value (run with --update)")
                else:
                    rel = abs(ppl - gm[key]) / gm[key]
                    record(key, rel <= a.ppl_tol, f"{ppl:.4f} vs {gm[key]:.4f} ({100 * rel:.3f}%)")

        # ---- kernel unit tests
        if "kernels" not in skip and "asm-llm-gpu" in bins:
            print("GPU kernel unit tests")
            r = subprocess.run([PY, os.path.join(ROOT, "scripts", "test_ptx.py")], capture_output=True, text=True)
            npass = r.stdout.count("PASS ")
            fails = [ln.strip() for ln in r.stdout.splitlines() if "FAIL" in ln]
            record("kernels/test_ptx", r.returncode == 0, f"{npass} passed" + (f"; {fails[:3]}" if fails else ""))

        # ---- architecture variants vs the NumPy reference
        if "arch" not in skip:
            print("architecture variants (tiny models vs NumPy reference)")
            r = subprocess.run([PY, os.path.join(ROOT, "scripts", "test_arch.py"), "--tokenizer", a.tokenizer,
                                "--bins", ",".join(n for n in ("asm-llm-ref", "asm-llm", "asm-llm-gpu")
                                                   if os.path.exists(os.path.join(ROOT, "build", n)))],
                               capture_output=True, text=True)
            fails = [ln.split()[0] for ln in r.stdout.splitlines() if "FAIL" in ln and "|" in ln]
            record("arch/variants", r.returncode == 0, "7 variants ok" if r.returncode == 0 else f"failed: {fails}")

        # ---- KV-cache snapshots (--serve SAVE / LOAD)
        if "snapshot" not in skip:
            print("KV-cache snapshots (SAVE / LOAD round trip, invalid files)")
            snap_bins = [n for n in ("asm-llm", "asm-llm-ref", "asm-llm-gpu", "asm-llm-gpu-kv8", "asm-llm-gpu-kv16")
                         if os.path.exists(os.path.join(ROOT, "build", n))]
            r = subprocess.run([PY, os.path.join(ROOT, "scripts", "test_snapshot.py"), "--bins", ",".join(snap_bins),
                                "--gpu-model", a.model, "--no-lock"], capture_output=True, text=True)
            last = [ln for ln in r.stdout.splitlines() if "snapshot checks passed" in ln]
            record("snapshot/roundtrip", r.returncode == 0, last[0].strip() if last else (r.stderr or r.stdout)[-300:])

        # ---- loader fuzzing
        if a.fuzz and "asm-llm" in bins:
            print(".asmbin loader fuzzing")
            r = subprocess.run([PY, os.path.join(ROOT, "scripts", "fuzz_asmbin.py"), "--bin", bins["asm-llm"],
                                "--tokenizer", a.tokenizer], capture_output=True, text=True)
            last = [ln for ln in r.stdout.splitlines() if "corrupted files" in ln]
            record("fuzz/asmbin", r.returncode == 0, last[0] if last else r.stdout[-300:])
    finally:
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)

    if a.update:
        os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
        with open(GOLDEN, "w") as f:  # one line per entry
            f.write("{\n" + ",\n".join(
                f" {json.dumps(m)}: {{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(e.items())) + "\n }"
                for m, e in golden.items()) + "\n}\n")
        print(f"wrote {GOLDEN}")
    bad = [c for c, ok in results if not ok]
    print(f"\n{len(results) - len(bad)}/{len(results)} checks passed" + (f"; failed: {', '.join(bad)}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
