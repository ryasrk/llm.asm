"""End-to-end measurements with the real engine binary: KL vs the FP32 reference, greedy tokens,
prefill and decode speed."""
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from . import config
from .util import sha

PF = re.compile(r"prefill:\s*(\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s")
DEC = re.compile(r"decode\s*:\s*(\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s")


def run(binary, args, timeout=600, lock=True):
    if lock:  # engine runs share the GPU with other correctness work, never with a measurement
        from .util import gpu_lock
        with gpu_lock(shared=True):
            return run(binary, args, timeout, lock=False)
    for attempt in range(4):
        r = subprocess.run([str(binary), "-m", str(config.MODEL), *map(str, args)], capture_output=True, text=True,
                           timeout=timeout)
        if r.returncode == 0:
            return r.stderr
        if not TRANSIENT.search(r.stderr) or attempt == 3:
            raise RuntimeError(f"{binary} exit {r.returncode}: {r.stderr[-800:]}")
        import time
        time.sleep(5 * (attempt + 1))  # shared GPU: another process may have faulted or held memory


# CUDA errors caused by the shared device rather than by the binary: 999 unknown, 2 out of memory,
# 46 device busy/unavailable, 201 invalid context after another process reset the device
TRANSIENT = re.compile(r"CUDA error (999|2|46|201)\b")


class Corpus:
    """wikitext-2 test token ids, tokenized once and cached."""

    def __init__(self, cache):
        cache = Path(cache)
        if cache.exists():
            self.ids = json.loads(cache.read_text())
        else:
            from tokenizers import Tokenizer
            self.ids = Tokenizer.from_file(str(config.TOKENIZER)).encode(config.WIKI.read_text()).ids
            cache.write_text(json.dumps(self.ids))

    def prompts(self, n, seed, lens=(64, 96, 200, 333, 512, 768, 1000, 1500, 2000)):
        rng = np.random.default_rng(seed)
        out = []
        for i in range(n):
            L = lens[i % len(lens)]
            s = int(rng.integers(0, len(self.ids) - L))
            out.append(self.ids[s:s + L])
        return out


def lsm(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def logits(binary, toks, path):
    run(binary, ["--raw", "--tokens", ",".join(map(str, toks)), "-n", "1", "-c", "4096", "--dump-logits", path])
    return np.fromfile(path, np.float32)


class KL:
    """KL(ref || binary) on the last-position logits; reference logits cached on disk."""

    def __init__(self, ref_bin, workdir):
        self.ref, self.dir = ref_bin, Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _ref(self, i, toks):
        f = self.dir / f"ref_{i}_{len(toks)}.npy"
        if f.exists():
            return np.load(f)
        r = lsm(logits(self.ref, toks, self.dir / "tmp.bin"))
        np.save(f, r)
        return r

    def eval(self, binary, prompts, tag):
        """-> per-prompt KL, top-1 agreement with the ref, ref top-2 gap, raw-logit hash."""
        cache = self.dir / f"eval_{tag}_{len(prompts)}.json"
        if cache.exists():
            return json.loads(cache.read_text())
        kl, top, gap, hashes = [], [], [], []
        for i, toks in enumerate(prompts):
            R = self._ref(i, toks)
            raw = logits(binary, toks, self.dir / "tmp.bin")
            B = lsm(raw)
            kl.append(float((np.exp(R) * (R - B)).sum()))
            top.append(bool(R.argmax() == B.argmax()))
            s = np.sort(R)[-2:]
            gap.append(float(s[1] - s[0]))
            hashes.append(sha(raw.tobytes()))
        out = {"kl": kl, "top1": top, "gap": gap, "hash": hashes, "mean": float(np.mean(kl))}
        cache.write_text(json.dumps(out))
        return out


def identical(base_bin, cand_bin, prompts, workdir):
    """Bit-identical last-position logits on every prompt (no reference needed)."""
    workdir = Path(workdir)
    for i, toks in enumerate(prompts):
        a = logits(base_bin, toks, workdir / "ia.bin")
        b = logits(cand_bin, toks, workdir / "ib.bin")
        if a.tobytes() != b.tobytes():
            return False, i
    return True, len(prompts)


def greedy(binary, n):
    prompts = [["-p", "Explain how a CPU cache works."], ["--raw", "-p", "The quick brown fox"],
               ["--raw", "--tokens", ",".join(str(1000 + (i * 7919) % 50000) for i in range(300))]]
    outs = []
    for p in prompts:
        err = run(binary, [*p, "-n", n, "--print-tokens"])
        gen = [ln for ln in err.splitlines() if ln.startswith("GEN_TOKENS:")]
        outs.append(gen[0].split(":", 1)[1].strip() if gen else "")
    return outs


def speed(binary, corpus, lens, decode_n=128):
    """-> {"pf<L>": tok/s, ..., "decode": tok/s}"""
    out = {}
    for L in lens:
        toks = corpus.ids[1000:1000 + L]
        m = PF.search(run(binary, ["--raw", "--tokens", ",".join(map(str, toks)), "-n", "1", "-c", "4096"],
                          lock=False))
        out[f"pf{L}"] = float(m.group(3)) if m else 0.0
    m = DEC.search(run(binary, ["--raw", "--tokens", ",".join(map(str, corpus.ids[5000:5064])), "-n", decode_n,
                                "-c", "4096"], lock=False))
    out["decode"] = float(m.group(3)) if m else 0.0
    return out


def medians(acc):
    """Per metric: best-of-N for both sides (the noise on this laptop GPU is one-sided: throttling
    and contention only slow a run down; the same binary measured 307-383 tok/s decode), with the
    medians kept for the report. `ratio` = best cand / best base."""
    keys = acc["base"][0].keys()
    out = {}
    for k in keys:
        b, c = [x[k] for x in acc["base"]], [x[k] for x in acc["cand"]]
        out[k] = {"base": float(max(b)), "cand": float(max(c)), "ratio": float(max(c) / max(max(b), 1e-9)),
                  "median_ratio": float(np.median(c) / max(np.median(b), 1e-9)), "n": len(b)}
    return out


def speed_ab(base_bin, cand_bin, corpus, lens, rounds, decode_n=128):
    acc = {"base": [], "cand": []}
    for r in range(rounds):
        order = (("base", base_bin), ("cand", cand_bin)) if r % 2 == 0 else (("cand", cand_bin), ("base", base_bin))
        for k, b in order:
            acc[k].append(speed(b, corpus, lens, decode_n))
    return {"median": medians(acc), "raw": acc}
