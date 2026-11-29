"""The judge: trusted gates, cheapest first, then measurement and the keep/reject decision.

Gates
  scope      only scripts/gen_t2_ptx.py (and TEMPER_NOTES.md) changed
  generate   the candidate generator runs sandboxed (read-only fs, no network, secrets hidden)
  static     same kernels, same parameter lists (the host launches them unchanged)
  resources  no new register spills (local memory); max threads per block not below the launch size
  unit       scripts/test_ptx.py from the judge tree (bit-exact / tolerance tests vs NumPy)
  hidden     random shapes from a secret seed, candidate vs base kernel, canaries for stray writes;
             classifies the change as `exact` (bit-identical) or `tolerance`
  greedy     exact class: greedy tokens identical to the base binary
  kl         KL(FP32 ref || candidate) over wikitext prompts within noise of the base
Measurement
  kernel     interleaved A/B in one process (CUDA events), per changed kernel
  e2e        interleaved A/B of prefill / decode tok/s with the real binary
"""
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np

from . import config, e2e, tree
from .build import build
from .probe import SPECS
from .util import Log, gpu_lock, rjson, sh, sha, wjson

# The end-to-end guard rejects only when the best-of-N ratio AND the median ratio both show a
# regression: this GPU flips between two clock states ~25% apart, which moves one estimator, while a
# real regression moves both. The precise speed decision is the DRAM-resident kernel A/B.
# end-to-end metrics a kernel can affect (the decode path never runs the prefill kernels and vice
# versa); an unlisted kernel is checked against every metric
AFFECTS = {"matvec_t2q": ("decode",), "matmul_t2q_mma3": ("pf",), "matmul_t2q_glu": ("pf",),
           "attn_prefill_tcq": ("pf",), "attn_prefill_tcq8": ("pf",)}

BLOCK = {"matvec_t2q": 256, "matmul_t2q_mma3": 256, "matmul_t2q_glu": 256, "attn_prefill_tcq": 128,
         "attn_prefill_tcq8": 128}


def probe(scripts, mode, *args, timeout=1800):
    if mode == "bench":
        with gpu_lock():
            return _probe(scripts, mode, *args, timeout=timeout)
    return _probe(scripts, mode, *args, timeout=timeout)


def _probe(scripts, mode, *args, timeout=1800):
    for attempt in range(4):
        r = sh([config.PY, config.ROOT / "temper/probe.py", mode, "--scripts", scripts, *args], check=False,
               timeout=timeout, gpu=mode != "bench")  # bench already holds the exclusive lock
        transient = re.search(r"CUDA_ERROR_(UNKNOWN|OUT_OF_MEMORY|DEVICE_UNAVAILABLE)|failed: (999|2|46) ", r.stderr)
        if "@@JSON@@" in r.stdout or not transient or attempt == 3:
            break
        time.sleep(5 * (attempt + 1))
    if "@@JSON@@" not in r.stdout:
        raise RuntimeError(f"probe {mode} failed ({r.returncode}): {r.stdout[-800:]}{r.stderr[-1500:]}")
    return json.loads(r.stdout.split("@@JSON@@", 1)[1])


class Verdict(dict):
    def gate(self, name, ok, **detail):
        self.setdefault("gates", []).append({"gate": name, "ok": bool(ok), **detail})
        if not ok:
            self["ok"] = False
            self["failed"] = name
        return ok


class Judge:
    def __init__(self, run_dir, judge_rev, base_gen_text, settings, log=None):
        self.dir = Path(run_dir)
        self.s = settings
        self.log = log or Log()
        self.secret = self.dir / "secret"
        self.secret.mkdir(parents=True, exist_ok=True)
        sf = self.secret / "seed.json"
        if not sf.exists():
            wjson(sf, {"seed": int.from_bytes(os.urandom(4), "little")})
        self.seed = rjson(sf)["seed"]
        self.tree = tree.add(self.dir / "judge", judge_rev)
        self.scripts = self.tree / "scripts"
        self.kernels_ptx = self.tree / "shared/kernels.ptx"
        self.bins = self.dir / "bin"
        self.bins.mkdir(exist_ok=True)
        self.corpus = e2e.Corpus(config.RUNS / "wikitext_ids.json")
        base_inc = self._gen_text(base_gen_text, self.bins / "base0")
        self.log("building the FP32 reference (-DNO_T2) from the starting base")
        self.ref_bin = build(self.tree, base_inc, self.bins / "ref", defines=["NO_T2"])
        self.kl = e2e.KL(self.ref_bin, self.secret / "kl")
        self.set_base(base_gen_text)

    # -------------------------------------------------------------------------------------------
    def _gen_text(self, gen_text, workdir):
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "scripts").mkdir(exist_ok=True)
        src = workdir / "scripts/gen_t2_ptx.py"
        src.write_text(gen_text)
        ok, err = tree.generate(src, workdir / "kernels_t2.ptx.inc", secret_dirs=[self.secret])
        if not ok:
            raise RuntimeError(f"base generator failed: {err}")
        return (workdir / "kernels_t2.ptx.inc").read_text()

    def set_base(self, gen_text):
        tag = sha(gen_text)
        d = self.bins / f"base-{tag}"
        inc = self._gen_text(gen_text, d)
        self.base = {"tag": tag, "gen": gen_text, "inc": inc, "inc_path": d / "kernels_t2.ptx.inc",
                     "bin": build(self.tree, inc, d / "asm-llm-gpu")}
        self.base["res"] = probe(self.scripts, "resources", "--ptx", self.kernels_ptx, self.base["inc_path"])
        self.base["greedy"] = e2e.greedy(self.base["bin"], self.s.golden_n)
        self.log(f"base {tag}: {len(self.base['res'])} kernels")

    def prompts(self, n):
        return self.corpus.prompts(n, self.seed)

    # -------------------------------------------------------------------------------------------
    def evaluate(self, cid, ws=None, gen_text=None, ws_base=None, bench=True):
        """Evaluate a candidate given as a worktree (`ws`, compared to commit `ws_base`) or as a
        generator text. Returns a Verdict; also written to <run>/cand/<cid>/verdict.json."""
        cdir = self.dir / "cand" / cid
        cdir.mkdir(parents=True, exist_ok=True)
        v = Verdict(id=cid, ok=True, win=False, base=self.base["tag"], started=time.time())
        ok, st = tree.clean(self.tree)
        if not ok:
            raise RuntimeError(f"judge tree was modified: {st}")
        try:
            self._evaluate(v, cdir, ws, gen_text, ws_base, bench)
        except Exception as e:  # a crash in a gate rejects the candidate, never the run
            infra = bool(re.search(r"CUDA error (999|2|46|201)\b|CUDA_ERROR_(UNKNOWN|OUT_OF_MEMORY)", str(e)))
            v.gate("error", False, error=str(e)[-2000:], infrastructure=infra)
            if infra:  # not the candidate's fault: say so, so a caller can re-evaluate it
                v["decision"] = "infrastructure error (shared GPU), not a verdict on the candidate"
        v["seconds"] = round(time.time() - v["started"], 1)
        wjson(cdir / "verdict.json", v)
        self.log(f"{cid}: {'WIN' if v['win'] else ('pass' if v['ok'] else 'REJECT at ' + v.get('failed', '?'))}"
                 f" class={v.get('class', '-')} score={v.get('score', '-')}")
        return v

    def _evaluate(self, v, cdir, ws, gen_text, ws_base, bench):
        s = self.s
        # scope -------------------------------------------------------------------------------
        if ws is not None:
            ok, why = tree.scope(ws, ws_base)
            if not v.gate("scope", ok, detail=why):
                return
            gen_text = (Path(ws) / config.GEN).read_text()
            (cdir / "patch.diff").write_text(tree.patch(ws, ws_base))
        src_dir = cdir / "src/scripts"
        src_dir.mkdir(parents=True, exist_ok=True)
        (src_dir / "gen_t2_ptx.py").write_text(gen_text)
        # generate ----------------------------------------------------------------------------
        inc_path = cdir / "kernels_t2.ptx.inc"
        ok, err = tree.generate(src_dir / "gen_t2_ptx.py", inc_path, secret_dirs=[self.secret])
        if not v.gate("generate", ok, stderr=err):
            return
        inc = inc_path.read_text()
        # static ------------------------------------------------------------------------------
        sb, sc = tree.signatures(self.base["inc"]), tree.signatures(inc)
        missing = sorted(set(sb) - set(sc))
        changed_sig = sorted(k for k in sb if k in sc and sb[k] != sc[k])
        bb, bc = tree.bodies(self.base["inc"]), tree.bodies(inc)
        changed = sorted(k for k in sb if k in bc and bb[k] != bc[k])
        v["changed"] = changed
        if not v.gate("static", not missing and not changed_sig and changed,
                      missing=missing, changed_signature=changed_sig, changed=changed,
                      detail="no kernel changed" if not changed else ""):
            return
        # resources ---------------------------------------------------------------------------
        res = probe(self.scripts, "resources", "--ptx", self.kernels_ptx, inc_path)
        rows, bad = {}, []
        for k in changed:
            b, c = self.base["res"][k], res[k]
            rows[k] = {"regs": [b["regs"], c["regs"]], "local": [b["local"], c["local"]],
                       "shared": [b["shared"], c["shared"]], "max_threads": [b["max_threads"], c["max_threads"]]}
            if c["local"] > b["local"]:
                bad.append(f"{k}: local memory {b['local']} -> {c['local']} (spills)")
            threads = c.get("geom", [0, BLOCK.get(k, 256)])[1]
            if c["max_threads"] < threads:
                bad.append(f"{k}: max threads {c['max_threads']} < launch block {threads}")
            if "geom" in c or "geom" in b:
                rows_, thr_ = c.get("geom", [0, 0])
                rows[k]["geom"] = [b.get("geom"), c.get("geom")]
                if not (1 <= rows_ <= 1024 and 32 <= thr_ <= 1024 and thr_ % 32 == 0):
                    bad.append(f"{k}: declared geometry {c.get('geom')} is outside what the host accepts "
                               "(rows 1..1024, threads 32..1024 multiple of 32; the host would ignore it)")
        if not v.gate("resources", not bad, kernels=rows, problems=bad):
            return
        # unit tests (judge copy) -------------------------------------------------------------
        r = sh([config.PY, self.scripts / "test_ptx.py", self.kernels_ptx, inc_path], check=False, timeout=1800,
               gpu=True)
        fails = [ln.strip() for ln in r.stdout.splitlines() if "FAIL" in ln][:20]
        (cdir / "test_ptx.log").write_text(r.stdout + r.stderr)
        if not v.gate("unit", r.returncode == 0 and "ALL PASS" in r.stdout, failures=fails,
                      tail=(r.stdout + r.stderr)[-600:] if r.returncode else ""):
            return
        # hidden differential tests -----------------------------------------------------------
        cls, hid, unspecced = "exact", {}, [k for k in changed if k not in SPECS]
        hok = True
        for k in changed:
            if k not in SPECS:
                continue
            h = probe(self.scripts, "hidden", "--base", self.kernels_ptx, self.base["inc_path"], "--cand",
                      self.kernels_ptx, inc_path, "--kernel", k, "--seed", (self.seed + int(sha(k), 16)) % 2**31,
                      "--cases", s.hidden_cases)
            tol = s.tol_rel.get(k, 1e-5)
            good = h["untouched_ok"] and not h["nan"] and (h["exact"] or h["max_rel"] <= tol)
            hid[k] = {"exact": h["exact"], "max_rel": h["max_rel"], "tol": tol, "untouched_ok": h["untouched_ok"],
                      "nan": h["nan"], "bad_cases": [c for c in h["cases"] if not c["untouched_ok"] or c["nan"]
                                                     or (not c["exact"] and c["rel"] > tol)][:5]}
            hok &= good
            if not h["exact"]:
                cls = "tolerance"
        if unspecced:
            cls = "tolerance"  # no hidden differential test: rely on unit + KL
        v["class"] = cls
        if not v.gate("hidden", hok, kernels=hid, unspecced=unspecced):
            return
        # memory safety (optional) ---------------------------------------------------------------
        if s.sanitizer and Path(s.sanitizer_bin).exists():
            reports = {}
            for k in [k for k in changed if k in SPECS]:
                for tool in ("memcheck", "racecheck"):
                    r = sh([s.sanitizer_bin, "--tool", tool, "--print-limit", "5", config.PY,
                            config.ROOT / "temper/probe.py", "hidden", "--scripts", self.scripts,
                            "--base", self.kernels_ptx, self.base["inc_path"], "--cand", self.kernels_ptx, inc_path,
                            "--kernel", k, "--seed", self.seed % 2**31, "--cases", 1],
                           check=False, timeout=3600, gpu=True)
                    out = r.stdout + r.stderr
                    clean = "ERROR SUMMARY: 0 errors" in out
                    reports[f"{k}/{tool}"] = "clean" if clean else out[-800:]
            if not v.gate("sanitizer", all(x == "clean" for x in reports.values()), reports=reports):
                return
        # engine binary -----------------------------------------------------------------------
        cbin = build(self.tree, inc, cdir / "asm-llm-gpu")
        g = e2e.greedy(cbin, s.golden_n)
        same = g == self.base["greedy"]
        if not v.gate("greedy", same or cls != "exact", identical=same,
                      detail="" if same else "bit-exact kernels must give identical greedy tokens"):
            return
        # KL (screening) ----------------------------------------------------------------------
        if not self._kl_gate(v, cbin, s.kl_quick, cdir.name):
            return
        # measurement -------------------------------------------------------------------------
        if not bench:
            return
        kb, ratios = {}, []
        for k in changed:
            if k in SPECS:
                b = probe(self.scripts, "bench", "--base", self.kernels_ptx, self.base["inc_path"], "--cand",
                          self.kernels_ptx, inc_path, "--kernel", k, "--rounds", s.bench_rounds)
                kb[k] = {kk: b[kk] for kk in ("median_ratio", "win_frac", "base_med_us", "cand_med_us")}
                ratios.append((b["median_ratio"], b["win_frac"]))
        # replication: a kernel that clears the margin is measured again in a fresh process with
        # twice the rounds; it must clear the margin both times (run-to-run noise from DRAM is ~2-3%)
        for k in list(kb):
            if kb[k]["median_ratio"] >= 1 + s.margin and kb[k]["win_frac"] >= s.win_frac:
                b2 = probe(self.scripts, "bench", "--base", self.kernels_ptx, self.base["inc_path"], "--cand",
                           self.kernels_ptx, inc_path, "--kernel", k, "--rounds", 2 * s.bench_rounds)
                kb[k]["replicate"] = {kk: b2[kk] for kk in ("median_ratio", "win_frac", "base_med_us", "cand_med_us")}
                i = list(kb).index(k)
                ratios[i] = (min(kb[k]["median_ratio"], b2["median_ratio"]), min(kb[k]["win_frac"], b2["win_frac"]))
        v["kernel_bench"] = kb
        with gpu_lock():
            sp = e2e.speed_ab(self.base["bin"], cbin, self.corpus, s.e2e_lens, s.e2e_rounds)
        v["e2e"] = sp["median"]
        prefixes = set()
        for k in changed:
            prefixes |= set(AFFECTS.get(k, ("pf", "decode")))
        relevant = {k: m for k, m in sp["median"].items() if any(k.startswith(p) for p in prefixes)}
        v["e2e_checked"] = sorted(relevant)
        e2e_ok = all(max(m["ratio"], m["median_ratio"]) >= 1 - s.e2e_tol for m in relevant.values())
        kernel_win = any(r >= 1 + s.margin and f >= s.win_frac for r, f in ratios)
        if kernel_win and not e2e_ok:
            # conflicting signals: end-to-end runs are the noisy ones; measure again, longer, and
            # decide on all runs together
            self.log(f"{cdir.name}: kernel win but e2e {({k: round(m['ratio'], 3) for k, m in relevant.items()})}; re-measuring")
            with gpu_lock():
                sp2 = e2e.speed_ab(self.base["bin"], cbin, self.corpus, s.e2e_lens, 2 * s.e2e_rounds + 1, decode_n=256)
            for side in ("base", "cand"):
                sp["raw"][side] += sp2["raw"][side]
            sp["median"] = e2e.medians(sp["raw"])
            v["e2e"] = sp["median"]
            v["e2e_rechecked"] = True
            relevant = {k: m for k, m in sp["median"].items() if any(k.startswith(p) for p in prefixes)}
            e2e_ok = all(max(m["ratio"], m["median_ratio"]) >= 1 - s.e2e_tol for m in relevant.values())
        v["score"] = round(float(np.prod([r for r, _ in ratios])) if ratios else 1.0, 4)
        no_regress = all(r >= 1 - s.margin for r, _ in ratios)
        some_win = any(r >= 1 + s.margin and f >= s.win_frac for r, f in ratios)
        if not ratios:  # unspecced kernels only: judge by end-to-end speed
            some_win = any(m["ratio"] >= 1 + 2 * s.e2e_tol for m in relevant.values())
        v["win"] = bool(v["ok"] and e2e_ok and no_regress and some_win)
        v["decision"] = ("win" if v["win"] else "no win: " + ", ".join(
            x for x, c in (("kernel regression", not no_regress), ("no kernel speedup above margin", not some_win),
                           ("end-to-end regression", not e2e_ok)) if c))

    def _kl_gate(self, v, cbin, n, tag):
        s = self.s
        prompts = self.prompts(n)
        base = self.kl.eval(self.base["bin"], prompts, f"base-{self.base['tag']}")
        cand = self.kl.eval(cbin, prompts, f"{tag}-{n}")
        identical = base["hash"] == cand["hash"]
        new_flips = [i for i in range(n) if base["top1"][i] and not cand["top1"][i] and cand["gap"][i] >= s.tie_gap]
        # Paired test on per-prompt KL differences. Per-prompt KL is heavy-tailed and two builds that
        # differ only in rounding already differ by ~4e-4 per prompt, so the allowed increase
        # (kl_rel of the base mean + kl_abs) is widened by 2 standard errors of the mean difference:
        # few prompts -> wide, 120 prompts -> tight. A real regression (per-128 scales: x2.4) stays out.
        d = np.array(cand["kl"]) - np.array(base["kl"])
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
        limit = base["mean"] * (1 + s.kl_rel) + s.kl_abs + 2 * se
        ok = identical or (cand["mean"] <= limit and not new_flips)
        return v.gate(f"kl{n}", ok, base_mean=base["mean"], cand_mean=cand["mean"], limit=limit, se_diff=se,
                      identical=identical, new_top1_flips=new_flips,
                      top1=[float(np.mean(base["top1"])), float(np.mean(cand["top1"]))])

    def confirm(self, v):
        """Full KL gate before a change is kept."""
        cdir = self.dir / "cand" / v["id"]
        if v.get("class") == "exact":
            # a bit-exact change has to prove identical output, which needs no FP32 reference
            same, n = e2e.identical(self.base["bin"], cdir / "asm-llm-gpu", self.prompts(self.s.kl_full), self.secret)
            ok = v.gate(f"identical{self.s.kl_full}", same, detail=f"{'all' if same else 'differs at prompt'} {n}")
        else:
            ok = self._kl_gate(v, cdir / "asm-llm-gpu", self.s.kl_full, v["id"])
        if not ok:
            v["win"] = False
            v["decision"] = f"rejected by the full KL gate ({self.s.kl_full} prompts)"
        wjson(cdir / "verdict.json", v)
        return ok

    def close(self):
        tree.remove(self.tree)
        shutil.rmtree(self.dir / "cand_tmp", ignore_errors=True)
