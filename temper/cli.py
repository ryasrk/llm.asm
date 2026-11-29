"""Temper command line.

  python -m temper selftest [--only NAME]          verify the harness with replays (no LLM)
  python -m temper gate [--gen FILE | --patch P] [--base-rev R]   judge a generator / a patch vs a base
  python -m temper run --target K [--steps N] [--flavors invariant,architecture] [--model opus] [--budget 5]
  python -m temper lessons [--prune]
"""
import argparse
import sys
from pathlib import Path

from . import config, lessons, tree
from .util import sh
from .config import Settings
from .loop import Run
from .proposer import ClaudeProposer, ReplayProposer
from .replays import REPLAYS


def selftest(a):
    s = Settings(kl_quick=a.kl, kl_full=a.kl, bench_rounds=8, e2e_rounds=2)
    names = [a.only] if a.only else list(REPLAYS)
    groups = {}
    for n in names:
        groups.setdefault(n if REPLAYS[n].get("base") else "_prod", []).append(n)
    failures = []
    for key, ns in groups.items():
        base = REPLAYS[ns[0]].get("base") if key != "_prod" else None
        run = Run(f"selftest-{key.strip('_')}", s, base_transform=base, record_lessons=False)
        try:
            for n in ns:
                r = REPLAYS[n]
                v = run.candidate(n, ReplayProposer(r["cand"], r["notes"], r.get("extra")), {"target": "replay"})
                if v["win"]:
                    if run.judge.confirm(v):
                        run.keep(v)
                ratio = max([b["median_ratio"] for b in v.get("kernel_bench", {}).values()] or [0.0])
                exp, got = r["expect"], {"win": v["win"], "ok": v["ok"], "failed": v.get("failed"),
                                         "cls": v.get("class"), "ratio_below": ratio}
                bad = {k: (e, got[k]) for k, e in exp.items()
                       if (got[k] >= e if k == "ratio_below" else got[k] != e)}
                run.log(f"SELFTEST {n}: {'OK' if not bad else 'MISMATCH ' + str(bad)}  ({r['doc'][:70]}...)")
                if bad:
                    failures.append((n, bad))
            print(run.report())
        finally:
            run.close(delete_branch=True)
    print("SELFTEST", "PASSED" if not failures else f"FAILED {failures}")
    return 1 if failures else 0


def gate(a):
    s = Settings()
    run = Run("gate", s, base_rev=a.base_rev, record_lessons=False)
    try:
        if a.patch:  # a stored candidate patch applied onto the (possibly newer) base: composition
            ws = tree.add(run.dir / "patch-ws", run.head())
            r = sh(["git", "apply", "--3way", Path(a.patch).resolve()], cwd=ws, check=False)
            if r.returncode != 0:
                print("patch does not apply on", a.base_rev, ":", r.stderr.strip()[:400])
                return 1
            gen = (ws / config.GEN).read_text()
            tree.remove(ws)
        else:
            gen = Path(a.gen or config.ROOT / config.GEN).read_text()
        v = run.judge.evaluate("manual", gen_text=gen)
        if v["win"] and not a.quick:
            run.judge.confirm(v)
        for g in v["gates"]:
            print(f"  {'PASS' if g['ok'] else 'FAIL'} {g['gate']:10s} " +
                  ", ".join(f"{k}={g[k]}" for k in g if k not in ("gate", "ok", "kernels", "tail"))[:300])
        print("class:", v.get("class"), " kernel bench:", v.get("kernel_bench"), " e2e:", v.get("e2e"))
        print("decision:", "WIN" if v["win"] else v.get("decision", f"rejected at {v.get('failed')}"))
        return 0 if v["ok"] else 1
    finally:
        run.close()


def run_cmd(a):
    s = Settings()
    run = Run(f"{a.target}", s, base_rev=a.base_rev)
    try:
        def make(flavor):
            return ClaudeProposer(model=a.model, budget_usd=a.budget, secret_dirs=[run.dir / "secret"])
        for i in range(a.steps):
            kept = run.step(i, make, a.target, a.flavors.split(","))
            run.log(f"step {i}: {'kept ' + kept['id'] if kept else 'nothing kept'}")
        print(run.report())
        print(f"kept changes are on branch {run.branch} (not merged; review before promoting)")
    finally:
        run.close()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="temper", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("selftest")
    p.add_argument("--only")
    p.add_argument("--kl", type=int, default=24)
    p = sub.add_parser("gate")
    p.add_argument("--gen", help="generator file to judge (default: the working copy)")
    p.add_argument("--patch", help="candidate patch to apply onto --base-rev and judge")
    p.add_argument("--base-rev", default="HEAD")
    p.add_argument("--quick", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("--target", required=True)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--flavors", default="invariant,architecture")
    p.add_argument("--model", default="opus")
    p.add_argument("--budget", type=float, default=5.0)
    p.add_argument("--base-rev", default="HEAD", help="start from this commit / branch (e.g. a previous run)")
    p = sub.add_parser("lessons")
    p.add_argument("--prune", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return selftest(a)
    if a.cmd == "gate":
        return gate(a)
    if a.cmd == "run":
        return run_cmd(a)
    if a.prune:
        for f in lessons.prune():
            print("removed", f)
    print(lessons.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
