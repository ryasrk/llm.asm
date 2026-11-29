"""Temper command line.

  python -m temper selftest [--only NAME]          verify the harness with replays (no LLM)
  python -m temper gate [--gen FILE | --patch P] [--base-rev R]   judge a generator / a patch vs a base
  python -m temper run --target K [--steps N] [--k K] [--mode parallel|sequential] [--max-parallel 3]
                       [--max-cost USD] [--flavors invariant,architecture] [--budget 5]
                       [--proposer SPEC[,SPEC...]] [--model opus] [--max-turns N]
  python -m temper providers [--check]             proposer model specs, keys / CLIs found, pricing
  python -m temper lessons [--prune]

run: each step asks K proposers per flavor (Harness2: K invariant + K architecture candidates).
  --mode parallel     the K x flavors proposers of a step run concurrently (at most --max-parallel at
                      once); the judge evaluates finished proposals one at a time as they arrive
  --mode sequential   K successive steps of one proposer per flavor, each building on the last kept
                      change (with --k 1 this is the old --steps behaviour; total steps = steps x K)
  Each step expands the most promising node of the search frontier: the run's best or a near-miss
  (correct, kernel ratio above 1 but below the win margin). Nothing is kept unless the judge declares
  a win against the run's best. --max-cost caps the summed proposer cost of the whole run; --budget
  is the per-proposer limit. Tree: <run>/tree.json and report.md.
  --proposer SPEC     who proposes: claude-code[:model] (default claude-code:opus), codex[:model],
                      anthropic:<m>, openai:<m>, gemini:<m>, openrouter:<vendor/m>, deepseek:<m>,
                      groq:<m>, mistral:<m>, xai:<m>, together:<m>, local:<m>@<base_url>. A comma
                      list mixes providers: a step's proposers are assigned round-robin; every
                      candidate's verdict and report row records its spec. API keys come from the
                      environment only (see `temper providers`). --model M = claude-code:M.
"""
import argparse
import itertools
import sys
from pathlib import Path

from . import config, lessons, tree
from .util import sh
from .config import Settings
from .loop import Run
from . import providers
from .proposer import ReplayProposer, from_spec
from .replays import REPLAYS
from . import searchtest


def selftest(a):
    s = Settings(kl_quick=a.kl, kl_full=a.kl, bench_rounds=8, e2e_rounds=2)
    extra = ["search-logic", "parallel-frontier"]
    names = [a.only] if a.only else list(REPLAYS) + extra
    failures = []
    if "search-logic" in names:
        bad = searchtest.logic(s)
        print(f"SELFTEST search-logic: {'OK' if not bad else 'MISMATCH ' + str(bad)}  (angles, budget, scheduler, frontier)")
        failures += [("search-logic", b) for b in bad]
    if "parallel-frontier" in names:
        bad = searchtest.parallel_frontier(
            lambda name, base: Run(name, s, base_transform=base, record_lessons=False))
        print(f"SELFTEST parallel-frontier: {'OK' if not bad else 'MISMATCH ' + str(bad)}  "
              "(concurrent replay proposers, pipelined judging, keep, near-miss expansion)")
        failures += [("parallel-frontier", b) for b in bad]
    names = [n for n in names if n in REPLAYS]
    groups = {}
    for n in names:
        groups.setdefault(n if REPLAYS[n].get("base") else "_prod", []).append(n)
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


def proposer_specs(a):
    """--proposer list (default claude-code:<--model>); --model stays an alias for claude-code."""
    if a.proposer:
        specs = [x.strip() for x in a.proposer.split(",") if x.strip()]
        if a.model:
            specs = [f"claude-code:{a.model}" if x == "claude-code" else x for x in specs]
    else:
        specs = [f"claude-code:{a.model}" if a.model else config.DEFAULT_PROPOSER]
    for x in specs:
        sp = providers.parse(x)  # ValueError on a bad spec, before the run starts
        ok, why = providers.available(sp, network=False)
        if not ok:
            raise SystemExit(f"proposer {x} is not available: {why}")
    return [str(providers.parse(x)) for x in specs]


def run_cmd(a):
    specs = proposer_specs(a)
    s = Settings(max_parallel=a.max_parallel)
    run = Run(f"{a.target}", s, base_rev=a.base_rev, max_cost=a.max_cost)
    try:
        counter = itertools.count()

        def make(flavor, j=0):  # round-robin over the --proposer list, in slot order
            spec = specs[next(counter) % len(specs)]
            extra = {"max_turns": a.max_turns} if a.max_turns and providers.parse(spec).kind == "api" else {}
            return from_spec(spec, budget_usd=a.budget, secret_dirs=[run.dir / "secret"], **extra)
        run.log("proposers (round-robin): " + ", ".join(specs))
        flavors = a.flavors.split(",")
        if a.mode == "parallel":
            plan = [(a.k, a.max_parallel)] * a.steps
        else:  # Harness2 sequential: K successive steps of one proposer per flavor
            plan = [(1, 1)] * (a.steps * a.k)
        run.log(f"mode {a.mode}: {len(plan)} step(s) x {plan[0][0] if plan else 0} per flavor x {len(flavors)} "
                f"flavor(s), max {a.max_parallel} in parallel, per-proposer budget ${a.budget:.2f}"
                + (f", run max ${a.max_cost:.2f}" if a.max_cost is not None else ""))
        for i, (k, par) in enumerate(plan):
            if run.budget.exhausted():
                run.log(f"max-cost reached (${run.budget.spent:.2f}); stopping before step {i}")
                break
            kept = run.step(i, make, a.target, flavors, k=k, max_parallel=par)
            run.log(f"step {i}: {'kept ' + kept['id'] if kept else 'nothing kept'}")
        print(run.report())
        print(f"kept changes are on branch {run.branch} (not merged; review before promoting)")
    finally:
        run.close()
    return 0


def clean(a):
    """Remove worktrees (and empty selftest branches) of runs whose process is gone. A run that is
    still alive (its active.pid process exists) is never touched: several Temper processes and
    agents share ~/LLM/temper-runs."""
    import os
    from .util import sh
    removed = 0
    for w in sh(["git", "worktree", "list", "--porcelain"], cwd=config.ROOT).stdout.split("\n\n"):
        path = next((ln[9:] for ln in w.splitlines() if ln.startswith("worktree ")), "")
        if not path.startswith(str(config.RUNS)):
            continue
        run_dir = Path(path)
        while run_dir.parent != config.RUNS and run_dir != run_dir.parent:
            run_dir = run_dir.parent
        pidf = run_dir / "active.pid"
        if pidf.exists():
            try:
                os.kill(int(pidf.read_text()), 0)
                continue  # live run
            except (OSError, ValueError):
                pass
        tree.remove(Path(path))
        removed += 1
    for b in sh(["git", "branch", "--list", "temper/*selftest*"], cwd=config.ROOT).stdout.split():
        run_dir = config.RUNS / b.split("/", 1)[1]
        if not (run_dir / "active.pid").exists():
            sh(["git", "branch", "-D", b], cwd=config.ROOT, check=False)
    print(f"removed {removed} stale worktrees")
    return 0


def providers_cmd(a):
    """`temper providers [--check]`: every spec family, whether its key / CLI is there, and prices."""
    print("Model specs for `temper run --proposer` (comma list = round-robin). Prices: temper/pricing.json, "
          "USD per million input/output tokens; VERIFY against the provider pricing pages.\n"
          "Privacy: a proposer sends repository code and the task prompt to the chosen provider.\n")
    for fam, example, need in providers.families():
        if fam == "local":
            ok, why = True, "any OpenAI-compatible server (key optional: LOCAL_API_KEY)"
        else:
            sp = providers.parse(example if "<" not in example else f"{fam}:x")
            ok, why = providers.available(sp, network=False)
            if ok and a.check and sp.kind == "api":
                ok, why = providers.available(sp, network=True)
        print(f"  {'OK ' if ok else '-- '} {fam:12s} {example:40s} {need:19s} {why}")
        if fam not in ("claude-code", "codex", "local"):
            for m, e in sorted(providers.priced_models(fam).items()):
                print(f"        {m:32s} ${e['in']:g} in / ${e['out']:g} out"
                      + (f", cached ${e['cached_in']:g}" if "cached_in" in e else "") + f"  ({e.get('source', '')})")
    print("\n  codex: a ChatGPT login reports tokens only (cost $0, labelled cost_basis); claude-code: cost from "
          "the CLI; local: free; API models missing from pricing.json count as $0 with a warning.")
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
    p = sub.add_parser("run", description=__doc__.split("\n\n", 1)[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", required=True)
    p.add_argument("--steps", type=int, default=1, help="search steps (sequential mode: steps x K)")
    p.add_argument("--k", type=int, default=1, help="proposers per flavor per step (Harness2 K)")
    p.add_argument("--mode", choices=("parallel", "sequential"), default="sequential",
                   help="parallel: a step's proposers run concurrently; sequential: K successive steps")
    p.add_argument("--max-parallel", type=int, default=Settings.max_parallel, help="concurrent proposers")
    p.add_argument("--max-cost", type=float, default=None, help="USD cap on the summed proposer cost of the run")
    p.add_argument("--flavors", default="invariant,architecture")
    p.add_argument("--proposer", help="model spec or comma list, assigned round-robin to a step's proposers "
                   f"(default {config.DEFAULT_PROPOSER}; see `temper providers`)")
    p.add_argument("--model", default=None, help="alias: --proposer claude-code:MODEL")
    p.add_argument("--max-turns", type=int, default=None,
                   help=f"model turns per API proposer (default {config.AGENT_MAX_TURNS})")
    p.add_argument("--budget", type=float, default=5.0, help="USD limit per proposer call")
    p.add_argument("--base-rev", default="HEAD", help="start from this commit / branch (e.g. a previous run)")
    sub.add_parser("clean", help="remove worktrees of finished runs (never live ones)")
    p = sub.add_parser("providers", help="list proposer model-spec families, availability and pricing")
    p.add_argument("--check", action="store_true", help="also check each configured endpoint (models list; free)")
    p = sub.add_parser("lessons")
    p.add_argument("--prune", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return selftest(a)
    if a.cmd == "gate":
        return gate(a)
    if a.cmd == "run":
        return run_cmd(a)
    if a.cmd == "clean":
        return clean(a)
    if a.cmd == "providers":
        return providers_cmd(a)
    if a.prune:
        for f in lessons.prune():
            print("removed", f)
    print(lessons.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
