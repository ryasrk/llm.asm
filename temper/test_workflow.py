"""Tests for temper/workflow.py (no GPU, no LLM spend):

  ~/LLM/.venv/bin/python -m temper.test_workflow

status    parses the real runs in ~/LLM/temper-runs (old runs lack tree.json / cost_usd / angles)
bandit    synthetic histories: an exhausted arm is starved, a winning arm gets more; closed-loop simulation
promote   the plan for the real winning run (dry: nothing is changed)
playbook  number / citation validation, LLM fallback, the proposer prompt includes the playbook
campaign  --dry-run on the current evidence
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import config, lessons, proposer, workflow as w

WIN_RUN = "20261129-215337-matmul_t2q_mma3"
FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


# ------------------------------------------------------------------------------------------------
def test_status():
    print("status (real runs)")
    data = w.collect()
    ids = {r["id"]: r for r in data["runs"]}
    if WIN_RUN not in ids:
        print("  (real runs not present: skipped)")
        return
    r = ids[WIN_RUN]
    check("winning run: one kept change", len(r["kept"]) == 1, r["kept"])
    k = r["kept"][0]
    check("kept commit is 72815af", (k["commit"] or "").startswith("72815af"), k["commit"])
    check("kept mma3 ratio x1.023, replicated", abs(k["ratios"]["matmul_t2q_mma3"]["ratio"] - 1.023) < 1e-3 and
          "replicate" in k["ratios"]["matmul_t2q_mma3"], k["ratios"])
    check("near-miss s2-inv1 on the frontier", any(c["id"] == "s2-inv1" and c["status"] == "frontier" for c in r["near"]))
    check("12 candidates, 3 steps", r["candidates"] == 12 and r["steps"] == 3, (r["candidates"], r["steps"]))
    check("explored counted", r["outcomes"].get("explored", 0) >= 5, r["outcomes"])
    check("cost read", abs(r["cost"] - 7.52) < 0.01, r["cost"])
    check("branch exists", r["branch_exists"])
    old = ids.get("20261129-122028-matvec_t2q")
    if old:  # no tree.json, no cost_usd in report.json
        check("old run: cost summed from proposals", old["cost"] > 2.5, old["cost"])
        check("old run: steps from candidate ids", old["steps"] == 2, old["steps"])
        check("old run: no tree", old["tree"] is None)
    first = ids.get("20261129-115639-matvec_t2q")
    if first:  # kept an L2 artifact, branch deleted afterwards
        check("run 1: kept change shows as withdrawn", first["outcomes"].get("withdrawn") == 1 and not first["kept"],
              first["outcomes"])
    s = data["summary"]
    check("summary: total cost = sum of runs", abs(s["cost"] - sum(x["cost"] for x in data["runs"])) < 1e-6)
    check("summary: cost per win", s["wins"] >= 1 and s["cost_per_win"] == round(s["cost"] / s["wins"], 2))
    check("summary: per-angle hit rates", "vectorized-access" in s["angles"] and s["angles"]["vectorized-access"]["wins"] >= 1)
    check("render works", "| run |" in w.render_status(data) and "Search tree" in w.render_run(r))
    check("selftests excluded by default", not any(w.is_selftest(x) for x in ids))


# ------------------------------------------------------------------------------------------------
def _hist(spec):
    """spec: {(target, proposer): [[outcome per attempt] per run]} -> a status-like dict."""
    runs = []
    t = 0
    for (target, prop), rounds in spec.items():
        for rd in rounds:
            t += 1
            cands = [{"id": f"c{i}", "attempt": True, "outcome": o, "cost": 0.5, "proposer": prop,
                      "score": 1.016 if o == "near" else None} for i, o in enumerate(rd)]
            runs.append({"id": f"20260101-{t:06d}-{target}", "target": target, "cands": cands})
    return {"runs": runs}


def test_bandit():
    print("bandit allocator (synthetic histories)")
    cfg = w.BanditCfg(seed=1)
    data = _hist({("dry", "p"): [["no-win"] * 6] * 4,
                  ("hot", "p"): [["kept"] + ["no-win"] * 5, ["no-win"] * 4 + ["kept", "near"]],
                  ("meh", "p"): [["no-win"] * 6]})
    arms = w.arms_from_status(data, ["dry", "hot", "meh", "new"], ["p"])
    check("an arm per (target, proposer), new arms included", set(arms) == {("dry", "p"), ("hot", "p"), ("meh", "p"),
                                                                            ("new", "p")})
    pl = w.plan(arms, cfg, 30, 5)
    a = pl["arms"]
    check("dry arm exhausted", a[("dry", "p")]["exhausted"], a[("dry", "p")])
    check("dry arm starved", a[("dry", "p")]["p_select"] == 0 and a[("dry", "p")]["exp_usd"] == 0)
    check("winning arm beats a dry-ish arm", a[("hot", "p")]["p_select"] > a[("meh", "p")]["p_select"],
          (a[("hot", "p")]["p_select"], a[("meh", "p")]["p_select"]))
    check("one dry round is not exhaustion", not a[("meh", "p")]["exhausted"])
    check("unexplored arm gets a chance", a[("new", "p")]["p_select"] > 0)
    check("near-miss reward graded", w.near_reward(1.016) == 0.4 and w.near_reward(1.002) == 0.05 and
          w.near_reward(0.99) == 0.0)
    all_dry = w.plan({("dry", "p"): arms[("dry", "p")]}, cfg, 30, 5)
    check("all exhausted -> stop", all_dry["all_exhausted"])

    # closed loop: the allocator only sees outcomes; true per-attempt hit rates differ
    rng = np.random.default_rng(7)
    true = {"zero": 0.0, "good": 0.3, "poor": 0.03}
    spec = {(t, "p"): [] for t in true}
    picks = []
    for rnd in range(30):
        arms = w.arms_from_status(_hist(spec), list(true), ["p"])
        arm = w.choose(arms, cfg, rng)
        if arm is None:
            break
        picks.append(arm[0])
        spec[arm].append(["kept" if rng.random() < true[arm[0]] else "no-win" for _ in range(4)])
    n = {t: picks.count(t) for t in true}
    check("closed loop: the good arm gets most rounds", n["good"] > n["zero"] and n["good"] > n["poor"], n)
    final = w.plan(w.arms_from_status(_hist(spec), list(true), ["p"]), cfg, 10, 5)["arms"]
    check("closed loop: the zero arm ends starved", final[("zero", "p")]["exhausted"] or
          final[("zero", "p")]["p_select"] < 0.1, final[("zero", "p")])
    check("closed loop: the zero arm got few rounds", n["zero"] <= 5, n)

    # real evidence: matvec_t2q (runs 1-5) should look exhausted, mma3 not
    data = w.collect()
    if any(r["id"] == WIN_RUN for r in data["runs"]):
        pl = w.plan(w.arms_from_status(data, ["matvec_t2q", "matmul_t2q_mma3"], [w.DEFAULT_PROPOSER]),
                    w.BanditCfg(), 30, 6)["arms"]
        mv, mm = pl[("matvec_t2q", w.DEFAULT_PROPOSER)], pl[("matmul_t2q_mma3", w.DEFAULT_PROPOSER)]
        check("real history: matvec_t2q exhausted", mv["exhausted"], mv)
        check("real history: matmul_t2q_mma3 live", not mm["exhausted"] and mm["p_select"] > 0, mm)


# ------------------------------------------------------------------------------------------------
def test_promote_plan():
    print("promote plan (dry)")
    if not (config.RUNS / WIN_RUN).exists():
        print("  (winning run not present: skipped)")
        return
    p = w.plan_promote(WIN_RUN, "temper-dev")
    todo = [e for e in p["commits"] if not e.get("skip")]
    already = [e for e in p["commits"] if str(e.get("skip", "")).startswith("already in")]
    check("plan finds the kept commit 72815af", any(e["commit"].startswith("72815af") for e in p["commits"]),
          p["commits"])
    if todo:
        check("it applies cleanly onto temper-dev", all(e.get("applies") for e in todo), todo)
        check("run evidence attached", todo[0].get("run_evidence", {}).get("class") == "exact")
    else:
        check("already promoted into temper-dev", bool(already))
    other = [x for x in p["problems"] if "already exists" not in x and "nothing to promote" not in x]
    check("no unexpected problems", not other, p["problems"])
    check("target branch name", p["promote_branch"] == f"promote/{WIN_RUN}")
    missing = w.plan_promote("20261129-173519-matvec_t2q", "temper-dev")
    check("run without a branch is refused", any("does not exist" in x for x in missing["problems"]))


# ------------------------------------------------------------------------------------------------
def test_playbook():
    print("playbook validation")
    src = "x1.023 replicated x1.024; 627.9 -> 615.0 us; 2 ld.shared.v4 instead of 4; KL 1.67e-04; 2%"
    known = {"a.md"}
    check("numbers from the sources pass", w.validate("- won x1.023 (rep x1.024), 2% margin [a.md]", src, known) == [])
    bad = w.validate("- won x1.031 [a.md]", src, known)
    check("an invented number is rejected", any("1.031" in b for b in bad), bad)
    check("a rounded number is rejected", any("1.02 " in b + " " for b in w.validate("- x1.02 [a.md]", src, known)))
    check("identifiers are not numbers", w.validate("- sm_120 mma3 ld.shared.v4 matvec_t2q [a.md]", src, known) == [])
    check("a citation of a missing file is rejected", any("do not exist" in b for b in w.validate("- x1.023 [b.md]", src, known)))
    check("no citation is rejected", any("cites no" in b for b in w.validate("- x1.023", src, known)))
    for t in w.targets_with_lessons():
        ex, rel = w.target_lessons(t)
        body = w.deterministic_playbook(t)
        probs = w.validate(body, w._source_text(ex + rel), {l["file"].name for l in ex + rel})
        check(f"deterministic playbook validates: {t}", probs == [], probs[:3])
    with tempfile.TemporaryDirectory() as d:
        real = w._complete
        try:
            w._complete = lambda *a, **k: ("## What worked\n- magic x9.876 [2026-11-29-pdl.md]\n", 0.01, "fake")
            r = w.consolidate("matvec_t2q", out_dir=d, log=lambda *a: None)
            check("LLM draft with invented numbers falls back", "rejected" in r["method"] and r["rejected"], r)
            check("fallback file has no invented number", "9.876" not in Path(r["file"]).read_text())
            ok_text = "## What worked\n- nothing kept [2026-11-29-pdl.md]\n"
            w._complete = lambda *a, **k: (ok_text, 0.02, "fake")
            r = w.consolidate("matvec_t2q", out_dir=d, log=lambda *a: None)
            check("valid LLM draft is used", r["method"] == "fake" and ok_text.strip() in Path(r["file"]).read_text())
        finally:
            w._complete = real
        old = lessons.PLAYBOOKS
        try:
            lessons.PLAYBOOKS = Path(d)
            task = {"target": "matvec_t2q", "flavor": "invariant", "tol": 1e-5, "base_line": "x"}
            prompt = proposer.render(task)
            check("proposer prompt includes the playbook in front of the raw lessons",
                  "PLAYBOOK" in prompt and prompt.index("PLAYBOOK") < prompt.index("RAW LESSONS"))
            lessons.PLAYBOOKS = Path(d) / "none"
            check("no playbook -> raw lessons only", "PLAYBOOK" not in proposer.render(task))
        finally:
            lessons.PLAYBOOKS = old


def test_campaign_dry():
    print("campaign --dry-run")
    with tempfile.TemporaryDirectory() as d:
        cf = Path(d) / "c.json"
        cf.write_text(json.dumps({"name": "t", "targets": ["matvec_t2q", "matmul_t2q_mma3"],
                                  "proposers": ["claude-code:opus", "codex"], "max_cost": 20, "per_run_max_cost": 5}))
        rec = w.campaign(cf, dry_run=True)
        check("dry run spends nothing and plans", rec["dry_run"] and rec["spent"] == 0 and rec.get("plan"))
        check("dry run plans 4 rounds", rec.get("plan_rounds") == 4, rec.get("plan_rounds"))
        check("proposer fallback noted when run lacks --proposer",
              w.run_supports_proposer() or (rec["note"] and "codex" in rec["note"]), rec["note"])


def test_campaign_loop():
    print("campaign loop (fake runner, no spending)")
    with tempfile.TemporaryDirectory() as d:
        runs = Path(d)
        n = [0]

        def runner(args, log_file):
            target = args[args.index("--target") + 1]
            n[0] += 1
            rd = runs / f"2099010{n[0] // 10}-{n[0] % 10:06d}-{target}"
            (rd / "cand").mkdir(parents=True)
            res = []
            for i in range(6):
                near = target == "hot" and i == 0
                res.append({"id": f"s0-inv{i}", "ok": near, "win": False, "score": 1.018 if near else None,
                            "kernel_bench": {"k": {"median_ratio": 1.018, "win_frac": 0.8}} if near else {},
                            "failed": None if near else "scope",
                            "gates": [{"gate": "scope", "ok": near, "detail": "" if near else "no change to the generator"}],
                            "task": {"target": target, "flavor": "invariant"}, "proposal": {"cost_usd": 0.5}})
            (rd / "report.json").write_text(json.dumps({"id": rd.name, "results": res, "cost_usd": 3.0}))
            return 0

        cf = runs / "c.json"
        cf.write_text(json.dumps({"name": "t", "targets": ["dry", "hot"], "max_cost": 12, "per_run_max_cost": 3,
                                  "bandit": {"seed": 3}}))
        rec = w.campaign(cf, runs=runs, runner=runner)
        picks = [x["arm"]["target"] for x in rec["decisions"]]
        check("campaign stops at the total budget", rec["spent"] <= 12 and "budget" in rec.get("stop", ""), rec.get("stop"))
        check("campaign: the arm with near-misses gets more rounds", picks.count("hot") > picks.count("dry"), picks)
        check("campaign.json + summary.md written", any(runs.glob("campaign-*/campaign.json")) and
              any(runs.glob("campaign-*/summary.md")))
        check("every decision has a reason and a run", all(x["reason"] and x["run"] for x in rec["decisions"]))
        cf.write_text(json.dumps({"name": "t2", "targets": ["dry"], "max_cost": 100, "per_run_max_cost": 3}))
        rec = w.campaign(cf, runs=runs, runner=runner)
        check("campaign stops when every arm is exhausted", "exhausted" in rec.get("stop", "") and
              len(rec["decisions"]) < 10, (rec.get("stop"), len(rec["decisions"])))


def main():
    for t in (test_status, test_bandit, test_promote_plan, test_playbook, test_campaign_dry, test_campaign_loop):
        t()
    print("TEST_WORKFLOW", "PASSED" if not FAILS else f"FAILED {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
