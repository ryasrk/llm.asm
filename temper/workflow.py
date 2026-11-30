"""Workflow on top of Temper runs: status, promote, campaign, consolidate.

  status       read every run directory (old runs lack fields that were added later: tree.json,
               cost_usd, angles, proposer specs) into one overview + a global summary
  promote      the human-approved path from a run branch to a local promote/<run-id> branch: every
               kept commit is cherry-picked onto a fresh worktree of --onto, re-judged with the full
               judge against that base, then the end-to-end suite runs there; nothing is merged or
               pushed
  campaign     several (target, proposer) arms with one total budget; a discounted Thompson-sampling
               bandit over "kept win or near-miss per dollar" from all past runs picks the next run;
               arms whose recent evidence is dry are starved
  consolidate  per-target playbook (temper/playbooks/<target>.md) from the lesson files
               (sleep-time compute / ACE-style playbook); an LLM may write it, but every number in it
               must occur in the cited lessons or the deterministic summary is used instead
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from . import config, lessons, tree
from .util import Log, rjson, sh, sha, wjson

DEFAULT_PROPOSER = "claude-code:opus"   # every run before --proposer existed used ClaudeProposer(opus)
RUN_ID = re.compile(r"^(\d{8})-(\d{6})-(.+)$")
WIN, NEAR = 1.0, 0.5                    # bandit reward of a kept (live) win / a near-miss


# ================================================================================================
# status
# ================================================================================================
def _git(*args, check=False):
    return sh(["git", *args], cwd=config.ROOT, check=check)


def _alive(run_dir):
    pidf = Path(run_dir) / "active.pid"
    if not pidf.exists():
        return False
    try:
        os.kill(int(pidf.read_text()), 0)
        return True
    except (OSError, ValueError):
        return False


def _rj(path, default=None):
    try:
        return rjson(path)
    except (OSError, ValueError):
        return default


def _lesson_dirs():
    """This checkout's lessons plus the main checkout's (runs write lessons into the tree they ran from,
    which is usually the main checkout, before anyone commits them)."""
    dirs = [config.LESSONS]
    r = _git("worktree", "list", "--porcelain")
    main = next((ln[9:] for ln in r.stdout.splitlines() if ln.startswith("worktree ")), None)
    if main and (Path(main) / "temper/lessons").resolve() != config.LESSONS.resolve():
        dirs.append(Path(main) / "temper/lessons")
    return [x for x in dirs if x.exists()]


def is_selftest(run_id):
    return "selftest" in run_id or run_id.endswith("-gate")


def run_dirs(include_selftest=False, runs=None):
    runs = Path(runs or config.RUNS)
    out = []
    for d in sorted(runs.iterdir()) if runs.exists() else []:
        if d.is_dir() and RUN_ID.match(d.name) and (include_selftest or not is_selftest(d.name)):
            out.append(d)
    return out


def classify(v, node=None, margin=0.02):
    """One outcome per candidate. Old verdicts lack fields; the tree node (if any) wins for near."""
    gates = v.get("gates") or []
    first = gates[0] if gates else {}
    if v.get("failed") == "proposer" or str(v.get("decision", "")).startswith("proposer error") or \
            (v.get("proposal") or {}).get("error"):
        return "proposer-error"
    if v.get("failed") == "budget" or (v.get("proposal") or {}).get("skipped"):
        return "skipped"
    if str(v.get("decision", "")).startswith("infrastructure error"):
        return "infra-error"
    if v.get("kept"):
        return "kept"
    if v.get("failed") == "scope" and "no change" in str(first.get("detail", "")):
        return "explored"          # the proposer measured its idea and left the code unchanged
    if node is not None and node.get("kind") == "near":
        return "near"
    sc = v.get("score")
    if v.get("ok") and not v.get("win") and isinstance(sc, (int, float)) and sc > 1.0 and v.get("kernel_bench"):
        return "near"
    if v.get("win"):
        return "win-unconfirmed"   # won the screening but failed the full KL / identity gate
    if not v.get("ok", True) or v.get("failed"):
        return "rejected:" + str(v.get("failed") or "?")
    return "no-win"


def _kernel_ratios(v):
    out = {}
    for k, b in (v.get("kernel_bench") or {}).items():
        r = {"ratio": round(float(b.get("median_ratio", 0)), 4), "win_frac": b.get("win_frac")}
        if b.get("replicate"):
            r["replicate"] = round(float(b["replicate"].get("median_ratio", 0)), 4)
        out[k] = r
    return out


def _branch_commits(branch, base):
    """{candidate id: commit} for the run's kept commits (message ends with 'candidate <id>')."""
    if not branch or _git("rev-parse", "--verify", "-q", branch).returncode != 0:
        return None
    rng = f"{base}..{branch}" if base else branch
    r = _git("log", "--format=%H%x00%B%x01", rng)
    out = {}
    for chunk in r.stdout.split("\x01"):
        if "\x00" not in chunk:
            continue
        h, body = chunk.strip().split("\x00", 1)
        m = re.search(r"candidate (\S+)\s*$", body.strip())
        if m:
            out[m.group(1)] = h
    return out


def load_run(d, with_git=True):
    """Everything known about one run directory; every field optional in the sources."""
    d = Path(d)
    m = RUN_ID.match(d.name)
    rep = _rj(d / "report.json", {}) or {}
    settings = _rj(d / "settings.json", {}) or {}
    tr = _rj(d / "tree.json")
    nodes = {n["id"]: n for n in (tr or {}).get("nodes", [])}
    results = rep.get("results")
    if results is None:  # crashed / live run: no report yet, read the verdicts
        results = [v for v in (_rj(f) for f in sorted((d / "cand").glob("*/verdict.json"))) if v]
    head_line = ""
    log_f = d / "run.log"
    if log_f.exists():
        with open(log_f) as f:
            head_line = f.readline()
    base = re.search(r" on ([0-9a-f]{7,40})", head_line)
    base = base.group(1) if base else None
    if base and with_git:
        r = _git("rev-parse", "--verify", "-q", base + "^{commit}")
        base = r.stdout.strip() if r.returncode == 0 else base
    branch = rep.get("branch") or f"temper/{d.name}"
    commits = _branch_commits(branch, base) if with_git else {}
    target = None
    cands, hist, gates_hist = [], Counter(), Counter()
    angles, flavors, proposers = defaultdict(Counter), defaultdict(Counter), Counter()
    cost = 0.0
    for v in results:
        task = v.get("task") or {}
        target = target or task.get("target")
        node = nodes.get(v.get("id"))
        oc = classify(v, node, settings.get("margin", 0.02))
        live = None
        if oc == "kept":
            live = bool(commits) and v["id"] in commits
            if with_git and not live:
                oc = "withdrawn"  # kept once, branch deleted or rewritten since (run 1's L2 artifact)
        prop = v.get("proposal") or {}
        c = float(prop.get("cost_usd") or 0.0)
        cost += c
        spec = prop.get("proposer") or task.get("proposer") or settings.get("proposer") or DEFAULT_PROPOSER
        hist[oc] += 1
        if oc.startswith("rejected:"):
            gates_hist[oc.split(":", 1)[1]] += 1
        attempt = oc not in ("proposer-error", "skipped", "infra-error")
        if attempt:
            proposers[spec] += 1
            for key, ctr in ((task.get("angle"), angles), (task.get("flavor"), flavors)):
                if key:
                    ctr[key]["tries"] += 1
                    ctr[key]["wins"] += oc == "kept"
                    ctr[key]["near"] += oc == "near"
        cands.append({"id": v.get("id"), "tag": (v.get("notes") or {}).get("tag") or "", "outcome": oc,
                      "flavor": task.get("flavor"), "angle": task.get("angle"), "class": v.get("class"),
                      "failed": v.get("failed"), "score": v.get("score"), "ratios": _kernel_ratios(v),
                      "decision": v.get("decision") or "", "cost": round(c, 4), "proposer": spec,
                      "parent": v.get("parent"), "commit": (commits or {}).get(v.get("id")), "attempt": attempt,
                      "live": live, "seconds": prop.get("seconds")})
    if not target and m:
        target = m.group(3)
    kept = [c for c in cands if c["outcome"] == "kept"]
    near = [dict(c, status=(nodes.get(c["id"]) or {}).get("status", "closed") if nodes else "no tree (old run)")
            for c in cands if c["outcome"] == "near"]
    steps = {n.get("step") for n in nodes.values() if n.get("step") is not None}
    if not steps:
        steps = {int(s.group(1)) for c in cands if c["id"] and (s := re.match(r"s(\d+)-", c["id"]))}
    run_lessons = sorted({l["file"].name for ld in _lesson_dirs() for l in lessons.load(ld)
                          if str(l.get("source", "")).startswith(d.name)})
    promo = _rj(d / "promotion.json")
    return {
        "id": d.name, "dir": str(d), "target": target,
        "date": f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]} {m.group(2)[:2]}:{m.group(2)[2:4]}" if m else "",
        "branch": branch, "branch_exists": commits is not None, "base": base, "live": _alive(d),
        "complete": bool(rep), "steps": len(steps), "candidates": len(cands),
        "attempts": sum(c["attempt"] for c in cands),
        "cost": round(float(rep["cost_usd"]) if rep.get("cost_usd") is not None else cost, 4),
        "outcomes": dict(hist), "rejected_at": dict(gates_hist), "kept": kept, "near": near,
        "angles": {k: dict(v) for k, v in angles.items()}, "flavors": {k: dict(v) for k, v in flavors.items()},
        "proposers": dict(proposers), "cands": cands, "lessons": run_lessons,
        "tree": (tr or {}).get("nodes"), "best": (tr or {}).get("best"),
        "promotion": ({"status": promo.get("status"), "branch": promo.get("branch")} if promo else None),
    }


def collect(include_selftest=False, runs=None, with_git=True):
    rs = [load_run(d, with_git) for d in run_dirs(include_selftest, runs)]
    tot = {"runs": len(rs), "cost": round(sum(r["cost"] for r in rs), 4), "attempts": sum(r["attempts"] for r in rs),
           "wins": sum(len(r["kept"]) for r in rs), "near": sum(len(r["near"]) for r in rs)}
    tot["cost_per_win"] = round(tot["cost"] / tot["wins"], 2) if tot["wins"] else None
    per_target = defaultdict(lambda: {"runs": 0, "attempts": 0, "ideas": set(), "wins": 0, "near": 0, "cost": 0.0})
    per_angle = defaultdict(Counter)
    per_flavor = defaultdict(Counter)
    per_prop = defaultdict(Counter)
    rej = Counter()
    for r in rs:
        t = per_target[r["target"]]
        t["runs"] += 1
        t["attempts"] += r["attempts"]
        t["wins"] += len(r["kept"])
        t["near"] += len(r["near"])
        t["cost"] += r["cost"]
        rej.update(r["rejected_at"])
        for c in r["cands"]:
            if not c["attempt"]:
                continue
            if c["tag"] and c["tag"] not in ("none", "untagged"):
                t["ideas"].add(c["tag"])
            for key, ctr in ((c["angle"], per_angle), (c["flavor"], per_flavor), (c["proposer"], per_prop)):
                if key:
                    ctr[key]["tries"] += 1
                    ctr[key]["wins"] += c["outcome"] == "kept"
                    ctr[key]["near"] += c["outcome"] == "near"
                    ctr[key]["cost"] += c["cost"]
    tot["targets"] = {k: dict(v, ideas=len(v["ideas"]), cost=round(v["cost"], 2)) for k, v in per_target.items()}
    hr = lambda d: {k: dict(v, hit_rate=round((v["wins"] + v["near"]) / v["tries"], 3) if v["tries"] else 0.0,
                            cost=round(v["cost"], 2)) for k, v in sorted(d.items())}
    tot["angles"], tot["flavors"], tot["proposers"] = hr(per_angle), hr(per_flavor), hr(per_prop)
    tot["rejected_at"] = dict(rej.most_common())
    return {"runs": rs, "summary": tot}


def _fmt_ratios(ratios):
    return ", ".join(f"{k} x{r['ratio']:.3f}" + (f" (rep x{r['replicate']:.3f})" if r.get("replicate") else "")
                     for k, r in ratios.items()) or "-"


def render_status(data):
    out = ["| run | target | date | steps | cand | cost | kept (commit, ratios) | near-misses on frontier | "
           "outcomes | branch |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in data["runs"]:
        kept = "; ".join(f"{c['tag'] or c['id']} `{(c['commit'] or '')[:7]}` {_fmt_ratios(c['ratios'])}"
                         for c in r["kept"]) or "-"
        wd = r["outcomes"].get("withdrawn")
        if wd:
            kept += f" ({wd} withdrawn)"
        fr = [c for c in r["near"] if c.get("status") == "frontier"]
        near = "; ".join(f"{c['id']} {c['tag']} x{c['score']:.3f}" for c in fr) or "-"
        if len(r["near"]) > len(fr):
            near += f" (+{len(r['near']) - len(fr)} off the frontier)"
        oc = ", ".join(f"{k} {v}" for k, v in sorted(r["outcomes"].items(), key=lambda kv: -kv[1]))
        br = r["branch"] if r["branch_exists"] else "(deleted)"
        flag = " LIVE" if r["live"] else ("" if r["complete"] else " (no report)")
        if r.get("promotion"):
            flag += f" [promotion: {r['promotion']['status']}]"
        out.append(f"| {r['id']}{flag} | {r['target']} | {r['date']} | {r['steps']} | {r['candidates']} | "
                   f"${r['cost']:.2f} | {kept} | {near} | {oc} | {br} |")
    s = data["summary"]
    out += ["", f"**Total:** {s['runs']} runs, {s['attempts']} attempts, ${s['cost']:.2f} proposer cost, "
            f"{s['wins']} kept win(s), {s['near']} near-miss(es)"
            + (f", ${s['cost_per_win']:.2f} per kept win" if s["cost_per_win"] else ", no kept win yet"), "",
            "| target | runs | attempts | distinct ideas | wins | near | cost |", "|---|---|---|---|---|---|---|"]
    for k, t in sorted(s["targets"].items()):
        out.append(f"| {k} | {t['runs']} | {t['attempts']} | {t['ideas']} | {t['wins']} | {t['near']} | ${t['cost']:.2f} |")
    for title, d in (("proposer", s["proposers"]), ("flavor", s["flavors"]), ("angle", s["angles"])):
        out += ["", f"| {title} | tries | wins | near | hit rate | cost |", "|---|---|---|---|---|---|"]
        for k, v in sorted(d.items(), key=lambda kv: -kv[1]["hit_rate"]):
            out.append(f"| {k} | {v['tries']} | {v['wins']} | {v['near']} | {v['hit_rate']:.0%} | ${v['cost']:.2f} |")
    out += ["", "Rejected at gate: " + (", ".join(f"{k} {v}" for k, v in s["rejected_at"].items()) or "none")
            + "  (explored = the proposer measured no gain and did not submit)"]
    return "\n".join(out)


def render_run(r):
    out = [f"# {r['id']}", "", f"target {r['target']}, {r['date']}, base `{(r['base'] or '?')[:10]}`, "
           f"branch `{r['branch']}`" + ("" if r["branch_exists"] else " (deleted)")
           + f", {r['steps']} step(s), {r['candidates']} candidates, ${r['cost']:.2f}"
           + (", LIVE" if r["live"] else ""), ""]
    out += ["| candidate | parent | flavor | angle | tag | outcome | class | kernel ratios | cost | commit |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for c in r["cands"]:
        out.append(f"| {c['id']} | {c['parent'] or ''} | {c['flavor'] or ''} | {c['angle'] or ''} | {c['tag']} | "
                   f"{c['outcome']} | {c['class'] or ''} | {_fmt_ratios(c['ratios'])} | ${c['cost']:.2f} | "
                   f"{(c['commit'] or '')[:10]} |")
    if r["tree"]:
        kids = defaultdict(list)
        for n in r["tree"]:
            kids[n.get("parent")].append(n)
        out += ["", "## Search tree", ""]

        def walk(n, depth):
            sc = n.get("score")
            sc = f"x{sc:.3f}" if isinstance(sc, (int, float)) and n.get("kind") not in ("root", "kept") else ""
            bits = [n["id"], n.get("kind", ""), n.get("tag") or "", sc, n.get("status", ""),
                    "BEST" if n["id"] == r["best"] else ""]
            out.append("  " * depth + "- " + " · ".join(b for b in bits if b))
            for ch in kids.get(n["id"], []):
                walk(ch, depth + 1)
        for root in kids.get(None, []):
            walk(root, 0)
    out += ["", "## Lessons written", ""] + ([f"- temper/lessons/{f}" for f in r["lessons"]] or ["- none"])
    if r.get("promotion"):
        out += ["", f"Promotion: {r['promotion']['status']} ({r['promotion'].get('branch') or '-'}), "
                f"see {r['dir']}/promotion.json"]
    return "\n".join(out)


# ================================================================================================
# bandit allocator
# ================================================================================================
@dataclass
class BanditCfg:
    gamma: float = 0.95          # per-attempt discount: old evidence fades (an arm can dry up)
    prior: tuple = (0.5, 0.5)    # Jeffreys Beta prior on the per-attempt hit rate (new arms: mean 0.5, wide)
    min_rate: float = 0.12       # an arm is exhausted when its 90% upper credible hit rate is below this ...
    exhaust_rounds: int = 2      # ... and its last this-many rounds (runs) had no win or near-miss
    samples: int = 4000          # Monte Carlo draws for quantiles / selection probabilities
    seed: int = 0


def near_reward(score, margin=0.02):
    """A near-miss is worth up to NEAR, in proportion to how close it came to the win margin (x1.005 is
    noise-level, x1.016 is most of the way to x1.02)."""
    if not isinstance(score, (int, float)) or score <= 1.0:
        return 0.0
    return round(NEAR * min(1.0, (score - 1.0) / margin), 4)


def arms_from_status(data, targets=None, proposers=None, margin=0.02):
    """{(target, proposer): [rounds]}, a round = one run: list of (reward, cost) per attempt, oldest
    first. Reward: kept win (still on its branch) 1, near-miss up to 0.5 (near_reward), else 0."""
    arms = defaultdict(list)
    for r in sorted(data["runs"], key=lambda r: r["id"]):
        by = defaultdict(list)
        for c in r["cands"]:
            if not c["attempt"]:
                continue
            rew = WIN if c["outcome"] == "kept" else near_reward(c["score"], margin) if c["outcome"] == "near" else 0.0
            by[c["proposer"]].append((rew, c["cost"]))
        for p, atts in by.items():
            arms[(r["target"], p)].append(atts)
    keys = set(arms)
    if targets and proposers:
        keys |= {(t, p) for t in targets for p in proposers}
        keys = {k for k in keys if k[0] in targets and k[1] in proposers}
    return {k: arms.get(k, []) for k in sorted(keys)}


def arm_stats(rounds, cfg, global_cpa):
    atts = [a for rd in rounds for a in rd]
    n = len(atts)
    S = F = 0.0
    for age, (rew, _) in enumerate(reversed(atts)):
        w = cfg.gamma ** age
        S += w * rew
        F += w * (1 - rew)
    a, b = cfg.prior[0] + S, cfg.prior[1] + F
    rng = np.random.default_rng(cfg.seed)
    upper = float(np.quantile(rng.beta(a, b, cfg.samples), 0.9))
    dry = 0
    for rd in reversed(rounds):
        if any(rew > 0 for rew, _ in rd):
            break
        dry += 1
    cost = sum(c for _, c in atts)
    cpa = cost / n if n and cost > 0 else global_cpa
    exhausted = bool(rounds) and dry >= cfg.exhaust_rounds and upper < cfg.min_rate
    return {"attempts": n, "rounds": len(rounds), "hits": round(sum(r for r, _ in atts), 2), "cost": round(cost, 2),
            "alpha": round(a, 3), "beta": round(b, 3), "mean": round(a / (a + b), 4), "upper90": round(upper, 4),
            "dry_rounds": dry, "cost_per_attempt": round(cpa, 3), "exhausted": exhausted,
            "value_per_usd": round(a / (a + b) / max(cpa, 1e-6), 4)}


def _global_cpa(arms):
    costs = [c for rounds in arms.values() for rd in rounds for _, c in rd if c > 0]
    return float(np.mean(costs)) if costs else 0.5


def choose(arms, cfg, rng):
    """One Thompson draw: the live arm with the highest sampled hits per dollar (None: all exhausted)."""
    g = _global_cpa(arms)
    best, bv = None, -1.0
    for k, rounds in arms.items():
        st = arm_stats(rounds, cfg, g)
        if st["exhausted"]:
            continue
        v = rng.beta(st["alpha"], st["beta"]) / max(st["cost_per_attempt"], 1e-6)
        if v > bv:
            best, bv = k, v
    return best


def plan(arms, cfg, budget, round_cost):
    """Allocation plan from current evidence (no spending): per-arm stats, Thompson selection
    probability per round, and the expected number of rounds and dollars per arm."""
    g = _global_cpa(arms)
    stats = {k: arm_stats(r, cfg, g) for k, r in arms.items()}
    live = [k for k in arms if not stats[k]["exhausted"]]
    rng = np.random.default_rng(cfg.seed)
    wins = Counter()
    if live:
        draws = np.stack([rng.beta(stats[k]["alpha"], stats[k]["beta"], cfg.samples) /
                          max(stats[k]["cost_per_attempt"], 1e-6) for k in live])
        for i in draws.argmax(0):
            wins[live[i]] += 1
    n_rounds = int(budget // round_cost) if round_cost > 0 else 0
    out = {}
    for k in arms:
        p = wins[k] / cfg.samples if live else 0.0
        out[k] = dict(stats[k], p_select=round(p, 3), exp_rounds=round(p * n_rounds, 2),
                      exp_usd=round(p * n_rounds * round_cost, 2))
    return {"rounds": n_rounds, "round_cost": round_cost, "arms": out, "all_exhausted": not live}


# ================================================================================================
# promote
# ================================================================================================
def _run_dir(run_id):
    d = config.RUNS / run_id
    if not d.is_dir():
        cand = [x for x in run_dirs(True) if x.name.startswith(run_id) or x.name.endswith(run_id)]
        if len(cand) != 1:
            raise SystemExit(f"run {run_id!r} not found in {config.RUNS}" + (f" (ambiguous: {cand})" if cand else ""))
        d = cand[0]
    return d


def plan_promote(run_id, onto="main"):
    """What promote would do: which kept commits, onto which base, whether they apply cleanly
    (checked with git merge-tree, no worktree), whether they are already in the base."""
    d = _run_dir(run_id)
    r = load_run(d)
    onto_rev = tree.rev(onto)
    p = {"run": d.name, "run_dir": str(d), "target": r["target"], "branch": r["branch"], "onto": onto,
         "onto_rev": onto_rev, "promote_branch": f"promote/{d.name}", "commits": [], "problems": []}
    if not r["branch_exists"]:
        p["problems"].append(f"branch {r['branch']} does not exist (nothing kept, or withdrawn)")
        return p
    base = r["base"] or _git("merge-base", onto_rev, r["branch"]).stdout.strip()
    revs = _git("rev-list", "--reverse", f"{base}..{r['branch']}").stdout.split()
    upstream = {ln[2:] for ln in _git("cherry", onto_rev, r["branch"], base).stdout.splitlines() if ln.startswith("- ")}
    prev = onto_rev
    for c in revs:
        subj = _git("log", "-1", "--format=%s", c).stdout.strip()
        body = _git("log", "-1", "--format=%B", c).stdout
        files = _git("diff-tree", "--no-commit-id", "--name-only", "-r", c).stdout.split()
        cid = re.search(r"candidate (\S+)\s*$", body.strip())
        e = {"commit": c, "subject": subj, "candidate": cid.group(1) if cid else None, "files": files}
        if subj.startswith("temper: replay starting point") or subj.startswith("temper: start from"):
            e["skip"] = "not a kept change"
        elif c in upstream or _git("merge-base", "--is-ancestor", c, onto_rev).returncode == 0:
            e["skip"] = f"already in {onto}"
        elif set(files) - config.ALLOWED:
            e["skip"] = None
            p["problems"].append(f"{c[:10]} touches files outside {sorted(config.ALLOWED)}: {files}")
        if not e.get("skip"):
            m = _git("merge-tree", "--write-tree", f"--merge-base={c}^", prev, c)
            e["applies"] = m.returncode == 0
            if m.returncode == 0:
                t = m.stdout.split()[0]
                prev = _git("commit-tree", t, "-p", prev, "-m", "temper promote dry check").stdout.strip()
            else:
                p["problems"].append(f"{c[:10]} does not apply cleanly on {onto} ({onto_rev[:10]})")
            v = next((x for x in r["cands"] if x["id"] == e["candidate"]), None)
            if v:
                e["run_evidence"] = {"tag": v["tag"], "class": v["class"], "ratios": v["ratios"]}
        p["commits"].append(e)
    todo = [e for e in p["commits"] if not e.get("skip")]
    if not todo and not p["problems"]:
        p["problems"].append(f"nothing to promote: every kept commit is already in {onto}")
    if _git("rev-parse", "--verify", "-q", p["promote_branch"]).returncode == 0:
        p["problems"].append(f"branch {p['promote_branch']} already exists (delete it to re-promote)")
    p["steps"] = [
        f"worktree of {onto} ({onto_rev[:10]}) at {d}/promote/ws; cherry-pick -x " +
        ", ".join(e["commit"][:10] for e in todo),
        f"judge the combined generator against {onto_rev[:10]}'s: every gate, kernel A/B with replication, "
        "e2e A/B, then the full 120-prompt identity / KL gate (Judge.evaluate + confirm); must be a win",
        "regenerate shared/kernels_t2.ptx.inc (sandboxed generator); make inference gpu gpu-kv8 gpu-kv16 gpu-pdl",
        "scripts/test_ptx.py and scripts/regress.py in that worktree (GPU shared lock)",
        f"commit the include + a docs/ROADMAP.md progress-log line; create local branch {p['promote_branch']} "
        "(no merge, no push)"]
    return p


def print_plan(p):
    print(f"promote {p['run']} ({p['target']}) onto {p['onto']} = {p['onto_rev'][:10]} -> {p['promote_branch']}")
    for e in p["commits"]:
        ev = e.get("run_evidence")
        print(f"  {e['commit'][:10]} {e['subject'][:90]}" + (f"  [skip: {e['skip']}]" if e.get("skip") else
              f"  [{'applies cleanly' if e.get('applies') else 'CONFLICT'}]"))
        if ev:
            print(f"      run evidence: class {ev['class']}, {_fmt_ratios(ev['ratios'])}")
    print("steps:")
    for i, s in enumerate(p.get("steps", []), 1):
        print(f"  {i}. {s}")
    for pr in p["problems"]:
        print("  PROBLEM:", pr)


def _roadmap_line(p, v, regress_line, todo):
    kb = v.get("kernel_bench") or {}
    ratios = ", ".join(f"{k} x{b['median_ratio']:.3f}" + (f" (replicated x{b['replicate']['median_ratio']:.3f})"
                                                          if b.get("replicate") else "") for k, b in kb.items())
    ident = next((g for g in v.get("gates", []) if g["gate"].startswith(("identical", "kl")) and
                  g["gate"] not in ("kl24",)), None)
    tags = ", ".join(e["subject"].split("temper: ", 1)[-1].split(" (")[0] for e in todo)
    if str(v.get("decision", "")).startswith("win ("):  # a single-measurement regression did not replicate
        ratios += "; " + v["decision"][4:].strip("()")
    return (f"- {date.today()} — R10: promoted Temper run {p['run']} ({tags}) onto `{p['onto_rev'][:7]}`: re-judged "
            f"there, class {v.get('class')}, {ratios}, {ident['gate'] if ident else 'full gate'} passed; test_ptx ALL "
            f"PASS, regress {regress_line}; branch `{p['promote_branch']}` (cherry-picked "
            + ", ".join(f"`{e['commit'][:7]}`" for e in todo) + ").")


def promote(run_id, onto="main", yes=False, settings=None, allow_preexisting=False):
    from .config import Settings
    from .judge import Judge
    p = plan_promote(run_id, onto)
    d = Path(p["run_dir"])
    prev = _rj(d / "promotion.json")
    pdir = d / "promote"
    ev = {"plan": p, "status": "planned", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {},
          "previous_attempts": ((prev or {}).get("previous_attempts", []) +
                                ([{k: prev.get(k) for k in ("status", "started", "finished", "failure", "verdict",
                                                             "regression_replication", "checks")}]
                                 if prev and prev.get("status") != "planned" else []))}
    print_plan(p)
    if p["problems"]:
        ev["status"] = "refused: " + "; ".join(p["problems"])
        wjson(d / "promotion.json", ev)
        print("refused:", "; ".join(p["problems"]))
        return 1
    if not yes:
        wjson(d / "promotion.json", ev)
        print("\ndry run: nothing done. Re-run with --yes to execute (GPU: ~10-20 min).")
        return 0
    if pdir.exists():
        for w in ("ws", "judge"):
            tree.remove(pdir / w)
        shutil.rmtree(pdir, ignore_errors=True)
    pdir.mkdir(parents=True)
    log = Log(pdir / "promote.log")
    todo = [e for e in p["commits"] if not e.get("skip")]
    judge = None
    ws = tree.add(pdir / "ws", p["onto_rev"])

    def fail(stage, why):
        ev["status"] = f"failed at {stage}"
        ev["failure"] = why
        ev["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        wjson(d / "promotion.json", ev)
        log(f"PROMOTION FAILED at {stage}: {str(why)[:600]}")
        return 1
    try:
        # 1. cherry-pick ------------------------------------------------------------------------
        for e in todo:
            r = sh(["git", "cherry-pick", "-x", e["commit"]], cwd=ws, check=False)
            if r.returncode != 0:
                sh(["git", "cherry-pick", "--abort"], cwd=ws, check=False)
                return fail("cherry-pick", f"{e['commit'][:10]}: {r.stderr.strip()[:400]}")
            e["picked"] = tree.rev("HEAD", cwd=ws)
            log(f"cherry-picked {e['commit'][:10]} -> {e['picked'][:10]}")
        ok, why = tree.scope(ws, p["onto_rev"])
        ev["checks"]["scope"] = {"ok": ok, "detail": why}
        if not ok:
            return fail("scope", why)
        # 2. full judge against the new base ----------------------------------------------------
        s = settings or Settings()
        log(f"judging the combined generator against {p['onto_rev'][:10]} (full gates)")
        base_gen = sh(["git", "show", f"{p['onto_rev']}:{config.GEN}"], cwd=config.ROOT).stdout
        ev["harness_errors"] = []
        for attempt in range(3):
            judge = Judge(pdir, p["onto_rev"], base_gen, s, log)
            v = judge.evaluate("promote", ws=ws, ws_base=p["onto_rev"])
            err = next((g for g in v.get("gates", []) if g["gate"] == "error"), None)
            # A crash of the harness itself is not a verdict on the candidate: shared-GPU CUDA errors
            # (the judge marks them), or an engine output that is not valid UTF-8 (e2e reads it as
            # text; a prompt whose next token is a partial UTF-8 byte crashes the reader). Retry
            # with a fresh judge and a fresh secret seed (new hidden shapes and KL prompts).
            if not err or not (err.get("infrastructure") or "codec can't decode" in str(err.get("error"))):
                break
            ev["harness_errors"].append(str(err.get("error"))[:300])
            log(f"harness error, not a verdict ({str(err.get('error'))[:120]}); retrying with a fresh seed")
            judge.close()
            judge = None
            for sub in ("secret", "cand", "bin"):
                shutil.rmtree(pdir / sub, ignore_errors=True)
        replicated = _replicate_regressions(judge, v, s, log)
        ev["regression_replication"] = replicated
        confirmed = bool(v["win"] or replicated.get("overturned")) and judge.confirm(v)
        ev["verdict"] = {k: v.get(k) for k in ("ok", "win", "class", "changed", "kernel_bench", "e2e", "e2e_checked",
                                                "score", "decision", "failed", "seconds")}
        ev["verdict"]["gates"] = [{k: g[k] for k in g if k not in ("tail", "stderr")} for g in v.get("gates", [])]
        ev["checks"]["judge"] = {"ok": confirmed, "decision": v.get("decision"), "failed": v.get("failed")}
        log(f"judge: {'WIN, confirmed' if confirmed else v.get('decision') or 'rejected at ' + str(v.get('failed'))}")
        if not confirmed:
            return fail("judge", (v.get("decision") or f"rejected at {v.get('failed')}") + "; kernels: " +
                        _fmt_ratios(_kernel_ratios(v)))
        cand_inc = (pdir / "cand/promote/kernels_t2.ptx.inc").read_text()
        judge.close()
        judge = None
        # 3. regenerate the include (sandboxed: the generator came from a proposer) and build ----
        inc = ws / config.INC
        ok, err = tree.generate(ws / config.GEN, inc)
        if not ok:
            return fail("generate", err)
        ev["checks"]["include"] = {"ok": inc.read_text() == cand_inc, "sha": sha(inc.read_text()),
                                   "same_as_judged": inc.read_text() == cand_inc}
        if inc.read_text() != cand_inc:
            return fail("include", "regenerated include differs from the judged one")
        log("building inference gpu gpu-kv8 gpu-kv16 gpu-pdl")
        t0 = time.time()
        r = sh(["make", "-s", "inference", "gpu", "gpu-kv8", "gpu-kv16", "gpu-pdl"], cwd=ws, check=False, timeout=3600)
        ev["checks"]["build"] = {"ok": r.returncode == 0, "seconds": round(time.time() - t0, 1),
                                 "binaries": sorted(x.name for x in (ws / "build").glob("asm-llm*"))}
        if r.returncode != 0:
            return fail("build", (r.stdout + r.stderr)[-1500:])
        # 4. end-to-end suite in the worktree --------------------------------------------------
        log("scripts/test_ptx.py")
        r = sh([config.PY, "scripts/test_ptx.py"], cwd=ws, check=False, timeout=3600, gpu=True)
        (pdir / "test_ptx.log").write_text(r.stdout + r.stderr)
        tp_ok = r.returncode == 0 and "ALL PASS" in r.stdout
        ev["checks"]["test_ptx"] = {"ok": tp_ok, "passed": r.stdout.count("PASS "),
                                    "failures": [ln.strip() for ln in r.stdout.splitlines() if "FAIL" in ln][:20]}
        if not tp_ok:
            return fail("test_ptx", ev["checks"]["test_ptx"]["failures"] or r.stderr[-800:])
        models = ws / "models"
        if not models.exists():
            models.symlink_to(config.MODEL.parent)  # untracked, never committed (scope was checked above)
        log("scripts/regress.py")
        r = sh([config.PY, "scripts/regress.py", "--model", config.MODEL, "--tokenizer", config.TOKENIZER], cwd=ws,
               check=False, timeout=7200, gpu=True)
        (pdir / "regress.log").write_text(r.stdout + r.stderr)
        summ = next((ln.strip() for ln in reversed(r.stdout.splitlines()) if "checks passed" in ln), "")
        fails = [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("FAIL")]
        ev["checks"]["regress"] = {"ok": r.returncode == 0, "summary": summ, "failures": fails}
        if r.returncode != 0:
            if allow_preexisting:
                base_fails = _regress_on(p["onto_rev"], pdir, log)
                new = [f for f in fails if f.split()[1] not in base_fails]
                ev["checks"]["regress"].update(base_failures=sorted(base_fails), new_failures=new, ok=not new)
                if new:
                    return fail("regress", new)
            else:
                return fail("regress", fails or r.stderr[-800:])
        # 5. promotion commit + branch ------------------------------------------------------------
        rm = ws / "docs/ROADMAP.md"
        line = _roadmap_line(p, v, summ.split(" checks")[0] if summ else "passed", todo)
        text = rm.read_text()
        anchor = re.search(r"## Progress log\n\n[^\n]*\n\n", text)
        text = text[:anchor.end()] + line + "\n" + text[anchor.end():] if anchor else text.rstrip() + "\n" + line + "\n"
        rm.write_text(text)
        sh(["git", "add", config.INC, "docs/ROADMAP.md"], cwd=ws)
        kb = v.get("kernel_bench") or {}
        msg = (f"temper promote: {p['run']} onto {p['onto_rev'][:10]}\n\n"
               f"Regenerated {config.INC} from the promoted generator.\n"
               f"Re-judged against {p['onto_rev'][:10]}: class {v.get('class')}, "
               + ", ".join(f"{k} x{b['median_ratio']:.3f}" for k, b in kb.items())
               + f"; gates: {', '.join(g['gate'] for g in v['gates'])}.\n"
               f"test_ptx ALL PASS; regress {summ or 'passed'}.\nEvidence: {d}/promotion.json")
        if sh(["git", "diff", "--cached", "--quiet"], cwd=ws, check=False).returncode != 0:
            sh(["git", "commit", "-q", "-m", msg], cwd=ws)
        head = tree.rev("HEAD", cwd=ws)
        sh(["git", "branch", p["promote_branch"], head], cwd=config.ROOT)
        ev.update(status="promoted", branch=p["promote_branch"], head=head, roadmap_line=line,
                  finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                  merge_command=_merge_command(p["onto"], p["promote_branch"]))
        wjson(d / "promotion.json", ev)
        log(f"promoted: branch {p['promote_branch']} at {head[:10]}")
        print("\nAll checks passed. Nothing was merged or pushed. To merge after review:\n  " + ev["merge_command"])
        return 0
    except Exception as e:  # noqa: BLE001
        return fail("error", repr(e))
    finally:
        if judge is not None:
            judge.close()
        tree.remove(ws)


def _merge_command(onto, branch):
    """The command for the human: in the checkout that has `onto` checked out, if any."""
    wt = None
    for block in _git("worktree", "list", "--porcelain").stdout.split("\n\n"):
        lines = block.splitlines()
        if f"branch refs/heads/{onto}" in lines:
            wt = next((ln[9:] for ln in lines if ln.startswith("worktree ")), None)
    if wt:
        return f"git -C {wt} merge --ff-only {branch}"
    return f"git checkout {onto} && git merge --ff-only {branch}"


def _replicate_regressions(judge, v, s, log):
    """The judge replicates a kernel win in a fresh process but rejects on a single measurement of a
    regression (any changed kernel below 1 - margin). A side kernel at x0.97 with win_frac ~0.4 is
    within this GPU's noise (run 6: glu x0.988; the same change re-judged on temper-dev: x0.966, then
    x1.003 and x1.020 with 24 rounds). Here a regression must replicate too: each regressing kernel
    is measured twice more in fresh processes with twice the rounds; the rejection is overturned only
    if BOTH re-measurements clear 1 - margin and nothing else stood in the way (correct, a replicated
    kernel win, no end-to-end regression). Everything is recorded in promotion.json."""
    from .judge import probe
    dec = str(v.get("decision", ""))
    kb = v.get("kernel_bench") or {}
    if v.get("win") or not v.get("ok") or dec != "no win: kernel regression":
        return {"needed": False}
    wins = [k for k, b in kb.items() if min(b["median_ratio"], b.get("replicate", b)["median_ratio"]) >= 1 + s.margin
            and min(b["win_frac"], b.get("replicate", b)["win_frac"]) >= s.win_frac]
    regs = [k for k, b in kb.items() if b["median_ratio"] < 1 - s.margin]
    out = {"needed": True, "kernels": {}, "replicated_wins": wins}
    if not wins or not regs:
        return out
    inc = judge.dir / "cand" / v["id"] / "kernels_t2.ptx.inc"
    for k in regs:
        ms = []
        for _ in range(2):
            b = probe(judge.scripts, "bench", "--base", judge.kernels_ptx, judge.base["inc_path"], "--cand",
                      judge.kernels_ptx, inc, "--kernel", k, "--rounds", 2 * s.bench_rounds)
            ms.append({kk: b[kk] for kk in ("median_ratio", "win_frac", "base_med_us", "cand_med_us")})
        out["kernels"][k] = {"first": kb[k]["median_ratio"], "replicates": ms,
                             "cleared": all(m["median_ratio"] >= 1 - s.margin for m in ms)}
        log(f"regression replication {k}: x{kb[k]['median_ratio']:.3f} then "
            + ", ".join(f"x{m['median_ratio']:.3f}" for m in ms))
    out["overturned"] = all(x["cleared"] for x in out["kernels"].values())
    if out["overturned"]:
        v["decision"] = "win (kernel regression did not replicate: " + ", ".join(
            f"{k} " + "/".join(f"x{m['median_ratio']:.3f}" for m in x["replicates"])
            for k, x in out["kernels"].items()) + ")"
    return out


def _regress_on(rev, pdir, log):
    """Failing regress checks on the base itself (only with --allow-preexisting)."""
    ws = tree.add(pdir / "base-ws", rev)
    try:
        sh(["make", "-s", "inference", "gpu", "gpu-kv8", "gpu-kv16"], cwd=ws, timeout=3600)
        (ws / "models").symlink_to(config.MODEL.parent)
        r = sh([config.PY, "scripts/regress.py", "--model", config.MODEL, "--tokenizer", config.TOKENIZER], cwd=ws,
               check=False, timeout=7200, gpu=True)
        (pdir / "regress-base.log").write_text(r.stdout + r.stderr)
        log("regress on the base:", next((ln for ln in reversed(r.stdout.splitlines()) if "checks passed" in ln), "?"))
        return {ln.split()[1] for ln in r.stdout.splitlines() if ln.strip().startswith("FAIL")}
    finally:
        tree.remove(ws)


# ================================================================================================
# campaign
# ================================================================================================
CAMPAIGN_DEFAULTS = {"name": "campaign", "targets": [], "proposers": [DEFAULT_PROPOSER], "max_cost": 20.0,
                     "per_run_max_cost": 6.0, "budget": 2.0, "k": 2, "steps": 1, "mode": "parallel",
                     "max_parallel": 3, "flavors": "invariant,architecture", "max_rounds": 50,
                     "bandit": {}}


def run_supports_proposer():
    r = subprocess.run([config.PY, "-m", "temper", "run", "--help"], cwd=config.ROOT, capture_output=True, text=True)
    return "--proposer" in r.stdout


def normalize_specs(specs, supported):
    """Without `run --proposer` every spec falls back to Claude Code (its model if given)."""
    if supported:
        return list(dict.fromkeys(specs)), None
    out, notes = [], []
    for s in specs:
        kind, _, model = s.partition(":")
        fb = f"claude-code:{model}" if kind == "claude-code" and model else DEFAULT_PROPOSER
        if fb != s:
            notes.append(f"{s} -> {fb}")
        out.append(fb)
    return list(dict.fromkeys(out)), ("`temper run` has no --proposer option yet: falling back to Claude Code ("
                                      + (", ".join(notes) or "no change") + ")")


def _run_args(cfg, target, spec, max_cost, supported):
    a = [config.PY, "-m", "temper", "run", "--target", target, "--k", cfg["k"], "--steps", cfg["steps"],
         "--mode", cfg["mode"], "--max-parallel", cfg["max_parallel"], "--max-cost", f"{max_cost:.2f}",
         "--budget", f"{min(cfg['budget'], max_cost):.2f}", "--flavors", cfg["flavors"]]
    if supported:
        a += ["--proposer", spec]
    else:
        a += ["--model", spec.partition(":")[2] or "opus"]
    return [str(x) for x in a]


def _subprocess_runner(args, log_file):
    return subprocess.run(args, cwd=config.ROOT, stdout=log_file, stderr=subprocess.STDOUT).returncode


def campaign(cfg_path, dry_run=False, runs=None, runner=None):
    """runner(args, log_file) -> returncode runs one round (default: `temper run` as a subprocess)."""
    cfg = {**CAMPAIGN_DEFAULTS, **json.loads(Path(cfg_path).read_text())}
    bc = BanditCfg(**{k: (tuple(v) if k == "prior" else v) for k, v in cfg["bandit"].items()})
    if not cfg["targets"]:
        raise SystemExit("campaign config needs 'targets'")
    supported = run_supports_proposer()
    specs, note = normalize_specs(cfg["proposers"], supported)
    if note:
        print("NOTE:", note)
    cdir = Path(runs or config.RUNS) / f"campaign-{time.strftime('%Y%m%d-%H%M%S')}-{cfg['name']}"
    rec = {"config": cfg, "proposers_used": specs, "note": note, "dry_run": dry_run, "decisions": [], "spent": 0.0}
    rng = np.random.default_rng(bc.seed or None)
    spent, dry_rounds = 0.0, 0
    for rnd in range(cfg["max_rounds"]):
        data = collect(runs=runs)
        arms = arms_from_status(data, cfg["targets"], specs)
        left = cfg["max_cost"] - spent
        cap = min(cfg["per_run_max_cost"], left)
        pl = plan(arms, bc, left, cfg["per_run_max_cost"])
        if dry_run:
            rec["plan"] = {f"{t} | {p}": a for (t, p), a in pl["arms"].items()}
            rec["plan_rounds"] = pl["rounds"]
            print(render_plan(pl, cfg))
            break
        if cap < max(0.5, min(cfg["budget"], 1.0)):
            rec["stop"] = f"budget spent (${spent:.2f} of ${cfg['max_cost']:.2f})"
            break
        if pl["all_exhausted"]:
            rec["stop"] = "every arm looks exhausted (dry recent rounds and a low upper credible hit rate)"
            break
        arm = choose(arms, bc, rng)
        st = pl["arms"][arm]
        reason = (f"Thompson draw: {arm[0]} with {arm[1]}: posterior mean hit rate {st['mean']:.3f} "
                  f"(90% upper {st['upper90']:.3f}) at ${st['cost_per_attempt']:.2f}/attempt over {st['attempts']} "
                  f"attempts in {st['rounds']} runs; selection probability {st['p_select']:.2f}")
        print(f"round {rnd}: {reason}; run max ${cap:.2f}")
        before = {x.name for x in run_dirs(runs=runs)}
        cdir.mkdir(parents=True, exist_ok=True)
        args = _run_args(cfg, arm[0], arm[1], cap, supported)
        if rnd and runner is None:
            from .util import cooldown
            cooldown()   # pause between rounds so the GPU is not loaded for hours without a break
        t0 = time.time()
        with open(cdir / f"round{rnd}.log", "w") as f:
            rc = (runner or _subprocess_runner)(args, f)
        new = sorted(x.name for x in run_dirs(runs=runs) if x.name not in before and x.name.endswith(arm[0]))
        res = load_run(Path(runs or config.RUNS) / new[-1]) if new else None
        cost = res["cost"] if res else 0.0
        spent += cost
        hit = bool(res and (res["kept"] or res["near"]))
        dry_rounds = 0 if hit else dry_rounds + 1
        rec["decisions"].append({
            "round": rnd, "arm": {"target": arm[0], "proposer": arm[1]}, "reason": reason, "run_max_cost": cap,
            "command": " ".join(args), "returncode": rc, "minutes": round((time.time() - t0) / 60, 1),
            "run": res["id"] if res else None, "cost": cost,
            "kept": [{"id": c["id"], "tag": c["tag"], "commit": c["commit"], "ratios": c["ratios"]} for c in res["kept"]]
            if res else [], "near": [{"id": c["id"], "score": c["score"]} for c in res["near"]] if res else [],
            "arm_stats_before": st})
        rec["spent"] = round(spent, 4)
        wjson(cdir / "campaign.json", rec)
        if res and res["outcomes"].get("proposer-error") and not res["attempts"]:
            rec["stop"] = "the run had only proposer errors (account limit?): stopping"
            break
    if not dry_run:
        cdir.mkdir(parents=True, exist_ok=True)
        rec.setdefault("stop", "max_rounds reached")
        rec["final"] = {f"{t} | {p}": a for (t, p), a in
                        plan(arms_from_status(collect(runs=runs), cfg["targets"], specs), bc, 0, 1)["arms"].items()}
        wjson(cdir / "campaign.json", rec)
        (cdir / "summary.md").write_text(render_campaign(rec))
        print(render_campaign(rec))
        print(f"campaign record: {cdir}/campaign.json")
    return rec


def render_plan(pl, cfg):
    out = [f"Allocation plan from current evidence: ${cfg['max_cost']:.2f} total, ${cfg['per_run_max_cost']:.2f} per "
           f"run -> {pl['rounds']} round(s) (one run each, chosen by a Thompson draw on hits per dollar; "
           "evidence is re-read after every round)", "",
           "| target | proposer | runs | attempts | hits | cost | mean hit rate | 90% upper | dry rounds | $/attempt "
           "| exhausted | P(select) | expected rounds | expected $ |", "|" + "---|" * 14]
    for (t, p), a in sorted(pl["arms"].items(), key=lambda kv: -kv[1]["p_select"]):
        out.append(f"| {t} | {p} | {a['rounds']} | {a['attempts']} | {a['hits']} | ${a['cost']:.2f} | {a['mean']:.3f} | "
                   f"{a['upper90']:.3f} | {a['dry_rounds']} | ${a['cost_per_attempt']:.2f} | "
                   f"{'yes' if a['exhausted'] else 'no'} | {a['p_select']:.2f} | {a['exp_rounds']} | ${a['exp_usd']:.2f} |")
    if pl["all_exhausted"]:
        out.append("\nEvery arm looks exhausted: a campaign would stop immediately.")
    return "\n".join(out)


def render_campaign(rec):
    out = [f"# Temper campaign {rec['config']['name']}", "",
           f"Spent ${rec['spent']:.2f} of ${rec['config']['max_cost']:.2f}; stop: {rec.get('stop')}."]
    if rec.get("note"):
        out.append(f"Note: {rec['note']}")
    out += ["", "| round | target | proposer | run | cost | kept | near-misses | why |", "|---|---|---|---|---|---|---|---|"]
    for dcs in rec["decisions"]:
        out.append(f"| {dcs['round']} | {dcs['arm']['target']} | {dcs['arm']['proposer']} | {dcs['run']} | "
                   f"${dcs['cost']:.2f} | " + ("; ".join(f"{k['tag']} `{(k['commit'] or '')[:7]}` {_fmt_ratios(k['ratios'])}"
                                                     for k in dcs["kept"]) or "-")
                   + f" | {len(dcs['near'])} | {dcs['reason']} |")
    if rec.get("final"):
        out += ["", "Arm state after the campaign:", ""]
        for k, a in rec["final"].items():
            out.append(f"- {k}: mean {a['mean']:.3f}, upper {a['upper90']:.3f}, dry rounds {a['dry_rounds']}"
                       + (" (exhausted)" if a["exhausted"] else ""))
    return "\n".join(out) + "\n"


# ================================================================================================
# consolidate: per-target playbooks
# ================================================================================================
PLAYBOOKS = lessons.PLAYBOOKS
NUM = re.compile(r"(?<![A-Za-z0-9_.\-/])[-+]?x?(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![A-Za-z_]|\.\d)")
CITE = re.compile(r"\[?`?((?:temper/lessons/)?[\w.\-]+\.md)`?\]?")
PITFALL = re.compile(r"artifact|warm|noisy|clock|bimodal|replicat|DRAM-resident|fits (?:in )?the \d+ MB L2", re.I)
NEAR_TXT = re.compile(r"near-miss|repeatable|at the margin|below the margin|sub-margin|worth re-testing|"
                      r"worth combining|combine", re.I)


def target_lessons(target):
    """Lessons for this target (exact) and related ones (same kernel family, e.g. matmul_t2q_*)."""
    fam = "_".join(target.split("_")[:2])
    exact, related = [], []
    for l in lessons.load():
        t = l.get("target", "")
        if t == target:
            exact.append(l)
        elif t.startswith(fam) or fam.startswith(t):
            related.append(l)
    return exact, related


def _source_text(ls):
    return "\n".join(f"{l['file'].name}\n" + "\n".join(f"{k}: {v}" for k, v in l.items() if k not in ("file", "text"))
                     + "\n" + l["text"] for l in ls)


def numbers(text):
    """Numeric values in text, with citations, code identifiers and list markers removed."""
    text = CITE.sub(" ", text)
    text = re.sub(r"^\s*(?:[-*]|\d+\.)\s", " ", text, flags=re.M)
    out = []
    for m in NUM.finditer(text):
        s = m.group(1)
        try:
            out.append((s, float(s)))
        except ValueError:
            pass
    return out


def validate(playbook_body, sources, known_files):
    """Problems (empty = valid): numbers not present in the sources, citations of files that do not
    exist, no citation at all."""
    src_vals = {v for _, v in numbers(sources)} | {round(v, 6) for _, v in numbers(sources)}
    src_strs = {s for s, _ in numbers(sources)}
    bad = []
    for s, v in numbers(playbook_body):
        if s in src_strs or v in src_vals or round(v, 6) in src_vals:
            continue
        bad.append(f"number {s} does not occur in the lessons")
    cites = {Path(c).name for c in CITE.findall(playbook_body)}
    missing = sorted(c for c in cites if c not in known_files)
    if missing:
        bad.append(f"cites files that do not exist: {missing}")
    if not cites:
        bad.append("cites no lesson file")
    return sorted(set(bad))


def _first_sentence(text, pat, limit=260):
    for sent in re.split(r"(?<=[.;])\s+|\n+", text):
        if pat.search(sent):
            sent = sent.strip()
            return sent if len(sent) <= limit else sent[:limit].rsplit(" ", 1)[0] + " ..."
    return None


def _family(l, target):
    """The technique family: the angle the run gave the proposer (from its verdict), else the angle
    whose keywords match the tag."""
    from .search import ANGLES
    src = str(l.get("source", ""))
    if "/" in src and not src.startswith("manual"):
        run, cid = src.split("/", 1)
        v = _rj(config.RUNS / run.replace("run ", "").strip() / "cand" / cid / "verdict.json") or {}
        if (v.get("task") or {}).get("angle"):
            return v["task"]["angle"]
    tag = l.get("tag", "")
    for fl, fams in ANGLES.items():
        for name, _, kws in fams:
            if any(kw in tag for kw in kws):
                return name
    return "uncategorized"


def deterministic_playbook(target):
    """A summary that only quotes the lesson files (validates by construction)."""
    exact, related = target_lessons(target)
    out = []
    wins = [l for l in exact if l.get("outcome") == "win"]
    out += ["## What worked", ""]
    out += [f"- {l.get('tag')}: {l.get('evidence')} [{l['file'].name}]" for l in wins] or \
           ["- nothing kept for this target yet"]
    rel_w = [l for l in related if l.get("outcome") == "win"]
    out += [f"- related ({l.get('target')}) {l.get('tag')}: {l.get('evidence')} [{l['file'].name}]" for l in rel_w]
    out += ["", "## Exhausted (measured, no gain)", ""]
    by = defaultdict(list)
    for l in exact:
        if l.get("outcome") in ("neutral", "loss", "invalid"):
            by[_family(l, target)].append(l)
    for fam, ls in sorted(by.items(), key=lambda kv: -len(kv[1])):
        out.append(f"- family {fam}: " + "; ".join(
            f"{l.get('tag')} ({l.get('outcome')}) [{l['file'].name}]" for l in ls))
    if not by:
        out.append("- nothing recorded")
    out += ["", "## Open directions", ""]
    opens = []
    for l in exact + related:
        s = _first_sentence(l["text"] + "\n" + l.get("evidence", ""), NEAR_TXT)
        if s and l.get("outcome") != "win":
            opens.append(f"- {l.get('tag')}: {s} [{l['file'].name}]")
    from .search import ANGLES
    tried = set(by) | {_family(l, target) for l in wins}
    untried = [n for fams in ANGLES.values() for n, _, _ in fams if n not in tried]
    out += opens or ["- no near-miss recorded"]
    if untried:
        out.append("- technique families with no lesson for this target yet: " + ", ".join(untried))
    out += ["", "## Measurement pitfalls", ""]
    pits = []
    for l in exact + related:
        s = _first_sentence(l["text"] + "\n" + l.get("evidence", ""), PITFALL)
        if s:
            pits.append(f"- {l.get('tag')}: {s} [{l['file'].name}]")
    out += pits[:8] or ["- none recorded"]
    return "\n".join(out) + "\n"


LLM_SYSTEM = ("You consolidate an evidence library for an automatic GPU-kernel optimizer into a compact playbook "
              "for the next proposer. You never invent facts or numbers.")


def _llm_prompt(target, ls):
    return f"""Write a playbook for the GPU kernel `{target}` from the lesson files below.

Sections (markdown, exactly these H2 headings, bullets only, no numbered lists, no H1):
## What worked
## Exhausted (measured, no gain)
## Open directions
## Measurement pitfalls

Rules:
- Every bullet ends with the lesson file(s) it rests on, as [file-name.md] (names exactly as given).
- Copy every number verbatim from the lessons (ratios like x1.023, microseconds, GB/s, percentages,
  register counts). Do NOT compute, round or estimate any new number; if unsure, leave the number out.
- Group exhausted ideas by technique family and say briefly WHY they did not help (as the lessons say).
- Open directions: only what the lessons themselves suggest (near-misses, repeatable sub-margin gains,
  levers named in the text) plus families with no lesson.
- At most ~60 lines. Output only the markdown.

LESSON FILES:
{_source_text(ls)}
"""


def _complete(spec, system, prompt, max_usd, log):
    """providers.complete if implemented, else the Claude Code CLI headless (small budget)."""
    from . import providers
    fn = getattr(providers, "complete", None)
    if callable(fn):
        try:
            r = fn(spec, system, [{"role": "user", "content": prompt}], max_tokens=4096)
            return r.text, float(getattr(r, "cost_usd", 0.0) or 0.0), f"providers.complete({spec})"
        except Exception as e:  # noqa: BLE001
            log(f"providers.complete({spec}) failed: {e}; trying the Claude Code CLI")
    if not shutil.which("claude"):
        raise RuntimeError("no LLM: providers.complete is not implemented and `claude` is not on PATH")
    kind, _, model = spec.partition(":")
    model = model if kind == "claude-code" and model else "sonnet"
    wd = config.RUNS / "consolidate"
    wd.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["claude", "-p", prompt, "--model", model, "--max-budget-usd", f"{max_usd:.2f}",
                        "--output-format", "json", "--append-system-prompt", system,
                        "--disallowedTools", "Bash", "Edit", "Write", "NotebookEdit", "WebFetch", "WebSearch"],
                       cwd=wd, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    res = json.loads(r.stdout)
    if res.get("is_error"):
        raise RuntimeError(f"claude -p error: {str(res.get('result'))[:300]}")
    return res.get("result", ""), float(res.get("total_cost_usd", 0.0)), f"claude -p --model {model}"


def consolidate(target, spec=None, max_usd=0.5, use_llm=True, out_dir=None, log=print, repairs=1):
    exact, related = target_lessons(target)
    ls = exact + related
    if not ls:
        log(f"{target}: no lessons, no playbook")
        return None
    known = {l["file"].name for l in ls}
    sources = _source_text(ls)
    body, method, cost, rejected = None, "deterministic", 0.0, []
    if use_llm:
        try:
            prompt = _llm_prompt(target, ls)
            for attempt in range(1 + repairs):
                text, c, method = _complete(spec or "claude-code:sonnet", LLM_SYSTEM, prompt, max_usd - cost, log)
                cost += c
                text = re.sub(r"^```(?:markdown)?\n|```\s*$", "", text.strip()).strip() + "\n"
                text = re.sub(r"^# .*\n+", "", text)
                rejected = validate(text, sources, known)
                if not rejected:
                    body = text
                    if attempt:
                        method += f" (after {attempt} repair round)"
                    break
                log(f"{target}: LLM playbook rejected ({len(rejected)} problems): {rejected[:6]}")
                if attempt < repairs and max_usd - cost > 0.05:  # one repair round: show it what failed
                    prompt = (_llm_prompt(target, ls) + "\n\nYOUR PREVIOUS DRAFT FAILED VALIDATION:\n- "
                              + "\n- ".join(rejected) + "\nRewrite it: cite only the exact file names listed above "
                              "and remove or correct every number that is not copied verbatim.\n\nPREVIOUS DRAFT:\n" + text)
                else:
                    break
            if body is None:
                method += " (rejected; deterministic fallback)"
        except Exception as e:  # noqa: BLE001
            log(f"{target}: LLM unavailable ({e}); deterministic summary")
            method = f"deterministic (LLM failed: {str(e)[:120]})"
    if body is None:
        body = deterministic_playbook(target)
        problems = validate(body, sources, known)
        if problems:  # cannot happen unless a lesson is malformed; never write an unchecked playbook
            raise RuntimeError(f"deterministic playbook failed validation: {problems}")
    head = (f"# Playbook: {target}\n\n<!-- temper consolidate: {date.today()}, method: {method}, "
            f"cost ${cost:.2f}, lessons: {len(exact)} for this target + {len(related)} related"
            + (f", LLM draft rejected for {len(rejected)} unverifiable number(s) / citation(s)" if rejected else "")
            + " -->\n\n"
            "Consolidated from the lesson files in temper/lessons/ (cited in brackets); every number below occurs "
            "in the cited lessons. The raw lessons follow in the prompt and win when they disagree.\n\n")
    d = Path(out_dir or PLAYBOOKS)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{target}.md"
    f.write_text(head + body)
    log(f"wrote {f} ({method}, ${cost:.2f})")
    return {"file": str(f), "method": method, "cost": cost, "rejected": rejected, "lessons": len(ls)}


def targets_with_lessons():
    return sorted({l.get("target") for l in lessons.load() if l.get("target")})
