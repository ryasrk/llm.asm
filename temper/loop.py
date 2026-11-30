"""A Temper run: a branch temper/<run-id> holding the kept changes, a judge, and the
Propose -> Gate -> Measure -> Compose -> Keep -> Reflect loop.

Structure borrowed from Harness2 (contrasting invariant / architecture candidates per step, K of
each probed in parallel, composition, an evidence library) and from tree-search kernel agents
(Kernel Forge: a frontier of promising states, the next step expands the best one), with the part
Harness2 lacks: a hard verifier for every decision. See search.py.
"""
import os
import time
from pathlib import Path

from . import config, lessons, tree
from .judge import Judge, probe
from .proposer import parse_notes
from .search import Budget, Scheduler, Search, choose_angles
from .util import Log, sh, wjson


class Run:
    def __init__(self, name, settings, base_rev="HEAD", base_transform=None, record_lessons=True,
                 max_cost=None):
        self.id = f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
        self.dir = config.RUNS / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = Log(self.dir / "run.log")
        (self.dir / "active.pid").write_text(str(os.getpid()))  # `temper clean` skips live runs
        self.s = settings
        self.record_lessons = record_lessons
        self.judge_rev = tree.rev(base_rev)
        self.branch = f"temper/{self.id}"
        self.main = tree.add(self.dir / "main", self.judge_rev, branch=self.branch)
        if base_transform:
            f = self.main / config.GEN
            f.write_text(base_transform(f.read_text()))
            sh(["git", "commit", "-qam", "temper: replay starting point"], cwd=self.main)
        self.log(f"run {self.id} on {self.judge_rev[:10]} (branch {self.branch})")
        wjson(self.dir / "settings.json", settings.dict())
        self.judge = Judge(self.dir, self.judge_rev, (self.main / config.GEN).read_text(), settings, self.log)
        self.results = []
        self.budget = Budget(max_cost, settings.min_reserve_usd)
        self.search = Search(self.dir / "tree.json", settings, self.head())
        self.used_angles = set()

    def head(self):
        return tree.rev("HEAD", cwd=self.main)

    def base_line(self, target):
        try:
            b = probe(self.judge.scripts, "bench", "--base", self.judge.kernels_ptx, self.judge.base["inc_path"],
                      "--cand", self.judge.kernels_ptx, self.judge.base["inc_path"], "--kernel", target, "--rounds", 4)
            mb = b["working_set_mb"] / max(b["sets"], 1)
            return (f"{target} takes {b['base_med_us']:.1f} us per call on the production shapes (median, inputs "
                    f"DRAM-resident: {b['sets']} rotating sets, {mb:.1f} MB touched per call = "
                    f"{mb * 1.048576 / b['base_med_us'] * 1000:.0f} GB/s against 253 GB/s measured copy / 384 GB/s peak).")
        except Exception as e:  # noqa: BLE001
            return f"(timing unavailable: {e})"

    # -------------------------------------------------------------------------------------------
    def workspace(self, cid, start):
        cdir = self.dir / "cand" / cid
        cdir.mkdir(parents=True, exist_ok=True)
        return cdir, tree.add(cdir / "ws", start)

    def judge_proposal(self, cid, ws, start, prop, task, parent=None, step=None):
        """Evaluate a finished proposal (main thread only: the judge is not thread-safe). `start` is
        the commit the proposer started from (the best, or a near-miss rebased onto it); the judge
        always compares against the run's current best (`head`)."""
        cdir = self.dir / "cand" / cid
        head = self.head()
        parent = parent or self.search.best
        if prop.get("error"):
            self.log(f"{cid}: proposer failed: {prop['error'][:300]}")
        unchanged = start != head and (Path(ws) / config.GEN).read_text() == sh(
            ["git", "show", f"{start}:{config.GEN}"], cwd=ws).stdout
        if prop.get("error"):  # API failure / crash: not an attempt, not judged, no lesson
            v = {"id": cid, "ok": False, "win": False, "failed": "proposer",
                 "gates": [{"gate": "proposer", "ok": False, "detail": prop["error"][:300]}]}
            if prop.get("fatal"):
                self.budget.halt(prop["error"][:200])
        elif prop.get("skipped"):
            v = {"id": cid, "ok": False, "win": False, "failed": "budget", "decision": f"skipped: {prop['skipped']}",
                 "gates": [{"gate": "budget", "ok": False, "detail": prop["skipped"]}]}
            self.log(f"{cid}: skipped ({prop['skipped']})")
        elif unchanged:  # the proposer restored its starting point: nothing new to judge
            v = {"id": cid, "ok": False, "win": False, "failed": "scope",
                 "gates": [{"gate": "scope", "ok": False, "detail": "no change to the generator (relative to the "
                                                                   f"parent node {parent})"}]}
            self.log(f"{cid}: no change relative to its parent node {parent}")
        else:
            v = self.judge.evaluate(cid, ws=ws, ws_base=head)
        (cdir / "delta.diff").write_text(tree.patch(ws, start))  # the proposer's own change (for composing)
        v["proposal"] = prop
        if prop.get("error"):
            v["decision"] = f"proposer error: {prop['error'][:200]}"
        v["notes"] = parse_notes(prop.get("notes", ""))
        v["task"] = {k: task[k] for k in ("target", "flavor") if k in task}
        if task.get("angle"):
            v["task"]["angle"] = task["angle"]["name"]
        v["parent"], v["start"] = parent, start
        wjson(cdir / "verdict.json", v)
        tree.remove(ws)
        self.results.append(v)
        self.search.record(v, parent, step, patch=str(cdir / "patch.diff") if (cdir / "patch.diff").exists() else None,
                           angle=task.get("angle"))
        return v

    def candidate(self, cid, proposer, task):
        """One proposal from the current best, proposed and judged in this thread."""
        head = self.head()
        cdir, ws = self.workspace(cid, head)
        t0 = time.time()
        try:
            prop = proposer.propose(ws, task)
        except Exception as e:  # noqa: BLE001
            prop = {"notes": "", "error": str(e)}
        prop["seconds"] = round(time.time() - t0, 1)
        self.budget.settle(0.0, prop.get("cost_usd", 0.0))
        return self.judge_proposal(cid, ws, head, prop, task)

    def compose(self, cid, winners, start=None, parent=None, step=None):
        """Apply several winning changes together (each one's delta relative to the shared starting
        point); evaluate the result as a new candidate against the current best."""
        cdir = self.dir / "cand" / cid
        cdir.mkdir(parents=True, exist_ok=True)
        head = self.head()
        start = start or head
        ws = tree.add(cdir / "ws", start)
        try:
            for w in winners:
                d = self.dir / "cand" / w["id"]
                p = d / "delta.diff" if (d / "delta.diff").exists() else d / "patch.diff"
                r = sh(["git", "apply", "--3way", p], cwd=ws, check=False)
                if r.returncode != 0:
                    self.log(f"{cid}: patches do not compose ({w['id']}): {r.stderr.strip()[:200]}")
                    return None
            sh(["git", "reset", "-q"], cwd=ws)
            v = self.judge.evaluate(cid, ws=ws, ws_base=head)
            v["notes"] = {"tag": "+".join(w["notes"].get("tag", w["id"]) for w in winners),
                          "change": "composition of " + ", ".join(w["id"] for w in winners)}
            v["task"] = winners[0].get("task", {})
            v["parent"], v["start"] = parent or self.search.best, start
            wjson(cdir / "verdict.json", v)
            self.results.append(v)
            self.search.record(v, v["parent"], step, patch=str(cdir / "patch.diff"))
            return v
        finally:
            tree.remove(ws)

    def keep(self, v):
        patch = self.dir / "cand" / v["id"] / "patch.diff"
        sh(["git", "apply", patch], cwd=self.main)
        kb = ", ".join(f"{k} x{b['median_ratio']:.3f}" for k, b in v.get("kernel_bench", {}).items())
        msg = (f"temper: {v['notes'].get('tag', v['id'])} ({kb})\n\n{v['notes'].get('change', '')}\n\n"
               f"class {v.get('class')}, gates passed: {', '.join(g['gate'] for g in v['gates'])}\n"
               f"run {self.id} candidate {v['id']}")
        sh(["git", "commit", "-qam", msg], cwd=self.main)
        self.judge.set_base((self.main / config.GEN).read_text())
        v["kept"] = True
        wjson(self.dir / "cand" / v["id"] / "verdict.json", v)
        if v["id"] not in self.search.nodes:
            self.search.record(v, self.search.best, None)
        self.search.kept(v["id"], self.head())
        self.log(f"kept {v['id']} -> {self.head()[:10]}")

    def reflect(self, v):
        if not self.record_lessons or v.get("failed") == "proposer":
            return
        n = v.get("notes", {})
        tag = n.get("tag") or "untagged"
        if tag in ("none", "untagged") and n.get("hypothesis"):
            tag = lessons.slug(" ".join(n["hypothesis"].split()[:5]))  # older notes: derive a name
        if tag in ("none", "untagged") and not n:
            return
        if str(v.get("decision", "")).startswith("infrastructure error"):
            return  # the shared GPU failed, not the idea: no lesson
        target = v.get("task", {}).get("target", ",".join(v.get("changed", [])) or "?")
        explored = v.get("failed") == "scope" and "no change" in str(v["gates"][0].get("detail", ""))
        if v.get("kept"):
            outcome = "win"
        elif explored:  # the proposer measured its idea, found no gain and left the code unchanged
            outcome = "neutral"
        elif not v["ok"]:
            outcome = "invalid"
        else:
            sc = v.get("score", 1.0)
            outcome = "loss" if isinstance(sc, float) and sc < 1 - self.s.margin else "neutral"
        kb = "; ".join(f"{k} x{b['median_ratio']:.3f} ({b['base_med_us']:.1f}->{b['cand_med_us']:.1f} us)"
                       for k, b in v.get("kernel_bench", {}).items())
        kl = next((g for g in v["gates"] if g["gate"].startswith("kl")), None)
        ev = f"class {v.get('class', '-')}; {kb or 'no timing'}" + (
            f"; KL {kl['cand_mean']:.2e} vs {kl['base_mean']:.2e}" if kl and "cand_mean" in kl else "") + (
            f"; rejected at {v.get('failed')}" if not v["ok"] and not explored else "")
        par = self.search.nodes.get(v.get("parent"), {})
        if par.get("kind") == "near":
            ev += f"; built on near-miss {par['id']} ({par.get('tag')}, x{par['score']:.3f})"
        if explored:
            ev = "explored by the proposer, not submitted; its measurement: " + v.get("notes", {}).get("measured", "?")
        n = v.get("notes", {})
        text = f"{n.get('hypothesis', '')}\n\nChange: {n.get('change', '')}\n\nDecision: {v.get('decision', v.get('failed', ''))}"
        lessons.record(tag, target, outcome, ev, text, f"{self.id}/{v['id']}")

    # -------------------------------------------------------------------------------------------
    def start_point(self, i):
        """Pick the frontier node to expand; returns (node, start commit, description for the prompt).
        A near-miss is rebased onto the current best as a detached commit; if it no longer applies it
        goes stale and the next node is tried."""
        head = self.head()
        while True:
            node = self.search.select()
            if node["id"] == self.search.best:
                return node, head, ""
            sdir = self.dir / "start" / f"s{i}"
            sdir.parent.mkdir(parents=True, exist_ok=True)
            ws = tree.add(sdir, head)
            try:
                r = sh(["git", "apply", "--3way", node["patch"]], cwd=ws, check=False) if node.get("patch") else None
                if r is not None and r.returncode == 0:
                    sh(["git", "commit", "-qam", f"temper: start from near-miss {node['id']}"], cwd=ws)
                    rev = tree.rev("HEAD", cwd=ws)
                    desc = (f"This worktree does NOT start at the run's best: it starts from near-miss {node['id']} "
                            f"(tag {node.get('tag') or '?'}, kernel x{node['score']:.3f} vs the best: correct, but "
                            f"below the {self.s.margin:.0%} win margin), already committed as HEAD. Build on it "
                            f"(push it over the margin, or combine it with another idea) or replace it. The judge "
                            f"compares your final generator against the run's best ({head[:10]}), not against "
                            f"this starting point.")
                    self.log(f"step {i}: expanding near-miss {node['id']} (x{node['score']:.3f}) as {rev[:10]}")
                    return node, rev, desc
                node["status"] = "stale"
                self.search.save()
                self.log(f"step {i}: near-miss {node['id']} no longer applies; marked stale")
            finally:
                tree.remove(ws)

    def history(self):
        return "\n".join(
            f"- {r['id']}: tag {r.get('notes', {}).get('tag', '?')}"
            + (f" (angle {r['task']['angle']})" if r.get("task", {}).get("angle") else "")
            + (f" (from near-miss {r['parent']})" if self.search.nodes.get(r.get("parent"), {}).get("kind") == "near"
               else "")
            + f", {r.get('notes', {}).get('change', '')[:160]} -> "
            f"{'kept' if r.get('kept') else (r.get('decision') or 'rejected at ' + str(r.get('failed')))}"
            + (f" (kernel x{r['score']:.3f})" if isinstance(r.get("score"), float) else "")
            for r in self.results)

    def step(self, i, make_proposer, target, flavors, k=1, max_parallel=None):
        """One step: k proposers per flavor, launched concurrently (at most max_parallel at a time, and
        within the run's cost budget), judged one at a time in completion order while the others are
        still working; then compose the winners, confirm and keep the best.
        make_proposer(flavor, j) -> proposer (an old-style make_proposer(flavor) is accepted too).
        With max_parallel=1 the proposers run one after another (the next one still overlaps the
        judging of the previous one)."""
        if self.budget.exhausted():
            why = f"halted ({self.budget.halted})" if self.budget.halted else f"max-cost reached (${self.budget.spent:.2f})"
            self.log(f"step {i}: {why}; not started")
            return None
        node, start, parent_desc = self.start_point(i)
        self.search.expanded(node)
        head = self.head()
        task = {"target": target, "tol": self.s.tol_rel.get(target, 1e-5), "base_line": self.base_line(target),
                "history": self.history(), "base_ref": head, "parent": parent_desc}
        slots = []
        for fl in flavors:
            angles = choose_angles(fl, target, k, used=self.used_angles) if k > 1 else [None] * k
            for j, ang in enumerate(angles):
                slots.append((f"s{i}-{fl[:3]}" + (str(j) if k > 1 else ""), fl, j, ang))
                if ang:
                    self.used_angles.add(ang["name"])
        sched = Scheduler(max_parallel or self.s.max_parallel, self.budget, self.log)
        for cid, fl, j, ang in slots:
            try:
                prop = make_proposer(fl, j)
            except TypeError:
                prop = make_proposer(fl)
            peers = [f"{c} ({f}): {a['name']} - {a['text']}" for c, f, _, a in slots if a and c != cid]
            t = {**task, "flavor": fl, "angle": ang, "peers": peers}
            cdir, ws = self.workspace(cid, start)
            self.log(f"{cid}: proposing ({fl}" + (f", angle {ang['name']}" if ang else "") + f") from {node['id']}")
            sched.submit({"id": cid, "budget": float(getattr(prop, "budget", 0.0) or 0.0), "ws": ws, "task": t},
                         lambda amt, p=prop, w=ws, tt=t: p.propose(w, {**tt, "budget_usd": amt}))
        vs = []
        for job, prop in sched.results():  # completion order: judging overlaps the remaining proposers
            vs.append(self.judge_proposal(job["id"], job["ws"], start, prop, job["task"], parent=node["id"], step=i))
        self.log(f"step {i}: {len(vs)} candidates, peak {sched.peak} proposers in parallel, "
                 f"spent ${self.budget.spent:.2f}" + (f" of ${self.budget.max:.2f}" if self.budget.max else ""))
        winners = sorted([v for v in vs if v["win"]], key=lambda v: -v["score"])
        if len(winners) >= 2:
            c = self.compose(f"s{i}-cmp", winners, start=start, parent=node["id"], step=i)
            if c and c["win"] and c["score"] > winners[0]["score"]:
                winners.insert(0, c)
        kept = None
        for w in winners:
            if self.judge.confirm(w):
                self.keep(w)
                kept = w
                break
        for v in vs + ([winners[0]] if winners and winners[0]["id"].endswith("cmp") else []):
            self.reflect(v)
        return kept

    def report(self):
        rows = ["| candidate | parent | tag | angle | class | failed gate | kernel speed | e2e | proposer | decision |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for v in self.results:
            kb = ", ".join(f"{k} x{b['median_ratio']:.3f}" for k, b in v.get("kernel_bench", {}).items())
            e = ", ".join(f"{k} x{m['ratio']:.3f}" for k, m in v.get("e2e", {}).items())
            p = v.get("proposal", {})
            pr = (f"{p.get('spec') or ''} {p.get('seconds', '-')} s, ${float(p.get('cost_usd', 0) or 0):.2f}"
                  .strip() if p else "")
            rows.append(f"| {v['id']} | {v.get('parent', '')} | {v.get('notes', {}).get('tag', '')} | "
                        f"{v.get('task', {}).get('angle', '')} | {v.get('class', '')} | {v.get('failed', '')} | {kb} | "
                        f"{e} | {pr} | {'KEPT' if v.get('kept') else v.get('decision', 'rejected')} |")
        md = (f"# Temper run {self.id}\n\nbranch `{self.branch}`, judge commit `{self.judge_rev[:10]}`, "
              f"head `{self.head()[:10]}`, proposer cost ${self.budget.spent:.2f}"
              + (f" (max ${self.budget.max:.2f})" if self.budget.max is not None else "") + "\n\n"
              + "\n".join(rows) + "\n\n## Search tree\n\n" + self.search.render() + "\n")
        (self.dir / "report.md").write_text(md)
        wjson(self.dir / "report.json", {"id": self.id, "branch": self.branch, "results": self.results,
                                         "cost_usd": self.budget.spent, "tree": list(self.search.nodes.values())})
        return md

    def close(self, delete_branch=False):
        (self.dir / "active.pid").unlink(missing_ok=True)
        self.head_rev_at_close = self.head()
        self.judge.close()
        tree.remove(self.main)  # the branch keeps the kept commits
        if delete_branch or self.head_rev_at_close == self.judge_rev:
            sh(["git", "branch", "-D", self.branch], cwd=config.ROOT, check=False)
