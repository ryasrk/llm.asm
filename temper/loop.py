"""A Temper run: a branch temper/<run-id> holding the kept changes, a judge, and the
Propose -> Gate -> Measure -> Compose -> Keep -> Reflect loop.

Structure borrowed from Harness2 (two contrasting candidates per step, composition, an evidence
library) with the part Harness2 lacks: a hard verifier for every decision.
"""
import json
import time
from pathlib import Path

from . import config, lessons, tree
from .judge import Judge, probe
from .proposer import parse_notes
from .util import Log, sh, wjson


class Run:
    def __init__(self, name, settings, base_rev="HEAD", base_transform=None, record_lessons=True):
        self.id = f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
        self.dir = config.RUNS / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = Log(self.dir / "run.log")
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
    def candidate(self, cid, proposer, task):
        cdir = self.dir / "cand" / cid
        cdir.mkdir(parents=True, exist_ok=True)
        head = self.head()
        ws = tree.add(cdir / "ws", head)
        t0 = time.time()
        try:
            prop = proposer.propose(ws, task)
        except Exception as e:  # noqa: BLE001
            prop = {"notes": "", "error": str(e)}
        prop["seconds"] = round(time.time() - t0, 1)
        if prop.get("error"):
            self.log(f"{cid}: proposer failed: {prop['error'][:300]}")
        v = self.judge.evaluate(cid, ws=ws, ws_base=head)
        v["proposal"] = prop
        if prop.get("error"):
            v["decision"] = f"proposer error: {prop['error'][:200]}"
        v["notes"] = parse_notes(prop.get("notes", ""))
        v["task"] = {k: task[k] for k in ("target", "flavor") if k in task}
        wjson(cdir / "verdict.json", v)
        tree.remove(ws)
        self.results.append(v)
        return v

    def compose(self, cid, winners):
        """Apply several winning patches together; evaluate the result as a new candidate."""
        cdir = self.dir / "cand" / cid
        cdir.mkdir(parents=True, exist_ok=True)
        head = self.head()
        ws = tree.add(cdir / "ws", head)
        try:
            for w in winners:
                r = sh(["git", "apply", "--3way", self.dir / "cand" / w["id"] / "patch.diff"], cwd=ws, check=False)
                if r.returncode != 0:
                    self.log(f"{cid}: patches do not compose ({w['id']}): {r.stderr.strip()[:200]}")
                    return None
            sh(["git", "reset", "-q"], cwd=ws)
            v = self.judge.evaluate(cid, ws=ws, ws_base=head)
            v["notes"] = {"tag": "+".join(w["notes"].get("tag", w["id"]) for w in winners),
                          "change": "composition of " + ", ".join(w["id"] for w in winners)}
            v["task"] = winners[0].get("task", {})
            wjson(cdir / "verdict.json", v)
            self.results.append(v)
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
        self.log(f"kept {v['id']} -> {self.head()[:10]}")

    def reflect(self, v):
        if not self.record_lessons:
            return
        n = v.get("notes", {})
        tag = n.get("tag") or "untagged"
        if tag in ("none", "untagged") and n.get("hypothesis"):
            tag = lessons.slug(" ".join(n["hypothesis"].split()[:5]))  # older notes: derive a name
        if tag in ("none", "untagged") and not n:
            return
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
        if explored:
            ev = "explored by the proposer, not submitted; its measurement: " + v.get("notes", {}).get("measured", "?")
        n = v.get("notes", {})
        text = f"{n.get('hypothesis', '')}\n\nChange: {n.get('change', '')}\n\nDecision: {v.get('decision', v.get('failed', ''))}"
        lessons.record(tag, target, outcome, ev, text, f"{self.id}/{v['id']}")

    # -------------------------------------------------------------------------------------------
    def step(self, i, make_proposer, target, flavors):
        history = "\n".join(
            f"- {r['id']}: tag {r.get('notes', {}).get('tag', '?')}, {r.get('notes', {}).get('change', '')[:160]} -> "
            f"{'kept' if r.get('kept') else (r.get('decision') or 'rejected at ' + str(r.get('failed')))}"
            for r in self.results)
        task = {"target": target, "tol": self.s.tol_rel.get(target, 1e-5), "base_line": self.base_line(target),
                "history": history}
        vs = [self.candidate(f"s{i}-{fl[:3]}", make_proposer(fl), {**task, "flavor": fl}) for fl in flavors]
        winners = sorted([v for v in vs if v["win"]], key=lambda v: -v["score"])
        if len(winners) >= 2:
            c = self.compose(f"s{i}-cmp", winners)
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
        rows = ["| candidate | tag | class | failed gate | kernel speed | e2e | decision |", "|---|---|---|---|---|---|---|"]
        for v in self.results:
            kb = ", ".join(f"{k} x{b['median_ratio']:.3f}" for k, b in v.get("kernel_bench", {}).items())
            e = ", ".join(f"{k} x{m['ratio']:.3f}" for k, m in v.get("e2e", {}).items())
            rows.append(f"| {v['id']} | {v.get('notes', {}).get('tag', '')} | {v.get('class', '')} | "
                        f"{v.get('failed', '')} | {kb} | {e} | {'KEPT' if v.get('kept') else v.get('decision', 'rejected')} |")
        cost = sum(float(v.get("proposal", {}).get("cost_usd", 0) or 0) for v in self.results)
        md = (f"# Temper run {self.id}\n\nbranch `{self.branch}`, judge commit `{self.judge_rev[:10]}`, "
              f"head `{self.head()[:10]}`, proposer cost ${cost:.2f}\n\n" + "\n".join(rows) + "\n")
        (self.dir / "report.md").write_text(md)
        wjson(self.dir / "report.json", {"id": self.id, "branch": self.branch, "results": self.results})
        return md

    def close(self, delete_branch=False):
        self.head_rev_at_close = self.head()
        self.judge.close()
        tree.remove(self.main)  # the branch keeps the kept commits
        if delete_branch or self.head_rev_at_close == self.judge_rev:
            sh(["git", "branch", "-D", self.branch], cwd=config.ROOT, check=False)
