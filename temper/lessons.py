"""Lesson library: one markdown file per piece of evidence, aggregated per technique tag.

File format (temper/lessons/<date>-<target>-<tag>-<id>.md):
  ---
  tag: register-prefetch
  target: matmul_t2q_mma
  outcome: win | neutral | loss | invalid
  evidence: one line with the numbers
  source: manual | run <run-id> / <candidate-id>
  date: 2026-11-29
  ---
  free text: what was tried and why it worked or not
Pruning keeps the newest MAX_PER_KEY records per (tag, target) and drops `invalid` records once a
tag has a newer valid one; lessons are evidence, not dogma.
"""
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

from . import config

MAX_PER_KEY = 5
PLAYBOOKS = config.ROOT / "temper/playbooks"   # consolidated per-target playbooks (temper consolidate)
FM = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.S)


def load(d=config.LESSONS):
    out = []
    for f in sorted(Path(d).glob("*.md")):
        m = FM.match(f.read_text())
        if not m:
            continue
        meta = dict(ln.split(":", 1) for ln in m.group(1).splitlines() if ":" in ln)
        meta = {k.strip(): v.strip() for k, v in meta.items()}
        meta["text"], meta["file"] = m.group(2).strip(), f
        out.append(meta)
    return out


def summary(target=None, limit=40):
    """Text block for the proposer prompt: per tag, counts and the latest evidence."""
    by = defaultdict(list)
    for l in load():
        by[l.get("tag", "?")].append(l)
    lines = []
    for tag, ls in sorted(by.items(), key=lambda kv: -len(kv[1])):
        ls.sort(key=lambda l: l.get("date", ""))
        cnt = defaultdict(int)
        for l in ls:
            cnt[l.get("outcome", "?")] += 1
        rel = [l for l in ls if target is None or l.get("target", "").startswith(target.split("_")[0])]
        last = (rel or ls)[-1]
        lines.append(f"- {tag}: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) +
                     f". Latest ({last.get('target')}, {last.get('outcome')}): {last.get('evidence')}. "
                     f"{last['text'][:300]}")
    return "\n".join(lines[:limit]) or "(no lessons yet)"


def playbook(target, d=None):
    """The consolidated playbook for a target (temper/playbooks/<target>.md), or None."""
    f = Path(d or PLAYBOOKS) / f"{target}.md"
    return f.read_text().strip() if f.exists() else None


def prompt_block(target):
    """Lessons for the proposer prompt: the target's playbook (if consolidated) in front of the raw
    per-technique summary, which stays as the evidence and covers lessons newer than the playbook."""
    pb = playbook(target)
    raw = summary(target)
    if not pb:
        return raw
    return f"PLAYBOOK (consolidated by `temper consolidate`; cites the lesson files):\n{pb}\n\nRAW LESSONS:\n{raw}"


def slug(x):
    return re.sub(r"[^a-z0-9]+", "-", x.lower()).strip("-")[:40] or "untagged"


def record(tag, target, outcome, evidence, text, source, d=config.LESSONS):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{date.today()}-{slug(target)}-{slug(tag)}-{slug(source)[-12:]}.md"
    f.write_text(f"---\ntag: {slug(tag)}\ntarget: {target}\noutcome: {outcome}\nevidence: {evidence}\n"
                 f"source: {source}\ndate: {date.today()}\n---\n{text.strip()}\n")
    return f


def prune(d=config.LESSONS):
    removed = []
    by = defaultdict(list)
    for l in load(d):
        by[(l.get("tag"), l.get("target"))].append(l)
    for key, ls in by.items():
        ls.sort(key=lambda l: (l.get("date", ""), l["file"].name))
        valid = [l for l in ls if l.get("outcome") != "invalid"]
        for l in ls[:-MAX_PER_KEY]:
            removed.append(l["file"])
        if valid:
            newest_valid = valid[-1].get("date", "")
            removed += [l["file"] for l in ls if l.get("outcome") == "invalid" and l.get("date", "") < newest_valid]
    for f in set(removed):
        f.unlink(missing_ok=True)
    return sorted(set(removed))
