"""Parallel proposers and search across steps.

Harness2 (arXiv 2610.14224) runs K invariant + K domain candidates per step in parallel and composes
them; Kernel Forge (arXiv 2607.24762) and other tree-search kernel agents explore several
optimization paths and expand the promising ones. This module holds the parts of that which do not
touch the judge:

  angles     distinct technique families per flavor, so K proposers of a step do not all try the
             same idea (families the lesson library marks as tried without gain come last)
  Budget     run-wide proposer cost limit (--max-cost) with per-proposer reservation
  Search     the search tree (tree.json): root, kept changes, near-misses, every candidate; the
             frontier and the choice of the node the next step expands
  Scheduler  launches proposers concurrently (bounded by --max-parallel and the budget) and hands
             finished proposals to the single judge thread one at a time, in completion order

The judge stays the only authority: a frontier node is only a starting point for proposers; a
change is kept only when the judge declares a win against the run's current best.
"""
import queue
import threading
import time

from . import lessons
from .util import wjson

# ------------------------------------------------------------------------------------------------
# angles: (name, instruction, keywords that identify the family in lesson tags)
ANGLES = {
    "invariant": [
        ("memory-level-parallelism",
         "more independent global loads in flight per warp / per SM (unroll across rows or K, issue all "
         "loads of a step before using any, several outstanding 128-bit loads per thread)",
         ("in-flight", "outstanding", "unroll", "hoist", "mlp", "memory-level")),
        ("work-split",
         "a different split of the block's work across its warps (split K across warps with a "
         "shared-memory reduction, fewer rows and more K per warp, longer-lived warps)",
         ("split", "remap", "re-map", "work-")),
        ("vectorized-access",
         "wider or better coalesced memory accesses (ld.v4 / 128-bit per thread, contiguous per-warp "
         "segments, aligned scale loads)",
         ("vector", "v4", "coalesc", "wide-load", "128-bit")),
        ("latency-hiding",
         "software pipelining / prefetching the next step's data while computing the current one "
         "(double buffering in registers or shared memory)",
         ("pipelin", "prefetch", "double-buffer")),
        ("instruction-diet",
         "fewer instructions in the inner loop (address arithmetic, code decode, scale handling, "
         "loop overhead)",
         ("instruction", "decode", "mask", "address", "loop-overhead")),
        ("reduction-epilogue",
         "a cheaper reduction / epilogue / store path (shuffle trees, fewer serial stores)",
         ("reduction", "shuffle", "epilogue", "store")),
    ],
    "architecture": [
        ("cache-operators",
         "cache operators and L2 policy for this GPU (ld.global.nc / L1::no_allocate, "
         "L2::evict_first / evict_last, createpolicy, L2 prefetch size hints)",
         ("l2", "l1", "evict", "no-allocate", "cache", "createpolicy")),
        ("occupancy-registers",
         "the register budget and occupancy on this SM (.maxnreg / .minnctapersm, registers per "
         "thread vs blocks per SM, staying spill-free)",
         ("register", "occupancy", "minnctapersm", "maxnreg")),
        ("async-copy",
         "cp.async (sm_80) staging of weights through shared memory to decouple loads from compute",
         ("cp-async", "async-copy", "cp.async")),
        ("instruction-choice",
         "a different instruction choice on sm_120 (dp4a vs int8 mma.sync, prmt / lop3 byte decode, "
         "ldmatrix)",
         ("mma", "dp4a", "tensor", "prmt", "lop3", "ldmatrix")),
        ("dram-locality",
         "DRAM access order and locality on 128-bit GDDR7 (which rows / sectors each warp and block "
         "touches when, sector-sized contiguous bursts)",
         ("dram", "sector", "locality", "burst", "stride")),
        ("launch-overlap",
         "overlap with the neighbouring kernels (griddepcontrol / PDL placement, early weight "
         "prefetch before the dependency wait)",
         ("pdl", "griddepcontrol", "programmatic", "dependent-launch", "overlap")),
    ],
}

TRIED = ("neutral", "loss", "invalid")


def tried_families(flavor, target):
    """Angle names whose keywords match a lesson tag for this target with no gain."""
    out = set()
    for l in lessons.load():
        if l.get("target") != target or l.get("outcome") not in TRIED:
            continue
        tag = l.get("tag", "")
        for name, _, kws in ANGLES.get(flavor, []):
            if any(kw in tag for kw in kws):
                out.add(name)
    return out


def choose_angles(flavor, target, k, used=(), tried=None):
    """k distinct angles for one flavor: families not yet used in this run and not marked tried come
    first, then not-used ones, then the rest (k may exceed the list: angles repeat only then)."""
    fam = ANGLES.get(flavor, [])
    if not fam:
        return [None] * k
    tried = tried_families(flavor, target) if tried is None else set(tried)
    used = set(used)
    order = sorted(range(len(fam)), key=lambda i: (fam[i][0] in used, fam[i][0] in tried, i))
    return [{"name": fam[order[j % len(order)]][0], "text": fam[order[j % len(order)]][1],
             "tried": fam[order[j % len(order)]][0] in tried} for j in range(k)]


# ------------------------------------------------------------------------------------------------
class Budget:
    """Sum of proposer cost_usd for the whole run. A proposer reserves its per-call budget before it
    starts (capped at what is left), so concurrent proposers can never exceed max_cost together
    (assuming each respects its own --max-budget-usd)."""

    def __init__(self, max_cost=None, floor=0.25):
        self.max, self.floor = max_cost, floor
        self.spent, self.reserved = 0.0, 0.0
        self.cv = threading.Condition()
        self.halted = None  # reason, once a proposer hit an account limit: nothing new may start

    def left(self):
        return float("inf") if self.max is None else self.max - self.spent - self.reserved

    def halt(self, reason):
        with self.cv:
            self.halted = self.halted or reason
            self.cv.notify_all()

    def exhausted(self):
        with self.cv:
            return bool(self.halted) or (self.max is not None and self.max - self.spent < self.floor)

    def reserve(self, want):
        """Blocks until `want` (or at least `floor`) fits; returns the amount granted, or None when it
        never will (nothing is in flight that could free budget)."""
        with self.cv:
            while True:
                if self.halted:
                    return None
                left = self.left()
                if left >= want or (self.max is not None and left >= self.floor and self.reserved == 0):
                    amt = min(want, left)
                    self.reserved += amt
                    return amt
                if self.reserved <= 1e-9:
                    return None
                self.cv.wait()

    def settle(self, reserved, actual):
        with self.cv:
            self.reserved -= reserved
            self.spent += float(actual or 0.0)
            self.cv.notify_all()


# ------------------------------------------------------------------------------------------------
class Search:
    """The search tree. Node kinds: root (the run's starting point), kept (a change the judge kept;
    the newest is the run's best), near (passed every correctness gate, kernel ratio above 1 but no
    win: a starting point only), cand / cmp (every other evaluated candidate, for the record).

    Frontier = the current best + live near-misses measured against it. A keep makes all older
    near-misses stale (they were measured against a base that is no longer the best). The next
    step expands the frontier node with the highest priority = score - penalty * expansions, where
    score is the kernel ratio vs the best (1.0 for the best itself). A near-miss leaves the
    frontier after `near_max_expand` expansions."""

    def __init__(self, path, settings, root_rev):
        self.path, self.s = path, settings
        self.nodes = {"root": dict(id="root", parent=None, kind="root", rev=root_rev, score=1.0, status="frontier",
                                   expansions=0, tag="start", step=None)}
        self.best = "root"
        self.save()

    def add(self, nid, parent, kind, **kw):
        n = dict(id=nid, parent=parent, kind=kind, status="closed", expansions=0, **kw)
        self.nodes[nid] = n
        return n

    def frontier(self):
        return [n for n in self.nodes.values() if n["status"] == "frontier"]

    def priority(self, n):
        return n["score"] - self.s.expand_penalty * n["expansions"]

    def select(self):
        fr = self.frontier()
        return max(fr, key=lambda n: (self.priority(n), n["id"] == self.best)) if fr else self.nodes[self.best]

    def expanded(self, n):
        n["expansions"] += 1
        if n["kind"] == "near" and n["expansions"] >= self.s.near_max_expand:
            n["status"] = "expanded"
        self.save()

    @staticmethod
    def near_miss(v, margin):
        sc = v.get("score")
        return bool(v.get("ok") and not v.get("win") and not v.get("kept") and isinstance(sc, (int, float))
                    and 1.0 < sc and v.get("kernel_bench"))

    def record(self, v, parent, step, patch=None, angle=None):
        """Add an evaluated candidate under the node it was expanded from."""
        near = self.near_miss(v, self.s.margin)
        n = self.add(v["id"], parent, "near" if near else ("cmp" if v["id"].endswith("cmp") else "cand"),
                     score=v.get("score"), tag=v.get("notes", {}).get("tag", ""), step=step,
                     angle=(angle or {}).get("name"), decision=v.get("decision") or (
                         f"rejected at {v.get('failed')}" if not v.get("ok") else ""), patch=patch,
                     best_at_eval=self.best)
        if near:
            n["status"] = "frontier"
            nears = sorted((x for x in self.frontier() if x["kind"] == "near"), key=lambda x: -x["score"])
            for x in nears[self.s.frontier_size:]:
                x["status"] = "pruned"
        self.save()
        return n

    def kept(self, nid, rev):
        """`nid` was kept: it becomes the best; the old best and all near-misses leave the frontier."""
        for n in self.nodes.values():
            if n["status"] == "frontier":
                n["status"] = "stale" if n["kind"] == "near" else "superseded"
        n = self.nodes[nid]
        n.update(kind="kept", status="frontier", rev=rev, score=1.0, expansions=0)
        self.best = nid
        self.save()

    def save(self):
        wjson(self.path, {"best": self.best, "nodes": list(self.nodes.values())})

    def render(self):
        kids = {}
        for n in self.nodes.values():
            kids.setdefault(n["parent"], []).append(n)
        out = []

        def walk(n, depth):
            sc = n.get("score")
            sc = f"x{sc:.3f}" if isinstance(sc, (int, float)) and n["kind"] not in ("root", "kept") else ""
            bits = [f"**{n['id']}**", n["kind"], n.get("tag") or "", sc,
                    f"angle {n['angle']}" if n.get("angle") else "", n["status"],
                    f"expanded {n['expansions']}x" if n["expansions"] else "",
                    "BEST" if n["id"] == self.best else ""]
            out.append("  " * depth + "- " + " · ".join(b for b in bits if b))
            for c in kids.get(n["id"], []):
                walk(c, depth + 1)
        walk(self.nodes["root"], 0)
        return "\n".join(out)


# ------------------------------------------------------------------------------------------------
class Scheduler:
    """Runs proposals concurrently; `results()` yields (job, proposal) in completion order so the
    caller (the only thread that talks to the judge) evaluates them one at a time while the others
    are still proposing."""

    def __init__(self, max_parallel, budget, log):
        self.sem = threading.Semaphore(max(1, max_parallel))
        self.budget, self.log = budget, log
        self.q = queue.Queue()
        self.n = 0
        self.active, self.peak = 0, 0
        self.lock = threading.Lock()

    def submit(self, job, fn):
        """job: dict with 'id' and 'budget' (USD wanted); fn(granted_budget) -> proposal dict."""
        self.n += 1
        threading.Thread(target=self._work, args=(job, fn), daemon=True, name=f"proposer-{job['id']}").start()

    def _work(self, job, fn):
        prop = None
        with self.sem:
            amt = self.budget.reserve(job.get("budget", 0.0))
            if amt is None:
                prop = {"notes": "", "cost_usd": 0.0,
                        "skipped": f"halted: {self.budget.halted}" if self.budget.halted else "max-cost reached"}
            else:
                with self.lock:
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                t0 = time.time()
                try:
                    prop = fn(amt)
                except Exception as e:  # noqa: BLE001
                    prop = {"notes": "", "error": str(e)}
                finally:
                    with self.lock:
                        self.active -= 1
                    prop = prop if isinstance(prop, dict) else {"notes": "", "error": "no proposal"}
                    prop["t_start"], prop["t_end"] = t0, time.time()
                    prop["seconds"] = round(prop["t_end"] - t0, 1)
                    prop["budget_granted"] = round(amt, 2)
                    self.budget.settle(amt, prop.get("cost_usd", 0.0))
                if prop.get("fatal"):  # account limit: no new proposer may start
                    self.budget.halt(prop.get("error", "proposer account limit"))
        self.q.put((job, prop))

    def results(self):
        for _ in range(self.n):
            yield self.q.get()
        self.n = 0
