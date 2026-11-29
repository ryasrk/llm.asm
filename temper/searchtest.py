"""Self-test cases for the parallel path and the search (python -m temper selftest).

  search-logic       pure Python, no GPU: angle choice, budget reservation, scheduler completion
                     order, frontier selection / staleness / expansion limits
  parallel-frontier  a real run with replay proposers (see replays.PARALLEL): concurrent proposers,
                     pipelined judging in completion order, keep, near-miss expansion
"""
import difflib
import tempfile
import threading
import time
from pathlib import Path

from . import config, search
from .proposer import ReplayProposer
from .replays import NEAR_MISS, PARALLEL
from .search import Budget, Scheduler, Search, choose_angles


def _check(fails, name, cond, detail=""):
    if not cond:
        fails.append(f"{name}{': ' + str(detail) if detail else ''}")


def logic(settings, log=print):
    f = []
    # angles: distinct within a step, tried families last, used families avoided
    inv = [a[0] for a in search.ANGLES["invariant"]]
    a = choose_angles("invariant", "x", 3, tried={inv[0]})
    _check(f, "angles distinct", len({x["name"] for x in a}) == 3, a)
    _check(f, "tried family last", inv[0] not in [x["name"] for x in a], a)
    b = choose_angles("invariant", "x", 2, used={x["name"] for x in a}, tried={inv[0]})
    _check(f, "used families avoided", not ({x["name"] for x in b} & {x["name"] for x in a}), b)
    many = choose_angles("architecture", "x", 9, tried=set())
    _check(f, "k above the list repeats only then", len({x["name"] for x in many}) == len(search.ANGLES["architecture"]))
    real = search.tried_families("architecture", "matvec_t2q")
    _check(f, "lesson library marks cache operators tried for matvec_t2q", "cache-operators" in real, real)

    # budget: reservation never lets concurrent proposers exceed max_cost
    bu = Budget(5.0, floor=0.25)
    r1, r2 = bu.reserve(2.0), bu.reserve(2.0)
    _check(f, "budget grants", (r1, r2) == (2.0, 2.0), (r1, r2))
    got = []
    t = threading.Thread(target=lambda: got.append(bu.reserve(2.0)))
    t.start()
    time.sleep(0.2)
    _check(f, "third reservation waits while 4 of 5 USD are reserved", not got, got)
    bu.settle(r1, 1.5)  # spent 1.5, reserved 2: 1.5 left -> grant 1.5 only once nothing else is in flight
    time.sleep(0.2)
    _check(f, "partial grant waits for in-flight proposers", not got, got)
    bu.settle(r2, 2.0)  # spent 3.5, nothing reserved: 1.5 left
    t.join(2)
    _check(f, "partial grant", got and abs(got[0] - 1.5) < 1e-9, got)
    bu.settle(got[0], 1.4)
    _check(f, "exhausted", bu.exhausted() and bu.reserve(1.0) is None, (bu.spent, bu.reserved))

    # scheduler: completion order, concurrency bound, budget skip
    sch = Scheduler(2, Budget(None), log)
    for i, d in enumerate((0.6, 0.1, 0.3)):
        sch.submit({"id": f"j{i}", "budget": 1.0}, lambda amt, d=d: (time.sleep(d), {"notes": "", "cost_usd": 0.1})[1])
        time.sleep(0.05)  # deterministic slot order
    order = [j["id"] for j, _ in sch.results()]
    _check(f, "completion order with 2 slots", order == ["j1", "j2", "j0"], order)
    _check(f, "concurrency bound", sch.peak == 2, sch.peak)
    sch = Scheduler(3, Budget(1.0, floor=0.5), log)
    for i in range(3):
        sch.submit({"id": f"b{i}", "budget": 1.0}, lambda amt: (time.sleep(0.2), {"notes": "", "cost_usd": amt})[1])
    res = sorted((j["id"], bool(p.get("skipped"))) for j, p in sch.results())
    _check(f, "max-cost skips proposers that cannot fit", sum(s for _, s in res) == 2, res)

    # frontier
    with tempfile.TemporaryDirectory() as d:
        s = Search(Path(d) / "tree.json", settings, "r0")

        def v(cid, ok=True, win=False, score=1.0):
            return {"id": cid, "ok": ok, "win": win, "score": score, "kernel_bench": {"k": {}} if ok else {},
                    "notes": {"tag": cid}}
        s.record(v("a", score=1.012), "root", 0, patch="pa")
        s.record(v("b", score=0.99), "root", 0)
        s.record(v("c", ok=False), "root", 0)
        s.record(v("e", score=1.03, win=True), "root", 0)  # a win is not a near-miss (it is kept or rejected)
        _check(f, "near-miss classification", [n["kind"] for n in map(s.nodes.get, "abce")] == ["near", "cand", "cand", "cand"])
        _check(f, "select the near-miss", s.select()["id"] == "a")
        s.expanded(s.select())
        _check(f, "after one expansion the near-miss still leads (1.002 > 1.0)", s.select()["id"] == "a")
        s.expanded(s.select())
        _check(f, "near-miss leaves the frontier after near_max_expand", s.nodes["a"]["status"] == "expanded"
               and s.select()["id"] == "root")
        for i in range(settings.frontier_size + 2):
            s.record(v(f"n{i}", score=1.001 + i / 1000), "root", 1, patch="p")
        nears = [n for n in s.frontier() if n["kind"] == "near"]
        _check(f, "frontier size bound keeps the best near-misses",
               len(nears) == settings.frontier_size and min(n["score"] for n in nears) > 1.0025, nears)
        s.record(v("w", score=1.05, win=True), "root", 1, patch="pw")
        s.kept("w", "r1")
        _check(f, "keep: new best, old frontier stale", s.best == "w" and [n["id"] for n in s.frontier()] == ["w"]
               and s.nodes["n5"]["status"] == "stale" and s.nodes["root"]["status"] == "superseded")
        _check(f, "tree.json written", (Path(d) / "tree.json").exists())
        _check(f, "render", "**w**" in s.render() and "BEST" in s.render())
    return f


def parallel_frontier(make_run, log=print):
    """make_run(name, base_transform) -> Run. Returns a list of failures."""
    f = []
    run = make_run("selftest-parallel", PARALLEL["base"])
    try:
        steps = PARALLEL["steps"]

        def maker(i):
            return lambda fl, j: ReplayProposer(steps[i][j][0], steps[i][j][1], delay=steps[i][j][2],
                                                extra_files=steps[i][j][4] if len(steps[i][j]) > 4 else None)

        def expect(i, cid_prefix):
            for j, case in enumerate(steps[i]):
                exp = case[3]
                v = next(r for r in run.results if r["id"] == f"{cid_prefix}{j}")
                got = {"win": v["win"], "ok": v["ok"], "failed": v.get("failed"), "cls": v.get("class")}
                bad = {k: (e, got[k]) for k, e in exp.items() if got[k] != e}
                _check(f, f"{v['id']} decision", not bad, bad)
        kept = run.step(0, maker(0), "replay", ["invariant"], k=len(steps[0]), max_parallel=3)
        expect(0, "s0-inv")
        ids = [r["id"] for r in run.results]
        _check(f, "judged in completion order", ids[:3] == ["s0-inv0", "s0-inv1", "s0-inv2"], ids)
        last = run.results[2]["proposal"]
        _check(f, "judging overlapped the remaining proposers", run.results[0]["started"] < last["t_end"],
               (run.results[0].get("started"), last.get("t_end")))
        starts = [r["proposal"]["t_start"] for r in run.results[:3]]
        _check(f, "proposers ran concurrently", max(starts) - min(starts) < 2.0, starts)
        _check(f, "step 0 kept the known win", kept is not None and kept["id"] == "s0-inv0", kept and kept["id"])
        _check(f, "the kept change is the best", run.search.best == "s0-inv0" and
               [n["id"] for n in run.search.frontier()] == ["s0-inv0"], run.search.frontier())
        angles = [r["task"].get("angle") for r in run.results[:3]]
        _check(f, "distinct angles in one step", len(set(angles)) == 3 and None not in angles, angles)

        # inject a near-miss: the neg-slower matvec change as a patch against the new best
        best = (run.main / config.GEN).read_text()
        nm_patch = run.dir / "nm-fence.diff"
        nm_patch.write_text("".join(difflib.unified_diff(
            best.splitlines(True), NEAR_MISS(best).splitlines(True), f"a/{config.GEN}", f"b/{config.GEN}")))
        nm = run.search.add("nm-fence", "s0-inv0", "near", score=1.01, tag="fence-in-loop", step=0,
                            patch=str(nm_patch))
        nm["status"] = "frontier"
        run.search.save()
        kept = run.step(1, maker(1), "replay", ["invariant"], k=len(steps[1]), max_parallel=3)
        expect(1, "s1-inv")
        v0 = next(r for r in run.results if r["id"] == "s1-inv0")
        _check(f, "step 1 expanded the near-miss", v0.get("parent") == "nm-fence" and nm["expansions"] == 1,
               (v0.get("parent"), nm["expansions"]))
        patch = run.dir / "cand/s1-inv0/patch.diff"
        added = [ln for ln in nm_patch.read_text().splitlines() if ln.startswith("+") and not ln.startswith("+++")]
        _check(f, "a child of a near-miss is judged against the best (patch contains the near-miss)",
               patch.exists() and added and all(ln in patch.read_text().splitlines() for ln in added))
        _check(f, "nothing kept in step 1", kept is None and run.search.best == "s0-inv0")
        _check(f, "children recorded under the near-miss",
               {n["id"] for n in run.search.nodes.values() if n["parent"] == "nm-fence"} == {"s1-inv0", "s1-inv1"})
        md = run.report()
        _check(f, "report renders the tree", "## Search tree" in md and "nm-fence" in md)
        _check(f, "tree.json", (run.dir / "tree.json").exists())
        print(md)
    finally:
        run.close(delete_branch=True)
    return f
