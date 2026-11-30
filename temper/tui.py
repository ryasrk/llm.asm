"""Temper TUI: watch and drive the harness from one terminal screen (stdlib curses, no deps).

    python -m temper tui

Left: search runs (live and being-promoted ones first, then newest; `a` adds self-test runs).  Right: the selected run's log, candidates,
search tree / report, or promote log.  Top: GPU temperature / load / power and who holds the
Temper job lock.  Jobs started here run detached (they survive closing the TUI); their output
goes to ~/LLM/temper-runs/tui-logs/.

Keys
  up/down, PgUp/PgDn   select a run            1-4 / tab   detail view
  n   new search run (asks target, proposer, K, steps, cost cap)
  s   self-test        p   promote plan (dry)   P   promote --yes (GPU, ~15 min)
  x   stop the selected live run (SIGINT, it cleans up and writes its report)
  j   output of the jobs started from this TUI  c   temper clean   a   show / hide self-test runs
  r   refresh          q   quit (running jobs keep running)
"""
import curses
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import config, util, workflow

TARGETS = ["matmul_t2q_mma3", "matvec_t2q", "matmul_t2q_glu", "attn_prefill_tcq"]
VIEWS = ["log", "candidates", "tree", "promote"]
TUI_LOGS = config.RUNS / "tui-logs"


def gpu_stats():
    for exe in ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"):
        try:
            r = subprocess.run([exe, "--query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                t, u, p, m = [x.strip() for x in r.stdout.strip().split(",")[:4]]
                return {"temp": float(t), "util": float(u), "power": float(p), "mem": float(m)}
        except (OSError, ValueError, subprocess.TimeoutExpired):
            continue
    return None


def job_holder():
    try:
        return util.JOB_LOCK.read_text().strip()
    except OSError:
        return ""


def tail(path, n=400):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 200_000))
            return f.read().decode("utf-8", "replace").splitlines()[-n:]
    except OSError:
        return []


class State:
    def __init__(self):
        self.runs, self.gpu, self.holder = [], None, ""
        self.sel, self.view, self.scroll = 0, 0, 0
        self.msg = "q quit · n new run · s self-test · p/P promote · x stop · j jobs · 1-4 views"
        self.jobs = []      # [{"cmd", "pid", "log", "proc", "started"}]
        self.show_jobs = False
        self.all_runs = False   # a: include self-test / replay runs
        self.lock = threading.Lock()
        self.stop = False

    def refresh(self):
        try:
            holder = job_holder()
            data = workflow.collect(include_selftest=self.all_runs, with_git=False)
            for r in data["runs"]:
                r["busy"] = bool(holder) and r["id"] in holder     # e.g. being promoted right now
            runs = sorted(data["runs"], key=lambda r: r["id"], reverse=True)
            runs = [r for r in runs if r["live"] or r["busy"]] + [r for r in runs if not (r["live"] or r["busy"])]
        except Exception as e:  # never kill the UI over one unreadable run dir
            runs = self.runs
            self.msg = f"status error: {e}"
        g, h = gpu_stats(), job_holder()
        with self.lock:
            sel_id = self.runs[self.sel]["id"] if self.runs and self.sel < len(self.runs) else None
            self.runs, self.gpu, self.holder = runs, g, h
            if sel_id:
                ids = [r["id"] for r in runs]
                self.sel = ids.index(sel_id) if sel_id in ids else min(self.sel, max(0, len(runs) - 1))
            for j in self.jobs:
                if j.get("rc") is None and j["proc"].poll() is not None:
                    j["rc"] = j["proc"].returncode
                    self.msg = f"job finished (exit {j['rc']}): {j['cmd']}"

    def poller(self):
        while not self.stop:
            self.refresh()
            for _ in range(20):
                if self.stop:
                    return
                time.sleep(0.1)


def launch(st, args, label):
    TUI_LOGS.mkdir(parents=True, exist_ok=True)
    log = TUI_LOGS / f"{time.strftime('%Y%m%d-%H%M%S')}-{label}.log"
    f = open(log, "w")
    env = {k: v for k, v in os.environ.items() if k != "TEMPER_JOB_LOCK_HELD"}
    proc = subprocess.Popen([config.PY, "-m", "temper", *args], cwd=config.ROOT, stdout=f, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    cmd = "temper " + " ".join(args)
    st.jobs.append({"cmd": cmd, "pid": proc.pid, "log": log, "proc": proc, "started": time.time(), "rc": None})
    st.msg = f"started pid {proc.pid}: {cmd}" + (f"  (waits for the job lock: {st.holder})" if st.holder else "")
    st.show_jobs = True


# ---------------------------------------------------------------- drawing

def put(win, y, x, text, attr=0):
    h, w = win.getmaxyx()
    if 0 <= y < h and x < w:
        try:
            win.addnstr(y, x, text, max(0, w - x - 1), attr)
        except curses.error:
            pass


def run_mark(r):
    if r["live"]:
        return "●", "live"
    if r.get("busy"):
        return "◆", "live"
    if r.get("promotion") and str(r["promotion"].get("status", "")).startswith("promoted"):
        return "★", "good"
    if r["kept"]:
        return "✓", "good"
    if r["near"]:
        return "~", "warn"
    if not r["complete"]:
        return "!", "bad"
    return "·", "dim"


def detail_lines(st, r, width):
    v = VIEWS[st.view]
    d = Path(r["dir"])
    if v == "log":
        return tail(d / "run.log")
    if v == "promote":
        lines = tail(d / "promote" / "promote.log")
        pj = workflow._rj(d / "promotion.json")
        if pj:
            lines = [f"promotion status: {pj.get('status')}", ""] + lines
        return lines or ["(no promote attempt yet: p = plan, P = run it)"]
    if v == "candidates":
        out = [f"{'id':10s} {'outcome':16s} {'ratios':34s} {'cost':>6s}  idea"]
        for c in r["cands"]:
            ratios = ", ".join(f"{k.replace('matmul_t2q_', '')} x{x['ratio']:.3f}" for k, x in (c["ratios"] or {}).items())
            out.append(f"{str(c['id'])[:10]:10s} {str(c['outcome'])[:16]:16s} {ratios[:34]:34s} ${c['cost']:5.2f}  "
                       f"{c['tag']} [{c.get('angle') or c.get('flavor') or ''}]")
        return out if r["cands"] else ["(no candidates yet)"]
    # tree / report
    rep = d / "report.md"
    if rep.exists():
        return rep.read_text(errors="replace").splitlines()
    tr = workflow._rj(d / "tree.json")
    return json.dumps(tr, indent=1).splitlines() if tr else ["(no report or tree yet)"]


def draw(scr, st):
    scr.erase()
    h, w = scr.getmaxyx()
    C = st.colors
    # header
    g = st.gpu
    if g:
        tc = C["bad"] if g["temp"] >= config.GPU_MAX_TEMP else C["warn"] if g["temp"] >= 70 else C["good"]
        put(scr, 0, 0, " TEMPER ", C["title"])
        put(scr, 0, 9, f"GPU {g['temp']:.0f}°C", tc | curses.A_BOLD)
        put(scr, 0, 20, f"{g['util']:.0f}% {g['power']:.0f}W {g['mem'] / 1024:.1f}GB", C["dim"])
    else:
        put(scr, 0, 0, " TEMPER ", C["title"])
        put(scr, 0, 9, "GPU n/a", C["dim"])
    put(scr, 0, 44, ("job: " + st.holder) if st.holder else "job lock: free", C["live"] if st.holder else C["dim"])
    left_w = min(46, max(30, w // 3))
    # run list
    put(scr, 1, 0, f" runs ({len(st.runs)}{', all' if st.all_runs else ''})  a: {'hide' if st.all_runs else 'show'} self-tests", C["head"])
    rows = h - 4
    top = max(0, st.sel - rows + 1)
    for i, r in enumerate(st.runs[top:top + rows]):
        idx = top + i
        mark, kind = run_mark(r)
        label = f"{mark} {r['date'][5:]} {r['target'][:18]:18s} ${r['cost']:.2f}"
        attr = C[kind]
        if idx == st.sel:
            attr = C["sel"]
        put(scr, 2 + i, 0, label.ljust(left_w - 1), attr)
    for y in range(1, h - 1):
        put(scr, y, left_w - 1, "│", C["dim"])
    # detail
    x0 = left_w + 1
    dw = w - x0
    if st.show_jobs:
        put(scr, 1, x0, "jobs started here (j to close)", C["head"])
        lines = []
        for j in st.jobs[::-1]:
            state = "running" if j.get("rc") is None else f"exit {j['rc']}"
            lines.append(f"pid {j['pid']} {state}: {j['cmd']}")
            lines += ["   " + ln for ln in tail(j["log"], 12)]
            lines.append("")
        lines = lines or ["(none yet: n = new run, s = self-test)"]
    elif st.runs:
        r = st.runs[st.sel]
        tabs = "  ".join(f"[{i + 1}] {v}" if i != st.view else f"[{i + 1}] {v.upper()}" for i, v in enumerate(VIEWS))
        put(scr, 1, x0, f"{r['id']}", C["head"])
        put(scr, 1, x0 + len(r["id"]) + 2, tabs, C["dim"])
        kept = ", ".join(f"{k['id']} x{k.get('score') or 0:.3f}" for k in r["kept"]) if r["kept"] else "-"
        put(scr, 2, x0, f"steps {r['steps']}  candidates {r['candidates']}  kept {kept}  "
                        f"near {len(r['near'])}  branch {r['branch'] if r['branch_exists'] else '(gone)'}", C["dim"])
        lines = detail_lines(st, r, dw)
    else:
        lines = ["no runs yet: press n to start one"]
    body = h - 5
    y0 = 3 if not st.show_jobs else 2
    if VIEWS[st.view] in ("log", "promote") and not st.show_jobs:
        start = max(0, len(lines) - body - st.scroll)      # follow the tail; scroll goes back in time
    else:
        start = min(st.scroll, max(0, len(lines) - body))
    for i, ln in enumerate(lines[start:start + body]):
        attr = 0
        low = ln.lower()
        if "kept" in low or " ok" in low or "pass" in low:
            attr = C["good"]
        elif "fail" in low or "error" in low or "reject" in low:
            attr = C["bad"]
        elif "cool" in low or "waiting" in low:
            attr = C["warn"]
        put(scr, y0 + i, x0, ln.replace("\t", "  "), attr)
    # footer
    put(scr, h - 1, 0, (" " + st.msg).ljust(w - 1), C["foot"])
    scr.refresh()


# ---------------------------------------------------------------- input

def ask(scr, st, prompt, default=""):
    h, w = scr.getmaxyx()
    curses.curs_set(1)
    buf = []                   # empty Enter = the default shown in brackets
    while True:
        line = f" {prompt} [{default}]: " if default != "" else f" {prompt}: "
        put(scr, h - 1, 0, (line + "".join(buf)).ljust(w - 1), st.colors["ask"])
        scr.move(h - 1, min(w - 2, len(line) + len(buf)))
        scr.refresh()
        try:
            ch = scr.get_wch()
        except curses.error:   # the main loop's 0.5 s input timeout: keep waiting for the user
            continue
        if ch in ("\n", "\r", curses.KEY_ENTER):
            curses.curs_set(0)
            return "".join(buf).strip() or str(default)
        if ch == "\x1b":
            curses.curs_set(0)
            return None
        if ch in (curses.KEY_BACKSPACE, "\x7f", "\b"):
            buf = buf[:-1]
        elif isinstance(ch, str) and ch.isprintable():
            buf.append(ch)


def confirm(scr, st, prompt):
    a = ask(scr, st, prompt + " (y/N)")
    return bool(a) and a.lower().startswith("y")


def new_run(scr, st):
    tgt = ask(scr, st, "target (" + ", ".join(f"{i + 1}={t}" for i, t in enumerate(TARGETS)) + ")", "1")
    if tgt is None:
        return
    target = TARGETS[int(tgt) - 1] if tgt.isdigit() and 1 <= int(tgt) <= len(TARGETS) else tgt
    prop = ask(scr, st, "proposer (claude-code:opus, claude-code:sonnet, codex, openrouter:..., local:...)",
               config.DEFAULT_PROPOSER)
    if prop is None:
        return
    k = ask(scr, st, "K proposers per step (parallel)", "2")
    steps = ask(scr, st, "steps", "1")
    cap = ask(scr, st, "max total cost USD", "3")
    budget = ask(scr, st, "max USD per proposer call", "1.5")
    if None in (k, steps, cap, budget):
        return
    args = ["run", "--target", target, "--mode", "parallel", "--k", k or "2", "--steps", steps or "1",
            "--max-cost", cap or "3", "--budget", budget or "1.5", "--proposer", prop or config.DEFAULT_PROPOSER]
    if confirm(scr, st, f"start {target} with {prop}, K={k}, {steps} step(s), up to ${cap}?"):
        launch(st, args, f"run-{target}")
    else:
        st.msg = "cancelled"


def stop_run(scr, st, r):
    if not r["live"]:
        st.msg = "selected run is not live"
        return
    try:
        pid = int((Path(r["dir"]) / "active.pid").read_text())
    except (OSError, ValueError):
        st.msg = "no pid file"
        return
    if confirm(scr, st, f"stop {r['id']} (pid {pid})? it finishes cleanup and writes its report"):
        try:
            os.kill(pid, signal.SIGINT)
            st.msg = f"SIGINT sent to {pid}"
        except OSError as e:
            st.msg = f"stop failed: {e}"


def show_plan(st, r):
    p = subprocess.run([config.PY, "-m", "temper", "promote", r["id"]], cwd=config.ROOT, capture_output=True,
                       text=True, timeout=120)
    st.jobs.append({"cmd": f"temper promote {r['id']} (plan)", "pid": "-", "log": _textfile(p.stdout + p.stderr),
                    "proc": p, "started": time.time(), "rc": p.returncode})
    st.show_jobs = True
    st.msg = "promote plan shown (P runs it)"


def _textfile(text):
    TUI_LOGS.mkdir(parents=True, exist_ok=True)
    f = TUI_LOGS / f"{time.strftime('%Y%m%d-%H%M%S')}-plan.log"
    f.write_text(text)
    return f


def loop(scr):
    curses.curs_set(0)
    curses.use_default_colors()
    pairs = {"title": (curses.COLOR_BLACK, curses.COLOR_CYAN), "head": (curses.COLOR_CYAN, -1),
             "good": (curses.COLOR_GREEN, -1), "warn": (curses.COLOR_YELLOW, -1), "bad": (curses.COLOR_RED, -1),
             "live": (curses.COLOR_MAGENTA, -1), "dim": (-1, -1), "sel": (curses.COLOR_BLACK, curses.COLOR_WHITE),
             "foot": (curses.COLOR_BLACK, curses.COLOR_BLUE), "ask": (curses.COLOR_BLACK, curses.COLOR_YELLOW)}
    st = State()
    st.colors = {}
    for i, (k, (fg, bg)) in enumerate(pairs.items(), 1):
        try:
            curses.init_pair(i, fg, bg)
            st.colors[k] = curses.color_pair(i)
        except curses.error:
            st.colors[k] = 0
    st.colors["title"] |= curses.A_BOLD
    st.colors["head"] |= curses.A_BOLD
    st.colors["dim"] |= curses.A_DIM
    st.colors["live"] |= curses.A_BOLD
    st.refresh()
    threading.Thread(target=st.poller, daemon=True).start()
    scr.timeout(500)
    while True:
        with st.lock:
            draw(scr, st)
        try:
            ch = scr.get_wch()
        except curses.error:
            continue
        r = st.runs[st.sel] if st.runs else None
        if ch in ("q", "Q"):
            st.stop = True
            return
        if ch in (curses.KEY_DOWN, "J") and st.runs:
            st.sel, st.scroll = min(len(st.runs) - 1, st.sel + 1), 0
        elif ch in (curses.KEY_UP, "K") and st.runs:
            st.sel, st.scroll = max(0, st.sel - 1), 0
        elif ch == curses.KEY_NPAGE:
            st.scroll = max(0, st.scroll - 20) if VIEWS[st.view] in ("log", "promote") else st.scroll + 20
        elif ch == curses.KEY_PPAGE:
            st.scroll = st.scroll + 20 if VIEWS[st.view] in ("log", "promote") else max(0, st.scroll - 20)
        elif ch in ("1", "2", "3", "4"):
            st.view, st.scroll, st.show_jobs = int(ch) - 1, 0, False
        elif ch == "\t":
            st.view, st.scroll, st.show_jobs = (st.view + 1) % len(VIEWS), 0, False
        elif ch == "a":
            st.all_runs, st.sel = not st.all_runs, 0
            threading.Thread(target=st.refresh, daemon=True).start()
        elif ch == "j":
            st.show_jobs = not st.show_jobs
        elif ch == "r":
            st.msg = "refreshing"
            threading.Thread(target=st.refresh, daemon=True).start()
        elif ch == "n":
            new_run(scr, st)
        elif ch == "s":
            only = ask(scr, st, "self-test case (empty = all; e.g. search-logic, known-win-factor-scales)", "")
            if only is not None and confirm(scr, st, "run the self-test (GPU)?"):
                launch(st, ["selftest"] + (["--only", only] if only else []), "selftest")
        elif ch == "p" and r:
            show_plan(st, r)
        elif ch == "P" and r:
            if confirm(scr, st, f"promote {r['id']} onto main (GPU ~15 min, creates a local branch)?"):
                launch(st, ["promote", r["id"], "--yes"], "promote")
        elif ch == "x" and r:
            stop_run(scr, st, r)
        elif ch == "c":
            p = subprocess.run([config.PY, "-m", "temper", "clean"], cwd=config.ROOT, capture_output=True, text=True)
            st.msg = (p.stdout.strip().splitlines() or ["clean done"])[-1]


def main(argv=None):
    if not sys.stdout.isatty():
        print("temper tui needs a terminal", file=sys.stderr)
        return 2
    os.environ.setdefault("ESCDELAY", "25")
    curses.wrapper(loop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
