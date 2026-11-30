"""temper chat: an interactive, human-steered kernel agent with Temper's hard gates.

    python -m temper chat --target matmul_t2q_mma3 [--model opus] [--max-cost 10]

You talk to a Claude Code agent that works on a sandboxed worktree of the repo (bwrap: it can write
only that worktree; the GPU lock is shared with everything else). It starts with Temper's proposer
brief: the rules, the sm_120 architecture pack, the lessons of every earlier attempt on the target
and the current timing. You watch its tool calls live and steer it between turns (Ctrl-C stops a
turn; the conversation continues).

Design choices (docs/research/2026-11-landscape.md): an agent never declares its own win
(KernelBench-Verified, AutoKernel: a fixed harness judges); a knowledge pack is in the prompt
(PTXBench); a human decides what is kept (Baidu's FlashInfer harness). So:

  /judge    the full Temper judge on the agent's current generator: scope, sandboxed generate,
            static, resources, unit + secret hidden-shape tests, greedy, KL / identity, kernel A/B
            with replication, end-to-end A/B; a win also gets the 120-prompt confirmation
  /keep     commit the last judged win to this session's branch (promote it later:
            `temper promote <session>`); the judge's base moves to it
  /diff     the agent's change to the generator        /reset   restore the generator
  /cost     session spend      /status   GPU and session      /help   /quit

The session is a normal Temper run (temper-runs/<id>, branch temper/<id>): it appears in
`temper status` and the TUI, judged candidates become lessons, kept wins promote like any other.
"""
import argparse
import json
import os
import readline  # noqa: F401  (line editing + history for input())
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from . import config, tree
from .config import Settings
from .loop import Run
from .proposer import ClaudeProposer, render, sandbox
from .util import gpu_temp, job_lock, sh

B, DIM, RED, GRN, YEL, CYA, MAG, RST = (("\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[36m",
                                         "\033[35m", "\033[0m") if sys.stdout.isatty() else ("",) * 8)

INTERACTIVE = """INTERACTIVE SESSION. A human kernel engineer is steering you in a chat. Differences from the
brief below:
- Work in short, visible steps. After each experiment report in 2-5 lines: what you changed, the
  numbers, and what you suggest next. Then stop and wait for the human, unless they told you to
  keep going.
- The human may suggest ideas or constraints; follow them, say so if the evidence disagrees.
- You do NOT run the Temper judge; the human runs /judge. Your own unit tests and A/B benchmarks
  are for exploring. When you believe a change is ready, write TEMPER_NOTES.md (format in the
  brief) and say "ready for /judge".
- Never start GPU work in the background, never leave the GPU lock held, never edit other files.
- The working directory persists across turns; the generator stays as you left it.

"""


def short(s, n=160):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"


class Session:
    def __init__(self, a):
        self.a = a
        self.target = a.target
        self.model = a.model
        print(f"{DIM}starting session (FP32 reference build, current timing of {a.target})…{RST}", flush=True)
        self.run = Run(f"chat-{a.target}", Settings(), base_rev=a.base_rev)
        self.ws = tree.add(self.run.dir / "chat-ws", self.run.head())
        self.sid = None
        self.cost = 0.0
        self.n = 0
        self.last = None          # last verdict
        self.started = time.time()
        with job_lock(f"temper chat {self.run.id}: base timing"):
            self.base_line = self.run.base_line(a.target)
        self.history = []
        self.claude = ClaudeProposer(model=a.model, secret_dirs=[self.run.dir / "secret"])
        self.run.log(f"chat session, model claude-code:{a.model}, target {a.target}")

    # ---------------------------------------------------------------- agent turn
    def brief(self):
        task = {"target": self.target, "flavor": "invariant", "base_line": self.base_line,
                "tol": self.run.s.tol_rel.get(self.target, 1e-5), "base_ref": self.run.head(),
                "history": "\n".join(self.history) or "(none)"}
        text = render(task)
        # the fixed flavor line does not apply: the human chooses the direction
        text = text.replace(f"Try a GENERAL optimization", "Any technique is allowed; for example a GENERAL optimization", 1)
        return INTERACTIVE + text

    def turn(self, msg):
        left = self.a.max_cost - self.cost
        if left < 0.25:
            print(f"{RED}session budget spent (${self.cost:.2f} of ${self.a.max_cost:.2f}); raise --max-cost{RST}")
            return
        budget = min(self.a.turn_budget, left)
        prompt = msg if self.sid else self.brief() + "\n\nHUMAN: " + msg
        cmd = sandbox(self.ws, ClaudeProposer.STATE, [self.run.dir / "secret"]) + [
            "claude", "-p", prompt, "--permission-mode", "bypassPermissions", "--model", self.model,
            "--max-budget-usd", f"{budget:.2f}", "--output-format", "stream-json", "--verbose"]
        if self.sid:
            cmd += ["--resume", self.sid]
        log = open(self.run.dir / "chat-transcript.jsonl", "a")
        log.write(json.dumps({"human": msg, "t": time.time()}) + "\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        try:
            for line in p.stdout:
                log.write(line)
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                self.show(ev)
            p.wait()
        except KeyboardInterrupt:
            os.killpg(p.pid, signal.SIGINT)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
            print(f"\n{YEL}turn stopped (the conversation continues){RST}")
        finally:
            log.close()
        if p.returncode not in (0, None, -2) and not self.sid:
            print(f"{RED}claude exited {p.returncode}: {short(p.stderr.read(), 400)}{RST}")

    def show(self, ev):
        t = ev.get("type")
        if t == "system" and ev.get("session_id"):
            self.sid = ev["session_id"]
        elif t == "assistant":
            for c in ev.get("message", {}).get("content", []):
                if c.get("type") == "text" and c.get("text", "").strip():
                    print(f"{CYA}agent{RST} " + textwrap.indent(c["text"].strip(), "      ").lstrip())
                elif c.get("type") == "tool_use":
                    i = c.get("input", {})
                    name = c.get("name")
                    what = i.get("command") or i.get("file_path") or i.get("pattern") or i.get("description") or i
                    if name in ("Edit", "MultiEdit"):
                        what = f"{i.get('file_path', '')}  (-{len(str(i.get('old_string', '')).splitlines())} "
                        what += f"+{len(str(i.get('new_string', '')).splitlines())} lines)"
                    print(f"  {MAG}⏵ {name}{RST} {DIM}{short(what, 150)}{RST}")
        elif t == "user":
            for c in ev.get("message", {}).get("content", []):
                if isinstance(c, dict) and c.get("type") == "tool_result":
                    body = c.get("content")
                    if isinstance(body, list):
                        body = " ".join(x.get("text", "") for x in body if isinstance(x, dict))
                    lines = [ln for ln in str(body or "").splitlines() if ln.strip()]
                    mark = f"{RED}✗{RST}" if c.get("is_error") else f"{GRN}↳{RST}"
                    tail = lines[-2:] if lines else ["(no output)"]
                    print(f"    {mark} {DIM}{short(' / '.join(tail), 150)}"
                          + (f"  [{len(lines)} lines]" if len(lines) > 2 else "") + RST)
        elif t == "result":
            if ev.get("session_id"):
                self.sid = ev["session_id"]
            c = float(ev.get("total_cost_usd") or 0.0)
            self.cost += c
            print(f"{DIM}  turn ${c:.2f} · session ${self.cost:.2f} of ${self.a.max_cost:.2f} · "
                  f"{ev.get('num_turns', '?')} steps · {ev.get('duration_ms', 0) / 1000:.0f} s{RST}")
            if ev.get("is_error"):
                print(f"{RED}  {short(ev.get('result') or ev.get('subtype'), 300)}{RST}")

    # ---------------------------------------------------------------- commands
    def gen_text(self):
        return (self.ws / config.GEN).read_text()

    def diff(self):
        return sh(["git", "diff", "--", config.GEN], cwd=self.ws, check=False).stdout

    def judge(self):
        if not self.diff().strip():
            print(f"{YEL}no change to the generator yet{RST}")
            return
        self.n += 1
        cid = f"c{self.n}"
        head = self.run.head()
        notes_f = self.ws / config.NOTES
        prop = {"notes": notes_f.read_text() if notes_f.exists() else "", "cost_usd": 0.0,
                "provider": "claude-code", "model": self.model, "spec": f"claude-code:{self.model} (chat)"}
        cdir, cws = self.run.workspace(cid, head)
        (cws / config.GEN).write_text(self.gen_text())
        print(f"{DIM}judging {cid} with every gate (a win also gets the 120-prompt check; several minutes)…{RST}")
        with job_lock(f"temper chat {self.run.id}: judge {cid}"):
            t0 = time.time()
            v = self.run.judge_proposal(cid, cws, head, prop, {"target": self.target, "flavor": "chat"})
            if v.get("win"):
                self.run.judge.confirm(v)
                wjson_safe(cdir / "verdict.json", v)
        self.last = v
        self.run.reflect(v)
        for g in v.get("gates", []):
            ok = g.get("ok")
            extra = ", ".join(f"{k}={g[k]}" for k in g if k not in ("gate", "ok", "kernels", "tail"))
            print(f"  {GRN + 'PASS' if ok else RED + 'FAIL'}{RST} {g['gate']:10s} {DIM}{short(extra, 120)}{RST}")
        kb = ", ".join(f"{k} x{b['median_ratio']:.3f}" for k, b in (v.get("kernel_bench") or {}).items())
        e2e = ", ".join(f"{k} x{m['ratio']:.3f}" for k, m in (v.get("e2e") or {}).items())
        print(f"  kernels: {kb or '-'}\n  end-to-end: {e2e or '-'}")
        verdict = "WIN" if v.get("win") else v.get("decision") or f"rejected at {v.get('failed')}"
        print(f"  {B}{GRN if v.get('win') else RED}{verdict}{RST} {DIM}({time.time() - t0:.0f} s){RST}"
              + (f"  {B}/keep{RST} to commit it" if v.get("win") else ""))
        self.history.append(f"- {cid}: {verdict}; kernels {kb or '-'}")
        # tell the agent on its next turn
        self.pending = f"[Temper judge on your current change ({cid})]: {verdict}. kernels: {kb or '-'}. " \
                       f"end-to-end: {e2e or '-'}. Failed gate: {v.get('failed') or 'none'}."

    def keep(self):
        v = self.last
        if not v or not v.get("win"):
            print(f"{YEL}nothing to keep: /judge must report a WIN first{RST}")
            return
        if v.get("kept"):
            print(f"{YEL}already kept{RST}")
            return
        self.run.keep(v)
        sh(["git", "checkout", "-q", "--detach", self.run.head()], cwd=self.ws, check=False)
        print(f"{GRN}kept {v['id']} on {self.run.branch}{RST} {DIM}(promote later: temper promote {self.run.id}){RST}")
        self.pending = f"[Your change {v['id']} was kept; it is the new base. Continue from it.]"

    def status(self):
        t = gpu_temp()
        print(f"  session {self.run.id}  target {self.target}  model {self.model}\n"
              f"  spend ${self.cost:.2f} of ${self.a.max_cost:.2f}  judged {self.n}  "
              f"kept {sum(1 for r in self.run.results if r.get('kept'))}  GPU {t if t is not None else '?'} °C\n"
              f"  base: {self.base_line}")

    def close(self):
        rep = {"id": self.run.id, "target": self.target, "cost_usd": round(self.cost, 4), "mode": "chat",
               "model": f"claude-code:{self.model}", "minutes": round((time.time() - self.started) / 60, 1),
               "results": [{k: r.get(k) for k in ("id", "win", "kept", "decision", "failed", "score")}
                           for r in self.run.results]}
        (self.run.dir / "report.json").write_text(json.dumps(rep, indent=1, default=str))
        tree.remove(self.ws)
        self.run.close()
        kept = [r for r in self.run.results if r.get("kept")]
        print(f"session closed: ${self.cost:.2f}, {self.n} judged, {len(kept)} kept"
              + (f" on {self.run.branch}; promote: temper promote {self.run.id}" if kept else ""))


def wjson_safe(path, obj):
    try:
        Path(path).write_text(json.dumps(obj, indent=1, default=str))
    except OSError:
        pass


HELP = f"""{B}commands{RST}  /judge  /keep  /diff  /reset  /cost  /status  /help  /quit
  anything else goes to the agent.  Ctrl-C stops the agent's current turn."""


def main(argv=None):
    ap = argparse.ArgumentParser(prog="temper chat", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="matmul_t2q_mma3")
    ap.add_argument("--model", default="opus", help="Claude Code model (opus, sonnet, ...)")
    ap.add_argument("--max-cost", type=float, default=10.0, help="USD cap for the whole session")
    ap.add_argument("--turn-budget", type=float, default=3.0, help="USD cap per agent turn")
    ap.add_argument("--base-rev", default="HEAD")
    a = ap.parse_args(argv)
    if not shutil.which("claude") or not shutil.which("bwrap"):
        print("needs the claude CLI and bwrap on PATH")
        return 2
    s = Session(a)
    s.pending = None
    print(f"\n{B}temper chat{RST} · {a.target} · claude-code:{a.model} · budget ${a.max_cost:.2f}\n"
          f"{DIM}{s.base_line}{RST}\n{HELP}\n"
          f"{DIM}try: \"read the kernel and the lessons, then propose 3 ideas ranked by expected gain\"{RST}\n")
    try:
        while True:
            try:
                msg = input(f"{B}you>{RST} ").strip()
            except EOFError:
                break
            except KeyboardInterrupt:
                print()
                continue
            if not msg:
                continue
            cmd = msg.split()[0].lower()
            if cmd in ("/quit", "/exit", "/q"):
                break
            if cmd == "/help":
                print(HELP)
            elif cmd == "/judge":
                s.judge()
            elif cmd == "/keep":
                s.keep()
            elif cmd == "/diff":
                print(s.diff() or "(no change)")
            elif cmd == "/reset":
                sh(["git", "checkout", "--", config.GEN], cwd=s.ws, check=False)
                print("generator restored")
                s.pending = "[The human restored the generator to the base version.]"
            elif cmd == "/cost":
                print(f"${s.cost:.2f} of ${a.max_cost:.2f}")
            elif cmd == "/status":
                s.status()
            elif cmd.startswith("/"):
                print(f"unknown command {cmd}; /help")
            else:
                if s.pending:
                    msg = s.pending + "\n\n" + msg
                    s.pending = None
                s.turn(msg)
    finally:
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
