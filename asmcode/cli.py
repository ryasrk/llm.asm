"""asmcode: a daily-use coding agent harness in any directory, on any model, with llm.asm as its
local inference engine.

    asmcode                          interactive, in the current directory (the project root)
    asmcode -c                       continue the last session of this directory
    asmcode -p "fix the failing test"         one shot, then exit
    asmcode --model SPEC --mode ask|auto-edit|yolo --memory SPEC|--no-memory

Main model (/model; remembered):
  - any API model: OpenAI-compatible providers, Anthropic, a custom endpoint (/provider > add),
    or the local llm.asm model on your GPU. These run in Temper's own tool loop: read_file,
    list_files, grep, edit_file, write_file, run_shell, with the permission mode below.
  - a logged-in agent CLI (/provider > sync): Claude Code (claude-code:opus|sonnet|haiku) or
    Codex (codex[:model]). They use their own tools; the conversation is resumed turn to turn.

Permission modes (/mode):  ask (default): every edit shows its diff and every shell command waits
for y / n / a(lways this session) | auto-edit: edits are applied, shell commands ask | yolo: no
questions. Writes are confined to the project root unless yolo. Claude Code / Codex map the modes to
their own settings (ask -> their default, which in non-interactive mode refuses tools that need
approval; auto-edit -> accept edits / workspace-write sandbox; yolo -> bypass).

Memory (/memory: a menu; or on|off|show): a second model, a local one by default, keeps a short session memory in the
background (task, decisions, done, files, next); a draft with numbers the session never produced is
rejected. Long API conversations are compacted onto it; it carries over across model switches and
`-c`. Project instructions: AGENTS.md / CLAUDE.md / .asmcode.md in the root are read at start.

Other commands: /undo (revert the last edit) /diff (git diff) /compact /clear /cost /status /help /quit
Sessions: ~/.local/share/asmcode/sessions/<id>/ (transcript, messages, memory). Settings:
~/.config/asmcode/settings.json. Providers and keys: ~/.config/temper/providers.json (shared with Temper).
"""
import argparse
import difflib
import fnmatch
import json
import os
import re
import readline  # noqa: F401
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from pathlib import Path

# Shared with Temper for now: the provider layer (any OpenAI-compatible / Anthropic API, custom
# endpoints, keys), the sandboxed-tool helpers and the llm.asm local server.
from temper import agent, providers
from temper.chat import (B, CYA, DIM, GRN, MAG, RED, RST, YEL, ask, choose, is_local, pick_model,
                         provider_menu, short, ungrounded_numbers)
from temper.util import gpu_lock
import temper.chat as _tchat

from . import ui

if ui.HAVE_PT:   # the shared model / provider menus become arrow-key pickers here
    _tchat.choose, _tchat.ask = ui.choose, ui.ask_line

SESSIONS = Path(os.environ.get("ASMCODE_SESSIONS", Path.home() / ".local/share/asmcode/sessions"))
SETTINGS = Path(os.environ.get("ASMCODE_SETTINGS", Path.home() / ".config/asmcode/settings.json"))
CONTEXT_CHARS = int(os.environ.get("ASMCODE_CONTEXT_CHARS", 300_000))


def prefs():
    try:
        return json.loads(SETTINGS.read_text())
    except (OSError, ValueError):
        return {}


def save_prefs(**kw):
    p = prefs()
    p.update(kw)
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(p, indent=1))
MAX_STEPS = 60
CLIS = ("claude-code", "codex")
IGNORE = {".git", "node_modules", "__pycache__", ".venv", "venv", "build", "dist", ".mypy_cache", ".pytest_cache",
          "target", ".next", ".cache"}

SYSTEM = """You are a careful, effective software engineering agent working in the user's project through
tools. Read before you edit; make small, correct changes; run the project's tests or a quick check
after changing code when that is cheap. Prefer edit_file (exact, unique `old` text) over rewriting
files. Keep replies short: what you did, what you found, what is next. When you need a decision
from the user, ask and end your turn (answer without a tool call). Never claim you ran something you
did not run.

Environment: {env}
Project root: {root} (all relative paths are relative to it)
{git}
{instructions}"""

MEMORY_SYSTEM = """You maintain the working memory of a coding session between a user and an agent. Rewrite the
memory to include the new events. Under 350 words, markdown, these sections exactly:
## Task
## Decisions and constraints
## Done (files changed, commands run, results)
## Open questions and next steps
Only facts from the events and the old memory; never invent files, results or numbers. If a section
has nothing, write "none yet". Output only the memory."""

TOOLS = [
    {"name": "read_file", "description": "Read a text file (numbered lines). start/end are 1-based inclusive; "
     "default the first 500 lines.", "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}}, "required": ["path"]}},
    {"name": "list_files", "description": "List files under a directory (recursive, skips .git/node_modules/"
     "build dirs), optionally filtered by a glob like '*.py'. At most 400 entries.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "glob": {"type": "string"}}}},
    {"name": "grep", "description": "Search file contents for a regular expression (ripgrep syntax). "
     "Returns path:line: text, at most 200 matches.", "parameters": {"type": "object", "properties": {
         "pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}},
         "required": ["pattern"]}},
    {"name": "edit_file", "description": "Replace the exact text `old` with `new` in a file. `old` must occur "
     "exactly once unless replace_all is true. Read the file first.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                                                     "new": {"type": "string"}, "replace_all": {"type": "boolean"}},
                    "required": ["path", "old", "new"]}},
    {"name": "write_file", "description": "Create or overwrite a file with `content`.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}},
    {"name": "run_shell", "description": "Run a bash command in the project root and return its output and exit "
     "code. timeout in seconds (default 120, max 900). Not for interactive programs.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
                    "required": ["command"]}},
]


class Denied(Exception):
    pass


# ---------------------------------------------------------------- tools + permissions

class Tools:
    def __init__(self, root, mode, approve):
        self.root = Path(root).resolve()
        self.mode = mode
        self.approve = approve          # approve(kind, title, detail) -> bool
        self.always = set()
        self.undo = []                  # [(path, previous text or None)]

    def path(self, p, write=False):
        if not isinstance(p, str) or not p or "\0" in p:
            raise Denied("invalid path")
        q = (self.root / os.path.expanduser(p)).resolve()
        inside = q == self.root or self.root in q.parents
        if write and not inside and self.mode != "yolo":
            raise Denied(f"{p} is outside the project root (writes are confined unless /mode yolo)")
        return q

    def rel(self, q):
        try:
            return str(q.relative_to(self.root))
        except ValueError:
            return str(q)

    def _ok(self, kind, title, detail):
        if self.mode == "yolo" or kind in self.always:
            return True
        if kind == "edit" and self.mode == "auto-edit":
            return True
        a = self.approve(kind, title, detail)
        if a == "always":
            self.always.add(kind)
            return True
        return a == "yes"

    def read_file(self, path, start=None, end=None):
        q = self.path(path)
        if not q.is_file():
            raise Denied(f"no such file: {path}")
        if q.stat().st_size > 5_000_000:
            raise Denied("file larger than 5 MB")
        lines = q.read_text(errors="replace").splitlines()
        s = max(1, int(start or 1))
        e = min(len(lines), int(end or (s + 499)))
        body = "\n".join(f"{i:6d}\t{lines[i - 1]}" for i in range(s, e + 1))
        more = f"\n[{len(lines)} lines total; showing {s}-{e}]" if (s > 1 or e < len(lines)) else ""
        return body + more

    def list_files(self, path=".", glob=None):
        q = self.path(path or ".")
        out = []
        for dp, dns, fns in os.walk(q):
            dns[:] = sorted(d for d in dns if d not in IGNORE and not d.startswith(".") or d in (".github",))
            for f in sorted(fns):
                if glob and not fnmatch.fnmatch(f, glob):
                    continue
                out.append(self.rel(Path(dp) / f))
                if len(out) >= 400:
                    return "\n".join(out) + "\n[truncated at 400]"
        return "\n".join(out) or "(no files)"

    def grep(self, pattern, path=".", glob=None):
        q = self.path(path or ".")
        if shutil.which("rg"):
            cmd = ["rg", "-n", "--no-heading", "--max-count", "50", "-e", pattern, str(q)]
            if glob:
                cmd[1:1] = ["-g", glob]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            lines = r.stdout.splitlines()
        else:
            rx = re.compile(pattern)
            lines = []
            for dp, dns, fns in os.walk(q):
                dns[:] = [d for d in dns if d not in IGNORE]
                for f in fns:
                    if glob and not fnmatch.fnmatch(f, glob):
                        continue
                    fp = Path(dp) / f
                    try:
                        for i, ln in enumerate(fp.read_text(errors="ignore").splitlines(), 1):
                            if rx.search(ln):
                                lines.append(f"{fp}:{i}:{ln}")
                    except OSError:
                        continue
        lines = [ln.replace(str(self.root) + "/", "", 1) for ln in lines]
        return "\n".join(lines[:200]) + (f"\n[{len(lines)} matches, first 200 shown]" if len(lines) > 200 else "") \
            if lines else "(no matches)"

    def _write(self, q, new, title):
        old = q.read_text(errors="replace") if q.exists() else None
        diff = "".join(difflib.unified_diff((old or "").splitlines(True), new.splitlines(True),
                                            f"a/{self.rel(q)}", f"b/{self.rel(q)}", n=2))
        if not self._ok("edit", title, diff or "(no change)"):
            raise Denied("the user declined this edit")
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text(new)
        self.undo.append((q, old))
        add = sum(1 for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        rem = sum(1 for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---"))
        return f"{'updated' if old is not None else 'created'} {self.rel(q)} (+{add} -{rem})"

    def edit_file(self, path, old, new, replace_all=False):
        q = self.path(path, write=True)
        if not q.is_file():
            raise Denied(f"no such file: {path} (use write_file to create it)")
        text = q.read_text(errors="replace")
        n = text.count(old)
        if n == 0:
            raise Denied("`old` not found; read the file and copy the text exactly")
        if n > 1 and not replace_all:
            raise Denied(f"`old` occurs {n} times; add surrounding lines or set replace_all")
        return self._write(q, text.replace(old, new) if replace_all else text.replace(old, new, 1), f"edit {path}")

    def write_file(self, path, content):
        q = self.path(path, write=True)
        return self._write(q, content, f"write {path}")

    def run_shell(self, command, timeout=120):
        if not self._ok("shell", "run", command):
            raise Denied("the user declined this command")
        t = max(1, min(900, int(timeout or 120)))
        env = agent.clean_env()   # API keys never reach commands the model writes
        p = subprocess.Popen(["bash", "-c", command], cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, text=True, env=env, start_new_session=True)
        try:
            out, _ = p.communicate(timeout=t)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, _ = p.communicate()
            return agent.truncate(out or "", 12000) + f"\n[timed out after {t} s]"
        except KeyboardInterrupt:
            os.killpg(p.pid, signal.SIGKILL)
            raise
        return agent.truncate(out or "", 12000) + f"\n[exit {p.returncode}]"

    def call(self, name, args):
        fn = getattr(self, name, None) if name in {t["name"] for t in TOOLS} else None
        if fn is None:
            return f"error: unknown tool {name!r}", True
        if not isinstance(args, dict) or "_unparsed" in args:
            return "error: arguments must be a JSON object", True
        try:
            return agent.truncate(fn(**args), 16000), False
        except Denied as e:
            return f"error: {e}", True
        except TypeError as e:
            return f"error: bad arguments for {name}: {e}", True
        except re.error as e:
            return f"error: bad regex: {e}", True
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001
            return f"error: {name} failed: {type(e).__name__}: {short(e, 400)}", True


def approve_tty(kind, title, detail):
    print(f"  {YEL}{B}{'edit' if kind == 'edit' else 'shell'}{RST} {title}")
    if kind == "edit":
        for ln in detail.splitlines()[:80]:
            c = GRN if ln.startswith("+") else RED if ln.startswith("-") else DIM
            print(f"    {c}{ln}{RST}")
        if len(detail.splitlines()) > 80:
            print(f"    {DIM}… {len(detail.splitlines()) - 80} more diff lines{RST}")
    else:
        print(f"    {B}$ {detail}{RST}")
    keys = getattr(approve_tty, "keys", None)
    if keys:
        with keys.pause():
            a = ui.ask_line("allow? y = yes, n = no, a = always for this session", "n")
    else:
        a = ui.ask_line("allow? y = yes, n = no, a = always for this session", "n")
    a = (a or "n").lower()
    return "always" if a.startswith("a") else "yes" if a.startswith("y") else "no"


# ---------------------------------------------------------------- session

class Code:
    def __init__(self, a, root, sid=None):
        self.a, self.root = a, Path(root).resolve()
        self.id = sid or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.dir = SESSIONS / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = self._meta()
        self.mode = a.mode or meta.get("mode") or prefs().get("mode") or "ask"
        approve = approve_tty if not a.print else (lambda *x: "yes" if self.mode != "ask" else "no")
        self.tools = Tools(self.root, self.mode, approve)
        self.messages = self._load("messages.json", [])
        self.cli_sid = meta.get("cli_sid")
        self.cost = float(meta.get("cost", 0.0))
        self.memory_text = (self.dir / "memory.md").read_text() if (self.dir / "memory.md").exists() else ""
        self.mem_spec = a.memory or meta.get("memory") or prefs().get("memory")
        self.mem_on = bool(a.memory) or (meta.get("memory_on", prefs().get("memory_on", False)) and not a.no_memory)
        self.mem_cost, self.mem_err, self.mem_rejected, self.mem_updates = 0.0, None, 0, 0
        self._events, self._mlock, self._mthread = [], threading.Lock(), None
        self.main = a.model or meta.get("main") or prefs().get("main")

    # -- persistence
    def _meta(self):
        try:
            return json.loads((self.dir / "meta.json").read_text())
        except (OSError, ValueError):
            return {}

    def _load(self, name, default):
        try:
            raw = json.loads((self.dir / name).read_text())
        except (OSError, ValueError):
            return default
        for m in raw:   # tool calls back into ToolCall objects
            if m.get("tool_calls"):
                m["tool_calls"] = [providers.ToolCall(**c) for c in m["tool_calls"]]
        return raw

    def save(self):
        msgs = [dict(m, tool_calls=[vars(c) for c in m["tool_calls"]]) if m.get("tool_calls") else m
                for m in self.messages]
        (self.dir / "messages.json").write_text(json.dumps(msgs, default=str))
        (self.dir / "meta.json").write_text(json.dumps({
            "root": str(self.root), "main": self.main, "mode": self.mode, "cli_sid": self.cli_sid, "cost": self.cost,
            "memory": self.mem_spec, "memory_on": self.mem_on, "updated": time.time(),
            "title": next((short(m["content"], 80) for m in self.messages if m.get("human")), self._meta().get("title"))},
            indent=1))

    @staticmethod
    def last_for(root):
        best = None
        for d in SESSIONS.glob("*/meta.json") if SESSIONS.exists() else []:
            try:
                m = json.loads(d.read_text())
            except (OSError, ValueError):
                continue
            if m.get("root") == str(Path(root).resolve()) and (best is None or m.get("updated", 0) > best[0]):
                best = (m.get("updated", 0), d.parent.name)
        return best[1] if best else None

    # -- context
    def system(self):
        git = ""
        r = subprocess.run(["git", "status", "--short", "--branch"], cwd=self.root, capture_output=True, text=True)
        if r.returncode == 0:
            st = r.stdout.strip().splitlines()
            git = "Git: " + (st[0] if st else "") + (f", {len(st) - 1} changed files" if len(st) > 1 else ", clean")
        inst = []
        for f in ("AGENTS.md", "CLAUDE.md", ".asmcode.md"):
            p = self.root / f
            if p.is_file():
                inst.append(f"Project instructions ({f}):\n" + p.read_text(errors="replace")[:12000])
        env = f"{os.uname().sysname} {os.uname().release}, bash, {time.strftime('%Y-%m-%d')}"
        mem = f"\nSession memory (earlier work in this session):\n{self.memory_text}" if self.memory_text else ""
        return SYSTEM.format(env=env, root=self.root, git=git, instructions="\n\n".join(inst)) + mem

    def event(self, line):
        self._events.append(line)

    # -- printing
    def say(self, t, streamed=False):
        """Agent text: rendered as markdown (unless it was already streamed) and logged for memory."""
        if t and t.strip():
            if not streamed:
                print(f"{CYA}●{RST}")
                ui.render(t.strip())
            self.event(f"AGENT: {short(t, 1500)}")

    def stream_start(self):
        md, meter = ui.Markdown(), ui.Meter()
        thought, started = [], [False]

        def on(kind, d):
            meter.tick(d)
            if not started[0] and kind in ("text", "reasoning"):
                started[0] = True
                print(f"{CYA}●{RST}")
            if kind == "text":
                md.feed(d)
            elif kind == "reasoning":
                thought.append(d)
                md.thinking("".join(thought)[-400:])
        return md, meter, on

    def speed(self, st):
        self.last_speed = st
        self.speeds = getattr(self, "speeds", []) + [st]
        if st and st.get("tps") and (st.get("tokens") or 0) > 1:   # tool-call-only replies have no rate
            print(f"  {ui.fmt_speed(st)}")

    def tool(self, name, what):
        print(f"  {MAG}⏵ {name}{RST} {DIM}{short(what, 160)}{RST}")
        self.event(f"TOOL {name}: {short(what, 300)}")

    def result(self, body, err=False):
        lines = [ln for ln in str(body or "").splitlines() if ln.strip()]
        mark = f"{RED}✗{RST}" if err else f"{GRN}↳{RST}"
        tail = lines[-2:] if lines else ["(no output)"]
        print(f"    {mark} {DIM}{short(' / '.join(tail), 160)}" + (f"  [{len(lines)} lines]" if len(lines) > 2 else "")
              + RST)
        self.event(f"RESULT{' (error)' if err else ''}: {short(' / '.join(lines[-5:]), 500)}")

    def footer(self, cost, steps, secs):
        priced = providers.parse(self.main).kind == "cli" or providers.price(self.main) is not None
        print(f"{DIM}  ${cost:.3f} this turn · ${self.cost:.2f} session · {steps} steps · {secs:.0f} s"
              + ("" if priced else " · price unknown") + RST)

    def toolbar(self):
        st = getattr(self, "last_speed", None)
        sp = f"{st['tps']:.0f} tok/s" if st and st.get("tps") else "-"
        mem = f"memory: {_tchat.model_label(self.mem_spec, short=True)}" if self.mem_on else "memory off"
        return (f" {_tchat.model_label(self.main, short=True)}  {ui.GREY}│{ui.RST} {self.mode}  {ui.GREY}│{ui.RST} {mem}  {ui.GREY}│{ui.RST} "
                f"${self.cost:.2f}  {ui.GREY}│{ui.RST} {ui.YELLOW}⚡{sp}{ui.RST}  {ui.GREY}│ / commands · "
                f"Esc/Ctrl+C stop · Ctrl+C×2 exit{ui.RST}")

    # -- the turn
    def turn(self, msg):
        sp = providers.parse(self.main)
        self.event(f"USER: {short(msg, 1500)}")
        with open(self.dir / "transcript.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "user": msg, "main": self.main}) + "\n")
        with ui.StopKeys() as keys:
            approve_tty.keys = keys
            try:
                if sp.kind == "cli":
                    (self.claude_turn if sp.provider == "claude-code" else self.codex_turn)(msg, sp)
                else:
                    self.api_turn(msg, sp)
            except KeyboardInterrupt:
                print(f"\n{YEL}stopped{RST}")
            finally:
                approve_tty.keys = None
        self.save()
        self.feed_memory()

    def api_turn(self, msg, sp):
        self.messages.append({"role": "user", "human": True, "content": msg})
        spent, steps, t0 = 0.0, 0, time.time()
        try:
            while steps < MAX_STEPS:
                self.compact()
                md, meter, on = self.stream_start()
                try:
                    r = providers.complete(sp, self.system(), self.messages, tools=TOOLS, max_tokens=16000,
                                           on_text=on)
                finally:
                    md.finish()
                self.speed(meter.stats(r.usage.output or None))
                steps += 1
                spent += r.cost_usd
                self.cost += r.cost_usd
                m = {"role": "assistant", "content": r.text, "tool_calls": r.tool_calls}
                if sp.provider == "anthropic" and r.raw.get("content"):
                    m["provider_content"] = r.raw["content"]
                self.messages.append(m)
                self.say(r.text, streamed=True)
                if not r.tool_calls:
                    break
                for c in r.tool_calls:
                    a = c.arguments
                    self.tool(c.name, a.get("command") or a.get("path") or a.get("pattern") or "")
                    out, err = self.tools.call(c.name, a)
                    self.result(out, err)
                    self.messages.append({"role": "tool", "tool_call_id": c.id, "content": out, "is_error": err})
            else:
                print(f"{YEL}  {MAX_STEPS} steps; say 'continue' to go on{RST}")
        except KeyboardInterrupt:
            self._close_open_calls("interrupted by the user")
            print(f"\n{YEL}stopped{RST}")
        except providers.ProviderError as e:
            self._close_open_calls("API error")
            print(f"{RED}  API error: {short(e, 400)}{RST}")
        self.footer(spent, steps, time.time() - t0)

    def _close_open_calls(self, why):
        for i in range(len(self.messages) - 1, -1, -1):
            m = self.messages[i]
            if m["role"] == "assistant":
                done = {x.get("tool_call_id") for x in self.messages[i + 1:] if x["role"] == "tool"}
                for c in m.get("tool_calls") or []:
                    if c.id not in done:
                        self.messages.append({"role": "tool", "tool_call_id": c.id, "content": f"({why})", "is_error": True})
                return

    def compact(self, force=False):
        size = len(json.dumps(self.messages, default=str))
        if (size <= CONTEXT_CHARS and not force) or len(self.messages) < 4:
            return
        mem = self.wait_memory(90)
        keep, acc, cut = (CONTEXT_CHARS // 3) if not force else 20000, 0, len(self.messages)
        for i in range(len(self.messages) - 1, 0, -1):
            acc += len(json.dumps(self.messages[i], default=str))
            if acc > keep:
                break
            if self.messages[i].get("human"):
                cut = i
        if cut >= len(self.messages):
            cut = max((i for i, m in enumerate(self.messages) if m.get("human")), default=0)
        if cut == 0:
            return
        note = mem or "(memory model off: older turns were dropped without a summary)"
        self.messages = [{"role": "user", "human": True, "content": "[Earlier turns of this session were compacted. "
                          "Session memory:]\n" + note},
                         {"role": "assistant", "content": "Understood; continuing."}] + self.messages[cut:]
        print(f"{DIM}  context compacted: {size // 1000}k -> {len(json.dumps(self.messages, default=str)) // 1000}k "
              f"chars ({'with' if mem else 'without'} session memory){RST}")

    def _cli_prompt(self, msg, first):
        if not first:
            return msg
        mem = f"\n\n[Session memory from earlier in this session]\n{self.memory_text}" if self.memory_text else ""
        return msg + mem

    def claude_turn(self, msg, sp, relay=False):
        """Claude Code cannot ask for approval in -p mode: a tool that needs it is refused and reported
        in `permission_denials`. We ask the user here instead and, on yes, resume the same session with
        exactly that permission (--allowedTools); 'always' keeps it for the rest of the session."""
        perm = {"ask": "default", "auto-edit": "acceptEdits", "yolo": "bypassPermissions"}[self.mode]
        cmd = ["claude", "-p", self._cli_prompt(msg, not self.cli_sid), "--model", sp.model or "opus",
               "--permission-mode", perm, "--output-format", "stream-json", "--verbose", "--include-partial-messages"]
        allowed = sorted(getattr(self, "cli_always", set()))
        if allowed:
            cmd += ["--allowedTools", *allowed]
        if self.cli_sid:
            cmd += ["--resume", self.cli_sid]
        t0, cost, steps, denials = time.time(), 0.0, 0, []
        cur = {"md": None, "meter": None, "out": None, "streamed": set(), "id": None}
        p = subprocess.Popen(cmd, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            for line in p.stdout:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("session_id"):
                    self.cli_sid = ev["session_id"]
                t = ev.get("type")
                if t == "stream_event":
                    e = ev.get("event") or {}
                    et = e.get("type")
                    if et == "message_start":
                        cur["id"] = (e.get("message") or {}).get("id")
                        cur["md"], cur["meter"], cur["on"] = None, ui.Meter(), None
                    elif et == "content_block_delta":
                        d = e.get("delta") or {}
                        if d.get("type") in ("text_delta", "thinking_delta"):
                            if cur["md"] is None:
                                cur["md"], _m, cur["on"] = self.stream_start()
                                _m.t0 = cur["meter"].t0 if cur["meter"] else _m.t0
                                cur["meter"] = _m
                                cur["streamed"].add(cur["id"])
                            cur["on"]("text" if d["type"] == "text_delta" else "reasoning",
                                      d.get("text") or d.get("thinking") or "")
                    elif et == "message_delta":
                        cur["out"] = ((e.get("usage") or {}).get("output_tokens"))
                    elif et == "message_stop" and cur["md"] is not None:
                        cur["md"].finish()
                        self.speed(cur["meter"].stats(cur["out"]))
                        cur["md"] = None
                elif t == "assistant":
                    mid = (ev.get("message") or {}).get("id")
                    for c in ev.get("message", {}).get("content", []):
                        if c.get("type") == "text":
                            self.say(c.get("text", ""), streamed=mid in cur["streamed"])
                        elif c.get("type") == "tool_use":
                            i = c.get("input", {})
                            self.tool(c.get("name"), i.get("command") or i.get("file_path") or i.get("pattern")
                                      or i.get("description") or i)
                elif t == "user":
                    for c in ev.get("message", {}).get("content", []):
                        if isinstance(c, dict) and c.get("type") == "tool_result":
                            body = c.get("content")
                            if isinstance(body, list):
                                body = " ".join(x.get("text", "") for x in body if isinstance(x, dict))
                            self.result(body, c.get("is_error"))
                elif t == "result":
                    cost, steps = float(ev.get("total_cost_usd") or 0.0), ev.get("num_turns", 0)
                    denials = [d for d in ev.get("permission_denials") or [] if isinstance(d, dict)]
            p.wait()
        except KeyboardInterrupt:
            os.killpg(p.pid, signal.SIGINT)
            p.wait()
            print(f"\n{YEL}stopped{RST}")
        if p.returncode not in (0, None, -2):
            err = p.stderr.read()
            if err.strip():
                print(f"{RED}  claude: {short(err, 300)}{RST}")
        self.cost += cost
        self.footer(cost, steps, time.time() - t0)
        if denials and not self.a.print and self.cli_sid and not relay:
            note = self._approve_denials(denials)
            if note:
                self.claude_turn(note, sp, relay=True)

    def _approve_denials(self, denials):
        """Claude Code was refused tool calls. Ask the user about each; an approved call is executed
        HERE, exactly as shown (its output goes back to the agent), so nothing broader than what the
        user saw is ever allowed. 'always' also allows that tool for the rest of the session."""
        self.cli_always = getattr(self, "cli_always", set())
        done, seen = [], set()
        for d in denials:
            key = (d.get("tool_name"), json.dumps(d.get("tool_input") or {}, sort_keys=True))
            if key in seen:      # the agent retried the same refused call: ask once
                continue
            seen.add(key)
            name, inp = d.get("tool_name", "?"), d.get("tool_input") or {}
            print(f"  {YEL}Claude Code needs approval for {name} (mode {self.mode}){RST}")
            if name == "Bash":
                a = approve_tty("shell", "run", inp.get("command", ""))
                if a in ("yes", "always"):
                    if a == "always":
                        self.cli_always.add("Bash")
                    self.tools.always.add("shell")      # already approved: do not ask twice
                    out, err = self.tools.call("run_shell", {"command": inp.get("command", "")})
                    self.tools.always.discard("shell") if a == "yes" else None
                    self.tool("Bash (approved)", inp.get("command", ""))
                    self.result(out, err)
                    done.append(f"The user approved and ran your command `{inp.get('command', '')}`. Output:\n{out}")
                else:
                    done.append(f"The user declined `{inp.get('command', '')}`.")
            elif name in ("Edit", "MultiEdit", "Write"):
                path = inp.get("file_path", "")
                self.tools.always.discard("edit")
                if name == "Write":
                    out, err = self.tools.call("write_file", {"path": path, "content": inp.get("content", "")})
                elif name == "Edit":
                    out, err = self.tools.call("edit_file", {"path": path, "old": inp.get("old_string", ""),
                                                             "new": inp.get("new_string", ""),
                                                             "replace_all": bool(inp.get("replace_all"))})
                else:
                    out, err = "error: MultiEdit approval not supported; use /mode auto-edit", True
                self.result(out, err)        # write/edit_file showed the diff and asked
                done.append(f"{name} of {path}: " + ("applied by the user's harness after approval: " + out
                                                      if not err else "not applied: " + out))
            else:
                a = approve_tty("shell", name, f"{name} {short(inp, 300)}")
                if a == "always":
                    self.cli_always.add(name)
                done.append(f"{name}: " + ("allowed from now on; retry it." if a == "always" else "the user declined."))
        return ("[Approval results from the user's harness]\n" + "\n\n".join(done)) if done else None

    def codex_turn(self, msg, sp):
        # sandbox via config: `codex exec resume` takes no -s flag, but both take -c
        mode = {"ask": ["-c", 'sandbox_mode="read-only"'], "auto-edit": ["-c", 'sandbox_mode="workspace-write"'],
                "yolo": ["--dangerously-bypass-approvals-and-sandbox"]}[self.mode]
        base = ["codex", "exec"] + (["resume", self.cli_sid] if self.cli_sid else [])
        cmd = base + ["--json", "--skip-git-repo-check"] + mode + (["-m", sp.model] if sp.model else []) + ["-"]
        if not self.cli_sid:
            cmd[2:2] = ["-C", str(self.root)]
        t0, steps, usage = time.time(), 0, {}
        p = subprocess.Popen(cmd, cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             stdin=subprocess.PIPE, start_new_session=True)
        p.stdin.write(self._cli_prompt(msg, not self.cli_sid))
        p.stdin.close()
        try:
            for line in p.stdout:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                t = ev.get("type")
                it = ev.get("item") or {}
                if t == "thread.started" and ev.get("thread_id"):
                    self.cli_sid = ev["thread_id"]
                elif t == "item.started" and it.get("type") == "command_execution":
                    self.tool("shell", it.get("command", ""))
                elif t == "item.completed":
                    k = it.get("type")
                    if k == "agent_message":
                        self.say(it.get("text", ""))
                    elif k == "command_execution":
                        self.result(it.get("aggregated_output", "") + f"\n[exit {it.get('exit_code')}]",
                                    it.get("exit_code") not in (0, None))
                        steps += 1
                    elif k == "file_change":
                        for ch in it.get("changes") or []:
                            self.tool("edit", f"{ch.get('kind', '')} {ch.get('path', '')}")
                    elif k in ("mcp_tool_call", "web_search"):
                        self.tool(k, it.get("query") or it.get("tool") or "")
                elif t == "turn.completed":
                    usage = ev.get("usage") or {}
                elif t in ("turn.failed", "error"):
                    print(f"{RED}  codex: {short((ev.get('error') or {}).get('message') or ev.get('message') or ev, 300)}{RST}")
            p.wait()
        except KeyboardInterrupt:
            os.killpg(p.pid, signal.SIGINT)
            p.wait()
            print(f"\n{YEL}stopped{RST}")
        if usage:
            out_t = int(usage.get("output_tokens") or 0) + int(usage.get("reasoning_output_tokens") or 0)
            secs = time.time() - t0
            st = {"tokens": out_t, "tps": out_t / secs if secs > 0.05 else None, "ttft": None, "secs": secs,
                  "estimated": False}
            self.last_speed = st
            print(f"  {ui.YELLOW}⚡ ~{st['tps'] or 0:.0f} tok/s{ui.RST}{ui.GREY} over the whole turn (Codex reports no "
                  f"per-token timing) · in {usage.get('input_tokens', 0)} (cached {usage.get('cached_input_tokens', 0)})"
                  f" · out {out_t} · {secs:.0f} s · your Codex plan{ui.RST}")
        elif p.returncode not in (0, None, -2):
            print(f"{RED}  codex exited {p.returncode}: {short(p.stderr.read(), 300)}{RST}")

    # -- memory
    def feed_memory(self):
        if not (self.mem_on and self.mem_spec):
            self._events = []
            return
        with self._mlock:
            ev, self._events = self._events, []
            self._pending = getattr(self, "_pending", []) + ev
            if self._mthread and self._mthread.is_alive():
                return
            self._mthread = threading.Thread(target=self._mem_work, daemon=True)
            self._mthread.start()

    def _mem_work(self):
        while True:
            with self._mlock:
                ev, self._pending = getattr(self, "_pending", []), []
            if not ev:
                return
            try:
                user = f"OLD MEMORY:\n{self.memory_text or '(empty)'}\n\nNEW EVENTS:\n" + "\n".join(ev)[-24000:]
                kw = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}} if is_local(self.mem_spec) else {}
                call = lambda: providers.complete(self.mem_spec, MEMORY_SYSTEM, [{"role": "user", "content": user}],  # noqa: E731
                                                  max_tokens=1200, temperature=0.2, **kw)
                if is_local(self.mem_spec):
                    with gpu_lock():
                        r = call()
                else:
                    r = call()
                txt = re.sub(r"<think>.*?</think>", "", r.text or "", flags=re.S).strip()
                bad = ungrounded_numbers(txt, [self.memory_text, *ev]) if txt else ["(empty)"]
                if bad:
                    self.mem_rejected += 1
                    self.mem_err = f"update rejected: numbers not in the session ({', '.join(bad[:6])})"
                    log = "\n".join(f"- {short(e, 240)}" for e in ev[-12:])
                    txt = (self.memory_text.split("\n## Recent events")[0].rstrip() + "\n\n" if self.memory_text else "") \
                        + "## Recent events (unsummarized)\n" + log
                else:
                    self.mem_err = None
                self.memory_text = txt
                (self.dir / "memory.md").write_text(txt + "\n")
                self.mem_cost += r.cost_usd
                self.mem_updates += 1
                self.cost += r.cost_usd
            except Exception as e:  # noqa: BLE001
                self.mem_err = short(providers.redact(e), 200)

    def wait_memory(self, timeout=60):
        if self._mthread and self._mthread.is_alive():
            self._mthread.join(timeout)
        return self.memory_text

    # -- commands
    def set_model(self, spec):
        old = providers.parse(self.main) if self.main else None
        new = providers.parse(spec)
        if old and (old.kind != new.kind or old.provider != new.provider) and (self.messages or self.cli_sid):
            # a different agent: it gets the session memory instead of the raw history
            self.messages = ([{"role": "user", "human": True, "content": "[Session so far, from the session memory:]\n"
                               + self.memory_text}, {"role": "assistant", "content": "Understood."}]
                             if self.memory_text and new.kind == "api" else [])
            self.cli_sid = None
        self.main = spec
        save_prefs(main=spec)

    def memory_status(self):
        if not self.mem_on:
            return f"{DIM}○ off{RST}"
        shared = _tchat.base_url(self.mem_spec) and _tchat.base_url(self.mem_spec) == _tchat.base_url(self.main)
        busy = self._mthread is not None and self._mthread.is_alive()
        return (f"{GRN}● on{RST} · {B}{_tchat.model_label(self.mem_spec)}{RST}"
                + (f"{DIM} · same server as the main model{RST}" if shared else "")
                + f"{DIM} · {self.mem_updates} updates · {self.mem_rejected} rejected"
                + (" · updating now…" if busy else "") + RST
                + (f"\n  {RED}{self.mem_err}{RST}" if self.mem_err else ""))

    def memory_menu(self):
        """/memory without arguments: what memory is, its state, and the actions that make sense now."""
        print(f"  {B}Memory{RST} {DIM}· a second model keeps a short summary of this session in the background\n"
              f"  (task, decisions, done, next); used when the chat gets long, on /model switches and with -c.{RST}")
        print(f"  {self.memory_status()}")
        if self.mem_on:
            items = {"Change the memory model…": "change", "Turn memory off": "off", "Show the memory": "show"}
        else:
            items = {"Turn memory on: choose a local model…": "on", "Show the last saved memory": "show"}
        c = ui.choose("Memory", list(items))
        return items.get(c) if c else None

    def memory_cmd(self, arg):
        arg = (arg or "").strip().lower()
        if not arg:
            arg = self.memory_menu()
            if not arg:
                return
        if arg == "off":
            self.mem_on = False
        elif arg in ("on", "change", "local", "model"):
            # memory runs on a local model; "/memory model" still allows an API model
            spec = (pick_model(self.dir, "memory", allow_cli=False, main_spec=self.main) if arg == "model"
                    else _tchat.pick_local(self.dir, "memory", self.main))
            if not spec:
                print(f"  {DIM}memory unchanged{RST}")
                return
            self.mem_spec, self.mem_on = spec, True
        elif arg == "show":
            print(f"  {self.memory_status()}")
            text = self.wait_memory(5)
            if text:
                md = ui.Markdown()
                md.feed(text + "\n")
                md.finish()
            else:
                print(f"  {DIM}(empty: nothing remembered yet){RST}")
            return
        else:
            print(f"  {RED}unknown: /memory {arg}{RST}  {DIM}use /memory (menu), on, off or show{RST}")
            return
        save_prefs(memory=self.mem_spec, memory_on=self.mem_on)
        print(f"  memory {self.memory_status()}")

    def undo(self):
        if not self.tools.undo:
            print("  nothing to undo (only edits made by the API-model tools can be undone here; use /diff + git "
                  "for Claude Code / Codex edits)")
            return
        q, old = self.tools.undo.pop()
        if old is None:
            q.unlink(missing_ok=True)
            print(f"  removed {self.tools.rel(q)}")
        else:
            q.write_text(old)
            print(f"  restored {self.tools.rel(q)}")
        self.event(f"USER undid the last edit of {self.tools.rel(q)}")
        if self.messages:
            self.messages.append({"role": "user", "human": True, "content": f"[The user undid your last edit of "
                                  f"{self.tools.rel(q)}; it is back to its previous content.]"})
            self.messages.append({"role": "assistant", "content": "Noted."})


HELP = f"""{B}commands{RST}  /model [SPEC]  /provider  /mode [ask|auto-edit|yolo]  /memory [on|off|show]
          /undo  /diff  /compact  /clear  /cost  /status  /help  /quit     Ctrl-C stops the agent's turn"""


def main(argv=None):
    ap = argparse.ArgumentParser(prog="asmcode", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-p", "--print", metavar="PROMPT", help="one shot: run this prompt, print, exit")
    ap.add_argument("-c", "--continue", dest="cont", action="store_true", help="continue the last session here")
    ap.add_argument("--resume", metavar="ID", help="continue a session by id")
    ap.add_argument("--model", help="main model spec")
    ap.add_argument("--mode", choices=("ask", "auto-edit", "yolo"))
    ap.add_argument("--memory", help="memory model spec (turns memory on)")
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("-C", "--cd", default=".", help="project root (default: the current directory)")
    a = ap.parse_args(argv)
    root = Path(a.cd).resolve()
    sid = a.resume or (Code.last_for(root) if a.cont else None)
    if a.cont and not sid:
        print(f"{DIM}no earlier session in {root}; starting a new one{RST}")
    s = Code(a, root, sid)
    if not s.main:
        print(f"{B}asmcode{RST}: choose the main model")
        s.main = pick_model(s.dir, "main", clis=CLIS)
        if not s.main:
            return 1
        save_prefs(main=s.main)
    try:
        providers.parse(s.main)
    except ValueError as e:
        print(e)
        return 2
    # a saved local model points at a verified llm.asm server (never a stale one from another session)
    s.main = _tchat.refresh_local(s.main, s.dir)
    if s.mem_on:
        s.mem_spec = _tchat.refresh_local(s.mem_spec, s.dir)
    if a.print:
        s.turn(a.print)
        s.wait_memory(60)
        return 0
    print(f"{B}asmcode{RST} · {root} · {_tchat.model_label(s.main)} · mode {s.mode} · memory "
          f"{_tchat.model_label(s.mem_spec) if s.mem_on else 'off'}"
          + (f" · resumed {s.id}" if sid else "")
          + f"\n{DIM}type / for commands · Esc or Ctrl+C stops the agent · Ctrl+C twice exits{RST}\n")
    prompt = ui.Prompt(SESSIONS.parent / "history", s.toolbar,
                       {"/model": lambda: [x for x in (s.main, prefs().get("main")) if x]})
    last_cc = 0.0
    try:
        while True:
            try:
                msg = prompt.ask()
            except EOFError:
                break
            if msg is None:                                   # Ctrl+C on an empty line
                if time.time() - last_cc < 2.0:
                    break
                last_cc = time.time()
                print(f"{DIM}  (Ctrl+C again to exit){RST}")
                continue
            msg = msg.strip()
            if not msg:
                continue
            cmd, _, arg = msg.partition(" ")
            cmd, arg = cmd.lower(), arg.strip()
            if cmd in ("/quit", "/exit", "/q"):
                break
            elif cmd == "/help":
                print(ui.help_text())
            elif cmd == "/model":
                spec = arg or pick_model(s.dir, "main", clis=CLIS)
                if spec:
                    try:
                        providers.parse(spec)
                        s.set_model(spec)
                        print(f"  main model: {spec}")
                    except ValueError as e:
                        print(f"  {RED}{e}{RST}")
                else:
                    print(f"  main model: {s.main}")
            elif cmd == "/provider":
                spec = provider_menu(CLIS)
                if spec:
                    s.set_model(spec)
                    print(f"  main model: {spec}")
            elif cmd == "/mode":
                if arg in ("ask", "auto-edit", "yolo"):
                    s.mode = s.tools.mode = arg
                    s.tools.always.clear()
                    save_prefs(mode=arg)
                print(f"  mode: {s.mode}")
            elif cmd == "/memory":
                s.memory_cmd(arg)
            elif cmd == "/undo":
                s.undo()
            elif cmd == "/diff":
                r = subprocess.run(["git", "diff", "--stat"], cwd=root, capture_output=True, text=True)
                print(r.stdout or r.stderr or "  (no changes)")
            elif cmd == "/compact":
                s.compact(force=True)
            elif cmd == "/clear":
                s.messages, s.cli_sid = [], None
                print("  conversation cleared (the session memory stays; /memory off to stop using it)")
            elif cmd == "/cost":
                print(f"  ${s.cost:.3f} this session" + (f" (memory ${s.mem_cost:.3f})" if s.mem_on else ""))
            elif cmd == "/status":
                print(f"  session {s.id}\n  root {root}\n  main {s.main}  mode {s.mode}  memory "
                      f"{_tchat.model_label(s.mem_spec) if s.mem_on else 'off'}\n  messages {len(s.messages)}  "
                      f"context {len(json.dumps(s.messages, default=str)) // 1000}k chars  ${s.cost:.3f}")
            elif cmd.startswith("/"):
                print(f"  unknown command {cmd}; /help")
            else:
                s.turn(msg)
    finally:
        s.save()
        s.wait_memory(60)
        _tchat.stop_local()
        print(f"{DIM}session {s.id} saved; continue with: asmcode -c{RST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
