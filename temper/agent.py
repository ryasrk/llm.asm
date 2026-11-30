"""Provider-neutral tool-calling agent: turns any `providers.complete`-capable model spec into a
Temper proposer (`ApiProposer`, same `propose(ws, task) -> dict` contract as ClaudeProposer).

The model loop runs in the Temper process (it needs the network); every tool acts only on the
candidate worktree `ws`:

  read_file(path, start, end)   numbered lines of a file inside ws
  grep(pattern, path)           regex search inside ws (pure Python, no subprocess)
  edit_generator(old, new)      exact str_replace on scripts/gen_t2_ptx.py; `old` must occur once
  restore_generator()           back to the starting point (git checkout of the generator)
  run_unit_tests()              regenerate the PTX + scripts/test_ptx.py (bwrap, no network,
                                under the GPU lock: `flock -s`, or exclusive with GPU_SERIAL), compact PASS/FAIL summary
  run_bench(kernel, rounds)     the A/B timing command of the prompt (bwrap, no network, under
                                the exclusive `flock ~/LLM/.gpu.lock`), JSON summary
  write_notes(text)             TEMPER_NOTES.md
  finish(summary)               end the attempt

Paths are resolved and must stay inside ws (symlinks included). Subprocess tools run in bwrap:
read-only root, ws writable, private /tmp, no network, the run's secret dirs hidden.
Limits: the granted budget (USD, accumulated from each reply's cost), a max-turn limit, and
truncated tool outputs.
"""
import json
import os
import re
import subprocess
import time
from pathlib import Path

from . import config, providers
from .proposer import render

SYSTEM = """You are an autonomous kernel-optimization agent working through tools. You have no shell:
use the tools below instead of the shell commands the task mentions.
  - "Regenerate + unit test" -> run_unit_tests()
  - "A/B timing" -> run_bench(kernel, rounds)
  - "git checkout scripts/gen_t2_ptx.py" -> restore_generator()
  - "write TEMPER_NOTES.md" -> write_notes(text)
Edit the generator only with edit_generator(old, new): `old` must be an exact, unique excerpt of the
current file (read it first with read_file; include enough surrounding lines to be unique).
Work in small steps, check every edit with run_unit_tests() before timing it, and call finish()
when you have written the notes. Your budget and number of turns are limited: do not reread
large files needlessly."""

TOOLS = [
    {"name": "read_file", "description": "Read lines [start, end] (1-based, inclusive) of a file in the repository. "
     "Without start/end: the first 400 lines. Output lines are prefixed with their number.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                     "end": {"type": "integer"}}, "required": ["path"]}},
    {"name": "grep", "description": "Search files under `path` (default: the repository root) for a Python regular "
     "expression. Returns file:line: text, at most 200 matches.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                    "required": ["pattern"]}},
    {"name": "edit_generator", "description": "Replace the exact text `old` with `new` in scripts/gen_t2_ptx.py "
     "(the only editable file). `old` must occur exactly once.",
     "parameters": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                    "required": ["old", "new"]}},
    {"name": "restore_generator", "description": "Restore scripts/gen_t2_ptx.py to the attempt's starting point.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "run_unit_tests", "description": "Regenerate the PTX from scripts/gen_t2_ptx.py and run "
     "scripts/test_ptx.py on the GPU. Returns ALL PASS or the failing tests.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "run_bench", "description": "Interleaved A/B timing of `kernel` (your generator vs the current base) "
     "on the GPU; median_ratio > 1 means yours is faster. rounds: 2-16 (default 8).",
     "parameters": {"type": "object", "properties": {"kernel": {"type": "string"}, "rounds": {"type": "integer"}},
                    "required": ["kernel"]}},
    {"name": "write_notes", "description": "Write TEMPER_NOTES.md (the tag/hypothesis/change/measured/result lines).",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "finish", "description": "End the attempt (after write_notes).",
     "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}}},
]


class ToolError(Exception):
    pass


def truncate(text, limit):
    text = str(text)
    if len(text) <= limit:
        return text
    h = limit * 2 // 3
    return text[:h] + f"\n... [{len(text) - limit} characters truncated] ...\n" + text[-(limit - h):]


def clean_env():
    """The Temper environment minus anything secret-looking: tool subprocesses never see API keys."""
    env = {k: v for k, v in os.environ.items()
           if not re.search(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", k, re.I)}
    env["PATH"] = config.TOOL_PATH + os.pathsep + env.get("PATH", "/usr/bin:/bin")
    return env


class Workspace:
    """Tool implementations, confined to one candidate worktree."""

    def __init__(self, ws, task, secret_dirs=(), out_limit=None, runner=None):
        self.ws = Path(ws).resolve()
        self.task, self.secret = task, [Path(d) for d in secret_dirs]
        self.limit = out_limit or config.AGENT_TOOL_OUTPUT
        self.runner = runner or self._run  # tests replace the GPU commands
        self.finished = False
        self.start_text = (self.ws / config.GEN).read_text() if (self.ws / config.GEN).exists() else None

    # -- confinement
    def path(self, rel):
        if not isinstance(rel, str) or not rel or "\0" in rel:
            raise ToolError("invalid path")
        p = (self.ws / rel).resolve()
        if p != self.ws and self.ws not in p.parents:
            raise ToolError(f"path {rel!r} is outside the repository")
        if ".git" in p.relative_to(self.ws).parts:
            raise ToolError("the .git directory is not accessible")
        return p

    def box(self, net=False):
        lock = config.HOME / "LLM/.gpu.lock"
        lock.touch()
        cmd = ["bwrap", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
               "--bind", str(self.ws), str(self.ws), "--bind", str(lock), str(lock), "--die-with-parent",
               "--chdir", str(self.ws)]
        if not net:
            cmd.append("--unshare-net")
        for d in self.secret:
            cmd += ["--tmpfs", str(d)]
        return cmd

    def _run(self, script, timeout):
        r = subprocess.run(self.box() + ["bash", "-c", script], capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL, env=clean_env())
        return r.returncode, r.stdout, r.stderr

    # -- tools
    def read_file(self, path, start=None, end=None):
        p = self.path(path)
        if not p.is_file():
            raise ToolError(f"{path}: not a file")
        lines = p.read_text(errors="replace").splitlines()
        s = max(1, int(start or 1))
        e = min(len(lines), int(end) if end else s + 399)
        if s > len(lines):
            return f"{path}: {len(lines)} lines (start {s} is past the end)"
        body = "\n".join(f"{i:6d}  {lines[i - 1]}" for i in range(s, e + 1))
        return f"{path} lines {s}-{e} of {len(lines)}\n{body}"

    def grep(self, pattern, path="."):
        try:
            rx = re.compile(pattern)
        except re.error as e:
            raise ToolError(f"bad regex: {e}")
        root = self.path(path or ".")
        files = [root] if root.is_file() else sorted(
            f for f in root.rglob("*") if f.is_file() and ".git" not in f.relative_to(self.ws).parts)
        out = []
        for f in files:
            if f.stat().st_size > 2_000_000 or self.ws not in f.resolve().parents:
                continue
            try:
                text = f.read_text()
            except (UnicodeDecodeError, OSError):
                continue
            for i, ln in enumerate(text.splitlines(), 1):
                if rx.search(ln):
                    out.append(f"{f.relative_to(self.ws)}:{i}: {ln[:300]}")
                    if len(out) >= 200:
                        return "\n".join(out) + "\n... (stopped at 200 matches)"
        return "\n".join(out) or "(no matches)"

    def edit_generator(self, old, new):
        f = self.path(config.GEN)
        text = f.read_text()
        if not old:
            raise ToolError("`old` is empty")
        n = text.count(old)
        if n != 1:
            raise ToolError(f"`old` occurs {n} times in {config.GEN}; it must occur exactly once"
                            + (" (read the file again: it may differ from what you remember)" if n == 0 else
                               " (include more surrounding lines)"))
        f.write_text(text.replace(old, new, 1))
        return f"edited {config.GEN}: replaced {old.count(chr(10)) + 1} line(s) with {new.count(chr(10)) + 1}"

    def restore_generator(self):
        if self.start_text is None:
            raise ToolError("no starting point recorded")
        self.path(config.GEN).write_text(self.start_text)
        return f"{config.GEN} restored to the starting point"

    def run_unit_tests(self):
        lock = config.HOME / "LLM/.gpu.lock"
        script = (f"{config.PY} {config.GEN} > /tmp/k.inc || {{ echo 'GENERATOR FAILED'; exit 3; }}\n"
                  f"{config.FLOCK_SHARED} {lock} {config.PY} scripts/test_ptx.py shared/kernels.ptx /tmp/k.inc")
        rc, out, err = self.runner(script, 1800)
        lines = (out + "\n" + err).splitlines()
        fails = [ln.strip() for ln in lines if re.match(r"\s*FAIL\b", ln)]
        npass = sum(1 for ln in lines if re.match(r"\s*PASS\b", ln))
        if "ALL PASS" in out and rc == 0:
            return f"ALL PASS ({npass} checks)"
        if "GENERATOR FAILED" in out:
            return "GENERATOR FAILED:\n" + truncate(err, 3000)
        return (f"FAILED (exit {rc}): {npass} pass, {len(fails)} fail\n" + "\n".join(fails[:40])
                + "\n--- tail\n" + truncate("\n".join(lines[-30:]), 3000))

    def run_bench(self, kernel=None, rounds=8):
        kernel = kernel or self.task.get("target")
        if not re.fullmatch(r"\w{1,64}", str(kernel or "")):
            raise ToolError("invalid kernel name")
        rounds = max(2, min(16, int(rounds or 8)))
        base = str(self.task.get("base_ref") or "HEAD")
        if not re.fullmatch(r"[0-9a-fA-F]{7,64}|HEAD", base):
            raise ToolError("invalid base ref")
        lock = config.HOME / "LLM/.gpu.lock"
        script = (f"{config.PY} {config.GEN} > /tmp/k.inc || {{ echo 'GENERATOR FAILED'; exit 3; }}\n"
                  f"git show {base}:{config.GEN} > /tmp/base_gen.py && {config.PY} /tmp/base_gen.py > /tmp/base.inc"
                  f" || {{ echo 'BASE GENERATOR FAILED'; exit 4; }}\n"
                  f"flock {lock} {config.PY} {config.ROOT}/temper/probe.py bench --scripts scripts "
                  f"--base shared/kernels.ptx /tmp/base.inc --cand shared/kernels.ptx /tmp/k.inc "
                  f"--kernel {kernel} --rounds {rounds}")
        rc, out, err = self.runner(script, 1800)
        if "@@JSON@@" not in out:
            return f"bench failed (exit {rc}):\n" + truncate(out[-1500:] + "\n" + err[-2500:], 4000)
        b = json.loads(out.split("@@JSON@@", 1)[1])
        keep = ("kernel", "median_ratio", "win_frac", "base_med_us", "cand_med_us", "sets", "working_set_mb")
        s = {k: b[k] for k in keep if k in b}
        s["ratio_per_round"] = [round(x, 4) for x in b.get("ratio", [])]
        return json.dumps(s)

    def write_notes(self, text):
        self.path(config.NOTES).write_text(str(text)[:8000])
        return f"wrote {config.NOTES}"

    def finish(self, summary=""):
        self.finished = True
        return "finished"

    def call(self, name, args):
        fn = {t["name"]: getattr(self, t["name"]) for t in TOOLS}.get(name)
        if fn is None:
            return f"error: unknown tool {name!r}", True
        if not isinstance(args, dict) or "_unparsed" in args:
            return "error: arguments must be a JSON object", True
        try:
            return truncate(fn(**args), self.limit), False
        except ToolError as e:
            return f"error: {e}", True
        except TypeError as e:
            return f"error: bad arguments for {name}: {e}", True
        except subprocess.TimeoutExpired:
            return f"error: {name} timed out", True
        except Exception as e:  # noqa: BLE001 - reported to the model, the loop goes on
            return f"error: {name} failed: {type(e).__name__}: {str(e)[:500]}", True


class ApiProposer:
    """A model behind an HTTP API, driven by the tool loop above."""

    def __init__(self, spec, budget_usd=5.0, max_turns=None, secret_dirs=(), max_tokens=None, temperature=None,
                 effort=None, out_limit=None, runner=None, timeout=2400):
        self.sp = providers.parse(spec)
        if self.sp.kind != "api":
            raise ValueError(f"{self.sp} is not an API spec")
        self.spec, self.budget = str(self.sp), budget_usd
        self.max_turns = max_turns or config.AGENT_MAX_TURNS
        self.max_tokens = max_tokens or config.AGENT_MAX_TOKENS
        self.temperature, self.effort = temperature, effort or config.AGENT_EFFORT
        self.secret, self.out_limit, self.runner, self.timeout = list(secret_dirs), out_limit, runner, timeout

    def propose(self, ws, task):
        ws = Path(ws)
        prompt = render(task)
        cdir = ws.parent
        (cdir / "prompt.txt").write_text(SYSTEM + "\n\n" + prompt)
        budget = task.get("budget_usd") or self.budget
        tools = Workspace(ws, task, self.secret, self.out_limit, self.runner)
        messages = [{"role": "user", "content": prompt}]
        cost, usage, turns, stopped, err, fatal = 0.0, providers.Usage(), 0, None, None, False
        log = []
        t0 = time.time()
        nudged = False
        while True:
            if turns >= self.max_turns:
                stopped = "max_turns"
                break
            if budget and cost >= budget:
                stopped = "budget"
                break
            if time.time() - t0 > self.timeout:
                stopped = "timeout"
                break
            try:
                r = providers.complete(self.sp, SYSTEM, messages, tools=TOOLS, max_tokens=self.max_tokens,
                                       temperature=self.temperature,
                                       **({"effort": self.effort} if self.effort else {}))
            except providers.ProviderError as e:
                err, fatal = f"API error: {e}", e.fatal
                break
            turns += 1
            cost += r.cost_usd
            for k in ("input", "output", "cached", "cache_write"):
                setattr(usage, k, getattr(usage, k) + getattr(r.usage, k))
            msg = {"role": "assistant", "content": r.text, "tool_calls": r.tool_calls}
            if self.sp.provider == "anthropic" and r.raw.get("content"):
                msg["provider_content"] = r.raw["content"]
            messages.append(msg)
            log.append({"turn": turns, "text": r.text[:4000], "stop": r.stop_reason, "cost_usd": round(r.cost_usd, 5),
                        "usage": vars(r.usage), "calls": [{"name": c.name, "arguments": c.arguments} for c in r.tool_calls]})
            if not r.tool_calls:
                if nudged or r.stop_reason == "refusal":
                    stopped = "no_tool_calls"
                    break
                nudged = True
                messages.append({"role": "user", "content": "Continue with the tools. When you are done, call "
                                 "write_notes(...) and then finish()."})
                continue
            for c in r.tool_calls:
                out, is_err = tools.call(c.name, c.arguments)
                messages.append({"role": "tool", "tool_call_id": c.id, "content": out, "is_error": is_err})
                log.append({"turn": turns, "tool": c.name, "error": is_err, "output": out[:3000]})
            if tools.finished:
                stopped = "finish"
                break
        (cdir / "proposer.log").write_text(providers.redact("\n".join(json.dumps(x, default=str) for x in log)))
        notes_f = ws / config.NOTES
        notes = notes_f.read_text() if notes_f.exists() else ""
        out = {"notes": notes, "cost_usd": round(cost, 6), "provider": self.sp.provider, "model": self.sp.model,
               "spec": self.spec, "turns": turns, "stopped": stopped or "error",
               "usage": {"input": usage.input, "output": usage.output, "cached": usage.cached,
                         "cache_write": usage.cache_write},
               "priced": providers.price(self.sp) is not None}
        if err:
            out["error"], out["fatal"] = err, fatal
        return out
