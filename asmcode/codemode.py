"""Code mode: the agent writes one Python program instead of many tool calls.

Inside the program every agent tool is a function of the `asm` module (asm.read_file(path=...),
asm.grep(pattern=...), asm.web_fetch(url=...), asm.mcp__<server>__<tool>(...)), and
asm.llm(question, text) asks the helper model about a piece of text. Only what the program prints
comes back to the agent, so intermediate data (a large file, many MCP results) never fills its
context (Cloudflare "code mode", 2025). The same function makes long documents workable with a small
context window, the Recursive Language Model pattern (Zhang et al. 2025): the document stays in a
Python variable; the program splits it and calls asm.llm on the parts.

Tool calls made by the program go through the parent process (a socket pair), so the normal
permission and untrusted-content rules apply to each of them; the program itself runs under the
same approval as a shell command."""
import json
import os
import select
import socket
import subprocess
import sys
import tempfile
import time

BOOT = r'''
import json, os, socket, sys, types
_s = socket.socket(fileno=int(os.environ.pop("ASM_FD")))
_r = _s.makefile("r", encoding="utf-8")
asm = types.ModuleType("asm")

class ToolError(Exception):
    pass

def _req(**msg):
    _s.sendall((json.dumps(msg) + "\n").encode())
    rep = json.loads(_r.readline())
    if rep.get("error"):
        raise ToolError(rep["error"])
    return rep["result"]

def call(name, **args):
    """Call any agent tool by name; returns its text output (raises asm.ToolError on failure)."""
    return _req(op="call", name=name, args=args)

def llm(question, text=None, max_tokens=1200):
    """Ask the helper model `question` about `text` (keep text under ~40,000 characters)."""
    return _req(op="llm", question=str(question), text=None if text is None else str(text),
                max_tokens=int(max_tokens))

asm.ToolError, asm.call, asm.llm = ToolError, call, llm
for _n in json.loads(os.environ.pop("ASM_TOOLS")):
    setattr(asm, _n, (lambda n: lambda **a: call(n, **a))(_n))
sys.modules["asm"] = asm
_code = sys.stdin.read()
exec(compile(_code, "<run_code>", "exec"), {"__name__": "__main__", "asm": asm})
'''

NO_NEST = {"run_code", "task"}

TOOL = {"name": "run_code", "description": (
    "Run a Python 3 program in the project root (code mode). Every tool is a function in the preloaded "
    "`asm` module, called with keyword arguments: asm.read_file(path=...), asm.grep(pattern=...), "
    "asm.list_files(), asm.web_fetch(url=...), asm.mcp__<server>__<tool>(...), plus "
    "asm.llm(question, text) to ask a helper model about a piece of text (< ~40k chars). Only what the "
    "program prints is returned, so use it to: (1) chain many tool calls and print a short result, (2) work "
    "on files or data too large for your context, e.g. a long document: text = open(path).read(); split "
    "into chunks; asm.llm(question, chunk) for each; combine; print the answer. Tool errors raise "
    "asm.ToolError. timeout in seconds (default 300)."),
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "timeout": {"type": "integer"}},
                   "required": ["code"]}}


def run(code, tools, llm, env, timeout=300, wrap=None):
    """Run `code`; tool calls are executed by tools.call (permissions apply), llm(q, text, max_tokens)
    by the session. Returns the program's output with its exit status."""
    names = [t["name"] for t in tools.schemas() if t["name"] not in NO_NEST]
    parent, child = socket.socketpair()
    out = tempfile.TemporaryFile(mode="w+")
    e = dict(env, ASM_FD=str(child.fileno()), ASM_TOOLS=json.dumps(names), PYTHONUNBUFFERED="1")
    argv = [sys.executable, "-I", "-c", BOOT]
    p = subprocess.Popen(wrap(argv) if wrap else argv, cwd=tools.root, env=e, stdin=subprocess.PIPE,
                         stdout=out, stderr=subprocess.STDOUT, pass_fds=(child.fileno(),), text=True,
                         start_new_session=True)
    child.close()
    p.stdin.write(code)
    p.stdin.close()
    buf, t_end, calls, untrusted = b"", time.time() + max(1, min(1800, int(timeout or 300))), 0, []
    timed_out = False
    try:
        while True:
            if time.time() > t_end:
                timed_out = True
                break
            r, _, _ = select.select([parent], [], [], 0.2)
            if not r:
                if p.poll() is not None:
                    break
                continue
            chunk = parent.recv(65536)
            if not chunk:
                if p.poll() is not None:
                    break
                time.sleep(0.05)
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                try:
                    req = json.loads(line)
                    if req.get("op") == "call":
                        calls += 1
                        if req.get("name") in NO_NEST:
                            rep = {"error": f"{req['name']} cannot be called from run_code"}
                        else:
                            res, err = tools.call(req["name"], req.get("args") or {})
                            if tools.last_untrusted and not err:
                                untrusted.append(tools.last_untrusted)
                            rep = {"error": res} if err else {"result": res}
                    elif req.get("op") == "llm":
                        calls += 1
                        rep = {"result": llm(req["question"], req.get("text"), req.get("max_tokens", 1200))}
                    else:
                        rep = {"error": "unknown request"}
                except KeyboardInterrupt:
                    raise
                except Exception as ex:  # noqa: BLE001
                    rep = {"error": f"{type(ex).__name__}: {ex}"}
                parent.sendall((json.dumps(rep) + "\n").encode())
    except KeyboardInterrupt:
        os.killpg(p.pid, 9)
        raise
    finally:
        if p.poll() is None:
            os.killpg(p.pid, 9)
        p.wait()
        parent.close()
    out.seek(0)
    text = out.read()
    out.close()
    status = f"[timed out after {timeout} s]" if timed_out else f"[exit {p.returncode}; {calls} tool/llm calls]"
    return text, status, untrusted
