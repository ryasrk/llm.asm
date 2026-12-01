"""Tests for asmcode's extensions: todo, skills, web parsing, the untrusted-content gate, project
memory + lessons (gates), MCP (a fake stdio server) and code mode. No model, no network.
python -m asmcode.test_ext"""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(detail)[:300]})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


FAKE_MCP = r'''
import json, sys
TOOLS = [{"name": "add", "description": "add two numbers", "inputSchema": {"type": "object",
          "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}, "annotations": {"readOnlyHint": True}},
         {"name": "post", "description": "post a message", "inputSchema": {"type": "object",
          "properties": {"text": {"type": "string"}}}},
         {"name": "boom", "description": "always fails", "inputSchema": {"type": "object"}}]
print("a log line on stdout that is not JSON", flush=True)
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    r = {"jsonrpc": "2.0", "id": m["id"]}
    if m["method"] == "initialize":
        r["result"] = {"protocolVersion": m["params"]["protocolVersion"], "capabilities": {"tools": {}},
                       "serverInfo": {"name": "fake", "version": "1"}}
    elif m["method"] == "tools/list":
        r["result"] = {"tools": TOOLS}
    elif m["method"] == "tools/call":
        n, a = m["params"]["name"], m["params"]["arguments"]
        if n == "add":
            r["result"] = {"content": [{"type": "text", "text": str(a["a"] + a["b"])}]}
        elif n == "post":
            r["result"] = {"content": [{"type": "text", "text": "posted: " + a["text"]}]}
        else:
            r["result"] = {"content": [{"type": "text", "text": "it broke"}], "isError": True}
    else:
        r["error"] = {"code": -32601, "message": "no"}
    print(json.dumps(r), flush=True)
'''


def main():
    tmp = Path(tempfile.mkdtemp())
    os.environ["ASMCODE_SESSIONS"] = str(tmp / "sessions")
    os.environ["ASMCODE_SETTINGS"] = str(tmp / "settings.json")
    os.environ["ASMCODE_PROJECTS"] = str(tmp / "projects")
    os.environ["HOME"] = str(tmp / "home")                 # no user skills / MCP config leak in
    from . import cli, codemode, ext, learn, mcp
    root = tmp / "proj"
    root.mkdir()
    (root / "notes.txt").write_text("alpha\nbeta\ngamma\n")
    asked = []
    answers = []

    def approve(kind, title, detail):
        asked.append((kind, title))
        return answers.pop(0) if answers else "no"

    # -- todo
    shown = []
    todo = ext.Todo(tmp / "todo.json", show=shown.append)
    t = cli.Tools(root, "ask", approve)
    ext.add_todo(t, todo)
    out, err = t.call("todo_write", {"items": [{"text": "read", "status": "done"}, {"text": "fix", "status": "doing"},
                                               "test"]})
    check("todo: saved and shown", not err and "1/3 done" in out and "◐ fix" in shown[-1], (out, shown))
    out, err = t.call("todo_write", {"items": [{"text": "a", "status": "in_progress"},
                                               {"text": "b", "status": "in_progress"}]})
    check("todo: only one in_progress", err)
    check("todo: kept for -c", ext.Todo(tmp / "todo.json").items[0]["text"] == "read")

    # -- skills
    sk = root / ".asmcode/skills/release"
    sk.mkdir(parents=True)
    (sk / "SKILL.md").write_text("---\nname: release\ndescription: how to cut a release\n---\n1. bump\n2. tag\n")
    (sk / "bump.sh").write_text("echo bump\n")
    found = ext.find_skills(root)
    check("skills: found with description", found.get("release", {}).get("description") == "how to cut a release")
    check("skills: listed for the system prompt", "release: how to cut a release" in ext.skills_prompt(found))
    ext.add_skills(t, root)
    out, err = t.call("load_skill", {"name": "release"})
    check("skills: load_skill returns body and files", not err and "2. tag" in out and "bump.sh" in out, out)
    out, err = t.call("load_skill", {"name": "nope"})
    check("skills: unknown skill is an error", err and "release" in out)

    # -- web parsing
    p = ext._Text()
    p.feed("<html><head><title>T</title><script>x=1</script></head><body><nav>menu</nav><h1>Head</h1>"
           "<p>Para <a href='https://a.example/x'>link</a></p><ul><li>one</li></ul></body></html>")
    txt = p.text()
    check("web: html to text", "# Head" in txt and "link (https://a.example/x)" in txt and "- one" in txt
          and "x=1" not in txt and "menu" not in txt and p.title == "T", txt)
    brave = {"web": {"results": [{"title": "A &amp; B", "url": "https://a", "description": "<b>x</b> y"}]}}
    check("web: brave results", ext.parse_results("brave", brave, 5) == [("A & B", "https://a", "x y")])
    check("web: tavily results", ext.parse_results("tavily", {"results": [{"title": "t", "url": "u", "content": "c"}]},
                                                   5) == [("t", "u", "c")])

    # -- untrusted-content gate
    y = cli.Tools(root, "yolo", approve, interactive=False)
    out, err = y.call("write_file", {"path": "a.txt", "content": "x"})
    check("gate: yolo writes when nothing is untrusted", not err and (root / "a.txt").exists())
    y.taint = ["web_fetch https://evil.example"]
    out, err = y.call("write_file", {"path": "b.txt", "content": "x"})
    check("gate: non-interactive side effect blocked while tainted", err and "untrusted" in out
          and not (root / "b.txt").exists(), out)
    out, err = y.call("read_file", {"path": "notes.txt"})
    check("gate: reads still allowed while tainted", not err)
    yi = cli.Tools(root, "yolo", approve, interactive=True)
    yi.taint = ["mcp x"]
    answers[:] = ["no"]
    n = len(asked)
    out, err = yi.call("run_shell", {"command": "touch c.txt"})
    check("gate: yolo asks while tainted; no = not run", err and len(asked) == n + 1 and not (root / "c.txt").exists()
          and "untrusted" in asked[-1][1])
    answers[:] = ["always"]
    yi.call("run_shell", {"command": "true"})
    answers[:] = ["no"]
    out, err = yi.call("run_shell", {"command": "true"})
    check("gate: 'always' is not remembered while tainted", err)

    # -- project memory + lessons
    pr = learn.Project(root)
    events = ["USER: tests fail", "TOOL run_shell: .venv/bin/python -m pytest -q", "RESULT: 2 passed in 0.01s / [exit 0]",
              "USER: always use tabs in Makefiles"]
    replies = [json.dumps({"memory": "## Project\nA cart.\n## How to build, test and run\n.venv/bin/python -m pytest -q"
                                     "\n## Conventions and preferences\ntabs\n## Work in progress\nnone yet",
                           "lessons": [{"lesson": "Run tests with .venv/bin/python -m pytest -q",
                                        "evidence": ".venv/bin/python -m pytest -q"},
                                       {"lesson": "The suite has 40 tests", "evidence": "2 passed"},
                                       {"lesson": "Use Docker for tests", "evidence": "docker compose up"}]})]
    rep = pr.consolidate(lambda s, u: "<think>hm</think>```json\n" + replies[0] + "\n```", "", events)
    check("learn: memory saved", rep["memory"] == "updated" and "pytest" in pr.memory, rep)
    check("learn: grounded lesson added", rep["added"] == ["Run tests with .venv/bin/python -m pytest -q"], rep)
    whys = {r["lesson"]: r["why"] for r in rep["rejected"]}
    check("learn: invented number rejected", "numbers" in whys.get("The suite has 40 tests", ""), whys)
    check("learn: evidence not in the log rejected", "evidence" in whys.get("Use Docker for tests", ""), whys)
    rep = pr.consolidate(lambda s, u: json.dumps({"memory": "## Project\nA cart with 99 modules.",
                                                  "lessons": [{"lesson": "run tests with .venv/bin/python -m pytest -q!",
                                                               "evidence": "2 passed in 0.01s"}]}), "", events)
    check("learn: memory with invented numbers rejected, old kept", rep["memory"].startswith("rejected")
          and "pytest" in pr.memory and "99" not in pr.memory, rep)
    check("learn: a repeated lesson confirms instead of duplicating", rep["confirmed"] and len(pr.lessons) == 1
          and pr.lessons[0]["seen"] == 2, pr.lessons)
    check("learn: prompt carries memory and lessons", "Project memory" in pr.prompt() and "pytest" in pr.prompt())
    pr.remove_lesson(1)
    check("learn: lesson removed", pr.lessons == [])
    check("learn: parse_json finds the object", learn.parse_json('x {"a": "}{", "b": [1]} y') == {"a": "}{", "b": [1]})

    # -- MCP (fake stdio server, project config)
    (tmp / "fake_mcp.py").write_text(FAKE_MCP)
    (root / ".mcp.json").write_text(json.dumps({"mcpServers": {
        "fake": {"command": sys.executable, "args": [str(tmp / "fake_mcp.py")]},
        "remote": {"type": "http", "url": "https://x.example/mcp"}}}))
    m = cli.Tools(root, "ask", approve)
    approved = set()
    mgr = mcp.Manager(root, tmp, dict(os.environ), approved, None)
    mgr.start_all(m)
    check("mcp: unapproved project server not started non-interactively", "fake" not in mgr.servers
          and any(n == "fake" for n, _ in mgr.skipped))
    mgr = mcp.Manager(root, tmp, dict(os.environ), approved, lambda n, c: True)
    mgr.start_all(m)
    check("mcp: approved server started, tools registered", "mcp__fake__add" in {s["name"] for s in m.schemas()}
          and len(approved) == 1, mgr.skipped)
    check("mcp: http server skipped with a reason", any(n == "remote" and "http" in w for n, w in mgr.skipped))
    n = len(asked)
    out, err = m.call("mcp__fake__add", {"a": 2, "b": 3})
    check("mcp: read-only tool runs without asking, result untrusted", out == "5" and len(asked) == n
          and m.last_untrusted, (out, m.last_untrusted))
    answers[:] = ["no"]
    out, err = m.call("mcp__fake__post", {"text": "hi"})
    check("mcp: other tools are asked; no = not run", err and len(asked) == n + 1)
    answers[:] = ["yes"]
    out, err = m.call("mcp__fake__post", {"text": "hi"})
    check("mcp: approved call runs", out == "posted: hi", out)
    answers[:] = ["yes"]
    out, err = m.call("mcp__fake__boom", {})
    check("mcp: isError becomes a tool error", err and "it broke" in out, out)
    mgr2 = mcp.Manager(root, tmp, dict(os.environ), approved, None)
    t2 = cli.Tools(root, "ask", approve)
    mgr2.start_all(t2)
    check("mcp: approval remembered for the same command", "fake" in mgr2.servers)
    mgr.stop_all()
    mgr2.stop_all()

    # -- code mode
    c = cli.Tools(root, "yolo", approve)
    ext.add_todo(c, todo)
    asked_llm = []

    def llm(q, text, mt):
        asked_llm.append((q, len(text or "")))
        return f"answer({q})"
    prog = textwrap.dedent("""
        import asm
        lines = asm.read_file(path="notes.txt").splitlines()
        print(len(lines), "lines")
        print(asm.llm("first word?", open("notes.txt").read()))
        try:
            asm.read_file(path="missing.txt")
        except asm.ToolError as e:
            print("tool error:", "no such file" in str(e))
        try:
            asm.call("run_code", code="print(1)")
        except asm.ToolError as e:
            print("nested:", "cannot" in str(e))
    """)
    out, status, untrusted = codemode.run(prog, c, llm, dict(os.environ))
    check("code mode: tools as functions", "3 lines" in out, out)
    check("code mode: asm.llm reaches the session", "answer(first word?)" in out and asked_llm[0][1] > 10, out)
    check("code mode: tool errors raise asm.ToolError", "tool error: True" in out, out)
    check("code mode: run_code cannot nest", "nested: True" in out, out)
    check("code mode: status counts calls", "exit 0" in status and "4 tool/llm calls" in status, status)
    out, status, _ = codemode.run("import time\ntime.sleep(10)", c, llm, dict(os.environ), timeout=1)
    check("code mode: timeout", "timed out" in status, status)
    out, status, _ = codemode.run("raise SystemExit(3)", c, llm, dict(os.environ))
    check("code mode: exit status", "exit 3" in status, status)

    # -- checkpoints
    import subprocess
    from . import checkpoint
    cr = tmp / "cproj"
    (cr / "src").mkdir(parents=True)
    (cr / "src/a.py").write_text("A1\n")
    (cr / "keep.txt").write_text("K\n")
    (cr / ".gitignore").write_text("secret.env\n")
    (cr / "secret.env").write_text("S1\n")
    subprocess.run(["git", "init", "-q"], cwd=cr)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "own"],
                   cwd=cr)
    own_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cr, capture_output=True, text=True).stdout
    cp = checkpoint.Checkpoints(cr, tmp / "cp.git")
    s1 = cp.snapshot("before: turn 1")
    check("checkpoint: snapshot taken", bool(s1) and not cp.disabled, cp.disabled)
    (cr / "src/a.py").write_text("A2\n")
    (cr / "keep.txt").unlink()
    (cr / "src/new/deep").mkdir(parents=True)
    (cr / "src/new/deep/b.py").write_text("B\n")
    (cr / "secret.env").write_text("S2\n")
    (cr / "node_modules").mkdir()
    (cr / "node_modules/x.js").write_text("x")
    ch = dict((p_, st) for st, p_ in cp.changed_since(s1))
    check("checkpoint: changes listed", ch.get("src/a.py") == "M" and ch.get("keep.txt") == "D"
          and ch.get("src/new/deep/b.py") == "A" and "secret.env" not in ch, ch)
    backup, _ = cp.restore(s1)
    check("checkpoint: modified file restored", (cr / "src/a.py").read_text() == "A1\n")
    check("checkpoint: deleted file restored", (cr / "keep.txt").read_text() == "K\n")
    check("checkpoint: created file and empty dirs removed", not (cr / "src/new").exists())
    check("checkpoint: ignored files untouched", (cr / "secret.env").read_text() == "S2\n"
          and (cr / "node_modules/x.js").exists())
    check("checkpoint: the project's own git is untouched", own_head == subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=cr, capture_output=True, text=True).stdout and not subprocess.run(
        ["git", "status", "--porcelain", "src"], cwd=cr, capture_output=True, text=True).stdout.strip() == "?? src/new/")
    cp.restore(backup)
    check("checkpoint: a rewind can be undone", (cr / "src/a.py").read_text() == "A2\n"
          and (cr / "src/new/deep/b.py").exists() and not (cr / "keep.txt").exists())

    # -- OS sandbox
    from . import sandbox
    ok, why = sandbox.available()
    if not ok:
        print(f"  SKIP sandbox tests: {why}")
    else:
        home = Path(os.environ["HOME"])
        (home / ".ssh").mkdir(parents=True, exist_ok=True)
        (home / ".ssh/id_ed25519").write_text("SECRET-KEY")
        (home / ".netrc").write_text("machine x password SECRET")
        sb = cli.Tools(root, "yolo", approve, interactive=False)
        sb.sandbox = sandbox.private_tmp(tmp / "sess")
        out, err = sb.call("run_shell", {"command": "echo hi > inside.txt && cat inside.txt"})
        check("sandbox: the project root is writable", "hi" in out and (root / "inside.txt").exists(), out)
        outside = Path(f"/var/tmp/asmcode-sbx-{os.getpid()}")      # a real path outside the project and /tmp
        out, err = sb.call("run_shell", {"command": f"touch {outside}"})
        check("sandbox: writes outside the project fail, with a hint", not outside.exists()
              and "Read-only" in out and "unsandboxed" in out, out)
        out, err = sb.call("run_shell", {"command": "echo t > /tmp/x && cat /tmp/x && ls /tmp"})
        check("sandbox: private /tmp", "t" in out and (sb.sandbox / "x").exists(), out)
        out, err = sb.call("run_shell", {"command": f"cat {home}/.ssh/id_ed25519 {home}/.netrc; ls -a {home}/.ssh"})
        check("sandbox: credentials are hidden", "SECRET" not in out, out)
        net = ("python3 -c \"import socket; s=socket.socket(); s.settimeout(5); "
               "print('connected' if s.connect_ex(('1.1.1.1', 53)) == 0 else 'no-net')\"")
        out, err = sb.call("run_shell", {"command": net})
        check("sandbox: no network by default", "no-net" in out, out)
        out, err = sb.call("run_shell", {"command": net, "network": True})
        check("sandbox: network when asked (yolo)", "connected" in out or "no-net" in out, out)
        if Path("/run/WSL").exists():
            out, err = sb.call("run_shell", {"command": "/mnt/c/Windows/System32/cmd.exe /c echo ESCAPED; echo rc=$?"})
            check("sandbox: WSL Windows interop is cut", "ESCAPED" not in out, out)
        out, err = sb.call("run_shell", {"command": "true", "unsandboxed": True})
        check("sandbox: leaving it is refused non-interactively, even in yolo", err and "sandbox" in out, out)
        si = cli.Tools(root, "yolo", approve, interactive=True)
        si.sandbox = sb.sandbox
        answers[:] = ["no"]
        n = len(asked)
        out, err = si.call("run_shell", {"command": f"touch {home}/escaped.txt", "unsandboxed": True})
        check("sandbox: leaving it asks even in yolo; no = not run", err and len(asked) == n + 1
              and asked[-1][0] == "unsafe" and not (home / "escaped.txt").exists())
        answers[:] = ["yes"]
        out, err = si.call("run_shell", {"command": f"touch {home}/escaped.txt", "unsandboxed": True})
        check("sandbox: ... and yes runs it outside", (home / "escaped.txt").exists(), out)
        out, status, _ = codemode.run(textwrap.dedent(f'''
            import asm
            print(len(asm.read_file(path="notes.txt").splitlines()), "lines via the parent")
            try:
                open("{outside}.code", "w").write("x")
                print("wrote outside")
            except OSError as e:
                print("blocked:", type(e).__name__)
            '''), sb, llm, dict(os.environ), wrap=sb.wrap)
        check("sandbox: run_code is confined but reaches its tools", "3 lines via the parent" in out
              and "blocked" in out and not Path(f"{outside}.code").exists(), (out, status))
        for f in (outside, Path(f"{outside}.code")):
            f.unlink(missing_ok=True)

        def alive(tag):
            return subprocess.run(["pgrep", "-f", tag], capture_output=True).returncode == 0
        tag = f"sleep {31000 + os.getpid() % 1000}.5"
        t0 = time.time()
        out, err = sb.call("run_shell", {"command": f"({tag} >/dev/null 2>&1 &); echo started"})
        check("sandbox: a background process dies with its command (PID namespace)",
              "started" in out and time.time() - t0 < 20 and not alive(tag), out)
        out, err = sb.call("run_shell", {"command": f"bash -c '{tag}' & {tag}", "timeout": 1})
        check("sandbox: a timeout kills the whole tree", "timed out" in out and not alive(tag), out)

        secret = home / "elsewhere/answers.txt"           # outside the project, readable on this machine
        secret.parent.mkdir(parents=True, exist_ok=True)
        secret.write_text("HIDDEN-ANSWER")
        cf = cli.Tools(root, "yolo", approve, interactive=False)
        cf.sandbox, cf.confine_reads = sb.sandbox, True
        out, err = cf.call("read_file", {"path": str(secret)})
        check("confine: read_file outside the project is refused", err and "confined" in out, out)
        out, err = cf.call("grep", {"pattern": "HIDDEN", "path": str(secret.parent)})
        check("confine: grep outside the project is refused", err and "HIDDEN-ANSWER" not in out, out)
        out, err = cf.call("read_file", {"path": "notes.txt"})
        check("confine: the project stays readable", not err, out)
        out, err = cf.call("run_shell", {"command": f"cat {secret}; grep -r HIDDEN {home} /mnt 2>/dev/null; "
                                                    "cat notes.txt | head -1; echo done"})
        check("confine: the shell cannot read outside the project", "HIDDEN-ANSWER" not in out and "done" in out
              and not err, out)
        if Path("/mnt").is_dir() and any(Path("/mnt").iterdir()):
            out, err = cf.call("run_shell", {"command": "echo n=$(ls -A /mnt | wc -l)"})
            check("confine: /mnt (the Windows drives on WSL) is hidden", "n=0" in out, out)
        argv = sandbox.wrap(["true"], root, sb.sandbox, home=home, confine_reads=True)
        check("confine: $HOME is hidden from commands", str(home) in argv
              and argv[argv.index(str(home)) - 1] == "--tmpfs", argv)
        out, status, _ = codemode.run(f"print(open('notes.txt').read()[:2]); print(open('{secret}').read())",
                                      cf, llm, dict(os.environ), wrap=cf.wrap)
        check("confine: run_code still starts (interpreter visible) but cannot read outside",
              "HIDDEN-ANSWER" not in out and "Error" in out and status.startswith("[exit 1"), (out, status))

    print("TEST_EXT " + ("PASSED" if not FAILS else f"FAILED: {FAILS}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
