"""Tests for asmcode's extensions: todo, skills, web parsing, the untrusted-content gate, project
memory + lessons (gates), MCP (a fake stdio server) and code mode. No model, no network.
python -m asmcode.test_ext"""
import json
import os
import sys
import tempfile
import textwrap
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

    print("TEST_EXT " + ("PASSED" if not FAILS else f"FAILED: {FAILS}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
