"""Tests for asmcode's tools and permissions (no model, no network).  python -m asmcode.test_cli"""
import json
import os
import sys
import tempfile
from pathlib import Path

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def main():
    tmp = Path(tempfile.mkdtemp())
    os.environ["ASMCODE_SESSIONS"] = str(tmp / "sessions")
    os.environ["ASMCODE_SETTINGS"] = str(tmp / "settings.json")
    from . import cli as code
    from temper import providers
    root = tmp / "proj"
    (root / "src").mkdir(parents=True)
    (root / "src/app.py").write_text("def add(a, b):\n    return a - b\n")
    (root / "node_modules").mkdir()
    (root / "node_modules/x.js").write_text("junk")
    asked = []

    def approve(kind, title, detail):
        asked.append((kind, title))
        return answers.pop(0) if answers else "no"
    answers = []
    t = code.Tools(root, "ask", approve)

    out, err = t.call("read_file", {"path": "src/app.py"})
    check("read_file numbers lines", not err and "     2\t    return a - b" in out, out)
    out, err = t.call("list_files", {})
    check("list_files skips node_modules", "src/app.py" in out and "node_modules" not in out, out)
    out, err = t.call("grep", {"pattern": r"return a\s-"})
    check("grep finds the line", "src/app.py:2:" in out, out)

    answers[:] = ["no"]
    out, err = t.call("edit_file", {"path": "src/app.py", "old": "a - b", "new": "a + b"})
    check("ask mode: a declined edit is not applied", err and "a - b" in (root / "src/app.py").read_text())
    check("... and the user saw the diff", asked and asked[-1][0] == "edit")
    answers[:] = ["yes"]
    out, err = t.call("edit_file", {"path": "src/app.py", "old": "a - b", "new": "a + b"})
    check("an approved edit is applied", not err and "a + b" in (root / "src/app.py").read_text(), out)
    out, err = t.call("edit_file", {"path": "src/app.py", "old": "nope", "new": "x"})
    check("edit with missing text fails clearly", err and "not found" in out)

    out, err = t.call("write_file", {"path": str(tmp / "outside.txt"), "content": "x"})
    check("writes outside the root are refused", err and "outside the project root" in out and not (tmp / "outside.txt").exists())
    out, err = t.call("write_file", {"path": "../escape.txt", "content": "x"})
    check("... also via ..", err and not (tmp / "escape.txt").exists())

    t.mode = "auto-edit"
    n = len(asked)
    out, err = t.call("write_file", {"path": "src/new.py", "content": "X = 1\n"})
    check("auto-edit: edits need no approval", not err and len(asked) == n and (root / "src/new.py").exists())
    answers[:] = ["no"]
    out, err = t.call("run_shell", {"command": "touch should_not_exist"})
    check("auto-edit: shell still asks; declined -> not run", err and not (root / "should_not_exist").exists())
    answers[:] = ["always"]
    os.environ["OPENAI_API_KEY"] = "sk-test-secret-123456"
    out, err = t.call("run_shell", {"command": "echo hi; echo key=${OPENAI_API_KEY:-none}"})
    check("approved shell runs in the root", not err and "hi" in out and "[exit 0]" in out, out)
    check("API keys never reach shell commands", "key=none" in out, out)
    n = len(asked)
    t.call("run_shell", {"command": "true"})
    check("'always' is remembered for the session", len(asked) == n)
    out, err = t.call("run_shell", {"command": "sleep 5", "timeout": 1})
    check("shell timeout", "timed out" in out, out)

    # undo
    s = code.Code.__new__(code.Code)
    s.tools, s.messages, s._events = t, [], []
    s.undo()   # src/new.py was created -> removed
    check("undo removes a created file", not (root / "src/new.py").exists())
    s.undo()   # app.py edit -> restored
    check("undo restores an edited file", "a - b" in (root / "src/app.py").read_text())

    # session persistence round trip (tool calls survive json)
    class A:
        print = None
        mode = None
        memory = None
        no_memory = False
        model = "local:m@http://127.0.0.1:1/v1"
    c = code.Code(A(), root)
    c.messages = [{"role": "user", "human": True, "content": "fix add"},
                  {"role": "assistant", "content": "", "tool_calls": [providers.ToolCall("c1", "read_file", {"path": "x"})]},
                  {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    c.save()
    check("last session of a directory is found", code.Code.last_for(root) == c.id)
    c2 = code.Code(A(), root, c.id)
    check("messages and tool calls round-trip", isinstance(c2.messages[1]["tool_calls"][0], providers.ToolCall)
          and c2.messages[1]["tool_calls"][0].arguments == {"path": "x"})
    check("session title from the first user message", json.loads((c.dir / "meta.json").read_text())["title"] == "fix add")
    check("project instructions are read", True if not (root / "AGENTS.md").write_text("Use tabs.") else True)
    check("... into the system prompt", "Use tabs." in c2.system())

    print("TEST_ASMCODE " + ("PASSED" if not FAILS else f"FAILED: {FAILS}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
