"""Tests of the provider layer and the API agent loop against local mock servers (no API keys, no
money). Run:

  ~/LLM/.venv/bin/python -m temper.test_providers            # mocks + sandbox checks (no GPU)
  ~/LLM/.venv/bin/python -m temper.test_providers --gpu      # + real run_unit_tests through bwrap
  ~/LLM/.venv/bin/python -m temper.test_providers --live-local [--port 8099]
        # + llm.asm's own scripts/server.py (CPU build, SmolLM2-135M) as an OpenAI-compatible provider

Each mock server serves a scripted list of responses (dicts, or (status, body, headers) tuples for
errors) and records the requests it got.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import config, providers
from .agent import ApiProposer, Workspace
from .replays import PROD_MMA3

FAKE_KEY = "sk-test-0123456789abcdefSECRET"


class Mock:
    def __init__(self, script):
        self.script, self.requests = list(script), []
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body, headers=None):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                mock.requests.append({"method": "GET", "path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}})
                self._send(200, {"data": [{"id": "mock-model"}]})

            def do_POST(self):
                n = int(self.headers.get("content-length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                mock.requests.append({"method": "POST", "path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
                item = mock.script.pop(0) if mock.script else (500, {"error": "script exhausted"}, {})
                if isinstance(item, tuple):
                    self._send(*item)
                else:
                    self._send(200, item)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


# -- canned responses ------------------------------------------------------------------------------
def anth(content, stop="tool_use", inp=1000, out=200, cr=0, cw=0):
    return {"id": "msg_x", "type": "message", "role": "assistant", "content": content, "stop_reason": stop,
            "usage": {"input_tokens": inp, "output_tokens": out, "cache_read_input_tokens": cr,
                      "cache_creation_input_tokens": cw}}


def tu(i, name, inp):
    return {"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": inp}


def oai(text=None, calls=(), prompt=1000, completion=200, cached=0, cost=None):
    msg = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = [{"id": f"call_{i}", "type": "function",
                              "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(calls)]
    u = {"prompt_tokens": prompt, "completion_tokens": completion, "prompt_tokens_details": {"cached_tokens": cached}}
    if cost is not None:
        u["cost"] = cost
    return {"id": "chatcmpl-x", "choices": [{"index": 0, "message": msg,
                                             "finish_reason": "tool_calls" if calls else "stop"}], "usage": u}


NEW_LINE = PROD_MMA3 + "  # temper-provider-test (no-op)"
NOTES = ("tag: provider-test-noop\nhypothesis: a comment changes nothing\nchange: added a comment\n"
         "measured: ALL PASS\nresult: no gain\n")


def edit_script_anthropic():
    return [
        anth([{"type": "thinking", "thinking": "", "signature": "sig-abc"},
              {"type": "text", "text": "Reading the generator."},
              tu(1, "grep", {"pattern": "matmul_t2q_mma3\\(\"matmul_t2q_mma3\"", "path": "scripts"})], cw=900),
        anth([tu(2, "edit_generator", {"old": PROD_MMA3, "new": NEW_LINE})], cr=900, inp=150),
        anth([tu(3, "run_unit_tests", {})], cr=900, inp=100),
        anth([tu(4, "write_notes", {"text": NOTES}), tu(5, "finish", {"summary": "done"})], cr=900, inp=100),
    ]


# -- helpers --------------------------------------------------------------------------------------
class Env:
    """Temporarily set environment variables."""

    def __init__(self, **kv):
        self.kv, self.old = kv, {}

    def __enter__(self):
        for k, v in self.kv.items():
            self.old[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def make_ws(root, name):
    """A minimal candidate directory: cand/<name>/ws with the generator (no git needed by the tools
    under test except run_bench, which these tests replace)."""
    cdir = root / name
    ws = cdir / "ws"
    (ws / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy(config.ROOT / config.GEN, ws / config.GEN)
    return ws


TASK = {"target": "matmul_t2q_mma3", "flavor": "invariant", "tol": 1e-5, "base_line": "(mock)", "base_ref": "HEAD"}


def fake_runner(calls):
    def run(script, timeout):
        calls.append(script)
        if "test_ptx.py" in script:
            return 0, "  PASS a\n  PASS b\nALL PASS\n", ""
        return 0, '@@JSON@@{"kernel": "matmul_t2q_mma3", "median_ratio": 1.01, "win_frac": 0.6, "ratio": [1.0, 1.02]}', ""
    return run


FAST = {"PROVIDER_RETRIES": 3, "PROVIDER_BACKOFF": 0.05}


def fast_retries():
    for k, v in FAST.items():
        setattr(config, k, v)


# -- tests ----------------------------------------------------------------------------------------
def t_parse():
    s = providers.parse("openrouter:deepseek/deepseek-chat")
    assert (s.kind, s.provider, s.model, s.api_key_env) == ("api", "openrouter", "deepseek/deepseek-chat", "OPENROUTER_API_KEY")
    s = providers.parse("local:smollm2@http://127.0.0.1:8080/v1")
    assert (s.provider, s.model, s.base_url) == ("local", "smollm2", "http://127.0.0.1:8080/v1"), s
    assert str(s) == "local:smollm2@http://127.0.0.1:8080/v1"
    assert providers.parse("claude-code").model == "opus" and providers.parse("codex").kind == "cli"
    assert providers.parse("codex:gpt-5-codex").model == "gpt-5-codex"
    for bad in ("nope:x", "openai", "local:x", "local:@http://a"):
        try:
            providers.parse(bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    assert providers.price("local:x@http://h/v1") == (0.0, 0.0)
    assert providers.price("anthropic:claude-opus-5-5") == (4.0, 20.0)
    assert providers.price("openai:no-such-model") is None


def t_anthropic_complete():
    m = Mock([anth([{"type": "text", "text": "hello"}, tu(1, "finish", {"summary": "x"})], inp=100, out=50, cr=1000, cw=200)])
    try:
        with Env(ANTHROPIC_API_KEY=FAKE_KEY, TEMPER_ANTHROPIC_BASE_URL=m.url):
            r = providers.complete("anthropic:claude-opus-5-5", "sys", [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [providers.ToolCall("t0", "grep", {"pattern": "a"})]},
                {"role": "tool", "tool_call_id": "t0", "content": "res"}],
                tools=[{"name": "finish", "description": "d", "parameters": {"type": "object", "properties": {}}}],
                temperature=0.3)
        q = m.requests[0]
        assert q["path"] == "/v1/messages", q["path"]
        assert q["headers"].get("x-api-key") == FAKE_KEY and q["headers"].get("anthropic-version") == providers.ANTHROPIC_VERSION
        b = q["body"]
        assert "temperature" not in b, "temperature must not be sent on anthropic-version 2026-10-21"
        assert b["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert b["tools"][0]["input_schema"]["type"] == "object"
        assert b["messages"][1]["content"][0]["type"] == "tool_use"
        assert b["messages"][2]["content"][0] == {"type": "tool_result", "tool_use_id": "t0", "content": "res",
                                                  "cache_control": {"type": "ephemeral"}}, b["messages"][2]
        assert r.text == "hello" and r.tool_calls[0].name == "finish"
        assert (r.usage.input, r.usage.output, r.usage.cached, r.usage.cache_write) == (1300, 50, 1000, 200), r.usage
        want = (100 * 4.0 + 1000 * 0.20 + 200 * 5.0 + 50 * 20.0) / 1e6
        assert abs(r.cost_usd - want) < 1e-12, (r.cost_usd, want)
    finally:
        m.close()


def t_openai_complete():
    m = Mock([oai(None, [("read_file", {"path": "a"})], prompt=2000, completion=100, cached=1500),
              oai("ok", cost=0.0123)])
    try:
        with Env(OPENAI_API_KEY=FAKE_KEY, TEMPER_OPENAI_BASE_URL=m.url, OPENROUTER_API_KEY=FAKE_KEY,
                 TEMPER_OPENROUTER_BASE_URL=m.url):
            r = providers.complete("openai:gpt-5", "sys", [{"role": "user", "content": "hi"}],
                                   tools=[{"name": "read_file", "parameters": {"type": "object"}}])
            b = m.requests[0]["body"]
            assert m.requests[0]["headers"]["authorization"] == f"Bearer {FAKE_KEY}"
            assert b["messages"][0] == {"role": "system", "content": "sys"} and "max_completion_tokens" in b
            assert b["tools"][0]["type"] == "function"
            assert r.tool_calls[0].arguments == {"path": "a"} and r.tool_calls[0].id == "call_0"
            assert abs(r.cost_usd - (500 * 1.25 + 1500 * 0.125 + 100 * 10.0) / 1e6) < 1e-12, r.cost_usd
            r2 = providers.complete("openrouter:some/model", None, [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": r.tool_calls},
                {"role": "tool", "tool_call_id": "call_0", "content": "x"}])
            b2 = m.requests[1]["body"]
            assert b2["usage"] == {"include": True} and "max_tokens" in b2
            assert b2["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"path": "a"}'
            assert b2["messages"][2] == {"role": "tool", "tool_call_id": "call_0", "content": "x"}
            assert r2.text == "ok" and r2.cost_usd == 0.0123  # OpenRouter's own cost wins over the table
    finally:
        m.close()


def t_retry_429_and_5xx():
    fast_retries()
    m = Mock([(429, {"error": "slow down"}, {"retry-after": "0"}), (503, {"error": "busy"}, {}), oai("fine")])
    try:
        with Env(DEEPSEEK_API_KEY=FAKE_KEY, TEMPER_DEEPSEEK_BASE_URL=m.url):
            r = providers.complete("deepseek:deepseek-chat", "s", [{"role": "user", "content": "x"}])
        assert r.text == "fine" and len(m.requests) == 3, len(m.requests)
    finally:
        m.close()


def t_auth_fatal_and_redaction():
    fast_retries()
    m = Mock([(401, {"error": {"message": f"invalid x-api-key {FAKE_KEY}"}}, {})])
    try:
        with Env(ANTHROPIC_API_KEY=FAKE_KEY, TEMPER_ANTHROPIC_BASE_URL=m.url):
            try:
                providers.complete("anthropic:claude-opus-5-5", "s", [{"role": "user", "content": "x"}])
                raise AssertionError("401 did not raise")
            except providers.ProviderError as e:
                assert e.fatal and e.status == 401, (e.fatal, e.status)
                assert FAKE_KEY not in str(e) and "REDACTED" in str(e), str(e)
        assert len(m.requests) == 1, "401 must not be retried"
    finally:
        m.close()
    assert "sk-" not in providers.redact("Authorization: Bearer abcdefghijklmnop sk-proj-aaaaaaaaaaaa")
    with Env(GROQ_API_KEY=None):  # missing key: fatal, nothing sent
        try:
            providers.complete("groq:x", "s", [{"role": "user", "content": "x"}])
            raise AssertionError("missing key did not raise")
        except providers.ProviderError as e:
            assert e.fatal and "GROQ_API_KEY" in str(e)


def t_unknown_price_warns():
    m = Mock([oai("x", prompt=10, completion=10)])
    try:
        with Env(TOGETHER_API_KEY=FAKE_KEY, TEMPER_TOGETHER_BASE_URL=m.url):
            r = providers.complete("together:unlisted/model", "s", [{"role": "user", "content": "x"}])
        assert r.cost_usd == 0.0
    finally:
        m.close()


def t_available():
    m = Mock([])
    try:
        with Env(MISTRAL_API_KEY=None):
            ok, why = providers.available("mistral:mistral-large-latest")
            assert not ok and "MISTRAL_API_KEY" in why
        with Env(MISTRAL_API_KEY=FAKE_KEY, TEMPER_MISTRAL_BASE_URL=m.url):
            ok, why = providers.available("mistral:mock-model")
            assert ok and m.requests[-1]["method"] == "GET" and m.requests[-1]["path"] == "/v1/models", why
        ok, why = providers.available(f"local:x@{m.url}")
        assert ok, why
    finally:
        m.close()


def t_agent_anthropic(root):
    """Full ApiProposer loop: grep, edit the generator, unit tests, notes, finish; cost accounting."""
    m = Mock(edit_script_anthropic())
    calls = []
    try:
        ws = make_ws(root, "anth")
        with Env(ANTHROPIC_API_KEY=FAKE_KEY, TEMPER_ANTHROPIC_BASE_URL=m.url):
            p = ApiProposer("anthropic:claude-opus-5-5", budget_usd=5.0, runner=fake_runner(calls))
            out = p.propose(ws, dict(TASK))
        assert "error" not in out, out
        assert out["stopped"] == "finish" and out["turns"] == 4, out
        assert NEW_LINE in (ws / config.GEN).read_text()
        assert (ws / config.NOTES).read_text() == NOTES and "provider-test-noop" in out["notes"]
        assert out["provider"] == "anthropic" and out["model"] == "claude-opus-5-5"
        # cost: turn 1 cw 900 + 1000 plain + 200 out; turns 2-4 cr 900 + 150/100/100 plain + 200 out
        want = (1000 * 4 + 900 * 5 + 200 * 20 + 3 * (900 * 0.2 + 200 * 20) + (150 + 100 + 100) * 4) / 1e6
        assert abs(out["cost_usd"] - want) < 1e-9, (out["cost_usd"], want)
        assert any("test_ptx.py" in c for c in calls)
        # thinking blocks re-sent verbatim; tool results go back as tool_result blocks in one user turn
        second = m.requests[1]["body"]["messages"]
        assert second[1]["role"] == "assistant" and second[1]["content"][0]["type"] == "thinking"
        assert second[2]["content"][0]["type"] == "tool_result" and "gen_t2_ptx.py" in second[2]["content"][0]["content"]
        last = m.requests[3]["body"]["messages"][-1]["content"][0]
        assert last["content"].startswith("ALL PASS"), last
        assert (ws.parent / "prompt.txt").exists() and (ws.parent / "proposer.log").exists()
        assert FAKE_KEY not in (ws.parent / "proposer.log").read_text()
    finally:
        m.close()


def t_agent_openai_budget(root):
    """Budget stop: each turn costs $1 on OpenRouter (reported cost); budget $2.5 -> 3 turns."""
    script = [oai(None, [("read_file", {"path": config.GEN, "start": 1, "end": 5})], cost=1.0) for _ in range(10)]
    m = Mock(script)
    try:
        ws = make_ws(root, "budget")
        with Env(OPENROUTER_API_KEY=FAKE_KEY, TEMPER_OPENROUTER_BASE_URL=m.url):
            out = ApiProposer("openrouter:x/y", budget_usd=2.5, runner=fake_runner([])).propose(ws, dict(TASK))
        assert out["stopped"] == "budget" and out["turns"] == 3 and abs(out["cost_usd"] - 3.0) < 1e-9, out
        # the granted budget from the scheduler overrides the proposer's own
        m.script = [oai(None, [("read_file", {"path": config.GEN})], cost=1.0) for _ in range(10)]
        with Env(OPENROUTER_API_KEY=FAKE_KEY, TEMPER_OPENROUTER_BASE_URL=m.url):
            out = ApiProposer("openrouter:x/y", budget_usd=5, runner=fake_runner([])).propose(
                ws, {**TASK, "budget_usd": 1.0})
        assert out["stopped"] == "budget" and out["turns"] == 1, out
    finally:
        m.close()


def t_agent_max_turns(root):
    m = Mock([oai(None, [("grep", {"pattern": "zzz_no_match"})], prompt=10, completion=10) for _ in range(10)])
    try:
        ws = make_ws(root, "turns")
        with Env(OPENAI_API_KEY=FAKE_KEY, TEMPER_OPENAI_BASE_URL=m.url):
            out = ApiProposer("openai:gpt-5", max_turns=4, runner=fake_runner([])).propose(ws, dict(TASK))
        assert out["stopped"] == "max_turns" and out["turns"] == 4 and len(m.requests) == 4, out
    finally:
        m.close()


def t_agent_confinement(root):
    """Reads / edits outside ws fail (absolute paths, .., symlinks, .git); the loop goes on."""
    ws = make_ws(root, "conf")
    outside = root / "outside.txt"
    outside.write_text("SECRET-OUTSIDE")
    (ws / "link").symlink_to(outside)
    (ws / ".git").write_text("gitdir: /nowhere\n")
    w = Workspace(ws, TASK, runner=fake_runner([]))
    for args in ({"path": str(outside)}, {"path": "../outside.txt"}, {"path": "link"}, {"path": ".git"},
                 {"path": "/etc/passwd"}):
        res, err = w.call("read_file", args)
        assert err and "SECRET" not in res and "root:" not in res, (args, res)
    res, err = w.call("grep", {"pattern": "SECRET", "path": ".."})
    assert err, res
    res, err = w.call("grep", {"pattern": "SECRET-OUTSIDE"})  # the symlink is skipped
    assert "SECRET-OUTSIDE" not in res, res
    res, err = w.call("write_notes", {"text": "x"})
    assert not err and (ws / config.NOTES).exists()
    res, err = w.call("edit_generator", {"old": "def ", "new": "x"})  # not unique
    assert err and "times" in res, res
    res, err = w.call("edit_generator", {"old": "no such text 123", "new": "x"})
    assert err and "0 times" in res, res
    res, err = w.call("run_bench", {"kernel": "x; rm -rf /"})
    assert err and "invalid kernel" in res, res
    res, err = w.call("nope", {})
    assert err
    # scripted agent tries to escape: tool errors are returned, the loop continues to finish
    m = Mock([oai(None, [("read_file", {"path": "../outside.txt"})]),
              oai(None, [("edit_generator", {"old": "x", "new": "y", "path": "/etc/passwd"})]),
              oai(None, [("finish", {})])])
    try:
        with Env(OPENAI_API_KEY=FAKE_KEY, TEMPER_OPENAI_BASE_URL=m.url):
            out = ApiProposer("openai:gpt-5", runner=fake_runner([])).propose(ws, dict(TASK))
        assert out["stopped"] == "finish", out
        t1 = m.requests[1]["body"]["messages"][-1]["content"]
        t2 = m.requests[2]["body"]["messages"][-1]["content"]
        assert "outside the repository" in t1 and "bad arguments" in t2, (t1, t2)
        assert outside.read_text() == "SECRET-OUTSIDE"
    finally:
        m.close()


def t_agent_fatal(root):
    fast_retries()
    m = Mock([oai(None, [("grep", {"pattern": "x"})]), (403, {"error": "forbidden"}, {})])
    try:
        ws = make_ws(root, "fatal")
        with Env(XAI_API_KEY=FAKE_KEY, TEMPER_XAI_BASE_URL=m.url):
            out = ApiProposer("xai:grok-4", runner=fake_runner([])).propose(ws, dict(TASK))
        assert out.get("fatal") is True and "403" in out["error"] and FAKE_KEY not in out["error"], out
    finally:
        m.close()
    m = Mock([(400, {"error": "bad request"}, {})])
    try:
        with Env(XAI_API_KEY=FAKE_KEY, TEMPER_XAI_BASE_URL=m.url):
            out = ApiProposer("xai:grok-4", runner=fake_runner([])).propose(make_ws(root, "f2"), dict(TASK))
        assert out.get("fatal") is False and "400" in out["error"], out
    finally:
        m.close()


def t_truncation(root):
    ws = make_ws(root, "trunc")
    w = Workspace(ws, TASK, out_limit=500, runner=fake_runner([]))
    res, err = w.call("read_file", {"path": config.GEN, "start": 1, "end": 300})
    assert not err and len(res) < 700 and "truncated" in res, len(res)


def t_sandbox(root):
    """The real bwrap box of the tools: no network, read-only outside ws, no API keys in the env."""
    ws = make_ws(root, "box")
    m = Mock([])
    try:
        with Env(OPENAI_API_KEY=FAKE_KEY):
            w = Workspace(ws, TASK)
            rc, out, err = w._run(
                f"touch {ws}/ok_inside && echo inside-ok; touch {config.ROOT}/temper_escape 2>&1 || echo ro-ok; "
                f"env | grep -c {FAKE_KEY} || true; "
                f"{config.PY} -c \"import urllib.request; urllib.request.urlopen('{m.url}/models', timeout=3)\" "
                f"2>/dev/null && echo NET-OPEN || echo net-blocked", 60)
        assert "inside-ok" in out and "ro-ok" in out and "net-blocked" in out, (out, err)
        assert not (config.ROOT / "temper_escape").exists()
        assert out.split("ro-ok")[1].split()[0] == "0", out  # key not visible
    finally:
        m.close()


def t_codex_parse():
    from .proposer import CodexProposer, CODEX_FATAL
    ev = "\n".join(json.dumps(x) for x in [
        {"type": "thread.started", "thread_id": "t"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "working"}},
        {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 60, "output_tokens": 7}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "DONE"}}])
    u, last, err = CodexProposer.parse_events(ev)
    assert u["input"] == 100 and u["cached"] == 60 and u["output"] == 7 and last == "DONE" and err is None
    u, last, err = CodexProposer.parse_events(json.dumps(
        {"type": "turn.failed", "error": {"message": "You've hit your usage limit. Try again later."}}))
    assert err and CODEX_FATAL.search(err)
    assert not CODEX_FATAL.search("stream disconnected before completion")
    c = CodexProposer(model="gpt-5-codex").cmd(config.ROOT)
    assert "--dangerously-bypass-approvals-and-sandbox" in c and c[c.index("-m") + 1] == "gpt-5-codex"
    assert str(config.CODEX_HOME) in c and c[0] == "bwrap"


def t_from_spec():
    from .proposer import ClaudeProposer, CodexProposer, from_spec
    assert isinstance(from_spec("claude-code:sonnet"), ClaudeProposer)
    assert isinstance(from_spec("codex"), CodexProposer)
    p = from_spec("local:m@http://127.0.0.1:1/v1", budget_usd=2.0)
    assert isinstance(p, ApiProposer) and p.budget == 2.0
    from . import cli
    a = argparse.Namespace(proposer="claude-code,codex,local:m@http://h:1/v1", model="sonnet")
    assert cli.proposer_specs(a) == ["claude-code:sonnet", "codex", "local:m@http://h:1/v1"]
    a = argparse.Namespace(proposer=None, model=None)
    assert cli.proposer_specs(a) == [config.DEFAULT_PROPOSER]


def t_gpu_unit_tests(root):
    """Real run_unit_tests through bwrap on the GPU (shared lock) after the no-op edit."""
    ws = make_ws(root, "gpu")
    shutil.copytree(config.ROOT / "shared", ws / "shared", ignore=shutil.ignore_patterns("*.o"))
    shutil.copy(config.ROOT / "scripts/test_ptx.py", ws / "scripts/test_ptx.py")
    for f in (config.ROOT / "scripts").glob("*.py"):
        if not (ws / "scripts" / f.name).exists():
            shutil.copy(f, ws / "scripts" / f.name)
    w = Workspace(ws, TASK)
    res, err = w.call("edit_generator", {"old": PROD_MMA3, "new": NEW_LINE})
    assert not err, res
    t0 = time.time()
    res, err = w.call("run_unit_tests", {})
    print(f"    run_unit_tests ({time.time() - t0:.0f} s): {res[:200]}")
    assert not err and res.startswith("ALL PASS"), res


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def t_live_local(root, port):
    """llm.asm's own server (CPU build, SmolLM2-135M) as provider local:smollm2@http://127.0.0.1:<port>/v1."""
    main = Path.home() / "LLM/llm.asm"
    bin_ = next((p for p in (config.ROOT / "build/asm-llm", main / "build/asm-llm") if p.exists()), None)
    model = next((p for p in (config.ROOT / "models/smollm2-135m-q8_0.asmbin", main / "models/smollm2-135m-q8_0.asmbin")
                  if p.exists()), None)
    assert bin_ and model, "build/asm-llm or models/smollm2-135m-q8_0.asmbin missing (run make)"
    tok = model.parent / "smollm2-135m/tokenizer.json"
    port = port or free_port()
    log = open(root / "local-server.log", "w")
    # default qwen3 template: ChatML + tools (SmolLM2 has the same <|im_start|> / <|im_end|> tokens)
    srv = subprocess.Popen([config.PY, str(config.ROOT / "scripts/server.py"), "--bin", str(bin_), "--model", str(model),
                            "--tokenizer", str(tok), "--threads", "4", "--port", str(port),
                            "--model-name", "smollm2", "--ctx", "2048"], stdout=log, stderr=subprocess.STDOUT)
    try:
        url = f"http://127.0.0.1:{port}"
        for _ in range(120):
            try:
                urllib.request.urlopen(url + "/health", timeout=2)
                break
            except OSError:
                if srv.poll() is not None:
                    raise AssertionError("server exited")
                time.sleep(1)
        spec = f"local:smollm2@{url}/v1"
        ok, why = providers.available(spec)
        assert ok, why
        r = providers.complete(spec, "You are a helpful assistant.", [{"role": "user", "content": "Name a color."}],
                               max_tokens=24, temperature=0)
        print(f"    local reply: {r.text[:80]!r}  usage={vars(r.usage)}  cost=${r.cost_usd}")
        assert r.text.strip() and r.cost_usd == 0.0 and r.usage.output > 0
        r = providers.complete(spec, None, [{"role": "user", "content": "Read file a.txt"}], max_tokens=24,
                               tools=[{"name": "read_file", "description": "read a file",
                                       "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}])
        print(f"    with tools: text={r.text[:60]!r} tool_calls={[(c.name, c.arguments) for c in r.tool_calls]}")
    finally:
        srv.terminate()
        try:
            srv.wait(10)
        except subprocess.TimeoutExpired:
            srv.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--live-local", action="store_true")
    ap.add_argument("--port", type=int, default=0)
    a = ap.parse_args()
    root = config.RUNS / f"_test_providers-{os.getpid()}"  # not /tmp; removed at the end
    root.mkdir(parents=True, exist_ok=True)
    tests = [("parse+price", t_parse), ("anthropic complete", t_anthropic_complete),
             ("openai-compatible complete", t_openai_complete), ("429/503 retry", t_retry_429_and_5xx),
             ("401 fatal + key redaction", t_auth_fatal_and_redaction), ("unknown price -> $0", t_unknown_price_warns),
             ("available()", t_available), ("agent loop (anthropic, edit + tests + notes)", lambda: t_agent_anthropic(root)),
             ("agent budget stop", lambda: t_agent_openai_budget(root)), ("agent max turns", lambda: t_agent_max_turns(root)),
             ("agent path confinement", lambda: t_agent_confinement(root)), ("agent fatal / non-fatal", lambda: t_agent_fatal(root)),
             ("tool output truncation", lambda: t_truncation(root)), ("bwrap tool sandbox", lambda: t_sandbox(root)),
             ("codex event parsing + cmd", t_codex_parse), ("from_spec + --proposer", t_from_spec)]
    if a.gpu:
        tests.append(("real run_unit_tests (GPU, bwrap)", lambda: t_gpu_unit_tests(root)))
    if a.live_local:
        tests.append(("live: llm.asm server.py as local provider", lambda: t_live_local(root, a.port)))
    bad = 0
    try:
        for name, fn in tests:
            try:
                fn()
                print(f"  OK   {name}")
            except Exception:  # noqa: BLE001
                bad += 1
                print(f"  FAIL {name}\n" + traceback.format_exc())
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"test_providers: {len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
