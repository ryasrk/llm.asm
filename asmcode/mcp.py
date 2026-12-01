"""A minimal MCP client (stdio transport, JSON-RPC 2.0, newline-delimited) for asmcode.

Servers come from the same files Claude Code reads, so existing configs work unchanged:
  ~/.config/asmcode/mcp.json    (the user's servers, trusted)
  <project>/.mcp.json, <project>/.asmcode/mcp.json   (the project's: started only after the user approves
                                                     that exact command once; approvals are remembered)
  {"mcpServers": {"name": {"command": "...", "args": [...], "env": {...}}}}
Each server tool becomes an agent tool `mcp__<server>__<tool>`. Results are untrusted content (see the
side-effect gate in cli.Tools); tools without readOnlyHint are asked for like shell commands."""
import hashlib
import json
import os
import queue
import re
import subprocess
import threading
from pathlib import Path

PROTOCOL = "2025-06-18"


class MCPError(Exception):
    pass


def config_files(root):
    root = Path(root)
    return [("user", Path.home() / ".config/asmcode/mcp.json"), ("project", root / ".mcp.json"),
            ("project", root / ".asmcode/mcp.json")]


def load_config(root):
    """[(scope, name, cfg)] from all config files; a later file overrides a server of the same name."""
    found = {}
    for scope, f in config_files(root):
        try:
            data = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        for name, cfg in (data.get("mcpServers") or {}).items():
            if isinstance(cfg, dict):
                found[name] = (scope, name, cfg)
    return list(found.values())


def fingerprint(cfg):
    return hashlib.sha256(json.dumps({k: cfg.get(k) for k in ("command", "args", "env")}, sort_keys=True)
                          .encode()).hexdigest()[:16]


def tool_name(server, tool):
    n = re.sub(r"[^A-Za-z0-9_-]", "_", f"mcp__{server}__{tool}")
    return n[:64]


class Server:
    def __init__(self, name, cfg, cwd, env, log):
        self.name, self.cfg = name, cfg
        self.tools, self.error = [], None
        self._id, self._pending, self._lock = 0, {}, threading.Lock()
        cmd = [cfg["command"], *[str(a) for a in cfg.get("args") or []]]
        e = dict(env)
        e.update({k: os.path.expandvars(str(v)) for k, v in (cfg.get("env") or {}).items()})
        self.p = subprocess.Popen(cmd, cwd=cwd, env=e, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                  text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self.p.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue                       # servers may print logs on stdout by mistake
            if "id" in msg and ("result" in msg or "error" in msg):
                q = self._pending.pop(msg["id"], None)
                if q:
                    q.put(msg)
            elif "id" in msg and "method" in msg:        # a request from the server
                reply = {"jsonrpc": "2.0", "id": msg["id"]}
                if msg["method"] == "ping":
                    reply["result"] = {}
                else:
                    reply["error"] = {"code": -32601, "message": "not supported by asmcode"}
                self._send(reply)
        for q in list(self._pending.values()):
            q.put({"error": {"message": "server exited"}})

    def _send(self, msg):
        with self._lock:
            self.p.stdin.write(json.dumps(msg) + "\n")
            self.p.stdin.flush()

    def request(self, method, params=None, timeout=60):
        if self.p.poll() is not None:
            raise MCPError(f"server {self.name} is not running")
        with self._lock:
            self._id += 1
            rid = self._id
        q = queue.Queue()
        self._pending[rid] = q
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        try:
            msg = q.get(timeout=timeout)
        except queue.Empty:
            self._pending.pop(rid, None)
            raise MCPError(f"{self.name}: {method} timed out after {timeout} s") from None
        if "error" in msg:
            raise MCPError(f"{self.name}: {msg['error'].get('message', msg['error'])}")
        return msg.get("result") or {}

    def start(self, timeout=30):
        r = self.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                        "clientInfo": {"name": "asmcode", "version": "0.1"}}, timeout)
        self.info = r.get("serverInfo") or {}
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        cursor, tools = None, []
        while True:
            r = self.request("tools/list", {"cursor": cursor} if cursor else {}, timeout)
            tools += r.get("tools") or []
            cursor = r.get("nextCursor")
            if not cursor:
                break
        self.tools = tools
        return tools

    def call(self, tool, args, timeout=300):
        r = self.request("tools/call", {"name": tool, "arguments": args or {}}, timeout)
        parts = []
        for c in r.get("content") or []:
            t = c.get("type")
            if t == "text":
                parts.append(c.get("text", ""))
            elif t == "resource":
                res = c.get("resource") or {}
                parts.append(res.get("text") or f"[resource {res.get('uri', '')}]")
            else:
                parts.append(f"[{t} content]")
        if not parts and r.get("structuredContent") is not None:
            parts.append(json.dumps(r["structuredContent"], indent=1))
        text = "\n".join(parts) or "(empty result)"
        if r.get("isError"):
            raise ValueError(f"{tool} failed: {text}")
        return text

    def stop(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.close()
                self.p.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                self.p.kill()


class Manager:
    """Starts the configured servers and registers their tools on a Tools object."""

    def __init__(self, root, logdir, env, approved, approve_project):
        self.root, self.logdir, self.env = Path(root), Path(logdir), env
        self.approved = approved                     # set of fingerprints the user allowed (mutated)
        self.approve_project = approve_project       # (name, cfg) -> bool, or None when non-interactive
        self.servers, self.skipped = {}, []

    def start_all(self, tools, say=print):
        for scope, name, cfg in load_config(self.root):
            if cfg.get("type") in ("http", "sse") or "url" in cfg:
                self.skipped.append((name, "remote (http) servers are not supported yet; stdio only"))
                continue
            if not cfg.get("command"):
                self.skipped.append((name, "no command"))
                continue
            fp = fingerprint(cfg)
            if scope == "project" and fp not in self.approved:
                ok = self.approve_project(name, cfg) if self.approve_project else False
                if not ok:
                    self.skipped.append((name, "project server not approved (asked once per command)"))
                    continue
                self.approved.add(fp)
            self.start(name, cfg, tools, say)

    def start(self, name, cfg, tools, say=print):
        try:
            log = open(self.logdir / f"mcp-{re.sub(r'[^A-Za-z0-9_-]', '_', name)}.log", "w")
            s = Server(name, cfg, self.root, self.env, log)
            s.start()
        except (OSError, MCPError, KeyError) as e:
            self.skipped.append((name, f"failed to start: {e}"))
            say(f"  MCP {name}: failed to start: {e}")
            return None
        self.servers[name] = s
        for t in s.tools:
            ro = bool((t.get("annotations") or {}).get("readOnlyHint"))
            self._register(tools, s, t, ro)
        return s

    @staticmethod
    def _register(tools, s, t, read_only):
        tname = tool_name(s.name, t["name"])

        def fn(**args):
            if not read_only and not tools._ok("mcp", f"{s.name}: {t['name']}", json.dumps(args, indent=1)[:2000]):
                raise PermissionError("the user declined this MCP call")
            return s.call(t["name"], args)

        schema = t.get("inputSchema") or {"type": "object", "properties": {}}
        if schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        tools.add({"name": tname, "description": f"[MCP {s.name}] " + (t.get("description") or t["name"])[:900],
                   "parameters": schema}, fn, untrusted=True,
                  label=lambda a: json.dumps(a)[:120])

    def stop_all(self):
        for s in self.servers.values():
            s.stop()
