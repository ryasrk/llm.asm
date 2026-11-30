"""Cloud / local LLM providers for Temper (stdlib only: urllib, no SDKs).

Model spec strings, used everywhere a model is chosen (CLI `--proposer`, campaign configs):

  claude-code[:<model>]          Claude Code CLI headless in the bwrap sandbox (ClaudeProposer)
  codex[:<model>]                OpenAI Codex CLI `codex exec` in the sandbox (CodexProposer)
  anthropic:<model>              Anthropic Messages API (ANTHROPIC_API_KEY)
  openai:<model>                 OpenAI API (OPENAI_API_KEY)
  gemini:<model>                 Google Gemini (GEMINI_API_KEY; OpenAI-compatible endpoint)
  openrouter:<vendor/model>      OpenRouter (OPENROUTER_API_KEY)
  deepseek:<model> | groq:<model> | mistral:<model> | xai:<model> | together:<model>
  local:<model>@<base_url>       any OpenAI-compatible server, e.g. llm.asm's scripts/server.py
                                 (local:tb17@http://127.0.0.1:8080/v1), vLLM, llama.cpp

Stable interface (other modules code against exactly this):

  parse(spec) -> Spec             (kind, provider, model, base_url, api_key_env)
  complete(spec, system, messages, tools=None, max_tokens=4096, temperature=None)
      -> Reply(text, tool_calls=[ToolCall(id, name, arguments: dict)], usage=Usage(input, output,
         cached), cost_usd: float, raw: dict)
      One chat turn. `messages` use a provider-neutral form:
        {"role": "user"|"assistant", "content": str}
        {"role": "assistant", "content": str, "tool_calls": [ToolCall...]}
        {"role": "tool", "tool_call_id": str, "content": str}
      `tools`: [{"name", "description", "parameters": JSON schema}]
  available(spec) -> (bool, reason)   key present / endpoint reachable, without spending money
  price(spec) -> (usd_per_mtok_in, usd_per_mtok_out) or None

The agent loop (temper/agent.py) turns any `complete`-capable spec into a proposer with tools
(read files, edit the generator, run unit tests, run the A/B benchmark, write notes).

Implementation notes
  - Keys come only from the environment (Spec.api_key_env); they are never logged or written, and
    every error message passes through redact().
  - Usage.input is the TOTAL prompt size (uncached + cache reads + cache writes, for every
    provider); Usage.cached the cache reads, Usage.cache_write the cache writes (Anthropic).
  - An assistant message may carry "provider_content" (Reply.raw's native content blocks, set by
    the agent loop); the Anthropic adapter re-sends it verbatim so thinking blocks survive the
    tool loop. Other adapters ignore it.
  - Base URLs can be overridden per provider with TEMPER_<PROVIDER>_BASE_URL (tests, proxies).
  - Errors raise ProviderError(message, status, fatal); fatal = the account/key is unusable
    (401/403/402, exhausted quota) and the run should halt instead of launching more proposers.
"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

PRICING = Path(__file__).resolve().parent / "pricing.json"
ANTHROPIC_VERSION = "2026-10-21"
USER_AGENT = "temper/1"

# provider -> (wire protocol, default base url, key env var)
PROVIDERS = {
    "anthropic": ("anthropic", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"),
    "openai": ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("openai", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "openrouter": ("openai", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "deepseek": ("openai", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "groq": ("openai", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "mistral": ("openai", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "xai": ("openai", "https://api.x.ai/v1", "XAI_API_KEY"),
    "together": ("openai", "https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "local": ("openai", None, "LOCAL_API_KEY"),  # key optional (scripts/server.py --api-key)
}
CLI = {"claude-code": ("claude", "opus"), "codex": ("codex", None)}  # spec -> (binary, default model)


class ProviderError(RuntimeError):
    def __init__(self, message, status=None, fatal=False):
        super().__init__(redact(message))
        self.status, self.fatal = status, fatal


@dataclass
class Spec:
    kind: str            # "cli" (claude-code, codex: an external agent) | "api" (complete() works)
    provider: str
    model: str
    base_url: str = None
    api_key_env: str = None

    def __str__(self):
        if self.provider == "local":
            return f"local:{self.model}@{self.base_url}"
        return f"{self.provider}:{self.model}" if self.model else self.provider


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Usage:
    input: int = 0
    output: int = 0
    cached: int = 0
    cache_write: int = 0


@dataclass
class Reply:
    text: str
    tool_calls: list = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    raw: dict = field(default_factory=dict)
    stop_reason: str = None


# ------------------------------------------------------------------------------------------------
def parse(spec):
    """'anthropic:claude-opus-5-5' -> Spec. Accepts a Spec (returned as is)."""
    if isinstance(spec, Spec):
        return spec
    s = str(spec).strip()
    head, _, rest = s.partition(":")
    head = head.strip().lower()
    if head in CLI:
        return Spec("cli", head, rest.strip() or CLI[head][1])
    if head not in PROVIDERS:
        raise ValueError(f"unknown provider in model spec {s!r}; known: {', '.join(list(CLI) + list(PROVIDERS))}")
    proto, base, key = PROVIDERS[head]
    if head == "local":
        model, at, url = rest.rpartition("@")
        if not at or not model or not re.match(r"https?://", url):
            raise ValueError(f"local spec must be local:<model>@<base_url>, got {s!r}")
        return Spec("api", "local", model, url.rstrip("/"), key)
    if not rest.strip():
        raise ValueError(f"model spec {s!r} needs a model: {head}:<model>")
    base = os.environ.get(f"TEMPER_{head.upper()}_BASE_URL", base).rstrip("/")
    return Spec("api", head, rest.strip(), base, key)


def _key(sp):
    return os.environ.get(sp.api_key_env or "", "").strip()


_KEY_PATTERNS = re.compile(r"(sk-[A-Za-z0-9_\-]{8,}|AIza[0-9A-Za-z_\-]{20,}|gsk_[A-Za-z0-9]{10,}|xai-[A-Za-z0-9]{10,}"
                           r"|(?i:bearer)\s+[A-Za-z0-9._\-]{8,})")


def redact(text):
    """Remove every known key value (and anything key-shaped) from a message."""
    text = str(text)
    for _, _, env in PROVIDERS.values():
        v = os.environ.get(env, "").strip()
        if len(v) >= 6:
            text = text.replace(v, "[REDACTED]")
    return _KEY_PATTERNS.sub("[REDACTED]", text)


# ------------------------------------------------------------------------------------------------
_warned = set()
_wlock = threading.Lock()


def _warn(msg):
    with _wlock:
        if msg not in _warned:
            _warned.add(msg)
            print(f"[temper providers] warning: {msg}", file=sys.stderr, flush=True)


def _table():
    try:
        return {k: v for k, v in json.loads(PRICING.read_text()).items() if not k.startswith("_")}
    except (OSError, ValueError) as e:
        _warn(f"cannot read {PRICING}: {e}")
        return {}


def price_entry(spec):
    """The full pricing.json row for a spec (with in/out/cached_in/cache_write_in), or None."""
    sp = parse(spec)
    if sp.provider == "local":
        return {"in": 0.0, "out": 0.0, "cached_in": 0.0, "cache_write_in": 0.0, "source": "local: free"}
    t = _table()
    key = f"{sp.provider}:{sp.model}"
    if key in t:
        return t[key]
    pref = [k for k in t if k.endswith("*") and key.startswith(k[:-1])]
    return t[max(pref, key=len)] if pref else None


def price(spec):
    e = price_entry(spec)
    return None if e is None else (float(e["in"]), float(e["out"]))


def cost(spec, usage):
    e = price_entry(spec)
    if e is None:
        _warn(f"no price for {parse(spec)} in {PRICING.name}: its cost counts as $0 (budget limits cannot stop it)")
        return 0.0
    pin, pout = float(e["in"]), float(e["out"])
    pc = float(e.get("cached_in", pin))
    pw = float(e.get("cache_write_in", pin))
    plain = max(0, usage.input - usage.cached - usage.cache_write)
    return (plain * pin + usage.cached * pc + usage.cache_write * pw + usage.output * pout) / 1e6


# ------------------------------------------------------------------------------------------------
def _http(method, url, headers, body=None, timeout=300.0, retries=5, backoff=2.0):
    """JSON request with retries on 408/409/429/5xx/529 and network errors. Returns the parsed body."""
    data = json.dumps(body).encode() if body is not None else None
    hdr = {"content-type": "application/json", "user-agent": USER_AGENT, **headers}
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=hdr, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                txt = r.read().decode("utf-8", "replace")
            try:
                return json.loads(txt)
            except ValueError:
                raise ProviderError(f"{url}: response is not JSON: {txt[:300]}")
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")[:1000] if e.fp else ""
            st = e.code
            quota = "insufficient_quota" in txt or "credit balance" in txt.lower()
            if st in (401, 403) or st == 402 or quota:
                raise ProviderError(f"{url}: HTTP {st} ({'auth' if st in (401, 403) else 'billing/quota'}): {txt[:400]}",
                                    status=st, fatal=True)
            if st in (408, 409, 429, 500, 502, 503, 504, 529) and attempt < retries:
                ra = e.headers.get("retry-after") if e.headers else None
                try:
                    wait = min(float(ra), 120.0) if ra else None
                except ValueError:
                    wait = None
                wait = wait if wait is not None else min(backoff * 2 ** attempt, 60.0)
                last = f"HTTP {st}: {txt[:200]}"
                time.sleep(wait)
                continue
            raise ProviderError(f"{url}: HTTP {st}: {txt[:600]}", status=st, fatal=False)
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
            last = f"{type(e).__name__}: {e}"
            if attempt < retries:
                time.sleep(min(backoff * 2 ** attempt, 60.0))
                continue
            raise ProviderError(f"{url}: network error after {retries + 1} attempts: {last}")
    raise ProviderError(f"{url}: giving up after {retries + 1} attempts: {last}")


def _sse(url, headers, body, timeout, retries, backoff):
    """POST with stream=true; yields each SSE `data:` payload as parsed JSON. Retries (429 / 5xx /
    network) only before the first byte; errors map to ProviderError like _http."""
    data = json.dumps(body).encode()
    hdr = {"content-type": "application/json", "accept": "text/event-stream", "user-agent": USER_AGENT, **headers}
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=hdr, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
            break
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")[:1000] if e.fp else ""
            st = e.code
            if st in (401, 402, 403) or "insufficient_quota" in txt:
                raise ProviderError(f"{url}: HTTP {st}: {txt[:400]}", status=st, fatal=True)
            if st in (408, 409, 429, 500, 502, 503, 504, 529) and attempt < retries:
                time.sleep(min(backoff * 2 ** attempt, 60.0))
                continue
            raise ProviderError(f"{url}: HTTP {st}: {txt[:600]}", status=st)
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
            if attempt < retries:
                time.sleep(min(backoff * 2 ** attempt, 60.0))
                continue
            raise ProviderError(f"{url}: network error: {type(e).__name__}: {e}")
    try:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                return
            try:
                yield json.loads(payload)
            except ValueError:
                continue
    finally:
        resp.close()


def _openai_stream(events, on_text):
    """Chat-completions chunks -> the non-streaming response shape (choices[0].message, usage)."""
    text, reasoning, calls, usage, finish, rid = [], [], {}, {}, None, None
    for ev in events:
        if ev.get("error"):
            raise ProviderError(f"stream error: {json.dumps(ev['error'])[:400]}")
        rid = rid or ev.get("id")
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content"):
                text.append(d["content"])
                on_text("text", d["content"])
            r = d.get("reasoning_content") or d.get("reasoning")
            if isinstance(r, str) and r:
                reasoning.append(r)
                on_text("reasoning", r)
            for t in d.get("tool_calls") or []:
                c = calls.setdefault(t.get("index", len(calls)), {"id": None, "name": "", "args": []})
                c["id"] = t.get("id") or c["id"]
                fn = t.get("function") or {}
                c["name"] += fn.get("name") or ""
                c["args"].append(fn.get("arguments") or "")
                if fn.get("name"):
                    on_text("tool", fn["name"])
            finish = ch.get("finish_reason") or finish
    msg = {"content": "".join(text)}
    if calls:
        msg["tool_calls"] = [{"id": c["id"] or f"call_{i}", "type": "function",
                              "function": {"name": c["name"], "arguments": "".join(c["args"])}}
                             for i, c in sorted(calls.items())]
    return {"id": rid, "choices": [{"message": msg, "finish_reason": finish}], "usage": usage,
            "reasoning": "".join(reasoning)}


def _anthropic_stream(events, on_text):
    """Messages-API stream events -> the non-streaming response shape (content blocks, usage)."""
    blocks, usage, stop = {}, {}, None
    for ev in events:
        t = ev.get("type")
        if t == "message_start":
            usage.update((ev.get("message") or {}).get("usage") or {})
        elif t == "content_block_start":
            b = dict(ev.get("content_block") or {})
            if b.get("type") == "tool_use":
                b["_json"] = []
                on_text("tool", b.get("name", ""))
            blocks[ev.get("index", len(blocks))] = b
        elif t == "content_block_delta":
            b = blocks.setdefault(ev.get("index", 0), {"type": "text", "text": ""})
            d = ev.get("delta") or {}
            k = d.get("type")
            if k == "text_delta":
                b["text"] = b.get("text", "") + d.get("text", "")
                on_text("text", d.get("text", ""))
            elif k == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
                on_text("reasoning", d.get("thinking", ""))
            elif k == "signature_delta":
                b["signature"] = b.get("signature", "") + d.get("signature", "")
            elif k == "input_json_delta":
                b.setdefault("_json", []).append(d.get("partial_json", ""))
        elif t == "message_delta":
            stop = (ev.get("delta") or {}).get("stop_reason") or stop
            usage.update(ev.get("usage") or {})
        elif t == "error":
            raise ProviderError(f"stream error: {json.dumps(ev.get('error'))[:400]}")
    content = []
    for _, b in sorted(blocks.items()):
        if "_json" in b:
            js = "".join(b.pop("_json"))
            try:
                b["input"] = json.loads(js) if js.strip() else {}
            except ValueError:
                b["input"] = {"_unparsed": js}
        content.append(b)
    return {"content": content, "usage": usage, "stop_reason": stop}


def _settings():
    try:
        from . import config
        return getattr(config, "PROVIDER_TIMEOUT", 300.0), getattr(config, "PROVIDER_RETRIES", 5), \
            getattr(config, "PROVIDER_BACKOFF", 2.0)
    except ImportError:
        return 300.0, 5, 2.0


# ------------------------------------------------------------------------------------------------
def _anthropic(sp, system, messages, tools, max_tokens, temperature, opts):
    out, pending = [], []

    def flush():
        if pending:
            out.append({"role": "user", "content": list(pending)})
            pending.clear()
    for m in messages:
        if m["role"] == "tool":
            pending.append({"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": str(m["content"]),
                            **({"is_error": True} if m.get("is_error") else {})})
            continue
        flush()
        if m["role"] == "assistant":
            if m.get("provider_content"):
                blocks = list(m["provider_content"])
            else:
                blocks = ([{"type": "text", "text": m["content"]}] if m.get("content") else []) + [
                    {"type": "tool_use", "id": t.id, "name": t.name, "input": t.arguments} for t in m.get("tool_calls") or []]
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no text)"}]})
        else:
            out.append({"role": "user", "content": [{"type": "text", "text": str(m["content"])}]})
    flush()
    # prompt caching: the system prompt (large, stable) and the conversation so far
    if out and out[-1]["content"]:
        out[-1]["content"][-1] = {**out[-1]["content"][-1], "cache_control": {"type": "ephemeral"}}
    body = {"model": sp.model, "max_tokens": max_tokens, "messages": out}
    if system:
        body["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    if tools:
        body["tools"] = [{"name": t["name"], "description": t.get("description", ""),
                          "input_schema": t.get("parameters") or {"type": "object", "properties": {}}} for t in tools]
    if opts.get("effort"):
        body["output_config"] = {"effort": opts["effort"]}
    # temperature: rejected by anthropic-version 2026-10-21 on every model, so it is not sent
    timeout, retries, backoff = _settings()
    hdr = {"x-api-key": _key(sp), "anthropic-version": ANTHROPIC_VERSION}
    if opts.get("on_text"):
        body["stream"] = True
        r = _anthropic_stream(_sse(f"{sp.base_url}/messages", hdr, body, opts.get("timeout", timeout),
                                   opts.get("retries", retries), opts.get("backoff", backoff)), opts["on_text"])
    else:
        r = _http("POST", f"{sp.base_url}/messages", hdr, body, timeout=opts.get("timeout", timeout),
                  retries=opts.get("retries", retries), backoff=opts.get("backoff", backoff))
    text, calls = [], []
    for b in r.get("content") or []:
        if b.get("type") == "text":
            text.append(b.get("text", ""))
        elif b.get("type") == "tool_use":
            calls.append(ToolCall(b.get("id", ""), b.get("name", ""), b.get("input") or {}))
    u = r.get("usage") or {}
    cr, cw = int(u.get("cache_read_input_tokens") or 0), int(u.get("cache_creation_input_tokens") or 0)
    usage = Usage(int(u.get("input_tokens") or 0) + cr + cw, int(u.get("output_tokens") or 0), cr, cw)
    stop = r.get("stop_reason")
    if stop == "refusal":
        det = r.get("stop_details") or {}
        text.append(f"[the model declined: {det.get('category') or 'refusal'}]")
    return Reply("\n".join(t for t in text if t), calls, usage, cost(sp, usage), r, stop)


def _openai(sp, system, messages, tools, max_tokens, temperature, opts):
    msgs = [{"role": "system", "content": system}] if system else []
    for m in messages:
        if m["role"] == "tool":
            msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": str(m["content"])})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            msgs.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": [
                {"id": t.id, "type": "function", "function": {"name": t.name, "arguments": json.dumps(t.arguments)}}
                for t in m["tool_calls"]]})
        else:
            msgs.append({"role": m["role"], "content": str(m.get("content") or "")})
    body = {"model": sp.model, "messages": msgs}
    # OpenAI's reasoning models take only max_completion_tokens; the compatible servers take max_tokens
    body["max_completion_tokens" if sp.provider == "openai" else "max_tokens"] = max_tokens
    if temperature is not None:
        body["temperature"] = temperature
    if tools:
        body["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                          "parameters": t.get("parameters") or {"type": "object", "properties": {}}}} for t in tools]
    if sp.provider == "openrouter":
        body["usage"] = {"include": True}  # OpenRouter then reports the call's real cost
    if opts.get("effort") and sp.provider in ("openai", "openrouter", "xai"):
        body["reasoning_effort"] = opts["effort"]
    if opts.get("extra_body"):   # provider-specific fields, e.g. chat_template_kwargs for local Qwen3
        body.update(opts["extra_body"])
    hdr = {}
    if _key(sp):
        hdr["authorization"] = f"Bearer {_key(sp)}"
    if sp.provider == "openrouter":
        hdr["x-title"] = "Temper"
    timeout, retries, backoff = _settings()
    if opts.get("on_text"):
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        r = _openai_stream(_sse(f"{sp.base_url}/chat/completions", hdr, body, opts.get("timeout", timeout),
                                opts.get("retries", retries), opts.get("backoff", backoff)), opts["on_text"])
    else:
        r = _http("POST", f"{sp.base_url}/chat/completions", hdr, body, timeout=opts.get("timeout", timeout),
                  retries=opts.get("retries", retries), backoff=opts.get("backoff", backoff))
    if r.get("error"):  # some gateways answer 200 with an error object
        raise ProviderError(f"{sp}: {json.dumps(r['error'])[:500]}")
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    calls = []
    for i, t in enumerate(msg.get("tool_calls") or []):
        fn = t.get("function") or {}
        a = fn.get("arguments")
        if isinstance(a, str):
            try:
                a = json.loads(a) if a.strip() else {}
            except ValueError:
                a = {"_unparsed": a}
        calls.append(ToolCall(t.get("id") or f"call_{i}", fn.get("name", ""), a if isinstance(a, dict) else {"_value": a}))
    u = r.get("usage") or {}
    det = u.get("prompt_tokens_details") or {}
    usage = Usage(int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
                  int(det.get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0))
    c = u.get("cost")
    c = float(c) if isinstance(c, (int, float)) and sp.provider == "openrouter" else cost(sp, usage)
    content = msg.get("content")
    if isinstance(content, list):  # content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return Reply(content or "", calls, usage, c, r, ch.get("finish_reason"))


def complete(spec, system, messages, tools=None, max_tokens=4096, temperature=None, **opts):
    """One chat turn (see the module doc). Extra options: effort (reasoning effort, sent only when
    given), timeout, retries, backoff, extra_body, on_text(kind, delta) -> stream the reply over SSE
    (kind: "text", "reasoning", "tool" = a tool call starts); the returned Reply is the same."""
    sp = parse(spec)
    if sp.kind != "api":
        raise ProviderError(f"{sp} is a CLI agent, not a chat API (use its proposer)")
    custom = (sp.api_key_env or "").startswith("TEMPER_CUSTOM_")   # a custom endpoint may need no key
    if sp.provider != "local" and not custom and not _key(sp):
        raise ProviderError(f"{sp.api_key_env} is not set (needed for {sp})", fatal=True)
    fn = _anthropic if PROVIDERS[sp.provider][0] == "anthropic" else _openai
    return fn(sp, system, messages, tools, max_tokens, temperature, opts)


# ------------------------------------------------------------------------------------------------
def available(spec, network=True):
    """(ok, reason) without spending money: CLI present and logged in / key present, plus (network=True)
    a models-list GET to check the key and the endpoint."""
    try:
        sp = parse(spec)
    except ValueError as e:
        return False, str(e)
    if sp.kind == "cli":
        binary = CLI[sp.provider][0]
        path = shutil.which(binary)
        if not path:
            return False, f"`{binary}` not on PATH"
        if sp.provider == "codex":
            try:
                r = subprocess.run([binary, "login", "status"], capture_output=True, text=True, timeout=20)
            except (OSError, subprocess.TimeoutExpired) as e:
                return False, f"codex login status failed: {e}"
            msg = (r.stdout + r.stderr).strip().splitlines()
            return r.returncode == 0, (msg[-1] if msg else f"exit {r.returncode}")
        return True, f"{path}"
    key = _key(sp)
    if sp.provider != "local" and not key:
        return False, f"{sp.api_key_env} not set"
    if not network:
        return True, f"{sp.api_key_env} set" if key else "no key needed"
    hdr = {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION} if sp.provider == "anthropic" else (
        {"authorization": f"Bearer {key}"} if key else {})
    try:
        r = _http("GET", f"{sp.base_url}/models", hdr, timeout=10, retries=1, backoff=1.0)
    except ProviderError as e:
        return False, str(e)[:200]
    ids = [m.get("id") for m in (r.get("data") or []) if isinstance(m, dict)]
    if ids and sp.model not in ids and not any(sp.model.endswith(i) or i.endswith(sp.model) for i in ids):
        return True, f"reachable; model {sp.model} not in its list of {len(ids)} (may still work)"
    return True, "reachable" + (f", {len(ids)} models" if ids else "")


def families():
    """Spec families for `temper providers`: (family, example spec, key env or CLI)."""
    ex = {"anthropic": "anthropic:claude-opus-5-5", "openai": "openai:gpt-5", "gemini": "gemini:gemini-2.5-pro",
          "openrouter": "openrouter:deepseek/deepseek-chat", "deepseek": "deepseek:deepseek-chat",
          "groq": "groq:llama-3.3-70b-versatile", "mistral": "mistral:mistral-large-latest", "xai": "xai:grok-4",
          "together": "together:<model>", "local": "local:<model>@http://127.0.0.1:8080/v1"}
    out = [("claude-code", "claude-code:opus", "claude CLI"), ("codex", "codex[:<model>]", "codex CLI")]
    return out + [(p, ex.get(p, f"{p}:<model>"), PROVIDERS[p][2]) for p in PROVIDERS]


def priced_models(provider):
    return {k.split(":", 1)[1]: v for k, v in _table().items() if k.startswith(provider + ":")}


# ------------------------------------------------------------------------------------------------
# User provider registry (`temper chat` /provider): custom OpenAI-compatible endpoints and keys for
# the built-in providers, kept in ~/.config/temper/providers.json (mode 0600, never logged).
# Loaded at import: a stored key fills the provider's environment variable unless the environment
# already sets it; a custom provider becomes a normal PROVIDERS entry, so parse / complete /
# available / redact treat it like a built-in one ("<name>:<model>").
REGISTRY = Path(os.environ.get("TEMPER_PROVIDERS_FILE", Path.home() / ".config/temper/providers.json"))
_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")


def _custom_env(name):
    return "TEMPER_CUSTOM_" + re.sub(r"[^A-Z0-9]", "_", name.upper()) + "_KEY"


def registry():
    try:
        r = json.loads(REGISTRY.read_text())
        return {"custom": dict(r.get("custom") or {}), "keys": dict(r.get("keys") or {})}
    except (OSError, ValueError):
        return {"custom": {}, "keys": {}}


def _save_registry(r):
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(r, f, indent=1)
    os.replace(tmp, REGISTRY)
    os.chmod(REGISTRY, 0o600)


def load_registry():
    r = registry()
    for prov, key in r["keys"].items():
        if prov in PROVIDERS and key and not os.environ.get(PROVIDERS[prov][2]):
            os.environ[PROVIDERS[prov][2]] = key
    for name, c in r["custom"].items():
        if not _NAME.fullmatch(name) or name in CLI or (name in PROVIDERS and not name.startswith("custom")
                                                       and PROVIDERS[name][2] != _custom_env(name)):
            continue
        env = _custom_env(name)
        PROVIDERS[name] = ("openai", str(c.get("base_url", "")).rstrip("/"), env)
        if c.get("api_key"):
            os.environ[env] = c["api_key"]


def add_custom(name, base_url, api_key=""):
    """Register an OpenAI-compatible endpoint as provider `name` (spec: name:<model>)."""
    name = name.strip().lower()
    if not _NAME.fullmatch(name):
        raise ValueError("name: lowercase letters, digits, - and _, starting with a letter")
    if name in CLI or (name in PROVIDERS and PROVIDERS[name][2] != _custom_env(name)):
        raise ValueError(f"{name!r} is a built-in provider; choose another name")
    if not re.match(r"https?://", base_url.strip()):
        raise ValueError("base URL must start with http:// or https:// (e.g. https://host/v1)")
    r = registry()
    r["custom"][name] = {"base_url": base_url.strip().rstrip("/"), "api_key": api_key.strip()}
    _save_registry(r)
    load_registry()
    return name


def remove_custom(name):
    r = registry()
    if r["custom"].pop(name, None) is None:
        return False
    _save_registry(r)
    PROVIDERS.pop(name, None)
    os.environ.pop(_custom_env(name), None)
    return True


def set_key(provider, api_key):
    if provider not in PROVIDERS or provider == "local":
        raise ValueError(f"unknown built-in provider {provider!r}")
    r = registry()
    r["keys"][provider] = api_key.strip()
    _save_registry(r)
    os.environ[PROVIDERS[provider][2]] = api_key.strip()


def list_models(provider, base_url=None, timeout=15):
    """Model ids from GET <base>/models of a provider (or of a local base URL)."""
    if provider == "local":
        base, key = (base_url or "").rstrip("/"), os.environ.get("LOCAL_API_KEY", "")
    else:
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}")
        proto, base, env = PROVIDERS[provider]
        base = os.environ.get(f"TEMPER_{provider.upper()}_BASE_URL", base or "").rstrip("/")
        key = os.environ.get(env, "").strip()
    hdr = {}
    if provider == "anthropic":
        hdr = {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION}
    elif key:
        hdr = {"authorization": f"Bearer {key}"}
    r = _http("GET", f"{base}/models", hdr, timeout=timeout, retries=1, backoff=1.0)
    return sorted(str(m.get("id")) for m in (r.get("data") or []) if isinstance(m, dict) and m.get("id"))


def usable_providers():
    """API providers that can be called now: key present, custom with a base URL, or local."""
    out = []
    for p, (proto, base, env) in PROVIDERS.items():
        if p == "local":
            continue
        if os.environ.get(env, "").strip() or (env.startswith("TEMPER_CUSTOM_") and base):
            out.append(p)
    return out


load_registry()

