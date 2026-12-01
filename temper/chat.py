"""temper chat: an interactive, human-steered kernel agent with Temper's hard gates, on any model.

    python -m temper chat [--target matmul_t2q_mma3] [--model SPEC] [--memory SPEC | --no-memory]

MAIN MODEL (the agent): any OpenAI-compatible chat model with tool calling, Anthropic, a custom
endpoint you add with /provider, the local llm.asm server, or Claude Code (claude-code:opus).
API models work through Temper's own sandboxed tools (read_file, grep, edit_generator,
restore_generator, run_unit_tests, run_bench, write_notes: bwrap, no network, only the worktree is
writable, the generator is the only editable file). Claude Code runs headless in the same bwrap
sandbox with its own tools.

MEMORY MODEL (optional, async): a second model that keeps a running session memory
(temper-runs/<session>/memory.md: goal, current change, experiments with numbers, dead ends, next
steps) in a background thread after every turn and every /judge. When the main model's context
grows past the limit, older turns are replaced by that memory (context compaction), and the memory
carries over when you switch the main model. The local llm.asm model can do it (/memory local
starts scripts/server.py); its calls take the GPU lock, so they never run during a benchmark.

The agent never judges itself (docs/research: KernelBench-Verified, AutoKernel): /judge runs every
Temper gate and the verdict goes back to the agent; only the human can /keep.

Commands
  /model [SPEC]        pick or show the main model      /provider   add / key / remove / list providers
  /memory [on|off|model|local|show]                     /judge  /keep  /diff  /reset  /cost  /status
  /help  /quit         Ctrl-C stops the agent's current turn (the conversation continues)

Model specs: openai:gpt-5, openrouter:vendor/model, deepseek:deepseek-chat, anthropic:<model>,
<custom-name>:<model>, local:<model>@http://127.0.0.1:8080/v1, claude-code:opus. Choices and
providers are remembered in ~/.config/temper/ (keys: providers.json, mode 0600, never logged).
"""
import argparse
import getpass
import hashlib
import json
import os
import re
import readline  # noqa: F401  (line editing + history for input())
import shutil
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request
from pathlib import Path

from . import agent, config, providers, tree
from .config import Settings
from .proposer import ClaudeProposer, render, sandbox
from .util import gpu_lock, gpu_temp, job_lock, sh

B, DIM, RED, GRN, YEL, CYA, MAG, RST = (("\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[36m",
                                         "\033[35m", "\033[0m") if sys.stdout.isatty() else ("",) * 8)
PREFS = Path(os.environ.get("TEMPER_CHAT_PREFS", Path.home() / ".config/temper/chat.json"))
LOCAL_URL = "http://127.0.0.1:8080/v1"
CONTEXT_CHARS = int(os.environ.get("TEMPER_CHAT_CONTEXT_CHARS", 240_000))   # ~60k tokens, then compact
MAX_STEPS = 40                                                               # model calls per human turn

INTERACTIVE = """INTERACTIVE SESSION. A human kernel engineer is steering you in a chat. Differences from the
brief below:
- Work in short, visible steps. After each experiment report in 2-5 lines: what you changed, the
  numbers, and what you suggest next. Then stop (answer without calling a tool) and wait for the
  human, unless they told you to keep going.
- The human may suggest ideas or constraints; follow them, say so if the evidence disagrees.
- You do NOT run the Temper judge; the human runs /judge and you will see its verdict. Your own unit
  tests and A/B benchmarks are for exploring. When a change is ready, write the notes (format in the
  brief) and say "ready for /judge".
- Never start GPU work in the background, never edit other files.
- The working directory persists across turns; the generator stays as you left it.

"""

API_SYSTEM = agent.SYSTEM.replace(
    "and call finish()\nwhen you have written the notes.",
    "and end your turn\n(answer without a tool call) to hand back to the human.") + """
This is an interactive session: when you answer without calling a tool, your turn ends and the human
replies. Keep the human informed with short reports."""
API_TOOLS = [t for t in agent.TOOLS if t["name"] != "finish"]

MEMORY_SYSTEM = """You maintain the working memory of an interactive GPU-kernel optimization session (a human
steering an agent that edits a PTX generator, runs unit tests and A/B benchmarks; a strict judge
decides wins). Rewrite the memory to include the new events. Keep it under 400 words, markdown, these
sections exactly:
## Goal and constraints
## Current change (what the generator holds now, unit-test state)
## Experiments (each: idea -> numbers -> verdict; keep every number exactly as reported)
## Dead ends (and why)
## Next steps
Facts only from the events and the old memory. Never invent experiments, results or numbers: if a
section has nothing in the events, write "none yet". Output only the memory."""

NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def ungrounded_numbers(text, sources):
    """Numbers in `text` that occur in none of `sources` (section counters and list markers aside)."""
    src = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", " ".join(sources))     # 96,974 -> 96974
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    have = set(NUM.findall(src))
    bad = []
    for ln in text.splitlines():
        body = re.sub(r"^\s*(?:(?:#+|\d+[.)]|[-*])\s*)+", "", ln)   # headings and list markers, nested
        for n in NUM.findall(body):
            if n not in have and n not in bad:
                bad.append(n)
    return bad


def short(s, n=160):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"


def prefs():
    try:
        return json.loads(PREFS.read_text())
    except (OSError, ValueError):
        return {}


def save_prefs(**kw):
    p = prefs()
    p.update(kw)
    PREFS.parent.mkdir(parents=True, exist_ok=True)
    PREFS.write_text(json.dumps(p, indent=1))


def ask(prompt, default=None, secret=False):
    d = f" [{default}]" if default not in (None, "") else ""
    try:
        v = getpass.getpass(f"  {prompt}{d}: ") if secret else input(f"  {prompt}{d}: ")
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    v = v.strip()
    return v if v else (default if default is not None else "")


def choose(title, items, allow_text=False):
    """Numbered menu; returns the chosen item, typed text (allow_text) or None."""
    if not items and not allow_text:
        return None
    print(f"  {B}{title}{RST}")
    for i, it in enumerate(items, 1):
        print(f"   {i:3d}. {it}")
    v = ask("number" + (" or text" if allow_text else ""), "")
    if v is None or v == "":
        return None
    if v.isdigit() and 1 <= int(v) <= len(items):
        return items[int(v) - 1]
    return v if allow_text else None


# ---------------------------------------------------------------- local llm.asm server

class LocalServer:
    """The llm.asm OpenAI-compatible server for local models. A running server is reused only when
    its /health server_version matches the hash of this checkout's scripts/server.py; otherwise
    (older code, another program on the port) we start our own on the next free port 8080-8099."""
    proc = None
    url = LOCAL_URL

    @staticmethod
    def my_version():
        try:
            return hashlib.sha256((config.ROOT / "scripts/server.py").read_bytes()).hexdigest()[:16]
        except OSError:
            return None

    @staticmethod
    def health(url):
        try:
            with urllib.request.urlopen(url.rsplit("/v1", 1)[0] + "/health", timeout=2) as r:
                return json.loads(r.read().decode())
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def up(url=None):
        try:
            return providers.list_models("local", url or LocalServer.url, timeout=3)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def port_free(port):
        with socket.socket() as sk:
            try:
                sk.bind(("127.0.0.1", port))
                return True
            except OSError:
                return False

    @classmethod
    def ensure(cls, logdir, need_mb=None):
        if cls.proc and cls.proc.poll() is None:
            ids = cls.up(cls.url)
            if ids:
                return ids[0]
        mine = cls.my_version()
        port = None
        for p in range(8080, 8100):
            url = f"http://127.0.0.1:{p}/v1"
            h = cls.health(url)
            if h is not None and "server_version" not in h:
                continue                       # another program's server (e.g. llama.cpp on 8090)
            if h is not None:
                if mine and h.get("server_version") == mine:
                    ids = cls.up(url)
                    if ids:
                        cls.url = url
                        return ids[0]
                print(f"{YEL}port {p}: an llm.asm server running "
                      f"{'older code' if h.get('server_version') != mine else 'an unreachable model list'}; "
                      f"not reused{RST}")
                continue
            if cls.port_free(p):
                port = p
                break
        if port is None:
            print(f"{RED}no free port in 8080-8099 for the local server{RST}")
            return None
        free = gpu_free_mb()
        if need_mb and free is not None and free < need_mb:
            print(f"{RED}not enough GPU memory for the llm.asm server: ~{need_mb} MiB needed, {free} MiB free "
                  f"(another model holds the GPU){RST}")
            return None
        # int8 KV cache: the 16K context (the agent brief alone is ~9K tokens) fits in ~1 GB of VRAM
        gpu_bin = next((b for d in (config.ROOT, config.HOME / "LLM/llm.asm") for b in
                        (d / "build/asm-llm-gpu-kv8", d / "build/asm-llm-gpu") if b.exists()), None)
        if not gpu_bin or not config.MODEL.exists():
            print(f"{RED}no GPU build or model for the local server ({config.MODEL}){RST}")
            return None
        cls.url = f"http://127.0.0.1:{port}/v1"
        print(f"{DIM}starting llm.asm server on {cls.url} ({gpu_bin.name}, 1 engine, 16K context)…{RST}")
        log = open(Path(logdir) / "local-server.log", "w")
        cls.proc = subprocess.Popen([config.PY, "scripts/server.py", "--model", str(config.MODEL), "--tokenizer",
                                     str(config.TOKENIZER), "--bin", str(gpu_bin), "--port", str(port), "--engines",
                                     "1", "--ctx", "16384", "--model-name", "tb17"], cwd=config.ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        for _ in range(120):
            time.sleep(1)
            ids = cls.up(cls.url)
            if ids:
                return ids[0]
            if cls.proc.poll() is not None:
                break
        print(f"{RED}local server did not start; see {log.name}{RST}")
        return None

    @classmethod
    def spec(cls, logdir, need_mb=None):
        mid = cls.ensure(logdir, need_mb)
        return f"local:{mid}@{cls.url}" if mid else None

    @classmethod
    def stop(cls):
        if cls.proc and cls.proc.poll() is None:
            os.killpg(cls.proc.pid, signal.SIGTERM)
            try:
                cls.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(cls.proc.pid, signal.SIGKILL)
        cls.proc = None


# ---------------------------------------------------------------- local models (catalog)

# Local models asmcode / Temper can start on the GPU. "launcher": a script serving an OpenAI API at
# "url" (started on demand, stopped on exit if we started it); None = the llm.asm server (LocalServer).
LOCAL_MODELS = [
    {"id": "bonsai-2.5-27b", "title": "Ternary Bonsai 2.5 27B", "engine": "llama.cpp (PrismML)",
     "url": "http://127.0.0.1:8090/v1",
     "launcher": Path(__file__).resolve().parent.parent / "asmcode/local/serve-bonsai-27b.sh",   # checkout or install
     "weights": Path(os.environ.get("BONSAI_GGUF", config.HOME / "LLM/models-gguf/bonsai-2.5-27b/"
                                    "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")),
     "vram_mb": 7600, "note": "best local model; one server serves main model and memory together"},
    {"id": "tb17", "title": "Ternary Bonsai 1.7B", "engine": "llm.asm", "url": None, "launcher": None,
     "weights": config.MODEL, "vram_mb": 1200, "note": "small and fast; often writes ungrounded memory drafts"},
]
_STARTED = {}   # url -> Popen of the servers we started


def gpu_free_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except Exception:  # noqa: BLE001
        return None


def base_url(spec):
    try:
        return (providers.parse(spec).base_url or "").rstrip("/") or None
    except (ValueError, AttributeError):
        return None


def local_entry(spec):
    """The catalog entry whose server a spec points at (any provider, matched by URL), or None."""
    url = base_url(spec)
    return next((m for m in LOCAL_MODELS if m["url"] and m["url"] == url), None)


def ensure_model(m, logdir):
    """local:<id>@<url> spec of a running server for catalog entry m (started if needed), else None."""
    if m["launcher"] is None:
        return LocalServer.spec(logdir, need_mb=m["vram_mb"])
    ids = LocalServer.up(m["url"])
    if ids:
        return f"local:{ids[0]}@{m['url']}"
    if not m["weights"].exists() or not m["launcher"].exists():
        print(f"{RED}{m['title']}: weights or launcher missing ({m['weights'].name}){RST}")
        return None
    port = int(m["url"].split(":")[2].split("/")[0])
    if not LocalServer.port_free(port):
        print(f"{RED}port {port} is taken by another program; {m['title']} cannot start{RST}")
        return None
    free = gpu_free_mb()
    if free is not None and free < m["vram_mb"]:
        print(f"{RED}{m['title']} needs ~{m['vram_mb']} MiB of GPU memory, {free} MiB free "
              f"(stop the other local model first){RST}")
        return None
    print(f"{DIM}starting {m['title']} ({m['engine']}) on {m['url']}…{RST}", flush=True)
    log = open(Path(logdir) / f"{m['id']}-server.log", "w")
    p = subprocess.Popen([str(m["launcher"])], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    _STARTED[m["url"]] = p
    t0 = time.time()
    while time.time() - t0 < 180:
        time.sleep(1)
        ids = LocalServer.up(m["url"])
        if ids:
            print(f"{DIM}{m['title']} ready in {time.time() - t0:.0f} s{RST}")
            return f"local:{ids[0]}@{m['url']}"
        if p.poll() is not None:
            break
    print(f"{RED}{m['title']} did not start; see {log.name}{RST}")
    _stop(p)
    _STARTED.pop(m["url"], None)
    return None


def _stop(p):
    if p and p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def stop_local():
    """Stop every local server this process started (servers that were already running stay)."""
    LocalServer.stop()
    for url in list(_STARTED):
        _stop(_STARTED.pop(url))


def local_choices(purpose="main", main_spec=None):
    """[(entry, usable, label)] for the local-model picker, best first, with a plain-language status."""
    shared = base_url(main_spec) if main_spec and purpose != "main" else None
    free = gpu_free_mb()
    out = []
    for i, m in enumerate(LOCAL_MODELS):
        need = m["vram_mb"]
        if not m["weights"].exists():
            ok, st = False, f"{RED}not downloaded{RST}"
        elif m["url"] and m["url"] == shared:
            ok, st = True, f"{GRN}shares the main model's server · no extra GPU memory{RST}"
        elif (m["url"] and LocalServer.up(m["url"])) or (m["launcher"] is None and LocalServer.proc
                                                         and LocalServer.proc.poll() is None):
            ok, st = True, f"{GRN}already running{RST}"
        elif free is not None and free < need:
            ok, st = False, f"{RED}won't fit: needs {need / 1024:.1f} GB of GPU memory, {free / 1024:.1f} GB free{RST}"
        else:
            ok, st = True, f"starts when chosen · uses {need / 1024:.1f} GB of GPU memory"
        tag = f"{GRN}★ recommended{RST}  " if i == 0 else ""
        name = f"{B}{m['title']}{RST}" if ok else f"{DIM}{m['title']}{RST}"
        out.append((m, ok, f"{name}  {tag}{st}\n      {DIM}{m['engine']} · {m['note']}{RST}"))
    return out


def pick_local(logdir, purpose="main", main_spec=None):
    """Choose a local model -> spec (its server started if needed) or None."""
    rows = local_choices(purpose, main_spec)
    labels = [r[2] for r in rows]
    c = choose(f"{purpose.capitalize()} model: choose a local model (runs on your GPU)", labels)
    if c is None:
        return None
    m, ok, label = rows[labels.index(c)]
    if not ok:
        print(f"  {RED}{m['title']} can't be used now:{RST} {label.split(chr(10))[0].split('  ', 1)[-1]}")
        return None
    return ensure_model(m, logdir)


def model_label(spec, short=False):
    """'Ternary Bonsai 2.5 27B (local)' for a local catalog model, else the spec itself."""
    if not spec:
        return "none"
    m = local_entry(spec)
    if m is None and is_local(spec):
        try:
            mid = providers.parse(spec).model
        except ValueError:
            mid = None
        m = next((e for e in LOCAL_MODELS if e["id"] == mid), None)
    if m is None:
        return spec
    t = m["title"].replace("Ternary ", "") if short else m["title"]
    return f"{t} (local)"


def refresh_local(spec, logdir):
    """A saved spec for a local model points at a running, verified server (started if needed)."""
    if not spec:
        return spec
    m = local_entry(spec)
    if m:                                   # e.g. local:bonsai-2.5-27b@... or a custom provider on its URL
        got = ensure_model(m, logdir)
        return spec if (got and not is_local(spec)) else (got or spec)
    if not is_local(spec):
        return spec
    return LocalServer.spec(logdir) or spec


def is_local(spec):
    try:
        sp = providers.parse(spec)
    except ValueError:
        return False
    return sp.provider == "local" and (sp.base_url or "").startswith(("http://127.0.0.1", "http://localhost"))


# ---------------------------------------------------------------- model / provider menus

CLI_MODELS = {"claude-code": ["claude-code:opus", "claude-code:sonnet", "claude-code:haiku"],
              "codex": ["codex", "codex:<type a model>"]}


def synced_clis(clis=("claude-code", "codex")):
    """Agent CLIs that are installed and logged in -> {name: reason}."""
    out = {}
    for c in clis:
        ok, why = providers.available(c, network=False)
        if ok:
            out[c] = why
    return out


def pick_model(logdir=None, purpose="main", allow_cli=True, clis=("claude-code",), main_spec=None):
    """Interactive model choice -> spec string or None."""
    usable = providers.usable_providers()
    opts = [f"{p}  (fetch its model list)" for p in usable]
    opts.append("local model (Bonsai 2.5 27B via llama.cpp, Bonsai 1.7B via llm.asm; started on the GPU if needed)")
    if allow_cli:
        for c in synced_clis(clis):
            opts += [f"{m}  (synced: your {c} login)" for m in CLI_MODELS[c]]
    opts += ["type a model spec", "add a provider first (/provider)"]
    if not usable:
        print(f"  {YEL}no API provider configured yet: add one (custom OpenAI-compatible URL + key) or set a key{RST}")
    c = choose(f"{purpose} model", opts)
    if c is None:
        return None
    if c.startswith("add a provider"):
        got = provider_menu(clis if allow_cli else ())
        return got or pick_model(logdir, purpose, allow_cli, clis, main_spec)
    if c == "type a model spec":
        return ask("spec (e.g. openrouter:qwen/qwen3-coder, mylab:my-model, local:m@http://host:8080/v1)") or None
    if c.startswith("local model"):
        return pick_local(logdir or config.RUNS, purpose, main_spec)
    if "(synced:" in c:
        spec = c.split()[0]
        if spec == "codex:<type":
            m = ask("codex model (e.g. gpt-5-codex)")
            return f"codex:{m}" if m else None
        return spec
    prov = c.split()[0]
    try:
        ids = providers.list_models(prov)
    except Exception as e:  # noqa: BLE001
        print(f"  {RED}cannot list models: {short(providers.redact(e), 200)}{RST}")
        m = ask(f"model name for {prov}")
        return f"{prov}:{m}" if m else None
    if len(ids) > 30:
        f = ask(f"{len(ids)} models; filter (substring, empty = all)", "")
        if f:
            ids = [i for i in ids if f.lower() in i.lower()]
    m = choose(f"{prov} models", ids[:200], allow_text=True)
    return f"{prov}:{m}" if m else None


def provider_menu(clis=("claude-code", "codex")):
    """Returns a model spec when the user synced a CLI and picked its model, else None."""
    items = ["add a custom OpenAI-compatible provider (base URL + API key)",
             "set the API key of a built-in provider", "remove a custom provider", "list providers"]
    if clis:
        items.insert(0, "sync a logged-in agent CLI (" + " / ".join(clis) + ")")
    c = choose("providers", items)
    if c is None:
        return None
    if c.startswith("sync"):
        found = synced_clis(clis)
        for cli in clis:
            ok = cli in found
            print(f"   {GRN + 'synced ' if ok else DIM + 'missing'}{RST} {cli:12s} {DIM}"
                  f"{found.get(cli) or 'not installed or not logged in (run: ' + cli.split('-')[0] + ' login)'}{RST}")
        models = [m for cli in found for m in CLI_MODELS[cli]]
        m = choose("use one as the main model now? (empty = no)", models)
        if m == "codex:<type a model>":
            t = ask("codex model (e.g. gpt-5-codex)")
            return f"codex:{t}" if t else None
        return m
    if c.startswith("add"):
        name = ask("name (used as <name>:<model>)")
        url = ask("base URL (e.g. https://api.example.com/v1)")
        key = ask("API key (hidden; empty if none)", secret=True)
        if not name or not url:
            return
        try:
            providers.add_custom(name, url, key or "")
        except ValueError as e:
            print(f"  {RED}{e}{RST}")
            return
        try:
            ids = providers.list_models(name.strip().lower())
            print(f"  {GRN}added {name}: {len(ids)} models{RST} {DIM}{', '.join(ids[:8])}{'…' if len(ids) > 8 else ''}{RST}")
        except Exception as e:  # noqa: BLE001
            print(f"  {YEL}added {name}, but listing models failed: {short(providers.redact(e), 200)}{RST}")
    elif c.startswith("set"):
        builtin = [p for p, v in providers.PROVIDERS.items() if p != "local" and not v[2].startswith("TEMPER_CUSTOM_")]
        p = choose("provider", builtin)
        if p:
            key = ask(f"{p} API key (hidden)", secret=True)
            if key:
                providers.set_key(p, key)
                print(f"  {GRN}key saved for {p}{RST}")
    elif c.startswith("remove"):
        custom = list(providers.registry()["custom"])
        p = choose("custom provider", custom)
        if p and providers.remove_custom(p):
            print(f"  removed {p}")
    else:
        reg = providers.registry()
        for p, (proto, base, env) in providers.PROVIDERS.items():
            if p == "local":
                continue
            has = bool(os.environ.get(env, "").strip())
            tag = "custom" if env.startswith("TEMPER_CUSTOM_") else "built-in"
            print(f"   {GRN + 'ready' if has or tag == 'custom' else DIM + 'no key'}{RST}  {p:12s} {tag:8s} {DIM}{base}{RST}")
        print(f"   {DIM}keys stored in {providers.REGISTRY} ({len(reg['keys'])} built-in, {len(reg['custom'])} custom){RST}")


# ---------------------------------------------------------------- printing (shared by both brains)

class Out:
    def __init__(self, session):
        self.s = session

    def text(self, t):
        if t.strip():
            print(f"{CYA}agent{RST} " + textwrap.indent(t.strip(), "      ").lstrip())
            self.s.event(f"AGENT: {short(t, 1200)}")

    def tool(self, name, what):
        print(f"  {MAG}⏵ {name}{RST} {DIM}{short(what, 150)}{RST}")
        self.s.event(f"TOOL {name}: {short(what, 300)}")

    def result(self, body, err=False):
        lines = [ln for ln in str(body or "").splitlines() if ln.strip()]
        mark = f"{RED}✗{RST}" if err else f"{GRN}↳{RST}"
        tail = lines[-2:] if lines else ["(no output)"]
        print(f"    {mark} {DIM}{short(' / '.join(tail), 150)}" + (f"  [{len(lines)} lines]" if len(lines) > 2 else "") + RST)
        self.s.event(f"RESULT{' (error)' if err else ''}: {short(' / '.join(lines[-6:]), 600)}")

    def footer(self, cost, steps, secs):
        s = self.s
        print(f"{DIM}  turn ${cost:.2f} · session ${s.cost:.2f} of ${s.a.max_cost:.2f} · {steps} steps · {secs:.0f} s"
              + ("" if s.priced else " · cost unknown for this model") + RST)


# ---------------------------------------------------------------- brains

class ApiBrain:
    """Any providers.complete() model, with Temper's sandboxed tools; conversation kept here."""

    def __init__(self, spec, s, messages=None):
        self.spec, self.sp, self.s = spec, providers.parse(spec), s
        self.messages = messages or []
        self.tools = agent.Workspace(s.ws, s.task(), [s.run.dir / "secret"])
        self.tools.start_text = s.base_gen

    def rebase(self):
        self.tools.task = self.s.task()
        self.tools.start_text = self.s.base_gen

    def size(self):
        return len(json.dumps(self.messages, default=str))

    def compact(self):
        if self.size() <= CONTEXT_CHARS or len(self.messages) < 6:
            return
        mem = self.s.memory.wait_text(90)
        keep, acc, cut = CONTEXT_CHARS // 3, 0, len(self.messages)
        for i in range(len(self.messages) - 1, 0, -1):
            acc += len(json.dumps(self.messages[i], default=str))
            if acc > keep:
                break
            if self.messages[i].get("human"):
                cut = i
        if cut >= len(self.messages) - 1:
            return
        note = mem or "(memory model off: older turns were dropped without a summary)"
        head = {"role": "user", "human": True, "content": self.s.brief() + "\n\n[SESSION MEMORY: older turns of this "
                "conversation were compacted into this summary]\n" + note}
        before = self.size()
        self.messages = [head, {"role": "assistant", "content": "Understood; continuing from the session memory."}] \
            + self.messages[cut:]
        print(f"{DIM}  context compacted: {before // 1000}k -> {self.size() // 1000}k chars "
              f"({'with' if mem else 'without'} session memory){RST}")

    def turn(self, msg, budget):
        out = self.s.out
        first = not self.messages
        self.messages.append({"role": "user", "human": True,
                              "content": (self.s.brief() + "\n\nHUMAN: " + msg) if first else msg})
        spent, steps, t0 = 0.0, 0, time.time()
        try:
            while steps < MAX_STEPS:
                self.compact()
                r = providers.complete(self.sp, API_SYSTEM, self.messages, tools=API_TOOLS,
                                       max_tokens=config.AGENT_MAX_TOKENS)
                steps += 1
                spent += r.cost_usd
                self.s.cost += r.cost_usd
                m = {"role": "assistant", "content": r.text, "tool_calls": r.tool_calls}
                if self.sp.provider == "anthropic" and r.raw.get("content"):
                    m["provider_content"] = r.raw["content"]
                self.messages.append(m)
                out.text(r.text)
                if not r.tool_calls:
                    break
                for c in r.tool_calls:
                    a = c.arguments
                    what = a.get("path") or a.get("pattern") or a.get("kernel") or (
                        f"-{len(str(a.get('old', '')).splitlines())} +{len(str(a.get('new', '')).splitlines())} lines"
                        if c.name == "edit_generator" else "")
                    out.tool(c.name, what)
                    res, err = self.tools.call(c.name, a)
                    out.result(res, err)
                    self.messages.append({"role": "tool", "tool_call_id": c.id, "content": res, "is_error": err})
                if spent >= budget:
                    print(f"{YEL}  turn budget ${budget:.2f} reached; tell it to continue if you want{RST}")
                    break
            else:
                print(f"{YEL}  {MAX_STEPS} steps in one turn; tell it to continue if you want{RST}")
        except KeyboardInterrupt:
            self._close_open_calls("interrupted by the human")
            print(f"\n{YEL}turn stopped (the conversation continues){RST}")
        except providers.ProviderError as e:
            self._close_open_calls("API error")
            print(f"{RED}  API error: {short(e, 400)}{RST}")
        out.footer(spent, steps, time.time() - t0)

    def _close_open_calls(self, why):
        """Every tool call of the last assistant message needs a result, or the next request fails."""
        for i in range(len(self.messages) - 1, -1, -1):
            m = self.messages[i]
            if m["role"] == "assistant":
                done = {x.get("tool_call_id") for x in self.messages[i + 1:] if x["role"] == "tool"}
                for c in m.get("tool_calls") or []:
                    if c.id not in done:
                        self.messages.append({"role": "tool", "tool_call_id": c.id, "content": f"({why})", "is_error": True})
                return


class ClaudeBrain:
    """Claude Code headless in the bwrap sandbox; the CLI keeps the conversation (--resume)."""

    def __init__(self, spec, s):
        self.spec, self.s = spec, s
        self.model = spec.split(":", 1)[1] if ":" in spec else "opus"
        self.sid = None

    def rebase(self):
        pass

    def turn(self, msg, budget):
        s, out = self.s, self.s.out
        prompt = msg if self.sid else s.brief() + (("\n\n[SESSION MEMORY]\n" + s.memory.text) if s.memory.text else "") \
            + "\n\nHUMAN: " + msg
        cmd = sandbox(s.ws, ClaudeProposer.STATE, [s.run.dir / "secret"]) + [
            "claude", "-p", prompt, "--permission-mode", "bypassPermissions", "--model", self.model,
            "--max-budget-usd", f"{budget:.2f}", "--output-format", "stream-json", "--verbose"]
        if self.sid:
            cmd += ["--resume", self.sid]
        t0, turn_cost, steps = time.time(), 0.0, 0
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        try:
            for line in p.stdout:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                t = ev.get("type")
                if ev.get("session_id"):
                    self.sid = ev["session_id"]
                if t == "assistant":
                    for c in ev.get("message", {}).get("content", []):
                        if c.get("type") == "text":
                            out.text(c.get("text", ""))
                        elif c.get("type") == "tool_use":
                            i = c.get("input", {})
                            what = i.get("command") or i.get("file_path") or i.get("pattern") or i.get("description") or i
                            out.tool(c.get("name"), what)
                elif t == "user":
                    for c in ev.get("message", {}).get("content", []):
                        if isinstance(c, dict) and c.get("type") == "tool_result":
                            body = c.get("content")
                            if isinstance(body, list):
                                body = " ".join(x.get("text", "") for x in body if isinstance(x, dict))
                            out.result(body, c.get("is_error"))
                elif t == "result":
                    turn_cost = float(ev.get("total_cost_usd") or 0.0)
                    steps = ev.get("num_turns", 0)
                    if ev.get("is_error"):
                        print(f"{RED}  {short(ev.get('result') or ev.get('subtype'), 300)}{RST}")
            p.wait()
        except KeyboardInterrupt:
            os.killpg(p.pid, signal.SIGINT)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
            print(f"\n{YEL}turn stopped (the conversation continues){RST}")
        if p.returncode not in (0, None, -2) and not self.sid:
            print(f"{RED}claude exited {p.returncode}: {short(p.stderr.read(), 400)}{RST}")
        s.cost += turn_cost
        out.footer(turn_cost, steps, time.time() - t0)


def make_brain(spec, s, old=None):
    sp = providers.parse(spec)
    if sp.kind == "cli":
        if sp.provider != "claude-code":
            raise ValueError("of the CLI agents only claude-code works in chat; use an API model for others")
        return ClaudeBrain(spec, s)
    msgs = old.messages if isinstance(old, ApiBrain) else None
    b = ApiBrain(spec, s, msgs)
    if old is not None and msgs is None and s.memory.text:
        b.messages = [{"role": "user", "human": True, "content": s.brief() + "\n\n[SESSION MEMORY: the session "
                       "continues with you as the new model]\n" + s.memory.text},
                      {"role": "assistant", "content": "Understood; continuing from the session memory."}]
    return b


# ---------------------------------------------------------------- memory model

class Memory:
    def __init__(self, s, spec, on):
        self.s, self.spec, self.on = s, spec, bool(on and spec)
        self.path = s.run.dir / "memory.md"
        self.text = ""
        self.pending = []
        self.lock = threading.Lock()
        self.thread = None
        self.cost = 0.0
        self.updates = 0
        self.rejected = 0
        self.error = None

    def feed(self, events):
        if not self.on or not events:
            return
        with self.lock:
            self.pending.extend(events)
            if self.thread and self.thread.is_alive():
                return
            self.thread = threading.Thread(target=self._work, daemon=True)
            self.thread.start()

    def _work(self):
        while True:
            with self.lock:
                ev, self.pending = self.pending, []
            if not ev:
                return
            try:
                self._update(ev)
            except Exception as e:  # noqa: BLE001 - never disturb the chat
                self.error = short(providers.redact(e), 200)

    def _update(self, events):
        user = (f"OLD MEMORY:\n{self.text or '(empty)'}\n\nNEW EVENTS (oldest first):\n"
                + "\n".join(events)[-24000:])
        kw = {}
        if is_local(self.spec):
            kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        call = lambda: providers.complete(self.spec, MEMORY_SYSTEM, [{"role": "user", "content": user}],  # noqa: E731
                                          max_tokens=1200, temperature=0.2, **kw)
        if is_local(self.spec):
            with gpu_lock():   # the local model uses the GPU: never during a benchmark or test
                r = call()
        else:
            r = call()
        txt = re.sub(r"<think>.*?</think>", "", r.text or "", flags=re.S).strip()
        bad = ungrounded_numbers(txt, [self.text, *events]) if txt else ["(empty)"]
        if bad:
            # grounding check (like `temper consolidate`): a memory with invented numbers is worse than
            # none. Keep the old memory and append the raw events instead.
            self.rejected += 1
            self.error = f"update rejected: numbers not in the session ({', '.join(bad[:6])}); kept a plain event log"
            log = "\n".join(f"- {short(e, 240)}" for e in events[-12:])
            txt = (self.text.split("\n## Recent events (unsummarized)")[0].rstrip() + "\n\n" if self.text else "") \
                + "## Recent events (unsummarized)\n" + log
        else:
            self.error = None
        self.text = txt
        self.path.write_text(txt + "\n")
        self.updates += 1
        self.cost += r.cost_usd
        self.s.cost += r.cost_usd

    def wait_text(self, timeout=60):
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout)
        return self.text


# ---------------------------------------------------------------- session

class Session:
    def __init__(self, a, main_spec, mem_spec, mem_on):
        self.a, self.target = a, a.target
        print(f"{DIM}starting session (FP32 reference build, current timing of {a.target})…{RST}", flush=True)
        from .loop import Run      # the kernel judge (numpy); asmcode imports this module without it
        self.run = Run(f"chat-{a.target}", Settings(), base_rev=a.base_rev)
        self.ws = tree.add(self.run.dir / "chat-ws", self.run.head())
        self.base_gen = (self.ws / config.GEN).read_text()
        self.cost, self.n, self.last, self.pending = 0.0, 0, None, None
        self.started = time.time()
        self.history, self._events = [], []
        self.out = Out(self)
        with job_lock(f"temper chat {self.run.id}: base timing"):
            self.base_line = self.run.base_line(a.target)
        self.memory = Memory(self, mem_spec, mem_on)
        self.set_main(main_spec)
        self.run.log(f"chat session, main {main_spec}, memory {mem_spec if self.memory.on else 'off'}")

    # -- model
    def set_main(self, spec, old=None):
        self.brain = make_brain(spec, self, old)
        self.main = spec
        try:
            self.priced = providers.parse(spec).kind == "cli" or providers.price(spec) is not None
        except ValueError:
            self.priced = False

    def task(self):
        return {"target": self.target, "flavor": "invariant", "base_line": self.base_line,
                "tol": self.run.s.tol_rel.get(self.target, 1e-5), "base_ref": self.run.head(),
                "history": "\n".join(self.history) or "(none)"}

    def brief(self):
        text = render(self.task())
        text = text.replace("Try a GENERAL optimization", "Any technique is allowed; for example a GENERAL optimization", 1)
        return INTERACTIVE + text

    def event(self, line):
        self._events.append(line)

    def flush_memory(self):
        ev, self._events = self._events, []
        self.memory.feed(ev)

    # -- agent turn
    def turn(self, msg):
        left = self.a.max_cost - self.cost
        if left < 0.05 and self.priced:
            print(f"{RED}session budget spent (${self.cost:.2f} of ${self.a.max_cost:.2f}); raise --max-cost{RST}")
            return
        if self.pending:
            msg, self.pending = self.pending + "\n\n" + msg, None
        self.event(f"HUMAN: {short(msg, 1200)}")
        with open(self.run.dir / "chat-transcript.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "human": msg, "main": self.main}) + "\n")
        self.brain.turn(msg, min(self.a.turn_budget, max(left, 0.05)))
        self.flush_memory()

    # -- commands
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
                "provider": "chat", "model": self.main, "spec": f"{self.main} (chat)"}
        cdir, cws = self.run.workspace(cid, head)
        (cws / config.GEN).write_text((self.ws / config.GEN).read_text())
        print(f"{DIM}judging {cid} with every gate (a win also gets the 120-prompt check; several minutes)…{RST}")
        t0 = time.time()
        with job_lock(f"temper chat {self.run.id}: judge {cid}"):
            v = self.run.judge_proposal(cid, cws, head, prop, {"target": self.target, "flavor": "chat"})
            if v.get("win"):
                self.run.judge.confirm(v)
                (cdir / "verdict.json").write_text(json.dumps(v, indent=1, default=str))
        self.last = v
        self.run.reflect(v)
        for g in v.get("gates", []):
            extra = ", ".join(f"{k}={g[k]}" for k in g if k not in ("gate", "ok", "kernels", "tail"))
            print(f"  {GRN + 'PASS' if g.get('ok') else RED + 'FAIL'}{RST} {g['gate']:10s} {DIM}{short(extra, 120)}{RST}")
        kb = ", ".join(f"{k} x{b['median_ratio']:.3f}" for k, b in (v.get("kernel_bench") or {}).items())
        e2e = ", ".join(f"{k} x{m['ratio']:.3f}" for k, m in (v.get("e2e") or {}).items())
        print(f"  kernels: {kb or '-'}\n  end-to-end: {e2e or '-'}")
        verdict = "WIN" if v.get("win") else v.get("decision") or f"rejected at {v.get('failed')}"
        print(f"  {B}{GRN if v.get('win') else RED}{verdict}{RST} {DIM}({time.time() - t0:.0f} s){RST}"
              + (f"  {B}/keep{RST} to commit it" if v.get("win") else ""))
        self.history.append(f"- {cid}: {verdict}; kernels {kb or '-'}")
        self.pending = (f"[Temper judge on your current change ({cid})]: {verdict}. kernels: {kb or '-'}. "
                        f"end-to-end: {e2e or '-'}. Failed gate: {v.get('failed') or 'none'}.")
        self.event("JUDGE " + self.pending)
        self.flush_memory()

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
        self.base_gen = (self.ws / config.GEN).read_text()
        self.brain.rebase()
        print(f"{GRN}kept {v['id']} on {self.run.branch}{RST} {DIM}(promote later: temper promote {self.run.id}){RST}")
        self.pending = f"[Your change {v['id']} was kept; it is the new base. Continue from it.]"
        self.event("KEPT " + v["id"])

    def status(self):
        t = gpu_temp()
        m = self.memory
        print(f"  session {self.run.id}  target {self.target}\n"
              f"  main {self.main}   memory {m.spec if m.on else 'off'}"
              + (f" ({m.updates} updates, {m.rejected} rejected as ungrounded, ${m.cost:.2f})" if m.on else "") + (f"  {RED}{m.error}{RST}" if m.error else "")
              + f"\n  spend ${self.cost:.2f} of ${self.a.max_cost:.2f}  judged {self.n}  "
              f"kept {sum(1 for r in self.run.results if r.get('kept'))}  GPU {t if t is not None else '?'} °C\n"
              f"  base: {self.base_line}")

    def memory_cmd(self, arg):
        m = self.memory
        if arg in ("on", "off"):
            if arg == "on" and not m.spec:
                spec = pick_model(self.run.dir, "memory", allow_cli=False, main_spec=self.main)
                if not spec:
                    return
                m.spec = spec
            m.on = arg == "on"
            save_prefs(memory=m.spec, memory_on=m.on)
            print(f"  memory {'on: ' + m.spec if m.on else 'off'}")
        elif arg == "model":
            spec = pick_model(self.run.dir, "memory", allow_cli=False, main_spec=self.main)
            if spec:
                m.spec, m.on = spec, True
                save_prefs(memory=spec, memory_on=True)
                print(f"  memory on: {spec}")
        elif arg == "local":
            spec = pick_local(self.run.dir, "memory", self.main)
            if spec:
                m.spec, m.on = spec, True
                save_prefs(memory=m.spec, memory_on=True)
                print(f"  memory on: {m.spec} {DIM}(runs only while it holds the GPU lock){RST}")
        else:
            print(f"  memory {'on: ' + m.spec if m.on else 'off'}  {m.updates} updates ({m.rejected} rejected as ungrounded)  ${m.cost:.2f}"
                  + (f"  {RED}last error: {m.error}{RST}" if m.error else "")
                  + f"\n  /memory on|off|model|local\n")
            print(m.wait_text(5) or "  (empty)")

    def close(self):
        if self.memory.on:
            self.flush_memory()
            self.memory.wait_text(120)
        rep = {"id": self.run.id, "target": self.target, "cost_usd": round(self.cost, 4), "mode": "chat",
               "main": self.main, "memory": self.memory.spec if self.memory.on else None,
               "minutes": round((time.time() - self.started) / 60, 1),
               "results": [{k: r.get(k) for k in ("id", "win", "kept", "decision", "failed", "score")}
                           for r in self.run.results]}
        (self.run.dir / "report.json").write_text(json.dumps(rep, indent=1, default=str))
        tree.remove(self.ws)
        self.run.close()
        stop_local()
        kept = [r for r in self.run.results if r.get("kept")]
        print(f"session closed: ${self.cost:.2f}, {self.n} judged, {len(kept)} kept"
              + (f" on {self.run.branch}; promote: temper promote {self.run.id}" if kept else ""))


TARGET_INFO = {
    "matmul_t2q_mma3": "prefill matmul (tensor cores) · one win kept (x1.03); ~29% of int8 peak",
    "matmul_t2q_glu": "prefill fused gate/up + SiLU matmul · never searched",
    "attn_prefill_tcq": "prefill attention, FP32 KV (FA2 tensor cores) · never searched",
    "attn_prefill_tcq8": "prefill attention, int8 KV · never searched",
    "matvec_t2q": "decode matvec · ~26 attempts, near the DRAM limit (little headroom)",
}


def pick_target():
    from .judge import AFFECTS
    names = list(AFFECTS)
    lessons_dir = config.LESSONS
    rows = []
    for k in names:
        slug = k.replace("_", "-")
        n = sum(1 for f in lessons_dir.glob("*.md") if slug in f.name) if lessons_dir.exists() else 0
        rows.append(f"{k:18s} {DIM}{TARGET_INFO.get(k, '')} · {n} lessons{RST}")
    c = choose("which kernel? (Temper can judge these)", rows)
    return c.split()[0] if c else None


HELP = f"""{B}commands{RST}  /model [SPEC]  /provider  /memory [on|off|model|local]  /judge  /keep  /diff  /reset
          /cost  /status  /help  /quit      anything else goes to the agent; Ctrl-C stops its turn"""


def main(argv=None):
    ap = argparse.ArgumentParser(prog="temper chat", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", help="kernel to optimize (default: ask)")
    ap.add_argument("--model", help="main model spec (default: the last one used; asks if none)")
    ap.add_argument("--memory", help="memory model spec (turns memory on)")
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--max-cost", type=float, default=10.0, help="USD cap for the whole session")
    ap.add_argument("--turn-budget", type=float, default=3.0, help="USD cap per agent turn")
    ap.add_argument("--base-rev", default="HEAD")
    a = ap.parse_args(argv)
    if not shutil.which("bwrap"):
        print("needs bwrap on PATH (the agent's sandbox)")
        return 2
    if not a.target:
        a.target = pick_target()
        if not a.target:
            return 1
    p = prefs()
    main_spec = a.model or p.get("main")
    if not main_spec:
        print(f"{B}temper chat{RST}: choose the main model (the agent)")
        main_spec = pick_model(config.RUNS, "main")
        if not main_spec:
            return 1
    try:
        providers.parse(main_spec)
    except ValueError as e:
        print(e)
        return 2
    mem_spec = a.memory or p.get("memory")
    mem_on = bool(a.memory) or (p.get("memory_on", False) and not a.no_memory)
    if a.no_memory:
        mem_on = False
    main_spec = refresh_local(main_spec, config.RUNS)
    mem_spec = refresh_local(mem_spec, config.RUNS) if mem_on else mem_spec
    save_prefs(main=main_spec)
    s = Session(a, main_spec, mem_spec, mem_on)
    print(f"\n{B}temper chat{RST} · {a.target} · main {main_spec} · memory {mem_spec if s.memory.on else 'off'}"
          f" · budget ${a.max_cost:.2f}\n{DIM}{s.base_line}{RST}\n{HELP}\n"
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
            cmd, _, arg = msg.partition(" ")
            cmd, arg = cmd.lower(), arg.strip()
            if cmd in ("/quit", "/exit", "/q"):
                break
            if cmd == "/help":
                print(HELP)
            elif cmd == "/model":
                spec = arg or pick_model(s.run.dir, "main")
                if spec:
                    try:
                        s.set_main(spec, s.brain)
                        save_prefs(main=spec)
                        print(f"  main model: {spec}")
                    except ValueError as e:
                        print(f"  {RED}{e}{RST}")
                else:
                    print(f"  main model: {s.main}")
            elif cmd == "/provider":
                spec = provider_menu(("claude-code",))   # the kernel chat drives Claude Code only among CLIs
                if spec:
                    s.set_main(spec, s.brain)
                    save_prefs(main=spec)
                    print(f"  main model: {spec}")
            elif cmd == "/memory":
                s.memory_cmd(arg)
            elif cmd == "/judge":
                s.judge()
            elif cmd == "/keep":
                s.keep()
            elif cmd == "/diff":
                print(s.diff() or "(no change)")
            elif cmd == "/reset":
                (s.ws / config.GEN).write_text(s.base_gen)
                print("generator restored")
                s.pending = "[The human restored the generator to the base version.]"
                s.event("HUMAN restored the generator")
            elif cmd == "/cost":
                print(f"  ${s.cost:.2f} of ${a.max_cost:.2f}" + ("" if s.priced else " (main model price unknown)")
                      + (f"; memory ${s.memory.cost:.2f}" if s.memory.on else ""))
            elif cmd == "/status":
                s.status()
            elif cmd.startswith("/"):
                print(f"unknown command {cmd}; /help")
            else:
                s.turn(msg)
    finally:
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
