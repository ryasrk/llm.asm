#!/usr/bin/env python3
"""
OpenAI-compatible HTTP server for llm.asm (Qwen3 models).

  python3 scripts/server.py --model models/tb17-q8_0-yarn.asmbin (or a ternary .gguf, converted once) \
      --tokenizer models/tb17-q2/tokenizer.json [--engines 2] [--port 8080] [--api-key KEY]

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions,
POST /v1/responses, GET / DELETE /v1/responses/{id} (OpenAI Responses API, translated to the chat
path: input items, instructions, flat function tools, function_call / function_call_output,
previous_response_id with in-memory storage, text.format JSON mode, reasoning items, typed SSE events).
Supported chat request fields: messages (system / user / assistant with tool_calls / tool), tools,
tool_choice ("none" | "auto" | "required" | a named function), max_tokens /
max_completion_tokens, temperature, top_p, seed, stop, stream (SSE), logprobs, top_logprobs,
repetition_penalty (HF semantics; defaults: temperature 0.7, top_p 0.8),
response_format {"type": "json_object" | "json_schema"} (output constrained to one valid JSON object by
grammar-guided decoding; a json_schema is passed to the model as an instruction, not enforced), chat_template_kwargs.enable_thinking (Qwen3 reasoning; the
reasoning is returned in message.reasoning_content). n must be 1.

Each engine is one `asm-llm-gpu --serve` process (model + KV cache in VRAM, ~2 GB at 4K context).
Requests go to a free engine, preferring the one whose KV cache shares the longest token prefix
with the prompt (multi-turn chats only prefill the new turn). An engine that dies (e.g. a CUDA
error) is restarted; the request it was serving fails with HTTP 500.
Only the Python standard library and `tokenizers` (HF) are needed.
"""
import argparse, json, os, re, subprocess, sys, threading, time, uuid
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tokenizers import Tokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


class JsonPrefix:
    """Incremental validator: is the text so far a prefix of one JSON object (RFC 8259)?
    feed(ch) -> False when ch cannot continue a valid document. `done` once the object closed.
    Runs of whitespace outside strings are capped (keeps a sampled model from padding forever)."""
    MAX_WS = 24

    def __init__(self, top_object=True):
        self.stack = []          # '{' / '['
        self.state = "obj_start" if top_object else "value"
        self.str_key = False
        self.esc = 0             # 0, 1 after '\', 2..5 inside \\uXXXX
        self.lit = ""            # remaining letters of true / false / null
        self.ws = 0
        self.done = False

    def copy(self):
        c = JsonPrefix.__new__(JsonPrefix)
        c.__dict__ = {**self.__dict__, "stack": list(self.stack)}
        return c

    def _after_value(self):
        if not self.stack:
            self.done = True
            self.state = "end"
        else:
            self.state = "obj_next" if self.stack[-1] == "{" else "arr_next"

    def feed(self, ch):
        st = self.state
        if self.done:
            return ch in " \t\r\n" and self._ws()
        if st == "string":
            if self.esc == 1:
                if ch == "u":
                    self.esc = 2
                    return True
                self.esc = 0
                return ch in '"\\/bfnrt'
            if self.esc >= 2:
                if ch not in "0123456789abcdefABCDEF":
                    return False
                self.esc = 0 if self.esc == 5 else self.esc + 1
                return True
            if ch == "\\":
                self.esc = 1
                return True
            if ch == '"':
                if self.str_key:
                    self.state = "colon"
                else:
                    self._after_value()
                return True
            return ord(ch) >= 0x20
        if st.startswith("num"):
            if self._num(ch):
                return True
            if st not in ("num_int0", "num_int", "num_frac", "num_exp"):
                return False         # number cannot end here
            self._after_value()
            return self.feed(ch)
        if st == "lit":
            if ch != self.lit[0]:
                return False
            self.lit = self.lit[1:]
            if not self.lit:
                self._after_value()
            return True
        if ch in " \t\r\n":
            return self._ws()
        self.ws = 0
        if st == "obj_start":          # top level: only an object
            if ch == "{":
                self.stack.append("{")
                self.state = "key_or_end"
                return True
            return False
        if st in ("key_or_end", "key"):
            if ch == '"':
                self.state, self.str_key = "string", True
                return True
            if ch == "}" and st == "key_or_end":
                self.stack.pop()
                self._after_value()
                return True
            return False
        if st == "colon":
            if ch == ":":
                self.state = "value"
                return True
            return False
        if st in ("value", "value_or_end"):
            if ch == "]" and st == "value_or_end":
                self.stack.pop()
                self._after_value()
                return True
            return self._value(ch)
        if st in ("obj_next", "arr_next"):
            if ch == ",":
                self.state = "key" if st == "obj_next" else "value"
                return True
            if ch == ("}" if st == "obj_next" else "]"):
                self.stack.pop()
                self._after_value()
                return True
            return False
        return False

    def _ws(self):
        self.ws += 1
        return self.ws <= self.MAX_WS

    def _value(self, ch):
        if ch == "{":
            self.stack.append("{")
            self.state = "key_or_end"
        elif ch == "[":
            self.stack.append("[")
            self.state = "value_or_end"
        elif ch == '"':
            self.state, self.str_key = "string", False
        elif ch == "-":
            self.state = "num_sign"
        elif ch == "0":
            self.state = "num_int0"
        elif ch in "123456789":
            self.state = "num_int"
        elif ch in "tfn":
            self.state, self.lit = "lit", {"t": "rue", "f": "alse", "n": "ull"}[ch]
        else:
            return False
        if len(self.stack) > 64:
            return False
        return True

    def _num(self, ch):
        st = self.state
        d = ch in "0123456789"
        nxt = {("num_sign", True): "num_int0" if ch == "0" else "num_int",
               ("num_int", True): "num_int", ("num_frac0", True): "num_frac", ("num_frac", True): "num_frac",
               ("num_esign", True): "num_exp", ("num_exp0", True): "num_exp", ("num_exp", True): "num_exp"}.get((st, d))
        if nxt:
            self.state = nxt
            return True
        if ch == "." and st in ("num_int0", "num_int"):
            self.state = "num_frac0"
            return True
        if ch in "eE" and st in ("num_int0", "num_int", "num_frac"):
            self.state = "num_exp0"
            return True
        if ch in "+-" and st == "num_exp0":
            self.state = "num_esign"
            return True
        return False


# Hash of this file as loaded: clients that want to reuse a running server (asmcode, temper chat) compare
# it with their own copy, so a server started from older code is never reused by mistake.
with open(os.path.abspath(__file__), "rb") as _f:
    SERVER_VERSION = __import__("hashlib").sha256(_f.read()).hexdigest()[:16]


class EngineError(RuntimeError):
    pass


class Engine:
    """One --serve process. Not thread-safe: the pool hands it to one request at a time."""

    def __init__(self, idx, cmd):
        self.idx, self.cmd = idx, cmd
        self.cached = []            # token ids whose KV the engine holds (prompt + output)
        self.proc = None
        self.start()

    def start(self):
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        line = self.proc.stdout.readline()
        if not line.startswith("READY"):
            raise EngineError(f"engine {self.idx} failed to start: {line!r}")
        _, self.max_seq, self.vocab = line.split()
        self.max_seq, self.vocab = int(self.max_seq), int(self.vocab)
        self.cached = []

    def alive(self):
        return self.proc and self.proc.poll() is None

    def generate(self, ids, max_tokens, temperature, top_p, seed, penalty, lp, stops, chooser=None):
        """Yields ("P", n_cached) once, ("T", id, lp_info) per token, ("E", reason, n_gen, pf_us, dec_us).
        chooser(candidates) -> token id: constrained decoding; candidates = [(id, logit), ...] (best first)."""
        hdr = (f"G {max_tokens} {round(temperature * 1000)} {round(top_p * 1000)} {seed} "
               f"{round(penalty * 1000)} {lp} {len(stops)} {len(ids)} {1 if chooser else 0}\n")
        body = "".join(s.encode().hex() + "\n" for s in stops) + ",".join(map(str, ids)) + "\n"
        out = []
        clean = False   # True once the engine is idle again (its "E" or "X" line was read)
        try:
            self.proc.stdin.write(hdr + body)
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise EngineError("engine exited")
                f = line.split()
                if f[0] == "C":
                    n = int(f[1])
                    cands = [(int(f[2 + 2 * j]), int(f[3 + 2 * j]) / 1e6) for j in range(n)]
                    self.proc.stdin.write(f"S {chooser(cands)}\n")
                    self.proc.stdin.flush()
                elif f[0] == "P":
                    yield ("P", int(f[1]))
                elif f[0] == "T":
                    tid = int(f[1])
                    out.append(tid)
                    info = None
                    if len(f) > 2:
                        k = int(f[3])
                        info = (int(f[2]) / 1e6, [(int(f[4 + 2 * j]), int(f[5 + 2 * j]) / 1e6) for j in range(k)])
                    yield ("T", tid, info)
                elif f[0] == "E":
                    n_gen = int(f[2])
                    # KV holds the prompt and every generated token except the last one
                    self.cached = list(ids) + out[:max(n_gen - 1, 0)]
                    clean = True
                    yield ("E", f[1], n_gen, int(f[3]), int(f[4]))
                    return
                elif f[0] == "X":
                    clean = True
                    raise ValueError(line[2:].strip())
        except (BrokenPipeError, EngineError, OSError) as e:
            clean = True        # restarted right here
            self.restart()
            raise EngineError(f"engine {self.idx} died ({e}); restarted") from e
        finally:
            if not clean:
                # The consumer stopped mid-generation (client disconnected, GeneratorExit). The engine
                # is still writing this reply; handing it back as is would feed those tokens to the
                # next request. Restart it (bounded ~1-2 s) instead of draining up to max_tokens.
                try:
                    self.restart()
                except EngineError:
                    pass

    def restart(self):
        try:
            self.proc.kill()
        except Exception:
            pass
        self.start()


class Pool:
    def __init__(self, n, cmd):
        self.engines = [Engine(i, cmd) for i in range(n)]
        self.free = list(self.engines)
        self.cv = threading.Condition()

    def acquire(self, ids):
        with self.cv:
            while not self.free:
                self.cv.wait()

            def lcp(e):
                n = 0
                for a, b in zip(e.cached, ids):
                    if a != b:
                        break
                    n += 1
                return n
            e = max(self.free, key=lcp)
            self.free.remove(e)
        if not e.alive():  # died while idle: restart before use
            try:
                e.restart()
            except EngineError:
                self.release(e)
                raise
        return e

    def release(self, e):
        with self.cv:
            self.free.append(e)
            self.cv.notify()


# ------------------------------------------------------------------------------------------
# Qwen3 chat template (tokenizer_config.json of Qwen3, incl. tools and hybrid thinking)
# ------------------------------------------------------------------------------------------
def content_text(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    return "".join(p.get("text", "") for p in c if p.get("type") in ("text", "input_text"))


def render_chat(messages, tools, enable_thinking):
    s = ""
    msgs = list(messages)
    sys_text = None
    if msgs and msgs[0].get("role") in ("system", "developer"):
        sys_text = content_text(msgs.pop(0).get("content"))
    if tools:
        s += "<|im_start|>system\n"
        if sys_text:
            s += sys_text + "\n\n"
        s += ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
              "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
        for t in tools:
            s += "\n" + json.dumps(t, ensure_ascii=False)
        s += ("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
              "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, "
              "\"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")
    elif sys_text is not None:
        s += f"<|im_start|>system\n{sys_text}<|im_end|>\n"
    i = 0
    while i < len(msgs):
        m = msgs[i]
        role = m.get("role")
        if role == "user":
            s += f"<|im_start|>user\n{content_text(m.get('content'))}<|im_end|>\n"
        elif role == "assistant":
            c = content_text(m.get("content"))
            if "</think>" in c:  # earlier turns keep only the answer
                c = c.split("</think>")[-1].lstrip("\n")
            s += f"<|im_start|>assistant\n{c}"
            for j, tc in enumerate(m.get("tool_calls") or []):
                fn = tc.get("function", tc)
                args = fn.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                if c or j:
                    s += "\n"
                s += f'<tool_call>\n{{"name": "{fn.get("name")}", "arguments": {args}}}\n</tool_call>'
            s += "<|im_end|>\n"
        elif role == "tool":
            s += "<|im_start|>user"
            while i < len(msgs) and msgs[i].get("role") == "tool":
                s += f"\n<tool_response>\n{content_text(msgs[i].get('content'))}\n</tool_response>"
                i += 1
            s += "<|im_end|>\n"
            continue
        else:
            raise ValueError(f"unsupported message role {role!r}")
        i += 1
    s += "<|im_start|>assistant\n"
    if not enable_thinking:
        s += "<think>\n\n</think>\n\n"
    return s


def render_plain(messages, style):
    """ChatML (SmolLM2, many fine-tunes) or Llama-3 template; no tools / thinking."""
    s = "<|begin_of_text|>" if style == "llama3" else ""
    for m in messages:
        role = "system" if m.get("role") == "developer" else m.get("role")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"role {role!r} needs the qwen3 chat template")
        c = content_text(m.get("content"))
        if style == "llama3":
            s += f"<|start_header_id|>{role}<|end_header_id|>\n\n{c}<|eot_id|>"
        else:
            s += f"<|im_start|>{role}\n{c}<|im_end|>\n"
    return s + ("<|start_header_id|>assistant<|end_header_id|>\n\n" if style == "llama3" else "<|im_start|>assistant\n")


def parse_tool_calls(text):
    calls = []
    for m in TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        args = obj.get("arguments", {})
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": obj.get("name", ""),
                                   "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
    return calls


# ------------------------------------------------------------------------------------------
# OpenAI Responses API -> chat-completions translation
# ------------------------------------------------------------------------------------------
class ApiError(Exception):
    """An error with its own HTTP status / OpenAI error code (ValueError is a plain 400)."""

    def __init__(self, status, message, param=None, code=None, typ="invalid_request_error"):
        super().__init__(message)
        self.status, self.param, self.code, self.typ = status, param, code, typ


def item_text(c, what):
    """Text of a Responses content value: a string or a list of text parts."""
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if not isinstance(c, list):
        raise ValueError(f"{what}: content must be a string or a list of content parts")
    out = []
    for part in c:
        t = part.get("type") if isinstance(part, dict) else None
        if t in ("input_text", "output_text", "text", "summary_text", "reasoning_text"):
            out.append(part.get("text", ""))
        elif t == "refusal":
            out.append(part.get("refusal", ""))
        else:
            raise ValueError(f"{what}: content part type {t!r} is not supported (text only)")
    return "".join(out)


def responses_input_to_messages(inp):
    """Responses `input` (a string or a list of items) -> chat-completions messages."""
    if inp is None:
        return []
    if isinstance(inp, str):
        return [{"role": "user", "content": inp}]
    if not isinstance(inp, list):
        raise ApiError(400, "input must be a string or a list of items", "input")
    msgs = []
    for k, it in enumerate(inp):
        if not isinstance(it, dict):
            raise ApiError(400, f"input[{k}] must be an object", f"input[{k}]")
        t = it.get("type") or ("message" if "role" in it else None)
        if t == "message":
            role = it.get("role")
            if role not in ("user", "assistant", "system", "developer"):
                raise ApiError(400, f"input[{k}]: unsupported role {role!r}", f"input[{k}].role")
            msgs.append({"role": role, "content": item_text(it.get("content"), f"input[{k}]")})
        elif t in ("function_call", "custom_tool_call"):
            args = it.get("arguments") if t == "function_call" else it.get("input")
            if not isinstance(args, str):
                args = json.dumps(args if args is not None else {}, ensure_ascii=False)
            call = {"id": it.get("call_id") or it.get("id") or "call_" + uuid.uuid4().hex[:24], "type": "function",
                    "function": {"name": it.get("name", ""), "arguments": args}}
            if msgs and msgs[-1]["role"] == "assistant":  # calls attach to the assistant turn before them
                msgs[-1].setdefault("tool_calls", []).append(call)
            else:
                msgs.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif t in ("function_call_output", "custom_tool_call_output"):
            out = it.get("output")
            out = out if isinstance(out, str) else (item_text(out, f"input[{k}]") if isinstance(out, list)
                                                    else json.dumps(out, ensure_ascii=False))
            msgs.append({"role": "tool", "tool_call_id": it.get("call_id"), "content": out})
        elif t == "reasoning":
            continue  # earlier turns keep only their answer (as the Qwen3 template does)
        else:
            raise ApiError(400, f"input[{k}]: item type {t!r} is not supported", f"input[{k}].type")
    return msgs


def responses_to_chat(p, history):
    """Responses request + stored conversation of previous_response_id -> (chat request, conversation).
    The conversation (stored for later continuations) excludes `instructions`, which do not carry over."""
    conv = history + responses_input_to_messages(p.get("input"))
    sys_parts = [p["instructions"]] if p.get("instructions") else []
    rest = []
    for m in conv:  # the templates take one leading system prompt: instructions + system/developer items
        if m["role"] in ("system", "developer"):
            sys_parts.append(m["content"])
        else:
            rest.append(m)
    if not rest:
        raise ApiError(400, "input must contain at least one message", "input")
    msgs = ([{"role": "system", "content": "\n\n".join(sys_parts)}] if sys_parts else []) + rest
    tools = []
    for t in p.get("tools") or []:
        if t.get("type") != "function":
            continue  # built-in / custom tools (web_search, local_shell, ...) are not offered
        fn = t.get("function") or {k: t[k] for k in ("name", "description", "parameters") if k in t}
        tools.append({"type": "function", "function": fn})
    choice = p.get("tool_choice", "auto")
    if isinstance(choice, dict):
        if choice.get("type") == "function":
            choice = {"type": "function", "function": {"name": choice.get("name") or
                                                       (choice.get("function") or {}).get("name")}}
        else:
            choice = "auto"  # allowed_tools / built-in tool choices
    elif choice not in ("auto", "none", "required"):
        raise ApiError(400, f"unsupported tool_choice {choice!r}", "tool_choice")
    q = {"messages": msgs, "tools": tools, "tool_choice": choice, "_force_tool": True}
    for k in ("temperature", "top_p", "seed", "stop", "repetition_penalty"):
        if p.get(k) is not None:
            q[k] = p[k]
    if p.get("max_output_tokens") is not None:
        q["max_tokens"] = p["max_output_tokens"]
    fmt = (p.get("text") or {}).get("format") or {"type": "text"}
    if fmt.get("type") == "json_object":
        q["response_format"] = {"type": "json_object"}
    elif fmt.get("type") == "json_schema":
        q["response_format"] = {"type": "json_schema", "json_schema": {"name": fmt.get("name"), "schema": fmt.get("schema")}}
    elif fmt.get("type") != "text":
        raise ApiError(400, f"unsupported text.format type {fmt.get('type')!r}", "text.format.type")
    reasoning = p.get("reasoning")
    thinking = isinstance(reasoning, dict) and reasoning.get("effort") not in ("none", "minimal")
    ctk = dict(p.get("chat_template_kwargs") or {})
    ctk.setdefault("enable_thinking", thinking)
    q["chat_template_kwargs"] = ctk
    return q, conv


# ------------------------------------------------------------------------------------------
class App:
    def __init__(self, a):
        self.tok = Tokenizer.from_file(a.tokenizer)
        cmd = [a.bin, "-m", a.model, "--serve", "-c", str(a.ctx), "-t", str(a.threads)]
        self.pool = Pool(a.engines, cmd)
        self.model_name = a.model_name or os.path.splitext(os.path.basename(a.model))[0]
        self.api_key = a.api_key
        self.max_seq = self.pool.engines[0].max_seq
        self.default_max = a.default_max_tokens
        self.template = a.chat_template
        self.responses = OrderedDict()  # id -> (response object, conversation); bounded, oldest dropped
        self.responses_max = a.max_stored_responses
        self.responses_lock = threading.Lock()
        self.eos_ids = {self.tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>")} - {None}
        # constrained-JSON fallback: single-character tokens, structure first (always makes progress)
        chars = '{}[]":,0" ' + "123456789-.eE+nulltrfase" + "".join(chr(c) for c in range(0x20, 0x7F))
        self.json_fallback = []
        for ch in dict.fromkeys(chars):
            ids1 = self.tok.encode(ch, add_special_tokens=False).ids
            if len(ids1) == 1:
                self.json_fallback.append(ids1[0])

    def tok_text(self, tid):
        return self.tok.decode([tid], skip_special_tokens=False)

    def lp_entry(self, tid, lp):
        t = self.tok_text(tid)
        return {"token": t, "logprob": lp, "bytes": list(t.encode("utf-8"))}

    def json_chooser(self, temperature, top_p, seed):
        """Constrained decoding to one JSON object: among the engine's top candidates keep the tokens
        whose text continues a valid JSON prefix, then sample (temperature / top_p) or take the best.
        Once the object is closed the end-of-turn token is forced."""
        import math, random
        rng = random.Random(seed)
        st = {"json": JsonPrefix()}
        eos = self.tok.token_to_id("<|eot_id|>" if self.template == "llama3" else "<|im_end|>")

        def fits(tid):
            t = self.tok_text(tid)
            if not t or tid in self.eos_ids or (t.startswith("<|") and t.endswith("|>")):
                return None
            j = st["json"].copy()
            for ch in t:
                if not j.feed(ch):
                    return None
            return j

        def choose(cands):
            if st["json"].done:
                return eos
            ok = [(tid, lg, j) for tid, lg in cands for j in [fits(tid)] if j is not None]
            if not ok:  # nothing in the top candidates fits: first single-character token that does
                for tid in self.json_fallback:
                    nj = fits(tid)
                    if nj is not None:
                        st["json"] = nj
                        return tid
                return eos
            if temperature <= 0:
                tid, _, j = ok[0]
            else:
                m = ok[0][1]
                w = [math.exp((lg - m) / temperature) for _, lg, _ in ok]
                tot, acc, keep = sum(w), 0.0, []
                for x, wi in zip(ok, w):
                    keep.append((x, wi))
                    acc += wi
                    if acc >= top_p * tot:
                        break
                r = rng.random() * sum(wi for _, wi in keep)
                for (x, wi) in keep:
                    r -= wi
                    if r <= 0:
                        break
                tid, _, j = x
            st["json"] = j
            return tid
        return choose

    def run(self, ids, p, stream_cb):
        """Generate for prompt ids. stream_cb(text_delta) is called for streamed text.
        Returns dict(text, finish, n_gen, n_cached, logprobs)."""
        if len(ids) >= self.max_seq:
            raise ValueError(f"prompt has {len(ids)} tokens; the context is {self.max_seq}")
        max_tokens = p.get("max_completion_tokens") or p.get("max_tokens") or self.default_max
        max_tokens = max(1, min(int(max_tokens), self.max_seq - len(ids)))
        # defaults: Qwen3's recommended sampling for non-thinking chat
        temperature = float(p["temperature"]) if p.get("temperature") is not None else 0.7
        top_p = float(p["top_p"]) if p.get("top_p") is not None else 0.8
        seed = int(p.get("seed", 0) or 0) or int.from_bytes(os.urandom(4), "little") | 1
        penalty = float(p.get("repetition_penalty", 1.0) or 1.0)
        stops = p.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        stops = [s for s in stops if s][:8]
        if any(len(s.encode()) > 64 for s in stops):
            raise ValueError("stop strings are limited to 64 bytes")
        want_lp = bool(p.get("logprobs"))
        top_lp = int(p.get("top_logprobs") or 0) if want_lp else 0
        if top_lp > 20:
            raise ValueError("top_logprobs must be <= 20")
        lp_mode = (1 + top_lp) if want_lp else 0
        chooser = self.json_chooser(temperature, top_p, seed) if p.get("_json") else None

        e = self.pool.acquire(ids)
        try:
            out_ids, lps, sent, n_cached = [], [], "", 0
            hold = max((len(s) for s in stops), default=1) - 1
            finish = "length"
            for ev in e.generate(ids, max_tokens, temperature, top_p, seed, penalty, lp_mode, stops, chooser):
                if ev[0] == "P":
                    n_cached = ev[1]
                elif ev[0] == "T":
                    out_ids.append(ev[1])
                    if ev[2] is not None:
                        lp, alts = ev[2]
                        ent = self.lp_entry(ev[1], lp)
                        ent["top_logprobs"] = [self.lp_entry(t, l) for t, l in alts]
                        lps.append(ent)
                    if stream_cb:
                        text = self.tok.decode(out_ids, skip_special_tokens=True)
                        safe = len(text) - hold
                        while safe > len(sent) and text[safe - 1] == "�":  # incomplete UTF-8
                            safe -= 1
                        cut = min((text.find(s) for s in stops if s in text), default=-1)
                        if cut >= 0:
                            safe = min(safe, cut)
                        if safe > len(sent):
                            stream_cb(text[len(sent):safe])
                            sent = text[:safe]
                else:
                    _, reason, n_gen, pf_us, dec_us = ev
                    finish = {"eos": "stop", "stop": "stop", "length": "length", "ctx": "length"}[reason]
            text = self.tok.decode(out_ids, skip_special_tokens=True)
            cut = min((text.find(s) for s in stops if s in text), default=-1)
            if cut >= 0:
                text = text[:cut]
            if stream_cb and len(text) > len(sent):
                stream_cb(text[len(sent):])
            return {"text": text, "finish": finish, "n_gen": len(out_ids), "n_cached": n_cached,
                    "logprobs": lps if want_lp else None, "prefill_ms": pf_us / 1000, "decode_ms": dec_us / 1000}
        finally:
            self.pool.release(e)

    # --- chat core, shared by /v1/chat/completions and /v1/responses
    def prepare_chat(self, p):
        """Chat-completions request fields -> job (prompt ids + how to read the output back).
        Internal flag p["_force_tool"] (Responses API): with tool_choice "required" or a named function,
        the call itself is grammar-constrained JSON (named / single tool: only its arguments object)."""
        msgs = p.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ValueError("messages must be a non-empty list")
        tools = p.get("tools") or []
        choice = p.get("tool_choice", "auto")
        if choice == "none":
            tools = []
        elif isinstance(choice, dict):  # a named function: offer only that one
            name = choice.get("function", {}).get("name")
            tools = [t for t in tools if t.get("function", {}).get("name") == name]
        thinking = bool((p.get("chat_template_kwargs") or {}).get("enable_thinking", False))
        if self.template != "qwen3":
            if tools:
                raise ValueError("tools need the qwen3 chat template")
            thinking = False
        force = bool(p.get("_force_tool") and tools and (choice == "required" or isinstance(choice, dict)))
        prefix = suffix = ""
        rf = (p.get("response_format") or {}).get("type", "text")
        if rf in ("json_object", "json_schema"):
            if tools:
                raise ValueError("response_format json cannot be combined with tools")
            thinking = False
            p = {**p, "_json": True}
            schema = ((p.get("response_format") or {}).get("json_schema") or {}).get("schema")
            # the grammar guarantees valid JSON; the instruction (and schema) steer the content
            hint = "Respond with a JSON object."
            if schema is not None:
                hint = "Respond with a JSON object that matches this JSON schema:\n" + json.dumps(schema, ensure_ascii=False)
            if msgs[0].get("role") in ("system", "developer"):
                msgs = [{**msgs[0], "content": content_text(msgs[0].get("content")) + "\n\n" + hint}] + msgs[1:]
            else:
                msgs = [{"role": "system", "content": hint}] + msgs
        if force:
            thinking = False
            p = {**p, "_json": True}
        if self.template == "qwen3":
            prompt = render_chat(msgs, [t.get("function", t) if t.get("type") == "function" else t for t in tools], thinking)
        else:
            prompt = render_plain(msgs, self.template)
        if force and len(tools) == 1:
            name = tools[0].get("function", tools[0]).get("name", "")
            prefix = '<tool_call>\n{"name": ' + json.dumps(name, ensure_ascii=False) + ', "arguments": '
            suffix = "}\n</tool_call>"
        elif force:
            prefix, suffix = "<tool_call>\n", "\n</tool_call>"
        elif tools and choice == "required":
            prefix = "<tool_call>\n"
        prompt += prefix
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        return {"ids": ids, "p": p, "tools": tools, "thinking": thinking, "prefix": prefix, "suffix": suffix}

    def chat_generate(self, job, emit=None):
        """Run a prepared chat job. emit(kind, text) streams kind "reasoning" / "content" deltas; tool calls
        (and anything after "<tool_call>") are held back. Returns dict(r, finish, calls, reasoning, content):
        reasoning / content are the full texts when not streaming (content None if only tool calls)."""
        tools, thinking, p, ids = job["tools"], job["thinking"], job["p"], job["ids"]

        def split_reasoning(text):
            if not thinking:
                return None, text
            if "</think>" not in text:  # still reasoning when max_tokens ran out
                return text.replace("<think>", "").strip(), ""
            r, ans = text.split("</think>", 1)
            return r.replace("<think>", "").strip(), ans.lstrip("\n")

        if emit is None:
            r = self.run(ids, p, None)
            text = job["prefix"] + r["text"] + (job["suffix"] if r["finish"] == "stop" else "")
            reasoning, text = split_reasoning(text)
            calls = parse_tool_calls(text) if tools else []
            content = text
            if calls:
                content = TOOL_CALL_RE.sub("", text).strip() or None
            return {"r": r, "finish": "tool_calls" if calls else r["finish"], "calls": calls,
                    "reasoning": reasoning, "content": content}

        # r_sent: characters of the reasoning (with "<think>" removed) already emitted; the reasoning is
        # cleaned as a whole so a "<think>" split over two tokens never leaks
        state = {"buf": "", "sent": 0, "r_sent": 0, "in_think": thinking, "held": bool(job["prefix"])}

        def cb(delta):
            state["buf"] += delta
            buf = state["buf"]
            while state["sent"] < len(buf):
                rest = buf[state["sent"]:]
                if state["in_think"]:
                    k = rest.find("</think>")
                    clean = (rest if k < 0 else rest[:k]).replace("<think>", "")
                    if k < 0:  # hold back what could be the start of "</think>" (or of "<think>")
                        clean = clean[:max(len(clean) - len("</think>") + 1, 0)]
                    if len(clean) > state["r_sent"]:
                        emit("reasoning", clean[state["r_sent"]:])
                        state["r_sent"] = len(clean)
                    if k < 0:
                        return
                    state["sent"] += k + len("</think>")
                    state["in_think"] = False
                    continue
                if state["held"]:
                    return
                if tools:
                    k = rest.find("<tool_call>")
                    if k >= 0:
                        if rest[:k].strip():
                            emit("content", rest[:k])
                        state["sent"] += k
                        state["held"] = True
                        return
                    safe = len(rest) - len("<tool_call>") + 1
                    if safe <= 0:
                        return
                    rest = rest[:safe]
                emit("content", rest)
                state["sent"] += len(rest)

        r = self.run(ids, p, cb)
        tail = state["buf"][state["sent"]:]
        if state["in_think"]:  # still reasoning at the end: flush the held-back characters
            clean = tail.replace("<think>", "")
            if len(clean) > state["r_sent"]:
                emit("reasoning", clean[state["r_sent"]:])
            tail = ""
        finish, calls = r["finish"], []
        if state["held"] or tools:
            text = job["prefix"] + tail + (job["suffix"] if r["finish"] == "stop" else "")
            calls = parse_tool_calls(text) if tools else []
            if calls:
                finish = "tool_calls"
            elif text.strip():
                emit("content", text)
        elif tail and not state["in_think"]:
            emit("content", tail)
        return {"r": r, "finish": finish, "calls": calls, "reasoning": None, "content": None}


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write("[server] " + fmt % args + "\n")

        def send_json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def error(self, code, msg, typ="invalid_request_error"):
            self.send_json(code, {"error": {"message": msg, "type": typ}})

        def authorized(self):
            if not app.api_key:
                return True
            if self.headers.get("Authorization", "") == f"Bearer {app.api_key}":
                return True
            self.error(401, "invalid API key", "authentication_error")
            return False

        def do_GET(self):
            if self.path == "/health":
                ok = all(e.alive() for e in app.pool.engines)
                return self.send_json(200 if ok else 503, {"status": "ok" if ok else "degraded",
                                                           "engines": len(app.pool.engines),
                                                           "server_version": SERVER_VERSION})
            if not self.authorized():
                return
            if self.path == "/v1/models":
                return self.send_json(200, {"object": "list", "data": [
                    {"id": app.model_name, "object": "model", "created": 0, "owned_by": "llm.asm",
                     "max_model_len": app.max_seq}]})
            rid = self.response_id()
            if rid is not None:
                with app.responses_lock:
                    ent = app.responses.get(rid)
                if ent is None:
                    return self.api_error(ApiError(404, f"No response found with id '{rid}'.", code="not_found"))
                return self.send_json(200, ent[0])
            self.error(404, f"no route {self.path}")

        def do_DELETE(self):
            if not self.authorized():
                return
            rid = self.response_id()
            if rid is None:
                return self.error(404, f"no route {self.path}")
            with app.responses_lock:
                ent = app.responses.pop(rid, None)
            if ent is None:
                return self.api_error(ApiError(404, f"No response found with id '{rid}'.", code="not_found"))
            self.send_json(200, {"id": rid, "object": "response", "deleted": True})

        def response_id(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path.startswith("/v1/responses/") and path.count("/") == 3:
                return path[len("/v1/responses/"):]
            return None

        def api_error(self, e):
            self.send_json(e.status, {"error": {"message": str(e), "type": e.typ, "param": e.param, "code": e.code}})

        def do_POST(self):
            if not self.authorized():
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                p = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self.error(400, "body is not valid JSON")
            if not isinstance(p, dict):
                return self.error(400, "body must be a JSON object")
            if int(p.get("n", 1) or 1) != 1:
                return self.error(400, "only n = 1 is supported")
            try:
                if self.path == "/v1/chat/completions":
                    return self.chat(p)
                if self.path == "/v1/completions":
                    return self.completion(p)
                if self.path.split("?", 1)[0] == "/v1/responses":
                    return self.responses_api(p)
                self.error(404, f"no route {self.path}")
            except ApiError as e:
                self.api_error(e)
            except ValueError as e:
                self.error(400, str(e))
            except EngineError as e:
                self.error(500, str(e), "server_error")

        # --- SSE helpers
        def sse_start(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

        def sse(self, obj):
            data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()) + b"\n\n"
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def sse_end(self):
            self.sse(b"[DONE]")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def usage(self, ids, r):
            return {"prompt_tokens": len(ids), "completion_tokens": r["n_gen"],
                    "total_tokens": len(ids) + r["n_gen"], "prompt_tokens_details": {"cached_tokens": r["n_cached"]}}

        def chat(self, p):
            job = app.prepare_chat(p)
            ids = job["ids"]
            cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
            base = {"id": cid, "created": created, "model": app.model_name}

            if not p.get("stream"):
                g = app.chat_generate(job)
                r = g["r"]
                msg = {"role": "assistant", "content": g["content"]}
                if g["calls"]:
                    msg["tool_calls"] = g["calls"]
                if g["reasoning"] is not None:
                    msg["reasoning_content"] = g["reasoning"]
                ch = {"index": 0, "message": msg, "finish_reason": g["finish"],
                      "logprobs": {"content": r["logprobs"]} if r["logprobs"] is not None else None}
                return self.send_json(200, {**base, "object": "chat.completion", "choices": [ch],
                                            "usage": self.usage(ids, r)})

            # streaming: text deltas as they come; tool calls are sent as one tool_calls delta at the end
            self.sse_start()
            chunk = lambda delta, fin=None: {**base, "object": "chat.completion.chunk",  # noqa: E731
                                             "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
            self.sse(chunk({"role": "assistant", "content": ""}))
            g = app.chat_generate(job, lambda kind, s: self.sse(
                chunk({"reasoning_content" if kind == "reasoning" else "content": s})))
            if g["calls"]:
                self.sse(chunk({"tool_calls": [{"index": j, **c} for j, c in enumerate(g["calls"])]}))
            final = chunk({}, g["finish"])
            if (p.get("stream_options") or {}).get("include_usage"):
                final["usage"] = self.usage(ids, g["r"])
            self.sse(final)
            self.sse_end()

        # --- /v1/responses (OpenAI Responses API), translated to the chat core
        def sse_event(self, obj):
            """Responses-style SSE: `event: <type>` + `data: <json>`. A client that went away is
            remembered (the generation still finishes, so the engine is not restarted)."""
            if getattr(self, "gone", False):
                return
            data = (f"event: {obj['type']}\ndata: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
            try:
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()
            except OSError:
                self.gone = True

        def responses_api(self, p):
            if p.get("background"):
                raise ApiError(400, "background responses are not supported", "background")
            prev_id = p.get("previous_response_id")
            history = []
            if prev_id:
                with app.responses_lock:
                    ent = app.responses.get(prev_id)
                if ent is None:
                    raise ApiError(400, f"Previous response with id '{prev_id}' not found.",
                                   "previous_response_id", "previous_response_not_found")
                history = json.loads(json.dumps(ent[1]))
            try:
                q, conv = responses_to_chat(p, history)
                job = app.prepare_chat(q)
                if len(job["ids"]) >= app.max_seq:
                    raise ValueError(f"prompt has {len(job['ids'])} tokens; the context is {app.max_seq}")
                if q.get("max_tokens") is not None and int(q["max_tokens"]) < 1:
                    raise ApiError(400, "max_output_tokens must be >= 1", "max_output_tokens")
            except (ValueError, TypeError, AttributeError) as e:
                raise ApiError(400, str(e)) from e
            ids = job["ids"]
            rs = p.get("reasoning") if isinstance(p.get("reasoning"), dict) else {}
            resp = {"id": "resp_" + uuid.uuid4().hex, "object": "response", "created_at": int(time.time()),
                    "status": "in_progress", "background": False, "error": None, "incomplete_details": None,
                    "instructions": p.get("instructions"), "max_output_tokens": p.get("max_output_tokens"),
                    "model": app.model_name, "output": [], "parallel_tool_calls": p.get("parallel_tool_calls", True),
                    "previous_response_id": prev_id,
                    "reasoning": {"effort": rs.get("effort"), "summary": rs.get("summary")},
                    "store": p.get("store", True) is not False,
                    "temperature": p.get("temperature") if p.get("temperature") is not None else 0.7,
                    "text": {"format": (p.get("text") or {}).get("format") or {"type": "text"}},
                    "tool_choice": p.get("tool_choice", "auto"), "tools": p.get("tools") or [],
                    "top_p": p.get("top_p") if p.get("top_p") is not None else 0.8,
                    "truncation": p.get("truncation") or "disabled", "usage": None, "user": p.get("user"),
                    "metadata": p.get("metadata") or {}}
            new_id = lambda pre: pre + "_" + uuid.uuid4().hex  # noqa: E731
            msg_item = lambda: {"type": "message", "id": new_id("msg"), "status": "in_progress",  # noqa: E731
                                "role": "assistant", "content": []}
            text_part = lambda t: {"type": "output_text", "text": t, "annotations": [], "logprobs": []}  # noqa: E731
            fc_item = lambda c: {"type": "function_call", "id": new_id("fc"), "call_id": c["id"],  # noqa: E731
                                 "name": c["function"]["name"], "arguments": c["function"]["arguments"],
                                 "status": "completed"}

            def finish(g):
                r = g["r"]
                incomplete = g["finish"] == "length"
                resp["status"] = "incomplete" if incomplete else "completed"
                if incomplete:
                    resp["incomplete_details"] = {"reason": "max_output_tokens"}
                reasoning = "".join(s["text"] for it in resp["output"] if it["type"] == "reasoning" for s in it["summary"])
                rt = min(len(app.tok.encode(reasoning, add_special_tokens=False).ids), r["n_gen"]) if reasoning else 0
                resp["usage"] = {"input_tokens": len(ids), "input_tokens_details": {"cached_tokens": r["n_cached"]},
                                 "output_tokens": r["n_gen"], "output_tokens_details": {"reasoning_tokens": rt},
                                 "total_tokens": len(ids) + r["n_gen"]}
                text = "".join(c["text"] for it in resp["output"] if it["type"] == "message" for c in it["content"])
                resp["output_text"] = text
                if resp["store"]:
                    turn = {"role": "assistant", "content": text}
                    if g["calls"]:
                        turn["tool_calls"] = g["calls"]
                    with app.responses_lock:
                        app.responses[resp["id"]] = (resp, conv + [turn])
                        while len(app.responses) > max(app.responses_max, 0):
                            app.responses.popitem(last=False)

            if not p.get("stream"):
                g = app.chat_generate(job)
                status = "incomplete" if g["finish"] == "length" else "completed"
                if g["reasoning"]:
                    resp["output"].append({"type": "reasoning", "id": new_id("rs"),
                                           "summary": [{"type": "summary_text", "text": g["reasoning"]}]})
                if g["content"] or not g["calls"]:
                    resp["output"].append({**msg_item(), "status": status, "content": [text_part(g["content"] or "")]})
                resp["output"] += [fc_item(c) for c in g["calls"]]
                finish(g)
                return self.send_json(200, resp)

            # streaming: typed events, each with a sequence_number
            seq = [0]

            def ev(typ, **kw):
                self.sse_event({"type": typ, "sequence_number": seq[0], **kw})
                seq[0] += 1

            cur = {"kind": None, "item": None, "text": ""}

            def close_current(status="completed"):
                kind, item, i = cur["kind"], cur["item"], len(resp["output"]) - 1
                if kind == "reasoning":
                    part = {"type": "summary_text", "text": cur["text"]}
                    ev("response.reasoning_summary_text.done", item_id=item["id"], output_index=i, summary_index=0,
                       text=cur["text"])
                    ev("response.reasoning_summary_part.done", item_id=item["id"], output_index=i, summary_index=0,
                       part=part)
                    item["summary"] = [part]
                elif kind == "content":
                    part = text_part(cur["text"])
                    ev("response.output_text.done", item_id=item["id"], output_index=i, content_index=0,
                       text=cur["text"], logprobs=[])
                    ev("response.content_part.done", item_id=item["id"], output_index=i, content_index=0, part=part)
                    item["content"], item["status"] = [part], status
                if kind:
                    ev("response.output_item.done", output_index=i, item=item)
                cur.update(kind=None, item=None, text="")

            def open_item(kind):
                close_current()
                item = {"type": "reasoning", "id": new_id("rs"), "summary": []} if kind == "reasoning" else msg_item()
                resp["output"].append(item)
                i = len(resp["output"]) - 1
                cur.update(kind=kind, item=item, text="")
                ev("response.output_item.added", output_index=i, item=item)
                if kind == "reasoning":
                    ev("response.reasoning_summary_part.added", item_id=item["id"], output_index=i, summary_index=0,
                       part={"type": "summary_text", "text": ""})
                else:
                    ev("response.content_part.added", item_id=item["id"], output_index=i, content_index=0,
                       part=text_part(""))

            def emit(kind, s):
                if not s:
                    return
                if cur["kind"] != kind:
                    open_item(kind)
                cur["text"] += s
                i, iid = len(resp["output"]) - 1, cur["item"]["id"]
                if kind == "reasoning":
                    ev("response.reasoning_summary_text.delta", item_id=iid, output_index=i, summary_index=0, delta=s)
                else:
                    ev("response.output_text.delta", item_id=iid, output_index=i, content_index=0, delta=s, logprobs=[])

            self.sse_start()
            ev("response.created", response=resp)
            ev("response.in_progress", response=resp)
            try:
                g = app.chat_generate(job, emit)
            except (ValueError, EngineError) as e:
                resp["status"] = "failed"
                resp["error"] = {"code": "server_error", "message": str(e)}
                ev("response.failed", response=resp)
                return self.sse_close()
            status = "incomplete" if g["finish"] == "length" else "completed"
            if cur["kind"] == "reasoning":
                close_current()
            if cur["kind"] is None and not g["calls"]:
                open_item("content")  # a response without tool calls always has a message item
            close_current(status)
            for c in g["calls"]:
                item = fc_item(c)
                resp["output"].append(item)
                i = len(resp["output"]) - 1
                ev("response.output_item.added", output_index=i,
                   item={**item, "arguments": "", "status": "in_progress"})
                ev("response.function_call_arguments.delta", item_id=item["id"], output_index=i,
                   delta=item["arguments"])
                ev("response.function_call_arguments.done", item_id=item["id"], output_index=i,
                   name=item["name"], arguments=item["arguments"])
                ev("response.output_item.done", output_index=i, item=item)
            finish(g)
            ev("response.incomplete" if resp["status"] == "incomplete" else "response.completed", response=resp)
            self.sse_close()

        def sse_close(self):
            if not getattr(self, "gone", False):
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    pass

        def completion(self, p):
            prompt = p.get("prompt", "")
            if isinstance(prompt, list):
                if len(prompt) != 1:
                    raise ValueError("only a single prompt is supported")
                prompt = prompt[0]
            ids = prompt if isinstance(prompt, list) else app.tok.encode(prompt, add_special_tokens=False).ids
            if not ids:
                raise ValueError("empty prompt")
            cid, created = "cmpl-" + uuid.uuid4().hex[:24], int(time.time())
            base = {"id": cid, "created": created, "model": app.model_name, "object": "text_completion"}
            if p.get("logprobs") is not None and not isinstance(p.get("logprobs"), bool):
                p = {**p, "top_logprobs": int(p["logprobs"]), "logprobs": True}
            if not p.get("stream"):
                r = app.run(ids, p, None)
                lp = None
                if r["logprobs"] is not None:
                    lp = {"tokens": [e["token"] for e in r["logprobs"]],
                          "token_logprobs": [e["logprob"] for e in r["logprobs"]],
                          "top_logprobs": [{t["token"]: t["logprob"] for t in e["top_logprobs"]} for e in r["logprobs"]]}
                return self.send_json(200, {**base, "choices": [{"index": 0, "text": r["text"], "logprobs": lp,
                                                                 "finish_reason": r["finish"]}],
                                            "usage": self.usage(ids, r)})
            self.sse_start()
            r = app.run(ids, p, lambda d: self.sse({**base, "choices": [{"index": 0, "text": d, "finish_reason": None}]}))
            self.sse({**base, "choices": [{"index": 0, "text": "", "finish_reason": r["finish"]}]})
            self.sse_end()

    return H


def ensure_asmbin(gguf, tokenizer):
    """A ternary GGUF (Q2_0 / PQ2_0) is converted once to <name>.asmbin next to it (or reused)."""
    out = os.path.splitext(gguf)[0] + ".asmbin"
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(gguf):
        return out
    print(f"[server] converting {gguf} -> {out} (once)", file=sys.stderr, flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gguf_q2_to_asmbin.py"), "--gguf", gguf,
                    "--tokenizer", tokenizer, "--out", out + ".tmp"], check=True, stdout=subprocess.DEVNULL)
    os.replace(out + ".tmp", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".asmbin model, or a ternary .gguf (converted once)")
    ap.add_argument("--tokenizer", required=True, help="HF tokenizer.json of the same model")
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "asm-llm-gpu"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--engines", type=int, default=1, help="parallel engines (each holds its own KV cache)")
    ap.add_argument("--ctx", type=int, default=4096, help="context length per engine")
    ap.add_argument("--default-max-tokens", type=int, default=1024)
    ap.add_argument("--max-stored-responses", type=int, default=256,
                    help="responses kept in memory for previous_response_id / GET /v1/responses/{id}")
    ap.add_argument("--model-name", help="name reported by /v1/models (default: file name)")
    ap.add_argument("--api-key", default=os.environ.get("LLMASM_API_KEY"))
    ap.add_argument("--chat-template", choices=("qwen3", "chatml", "llama3"), default="qwen3",
                    help="qwen3: tools + thinking; chatml / llama3: plain chat")
    ap.add_argument("--threads", type=int, default=os.cpu_count(), help="CPU threads per engine (CPU build)")
    ap.add_argument("--bin-cpu", action="store_true", help="use build/asm-llm (CPU) instead of the GPU engine")
    a = ap.parse_args()
    if a.model.endswith(".gguf"):
        a.model = ensure_asmbin(a.model, a.tokenizer)
    if a.bin_cpu:
        a.bin = os.path.join(ROOT, "build", "asm-llm")
    app = App(a)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(app))
    print(f"[server] {app.model_name}: {a.engines} engine(s), ctx {app.max_seq}, http://{a.host}:{a.port}/v1",
          file=sys.stderr, flush=True)
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for e in app.pool.engines:  # engines also exit on stdin EOF; don't wait for that
            try:
                e.proc.kill()
            except Exception:
                pass


if __name__ == "__main__":
    main()
