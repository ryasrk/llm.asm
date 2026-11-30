#!/usr/bin/env python3
"""
Tests of the OpenAI Responses API (POST /v1/responses, GET/DELETE /v1/responses/{id}) of
scripts/server.py, against the CPU build and the tiny SmolLM2-135M model (no GPU needed):

  make inference
  ~/LLM/.venv/bin/python scripts/test_server_responses.py [-v]

Paths can be overridden with LLMASM_BIN, LLMASM_MODEL, LLMASM_TOKENIZER. The server runs with the
qwen3 chat template (SmolLM2 shares its <|im_start|> / <|im_end|> tokens), which tools need.
The model's answers are poor; the tests check the protocol, determinism and the chat-core mapping.
"""
import json, os, socket, subprocess, sys, time, unittest, urllib.error, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BIN = os.environ.get("LLMASM_BIN", os.path.join(ROOT, "build", "asm-llm"))
MODEL = os.environ.get("LLMASM_MODEL", os.path.join(ROOT, "models", "smollm2-135m-q8_0.asmbin"))
TOKENIZER = os.environ.get("LLMASM_TOKENIZER", os.path.join(ROOT, "models", "smollm2-135m", "tokenizer.json"))

WEATHER = {"type": "function", "name": "get_weather", "description": "Get the current weather for a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
CLOCK = {"type": "function", "name": "get_time", "description": "Get the current time",
         "parameters": {"type": "object", "properties": {}}}

TEXT_EVENTS = ["response.created", "response.in_progress", "response.output_item.added",
               "response.content_part.added"]
TEXT_TAIL = ["response.output_text.done", "response.content_part.done", "response.output_item.done"]


class Server:
    def __init__(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        self.log = open(os.path.join(ROOT, "build", "test_server_responses.log"), "w")
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "scripts", "server.py"), "--bin", BIN, "--model", MODEL,
             "--tokenizer", TOKENIZER, "--threads", "4", "--ctx", "2048", "--port", str(self.port),
             "--chat-template", "qwen3", "--max-stored-responses", "8"], stderr=self.log)
        for _ in range(300):
            try:
                urllib.request.urlopen(self.url("/health"), timeout=1)
                return
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError("server exited; see build/test_server_responses.log")
                time.sleep(0.1)
        raise RuntimeError("server did not come up")

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def request(self, method, path, body=None, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(self.url(path), data, {"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=300) as f:
                return f.status, f.headers.get("Content-Type", ""), f.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers.get("Content-Type", ""), e.read().decode()

    def post(self, path, body=None, raw=None):
        code, _, text = self.request("POST", path, body, raw)
        return code, json.loads(text)

    def stream(self, body):
        """POST a streaming request; returns the list of (event-line type, data object)."""
        code, ctype, text = self.request("POST", "/v1/responses", {**body, "stream": True})
        assert code == 200, (code, text)
        assert ctype.startswith("text/event-stream"), ctype
        events = []
        for block in text.split("\n\n"):
            if not block.strip():
                continue
            ev, data = None, None
            for line in block.split("\n"):
                if line.startswith("event: "):
                    ev = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
            events.append((ev, data))
        return events

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


class ResponsesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = Server()

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def resp(self, body, code=200):
        c, r = self.srv.post("/v1/responses", body)
        self.assertEqual(c, code, r)
        return r

    def check_events(self, events):
        """Common invariants: event line == data.type, sequence numbers 0..n-1, ends in a terminal event."""
        for i, (ev, d) in enumerate(events):
            self.assertEqual(ev, d["type"])
            self.assertEqual(d["sequence_number"], i)
        types = [d["type"] for _, d in events]
        self.assertEqual(types[:2], ["response.created", "response.in_progress"])
        self.assertIn(types[-1], ("response.completed", "response.incomplete"))
        self.assertEqual(events[0][1]["response"]["status"], "in_progress")
        self.assertEqual(events[0][1]["response"]["output"], [])
        return types

    # --- plain text
    def test_text_nonstream(self):
        r = self.resp({"model": "x", "input": "Tell me about cats.", "max_output_tokens": 24, "temperature": 0,
                       "metadata": {"k": "v"}})
        self.assertTrue(r["id"].startswith("resp_"))
        self.assertEqual(r["object"], "response")
        self.assertIsInstance(r["created_at"], int)
        self.assertIn(r["status"], ("completed", "incomplete"))
        self.assertEqual(r["metadata"], {"k": "v"})
        self.assertIsNone(r["error"])
        self.assertEqual(len(r["output"]), 1)
        m = r["output"][0]
        self.assertEqual((m["type"], m["role"]), ("message", "assistant"))
        self.assertTrue(m["id"].startswith("msg_"))
        self.assertEqual(m["content"][0]["type"], "output_text")
        self.assertEqual(r["output_text"], m["content"][0]["text"])
        self.assertTrue(r["output_text"])
        u = r["usage"]
        self.assertEqual(u["total_tokens"], u["input_tokens"] + u["output_tokens"])
        self.assertIn("cached_tokens", u["input_tokens_details"])
        self.assertLessEqual(u["output_tokens"], 24)

    def test_stream_matches_nonstream(self):
        body = {"input": [{"role": "user", "content": [{"type": "input_text", "text": "Write a haiku about rain."}]}],
                "max_output_tokens": 40, "temperature": 0, "seed": 3}
        ref = self.resp(body)
        events = self.srv.stream(body)
        types = self.check_events(events)
        n_delta = types.count("response.output_text.delta")
        self.assertGreater(n_delta, 1)
        self.assertEqual(types, TEXT_EVENTS + ["response.output_text.delta"] * n_delta + TEXT_TAIL + [types[-1]])
        deltas = "".join(d["delta"] for _, d in events if d["type"] == "response.output_text.delta")
        self.assertEqual(deltas, ref["output_text"])
        done = [d for _, d in events if d["type"] == "response.output_text.done"][0]
        self.assertEqual(done["text"], ref["output_text"])
        item_ids = {d["item_id"] for _, d in events if "item_id" in d}
        self.assertEqual(len(item_ids), 1)
        final = events[-1][1]["response"]
        self.assertEqual(final["output_text"], ref["output_text"])
        self.assertEqual(final["status"], ref["status"])
        self.assertEqual(final["usage"]["output_tokens"], ref["usage"]["output_tokens"])
        self.assertEqual(final["output"][0]["content"][0]["text"], ref["output_text"])
        # the stored streamed response is retrievable
        code, _, text = self.srv.request("GET", f"/v1/responses/{final['id']}")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(text)["output_text"], ref["output_text"])

    def test_same_path_as_chat_completions(self):
        """instructions + input == system + user messages of /v1/chat/completions (greedy)."""
        r = self.resp({"instructions": "You are a pirate.", "input": "Say hello.", "max_output_tokens": 20,
                       "temperature": 0})
        c, chat = self.srv.post("/v1/chat/completions", {
            "messages": [{"role": "system", "content": "You are a pirate."}, {"role": "user", "content": "Say hello."}],
            "max_tokens": 20, "temperature": 0})
        self.assertEqual(c, 200)
        self.assertEqual(r["output_text"], chat["choices"][0]["message"]["content"])
        self.assertEqual(r["usage"]["input_tokens"], chat["usage"]["prompt_tokens"])
        # a developer message in input is the same system prompt as instructions
        r2 = self.resp({"input": [{"type": "message", "role": "developer", "content": "You are a pirate."},
                                  {"role": "user", "content": "Say hello."}], "max_output_tokens": 20, "temperature": 0})
        self.assertEqual(r2["output_text"], r["output_text"])

    # --- limits
    def test_max_output_tokens_incomplete(self):
        body = {"input": "Write a long story about a dragon.", "max_output_tokens": 3, "temperature": 0}
        r = self.resp(body)
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(r["incomplete_details"], {"reason": "max_output_tokens"})
        self.assertEqual(r["usage"]["output_tokens"], 3)
        self.assertEqual(r["output"][0]["status"], "incomplete")
        self.assertEqual(r["max_output_tokens"], 3)
        events = self.srv.stream(body)
        types = self.check_events(events)
        self.assertEqual(types[-1], "response.incomplete")
        fin = events[-1][1]["response"]
        self.assertEqual(fin["incomplete_details"], {"reason": "max_output_tokens"})
        self.assertEqual(fin["output_text"], r["output_text"])

    # --- tools
    def test_tools_round_trip(self):
        body = {"input": "What is the weather in Paris?", "tools": [WEATHER, CLOCK],
                "tool_choice": {"type": "function", "name": "get_weather"}, "max_output_tokens": 60, "temperature": 0}
        r = self.resp(body)
        self.assertEqual(r["status"], "completed")
        calls = [o for o in r["output"] if o["type"] == "function_call"]
        self.assertEqual(len(calls), 1, r["output"])
        fc = calls[0]
        self.assertEqual(fc["name"], "get_weather")
        self.assertTrue(fc["call_id"].startswith("call_"))
        self.assertTrue(fc["id"].startswith("fc_"))
        self.assertIsInstance(json.loads(fc["arguments"]), dict)
        self.assertEqual(fc["status"], "completed")
        self.assertEqual(r["tools"], [WEATHER, CLOCK])  # echoed as given (flat)

        # continuation by previous_response_id: only the tool output is sent
        out = {"type": "function_call_output", "call_id": fc["call_id"], "output": '{"temp_c": 21, "sky": "clear"}'}
        r2 = self.resp({"previous_response_id": r["id"], "input": [out], "tools": [WEATHER],
                        "max_output_tokens": 30, "temperature": 0})
        self.assertEqual(r2["previous_response_id"], r["id"])
        self.assertTrue(r2["output"])
        # the prompt holds the earlier turn: KV of r's prompt (tools + question) is reused
        self.assertGreater(r2["usage"]["input_tokens"], r["usage"]["input_tokens"])
        self.assertGreater(r2["usage"]["input_tokens_details"]["cached_tokens"], r["usage"]["input_tokens"] // 2)

        # the same conversation sent statelessly (function_call item + its output) gives the same answer
        fc_in = {"type": "function_call", "call_id": fc["call_id"], "name": fc["name"], "arguments": fc["arguments"]}
        r3 = self.resp({"input": [{"role": "user", "content": "What is the weather in Paris?"}, fc_in, out],
                        "tools": [WEATHER], "max_output_tokens": 30, "temperature": 0, "store": False})
        self.assertEqual(r3["usage"]["input_tokens"], r2["usage"]["input_tokens"])
        self.assertEqual(r3["output_text"], r2["output_text"])
        self.assertEqual([o["type"] for o in r3["output"]], [o["type"] for o in r2["output"]])
        # and with tool_choice "none" the model answers in text
        r4 = self.resp({"previous_response_id": r["id"], "input": [out], "tools": [WEATHER], "tool_choice": "none",
                        "max_output_tokens": 30, "temperature": 0})
        self.assertEqual([o["type"] for o in r4["output"]], ["message"])
        self.assertTrue(r4["output_text"])

    def test_tools_streaming(self):
        body = {"input": "What time is it?", "tools": [CLOCK], "tool_choice": "required", "max_output_tokens": 40,
                "temperature": 0}
        ref = self.resp(body)
        events = self.srv.stream(body)
        types = self.check_events(events)
        self.assertEqual(types, ["response.created", "response.in_progress", "response.output_item.added",
                                 "response.function_call_arguments.delta", "response.function_call_arguments.done",
                                 "response.output_item.done", "response.completed"])
        added, done = events[2][1], events[5][1]
        self.assertEqual(added["item"]["type"], "function_call")
        self.assertEqual(added["item"]["status"], "in_progress")
        self.assertEqual(added["item"]["arguments"], "")
        self.assertEqual(done["item"]["name"], "get_time")
        self.assertEqual(events[4][1]["arguments"], events[3][1]["delta"])
        self.assertEqual(done["item"]["arguments"], ref["output"][-1]["arguments"])
        self.assertEqual(events[-1][1]["response"]["output"][-1]["call_id"], done["item"]["call_id"])

    # --- conversation state
    def test_previous_response_and_store(self):
        r1 = self.resp({"instructions": "Be brief.", "input": "My name is Ada.", "max_output_tokens": 12,
                        "temperature": 0})
        r2 = self.resp({"previous_response_id": r1["id"], "input": "What is my name?", "max_output_tokens": 12,
                        "temperature": 0})
        # r2's prompt = r1's conversation (without its instructions, which do not carry over) + the new turn
        self.assertGreater(r2["usage"]["input_tokens"], r1["usage"]["output_tokens"])
        r2b = self.resp({"input": [{"role": "user", "content": "My name is Ada."},
                                   {"role": "assistant", "content": r1["output_text"]},
                                   {"role": "user", "content": "What is my name?"}],
                         "max_output_tokens": 12, "temperature": 0})
        self.assertEqual(r2b["usage"]["input_tokens"], r2["usage"]["input_tokens"])
        self.assertEqual(r2b["output_text"], r2["output_text"])

        code, ctype, text = self.srv.request("GET", f"/v1/responses/{r2['id']}")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(text), r2)
        # store: false is not retrievable and cannot be continued
        r3 = self.resp({"input": "hi", "max_output_tokens": 2, "store": False})
        self.assertFalse(r3["store"])
        code, _, text = self.srv.request("GET", f"/v1/responses/{r3['id']}")
        self.assertEqual(code, 404)
        self.assertEqual(json.loads(text)["error"]["code"], "not_found")
        # DELETE
        code, _, text = self.srv.request("DELETE", f"/v1/responses/{r2['id']}")
        self.assertEqual((code, json.loads(text)["deleted"]), (200, True))
        self.assertEqual(self.srv.request("GET", f"/v1/responses/{r2['id']}")[0], 404)

    def test_store_is_bounded(self):
        first = self.resp({"input": "a", "max_output_tokens": 1})
        for _ in range(8):  # the test server keeps 8
            self.resp({"input": "b", "max_output_tokens": 1})
        self.assertEqual(self.srv.request("GET", f"/v1/responses/{first['id']}")[0], 404)

    # --- JSON mode
    def test_json_object(self):
        r = self.resp({"input": "Describe a cat as JSON with name and age.", "text": {"format": {"type": "json_object"}},
                       "max_output_tokens": 200, "temperature": 0})
        self.assertEqual(r["status"], "completed")
        self.assertIsInstance(json.loads(r["output_text"]), dict)
        self.assertEqual(r["text"], {"format": {"type": "json_object"}})
        schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        r = self.resp({"input": "Give me a person.", "text": {"format": {"type": "json_schema", "name": "person",
                                                                         "schema": schema, "strict": True}},
                       "max_output_tokens": 200, "temperature": 0.7, "seed": 5})
        self.assertEqual(r["status"], "completed")
        self.assertIsInstance(json.loads(r["output_text"]), dict)

    # --- reasoning
    def test_reasoning_item(self):
        body = {"input": "Think about 2+2.", "reasoning": {"effort": "medium"}, "max_output_tokens": 16,
                "temperature": 0}
        r = self.resp(body)
        self.assertEqual(r["output"][0]["type"], "reasoning")
        self.assertTrue(r["output"][0]["id"].startswith("rs_"))
        summary = r["output"][0]["summary"]
        self.assertEqual(summary[0]["type"], "summary_text")
        self.assertTrue(summary[0]["text"])
        self.assertEqual(r["reasoning"]["effort"], "medium")
        self.assertGreater(r["usage"]["output_tokens_details"]["reasoning_tokens"], 0)
        events = self.srv.stream(body)
        types = self.check_events(events)
        self.assertEqual(types[2:4], ["response.output_item.added", "response.reasoning_summary_part.added"])
        self.assertIn("response.reasoning_summary_text.delta", types)
        self.assertIn("response.reasoning_summary_text.done", types)
        fin = events[-1][1]["response"]
        self.assertEqual(fin["output"][0]["type"], "reasoning")
        self.assertEqual(fin["output"][-1]["type"], "message")  # always a message item when no tool calls
        # effort "minimal" / no reasoning: no reasoning item
        r = self.resp({**body, "reasoning": {"effort": "minimal"}})
        self.assertEqual([o["type"] for o in r["output"]], ["message"])

    # --- errors
    def test_errors(self):
        def err(body=None, raw=None, code=400):
            c, r = self.srv.post("/v1/responses", body, raw)
            self.assertEqual(c, code, r)
            self.assertIn("message", r["error"])
            self.assertIn("type", r["error"])
            return r["error"]

        err(raw=b"{not json")
        err(raw=b"[1, 2]")
        e = err({"model": "x"})
        self.assertEqual(e["param"], "input")
        err({"input": 5})
        err({"input": [{"type": "web_search_call", "id": "x"}]})
        err({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:,"}]}]})
        err({"input": [{"role": "robot", "content": "hi"}]})
        err({"input": "hi", "text": {"format": {"type": "yaml"}}})
        err({"input": "hi", "tool_choice": "sometimes"})
        err({"input": "hi", "max_output_tokens": 0})
        err({"input": "hi", "tools": [WEATHER], "text": {"format": {"type": "json_object"}}})
        err({"input": "hi", "background": True})
        e = err({"input": "hi", "previous_response_id": "resp_doesnotexist"})
        self.assertEqual(e["code"], "previous_response_not_found")
        err({"input": "x" * 20000})  # longer than the 2048-token context
        code, _, text = self.srv.request("GET", "/v1/responses/resp_nope")
        self.assertEqual(code, 404)
        self.assertEqual(json.loads(text)["error"]["code"], "not_found")
        self.assertEqual(self.srv.request("DELETE", "/v1/responses/resp_nope")[0], 404)
        # the server keeps working after errors
        self.resp({"input": "ok", "max_output_tokens": 2})

    # --- chat completions still behave (same core)
    def test_chat_completions_unchanged(self):
        body = {"messages": [{"role": "user", "content": "Name three fruits."}], "max_tokens": 24, "temperature": 0}
        c, ref = self.srv.post("/v1/chat/completions", body)
        self.assertEqual(c, 200)
        text = ref["choices"][0]["message"]["content"]
        code, _, raw = self.srv.request("POST", "/v1/chat/completions", {**body, "stream": True})
        chunks = [json.loads(line[6:]) for line in raw.split("\n") if line.startswith("data: {")]
        self.assertTrue(raw.rstrip().endswith("data: [DONE]"))
        self.assertEqual("".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks), text)
        tool = {"type": "function", "function": {k: WEATHER[k] for k in ("name", "description", "parameters")}}
        c, r = self.srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Weather in Rome?"}],
                                                      "tools": [tool], "tool_choice": "required", "max_tokens": 60,
                                                      "temperature": 0})
        self.assertEqual(c, 200)
        self.assertEqual(r["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(r["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather")


class StreamCoreTest(unittest.TestCase):
    """The streaming chat core with scripted text deltas (no engine)."""

    def stream(self, deltas, thinking=True, tools=()):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import server
        app = server.App.__new__(server.App)

        def run(ids, p, cb):
            for d in deltas:
                cb(d)
            return {"text": "".join(deltas), "finish": "stop", "n_gen": len(deltas), "n_cached": 0, "logprobs": None}
        app.run = run
        out = []
        job = {"ids": [], "p": {}, "tools": list(tools), "thinking": thinking, "prefix": "", "suffix": ""}
        g = app.chat_generate(job, lambda kind, s: out.append((kind, s)))
        join = lambda k: "".join(s for kk, s in out if kk == k)  # noqa: E731
        return join("reasoning"), join("content"), g

    def test_split_think_tags(self):
        r, c, _ = self.stream(["<", "think>\n", "plan", " it", "</th", "ink>\n\n", "Hello", "."])
        self.assertEqual((r, c), ("\nplan it", "\n\nHello."))

    def test_reasoning_cut_off(self):
        r, c, _ = self.stream(["<think>", "still thinking ab", "out it"])
        self.assertEqual((r, c), ("still thinking about it", ""))

    def test_tool_call_after_reasoning(self):
        r, c, g = self.stream(["<think>x</think>", "ok ", "<tool", '_call>\n{"name": "f", "arguments": {}}\n</tool_call>'],
                              tools=[{"type": "function", "function": {"name": "f"}}])
        self.assertEqual((r, c), ("x", "ok "))
        self.assertEqual(g["calls"][0]["function"]["name"], "f")


class CancelTest(unittest.TestCase):
    """A client that disconnects in the middle of a stream (Esc in an agent UI, a timeout) must not
    leave its unread tokens in the engine: the next request on that engine has to get its own
    answer. One engine, so the second request is guaranteed to reuse it."""

    @classmethod
    def setUpClass(cls):
        cls.srv = Server()

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def chat(self, content, max_tokens=24):
        c, r = self.srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": content}],
                                                      "max_tokens": max_tokens, "temperature": 0})
        self.assertEqual(c, 200, r)
        return r["choices"][0]["message"]["content"]

    def test_cancelled_stream_does_not_leak(self):
        want = self.chat("Say hello.")
        body = json.dumps({"messages": [{"role": "user", "content": "Count from 1 to 300, one number per line."}],
                           "max_tokens": 400, "temperature": 0, "stream": True}).encode()
        req = urllib.request.Request(self.srv.url("/v1/chat/completions"), body, {"Content-Type": "application/json"})
        f = urllib.request.urlopen(req, timeout=60)
        got = 0
        for line in f:                     # read a few chunks, then hang up mid-stream
            if line.startswith(b"data: {"):
                got += 1
                if got >= 3:
                    break
        f.fp.raw._sock.shutdown(socket.SHUT_RDWR) if hasattr(f.fp, "raw") else None
        f.close()
        time.sleep(0.5)
        for _ in range(2):                 # the engine must be clean for every following request
            self.assertEqual(self.chat("Say hello."), want)


if __name__ == "__main__":
    for path in (BIN, MODEL, TOKENIZER):
        if not os.path.exists(path):
            sys.exit(f"missing {path} (build with `make inference`; set LLMASM_BIN / LLMASM_MODEL / LLMASM_TOKENIZER)")
    unittest.main()
