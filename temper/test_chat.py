"""Tests for temper chat's model plumbing (no GPU, no network, no spend):
provider registry (custom endpoints, keys, 0600, redaction, keyless custom), the memory grounding
check, tool-call repair after an interrupt, and context compaction.  python -m temper.test_chat"""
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
    tmp = tempfile.mkdtemp()
    os.environ["TEMPER_PROVIDERS_FILE"] = str(Path(tmp) / "providers.json")
    os.environ["TEMPER_CHAT_PREFS"] = str(Path(tmp) / "chat.json")
    from . import chat, providers
    providers.REGISTRY = Path(os.environ["TEMPER_PROVIDERS_FILE"])

    # registry
    providers.add_custom("mylab", "https://lab.example/v1/", "sk-labkey-1234567890")
    sp = providers.parse("mylab:coder-7b")
    check("custom provider parses as an API spec", sp.kind == "api" and sp.base_url == "https://lab.example/v1")
    check("its key is redacted", "sk-labkey" not in providers.redact("err sk-labkey-1234567890 x"))
    check("registry file is 0600", (os.stat(providers.REGISTRY).st_mode & 0o777) == 0o600)
    check("custom provider counts as usable", "mylab" in providers.usable_providers())
    try:
        providers.add_custom("openai", "https://x/v1", "k")
        check("built-in names are protected", False)
    except ValueError:
        check("built-in names are protected", True)
    providers.add_custom("nokey", "http://127.0.0.1:9/v1", "")
    try:
        providers.complete("nokey:m", "s", [{"role": "user", "content": "hi"}], retries=0, timeout=1)
        check("keyless custom provider is called (network error expected)", False)
    except providers.ProviderError as e:
        check("keyless custom provider is called (network error expected)", "not set" not in str(e), str(e))
    providers.set_key("deepseek", "sk-deepseek-abcdefgh123")
    check("a stored built-in key fills its env var", os.environ.get("DEEPSEEK_API_KEY") == "sk-deepseek-abcdefgh123")
    check("tool subprocesses never see keys", "DEEPSEEK_API_KEY" not in __import__("temper.agent", fromlist=["x"]).clean_env())
    check("remove custom", providers.remove_custom("mylab") and "mylab" not in providers.PROVIDERS)

    # memory grounding
    ev = ["RESULT: {\"median_ratio\": 1.037, \"base_med_us\": 719.4}", "HUMAN: try ld.shared.v4"]
    check("grounded memory accepted", chat.ungrounded_numbers("- v4 loads: x1.037 at 719.4 us", ev) == [])
    check("invented numbers caught", chat.ungrounded_numbers("1. tile 128x128 gave 2.5x", ev) == ["128", "2.5"])
    check("list markers and headings ignored", chat.ungrounded_numbers("## 1. Goal\n2. none yet", ev) == [])

    # tool-call repair + compaction on a fake brain
    class S:
        memory = type("M", (), {"wait_text": lambda self, t=0: "## Goal\nspeed up glu"})()

        def brief(self):
            return "BRIEF"
    b = chat.ApiBrain.__new__(chat.ApiBrain)
    b.s = S()
    tc = providers.ToolCall("c1", "run_bench", {"kernel": "x"})
    b.messages = [{"role": "user", "human": True, "content": "go"},
                  {"role": "assistant", "content": "", "tool_calls": [tc]}]
    b._close_open_calls("interrupted")
    check("an interrupted tool call gets a result", b.messages[-1].get("tool_call_id") == "c1")
    big = "x" * 4000
    b.messages = []
    for i in range(80):
        b.messages += [{"role": "user", "human": True, "content": f"q{i} {big}"},
                       {"role": "assistant", "content": f"a{i} {big}"}]
    old = chat.CONTEXT_CHARS
    chat.CONTEXT_CHARS = 100_000
    try:
        b.compact()
    finally:
        chat.CONTEXT_CHARS = old
    check("compaction shrinks the context", b.size() < 100_000, b.size())
    check("... starts with the brief + session memory", "SESSION MEMORY" in b.messages[0]["content"]
          and "speed up glu" in b.messages[0]["content"])
    check("... and resumes at a human turn", b.messages[2].get("human") is True)
    check("... keeping the newest turn", b.messages[-1]["content"].startswith("a79"))

    from temper import chat as C
    big = C.LOCAL_MODELS[0]
    check("local model: a local spec on the 27B URL finds its entry",
          C.local_entry("local:bonsai-2.5-27b@http://127.0.0.1:8090/v1") is big)
    os.environ["TEMPER_OPENAI_BASE_URL"] = "http://127.0.0.1:8090/v1/"
    check("... and so does another provider pointed at that URL", C.local_entry("openai:bonsai-2.5-27b") is big)
    del os.environ["TEMPER_OPENAI_BASE_URL"]
    check("... the llm.asm server has no fixed URL", C.local_entry("local:tb17@http://127.0.0.1:8080/v1") is None)
    check("... a remote model is not local", C.local_entry("openai:gpt-5") is None)
    check("... nor a spec that does not parse", C.local_entry("nonsense:x") is None)
    check("refresh_local leaves remote specs alone", C.refresh_local("openai:gpt-5", tmp) == "openai:gpt-5")

    print("TEST_CHAT " + ("PASSED" if not FAILS else f"FAILED: {FAILS}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
