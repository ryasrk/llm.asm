"""Cloud / local LLM providers for Temper (contract; implementation in progress).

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
"""
