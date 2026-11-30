# asmcode

A daily-use coding agent harness: run it in any project, on any model, with
[llm.asm](../README.md) as the local inference engine. It is the research track on agent harnesses;
Temper (`../temper/`) is the separate kernel-optimization tool.

```bash
asmcode                    # interactive, in the current directory
asmcode -c                 # continue the last session of this directory
asmcode -p "fix the failing test" --mode auto-edit     # one shot
```

The launcher `~/.local/bin/asmcode` runs `python -m asmcode` from the `harness` branch checkout.

## Terminal UI

- Replies **stream** as they are generated and render as **markdown** (headings, lists, bold /
  italic / `code`, fenced code blocks, quotes, tables, links); reasoning shows as a dim live line.
- After each reply: `⚡ tok/s · tokens · first token` (output tokens over generation time; Codex
  reports no per-token timing, so its rate is over the whole turn). The status bar shows model,
  mode, memory, spend and the last speed.
- Type `/` for the command menu (with descriptions), Tab completes commands and their arguments,
  ↑ recalls history (`~/.local/share/asmcode/history`); pickers (`/model`, `/provider`) use the arrow keys.
- **Esc** or **Ctrl+C** stops the agent's turn (the conversation continues). At the prompt Esc
  clears the line, Ctrl+C clears it and twice on an empty line exits; Ctrl+D exits.
- Needs `prompt_toolkit` (pinned 3.0.52 in `~/LLM/.venv`); without it asmcode falls back to plain
  input and numbered menus.

## Models

`/model` picks the main model (remembered); `/provider` manages where models come from.

| Source | Spec | Tools |
|---|---|---|
| Logged-in agent CLIs (`/provider > sync`) | `claude-code:opus\|sonnet\|haiku`, `codex[:model]` | their own; the conversation is resumed turn to turn |
| OpenAI-compatible / Anthropic APIs | `openai:…`, `openrouter:vendor/model`, `deepseek:…`, `anthropic:…` | asmcode's tools (below) |
| Custom endpoint (`/provider > add`: base URL + key, model list fetched) | `<name>:<model>` | asmcode's tools |
| Local llm.asm (started on the GPU on demand) | `local:tb17@http://127.0.0.1:8080/v1` | asmcode's tools |

Keys live in `~/.config/temper/providers.json` (mode 0600, shared with Temper), are redacted from
errors and are never passed to commands the agent runs.

## Tools and permissions

asmcode's own tools: `read_file`, `list_files`, `grep`, `edit_file`, `write_file`, `run_shell`.
Writes stay inside the project root unless the mode is `yolo`.

| `/mode` | edits | shell |
|---|---|---|
| `ask` (default) | shows the diff, asks y / n / a(lways) | asks |
| `auto-edit` | applied | asks |
| `yolo` | applied | runs |

Claude Code and Codex get the matching setting of their own. When Claude Code is refused a tool in
`ask` / `auto-edit`, asmcode asks you and, on yes, **runs exactly that call itself** and hands the
output back, so nothing broader than what you saw is ever allowed. `/undo` reverts asmcode's own
edits (use `/diff` and git for the CLIs').

## Memory

`/memory on|off|model|local|show`: a second model keeps a short session memory (task, decisions,
done, next) in the background after every turn. A draft containing numbers the session never
produced is rejected (a plain event log is kept instead). Long API conversations are compacted onto
the memory, and it carries over when you switch models or continue with `-c`. The local llm.asm
model can do it; its calls take the GPU lock.

Measured on Ternary-Bonsai-1.7B (2026-11-30): as a memory model it invented experiments until the
grounding check was added, and still writes unfounded prose; as the main agent it does not use tools
reliably. Use a stronger model for both until a better local model runs on llm.asm.

## Other commands

`/compact` `/clear` `/cost` `/status` `/help` `/quit`; Ctrl-C stops the agent's turn. Project
instructions are read from `AGENTS.md`, `CLAUDE.md` or `.asmcode.md` in the root.
Sessions: `~/.local/share/asmcode/sessions/`; settings: `~/.config/asmcode/settings.json`.

Tests (no model, no network): `python -m asmcode.test_cli`.
