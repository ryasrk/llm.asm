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
| Local models (`/model` > local model; started on the GPU on demand) | `local:bonsai-2.5-27b@http://127.0.0.1:8090/v1`, `local:tb17@…` | asmcode's tools |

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

`/memory` opens a menu (also `/memory on|off|show`): a second model keeps a short session memory (task, decisions,
done, next) in the background after every turn. A draft containing numbers the session never
produced is rejected (a plain event log is kept instead). Long API conversations are compacted onto
the memory, and it carries over when you switch models or continue with `-c`.

```
Memory · a second model keeps a short summary of this session in the background …
  ○ off
 Memory  ↑/↓ Enter · Ctrl+C cancels
   >  1. Turn memory on: choose a local model…
      2. Show the last saved memory
 Memory model: choose a local model (runs on your GPU)
   >  1. Ternary Bonsai 2.5 27B  ★ recommended  shares the main model's server · no extra GPU memory
      2. Ternary Bonsai 1.7B  won't fit: needs 1.2 GB of GPU memory, 0.1 GB free
```

Turning memory on means choosing a local model; the picker says which ones can run now (server
started if needed, stopped on exit if asmcode started it; calls take the GPU lock). When it is on,
the menu offers *change model*, *turn off* and *show*. The status bar shows `memory: Bonsai 2.5 27B
(local)` or `memory off`. An API model can still be set with `/memory model`.

| local model | engine | GPU | as memory |
|---|---|---|---|
| **Ternary Bonsai 2.5 27B** (recommended) | llama.cpp (PrismML), `:8090` | ~7.6 GB, or **none extra** when it is also the main model | grounded summaries; ~5 s per update |
| Ternary Bonsai 1.7B | llm.asm | ~1.2 GB | often ungrounded (drafts rejected) |

The 27B as main model and memory runs on **one server**: the memory call does not cost the main
conversation its cache (llama.cpp keeps the evicted prompt in RAM; measured 2026-12-01, the next main
turn reused 8,183 cached tokens and took 2 s). A main turn sent while a memory update runs waits for it
(a few seconds). The two models do not fit on 8 GB together; the chooser says so instead of starting it.

```bash
asmcode --model bonsai:bonsai-2.5-27b --memory local:bonsai-2.5-27b@http://127.0.0.1:8090/v1
```

## Recommended local model: Ternary Bonsai 2.5 27B

PrismML's ternary build of Qwen3.8-27B (1.76 bits per weight, 6.2 GB) runs entirely on the 8 GB
RTX 5060 through PrismML's llama.cpp fork with MTP speculative decoding
(`local/serve-bonsai-27b.sh`: 8K context, 8-bit KV cache, 128-token prompt micro-batch; the
stock settings run out of memory). Measured 2026-12-01: answers at ~50-78 tok/s, prompts at
~500 tok/s, 7.5 GB peak; it answers general questions well (greetings in the user's language,
the quantum-physics check) and did the read -> edit -> run-and-verify bug fix in asmcode in 8 s.

```bash
asmcode/local/serve-bonsai-27b.sh          # OpenAI API on :8090 (NO_MTP=1: 34 tok/s, 6.3 GB)
asmcode --model bonsai:bonsai-2.5-27b      # after /provider > add: name bonsai, URL http://127.0.0.1:8090/v1
```

Context that fits in 8 GB (filled with real text; trained for 262,144 tokens; research and KV-type
quality numbers: `docs/research/2026-12-context-27b.md`):

| launch | context | answers at full context | quality (KL vs f16 KV) |
|---|---:|---:|---|
| default (MTP, q8 KV, 2K draft window) | 16K | ~38 tok/s | 0.0008 (lossless) |
| `CTX=20480` | 20K | 38 tok/s | 0.0008 |
| `CTX=40960 KV=q4_0` | 40K | 36 tok/s | 0.0047 |
| `CTX=81920 KV=q4_0 NO_MTP=1` | 80K | 24 tok/s | 0.0047 |

Only 16 of the 64 layers keep a KV cache (the other 48 are Gated DeltaNet with a fixed ~150 MB
state), so a token costs ~37 KB at q8 / ~20 KB at q4.

llm.asm cannot run it natively yet (Gated DeltaNet hybrid attention, 128-group ternary weights
with a Hadamard rotation, MTP head); that is the planned next engine target.

Measured on Ternary-Bonsai-1.7B (2026-11-30): as a memory model it invented experiments until the
grounding check was added, and still writes unfounded prose; as the main agent it does not use tools
reliably. Use a stronger model for both until a better local model runs on llm.asm.

## Other commands

`/compact` `/clear` `/cost` `/status` `/help` `/quit`; Ctrl-C stops the agent's turn. Project
instructions are read from `AGENTS.md`, `CLAUDE.md` or `.asmcode.md` in the root.
Sessions: `~/.local/share/asmcode/sessions/`; settings: `~/.config/asmcode/settings.json`.

Tests (no model, no network): `python -m asmcode.test_cli`.
