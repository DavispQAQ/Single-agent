# Single-agent

A single AI agent built step by step on [DeepSeek](https://api-docs.deepseek.com/), starting from a plain chat loop and growing one feature per version.

## Current version: v1 — agent loop with tools

A multi-turn chat with DeepSeek (`deepseek-v4-pro`) in the terminal that can now call tools. Replies stream in as they are generated, and the model remembers earlier turns.

No agent framework: the loop is written by hand with the `anthropic` SDK, so every step is visible in `agent.py`.

### The agent loop

For each user message, `agent_turn()` repeats these steps:

1. Send the conversation and the tool definitions to the model.
2. If the reply stops with `stop_reason == "tool_use"`, run every `tool_use` block in it.
3. Send all the results back in one user message, as `tool_result` blocks matched by `tool_use_id`.
4. Go back to step 1. Stop when the model answers without asking for a tool, or after 10 model calls so a confused model can't loop forever.

A tool that fails returns its error as a `tool_result` with `is_error: true`, so the model can fix its call or explain the problem instead of the program crashing.

### Tools

| Tool | What it does | Safety |
|---|---|---|
| `get_current_time` | Local date and time with UTC offset | Read-only |
| `calculate` | Arithmetic: `+ - * / // % **` and parentheses | Parses the expression with `ast` and allows only numbers and operators; never calls `eval()`. Exponents above 100 are refused |
| `read_file` | Reads a UTF-8 text file | Only inside the working folder; hidden files and folders (`.env`, `.git`) are refused; files over 100 KB are refused |

Example session:

```
You: What time is it right now, and what is 17.5% of 2394?

DeepSeek:
  [tool] get_current_time({}) -> 2026-11-29T01:16:09+11:00
  [tool] calculate({"expression": "17.5 / 100 * 2394"}) -> 418.95

DeepSeek: Right now it's 1:16 AM on November 29, 2026 (UTC+11).
17.5% of 2394 is 418.95.
```

### Conversation history (from v0)

- DeepSeek offers an [Anthropic-compatible API](https://api-docs.deepseek.com/guides/anthropic_api), so the program uses the `anthropic` Python SDK pointed at `https://api.deepseek.com/anthropic`.
- The API keeps no state, so the program stores every message in a list and resends the whole conversation each turn.
- The full reply is stored, not just its text. This keeps the history exactly as the model returned it, and the agent loop depends on it: each `tool_use` block must stay in the history next to its `tool_result`.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and an API key from the [DeepSeek Platform](https://platform.deepseek.com/).

Put the key in a `.env` file in the project folder. Git ignores this file, so the key is never committed:

```
DEEPSEEK_API_KEY=sk-...
```

Then start the chat from the project folder:

```powershell
.\deepseek
```

This runs `deepseek.ps1`, which is short for `uv run --locked --env-file .env agent.py`.

The key has its own variable name so it doesn't clash with tools that read `ANTHROPIC_API_KEY`.

Type `exit` or press Ctrl+C to quit.

## Roadmap

- [x] **v0**: terminal chat with conversation history
- [x] **v1**: hand-written agent loop with 3 tools
- [ ] **v2**: a concrete use case, with tools designed for it
- [ ] **v3**: tests and a small eval set to measure success rate
- [ ] **v4**: error handling, retries, logging and token cost tracking
- [ ] **v5**: context management or memory, possibly MCP
- [ ] **v6**: CI with GitHub Actions, plus a simple web UI or Docker image
