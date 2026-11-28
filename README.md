# Single-agent

A single AI agent built step by step on [DeepSeek](https://api-docs.deepseek.com/), starting from a plain chat loop and growing one feature per version.

## Current version: v0 — terminal chat

A multi-turn chat with DeepSeek (`deepseek-v4-pro`) in the terminal. Replies stream in as they are generated, and the model remembers earlier turns.

How it works (`agent.py`):

- DeepSeek offers an [Anthropic-compatible API](https://api-docs.deepseek.com/guides/anthropic_api), so the program uses the `anthropic` Python SDK pointed at `https://api.deepseek.com/anthropic`.
- The API keeps no state, so the program stores every message in a list and resends the whole conversation each turn.
- The full reply is stored, not just its text, so the history the API sees is exactly what it sent.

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
- [ ] **v1**: hand-written agent loop with 2–3 tools
- [ ] **v2**: a concrete use case, with tools designed for it
- [ ] **v3**: tests and a small eval set to measure success rate
- [ ] **v4**: error handling, retries, logging and token cost tracking
- [ ] **v5**: context management or memory, possibly MCP
- [ ] **v6**: CI with GitHub Actions, plus a simple web UI or Docker image
