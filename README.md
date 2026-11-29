# Single-agent

A single AI agent built step by step on [DeepSeek](https://api-docs.deepseek.com/), starting from a plain chat loop and growing one feature per version.

## Current version: v2 — code Q&A agent

Ask questions about a code project on your computer, such as "where is the login logic?" or "how does it stop a loop?". The agent explores the project with its tools, reads the relevant code, and answers with `path:line` references to what it read. If the project does not contain the answer, it is told to say so instead of guessing.

It runs in the terminal on DeepSeek (`deepseek-v4-pro`). Replies stream in as they are generated, and the model remembers earlier questions, so you can ask follow-ups.

No agent framework: the loop is written by hand with the `anthropic` SDK, so every step is visible in `agent.py`. The tools are in `tools.py`.

Example session, asking about this project:

```
You: How does the agent stop a confused model from looping forever?

DeepSeek:
  [tool] list_files({}) -> README.md agent.py deepseek.ps1 pyproject.toml tools.py uv.lock
  [tool] search_code({"query": "loop"}) -> README.md:3: A single AI agent built step by step on ...

DeepSeek:
  [tool] read_file({"path": "agent.py"}) -> 1: """Single-agent v2: a code Q&A agent on DeepSeek. ...

DeepSeek: The agent stops a confused model from looping forever with a hard cap on
the number of model calls per user message.

- `MAX_STEPS = 10` is defined as "most model calls per user message" — `agent.py:13`
- The agent loop runs at most that many times: `for _ in range(MAX_STEPS):` — `agent.py:30`
- If the model still keeps requesting tools after 10 steps, the loop exits and the
  turn ends without a final answer — `agent.py:61-62`
```

### Tools

The tools are built for reading code: find the files, search them, then read just the part that matters.

| Tool | What it does |
|---|---|
| `list_files` | Lists the project's files as relative paths, at most 200 at a time |
| `search_code` | Finds a word or phrase in the project (plain text, not case-sensitive) and returns `path:line: text`, at most 50 matches |
| `read_file` | Reads a text file with line numbers, or only `start_line` to `end_line` of it |

Safety rules shared by all three:

- They only read. Nothing can be changed or deleted.
- They stay inside the project folder: paths that lead outside it, including through links, are refused.
- Hidden files and folders (`.env`, `.git`, `.venv`) and dependency folders (`node_modules`, `__pycache__`) are never listed, searched or read, so the API key in `.env` can't reach the model.
- Files over 100 KB and files that are not UTF-8 text are skipped.

### The agent loop (from v1)

For each user message, `agent_turn()` repeats these steps:

1. Send the conversation and the tool definitions to the model.
2. If the reply stops with `stop_reason == "tool_use"`, run every `tool_use` block in it.
3. Send all the results back in one user message, as `tool_result` blocks matched by `tool_use_id`.
4. Go back to step 1. Stop when the model answers without asking for a tool, or after 10 model calls so a confused model can't loop forever.

A tool that fails returns its error as a `tool_result` instead of crashing the program, so the model can fix its call or explain the problem. DeepSeek ignores the `is_error` flag, so the error text also starts with `Error:`.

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

Then start the agent from the project folder. With no folder given, it answers questions about this project; give a path to ask about another one:

```powershell
.\deepseek
.\deepseek C:\path\to\another\project
```

This runs `deepseek.ps1`, which is short for `uv run --locked --env-file .env agent.py` plus the folder you give.

The key has its own variable name so it doesn't clash with tools that read `ANTHROPIC_API_KEY`.

Type `exit` or press Ctrl+C to quit.

## Roadmap

- [x] **v0**: terminal chat with conversation history
- [x] **v1**: hand-written agent loop with 3 tools
- [x] **v2**: a concrete use case, with tools designed for it (code Q&A)
- [ ] **v3**: tests and a small eval set to measure success rate
- [ ] **v4**: error handling, retries, logging and token cost tracking
- [ ] **v5**: context management or memory, possibly MCP
- [ ] **v6**: CI with GitHub Actions, plus a simple web UI or Docker image
