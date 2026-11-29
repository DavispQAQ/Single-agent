# Single-agent

A single AI agent built step by step on [DeepSeek](https://api-docs.deepseek.com/), starting from a plain chat loop and growing one feature per version.

## Current version: v4 — code Q&A agent with retries, logging and cost tracking

Ask questions about a code project on your computer, such as "where is the login logic?" or "how does it stop a loop?". The agent explores the project with its tools, reads the relevant code, and answers with `path:line` references to what it read. If the project does not contain the answer, it is told to say so instead of guessing.

It runs in the terminal on DeepSeek (`deepseek-v4-pro`). Replies stream in as they are generated, and the model remembers earlier questions, so you can ask follow-ups.

No agent framework: the loop is written by hand with the `anthropic` SDK, so every step is visible in `agent.py`. The tools are in `tools.py`.

Example session, asking about this project (every `path:line` in the answer was checked against the code):

```
You: How does the agent stop a confused model from looping forever?

DeepSeek:
  [tool] list_files({}) -> README.md agent.py deepseek.ps1 pyproject.toml tools.py uv.lock evals/cases.json ...

DeepSeek:
  [tool] read_file({"path": "agent.py"}) -> 1: """Single-agent v4: a code Q&A agent on DeepSeek, ...

DeepSeek:
  [tool] read_file({"path": "tests/test_agent.py"}) -> 1: """Tests for the agent loop. ...

DeepSeek: The agent caps the number of model calls per user question with `MAX_STEPS`:

- `MAX_STEPS = 10` is defined in agent.py:15 with the comment "so a confused model can't loop forever."
- The loop runs `for step in range(1, MAX_STEPS + 1)` in agent.py:69, so it will make at most 10 model calls.
- After 10 calls with no final answer, it logs a warning, prints `(Stopped after 10 model calls
  without a final answer.)`, and returns an empty string — see agent.py:108-110.

This behavior is also tested in tests/test_agent.py:102-109 (`test_stops_a_model_that_never_finishes`),
which sets `MAX_STEPS` to 3 and asserts the fake client is only called 3 times.
  [this session so far: 10,342 input tokens (5,632 cached), 585 output tokens, about $0.0088]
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

### Reliability and cost (v4)

**Retries.** The SDK retries network errors, timeouts, rate limits (429) and server errors (5xx) on its own, waiting longer before each try. `MAX_RETRIES = 3` sets how many times.

**Errors don't crash the chat.** If a model call still fails after the retries, `agent_turn()` removes the unfinished question from the history, so the history only ever holds complete turns, and raises the error again. `main()` catches it and prints a reason you can act on:

| Problem | What you see |
|---|---|
| Wrong API key (401) | `DeepSeek rejected the API key. Check DEEPSEEK_API_KEY in .env.` |
| Balance used up (402) or another API error | `DeepSeek answered with error 402: ...` with DeepSeek's own message |
| No network, even after retries | `Could not reach DeepSeek, even after 3 retries (...)` |
| No key at all | The program stops at once and says where the key goes |

Then you can ask the question again. A failing tool was already handled in v1: its error goes back to the model as a tool result.

**Logging.** Every run appends to `logs/agent.log` (ignored by git), so the terminal stays clean. It records each model call (stop reason, tokens, seconds), each tool call (input, and the size of the result or the error), every HTTP request and retry from the SDK, and full tracebacks for failures. It logs at INFO level, not DEBUG, because the SDK's debug messages contain full request details.

```
INFO agent: model call 1: stop_reason=tool_use, 79 input + 640 cached + 80 output tokens, 1.8s
INFO agent: tool search_code({"query": "class Book"}) -> 33 characters
INFO agent: tool read_file({"path": "bookshop/models.py"}) -> 142 characters
INFO agent: model call 3: stop_reason=end_turn, 81 input + 896 cached + 148 output tokens, 2.6s
```

**Token cost.** Each reply's `usage` says how many tokens it used. `Spend` adds them up and prices them with DeepSeek's [published prices](https://api-docs.deepseek.com/quick_start/pricing) for `deepseek-v4-pro`, in US dollars per million tokens:

| Token kind | Price | Note |
|---|---|---|
| Input | $1.32 | |
| Cached input | $0.044 | Input DeepSeek saw recently. The conversation is resent every call, so most input after the first call is cached |
| Output | $3.96 | Includes the model's thinking |

These are peak prices (checked 2026-11-29). Off-peak hours cost half, so the estimate is an upper bound. After each answer the chat prints the session total so far, and the eval prints the total for the whole set.

### Tests and eval set (v3)

There are two kinds of checks. The tests are free and run offline; the eval set asks the real model.

**Unit tests** (`tests/`) check the tools and the agent loop without calling the model:

```powershell
uv run --locked pytest
```

- `test_tools.py` builds a small project in a temporary folder and checks that the tools list, search and read it correctly, and that `.env`, `node_modules`, binary files and paths outside the project are refused.
- `test_agent.py` replaces the DeepSeek client with a fake one that returns scripted replies. It checks that every tool call gets a result with the matching `tool_use_id`, that a failing tool does not stop the loop, and that the loop gives up after `MAX_STEPS` calls.

**Eval set** (`evals/`) measures how often the real agent answers correctly. `evals/sample_project/` is a small made-up bookshop whose code never changes, and `evals/cases.json` holds questions about it, each with the words a correct answer must contain (for example, the hashing question needs `hash_password` and `auth.py`).

```powershell
uv run --locked --env-file .env python -m evals.run_eval
```

Result on 2026-11-29 (`deepseek-v4-pro`, with the v4 cost line):

```
PASS  [3 model calls]  Which port does the bookshop server listen on?
PASS  [3 model calls]  Which function hashes passwords, and in which file is it defined?
PASS  [3 model calls]  How many PBKDF2 iterations are used when hashing a password?
PASS  [5 model calls]  What happens if someone adds more books to a cart than allowed? Name the error and the limit.
PASS  [3 model calls]  Which discount code gives the biggest discount, and how big is it?
PASS  [3 model calls]  In which file is the Book class defined, and what fields does it have?

6/6 passed (100%)
Used 19,993 input tokens (16,384 cached), 1,864 output tokens, about $0.0129, about $0.0021 per question
```

The set is small and the sample project is easy, so 100% here means the tools and prompt work, not that the agent is never wrong. Harder questions belong in `cases.json` as they come up. Model answers vary between runs, so the result can change.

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
- [x] **v3**: tests and a small eval set to measure success rate
- [x] **v4**: error handling, retries, logging and token cost tracking
- [ ] **v5**: context management or memory, possibly MCP
- [ ] **v6**: CI with GitHub Actions, plus a simple web UI or Docker image
