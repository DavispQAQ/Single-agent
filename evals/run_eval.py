"""Eval set: ask the agent the questions in cases.json about sample_project, and check every answer.

An answer passes when it contains all of the case's "expect" words (not case-sensitive).
This calls the real DeepSeek API, so it needs the key and costs a little. From the project folder:

    uv run --locked --env-file .env python -m evals.run_eval              # hand-written loop (agent.py)
    uv run --locked --env-file .env python -m evals.run_eval --langchain  # LangChain version (agent_langchain.py)
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import agent
import agent_langchain
import tools

HERE = Path(__file__).parent


def run_case(client, case, spend):
    """Ask one question in a fresh conversation. Returns the answer and the model calls used."""
    messages = []
    with contextlib.redirect_stdout(io.StringIO()):  # hide the streamed reply and tool lines
        answer = agent.agent_turn(client, messages, case["question"], spend)
    model_calls = sum(message["role"] == "assistant" for message in messages)
    return answer, model_calls


def run_case_langchain(lc_agent, case, spend):
    """The same for the LangChain version. It has no checkpointer, so every question starts fresh."""
    with contextlib.redirect_stdout(io.StringIO()):
        return agent_langchain.ask(lc_agent, case["question"], spend)


def main():
    tools.ROOT = (HERE / "sample_project").resolve()
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    agent.setup_logging()
    spend = agent.Spend()

    if "--langchain" in sys.argv:
        print("Version: LangChain (agent_langchain.py)\n")
        lc_agent = agent_langchain.make_agent(agent_langchain.make_model())
        ask = lambda case: run_case_langchain(lc_agent, case, spend)
    else:
        print("Version: hand-written loop (agent.py)\n")
        client = agent.make_client()
        ask = lambda case: run_case(client, case, spend)

    passed = 0
    for case in cases:
        answer, model_calls = ask(case)
        missing = [word for word in case["expect"] if word.lower() not in answer.lower()]
        print(f"{'FAIL' if missing else 'PASS'}  [{model_calls} model calls]  {case['question']}")
        if missing:
            print(f"      missing {missing} in: {' '.join(answer.split())[:300]}")
        else:
            passed += 1

    print(f"\n{passed}/{len(cases)} passed ({passed / len(cases):.0%})")
    print(f"Used {spend}, about ${spend.cost() / len(cases):.4f} per question")


if __name__ == "__main__":
    main()
