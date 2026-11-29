"""Eval set: ask the agent the questions in cases.json about sample_project, and check every answer.

An answer passes when it contains all of the case's "expect" words (not case-sensitive).
This calls the real DeepSeek API, so it needs the key and costs a little. From the project folder:

    uv run --locked --env-file .env python -m evals.run_eval
"""
import contextlib
import io
import json
from pathlib import Path

import agent
import tools

HERE = Path(__file__).parent


def run_case(client, case, spend):
    """Ask one question in a fresh conversation. Returns the answer, the missing words and the model calls used."""
    messages = []
    with contextlib.redirect_stdout(io.StringIO()):  # hide the streamed reply and tool lines
        answer = agent.agent_turn(client, messages, case["question"], spend)
    missing = [word for word in case["expect"] if word.lower() not in answer.lower()]
    model_calls = sum(message["role"] == "assistant" for message in messages)
    return answer, missing, model_calls


def main():
    tools.ROOT = (HERE / "sample_project").resolve()
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    agent.setup_logging()
    client = agent.make_client()
    spend = agent.Spend()

    passed = 0
    for case in cases:
        answer, missing, model_calls = run_case(client, case, spend)
        print(f"{'FAIL' if missing else 'PASS'}  [{model_calls} model calls]  {case['question']}")
        if missing:
            print(f"      missing {missing} in: {' '.join(answer.split())[:300]}")
        else:
            passed += 1

    print(f"\n{passed}/{len(cases)} passed ({passed / len(cases):.0%})")
    print(f"Used {spend}, about ${spend.cost() / len(cases):.4f} per question")


if __name__ == "__main__":
    main()
