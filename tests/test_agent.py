"""Tests for the agent loop. A fake client plays the model, so no API call is made."""
from types import SimpleNamespace

import pytest

import agent
import tools


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool_use(call_id, name, tool_input):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=tool_input)


def reply(*content, stop_reason):
    return SimpleNamespace(content=list(content), stop_reason=stop_reason)


class FakeStream:
    def __init__(self, message):
        self.message = message
        self.text_stream = [block.text for block in message.content if block.type == "text"]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class FakeClient:
    """Stands in for anthropic.Anthropic: client.messages.stream() returns scripted replies in order."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0
        self.messages = self

    def stream(self, **request):
        self.calls += 1
        return FakeStream(self.replies.pop(0))


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    monkeypatch.setattr(tools, "ROOT", tmp_path.resolve())


def test_runs_the_tool_and_sends_the_result_back():
    client = FakeClient(
        reply(tool_use("call_1", "list_files", {}), stop_reason="tool_use"),
        reply(text("There is one file, app.py."), stop_reason="end_turn"),
    )
    messages = [{"role": "user", "content": "What files are there?"}]

    answer = agent.agent_turn(client, messages)

    assert answer == "There is one file, app.py."
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    result = messages[2]["content"][0]
    assert result["tool_use_id"] == "call_1"  # the result is matched to the call that asked for it
    assert result["content"] == "app.py"


def test_answers_every_tool_call_in_one_reply():
    client = FakeClient(
        reply(tool_use("a", "read_file", {"path": "app.py"}), tool_use("b", "read_file", {"path": ".env"}), stop_reason="tool_use"),
        reply(text("Done."), stop_reason="end_turn"),
    )
    messages = [{"role": "user", "content": "Read both."}]

    agent.agent_turn(client, messages)

    results = messages[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]
    assert results[1]["is_error"] is True  # a failing tool does not stop the loop


def test_stops_a_model_that_never_finishes(monkeypatch):
    monkeypatch.setattr(agent, "MAX_STEPS", 3)
    client = FakeClient(*[reply(tool_use(f"call_{i}", "list_files", {}), stop_reason="tool_use") for i in range(5)])

    answer = agent.agent_turn(client, [{"role": "user", "content": "Loop forever."}])

    assert client.calls == 3
    assert answer == ""
