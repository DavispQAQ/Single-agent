"""Tests for the agent loop. A fake client plays the model, so no API call is made."""
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

import agent
import tools


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool_use(call_id, name, tool_input):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=tool_input)


def usage(input_tokens=0, cached=0, output_tokens=0):
    return SimpleNamespace(input_tokens=input_tokens, cache_read_input_tokens=cached, output_tokens=output_tokens)


def reply(*content, stop_reason, tokens=None):
    return SimpleNamespace(content=list(content), stop_reason=stop_reason, usage=tokens or usage(100, 0, 10))


def connection_error():
    return anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.deepseek.com/anthropic/v1/messages"))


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
    """Stands in for anthropic.Anthropic: client.messages.stream() returns scripted replies in order.

    A scripted exception is raised instead, the way a failed request would be.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0
        self.messages = self

    def stream(self, **request):
        self.calls += 1
        next_reply = self.replies.pop(0)
        if isinstance(next_reply, Exception):
            raise next_reply
        return FakeStream(next_reply)


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    monkeypatch.setattr(tools, "ROOT", tmp_path.resolve())


def test_runs_the_tool_and_sends_the_result_back():
    client = FakeClient(
        reply(tool_use("call_1", "list_files", {}), stop_reason="tool_use"),
        reply(text("There is one file, app.py."), stop_reason="end_turn"),
    )
    messages = []

    answer = agent.agent_turn(client, messages, "What files are there?", agent.Spend())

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
    messages = []

    agent.agent_turn(client, messages, "Read both.", agent.Spend())

    results = messages[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]
    assert results[1]["is_error"] is True  # a failing tool does not stop the loop


def test_stops_a_model_that_never_finishes(monkeypatch):
    monkeypatch.setattr(agent, "MAX_STEPS", 3)
    client = FakeClient(*[reply(tool_use(f"call_{i}", "list_files", {}), stop_reason="tool_use") for i in range(5)])

    answer = agent.agent_turn(client, [], "Loop forever.", agent.Spend())

    assert client.calls == 3
    assert answer == ""


def test_a_failed_model_call_leaves_the_history_as_it_was():
    earlier_turn = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": [text("Hello!")]}]
    messages = list(earlier_turn)
    # The first call works and asks for a tool; the second fails even after the SDK's retries.
    client = FakeClient(reply(tool_use("call_1", "list_files", {}), stop_reason="tool_use"), connection_error())

    with pytest.raises(anthropic.APIConnectionError):
        agent.agent_turn(client, messages, "What files are there?", agent.Spend())

    assert messages == earlier_turn  # the unfinished turn is gone, so the next question starts clean


def test_adds_up_the_tokens_of_every_model_call():
    client = FakeClient(
        reply(tool_use("call_1", "list_files", {}), stop_reason="tool_use", tokens=usage(1000, 0, 50)),
        reply(text("app.py"), stop_reason="end_turn", tokens=usage(200, 1000, 30)),
    )
    spend = agent.Spend()

    agent.agent_turn(client, [], "What files are there?", spend)

    assert (spend.input_tokens, spend.cached_tokens, spend.output_tokens) == (1200, 1000, 80)


def test_cost_prices_each_kind_of_token(monkeypatch):
    monkeypatch.setattr(agent, "PRICE_INPUT", 1.0)
    monkeypatch.setattr(agent, "PRICE_CACHED_INPUT", 0.1)
    monkeypatch.setattr(agent, "PRICE_OUTPUT", 2.0)
    spend = agent.Spend()
    spend.add(usage(input_tokens=1_000_000, cached=2_000_000, output_tokens=500_000))

    assert spend.cost() == pytest.approx(1.0 + 0.2 + 1.0)


def test_explains_a_rejected_key():
    request = httpx2.Request("POST", "https://api.deepseek.com/anthropic/v1/messages")
    error = anthropic.AuthenticationError("invalid key", response=httpx2.Response(401, request=request), body=None)

    assert "DEEPSEEK_API_KEY" in agent.explain(error)


def test_a_missing_key_stops_with_a_clear_message(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    with pytest.raises(SystemExit, match="DEEPSEEK_API_KEY is not set"):
        agent.make_client()
