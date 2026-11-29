"""Tests for the LangChain version. A fake chat model plays the model, so no API call is made."""
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

import agent
import agent_langchain
import tools


class FakeModel(FakeMessagesListChatModel):
    """Returns the scripted replies in order. create_agent binds the tools, which the fake can ignore."""

    def bind_tools(self, tools, **kwargs):
        return self


def asks_for(name, args):
    return AIMessage(content="", tool_calls=[{"id": "call_1", "name": name, "args": args}])


def test_runs_the_tool_and_returns_the_answer(tmp_path, monkeypatch, capsys):
    (tmp_path / "app.py").write_text("PORT = 8080\n", encoding="utf-8")
    monkeypatch.setattr(tools, "ROOT", tmp_path.resolve())
    model = FakeModel(responses=[asks_for("read_file", {"path": "app.py"}), AIMessage(content="8080, see app.py:1")])

    answer, model_calls = agent_langchain.ask(agent_langchain.make_agent(model), "Which port?", agent.Spend())

    assert answer == "8080, see app.py:1"
    assert model_calls == 2
    assert "[tool] read_file -> 1: PORT = 8080" in capsys.readouterr().out


def test_a_failing_tool_goes_back_to_the_model_as_text(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    monkeypatch.setattr(tools, "ROOT", tmp_path.resolve())
    model = FakeModel(responses=[asks_for("read_file", {"path": ".env"}), AIMessage(content="I can't read that file.")])

    answer, _ = agent_langchain.ask(agent_langchain.make_agent(model), "What is in .env?", agent.Spend())

    assert answer == "I can't read that file."
    assert "[tool] read_file -> Error: hidden files" in capsys.readouterr().out


def test_stops_a_model_that_never_finishes(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(agent, "MAX_STEPS", 3)
    model = FakeModel(responses=[asks_for("list_files", {})])  # the fake repeats this reply forever

    answer, model_calls = agent_langchain.ask(agent_langchain.make_agent(model), "Loop", agent.Spend())

    assert answer == ""
    assert model_calls == 3
