"""Single-agent, LangChain version: the code Q&A agent from agent.py, rebuilt with LangChain's create_agent.

It uses the same model, system prompt, tools and 10-call limit as agent.py, so the two versions can be
compared on the same eval set:  uv run --locked --env-file .env python -m evals.run_eval --langchain
"""
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import anthropic
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

import agent
import tools

log = logging.getLogger("agent_langchain")


def make_tool(definition):
    """Wrap one tool from tools.py as a LangChain tool with the same name, description and input schema."""
    function = tools.TOOL_FUNCTIONS[definition["name"]]

    def run(**tool_input):
        try:
            return function(**tool_input)
        except Exception as e:  # like tools.run_tool: send the error back so the model can fix its call
            return f"Error: {e}"

    return StructuredTool.from_function(
        run, name=definition["name"], description=definition["description"], args_schema=definition["input_schema"]
    )


def make_model():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        sys.exit("DEEPSEEK_API_KEY is not set. Put it in a .env file in the project folder (see README.md).")
    # LangChain's Anthropic model class, pointed at DeepSeek's Anthropic-compatible API like agent.py.
    return ChatAnthropic(
        model=agent.MODEL,
        anthropic_api_url="https://api.deepseek.com/anthropic",
        anthropic_api_key=api_key,
        max_tokens=agent.MAX_TOKENS,
        max_retries=agent.MAX_RETRIES,
    )


def make_agent(model, checkpointer=None):
    """The agent loop is create_agent's: call the model, run the tools it asks for, repeat.

    ModelCallLimitMiddleware ends a run after MAX_STEPS model calls, like the cap in agent.py.
    A checkpointer keeps the conversation between questions in the same thread.
    """
    return create_agent(
        model,
        [make_tool(definition) for definition in tools.TOOLS],
        system_prompt=agent.SYSTEM,
        middleware=[ModelCallLimitMiddleware(run_limit=agent.MAX_STEPS, exit_behavior="end")],
        checkpointer=checkpointer,
    )


def ask(lc_agent, question, spend, thread_id="chat"):
    """Ask one question, printing each step as it happens. Returns the final answer and the model calls used."""
    answer, model_calls = "", 0
    updates = lc_agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        {"configurable": {"thread_id": thread_id}},
        stream_mode="updates",
    )
    for update in updates:
        for node, data in update.items():
            for message in (data or {}).get("messages", []):
                if node == "model":
                    model_calls += 1
                    usage = message.usage_metadata or {}
                    cached = (usage.get("input_token_details") or {}).get("cache_read") or 0
                    # LangChain adds cache hits into input_tokens; Spend counts them separately.
                    spend.add(SimpleNamespace(input_tokens=usage.get("input_tokens", 0) - cached,
                                              cache_read_input_tokens=cached,
                                              output_tokens=usage.get("output_tokens", 0)))
                    log.info("model call %d: %d tool calls, %s", model_calls, len(message.tool_calls), usage)
                    if message.text:
                        print(f"\nDeepSeek: {message.text}")
                    if not message.tool_calls:
                        answer = message.text
                elif node == "tools":
                    preview = " ".join(str(message.content).split())[:120]
                    log.info("tool %s -> %d characters", message.name, len(str(message.content)))
                    print(f"  [tool] {message.name} -> {preview}")
                else:  # the call-limit middleware's message
                    print(f"({message.text})")
    return answer, model_calls


def main():
    tools.ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    if not tools.ROOT.is_dir():
        sys.exit(f"There is no folder at {tools.ROOT}")

    agent.setup_logging()
    lc_agent = make_agent(make_model(), checkpointer=InMemorySaver())
    spend = agent.Spend()
    print(f"Hola! This is {agent.MODEL} on LangChain, ready to answer questions about the code in {tools.ROOT}. "
          "(Type 'exit' or 'quit' to stop.)")

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except EOFError:
            break
        if user_text.lower() in ("exit", "quit"):
            break
        if not user_text:
            continue

        try:
            ask(lc_agent, user_text, spend)
        except anthropic.APIError as error:
            log.exception("model call failed")
            print(f"\n(Error: {agent.explain(error)})")
            continue
        print(f"  [this session so far: {spend}]")

    log.info("session ended: %s", spend)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
