"""Single-agent v2: a code Q&A agent on DeepSeek. Ask it questions about a project on your computer."""
import json
import os
import sys
from pathlib import Path

import anthropic

import tools

MODEL = "deepseek-v4-pro"
MAX_TOKENS = 64000
MAX_STEPS = 10  # most model calls per user message, so a confused model can't loop forever

SYSTEM = (
    "You answer questions about the code project in the working folder. "
    "Explore it with list_files and search_code, then read the relevant parts with read_file. "
    "Base every answer on code you have read, and point to it as path:line. "
    "If the project does not contain the answer, say so instead of guessing."
)


# ---- agent loop ----

def agent_turn(client, messages):
    """Answer one user message: call the model, run the tools it asks for, repeat until it stops.

    Returns the text of the final answer.
    """
    for _ in range(MAX_STEPS):
        print("\nDeepSeek: ", end="", flush=True)
        with client.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM,
            tools=tools.TOOLS,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                print(text, end="", flush=True)
            reply = stream.get_final_message()
        print()

        # Keep the full reply: its tool_use blocks must stay in the history next to their results.
        messages.append({"role": "assistant", "content": reply.content})
        if reply.stop_reason != "tool_use":
            if reply.stop_reason == "max_tokens":
                print("(The reply was cut off at the max_tokens limit.)")
            return "".join(block.text for block in reply.content if block.type == "text")

        # Run every tool call in this reply and send all results back in one user message.
        results = []
        for block in reply.content:
            if block.type == "tool_use":
                result = tools.run_tool(block)
                preview = " ".join(result["content"].split())[:120]  # one short line, even for long results
                print(f"  [tool] {block.name}({json.dumps(block.input)}) -> {preview}")
                results.append(result)
        messages.append({"role": "user", "content": results})

    print(f"(Stopped after {MAX_STEPS} model calls without a final answer.)")
    return ""


def make_client():
    # DeepSeek offers an Anthropic-compatible API, so the anthropic SDK works with it.
    return anthropic.Anthropic(
        base_url="https://api.deepseek.com/anthropic",
        api_key=os.environ["DEEPSEEK_API_KEY"],
    )


def main():
    # The project to ask about: the folder given on the command line, or this one.
    tools.ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    if not tools.ROOT.is_dir():
        sys.exit(f"There is no folder at {tools.ROOT}")

    client = make_client()
    messages = []  # the API keeps no state, so we resend the whole conversation each turn
    print(f"Hola! This is {MODEL}, ready to answer questions about the code in {tools.ROOT}. (Type 'exit' or 'quit' to stop.)")

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except EOFError:
            break
        if user_text.lower() in ("exit", "quit"):
            break
        if not user_text:
            continue

        messages.append({"role": "user", "content": user_text})
        agent_turn(client, messages)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
