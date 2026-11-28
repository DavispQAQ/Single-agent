"""Single-agent v1: a hand-written agent loop with tools, on DeepSeek."""
import ast
import json
import operator
import os
from datetime import datetime
from pathlib import Path

import anthropic

MODEL = "deepseek-v4-pro"
MAX_TOKENS = 64000
MAX_STEPS = 10  # most model calls per user message, so a confused model can't loop forever
WORKDIR = Path.cwd().resolve()  # read_file can only open files inside this folder
MAX_FILE_BYTES = 100_000

SYSTEM = (
    "You are a helpful assistant running in the user's terminal. "
    "Use the calculate tool for arithmetic instead of working it out yourself. "
    "Use read_file when the user asks about a file in the working folder."
)

TOOLS = [
    {
        "name": "get_current_time",
        "description": "Get the current local date and time on the user's computer, with its UTC offset.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression. Supports numbers, parentheses and + - * / // % **.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "For example: (3 + 4) * 2.5"}},
            "required": ["expression"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file in the working folder. Hidden files such as .env cannot be read.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path relative to the working folder, e.g. README.md"}},
            "required": ["path"],
        },
    },
]


# ---- tools ----

def get_current_time():
    return datetime.now().astimezone().isoformat(timespec="seconds")


OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def evaluate(node):
    """Walk the parsed expression, allowing only numbers and arithmetic (never eval())."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = evaluate(node.left), evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent is too large")
        return OPERATORS[type(node.op)](left, right)
    raise ValueError("only numbers, parentheses and + - * / // % ** are allowed")


def calculate(expression):
    return str(evaluate(ast.parse(expression, mode="eval").body))


def read_file(path):
    target = (WORKDIR / path).resolve()
    if not target.is_relative_to(WORKDIR):
        raise ValueError("the path is outside the working folder")
    if any(part.startswith(".") for part in target.relative_to(WORKDIR).parts):
        raise ValueError("hidden files and folders (such as .env) cannot be read")
    if not target.is_file():
        raise ValueError(f"there is no file at {path}")
    if target.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"the file is larger than {MAX_FILE_BYTES} bytes")
    return target.read_text(encoding="utf-8")


TOOL_FUNCTIONS = {"get_current_time": get_current_time, "calculate": calculate, "read_file": read_file}


def run_tool(block):
    """Run one tool_use block and return the tool_result block that answers it."""
    try:
        if block.name not in TOOL_FUNCTIONS:
            raise ValueError(f"unknown tool {block.name}")
        output = TOOL_FUNCTIONS[block.name](**block.input)
        return {"type": "tool_result", "tool_use_id": block.id, "content": output}
    except Exception as e:  # send the error back so the model can fix its call or explain
        return {"type": "tool_result", "tool_use_id": block.id, "content": f"Error: {e}", "is_error": True}


# ---- agent loop ----

def agent_turn(client, messages):
    """Answer one user message: call the model, run the tools it asks for, repeat until it stops."""
    for _ in range(MAX_STEPS):
        print("\nDeepSeek: ", end="", flush=True)
        with client.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM,
            tools=TOOLS,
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
            return

        # Run every tool call in this reply and send all results back in one user message.
        results = []
        for block in reply.content:
            if block.type == "tool_use":
                result = run_tool(block)
                print(f"  [tool] {block.name}({json.dumps(block.input)}) -> {result['content'][:200]}")
                results.append(result)
        messages.append({"role": "user", "content": results})

    print(f"(Stopped after {MAX_STEPS} model calls without a final answer.)")


def main():
    # DeepSeek offers an Anthropic-compatible API, so the anthropic SDK works with it.
    client = anthropic.Anthropic(
        base_url="https://api.deepseek.com/anthropic",
        api_key=os.environ["DEEPSEEK_API_KEY"],
    )
    messages = []  # the API keeps no state, so we resend the whole conversation each turn
    print(f"Hola! This is {MODEL} with tools: {', '.join(TOOL_FUNCTIONS)}. (Type 'exit' or 'quit' to stop.)")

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
