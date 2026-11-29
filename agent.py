"""Single-agent v4: a code Q&A agent on DeepSeek, with retries, error handling, logging and cost tracking."""
import json
import logging
import os
import sys
import time
from pathlib import Path

import anthropic

import tools

MODEL = "deepseek-v4-pro"
MAX_TOKENS = 64000
MAX_STEPS = 10  # most model calls per user message, so a confused model can't loop forever
MAX_RETRIES = 3  # the SDK retries network errors, 429 and 5xx this many times, waiting longer each time
LOG_FILE = Path(__file__).parent / "logs" / "agent.log"

# deepseek-v4-pro prices in US dollars per million tokens, from
# https://api-docs.deepseek.com/quick_start/pricing (checked 2026-11-29).
# These are the peak prices; off-peak hours cost half, so the real cost can be lower.
PRICE_INPUT = 1.32
PRICE_CACHED_INPUT = 0.044  # input DeepSeek has seen recently, such as the start of the conversation
PRICE_OUTPUT = 3.96  # output includes the model's thinking

SYSTEM = (
    "You answer questions about the code project in the working folder. "
    "Explore it with list_files and search_code, then read the relevant parts with read_file. "
    "Base every answer on code you have read, and point to it as path:line. "
    "If the project does not contain the answer, say so instead of guessing."
)

log = logging.getLogger("agent")


class Spend:
    """Adds up the tokens used by model calls and estimates what they cost."""

    def __init__(self):
        self.input_tokens = self.cached_tokens = self.output_tokens = 0

    def add(self, usage):
        self.input_tokens += usage.input_tokens  # DeepSeek leaves cache hits out of input_tokens
        self.cached_tokens += usage.cache_read_input_tokens or 0
        self.output_tokens += usage.output_tokens

    def cost(self):
        return (self.input_tokens * PRICE_INPUT
                + self.cached_tokens * PRICE_CACHED_INPUT
                + self.output_tokens * PRICE_OUTPUT) / 1_000_000

    def __str__(self):
        return (f"{self.input_tokens + self.cached_tokens:,} input tokens ({self.cached_tokens:,} cached), "
                f"{self.output_tokens:,} output tokens, about ${self.cost():.4f}")


# ---- agent loop ----

def agent_turn(client, messages, question, spend):
    """Answer one question: call the model, run the tools it asks for, repeat until it stops.

    Returns the text of the final answer and adds the tokens used to spend. If a model call
    still fails after the SDK's retries, the question and everything after it are removed
    from messages before the error is raised again, so the history only holds finished turns.
    """
    start = len(messages)
    messages.append({"role": "user", "content": question})
    try:
        for step in range(1, MAX_STEPS + 1):
            print("\nDeepSeek: ", end="", flush=True)
            started = time.perf_counter()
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
            spend.add(reply.usage)
            log.info("model call %d: stop_reason=%s, %d input + %d cached + %d output tokens, %.1fs",
                     step, reply.stop_reason, reply.usage.input_tokens, reply.usage.cache_read_input_tokens or 0,
                     reply.usage.output_tokens, time.perf_counter() - started)

            # Keep the full reply: its tool_use blocks must stay in the history next to their results.
            messages.append({"role": "assistant", "content": reply.content})
            if reply.stop_reason != "tool_use":
                if reply.stop_reason == "max_tokens":
                    log.warning("reply cut off at max_tokens")
                    print("(The reply was cut off at the max_tokens limit.)")
                return "".join(block.text for block in reply.content if block.type == "text")

            # Run every tool call in this reply and send all results back in one user message.
            results = []
            for block in reply.content:
                if block.type == "tool_use":
                    result = tools.run_tool(block)
                    outcome = result["content"] if result.get("is_error") else f"{len(result['content'])} characters"
                    log.info("tool %s(%s) -> %s", block.name, json.dumps(block.input), outcome)
                    preview = " ".join(result["content"].split())[:120]  # one short line, even for long results
                    print(f"  [tool] {block.name}({json.dumps(block.input)}) -> {preview}")
                    results.append(result)
            messages.append({"role": "user", "content": results})

        log.warning("stopped after %d model calls without a final answer", MAX_STEPS)
        print(f"(Stopped after {MAX_STEPS} model calls without a final answer.)")
        return ""
    except anthropic.APIError:
        del messages[start:]  # drop the unfinished turn; the user can simply ask again
        raise


def explain(error):
    """A short reason for a failed model call that the user can act on."""
    if isinstance(error, anthropic.AuthenticationError):
        return "DeepSeek rejected the API key. Check DEEPSEEK_API_KEY in .env."
    if isinstance(error, anthropic.APIStatusError):  # 402 here means the DeepSeek balance has run out
        return f"DeepSeek answered with error {error.status_code}: {error.message}"
    return f"Could not reach DeepSeek, even after {MAX_RETRIES} retries ({error})."


def make_client():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        sys.exit("DEEPSEEK_API_KEY is not set. Put it in a .env file in the project folder (see README.md), then start with .\\deepseek")
    # DeepSeek offers an Anthropic-compatible API, so the anthropic SDK works with it.
    return anthropic.Anthropic(
        base_url="https://api.deepseek.com/anthropic",
        api_key=api_key,
        max_retries=MAX_RETRIES,
    )


def setup_logging():
    """Log model calls, tool calls, retries and errors to logs/agent.log instead of the terminal."""
    LOG_FILE.parent.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=LOG_FILE,
        encoding="utf-8",
        level=logging.INFO,  # not DEBUG: the SDK's debug messages include full request details
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main():
    # The project to ask about: the folder given on the command line, or this one.
    tools.ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    if not tools.ROOT.is_dir():
        sys.exit(f"There is no folder at {tools.ROOT}")

    setup_logging()
    client = make_client()
    messages = []  # the API keeps no state, so we resend the whole conversation each turn
    spend = Spend()
    log.info("session started: model %s, project %s", MODEL, tools.ROOT)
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

        try:
            agent_turn(client, messages, user_text, spend)
        except anthropic.APIError as error:
            log.exception("model call failed")
            print(f"\n(Error: {explain(error)} The question was not saved, so you can ask it again.)")
            continue
        print(f"  [this session so far: {spend}]")

    log.info("session ended: %s", spend)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
