"""Single-agent v0: a multi-turn chat with DeepSeek in the terminal."""
import os
import anthropic

MODEL = "deepseek-v4-pro"


def main():
    # DeepSeek offers an Anthropic-compatible API, so the anthropic SDK works with it.
    client = anthropic.Anthropic(
        base_url="https://api.deepseek.com/anthropic",
        api_key=os.environ["DEEPSEEK_API_KEY"],
    )
    messages = []  # the API keeps no state, so we resend the whole conversation each turn
    print("Hola! This is deepseek-v4-pro. What's your question? (Type 'exit' or 'quit' to stop.)")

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
        print("\nDeepSeek: ", end="", flush=True)
        with client.messages.stream(
            model=MODEL,
            max_tokens=64000,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                print(text, end="", flush=True)
            reply = stream.get_final_message()
        print()

        # Keep the full reply (not just its text) so the history stays exactly as sent.
        messages.append({"role": "assistant", "content": reply.content})
        print(f"{messages}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
