from __future__ import annotations

import os
import sys

from reddit_rules_fetch._env import load_dotenv_if_available


def main() -> None:
    load_dotenv_if_available()
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        print(
            "GROQ_API_KEY is not set. Add a line to .env in this repo:\n"
            "  GROQ_API_KEY=gsk_...\n"
            "Or: export GROQ_API_KEY=gsk_...",
            file=sys.stderr,
        )
        sys.exit(1)

    from openai import OpenAI

    model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
    client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with exactly: ok"}],
        max_tokens=8,
        temperature=0,
    )
    print(r.choices[0].message.content or "")


if __name__ == "__main__":
    main()
