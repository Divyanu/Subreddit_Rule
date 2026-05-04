from __future__ import annotations

import argparse
import json
import os
import sys

from reddit_rules_fetch._env import load_dotenv_if_available
from reddit_rules_fetch.classify import classify_with_groq


def main() -> None:
    load_dotenv_if_available()
    p = argparse.ArgumentParser(
        description="Classify a Step-2 normalized JSON document via Groq (structured JSON output)."
    )
    p.add_argument(
        "-i",
        "--input",
        required=True,
        help="Path to JSON from reddit-fetch-rules --normalize or reddit-normalize-rules",
    )
    p.add_argument(
        "-o",
        "--output",
        help="Write JSON to this file (UTF-8). Default: stdout",
    )
    p.add_argument(
        "--model",
        default=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
        help="Groq chat model id (default: env GROQ_MODEL or llama-3.3-70b-versatile)",
    )
    p.add_argument(
        "--base-url",
        default=os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        help="OpenAI-compatible base URL (default Groq)",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature (default 0.1)",
    )
    p.add_argument(
        "--skip-fallback-pass",
        action="store_true",
        help="Skip second Groq pass (implicit / ironic commercial hostility).",
    )
    args = p.parse_args()

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Set GROQ_API_KEY for Groq API access.", file=sys.stderr)
        sys.exit(1)

    with open(args.input, encoding="utf-8") as f:
        doc = json.load(f)

    if "normalized_text" not in doc:
        print(
            "Input must be a normalized document (missing normalized_text). "
            "Run reddit-normalize-rules or reddit-fetch-rules --normalize first.",
            file=sys.stderr,
        )
        sys.exit(1)

    result = classify_with_groq(
        doc,
        api_key=api_key,
        model=args.model,
        base_url=args.base_url,
        temperature=args.temperature,
        skip_fallback_pass=args.skip_fallback_pass,
    )

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
