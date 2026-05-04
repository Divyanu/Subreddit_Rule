from __future__ import annotations

import argparse
import json
import sys

from reddit_rules_fetch._env import load_dotenv_if_available
from reddit_rules_fetch.normalize import normalize_bundle


def main() -> None:
    load_dotenv_if_available()
    p = argparse.ArgumentParser(
        description="Normalize a fetch bundle JSON into plain text with section headers; keeps raw_fetch for audit."
    )
    p.add_argument(
        "-i",
        "--input",
        required=True,
        help="Path to bundle JSON produced by reddit-fetch-rules",
    )
    p.add_argument(
        "-o",
        "--output",
        help="Write JSON to this file (UTF-8). Default: stdout",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Approximate max tokens for normalized_text (default 8192, uses tiktoken when installed)",
    )
    p.add_argument(
        "--encoding",
        default="cl100k_base",
        help="tiktoken encoding name (default cl100k_base)",
    )
    args = p.parse_args()

    with open(args.input, encoding="utf-8") as f:
        bundle = json.load(f)

    doc = normalize_bundle(
        bundle,
        max_tokens=args.max_tokens,
        encoding_name=args.encoding,
    )
    text = json.dumps(doc, indent=2, ensure_ascii=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
