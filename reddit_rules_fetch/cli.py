from __future__ import annotations

import argparse
import json
import os
import sys

from reddit_rules_fetch.client import RedditOAuthClient
from reddit_rules_fetch.fetch import DEFAULT_WIKI_PAGES, fetch_subreddit_bundle
from reddit_rules_fetch._env import load_dotenv_if_available
from reddit_rules_fetch.classify import classify_with_groq
from reddit_rules_fetch.normalize import normalize_bundle


def main() -> None:
    load_dotenv_if_available()
    p = argparse.ArgumentParser(
        description="Fetch /about/rules, /about, and common wiki pages for a subreddit (OAuth client_credentials)."
    )
    p.add_argument("subreddit", help="Subreddit name (e.g. askscience or r/askscience)")
    p.add_argument(
        "-o",
        "--output",
        help="Write JSON to this file (UTF-8). Default: stdout",
    )
    p.add_argument(
        "--wiki-page",
        action="append",
        dest="wiki_pages",
        metavar="NAME",
        help="Extra wiki page to fetch (repeatable). Defaults include common policy pages.",
    )
    p.add_argument(
        "--text-preview-max",
        type=int,
        default=8000,
        help="Max chars for non-JSON error bodies (default 8000)",
    )
    p.add_argument(
        "--normalize",
        action="store_true",
        help="Also emit normalized plain text + normalization_meta; raw fetch is kept under raw_fetch.",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="When using --normalize, cap normalized_text at about this many tokens (default 8192)",
    )
    p.add_argument(
        "--encoding",
        default="cl100k_base",
        help="tiktoken encoding for --normalize token counting (default cl100k_base)",
    )
    p.add_argument(
        "--classify",
        action="store_true",
        help="After --normalize, call Groq for structured tier classification (needs GROQ_API_KEY).",
    )
    p.add_argument(
        "--groq-model",
        default=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
        help="Groq model id when using --classify",
    )
    p.add_argument(
        "--groq-base-url",
        default=os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        help="OpenAI-compatible API base URL for --classify (default Groq)",
    )
    args = p.parse_args()

    if args.classify and not args.normalize:
        print("--classify requires --normalize.", file=sys.stderr)
        sys.exit(2)

    client_id = os.environ.get("REDDIT_CLIENT_ID")
    client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
    if not client_id or not client_secret:
        print(
            "Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET (from reddit.com/prefs/apps).",
            file=sys.stderr,
        )
        sys.exit(1)
    user_agent = os.environ.get(
        "REDDIT_USER_AGENT",
        "reddit-rules-fetch/0.1 by u/unknown — set REDDIT_USER_AGENT",
    )

    wiki_pages: tuple[str, ...]
    if args.wiki_pages:
        seen: set[str] = set()
        ordered: list[str] = []
        for name in list(DEFAULT_WIKI_PAGES) + args.wiki_pages:
            if name not in seen:
                seen.add(name)
                ordered.append(name)
        wiki_pages = tuple(ordered)
    else:
        wiki_pages = DEFAULT_WIKI_PAGES

    with RedditOAuthClient(client_id, client_secret, user_agent) as client:
        bundle = fetch_subreddit_bundle(
            client,
            args.subreddit,
            wiki_pages=wiki_pages,
            text_preview_max=args.text_preview_max,
        )

    if args.normalize:
        payload = normalize_bundle(
            bundle,
            max_tokens=args.max_tokens,
            encoding_name=args.encoding,
        )
    else:
        payload = bundle

    if args.classify:
        groq_key = os.environ.get("GROQ_API_KEY")
        if not groq_key:
            print("Set GROQ_API_KEY to use --classify.", file=sys.stderr)
            sys.exit(1)
        payload = classify_with_groq(
            payload,
            api_key=groq_key,
            model=args.groq_model,
            base_url=args.groq_base_url,
            skip_fallback_pass=os.environ.get("GROQ_SKIP_FALLBACK_PASS", "").lower()
            in ("1", "true", "yes"),
        )

    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
