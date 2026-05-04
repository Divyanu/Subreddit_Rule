from __future__ import annotations

import argparse
import json
import os
import sys

from reddit_rules_fetch._env import load_dotenv_if_available
from reddit_rules_fetch.fetch import DEFAULT_WIKI_PAGES
from reddit_rules_fetch.refresh import refresh_subreddit


def main() -> None:
    load_dotenv_if_available()
    p = argparse.ArgumentParser(
        description="Fetch + normalize + hash; run Groq only when normalized text changes; upsert SQLite."
    )
    p.add_argument("subreddit", help="Subreddit name (e.g. askscience)")
    p.add_argument(
        "--db",
        default=os.environ.get("REDDIT_RULES_DB", "subreddit_rules.sqlite"),
        help="SQLite path (default: env REDDIT_RULES_DB or ./subreddit_rules.sqlite)",
    )
    p.add_argument(
        "-o",
        "--output",
        help="Write full JSON result to this file (UTF-8). Default: stdout",
    )
    p.add_argument(
        "--force-classify",
        action="store_true",
        help="Run Groq even when normalized_text hash is unchanged (preserves human override if hash unchanged).",
    )
    p.add_argument(
        "--review-days",
        type=int,
        default=30,
        help="Days until next_review_at from classified_at (default 30)",
    )
    p.add_argument(
        "--wiki-page",
        action="append",
        dest="wiki_pages",
        metavar="NAME",
        help="Extra wiki page to fetch (repeatable).",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
        help="Normalize token budget (default 8192)",
    )
    p.add_argument(
        "--skip-fallback-pass",
        action="store_true",
        help="Skip second Groq pass (implicit / ironic commercial hostility).",
    )
    args = p.parse_args()

    rid = os.environ.get("REDDIT_CLIENT_ID")
    rsec = os.environ.get("REDDIT_CLIENT_SECRET")
    rua = os.environ.get("REDDIT_USER_AGENT")
    gkey = os.environ.get("GROQ_API_KEY")
    if not rid or not rsec or not rua:
        print("Set REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT.", file=sys.stderr)
        sys.exit(1)
    if not gkey:
        print("Set GROQ_API_KEY.", file=sys.stderr)
        sys.exit(1)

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

    result = refresh_subreddit(
        subreddit=args.subreddit,
        db_path=args.db,
        reddit_client_id=rid,
        reddit_client_secret=rsec,
        reddit_user_agent=rua,
        groq_api_key=gkey,
        wiki_pages=wiki_pages,
        max_tokens=args.max_tokens,
        force_classify=args.force_classify,
        review_interval_days=args.review_days,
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
