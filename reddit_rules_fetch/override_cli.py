from __future__ import annotations

import argparse
import json
import os
import sys

from reddit_rules_fetch._env import load_dotenv_if_available
from reddit_rules_fetch.storage import connect, get_row, set_human_override


def main() -> None:
    load_dotenv_if_available()
    p = argparse.ArgumentParser(
        description="Set human override tier for a stored subreddit (effective_tier uses override until rules hash changes)."
    )
    p.add_argument("subreddit", help="Subreddit name")
    p.add_argument(
        "--db",
        default=os.environ.get("REDDIT_RULES_DB", "subreddit_rules.sqlite"),
        help="SQLite path (default: env REDDIT_RULES_DB or ./subreddit_rules.sqlite)",
    )
    p.add_argument(
        "--tier",
        required=True,
        choices=["A", "B", "C", "D"],
        help="Override tier",
    )
    p.add_argument(
        "--reason",
        required=True,
        help="Free-text reason (stored in override_reason)",
    )
    p.add_argument(
        "-o",
        "--output",
        help="Write updated row JSON to this file. Default: stdout",
    )
    args = p.parse_args()

    conn = connect(args.db)
    try:
        ok = set_human_override(
            conn,
            subreddit_name=args.subreddit,
            override_tier=args.tier,
            override_reason=args.reason,
        )
        if not ok:
            print(
                "No existing row for that subreddit. Run reddit-rules-refresh first.",
                file=sys.stderr,
            )
            sys.exit(1)
        row = get_row(conn, args.subreddit)
    finally:
        conn.close()

    text = json.dumps(row, indent=2, ensure_ascii=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
