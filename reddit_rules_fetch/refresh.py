from __future__ import annotations

"""Refresh pipeline: fetch → normalize → SHA-256 hash → conditional Groq → SQLite.

Rules-text hash gates LLM spend. Human ``override_tier`` is cleared when normalized text
changes. Canary probes, historical survival, and sticky-driven mod-team changes are
**out of band** for this module—merge their tiers downstream with ``max()`` restrictiveness.
"""

import os
from typing import Any

from reddit_rules_fetch.classify import classify_with_groq
from reddit_rules_fetch.client import RedditOAuthClient
from reddit_rules_fetch.fetch import DEFAULT_WIKI_PAGES, fetch_subreddit_bundle
from reddit_rules_fetch.hashutil import normalized_text_sha256
from reddit_rules_fetch.normalize import normalize_bundle
from reddit_rules_fetch.storage import connect, get_row, upsert_after_classification


def refresh_subreddit(
    *,
    subreddit: str,
    db_path: str,
    reddit_client_id: str,
    reddit_client_secret: str,
    reddit_user_agent: str,
    groq_api_key: str,
    groq_model: str = "llama-3.3-70b-versatile",
    groq_base_url: str = "https://api.groq.com/openai/v1",
    wiki_pages: tuple[str, ...] = DEFAULT_WIKI_PAGES,
    max_tokens: int = 8192,
    encoding_name: str = "cl100k_base",
    text_preview_max: int = 8000,
    force_classify: bool = False,
    review_interval_days: int = 30,
    skip_fallback_pass: bool | None = None,
) -> dict[str, Any]:
    """
    Fetch → normalize → hash. If DB hash matches and not force, skip Groq.
    Otherwise classify, upsert SQLite (clears override when normalized text hash changes).
    """
    if skip_fallback_pass is None:
        skip_fallback_pass = os.environ.get("GROQ_SKIP_FALLBACK_PASS", "").lower() in (
            "1",
            "true",
            "yes",
        )

    with RedditOAuthClient(
        reddit_client_id, reddit_client_secret, reddit_user_agent
    ) as client:
        bundle = fetch_subreddit_bundle(
            client,
            subreddit,
            wiki_pages=wiki_pages,
            text_preview_max=text_preview_max,
        )

    norm = normalize_bundle(
        bundle,
        max_tokens=max_tokens,
        encoding_name=encoding_name,
    )
    text = norm.get("normalized_text") or ""
    h = normalized_text_sha256(text)

    conn = connect(db_path)
    try:
        row = get_row(conn, subreddit)
        prev_hash = row["raw_rules_hash"] if row else None

        if row and row["raw_rules_hash"] == h and not force_classify:
            return {
                "subreddit": norm.get("subreddit"),
                "raw_rules_hash": h,
                "skipped_llm": True,
                "reason": "normalized_text hash unchanged",
                "db_row": row,
                "normalized_document": norm,
            }

        classified = classify_with_groq(
            norm,
            api_key=groq_api_key,
            model=groq_model,
            base_url=groq_base_url,
            skip_fallback_pass=skip_fallback_pass,
        )

        evidence_blob: dict[str, Any] = {
            "classification": classified["classification"],
            "llm_provenance": classified["llm_provenance"],
        }
        if classified.get("llm_provenance_fallback"):
            evidence_blob["llm_provenance_fallback"] = classified["llm_provenance_fallback"]

        cls = classified["classification"]
        upsert_after_classification(
            conn,
            subreddit_name=cls["subreddit"],
            tier=cls["tier"],
            confidence=cls["confidence"],
            evidence_blob=evidence_blob,
            raw_rules_hash=h,
            review_interval_days=review_interval_days,
            previous_hash=prev_hash,
            force_classify=force_classify,
        )

        out: dict[str, Any] = {
            "subreddit": cls["subreddit"],
            "raw_rules_hash": h,
            "skipped_llm": False,
            "hash_changed": prev_hash != h if prev_hash is not None else True,
            "classification_bundle": classified,
            "db_row": get_row(conn, subreddit),
            "normalized_document": norm,
        }
        if cls.get("references_external_content"):
            out["needs_content_refetch"] = True
        return out
    finally:
        conn.close()
