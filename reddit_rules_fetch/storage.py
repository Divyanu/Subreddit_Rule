from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS subreddit_classification (
            subreddit_name TEXT PRIMARY KEY COLLATE NOCASE,
            tier TEXT NOT NULL,
            confidence TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            raw_rules_hash TEXT NOT NULL,
            classified_at TEXT NOT NULL,
            next_review_at TEXT NOT NULL,
            human_reviewed INTEGER NOT NULL DEFAULT 0,
            override_tier TEXT,
            override_reason TEXT
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_subreddit_next_review "
        "ON subreddit_classification (next_review_at)"
    )
    conn.commit()


def normalize_subreddit_key(name: str) -> str:
    return name.strip().removeprefix("r/").removeprefix("R/")


def get_row(conn: sqlite3.Connection, subreddit_name: str) -> dict[str, Any] | None:
    key = normalize_subreddit_key(subreddit_name)
    cur = conn.execute(
        "SELECT subreddit_name, tier, confidence, evidence_json, raw_rules_hash, "
        "classified_at, next_review_at, human_reviewed, override_tier, override_reason "
        "FROM subreddit_classification WHERE subreddit_name = ? COLLATE NOCASE",
        (key,),
    )
    row = cur.fetchone()
    if not row:
        return None
    return _row_to_dict(row)


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "subreddit_name": row["subreddit_name"],
        "tier": row["tier"],
        "confidence": row["confidence"],
        "evidence_json": json.loads(row["evidence_json"]),
        "raw_rules_hash": row["raw_rules_hash"],
        "classified_at": row["classified_at"],
        "next_review_at": row["next_review_at"],
        "human_reviewed": bool(row["human_reviewed"]),
        "override_tier": row["override_tier"],
        "override_reason": row["override_reason"],
        "effective_tier": row["override_tier"] or row["tier"],
    }


def upsert_after_classification(
    conn: sqlite3.Connection,
    *,
    subreddit_name: str,
    tier: str,
    confidence: str,
    evidence_blob: dict[str, Any],
    raw_rules_hash: str,
    classified_at: datetime | None = None,
    review_interval_days: int = 30,
    previous_hash: str | None = None,
    force_classify: bool = False,
) -> None:
    """Persist LLM output. Clears human override when normalized text hash changes; preserves override on forced re-classify if hash unchanged."""
    key = normalize_subreddit_key(subreddit_name)
    now = classified_at or _utc_now()
    next_review = now + timedelta(days=review_interval_days)
    blob = json.dumps(evidence_blob, ensure_ascii=False)

    existing = get_row(conn, key)
    hash_changed = previous_hash is None or previous_hash != raw_rules_hash
    preserve_override = (
        existing is not None
        and not hash_changed
        and force_classify
    )

    if preserve_override:
        override_tier = existing.get("override_tier") if existing else None
        override_reason = existing.get("override_reason") if existing else None
        human_reviewed = 1 if (existing and existing.get("human_reviewed")) else 0
    else:
        override_tier = None
        override_reason = None
        human_reviewed = 0

    conn.execute(
        """
        INSERT INTO subreddit_classification (
            subreddit_name, tier, confidence, evidence_json, raw_rules_hash,
            classified_at, next_review_at, human_reviewed, override_tier, override_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(subreddit_name) DO UPDATE SET
            tier = excluded.tier,
            confidence = excluded.confidence,
            evidence_json = excluded.evidence_json,
            raw_rules_hash = excluded.raw_rules_hash,
            classified_at = excluded.classified_at,
            next_review_at = excluded.next_review_at,
            human_reviewed = excluded.human_reviewed,
            override_tier = excluded.override_tier,
            override_reason = excluded.override_reason
        """,
        (
            key,
            tier,
            confidence,
            blob,
            raw_rules_hash,
            _iso(now),
            _iso(next_review),
            int(human_reviewed),
            override_tier,
            override_reason,
        ),
    )
    conn.commit()


def set_human_override(
    conn: sqlite3.Connection,
    *,
    subreddit_name: str,
    override_tier: str,
    override_reason: str,
) -> bool:
    key = normalize_subreddit_key(subreddit_name)
    ot = override_tier.strip().upper()
    if ot not in {"A", "B", "C", "D"}:
        raise ValueError("override_tier must be A, B, C, or D")
    cur = conn.execute(
        """
        UPDATE subreddit_classification
        SET override_tier = ?, override_reason = ?, human_reviewed = 1
        WHERE subreddit_name = ? COLLATE NOCASE
        """,
        (ot, override_reason.strip(), key),
    )
    conn.commit()
    return cur.rowcount > 0


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    init_schema(conn)
    return conn
