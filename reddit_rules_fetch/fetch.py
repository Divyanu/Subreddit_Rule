from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import httpx

from reddit_rules_fetch.client import RedditOAuthClient, subreddit_path_fragment, wiki_page_path

DEFAULT_WIKI_PAGES = (
    "rules",
    "posting_guidelines",
    "self-promotion",
    "faq",
    "submission_rules",
    "index",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_json(resp: httpx.Response) -> Any | None:
    ct = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
    if ct != "application/json" and "json" not in ct:
        return None
    try:
        return resp.json()
    except json.JSONDecodeError:
        return None


def _record(
    *,
    url: str,
    resp: httpx.Response,
    body_json: Any | None,
    text_preview_max: int = 8000,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "url": url,
        "status_code": resp.status_code,
        "fetched_at_utc": _utc_now_iso(),
        "headers": {
            "content-type": resp.headers.get("content-type"),
            "retry-after": resp.headers.get("retry-after"),
            "x-ratelimit-used": resp.headers.get("x-ratelimit-used"),
            "x-ratelimit-remaining": resp.headers.get("x-ratelimit-remaining"),
            "x-ratelimit-reset": resp.headers.get("x-ratelimit-reset"),
        },
    }
    etag = resp.headers.get("etag")
    if etag:
        out["etag"] = etag
    if body_json is not None:
        out["body"] = body_json
    else:
        text = resp.text
        if len(text) > text_preview_max:
            out["body_text_preview"] = text[:text_preview_max]
            out["body_text_truncated"] = True
        else:
            out["body_text"] = text
    return out


def fetch_subreddit_bundle(
    client: RedditOAuthClient,
    subreddit: str,
    wiki_pages: tuple[str, ...] = DEFAULT_WIKI_PAGES,
    text_preview_max: int = 8000,
) -> dict[str, Any]:
    sub = subreddit_path_fragment(subreddit)
    bundle: dict[str, Any] = {
        "subreddit": subreddit.strip().removeprefix("r/").removeprefix("R/"),
        "fetched_at_utc": _utc_now_iso(),
        "sources": {},
    }

    paths = {
        "about_rules": f"/r/{sub}/about/rules",
        "about": f"/r/{sub}/about",
        "wiki_index": f"/r/{sub}/wiki/index",
    }

    for key, path in paths.items():
        r = client.api_get(path)
        url = str(r.request.url)
        bundle["sources"][key] = _record(
            url=url, resp=r, body_json=_safe_json(r), text_preview_max=text_preview_max
        )

    wiki_pages_out: dict[str, Any] = {}
    for page in wiki_pages:
        encoded = wiki_page_path(page)
        path = f"/r/{sub}/wiki/{encoded}"
        r = client.api_get(path)
        wiki_pages_out[page] = _record(
            url=str(r.request.url),
            resp=r,
            body_json=_safe_json(r),
            text_preview_max=text_preview_max,
        )
    bundle["sources"]["wiki_pages"] = wiki_pages_out

    return bundle
