from __future__ import annotations

import html as html_lib
import re
from datetime import datetime, timezone
from typing import Any

import markdown
from bs4 import BeautifulSoup

from reddit_rules_fetch.fetch import DEFAULT_WIKI_PAGES

try:
    import tiktoken

    _TIKTOKEN = True
except ImportError:
    _TIKTOKEN = False

SECTION_RULES = "RULES"
SECTION_SIDEBAR = "SIDEBAR"
SECTION_WIKI_INDEX = "WIKI INDEX"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _looks_like_html(s: str) -> bool:
    return bool(re.search(r"</?[a-zA-Z][^>]{0,40}>", s))


def collapse_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    out: list[str] = []
    blank = 0
    for line in lines:
        if not line:
            blank += 1
            if blank <= 1:
                out.append("")
        else:
            blank = 0
            out.append(line)
    return "\n".join(out).strip()


def markdown_to_plain(markdown_source: str) -> str:
    if not markdown_source.strip():
        return ""
    md = markdown.Markdown(extensions=["nl2br", "sane_lists"])
    html = md.convert(markdown_source)
    soup = BeautifulSoup(html, "html.parser")
    return collapse_whitespace(soup.get_text("\n"))


def rich_text_to_plain(raw: str) -> str:
    if not raw or not str(raw).strip():
        return ""
    s = html_lib.unescape(str(raw)).strip()
    if _looks_like_html(s):
        soup = BeautifulSoup(s, "html.parser")
        return collapse_whitespace(soup.get_text("\n"))
    return collapse_whitespace(markdown_to_plain(s))


def wiki_name_suggests_policy(name: str) -> bool:
    """Include wiki pages whose names look policy-related; exclude mod-only config paths."""
    n = name.strip().lower().replace(" ", "_")
    if "automoderator" in n or n.startswith("config/") or n == "config":
        return False
    allow = frozenset(
        {
            "rules",
            "posting_guidelines",
            "self-promotion",
            "faq",
            "submission_rules",
            "index",
        }
    )
    if n in allow:
        return True
    keywords = (
        "rule",
        "guideline",
        "promo",
        "faq",
        "submission",
        "policy",
        "conduct",
        "spam",
        "advert",
        "self_promotion",
        "posting",
        "content_policy",
    )
    return any(k in n for k in keywords)


def _get_encoding(max_tokens: int):
    if _TIKTOKEN:
        return tiktoken.get_encoding("cl100k_base")
    return None


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    if _TIKTOKEN:
        enc = tiktoken.get_encoding(encoding_name)
        return len(enc.encode(text))
    # Rough budget when tiktoken is unavailable (~4 chars per token for English).
    return max(1, len(text) // 4)


def trim_to_token_budget(text: str, max_tokens: int, encoding_name: str = "cl100k_base") -> tuple[str, bool]:
    if count_tokens(text, encoding_name) <= max_tokens:
        return text, False
    if not _TIKTOKEN:
        approx_chars = max(0, max_tokens * 4 - 20)
        cut = text[:approx_chars].rsplit("\n", 1)[0]
        if not cut:
            cut = text[:approx_chars]
        return cut.rstrip() + "\n…[truncated]", True
    enc = tiktoken.get_encoding(encoding_name)
    lo, hi = 0, len(text)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        chunk = text[:mid]
        if len(enc.encode(chunk)) <= max_tokens - 5:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    trimmed = text[:best].rstrip() + "\n…[truncated]"
    return trimmed, True


def _unwrap_about_data(body: Any) -> dict[str, Any] | None:
    if not isinstance(body, dict):
        return None
    data = body.get("data")
    if isinstance(data, dict):
        return data
    return None


def _format_rules_section(about_rules_body: Any) -> str:
    if not isinstance(about_rules_body, dict):
        return ""
    rules = about_rules_body.get("rules")
    if not isinstance(rules, list):
        return ""
    parts: list[str] = []
    for r in rules:
        if not isinstance(r, dict):
            continue
        title = (r.get("short_name") or "").strip()
        desc = rich_text_to_plain((r.get("description") or "").strip())
        kind = (r.get("kind") or "").strip()
        bits = []
        if title:
            bits.append(title)
        if kind:
            bits.append(f"[{kind}]")
        head = " — ".join(bits) if bits else "Rule"
        if desc:
            parts.append(f"{head}\n{desc}")
        else:
            parts.append(head)
    return "\n\n".join(parts).strip()


def _format_sidebar_section(about_body: Any) -> str:
    data = _unwrap_about_data(about_body)
    if not data:
        return ""
    pub = rich_text_to_plain(str(data.get("public_description") or ""))
    desc = rich_text_to_plain(str(data.get("description") or ""))
    parts: list[str] = []
    if pub:
        parts.append("public_description:\n" + pub)
    if desc:
        parts.append("description:\n" + desc)
    return "\n\n".join(parts).strip()


def _wiki_body_content_md(wiki_body: Any) -> str | None:
    if not isinstance(wiki_body, dict):
        return None
    data = wiki_body.get("data")
    if isinstance(data, dict) and "content_md" in data:
        return str(data.get("content_md") or "")
    if "content_md" in wiki_body:
        return str(wiki_body.get("content_md") or "")
    return None


def _format_wiki_index_section(wiki_index_body: Any) -> str:
    if not isinstance(wiki_index_body, dict):
        return ""
    data = wiki_index_body.get("data")
    if not isinstance(data, dict):
        return ""
    children = data.get("children")
    if not isinstance(children, list):
        return ""
    names: list[str] = []
    for ch in children:
        if isinstance(ch, dict):
            n = ch.get("title") or ch.get("page") or ch.get("name")
            if n:
                names.append(str(n))
        elif isinstance(ch, str):
            names.append(ch)
    if not names:
        return ""
    return "Pages: " + ", ".join(sorted(set(names)))


def build_section_blocks(bundle: dict[str, Any]) -> list[tuple[str, str]]:
    """Ordered (section_header_without_equals, body) pairs."""
    sources = bundle.get("sources") or {}
    blocks: list[tuple[str, str]] = []

    ar = sources.get("about_rules") or {}
    if int(ar.get("status_code") or 0) == 200 and isinstance(ar.get("body"), dict):
        t = _format_rules_section(ar["body"])
        if t:
            blocks.append((SECTION_RULES, t))

    ab = sources.get("about") or {}
    if int(ab.get("status_code") or 0) == 200:
        t = _format_sidebar_section(ab.get("body"))
        if t:
            blocks.append((SECTION_SIDEBAR, t))

    wi = sources.get("wiki_index") or {}
    if int(wi.get("status_code") or 0) == 200:
        t = _format_wiki_index_section(wi.get("body"))
        if t:
            blocks.append((SECTION_WIKI_INDEX, t))

    wiki_pages = sources.get("wiki_pages") or {}
    if isinstance(wiki_pages, dict):
        rank = {p: i for i, p in enumerate(DEFAULT_WIKI_PAGES)}

        def _wiki_sort(name: str) -> tuple[int, str]:
            return (rank.get(name, 10_000), name)

        for page_name in sorted(wiki_pages.keys(), key=_wiki_sort):
            if not wiki_name_suggests_policy(page_name):
                continue
            rec = wiki_pages[page_name] or {}
            if int(rec.get("status_code") or 0) != 200:
                continue
            md = _wiki_body_content_md(rec.get("body"))
            if md is None:
                continue
            plain = rich_text_to_plain(md)
            if plain:
                blocks.append((f"WIKI: {page_name}", plain))

    return blocks


def assemble_normalized_text(
    blocks: list[tuple[str, str]],
    max_tokens: int = 8192,
    encoding_name: str = "cl100k_base",
) -> tuple[str, dict[str, Any]]:
    """Fill sections in order until token budget; may truncate the last included section."""
    meta: dict[str, Any] = {
        "max_tokens": max_tokens,
        "encoding": encoding_name if _TIKTOKEN else None,
        "sections_included": [],
        "truncated": False,
        "dropped_sections": [],
    }

    def header_line(inner: str) -> str:
        return f"=== {inner} ==="

    assembled: list[str] = []

    for i, (label, body) in enumerate(blocks):
        block_text = f"{header_line(label)}\n{body}"
        candidate = "\n\n".join(assembled + [block_text])
        if count_tokens(candidate, encoding_name) <= max_tokens:
            assembled.append(block_text)
            meta["sections_included"].append(label)
            continue

        prefix = "\n\n".join(assembled)
        if prefix:
            prefix += "\n\n"
        overhead = f"{header_line(label)}\n"
        prefix_with_header = prefix + overhead
        used = count_tokens(prefix_with_header, encoding_name)
        room = max_tokens - used
        if room < 64:
            meta["dropped_sections"].extend(b[0] for b in blocks[i:])
            break

        trimmed, was_trim = trim_to_token_budget(body, room, encoding_name)
        assembled.append(overhead + trimmed.lstrip("\n"))
        meta["sections_included"].append(label)
        if was_trim:
            meta["truncated"] = True
        meta["dropped_sections"].extend(b[0] for b in blocks[i + 1 :])
        break

    full = "\n\n".join(assembled)
    meta["output_tokens_approx"] = count_tokens(full, encoding_name)
    return full, meta


def normalize_bundle(
    bundle: dict[str, Any],
    max_tokens: int = 8192,
    encoding_name: str = "cl100k_base",
) -> dict[str, Any]:
    """Return audit document: raw fetch + normalized plain text + metadata."""
    blocks = build_section_blocks(bundle)
    text, meta = assemble_normalized_text(blocks, max_tokens=max_tokens, encoding_name=encoding_name)
    return {
        "subreddit": bundle.get("subreddit"),
        "normalized_at_utc": _utc_now_iso(),
        "fetch_fetched_at_utc": bundle.get("fetched_at_utc"),
        "normalized_text": text,
        "normalization_meta": meta,
        "raw_fetch": bundle,
    }
