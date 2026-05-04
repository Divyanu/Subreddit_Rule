from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Any

from openai import OpenAI

CLASSIFICATION_JSON_KEYS = frozenset(
    {
        "subreddit",
        "tier",
        "confidence",
        "evidence",
        "conditions",
        "ad_hostility_signal",
        "conflicts",
        "notes",
        "requires_human_review",
        "references_external_content",
        "implicit_commercial_hostility",
    }
)

SYSTEM_INSTRUCTIONS = """You are a strict JSON emitter. You output exactly one JSON object and nothing else.
No markdown fences, no commentary before or after the JSON."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_classification_prompt(normalized_text: str, subreddit: str) -> str:
    return f"""## Role and task

You are classifying **r/{subreddit}**'s tolerance for **aggregator / affiliate style content** from the perspective of a **brand** running a **Media.net-style comparison-page** strategy.

The content you are scoring for is **not** a personal blog, **not** an MLM, and **not** generic spam. It looks like this:

- **Reddit comments** that include **genuine educational or explanatory information** for the community, **plus**
- A **link to a third-party comparison or “best of” style page** (aggregator / affiliate context is OK), which **in turn links out** to publisher articles (e.g. Forbes-style pieces) or merchants.

Your job is to read the subreddit’s **rules, sidebar, and wiki excerpts** (already flattened to plain text with section headers) and assign **one tier (A–D)** that best reflects how hostile or permissive the community/moderation policy would be toward **that specific pattern**, based only on the supplied text.

This **LLM rules pass is only one input** to a broader system (e.g. canary probes, historical survival). Your tier must still faithfully reflect **written** policy in the excerpt.

---

## Ironic / jokey / informal rules (do not miss)

Some communities (gaming, humor-adjacent) phrase rules sarcastically. Treat clearly jokey lines as **real policy signals** if they communicate moderation intent (e.g. “don’t be a marketing weasel”, “no corporate shills”, “shill = ban”).

Set **`implicit_commercial_hostility`** to **true** when the sub is **unfriendly to commercial / promotional / brand / affiliate behavior** even if they never say “affiliate” literally — including informal, meme-y, or ironic wording.

---

## External references (“see wiki”, “full rules on Discord”, etc.)

If rules **point elsewhere** for the real policy (wiki page not present in the excerpt, external site, “see sidebar”, etc.) and your classification could be incomplete because of **missing text**, set **`references_external_content`** to **true** and explain briefly in **`notes`**.

---

## Signal rubric (phrases and concepts → tiers)

Look for **explicit** or **clearly implied** restrictions. Map signals to tiers, then apply the **conflict rule** below.

### Tier D — effectively blocked / not viable

Typical phrases or concepts (examples, not exhaustive):

- "no affiliate"
- "no self-promotion of any kind"
- "no comparison sites"
- "no referral links"
- "ban for promotion"
- "commercial content removed"
- "no aggregator domains"

### Tier C — informational participation only (links to commercial/comparison pages are risky or disallowed)

Examples:

- "no links to commercial sites"
- "no promotional links"
- "informational comments allowed" **when paired with** restrictions on external commercial/comparison destinations
- "no self-promotion in comments"

### Tier B — allowed only under explicit conditions

Examples:

- "9:1 rule" (or similar ratio rules)
- "weekly self-promo thread"
- "Saturday self-promo"
- "must contribute before promoting"
- "minimum karma"
- "minimum account age"
- "flair required for vendors"

### Tier A — relatively open for vendors / marketers (still subject to Reddit-wide rules)

Examples:

- "self-promotion welcome"
- "vendors welcome"
- "marketers welcome"
- **Or** no relevant restrictions found that would block the described comparison-page + educational-comment pattern

### Ad-specific community signal (separate boolean)

Some subs state things like **"this sub does not allow ads"**. That is **mostly toothless** for Reddit’s ad system (mods cannot truly “block ads”), but it **does** suggest **community hostility** toward advertising-like behavior in **organic** discussion.

- If you see that kind of statement, set **`ad_hostility_signal`** to **true** and cite it in **`evidence`** with **`tier_signal`**: **`"ad"`** (not A/B/C/D).

---

## Conflicting signals (required handling)

Rules **will** conflict (e.g. “self-promotion welcome on Saturdays” vs “no affiliate links ever”).

**Decision rule:** assign the **single most restrictive tier** among all matching signals (D is most restrictive, then C, then B, then A).

You **must** list every important conflict in **`conflicts`** so a human can review. Do not hide contradictions.

---

## Output schema (JSON only)

Return **one JSON object** with **exactly** these keys:

- **`subreddit`**: string — the subreddit name (no `r/` prefix).
- **`tier`**: string — exactly one of **`"A"`**, **`"B"`**, **`"C"`**, **`"D"`**.
- **`confidence`**: string — exactly one of **`"high"`**, **`"medium"`**, **`"low"`**.
- **`evidence`**: array of objects. Each object **must** have:
  - **`tier_signal`**: string — **`"A"`**, **`"B"`**, **`"C"`**, **`"D"`**, or **`"ad"`** (for the ad-hostility signal only).
  - **`quote`**: string — **exact** excerpt from the provided rules text (copy/paste substring).
  - **`source`**: string — one of **`"rules"`**, **`"sidebar"`**, or the **wiki page name** as labeled in the input (e.g. if the section header is `=== WIKI: posting_guidelines ===`, use **`"posting_guidelines"`**).
- **`conditions`**: array of strings — if **`tier`** is **`"B"`**, list the concrete conditions (karma, account age, designated thread, ratio rule, flair, etc.). If tier is not B, use **`[]`**.
- **`ad_hostility_signal`**: boolean.
- **`references_external_content`**: boolean — true if important policy appears to live **outside** the provided excerpt (wiki page not included, Discord, etc.).
- **`implicit_commercial_hostility`**: boolean — true for ironic/informal but real anti-commercial / anti-shill / anti-brand signals.
- **`conflicts`**: array of objects. Each object should explain one conflict, e.g. `{{"summary": "...", "tiers_involved": ["B","D"]}}` (shape is flexible but be precise).
- **`notes`**: string — short free-text for anything important the rubric did not cover (may be empty string).
- **`requires_human_review`**: boolean — your initial suggestion; the pipeline may override this using business rules.

---

## Subreddit policy text (plain)

{normalized_text}
"""


def build_fallback_implicit_prompt(normalized_text: str, subreddit: str) -> str:
    return f"""## Secondary check — implicit / ironic commercial hostility

You already have the full policy text for **r/{subreddit}** below. The primary rubric pass can miss:

- **Ironic or jokey** anti-promo rules (e.g. “Rule 7: don’t be a marketing weasel”).
- **Informal** hostility to brands, shills, sponsors, “corporate”, “shill”, etc. without legalistic phrases like “affiliate”.

Answer **JSON only** with **exactly** these keys:

- **`implicit_commercial_hostility`**: boolean — true if **any** indication the sub is **unfriendly** to commercial / promotional / brand / comparison-site style participation, **even if not explicitly stated** in formal language.
- **`rationale`**: string — 1–4 sentences.
- **`cited_quote`**: string — exact excerpt from the text below that best supports your answer, or **`""`** if none.

---

## Policy text

{normalized_text}
"""


def _strip_json_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


def _parse_classification_json(raw: str) -> dict[str, Any]:
    cleaned = _strip_json_fences(raw)
    return json.loads(cleaned)


def validate_and_coerce_classification(obj: Any, expected_subreddit: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError("classification root must be a JSON object")

    missing = CLASSIFICATION_JSON_KEYS - set(obj.keys())
    if missing:
        raise ValueError(f"classification JSON missing keys: {sorted(missing)}")

    tier = str(obj["tier"]).strip().upper()
    if tier not in {"A", "B", "C", "D"}:
        raise ValueError(f'invalid tier: {obj["tier"]!r}')

    conf = str(obj["confidence"]).strip().lower()
    if conf not in {"high", "medium", "low"}:
        raise ValueError(f'invalid confidence: {obj["confidence"]!r}')

    evidence = obj["evidence"]
    if not isinstance(evidence, list):
        raise ValueError("evidence must be an array")
    for i, ev in enumerate(evidence):
        if not isinstance(ev, dict):
            raise ValueError(f"evidence[{i}] must be an object")
        for k in ("tier_signal", "quote", "source"):
            if k not in ev:
                raise ValueError(f"evidence[{i}] missing {k}")

    conditions = obj["conditions"]
    if conditions is None:
        conditions = []
    if not isinstance(conditions, list) or not all(isinstance(x, str) for x in conditions):
        raise ValueError("conditions must be an array of strings (or use [])")

    conflicts = obj["conflicts"]
    if not isinstance(conflicts, list):
        raise ValueError("conflicts must be an array")

    notes = obj["notes"]
    if notes is None:
        notes = ""
    if not isinstance(notes, str):
        notes = str(notes)

    out = {
        "subreddit": str(obj.get("subreddit") or expected_subreddit).strip().removeprefix("r/").removeprefix("R/"),
        "tier": tier,
        "confidence": conf,
        "evidence": evidence,
        "conditions": conditions,
        "ad_hostility_signal": bool(obj["ad_hostility_signal"]),
        "conflicts": conflicts,
        "notes": notes,
        "requires_human_review": bool(obj["requires_human_review"]),
        "references_external_content": bool(obj["references_external_content"]),
        "implicit_commercial_hostility": bool(obj["implicit_commercial_hostility"]),
    }

    if out["subreddit"].lower() != expected_subreddit.strip().lower().removeprefix("r/").removeprefix("R/"):
        out["subreddit"] = expected_subreddit.strip().removeprefix("r/").removeprefix("R/")

    return out


def apply_human_review_policy(classification: dict[str, Any]) -> dict[str, Any]:
    """Business rules: ambiguity, conflicts, external refs, implicit hostility, fallback pass → human review."""
    c = dict(classification)
    if c.get("confidence") == "low" or (c.get("conflicts") and len(c["conflicts"]) > 0):
        c["requires_human_review"] = True
    if c.get("references_external_content"):
        c["requires_human_review"] = True
    if c.get("implicit_commercial_hostility"):
        c["requires_human_review"] = True
    fb = c.get("fallback_implicit_commercial")
    if isinstance(fb, dict) and fb.get("hostility_detected"):
        c["requires_human_review"] = True
    return c


def _fallback_usage_dict(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def run_fallback_implicit_check(
    client: OpenAI,
    *,
    normalized_text: str,
    subreddit: str,
    model: str,
    temperature: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prompt = build_fallback_implicit_prompt(normalized_text, subreddit)
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    completion = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )
    choice = completion.choices[0]
    raw_content = (choice.message.content or "").strip()
    data = _parse_classification_json(raw_content)
    hostility = bool(data.get("implicit_commercial_hostility"))
    rationale = str(data.get("rationale") or "")
    cited_quote = str(data.get("cited_quote") or "")
    merged = {
        "hostility_detected": hostility,
        "rationale": rationale,
        "cited_quote": cited_quote,
    }
    prov = {
        "provider": "groq",
        "model": model,
        "temperature": temperature,
        "classified_at_utc": _utc_now_iso(),
        "response_id": getattr(completion, "id", None),
        "finish_reason": getattr(choice, "finish_reason", None),
        "usage": _fallback_usage_dict(completion.usage),
        "prompt_sha256": prompt_sha256,
        "raw_model_message": raw_content,
    }
    return merged, prov


def classify_with_groq(
    normalized_document: dict[str, Any],
    *,
    api_key: str,
    model: str = "llama-3.3-70b-versatile",
    base_url: str = "https://api.groq.com/openai/v1",
    temperature: float = 0.1,
    skip_fallback_pass: bool = False,
) -> dict[str, Any]:
    """Run Groq chat completion; optional second pass for implicit/ironic commercial hostility."""
    sub = str(
        normalized_document.get("subreddit")
        or normalized_document.get("raw_fetch", {}).get("subreddit")
        or ""
    ).strip()
    if not sub:
        raise ValueError("normalized_document must include subreddit")

    text = normalized_document.get("normalized_text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("normalized_document must include non-empty normalized_text")

    user_prompt = build_classification_prompt(text, sub)
    prompt_sha256 = hashlib.sha256(user_prompt.encode("utf-8")).hexdigest()

    client = OpenAI(api_key=api_key, base_url=base_url)
    completion = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )

    choice = completion.choices[0]
    raw_content = (choice.message.content or "").strip()
    parsed = _parse_classification_json(raw_content)
    classification = validate_and_coerce_classification(parsed, sub)

    fallback_prov: dict[str, Any] | None = None
    if not skip_fallback_pass and not os.environ.get("GROQ_SKIP_FALLBACK_PASS", "").lower() in (
        "1",
        "true",
        "yes",
    ):
        fb_merged, fallback_prov = run_fallback_implicit_check(
            client,
            normalized_text=text,
            subreddit=sub,
            model=model,
            temperature=temperature,
        )
        classification["fallback_implicit_commercial"] = fb_merged

    classification = apply_human_review_policy(classification)

    usage = completion.usage
    usage_dict = _fallback_usage_dict(usage)

    prov = {
        "provider": "groq",
        "base_url": base_url,
        "model": model,
        "temperature": temperature,
        "classified_at_utc": _utc_now_iso(),
        "response_id": getattr(completion, "id", None),
        "finish_reason": getattr(choice, "finish_reason", None),
        "usage": usage_dict,
        "prompt_sha256": prompt_sha256,
        "raw_model_message": raw_content,
    }

    out: dict[str, Any] = {
        "subreddit": classification["subreddit"],
        "classified_at_utc": prov["classified_at_utc"],
        "classification": classification,
        "llm_provenance": prov,
        "normalized_document": normalized_document,
    }
    if fallback_prov is not None:
        out["llm_provenance_fallback"] = fallback_prov
    return out
