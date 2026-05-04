from __future__ import annotations

import hashlib


def normalized_text_sha256(normalized_text: str) -> str:
    """Stable hash of the exact normalized policy blob (UTF-8). Used for refresh skip logic."""
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
