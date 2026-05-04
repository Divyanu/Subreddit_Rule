from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
API_BASE = "https://oauth.reddit.com"


@dataclass
class TokenState:
    access_token: str
    expires_at: float  # monotonic deadline; refreshed before Reddit's expires_in


class RedditOAuthClient:
    """Application-only OAuth (client_credentials) + oauth.reddit.com requests."""

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        user_agent: str,
        timeout: float = 30.0,
    ) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        self._user_agent = user_agent
        self._timeout = timeout
        self._token: TokenState | None = None
        self._www = httpx.Client(timeout=timeout)
        self._api = httpx.Client(
            base_url=API_BASE,
            timeout=timeout,
            headers={"User-Agent": user_agent},
        )

    def close(self) -> None:
        self._www.close()
        self._api.close()

    def __enter__(self) -> RedditOAuthClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _ensure_token(self) -> str:
        now = time.monotonic()
        if self._token and now < self._token.expires_at - 30:
            return self._token.access_token
        raw = f"{self._client_id}:{self._client_secret}".encode()
        basic = base64.b64encode(raw).decode("ascii")
        r = self._www.post(
            TOKEN_URL,
            headers={
                "Authorization": f"Basic {basic}",
                "User-Agent": self._user_agent,
            },
            data={"grant_type": "client_credentials"},
        )
        r.raise_for_status()
        data = r.json()
        token = data["access_token"]
        expires_in = int(data.get("expires_in", 3600))
        self._token = TokenState(access_token=token, expires_at=now + expires_in)
        return token

    def api_get(self, path: str, params: dict[str, str] | None = None) -> httpx.Response:
        token = self._ensure_token()
        return self._api.get(
            path,
            params=params,
            headers={"Authorization": f"Bearer {token}"},
        )


def subreddit_path_fragment(subreddit: str) -> str:
    """Path segment for /r/{sub}/... — strip leading r/ if present."""
    s = subreddit.strip().removeprefix("r/").removeprefix("R/")
    if not s:
        raise ValueError("subreddit name is empty")
    return quote(s, safe="")


def wiki_page_path(page: str) -> str:
    return "/".join(quote(seg, safe="") for seg in page.split("/") if seg)
