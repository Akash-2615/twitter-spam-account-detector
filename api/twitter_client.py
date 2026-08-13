"""Live X / Twitter API client + profile → model-row mapping."""

from __future__ import annotations

from typing import Any

import httpx
import pandas as pd

from api.config import (
    TWITTER_API_BASE,
    TWITTER_BEARER_TOKEN,
    TWITTER_HTTP_TIMEOUT,
)
from src.data_prep import FEATURE_COLUMNS, engineer_features

USER_FIELDS = ",".join(
    [
        "created_at",
        "description",
        "entities",
        "id",
        "location",
        "name",
        "profile_image_url",
        "protected",
        "public_metrics",
        "url",
        "username",
        "verified",
        "verified_type",
    ]
)

_client: httpx.AsyncClient | None = None


class TwitterAPIError(Exception):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def twitter_configured() -> bool:
    return bool(TWITTER_BEARER_TOKEN)


def _headers() -> dict[str, str]:
    if not TWITTER_BEARER_TOKEN:
        raise TwitterAPIError(
            "TWITTER_BEARER_TOKEN is missing. Add it to .env to enable live lookups.",
            status_code=503,
        )
    return {
        "Authorization": f"Bearer {TWITTER_BEARER_TOKEN}",
        "User-Agent": "SpamAccountDetector/1.0",
    }


async def get_http_client() -> httpx.AsyncClient:
    """Reuse one AsyncClient so TLS/TCP connections stay warm."""
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(TWITTER_HTTP_TIMEOUT, connect=5.0),
            headers=_headers(),
            http2=False,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
    return _client


async def close_http_client() -> None:
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None


def normalize_handle(handle: str) -> str:
    cleaned = (handle or "").strip().lstrip("@")
    if not cleaned:
        raise TwitterAPIError("Username is required.", status_code=400)
    if not all(ch.isalnum() or ch == "_" for ch in cleaned):
        raise TwitterAPIError(
            "Invalid Twitter username. Use letters, numbers, and underscores only.",
            status_code=400,
        )
    return cleaned


def _raise_for_status(response: httpx.Response, handle_hint: str = "") -> None:
    if response.status_code == 404:
        raise TwitterAPIError(
            f"User @{handle_hint} was not found." if handle_hint else "User was not found.",
            status_code=404,
        )
    if response.status_code == 401:
        raise TwitterAPIError(
            "Twitter API rejected the bearer token (401). Check TWITTER_BEARER_TOKEN.",
            status_code=401,
        )
    if response.status_code == 429:
        raise TwitterAPIError(
            "Twitter API rate limit hit. Wait a minute and try again.",
            status_code=429,
        )
    if response.status_code >= 400:
        detail = response.text[:400]
        raise TwitterAPIError(
            f"Twitter API error ({response.status_code}): {detail}",
            status_code=response.status_code,
        )


async def fetch_user_by_username(username: str) -> dict[str, Any]:
    """Fetch a user object from Twitter API v2."""
    handle = normalize_handle(username)
    client = await get_http_client()
    url = f"{TWITTER_API_BASE}/users/by/username/{handle}"
    response = await client.get(url, params={"user.fields": USER_FIELDS})
    _raise_for_status(response, handle)

    payload = response.json()
    if "errors" in payload and "data" not in payload:
        msg = payload["errors"][0].get("detail") or payload["errors"][0].get("title")
        raise TwitterAPIError(msg or f"User @{handle} could not be loaded.", status_code=404)

    data = payload.get("data")
    if not data:
        raise TwitterAPIError(f"No profile data returned for @{handle}.", status_code=404)
    return data


async def fetch_users_by_usernames(usernames: list[str]) -> dict[str, dict[str, Any] | Exception]:
    """Batch-fetch up to 100 users in one request. Returns map handle_lower → user|error."""
    handles = [normalize_handle(u) for u in usernames]
    out: dict[str, dict[str, Any] | Exception] = {}
    if not handles:
        return out

    # Twitter allows max 100 usernames per /users/by call.
    client = await get_http_client()
    for i in range(0, len(handles), 100):
        chunk = handles[i : i + 100]
        url = f"{TWITTER_API_BASE}/users/by"
        response = await client.get(
            url,
            params={"usernames": ",".join(chunk), "user.fields": USER_FIELDS},
        )
        try:
            _raise_for_status(response)
        except TwitterAPIError as exc:
            for h in chunk:
                out[h.lower()] = exc
            continue

        payload = response.json()
        found: set[str] = set()
        for user in payload.get("data") or []:
            uname = (user.get("username") or "").lower()
            out[uname] = user
            found.add(uname)

        for err in payload.get("errors") or []:
            # errors include resource_id / value for missing users
            value = (err.get("value") or err.get("resource_id") or "").lower()
            title = err.get("detail") or err.get("title") or "User not found"
            if value:
                out[value] = TwitterAPIError(title, status_code=404)
                found.add(value)

        for h in chunk:
            key = h.lower()
            if key not in out:
                out[key] = TwitterAPIError(f"User @{h} was not found.", status_code=404)

    return out


def _expanded_url(user: dict[str, Any]) -> str | None:
    """Prefer expanded URL from entities; fall back to top-level url."""
    entities = user.get("entities") or {}
    url_ents = (entities.get("url") or {}).get("urls") or []
    if url_ents:
        expanded = url_ents[0].get("expanded_url") or url_ents[0].get("url")
        if expanded:
            return str(expanded)
    raw = user.get("url")
    return str(raw) if raw else None


def _is_default_avatar(profile_image_url: str | None) -> int:
    if not profile_image_url:
        return 1
    lower = profile_image_url.lower()
    return int("default_profile_images" in lower or "default_profile" in lower)


def twitter_user_to_raw_profile(user: dict[str, Any]) -> dict[str, Any]:
    """Map Twitter API v2 user JSON → raw columns expected by engineer_features()."""
    metrics = user.get("public_metrics") or {}
    description = user.get("description") or ""
    location = user.get("location") or ""
    name = user.get("name") or ""
    screen_name = user.get("username") or ""
    url = _expanded_url(user)
    verified = bool(user.get("verified")) or (user.get("verified_type") not in (None, "", "none"))

    favourites = metrics.get("like_count")
    if favourites is None:
        favourites = metrics.get("favourites_count", 0)

    return {
        "id": user.get("id"),
        "name": name,
        "screen_name": screen_name,
        "statuses_count": int(metrics.get("tweet_count") or 0),
        "followers_count": int(metrics.get("followers_count") or 0),
        "friends_count": int(metrics.get("following_count") or 0),
        "favourites_count": int(favourites or 0),
        "listed_count": int(metrics.get("listed_count") or 0),
        "url": url,
        "location": location if str(location).strip() else None,
        "description": description,
        "default_profile": 0,
        "default_profile_image": _is_default_avatar(user.get("profile_image_url")),
        "geo_enabled": 0,
        "profile_use_background_image": 0,
        "profile_background_tile": 0,
        "protected": int(bool(user.get("protected"))),
        "verified": int(bool(verified)),
        "profile_image_url": user.get("profile_image_url"),
        "created_at": user.get("created_at"),
        "verified_type": user.get("verified_type"),
    }


def process_profile_for_model(raw_profile: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run the same feature engineering used in training, then select FEATURE_COLUMNS."""
    frame = pd.DataFrame([raw_profile])
    engineered = engineer_features(frame)
    for col in FEATURE_COLUMNS:
        if col not in engineered.columns:
            engineered[col] = 0
    X_row = engineered[FEATURE_COLUMNS].astype(float)
    feature_dict = {k: float(v) for k, v in X_row.iloc[0].to_dict().items()}
    return X_row, feature_dict


def profile_card(raw: dict[str, Any], features: dict[str, float]) -> dict[str, Any]:
    """Compact account summary for the UI."""
    return {
        "id": raw.get("id"),
        "name": raw.get("name"),
        "screen_name": raw.get("screen_name"),
        "description": raw.get("description") or "",
        "location": raw.get("location"),
        "url": raw.get("url"),
        "profile_image_url": raw.get("profile_image_url"),
        "created_at": raw.get("created_at"),
        "verified": bool(raw.get("verified")),
        "protected": bool(raw.get("protected")),
        "metrics": {
            "statuses_count": int(raw.get("statuses_count") or 0),
            "followers_count": int(raw.get("followers_count") or 0),
            "friends_count": int(raw.get("friends_count") or 0),
            "favourites_count": int(raw.get("favourites_count") or 0),
            "listed_count": int(raw.get("listed_count") or 0),
        },
        "engineered_highlights": {
            "followers_friends_ratio": features.get("followers_friends_ratio"),
            "friends_followers_ratio": features.get("friends_followers_ratio"),
            "has_description": features.get("has_description"),
            "has_url": features.get("has_url"),
            "has_location": features.get("has_location"),
            "default_profile_image": features.get("default_profile_image"),
        },
        "field_notes": [
            "Mapped from Twitter API v2 public_metrics + profile fields.",
            "favourites_count may be 0 when the API does not expose likes-given.",
            "Legacy theme flags (default_profile, geo_enabled, background) default to 0 on v2.",
        ],
    }
