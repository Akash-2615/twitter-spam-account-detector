"""Shared paths and settings for the API."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import unquote

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

RESULT = ROOT / "result"
MODELS = ROOT / "models"
DATA = ROOT / "data"
MONITOR_STORE = ROOT / "data" / "monitor_watchlist.json"

CONFIDENCE_THRESHOLD = 0.70

# Bearer tokens sometimes get pasted URL-encoded (%2F, %3D) — decode them.
_raw_token = os.getenv("TWITTER_BEARER_TOKEN", "").strip().strip('"').strip("'")
TWITTER_BEARER_TOKEN = unquote(_raw_token) if _raw_token else ""

TWITTER_API_BASE = os.getenv("TWITTER_API_BASE", "https://api.twitter.com/2").rstrip("/")
MONITOR_POLL_SECONDS = int(os.getenv("MONITOR_POLL_SECONDS", "15"))
MONITOR_MAX_ACCOUNTS = int(os.getenv("MONITOR_MAX_ACCOUNTS", "25"))
TWITTER_HTTP_TIMEOUT = float(os.getenv("TWITTER_HTTP_TIMEOUT", "10"))
TWITTER_CONCURRENCY = int(os.getenv("TWITTER_CONCURRENCY", "8"))

FEATURE_GUIDE = {
    "statuses_count": "Total tweets / posts published by the account.",
    "followers_count": "Number of accounts following this profile.",
    "friends_count": "Number of accounts this profile follows.",
    "favourites_count": "Total likes given by the account.",
    "listed_count": "How many public lists include this account.",
    "default_profile": "1 if the account still uses Twitter’s default theme.",
    "default_profile_image": "1 if the account still uses the default avatar.",
    "geo_enabled": "1 if location tagging is enabled.",
    "profile_use_background_image": "1 if a custom background image is used.",
    "profile_background_tile": "1 if the background image is tiled.",
    "protected": "1 if tweets are private / protected.",
    "verified": "1 if the account is verified.",
    "has_url": "1 if a website URL is present on the profile.",
    "has_description": "1 if the bio / description is non-empty.",
    "has_location": "1 if a location field is filled.",
    "name_length": "Character length of the display name.",
    "screen_name_length": "Character length of the @handle.",
    "description_length": "Character length of the bio text.",
    "followers_friends_ratio": "followers / (friends + 1). High for popular genuine accounts.",
    "friends_followers_ratio": "friends / (followers + 1). Often high for follow-spam bots.",
    "favourites_statuses_ratio": "favourites / (statuses + 1). Like vs post behaviour.",
    "listed_followers_ratio": "listed / (followers + 1). List visibility relative to audience.",
}
