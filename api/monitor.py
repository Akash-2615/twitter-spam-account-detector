"""In-memory + file-backed watchlist for live account monitoring."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

from api.config import MONITOR_MAX_ACCOUNTS, MONITOR_POLL_SECONDS, MONITOR_STORE
from api.services import load_artifact, predict_fast
from api.twitter_client import (
    TwitterAPIError,
    fetch_user_by_username,
    fetch_users_by_usernames,
    normalize_handle,
    process_profile_for_model,
    profile_card,
    twitter_configured,
    twitter_user_to_raw_profile,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MonitorService:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.accounts: dict[str, dict[str, Any]] = {}
        self.last_cycle_at: str | None = None
        self.last_error: str | None = None
        self.running = False
        self._task: asyncio.Task | None = None
        self._load()

    def _load(self) -> None:
        if not MONITOR_STORE.exists():
            return
        try:
            payload = json.loads(MONITOR_STORE.read_text(encoding="utf-8"))
            for row in payload.get("accounts", []):
                handle = normalize_handle(row.get("screen_name", ""))
                self.accounts[handle.lower()] = row
        except Exception:
            self.accounts = {}

    def _save(self) -> None:
        MONITOR_STORE.parent.mkdir(parents=True, exist_ok=True)
        MONITOR_STORE.write_text(
            json.dumps(
                {
                    "accounts": list(self.accounts.values()),
                    "updated_at": _utc_now(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def snapshot(self) -> dict[str, Any]:
        rows = sorted(
            self.accounts.values(),
            key=lambda r: r.get("added_at") or "",
            reverse=True,
        )
        spam = sum(1 for r in rows if r.get("account_type") == "Spam")
        genuine = sum(1 for r in rows if r.get("account_type") == "Genuine")
        uncertain = sum(1 for r in rows if r.get("reliable") is False)
        return {
            "poll_seconds": MONITOR_POLL_SECONDS,
            "max_accounts": MONITOR_MAX_ACCOUNTS,
            "twitter_configured": twitter_configured(),
            "running": self.running,
            "last_cycle_at": self.last_cycle_at,
            "last_error": self.last_error,
            "counts": {
                "total": len(rows),
                "spam": spam,
                "genuine": genuine,
                "uncertain": uncertain,
            },
            "accounts": rows,
        }

    async def add(self, username: str) -> dict[str, Any]:
        handle = normalize_handle(username)
        key = handle.lower()
        async with self._lock:
            if key not in self.accounts and len(self.accounts) >= MONITOR_MAX_ACCOUNTS:
                raise TwitterAPIError(
                    f"Watchlist limit reached ({MONITOR_MAX_ACCOUNTS}). Remove an account first.",
                    status_code=400,
                )
            if key not in self.accounts:
                self.accounts[key] = {
                    "screen_name": handle,
                    "added_at": _utc_now(),
                    "status": "pending",
                }
                self._save()

        await self.refresh_one(handle)
        return self.accounts[key]

    async def remove(self, username: str) -> None:
        handle = normalize_handle(username)
        async with self._lock:
            self.accounts.pop(handle.lower(), None)
            self._save()

    def _build_entry(
        self,
        handle: str,
        key: str,
        user: dict[str, Any],
        artifact: dict[str, Any],
    ) -> dict[str, Any]:
        raw = twitter_user_to_raw_profile(user)
        X_row, features = process_profile_for_model(raw)
        result = predict_fast(artifact, X_row)
        card = profile_card(raw, features)
        return {
            "screen_name": raw.get("screen_name") or handle,
            "added_at": self.accounts.get(key, {}).get("added_at") or _utc_now(),
            "updated_at": _utc_now(),
            "status": "ok",
            "error": None,
            "account_type": result["account_type"],
            "spam_probability": result["spam_probability"],
            "genuine_probability": result["genuine_probability"],
            "confidence": result["confidence"],
            "reliable": result["reliable"],
            "model_used": result["model_used"],
            "profile": card,
            "features": features,
        }

    def _error_entry(self, handle: str, key: str, message: str) -> dict[str, Any]:
        return {
            **self.accounts.get(key, {"screen_name": handle, "added_at": _utc_now()}),
            "updated_at": _utc_now(),
            "status": "error",
            "error": message,
        }

    async def refresh_one(self, username: str) -> dict[str, Any]:
        handle = normalize_handle(username)
        key = handle.lower()
        artifact = load_artifact()
        if artifact is None:
            raise TwitterAPIError(
                "Models not found. Run python train_pipeline.py first.",
                status_code=503,
            )

        try:
            user = await fetch_user_by_username(handle)
            entry = self._build_entry(handle, key, user, artifact)
        except TwitterAPIError as exc:
            entry = self._error_entry(handle, key, str(exc))
        except Exception as exc:  # noqa: BLE001
            entry = self._error_entry(handle, key, f"Unexpected error: {exc}")

        async with self._lock:
            self.accounts[key] = entry
            self._save()
        return entry

    async def refresh_all(self) -> dict[str, Any]:
        """One batched Twitter call + fast best-model scoring for the whole watchlist."""
        handles = [row.get("screen_name") or key for key, row in self.accounts.items()]
        if not handles:
            self.last_cycle_at = _utc_now()
            self.last_error = None
            return self.snapshot()

        artifact = load_artifact()
        if artifact is None:
            self.last_error = "Models not found. Run train_pipeline.py first."
            self.last_cycle_at = _utc_now()
            return self.snapshot()

        errors: list[str] = []
        try:
            fetched = await fetch_users_by_usernames(handles)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            self.last_cycle_at = _utc_now()
            return self.snapshot()

        updates: dict[str, dict[str, Any]] = {}
        for handle in handles:
            key = handle.lower()
            item = fetched.get(key)
            if isinstance(item, Exception):
                updates[key] = self._error_entry(handle, key, str(item))
                errors.append(f"@{handle}: {item}")
                continue
            if not isinstance(item, dict):
                updates[key] = self._error_entry(handle, key, "No profile returned")
                errors.append(f"@{handle}: No profile returned")
                continue
            try:
                updates[key] = self._build_entry(handle, key, item, artifact)
            except Exception as exc:  # noqa: BLE001
                updates[key] = self._error_entry(handle, key, str(exc))
                errors.append(f"@{handle}: {exc}")

        async with self._lock:
            self.accounts.update(updates)
            self._save()

        self.last_cycle_at = _utc_now()
        self.last_error = "; ".join(errors) if errors else None
        return self.snapshot()

    async def _loop(self) -> None:
        self.running = True
        try:
            while True:
                if self.accounts:
                    try:
                        await self.refresh_all()
                    except Exception as exc:  # noqa: BLE001
                        self.last_error = str(exc)
                        self.last_cycle_at = _utc_now()
                await asyncio.sleep(MONITOR_POLL_SECONDS)
        finally:
            self.running = False

    def start_background(self) -> None:
        if self._task and not self._task.done():
            return
        self._task = asyncio.create_task(self._loop())

    async def stop_background(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self.running = False


monitor_service = MonitorService()
