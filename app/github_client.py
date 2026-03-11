from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Any

import requests
from requests import exceptions as req_exc
from sqlalchemy import select

from .config import settings
from .database import SessionLocal
from .models import GitHubToken

API_BASE = "https://api.github.com"


class GitHubClient:
    def __init__(self) -> None:
        self.owner = settings.github_owner
        self.repo = settings.github_repo
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "issue-checker-sync/1.0",
            }
        )
        self.tokens, self.token_ids = self._load_tokens()
        self.current_token_index = 0
        self.exhausted_until: dict[int, int] = {}
        self._apply_current_token()

    def _load_tokens(self) -> tuple[list[str], list[int | None]]:
        db = SessionLocal()
        try:
            rows = db.execute(select(GitHubToken).where(GitHubToken.is_active.is_(True)).order_by(GitHubToken.id)).scalars().all()
            if rows:
                return [r.token for r in rows], [r.id for r in rows]
        except Exception:
            pass
        finally:
            db.close()

        tokens = settings.github_token_list()
        return tokens, [None] * len(tokens)

    def _update_token_row(
        self,
        token_id: int | None,
        *,
        last_limited_until: datetime | None = None,
        last_used: bool = False,
        deactivate: bool = False,
        last_error: str | None = None,
    ) -> None:
        if token_id is None:
            return
        db = SessionLocal()
        try:
            row = db.get(GitHubToken, token_id)
            if not row:
                return
            if last_limited_until is not None:
                row.last_limited_until = last_limited_until
            if last_used:
                row.last_used_at = datetime.now(timezone.utc)
            if deactivate:
                row.is_active = False
            if last_error is not None:
                row.last_error = last_error[:1000]
            db.commit()
        finally:
            db.close()

    def _apply_current_token(self) -> None:
        if not self.tokens:
            self.session.headers.pop("Authorization", None)
            return
        token = self.tokens[self.current_token_index]
        self.session.headers["Authorization"] = f"Bearer {token}"
        self._update_token_row(self.token_ids[self.current_token_index], last_used=True)

    def _rotate_to_next_available_token(self) -> bool:
        if len(self.tokens) <= 1:
            return False

        now = int(time.time())
        n = len(self.tokens)
        for offset in range(1, n + 1):
            idx = (self.current_token_index + offset) % n
            until = self.exhausted_until.get(idx, 0)
            if until <= now:
                self.current_token_index = idx
                self._apply_current_token()
                print(f"[sync] Switched GitHub token to slot {idx + 1}/{n}.")
                return True
        return False

    def _next_global_reset_wait(self) -> int:
        if not self.exhausted_until:
            return 5
        now = int(time.time())
        waits = [max(v - now + 2, 5) for v in self.exhausted_until.values()]
        return min(waits) if waits else 5

    def _request_with_backoff(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        allow_statuses: set[int] | None = None,
    ) -> requests.Response:
        attempt = 0
        allow_statuses = allow_statuses or set()
        while True:
            attempt += 1
            url = f"{API_BASE}{path}"
            try:
                resp = self.session.get(url, params=params, timeout=45)
            except (req_exc.Timeout, req_exc.ConnectionError, req_exc.ChunkedEncodingError) as e:
                # Transient transport/network failures should not abort long-running syncs.
                if self._rotate_to_next_available_token():
                    continue
                sleep_s = min(5 * (2 ** min(attempt, 5)), 120)
                print(f"[sync] Network error ({type(e).__name__}). Retrying in {sleep_s}s.")
                time.sleep(sleep_s)
                continue

            if resp.status_code in allow_statuses:
                return resp

            if resp.status_code in {403, 429}:
                remaining = resp.headers.get("x-ratelimit-remaining")
                reset_raw = resp.headers.get("x-ratelimit-reset")
                body = (resp.text or "").lower()

                # Primary rate limit: sleep until reset.
                if remaining == "0" and reset_raw and reset_raw.isdigit():
                    reset_epoch = int(reset_raw)
                    self.exhausted_until[self.current_token_index] = reset_epoch
                    self._update_token_row(
                        self.token_ids[self.current_token_index],
                        last_limited_until=datetime.fromtimestamp(reset_epoch, tz=timezone.utc),
                    )
                    if self._rotate_to_next_available_token():
                        continue

                    sleep_s = self._next_global_reset_wait()
                    print(f"[sync] All tokens rate limited. Sleeping {sleep_s}s until earliest reset.")
                    time.sleep(sleep_s)
                    continue

                # Secondary/abuse limit: exponential backoff.
                if "secondary rate limit" in body or "abuse" in body:
                    if self._rotate_to_next_available_token():
                        continue
                    sleep_s = min(15 * (2 ** min(attempt, 5)), 300)
                    print(f"[sync] Secondary limit and no spare token. Backing off for {sleep_s}s.")
                    time.sleep(sleep_s)
                    continue

            if resp.status_code in {500, 502, 503, 504}:
                if self._rotate_to_next_available_token():
                    continue
                sleep_s = min(3 * (2 ** min(attempt, 6)), 90)
                print(f"[sync] GitHub {resp.status_code}. Retrying in {sleep_s}s.")
                time.sleep(sleep_s)
                continue

            if resp.status_code == 401:
                self._update_token_row(
                    self.token_ids[self.current_token_index],
                    deactivate=True,
                    last_error="401 unauthorized",
                )
                if self._rotate_to_next_available_token():
                    continue

            if resp.status_code >= 400:
                self._update_token_row(
                    self.token_ids[self.current_token_index],
                    last_error=f"{resp.status_code} {resp.reason}",
                )

            resp.raise_for_status()
            return resp

    def _get(self, path: str, params: dict[str, Any] | None = None) -> requests.Response:
        return self._request_with_backoff(path, params=params)

    def _get_allow_missing(self, path: str, params: dict[str, Any] | None = None) -> requests.Response:
        return self._request_with_backoff(path, params=params, allow_statuses={404, 410})

    def fetch_all_issues(self, max_items: int | None = None) -> list[dict[str, Any]]:
        issues: list[dict[str, Any]] = []
        page = 1
        per_page = settings.issue_fetch_page_size

        while True:
            resp = self._get(
                f"/repos/{self.owner}/{self.repo}/issues",
                params={"state": "all", "per_page": per_page, "page": page, "sort": "updated", "direction": "desc"},
            )
            page_items = resp.json()
            if not page_items:
                break

            for item in page_items:
                if "pull_request" not in item:
                    issues.append(item)
                    if max_items and len(issues) >= max_items:
                        return issues

            if len(page_items) < per_page:
                break
            page += 1

        return issues

    def fetch_updated_issues_since(self, since_iso: str, max_items: int | None = None) -> list[dict[str, Any]]:
        issues: list[dict[str, Any]] = []
        page = 1
        per_page = settings.issue_fetch_page_size

        while True:
            resp = self._get(
                f"/repos/{self.owner}/{self.repo}/issues",
                params={
                    "state": "all",
                    "per_page": per_page,
                    "page": page,
                    "sort": "updated",
                    "direction": "desc",
                    "since": since_iso,
                },
            )
            page_items = resp.json()
            if not page_items:
                break

            for item in page_items:
                if "pull_request" not in item:
                    issues.append(item)
                    if max_items and len(issues) >= max_items:
                        return issues

            if len(page_items) < per_page:
                break
            page += 1

        return issues

    def fetch_issue_comments(self, issue_number: int) -> list[dict[str, Any]]:
        comments: list[dict[str, Any]] = []
        page = 1
        while True:
            resp = self._get(
                f"/repos/{self.owner}/{self.repo}/issues/{issue_number}/comments",
                params={"per_page": 100, "page": page},
            )
            items = resp.json()
            if not items:
                break
            comments.extend(items)
            if len(items) < 100:
                break
            page += 1
        return comments

    def fetch_issue_events(self, issue_number: int) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        page = 1
        while True:
            resp = self._get(
                f"/repos/{self.owner}/{self.repo}/issues/{issue_number}/events",
                params={"per_page": 100, "page": page},
            )
            items = resp.json()
            if not items:
                break
            events.extend(items)
            if len(items) < 100:
                break
            page += 1
        return events

    def fetch_latest_issue_number(self) -> int:
        resp = self._get(
            "/search/issues",
            params={
                "q": f"repo:{self.owner}/{self.repo} is:issue",
                "sort": "created",
                "order": "desc",
                "per_page": 1,
            },
        )
        items = resp.json().get("items", [])
        if not items:
            return 0
        return int(items[0].get("number", 0))

    def fetch_issue_by_number(self, issue_number: int) -> dict[str, Any] | None:
        resp = self._get_allow_missing(f"/repos/{self.owner}/{self.repo}/issues/{issue_number}")
        if resp.status_code in {404, 410}:
            return None
        data = resp.json()
        if "pull_request" in data:
            return None
        return data


def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def normalize_labels(issue_json: dict[str, Any]) -> list[dict[str, Any]]:
    labels = issue_json.get("labels", []) or []
    out = []
    for l in labels:
        out.append({"name": l.get("name"), "color": l.get("color"), "description": l.get("description")})
    return out


def normalize_assignees(issue_json: dict[str, Any]) -> list[dict[str, Any]]:
    assignees = issue_json.get("assignees", []) or []
    out = []
    for a in assignees:
        out.append({"login": a.get("login"), "id": a.get("id")})
    return out


# Patterns for extracting canonical duplicate issue number from comment/body text
_DUP_PATTERNS = [
    r"(?:duplicate\s+of|dup(?:licate)?\s+of|closed\s+as\s+duplicate\s+of)\s*#?(\d{1,9})",
    r"(?:already\s+reported\s+in|same\s+as|see|cf\.?)\s*#?(\d{1,9})",
    r"#(\d{1,9})\s*(?:is\s+the\s+)?(?:original|duplicate|same)",
    r"(?:duplicate|dup)\s*[:\s]#?(\d{1,9})",
    r"#(\d{1,9})",
]


def extract_duplicate_reference(text: str) -> int | None:
    """Extract canonical duplicate issue number from text (first strong match)."""
    if not text:
        return None
    for pattern in _DUP_PATTERNS:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None
