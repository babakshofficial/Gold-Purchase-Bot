"""Shared limits for scraping public Telegram channel pages."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

from bs4 import BeautifulSoup

# Total time one source may spend across all of its attempts.
FETCH_BUDGET_SEC = 60.0
# Longest a request may be cut to while still having a chance of succeeding.
MIN_REQUEST_TIMEOUT_SEC = 1.0
# Sources can stay quiet for most of a day (ecogold_ir ~12h, arz_247 ~20h), so older means dead.
MAX_POST_AGE_SEC = 24 * 3600


class FetchBudget:
    """Deadline shared by every attempt of one fetch."""

    def __init__(self, seconds: float = FETCH_BUDGET_SEC):
        self._deadline = time.monotonic() + seconds

    def remaining(self) -> float:
        return max(0.0, self._deadline - time.monotonic())

    @property
    def exhausted(self) -> bool:
        return self.remaining() <= 0

    def clip(
        self, timeout: float | tuple[float, float], *, share: float = 1.0
    ) -> float | tuple[float, float]:
        """Limit a requests timeout to this share of the remaining budget."""
        limit = max(MIN_REQUEST_TIMEOUT_SEC, self.remaining() * share)
        if isinstance(timeout, tuple):
            return tuple(min(part, limit) for part in timeout)
        return min(timeout, limit)

    def sleep(self, seconds: float) -> None:
        time.sleep(min(seconds, self.remaining()))


def post_texts_from_html(
    html: str,
    *,
    max_age_sec: float = MAX_POST_AGE_SEC,
    now: datetime | None = None,
) -> list[str]:
    """Post texts, oldest first, without posts older than max_age_sec.

    A post with no readable date is kept, so a page layout change cannot hide every price.
    """
    now = now or datetime.now(timezone.utc)
    oldest_allowed = now - timedelta(seconds=max_age_sec)
    soup = BeautifulSoup(html, "html.parser")
    texts = []
    for body in soup.select("div.tgme_widget_message_text"):
        post = body.find_parent("div", class_="tgme_widget_message")
        stamp = post.select_one("time[datetime]") if post else None
        posted_at = _parse_post_time(stamp.get("datetime")) if stamp else None
        if posted_at is not None and posted_at < oldest_allowed:
            continue
        texts.append(body.get_text("\n", strip=True))
    return texts


def _parse_post_time(value: str | None) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value or "")
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
