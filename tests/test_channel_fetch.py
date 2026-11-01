"""Post age, time budget, and USD fallback rules for channel scraping (no network)."""

import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import requests

from channel_fetch import FetchBudget, post_texts_from_html
from gold_fetch import fetch_and_parse_gold
from usd_fetch import USD_CHANNEL_FALLBACK_URL, USD_CHANNEL_PRIMARY_URL, fetch_usd_toman

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
PRIMARY_TEXT = "💸 دلار فردایی تهران 💵 254,000 معامله ✅ @nerkhedular"
FALLBACK_TEXT = "قیمت ارزهای آزاد\n🇺🇸 دلار : 2,600,000 ریال"
GOLD_TEXT = "قیمت طلا\nطلای 18 عیار : 25,000,000\nاونس طلا : 3,900.50"


def post_html(text, posted_at=None):
    stamp = f'<time datetime="{posted_at.isoformat()}"></time>' if posted_at else ""
    return (
        '<div class="tgme_widget_message">'
        f'<div class="tgme_widget_message_text">{text}</div>{stamp}</div>'
    )


def response(html):
    resp = mock.Mock(text=html)
    resp.raise_for_status = mock.Mock()
    return resp


class TestPostAge(unittest.TestCase):
    def test_drops_old_posts_and_keeps_order(self):
        html = (
            post_html("too old", NOW - timedelta(hours=30))
            + post_html("older", NOW - timedelta(hours=2))
            + post_html("newest", NOW - timedelta(minutes=5))
        )
        self.assertEqual(post_texts_from_html(html, now=NOW), ["older", "newest"])

    def test_post_without_date_is_kept(self):
        self.assertEqual(post_texts_from_html(post_html("no date"), now=NOW), ["no date"])

    def test_gold_fetch_rejects_old_post(self):
        session = mock.Mock()
        old = datetime.now(timezone.utc) - timedelta(days=3)
        session.get.return_value = response(post_html(GOLD_TEXT, old))
        with self.assertRaises(RuntimeError), mock.patch("channel_fetch.time.sleep"):
            fetch_and_parse_gold(max_attempts=1, session=session)

    def test_gold_fetch_accepts_recent_post(self):
        session = mock.Mock()
        session.get.return_value = response(post_html(GOLD_TEXT, datetime.now(timezone.utc)))
        self.assertEqual(
            fetch_and_parse_gold(max_attempts=1, session=session),
            (25_000_000, 3900.50),
        )


class TestFetchBudget(unittest.TestCase):
    def test_clip_limits_float_and_tuple_timeouts(self):
        budget = FetchBudget(5)
        self.assertLessEqual(budget.clip(60), 5)
        connect, read = budget.clip((10, 60))
        self.assertLessEqual(connect, 5)
        self.assertLessEqual(read, 5)

    def test_share_reserves_time_for_the_next_source(self):
        self.assertLessEqual(FetchBudget(10).clip(60, share=0.5), 5)

    def test_exhausted_budget_stops_gold_retries(self):
        session = mock.Mock()
        session.get.side_effect = requests.exceptions.ConnectionError("down")
        with self.assertRaises(RuntimeError):
            fetch_and_parse_gold(max_attempts=5, session=session, budget_sec=0)
        self.assertEqual(session.get.call_count, 1)

    def test_exhausted_budget_stops_usd_retries(self):
        session = mock.Mock()
        session.get.side_effect = requests.exceptions.ConnectionError("down")
        with self.assertRaises(RuntimeError):
            fetch_usd_toman(session, max_attempts=5, budget_sec=0)
        self.assertEqual(session.get.call_count, 0)


class TestUsdFallback(unittest.TestCase):
    def _fetch(self, primary):
        session = mock.Mock()

        def get(url, **_kwargs):
            if url == USD_CHANNEL_PRIMARY_URL:
                if isinstance(primary, Exception):
                    raise primary
                return response(primary)
            self.assertEqual(url, USD_CHANNEL_FALLBACK_URL)
            return response(post_html(FALLBACK_TEXT, datetime.now(timezone.utc)))

        session.get.side_effect = get
        return fetch_usd_toman(session, max_attempts=1)

    def test_fallback_used_when_primary_times_out(self):
        self.assertEqual(self._fetch(requests.exceptions.ReadTimeout("slow")), 260_000)

    def test_fallback_used_when_primary_returns_http_error(self):
        self.assertEqual(self._fetch(requests.exceptions.HTTPError("502")), 260_000)

    def test_fallback_used_when_primary_post_is_old(self):
        old = datetime.now(timezone.utc) - timedelta(days=3)
        self.assertEqual(self._fetch(post_html(PRIMARY_TEXT, old)), 260_000)

    def test_primary_preferred_when_fresh(self):
        fresh = post_html(PRIMARY_TEXT, datetime.now(timezone.utc))
        self.assertEqual(self._fetch(fresh), 254_000)


if __name__ == "__main__":
    unittest.main()
