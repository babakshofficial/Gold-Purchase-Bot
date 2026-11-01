"""Regressions in main.py, run against a temporary database (no network)."""

import logging
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

_tmp = tempfile.TemporaryDirectory()
_db = str(Path(_tmp.name) / "test.db")
_env = mock.patch.dict(os.environ, {"TRAIN_DB_PATH": _db})
_env.start()

import main  # noqa: E402  (importing main creates the schema in TRAIN_DB_PATH)

NOTIF_SUMMARY_FLAGS = main.NOTIF_SUMMARY


def tearDownModule():
    _env.stop()
    _tmp.cleanup()


def _stamp(moment):
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def _execute(sql, params=()):
    conn = sqlite3.connect(_db)
    rows = conn.execute(sql, params).fetchall()
    conn.commit()
    conn.close()
    return rows


def _insert_price(moment, tala=25_000_000):
    _execute(
        """INSERT INTO price_history
           (timestamp, tala_price, usd_price, ounce_price, fair_price, difference, source)
           VALUES (?, ?, 270000, 3900, 25000000, 0, 'crawler')""",
        (_stamp(moment), tala),
    )


class _DbTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for table in ("price_history", "crypto_price_history", "users"):
            _execute(f"DELETE FROM {table}")


class TestLogging(unittest.TestCase):
    def test_http_request_urls_are_not_logged(self):
        self.assertFalse(logging.getLogger("httpx").isEnabledFor(logging.INFO))


class TestTimeWindows(_DbTestCase):
    def test_usd_and_ounce_charts_find_rows_from_the_same_day(self):
        now = datetime.now(timezone.utc).replace(microsecond=0)
        for minutes in (10, 20, 30):
            _insert_price(now - timedelta(minutes=minutes))
        start = (now - timedelta(hours=1)).isoformat()
        end = now.isoformat()
        self.assertIsNotNone(main.generate_usd_price_chart_by_timeframe(start, end))
        self.assertIsNotNone(main.generate_ounce_price_chart_by_timeframe(start, end))

    def test_crypto_history_keeps_rows_from_the_first_day_of_the_window(self):
        end = datetime(2026, 11, 1, 8, 0, tzinfo=timezone.utc)
        start = end - timedelta(hours=24)
        for moment in (start + timedelta(hours=1), end - timedelta(hours=1), end + timedelta(hours=1)):
            _execute(
                "INSERT INTO crypto_price_history (timestamp, symbol, toman_price) VALUES (?, 'BTC', 1)",
                (_stamp(moment),),
            )
        rows = main.get_crypto_price_history("BTC", start.isoformat(), end.isoformat())
        self.assertEqual(len(rows), 2)

    async def test_daily_summary_uses_yesterdays_tehran_day(self):
        tehran = ZoneInfo("Asia/Tehran")
        yesterday = datetime.now(tehran).date() - timedelta(days=1)
        for hour, price in ((0, 24_000_000), (12, 26_000_000), (23, 25_000_000)):
            local = datetime(yesterday.year, yesterday.month, yesterday.day, hour, 30, tzinfo=tehran)
            _insert_price(local.astimezone(timezone.utc), tala=price)
        before_day = datetime(yesterday.year, yesterday.month, yesterday.day, 0, 0, tzinfo=tehran)
        _insert_price((before_day - timedelta(minutes=1)).astimezone(timezone.utc), tala=9_000_000)
        _execute(
            "INSERT INTO users (user_id, notifications, notification_flags) VALUES (1, 1, ?)",
            (NOTIF_SUMMARY_FLAGS,),
        )
        context = mock.Mock()
        context.bot.send_message = mock.AsyncMock()
        with mock.patch.object(main.msg, "daily_market_summary", return_value="summary") as summary:
            await main.send_daily_summary(context)
        context.bot.send_message.assert_awaited_once()
        args = summary.call_args.args
        self.assertEqual(args[0], yesterday.strftime("%Y-%m-%d"))
        self.assertEqual(args[1:5], (24_000_000, 25_000_000, 26_000_000, 24_000_000))


class TestHistoryCleanup(_DbTestCase):
    def _callback(self, data):
        query = mock.Mock(data=data)
        query.from_user = mock.Mock(id=7, username="admin")
        query.answer = mock.AsyncMock()
        query.edit_message_text = mock.AsyncMock()
        update = mock.Mock(callback_query=query)
        context = mock.Mock()
        context.bot.send_message = mock.AsyncMock()
        return update, context, query

    def _seed_old_day(self):
        day = datetime.now(timezone.utc).replace(hour=10, minute=0, second=0, microsecond=0) - timedelta(days=45)
        for tick in range(10):
            _insert_price(day + timedelta(minutes=10 * tick), tala=25_000_000 + tick % 3)

    def _count(self):
        return _execute("SELECT COUNT(*) FROM price_history")[0][0]

    async def test_first_click_only_asks_for_confirmation(self):
        self._seed_old_day()
        update, context, query = self._callback("db_clean_old")
        with mock.patch.object(main, "ADMIN_IDS", [7]):
            await main.admin_callback_handler(update, context)
        self.assertEqual(self._count(), 10)
        query.answer.assert_awaited_once()
        query.edit_message_text.assert_awaited_once()

    async def test_confirm_keeps_daily_bar_rows_and_does_not_recurse(self):
        self._seed_old_day()
        update, context, query = self._callback("db_clean_old_confirm")
        with mock.patch.object(main, "ADMIN_IDS", [7]), mock.patch.object(
            main, "admin_callback_handler", wraps=main.admin_callback_handler
        ) as handler:
            await handler(update, context)
        self.assertEqual(handler.await_count, 1)
        self.assertLess(self._count(), 10)
        self.assertGreaterEqual(self._count(), 2)
        query.answer.assert_awaited_once()

    async def test_non_admin_cannot_confirm(self):
        self._seed_old_day()
        update, context, _query = self._callback("db_clean_old_confirm")
        with mock.patch.object(main, "ADMIN_IDS", []):
            await main.admin_callback_handler(update, context)
        self.assertEqual(self._count(), 10)


class TestStalePrices(_DbTestCase):
    def test_usd_from_db_marks_prices_stale(self):
        _insert_price(datetime.now(timezone.utc) - timedelta(hours=1))
        with mock.patch.object(main, "fetch_and_parse_gold", return_value=(25_000_000, 3900.0)), mock.patch.object(
            main, "fetch_usd_toman", side_effect=RuntimeError("down")
        ):
            *_prices, stale = main.fetch_current_prices()
        self.assertTrue(stale)

    def test_live_usd_is_not_stale(self):
        with mock.patch.object(main, "fetch_and_parse_gold", return_value=(25_000_000, 3900.0)), mock.patch.object(
            main, "fetch_usd_toman", return_value=270_000.0
        ):
            *_prices, stale = main.fetch_current_prices()
        self.assertFalse(stale)

    def test_old_rows_are_not_used_as_fallback(self):
        _insert_price(datetime.now(timezone.utc) - timedelta(days=3))
        with mock.patch.object(main, "fetch_and_parse_gold", side_effect=RuntimeError("down")):
            with self.assertRaises(RuntimeError):
                main.fetch_current_prices()

    def test_alert_fetch_refuses_stored_usd(self):
        _insert_price(datetime.now(timezone.utc) - timedelta(hours=1))
        with mock.patch.object(main, "fetch_and_parse_gold", return_value=(25_000_000, 3900.0)), mock.patch.object(
            main, "fetch_usd_toman", side_effect=RuntimeError("down")
        ):
            with self.assertRaises(main.StalePriceError):
                main.fetch_live_gold_usd(for_alerts=True)

    async def test_monitor_sends_nothing_on_stale_prices(self):
        _insert_price(datetime.now(timezone.utc) - timedelta(hours=1))
        _execute(
            """INSERT INTO users (user_id, notifications, notification_flags, buy_threshold, wait_threshold)
               VALUES (1, 1, 1, 1, 1)"""
        )
        context = mock.Mock()
        context.bot.send_message = mock.AsyncMock()
        with mock.patch.object(main, "fetch_and_parse_gold", return_value=(10_000_000, 3900.0)), mock.patch.object(
            main, "fetch_usd_toman", side_effect=RuntimeError("down")
        ), mock.patch.object(main, "persist_crypto_snapshots"):
            await main.monitor_prices(context)
        context.bot.send_message.assert_not_awaited()

    async def test_monitor_stores_crypto_off_the_event_loop(self):
        context = mock.Mock()
        real_to_thread = main.asyncio.to_thread
        with mock.patch.object(
            main, "fetch_live_gold_usd", side_effect=main.StalePriceError("old")
        ), mock.patch.object(main, "persist_crypto_snapshots") as persist, mock.patch.object(
            main.asyncio, "to_thread", wraps=real_to_thread
        ) as to_thread:
            await main.monitor_prices(context)
        persist.assert_called_once()
        self.assertIn(persist, [call.args[0] for call in to_thread.call_args_list])


class TestGoldAnalysisHistory(_DbTestCase):
    async def _run(self, stale):
        update = mock.Mock()
        update.effective_user = mock.Mock(id=1, username="u")
        update.message.text = "/gold"
        update.message.reply_text = mock.AsyncMock(return_value=mock.Mock(edit_text=mock.AsyncMock()))
        context = mock.Mock()
        context.bot.send_message = mock.AsyncMock()
        with mock.patch.object(
            main, "fetch_current_prices", return_value=(25_000_000, 3900.0, 270_000.0, stale)
        ), mock.patch.object(
            main, "fetch_metals_for_display", side_effect=RuntimeError("down")
        ), mock.patch.object(main, "models_ready", return_value=False):
            await main.gold_analysis(update, context)

    async def test_stale_prices_are_not_saved_as_new_history(self):
        await self._run(stale=True)
        self.assertEqual(_execute("SELECT COUNT(*) FROM price_history")[0][0], 0)

    async def test_live_prices_are_saved(self):
        await self._run(stale=False)
        self.assertEqual(_execute("SELECT COUNT(*) FROM price_history")[0][0], 1)


if __name__ == "__main__":
    unittest.main()
