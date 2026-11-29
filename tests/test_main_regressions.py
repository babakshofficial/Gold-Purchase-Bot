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

from telegram import Update  # noqa: E402

import main  # noqa: E402

main.init_schema()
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
        for table in ("price_history", "crypto_price_history", "metals_price_history", "users"):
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
        ):
            await main.monitor_prices(context)
        context.bot.send_message.assert_not_awaited()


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


def _message_update(text="1000", user_id=1):
    update = mock.Mock()
    update.effective_user = mock.Mock(id=user_id, username="u", first_name="n")
    update.effective_chat = mock.Mock(id=user_id)
    update.message.text = text
    update.message.chat_id = user_id
    update.message.reply_text = mock.AsyncMock(return_value=mock.Mock(edit_text=mock.AsyncMock()))
    return update


def _context():
    context = mock.Mock()
    context.user_data = {}
    context.bot_data = {}
    context.bot.send_message = mock.AsyncMock(return_value=mock.Mock(delete=mock.AsyncMock(), edit_text=mock.AsyncMock()))
    context.bot.send_photo = mock.AsyncMock()
    return context


def _sent(context):
    """(text, kwargs) of each message, however send_message was called."""
    return [
        (call.args[1] if len(call.args) > 1 else call.kwargs.get("text", ""), call.kwargs)
        for call in context.bot.send_message.await_args_list
    ]


METALS = main.MetalsPrices(25_500_000.0, 400_000.0, 3_500.0)
PRICES = (25_000_000, 3900.0, 270_000.0, False)


class TestInputAndConversations(_DbTestCase):
    async def test_calc_ends_after_a_result_and_stays_on_bad_input(self):
        with mock.patch.object(main, "fetch_metals_for_display", return_value=(METALS, False)), mock.patch.object(
            main, "fetch_current_prices", return_value=PRICES
        ):
            self.assertEqual(
                await main.calc_amount(_message_update("۱٬۰۰۰٬۰۰۰"), _context()), main.ConversationHandler.END
            )
        self.assertEqual(await main.calc_amount(_message_update("abc"), _context()), main.ASK_AMOUNT)
        self.assertEqual(await main.calc_amount(_message_update("0"), _context()), main.ASK_AMOUNT)

    async def test_calc_uses_the_same_gold_price_as_analysis(self):
        update = _message_update("25000000")
        with mock.patch.object(main, "fetch_metals_for_display", return_value=(METALS, False)), mock.patch.object(
            main, "fetch_current_prices", return_value=PRICES
        ):
            await main.calc_amount(update, _context())
        self.assertIn("25,000,000", update.message.reply_text.call_args.args[0])
        self.assertIn("1.0000", update.message.reply_text.call_args.args[0])

    async def test_calc_shows_stale_note_on_gold_only_fallback(self):
        update = _message_update("1000")
        with mock.patch.object(main, "fetch_metals_for_display", side_effect=RuntimeError("down")), mock.patch.object(
            main, "fetch_current_prices", return_value=(*PRICES[:3], True)
        ):
            await main.calc_amount(update, _context())
        self.assertIn(main.msg.STALE_DATA_NOTE, update.message.reply_text.call_args.args[0])

    async def test_thresholds_must_be_positive(self):
        main.add_or_update_user(1, "u", "n")
        before = main.get_user_settings(1)["buy_threshold"]
        context = _context()
        context.user_data["setting_threshold"] = "buy"
        for bad in ("-5", "0", "nan"):
            self.assertEqual(await main.set_threshold_value(_message_update(bad), context), main.ASK_THRESHOLD_VALUE)
        self.assertEqual(main.get_user_settings(1)["buy_threshold"], before)
        self.assertEqual(await main.set_threshold_value(_message_update("۲۰۰٬۰۰۰"), context), main.ConversationHandler.END)
        self.assertEqual(main.get_user_settings(1)["buy_threshold"], 200_000)

    async def test_portfolio_rejects_non_finite_amounts(self):
        for bad in ("nan", "inf"):
            state = await main._portfolio_handle_amount(_message_update(bad), _context(), 0)
            self.assertEqual(state, main.ASK_PORTFOLIO_GOLD)

    async def test_cancel_clears_state_and_ends(self):
        context = _context()
        context.user_data.update(setting_threshold="buy", broadcast_draft="x", waiting_for_calc=True)
        self.assertEqual(await main.cancel_conversation(_message_update(), context), main.ConversationHandler.END)
        self.assertEqual(context.user_data, {})

    def test_every_conversation_can_be_cancelled_and_times_out(self):
        handler = main.conversation([], {1: []})
        self.assertEqual(handler.conversation_timeout, main.CONVERSATION_TIMEOUT_SEC)
        self.assertIn(main.ConversationHandler.TIMEOUT, handler.states)
        self.assertTrue(any("cancel" in getattr(f, "commands", ()) for f in handler.fallbacks))

    async def test_timeout_leaves_no_pending_input(self):
        context = _context()
        context.user_data.update(setting_threshold="buy", broadcast_draft="x")
        await main.on_conversation_timeout(_message_update(), context)
        self.assertEqual(context.user_data, {})


class TestErrorHandler(unittest.IsolatedAsyncioTestCase):
    async def test_unexpected_error_tells_the_user(self):
        context = _context()
        context.error = ValueError("boom")
        update = Update(1)
        with mock.patch.object(Update, "effective_chat", new_callable=mock.PropertyMock, return_value=mock.Mock(id=5)):
            await main.on_error(update, context)
        context.bot.send_message.assert_awaited_once_with(
            5, main.msg.ERROR_GENERIC, reply_markup=main.kb_home()
        )

    async def test_network_errors_do_not_message_anyone(self):
        context = _context()
        for error in (main.telegram.error.NetworkError("x"), main.telegram.error.Conflict("x")):
            context.error = error
            await main.on_error(Update(1), context)
        context.bot.send_message.assert_not_awaited()


class TestAlerts(_DbTestCase):
    def _user(self, flags=1):
        _execute(
            """INSERT INTO users (user_id, notifications, notification_flags, buy_threshold, wait_threshold,
                                  significant_move_threshold, invest_goal, risk_profile)
               VALUES (1, 1, ?, 100000, 500000, 700000, 'short', 'aggressive')""",
            (flags,),
        )

    async def _run(self, context, tala=25_000_000):
        usd, ounce = 270_000.0, 3900.0
        with mock.patch.object(main, "fetch_live_gold_usd", return_value=(tala, ounce, usd)), mock.patch.object(
            main, "models_ready", return_value=True
        ), mock.patch.object(main, "predict_future") as predict:
            await main.monitor_prices(context)
        return predict

    async def test_ml_forecasts_do_not_drive_alerts(self):
        self._user()
        context = _context()
        predict = await self._run(context)
        predict.assert_not_called()
        self.assertEqual(main.get_user_alert_state(1)[0], "BUY")

    async def test_failed_send_is_retried_next_run(self):
        self._user()
        context = _context()
        context.bot.send_message.side_effect = main.telegram.error.NetworkError("down")
        await self._run(context)
        self.assertIsNone(main.get_user_alert_state(1)[0])
        context.bot.send_message.side_effect = None
        await self._run(context)
        self.assertEqual(context.bot.send_message.await_count, 2)
        self.assertEqual(main.get_user_alert_state(1)[:2], ("BUY", "BUY"))
        await self._run(context)
        self.assertEqual(context.bot.send_message.await_count, 2)

    async def test_blocked_user_is_not_retried(self):
        self._user()
        context = _context()
        context.bot.send_message.side_effect = main.telegram.error.Forbidden("blocked")
        await self._run(context)
        await self._run(context)
        self.assertEqual(context.bot.send_message.await_count, 1)

    def test_alert_times_saved_before_utc_still_parse(self):
        self.assertIsNotNone(main._parse_alert_ts("2026-10-29T14:00:00").tzinfo)
        self.assertIsNotNone(main._parse_alert_ts("2026-10-29T14:00:00+00:00").tzinfo)


class TestPortfolioValues(unittest.TestCase):
    BASE = {
        "gold_grams": 0,
        "crypto_usdt": 1000,
        "baseline_total_toman": 270_000_000,
        "baseline_total_usd": 1000.0,
    }

    def test_missing_price_hides_profit_and_loss(self):
        values = main.calculate_portfolio_values(self.BASE, 25e6, 270_000.0, {"BTC": {"toman": 1}}, None)
        self.assertEqual(values["unpriced"], ["USDT"])
        self.assertIsNone(values["pnl_toman"])
        self.assertIsNone(values["pnl_pct"])

    def test_usd_percentage_is_calculated_separately(self):
        values = main.calculate_portfolio_values(self.BASE, 25e6, 300_000.0, {"USDT": {"toman": 297_000}}, None)
        self.assertEqual(values["unpriced"], [])
        self.assertAlmostEqual(values["pnl_pct"], 10.0)
        self.assertAlmostEqual(values["pnl_usd_pct"], -1.0)

    def test_metals_without_prices_are_reported(self):
        self.assertEqual(
            main.unpriced_assets({"silver_grams": 5, "copper_kg": 1, "crypto_btc": 0}, {}, None),
            ["silver", "copper"],
        )

    def test_view_shows_note_for_unpriced_assets(self):
        values = main.calculate_portfolio_values(self.BASE, 25e6, 270_000.0, {}, None)
        text = main.msg.unpriced_assets_note(values["unpriced"])
        self.assertIn("تتر", text)


class TestPortfolioSetup(_DbTestCase):
    async def test_baseline_is_not_saved_without_every_price(self):
        main.add_or_update_user(1, "u", "n")
        context = _context()
        context.user_data["portfolio_usdt"] = 1000.0
        with mock.patch.object(
            main, "fetch_portfolio_market_prices", return_value=(25_000_000, 270_000.0, {}, METALS, False)
        ):
            state = await main._portfolio_finish_setup(context, 1, 1)
        self.assertEqual(state, main.ConversationHandler.END)
        self.assertIsNone(main.get_user_portfolio(1))
        self.assertEqual(context.user_data, {})


class TestCachedPrices(_DbTestCase):
    def test_recent_crawler_row_avoids_scraping(self):
        _insert_price(datetime.now(timezone.utc))
        with mock.patch.object(main, "fetch_and_parse_gold") as scrape:
            result = main.fetch_current_prices()
        scrape.assert_not_called()
        self.assertEqual(result, (25_000_000, 3900.0, 270000.0, False))

    def test_old_row_is_not_recent(self):
        _insert_price(datetime.now(timezone.utc) - timedelta(minutes=30))
        self.assertIsNone(main.recent_market_prices())

    def test_recent_crypto_rows_avoid_a_live_fetch(self):
        for symbol in main.STAGE1_SYMBOLS:
            _execute("INSERT INTO crypto_price_history (symbol, toman_price, source) VALUES (?, 1, 'x')", (symbol,))
        with mock.patch.object(main, "fetch_crypto_prices") as fetch:
            prices, stale = main.fetch_current_crypto_prices()
        fetch.assert_not_called()
        self.assertFalse(stale)
        self.assertEqual(len(prices), 4)

    def test_crypto_gaps_are_filled_from_stored_rows_and_marked_stale(self):
        _execute(
            "INSERT INTO crypto_price_history (timestamp, symbol, toman_price) VALUES (datetime('now','-5 hours'), 'USDT', 270000)"
        )
        _execute(
            "INSERT INTO crypto_price_history (timestamp, symbol, toman_price) VALUES (datetime('now','-30 days'), 'TRX', 80000)"
        )
        live = {"BTC": {"toman": 1}, "ETH": {"toman": 1}}
        with mock.patch.object(main, "fetch_crypto_prices", return_value=live):
            prices, stale = main.fetch_current_crypto_prices()
        self.assertTrue(stale)
        self.assertEqual(prices["USDT"]["toman"], 270000)
        self.assertNotIn("TRX", prices)


class TestPredictionsAndAdvice(_DbTestCase):
    OUTLOOK = {
        "price_now": 1.0, "usd_toman": 1.0, "ounce": 1.0, "fair": 1.0, "bubble_pct": 0.0,
        "bubble_percentile": 50.0, "scenarios": [],
        "ranges": [{"days": 7, "low": 0.9, "high": 1.1, "coverage": 0.8, "checked": 40}],
    }
    def _patches(self, stale=False):
        return (
            mock.patch.object(main, "models_ready", return_value=True),
            mock.patch.object(main, "fetch_current_prices", return_value=(*PRICES[:3], stale)),
            mock.patch.object(main, "analyze_market", return_value=(1, 0, "", "", "HOLD")),
            mock.patch.object(main, "daily_history_tail", return_value=[]),
            mock.patch.object(main, "generate_range_chart", return_value=None),
            mock.patch.object(main, "build_outlook", return_value=dict(self.OUTLOOK)),
        )

    async def test_predict_refuses_when_no_usable_prices(self):
        context = _context()
        with mock.patch.object(
            main, "fetch_current_prices", side_effect=RuntimeError("down")
        ), mock.patch.object(main, "build_outlook") as predict:
            await main.predict_command(_message_update(), context)
        predict.assert_not_called()

    async def test_predict_warns_on_stale_prices(self):
        context = _context()
        p = self._patches(stale=True)
        with p[0], p[1], p[2], p[3], p[4], p[5]:
            await main.predict_command(_message_update(), context)
        self.assertTrue(any(main.msg.STALE_DATA_NOTE_PLAIN in text for text, _ in _sent(context)))

    async def test_advice_text_is_sent_without_markdown_and_once(self):
        main.add_or_update_user(1, "u", "n")
        main.save_user_goal_profile(1, "short", "medium")
        context = _context()
        advice = "متن *نامتوازن _مدل"
        p = self._patches()
        with p[0], p[1], p[2], p[3], p[4], p[5], mock.patch.object(
            main, "get_persian_advice", mock.AsyncMock(return_value=advice)
        ):
            await main.advise_command(_message_update(), context)
        with_advice = [kwargs for text, kwargs in _sent(context) if advice in text]
        self.assertEqual(len(with_advice), 1)
        self.assertNotIn("parse_mode", with_advice[0])


class TestAdminVisibility(_DbTestCase):
    def test_health_line_warns_on_missing_coins(self):
        line = main.crypto_health_line({"BTC": {"toman": 2.0}, "USDT": {"toman": None}})
        self.assertTrue(line.startswith("⚠️"))
        self.assertIn("USDT: missing", line)
        self.assertNotIn("_", line)
        full = {s: {"toman": 1.0, "source": "arz_247"} for s in main.STAGE1_SYMBOLS}
        self.assertTrue(main.crypto_health_line(full).startswith("✅"))
        self.assertNotIn("_", main.crypto_health_line(full))

    async def test_freshness_alert_sent_once_then_recovery_once(self):
        context = _context()
        with mock.patch.object(main, "ADMIN_IDS", [7]):
            with mock.patch.object(main, "data_freshness_problems", return_value={"metals": 3.0}):
                await main.check_data_freshness(context)
                await main.check_data_freshness(context)
            self.assertEqual(context.bot.send_message.await_count, 1)
            with mock.patch.object(main, "data_freshness_problems", return_value={}):
                await main.check_data_freshness(context)
                await main.check_data_freshness(context)
        self.assertEqual(context.bot.send_message.await_count, 2)

    async def test_scheduled_training_survives_a_busy_lock(self):
        with mock.patch.object(main, "train_and_save", side_effect=main.TrainingBusyError):
            await main.scheduled_train_job(_context())


if __name__ == "__main__":
    unittest.main()


class TestMenuButtons(unittest.IsolatedAsyncioTestCase):
    def _styles(self, markup):
        return {b.callback_data: b.style for row in markup.inline_keyboard for b in row}

    def test_back_button_is_red(self):
        self.assertEqual(main.back_row(main.NAV_MAIN)[0].style, main.STYLE_DANGER)

    def test_main_menu_colors_and_admin_row(self):
        with mock.patch.object(main, "ADMIN_IDS", [7]):
            admin = self._styles(main.main_menu_keyboard(7))
            user = self._styles(main.main_menu_keyboard(8))
        self.assertEqual(admin["gold"], main.STYLE_SUCCESS)
        self.assertEqual(admin["predict"], main.STYLE_PRIMARY)
        self.assertEqual(admin["admin_menu"], main.STYLE_DANGER)
        self.assertNotIn("admin_menu", user)

    def test_settings_flags_are_green_only_when_on(self):
        styles = self._styles(main.settings_menu_keyboard(1, main.NOTIF_BUY))
        self.assertEqual(styles["toggle_notif_buy"], main.STYLE_SUCCESS)
        self.assertIsNone(styles["toggle_notif_sell"])
        self.assertEqual(styles["toggle_notif"], main.STYLE_DANGER)

    async def test_non_admin_cannot_open_admin_submenus(self):
        context = mock.Mock()
        context.bot.send_message = mock.AsyncMock()
        user = mock.Mock(id=8)
        with mock.patch.object(main, "ADMIN_IDS", [7]):
            for menu_id in main.ADMIN_NAV_IDS:
                await main.show_menu(context, 8, menu_id, user)
        context.bot.send_message.assert_not_called()


class TestSafeOutput(unittest.TestCase):
    def test_csv_quotes_commas_and_blocks_formulas(self):
        text = main.rows_to_csv(("id", "name"), [(1, "a,b"), (2, "=HYPERLINK(1)"), (3, None)])
        self.assertEqual(text, 'id,name\n1,"a,b"\n2,\'=HYPERLINK(1)\n3,\n')

    def test_negative_numbers_stay_numbers(self):
        self.assertEqual(main.rows_to_csv(("x",), [(-5,)]), "x\n-5\n")

    def test_about_escapes_channel_underscores(self):
        text = main.msg.about_message("nerkhedular", "ecogold_ir", "arz_247")
        self.assertIn(r"@ecogold\_ir", text)
        self.assertIn(r"@arz\_247", text)

    def test_md_escapes_error_text(self):
        self.assertEqual(main.md("no such table: price_history"), r"no such table: price\_history")
