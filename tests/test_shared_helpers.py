"""Config, schema, parsing, indicators, crypto sanity, and training safety (no network)."""

import asyncio
import datetime as dt
import json
import os
import sqlite3
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config
import db
from crypto_fetch import (
    delete_implausible_crypto_rows,
    fetch_crypto_prices,
    is_plausible_crypto_price,
    parse_wallex_markets,
)
from market_indicators import calculate_market_indicators
import messages as msg
from price_outliers import detect_price_outliers
from price_store import data_freshness_problems
from pricing import MESGHAL_GRAMS, parse_amount, parse_whole_amount
import predictor
from update_processing import PerUserUpdateProcessor
from telegram import Chat, Message, Update, User


def _wallex_payload(**prices):
    return {
        "result": {
            "symbols": {
                f"{symbol}TMN": {"stats": {"lastPrice": str(price), "24h_ch": 1.5}}
                for symbol, price in prices.items()
            }
        }
    }


class TestConfig(unittest.TestCase):
    def test_empty_values_count_as_unset(self):
        with mock.patch.dict(os.environ, {"TRAIN_DB_PATH": "", "TRAIN_INTERVAL_HOURS": ""}):
            self.assertEqual(config.db_path(), str(config.PROJECT_ROOT / "gold_bot.db"))
            self.assertEqual(config.train_interval_hours(), config.DEFAULT_TRAIN_INTERVAL_HOURS)

    def test_relative_paths_use_the_project_root(self):
        with mock.patch.dict(os.environ, {"TRAIN_DB_PATH": "x.db"}):
            self.assertEqual(config.db_path(), str(config.PROJECT_ROOT / "x.db"))

    def test_invalid_interval_uses_default(self):
        with mock.patch.dict(os.environ, {"TRAIN_INTERVAL_HOURS": "soon"}):
            self.assertEqual(config.train_interval_hours(), config.DEFAULT_TRAIN_INTERVAL_HOURS)


class _TempDbCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.path = str(self.root / "t.db")


class TestSchema(_TempDbCase):
    def test_fresh_database_gets_everything(self):
        db.init_schema(self.path)
        conn = sqlite3.connect(self.path)
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
        self.assertTrue(
            {"users", "price_history", "metals_price_history", "crypto_price_history",
             "idx_price_history_ts"} <= names
        )
        self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "wal")
        self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], db.SCHEMA_VERSION)
        conn.close()

    def test_old_database_keeps_rows_and_gains_columns(self):
        conn = sqlite3.connect(self.path)
        conn.execute("CREATE TABLE users (user_id INTEGER PRIMARY KEY, username TEXT)")
        conn.execute("INSERT INTO users VALUES (5, 'kept')")
        conn.commit()
        conn.close()
        db.init_schema(self.path)
        db.init_schema(self.path)
        conn = sqlite3.connect(self.path)
        self.assertEqual(conn.execute("SELECT username, crypto_usdt FROM users").fetchone(), ("kept", 0))
        conn.close()

    def test_real_migration_failure_is_not_hidden(self):
        with mock.patch.dict(db._ADDED_COLUMNS, {"users": (("bad", "NOT A VALID (TYPE"),)}):
            with self.assertRaises(sqlite3.OperationalError):
                db.init_schema(self.path)

    def test_backup_is_private_and_pruned(self):
        db.init_schema(self.path)
        backups = self.root / "backups"
        for i in range(3):
            (backups).mkdir(exist_ok=True)
            (backups / f"gold_bot-2000010{i}-000000.db").touch()
        target = db.backup_database(self.path, backups, keep=2)
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
        self.assertEqual(len(list(backups.glob("gold_bot-*.db"))), 2)
        conn = sqlite3.connect(target)
        self.assertEqual(conn.execute("PRAGMA quick_check").fetchone()[0], "ok")
        conn.close()


class TestParsing(unittest.TestCase):
    def test_persian_digits_and_separators(self):
        self.assertEqual(parse_whole_amount("۱٬۰۰۰٬۰۰۰"), 1_000_000)
        self.assertEqual(parse_amount("۲٫۵"), 2.5)
        self.assertEqual(parse_amount("1,250.5"), 1250.5)

    def test_rejects_unusable_numbers(self):
        for text in ("nan", "inf", "-inf", "1e400", "1e30", "abc", ""):
            with self.subTest(text), self.assertRaises(ValueError):
                parse_amount(text)
        with self.assertRaises(ValueError):
            parse_whole_amount("12.5")


class TestIndicators(unittest.TestCase):
    def test_repeated_rows_do_not_pin_rsi_to_an_extreme(self):
        changes = [100, 90, 110, 95, 120, 105, 125, 115, 130, 120, 140, 125, 135, 130, 145, 140]
        with_repeats = [float(v) for v in changes for _ in range(6)]
        self.assertEqual(
            calculate_market_indicators(with_repeats)["rsi"],
            calculate_market_indicators([float(v) for v in changes])["rsi"],
        )
        self.assertGreater(calculate_market_indicators(with_repeats)["rsi"], 30)
        self.assertLess(calculate_market_indicators(with_repeats)["rsi"], 80)

    def test_flat_market_has_no_rsi(self):
        self.assertEqual(calculate_market_indicators([5.0] * 40)["rsi"], "N/A")

    def test_live_point_counts(self):
        rising = [float(i * 1_000) for i in range(16)]
        self.assertNotEqual(
            calculate_market_indicators(rising),
            calculate_market_indicators(rising[:-1] + [-900_000.0]),
        )

    def test_rsi_uses_the_longer_history(self):
        history = [float(v) for v in range(100, 130)]
        result = calculate_market_indicators([1.0, 2.0, 3.0], history)
        self.assertEqual(result["rsi"], 100.0)


class TestCryptoSources(unittest.TestCase):
    PRICES = dict(BTC=21_000_000_000, ETH=620_000_000, TRX=85_000, USDT=272_000)

    def test_wallex_gives_toman_and_usd(self):
        prices = parse_wallex_markets(_wallex_payload(**self.PRICES))
        self.assertEqual(set(prices), {"BTC", "ETH", "TRX", "USDT"})
        self.assertEqual(prices["TRX"]["toman"], 85_000)
        self.assertAlmostEqual(prices["TRX"]["usd"], 85_000 / 272_000)
        self.assertEqual(prices["BTC"]["source"], "wallex")

    def test_wallex_alone_is_enough_and_needs_no_channel(self):
        session = mock.Mock()
        session.get.return_value.json.return_value = _wallex_payload(**self.PRICES)
        with mock.patch("crypto_fetch.requests.Session", return_value=session):
            self.assertEqual(len(fetch_crypto_prices()), 4)
        self.assertEqual(session.get.call_count, 1)

    def test_bad_wallex_price_is_dropped(self):
        session = mock.Mock()
        session.get.return_value.json.return_value = _wallex_payload(**{**self.PRICES, "BTC": 8_000_000})
        session.get.side_effect = [session.get.return_value] + [RuntimeError("down")] * 40
        with mock.patch("crypto_fetch.requests.Session", return_value=session), mock.patch(
            "channel_fetch.time.sleep"
        ):
            self.assertNotIn("BTC", fetch_crypto_prices())

    def test_sanity_rules_catch_the_stored_bad_rows(self):
        self.assertFalse(is_plausible_crypto_price("BTC", 84_136, 8_413_600))
        self.assertFalse(is_plausible_crypto_price("USDT", 2553.03, 272_000))
        self.assertTrue(is_plausible_crypto_price("BTC", 77_925, 21_200_000_000))
        self.assertTrue(is_plausible_crypto_price("USDT", None, 272_000))
        self.assertTrue(is_plausible_crypto_price("BTC", 77_925, None))

    def test_delete_implausible_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "t.db")
            db.init_schema(path)
            conn = sqlite3.connect(path)
            conn.executemany(
                "INSERT INTO crypto_price_history (symbol, usd_price, toman_price) VALUES (?,?,?)",
                [("BTC", 84_136, 8_413_600), ("BTC", 77_925, 21_200_000_000), ("ETH", 2_000, None)],
            )
            conn.commit()
            conn.close()
            self.assertEqual(delete_implausible_crypto_rows(path), 1)
            conn = sqlite3.connect(path)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM crypto_price_history").fetchone()[0], 2)
            conn.close()


class TestOutlierGaps(_TempDbCase):
    def test_jump_after_a_data_gap_is_not_flagged(self):
        db.init_schema(self.path)
        conn = sqlite3.connect(self.path)
        conn.executemany(
            "INSERT INTO price_history (timestamp, tala_price) VALUES (?, ?)",
            [
                ("2026-01-01 10:00:00", 10_000_000),
                ("2026-01-20 10:00:00", 15_000_000),
                ("2026-01-20 10:10:00", 20_000_000),
            ],
        )
        conn.commit()
        conn.close()
        jumps = [o.timestamp for o in detect_price_outliers(self.path) if "tala_jump" in o.reasons]
        self.assertEqual(jumps, ["2026-01-20 10:10:00"])


class TestFreshness(_TempDbCase):
    def test_reports_old_and_missing_sources_only(self):
        db.init_schema(self.path)
        conn = sqlite3.connect(self.path)
        conn.execute("INSERT INTO price_history (timestamp, tala_price) VALUES (datetime('now','-3 hours'), 1)")
        conn.execute("INSERT INTO metals_price_history (gold_price) VALUES (1)")
        conn.execute("INSERT INTO crypto_price_history (symbol, toman_price) VALUES ('BTC', 1)")
        conn.execute("INSERT INTO crypto_price_history (symbol, toman_price) VALUES ('ETH', NULL)")
        conn.commit()
        conn.close()
        problems = data_freshness_problems(("BTC", "ETH"), db_path=self.path)
        self.assertEqual(set(problems), {"gold/usd", "ETH"})
        self.assertAlmostEqual(problems["gold/usd"], 3, delta=0.1)
        self.assertIsNone(problems["ETH"])


class TestTrainingSafety(_TempDbCase):
    def setUp(self):
        super().setUp()
        self.models = self.root / "models"
        self.models.mkdir()

    def test_second_run_is_refused_while_one_is_running(self):
        with predictor._training_lock(self.models):
            with self.assertRaises(predictor.TrainingBusyError):
                predictor.train_and_save(self.path, self.models)

    def test_status_left_by_a_crash_does_not_block_training(self):
        predictor._write_status(self.models, state="running")
        self.assertEqual(predictor.get_training_status(self.models)["state"], "error")

    def test_status_is_running_while_the_lock_is_held(self):
        predictor._write_status(self.models, state="running")
        with predictor._training_lock(self.models):
            self.assertEqual(predictor.get_training_status(self.models)["state"], "running")

    def test_failed_run_keeps_current_models(self):
        current = self.models / "model_1d.pkl"
        current.write_text("current")
        db.init_schema(self.path)
        with self.assertRaises(RuntimeError):
            predictor.train_and_save(self.path, self.models)
        self.assertEqual(current.read_text(), "current")
        self.assertEqual(json.loads((self.models / "training_status.json").read_text())["state"], "error")
        self.assertEqual(list(self.models.glob(".train-*")), [])

    def test_partial_failure_replaces_nothing(self):
        current = self.models / "model_1d.pkl"
        current.write_text("current")
        real = predictor._train_one
        calls = []

        def fail_on_second(X, y):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("no")
            return real(X, y)

        data = {
            "days": [], "tala": None,
        }
        with mock.patch.object(predictor, "load_daily_bars", return_value={"tala": [1]}), mock.patch.object(
            predictor, "_fetch_rows", return_value=[]
        ), mock.patch.object(
            predictor, "build_feature_matrix", return_value=(None, [], {1: None, 7: None, 30: None})
        ), mock.patch.object(
            predictor, "_train_one", side_effect=[({"m": 1}, {}), RuntimeError("no")]
        ):
            with self.assertRaises(RuntimeError):
                predictor.train_and_save(self.path, self.models)
        self.assertEqual(current.read_text(), "current")


class TestMessages(unittest.TestCase):
    def test_usd_pnl_shows_its_own_percentage(self):
        text = msg._format_pnl(-5.0, -2.5, "$")
        self.assertIn("-2.5%", text)
        self.assertIn("نامشخص", msg._format_pnl(None, None))

    def test_mesghal_uses_the_shared_constant(self):
        text = msg.gold_analysis_message(
            "🟢", "t", 25_574_000, 1.0, 1.0, 0.0, 1.0, 1.0, "x", "x", "x", "v"
        )
        self.assertIn(f"{int(25_574_000 * MESGHAL_GRAMS):,}", text)

    def test_plain_crypto_message_has_no_markdown(self):
        self.assertNotIn("**", msg.crypto_prices_message({}, "t", stale=True))

    def test_split_message_stays_under_the_limit_and_keeps_text(self):
        text = "\n".join(["a" * 30] * 10 + ["b" * 250])
        parts = msg.split_message(text, limit=100)
        self.assertTrue(all(len(p) <= 100 for p in parts))
        self.assertEqual("".join(parts).replace("\n", ""), text.replace("\n", ""))


def _update(update_id, user_id):
    return Update(
        update_id,
        message=Message(
            update_id,
            dt.datetime.now(dt.timezone.utc),
            Chat(user_id, "private"),
            from_user=User(user_id, "x", False),
            text="x",
        ),
    )


class TestProcessorFairness(unittest.IsolatedAsyncioTestCase):
    async def test_one_users_queue_cannot_use_up_the_slots(self):
        processor = PerUserUpdateProcessor(4)
        release = asyncio.Event()
        served = asyncio.Event()

        async def slow():
            await release.wait()

        async def fast():
            served.set()

        queued = [
            asyncio.create_task(processor.process_update(_update(i, 1), slow())) for i in range(8)
        ]
        await asyncio.sleep(0.01)
        other = asyncio.create_task(processor.process_update(_update(99, 2), fast()))
        await asyncio.wait_for(served.wait(), timeout=1)
        release.set()
        await asyncio.wait_for(asyncio.gather(*queued, other), timeout=2)


if __name__ == "__main__":
    unittest.main()
