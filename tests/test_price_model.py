"""Price ranges, bubble position, and the frozen-source guard."""

import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

import db
import import_history
import messages as msg
import price_model
from price_store import market_frozen_hours


def _bars(n=120, seed=1):
    rng = np.random.default_rng(seed)
    tala = 20_000_000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return {
        "days": np.array([str(date(2026, 1, 1) + timedelta(days=i)) for i in range(n)]),
        "tala": tala,
        "usd": np.full(n, 270_000.0),
        "ounce": tala * 41.5 / 270_000.0 * rng.normal(1, 0.005, n),
        "range_pct": np.full(n, 0.01),
    }


def _no_history():
    """Use only the patched bars, never the real database."""
    return mock.patch.object(
        price_model,
        "load_price_series",
        lambda db_path=None, bars=None: {"days": bars["days"], "tala": bars["tala"]},
    )


class TestPriceModel(unittest.TestCase):
    def test_frozen_days_are_dropped(self):
        bars = _bars(5)
        bars["tala"][2], bars["ounce"][2], bars["range_pct"][2] = (
            bars["tala"][1], bars["ounce"][1], 0.0,
        )
        self.assertEqual(len(price_model.drop_frozen_days(bars)["tala"]), 4)

    def test_outlook_ranges_surround_the_price_and_widen(self):
        with mock.patch.object(price_model, "load_daily_bars", return_value=_bars()), _no_history():
            outlook = price_model.build_outlook(26_000_000, 270_000, 4000)
        widths = [r["high"] - r["low"] for r in outlook["ranges"]]
        self.assertEqual([r["days"] for r in outlook["ranges"]], [1, 3, 7])
        self.assertEqual(widths, sorted(widths))
        for r in outlook["ranges"]:
            self.assertTrue(r["low"] < 26_000_000 < r["high"])
        text = msg.outlook_message(outlook)
        self.assertLessEqual(len(text.splitlines()), 8)
        self.assertLess(len(text), 1024 - len(msg.STALE_DATA_NOTE_PLAIN))

    def test_short_history_gives_no_ranges(self):
        with mock.patch.object(price_model, "load_daily_bars", return_value=_bars(10)), _no_history():
            outlook = price_model.build_outlook(26_000_000, 270_000, 4000)
        self.assertEqual(outlook["ranges"], [])
        self.assertIsNone(outlook["bubble_percentile"])
        msg.outlook_message(outlook)


class TestShortMessage(unittest.TestCase):
    OUTLOOK = {
        "price_now": 26_593_000, "bubble_pct": -0.05,
        "odds": [{"days": 1, "up": 0.54}, {"days": 7, "up": 0.58}, {"days": 30, "up": 0.67}],
        "ranges": [{"days": 7, "low": 25_693_080, "high": 29_100_219}],
    }

    def _advice(self, status="HOLD", **changes):
        text = msg.outlook_message({**self.OUTLOOK, **changes}, status)
        self.assertEqual(len(text.splitlines()), 5)
        return text

    def test_cheap_with_upward_history_leans_to_buying(self):
        text = self._advice()
        self.assertIn("خرید پله‌ای", text)
        self.assertIn("۶۷٪", text)
        self.assertNotIn("۵۴٪", text)

    def test_sell_signal_overrides_and_lowers_confidence(self):
        text = self._advice("SELL")
        self.assertNotIn("خرید پله‌ای", text)
        self.assertIn("اطمینان پایین", text)

    def test_coin_flip_odds_say_wait(self):
        self.assertIn("صبر", self._advice(odds=[{"days": 30, "up": 0.52}]))

    def test_single_figure_only_for_a_symmetric_range(self):
        self.assertNotIn("±", self._advice())
        even = [{"days": 7, "low": 25_529_280, "high": 27_656_720}]
        self.assertIn("±۴٫۰٪", self._advice(ranges=even))


class TestHistory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / "t.db")
        db.init_schema(self.path)
        days = [str(date(2020, 1, 1) + timedelta(days=i)) for i in range(1100)]
        self.gold = {day: 1_000_000.0 + i for i, day in enumerate(days)}
        self.usd = {day: 100_000.0 for day in days}

    def test_csv_prices_are_converted_from_rial(self):
        text = "Date,Close\n2026/11/28,265603000\nbad,1\n2026/11/29,0\n"
        self.assertEqual(import_history.parse_csv(text), {"2026-11-28": 26_560_300.0})

    def test_import_is_repeatable_and_drives_the_odds(self):
        for _ in range(2):
            self.assertEqual(import_history.store(self.gold, self.usd, self.path), 1100)
        series = price_model.load_price_series(self.path, bars={})
        self.assertEqual(len(series["tala"]), 1100)
        odds = price_model.rise_odds(series)
        self.assertEqual([o["days"] for o in odds], [1, 7, 30])
        self.assertTrue(all(o["up"] == 1.0 for o in odds))

    def test_wrong_units_are_refused(self):
        with db.connection(self.path) as conn:
            conn.execute(
                "INSERT INTO price_history (timestamp, tala_price) VALUES ('2020-01-02 10:00:00', ?)",
                (self.gold["2020-01-02"],),
            )
            conn.commit()
        tenfold = {day: price * 10 for day, price in self.gold.items()}
        with self.assertRaises(ValueError):
            import_history.store(tenfold, self.usd, self.path)

    def test_own_days_extend_the_history(self):
        import_history.store(self.gold, self.usd, self.path)
        bars = {"days": np.array(["2020-01-01", "2030-01-01"]), "tala": np.array([5.0, 7.0])}
        series = price_model.load_price_series(self.path, bars=bars)
        self.assertEqual(len(series["tala"]), 1101)
        self.assertEqual(series["tala"][-1], 7.0)


class TestFrozenSource(unittest.TestCase):
    def test_hours_count_only_the_unchanged_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "t.db")
            db.init_schema(path)
            with db.connection(path) as conn:
                for age, tala in (("-200 hours", 1), ("-100 hours", 2), ("-1 hours", 2)):
                    conn.execute(
                        "INSERT INTO price_history (timestamp, tala_price, ounce_price, source)"
                        " VALUES (datetime('now', ?), ?, 5, 'crawler')",
                        (age, tala),
                    )
                conn.commit()
            self.assertAlmostEqual(market_frozen_hours(2, 5, db_path=path), 100, delta=1)
            self.assertEqual(market_frozen_hours(3, 5, db_path=path), 0.0)


if __name__ == "__main__":
    unittest.main()
