"""Old price history can be thinned without changing the daily bars the models train on."""

import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from predictor import load_daily_bars
from price_store import count_redundant_price_rows, downsample_old_price_history

BAR_FIELDS = ("days", "tala", "open", "high", "low", "usd", "ounce", "fair", "difference")


class TestDownsample(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "test.db")
        conn = sqlite3.connect(self.db)
        conn.execute(
            """CREATE TABLE price_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TIMESTAMP,
                tala_price INTEGER, usd_price REAL, ounce_price REAL,
                fair_price REAL, difference REAL, source TEXT)"""
        )
        now = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
        rows = []
        for days_ago in (40, 39, 1):
            for tick, price in enumerate((100, 90, 130, 110, 120, 105)):
                stamp = now - timedelta(days=days_ago) + timedelta(minutes=10 * tick)
                rows.append(
                    (
                        stamp.strftime("%Y-%m-%d %H:%M:%S"),
                        price * 100_000,
                        250_000.0 + tick,
                        3_900.0 + tick,
                        24_000_000.0 + tick,
                        1_000.0 + tick,
                    )
                )
        conn.executemany(
            """INSERT INTO price_history
               (timestamp, tala_price, usd_price, ounce_price, fair_price, difference, source)
               VALUES (?, ?, ?, ?, ?, ?, 'crawler')""",
            rows,
        )
        conn.commit()
        conn.close()

    def tearDown(self):
        self.tmp.cleanup()

    def _row_count(self):
        conn = sqlite3.connect(self.db)
        count = conn.execute("SELECT COUNT(*) FROM price_history").fetchone()[0]
        conn.close()
        return count

    def test_count_matches_delete_and_recent_rows_stay(self):
        self.assertEqual(count_redundant_price_rows(30, self.db), 4)
        self.assertEqual(self._row_count(), 18)
        self.assertEqual(downsample_old_price_history(30, self.db), 4)
        self.assertEqual(self._row_count(), 14)

    def test_daily_bars_are_preserved(self):
        before = load_daily_bars(self.db)
        downsample_old_price_history(30, self.db)
        after = load_daily_bars(self.db)
        for field in BAR_FIELDS:
            self.assertEqual(before[field].tolist(), after[field].tolist(), field)

    def test_second_run_deletes_nothing(self):
        downsample_old_price_history(30, self.db)
        self.assertEqual(count_redundant_price_rows(30, self.db), 0)
        self.assertEqual(downsample_old_price_history(30, self.db), 0)


if __name__ == "__main__":
    unittest.main()
