#!/usr/bin/env python3
"""Import long daily 18k gold and dollar history into the daily_history table.

Source: https://github.com/montajebii/tgju-asset-history (an unofficial scrape of
tgju.org, prices in rial). Safe to run again; existing days are updated.
"""

from __future__ import annotations

import csv
import io
import statistics
import sys
from datetime import datetime

import requests

from db import connection, init_schema

BASE_URL = "https://raw.githubusercontent.com/montajebii/tgju-asset-history/HEAD/data/"
FILES = {"tala": "gold_price_history.csv", "usd": "dollar_price_history.csv"}
SOURCE = "tgju-asset-history"
RIAL_PER_TOMAN = 10
MIN_DAYS = 1000
# Largest typical gap to our own recorded prices before the import is refused.
MAX_MEDIAN_DIFFERENCE = 0.03


def parse_csv(text: str) -> dict[str, float]:
    """{ISO day: closing price in Toman}, skipping unusable rows."""
    prices: dict[str, float] = {}
    for row in csv.DictReader(io.StringIO(text)):
        try:
            day = datetime.strptime(row["Date"], "%Y/%m/%d").date().isoformat()
            close = float(row["Close"]) / RIAL_PER_TOMAN
        except (KeyError, ValueError):
            continue
        if close > 0:
            prices[day] = close
    return prices


def median_difference(gold: dict[str, float], db_path: str | None = None) -> float | None:
    """Typical gap between the imported gold price and our own closing price."""
    with connection(db_path) as conn:
        rows = conn.execute(
            "SELECT substr(timestamp, 1, 10), tala_price FROM price_history"
            " WHERE tala_price > 0 ORDER BY timestamp"
        ).fetchall()
    ours = dict(rows)
    gaps = [abs(gold[day] / price - 1) for day, price in ours.items() if day in gold]
    return statistics.median(gaps) if gaps else None


def store(gold: dict[str, float], usd: dict[str, float], db_path: str | None = None) -> int:
    """Save the days present in both series. Raises ValueError if the data looks wrong."""
    days = sorted(gold.keys() & usd.keys())
    if len(days) < MIN_DAYS:
        raise ValueError(f"Only {len(days)} usable days; refusing to import")
    gap = median_difference(gold, db_path)
    if gap is not None and gap > MAX_MEDIAN_DIFFERENCE:
        raise ValueError(f"Gold differs from our records by {gap:.1%}; check the units")
    with connection(db_path) as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO daily_history (day, tala_price, usd_price, source)"
            " VALUES (?, ?, ?, ?)",
            [(day, gold[day], usd[day], SOURCE) for day in days],
        )
        conn.commit()
    return len(days)


def main() -> int:
    init_schema()
    series = {}
    for name, filename in FILES.items():
        response = requests.get(BASE_URL + filename, timeout=60)
        response.raise_for_status()
        series[name] = parse_csv(response.text)
    count = store(series["tala"], series["usd"])
    print(f"Imported {count} days, {min(series['tala'])} to {max(series['tala'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
