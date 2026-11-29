"""price_history writes shared by the bot and the crawler."""

from __future__ import annotations

import logging

from db import connection

logger = logging.getLogger("gold_bot")

# Skip a second insert of the same prices inside this window.
SNAPSHOT_DEDUPE_SEC = 300

# Rows of complete days older than the cutoff that daily bars can do without:
# the first, last, highest and lowest price of each day are kept.
_REDUNDANT_ROWS_SQL = """
    SELECT id FROM (
        SELECT
            id,
            ROW_NUMBER() OVER (PARTITION BY date(timestamp) ORDER BY timestamp, id) AS first_n,
            ROW_NUMBER() OVER (PARTITION BY date(timestamp) ORDER BY timestamp DESC, id DESC) AS last_n,
            ROW_NUMBER() OVER (PARTITION BY date(timestamp) ORDER BY tala_price DESC, id) AS high_n,
            ROW_NUMBER() OVER (PARTITION BY date(timestamp) ORDER BY tala_price, id) AS low_n
        FROM price_history
        WHERE timestamp < date('now', ?)
          AND tala_price IS NOT NULL AND usd_price IS NOT NULL AND ounce_price IS NOT NULL
    )
    WHERE first_n > 1 AND last_n > 1 AND high_n > 1 AND low_n > 1
"""


def data_freshness_problems(
    crypto_symbols: tuple[str, ...],
    *,
    market_max_age_hours: float = 1,
    crypto_max_age_hours: float = 6,
    db_path: str | None = None,
) -> dict[str, float | None]:
    """Sources whose newest row is too old, as {source: age in hours, or None if never}."""
    sources = [
        ("gold/usd", "SELECT MAX(timestamp) FROM price_history", (), market_max_age_hours),
        ("metals", "SELECT MAX(timestamp) FROM metals_price_history", (), market_max_age_hours),
    ]
    sources += [
        (
            symbol,
            "SELECT MAX(timestamp) FROM crypto_price_history "
            "WHERE symbol = ? AND toman_price IS NOT NULL",
            (symbol,),
            crypto_max_age_hours,
        )
        for symbol in crypto_symbols
    ]
    problems: dict[str, float | None] = {}
    with connection(db_path) as conn:
        for name, sql, params, max_age_hours in sources:
            newest = conn.execute(sql, params).fetchone()[0]
            if newest is None:
                problems[name] = None
                continue
            age_hours = conn.execute(
                "SELECT (julianday('now') - julianday(?)) * 24", (newest,)
            ).fetchone()[0]
            if age_hours > max_age_hours:
                problems[name] = round(age_hours, 1)
    return problems


def market_frozen_hours(tala: float, ounce: float, *, db_path: str | None = None) -> float:
    """How long the stored crawler rows have shown exactly this gold and ounce price."""
    with connection(db_path) as conn:
        row = conn.execute(
            """SELECT (julianday('now') - julianday(MIN(timestamp))) * 24
               FROM price_history
               WHERE source = 'crawler' AND id > COALESCE(
                   (SELECT MAX(id) FROM price_history
                    WHERE source = 'crawler' AND (tala_price != ? OR ounce_price != ?)), 0)""",
            (tala, ounce),
        ).fetchone()
    return float(row[0] or 0.0)


def count_redundant_price_rows(days: int = 30, db_path: str | None = None) -> int:
    """How many rows downsample_old_price_history would delete."""
    with connection(db_path) as conn:
        row = conn.execute(
            f"SELECT COUNT(*) FROM ({_REDUNDANT_ROWS_SQL})",
            (f"-{int(days)} days",),
        ).fetchone()
    return row[0]


def downsample_old_price_history(days: int = 30, db_path: str | None = None) -> int:
    """Thin old days to their open, close, high, and low rows. Returns rows deleted."""
    with connection(db_path) as conn:
        cursor = conn.execute(
            f"DELETE FROM price_history WHERE id IN ({_REDUNDANT_ROWS_SQL})",
            (f"-{int(days)} days",),
        )
        return cursor.rowcount


def save_market_snapshot(
    tala,
    usd,
    ounce,
    fair,
    diff,
    *,
    source: str,
    rsi=None,
    volatility=None,
    trend=None,
    db_path: str | None = None,
) -> bool:
    """Insert one price row. Identical prices inside five minutes stay one row.

    If the existing row has no RSI and this write includes indicators, those
    fields are filled in. Returns True when a new row was inserted.
    """
    window = f"-{int(SNAPSHOT_DEDUPE_SEC)} seconds"
    with connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, rsi FROM price_history
            WHERE tala_price = ? AND usd_price = ? AND ounce_price = ?
              AND timestamp >= datetime('now', ?)
            ORDER BY timestamp DESC
            LIMIT 1
            """,
            (tala, usd, ounce, window),
        )
        existing = cursor.fetchone()
        if existing:
            row_id, existing_rsi = existing
            if rsi is not None and existing_rsi is None:
                cursor.execute(
                    """
                    UPDATE price_history
                    SET fair_price = ?, difference = ?, rsi = ?, volatility = ?, trend = ?, source = ?
                    WHERE id = ?
                    """,
                    (fair, diff, rsi, volatility, trend, source, row_id),
                )
                logger.info("Updated recent price row %s with %s indicators", row_id, source)
            else:
                logger.info("Skipped duplicate %s price snapshot", source)
            return False

        cursor.execute(
            """
            INSERT INTO price_history
                (tala_price, usd_price, ounce_price, fair_price, difference,
                 rsi, volatility, trend, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (tala, usd, ounce, fair, diff, rsi, volatility, trend, source),
        )
        return True
