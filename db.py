"""Single SQLite entry point for the gold bot database."""

from __future__ import annotations

import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import config

logger = logging.getLogger("gold_bot")

CONNECT_TIMEOUT_SEC = 30.0
SCHEMA_VERSION = 1
BACKUPS_TO_KEEP = 7

DEFAULT_BUY_THRESHOLD = 100_000
DEFAULT_WAIT_THRESHOLD = 500_000
DEFAULT_SIGNIFICANT_MOVE_THRESHOLD = 700_000

_TABLES = (
    """CREATE TABLE IF NOT EXISTS daily_history (
        day TEXT PRIMARY KEY,
        tala_price REAL NOT NULL,
        usd_price REAL NOT NULL,
        source TEXT
    )""",
    f"""CREATE TABLE IF NOT EXISTS users (
        user_id INTEGER PRIMARY KEY,
        username TEXT,
        first_name TEXT,
        notifications INTEGER DEFAULT 1,
        buy_threshold INTEGER DEFAULT {DEFAULT_BUY_THRESHOLD},
        wait_threshold INTEGER DEFAULT {DEFAULT_WAIT_THRESHOLD},
        significant_move_threshold INTEGER DEFAULT {DEFAULT_SIGNIFICANT_MOVE_THRESHOLD},
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS price_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        tala_price INTEGER,
        usd_price REAL,
        ounce_price REAL,
        fair_price REAL,
        difference REAL
    )""",
    """CREATE TABLE IF NOT EXISTS metals_price_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        gold_price REAL,
        silver_price REAL,
        copper_price REAL,
        source TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS crypto_price_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        symbol TEXT NOT NULL,
        usd_price REAL,
        toman_price REAL,
        change_24h_pct REAL,
        source TEXT
    )""",
)

# Columns added after the first release, for databases created before them.
_ADDED_COLUMNS = {
    "price_history": (
        ("usd_raw_toman", "REAL"),
        ("ounce_raw_usd", "REAL"),
        ("source", "TEXT DEFAULT 'bot'"),
        ("rsi", "REAL"),
        ("volatility", "REAL"),
        ("trend", "TEXT"),
    ),
    "users": (
        ("notification_flags", "INTEGER DEFAULT 1"),
        ("significant_move_threshold", f"INTEGER DEFAULT {DEFAULT_SIGNIFICANT_MOVE_THRESHOLD}"),
        ("gold_grams", "REAL DEFAULT NULL"),
        ("silver_grams", "REAL DEFAULT 0"),
        ("copper_kg", "REAL DEFAULT 0"),
        ("cash_toman", "INTEGER DEFAULT 0"),
        ("cash_usd", "REAL DEFAULT 0"),
        ("crypto_btc", "REAL DEFAULT 0"),
        ("crypto_eth", "REAL DEFAULT 0"),
        ("crypto_trx", "REAL DEFAULT 0"),
        ("crypto_usdt", "REAL DEFAULT 0"),
        ("baseline_gold_price", "INTEGER DEFAULT NULL"),
        ("baseline_silver_price", "INTEGER DEFAULT NULL"),
        ("baseline_copper_price", "INTEGER DEFAULT NULL"),
        ("baseline_usd_toman", "REAL DEFAULT NULL"),
        ("baseline_total_toman", "INTEGER DEFAULT NULL"),
        ("baseline_total_usd", "REAL DEFAULT NULL"),
        ("portfolio_updated_at", "TIMESTAMP DEFAULT NULL"),
        ("invest_goal", "TEXT DEFAULT NULL"),
        ("risk_profile", "TEXT DEFAULT NULL"),
        ("alert_market_observed", "TEXT"),
        ("alert_market_sent_kind", "TEXT"),
        ("alert_market_sent_at", "TEXT"),
        ("alert_sig_observed", "TEXT"),
        ("alert_sig_sent_side", "TEXT"),
        ("alert_sig_sent_at", "TEXT"),
    ),
}

_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_price_history_ts ON price_history (timestamp)",
    "CREATE INDEX IF NOT EXISTS idx_metals_ts ON metals_price_history (timestamp)",
    "CREATE INDEX IF NOT EXISTS idx_crypto_symbol_ts ON crypto_price_history (symbol, timestamp)",
)


def resolve_db_path(path: str | None = None) -> str:
    """Prefer an explicit path, then TRAIN_DB_PATH, then the project default."""
    return path if path else config.db_path()


def connect(path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(resolve_db_path(path), timeout=CONNECT_TIMEOUT_SEC)
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


@contextmanager
def connection(path: str | None = None):
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _enable_wal(conn: sqlite3.Connection) -> None:
    """Lets the bot read while the crawler writes. It can wait for the next start if busy."""
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.OperationalError as exc:
        logger.warning("Could not enable WAL yet: %s", exc)


def init_schema(path: str | None = None) -> None:
    """Create or upgrade the schema. Safe to call from every process at startup."""
    conn = connect(path)
    try:
        _enable_wal(conn)
        for statement in _TABLES:
            conn.execute(statement)
        for table, columns in _ADDED_COLUMNS.items():
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for name, declaration in columns:
                if name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")
        for statement in _INDEXES:
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()
    finally:
        conn.close()


def backup_database(
    path: str | None = None,
    backup_dir: Path | None = None,
    keep: int = BACKUPS_TO_KEEP,
) -> Path:
    """Write a consistent owner-only copy of the database and prune older copies."""
    backup_dir = backup_dir or config.backups_dir()
    backup_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    target = backup_dir / f"gold_bot-{stamp}.db"
    source = connect(path)
    try:
        # Created empty first so the copy is never readable by anyone else.
        target.touch(mode=0o600)
        destination = sqlite3.connect(target)
        try:
            source.backup(destination)
        finally:
            destination.close()
    finally:
        source.close()
    os.chmod(target, 0o600)
    for old in sorted(backup_dir.glob("gold_bot-*.db"))[:-keep]:
        old.unlink()
    return target
