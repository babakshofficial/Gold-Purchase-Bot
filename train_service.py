#!/usr/bin/env python3
"""Periodic model training service for gold price predictors.

Runs independently of the bot (same idea as crawler.py).
Default: retrain every 7 days; override with TRAIN_INTERVAL_HOURS.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import config
from db import init_schema, resolve_db_path
from predictor import train_and_save

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_service")

DB_PATH = resolve_db_path()
MODELS_DIR = config.models_dir()
# Default weekly (168 hours). Example daily: TRAIN_INTERVAL_HOURS=24
TRAIN_INTERVAL_HOURS = config.train_interval_hours()
# Run a training pass immediately on startup (1/true/yes)
TRAIN_ON_START = config.train_on_start()


def run_training() -> bool:
    """Train models once. Returns True on success."""
    db = Path(DB_PATH)
    if not db.exists():
        logger.error("Database not found: %s — skipping train cycle", db.resolve())
        return False

    models_dir = Path(MODELS_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting training: db=%s → models=%s", db, models_dir)
    try:
        metrics = train_and_save(db_path=str(db), models_dir=models_dir, triggered_by="train_service")
        for horizon, m in metrics.items():
            if horizon == "_meta":
                continue
            logger.info(
                "Horizon %s | backend=%s | n_test=%s | MAE=%s | no-change MAE=%s | publishable=%s",
                horizon,
                m.get("backend"),
                m.get("n_test"),
                f"{m['mae']:.2f}%" if "mae" in m else "n/a",
                f"{m['baseline_mae']:.2f}%" if "baseline_mae" in m else "n/a",
                m.get("publishable"),
            )
        logger.info("Training cycle finished successfully")
        return True
    except Exception:
        logger.exception("Training cycle failed")
        return False


def main():
    interval_sec = max(60.0, TRAIN_INTERVAL_HOURS * 3600.0)
    logger.info(
        "Train service started | interval=%.1fh (%.0fs) | on_start=%s | db=%s | models=%s",
        TRAIN_INTERVAL_HOURS,
        interval_sec,
        TRAIN_ON_START,
        DB_PATH,
        MODELS_DIR,
    )

    init_schema()
    if TRAIN_ON_START:
        run_training()

    while True:
        logger.info("Sleeping %.1f hours until next training cycle…", TRAIN_INTERVAL_HOURS)
        time.sleep(interval_sec)
        run_training()


if __name__ == "__main__":
    main()
