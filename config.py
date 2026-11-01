"""Paths and settings shared by the bot, the crawler, and the training scripts."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger("gold_bot")

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN_INTERVAL_HOURS = 168.0

load_dotenv(PROJECT_ROOT / ".env")


def _env_text(name: str) -> str:
    """An empty value in .env counts as unset."""
    return os.getenv(name, "").strip()


def _project_path(name: str, default: str) -> Path:
    path = Path(_env_text(name) or default)
    return path if path.is_absolute() else PROJECT_ROOT / path


def db_path() -> str:
    return str(_project_path("TRAIN_DB_PATH", "gold_bot.db"))


def models_dir() -> Path:
    return _project_path("TRAIN_MODELS_DIR", "models")


def backups_dir() -> Path:
    return _project_path("DB_BACKUP_DIR", "backups")


def train_interval_hours() -> float:
    text = _env_text("TRAIN_INTERVAL_HOURS")
    if not text:
        return DEFAULT_TRAIN_INTERVAL_HOURS
    try:
        hours = float(text)
    except ValueError:
        hours = 0.0
    if hours <= 0:
        logger.warning("Ignoring invalid TRAIN_INTERVAL_HOURS=%r", text)
        return DEFAULT_TRAIN_INTERVAL_HOURS
    return hours


def train_on_start() -> bool:
    return (_env_text("TRAIN_ON_START") or "1").lower() in {"1", "true", "yes"}
