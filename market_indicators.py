"""RSI, volatility, and trend from price-difference history."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger("gold_bot")

# 14 changes need 15 distinct points.
MIN_POINTS_FOR_RSI = 15
MIN_HISTORY_FOR_TREND = 2
TREND_SLOPE_THRESHOLD = 100
# Sources change about 14 times a day, so 15 distinct points take a few days to build up.
RSI_LOOKBACK_HOURS = 96

TREND_LABELS_FA = {
    "UPWARD": "صعودی ↗️",
    "DOWNWARD": "نزولی ↘️",
    "FLAT": "خنثی ➡️",
}


def trend_label_fa(trend: str) -> str:
    if trend in TREND_LABELS_FA:
        return TREND_LABELS_FA[trend]
    return trend


def _without_repeats(values: list[float]) -> list[float]:
    """Rows repeat the last post between updates; only real changes count for RSI."""
    changes: list[float] = []
    for value in values:
        if not changes or value != changes[-1]:
            changes.append(float(value))
    return changes


def _rsi(values: list[float]) -> str | float:
    points = _without_repeats(values)
    if len(points) < MIN_POINTS_FOR_RSI:
        return "N/A"
    deltas = np.diff(points[-MIN_POINTS_FOR_RSI:])
    gain = float(deltas[deltas > 0].sum())
    loss = float(-deltas[deltas < 0].sum())
    return round(100 * gain / (gain + loss), 2)


def calculate_market_indicators(
    differences: list[float],
    rsi_history: list[float] | None = None,
) -> dict[str, str | float]:
    """
    Compute trend and volatility from chronological differences, ending with the
    current (live) point. RSI uses rsi_history, a longer series ending the same way.
    """
    empty: dict[str, str | float] = {"trend": "N/A", "rsi": "N/A", "volatility": "N/A"}
    if len(differences) < 2:
        logger.debug("market_indicators: need at least 2 points, have %s", len(differences))
        return empty

    y = np.array(differences, dtype=float)
    slope, _ = np.polyfit(np.arange(len(y)), y, 1)
    if slope > TREND_SLOPE_THRESHOLD:
        trend = "UPWARD"
    elif slope < -TREND_SLOPE_THRESHOLD:
        trend = "DOWNWARD"
    else:
        trend = "FLAT"

    return {
        "trend": trend,
        "rsi": _rsi(rsi_history if rsi_history is not None else differences),
        "volatility": round(float(np.std(y)), 2),
    }
