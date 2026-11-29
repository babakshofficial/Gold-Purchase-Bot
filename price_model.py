"""User-facing gold price model: fair value, bubble position and likely price ranges.

It does not forecast direction: nothing tested on this history beat "the price stays
where it is". It describes how far the price has typically moved, and checks how
often those ranges turned out right.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from db import connection
from predictor import _day_numbers, load_daily_bars
from pricing import fair_gold_price

RANGE_HORIZONS = (1, 3, 7)
# Days a target may fall after its horizon when that date has no prices.
TOLERANCE_DAYS = {1: 1, 3: 1, 7: 2, 30: 3}
RANGE_LEVEL = 0.80
# Slightly wider than the target: an exact 80% band held only about 77% since 2013.
BAND_LEVEL = 0.83
MIN_PAST_MOVES = 30
# Ranges follow recent volatility; older moves only feed the long-run odds.
RANGE_LOOKBACK_MOVES = 120
ODDS_HORIZONS = (1, 7, 30)
# Weekly check: ranges that hold this much more or less often than intended are reported.
COVERAGE_LIMITS = (0.70, 0.92)
# Shadow model, never shown to users: the gap to the usual bubble partly closes.
SHADOW_HORIZON = 7
SHADOW_BUBBLE_WINDOW = 60
SHADOW_PULL = 0.5


def drop_frozen_days(bars: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Remove days that only repeat the previous day's gold and ounce prices."""
    if not bars:
        return bars
    tala, ounce = bars["tala"], bars["ounce"]
    frozen = np.zeros(len(tala), dtype=bool)
    frozen[1:] = (
        (tala[1:] == tala[:-1])
        & (ounce[1:] == ounce[:-1])
        & (bars["range_pct"][1:] == 0)
    )
    return {name: values[~frozen] for name, values in bars.items()}


def _target_rows(numbers: np.ndarray, horizon: int) -> np.ndarray:
    wanted = numbers + horizon
    rows = np.searchsorted(numbers, wanted)
    found = rows < len(numbers)
    found[found] = numbers[rows[found]] - wanted[found] <= TOLERANCE_DAYS[horizon]
    return np.where(found, rows, -1)


def load_price_series(db_path: str | None = None, bars: dict | None = None) -> dict:
    """Daily gold closes: imported history, then our own days after it ends."""
    with connection(db_path) as conn:
        rows = conn.execute("SELECT day, tala_price FROM daily_history ORDER BY day").fetchall()
    if bars is None:
        bars = drop_frozen_days(load_daily_bars(db_path))
    if bars:
        last = rows[-1][0] if rows else ""
        rows += [(str(d), float(t)) for d, t in zip(bars["days"], bars["tala"]) if str(d) > last]
    if not rows:
        return {}
    return {
        "days": np.array([day for day, _ in rows]),
        "tala": np.array([price for _, price in rows], dtype=float),
    }


def rise_odds(series: dict) -> list[dict]:
    """Share of past periods that ended higher. A long-run tendency, not a forecast."""
    odds = []
    for horizon in ODDS_HORIZONS:
        moves = _moves(series, horizon)[3]
        moved = moves[moves != 0]
        if len(moved) >= MIN_PAST_MOVES:
            odds.append({"days": horizon, "up": float(np.mean(moved > 0)), "checked": len(moved)})
    return odds


def _bounds(moves: np.ndarray) -> tuple[float, float]:
    """Log-return bounds holding the middle BAND_LEVEL of past moves."""
    tail = (1 - BAND_LEVEL) / 2
    low, high = np.quantile(moves, [tail, 1 - tail])
    return float(low), float(high)


def _moves(bars: dict, horizon: int):
    numbers = _day_numbers(bars["days"], len(bars["tala"]))
    ends = _target_rows(numbers, horizon)
    rows = np.where(ends >= 0)[0]
    moves = np.log(bars["tala"][ends[rows]] / bars["tala"][rows])
    return numbers, rows, ends[rows], moves


def range_coverage(bars: dict, horizon: int) -> tuple[float | None, int]:
    """How often past ranges held, each built only from moves already finished."""
    numbers, rows, ends, moves = _moves(bars, horizon)
    # Rows are in date order, so the moves finished by any day form a prefix.
    finished = np.searchsorted(numbers[ends], numbers[rows], side="right")
    hits = []
    for count, move in zip(finished, moves):
        if count < MIN_PAST_MOVES:
            continue
        low, high = _bounds(moves[max(0, count - RANGE_LOOKBACK_MOVES) : count])
        hits.append(low <= move <= high)
    return (float(np.mean(hits)) if hits else None), len(hits)


def _bubbles(bars: dict) -> np.ndarray:
    fair = np.array(
        [fair_gold_price(u, o) for u, o in zip(bars["usd"], bars["ounce"])]
    )
    return np.log(bars["tala"] / fair)


def shadow_score(bars: dict) -> dict[str, float] | None:
    """Error of the bubble pull-back model and of "no change", in percent."""
    numbers, rows, ends, moves = _moves(bars, SHADOW_HORIZON)
    bubble = _bubbles(bars)
    pred, actual = [], []
    for row, move in zip(rows, moves):
        if row < SHADOW_BUBBLE_WINDOW:
            continue
        usual = np.median(bubble[row + 1 - SHADOW_BUBBLE_WINDOW : row + 1])
        pred.append(-SHADOW_PULL * (bubble[row] - usual))
        actual.append(move)
    if len(actual) < MIN_PAST_MOVES:
        return None
    pred, actual = np.array(pred), np.array(actual)
    return {
        "mae": float(np.mean(np.abs(pred - actual)) * 100),
        "baseline_mae": float(np.mean(np.abs(actual)) * 100),
        "n": float(len(actual)),
    }


def build_outlook(
    tala: float, usd: float, ounce: float, db_path: str | None = None
) -> dict[str, Any]:
    """Everything the forecast and advice screens show, for the given live prices."""
    fair = fair_gold_price(usd, ounce)
    bubble = float(np.log(tala / fair))
    outlook: dict[str, Any] = {
        "price_now": float(tala),
        "usd_toman": float(usd),
        "ounce": float(ounce),
        "fair": fair,
        "bubble_pct": (tala / fair - 1) * 100,
        "bubble_percentile": None,
        "ranges": [],
        "odds": [],
        "history_years": 0,
        # Fair price after a move in one input: arithmetic, not a forecast.
        # The dollar and the ounce multiply, so the same move in either gives the same price.
        "scenarios": [
            {"change_pct": pct, "fair": fair * (1 + pct / 100)} for pct in (5, -5)
        ],
    }
    bars = drop_frozen_days(load_daily_bars(db_path))
    if bars:
        past_bubbles = _bubbles(bars)
        if len(past_bubbles) >= MIN_PAST_MOVES:
            outlook["bubble_percentile"] = float(np.mean(past_bubbles < bubble) * 100)
    series = load_price_series(db_path, bars)
    if not series:
        return outlook
    outlook["odds"] = rise_odds(series)
    first, last = _day_numbers(series["days"][[0, -1]], 2)
    outlook["history_years"] = int((last - first) / 365.25)
    for horizon in RANGE_HORIZONS:
        moves = _moves(series, horizon)[3]
        if len(moves) < MIN_PAST_MOVES:
            continue
        low, high = _bounds(moves[-RANGE_LOOKBACK_MOVES:])
        coverage, checked = range_coverage(series, horizon)
        outlook["ranges"].append(
            {
                "days": horizon,
                "low": float(tala * np.exp(low)),
                "high": float(tala * np.exp(high)),
                "coverage": coverage,
                "checked": checked,
            }
        )
    return outlook


def health_report(db_path: str | None = None) -> dict[str, Any]:
    """Weekly self-check: how often ranges held, and how the shadow model is doing."""
    bars = drop_frozen_days(load_daily_bars(db_path))
    series = load_price_series(db_path, bars)
    if not series:
        return {"coverage": {}, "drifted": [], "shadow": None}
    coverage = {h: range_coverage(series, h) for h in RANGE_HORIZONS}
    low, high = COVERAGE_LIMITS
    return {
        "coverage": coverage,
        "drifted": [
            h
            for h, (rate, checked) in coverage.items()
            if checked >= MIN_PAST_MOVES and not low <= rate <= high
        ],
        "shadow": shadow_score(bars) if bars else None,
    }
