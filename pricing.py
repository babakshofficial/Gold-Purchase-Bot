"""Shared text normalization and the 18k gold fair-price formula."""

from __future__ import annotations

import math

# Troy ounce (31.1035 g) / 0.750 fineness ≈ grams of 18k gold per ounce.
GRAMS_PER_OUNCE_18K = 41.5
MESGHAL_GRAMS = 4.6083
# Far above any real amount, and small enough for an SQLite integer.
MAX_USER_AMOUNT = 1e15


def normalize(text: str) -> str:
    persian = "۰۱۲۳۴۵۶۷۸۹"
    arabic = "٠١٢٣٤٥٦٧٨٩"
    for i in range(10):
        text = text.replace(persian[i], str(i))
        text = text.replace(arabic[i], str(i))
    return text.replace("٬", ",").replace("،", ",")


def parse_amount(text: str) -> float:
    """A number typed by a user, in Persian or Latin digits. Raises ValueError if unusable."""
    cleaned = normalize(text).replace("٫", ".").replace(",", "").strip()
    value = float(cleaned)
    if not math.isfinite(value) or abs(value) > MAX_USER_AMOUNT:
        raise ValueError(f"Unusable amount: {text!r}")
    return value


def parse_whole_amount(text: str) -> int:
    value = parse_amount(text)
    if value != int(value):
        raise ValueError(f"Not a whole number: {text!r}")
    return int(value)


def fair_gold_price(usd_toman: float, ounce_usd: float) -> float:
    """Toman per gram of 18k gold implied by USD/Toman and the ounce price."""
    return float(usd_toman) * float(ounce_usd) / GRAMS_PER_OUNCE_18K
