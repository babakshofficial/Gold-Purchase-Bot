"""Fetch and parse crypto prices from Telegram public channel pages."""

import logging
import re
from typing import Any

import requests

from channel_fetch import FetchBudget, post_texts_from_html
from pricing import normalize
from usd_fetch import USD_TOMAN_MAX, USD_TOMAN_MIN

logger = logging.getLogger("gold_bot")

CRYPTO_CHANNEL_USERNAME = "arz_247"
CRYPTO_CHANNEL_URL = f"https://t.me/s/{CRYPTO_CHANNEL_USERNAME}"
GOLD_CHANNEL_URL = "https://t.me/s/ecogold_ir"
CRYPTO_PRICE_FEED_USERNAME = "CryptoPriceFeed"
CRYPTO_PRICE_FEED_URL = f"https://t.me/s/{CRYPTO_PRICE_FEED_USERNAME}"

STAGE1_SYMBOLS = ("BTC", "ETH", "TRX", "USDT")
WALLEX_MARKETS_URL = "https://api.wallex.ir/v1/markets"
# Wide USD ranges that still catch a wrong unit or a wrong Toman rate.
PLAUSIBLE_USD_RANGE = {
    "BTC": (5_000, 2_000_000),
    "ETH": (100, 200_000),
    "TRX": (0.01, 20),
    "USDT": (0.5, 1.5),
}
MARKET_POST_MARKER = "ارز منتخب بازار"
RANDOM_POST_MARKER = "انتخاب تصادفی"
FEED_FALLBACK_SYMBOLS = ("BTC", "ETH")

REQUEST_TIMEOUT = 30
MAX_FETCH_ATTEMPTS = 5
RETRY_BACKOFF_FACTOR = 2
MESSAGES_TO_SCAN = 5


def is_plausible_crypto_price(symbol: str, usd: float | None, toman: float | None) -> bool:
    """Reject prices outside the coin's range or implying an impossible USD/Toman rate."""
    usd_range = PLAUSIBLE_USD_RANGE.get(symbol)
    if usd_range and usd is not None and not usd_range[0] <= usd <= usd_range[1]:
        return False
    if usd and toman is not None and not USD_TOMAN_MIN <= toman / usd <= USD_TOMAN_MAX:
        return False
    if symbol == "USDT" and toman is not None and not USD_TOMAN_MIN <= toman <= USD_TOMAN_MAX:
        return False
    return True


def parse_wallex_markets(payload: dict) -> dict[str, dict[str, Any]]:
    """Toman prices from Wallex's market list; USD comes from each coin's price in USDT."""
    markets = payload["result"]["symbols"]
    usdt_toman = _wallex_last_price(markets, "USDT")
    prices: dict[str, dict[str, Any]] = {}
    for symbol in STAGE1_SYMBOLS:
        toman = _wallex_last_price(markets, symbol)
        if toman is None:
            continue
        prices[symbol] = {
            "usd": toman / usdt_toman if usdt_toman else None,
            "toman": toman,
            "change_24h_pct": (markets[f"{symbol}TMN"].get("stats") or {}).get("24h_ch"),
            "source": "wallex",
        }
    return prices


def _wallex_last_price(markets: dict, symbol: str) -> float | None:
    try:
        price = float(markets[f"{symbol}TMN"]["stats"]["lastPrice"])
    except (KeyError, TypeError, ValueError):
        return None
    return price if price > 0 else None


def fetch_wallex_prices(
    session: requests.Session,
    budget: FetchBudget | None = None,
) -> dict[str, dict[str, Any]]:
    budget = budget or FetchBudget()
    response = session.get(
        WALLEX_MARKETS_URL,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=budget.clip(REQUEST_TIMEOUT, share=0.5),
    )
    response.raise_for_status()
    return parse_wallex_markets(response.json())


def parse_toman_value(raw: str, unit: str | None) -> float:
    """Convert parsed Toman text (with optional million/billion unit) to float."""
    value = float(raw.replace(",", ""))
    if unit == "میلیارد":
        return value * 1_000_000_000
    if unit == "میلیون":
        return value * 1_000_000
    return value


def find_market_post(messages: list[str]) -> str | None:
    """Return the newest post containing the market marker (not random selection)."""
    for text in messages:
        if not text or len(text) < 20:
            continue
        if MARKET_POST_MARKER in text and RANDOM_POST_MARKER not in text:
            return text
    return None


def parse_arz247_coin(text: str, symbol: str) -> dict[str, Any] | None:
    """Parse one coin from an arz_247 market post."""
    text = normalize(text)
    pattern = (
        rf"\({re.escape(symbol)}\)"
        rf".*?"
        rf"💵\s*\$([\d,.]+)"
        rf"\s*\|\s*💰\s*([\d,.]+)"
        rf"\s*(میلیارد|میلیون)?"
        rf"\s*تومان"
    )
    match = re.search(pattern, text, re.DOTALL)
    if not match:
        return None

    usd = float(match.group(1).replace(",", ""))
    toman = parse_toman_value(match.group(2), match.group(3))

    change_pct = None
    line_start = match.start()
    line_end = text.find("\n", match.end())
    if line_end == -1:
        line_end = len(text)
    line = text[line_start:line_end]
    change_match = re.search(r"[🔴🟢]\s*([+-]?[\d.]+)%?", line)
    if change_match:
        change_pct = float(change_match.group(1))

    return {
        "usd": usd,
        "toman": toman,
        "change_24h_pct": change_pct,
        "source": "arz_247",
    }


def parse_ecogold_usdt(text: str) -> float | None:
    """Parse USDT (تتر) Toman price from ecogold_ir post."""
    text = normalize(text)
    match = re.search(r"تتر:\s*([\d,]+)\s*تومان", text)
    if not match:
        return None
    return float(match.group(1).replace(",", ""))


def parse_cryptopricefeed_coin(text: str, symbol: str) -> float | None:
    """Parse USD price like '🟢 #BTC: $79,664.00' from CryptoPriceFeed."""
    text = normalize(text)
    pattern = rf"#\s*{re.escape(symbol)}\s*:\s*\$\s*([\d,.]+)"
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return None
    return float(match.group(1).replace(",", ""))


def find_cryptopricefeed_post(messages: list[str]) -> str | None:
    """Newest post that contains at least one #BTC / #ETH style quote."""
    for text in messages:
        if not text:
            continue
        if re.search(r"#\s*(BTC|ETH)\s*:", text, re.IGNORECASE):
            return text
    return None


def fetch_recent_posts(
    url: str,
    limit: int = MESSAGES_TO_SCAN,
    session: requests.Session | None = None,
    timeout: float = REQUEST_TIMEOUT,
) -> list[str]:
    """Fetch the last N recent message texts, newest first, from a public channel page."""
    headers = {"User-Agent": "Mozilla/5.0"}
    http = session or requests
    r = http.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    msgs = post_texts_from_html(r.text)
    if not msgs:
        raise RuntimeError(f"No recent messages found at {url}")

    return [text for text in reversed(msgs[-limit:]) if text]


def _fetch_with_retries(
    url: str,
    limit: int,
    session: requests.Session,
    budget: FetchBudget | None = None,
) -> list[str]:
    budget = budget or FetchBudget()
    last_error = None
    for attempt in range(MAX_FETCH_ATTEMPTS):
        if budget.exhausted:
            break
        try:
            return fetch_recent_posts(url, limit=limit, session=session, timeout=budget.clip(REQUEST_TIMEOUT))
        except Exception as e:
            last_error = e
            logger.warning(f"Fetch attempt {attempt + 1}/{MAX_FETCH_ATTEMPTS} failed for {url}: {e}")
            if attempt < MAX_FETCH_ATTEMPTS - 1:
                budget.sleep(RETRY_BACKOFF_FACTOR ** attempt)
    raise RuntimeError(f"Failed to fetch {url} within {MAX_FETCH_ATTEMPTS} attempts: {last_error}")


def fetch_arz247_market_prices(
    session: requests.Session | None = None,
    budget: FetchBudget | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch BTC/ETH/TRX/USDT from the latest arz_247 market post."""
    session = session or requests.Session()
    messages = _fetch_with_retries(CRYPTO_CHANNEL_URL, MESSAGES_TO_SCAN, session, budget)
    market_post = find_market_post(messages)
    if not market_post:
        raise RuntimeError(
            f"No post containing '{MARKET_POST_MARKER}' found in last {MESSAGES_TO_SCAN} messages"
        )

    result: dict[str, dict[str, Any]] = {}
    for symbol in STAGE1_SYMBOLS:
        if symbol == "USDT":
            continue
        parsed = parse_arz247_coin(market_post, symbol)
        if parsed:
            result[symbol] = parsed
        else:
            logger.warning(f"{symbol} not found in arz_247 market post")
    return result


def fetch_ecogold_usdt_price(
    session: requests.Session | None = None,
    budget: FetchBudget | None = None,
) -> dict[str, Any]:
    """Fetch USDT Toman price from ecogold_ir (fallback source)."""
    session = session or requests.Session()
    messages = _fetch_with_retries(GOLD_CHANNEL_URL, MESSAGES_TO_SCAN, session, budget)
    for text in messages:
        toman = parse_ecogold_usdt(text)
        if toman is not None:
            return {"toman": toman, "source": "ecogold_ir"}
    raise RuntimeError("USDT (تتر) not found in ecogold_ir posts")


def fetch_cryptopricefeed_btc_eth(
    session: requests.Session | None = None,
    usd_toman: float | None = None,
    budget: FetchBudget | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch BTC/ETH USD prices from @CryptoPriceFeed as fallback."""
    session = session or requests.Session()
    messages = _fetch_with_retries(CRYPTO_PRICE_FEED_URL, MESSAGES_TO_SCAN, session, budget)
    post = find_cryptopricefeed_post(messages)
    if not post:
        # Also accept posts that only mention the channel handle
        for text in messages:
            if "CryptoPriceFeed" in text or "#BTC" in text.upper() or "#ETH" in text.upper():
                post = text
                break
    if not post:
        raise RuntimeError("No BTC/ETH quote found in CryptoPriceFeed posts")

    result: dict[str, dict[str, Any]] = {}
    for symbol in FEED_FALLBACK_SYMBOLS:
        usd = parse_cryptopricefeed_coin(post, symbol)
        if usd is None:
            logger.warning("%s not found in CryptoPriceFeed post", symbol)
            continue
        entry: dict[str, Any] = {
            "usd": usd,
            "toman": None,
            "change_24h_pct": None,
            "source": "CryptoPriceFeed",
        }
        if usd_toman and usd_toman > 0:
            entry["toman"] = usd * usd_toman
        result[symbol] = entry
    if not result:
        raise RuntimeError("CryptoPriceFeed post parsed but BTC/ETH missing")
    return result


def fetch_crypto_prices(usd_toman: float | None = None) -> dict[str, dict[str, Any]]:
    """
    Fetch stage-1 crypto prices, leaving out any that fail the sanity check.
    Primary: Wallex market list for all four.
    Fallback: arz_247 market post for BTC/ETH/TRX when missing from Wallex.
    Fallback: @CryptoPriceFeed for BTC/ETH when missing from arz_247.
    Fallback: ecogold_ir for USDT when missing from arz_247.
    """
    session = requests.Session()
    budget = FetchBudget()
    prices: dict[str, dict[str, Any]] = {}

    try:
        prices.update(_plausible_prices(fetch_wallex_prices(session, budget)))
    except Exception as e:
        logger.warning(f"Failed to fetch Wallex crypto prices: {e}")
    if len(prices) == len(STAGE1_SYMBOLS):
        return prices

    try:
        for symbol, entry in fetch_arz247_market_prices(session, budget).items():
            prices.setdefault(symbol, entry)
    except Exception as e:
        logger.warning(f"Failed to fetch arz_247 crypto prices: {e}")

    missing_feed = [s for s in FEED_FALLBACK_SYMBOLS if s not in prices]
    if missing_feed:
        try:
            feed = fetch_cryptopricefeed_btc_eth(session, usd_toman=usd_toman, budget=budget)
            for symbol in missing_feed:
                if symbol in feed:
                    prices[symbol] = feed[symbol]
                    logger.info(
                        "Using CryptoPriceFeed fallback for %s: $%s",
                        symbol,
                        feed[symbol].get("usd"),
                    )
        except Exception as e:
            logger.warning(f"BTC/ETH fallback from CryptoPriceFeed failed: {e}")

    usdt_from_arz = None
    if "USDT" not in prices:
        try:
            messages = _fetch_with_retries(CRYPTO_CHANNEL_URL, MESSAGES_TO_SCAN, session, budget)
            market_post = find_market_post(messages)
            if market_post:
                usdt_from_arz = parse_arz247_coin(market_post, "USDT")
                if usdt_from_arz:
                    prices["USDT"] = usdt_from_arz
        except Exception:
            pass

    if "USDT" not in prices:
        try:
            eco = fetch_ecogold_usdt_price(session, budget)
            usdt_entry: dict[str, Any] = {
                "toman": eco["toman"],
                "source": eco["source"],
                "usd": None,
                "change_24h_pct": None,
            }
            if usd_toman and usd_toman > 0:
                usdt_entry["usd"] = eco["toman"] / usd_toman
            prices["USDT"] = usdt_entry
        except Exception as e:
            logger.warning(f"USDT fallback from ecogold_ir failed: {e}")

    return _plausible_prices(prices)


def _plausible_prices(prices: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    kept = {}
    for symbol, entry in prices.items():
        if is_plausible_crypto_price(symbol, entry.get("usd"), entry.get("toman")):
            kept[symbol] = entry
        else:
            logger.warning("Skipping implausible %s price: %s", symbol, entry)
    return kept




def delete_implausible_crypto_rows(db_path: str | None = None) -> int:
    """Remove stored prices that fail the sanity check. Returns rows deleted."""
    from db import connection

    with connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, symbol, usd_price, toman_price FROM crypto_price_history"
        ).fetchall()
        bad_ids = [
            (row_id,)
            for row_id, symbol, usd, toman in rows
            if not is_plausible_crypto_price(symbol, usd, toman)
        ]
        conn.executemany("DELETE FROM crypto_price_history WHERE id = ?", bad_ids)
    return len(bad_ids)


def save_crypto_price_history(prices: dict, db_path: str | None = None) -> int:
    """Save a snapshot of crypto prices (one row per symbol). Returns rows inserted."""
    if not prices:
        return 0
    from db import connect

    conn = connect(db_path)
    c = conn.cursor()
    count = 0
    for symbol, data in prices.items():
        c.execute(
            """INSERT INTO crypto_price_history
               (symbol, usd_price, toman_price, change_24h_pct, source)
               VALUES (?, ?, ?, ?, ?)""",
            (
                symbol,
                data.get("usd"),
                data.get("toman"),
                data.get("change_24h_pct"),
                data.get("source"),
            ),
        )
        count += 1
    conn.commit()
    conn.close()
    return count
