import os
import csv
import io
import pytz
import logging
import asyncio
import datetime
from datetime import datetime, timedelta, time, timezone
import telegram.error
from telegram.helpers import escape_markdown
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
    MessageHandler,
    CallbackQueryHandler,
    TypeHandler,
    filters
)
from telegram.request import HTTPXRequest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plotting import (
    setup_matplotlib_persian,
    fa,
    LBL_TIME,
    LBL_PRICE_TOMAN,
    LBL_PRICE_USD,
    LBL_PRICE_DIFF,
    LBL_DATE,
    LBL_USER_COUNT,
    LBL_MARKET_PRICE,
    LBL_FAIR_PRICE,
    LBL_USD_TOMAN,
    LBL_OUNCE_USD,
    LBL_BUY_THRESHOLD,
    LBL_SELL_THRESHOLD,
    LBL_PRICE_HISTORY,
    LBL_PRICE_DIFF_HISTORY,
    LBL_GOLD_COMPARISON,
    LBL_GOLD_COMPARISON_24H,
    LBL_USD_CHART,
    LBL_OUNCE_CHART,
    LBL_USER_GROWTH,
    LBL_PRICE_DIFF_TREND,
    LBL_DAYS_AGO,
    CRYPTO_SYMBOL_LABELS,
    LBL_CRYPTO_TOMAN,
    fa_period_title,
    persian_legend,
    set_persian_title,
    set_persian_xlabel,
    set_persian_ylabel,
    finalize_chart,
    apply_rtl_xaxis,
    generate_range_chart,
)
setup_matplotlib_persian()
from dataclasses import replace
from io import BytesIO
import numpy as np 
import messages as msg
from channel_fetch import MAX_POST_AGE_SEC
from crypto_fetch import (
    CRYPTO_CHANNEL_USERNAME,
    STAGE1_SYMBOLS,
    fetch_crypto_prices,
)
import config
from db import (
    DEFAULT_BUY_THRESHOLD,
    DEFAULT_SIGNIFICANT_MOVE_THRESHOLD,
    DEFAULT_WAIT_THRESHOLD,
    backup_database,
    init_schema,
    resolve_db_path,
)
from db import connect as db_connect
from db import connection as db_session
from gold_fetch import (
    GOLD_CHANNEL_URL,
    GOLD_CHANNEL_USERNAME,
    fetch_and_parse_gold,
)
from usd_fetch import (
    USD_CHANNEL_PRIMARY,
    fetch_usd_toman,
    is_plausible_market_prices,
    is_plausible_usd_toman,
    last_plausible_usd_from_db,
)
from metals_fetch import (
    MetalsPrices,
    fetch_metals_prices,
    last_metals_from_db,
)
from predictor import (
    predict_future,
    models_ready,
    backtest_summary,
    daily_history_tail,
    model_artifact_info,
    get_training_history,
    get_training_status,
    train_and_save,
    clear_models,
    TrainingBusyError,
)
from price_model import build_outlook, health_report
from goal_engine import compute_signal, required_horizons, GOAL_LABELS_FA, RISK_LABELS_FA, GOALS, RISKS
from advisor import get_persian_advice
from changelog import (
    build_change_context,
    draft_changelog_text,
    get_changelog_watermark,
    get_head_sha,
    has_pending_changes,
    load_state,
    looks_mostly_english,
    mark_broadcast,
    mark_prompted,
    mark_skipped,
)
from pricing import fair_gold_price, parse_amount, parse_whole_amount
from alert_policy import (
    ALERT_COOLDOWN,
    market_transition,
    significant_side,
    significant_transition,
)
from price_store import (
    count_redundant_price_rows,
    data_freshness_problems,
    downsample_old_price_history,
    save_market_snapshot,
)
from logging_config import setup_logging
from time_utils import tehran_day_window, to_db_timestamp
from update_processing import PerUserUpdateProcessor
from signals import analyze_market, determine_verdict
from market_indicators import RSI_LOOKBACK_HOURS, calculate_market_indicators, trend_label_fa
from price_outliers import delete_price_outliers, detect_price_outliers, format_outlier_summary

# ================= LOGGING =================
setup_logging()
logger = logging.getLogger("gold_bot")

# ================= CONFIG ==================
BOT_TOKEN = os.getenv('BOT_TOKEN')
USD_CHANNEL_USERNAME = USD_CHANNEL_PRIMARY
PRIVATE_CHANNEL_ID = os.getenv('PRIVATE_CHANNEL_ID')
ADMIN_IDS = [int(x) for x in os.getenv('ADMIN_IDS', '').split(',') if x]
REQUEST_CONNECT_TIMEOUT = 10 
REQUEST_READ_TIMEOUT = 60 
MAX_FETCH_ATTEMPTS = 5  
RETRY_BACKOFF_FACTOR = 2 
# Stored market prices older than this are not shown as current.
DB_PRICE_FALLBACK_MAX_AGE_HOURS = 24
# Alerts need newer posts than display does: ecogold_ir is quiet for up to ~12h overnight.
ALERT_MAX_POST_AGE_SEC = 14 * 3600
MAX_CONCURRENT_UPDATES = 16
PRICE_DOWNSAMPLE_AFTER_DAYS = 30
# Crawler rows this recent are as good as a new scrape.
RECENT_ROW_MAX_AGE_MIN = 15
# Stored crypto prices older than this count as unavailable.
CRYPTO_DB_FALLBACK_MAX_AGE_HOURS = 48
# Forecasts have not beaten a coin flip, so alerts follow the fair-price thresholds.
ML_ALERTS_ENABLED = False
CONVERSATION_TIMEOUT_SEC = 15 * 60
MONITOR_INTERVAL_SEC = 30 * 60
FRESHNESS_CHECK_INTERVAL_SEC = 30 * 60
ASK_AMOUNT = 1
ASK_BROADCAST = 2
ASK_DB_ACTION = 3
ASK_EXPORT_DAYS = 4
ASK_THRESHOLD_TYPE = 5
ASK_THRESHOLD_VALUE = 6
ASK_THRESHOLD_TYPE_SIGNIFICANT_MOVE = 7
TREND_HOURS = 6 
NOTIF_BUY = 1
NOTIF_SELL = 2
NOTIF_SIGNIFICANT_MOVE = 4
NOTIF_SUMMARY = 8
NOTIF_PORTFOLIO = 16
DEFAULT_NOTIFICATION_FLAGS = NOTIF_BUY
ASK_CHART_TIMEFRAME = 20
ASK_PORTFOLIO_GOLD = 8
ASK_PORTFOLIO_TOMAN = 9
ASK_PORTFOLIO_USD = 10
ASK_PORTFOLIO_BTC = 11
ASK_PORTFOLIO_ETH = 12
ASK_PORTFOLIO_TRX = 13
ASK_PORTFOLIO_USDT = 14
ASK_PORTFOLIO_SILVER = 18
ASK_PORTFOLIO_COPPER = 19
ASK_SETGOAL_GOAL = 15
ASK_SETGOAL_RISK = 16
ASK_CHANGELOG_EDIT = 17
ASK_BROADCAST_CONFIRM = 21

PORTFOLIO_CRYPTO_KEYS = {
    "BTC": "portfolio_btc",
    "ETH": "portfolio_eth",
    "TRX": "portfolio_trx",
    "USDT": "portfolio_usdt",
}

PORTFOLIO_SETUP_STEPS = (
    {
        "step_id": "gold",
        "data_key": "portfolio_gold",
        "portfolio_key": "gold_grams",
        "state": ASK_PORTFOLIO_GOLD,
        "prompt": msg.portfolio_prompt_gold,
        "parser": parse_amount,
    },
    {
        "step_id": "silver",
        "data_key": "portfolio_silver",
        "portfolio_key": "silver_grams",
        "state": ASK_PORTFOLIO_SILVER,
        "prompt": msg.portfolio_prompt_silver,
        "parser": parse_amount,
    },
    {
        "step_id": "copper",
        "data_key": "portfolio_copper",
        "portfolio_key": "copper_kg",
        "state": ASK_PORTFOLIO_COPPER,
        "prompt": msg.portfolio_prompt_copper,
        "parser": parse_amount,
    },
    {
        "step_id": "toman",
        "data_key": "portfolio_toman",
        "portfolio_key": "cash_toman",
        "state": ASK_PORTFOLIO_TOMAN,
        "prompt": msg.portfolio_prompt_toman,
        "parser": parse_whole_amount,
    },
    {
        "step_id": "usd",
        "data_key": "portfolio_usd",
        "portfolio_key": "cash_usd",
        "state": ASK_PORTFOLIO_USD,
        "prompt": msg.portfolio_prompt_usd,
        "parser": parse_amount,
    },
    {
        "step_id": "btc",
        "data_key": "portfolio_btc",
        "portfolio_key": "crypto_btc",
        "state": ASK_PORTFOLIO_BTC,
        "prompt": msg.portfolio_prompt_btc,
        "parser": parse_amount,
    },
    {
        "step_id": "eth",
        "data_key": "portfolio_eth",
        "portfolio_key": "crypto_eth",
        "state": ASK_PORTFOLIO_ETH,
        "prompt": msg.portfolio_prompt_eth,
        "parser": parse_amount,
    },
    {
        "step_id": "trx",
        "data_key": "portfolio_trx",
        "portfolio_key": "crypto_trx",
        "state": ASK_PORTFOLIO_TRX,
        "prompt": msg.portfolio_prompt_trx,
        "parser": parse_amount,
    },
    {
        "step_id": "usdt",
        "data_key": "portfolio_usdt",
        "portfolio_key": "crypto_usdt",
        "state": ASK_PORTFOLIO_USDT,
        "prompt": msg.portfolio_prompt_usdt,
        "parser": parse_amount,
    },
)

PORTFOLIO_STEP_BY_ID = {step["step_id"]: step for step in PORTFOLIO_SETUP_STEPS}
STORE_PREV_MENU = 'previous_menu'
TEHRAN_TZ = pytz.timezone('Asia/Tehran')

# Navigation menu IDs
NAV_MAIN = "main_menu"
NAV_SETTINGS = "settings"
NAV_HISTORY = "history_menu"
NAV_PORTFOLIO = "portfolio"
NAV_CHARTS = "charts_menu"
NAV_CRYPTO = "crypto_menu"
NAV_THRESHOLDS = "set_thresholds"
NAV_ADMIN = "admin_menu"
NAV_ADMIN_CHARTS = "admin_charts"
NAV_ADMIN_DB = "admin_db"
NAV_ADMIN_EXPORT = "admin_export"
NAV_ADMIN_BROADCAST = "admin_broadcast_menu"
NAV_ADMIN_ML = "admin_ml"
ADMIN_NAV_IDS = frozenset({
    NAV_ADMIN, NAV_ADMIN_CHARTS, NAV_ADMIN_DB, NAV_ADMIN_EXPORT, NAV_ADMIN_BROADCAST, NAV_ADMIN_ML,
})
# ================= DATABASE =================
def add_or_update_user(user_id, username, first_name):
    with db_session() as conn:
        c = conn.cursor()
        c.execute('SELECT user_id FROM users WHERE user_id = ?', (user_id,))
        if c.fetchone():
            c.execute('''UPDATE users SET username = ?, first_name = ? WHERE user_id = ?''',
                      (username, first_name, user_id))
        else:
            c.execute('''INSERT INTO users (user_id, username, first_name, notifications, notification_flags, buy_threshold, wait_threshold, significant_move_threshold)
                         VALUES (?, ?, ?, 1, ?, ?, ?, ?)''',
                      (user_id, username, first_name, DEFAULT_NOTIFICATION_FLAGS, DEFAULT_BUY_THRESHOLD, DEFAULT_WAIT_THRESHOLD, DEFAULT_SIGNIFICANT_MOVE_THRESHOLD))

def get_user_settings(user_id):
    with db_session() as conn:
        c = conn.cursor()
        c.execute(
            'SELECT notifications, notification_flags, buy_threshold, wait_threshold, '
            'significant_move_threshold, invest_goal, risk_profile FROM users WHERE user_id = ?',
            (user_id,),
        )
        result = c.fetchone()
    if result:
        return {
            'notifications': result[0],
            'notification_flags': result[1],
            'buy_threshold': result[2],
            'wait_threshold': result[3],
            'significant_move_threshold': result[4],
            'invest_goal': result[5],
            'risk_profile': result[6],
        }
    return {
        'notifications': 1,
        'notification_flags': DEFAULT_NOTIFICATION_FLAGS,
        'buy_threshold': DEFAULT_BUY_THRESHOLD,
        'wait_threshold': DEFAULT_WAIT_THRESHOLD,
        'significant_move_threshold': DEFAULT_SIGNIFICANT_MOVE_THRESHOLD,
        'invest_goal': None,
        'risk_profile': None,
    }


def save_user_goal_profile(user_id, invest_goal: str, risk_profile: str):
    with db_session() as conn:
        c = conn.cursor()
        c.execute(
            'UPDATE users SET invest_goal = ?, risk_profile = ? WHERE user_id = ?',
            (invest_goal, risk_profile, user_id),
        )
        conn.commit()


def get_users_goal_map():
    with db_session() as conn:
        c = conn.cursor()
        c.execute('SELECT user_id, invest_goal, risk_profile FROM users')
        out = {row[0]: (row[1], row[2]) for row in c.fetchall()}
    return out


def get_user_portfolio(user_id):
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT gold_grams, silver_grams, copper_kg, cash_toman, cash_usd,
                            crypto_btc, crypto_eth, crypto_trx, crypto_usdt,
                            baseline_gold_price, baseline_silver_price, baseline_copper_price,
                            baseline_usd_toman, baseline_total_toman, baseline_total_usd,
                            portfolio_updated_at
                     FROM users WHERE user_id = ?''', (user_id,))
        result = c.fetchone()
    if not result or result[15] is None:
        return None
    return {
        'gold_grams': result[0] or 0.0,
        'silver_grams': result[1] or 0.0,
        'copper_kg': result[2] or 0.0,
        'cash_toman': result[3] or 0,
        'cash_usd': result[4] or 0.0,
        'crypto_btc': result[5] or 0.0,
        'crypto_eth': result[6] or 0.0,
        'crypto_trx': result[7] or 0.0,
        'crypto_usdt': result[8] or 0.0,
        'baseline_gold_price': result[9],
        'baseline_silver_price': result[10],
        'baseline_copper_price': result[11],
        'baseline_usd_toman': result[12],
        'baseline_total_toman': result[13],
        'baseline_total_usd': result[14],
        'portfolio_updated_at': result[15],
    }

def user_has_portfolio(user_id):
    portfolio = get_user_portfolio(user_id)
    if not portfolio:
        return False
    return (
        (portfolio['gold_grams'] or 0) > 0
        or (portfolio['silver_grams'] or 0) > 0
        or (portfolio['copper_kg'] or 0) > 0
        or (portfolio['cash_toman'] or 0) > 0
        or (portfolio['cash_usd'] or 0) > 0
        or (portfolio['crypto_btc'] or 0) > 0
        or (portfolio['crypto_eth'] or 0) > 0
        or (portfolio['crypto_trx'] or 0) > 0
        or (portfolio['crypto_usdt'] or 0) > 0
    )

def save_user_portfolio(
    user_id,
    gold_grams,
    silver_grams,
    copper_kg,
    cash_toman,
    cash_usd,
    crypto_btc,
    crypto_eth,
    crypto_trx,
    crypto_usdt,
    tala_price,
    usd_toman,
    crypto_prices,
    metals: MetalsPrices | None,
):
    portfolio = {
        'gold_grams': gold_grams,
        'silver_grams': silver_grams,
        'copper_kg': copper_kg,
        'cash_toman': cash_toman,
        'cash_usd': cash_usd,
        'crypto_btc': crypto_btc,
        'crypto_eth': crypto_eth,
        'crypto_trx': crypto_trx,
        'crypto_usdt': crypto_usdt,
    }
    total_toman, total_usd = _portfolio_totals(
        portfolio, tala_price, usd_toman, crypto_prices, metals
    )
    silver_baseline = int(metals.silver_per_gram) if metals else None
    copper_baseline = int(metals.copper_per_kg) if metals else None
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''UPDATE users SET
                     gold_grams = ?, silver_grams = ?, copper_kg = ?,
                     cash_toman = ?, cash_usd = ?,
                     crypto_btc = ?, crypto_eth = ?, crypto_trx = ?, crypto_usdt = ?,
                     baseline_gold_price = ?, baseline_silver_price = ?, baseline_copper_price = ?,
                     baseline_usd_toman = ?,
                     baseline_total_toman = ?, baseline_total_usd = ?,
                     portfolio_updated_at = CURRENT_TIMESTAMP
                     WHERE user_id = ?''',
                  (gold_grams, silver_grams, copper_kg, cash_toman, cash_usd,
                   crypto_btc, crypto_eth, crypto_trx, crypto_usdt,
                   tala_price, silver_baseline, copper_baseline, usd_toman,
                   int(total_toman), total_usd, user_id))
        conn.commit()
    return int(total_toman), total_usd

def get_users_with_portfolio_notifications():
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT user_id, gold_grams, silver_grams, copper_kg, cash_toman, cash_usd,
                            crypto_btc, crypto_eth, crypto_trx, crypto_usdt,
                            baseline_total_toman, baseline_total_usd, notification_flags
                     FROM users
                     WHERE notifications = 1
                     AND portfolio_updated_at IS NOT NULL
                     AND (gold_grams > 0 OR silver_grams > 0 OR copper_kg > 0
                          OR cash_toman > 0 OR cash_usd > 0
                          OR crypto_btc > 0 OR crypto_eth > 0 OR crypto_trx > 0 OR crypto_usdt > 0)''')
        results = c.fetchall()
    return results

def recent_market_prices():
    """(tala, ounce, usd) from a crawler row saved in the last few minutes, if any."""
    conn = db_connect()
    try:
        row = conn.execute(
            """SELECT tala_price, ounce_price, usd_price FROM price_history
               WHERE source = 'crawler' AND timestamp >= datetime('now', ?)
               ORDER BY timestamp DESC LIMIT 1""",
            (f"-{RECENT_ROW_MAX_AGE_MIN} minutes",),
        ).fetchone()
    finally:
        conn.close()
    if row and is_plausible_market_prices(row[0], row[2], row[1]):
        return row
    return None


def recent_metals_prices() -> MetalsPrices | None:
    recent = last_metals_from_db(max_age_hours=RECENT_ROW_MAX_AGE_MIN / 60)
    return replace(recent, stale=False) if recent else None


def fetch_current_prices():
    """Latest prices: a recent crawler row, a live scrape, or a stored row marked stale."""
    recent = recent_market_prices()
    if recent:
        return (*recent, False)
    try:
        tala, ounce = fetch_and_parse_gold()
        usd_toman, usd_stale = fetch_usd_with_freshness()
        if is_plausible_market_prices(tala, usd_toman, ounce):
            return tala, ounce, usd_toman, usd_stale
        logger.warning(
            "Live prices failed sanity check: tala=%s usd=%s ounce=%s",
            tala,
            usd_toman,
            ounce,
        )
    except Exception:
        logger.exception("Live price fetch failed")

    with db_session() as conn:
        c = conn.cursor()
        c.execute(
            """SELECT tala_price, ounce_price, usd_price FROM price_history
               WHERE tala_price IS NOT NULL AND usd_price IS NOT NULL AND ounce_price IS NOT NULL
                 AND timestamp >= datetime('now', ?)
               ORDER BY timestamp DESC LIMIT 40""",
            (f"-{DB_PRICE_FALLBACK_MAX_AGE_HOURS} hours",),
        )
        for tala, ounce, usd in c.fetchall():
            if is_plausible_market_prices(tala, usd, ounce):
                return tala, ounce, usd, True
    raise RuntimeError("No plausible price data available")

def _crypto_holdings_value(portfolio, crypto_prices):
    total = 0.0
    for symbol in STAGE1_SYMBOLS:
        amount = portfolio.get(f"crypto_{symbol.lower()}") or 0
        price_toman = (crypto_prices.get(symbol) or {}).get("toman") or 0
        total += amount * price_toman
    return total


def _portfolio_totals(portfolio, tala_price, usd_toman, crypto_prices, metals=None):
    gold_value = (portfolio.get('gold_grams') or 0) * tala_price
    silver_value = 0.0
    copper_value = 0.0
    if metals:
        silver_value = (portfolio.get('silver_grams') or 0) * metals.silver_per_gram
        copper_value = (portfolio.get('copper_kg') or 0) * metals.copper_per_kg
    cash_toman = portfolio.get('cash_toman') or 0
    cash_usd = portfolio.get('cash_usd') or 0
    crypto_value = _crypto_holdings_value(portfolio, crypto_prices or {})
    total_toman = gold_value + silver_value + copper_value + cash_toman + (cash_usd * usd_toman) + crypto_value
    total_usd = total_toman / usd_toman if usd_toman else 0
    return total_toman, total_usd


def unpriced_assets(portfolio, crypto_prices=None, metals=None) -> list[str]:
    """Held assets with no current price; totals that include them would be too low."""
    crypto_prices = crypto_prices or {}
    missing = [
        symbol
        for symbol in STAGE1_SYMBOLS
        if (portfolio.get(f"crypto_{symbol.lower()}") or 0) > 0
        and not (crypto_prices.get(symbol) or {}).get("toman")
    ]
    if not metals:
        if (portfolio.get('silver_grams') or 0) > 0:
            missing.append("silver")
        if (portfolio.get('copper_kg') or 0) > 0:
            missing.append("copper")
    return missing


def calculate_portfolio_values(portfolio, tala_price, usd_toman, crypto_prices=None, metals=None):
    total_toman, total_usd = _portfolio_totals(
        portfolio, tala_price, usd_toman, crypto_prices, metals
    )
    unpriced = unpriced_assets(portfolio, crypto_prices, metals)
    values = {
        'total_toman': total_toman,
        'total_usd': total_usd,
        'pnl_toman': None,
        'pnl_usd': None,
        'pnl_pct': None,
        'pnl_usd_pct': None,
        'unpriced': unpriced,
    }
    baseline_toman = portfolio['baseline_total_toman']
    baseline_usd = portfolio['baseline_total_usd']
    if not unpriced and baseline_toman and baseline_usd:
        values['pnl_toman'] = total_toman - baseline_toman
        values['pnl_usd'] = total_usd - baseline_usd
        values['pnl_pct'] = values['pnl_toman'] / baseline_toman * 100
        values['pnl_usd_pct'] = values['pnl_usd'] / baseline_usd * 100
    return values


def fetch_portfolio_market_prices():
    """Fetch gold/USD, crypto, and Zarpay silver/copper prices for portfolio valuation."""
    tala_price, _, usd_toman, gold_stale = fetch_current_prices()
    crypto_prices = {}
    crypto_stale = False
    try:
        crypto_prices, crypto_stale = fetch_current_crypto_prices()
    except Exception:
        crypto_prices = get_latest_crypto_prices()
        crypto_stale = bool(crypto_prices)
    metals = None
    metals_stale = True
    try:
        metals = recent_metals_prices() or fetch_metals_prices(
            timeout=(REQUEST_CONNECT_TIMEOUT, REQUEST_READ_TIMEOUT),
            persist=True,
        )
        metals_stale = metals.stale
    except Exception:
        logger.warning("Live metals fetch failed for portfolio", exc_info=True)
        metals = last_metals_from_db()
        metals_stale = metals is None or metals.stale
    return tala_price, usd_toman, crypto_prices, metals, (gold_stale or crypto_stale or metals_stale)


def fetch_metals_for_display() -> tuple[MetalsPrices, bool]:
    """Metals prices for analysis, calc, and portfolio (persist on successful live fetch)."""
    try:
        metals = recent_metals_prices() or fetch_metals_prices(
            timeout=(REQUEST_CONNECT_TIMEOUT, REQUEST_READ_TIMEOUT),
            persist=True,
        )
        return metals, metals.stale
    except Exception:
        fallback = last_metals_from_db()
        if fallback:
            return fallback, True
        raise


def _portfolio_view_message(portfolio, tala_price, usd_toman, crypto_prices, metals, stale):
    values = calculate_portfolio_values(
        portfolio, tala_price, usd_toman, crypto_prices, metals
    )
    silver_price = metals.silver_per_gram if metals else None
    copper_price_kg = metals.copper_per_kg if metals else None
    stale_note = msg.STALE_DATA_NOTE if stale else ""
    return msg.portfolio_view(
        gold_grams=portfolio["gold_grams"],
        silver_grams=portfolio.get("silver_grams") or 0,
        copper_kg=portfolio.get("copper_kg") or 0,
        cash_toman=portfolio["cash_toman"],
        cash_usd=portfolio["cash_usd"],
        crypto_btc=portfolio["crypto_btc"],
        crypto_eth=portfolio["crypto_eth"],
        crypto_trx=portfolio["crypto_trx"],
        crypto_usdt=portfolio["crypto_usdt"],
        crypto_prices=crypto_prices,
        total_toman=values["total_toman"],
        total_usd=values["total_usd"],
        pnl_toman=values["pnl_toman"],
        pnl_usd=values["pnl_usd"],
        pnl_pct=values["pnl_pct"],
        tala_price=tala_price,
        usd_toman=usd_toman,
        silver_price=silver_price,
        copper_price_kg=copper_price_kg,
        updated_at=portfolio.get("portfolio_updated_at"),
        stale_note=stale_note,
        pnl_usd_pct=values["pnl_usd_pct"],
        unpriced=values["unpriced"],
    )

def update_user_settings(user_id, notifications=None, notification_flags=None, buy_threshold=None, wait_threshold=None, significant_move_threshold=None): 
    with db_session() as conn:
        c = conn.cursor()
        if notifications is not None:
            c.execute('UPDATE users SET notifications = ? WHERE user_id = ?', (notifications, user_id))
        if notification_flags is not None:
            c.execute('UPDATE users SET notification_flags = ? WHERE user_id = ?', (notification_flags, user_id))
        if buy_threshold is not None:
            c.execute('UPDATE users SET buy_threshold = ? WHERE user_id = ?', (buy_threshold, user_id))
        if wait_threshold is not None:
            c.execute('UPDATE users SET wait_threshold = ? WHERE user_id = ?', (wait_threshold, user_id))
        if significant_move_threshold is not None: 
            c.execute('UPDATE users SET significant_move_threshold = ? WHERE user_id = ?', (significant_move_threshold, user_id))
        conn.commit()

def save_price_history(tala, usd_raw_toman, ounce_raw_usd, fair, diff):
    """Save a bot price snapshot, skipping a duplicate of the last few minutes."""
    save_market_snapshot(
        tala,
        usd_raw_toman,
        ounce_raw_usd,
        fair,
        diff,
        source="bot",
    )


def get_crypto_price_history(symbol: str, start_time: str, end_time: str):
    with db_session() as conn:
        c = conn.cursor()
        c.execute(
            '''SELECT timestamp, toman_price, usd_price, change_24h_pct, source
               FROM crypto_price_history
               WHERE symbol = ? AND toman_price IS NOT NULL AND timestamp BETWEEN ? AND ?
               ORDER BY timestamp ASC''',
            (symbol, to_db_timestamp(start_time), to_db_timestamp(end_time)),
        )
        results = c.fetchall()
    return results


def get_latest_crypto_prices(max_age_hours: float = CRYPTO_DB_FALLBACK_MAX_AGE_HOURS) -> dict:
    """Latest stored Toman price per symbol, if recent enough."""
    with db_session() as conn:
        c = conn.cursor()
        result = {}
        for symbol in STAGE1_SYMBOLS:
            c.execute(
                '''SELECT usd_price, toman_price, change_24h_pct, source, timestamp
                   FROM crypto_price_history
                   WHERE symbol = ? AND toman_price IS NOT NULL
                     AND timestamp >= datetime('now', ?)
                   ORDER BY timestamp DESC LIMIT 1''',
                (symbol, f"-{float(max_age_hours)} hours"),
            )
            row = c.fetchone()
            if row:
                result[symbol] = {
                    "usd": row[0],
                    "toman": row[1],
                    "change_24h_pct": row[2],
                    "source": row[3],
                    "timestamp": row[4],
                }
    return result


def fetch_current_crypto_prices():
    """Recent crawler rows, else a live fetch with any gaps filled from stored rows.

    Returns (prices, is_stale); is_stale is True when any price came from an older row.
    """
    recent = get_latest_crypto_prices(max_age_hours=RECENT_ROW_MAX_AGE_MIN / 60)
    if all(symbol in recent for symbol in STAGE1_SYMBOLS):
        return recent, False

    prices = {}
    try:
        prices = fetch_crypto_prices(usd_toman=last_plausible_usd_from_db())
    except Exception:
        logger.exception("Live crypto fetch failed")

    stale = False
    latest = get_latest_crypto_prices()
    for symbol, entry in latest.items():
        if not (prices.get(symbol) or {}).get("toman"):
            prices[symbol] = entry
            stale = True
    if prices:
        return prices, stale
    raise RuntimeError("No crypto price data available")


# Spreadsheet apps run cells starting with these as formulas.
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _csv_cell(value):
    if value is None:
        return ""
    if isinstance(value, str) and value.startswith(_CSV_FORMULA_PREFIXES):
        return "'" + value
    return value


def rows_to_csv(header, rows) -> str:
    """Quoted CSV that is safe to open in Excel (user names can hold commas or formulas)."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows([_csv_cell(v) for v in row] for row in rows)
    return out.getvalue()


def export_crypto_price_history_to_csv(days=7):
    with db_session() as conn:
        c = conn.cursor()
        c.execute(
            '''SELECT timestamp, symbol, usd_price, toman_price, change_24h_pct, source
               FROM crypto_price_history
               WHERE timestamp >= datetime('now', '-' || ? || ' days')
               ORDER BY timestamp DESC''',
            (days,),
        )
        rows = c.fetchall()
    return rows_to_csv(
        ("timestamp", "symbol", "usd_price", "toman_price", "change_24h_pct", "source"), rows
    )

def get_price_history(limit=24):
    """Fetch price history - Updated to include raw USD and Ounce"""
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT timestamp, tala_price, usd_price, ounce_price, fair_price, difference
                     FROM price_history ORDER BY timestamp DESC LIMIT ?''', (limit,))
        results = c.fetchall()
    return results[::-1]

def get_difference_series_for_analysis(hours=TREND_HOURS, fallback_limit=30):
    """Recent price gaps (market − fair) for indicator math; any source (bot or crawler)."""
    with db_session() as conn:
        c = conn.cursor()
        c.execute(
            '''SELECT difference FROM price_history
               WHERE difference IS NOT NULL
               AND timestamp >= datetime('now', '-{} hours')
               ORDER BY timestamp ASC'''.format(hours)
        )
        diffs = [float(row[0]) for row in c.fetchall()]
        if len(diffs) < 3:
            c.execute(
                '''SELECT difference FROM price_history
                   WHERE difference IS NOT NULL
                   ORDER BY timestamp DESC LIMIT ?''',
                (fallback_limit,),
            )
            recent = [float(row[0]) for row in c.fetchall()]
            diffs = list(reversed(recent))
    return diffs


def get_price_history_for_analysis_bot(hours=TREND_HOURS, current_difference=None):
    """RSI / volatility / trend from DB history plus the live gap for this /gold run."""
    diffs = get_difference_series_for_analysis(hours)
    rsi_history = get_difference_series_for_analysis(RSI_LOOKBACK_HOURS)
    if current_difference is not None:
        diffs = diffs + [float(current_difference)]
        rsi_history = rsi_history + [float(current_difference)]

    metrics = calculate_market_indicators(diffs, rsi_history)
    trend_str = trend_label_fa(str(metrics["trend"]))
    rsi = metrics["rsi"]
    vol = metrics["volatility"]
    if isinstance(vol, (int, float)):
        volatility_str = f"{vol:,.0f} تومان"
    else:
        volatility_str = vol

    logger.info(
        "Bot analysis indicators from %s points: trend=%s rsi=%s vol=%s",
        len(diffs),
        trend_str,
        rsi,
        volatility_str,
    )
    return {"trend": trend_str, "rsi": rsi, "volatility": volatility_str}

def get_price_history_by_timeframe(start_time, end_time):
    """Get price history for a specific time range from the database"""

    start_str = to_db_timestamp(start_time)
    end_str = to_db_timestamp(end_time)

    logger.info(f"get_price_history_by_timeframe: Querying DB for range (converted) {start_str} to {end_str}")
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT timestamp, tala_price, fair_price, difference
                     FROM price_history
                     WHERE timestamp BETWEEN ? AND ?
                     ORDER BY timestamp ASC''', (start_str, end_str))
        results = c.fetchall()
    logger.info(f"get_price_history_by_timeframe: Retrieved {len(results)} rows from DB for range {start_str} to {end_str}")
    return results

def get_all_users_with_notifications():
    with db_session() as conn:
        c = conn.cursor()
        c.execute('SELECT user_id, notification_flags, buy_threshold, wait_threshold, significant_move_threshold FROM users WHERE notifications = 1')
        results = c.fetchall()
    return results


def get_all_user_ids() -> list[int]:
    """All registered Telegram user ids (for changelog / full broadcast)."""
    conn = db_connect()
    try:
        c = conn.cursor()
        c.execute('SELECT user_id FROM users')
        return [int(row[0]) for row in c.fetchall()]
    finally:
        conn.close()


async def broadcast_text_to_users(
    bot,
    text: str,
    user_ids: list[int] | None = None,
    parse_mode: str | None = "Markdown",
) -> tuple[int, int]:
    """Send text to every user. Returns (success_count, failed_count)."""
    recipients = user_ids if user_ids is not None else get_all_user_ids()
    success = 0
    failed = 0
    for user_id in recipients:
        try:
            kwargs = {"chat_id": user_id, "text": text, "reply_markup": kb_home()}
            if parse_mode:
                kwargs["parse_mode"] = parse_mode
            await bot.send_message(**kwargs)
            success += 1
            await asyncio.sleep(0.05)
        except Exception as e:
            logger.warning("Broadcast failed for user %s: %s", user_id, e)
            failed += 1
    return success, failed

def get_user_count():
    with db_session() as conn:
        c = conn.cursor()
        c.execute('SELECT COUNT(*) FROM users')
        count = c.fetchone()[0]
    return count

def get_recent_users(days=7):
    """Get users who joined in the last N days"""
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT COUNT(*) FROM users
                     WHERE created_at >= datetime('now', '-' || ? || ' days')''', (days,))
        count = c.fetchone()[0]
    return count

def get_price_stats():
    """Get price statistics"""
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT tala_price, fair_price, difference, timestamp, source
                     FROM price_history ORDER BY timestamp DESC LIMIT 1''')
        latest = c.fetchone()
        c.execute('''SELECT AVG(tala_price), AVG(fair_price), AVG(difference)
                     FROM price_history
                     WHERE timestamp >= datetime('now', '-1 day')''')
        avg_24h = c.fetchone()
        c.execute('''SELECT MIN(tala_price), MAX(tala_price)
                     FROM price_history
                     WHERE timestamp >= datetime('now', '-1 day')''')
        minmax_24h = c.fetchone()
    return {
        'latest': latest,
        'avg_24h': avg_24h,
        'minmax_24h': minmax_24h
    }

def export_users_to_csv():
    """Export users to CSV format"""
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT user_id, username, first_name, notifications,
                     buy_threshold, wait_threshold, created_at FROM users''')
        users = c.fetchall()
    return rows_to_csv(
        ("user_id", "username", "first_name", "notifications", "buy_threshold", "wait_threshold", "created_at"),
        users,
    )

def export_price_history_to_csv(days=7):
    """Export price history to CSV format"""
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT timestamp, tala_price, usd_price, ounce_price, fair_price, difference, source
                     FROM price_history
                     WHERE timestamp >= datetime('now', '-' || ? || ' days')
                     ORDER BY timestamp DESC''', (days,))
        prices = c.fetchall()
    return rows_to_csv(
        ("timestamp", "tala_price", "usd_price", "ounce_price", "fair_price", "difference", "source"), prices
    )

def get_db_size():
    """Get database file size in MB"""
    path = resolve_db_path()
    if os.path.exists(path):
        size_bytes = os.path.getsize(path)
        size_mb = size_bytes / (1024 * 1024)
        return size_mb
    return 0

# ================= HELPERS =================
def md(text) -> str:
    """Escape outside text (errors, paths, names) for parse_mode="Markdown" (legacy V1)."""
    if text is None:
        return ""
    return escape_markdown(str(text), version=1)

class StalePriceError(RuntimeError):
    """Live prices are required but only older data is available."""


def fetch_usd_with_freshness(max_post_age_sec: float = MAX_POST_AGE_SEC) -> tuple[float, bool]:
    """Return (USD in Toman, is_stale) from @nerkhedular, @tgjucurrency, then the DB."""
    try:
        usd = fetch_usd_toman(
            max_attempts=MAX_FETCH_ATTEMPTS,
            timeout=(REQUEST_CONNECT_TIMEOUT, REQUEST_READ_TIMEOUT),
            backoff_factor=RETRY_BACKOFF_FACTOR,
            max_post_age_sec=max_post_age_sec,
        )
        if is_plausible_usd_toman(usd):
            return usd, False
        logger.warning("Live USD fetch returned implausible %s; trying DB fallback", usd)
    except Exception as e:
        logger.warning("Live USD fetch failed: %s", e)
    fallback = last_plausible_usd_from_db()
    if fallback is not None:
        logger.info("Using last plausible USD from DB: %s Toman", fallback)
        return fallback, True
    raise RuntimeError("No plausible USD price available")


def fetch_live_gold_usd(*, for_alerts: bool = False):
    """Blocking gold + USD fetch. Call via asyncio.to_thread from handlers.

    With for_alerts, raises StalePriceError instead of mixing live gold with a stored USD rate.
    """
    max_post_age_sec = ALERT_MAX_POST_AGE_SEC if for_alerts else MAX_POST_AGE_SEC
    tala, ounce = fetch_and_parse_gold(
        max_attempts=MAX_FETCH_ATTEMPTS,
        timeout=(REQUEST_CONNECT_TIMEOUT, REQUEST_READ_TIMEOUT),
        backoff_factor=RETRY_BACKOFF_FACTOR,
        max_post_age_sec=max_post_age_sec,
    )
    usd, usd_stale = fetch_usd_with_freshness(max_post_age_sec)
    if for_alerts and usd_stale:
        raise StalePriceError(f"USD rate is from the DB, not a post newer than {max_post_age_sec}s")
    return tala, ounce, usd


def generate_price_chart():
    """Generate price comparison chart with Persian labels."""
    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(hours=24)
    history = get_price_history_by_timeframe(start_time.isoformat(), end_time.isoformat())
    if len(history) < 2:
        return None

    timestamps = [datetime.fromisoformat(h[0]) for h in history]
    tala_prices = [h[1] for h in history]
    fair_prices = [h[2] for h in history]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(timestamps, tala_prices, label=fa(LBL_MARKET_PRICE), marker='o', linewidth=2)
    ax.plot(timestamps, fair_prices, label=fa(LBL_FAIR_PRICE), marker='s', linewidth=2, linestyle='--')
    set_persian_xlabel(ax, LBL_TIME)
    set_persian_ylabel(ax, LBL_PRICE_TOMAN)
    set_persian_title(ax, LBL_GOLD_COMPARISON_24H)
    persian_legend(ax)
    ax.grid(True, alpha=0.3)
    apply_rtl_xaxis(ax)
    return finalize_chart(fig)

def generate_usd_price_chart():
    """Generate USD price chart (in Toman) with Persian labels."""
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT timestamp, usd_price
                     FROM price_history ORDER BY timestamp DESC LIMIT 24''')
        results = c.fetchall()

    if len(results) < 2:
        return None

    timestamps = [datetime.fromisoformat(h[0]) for h in results]
    usd_prices_toman = [h[1] for h in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(timestamps, usd_prices_toman, label=fa(LBL_USD_TOMAN), marker='o', linewidth=2)
    set_persian_xlabel(ax, LBL_TIME)
    set_persian_ylabel(ax, LBL_PRICE_TOMAN)
    set_persian_title(ax, LBL_USD_CHART)
    persian_legend(ax)
    ax.grid(True, alpha=0.3)
    apply_rtl_xaxis(ax)
    return finalize_chart(fig)

def generate_ounce_price_chart():
    """Generate Ounce price chart (in USD) with Persian labels."""
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT timestamp, ounce_price
                     FROM price_history ORDER BY timestamp DESC LIMIT 24''')
        results = c.fetchall()

    if len(results) < 2:
        return None

    timestamps = [datetime.fromisoformat(h[0]) for h in results]
    ounce_prices_usd = [h[1] for h in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(timestamps, ounce_prices_usd, label=fa(LBL_OUNCE_USD), marker='s', linewidth=2)
    set_persian_xlabel(ax, LBL_TIME)
    set_persian_ylabel(ax, LBL_PRICE_USD)
    set_persian_title(ax, LBL_OUNCE_CHART)
    persian_legend(ax)
    ax.grid(True, alpha=0.3)
    apply_rtl_xaxis(ax)
    return finalize_chart(fig)

def generate_price_chart_by_timeframe(start_time, end_time):
    """Generate price comparison chart for a specific time range."""
    logger.info(f"generate_price_chart_by_timeframe: Querying DB for range {start_time} to {end_time}")
    history = get_price_history_by_timeframe(start_time, end_time)
    logger.info(f"generate_price_chart_by_timeframe: Got {len(history)} data points from DB.")
    if len(history) < 2:
        logger.warning(f"generate_price_chart_by_timeframe: Insufficient data ({len(history)} points) for range {start_time} to {end_time}")
        return None

    timestamps = [datetime.fromisoformat(h[0]) for h in history]
    tala_prices = [h[1] for h in history]
    fair_prices = [h[2] for h in history]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(timestamps, tala_prices, label=fa(LBL_MARKET_PRICE), marker='o', linewidth=2)
    ax.plot(timestamps, fair_prices, label=fa(LBL_FAIR_PRICE), marker='s', linewidth=2, linestyle='--')
    set_persian_xlabel(ax, LBL_TIME)
    set_persian_ylabel(ax, LBL_PRICE_TOMAN)
    set_persian_title(ax, LBL_GOLD_COMPARISON)
    persian_legend(ax)
    ax.grid(True, alpha=0.3)
    apply_rtl_xaxis(ax)
    return finalize_chart(fig)

def generate_usd_price_chart_by_timeframe(start_time, end_time):
    """Generate USD price chart for a specific time range."""
    logger.info(f"generate_usd_price_chart_by_timeframe: Querying DB for range {start_time} to {end_time}")
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT timestamp, usd_price
                     FROM price_history
                     WHERE timestamp BETWEEN ? AND ?
                     ORDER BY timestamp ASC''', (to_db_timestamp(start_time), to_db_timestamp(end_time)))
        results = c.fetchall()
    logger.info(f"generate_usd_price_chart_by_timeframe: Got {len(results)} data points from DB query.")
    if len(results) < 2:
        logger.warning(f"generate_usd_price_chart_by_timeframe: Insufficient data ({len(results)} points) for range {start_time} to {end_time}")
        return None

    timestamps = [datetime.fromisoformat(h[0]) for h in results]
    usd_prices_toman = [h[1] for h in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(timestamps, usd_prices_toman, label=fa(LBL_USD_TOMAN), marker='o', linewidth=2)
    set_persian_xlabel(ax, LBL_TIME)
    set_persian_ylabel(ax, LBL_PRICE_TOMAN)
    set_persian_title(ax, LBL_USD_CHART)
    persian_legend(ax)
    ax.grid(True, alpha=0.3)
    apply_rtl_xaxis(ax)
    return finalize_chart(fig)

def generate_ounce_price_chart_by_timeframe(start_time, end_time):
    """Generate Ounce price chart for a specific time range."""
    logger.info(f"generate_ounce_price_chart_by_timeframe: Querying DB for range {start_time} to {end_time}")
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT timestamp, ounce_price
                     FROM price_history
                     WHERE timestamp BETWEEN ? AND ?
                     ORDER BY timestamp ASC''', (to_db_timestamp(start_time), to_db_timestamp(end_time)))
        results = c.fetchall()
    logger.info(f"generate_ounce_price_chart_by_timeframe: Got {len(results)} data points from DB query.")
    if len(results) < 2:
        logger.warning(f"generate_ounce_price_chart_by_timeframe: Insufficient data ({len(results)} points) for range {start_time} to {end_time}")
        return None

    timestamps = [datetime.fromisoformat(h[0]) for h in results]
    ounce_prices_usd = [h[1] for h in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(timestamps, ounce_prices_usd, label=fa(LBL_OUNCE_USD), marker='s', linewidth=2)
    set_persian_xlabel(ax, LBL_TIME)
    set_persian_ylabel(ax, LBL_PRICE_USD)
    set_persian_title(ax, LBL_OUNCE_CHART)
    persian_legend(ax)
    ax.grid(True, alpha=0.3)
    apply_rtl_xaxis(ax)
    return finalize_chart(fig)

async def send_daily_summary(context: ContextTypes.DEFAULT_TYPE):
    try:
        logger.info("Starting daily summary process.")
        summary_day = datetime.now(TEHRAN_TZ).date() - timedelta(days=1)
        start_of_period, end_of_period = tehran_day_window(summary_day)
        with db_session() as conn:
            c = conn.cursor()
            c.execute('''
                SELECT tala_price, timestamp
                FROM price_history
                WHERE timestamp >= ? AND timestamp <= ?
                ORDER BY timestamp ASC
            ''', (start_of_period, end_of_period))
            period_data = c.fetchall()

        if not period_data:
            logger.info(f"No price data found for summary period {start_of_period} to {end_of_period}. Skipping summary.")
            return

        prices = [row[0] for row in period_data]
        timestamps = [datetime.fromisoformat(row[1]) for row in period_data]

        if not prices:
            logger.info(f"No price values found for summary period {start_of_period} to {end_of_period}. Skipping summary.")
            return

        open_price = prices[0]
        close_price = prices[-1]
        high_price = max(prices)
        low_price = min(prices)
        avg_price = sum(prices) / len(prices)
        total_change = close_price - open_price
        change_percentage = (total_change / open_price) * 100 if open_price != 0 else 0
        with db_session() as conn:
            c = conn.cursor()
            c.execute('''
                SELECT fair_price, timestamp
                FROM price_history
                WHERE timestamp >= ? AND timestamp <= ?
                ORDER BY timestamp DESC
                LIMIT 1
            ''', (start_of_period, end_of_period))
            last_fair_result = c.fetchone()

        last_fair_price = None
        if last_fair_result:
             last_fair_price = last_fair_result[0]
        else:
            with db_session() as conn:
                c = conn.cursor()
                c.execute('''
                    SELECT fair_price, timestamp
                    FROM price_history
                    WHERE timestamp < ?
                    ORDER BY timestamp DESC
                    LIMIT 1
                ''', (start_of_period,))
                last_fair_before_period = c.fetchone()
            if last_fair_before_period:
                last_fair_price = last_fair_before_period[0]

        bubble_percentage = 0.0
        if last_fair_price and close_price > 0:
            bubble_percentage = ((close_price - last_fair_price) / last_fair_price) * 100

        summary_message = msg.daily_market_summary(
            summary_day.strftime('%Y-%m-%d'),
            open_price, close_price, high_price, low_price,
            int(avg_price), total_change, change_percentage, bubble_percentage,
        )

        all_users = get_all_users_with_notifications()
        users_to_notify = [u for u in all_users if u[1] & NOTIF_SUMMARY]

        success_count = 0
        failed_count = 0
        for user_tuple in users_to_notify:
            user_id = user_tuple[0]
            try:
                await context.bot.send_message(chat_id=user_id, text=summary_message, parse_mode="Markdown", reply_markup=kb_home())
                success_count += 1
                logger.debug(f"Daily summary sent to user {user_id}")
                await asyncio.sleep(0.05)
            except Exception as e:
                logger.warning(f"Daily summary send failed for user {user_id}: {e}")
                failed_count += 1

        logger.info(f"Daily summary process finished. Sent to {success_count} users, failed for {failed_count} users.")

    except Exception as e:
        logger.exception("Daily summary process failed.")

def generate_user_growth_chart(days=30):
    """Generate user growth chart with Persian labels."""
    with db_session() as conn:
        c = conn.cursor()
        c.execute('''SELECT DATE(created_at) as date, COUNT(*) as count
                     FROM users
                     WHERE created_at >= datetime('now', '-' || ? || ' days')
                     GROUP BY DATE(created_at)
                     ORDER BY date''', (days,))
        data = c.fetchall()

    if len(data) < 2:
        return None

    dates = [datetime.strptime(d[0], '%Y-%m-%d') for d in data]
    counts = [d[1] for d in data]

    cumulative = []
    total = 0
    for count in counts:
        total += count
        cumulative.append(total)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(dates, cumulative, marker='o', linewidth=2, color='#2196F3')
    ax.fill_between(dates, cumulative, alpha=0.3, color='#2196F3')
    set_persian_xlabel(ax, LBL_DATE)
    set_persian_ylabel(ax, LBL_USER_COUNT)
    set_persian_title(ax, fa_period_title(LBL_USER_GROWTH, days, LBL_DAYS_AGO))
    ax.grid(True, alpha=0.3)
    apply_rtl_xaxis(ax)
    return finalize_chart(fig)

def _diff_signal_color(diff: float) -> str:
    """Green=BUY, yellow=HOLD, red=SELL based on default absolute thresholds."""
    if diff <= -DEFAULT_BUY_THRESHOLD:
        return '#4CAF50'
    if diff >= DEFAULT_WAIT_THRESHOLD:
        return '#F44336'
    return '#FFC107'


def generate_price_difference_chart(days=7):
    """Generate price difference trend chart with Persian labels."""
    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(days=days)
    history = get_price_history_by_timeframe(start_time.isoformat(), end_time.isoformat())
    if len(history) < 2:
        return None

    timestamps = [datetime.fromisoformat(h[0]) for h in history]
    differences = [h[3] for h in history]
    colors = [_diff_signal_color(diff) for diff in differences]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(timestamps, differences, c=colors, s=50, alpha=0.6)
    ax.plot(timestamps, differences, linewidth=1, alpha=0.5, color='gray')
    ax.axhline(y=-DEFAULT_BUY_THRESHOLD, color='green', linestyle='--', label=fa(LBL_BUY_THRESHOLD), alpha=0.7)
    ax.axhline(y=DEFAULT_WAIT_THRESHOLD, color='red', linestyle='--', label=fa(LBL_SELL_THRESHOLD), alpha=0.7)
    set_persian_xlabel(ax, LBL_TIME)
    set_persian_ylabel(ax, LBL_PRICE_DIFF)
    set_persian_title(ax, fa_period_title(LBL_PRICE_DIFF_TREND, days, LBL_DAYS_AGO))
    persian_legend(ax)
    ax.grid(True, alpha=0.3)
    apply_rtl_xaxis(ax)
    return finalize_chart(fig)

def generate_detailed_history_chart(start_time, end_time):
    """Generate a chart for a specific time period with Persian labels."""
    if isinstance(start_time, str):
        start_time_dt = datetime.fromisoformat(start_time)
    else:
        start_time_dt = start_time
    if isinstance(end_time, str):
        end_time_dt = datetime.fromisoformat(end_time)
    else:
        end_time_dt = end_time

    history = get_price_history_by_timeframe(start_time_dt.isoformat(), end_time_dt.isoformat())
    if len(history) < 2:
        return None

    timestamps = [datetime.fromisoformat(h[0]) for h in history]
    tala_prices = [h[1] for h in history]
    fair_prices = [h[2] for h in history]
    differences = [h[3] for h in history]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    ax1.plot(timestamps, tala_prices, label=fa(LBL_MARKET_PRICE), marker='o', linewidth=2)
    ax1.plot(timestamps, fair_prices, label=fa(LBL_FAIR_PRICE), marker='s', linewidth=2, linestyle='--')
    set_persian_ylabel(ax1, LBL_PRICE_TOMAN)
    set_persian_title(ax1, LBL_PRICE_HISTORY)
    persian_legend(ax1)
    ax1.grid(True, alpha=0.3)

    colors = [_diff_signal_color(diff) for diff in differences]

    ax2.scatter(timestamps, differences, c=colors, s=50, alpha=0.6)
    ax2.plot(timestamps, differences, linewidth=1, alpha=0.5, color='gray')
    ax2.axhline(y=-DEFAULT_BUY_THRESHOLD, color='green', linestyle='--', label=fa(LBL_BUY_THRESHOLD), alpha=0.7)
    ax2.axhline(y=DEFAULT_WAIT_THRESHOLD, color='red', linestyle='--', label=fa(LBL_SELL_THRESHOLD), alpha=0.7)
    set_persian_ylabel(ax2, LBL_PRICE_DIFF)
    set_persian_xlabel(ax2, LBL_TIME)
    set_persian_title(ax2, LBL_PRICE_DIFF_HISTORY)
    persian_legend(ax2)
    ax2.grid(True, alpha=0.3)

    apply_rtl_xaxis(ax1)
    apply_rtl_xaxis(ax2)
    return finalize_chart(fig)


def generate_crypto_price_chart(symbol: str, start_time, end_time):
    """Generate Toman price chart for a crypto symbol."""
    if isinstance(start_time, str):
        start_time = datetime.fromisoformat(start_time)
    if isinstance(end_time, str):
        end_time = datetime.fromisoformat(end_time)

    history = get_crypto_price_history(symbol, start_time.isoformat(), end_time.isoformat())
    if len(history) < 2:
        return None

    timestamps = [datetime.fromisoformat(h[0]) for h in history]
    toman_prices = [h[1] for h in history]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(timestamps, toman_prices, marker='o', linewidth=2, color='#F7931A')
    set_persian_xlabel(ax, LBL_TIME)
    set_persian_ylabel(ax, LBL_CRYPTO_TOMAN)
    label = CRYPTO_SYMBOL_LABELS.get(symbol, symbol)
    set_persian_title(ax, f"نمودار خطی قیمت {label}")
    ax.grid(True, alpha=0.3)
    apply_rtl_xaxis(ax)
    return finalize_chart(fig)

# ================= AUDIT LOGGING =================
async def audit_log(context: ContextTypes.DEFAULT_TYPE, user_id, username, command, response_summary):
    """Audit logging with command and response summary (plain text — safe for any user input)."""
    if not PRIVATE_CHANNEL_ID:
        logger.warning("PRIVATE_CHANNEL_ID not set - skipping audit log")
        return

    username_display = username if username else "No username"
    max_msg_length = 3000
    if len(command) > max_msg_length:
        command = command[:max_msg_length] + "... (truncated)"
    if len(response_summary) > max_msg_length:
        response_summary = response_summary[:max_msg_length] + "... (truncated)"

    msg_text = (
        "📨 Interaction Log\n"
        f"👤 User: {username_display} ({user_id})\n"
        f"⏰ Time: {datetime.now(TEHRAN_TZ).strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"📥 Command/Action: {command}\n"
        f"📤 Response Summary: {response_summary[:1000]}"
    )

    send = _send_audit(context.bot, msg_text, user_id)
    application = getattr(context, "application", None)
    if isinstance(application, Application):
        # In the background so a button reply never waits on the log channel.
        application.create_task(send)
    else:
        await send


async def _send_audit(bot, text: str, user_id) -> None:
    try:
        await bot.send_message(chat_id=PRIVATE_CHANNEL_ID, text=text)
        logger.debug("Audit log sent for user %s", user_id)
    except Exception as e:
        logger.error("Audit send failed for user %s: %s", user_id, e)

# ================= NAVIGATION =================

def nav_back(target: str) -> str:
    return f"nav_back:{target}"


# Telegram button colors (Bot API 9.4). Clients from before Feb 2026 show plain buttons.
STYLE_PRIMARY = "primary"  # blue
STYLE_SUCCESS = "success"  # green
STYLE_DANGER = "danger"    # red


def btn(text: str, data: str, style: str | None = None) -> InlineKeyboardButton:
    return InlineKeyboardButton(text, callback_data=data, style=style)


# Opens the main menu and leaves the message it was pressed on, so reports and charts stay.
HOME_DATA = "home"
# Suffix for buttons under a message that must survive the press.
KEEP_SUFFIX = ":keep"


def home_row():
    return [btn(msg.BTN_HOME, HOME_DATA)]


def kb_home(*rows) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([*rows, home_row()])


def back_row(target: str):
    """Navigation row of a menu: back, plus the main menu when back leads elsewhere."""
    if target == NAV_MAIN:
        return [btn(msg.BTN_HOME, nav_back(NAV_MAIN), STYLE_DANGER)]
    return [
        btn(msg.BTN_BACK, nav_back(target), STYLE_DANGER),
        btn(msg.BTN_HOME, nav_back(NAV_MAIN)),
    ]


def keeps_source(query) -> bool:
    return (query.data or "").endswith(KEEP_SUFFIX)


def kb_back(target: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([back_row(target)])


async def delete_message_safe(message):
    try:
        await message.delete()
    except Exception as e:
        logger.warning(f"Could not delete message: {e}")


def clear_nav_state(context):
    context.user_data.pop('waiting_for_calc', None)
    context.user_data.pop('setting_threshold', None)
    context.user_data.pop('awaiting_changelog_edit', None)
    _clear_portfolio_setup_data(context)
    context.user_data.pop(STORE_PREV_MENU, None)
    context.user_data.pop('requested_chart_type', None)


def _clear_portfolio_setup_data(context):
    context.user_data.pop('portfolio_gold', None)
    context.user_data.pop('portfolio_silver', None)
    context.user_data.pop('portfolio_copper', None)
    context.user_data.pop('portfolio_toman', None)
    context.user_data.pop('portfolio_usd', None)
    context.user_data.pop('portfolio_is_update', None)
    context.user_data.pop('portfolio_existing', None)
    for key in PORTFOLIO_CRYPTO_KEYS.values():
        context.user_data.pop(key, None)


def _init_portfolio_update(context, user_id):
    _clear_portfolio_setup_data(context)
    portfolio = get_user_portfolio(user_id)
    if not portfolio:
        return
    context.user_data['portfolio_is_update'] = True
    context.user_data['portfolio_existing'] = portfolio
    for step in PORTFOLIO_SETUP_STEPS:
        context.user_data[step['data_key']] = portfolio[step['portfolio_key']]


def _portfolio_show_continue(context) -> bool:
    return bool(context.user_data.get('portfolio_is_update'))


def _portfolio_current_for_step(context, step):
    if step['data_key'] in context.user_data:
        return context.user_data[step['data_key']]
    existing = context.user_data.get('portfolio_existing')
    if existing:
        return existing.get(step['portfolio_key']) or 0
    return 0


def _portfolio_setup_is_empty(context) -> bool:
    amounts = [
        context.user_data.get('portfolio_gold', 0),
        context.user_data.get('portfolio_silver', 0),
        context.user_data.get('portfolio_copper', 0),
        context.user_data.get('portfolio_toman', 0),
        context.user_data.get('portfolio_usd', 0),
        context.user_data.get('portfolio_btc', 0),
        context.user_data.get('portfolio_eth', 0),
        context.user_data.get('portfolio_trx', 0),
        context.user_data.get('portfolio_usdt', 0),
    ]
    return all(v == 0 for v in amounts)


async def send_portfolio_view(context: ContextTypes.DEFAULT_TYPE, chat_id: int, user):
    add_or_update_user(user.id, user.username, user.first_name)
    portfolio = get_user_portfolio(user.id)
    if not portfolio or not user_has_portfolio(user.id):
        await context.bot.send_message(
            chat_id, msg.PORTFOLIO_NOT_SET, parse_mode="Markdown", reply_markup=portfolio_not_set_keyboard()
        )
        return
    try:
        tala_price, usd_toman, crypto_prices, metals, stale = await asyncio.to_thread(fetch_portfolio_market_prices)
    except Exception:
        await context.bot.send_message(
            chat_id, msg.ERROR_FETCH, parse_mode="Markdown", reply_markup=kb_back(NAV_MAIN)
        )
        return
    text = _portfolio_view_message(portfolio, tala_price, usd_toman, crypto_prices, metals, stale)
    await context.bot.send_message(
        chat_id, text, parse_mode="Markdown", reply_markup=portfolio_keyboard()
    )


def main_menu_text(user_id: int) -> str:
    settings = get_user_settings(user_id)
    return msg.welcome_message(settings['buy_threshold'], settings['wait_threshold'])


async def show_menu(context: ContextTypes.DEFAULT_TYPE, chat_id: int, menu_id: str, user):
    # nav_back:<id> callbacks reach here before the admin gate in button_callback.
    if menu_id in ADMIN_NAV_IDS and not is_admin(user.id):
        logger.warning("Non-admin %s tried to open admin menu %s", user.id, menu_id)
        return
    if menu_id == NAV_MAIN:
        await context.bot.send_message(
            chat_id,
            main_menu_text(user.id),
            parse_mode="Markdown",
            reply_markup=main_menu_keyboard(user.id),
        )
    elif menu_id == NAV_SETTINGS:
        settings = get_user_settings(user.id)
        await context.bot.send_message(
            chat_id,
            msg.settings_message(settings),
            parse_mode="Markdown",
            reply_markup=settings_menu_keyboard(settings['notifications'], settings['notification_flags']),
        )
    elif menu_id == NAV_HISTORY:
        await context.bot.send_message(
            chat_id, msg.HISTORY_MENU, parse_mode="Markdown", reply_markup=history_menu_keyboard()
        )
    elif menu_id == NAV_THRESHOLDS:
        await context.bot.send_message(
            chat_id, msg.THRESHOLDS_MENU, parse_mode="Markdown", reply_markup=thresholds_menu_keyboard()
        )
    elif menu_id == NAV_PORTFOLIO:
        await send_portfolio_view(context, chat_id, user)
    elif menu_id == NAV_CHARTS:
        await context.bot.send_message(
            chat_id, msg.CHARTS_MENU, parse_mode="Markdown", reply_markup=charts_menu_keyboard()
        )
    elif menu_id == NAV_CRYPTO:
        await send_crypto_prices(context, chat_id)
    elif menu_id == NAV_ADMIN:
        if is_admin(user.id):
            await context.bot.send_message(
                chat_id, msg.ADMIN_PANEL, parse_mode="Markdown", reply_markup=admin_keyboard()
            )
    elif menu_id == NAV_ADMIN_CHARTS:
        await context.bot.send_message(
            chat_id,
            "📈 **نمودارهای تحلیلی**\nنمودار مورد نظر را انتخاب کنید:",
            parse_mode="Markdown",
            reply_markup=admin_charts_keyboard(),
        )
    elif menu_id == NAV_ADMIN_DB:
        db_size = get_db_size()
        with db_session() as conn:
            c = conn.cursor()
            c.execute('SELECT COUNT(*) FROM price_history')
            total_records = c.fetchone()[0]
            c.execute('''SELECT COUNT(*) FROM price_history WHERE timestamp < datetime('now', '-30 days')''')
            old_records = c.fetchone()[0]
        response = (
            "💾 **مدیریت دیتابیس**\n"
            f"📊 حجم فایل: {db_size:.2f} MB\n"
            f"📈 کل رکوردها: {total_records}\n"
            f"🗑 رکوردهای قدیمی‌تر از 30 روز: {old_records}\n"
            "عملیات مورد نظر را انتخاب کنید:"
        )
        await context.bot.send_message(
            chat_id, response, parse_mode="Markdown", reply_markup=admin_db_keyboard()
        )
    elif menu_id == NAV_ADMIN_EXPORT:
        await context.bot.send_message(
            chat_id,
            "📤 **خروجی داده‌ها**\nنوع خروجی را انتخاب کنید:",
            parse_mode="Markdown",
            reply_markup=admin_export_keyboard(),
        )
    elif menu_id == NAV_ADMIN_BROADCAST:
        await context.bot.send_message(
            chat_id,
            msg.ADMIN_BROADCAST_MENU,
            parse_mode="Markdown",
            reply_markup=admin_broadcast_menu_keyboard(),
        )
    elif menu_id == NAV_ADMIN_ML:
        if is_admin(user.id):
            await context.bot.send_message(
                chat_id,
                msg.ADMIN_ML_MENU,
                parse_mode="Markdown",
                reply_markup=admin_ml_keyboard(),
            )
    elif menu_id == "calc":
        await context.bot.send_message(
            chat_id, msg.CALC_PROMPT, parse_mode="Markdown", reply_markup=kb_back(NAV_MAIN)
        )
    elif menu_id == "about_us":
        await context.bot.send_message(
            chat_id,
            msg.about_message(USD_CHANNEL_USERNAME, GOLD_CHANNEL_USERNAME, CRYPTO_CHANNEL_USERNAME),
            parse_mode="Markdown",
            reply_markup=kb_back(NAV_MAIN),
        )
    elif menu_id == "help":
        await context.bot.send_message(
            chat_id, msg.help_message(), parse_mode="Markdown", reply_markup=help_keyboard(user.id)
        )


async def navigate_back(update: Update, context: ContextTypes.DEFAULT_TYPE, target: str | None = None):
    query = update.callback_query
    if not query:
        return ConversationHandler.END
    await query.answer()
    if target is None:
        target = query.data.split(":", 1)[1]
    chat_id = query.message.chat_id
    user = query.from_user
    await delete_message_safe(query.message)
    clear_nav_state(context)
    await show_menu(context, chat_id, target, user)
    return ConversationHandler.END


async def handle_nav_back(update: Update, context: ContextTypes.DEFAULT_TYPE):
    return await navigate_back(update, context)


async def go_home(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Main menu button on a report: end any pending input without deleting the report."""
    query = update.callback_query
    await query.answer()
    clear_nav_state(context)
    context.user_data.pop("broadcast_draft", None)
    context.user_data.pop("setgoal_goal", None)
    await show_menu(context, query.message.chat_id, NAV_MAIN, query.from_user)
    return ConversationHandler.END


async def open_menu_from_query(query, context: ContextTypes.DEFAULT_TYPE, menu_id: str, toast: str | None = None):
    """Delete current message and open a menu from a callback query."""
    if toast:
        await query.answer(toast)
    else:
        await query.answer()
    chat_id = query.message.chat_id
    user = query.from_user
    await delete_message_safe(query.message)
    await show_menu(context, chat_id, menu_id, user)


async def open_menu_from_callback(update: Update, context: ContextTypes.DEFAULT_TYPE, menu_id: str):
    """Delete current message and open a menu."""
    await open_menu_from_query(update.callback_query, context, menu_id)

# ================= INLINE KEYBOARDS =================
def help_keyboard(user_id: int):
    return InlineKeyboardMarkup(
        [*main_menu_keyboard(user_id).inline_keyboard, back_row(NAV_MAIN)]
    )


def main_menu_keyboard(user_id: int | None = None):
    keyboard = [
        [btn(msg.BTN_ANALYSIS, "gold", STYLE_SUCCESS)],
        [btn(msg.BTN_ADVISE, "advise", STYLE_PRIMARY),
         btn(msg.BTN_PREDICT, "predict", STYLE_PRIMARY)],
        [btn(msg.BTN_PORTFOLIO, "portfolio", STYLE_PRIMARY),
         btn(msg.BTN_SETGOAL, "setgoal", STYLE_PRIMARY)],
        [btn(msg.BTN_CRYPTO, "crypto_menu"),
         btn(msg.BTN_CHARTS, "charts_menu")],
        [btn(msg.BTN_HISTORY, "history_menu"),
         btn(msg.BTN_CALC, "calc")],
        [btn(msg.BTN_SETTINGS, "settings"),
         btn(msg.BTN_HELP, "help"),
         btn(msg.BTN_ABOUT, "about_us")],
    ]
    if user_id is not None and is_admin(user_id):
        keyboard.append(
            [
                btn(msg.BTN_ADMIN_ML, "admin_ml", STYLE_DANGER),
                btn(msg.BTN_ADMIN_PANEL, "admin_menu", STYLE_DANGER),
            ]
        )
    return InlineKeyboardMarkup(keyboard)


def setgoal_goal_keyboard():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(msg.BTN_GOAL_SHORT, callback_data="goal:short"),
         InlineKeyboardButton(msg.BTN_GOAL_MEDIUM, callback_data="goal:medium")],
        [InlineKeyboardButton(msg.BTN_GOAL_LONG, callback_data="goal:long"),
         InlineKeyboardButton(msg.BTN_GOAL_WEDDING, callback_data="goal:wedding")],
        [InlineKeyboardButton(msg.BTN_GOAL_INFLATION, callback_data="goal:inflation")],
        back_row(NAV_MAIN),
    ])


def setgoal_risk_keyboard():
    return InlineKeyboardMarkup([
        [btn(msg.BTN_RISK_CONS, "risk:conservative", STYLE_SUCCESS)],
        [btn(msg.BTN_RISK_MED, "risk:medium", STYLE_PRIMARY)],
        [btn(msg.BTN_RISK_AGG, "risk:aggressive", STYLE_DANGER)],
        back_row(NAV_MAIN),
    ])

def portfolio_keyboard():
    keyboard = [
        [btn(msg.BTN_UPDATE_PORTFOLIO, "portfolio_update", STYLE_PRIMARY)],
        back_row(NAV_MAIN),
    ]
    return InlineKeyboardMarkup(keyboard)

def portfolio_not_set_keyboard():
    return InlineKeyboardMarkup([
        [btn(msg.BTN_SET_PORTFOLIO, "portfolio", STYLE_PRIMARY)],
        back_row(NAV_MAIN),
    ])


def portfolio_setup_keyboard(back_target=NAV_PORTFOLIO, show_continue=False, step_id=None):
    rows = []
    if show_continue and step_id:
        rows.append([
            btn(msg.BTN_PORTFOLIO_CONTINUE, f"portfolio_keep:{step_id}", STYLE_SUCCESS)
        ])
    rows.append(back_row(back_target))
    return InlineKeyboardMarkup(rows)

def charts_menu_keyboard():
    """Keyboard for the charts sub-menu."""
    keyboard = [
        [btn(msg.BTN_CHART_GOLD, "chart", STYLE_SUCCESS)],
        [btn(msg.BTN_CHART_USD, "usd_chart", STYLE_PRIMARY),
         btn(msg.BTN_CHART_OUNCE, "ounce_chart", STYLE_PRIMARY)],
        [InlineKeyboardButton(msg.BTN_CRYPTO_BTC, callback_data="crypto_chart:BTC"),
         InlineKeyboardButton(msg.BTN_CRYPTO_ETH, callback_data="crypto_chart:ETH")],
        [InlineKeyboardButton(msg.BTN_CRYPTO_TRX, callback_data="crypto_chart:TRX"),
         InlineKeyboardButton(msg.BTN_CRYPTO_USDT, callback_data="crypto_chart:USDT")],
        back_row(NAV_MAIN),
    ]
    return InlineKeyboardMarkup(keyboard)


def chart_timeframe_keyboard():
    """Keyboard for selecting chart timeframe."""
    keyboard = [
        [InlineKeyboardButton("7h", callback_data="tf_7h"),
         InlineKeyboardButton("24h", callback_data="tf_24h")],
        [InlineKeyboardButton("7d", callback_data="tf_7d"),
         InlineKeyboardButton("30d", callback_data="tf_30d")],
        [InlineKeyboardButton("6m", callback_data="tf_6m")],
        back_row(NAV_CHARTS),
    ]
    return InlineKeyboardMarkup(keyboard)

def settings_menu_keyboard(notifications_on, notification_flags):
    notif_text = msg.settings_notif_toggle_on() if notifications_on else msg.settings_notif_toggle_off()
    buy_on = "🟢" if notification_flags & NOTIF_BUY else "⚪️"
    sell_on = "🔴" if notification_flags & NOTIF_SELL else "⚪️"
    move_on = "📊" if notification_flags & NOTIF_SIGNIFICANT_MOVE else "⚪️"
    summ_on = "📅" if notification_flags & NOTIF_SUMMARY else "⚪️"
    port_on = "💼" if notification_flags & NOTIF_PORTFOLIO else "⚪️"

    def flag_style(flag):
        return STYLE_SUCCESS if notification_flags & flag else None

    keyboard = [
        # Shows the action: red "turn off" while on, green "turn on" while off.
        [btn(notif_text, "toggle_notif", STYLE_DANGER if notifications_on else STYLE_SUCCESS)],
        [btn(f"{buy_on} {msg.BTN_NOTIF_BUY}", "toggle_notif_buy", flag_style(NOTIF_BUY)),
         btn(f"{sell_on} {msg.BTN_NOTIF_SELL}", "toggle_notif_sell", flag_style(NOTIF_SELL))],
        [btn(f"{move_on} {msg.BTN_NOTIF_MOVE}", "toggle_notif_move", flag_style(NOTIF_SIGNIFICANT_MOVE))],
        [btn(f"{summ_on} {msg.BTN_NOTIF_SUMMARY}", "toggle_notif_summary", flag_style(NOTIF_SUMMARY))],
        [btn(f"{port_on} {msg.BTN_NOTIF_PORTFOLIO}", "toggle_notif_portfolio", flag_style(NOTIF_PORTFOLIO))],
        [btn(msg.BTN_SET_THRESHOLDS, "set_thresholds", STYLE_PRIMARY)],
        back_row(NAV_MAIN),
    ]
    return InlineKeyboardMarkup(keyboard)

def history_menu_keyboard():
    keyboard = [
        [InlineKeyboardButton(msg.BTN_HISTORY_24H, callback_data="history_24h")],
        [InlineKeyboardButton(msg.BTN_HISTORY_7D, callback_data="history_7d")],
        [InlineKeyboardButton(msg.BTN_HISTORY_30D, callback_data="history_30d")],
        back_row(NAV_MAIN),
    ]
    return InlineKeyboardMarkup(keyboard)


def crypto_menu_keyboard():
    keyboard = [
        [btn(msg.BTN_CRYPTO_REFRESH, "crypto_refresh", STYLE_PRIMARY)],
        [
            InlineKeyboardButton(msg.BTN_CRYPTO_BTC, callback_data="crypto_chart:BTC"),
            InlineKeyboardButton(msg.BTN_CRYPTO_ETH, callback_data="crypto_chart:ETH"),
        ],
        [
            InlineKeyboardButton(msg.BTN_CRYPTO_TRX, callback_data="crypto_chart:TRX"),
            InlineKeyboardButton(msg.BTN_CRYPTO_USDT, callback_data="crypto_chart:USDT"),
        ],
        back_row(NAV_MAIN),
    ]
    return InlineKeyboardMarkup(keyboard)


def crypto_chart_timeframe_keyboard(symbol: str):
    keyboard = [
        [
            InlineKeyboardButton(msg.BTN_HISTORY_24H, callback_data=f"crypto_tf:{symbol}:24h"),
            InlineKeyboardButton(msg.BTN_HISTORY_7D, callback_data=f"crypto_tf:{symbol}:7d"),
        ],
        [InlineKeyboardButton(msg.BTN_HISTORY_30D, callback_data=f"crypto_tf:{symbol}:30d")],
        back_row(NAV_CRYPTO),
    ]
    return InlineKeyboardMarkup(keyboard)

def thresholds_menu_keyboard():
    """Keyboard for selecting which threshold to set"""
    keyboard = [
        [btn(msg.BTN_THRESHOLD_BUY, "set_buy_threshold", STYLE_SUCCESS)],
        [btn(msg.BTN_THRESHOLD_SELL, "set_wait_threshold", STYLE_DANGER)],
        [btn(msg.BTN_THRESHOLD_MOVE, "set_significant_move_threshold", STYLE_PRIMARY)],
        back_row(NAV_SETTINGS),
    ]
    return InlineKeyboardMarkup(keyboard)

def chart_fallback_keyboard(back_target=NAV_MAIN):
    """Keyboard with back button after viewing a chart."""
    return kb_back(back_target)

def back_to_previous_menu_keyboard(previous_menu_callback_data):
    """Keyboard with a back button to the previous menu."""
    return kb_back(previous_menu_callback_data)

# ================= COMMANDS =================
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    add_or_update_user(user.id, user.username, user.first_name)
    response = main_menu_text(user.id)
    await update.message.reply_text(response, parse_mode="Markdown", reply_markup=main_menu_keyboard(user.id))
    await audit_log(context, user.id, user.username, "/start", "Sent welcome message and main menu")

async def gold_analysis(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    # Determine user and send initial processing message
    if query:
        user = query.from_user
        user_msg = f"Callback: {query.data}"
        await query.answer()
        processing_msg = await context.bot.send_message(chat_id=query.message.chat_id, text=msg.PROCESSING)
        if not keeps_source(query):
            try:
                await query.delete_message()
            except Exception as e:
                logger.warning(f"Could not delete gold button message: {e}")
    else:
        user = update.effective_user
        user_msg = update.message.text
        processing_msg = await update.message.reply_text(msg.PROCESSING)

    settings = get_user_settings(user.id)
    try:
        try:
            recent = recent_market_prices()
            if recent:
                tala, ounce, usd_toman = recent
                stale = False
            else:
                tala, ounce, usd_toman, stale = await asyncio.to_thread(fetch_current_prices)
            logger.info(
                "Gold analysis prices Tala=%s Ounce=%s USD=%s stale=%s",
                tala,
                ounce,
                usd_toman,
                stale,
            )
        except Exception as e:
            logger.error("No plausible price data for /gold: %s", e)
            raise RuntimeError(msg.ERROR_NO_DATA) from e

        fair, var, verdict, emoji, status = analyze_market(
            tala, usd_toman, ounce,
            settings['buy_threshold'],
            settings['wait_threshold']
        )

        bubble_percentage = 0.0
        if fair > 0:
            bubble_percentage = ((var) / fair) * 100

        trend_info = get_price_history_for_analysis_bot(TREND_HOURS, current_difference=var)
        trend_str = trend_info.get('trend', 'N/A')
        rsi_str = trend_info.get('rsi', 'N/A')
        volatility_str = trend_info.get('volatility', 'N/A')

        # A stale or recent row saved under a new timestamp would later pass as fresh data.
        if not stale and not recent:
            save_price_history(tala, usd_toman, ounce, fair, var)

        silver_per_gram = None
        copper_per_gram = None
        copper_per_kg = None
        silver_per_mesghal = None
        metals_stale = False
        try:
            metals, metals_stale = await asyncio.to_thread(fetch_metals_for_display)
            silver_per_gram = metals.silver_per_gram
            copper_per_gram = metals.copper_per_gram
            copper_per_kg = metals.copper_per_kg
            silver_per_mesghal = metals.silver_per_mesghal
        except Exception:
            logger.warning("Gold analysis: could not load silver/copper prices", exc_info=True)

        stale_note = msg.STALE_DATA_NOTE if stale or metals_stale else ""

        response = msg.gold_analysis_message(
            emoji=emoji,
            analysis_time=datetime.now(TEHRAN_TZ).strftime('%Y-%m-%d %H:%M:%S'),
            tala=tala,
            fair=fair,
            var=var,
            bubble_percentage=bubble_percentage,
            usd_toman=usd_toman,
            ounce=ounce,
            trend_str=trend_str,
            rsi_str=rsi_str,
            volatility_str=volatility_str,
            verdict=verdict,
            stale_note=stale_note,
            trend_hours=TREND_HOURS,
            silver_per_gram=silver_per_gram,
            copper_per_gram=copper_per_gram,
            copper_per_kg=copper_per_kg,
            silver_per_mesghal=silver_per_mesghal,
        )

        # Only the market signal here: the forecast-based one can disagree with it.
        await processing_msg.edit_text(
            response,
            parse_mode="Markdown",
            reply_markup=InlineKeyboardMarkup([
                [btn(msg.BTN_ADVISE, "advise" + KEEP_SUFFIX, STYLE_PRIMARY)],
                back_row(NAV_MAIN),
            ]),
        )

        try:
            await audit_log(context, user.id, user.username, user_msg, f"Gold analysis: {status}, Trend: {trend_str}, Bubble: {bubble_percentage:.2f}%")
        except Exception as e:
            logger.error(f"Failed to log gold_analysis for user {user.id}: {e}")

    except Exception:
        logger.exception("Gold analysis failed")
        await processing_msg.edit_text(msg.ERROR_FETCH, reply_markup=kb_back(NAV_MAIN))


async def _send_outlook(context, chat_id, outlook, *, status: str, stale: bool = False):
    text = msg.outlook_message(outlook, status)
    if stale:
        text += msg.STALE_DATA_NOTE_PLAIN
    chart = None
    try:
        chart = generate_range_chart(daily_history_tail(days=30), outlook)
    except Exception:
        logger.exception("range chart failed")
    if chart:
        await context.bot.send_photo(
            chat_id=chat_id, photo=chart, caption=text, reply_markup=kb_back(NAV_MAIN)
        )
    else:
        await context.bot.send_message(chat_id, text, reply_markup=kb_back(NAV_MAIN))


async def predict_command(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    user = query.from_user if query else update.effective_user
    chat_id = query.message.chat_id if query else update.message.chat_id
    if query:
        await query.answer()
        await delete_message_safe(query.message)
    processing = await context.bot.send_message(chat_id, msg.PROCESSING)
    try:
        try:
            tala, ounce, usd, stale = await asyncio.to_thread(fetch_current_prices)
        except Exception:
            logger.warning("No usable prices for an outlook", exc_info=True)
            await processing.edit_text(msg.ERROR_FETCH, reply_markup=kb_back(NAV_MAIN))
            return
        outlook = await asyncio.to_thread(build_outlook, tala, usd, ounce)
        settings = get_user_settings(user.id)
        status = analyze_market(
            tala, usd, ounce, settings["buy_threshold"], settings["wait_threshold"]
        )[4]
        await delete_message_safe(processing)
        await _send_outlook(context, chat_id, outlook, status=status, stale=stale)
        await audit_log(context, user.id, user.username, "/predict", "Price ranges sent")
    except Exception:
        logger.exception("predict_command failed")
        await processing.edit_text(msg.ERROR_GENERIC, reply_markup=kb_back(NAV_MAIN))

async def setgoal_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    if query:
        await query.answer()
        await delete_message_safe(query.message)
        await context.bot.send_message(
            query.message.chat_id,
            msg.SETGOAL_PROMPT_GOAL,
            parse_mode="Markdown",
            reply_markup=setgoal_goal_keyboard(),
        )
    else:
        await update.message.reply_text(
            msg.SETGOAL_PROMPT_GOAL,
            parse_mode="Markdown",
            reply_markup=setgoal_goal_keyboard(),
        )
    return ASK_SETGOAL_GOAL


async def setgoal_pick_goal(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    goal = query.data.split(":", 1)[1]
    if goal not in GOALS:
        await query.edit_message_text(msg.ERROR_GENERIC, reply_markup=kb_back(NAV_MAIN))
        return ConversationHandler.END
    context.user_data["setgoal_goal"] = goal
    await query.edit_message_text(
        msg.SETGOAL_PROMPT_RISK,
        parse_mode="Markdown",
        reply_markup=setgoal_risk_keyboard(),
    )
    return ASK_SETGOAL_RISK


async def setgoal_pick_risk(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    risk = query.data.split(":", 1)[1]
    goal = context.user_data.get("setgoal_goal")
    if risk not in RISKS or goal not in GOALS:
        await query.edit_message_text(msg.ERROR_GENERIC, reply_markup=kb_back(NAV_MAIN))
        return ConversationHandler.END
    user = query.from_user
    add_or_update_user(user.id, user.username, user.first_name)
    save_user_goal_profile(user.id, goal, risk)
    context.user_data.pop("setgoal_goal", None)
    await query.edit_message_text(
        msg.setgoal_saved(GOAL_LABELS_FA[goal], RISK_LABELS_FA[risk]),
        parse_mode="Markdown",
        reply_markup=InlineKeyboardMarkup([
            [btn(msg.BTN_ADVISE, "advise", STYLE_PRIMARY)],
            back_row(NAV_MAIN),
        ]),
    )
    return ConversationHandler.END


async def advise_command(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    user = query.from_user if query else update.effective_user
    chat_id = query.message.chat_id if query else update.message.chat_id
    if query:
        await query.answer()
        if not keeps_source(query):
            await delete_message_safe(query.message)

    add_or_update_user(user.id, user.username, user.first_name)
    settings = get_user_settings(user.id)
    goal, risk = settings.get("invest_goal"), settings.get("risk_profile")
    if not goal or not risk:
        await context.bot.send_message(
            chat_id, msg.SETGOAL_NEED_GOAL, parse_mode="Markdown",
            reply_markup=InlineKeyboardMarkup([
                [btn(msg.BTN_SETGOAL, "setgoal", STYLE_PRIMARY)],
                back_row(NAV_MAIN),
            ]),
        )
        return

    processing = await context.bot.send_message(chat_id, msg.PROCESSING)
    try:
        try:
            tala, ounce, usd, stale = await asyncio.to_thread(fetch_current_prices)
        except Exception:
            logger.warning("No usable prices for advice", exc_info=True)
            await processing.edit_text(msg.ERROR_FETCH, reply_markup=kb_back(NAV_MAIN))
            return
        outlook = await asyncio.to_thread(build_outlook, tala, usd, ounce)
        # The same verdict as the market analysis, so the two can never disagree.
        status = analyze_market(
            tala, usd, ounce, settings["buy_threshold"], settings["wait_threshold"]
        )[4]
        status = {"BUY": "BUY", "SELL": "SELL"}.get(status, "HOLD")
        goal_fa = GOAL_LABELS_FA.get(goal, goal)
        risk_fa = RISK_LABELS_FA.get(risk, risk)

        portfolio = get_user_portfolio(user.id)
        port_snip = None
        if portfolio:
            port_snip = {
                "gold_grams": portfolio.get("gold_grams"),
                "cash_toman": portfolio.get("cash_toman"),
                "cash_usd": portfolio.get("cash_usd"),
            }

        advice = await get_persian_advice(
            user_goal=goal_fa,
            user_risk=risk_fa,
            outlook=outlook,
            signal=status,
            portfolio=port_snip,
        )
        await delete_message_safe(processing)
        header = msg.advice_header(outlook, status, goal, goal_fa, risk, risk_fa)
        if stale:
            header += msg.STALE_DATA_NOTE
        await context.bot.send_message(
            chat_id, header, parse_mode="Markdown", reply_markup=kb_home()
        )
        # Model-written text is sent plain: stray * or _ would make Telegram reject Markdown.
        chunks = msg.split_message(f"{advice}\n\n⚠️ مسئولیت تصمیم با شماست.")
        for chunk in chunks[:-1]:
            await context.bot.send_message(chat_id, chunk, reply_markup=kb_home())
        await context.bot.send_message(chat_id, chunks[-1], reply_markup=kb_back(NAV_MAIN))
        await audit_log(context, user.id, user.username, "/advise", f"Signal {status}")
    except Exception:
        logger.exception("advise_command failed")
        try:
            await processing.edit_text(msg.ERROR_GENERIC, reply_markup=kb_back(NAV_MAIN))
        except Exception:
            await context.bot.send_message(chat_id, msg.ERROR_GENERIC, reply_markup=kb_back(NAV_MAIN))


async def show_history_menu(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    if query:
        user = query.from_user
        user_msg = f"Callback: {query.data}"
        await open_menu_from_callback(update, context, NAV_HISTORY)
    else:
        user = update.effective_user
        user_msg = "Command: /history"
        await update.message.reply_text(
            msg.HISTORY_MENU, parse_mode="Markdown", reply_markup=history_menu_keyboard()
        )

    try:
        await audit_log(context, user.id, user.username, user_msg, "History menu opened")
    except Exception as e:
        logger.error(f"Failed to log show_history_menu for user {user.id}: {e}")


async def show_chart(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Initiates chart timeframe selection conversation."""
    query = update.callback_query
    context.user_data[STORE_PREV_MENU] = NAV_CHARTS
    context.user_data['requested_chart_type'] = 'gold'
    await query.answer()
    chat_id = query.message.chat_id
    await delete_message_safe(query.message)
    await context.bot.send_message(
        chat_id, msg.CHART_SELECT_GOLD, parse_mode="Markdown", reply_markup=chart_timeframe_keyboard()
    )
    return ASK_CHART_TIMEFRAME

async def show_usd_chart(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Initiates USD chart timeframe selection conversation."""
    query = update.callback_query
    context.user_data[STORE_PREV_MENU] = NAV_CHARTS
    context.user_data['requested_chart_type'] = 'usd'
    await query.answer()
    chat_id = query.message.chat_id
    await delete_message_safe(query.message)
    await context.bot.send_message(
        chat_id, msg.CHART_SELECT_USD, parse_mode="Markdown", reply_markup=chart_timeframe_keyboard()
    )
    return ASK_CHART_TIMEFRAME

async def show_ounce_chart(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Initiates Ounce chart timeframe selection conversation."""
    query = update.callback_query
    context.user_data[STORE_PREV_MENU] = NAV_CHARTS
    context.user_data['requested_chart_type'] = 'ounce'
    await query.answer()
    chat_id = query.message.chat_id
    await delete_message_safe(query.message)
    await context.bot.send_message(
        chat_id, msg.CHART_SELECT_OUNCE, parse_mode="Markdown", reply_markup=chart_timeframe_keyboard()
    )
    return ASK_CHART_TIMEFRAME



async def show_history_chart(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    if query:
        user = query.from_user
        user_msg = f"Callback: {query.data}"
        await query.answer("در حال تولید نمودار تاریخچه...")
    else:
        user = update.effective_user
        user_msg = f"Command: /history with unknown source"

    timeframe = query.data.split('_')[1] if query else None
    if not timeframe:
        error_msg = "❌ خطای زمان‌بندی"
        if query:
            await query.answer(error_msg, show_alert=True)
        else:
            await update.message.reply_text(error_msg, reply_markup=kb_home())
        return

    try:
        now = datetime.now(timezone.utc)
        if timeframe == '24h':
            start_time = (now - timedelta(hours=24)).isoformat()
            caption = "📈 نمودار تاریخچه قیمت (24 ساعت اخیر)"
        elif timeframe == '7d':
            start_time = (now - timedelta(days=7)).isoformat()
            caption = "📊 نمودار تاریخچه قیمت (7 روز اخیر)"
        elif timeframe == '30d':
            start_time = (now - timedelta(days=30)).isoformat()
            caption = "📈 نمودار تاریخچه قیمت (30 روز اخیر)"
        else:
            error_msg = "❌ بازه زمانی نامعتبر"
            if query:
                await query.answer(error_msg, show_alert=True)
            else:
                await update.message.reply_text(error_msg, reply_markup=kb_home())
            return

        end_time = now.isoformat()

        chart = generate_detailed_history_chart(start_time, end_time)

        if chart is None:
            no_data_msg = f"📊 داده‌های کافی برای نمودار {timeframe} وجود ندارد. لطفاً بعداً تلاش کنید."
            if query:
                await query.edit_message_text(no_data_msg, reply_markup=kb_back(NAV_HISTORY))
            else:
                await update.message.reply_text(no_data_msg, reply_markup=kb_back(NAV_HISTORY))
            return

        if query:
            await delete_message_safe(query.message)
            await context.bot.send_photo(
                chat_id=query.message.chat_id,
                photo=chart,
                caption=caption,
                reply_markup=kb_back(NAV_HISTORY),
            )
        else:
            await update.message.reply_photo(photo=chart, caption=caption, reply_markup=kb_home())

        try:
            await audit_log(context, user.id, user.username, user_msg, f"History chart ({timeframe}) sent successfully")
        except Exception as e:
            logger.error(f"Failed to log show_history_chart for user {user.id}: {e}")

    except Exception as e:
        logger.exception("History chart generation failed")
        error_msg = f"❌ خطا در تولید نمودار {timeframe}"
        if query:
            await query.answer(error_msg, show_alert=True)
        else:
            await update.message.reply_text(error_msg, reply_markup=kb_home())


async def _bot_send_with_retry(bot, *, chat_id: int, text: str, reply_markup=None, retries: int = 2):
    """Send message; retry on Telegram network timeout (common with proxychains)."""
    last_err = None
    for attempt in range(retries):
        try:
            return await bot.send_message(
                chat_id=chat_id,
                text=text,
                reply_markup=reply_markup,
            )
        except (telegram.error.TimedOut, telegram.error.NetworkError) as e:
            last_err = e
            logger.warning("Telegram send timeout attempt %s/%s: %s", attempt + 1, retries, e)
            if attempt < retries - 1:
                await asyncio.sleep(1.5)
    raise last_err


async def _bot_edit_with_retry(message, text: str, reply_markup=None, retries: int = 2):
    last_err = None
    for attempt in range(retries):
        try:
            return await message.edit_text(text, reply_markup=reply_markup)
        except (telegram.error.TimedOut, telegram.error.NetworkError) as e:
            last_err = e
            logger.warning("Telegram edit timeout attempt %s/%s: %s", attempt + 1, retries, e)
            if attempt < retries - 1:
                await asyncio.sleep(1.5)
    raise last_err


async def send_crypto_prices(context: ContextTypes.DEFAULT_TYPE, chat_id: int, reply_markup=None):
    """Fetch and send live crypto prices."""
    status_msg = None
    try:
        status_msg = await context.bot.send_message(chat_id, msg.CRYPTO_LOADING)
    except (telegram.error.TimedOut, telegram.error.NetworkError) as e:
        logger.warning("Could not send crypto loading message: %s", e)

    try:
        prices, stale = await asyncio.to_thread(fetch_current_crypto_prices)
    except Exception:
        logger.exception("Crypto price fetch failed")
        err_text = msg.ERROR_FETCH
        markup = reply_markup or kb_back(NAV_MAIN)
        if status_msg:
            try:
                await status_msg.edit_text(err_text, reply_markup=markup)
            except Exception:
                await _bot_send_with_retry(context.bot, chat_id=chat_id, text=err_text, reply_markup=markup)
        else:
            await _bot_send_with_retry(context.bot, chat_id=chat_id, text=err_text, reply_markup=markup)
        return

    missing = [s for s in STAGE1_SYMBOLS if s not in prices]
    fetched_at = datetime.now(TEHRAN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    text = msg.crypto_prices_message(prices, fetched_at, stale=stale, missing=missing or None)
    markup = reply_markup or crypto_menu_keyboard()
    try:
        if status_msg:
            await _bot_edit_with_retry(status_msg, text, reply_markup=markup)
        else:
            await _bot_send_with_retry(context.bot, chat_id=chat_id, text=text, reply_markup=markup)
    except (telegram.error.TimedOut, telegram.error.NetworkError):
        logger.exception("Crypto prices send timed out")
        try:
            if status_msg:
                await status_msg.edit_text(msg.CRYPTO_TELEGRAM_TIMEOUT, reply_markup=markup)
            else:
                await _bot_send_with_retry(
                    context.bot,
                    chat_id=chat_id,
                    text=msg.CRYPTO_TELEGRAM_TIMEOUT,
                    reply_markup=markup,
                )
        except Exception:
            pass


async def crypto_menu(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    """Open crypto hub with live prices."""
    if query:
        user = query.from_user
        await query.answer()
        await delete_message_safe(query.message)
        chat_id = query.message.chat_id
    else:
        user = update.effective_user
        chat_id = update.message.chat_id

    add_or_update_user(user.id, user.username, user.first_name)
    await send_crypto_prices(context, chat_id)


async def crypto_refresh(update: Update, context: ContextTypes.DEFAULT_TYPE, query):
    """Refresh crypto prices in place."""
    await query.answer("در حال به‌روزرسانی...")
    try:
        prices, stale = await asyncio.to_thread(fetch_current_crypto_prices)
    except Exception:
        await query.edit_message_text(msg.ERROR_FETCH, reply_markup=kb_back(NAV_MAIN))
        return

    missing = [s for s in STAGE1_SYMBOLS if s not in prices]
    fetched_at = datetime.now(TEHRAN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    text = msg.crypto_prices_message(prices, fetched_at, stale=stale, missing=missing or None)
    try:
        await query.edit_message_text(text, reply_markup=crypto_menu_keyboard())
    except (telegram.error.TimedOut, telegram.error.NetworkError):
        await query.edit_message_text(msg.CRYPTO_TELEGRAM_TIMEOUT, reply_markup=crypto_menu_keyboard())


async def crypto_chart_menu(update: Update, context: ContextTypes.DEFAULT_TYPE, query):
    """Show timeframe selection for a crypto symbol chart."""
    await query.answer()
    symbol = query.data.split(":", 1)[1]
    if symbol not in STAGE1_SYMBOLS:
        await query.answer(msg.ERROR_INTERNAL, show_alert=True)
        return
    context.user_data["crypto_chart_symbol"] = symbol
    label = msg.CRYPTO_NAMES.get(symbol, ("", symbol))[1]
    await query.edit_message_text(
        f"📈 **نمودار {label} ({symbol})**\n{msg.CRYPTO_SELECT_CHART}",
        parse_mode="Markdown",
        reply_markup=crypto_chart_timeframe_keyboard(symbol),
    )


async def show_crypto_chart(update: Update, context: ContextTypes.DEFAULT_TYPE, query):
    """Generate and send a crypto price chart."""
    await query.answer()
    parts = query.data.split(":")
    if len(parts) != 3:
        await query.answer(msg.ERROR_INTERNAL, show_alert=True)
        return

    symbol, timeframe = parts[1], parts[2]
    if symbol not in STAGE1_SYMBOLS:
        await query.answer(msg.ERROR_INTERNAL, show_alert=True)
        return

    now = datetime.now(timezone.utc)
    if timeframe == "24h":
        start_time = (now - timedelta(hours=24)).isoformat()
        suffix = "(۲۴ ساعت اخیر)"
    elif timeframe == "7d":
        start_time = (now - timedelta(days=7)).isoformat()
        suffix = "(۷ روز اخیر)"
    elif timeframe == "30d":
        start_time = (now - timedelta(days=30)).isoformat()
        suffix = "(۳۰ روز اخیر)"
    else:
        await query.answer("❌ بازه زمانی نامعتبر", show_alert=True)
        return

    end_time = now.isoformat()
    chart = generate_crypto_price_chart(symbol, start_time, end_time)
    caption = msg.chart_caption_crypto(symbol, suffix)

    if chart is None:
        await query.edit_message_text(
            msg.CHART_INSUFFICIENT_DATA,
            reply_markup=kb_back(NAV_CRYPTO),
        )
        return

    await delete_message_safe(query.message)
    await context.bot.send_photo(
        chat_id=query.message.chat_id,
        photo=chart,
        caption=caption,
        reply_markup=kb_back(NAV_CRYPTO),
    )


async def settings_menu(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    if query:
        user = query.from_user
        user_msg = f"Settings accessed via callback: {query.data}"
        await open_menu_from_query(query, context, NAV_SETTINGS)
    elif update and update.callback_query:
        user = update.callback_query.from_user
        user_msg = f"Settings accessed via callback: {update.callback_query.data}"
        await open_menu_from_callback(update, context, NAV_SETTINGS)
    elif update and update.message:
        user = update.effective_user
        user_msg = update.message.text
        settings = get_user_settings(user.id)
        await update.message.reply_text(
            msg.settings_message(settings),
            parse_mode="Markdown",
            reply_markup=settings_menu_keyboard(settings['notifications'], settings['notification_flags']),
        )
    else:
        logger.error("settings_menu called without update or query")
        return

    try:
        settings = get_user_settings(user.id)
        await audit_log(context, user.id, user.username, user_msg, f"Settings accessed. Notifications: {settings['notifications']}, Buy Thresh: {settings['buy_threshold']}, Sell Thresh: {settings['wait_threshold']}, Significant Move Thresh: {settings['significant_move_threshold']}")
    except Exception as e:
        logger.error(f"Failed to log settings_menu for user {user.id}: {e}")

async def toggle_notifications(query, user_id, context):
    settings = get_user_settings(user_id)
    new_value = 0 if settings['notifications'] else 1
    update_user_settings(user_id, notifications=new_value)
    await open_menu_from_query(query, context, NAV_SETTINGS, toast=msg.SETTINGS_SAVED)

async def toggle_notification_flag(query, user_id, flag, context_from_callback):
    settings = get_user_settings(user_id)
    current_flags = settings['notification_flags']
    new_flags = current_flags ^ flag
    update_user_settings(user_id, notification_flags=new_flags)
    await open_menu_from_query(query, context_from_callback, NAV_SETTINGS, toast=msg.NOTIF_FLAG_UPDATED)

async def set_thresholds_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Start the conversation for setting thresholds"""
    await open_menu_from_callback(update, context, NAV_THRESHOLDS)

async def set_threshold_type(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the callback for selecting buy/wait/significant_move threshold to set"""
    query = update.callback_query
    await query.answer()
    user_id = query.from_user.id
    if query.data == "set_buy_threshold":
        context.user_data['setting_threshold'] = 'buy'
        prompt = msg.THRESHOLD_BUY_PROMPT
    elif query.data == "set_wait_threshold":
        context.user_data['setting_threshold'] = 'wait'
        prompt = msg.THRESHOLD_SELL_PROMPT
    elif query.data == "set_significant_move_threshold":
        context.user_data['setting_threshold'] = 'significant_move'
        prompt = msg.THRESHOLD_MOVE_PROMPT
    else:
        await query.edit_message_text(msg.ERROR_INTERNAL, reply_markup=kb_home())
        return ConversationHandler.END
    chat_id = query.message.chat_id
    await delete_message_safe(query.message)
    await context.bot.send_message(
        chat_id, prompt, parse_mode="Markdown", reply_markup=kb_back(NAV_THRESHOLDS)
    )
    return ASK_THRESHOLD_VALUE

async def set_threshold_value(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the message input for the threshold value"""
    user = update.effective_user
    try:
        value = parse_whole_amount(update.message.text)
        if value <= 0:
            await update.message.reply_text(msg.ERROR_POSITIVE_NUMBER, reply_markup=kb_back(NAV_THRESHOLDS))
            return ASK_THRESHOLD_VALUE
        threshold_type = context.user_data.get('setting_threshold')

        if threshold_type == 'buy':
            update_user_settings(user.id, buy_threshold=value)
            success_msg = msg.threshold_saved('buy', value)
        elif threshold_type == 'wait':
            update_user_settings(user.id, wait_threshold=value)
            success_msg = msg.threshold_saved('wait', value)
        elif threshold_type == 'significant_move':
            update_user_settings(user.id, significant_move_threshold=value)
            success_msg = msg.threshold_saved('significant_move', value)
        else:
            success_msg = msg.ERROR_INTERNAL
            logger.warning(f"User {user.id} tried to set threshold without selecting type first.")

        await update.message.reply_text(success_msg, parse_mode="Markdown", reply_markup=kb_back(NAV_SETTINGS))

        # Audit log
        try:
            await audit_log(context, user.id, user.username, f"Set threshold {threshold_type} to {value:,}", success_msg)
        except Exception as e:
            logger.error(f"Failed to log set_threshold_value for user {user.id}: {e}")

    except ValueError:
        await update.message.reply_text(msg.ERROR_INVALID_NUMBER, reply_markup=kb_back(NAV_THRESHOLDS))
        return ASK_THRESHOLD_VALUE

    except Exception:
        logger.exception("Setting threshold value failed")
        await update.message.reply_text(msg.ERROR_GENERIC, reply_markup=kb_back(NAV_THRESHOLDS))

    context.user_data.pop('setting_threshold', None)
    return ConversationHandler.END

async def about_us(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    """Handle the /about command and the 'About Us' button."""
    if query:
        user = query.from_user
        user_msg = f"Callback: {query.data}"
        await open_menu_from_callback(update, context, "about_us")
        await audit_log(context, user.id, user.username, user_msg, "About Us section accessed via button")
    else:
        user = update.effective_user
        user_msg = "/about"
        await update.message.reply_text(
            msg.about_message(USD_CHANNEL_USERNAME, GOLD_CHANNEL_USERNAME, CRYPTO_CHANNEL_USERNAME),
            parse_mode="Markdown",
            reply_markup=kb_back(NAV_MAIN),
        )
        await audit_log(context, user.id, user.username, user_msg, "About Us section accessed via /about command")

async def help_menu(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    if query:
        await open_menu_from_callback(update, context, "help")
    else:
        await update.message.reply_text(
            msg.help_message(), parse_mode="Markdown",
            reply_markup=help_keyboard(update.effective_user.id),
        )
async def handle_chart_timeframe_selection(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handles the callback query for timeframe selection."""
    logger.info(f"handle_chart_timeframe_selection called. Query data: {update.callback_query.data}")
    query = update.callback_query
    await query.answer()

    timeframe_data = query.data
    origin_menu = context.user_data.get(STORE_PREV_MENU, NAV_MAIN)
    now_utc_truncated = datetime.now(timezone.utc).replace(microsecond=0)
    start_time_utc = None
    end_time_utc = now_utc_truncated.isoformat()
    caption_suffix = ""

    if timeframe_data == "tf_7h":
        start_time_utc = (now_utc_truncated - timedelta(hours=7)).isoformat()
        caption_suffix = "(Last 7 Hours)"
    elif timeframe_data == "tf_24h":
        start_time_utc = (now_utc_truncated - timedelta(hours=24)).isoformat()
        caption_suffix = "(Last 24 Hours)"
    elif timeframe_data == "tf_7d":
        start_time_utc = (now_utc_truncated - timedelta(days=7)).isoformat()
        caption_suffix = "(Last 7 Days)"
    elif timeframe_data == "tf_30d":
        start_time_utc = (now_utc_truncated - timedelta(days=30)).isoformat()
        caption_suffix = "(Last 30 Days)"
    elif timeframe_data == "tf_6m":
        start_time_utc = (now_utc_truncated - timedelta(days=30*6)).isoformat()
        caption_suffix = "(Last 6 Months)"
    elif timeframe_data == "cancel_chart":
        return await navigate_back(update, context, NAV_MAIN)
    else:
        await query.edit_message_text(msg.ERROR_INTERNAL, reply_markup=kb_back(origin_menu))
        context.user_data.pop(STORE_PREV_MENU, None)
        context.user_data.pop('requested_chart_type', None)
        return ConversationHandler.END

    chart_type = context.user_data.get('requested_chart_type', 'gold')

    chart = None
    caption = ""
    logger.info(f"Generating chart for type: {chart_type}, timeframe: {timeframe_data}, range (UTC): {start_time_utc} to {end_time_utc}")
    if chart_type == 'gold':
        chart = generate_price_chart_by_timeframe(start_time_utc, end_time_utc)
        caption = msg.chart_caption_gold(caption_suffix)
    elif chart_type == 'usd':
        chart = generate_usd_price_chart_by_timeframe(start_time_utc, end_time_utc)
        caption = msg.chart_caption_usd(caption_suffix)
    elif chart_type == 'ounce':
        chart = generate_ounce_price_chart_by_timeframe(start_time_utc, end_time_utc)
        caption = msg.chart_caption_ounce(caption_suffix)

    if chart:
        logger.info("Chart generated successfully, sending photo.")
        await delete_message_safe(query.message)
        await context.bot.send_photo(
            chat_id=query.message.chat_id,
            photo=chart,
            caption=caption,
            reply_markup=kb_back(origin_menu),
        )
    else:
        logger.info("Chart generation failed (likely insufficient data), sending error message.")
        await query.edit_message_text(
            msg.CHART_INSUFFICIENT_DATA,
            reply_markup=kb_back(origin_menu),
        )

    context.user_data.pop(STORE_PREV_MENU, None)
    context.user_data.pop('requested_chart_type', None)
    logger.info("Ending chart conversation.")
    return ConversationHandler.END


async def cancel_chart_request(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handles the cancel/back button during chart selection."""
    return await navigate_back(update, context, NAV_MAIN)

# ================= CALLBACK HANDLER =================
async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    logger.info(f"button_callback received query  '{query.data}' from user {query.from_user.id}. Conversation might have ended or query not handled by conversation.")

    if query.data.startswith("nav_back:"):
        await navigate_back(update, context)
        return

    if query.data == HOME_DATA:
        await go_home(update, context)
        return

    if query.data.startswith("changelog_"):
        await handle_changelog_callback(update, context)
        return

    if query.data.startswith("admin_") or query.data.startswith("chart_") or query.data.startswith("db_") or query.data.startswith("export_") or query.data.startswith("ml_"):
        await audit_log(context, query.from_user.id, query.from_user.username, f"Callback: {query.data}", f"Admin action initiated: {query.data}")
        await admin_callback_handler(update, context)
        return

    await audit_log(context, query.from_user.id, query.from_user.username, f"Callback: {query.data}", f"Button '{query.data}' pressed")

    if query.data in ("gold", "gold" + KEEP_SUFFIX):
        await gold_analysis(update, context, query)
    elif query.data == "predict":
        await predict_command(update, context, query)
    elif query.data in ("advise", "advise" + KEEP_SUFFIX):
        await advise_command(update, context, query)
    elif query.data == "history_menu":
        await show_history_menu(update, context, query)
    elif query.data.startswith("history_"):
        await show_history_chart(update, context, query)
    elif query.data == "settings":
        await settings_menu(update, context, query)
    elif query.data == "about_us":
        await about_us(update, context, query)
    elif query.data == "help":
        await help_menu(update, context, query)
    elif query.data == "charts_menu":
        await open_menu_from_callback(update, context, NAV_CHARTS)
    elif query.data == "crypto_menu":
        await crypto_menu(update, context, query)
    elif query.data == "crypto_refresh":
        await crypto_refresh(update, context, query)
    elif query.data.startswith("crypto_chart:"):
        await crypto_chart_menu(update, context, query)
    elif query.data.startswith("crypto_tf:"):
        await show_crypto_chart(update, context, query)
    elif query.data == "main_menu":
        await navigate_back(update, context, NAV_MAIN)
    elif query.data == "toggle_notif":
        await toggle_notifications(query, query.from_user.id, context)
    elif query.data.startswith("toggle_notif_"):
        flag_map = {
            "toggle_notif_buy": NOTIF_BUY,
            "toggle_notif_sell": NOTIF_SELL,
            "toggle_notif_move": NOTIF_SIGNIFICANT_MOVE,
            "toggle_notif_summary": NOTIF_SUMMARY,
            "toggle_notif_portfolio": NOTIF_PORTFOLIO,
        }
        flag = flag_map.get(query.data)
        if flag is not None:
            await toggle_notification_flag(query, query.from_user.id, flag, context)
        else:
            logger.warning(f"Unknown toggle flag requested: {query.data}")
    elif query.data == "set_thresholds":
        await set_thresholds_start(update, context)
    elif query.data.startswith("set_") and ("threshold" in query.data):
        await set_threshold_type(update, context)
        return ASK_THRESHOLD_VALUE
    elif query.data == "calc":
        context.user_data['waiting_for_calc'] = True
        await open_menu_from_callback(update, context, "calc")
    else:
        logger.info(f"button_callback: No specific handler found for query data '{query.data}'.")

# ================= PORTFOLIO =================

async def portfolio_show(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    user = query.from_user if query else update.effective_user
    add_or_update_user(user.id, user.username, user.first_name)
    chat_id = query.message.chat_id if query else update.message.chat_id

    if query:
        await delete_message_safe(query.message)

    portfolio = get_user_portfolio(user.id)
    if not portfolio or not user_has_portfolio(user.id):
        await context.bot.send_message(
            chat_id, msg.PORTFOLIO_NOT_SET, parse_mode="Markdown", reply_markup=portfolio_not_set_keyboard()
        )
        return ConversationHandler.END

    try:
        tala_price, usd_toman, crypto_prices, metals, stale = await asyncio.to_thread(fetch_portfolio_market_prices)
    except Exception:
        await context.bot.send_message(
            chat_id, msg.ERROR_FETCH, parse_mode="Markdown", reply_markup=kb_back(NAV_MAIN)
        )
        return ConversationHandler.END

    text = _portfolio_view_message(portfolio, tala_price, usd_toman, crypto_prices, metals, stale)
    await context.bot.send_message(
        chat_id, text, parse_mode="Markdown", reply_markup=portfolio_keyboard()
    )
    return ConversationHandler.END


async def portfolio_entry(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Conversation entry for portfolio button or command."""
    if update.callback_query:
        query = update.callback_query
        await query.answer()
        user = query.from_user
        add_or_update_user(user.id, user.username, user.first_name)
        if user_has_portfolio(user.id):
            return await portfolio_show(update, context, query)
        await delete_message_safe(query.message)
        _clear_portfolio_setup_data(context)
        return await _portfolio_send_step(context, query.message.chat_id, user.id, 0)

    user = update.effective_user
    add_or_update_user(user.id, user.username, user.first_name)
    if user_has_portfolio(user.id):
        return await portfolio_show(update, context)
    _clear_portfolio_setup_data(context)
    return await _portfolio_send_step(context, update.message.chat_id, user.id, 0)


async def portfolio_cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    return await portfolio_entry(update, context)


async def portfolio_update_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    add_or_update_user(user.id, user.username, user.first_name)
    _init_portfolio_update(context, user.id)
    query = update.callback_query
    if query:
        await query.answer()
        await delete_message_safe(query.message)
        return await _portfolio_send_step(context, query.message.chat_id, user.id, 0)
    return await _portfolio_send_step(context, update.message.chat_id, user.id, 0)


def portfolio_setup_back_target(user_id):
    return NAV_PORTFOLIO if user_has_portfolio(user_id) else NAV_MAIN


async def _portfolio_send_step(context, chat_id, user_id, step_index):
    step = PORTFOLIO_SETUP_STEPS[step_index]
    show_current = _portfolio_show_continue(context)
    current = _portfolio_current_for_step(context, step)
    back_target = portfolio_setup_back_target(user_id)
    text = step['prompt'](current, show_current=show_current)
    kb = portfolio_setup_keyboard(back_target, show_continue=show_current, step_id=step['step_id'])
    await context.bot.send_message(chat_id, text, parse_mode="Markdown", reply_markup=kb)
    return step['state']


async def _portfolio_finish_setup(context, chat_id, user_id):
    back_target = portfolio_setup_back_target(user_id)
    if _portfolio_setup_is_empty(context):
        await context.bot.send_message(
            chat_id, msg.PORTFOLIO_EMPTY_ERROR, parse_mode="Markdown",
            reply_markup=InlineKeyboardMarkup([
                [btn(msg.BTN_UPDATE_PORTFOLIO, "portfolio_update", STYLE_PRIMARY)],
                back_row(NAV_MAIN),
            ]),
        )
        _clear_portfolio_setup_data(context)
        return ConversationHandler.END

    try:
        tala_price, usd_toman, crypto_prices, metals, _ = await asyncio.to_thread(fetch_portfolio_market_prices)
    except Exception:
        await context.bot.send_message(chat_id, msg.ERROR_FETCH, reply_markup=kb_back(back_target))
        _clear_portfolio_setup_data(context)
        return ConversationHandler.END

    unpriced = unpriced_assets(
        {
            step['portfolio_key']: context.user_data.get(step['data_key'], 0)
            for step in PORTFOLIO_SETUP_STEPS
        },
        crypto_prices,
        metals,
    )
    if unpriced:
        await context.bot.send_message(
            chat_id, msg.portfolio_prices_unavailable(unpriced), reply_markup=kb_back(back_target)
        )
        _clear_portfolio_setup_data(context)
        return ConversationHandler.END

    save_user_portfolio(
        user_id,
        context.user_data.get('portfolio_gold', 0),
        context.user_data.get('portfolio_silver', 0),
        context.user_data.get('portfolio_copper', 0),
        context.user_data.get('portfolio_toman', 0),
        context.user_data.get('portfolio_usd', 0),
        context.user_data.get('portfolio_btc', 0),
        context.user_data.get('portfolio_eth', 0),
        context.user_data.get('portfolio_trx', 0),
        context.user_data.get('portfolio_usdt', 0),
        tala_price,
        usd_toman,
        crypto_prices,
        metals,
    )
    _clear_portfolio_setup_data(context)

    await context.bot.send_message(
        chat_id, msg.PORTFOLIO_SAVED, parse_mode="Markdown",
        reply_markup=InlineKeyboardMarkup([
            [btn(msg.BTN_PORTFOLIO, "portfolio", STYLE_PRIMARY),
             btn(msg.BTN_SETTINGS, "settings")],
            back_row(NAV_MAIN),
        ]),
    )
    portfolio = get_user_portfolio(user_id)
    if portfolio and user_has_portfolio(user_id):
        try:
            tala_price, usd_toman, crypto_prices, metals, stale = await asyncio.to_thread(fetch_portfolio_market_prices)
            text = _portfolio_view_message(
                portfolio, tala_price, usd_toman, crypto_prices, metals, stale
            )
            await context.bot.send_message(
                chat_id, text, parse_mode="Markdown", reply_markup=portfolio_keyboard()
            )
        except Exception:
            pass
    return ConversationHandler.END


async def _portfolio_advance_from_step(context, chat_id, user_id, step_index):
    next_index = step_index + 1
    if next_index >= len(PORTFOLIO_SETUP_STEPS):
        return await _portfolio_finish_setup(context, chat_id, user_id)
    return await _portfolio_send_step(context, chat_id, user_id, next_index)


async def _portfolio_handle_amount(update, context, step_index):
    step = PORTFOLIO_SETUP_STEPS[step_index]
    user = update.effective_user
    back_target = portfolio_setup_back_target(user.id)
    show_continue = _portfolio_show_continue(context)
    try:
        raw = update.message.text.replace(",", "").strip()
        value = step['parser'](raw)
        if value < 0:
            raise ValueError
    except ValueError:
        await update.message.reply_text(
            msg.ERROR_NON_NEGATIVE,
            reply_markup=portfolio_setup_keyboard(back_target, show_continue, step['step_id']),
        )
        return step['state']

    context.user_data[step['data_key']] = value
    return await _portfolio_advance_from_step(context, update.message.chat_id, user.id, step_index)


async def portfolio_gold_grams(update: Update, context: ContextTypes.DEFAULT_TYPE):
    return await _portfolio_handle_amount(update, context, 0)


async def portfolio_silver_grams(update: Update, context: ContextTypes.DEFAULT_TYPE):
    return await _portfolio_handle_amount(update, context, 1)


async def portfolio_copper_kg(update: Update, context: ContextTypes.DEFAULT_TYPE):
    return await _portfolio_handle_amount(update, context, 2)


async def portfolio_cash_toman(update: Update, context: ContextTypes.DEFAULT_TYPE):
    return await _portfolio_handle_amount(update, context, 3)


async def portfolio_cash_usd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    return await _portfolio_handle_amount(update, context, 4)


async def portfolio_crypto_btc(update: Update, context: ContextTypes.DEFAULT_TYPE):
    return await _portfolio_handle_amount(update, context, 5)


async def portfolio_crypto_eth(update: Update, context: ContextTypes.DEFAULT_TYPE):
    return await _portfolio_handle_amount(update, context, 6)


async def portfolio_crypto_trx(update: Update, context: ContextTypes.DEFAULT_TYPE):
    return await _portfolio_handle_amount(update, context, 7)


async def portfolio_crypto_usdt(update: Update, context: ContextTypes.DEFAULT_TYPE):
    return await _portfolio_handle_amount(update, context, 8)


async def portfolio_keep_current(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    step_id = query.data.split(":", 1)[1]
    step = PORTFOLIO_STEP_BY_ID.get(step_id)
    if not step:
        return ConversationHandler.END
    step_index = PORTFOLIO_SETUP_STEPS.index(step)
    user = query.from_user
    add_or_update_user(user.id, user.username, user.first_name)
    await delete_message_safe(query.message)
    return await _portfolio_advance_from_step(context, query.message.chat_id, user.id, step_index)


async def send_portfolio_daily_report(context: ContextTypes.DEFAULT_TYPE):
    try:
        logger.info("Starting portfolio daily report.")
        tala_price, usd_toman, crypto_prices, metals, _ = await asyncio.to_thread(fetch_portfolio_market_prices)
        users = get_users_with_portfolio_notifications()
        date_str = datetime.now(TEHRAN_TZ).strftime('%Y-%m-%d')
        success_count = 0
        failed_count = 0
        silver_price = metals.silver_per_gram if metals else None
        copper_price_kg = metals.copper_per_kg if metals else None

        for row in users:
            (user_id, gold_grams, silver_grams, copper_kg, cash_toman, cash_usd,
             crypto_btc, crypto_eth, crypto_trx, crypto_usdt,
             baseline_toman, baseline_usd, flags) = row
            if not (flags & NOTIF_PORTFOLIO):
                continue
            portfolio = {
                'gold_grams': gold_grams or 0,
                'silver_grams': silver_grams or 0,
                'copper_kg': copper_kg or 0,
                'cash_toman': cash_toman or 0,
                'cash_usd': cash_usd or 0,
                'crypto_btc': crypto_btc or 0,
                'crypto_eth': crypto_eth or 0,
                'crypto_trx': crypto_trx or 0,
                'crypto_usdt': crypto_usdt or 0,
                'baseline_total_toman': baseline_toman,
                'baseline_total_usd': baseline_usd,
            }
            values = calculate_portfolio_values(
                portfolio, tala_price, usd_toman, crypto_prices, metals
            )
            report = msg.portfolio_daily_report(
                date_str=date_str,
                gold_grams=portfolio['gold_grams'],
                silver_grams=portfolio['silver_grams'],
                copper_kg=portfolio['copper_kg'],
                cash_toman=portfolio['cash_toman'],
                cash_usd=portfolio['cash_usd'],
                crypto_btc=portfolio['crypto_btc'],
                crypto_eth=portfolio['crypto_eth'],
                crypto_trx=portfolio['crypto_trx'],
                crypto_usdt=portfolio['crypto_usdt'],
                crypto_prices=crypto_prices,
                total_toman=values['total_toman'],
                total_usd=values['total_usd'],
                pnl_toman=values['pnl_toman'],
                pnl_pct=values['pnl_pct'],
                tala_price=tala_price,
                usd_toman=usd_toman,
                silver_price=silver_price,
                copper_price_kg=copper_price_kg,
                unpriced=values['unpriced'],
            )
            try:
                await context.bot.send_message(chat_id=user_id, text=report, parse_mode="Markdown", reply_markup=kb_home())
                success_count += 1
                await asyncio.sleep(0.05)
            except Exception as e:
                logger.warning(f"Portfolio daily report failed for user {user_id}: {e}")
                failed_count += 1

        logger.info(f"Portfolio daily report finished. Sent: {success_count}, failed: {failed_count}")
    except Exception:
        logger.exception("Portfolio daily report process failed.")

# ================= CALC CONVERSATION =================
async def calc_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    await update.message.reply_text(msg.CALC_PROMPT, parse_mode="Markdown", reply_markup=kb_back(NAV_MAIN))
    await audit_log(context, user.id, user.username, "/calc", "Started calc conversation")
    return ASK_AMOUNT

async def calc_amount(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    try:
        amount_toman = parse_whole_amount(update.message.text)
        if amount_toman <= 0:
            await update.message.reply_text(msg.ERROR_POSITIVE_NUMBER, reply_markup=kb_back(NAV_MAIN))
            return ASK_AMOUNT

        calc_time_str = datetime.now(TEHRAN_TZ).strftime("%Y-%m-%d %H:%M:%S")

        try:
            metals, stale = await asyncio.to_thread(fetch_metals_for_display)
            # The same gold price /gold shows, when it is available.
            gold_price = metals.gold_per_gram
            try:
                gold_price, _, _, gold_stale = await asyncio.to_thread(fetch_current_prices)
                stale = stale or gold_stale
            except Exception:
                logger.warning("Calc: using the metals channel's gold price", exc_info=True)
            stale_note = msg.STALE_DATA_NOTE if stale else ""
            gold_grams = amount_toman / gold_price
            silver_grams = amount_toman / metals.silver_per_gram
            copper_kg = amount_toman / metals.copper_per_kg
            response = msg.calc_result_multi(
                calc_time_str,
                amount_toman,
                gold_price,
                gold_grams,
                metals.silver_per_gram,
                silver_grams,
                metals.copper_per_kg,
                copper_kg,
                stale_note=stale_note,
            )
        except Exception:
            logger.warning("Calc: metals fetch failed, falling back to gold-only.")
            current_price_per_gram, _, _, stale = await asyncio.to_thread(fetch_current_prices)
            grams = amount_toman / current_price_per_gram
            response = msg.calc_result(
                calc_time_str,
                amount_toman,
                current_price_per_gram,
                grams,
                stale_note=msg.STALE_DATA_NOTE if stale else "",
            )

        await update.message.reply_text(response, parse_mode="Markdown", reply_markup=kb_back(NAV_MAIN))
        context.user_data.pop('waiting_for_calc', None)

        try:
            audit_detail = f"Calc: {amount_toman:,} Toman"
            await audit_log(
                context,
                user.id,
                user.username,
                audit_detail,
                "Calculation successful.",
            )
        except Exception as e:
            logger.error(f"Failed to log calc_amount for user {user.id}: {e}")

    except ValueError:
        await update.message.reply_text(msg.ERROR_INVALID_NUMBER, reply_markup=kb_back(NAV_MAIN))
        return ASK_AMOUNT
    except Exception:
        logger.exception("Calc failed")
        await update.message.reply_text(msg.ERROR_FETCH, reply_markup=kb_back(NAV_MAIN))
        context.user_data.pop('waiting_for_calc', None)
    return ConversationHandler.END

async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle regular text messages - check if waiting for calc input or threshold value, otherwise log as unhandled text"""
    user = update.effective_user
    user_text = update.message.text

    if context.user_data.get('awaiting_changelog_edit'):
        return await changelog_edit_receive(update, context)
    if context.user_data.get('waiting_for_calc'):
        return await calc_amount(update, context)
    elif context.user_data.get('setting_threshold'):
        return await set_threshold_value(update, context)
    else:
        # Only the length: free text can hold anything the user did not mean to share.
        await audit_log(context, user.id, user.username, f"Text Message ({len(user_text or '')} chars)", "Received text message outside of a conversation. Ignored.")

# ================= ADMIN COMMANDS =================
def is_admin(user_id):
    return user_id in ADMIN_IDS

def admin_keyboard():
    """Admin main menu keyboard"""
    keyboard = [
        [InlineKeyboardButton(msg.BTN_ADMIN_STATS, callback_data="admin_stats"),
         InlineKeyboardButton(msg.BTN_ADMIN_USERS, callback_data="admin_users")],
        [InlineKeyboardButton(msg.BTN_ADMIN_PRICES, callback_data="admin_prices"),
         InlineKeyboardButton(msg.BTN_ADMIN_CHARTS, callback_data="admin_charts")],
        [InlineKeyboardButton(msg.BTN_ADMIN_DB, callback_data="admin_db"),
         InlineKeyboardButton(msg.BTN_ADMIN_EXPORT, callback_data="admin_export")],
        [btn(msg.BTN_ADMIN_BROADCAST, "admin_broadcast_menu", STYLE_PRIMARY)],
        [btn(msg.BTN_ADMIN_CHANGELOG, "admin_changelog", STYLE_PRIMARY),
         btn(msg.BTN_ADMIN_ML, "admin_ml", STYLE_PRIMARY)],
        [btn(msg.BTN_ADMIN_HEALTH, "admin_health_check", STYLE_SUCCESS)],
        back_row(NAV_MAIN),
    ]
    return InlineKeyboardMarkup(keyboard)


def admin_ml_keyboard():
    keyboard = [
        [InlineKeyboardButton(msg.BTN_ADMIN_ML_STATUS, callback_data="ml_status")],
        [InlineKeyboardButton(msg.BTN_ADMIN_ML_METRICS, callback_data="ml_metrics")],
        [InlineKeyboardButton(msg.BTN_ADMIN_ML_HISTORY, callback_data="ml_history")],
        [InlineKeyboardButton(msg.BTN_ADMIN_ML_PREDICT, callback_data="ml_predict_test")],
        [btn(msg.BTN_ADMIN_ML_TRAIN, "ml_train", STYLE_SUCCESS)],
        [btn(msg.BTN_ADMIN_ML_CLEAR, "ml_clear_ask", STYLE_DANGER)],
        back_row(NAV_ADMIN),
    ]
    return InlineKeyboardMarkup(keyboard)


def admin_ml_clear_confirm_keyboard():
    return InlineKeyboardMarkup([
        [btn(msg.BTN_CONFIRM_CLEAR, "ml_clear_confirm", STYLE_DANGER)],
        [btn(msg.BTN_ABORT, "admin_ml")],
        back_row(NAV_ADMIN_ML),
    ])

def admin_charts_keyboard():
    """Admin charts menu keyboard"""
    keyboard = [
        [btn(msg.BTN_ADMIN_CHART_PRICE, "chart_price_24h")],
        [btn(msg.BTN_ADMIN_CHART_DIFF, "chart_diff_7d")],
        [btn(msg.BTN_ADMIN_CHART_USERS, "chart_users_30d")],
        back_row(NAV_ADMIN),
    ]
    return InlineKeyboardMarkup(keyboard)

def admin_db_keyboard(*, show_outlier_delete: bool = False):
    """Admin database management keyboard"""
    keyboard = [
        [InlineKeyboardButton(msg.BTN_DB_OUTLIERS_SCAN, callback_data="db_outliers_scan")],
    ]
    if show_outlier_delete:
        keyboard.append(
            [btn(msg.BTN_DB_OUTLIERS_DELETE, "db_outliers_confirm", STYLE_DANGER)]
        )
    keyboard.extend([
        [btn(msg.BTN_DB_COMPACT, "db_clean_old", STYLE_DANGER)],
        [btn(msg.BTN_DB_INFO, "db_info")],
        back_row(NAV_ADMIN),
    ])
    return InlineKeyboardMarkup(keyboard)

def admin_db_clean_confirm_keyboard():
    return InlineKeyboardMarkup([
        [btn(msg.BTN_CONFIRM_COMPACT, "db_clean_old_confirm", STYLE_DANGER)],
        [btn(msg.BTN_ABORT, "admin_db")],
        home_row(),
    ])

def admin_export_keyboard():
    """Admin export data keyboard"""
    keyboard = [
        [btn(msg.BTN_EXPORT_USERS, "export_users")],
        [btn(msg.BTN_EXPORT_PRICES_7, "export_prices_7")],
        [btn(msg.BTN_EXPORT_PRICES_30, "export_prices_30")],
        [btn(msg.BTN_EXPORT_CRYPTO_7, "export_crypto_7")],
        [btn(msg.BTN_EXPORT_CRYPTO_30, "export_crypto_30")],
        back_row(NAV_ADMIN),
    ]
    return InlineKeyboardMarkup(keyboard)

def admin_broadcast_menu_keyboard():
    """Admin broadcast menu keyboard"""
    keyboard = [
        [btn(msg.BTN_BROADCAST_GENERAL, "admin_broadcast_general", STYLE_PRIMARY)],
        [btn(msg.BTN_BROADCAST_TARGETED, "admin_broadcast_targeted", STYLE_PRIMARY)],
        back_row(NAV_ADMIN),
    ]
    return InlineKeyboardMarkup(keyboard)

async def admin_menu(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    """Show admin main menu"""
    if query:
        user = query.from_user
        user_msg = f"Callback: {query.data}" 
    else:
        user = update.effective_user
        user_msg = "Command: /admin"
    if not is_admin(user.id):
        if query:
            await query.answer(msg.ERROR_ACCESS_DENIED, show_alert=True)
        else:
            await update.message.reply_text(msg.ERROR_ACCESS_DENIED, reply_markup=kb_home())
        return

    response = msg.ADMIN_PANEL
    if query:
        chat_id = query.message.chat_id
        user = query.from_user
        await delete_message_safe(query.message)
        await show_menu(context, chat_id, NAV_ADMIN, user)
    else:
        await update.message.reply_text(response, parse_mode="Markdown", reply_markup=admin_keyboard())

    try:
        await audit_log(context, user.id, user.username, user_msg, f"Admin panel accessed. Admin: {user.id}")
    except Exception as e:
        logger.error(f"Failed to log admin_menu for user {user.id}: {e}")

def crypto_health_line(prices: dict) -> str:
    """✅ only when every symbol has a Toman price."""
    parts = []
    complete = True
    for symbol in STAGE1_SYMBOLS:
        toman = (prices.get(symbol) or {}).get("toman")
        if toman:
            parts.append(f"{symbol}: {int(toman):,}")
        else:
            complete = False
            parts.append(f"{symbol}: missing")
    return f"{'✅' if complete else '⚠️'} ارز دیجیتال: " + ", ".join(parts)


def freshness_problem_lines(problems: dict) -> list[str]:
    return [
        f"{source}: {'هرگز ذخیره نشده' if age is None else f'{age} ساعت پیش'}"
        for source, age in problems.items()
    ]


async def admin_health_check(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    """Admin health check command"""
    if query:
        user = query.from_user
    else:
        user = update.effective_user
    if not is_admin(user.id):
        if query:
            await query.answer(msg.ERROR_ACCESS_DENIED, show_alert=True)
        else:
            await update.message.reply_text(msg.ERROR_ACCESS_DENIED, reply_markup=kb_home())
        return

    health_status = []
    try:
        with db_session() as conn:
            c = conn.cursor()
            c.execute('SELECT 1')
        health_status.append("✅ دیتابیس: قابل دسترسی")
    except Exception as e:
        health_status.append(f"❌ دیتابیس: خطا - {md(e)}")

    try:
        tala, ounce = await asyncio.to_thread(fetch_and_parse_gold)
        usd_toman, usd_stale = await asyncio.to_thread(fetch_usd_with_freshness)
        if usd_stale:
            health_status.append(
                f"⚠️ جذب داده: دلار زنده دریافت نشد، از دیتابیس (USD: {usd_toman:.0f}, Gold: {tala}, Ounce: {ounce})"
            )
        else:
            health_status.append(f"✅ جذب داده: موفق (USD: {usd_toman:.0f}, Gold: {tala}, Ounce: {ounce})")
    except Exception as e:
        health_status.append(f"❌ جذب داده: خطا - {md(e)}")

    try:
        crypto_prices = await asyncio.to_thread(fetch_crypto_prices, last_plausible_usd_from_db())
        health_status.append(crypto_health_line(crypto_prices))
    except Exception as e:
        health_status.append(f"❌ ارز دیجیتال: خطا - {md(e)}")

    for problem in freshness_problem_lines(data_freshness_problems(STAGE1_SYMBOLS)):
        health_status.append(f"⚠️ داده قدیمی: {problem}")

    try:
        if models_ready():
            metrics = backtest_summary()
            health_status.append("✅ مدل پیش‌بینی: آماده")
            health_status.append(msg.model_metrics_message(metrics))
        else:
            health_status.append("⚠️ مدل پیش‌بینی: آموزش ندیده (python train_models.py)")
    except Exception as e:
        health_status.append(f"❌ مدل پیش‌بینی: خطا - {md(e)}")

    try:
        if PRIVATE_CHANNEL_ID:
            await context.bot.send_message(chat_id=PRIVATE_CHANNEL_ID, text="🧪 Health Check Ping")
            health_status.append(f"✅ کانال لاگ: قابل دسترسی ({md(PRIVATE_CHANNEL_ID)})")
        else:
            health_status.append("❌ کانال لاگ: تنظیم نشده (PRIVATE_CHANNEL_ID)")
    except Exception as e:
        health_status.append(f"❌ کانال لاگ: خطا - {md(e)}")

    response = "🔍 **چک سلامت ربات**\n" + "\n".join(health_status)

    if query:
        try:
            await query.edit_message_text(response, parse_mode="Markdown", reply_markup=admin_keyboard())
        except telegram.error.BadRequest as e:
            if "Message is not modified" in str(e):
                logger.info("Health check message was not modified, ignoring.")
                await query.answer("Health check run, no changes to display.")
            else:
                raise
    else:
        await update.message.reply_text(response, parse_mode="Markdown", reply_markup=admin_keyboard())

    try:
        await audit_log(context, user.id, user.username, "Command: /health" if not query else f"Callback: {query.data}", f"Health check performed. Status: {health_status[0]}")
    except Exception as e:
        logger.error(f"Failed to log admin_health_check for user {user.id}: {e}")

async def test_audit(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Test audit logging - admin only"""
    if not is_admin(update.effective_user.id):
        await update.message.reply_text("❌ شما دسترسی ندارید", reply_markup=kb_home())
        return
    user = update.effective_user
    user_msg = "Command: /test_audit"
    if not PRIVATE_CHANNEL_ID:
        await update.message.reply_text(
            "❌ **خطا در تنظیمات**\n"
            "PRIVATE\\_CHANNEL\\_ID تنظیم نشده است.\n"
            "لطفاً آن را در فایل .env تنظیم کنید.",
            parse_mode="Markdown",
            reply_markup=kb_home(),
        )
        return

    test_msg = (
        "🧪 **تست ارسال لاگ**\n"
        f"👤 ادمین: {md(user.username)} ({user.id})\n"
        f"⏰ زمان: {datetime.now(TEHRAN_TZ).strftime('%Y-%m-%d %H:%M:%S')}\n"
        "این یک پیام تست است."
    )
    try:
        await context.bot.send_message(
            chat_id=PRIVATE_CHANNEL_ID,
            text=test_msg,
            parse_mode="Markdown"
        )
        await update.message.reply_text(
            "✅ **تست موفق**\n"
            f"پیام با موفقیت به کانال {md(PRIVATE_CHANNEL_ID)} ارسال شد.\n"
            "لاگ‌ها باید کار کنند.",
            parse_mode="Markdown",
            reply_markup=kb_home(),
        )
        await audit_log(context, user.id, user.username, user_msg, "Audit log test successful")
    except Exception as e:
        await update.message.reply_text(
            f"❌ **تست ناموفق**\n"
            f"خطا: {md(e)}\n"
            "**راهنمای رفع مشکل:**\n"
            "1. مطمئن شوید PRIVATE\\_CHANNEL\\_ID صحیح است\n"
            "2. ربات باید ادمین کانال باشد\n"
            "3. ID کانال باید با - شروع شود (مثلاً -1001234567890)\n"
            "4. برای گرفتن ID کانال، پیامی را forward کنید به @userinfobot",
            parse_mode="Markdown",
            reply_markup=kb_home(),
        )
        await audit_log(context, user.id, user.username, user_msg, f"Audit log test failed: {e}")

async def admin_stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_admin(update.effective_user.id):
        await update.message.reply_text("❌ شما دسترسی ندارید", reply_markup=kb_home())
        return
    user = update.effective_user
    user_msg = "Command: /stats"
    user_count = get_user_count()
    with db_session() as conn:
        c = conn.cursor()
        c.execute('SELECT COUNT(*) FROM users WHERE notifications = 1')
        notif_count = c.fetchone()[0]
        c.execute('SELECT COUNT(*) FROM price_history')
        history_count = c.fetchone()[0]

    response = (
        "📊 **آمار کلی ربات**\n"
        f"👥 تعداد کاربران: {user_count}\n"
        f"🔔 اعلان فعال: {notif_count}\n"
        f"📈 رکوردهای قیمت: {history_count}\n"
    )
    await update.message.reply_text(response, parse_mode="Markdown", reply_markup=admin_keyboard())

    await audit_log(context, user.id, user.username, user_msg, f"Admin stats requested. Users: {user_count}, Active Notifs: {notif_count}, History: {history_count}")

async def admin_callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle admin panel callbacks"""
    query = update.callback_query
    user = query.from_user
    user_action = f"Callback: {query.data}" 

    if not is_admin(query.from_user.id):
        await query.answer("❌ شما دسترسی ندارید", show_alert=True)
        await audit_log(context, user.id, user.username, user_action, "Unauthorized admin access attempt")
        return

    await query.answer()

    await audit_log(context, user.id, user.username, user_action, f"Admin action: {query.data}")

    if query.data == "admin_menu":
        await admin_menu(update, context, query)
    elif query.data == "admin_changelog":
        await admin_changelog_manual(update, context, query)
    elif query.data == "admin_ml":
        chat_id = query.message.chat_id
        await delete_message_safe(query.message)
        await show_menu(context, chat_id, NAV_ADMIN_ML, user)
    elif query.data == "ml_status":
        info = model_artifact_info()
        await query.edit_message_text(
            msg.admin_ml_status_message(info),
            parse_mode="Markdown",
            reply_markup=admin_ml_keyboard(),
        )
    elif query.data == "ml_metrics":
        metrics = backtest_summary()
        text = msg.model_metrics_message(metrics)
        text = msg.range_health_lines(await asyncio.to_thread(health_report)) + "\n\n" + text
        try:
            from predictor import backtest_summary_full
            full = backtest_summary_full()
        except Exception:
            full = {}
        meta = (full or {}).get("_meta") or {}
        if meta:
            text += (
                f"\n\n⏱ زمان آموزش: {meta.get('trained_at', '—')}\n"
                f"⏳ مدت: {meta.get('duration_sec', 0):.1f}s\n"
                f"👤 منبع: `{meta.get('triggered_by', '—')}`\n"
                f"📦 نمونه‌ها: {meta.get('daily_samples', '—')} | ویژگی: {meta.get('feature_count', '—')}"
            )
        await query.edit_message_text(text, parse_mode="Markdown", reply_markup=admin_ml_keyboard())
    elif query.data == "ml_history":
        entries = get_training_history(limit=8)
        await query.edit_message_text(
            msg.admin_ml_history_message(entries),
            parse_mode="Markdown",
            reply_markup=admin_ml_keyboard(),
        )
    elif query.data == "ml_predict_test":
        if not models_ready():
            await query.edit_message_text(
                msg.PREDICT_MODELS_MISSING, parse_mode="Markdown", reply_markup=admin_ml_keyboard()
            )
        else:
            await query.edit_message_text(msg.PROCESSING, reply_markup=admin_ml_keyboard())
            try:
                tala, ounce, usd = await asyncio.to_thread(fetch_live_gold_usd)
            except Exception:
                tala = ounce = usd = None
            prediction = predict_future(live_tala=tala, live_usd=usd, live_ounce=ounce)
            await query.edit_message_text(
                msg.predict_message(prediction) if prediction.get("model_ready") else msg.PREDICT_MODELS_MISSING,
                parse_mode="Markdown",
                reply_markup=admin_ml_keyboard(),
            )
    elif query.data == "ml_train":
        status = get_training_status()
        if status.get("state") == "running":
            await query.edit_message_text(
                msg.ADMIN_ML_TRAIN_BUSY, parse_mode="Markdown", reply_markup=admin_ml_keyboard()
            )
        else:
            await query.edit_message_text(msg.ADMIN_ML_TRAINING, reply_markup=admin_ml_keyboard())
            try:
                # Run in thread so event loop stays responsive for long fits
                metrics = await asyncio.to_thread(train_and_save, triggered_by=f"admin:{user.id}")
                text = msg.ADMIN_ML_TRAIN_DONE + "\n\n" + msg.model_metrics_message(
                    {k: v for k, v in metrics.items() if k != "_meta"}
                )
                await query.edit_message_text(text, parse_mode="Markdown", reply_markup=admin_ml_keyboard())
            except TrainingBusyError:
                await query.edit_message_text(
                    msg.ADMIN_ML_TRAIN_BUSY, parse_mode="Markdown", reply_markup=admin_ml_keyboard()
                )
            except Exception:
                logger.exception("Admin retrain failed")
                await query.edit_message_text(
                    msg.ADMIN_ML_TRAIN_FAIL,
                    parse_mode="Markdown",
                    reply_markup=admin_ml_keyboard(),
                )
    elif query.data == "ml_clear_ask":
        await query.edit_message_text(
            msg.ADMIN_ML_CLEAR_CONFIRM,
            parse_mode="Markdown",
            reply_markup=admin_ml_clear_confirm_keyboard(),
        )
    elif query.data == "ml_clear_confirm":
        deleted = clear_models()
        await query.edit_message_text(
            msg.ADMIN_ML_CLEARED + (f"\nحذف‌شده: {', '.join(deleted)}" if deleted else "\n(چیزی برای حذف نبود)"),
            parse_mode="Markdown",
            reply_markup=admin_ml_keyboard(),
        )
    elif query.data == "admin_health_check":
        await admin_health_check(update, context, query)
    elif query.data == "admin_stats":
        user_count = get_user_count()
        recent_users = get_recent_users(7)
        with db_session() as conn:
            c = conn.cursor()
            c.execute('SELECT COUNT(*) FROM users WHERE notifications = 1')
            notif_count = c.fetchone()[0]
            c.execute('SELECT COUNT(*) FROM price_history')
            history_count = c.fetchone()[0]
        db_size = get_db_size()

        response = (
            "📊 **آمار کلی ربات**\n"
            f"👥 کل کاربران: {user_count}\n"
            f"🆕 کاربران جدید (7 روز): {recent_users}\n"
            f"🔔 اعلان فعال: {notif_count}\n"
            f"📈 رکوردهای قیمت: {history_count}\n"
            f"💾 حجم دیتابیس: {db_size:.2f} MB"
        )
        await query.edit_message_text(response, parse_mode="Markdown", reply_markup=admin_keyboard())

    elif query.data == "admin_users":
        user_count = get_user_count()
        recent_7d = get_recent_users(7)
        recent_30d = get_recent_users(30)
        with db_session() as conn:
            c = conn.cursor()
            c.execute('SELECT COUNT(*) FROM users WHERE notifications = 1')
            notif_on = c.fetchone()[0]
            c.execute('SELECT COUNT(*) FROM users WHERE notifications = 0')
            notif_off = c.fetchone()[0]

        response = (
            "👥 **آمار کاربران**\n"
            f"📊 کل کاربران: {user_count}\n"
            f"🆕 عضو شده 7 روز اخیر: {recent_7d}\n"
            f"🆕 عضو شده 30 روز اخیر: {recent_30d}\n"
            f"🔔 اعلان فعال: {notif_on}\n"
            f"🔕 اعلان غیرفعال: {notif_off}\n"
            f"📊 نرخ فعال‌سازی: {(notif_on/user_count*100) if user_count > 0 else 0:.1f}%"
        )
        await query.edit_message_text(response, parse_mode="Markdown", reply_markup=admin_keyboard())

    elif query.data == "admin_prices":
        stats = get_price_stats()
        if stats['latest']:
            latest_price, latest_fair, latest_diff, latest_time, latest_source = stats['latest']
            response = (
                "💰 **آمار قیمت‌ها**\n"
                f"**آخرین قیمت (منبع: {latest_source}):**\n"
                f"🏷 بازار: {latest_price:,} تومان\n"
                f"⚖️ منصفانه: {int(latest_fair):,} تومان\n"
                f"📊 اختلاف: {int(latest_diff):,} تومان\n"
                f"⏰ زمان: {latest_time}\n"
            )
            if stats['avg_24h'][0]:
                avg_market, avg_fair, avg_diff = stats['avg_24h']
                response += (
                    f"**میانگین 24 ساعت:**\n"
                    f"🏷 بازار: {int(avg_market):,} تومان\n"
                    f"⚖️ منصفانه: {int(avg_fair):,} تومان\n"
                    f"📊 اختلاف: {int(avg_diff):,} تومان\n"
                )
            if stats['minmax_24h'][0]:
                min_price, max_price = stats['minmax_24h']
                response += (
                    f"**محدوده 24 ساعت:**\n"
                    f"⬇️ کمترین: {min_price:,} تومان\n"
                    f"⬆️ بیشترین: {max_price:,} تومان\n"
                    f"📊 نوسان: {max_price - min_price:,} تومان"
                )
        else:
            response = "💰 **آمار قیمت‌ها**\nداده‌ای موجود نیست."

        latest_crypto = get_latest_crypto_prices()
        if latest_crypto:
            response += "\n\n**آخرین قیمت ارزهای دیجیتال:**\n"
            for symbol in STAGE1_SYMBOLS:
                entry = latest_crypto.get(symbol)
                if entry and entry.get("toman"):
                    src = entry.get("source", "")
                    response += f"• {symbol}: {int(entry['toman']):,} تومان ({src})\n"

        await query.edit_message_text(response, parse_mode="Markdown", reply_markup=admin_keyboard())

    elif query.data == "admin_charts":
        chat_id = query.message.chat_id
        user = query.from_user
        await delete_message_safe(query.message)
        await show_menu(context, chat_id, NAV_ADMIN_CHARTS, user)
    elif query.data == "chart_price_24h":
        await query.edit_message_text("⏳ در حال تولید نمودار...")
        chart = generate_price_chart()
        if chart:
            await context.bot.send_photo(
                chat_id=query.message.chat_id,
                photo=chart,
                caption="📈 نمودار مقایسه قیمت (24 ساعت اخیر)",
                reply_markup=kb_home()
            )
            await query.message.reply_text("نمودار ارسال شد", reply_markup=admin_charts_keyboard())
        else:
            await query.edit_message_text(
                "❌ داده کافی برای نمودار وجود ندارد",
                reply_markup=admin_charts_keyboard()
            )
    elif query.data == "chart_diff_7d":
        await query.edit_message_text("⏳ در حال تولید نمودار...")
        chart = generate_price_difference_chart(7)
        if chart:
            await context.bot.send_photo(
                chat_id=query.message.chat_id,
                photo=chart,
                caption="📊 نمودار اختلاف قیمت (7 روز اخیر)",
                reply_markup=kb_home()
            )
            await query.message.reply_text("نمودار ارسال شد", reply_markup=admin_charts_keyboard())
        else:
            await query.edit_message_text(
                "❌ داده کافی برای نمودار وجود ندارد",
                reply_markup=admin_charts_keyboard()
            )
    elif query.data == "chart_users_30d":
        await query.edit_message_text("⏳ در حال تولید نمودار...")
        chart = generate_user_growth_chart(30)
        if chart:
            await context.bot.send_photo(
                chat_id=query.message.chat_id,
                photo=chart,
                caption="👥 نمودار رشد کاربران (30 روز اخیر)",
                reply_markup=kb_home()
            )
            await query.message.reply_text("نمودار ارسال شد", reply_markup=admin_charts_keyboard())
        else:
            await query.edit_message_text(
                "❌ داده کافی برای نمودار وجود ندارد",
                reply_markup=admin_charts_keyboard()
            )
    elif query.data == "admin_db":
        chat_id = query.message.chat_id
        user = query.from_user
        await delete_message_safe(query.message)
        await show_menu(context, chat_id, NAV_ADMIN_DB, user)
    elif query.data == "db_clean_old":
        redundant = count_redundant_price_rows(PRICE_DOWNSAMPLE_AFTER_DAYS)
        await query.edit_message_text(
            f"🗑 **فشرده‌سازی تاریخچه قدیمی‌تر از {PRICE_DOWNSAMPLE_AFTER_DAYS} روز**\n"
            f"{redundant} رکورد حذف می‌شود.\n"
            "قیمت اول، آخر، بیشترین و کمترین هر روز برای نمودار و آموزش مدل نگه داشته می‌شود.",
            parse_mode="Markdown",
            reply_markup=admin_db_clean_confirm_keyboard() if redundant else admin_db_keyboard(),
        )
    elif query.data == "db_clean_old_confirm":
        deleted = downsample_old_price_history(PRICE_DOWNSAMPLE_AFTER_DAYS)
        await query.edit_message_text(
            f"✅ {deleted} رکورد حذف شد.",
            reply_markup=admin_db_keyboard(),
        )
        await audit_log(context, user.id, user.username, "db_clean_old_confirm", f"deleted={deleted}")
    elif query.data == "db_outliers_scan":
        if not is_admin(query.from_user.id):
            await query.answer(msg.ERROR_ACCESS_DENIED, show_alert=True)
            return
        await query.answer("در حال بررسی…")
        await query.edit_message_text("⏳ در حال اسکن `price_history`…", parse_mode="Markdown")
        outliers = await asyncio.to_thread(detect_price_outliers)
        context.user_data["price_outlier_ids"] = [o.row_id for o in outliers]
        summary = format_outlier_summary(outliers)
        if outliers:
            summary += "\n\nبرای حذف، دکمه **حذف قیمت‌های پرت** را بزنید؛ سپس آموزش مجدد مدل."
        await query.edit_message_text(
            summary,
            parse_mode="Markdown",
            reply_markup=admin_db_keyboard(show_outlier_delete=bool(outliers)),
        )
        await audit_log(
            context,
            query.from_user.id,
            query.from_user.username,
            "db_outliers_scan",
            f"found={len(outliers)}",
        )
    elif query.data == "db_outliers_confirm":
        if not is_admin(query.from_user.id):
            await query.answer(msg.ERROR_ACCESS_DENIED, show_alert=True)
            return
        ids = context.user_data.get("price_outlier_ids") or []
        if not ids:
            await query.answer("ابتدا «یافتن قیمت‌های پرت» را بزنید.", show_alert=True)
            return
        deleted = await asyncio.to_thread(delete_price_outliers, None, ids)
        context.user_data.pop("price_outlier_ids", None)
        await query.edit_message_text(
            f"✅ **{deleted}** ردیف پرت حذف شد.\n"
            "برای به‌روز بودن پیش‌بینی، یک بار **آموزش مجدد مدل** را اجرا کنید.",
            parse_mode="Markdown",
            reply_markup=admin_db_keyboard(),
        )
        await audit_log(
            context,
            query.from_user.id,
            query.from_user.username,
            "db_outliers_delete",
            f"deleted={deleted}",
        )
    elif query.data == "db_info":
        db_size = get_db_size()
        with db_session() as conn:
            c = conn.cursor()
            c.execute('SELECT COUNT(*) FROM users')
            user_count = c.fetchone()[0]
            c.execute('SELECT COUNT(*) FROM price_history')
            price_count = c.fetchone()[0]
            c.execute('SELECT MIN(timestamp), MAX(timestamp) FROM price_history')
            date_range = c.fetchone()

        response = (
            "📊 **اطلاعات دیتابیس**\n"
            f"💾 حجم: {db_size:.2f} MB\n"
            f"📁 مسیر: {md(resolve_db_path())}\n"
            f"**جداول:**\n"
            f"👥 Users: {user_count} رکورد\n"
            f"💰 Price History: {price_count} رکورد\n"
        )
        if date_range[0]:
            response += f"📅 بازه زمانی: {md(date_range[0])} تا {md(date_range[1])}"

        await query.edit_message_text(response, parse_mode="Markdown", reply_markup=admin_db_keyboard())

    elif query.data == "admin_export":
        chat_id = query.message.chat_id
        user = query.from_user
        await delete_message_safe(query.message)
        await show_menu(context, chat_id, NAV_ADMIN_EXPORT, user)
    elif query.data == "export_users":
        await query.answer("در حال آماده‌سازی...")
        csv_data = export_users_to_csv()
        from io import BytesIO
        file = BytesIO(csv_data.encode('utf-8'))
        file.name = f"users_{datetime.now(TEHRAN_TZ).strftime('%Y%m%d_%H%M%S')}.csv"
        await context.bot.send_document(
            chat_id=query.message.chat_id,
            document=file,
            filename=file.name,
            caption="📊 خروجی لیست کاربران",
            reply_markup=kb_home()
        )
        await query.message.reply_text("✅ فایل ارسال شد", reply_markup=admin_export_keyboard())
    elif query.data.startswith("export_prices_"):
        days = int(query.data.split("_")[-1])
        await query.answer("در حال آماده‌سازی...")
        csv_data = export_price_history_to_csv(days)
        from io import BytesIO
        file = BytesIO(csv_data.encode('utf-8'))
        file.name = f"prices_{days}d_{datetime.now(TEHRAN_TZ).strftime('%Y%m%d_%H%M%S')}.csv"
        await context.bot.send_document(
            chat_id=query.message.chat_id,
            document=file,
            filename=file.name,
            caption=f"💰 خروجی قیمت‌ها ({days} روز اخیر)",
            reply_markup=kb_home()
        )
        await query.message.reply_text("✅ فایل ارسال شد", reply_markup=admin_export_keyboard())
    elif query.data.startswith("export_crypto_"):
        days = int(query.data.split("_")[-1])
        await query.answer("در حال آماده‌سازی...")
        csv_data = export_crypto_price_history_to_csv(days)
        from io import BytesIO
        file = BytesIO(csv_data.encode('utf-8'))
        file.name = f"crypto_{days}d_{datetime.now(TEHRAN_TZ).strftime('%Y%m%d_%H%M%S')}.csv"
        await context.bot.send_document(
            chat_id=query.message.chat_id,
            document=file,
            filename=file.name,
            caption=f"🪙 خروجی ارز دیجیتال ({days} روز اخیر)",
            reply_markup=kb_home(),
        )
        await query.message.reply_text("✅ فایل ارسال شد", reply_markup=admin_export_keyboard())
    elif query.data == "admin_broadcast_menu":
        chat_id = query.message.chat_id
        user = query.from_user
        await delete_message_safe(query.message)
        await show_menu(context, chat_id, NAV_ADMIN_BROADCAST, user)
    elif query.data == "admin_broadcast_targeted":
        example_target_msg = "🎯 **ارسال هدفمند**\n\n"
        example_target_msg += "این ویژگی اکنون فقط یک مثال است.\n"
        example_target_msg += "برای پیاده‌سازی کامل، باید منطق جدیدی در `admin_broadcast_send` اضافه شود.\n"
        example_target_msg += "مثلاً، ارسال به کاربرانی که `buy_threshold` آن‌ها کمتر از 80,000 تومان است.\n\n"
        example_target_msg += "برای این کار، باید یک ورودی جدید برای مقدار آستانه دریافت شود و سپس لیست کاربران مطابق با شرط فیلتر شود.\n\n"
        example_target_msg += "کد فعلی فقط ارسال همگانی را پیاده می‌کند. لطفاً برای اهداف هدفمند، کد `admin_broadcast_send` را بر اساس نیاز تغییر دهید."

        await query.edit_message_text(
            example_target_msg,
            reply_markup=InlineKeyboardMarkup([
                [btn(msg.BTN_BROADCAST_GENERAL, "admin_broadcast_general", STYLE_PRIMARY)],
                back_row(NAV_ADMIN),
            ])
        )

async def admin_broadcast_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    if query:
        await query.answer()
    if not is_admin(update.effective_user.id):
        await update.effective_message.reply_text("❌ شما دسترسی ندارید", reply_markup=kb_home())
        return ConversationHandler.END
    user = update.effective_user
    user_msg = f"Callback: {query.data}" if query else "Command: /broadcast"
    await update.effective_message.reply_text(
        msg.ADMIN_BROADCAST_PROMPT,
        reply_markup=kb_back(NAV_ADMIN),
    )
    await audit_log(context, user.id, user.username, user_msg, "Started broadcast conversation")
    return ASK_BROADCAST

async def admin_broadcast_preview(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not is_admin(update.effective_user.id):
        await update.message.reply_text("❌ شما دسترسی ندارید", reply_markup=kb_home())
        return ConversationHandler.END
    message = update.message.text or ""
    context.user_data["broadcast_draft"] = message
    preview = message if len(message) <= 500 else message[:500] + "…"
    await update.message.reply_text(
        f"{preview}\n\n{msg.ADMIN_BROADCAST_CONFIRM}",
        reply_markup=InlineKeyboardMarkup(
            [
                [btn(msg.BTN_BROADCAST_SEND, "broadcast_confirm", STYLE_SUCCESS)],
                [btn(msg.BTN_BROADCAST_CANCEL, "broadcast_cancel", STYLE_DANGER)],
                home_row(),
            ]
        ),
    )
    return ASK_BROADCAST_CONFIRM


async def admin_broadcast_send(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    user = query.from_user
    if not is_admin(user.id):
        await query.answer("❌ شما دسترسی ندارید", show_alert=True)
        return ConversationHandler.END
    await query.answer()
    if query.data != "broadcast_confirm":
        context.user_data.pop("broadcast_draft", None)
        await query.edit_message_text("❌ ارسال همگانی لغو شد.", reply_markup=kb_home())
        return ConversationHandler.END
    message = context.user_data.pop("broadcast_draft", None)
    if not message:
        await query.edit_message_text("❌ متنی برای ارسال پیدا نشد.", reply_markup=kb_home())
        return ConversationHandler.END
    success, failed = await broadcast_text_to_users(context.bot, message, parse_mode=None)
    await query.edit_message_text(
        msg.admin_broadcast_result(success, failed),
        reply_markup=kb_back(NAV_ADMIN),
    )
    await audit_log(
        context,
        user.id,
        user.username,
        "Broadcast sent",
        f"Message: {message[:200]}... Success: {success}, Failed: {failed}",
    )
    return ConversationHandler.END


def changelog_prompt_keyboard():
    return InlineKeyboardMarkup(
        [
            [btn(msg.BTN_CHANGELOG_SEND, "changelog_send", STYLE_SUCCESS)],
            [
                btn(msg.BTN_CHANGELOG_EDIT, "changelog_edit", STYLE_PRIMARY),
                btn(msg.BTN_CHANGELOG_REGEN, "changelog_regen", STYLE_PRIMARY),
            ],
            [btn(msg.BTN_CHANGELOG_SKIP, "changelog_skip", STYLE_DANGER)],
            back_row(NAV_ADMIN),
        ]
    )


async def build_and_store_changelog_draft(application_or_context, *, force: bool = False) -> tuple[str, str] | None:
    """Draft changelog, store on bot_data. Returns (draft, head) or None if nothing to send."""
    from changelog import collect_commit_log

    bot_data = application_or_context.bot_data
    if not force and not has_pending_changes():
        logger.info("Changelog draft: has_pending_changes=False, skipping")
        return None
    ctx = build_change_context()
    commits = ctx["commits"]
    pending = ctx["pending"]
    if not commits.strip() and not pending:
        commits = collect_commit_log(since_sha=ctx.get("since_sha") or None, limit=15)
    if not commits.strip():
        commits = collect_commit_log(since_sha=None, limit=15)

    draft = await draft_changelog_text(commits=commits, pending=pending)
    if not draft.strip():
        saved = (load_state().get("last_draft") or "").strip()
        if saved and not looks_mostly_english(saved):
            draft = saved
        elif force or has_pending_changes():
            draft = "✨ بهبودها و به‌روزرسانی‌های اخیر ربات طلا."
        else:
            logger.info("Changelog draft: empty draft and no fallback")
            return None
    head = ctx["head_sha"] or get_head_sha() or "unknown"
    mark_prompted(head, draft)
    bot_data["changelog_draft"] = draft
    bot_data["changelog_head"] = head
    logger.info("Changelog draft stored for head=%s (%s chars)", head[:8], len(draft))
    return draft, head


async def edit_changelog_admin_prompt(query, draft: str, *, prefix: str = ""):
    """Show changelog preview on an existing admin message (plain text — safe for git subjects)."""
    body = prefix + msg.changelog_admin_prompt(draft)
    if len(body) > 4096:
        body = body[:4090] + "…"
    await query.edit_message_text(
        body,
        reply_markup=changelog_prompt_keyboard(),
    )


async def send_changelog_prompt(bot, chat_id: int, draft: str):
    text = msg.changelog_admin_prompt(draft)
    if len(text) > 4096:
        text = text[:4090] + "…"
    await bot.send_message(
        chat_id=chat_id,
        text=text,
        reply_markup=changelog_prompt_keyboard(),
    )


async def deliver_startup_changelog_prompt(context: ContextTypes.DEFAULT_TYPE):
    """Job-queue callback: send changelog to admins after bot is fully up."""
    application = context.application
    if not ADMIN_IDS:
        logger.warning("Changelog: ADMIN_IDS empty — cannot prompt")
        return
    result = await build_and_store_changelog_draft(application, force=False)
    if not result:
        logger.info(
            "Changelog: no prompt sent (pending=%s state=%s cwd=%s)",
            has_pending_changes(),
            load_state().keys(),
            os.getcwd(),
        )
        return
    draft, head = result
    for admin_id in ADMIN_IDS:
        try:
            await send_changelog_prompt(application.bot, admin_id, draft)
            logger.info("Changelog: sent prompt to admin %s (head=%s)", admin_id, head[:8])
        except Exception as e:
            logger.warning("Changelog prompt failed for admin %s: %s", admin_id, e)


async def startup_train_background(application):
    try:
        logger.info("Startup: running train_and_save…")
        metrics = await asyncio.to_thread(train_and_save, triggered_by="bot_startup")
        logger.info(
            "Startup training done: %s",
            {k: v for k, v in (metrics or {}).items() if k != "_meta"},
        )
    except TrainingBusyError:
        logger.info("Startup training skipped: another run is in progress")
    except Exception:
        logger.exception("Startup training failed")


async def check_range_health(context: ContextTypes.DEFAULT_TYPE):
    """Record how the price ranges and shadow model are doing; tell admins on drift."""
    try:
        report = await asyncio.to_thread(health_report)
        logger.info("Range health: %s", report)
        if report["drifted"]:
            await _notify_admins(
                context, msg.range_health_alert(report["drifted"], report["coverage"])
            )
    except Exception:
        logger.exception("Range health check failed")


async def scheduled_train_job(context: ContextTypes.DEFAULT_TYPE):
    try:
        await asyncio.to_thread(train_and_save, triggered_by="scheduled")
        logger.info("Scheduled training finished")
    except TrainingBusyError:
        logger.info("Scheduled training skipped: another run is in progress")
    except Exception:
        logger.exception("Scheduled training failed")


async def database_backup_job(context: ContextTypes.DEFAULT_TYPE):
    try:
        target = await asyncio.to_thread(backup_database)
        logger.info("Database backup written: %s", target)
    except Exception:
        logger.exception("Database backup failed")


async def on_startup_train_and_changelog(application):
    """On restart: schedule changelog prompt, train models in background."""
    st = load_state()
    logger.info(
        "Startup changelog check: head=%s watermark=%s last_broadcast=%s has_pending=%s cwd=%s",
        (get_head_sha() or "none")[:12],
        (get_changelog_watermark(st) or "none")[:12],
        (st.get("last_broadcast_sha") or "none")[:12],
        has_pending_changes(st),
        os.getcwd(),
    )

    if application.job_queue:
        application.job_queue.run_once(
            deliver_startup_changelog_prompt,
            when=3,
            name="startup_changelog_prompt",
        )
    else:
        logger.warning("Changelog: job_queue unavailable; sending prompt inline")
        from types import SimpleNamespace

        await deliver_startup_changelog_prompt(SimpleNamespace(application=application))

    # Held so the task cannot be garbage-collected while it runs.
    application.bot_data["startup_train_task"] = asyncio.create_task(
        startup_train_background(application)
    )


async def handle_changelog_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    user = query.from_user
    if not is_admin(user.id):
        await query.answer("❌ شما دسترسی ندارید", show_alert=True)
        return

    await query.answer()
    action = query.data

    if action == "changelog_skip":
        head = context.bot_data.get("changelog_head") or get_head_sha() or "unknown"
        mark_skipped(head)
        await query.edit_message_text(
            msg.CHANGELOG_SKIPPED,
            reply_markup=kb_back(NAV_ADMIN),
        )
        await audit_log(context, user.id, user.username, "changelog_skip", f"head={head}")
        return

    if action == "changelog_edit":
        await query.edit_message_text(
            msg.CHANGELOG_EDIT_PROMPT,
            parse_mode="Markdown",
            reply_markup=kb_back(NAV_ADMIN),
        )
        context.user_data["awaiting_changelog_edit"] = True
        return

    if action == "changelog_regen":
        await query.edit_message_text(msg.CHANGELOG_REGENERATING)
        result = await build_and_store_changelog_draft(context, force=True)
        draft = result[0] if result else msg.CHANGELOG_NO_DRAFT
        await edit_changelog_admin_prompt(query, draft)
        return

    if action == "changelog_send":
        draft = context.bot_data.get("changelog_draft") or ""
        if not draft:
            from changelog import load_state

            draft = (load_state().get("last_draft") or "").strip()
        if not draft:
            await query.edit_message_text(
                msg.CHANGELOG_NO_DRAFT,
                reply_markup=changelog_prompt_keyboard(),
            )
            return

        await query.edit_message_text(msg.CHANGELOG_SENDING)
        body = msg.changelog_broadcast_body(draft)
        success, failed = await broadcast_text_to_users(context.bot, body, parse_mode=None)
        head = context.bot_data.get("changelog_head") or get_head_sha() or "unknown"
        mark_broadcast(head)
        context.bot_data["changelog_draft"] = ""
        await query.edit_message_text(
            msg.admin_broadcast_result(success, failed),
            reply_markup=kb_back(NAV_ADMIN),
        )
        await audit_log(
            context,
            user.id,
            user.username,
            "changelog_send",
            f"head={head} success={success} failed={failed}",
        )
        return


async def changelog_edit_receive(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Save admin-edited changelog text and re-show the prompt."""
    if not is_admin(update.effective_user.id):
        await update.message.reply_text("❌ شما دسترسی ندارید", reply_markup=kb_home())
        return ConversationHandler.END
    text = (update.message.text or "").strip()
    if not text:
        await update.message.reply_text(msg.CHANGELOG_EDIT_PROMPT, reply_markup=kb_back(NAV_ADMIN))
        return ASK_CHANGELOG_EDIT

    head = context.bot_data.get("changelog_head") or get_head_sha() or "unknown"
    mark_prompted(head, text)
    context.bot_data["changelog_draft"] = text
    context.bot_data["changelog_head"] = head
    context.user_data.pop("awaiting_changelog_edit", None)
    await update.message.reply_text(msg.CHANGELOG_EDIT_SAVED, reply_markup=kb_home())
    await send_changelog_prompt(context.bot, update.effective_chat.id, text)
    return ConversationHandler.END


async def admin_changelog_manual(update: Update, context: ContextTypes.DEFAULT_TYPE, query=None):
    """Admin panel: manually draft and preview changelog."""
    query = query or update.callback_query
    user = query.from_user
    if not is_admin(user.id):
        await query.answer(msg.ERROR_ACCESS_DENIED, show_alert=True)
        return
    await query.answer()
    await query.edit_message_text(
        msg.CHANGELOG_REGENERATING,
        reply_markup=kb_back(NAV_ADMIN),
    )
    had_pending = has_pending_changes()
    result = await build_and_store_changelog_draft(context, force=True)
    draft = result[0] if result else "✨ بهبودها و به‌روزرسانی‌های اخیر ربات طلا."
    note = "" if had_pending else (msg.CHANGELOG_MANUAL_EMPTY + "\n\n")
    await edit_changelog_admin_prompt(query, draft, prefix=note)
    await audit_log(context, user.id, user.username, "admin_changelog", "Manual changelog draft")


# Keep old name as alias for any external references
on_startup_changelog = on_startup_train_and_changelog

# ================= PRICE MONITORING =================
def _parse_alert_ts(value):
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    # Rows from before alerts used UTC hold naive server-local times; astimezone reads them so.
    return parsed.astimezone(timezone.utc)


def _format_alert_ts(value):
    if value is None:
        return None
    return value.isoformat(timespec="seconds")


def get_user_alert_state(user_id):
    conn = db_connect()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """SELECT alert_market_observed, alert_market_sent_kind, alert_market_sent_at,
                      alert_sig_observed, alert_sig_sent_side, alert_sig_sent_at
               FROM users WHERE user_id = ?""",
            (user_id,),
        )
        row = cursor.fetchone()
    finally:
        conn.close()
    if not row:
        return (None, None, None, None, None, None)
    return (
        row[0],
        row[1],
        _parse_alert_ts(row[2]),
        row[3],
        row[4],
        _parse_alert_ts(row[5]),
    )


def save_user_alert_state(
    user_id,
    market_observed,
    market_sent_kind,
    market_sent_at,
    sig_observed,
    sig_sent_side,
    sig_sent_at,
):
    conn = db_connect()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """UPDATE users SET
                   alert_market_observed = ?,
                   alert_market_sent_kind = ?,
                   alert_market_sent_at = ?,
                   alert_sig_observed = ?,
                   alert_sig_sent_side = ?,
                   alert_sig_sent_at = ?
               WHERE user_id = ?""",
            (
                market_observed,
                market_sent_kind,
                _format_alert_ts(market_sent_at),
                sig_observed,
                sig_sent_side,
                _format_alert_ts(sig_sent_at),
                user_id,
            ),
        )
        conn.commit()
    finally:
        conn.close()


async def _send_user_alert(context, user_id, text, label, *, personal: bool = False) -> bool:
    """False when the alert should be tried again on the next monitor run."""
    try:
        button = (
            btn(msg.BTN_ADVISE, "advise" + KEEP_SUFFIX, STYLE_PRIMARY)
            if personal
            else btn(msg.BTN_ANALYSIS, "gold" + KEEP_SUFFIX, STYLE_SUCCESS)
        )
        await context.bot.send_message(
            chat_id=user_id, text=text, parse_mode="Markdown", reply_markup=kb_home([button])
        )
        logger.info("%s alert sent to user %s", label, user_id)
        await asyncio.sleep(0.05)
        return True
    except telegram.error.Forbidden as exc:
        logger.info("Alert not delivered, user %s blocked the bot: %s", user_id, exc)
        return True
    except Exception as exc:
        logger.warning("Alert send failed for user %s: %s", user_id, exc)
        return False


async def monitor_prices(context: ContextTypes.DEFAULT_TYPE):
    """Background task to monitor prices and send alerts when the signal changes."""
    try:
        tala, ounce, usd_toman = await asyncio.to_thread(fetch_live_gold_usd, for_alerts=True)

        if not is_plausible_market_prices(tala, usd_toman, ounce):
            fair = fair_gold_price(usd_toman, ounce)
            logger.error(
                "Monitor skipped: bad inputs tala=%s usd=%s ounce=%s fair=%s",
                tala,
                usd_toman,
                ounce,
                fair,
            )
            return

        logger.info(
            "Monitor Prices - Fetched Raw Tala: %s, Raw USD (Toman): %s, Raw Ounce: %s",
            tala,
            usd_toman,
            ounce,
        )
        all_users = get_all_users_with_notifications()
        goal_map = get_users_goal_map()
        prediction = None
        if ML_ALERTS_ENABLED and models_ready():
            prediction = predict_future(live_tala=tala, live_usd=usd_toman, live_ounce=ounce)

        now = datetime.now(timezone.utc)
        analysis_time_str = datetime.now(TEHRAN_TZ).strftime("%Y-%m-%d %H:%M:%S")
        fair = fair_gold_price(usd_toman, ounce)
        var = tala - fair

        for user_tuple in all_users:
            user_id, flags, buy_thresh, wait_thresh, sig_move_thresh = user_tuple
            logger.debug("Monitor Prices - User %s: Calculated Fair: %.2f, Diff (Var): %.2f", user_id, fair, var)

            invest_goal, risk_profile = goal_map.get(user_id, (None, None))
            use_ml = bool(
                prediction
                and prediction.get("model_ready")
                and invest_goal
                and risk_profile
                and set(required_horizons(invest_goal)) <= set(prediction.get("reliable_horizons") or [])
            )
            if use_ml:
                signal_info = compute_signal(prediction, invest_goal, risk_profile)
                status = signal_info["signal"]
            else:
                _verdict, _emoji, status = determine_verdict(var, buy_thresh, wait_thresh)

            alertable = "HOLD"
            if status == "BUY" and flags & NOTIF_BUY:
                alertable = "BUY"
            elif status == "SELL" and flags & NOTIF_SELL:
                alertable = "SELL"

            prev_market, sent_kind, sent_at, prev_sig, sig_sent, sig_at = get_user_alert_state(user_id)
            send_market, next_market, next_kind, next_sent_at = market_transition(
                prev_market, alertable, sent_kind, sent_at, now, ALERT_COOLDOWN
            )
            thr = sig_move_thresh if sig_move_thresh is not None else DEFAULT_SIGNIFICANT_MOVE_THRESHOLD
            side = (
                significant_side(var, thr)
                if flags & NOTIF_SIGNIFICANT_MOVE
                else "none"
            )
            send_sig, next_sig, next_sig_side, next_sig_at = significant_transition(
                prev_sig, side, sig_sent, sig_at, now, ALERT_COOLDOWN
            )

            verdict = {
                "BUY": msg.verdict_alert_buy(),
                "SELL": msg.verdict_alert_sell(),
                "HOLD": msg.verdict_alert_wait(),
            }[status if status in ("BUY", "SELL", "HOLD") else "HOLD"]

            market_delivered = True
            if send_market and alertable == "BUY":
                market_delivered = await _send_user_alert(
                    context,
                    user_id,
                    msg.alert_buy(
                        analysis_time_str, verdict, int(var), tala, int(fair), personal=use_ml
                    ),
                    "BUY",
                    personal=use_ml,
                )
            elif send_market and alertable == "SELL":
                market_delivered = await _send_user_alert(
                    context,
                    user_id,
                    msg.alert_sell(
                        analysis_time_str, verdict, int(var), tala, int(fair), personal=use_ml
                    ),
                    "SELL",
                    personal=use_ml,
                )
            if not market_delivered:
                next_market, next_kind, next_sent_at = prev_market, sent_kind, sent_at
            if send_sig and not await _send_user_alert(
                context,
                user_id,
                msg.alert_significant_move(
                    analysis_time_str, int(var), tala, int(fair), side=next_sig
                ),
                "SIGNIFICANT",
            ):
                next_sig, next_sig_side, next_sig_at = prev_sig, sig_sent, sig_at

            if (
                next_market,
                next_kind,
                next_sent_at,
                next_sig,
                next_sig_side,
                next_sig_at,
            ) != (prev_market, sent_kind, sent_at, prev_sig, sig_sent, sig_at):
                save_user_alert_state(
                    user_id,
                    next_market,
                    next_kind,
                    next_sent_at,
                    next_sig,
                    next_sig_side,
                    next_sig_at,
                )

    except StalePriceError as exc:
        logger.warning("Monitor skipped alerts: %s", exc)
    except Exception:
        logger.exception("Price monitoring failed")

async def check_data_freshness(context: ContextTypes.DEFAULT_TYPE):
    """Tell admins once when a source stops updating, and once when it recovers."""
    problems = await asyncio.to_thread(data_freshness_problems, STAGE1_SYMBOLS)
    known = context.bot_data.setdefault("stale_sources", set())
    new = {source: age for source, age in problems.items() if source not in known}
    recovered = sorted(known - problems.keys())
    known.clear()
    known.update(problems)
    if new:
        logger.warning("Stale data sources: %s", new)
        await _notify_admins(context, msg.data_freshness_alert(freshness_problem_lines(new)))
    if recovered:
        logger.info("Data sources recovered: %s", recovered)
        await _notify_admins(context, msg.data_freshness_recovered(recovered))


async def _notify_admins(context, text: str):
    for admin_id in ADMIN_IDS:
        try:
            await context.bot.send_message(chat_id=admin_id, text=text, reply_markup=kb_home())
        except Exception as exc:
            logger.warning("Admin notification failed for %s: %s", admin_id, exc)


# ================= ERRORS & CONVERSATIONS =================
async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    error = context.error
    if isinstance(error, telegram.error.Conflict):
        logger.warning("Another client is polling with this bot token: %s", error)
        return
    if isinstance(error, telegram.error.NetworkError):
        logger.warning("Telegram network error: %s", error)
        return
    logger.error("Unhandled error for update %s", update, exc_info=error)
    if isinstance(update, Update) and update.effective_chat:
        try:
            await context.bot.send_message(update.effective_chat.id, msg.ERROR_GENERIC, reply_markup=kb_home())
        except Exception as exc:
            logger.warning("Could not report the error to the user: %s", exc)


async def cancel_conversation(update: Update, context: ContextTypes.DEFAULT_TYPE):
    clear_nav_state(context)
    context.user_data.pop("broadcast_draft", None)
    context.user_data.pop("setgoal_goal", None)
    await update.message.reply_text(msg.CONVERSATION_CANCELLED, reply_markup=kb_back(NAV_MAIN))
    return ConversationHandler.END


async def on_conversation_timeout(update: Update, context: ContextTypes.DEFAULT_TYPE):
    clear_nav_state(context)
    context.user_data.pop("broadcast_draft", None)
    context.user_data.pop("setgoal_goal", None)


def conversation(entry_points, states, fallbacks=()):
    """A conversation that /cancel or fifteen idle minutes always ends."""
    return ConversationHandler(
        entry_points=entry_points,
        states={
            **states,
            ConversationHandler.TIMEOUT: [TypeHandler(Update, on_conversation_timeout)],
        },
        fallbacks=[
            CallbackQueryHandler(go_home, pattern=f"^{HOME_DATA}$"),
            *fallbacks,
            CommandHandler("cancel", cancel_conversation),
        ],
        conversation_timeout=CONVERSATION_TIMEOUT_SEC,
    )


# ================= MAIN =================
def main():
    init_schema()
    # Longer timeouts for Telegram API when using proxychains / slow networks
    tg_request = HTTPXRequest(
        connect_timeout=20.0,
        read_timeout=60.0,
        write_timeout=60.0,
        pool_timeout=60.0,
    )
    app = (
        ApplicationBuilder()
        .token(BOT_TOKEN)
        .request(tg_request)
        .concurrent_updates(PerUserUpdateProcessor(MAX_CONCURRENT_UPDATES))
        .post_init(on_startup_train_and_changelog)
        .build()
    )

    # Regular commands
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("gold", gold_analysis))
    app.add_handler(CommandHandler("predict", predict_command))
    app.add_handler(CommandHandler("advise", advise_command))
    app.add_handler(CommandHandler("history", show_history_menu))
    app.add_handler(CommandHandler("settings", settings_menu))
    app.add_handler(CommandHandler("help", help_menu))
    app.add_handler(CommandHandler("about", about_us))
    app.add_handler(CommandHandler("crypto", crypto_menu))

    setgoal_conv_handler = conversation(
        entry_points=[
            CommandHandler("setgoal", setgoal_start),
            CallbackQueryHandler(setgoal_start, pattern="^setgoal$"),
        ],
        states={
            ASK_SETGOAL_GOAL: [
                CallbackQueryHandler(setgoal_pick_goal, pattern="^goal:"),
                CallbackQueryHandler(handle_nav_back, pattern="^nav_back:"),
            ],
            ASK_SETGOAL_RISK: [
                CallbackQueryHandler(setgoal_pick_risk, pattern="^risk:"),
                CallbackQueryHandler(handle_nav_back, pattern="^nav_back:"),
            ],
        },
        fallbacks=[CallbackQueryHandler(handle_nav_back, pattern="^nav_back:")],
    )
    app.add_handler(setgoal_conv_handler)

    portfolio_conv_handler = conversation(
        entry_points=[
            CommandHandler("portfolio", portfolio_entry),
            CallbackQueryHandler(portfolio_entry, pattern='^portfolio$'),
            CallbackQueryHandler(portfolio_update_start, pattern='^portfolio_update$'),
        ],
        states={
            ASK_PORTFOLIO_GOLD: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, portfolio_gold_grams),
                CallbackQueryHandler(portfolio_keep_current, pattern='^portfolio_keep:'),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
            ASK_PORTFOLIO_SILVER: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, portfolio_silver_grams),
                CallbackQueryHandler(portfolio_keep_current, pattern='^portfolio_keep:'),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
            ASK_PORTFOLIO_COPPER: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, portfolio_copper_kg),
                CallbackQueryHandler(portfolio_keep_current, pattern='^portfolio_keep:'),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
            ASK_PORTFOLIO_TOMAN: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, portfolio_cash_toman),
                CallbackQueryHandler(portfolio_keep_current, pattern='^portfolio_keep:'),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
            ASK_PORTFOLIO_USD: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, portfolio_cash_usd),
                CallbackQueryHandler(portfolio_keep_current, pattern='^portfolio_keep:'),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
            ASK_PORTFOLIO_BTC: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, portfolio_crypto_btc),
                CallbackQueryHandler(portfolio_keep_current, pattern='^portfolio_keep:'),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
            ASK_PORTFOLIO_ETH: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, portfolio_crypto_eth),
                CallbackQueryHandler(portfolio_keep_current, pattern='^portfolio_keep:'),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
            ASK_PORTFOLIO_TRX: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, portfolio_crypto_trx),
                CallbackQueryHandler(portfolio_keep_current, pattern='^portfolio_keep:'),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
            ASK_PORTFOLIO_USDT: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, portfolio_crypto_usdt),
                CallbackQueryHandler(portfolio_keep_current, pattern='^portfolio_keep:'),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
        },
        fallbacks=[
            CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
        ],
    )
    app.add_handler(portfolio_conv_handler)

    # Admin commands
    app.add_handler(CommandHandler("admin", admin_menu))
    app.add_handler(CommandHandler("stats", admin_stats))
    app.add_handler(CommandHandler("test_audit", test_audit))
    app.add_handler(CommandHandler("health", admin_health_check))

    broadcast_conv_handler = conversation(
        entry_points=[
            CommandHandler("broadcast", admin_broadcast_start),
            CallbackQueryHandler(admin_broadcast_start, pattern="^admin_broadcast_general$"),
        ],
        states={
            ASK_BROADCAST: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, admin_broadcast_preview),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
            ASK_BROADCAST_CONFIRM: [
                CallbackQueryHandler(admin_broadcast_send, pattern=r"^broadcast_(confirm|cancel)$"),
            ],
        },
        fallbacks=[CallbackQueryHandler(handle_nav_back, pattern='^nav_back:')],
    )
    app.add_handler(broadcast_conv_handler)

    threshold_conv_handler = conversation(
    entry_points=[CallbackQueryHandler(set_threshold_type, pattern='^set_(buy|wait|significant_move)_threshold$')], # Update pattern
    states={
        ASK_THRESHOLD_VALUE: [
            MessageHandler(filters.TEXT & ~filters.COMMAND, set_threshold_value),
            CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
        ],
        ASK_THRESHOLD_TYPE_SIGNIFICANT_MOVE: [
            MessageHandler(filters.TEXT & ~filters.COMMAND, set_threshold_value),
            CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
        ],
    },
    fallbacks=[CallbackQueryHandler(handle_nav_back, pattern='^nav_back:')]
    )
    app.add_handler(threshold_conv_handler)

    # Calc conversation
    app.add_handler(conversation(
        entry_points=[CommandHandler("calc", calc_start)],
        states={
            ASK_AMOUNT: [
                MessageHandler(filters.TEXT & ~filters.COMMAND, calc_amount),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
        },
        fallbacks=[CallbackQueryHandler(handle_nav_back, pattern='^nav_back:')],
    ))

    chart_conv_handler = conversation(
        entry_points=[
            CallbackQueryHandler(show_chart, pattern='^chart$'),
            CallbackQueryHandler(show_usd_chart, pattern='^usd_chart$'),
            CallbackQueryHandler(show_ounce_chart, pattern='^ounce_chart$'),
        ],
        states={
            ASK_CHART_TIMEFRAME: [
                CallbackQueryHandler(handle_chart_timeframe_selection, pattern='^tf_'),
                CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
            ],
        },
        fallbacks=[
            CallbackQueryHandler(handle_nav_back, pattern='^nav_back:'),
        ]
    )
    logger.info("Adding chart conversation handler.")
    app.add_handler(chart_conv_handler)

    logger.info("Adding general button callback handler.")
    app.add_handler(CallbackQueryHandler(button_callback))


    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_message))
    app.add_handler(CommandHandler("cancel", cancel_conversation))
    app.add_error_handler(on_error)

    try:
        job_queue = app.job_queue
        if job_queue:
            job_queue.run_repeating(monitor_prices, interval=MONITOR_INTERVAL_SEC, first=10)
            # The first check waits for a crawler cycle, so a restart does not look like an outage.
            job_queue.run_repeating(check_data_freshness, interval=FRESHNESS_CHECK_INTERVAL_SEC, first=300)
            train_interval_sec = config.train_interval_hours() * 3600
            job_queue.run_repeating(scheduled_train_job, interval=train_interval_sec, first=train_interval_sec)
            job_queue.run_repeating(check_range_health, interval=7 * 24 * 3600, first=600)
            job_queue.run_daily(database_backup_job, time=time(hour=4, minute=0, tzinfo=TEHRAN_TZ))
            daily_time = time(hour=9, minute=0, tzinfo=TEHRAN_TZ)
            portfolio_time = time(hour=14, minute=0, tzinfo=TEHRAN_TZ)
            job_queue.run_daily(send_daily_summary, time=daily_time)
            job_queue.run_daily(send_portfolio_daily_report, time=portfolio_time)
            logger.info("Price monitoring and daily jobs enabled")
        else:
            logger.warning("JobQueue not available. Install with: pip install 'python-telegram-bot[job-queue]'")
    except Exception as e:
        logger.warning(f"JobQueue setup failed: {e}")

    logger.info("Bot started")
    app.run_polling()

if __name__ == "__main__":
    main()