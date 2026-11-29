"""User-facing message templates for the gold bot (friendly modern Persian)."""

import re
from datetime import datetime

from telegram.helpers import escape_markdown

from pricing import MESGHAL_GRAMS


# ================= BUTTON LABELS =================

BTN_ANALYSIS = "📊 تحلیل بازار"
BTN_ADVISE = "🤖 تحلیل هوشمند"
BTN_PREDICT = "🔮 بازه محتمل قیمت"
BTN_SETGOAL = "🎯 تعیین هدف"
BTN_CALC = "💰 محاسبه گرم"
BTN_CHART_GOLD = "📈 نمودار قیمت طلا"
BTN_CHART_USD = "📈 نمودار دلار"
BTN_CHART_OUNCE = "📈 نمودار اونس"
BTN_CHARTS = "📈 نمودارها"
BTN_HISTORY = "🔍 تاریخچه قیمت"
BTN_SETTINGS = "⚙️ تنظیمات"
BTN_PORTFOLIO = "💼 دارایی من"
BTN_CRYPTO = "🪙 ارزهای دیجیتال"
BTN_CRYPTO_REFRESH = "🔄 به‌روزرسانی قیمت"

# Settings toggles, admin and confirm buttons
BTN_NOTIF_BUY = "اعلان خرید"
BTN_NOTIF_SELL = "اعلان فروش"
BTN_NOTIF_MOVE = "حرکت قیمت"
BTN_NOTIF_SUMMARY = "خلاصه روزانه بازار"
BTN_NOTIF_PORTFOLIO = "گزارش روزانه دارایی"
BTN_CONFIRM_CLEAR = "✅ بله، پاک کن"
BTN_ABORT = "❌ انصراف"
BTN_ADMIN_CHART_PRICE = "📈 نمودار قیمت (24 ساعت)"
BTN_ADMIN_CHART_DIFF = "📊 نمودار اختلاف (7 روز)"
BTN_ADMIN_CHART_USERS = "👥 نمودار رشد کاربران (30 روز)"
BTN_DB_COMPACT = "🗑 فشرده‌سازی تاریخچه قدیمی"
BTN_DB_INFO = "📊 اطلاعات دیتابیس"
BTN_CONFIRM_COMPACT = "✅ بله، فشرده کن"
BTN_EXPORT_USERS = "👥 خروجی کاربران (CSV)"
BTN_EXPORT_PRICES_7 = "💰 خروجی قیمت‌ها 7 روز"
BTN_EXPORT_PRICES_30 = "💰 خروجی قیمت‌ها 30 روز"
BTN_EXPORT_CRYPTO_7 = "🪙 خروجی ارز دیجیتال 7 روز"
BTN_EXPORT_CRYPTO_30 = "🪙 خروجی ارز دیجیتال 30 روز"
BTN_BROADCAST_GENERAL = "📢 ارسال همگانی"
BTN_BROADCAST_TARGETED = "🎯 ارسال هدفمند"
BTN_BROADCAST_SEND = "✅ ارسال"
BTN_BROADCAST_CANCEL = "❌ لغو"
BTN_ABOUT = "ℹ️ درباره ما"
BTN_HELP = "📚 راهنما"
BTN_BACK = "🔙 بازگشت"
BTN_HOME = "🏠 منوی اصلی"
BTN_SET_PORTFOLIO = "💼 ثبت دارایی"
BTN_BACK_MAIN = "🔙 بازگشت به منو اصلی"
BTN_BACK_PREV = "🔙 بازگشت به منو پیشین"
BTN_CANCEL = "❌ لغو"
BTN_UPDATE_PORTFOLIO = "✏️ به‌روزرسانی دارایی"
BTN_PORTFOLIO_CONTINUE = "⏭ بدون تغییر — ادامه"
BTN_BACK_TO_PORTFOLIO = "🔙 بازگشت"
BTN_SET_THRESHOLDS = "🎚 تنظیم آستانه‌ها"

BTN_HISTORY_24H = "📈 ۲۴ ساعت اخیر"
BTN_HISTORY_7D = "📊 ۷ روز اخیر"
BTN_HISTORY_30D = "📈 ۳۰ روز اخیر"

BTN_CRYPTO_BTC = "₿ بیت‌کوین"
BTN_CRYPTO_ETH = "Ξ اتریوم"
BTN_CRYPTO_TRX = "🔴 ترون"
BTN_CRYPTO_USDT = "🟢 تتر"

BTN_THRESHOLD_BUY = "🟢 آستانه خرید"
BTN_THRESHOLD_SELL = "🔴 آستانه فروش"
BTN_THRESHOLD_MOVE = "📊 آستانه حرکت قیمت"

# Admin buttons
BTN_ADMIN_PANEL = "👑 پنل مدیریت"
BTN_ADMIN_STATS = "📊 آمار کلی"
BTN_ADMIN_USERS = "👥 آمار کاربران"
BTN_ADMIN_PRICES = "💰 آمار قیمت‌ها"
BTN_ADMIN_CHARTS = "📈 نمودارها"
BTN_ADMIN_DB = "💾 مدیریت دیتابیس"
BTN_DB_OUTLIERS_SCAN = "🔍 یافتن قیمت‌های پرت"
BTN_DB_OUTLIERS_DELETE = "🗑 حذف قیمت‌های پرت"
BTN_ADMIN_EXPORT = "📤 خروجی داده"
BTN_ADMIN_BROADCAST = "📢 ارسال پیام همگانی"
BTN_ADMIN_HEALTH = "🔍 چک سلامت"
BTN_ADMIN_ML = "🤖 مدیریت مدل"
BTN_ADMIN_ML_STATUS = "📊 وضعیت مدل"
BTN_ADMIN_ML_METRICS = "🎯 دقت مدل"
BTN_ADMIN_ML_HISTORY = "📜 تاریخچه آموزش"
BTN_ADMIN_ML_PREDICT = "🔮 تست پیش‌بینی"
BTN_ADMIN_ML_TRAIN = "▶️ آموزش مجدد"
BTN_ADMIN_ML_CLEAR = "🗑 پاک کردن مدل‌ها"
BTN_CHANGELOG_SEND = "✅ ارسال برای همه"
BTN_CHANGELOG_EDIT = "✏️ ویرایش متن"
BTN_CHANGELOG_REGEN = "🔄 تولید دوباره"
BTN_CHANGELOG_SKIP = "⏭ رد کردن"
BTN_ADMIN_CHANGELOG = "📢 Changelog"


# ================= WELCOME =================

def welcome_message(buy_threshold: int, wait_threshold: int) -> str:
    return (
        "👋 **سلام! به ربات تحلیل طلا خوش آمدید**\n\n"
        "اینجا قیمت طلای ۱۸ عیار را با ترکیب **دلار آزاد** و **اونس جهانی** "
        "تحلیل می‌کنیم و سیگنال خرید، فروش یا رصد می‌دهیم.\n\n"
        "⚠️ **تذکر:**\n"
        "پیشنهادهای این ربات صرفاً تحلیلی هستند. مسئولیت هر تصمیم مالی با خود شماست.\n\n"
        "📏 **قوانین تصمیم‌گیری (پیش‌فرض):**\n"
        f"🟢 اختلاف ≤ −{buy_threshold:,} تومان → خرید\n"
        f"🟡 −{buy_threshold:,} < اختلاف < {wait_threshold:,} تومان → نگهداری\n"
        f"🔴 اختلاف ≥ {wait_threshold:,} تومان → فروش\n\n"
        "👇 از منوی زیر شروع کنید:"
    )


MAIN_MENU_HINT = "🏠 **منوی اصلی**\nیکی از گزینه‌ها را انتخاب کنید:"


# ================= ANALYSIS =================

PROCESSING = "⏳ لحظه‌ای صبر کنید، در حال دریافت اطلاعات..."

STALE_DATA_NOTE = (
    "\n\n⚠️ **توجه:** داده‌ها از آخرین رکورد ذخیره‌شده هستند "
    "و ممکن است کمی قدیمی باشند."
)
# For messages sent without parse_mode, where ** would be shown as typed.
STALE_DATA_NOTE_PLAIN = STALE_DATA_NOTE.replace("**", "")
CONVERSATION_CANCELLED = "❌ لغو شد."
TELEGRAM_MESSAGE_LIMIT = 4096


def split_message(text: str, limit: int = TELEGRAM_MESSAGE_LIMIT) -> list[str]:
    """Split at line breaks into pieces Telegram accepts."""
    chunks: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(line[:limit])
            line = line[limit:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > limit:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def gold_analysis_message(
    emoji: str,
    analysis_time: str,
    tala: int,
    fair: float,
    var: float,
    bubble_percentage: float,
    usd_toman: float,
    ounce: float,
    trend_str: str,
    rsi_str,
    volatility_str,
    verdict: str,
    stale_note: str = "",
    trend_hours: int = 6,
    silver_per_gram: float | None = None,
    copper_per_gram: float | None = None,
    copper_per_kg: float | None = None,
    silver_per_mesghal: float | None = None,
) -> str:
    metals_lines = ""
    if silver_per_gram is not None:
        mesghal = silver_per_mesghal if silver_per_mesghal is not None else silver_per_gram * MESGHAL_GRAMS
        metals_lines += f"🪙 نقره (هر گرم): {silver_per_gram:,.0f} تومان\n"
        metals_lines += f"   └ مثقال: {mesghal:,.0f} تومان\n"
    if copper_per_gram is not None and copper_per_kg is not None:
        metals_lines += f"🟤 مس (هر گرم): {copper_per_gram:,.0f} تومان\n"
        metals_lines += f"   └ هر کیلو: {copper_per_kg:,.0f} تومان\n"

    return (
        f"{emoji} **تحلیل بازار**{stale_note}\n"
        f"🕒 زمان: {analysis_time}\n\n"
        "**💰 قیمت‌ها**\n"
        f"🏷 طلا — بازار (هر گرم): {tala:,} تومان\n"
        f"📊 طلا — بازار (مثقال): {int(tala * MESGHAL_GRAMS):,} تومان\n"
        f"{metals_lines}"
        f"⚖️ قیمت منصفانه (طلا): {int(fair):,} تومان\n"
        f"📉 اختلاف: {int(var):+,} تومان\n"
        f"🫧 حباب: {bubble_percentage:.2f}%\n"
        f"💵 دلار: {usd_toman:,.0f} تومان\n"
        f"🌍 اونس: ${ounce:,.2f}\n\n"
        f"**📈 تحلیل ({trend_hours} ساعت اخیر)**\n"
        f"• روند: {trend_str}\n"
        f"• RSI: {rsi_str}\n"
        f"• نوسان: {volatility_str}\n\n"
        f"**🎯 سیگنال**\n{verdict}"
    )


def verdict_buy() -> str:
    return "✅ **زمان خرید طلاست!**"


def verdict_wait() -> str:
    return "⏳ **صبر کنید و بازار را رصد کنید**"


def verdict_sell() -> str:
    return "💰 **زمان فروش طلاست!**"


def verdict_alert_buy() -> str:
    return "✅ زمان خرید طلاست!"


def verdict_alert_wait() -> str:
    return "🟡 همچنان صبر کنید"


def verdict_alert_sell() -> str:
    return "🔴 زمان فروش طلاست!"


# ================= CALC =================

CALC_PROMPT = (
    "💰 **محاسبه خرید فلزات**\n\n"
    "مبلغی که می‌خواهید سرمایه‌گذاری کنید را **به تومان** وارد کنید:\n"
    "معادل طلا، نقره و مس نشان داده می‌شود."
)


def calc_result_multi(
    calc_time: str,
    amount_toman: int,
    gold_price: float,
    gold_grams: float,
    silver_price: float,
    silver_grams: float,
    copper_price_kg: float,
    copper_kg: float,
    stale_note: str = "",
) -> str:
    copper_grams = copper_kg * 1000.0
    return (
        "💰 **نتیجه محاسبه**\n"
        f"🕒 زمان: {calc_time}\n\n"
        f"📥 مبلغ: {amount_toman:,} تومان\n\n"
        f"🥇 **طلا:** {gold_price:,.0f} تومان/گرم → **{gold_grams:.4f}** گرم\n"
        f"🪙 **نقره:** {silver_price:,.0f} تومان/گرم → **{silver_grams:.4f}** گرم\n"
        f"🟤 **مس:** {copper_price_kg:,.0f} تومان/کیلو → **{copper_kg:.4f}** کیلو "
        f"({copper_grams:,.0f} گرم)"
        f"{stale_note}"
    )


def calc_result(
    calc_time: str,
    amount_toman: int,
    price_per_gram: int,
    grams: float,
    stale_note: str = "",
) -> str:
    return (
        "💰 **نتیجه محاسبه**\n"
        f"🕒 زمان: {calc_time}\n\n"
        f"📥 مبلغ: {amount_toman:,} تومان\n"
        f"🏷 قیمت هر گرم: {price_per_gram:,} تومان\n"
        f"⚖️ معادل طلا: **{grams:.4f} گرم**"
        f"{stale_note}"
    )


# ================= CHARTS =================

CHARTS_MENU = "📈 **نمودار مورد نظر را انتخاب کنید:**"
CHART_SELECT_GOLD = "📈 **بازه زمانی نمودار طلا را انتخاب کنید:**"
CHART_SELECT_USD = "📈 **بازه زمانی نمودار دلار را انتخاب کنید:**"
CHART_SELECT_OUNCE = "📈 **بازه زمانی نمودار اونس را انتخاب کنید:**"
CHART_CANCELLED = "❌ درخواست نمودار لغو شد."
CHART_INSUFFICIENT_DATA = "📊 داده کافی برای این بازه وجود ندارد. لطفاً بعداً دوباره تلاش کنید."


def chart_caption_gold(suffix: str) -> str:
    return f"📈 نمودار قیمت طلا {suffix}"


def chart_caption_usd(suffix: str) -> str:
    return f"📈 نمودار دلار {suffix}"


def chart_caption_ounce(suffix: str) -> str:
    return f"📈 نمودار اونس {suffix}"


def chart_caption_crypto(symbol: str, suffix: str) -> str:
    names = {
        "BTC": "بیت‌کوین",
        "ETH": "اتریوم",
        "TRX": "ترون",
        "USDT": "تتر",
    }
    label = names.get(symbol, symbol)
    return f"📈 نمودار {label} {suffix}"


# ================= CRYPTO =================

CRYPTO_MENU = "🪙 **ارزهای دیجیتال**\nقیمت لحظه‌ای یا نمودار هر ارز را انتخاب کنید:"
CRYPTO_SELECT_CHART = "📈 **بازه زمانی نمودار را انتخاب کنید:**"

CRYPTO_NAMES = {
    "BTC": ("₿", "بیت‌کوین"),
    "ETH": ("Ξ", "اتریوم"),
    "TRX": ("🔴", "ترون"),
    "USDT": ("🟢", "تتر"),
}


def _format_toman_short(value: float) -> str:
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f} میلیارد"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f} میلیون"
    return f"{value:,.0f}"


def crypto_prices_message(
    prices: dict,
    fetched_at: str,
    stale: bool = False,
    missing: list[str] | None = None,
) -> str:
    lines = ["🪙 قیمت لحظه‌ای ارزهای دیجیتال", f"🕒 {fetched_at}"]
    if stale:
        lines.append(STALE_DATA_NOTE_PLAIN.strip())
    lines.append("")

    for symbol in ("BTC", "ETH", "TRX", "USDT"):
        emoji, name = CRYPTO_NAMES.get(symbol, ("", symbol))
        entry = prices.get(symbol)
        if not entry:
            lines.append(f"{emoji} {name} ({symbol})")
            lines.append("   ❌ نامشخص")
            lines.append("")
            continue

        usd = entry.get("usd")
        toman = entry.get("toman")
        change = entry.get("change_24h_pct")

        usd_part = f"💵 \u200e${usd:,.2f}\u200e" if usd is not None else "💵 —"
        toman_part = f"💰 \u200f{_format_toman_short(toman)} تومان\u200f" if toman is not None else "💰 —"
        change_part = ""
        if change is not None:
            arrow = "🟢" if change >= 0 else "🔴"
            change_part = f"  {arrow} \u200e{change:+.2f}%\u200e"

        lines.append(f"\u200f{emoji} {name} ({symbol}){change_part}")
        lines.append(f"   {usd_part}  |  {toman_part}")
        lines.append("")

    if missing:
        lines.append(f"⚠️ داده دریافت نشد: {', '.join(missing)}")
    return "\n".join(lines)


# ================= HISTORY =================

HISTORY_MENU = "🔍 **بازه زمانی تاریخچه قیمت را انتخاب کنید:**"


# ================= SETTINGS =================

def settings_message(settings: dict) -> str:
    notif_on = settings["notifications"]
    flags = settings["notification_flags"]
    return (
        "⚙️ **تنظیمات شما**\n\n"
        f"🔔 اعلان‌ها: {'فعال ✅' if notif_on else 'غیرفعال ❌'}\n"
        f"🟢 آستانه خرید: {settings['buy_threshold']:,} تومان\n"
        f"🔴 آستانه فروش: {settings['wait_threshold']:,} تومان\n"
        f"📊 آستانه حرکت قیمت: {settings['significant_move_threshold']:,} تومان\n\n"
        "**نوع اعلان‌ها:**\n"
        f"{'🟢' if flags & 1 else '⚪️'} اعلان خرید\n"
        f"{'🔴' if flags & 2 else '⚪️'} اعلان فروش\n"
        f"{'📊' if flags & 4 else '⚪️'} حرکت قیمت\n"
        f"{'📅' if flags & 8 else '⚪️'} خلاصه روزانه بازار\n"
        f"{'💼' if flags & 16 else '⚪️'} گزارش روزانه دارایی"
    )


def settings_notif_toggle_on() -> str:
    return "🔔 غیرفعال کردن اعلان‌ها"


def settings_notif_toggle_off() -> str:
    return "🔕 فعال کردن اعلان‌ها"


THRESHOLDS_MENU = "🎚 **کدام آستانه را می‌خواهید تغییر دهید؟**"
THRESHOLD_BUY_PROMPT = "🟢 **آستانه خرید**\nمقدار جدید را به تومان وارد کنید:"
THRESHOLD_SELL_PROMPT = "🔴 **آستانه فروش**\nمقدار جدید را به تومان وارد کنید:"
THRESHOLD_MOVE_PROMPT = "📊 **آستانه حرکت قیمت**\nمقدار جدید را به تومان وارد کنید:"

SETTINGS_SAVED = "✅ تنظیمات ذخیره شد"
NOTIF_FLAG_UPDATED = "✅ تنظیمات اعلان به‌روزرسانی شد"


def threshold_saved(threshold_type: str, value: int) -> str:
    labels = {
        "buy": "آستانه خرید",
        "wait": "آستانه فروش",
        "significant_move": "آستانه حرکت قیمت",
    }
    label = labels.get(threshold_type, "آستانه")
    return f"✅ {label} به {value:,} تومان تغییر کرد."


# ================= ALERTS =================

def _alert_hint(personal: bool) -> str:
    if personal:
        return (
            "🎯 این سیگنال شخصی بر اساس پیش‌بینی مدل برای هدف و ریسک شماست، "
            "نه وضعیت لحظه‌ای بازار.\n"
            f"برای جزئیات بیشتر دکمه «{BTN_ADVISE}» را بزنید"
        )
    return f"برای جزئیات بیشتر دکمه «{BTN_ANALYSIS}» را بزنید"


def alert_buy(
    analysis_time: str,
    verdict: str,
    var: int,
    tala: int,
    fair: int,
    portfolio_footer: str = "",
    personal: bool = False,
) -> str:
    return (
        f"🔔 **هشدار خرید!**\n"
        f"🕒 {analysis_time}\n\n"
        f"{verdict}\n"
        f"📊 اختلاف: {var:,} تومان\n"
        f"🏷 قیمت بازار: {tala:,} تومان\n"
        f"⚖️ قیمت منصفانه: {fair:,} تومان\n\n"
        f"{_alert_hint(personal)}"
        f"{portfolio_footer}"
    )


def alert_sell(
    analysis_time: str,
    verdict: str,
    var: int,
    tala: int,
    fair: int,
    portfolio_footer: str = "",
    personal: bool = False,
) -> str:
    return (
        f"🔔 **هشدار فروش!**\n"
        f"🕒 {analysis_time}\n\n"
        f"{verdict}\n"
        f"📊 اختلاف: {var:,} تومان\n"
        f"🏷 قیمت بازار: {tala:,} تومان\n"
        f"⚖️ قیمت منصفانه: {fair:,} تومان\n\n"
        f"{_alert_hint(personal)}"
        f"{portfolio_footer}"
    )


def alert_significant_move(
    analysis_time: str,
    var: int,
    tala: int,
    fair: int,
    portfolio_footer: str = "",
    side: str = "high",
) -> str:
    if side == "low":
        title = "🔔 **حرکت مهم: طلا ارزان‌تر از قیمت منصفانه است**"
    else:
        title = "🔔 **حرکت مهم: طلا گران‌تر از قیمت منصفانه است**"
    return (
        f"{title}\n"
        f"🕒 {analysis_time}\n\n"
        f"📊 اختلاف: {var:,} تومان\n"
        f"🏷 قیمت بازار: {tala:,} تومان\n"
        f"⚖️ قیمت منصفانه: {fair:,} تومان\n\n"
        f"برای جزئیات بیشتر دکمه «{BTN_ANALYSIS}» را بزنید"
        f"{portfolio_footer}"
    )


# ================= DAILY SUMMARY (MARKET) =================

def daily_market_summary(
    date_str: str,
    open_price: int,
    close_price: int,
    high_price: int,
    low_price: int,
    avg_price: int,
    total_change: int,
    change_percentage: float,
    bubble_percentage: float,
) -> str:
    return (
        f"📈 **خلاصه روزانه بازار طلا**\n"
        f"📅 {date_str}\n\n"
        f"• باز: {open_price:,} تومان\n"
        f"• بسته: {close_price:,} تومان\n"
        f"• بالاترین: {high_price:,} تومان\n"
        f"• پایین‌ترین: {low_price:,} تومان\n"
        f"• میانگین: {avg_price:,} تومان\n\n"
        f"📊 تغییر روز: {total_change:+,} تومان ({change_percentage:+.2f}%)\n"
        f"🫧 حباب (آخرین قیمت منصفانه): {bubble_percentage:.2f}%"
    )


# ================= PORTFOLIO =================

def _portfolio_current_line(show_current: bool, formatted: str) -> str:
    if not show_current:
        return ""
    return f"📌 **موجودی فعلی:** {formatted}\n\n"


def _format_crypto_amount(amount: float) -> str:
    if amount >= 1:
        text = f"{amount:,.4f}"
    elif amount >= 0.0001:
        text = f"{amount:.6f}"
    else:
        text = f"{amount:.8f}"
    return text.rstrip("0").rstrip(".")


def portfolio_prompt_gold(current: float = 0, show_current: bool = False) -> str:
    current_line = _portfolio_current_line(show_current, f"{current:.2f} گرم")
    return (
        "💼 **ثبت دارایی — مرحله ۱ از ۹**\n\n"
        f"{current_line}"
        "مقدار **طلا** خود را به **گرم** وارد کنید.\n"
        "اگر طلا ندارید، `0` بزنید.\n\n"
        "مثال: `25.5`"
    )


def portfolio_prompt_silver(current: float = 0, show_current: bool = False) -> str:
    current_line = _portfolio_current_line(show_current, f"{current:.2f} گرم")
    return (
        "💼 **ثبت دارایی — مرحله ۲ از ۹**\n\n"
        f"{current_line}"
        "مقدار **نقره** خود را به **گرم** وارد کنید.\n"
        "اگر نقره ندارید، `0` بزنید.\n\n"
        "مثال: `120`"
    )


def portfolio_prompt_copper(current: float = 0, show_current: bool = False) -> str:
    current_line = _portfolio_current_line(show_current, f"{current:.4f} کیلو")
    return (
        "💼 **ثبت دارایی — مرحله ۳ از ۹**\n\n"
        f"{current_line}"
        "مقدار **مس** خود را به **کیلوگرم** وارد کنید.\n"
        "اگر مس ندارید، `0` بزنید.\n\n"
        "مثال: `2.5`"
    )


def portfolio_prompt_toman(current: int = 0, show_current: bool = False) -> str:
    current_line = _portfolio_current_line(show_current, f"{current:,} تومان")
    return (
        "💼 **ثبت دارایی — مرحله ۴ از ۹**\n\n"
        f"{current_line}"
        "مقدار **نقد تومان** خود را وارد کنید.\n"
        "اگر ندارید، `0` بزنید.\n\n"
        "مثال: `10000000`"
    )


def portfolio_prompt_usd(current: float = 0, show_current: bool = False) -> str:
    current_line = _portfolio_current_line(show_current, f"${current:,.2f}")
    return (
        "💼 **ثبت دارایی — مرحله ۵ از ۹**\n\n"
        f"{current_line}"
        "مقدار **دلار نقد** خود را وارد کنید.\n"
        "اگر ندارید، `0` بزنید.\n\n"
        "مثال: `500`"
    )


def portfolio_prompt_btc(current: float = 0, show_current: bool = False) -> str:
    current_line = _portfolio_current_line(show_current, f"{_format_crypto_amount(current)} BTC")
    return (
        "💼 **ثبت دارایی — مرحله ۶ از ۹**\n\n"
        f"{current_line}"
        "مقدار **بیت‌کوین (BTC)** خود را وارد کنید.\n"
        "اگر ندارید، `0` بزنید.\n\n"
        "مثال: `0.05`"
    )


def portfolio_prompt_eth(current: float = 0, show_current: bool = False) -> str:
    current_line = _portfolio_current_line(show_current, f"{_format_crypto_amount(current)} ETH")
    return (
        "💼 **ثبت دارایی — مرحله ۷ از ۹**\n\n"
        f"{current_line}"
        "مقدار **اتریوم (ETH)** خود را وارد کنید.\n"
        "اگر ندارید، `0` بزنید.\n\n"
        "مثال: `1.2`"
    )


def portfolio_prompt_trx(current: float = 0, show_current: bool = False) -> str:
    current_line = _portfolio_current_line(show_current, f"{_format_crypto_amount(current)} TRX")
    return (
        "💼 **ثبت دارایی — مرحله ۸ از ۹**\n\n"
        f"{current_line}"
        "مقدار **ترون (TRX)** خود را وارد کنید.\n"
        "اگر ندارید، `0` بزنید.\n\n"
        "مثال: `5000`"
    )


def portfolio_prompt_usdt(current: float = 0, show_current: bool = False) -> str:
    current_line = _portfolio_current_line(show_current, f"{_format_crypto_amount(current)} USDT")
    return (
        "💼 **ثبت دارایی — مرحله ۹ از ۹**\n\n"
        f"{current_line}"
        "مقدار **تتر (USDT)** خود را وارد کنید.\n"
        "اگر ندارید، `0` بزنید.\n\n"
        "مثال: `1000`"
    )

PORTFOLIO_EMPTY_ERROR = (
    "❌ حداقل یکی از دارایی‌ها باید بیشتر از صفر باشد.\n"
    "لطفاً دکمه «به‌روزرسانی دارایی» را بزنید و دوباره وارد کنید."
)

PORTFOLIO_SAVED = (
    "✅ **دارایی‌های شما ثبت شد!**\n\n"
    "از این لحظه، ارزش و سود/زیان نسبت به قیمت‌های فعلی محاسبه می‌شود.\n"
    "برای مشاهده دکمه «دارایی من» را بزنید و برای گزارش روزانه، در تنظیمات «گزارش روزانه دارایی» را فعال کنید."
)


def _pnl_emoji(value: float) -> str:
    if value > 0:
        return "🟢"
    if value < 0:
        return "🔴"
    return "⚪️"


def _format_pnl(value: float | None, pct: float | None, currency: str = "تومان") -> str:
    if value is None or pct is None:
        return "⚠️ نامشخص"
    sign = "+" if value >= 0 else ""
    return f"{_pnl_emoji(value)} {sign}{value:,.0f} {currency} ({pct:+.1f}%)"


UNPRICED_ASSET_NAMES = {"silver": "نقره", "copper": "مس"}


def unpriced_assets_note(unpriced: list[str] | None) -> str:
    """Warning that a total leaves out assets with no current price."""
    if not unpriced:
        return ""
    names = "، ".join(
        UNPRICED_ASSET_NAMES.get(asset) or CRYPTO_NAMES.get(asset, ("", asset))[1]
        for asset in unpriced
    )
    return f"\n\n⚠️ قیمت {names} در دسترس نیست؛ ارزش کل ناقص است و سود/زیان محاسبه نشد."


def portfolio_prices_unavailable(unpriced: list[str]) -> str:
    return (
        "❌ دارایی ذخیره نشد."
        f"{unpriced_assets_note(unpriced)}\n"
        "مبنای سود/زیان باید با قیمت کامل ثبت شود. لطفاً کمی بعد دوباره تلاش کنید."
    )


def _portfolio_crypto_lines(crypto_prices: dict, **amounts: float) -> str:
    lines = []
    for symbol in ("BTC", "ETH", "TRX", "USDT"):
        amount = amounts.get(f"crypto_{symbol.lower()}") or 0
        emoji, name = CRYPTO_NAMES.get(symbol, ("🪙", symbol))
        price_toman = (crypto_prices.get(symbol) or {}).get("toman") or 0
        value_toman = amount * price_toman
        lines.append(
            f"{emoji} {name}: {_format_crypto_amount(amount)} — **{value_toman:,.0f}** تومان"
        )
    return "\n".join(lines)


def portfolio_view(
    gold_grams: float,
    silver_grams: float,
    copper_kg: float,
    cash_toman: int,
    cash_usd: float,
    crypto_btc: float,
    crypto_eth: float,
    crypto_trx: float,
    crypto_usdt: float,
    crypto_prices: dict,
    total_toman: float,
    total_usd: float,
    pnl_toman: float | None,
    pnl_usd: float | None,
    pnl_pct: float | None,
    tala_price: int,
    usd_toman: float,
    silver_price: float | None,
    copper_price_kg: float | None,
    updated_at: str | None,
    stale_note: str = "",
    pnl_usd_pct: float | None = None,
    unpriced: list[str] | None = None,
) -> str:
    gold_value_toman = gold_grams * tala_price
    silver_value = (silver_grams * silver_price) if silver_price else 0
    copper_value = (copper_kg * copper_price_kg) if copper_price_kg else 0
    usd_value_toman = cash_usd * usd_toman
    crypto_lines = _portfolio_crypto_lines(
        crypto_prices,
        crypto_btc=crypto_btc,
        crypto_eth=crypto_eth,
        crypto_trx=crypto_trx,
        crypto_usdt=crypto_usdt,
    )
    silver_line = (
        f"🪙 نقره: {silver_grams:.2f} گرم — **{silver_value:,.0f}** تومان\n"
        if silver_grams or silver_price
        else ""
    )
    copper_line = (
        f"🟤 مس: {copper_kg:.4f} کیلو — **{copper_value:,.0f}** تومان\n"
        if copper_kg or copper_price_kg
        else ""
    )
    price_footer = ""
    if silver_price:
        price_footer += f"🪙 نقره: {silver_price:,.0f} تومان/گرم\n"
    if copper_price_kg:
        price_footer += f"🟤 مس: {copper_price_kg:,.0f} تومان/کیلو\n"
    updated_line = f"🕒 ثبت/به‌روزرسانی: {updated_at}\n" if updated_at else ""
    return (
        "💼 **دارایی‌های شما**\n\n"
        f"🥇 طلا: {gold_grams:.2f} گرم — **{gold_value_toman:,.0f}** تومان\n"
        f"{silver_line}"
        f"{copper_line}"
        f"💵 نقد (تومان): **{cash_toman:,}** تومان\n"
        f"💲 نقد (دلار): ${cash_usd:,.2f} — **{usd_value_toman:,.0f}** تومان\n"
        f"{crypto_lines}\n\n"
        "**💰 ارزش فعلی**\n"
        f"🇮🇷 {total_toman:,.0f} تومان\n"
        f"🌐 ${total_usd:,.2f}\n\n"
        "**📈 سود/زیان (از زمان ثبت)**\n"
        f"{_format_pnl(pnl_toman, pnl_pct)}\n"
        f"{_format_pnl(pnl_usd, pnl_usd_pct, '$')}\n\n"
        f"🏷 قیمت طلا: {tala_price:,} تومان/گرم\n"
        f"{price_footer}"
        f"💵 دلار: {usd_toman:,.0f} تومان\n"
        f"{updated_line}"
        f"{stale_note}"
        f"{unpriced_assets_note(unpriced)}"
        "\nبرای به‌روزرسانی دارایی‌ها دکمه «به‌روزرسانی» را بزنید."
    )


def portfolio_daily_report(
    date_str: str,
    gold_grams: float,
    silver_grams: float,
    copper_kg: float,
    cash_toman: int,
    cash_usd: float,
    crypto_btc: float,
    crypto_eth: float,
    crypto_trx: float,
    crypto_usdt: float,
    crypto_prices: dict,
    total_toman: float,
    total_usd: float,
    pnl_toman: float | None,
    pnl_pct: float | None,
    tala_price: int,
    usd_toman: float,
    silver_price: float | None,
    copper_price_kg: float | None,
    unpriced: list[str] | None = None,
) -> str:
    gold_value_toman = gold_grams * tala_price
    silver_value = (silver_grams * silver_price) if silver_price else 0
    copper_value = (copper_kg * copper_price_kg) if copper_price_kg else 0
    usd_value_toman = cash_usd * usd_toman
    crypto_lines = _portfolio_crypto_lines(
        crypto_prices,
        crypto_btc=crypto_btc,
        crypto_eth=crypto_eth,
        crypto_trx=crypto_trx,
        crypto_usdt=crypto_usdt,
    )
    price_lines = f"🏷 قیمت طلا: {tala_price:,} تومان/گرم\n"
    if silver_price:
        price_lines += f"🪙 نقره: {silver_price:,.0f} تومان/گرم\n"
    if copper_price_kg:
        price_lines += f"🟤 مس: {copper_price_kg:,.0f} تومان/کیلو\n"
    price_lines += f"💵 دلار: {usd_toman:,.0f} تومان"
    return (
        f"📊 **گزارش روزانه دارایی**\n"
        f"📅 {date_str}\n\n"
        f"🥇 طلا: {gold_grams:.2f} گرم — **{gold_value_toman:,.0f}** تومان\n"
        f"🪙 نقره: {silver_grams:.2f} گرم — **{silver_value:,.0f}** تومان\n"
        f"🟤 مس: {copper_kg:.4f} کیلو — **{copper_value:,.0f}** تومان\n"
        f"💵 نقد (تومان): **{cash_toman:,}** تومان\n"
        f"💲 نقد (دلار): ${cash_usd:,.2f} — **{usd_value_toman:,.0f}** تومان\n"
        f"{crypto_lines}\n\n"
        "**💰 ارزش امروز**\n"
        f"🇮🇷 {total_toman:,.0f} تومان\n"
        f"🌐 ${total_usd:,.2f}\n\n"
        "**📈 سود/زیان (از زمان ثبت)**\n"
        f"{_format_pnl(pnl_toman, pnl_pct)}\n\n"
        f"{price_lines}"
        f"{unpriced_assets_note(unpriced)}"
    )


PORTFOLIO_NOT_SET = (
    "💼 **هنوز دارایی ثبت نکرده‌اید**\n\n"
    "با دکمه «ثبت دارایی» می‌توانید طلا، نقره، مس، نقد تومان، دلار و ارزهای دیجیتال "
    "(BTC، ETH، TRX، USDT) خود را ثبت کنید و هر روز ارزش و سود/زیان را دریافت کنید."
)


# ================= HELP & ABOUT =================

def help_message() -> str:
    return (
        "📚 **راهنمای استفاده**\n\n"
        "**دکمه‌ها:**\n"
        f"{BTN_ANALYSIS} — تحلیل بازار (طلا، نقره، مس)\n"
        f"{BTN_PREDICT} — بازه محتمل قیمت (۱/۳/۷ روز)\n"
        f"{BTN_SETGOAL} — تعیین هدف و ریسک‌پذیری\n"
        f"{BTN_ADVISE} — توصیه هوشمند شخصی‌سازی‌شده\n"
        f"{BTN_CRYPTO} — قیمت ارزهای دیجیتال\n"
        f"{BTN_PORTFOLIO} — ثبت و مشاهده دارایی\n"
        f"{BTN_CHARTS} — نمودار روند قیمت‌ها\n"
        f"{BTN_HISTORY} — تاریخچه قیمت\n"
        f"{BTN_SETTINGS} — تنظیمات\n"
        f"{BTN_CALC} — تبدیل تومان به گرم طلا\n"
        f"{BTN_ABOUT} — درباره ربات\n\n"
        "**ویژگی‌ها:**\n"
        "🔔 اعلان خرید/فروش/حرکت قیمت\n"
        "📊 تحلیل لحظه‌ای بازار\n"
        "🤖 بازه محتمل قیمت + توصیه فارسی\n"
        "🪙 قیمت BTC، ETH، TRX و USDT\n"
        "📈 نمودار روند قیمت (از منو)\n"
        "💼 پیگیری دارایی (طلا، نقد، BTC/ETH/TRX/USDT) و گزارش روزانه\n"
        "⚙️ تنظیمات شخصی‌سازی\n\n"
        "👤 سازنده: @b4bak"
    )


def about_message(usd_channel: str, gold_channel: str, crypto_channel: str = "arz_247") -> str:
    # Channel names such as ecogold_ir hold "_", which legacy Markdown reads as italics.
    usd_channel, gold_channel, crypto_channel = (
        escape_markdown(name, version=1) for name in (usd_channel, gold_channel, crypto_channel)
    )
    return (
        "ℹ️ **درباره ربات**\n\n"
        "این ربات قیمت طلای ۱۸ عیار را با ترکیب دلار آزاد و اونس جهانی تحلیل می‌کند، "
        "بازه محتمل قیمت را از نوسان‌های گذشته حساب می‌کند و توصیه فارسی ارائه می‌دهد.\n\n"
        "**منابع قیمت:**\n"
        f"• دلار (فردایی تهران): @{usd_channel}\n"
        f"• طلا و اونس: @{gold_channel}\n"
        f"• ارزهای دیجیتال: والکس (پشتیبان: @{crypto_channel} و @CryptoPriceFeed)\n\n"
        "**سازنده:** @b4bak"
    )


# ================= ML / ADVISE =================

PREDICT_MODELS_MISSING = (
    "❌ مدل پیش‌بینی هنوز آموزش ندیده است.\n"
    "ادمین باید `python train_models.py` را اجرا کند."
)

SETGOAL_PROMPT_GOAL = "🎯 **هدف سرمایه‌گذاری خود را انتخاب کنید:**"
SETGOAL_PROMPT_RISK = "⚖️ **میزان ریسک‌پذیری شما:**"
SETGOAL_NEED_GOAL = (
    "🎯 ابتدا با دکمه «تعیین هدف» هدف و ریسک خود را تنظیم کنید، "
    "سپس دکمه «تحلیل هوشمند» را بزنید."
)

BTN_GOAL_SHORT = "کوتاه‌مدت (۱-۷ روز)"
BTN_GOAL_MEDIUM = "میان‌مدت (۱-۳ ماه)"
BTN_GOAL_LONG = "بلندمدت (۶+ ماه)"
BTN_GOAL_WEDDING = "پس‌انداز عروسی/طلا"
BTN_GOAL_INFLATION = "حفظ ارزش در برابر تورم"
BTN_RISK_CONS = "محافظه‌کار 🛡️"
BTN_RISK_MED = "متوسط ⚖️"
BTN_RISK_AGG = "جسورانه 🚀"


def setgoal_saved(goal_fa: str, risk_fa: str) -> str:
    return (
        "✅ **پروفایل سرمایه‌گذاری ذخیره شد**\n\n"
        f"🎯 هدف: {goal_fa}\n"
        f"⚖️ ریسک: {risk_fa}\n\n"
        "حالا می‌توانید دکمه «تحلیل هوشمند» را بزنید."
    )


def predict_message(prediction: dict) -> str:
    """The experimental XGBoost forecast, shown to admins only."""
    lines = "".join(
        f"📅 {label}: {prediction[f'pred_{h}d']:,.0f} "
        f"({prediction[f'expected_return_{h}d']:+.2f}%)\n"
        for h, label in ((1, "فردا"), (7, "۷ روز"), (30, "۳۰ روز"))
    )
    return (
        "🧪 **مدل آزمایشی (فقط مدیر)**\n\n"
        f"🏷 قیمت فعلی: {prediction['price_now']:,.0f} تومان\n"
        f"{lines}\n"
        "⚠️ این اعداد به کاربران نمایش داده نمی‌شوند."
    )


def _bubble_line(outlook: dict) -> str:
    line = f"🫧 حباب: {outlook['bubble_pct']:+.2f}%"
    if outlook["bubble_percentile"] is not None:
        line += f" (بالاتر از {outlook['bubble_percentile']:.0f}% روزهای گذشته)"
    return line


# Rules of the short outlook message.
_CLEAR_ODDS = 0.60  # a horizon leans one way from here
_FIRM_ODDS = 0.65  # medium rather than low confidence
_COIN_FLIP_BAND = 0.05
_WIDE_RANGE_PCT = 10.0  # half-width of the 7-day range
_NEAR_ZERO_BUBBLE_PCT = 0.5
_SYMMETRIC_GAP_PCT = 1.0


def _fa_digits(text: str) -> str:
    text = re.sub(r"(?<=\d)\.(?=\d)", "٫", text)  # decimal points only, not full stops
    return text.translate(str.maketrans("0123456789%", "۰۱۲۳۴۵۶۷۸۹٪"))


def _lean(up: float | None) -> int:
    if up is None:
        return 0
    return 1 if up >= _CLEAR_ODDS else -1 if up <= 1 - _CLEAR_ODDS else 0


def outlook_message(outlook: dict, status: str = "HOLD") -> str:
    """Verdict, one probability, the 7-day move and one action. Plain text.

    status is the market signal for the user's thresholds, so the advice here
    never says "buy" while the market analysis says the price is too high.
    """
    odds = {o["days"]: o["up"] for o in outlook.get("odds", [])}
    long_up, short_up = odds.get(30), odds.get(7)
    long_lean, short_lean = _lean(long_up), _lean(short_up)
    week = next((r for r in outlook.get("ranges", []) if r["days"] == 7), None)
    now = outlook["price_now"]
    down_pct = (1 - week["low"] / now) * 100 if week else 0.0
    up_pct = (week["high"] / now - 1) * 100 if week else 0.0
    wide = (down_pct + up_pct) / 2 > _WIDE_RANGE_PCT
    expensive = status == "SELL"
    conflict = expensive and long_lean > 0

    long_text = {1: "گرایش بلندمدت صعودی", -1: "گرایش بلندمدت نزولی", 0: "بلندمدت بدون جهت مشخص"}[long_lean]
    short_text = {1: "این هفته متمایل به بالا", -1: "این هفته متمایل به پایین", 0: "این هفته بدون جهت مشخص"}[short_lean]
    firm = long_up is not None and abs(long_up - 0.5) >= _FIRM_ODDS - 0.5
    confidence = "متوسط" if firm and not conflict and not wide else "پایین"
    verdict = f"{long_text}، {short_text}"
    if conflict:
        verdict += "، اما قیمت فعلی گران است"
    if long_up is None:
        verdict, confidence = "سابقه کافی برای تعیین جهت نداریم", "پایین"

    if long_up is None:
        probability = "در دسترس نیست"
    else:
        side, share = ("بالاتر", long_up) if long_up >= 0.5 else ("پایین‌تر", 1 - long_up)
        probability = f"در سابقه، {share:.0%} مواقع قیمت ۳۰ روز بعد {side} بوده"

    if week is None:
        move = "در دسترس نیست"
    else:
        # One ± figure only when both sides really are alike.
        size = (
            f"±{(down_pct + up_pct) / 2:.1f}%"
            if abs(up_pct - down_pct) <= _SYMMETRIC_GAP_PCT
            else f"از {down_pct:.1f}% کاهش تا {up_pct:.1f}% افزایش"
        )
        move = (
            f"{size} تا هفت روز "
            f"(حدود {week['low'] / 1e6:.1f} تا {week['high'] / 1e6:.1f} میلیون)"
        )

    if expensive:
        advice = "بازار بالاتر از ارزش منصفانه است ← داده‌ها به صبر کردن متمایل‌اند"
    elif long_up is None or abs(long_up - 0.5) < _COIN_FLIP_BAND or wide:
        reason = "نوسان زیاد است" if wide else "احتمال‌ها نزدیک پنجاه‌پنجاه است"
        advice = f"{reason} ← داده‌ها به صبر و دنبال نکردن قیمت متمایل‌اند"
    elif long_lean > 0 and outlook["bubble_pct"] <= _NEAR_ZERO_BUBBLE_PCT:
        advice = "حباب ناچیز یا منفی و گرایش صعودی ← داده‌ها به خرید پله‌ای یا نگهداری متمایل‌اند"
    elif long_lean > 0:
        advice = "گرایش صعودی ولی حباب مثبت ← داده‌ها به نگهداری و خرید نکردن فعلاً متمایل‌اند"
    else:
        advice = "گرایش صعودی دیده نمی‌شود ← داده‌ها به صبر متمایل‌اند"

    return _fa_digits(
        f"🧭 خلاصه: {verdict} (اطمینان {confidence})\n"
        f"📊 احتمال: {probability}\n"
        f"📏 بازه: {move}\n"
        f"💡 پیشنهاد: {advice}\n"
        "⚠️ این‌ها از سابقه قیمت است، نه تضمین آینده."
    )


_RISK_NOTES = {
    "conservative": "با ریسک محافظه‌کارانه، خرید یا فروش را در چند مرحله کوچک انجام دهید.",
    "medium": "با ریسک متوسط، بخشی را اکنون و بقیه را بعداً انجام دهید.",
    "aggressive": "حتی با ریسک بالا، کف بازه را به‌عنوان زیان ممکن در نظر بگیرید.",
}


def advice_header(
    outlook: dict, status: str, goal: str, goal_fa: str, risk: str, risk_fa: str
) -> str:
    signal_fa = {"BUY": "خرید", "SELL": "فروش", "HOLD": "نگهداری"}[status]
    emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}[status]
    week = next((r for r in outlook["ranges"] if r["days"] == 7), None)
    risk_line = ""
    if week:
        drop = (week["low"] / outlook["price_now"] - 1) * 100
        risk_line = f"📉 کف بازه ۷ روزه: {week['low']:,.0f} ({drop:+.1f}%)\n"
    long_note = (
        "ℹ️ برای هدف بلندمدت پیش‌بینی نداریم؛ این سیگنال فقط درباره زمان ورود است.\n"
        if goal in ("long", "wedding", "inflation")
        else ""
    )
    return (
        f"{emoji} **سیگنال بازار: {signal_fa}**\n"
        "بر اساس آستانه‌های شما، همان سیگنال «تحلیل بازار».\n\n"
        f"🎯 {goal_fa} | ⚖️ {risk_fa}\n"
        f"{_bubble_line(outlook)}\n"
        f"{risk_line}"
        f"{long_note}"
        f"💡 {_RISK_NOTES.get(risk, _RISK_NOTES['medium'])}"
    )


def range_health_alert(drifted: list, coverage: dict) -> str:
    lines = "\n".join(f"• {h} روز: {coverage[h][0]:.0%}" for h in drifted)
    return f"⚠️ دقت بازه قیمت از هدف ۸۰٪ فاصله گرفته است:\n{lines}"


def range_health_lines(report: dict) -> str:
    lines = ["📏 **بازه قیمت (آنچه کاربران می‌بینند)**"]
    for h, (rate, checked) in report["coverage"].items():
        if rate is not None:
            lines.append(f"• {h} روز: {rate:.0%} درست از {checked} آزمون")
    shadow = report.get("shadow")
    if shadow:
        lines.append(
            f"🧪 مدل سایه حباب (۷ روز): خطا={shadow['mae']:.2f}% | "
            f"بدون تغییر={shadow['baseline_mae']:.2f}%"
        )
    return "\n".join(lines)


def model_metrics_message(metrics: dict) -> str:
    if not metrics:
        return "📊 متریک مدل: هنوز آموزشی ثبت نشده."
    lines = ["📊 **متریک آخرین آموزش مدل**", "خطا هرچه کمتر از «بدون تغییر» باشد بهتر است."]
    for hor, m in metrics.items():
        if not isinstance(m, dict):
            continue
        if "baseline_mae" not in m:
            lines.append(f"• {hor}: متریک قدیمی؛ مدل را دوباره آموزش دهید (پنهان از کاربران)")
            continue
        shown = "✅ نمایش به کاربران" if m.get("publishable") else "❌ پنهان از کاربران"
        lines.append(
            f"• {hor}: خطا={m.get('mae', 0):.2f}% | بدون تغییر={m['baseline_mae']:.2f}% | "
            f"جهت درست={m.get('dir_acc', 0):.0f}% | آزمون={m.get('n_test', 0):.0f} | {shown}"
        )
    return "\n".join(lines)


def admin_ml_status_message(info: dict) -> str:
    from time_utils import format_shamsi

    ready = "✅ آماده" if info.get("ready") else "❌ آماده نیست"
    status = info.get("status") or {}
    state = status.get("state", "unknown")
    state_fa = {
        "idle": "بیکار",
        "running": "در حال آموزش ⏳",
        "error": "خطا ❌",
        "unknown": "نامشخص",
    }.get(state, state)
    lines = [
        "🤖 **وضعیت مدل پیش‌بینی**\n",
        f"وضعیت فایل‌ها: {ready}",
        f"وضعیت آموزش: {state_fa}",
        f"موتور: `{info.get('backend', '?')}`",
        f"تعداد ویژگی: {info.get('feature_count', 0)}",
        f"نمونه‌های قیمت: {info.get('row_samples', info.get('daily_samples', 0)):,}",
        f"روزهای پوشش: {info.get('daily_samples', 0)}",
        f"آخرین آموزش فایل: {format_shamsi(info.get('trained_at')) if info.get('trained_at') else '—'}",
    ]
    if status.get("message"):
        lines.append(f"پیام: {status['message']}")
    if status.get("last_success_at"):
        lines.append(f"آخرین موفقیت: {format_shamsi(status['last_success_at'])}")
    if status.get("last_duration_sec") is not None:
        lines.append(f"مدت آخرین آموزش: {status['last_duration_sec']:.1f}s")
    if status.get("triggered_by"):
        lines.append(f"منبع آخرین اجرا: `{status['triggered_by']}`")

    lines.append("\n**فایل‌های افق:**")
    for hor, meta in (info.get("horizons") or {}).items():
        mark = "✅" if meta.get("exists") else "❌"
        mtime = format_shamsi(meta["mtime"]) if meta.get("mtime") else None
        lines.append(
            f"{mark} {hor}: {meta.get('size_kb', 0)} KB"
            + (f" | {mtime}" if mtime else "")
        )

    last = info.get("last_prediction")
    if last and last.get("model_ready"):
        lines.append("\n**آخرین پیش‌بینی ذخیره‌شده:**")
        lines.append(
            f"الان {last.get('price_now', 0):,.0f} | "
            f"۱ر {last.get('pred_1d', 0):,.0f} ({last.get('expected_return_1d', 0):+.2f}%) | "
            f"۷ر {last.get('expected_return_7d', 0):+.2f}% | "
            f"۳۰ر {last.get('expected_return_30d', 0):+.2f}%"
        )
        if last.get("saved_at"):
            lines.append(f"زمان: {format_shamsi(last['saved_at'])}")
    return "\n".join(lines)


def admin_ml_history_message(entries: list) -> str:
    from time_utils import format_shamsi

    if not entries:
        return "📜 هنوز تاریخچه آموزشی ثبت نشده است."
    lines = ["📜 **تاریخچه آموزش (جدیدترین‌ها)**\n"]
    for i, e in enumerate(entries, 1):
        ok = "✅" if e.get("success") else "❌"
        trained = format_shamsi(e.get("trained_at")) if e.get("trained_at") else "?"
        lines.append(
            f"{i}. {ok} {trained}\n"
            f"   منبع: `{e.get('triggered_by', '?')}` | مدت: {e.get('duration_sec', 0):.1f}s"
        )
        if e.get("success") and e.get("metrics"):
            parts = []
            for hor, m in e["metrics"].items():
                if isinstance(m, dict) and "baseline_mae" in m:
                    parts.append(f"{hor}: {m['mae']:.2f}% / {m['baseline_mae']:.2f}%")
            if parts:
                lines.append("   " + " | ".join(parts))
        if e.get("error"):
            lines.append(f"   خطا: {e['error'][:120]}")
    return "\n".join(lines)


ADMIN_ML_MENU = (
    "🤖 **مدیریت مدل پیش‌بینی**\n"
    "وضعیت، دقت، تاریخچه آموزش و کنترل آموزش مجدد:"
)
ADMIN_ML_TRAINING = "⏳ آموزش مدل شروع شد… چند لحظه صبر کنید."
ADMIN_ML_TRAIN_DONE = "✅ آموزش مدل با موفقیت تمام شد."
ADMIN_ML_TRAIN_FAIL = "❌ آموزش مدل ناموفق بود."
ADMIN_ML_TRAIN_BUSY = "⏳ یک آموزش دیگر در حال اجراست. لطفاً کمی بعد دوباره تلاش کنید."
ADMIN_ML_CLEARED = "🗑 فایل‌های مدل پاک شدند. برای استفاده دوباره آموزش دهید."
ADMIN_ML_CLEAR_CONFIRM = (
    "⚠️ مطمئنید مدل‌ها پاک شوند؟\n"
    "تاریخچه آموزش نگه داشته می‌شود."
)


# ================= ERRORS =================

ERROR_GENERIC = "❌ خطایی رخ داد. لطفاً دوباره تلاش کنید."
ERROR_FETCH = "❌ خطا در دریافت اطلاعات. لطفاً دوباره تلاش کنید."
CRYPTO_LOADING = "⏳ در حال دریافت قیمت ارزهای دیجیتال…"
CRYPTO_TELEGRAM_TIMEOUT = (
    "⚠️ ارسال به تلگرام طول کشید (شبکه/پروکسی).\n"
    "لطفاً چند ثانیه بعد دوباره «🔄 به‌روزرسانی» را بزنید."
)
ERROR_NO_DATA = "❌ داده‌ای برای نمایش وجود ندارد."
ERROR_INVALID_NUMBER = "❌ لطفاً یک عدد معتبر وارد کنید."
ERROR_POSITIVE_NUMBER = "❌ مقدار باید بزرگ‌تر از صفر باشد."
ERROR_NON_NEGATIVE = "❌ مقدار نمی‌تواند منفی باشد."
ERROR_HISTORY_MENU = "❌ خطا در نمایش منوی تاریخچه"
ERROR_INTERNAL = "❌ خطای داخلی"
ERROR_ACCESS_DENIED = "❌ شما دسترسی ندارید"


# ================= ADMIN =================

ADMIN_PANEL = "👑 **پنل مدیریت**\nاز منوی زیر گزینه مورد نظر را انتخاب کنید:"
ADMIN_GENERATING_CHART = "⏳ در حال تولید نمودار..."
ADMIN_CHART_SENT = "✅ نمودار ارسال شد"
ADMIN_NO_CHART_DATA = "❌ داده کافی برای نمودار وجود ندارد"
ADMIN_EXPORT_PREP = "در حال آماده‌سازی..."
ADMIN_FILE_SENT = "✅ فایل ارسال شد"
ADMIN_BROADCAST_MENU = "📢 **ارسال پیام همگانی**\nنوع ارسال را انتخاب کنید:"
ADMIN_BROADCAST_PROMPT = "📢 پیام خود را برای ارسال به همه کاربران وارد کنید:"
ADMIN_BROADCAST_CONFIRM = "این پیام برای همه کاربران ارسال شود؟"

CHANGELOG_USER_HEADER = "📢 به‌روزرسانی ربات\n\n"
CHANGELOG_SKIPPED = "⏭ ارسال changelog رد شد. تا تغییر بعدی دوباره نمی‌پرسم."
CHANGELOG_SENDING = "⏳ در حال ارسال changelog برای همه کاربران…"
CHANGELOG_NO_DRAFT = "❌ متن changelog موجود نیست. دوباره تولید کنید."
CHANGELOG_REGENERATING = "⏳ در حال تولید دوباره متن…"
CHANGELOG_EDIT_PROMPT = (
    "✏️ **ویرایش changelog**\n\n"
    "متن جدید را ارسال کنید. این متن جایگزین پیش‌نویس فعلی می‌شود."
)
CHANGELOG_EDIT_SAVED = "✅ متن changelog به‌روز شد."
CHANGELOG_MANUAL_EMPTY = "ℹ️ تغییری برای اعلام پیدا نشد؛ یک پیش‌نویس کلی ساخته شد."
CHANGELOG_TRAINING_START = "🧠 آموزش مدل در پس‌زمینه شروع شد…"


def changelog_admin_prompt(draft: str) -> str:
    """Plain text (draft may contain Markdown-like commit subjects)."""
    return (
        "🆕 نسخه جدید آماده است\n\n"
        "متن پیشنهادی changelog:\n"
        f"{draft}\n\n"
        "ارسال برای همه کاربران؟"
    )


def changelog_broadcast_body(draft: str) -> str:
    return f"{CHANGELOG_USER_HEADER}{draft}"


def admin_broadcast_result(success: int, failed: int) -> str:
    return (
        f"✅ پیام ارسال شد\n"
        f"موفق: {success}\n"
        f"ناموفق: {failed}"
    )


def admin_stats_message(
    user_count: int,
    recent_users: int,
    active_users: int,
    notif_count: int,
    history_count: int,
    db_size: float,
) -> str:
    return (
        "📊 **آمار کلی ربات**\n\n"
        f"👥 کل کاربران: {user_count}\n"
        f"🆕 کاربران جدید (۷ روز): {recent_users}\n"
        f"✅ کاربران فعال: {active_users}\n"
        f"🔔 اعلان فعال: {notif_count}\n"
        f"📈 رکوردهای قیمت: {history_count}\n"
        f"💾 حجم دیتابیس: {db_size:.2f} MB"
    )


def admin_users_message(
    user_count: int,
    recent_7d: int,
    recent_30d: int,
    notif_on: int,
    notif_off: int,
) -> str:
    rate = (notif_on / user_count * 100) if user_count > 0 else 0
    return (
        "👥 **آمار کاربران**\n\n"
        f"📊 کل: {user_count}\n"
        f"🆕 ۷ روز اخیر: {recent_7d}\n"
        f"🆕 ۳۰ روز اخیر: {recent_30d}\n"
        f"🔔 اعلان فعال: {notif_on}\n"
        f"🔕 اعلان غیرفعال: {notif_off}\n"
        f"📊 نرخ فعال‌سازی: {rate:.1f}%"
    )


def data_freshness_alert(problems: list[str]) -> str:
    return "⚠️ داده‌ها به‌روز نمی‌شوند:\n" + "\n".join(f"• {p}" for p in problems)


def data_freshness_recovered(sources: list[str]) -> str:
    return "✅ داده‌ها دوباره به‌روز می‌شوند:\n" + "\n".join(f"• {s}" for s in sources)


def admin_health_check(status_lines: list[str]) -> str:
    return "🔍 **چک سلامت ربات**\n\n" + "\n".join(status_lines)
