"""OpenRouter LLM advisor for Persian gold market advice."""

from __future__ import annotations

import os
from typing import Any

from llm_client import openrouter_chat


_SIGNAL_FA = {"BUY": "خرید", "SELL": "فروش", "HOLD": "نگهداری"}


def _fallback_advice(user_goal: str, user_risk: str, outlook: dict, signal: str) -> str:
    return (
        "🤖 تحلیل هوشمند (آفلاین):\n"
        f"هدف شما «{user_goal}» و ریسک «{user_risk}» است. "
        f"حباب فعلی بازار {outlook.get('bubble_pct', 0):+.2f}% است.\n"
        f"{'✅' if signal == 'BUY' else '🔴' if signal == 'SELL' else '🟡'} "
        f"سیگنال بازار: {_SIGNAL_FA.get(signal, signal)}.\n"
        "⚠️ این تحلیل توصیه مالی قطعی نیست."
    )


async def get_persian_advice(
    user_goal: str,
    user_risk: str,
    outlook: dict,
    signal: str,
    portfolio: dict | None = None,
) -> str:
    """Call OpenRouter LLM for natural Persian financial advice."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return _fallback_advice(user_goal, user_risk, outlook, signal)

    system_prompt = """تو یک مشاور مالی متخصص در بازار طلای ایران هستی.
وظیفه تو ارائه تحلیل و توصیه به زبان فارسی ساده و قابل فهم است.
نکات مهم:
- همیشه تأکید کن که این توصیه مالی قطعی نیست و مسئولیت با کاربر است.
- هیچ قیمت یا جهت آینده‌ای پیش‌بینی نکن؛ بازه‌ها فقط نوسان معمول گذشته‌اند.
- سیگنال بازار را تغییر نده و توصیه‌ای خلاف آن نده.
- از اعداد و درصدها به فارسی استفاده کن.
- لحن دوستانه و حرفه‌ای داشته باش.
- پاسخ را در ۳-۵ جمله کوتاه بنویس.
- از ایموجی مناسب استفاده کن."""

    port_line = f"پرتفوی کاربر: {portfolio}" if portfolio else ""
    range_lines = "".join(
        f"- بازه محتمل {r['days']} روزه: {r['low']:,.0f} تا {r['high']:,.0f} تومان\n"
        for r in outlook.get("ranges", [])
    )
    user_prompt = f"""اطلاعات بازار طلا:
- قیمت فعلی هر گرم طلای ۱۸ عیار: {outlook.get('price_now', 0):,.0f} تومان
- قیمت منصفانه: {outlook.get('fair', 0):,.0f} تومان
- حباب: {outlook.get('bubble_pct', 0):+.2f}%
{range_lines}- نرخ دلار: {outlook.get('usd_toman', 'N/A')} تومان
- انس جهانی: {outlook.get('ounce', 'N/A')} دلار

پروفایل کاربر:
- هدف: {user_goal}
- ریسک‌پذیری: {user_risk}
- سیگنال بازار: {signal}

{port_line}

بر اساس این اطلاعات، یک توصیه کوتاه و عملی به فارسی بده."""

    content = await openrouter_chat(
        system=system_prompt,
        user=user_prompt,
        max_tokens=300,
        temperature=0.7,
        title="Gold Bot",
        timeout=15.0,
    )
    if not content:
        return _fallback_advice(user_goal, user_risk, outlook, signal)
    return f"🤖 تحلیل هوشمند:\n{content}"
