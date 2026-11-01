"""Slow requests must not block other users, and conversations must stay in order."""

import asyncio
import unittest

from telegram import Update, User
from telegram.ext import ApplicationBuilder, CommandHandler, ConversationHandler, MessageHandler, filters

from update_processing import PerUserUpdateProcessor

ASKING = 1


def text_update(app, update_id, user_id, text):
    entities = [{"type": "bot_command", "offset": 0, "length": len(text)}] if text.startswith("/") else []
    return Update.de_json(
        {
            "update_id": update_id,
            "message": {
                "message_id": update_id,
                "date": 0,
                "chat": {"id": user_id, "type": "private"},
                "from": {"id": user_id, "is_bot": False, "first_name": "t"},
                "text": text,
                "entities": entities,
            },
        },
        app.bot,
    )


class TestPerUserUpdateProcessor(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.processor = PerUserUpdateProcessor(16)
        self.app = ApplicationBuilder().token("1:test").concurrent_updates(self.processor).build()
        # What initialize() would fetch from Telegram; the handlers below never call it.
        self.app._initialized = True
        self.app.bot._bot_user = User(id=1, first_name="bot", is_bot=True, username="test_bot")
        self.release_start = asyncio.Event()
        self.started = asyncio.Event()
        self.seen = []

        async def start(update, context):
            self.started.set()
            await self.release_start.wait()
            self.seen.append(("start", update.effective_user.id))
            return ASKING

        async def answer(update, context):
            self.seen.append(("answer", update.effective_user.id))
            return ConversationHandler.END

        async def fallback_text(update, context):
            self.seen.append(("outside", update.effective_user.id))

        async def help_command(update, context):
            self.seen.append(("help", update.effective_user.id))

        self.app.add_handler(CommandHandler("help", help_command))
        self.app.add_handler(
            ConversationHandler(
                entry_points=[CommandHandler("start", start)],
                states={ASKING: [MessageHandler(filters.TEXT & ~filters.COMMAND, answer)]},
                fallbacks=[],
            )
        )
        self.app.add_handler(MessageHandler(filters.TEXT, fallback_text))

    def _submit(self, update):
        return asyncio.create_task(
            self.processor.process_update(update, self.app.process_update(update))
        )

    async def test_slow_user_does_not_block_another_user(self):
        slow = self._submit(text_update(self.app, 1, 100, "/start"))
        await asyncio.wait_for(self.started.wait(), timeout=2)
        await asyncio.wait_for(self._submit(text_update(self.app, 2, 200, "/help")), timeout=1)
        self.assertEqual(self.seen, [("help", 200)])
        self.release_start.set()
        await asyncio.wait_for(slow, timeout=2)

    async def test_conversation_reply_waits_for_its_own_entry_point(self):
        first = self._submit(text_update(self.app, 1, 100, "/start"))
        await asyncio.wait_for(self.started.wait(), timeout=2)
        second = self._submit(text_update(self.app, 2, 100, "my answer"))
        await asyncio.sleep(0.01)
        self.assertEqual(self.seen, [])
        self.release_start.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=2)
        self.assertEqual(self.seen, [("start", 100), ("answer", 100)])


if __name__ == "__main__":
    unittest.main()
