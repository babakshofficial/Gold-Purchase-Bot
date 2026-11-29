"""Main menu buttons, and buttons in place of typed commands."""

import asyncio
import re
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import main
import messages as msg

COMMAND = re.compile(
    r"(?<![\w/.@])/(start|gold|predict|advise|setgoal|crypto|portfolio|history|"
    r"settings|calc|help|about|broadcast|cancel)\b"
)


def _data(markup):
    return [button.callback_data for row in markup.inline_keyboard for button in row]


class TestMainMenuButton(unittest.TestCase):
    def test_home_keeps_the_message_and_ends_input(self):
        query = SimpleNamespace(
            data=main.HOME_DATA,
            answer=AsyncMock(),
            message=SimpleNamespace(chat_id=1, delete=AsyncMock()),
            from_user=SimpleNamespace(id=1),
        )
        context = SimpleNamespace(user_data={"waiting_for_calc": True}, bot=AsyncMock())
        with patch.object(main, "show_menu", AsyncMock()) as show_menu:
            state = asyncio.run(
                main.go_home(SimpleNamespace(callback_query=query), context)
            )
        self.assertEqual(state, main.ConversationHandler.END)
        query.message.delete.assert_not_awaited()
        self.assertNotIn("waiting_for_calc", context.user_data)
        show_menu.assert_awaited_once()

    def test_every_conversation_accepts_home(self):
        handler = main.conversation(entry_points=[], states={})
        patterns = [
            h.pattern.pattern
            for h in handler.fallbacks
            if isinstance(h, main.CallbackQueryHandler)
        ]
        self.assertIn(f"^{main.HOME_DATA}$", patterns)

    def test_sub_menus_offer_back_and_main_menu(self):
        self.assertEqual(
            _data(main.kb_back(main.NAV_SETTINGS)),
            [main.nav_back(main.NAV_SETTINGS), main.nav_back(main.NAV_MAIN)],
        )
        self.assertEqual(
            _data(main.kb_back(main.NAV_MAIN)), [main.nav_back(main.NAV_MAIN)]
        )


class TestNoTypedCommands(unittest.TestCase):
    def test_message_texts_name_buttons_instead(self):
        texts = [v for k, v in vars(msg).items() if k.isupper() and isinstance(v, str)]
        texts += [
            msg.help_message(),
            msg.setgoal_saved("a", "b"),
            msg.alert_buy("t", "v", 1, 2, 3),
            msg.alert_sell("t", "v", 1, 2, 3, personal=True),
            msg.alert_significant_move("t", 1, 2, 3),
        ]
        for text in texts:
            self.assertIsNone(COMMAND.search(text), text)


if __name__ == "__main__":
    unittest.main()
