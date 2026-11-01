"""Update processing that keeps one slow request from holding up other users."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable

from telegram import Update
from telegram.ext import BaseUpdateProcessor


class PerUserUpdateProcessor(BaseUpdateProcessor):
    """Run different users concurrently and each user's updates strictly in order.

    ConversationHandler needs updates in order, but its state is per user, so ordering
    within a user is enough for it to work. An update takes its user's lock before a
    concurrency slot, so one user's queued updates cannot use up the slots.
    """

    def __init__(self, max_concurrent_updates: int):
        super().__init__(max_concurrent_updates)
        self._user_locks: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def process_update(self, update: object, coroutine: Awaitable) -> None:
        user = update.effective_user if isinstance(update, Update) else None
        if user is None:
            await super().process_update(update, coroutine)
            return
        async with self._user_locks[user.id]:
            await super().process_update(update, coroutine)

    async def do_process_update(self, update: object, coroutine: Awaitable) -> None:
        await coroutine

    async def initialize(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass
