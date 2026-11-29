"""The bot must get through startup: every handler and job it registers has to exist."""

import unittest
from unittest import mock

import main


class TestStartup(unittest.TestCase):
    def test_main_registers_handlers_and_jobs(self):
        app = mock.MagicMock()
        builder = mock.MagicMock()
        for step in ("token", "request", "concurrent_updates", "post_init"):
            getattr(builder.return_value, step).return_value = builder.return_value
        builder.return_value.build.return_value = app
        with mock.patch.object(main, "ApplicationBuilder", builder), mock.patch.object(
            main, "HTTPXRequest"
        ), mock.patch.object(main, "init_schema"), mock.patch.object(main, "BOT_TOKEN", "x"):
            main.main()
        app.run_polling.assert_called_once()
        self.assertTrue(app.job_queue.run_daily.called)


if __name__ == "__main__":
    unittest.main()
