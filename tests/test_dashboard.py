import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from src.cache import SemanticCache
from src.security import RateLimiter
from src.service import RouterService
from src.stats import StatsTracker
from tests.test_core import ENV, FakeResponse, good_body

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class DashboardTests(unittest.TestCase):
    def test_recent_requests_are_bounded_prompt_free_and_independently_clearable(self):
        with tempfile.TemporaryDirectory() as directory:
            router = RouterService(
                cache=SemanticCache(file_path=str(Path(directory) / "cache.json")),
                stats=StatsTracker(file_path=str(Path(directory) / "stats.json")),
                limiter=RateLimiter(100, 60),
            )
            router.cache.add("Fixture cache prompt", [1.0], "Fixture cache answer", "simple")
            with (
                mock.patch.dict(os.environ, ENV),
                mock.patch("src.service.RouterService", return_value=router),
                mock.patch("src.llm_client.requests.post", return_value=FakeResponse(200, good_body("Fixture answer"))) as post,
            ):
                app = AppTest.from_file(str(APP_PATH)).run()
                app.sidebar.radio[0].set_value("Always Fast model").run()
                for index in range(12):
                    app.text_area[0].set_value(f"Reply to test-user@example.test, request {index}")
                    next(button for button in app.button if button.label == "Send").click().run()
                    self.assertFalse(app.exception)
                self.assertEqual(post.call_count, 12)

                recent = app.table[0].value
                self.assertEqual(recent["Request"].tolist(), list(range(12, 2, -1)))
                self.assertEqual(
                    list(recent.columns),
                    ["Request", "Route", "Latency (s)", "Spent ($)", "Saved ($)"],
                )
                self.assertNotIn("example.test", str(app.session_state.history))
                self.assertEqual(router.stats.summary()["total_requests"], 12)
                self.assertEqual(router.cache.size(), 1)
                self.assertEqual(app.session_state.last_result["text"], "Fixture answer")

                next(button for button in app.button if button.label == "Clear recent requests").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.table), 0)
                self.assertEqual(app.session_state.history, [])
                self.assertEqual(router.cache.size(), 1)
                self.assertEqual(router.stats.summary()["total_requests"], 12)
                self.assertEqual(app.session_state.last_result["text"], "Fixture answer")
