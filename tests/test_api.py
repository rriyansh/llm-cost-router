import os
import tempfile
import unittest
from unittest import mock

from src.cache import SemanticCache
from src.security import RateLimiter
from src.service import RouterService
from src.stats import StatsTracker
from tests.test_core import ENV, FakeEmbedder, FakeResponse, good_body

try:
    from fastapi.testclient import TestClient
except (ImportError, RuntimeError):
    TestClient = None

TOKEN = "a-very-long-test-token-1234567890"


@unittest.skipIf(TestClient is None, "httpx is not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        import api

        self.folder = tempfile.TemporaryDirectory()
        service = RouterService(
            embedder=FakeEmbedder(),
            cache=SemanticCache(file_path=os.path.join(self.folder.name, "cache.json")),
            stats=StatsTracker(file_path=os.path.join(self.folder.name, "stats.json")),
            limiter=RateLimiter(100, 60),
        )
        self.env = mock.patch.dict(os.environ, dict(ENV, API_ACCESS_TOKEN=TOKEN))
        self.env.start()
        self.service_patch = mock.patch("api.get_service", return_value=service)
        self.service_patch.start()
        self.client = TestClient(api.app)
        self.headers = {"Authorization": "Bearer " + TOKEN}

    def tearDown(self):
        self.service_patch.stop()
        self.env.stop()
        self.folder.cleanup()

    def test_health_needs_no_token(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)

    def test_missing_token_is_rejected(self):
        response = self.client.post("/v1/route", json={"prompt": "hello"})
        self.assertEqual(response.status_code, 401)

    def test_wrong_token_is_rejected(self):
        headers = {"Authorization": "Bearer wrong-token-wrong-token"}
        response = self.client.post("/v1/route", json={"prompt": "hello"}, headers=headers)
        self.assertEqual(response.status_code, 401)

    def test_unconfigured_server_refuses_requests(self):
        with mock.patch.dict(os.environ, {"API_ACCESS_TOKEN": "change_me_to_a_long_random_string"}):
            response = self.client.post("/v1/route", json={"prompt": "hello"}, headers=self.headers)
        self.assertEqual(response.status_code, 503)

    def test_route_then_cache_hit(self):
        fake = FakeResponse(200, good_body("Paris"))
        with mock.patch("src.llm_client.requests.post", return_value=fake):
            first = self.client.post("/v1/route", json={"prompt": "What is the capital of France?"}, headers=self.headers)
            second = self.client.post("/v1/route", json={"prompt": "What is the capital of France?"}, headers=self.headers)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json()["text"], "Paris")
        self.assertEqual(second.json()["route"], "cache")

    def test_sse_publishes_decision_before_usage_and_does_not_expose_cache_match(self):
        with mock.patch("src.llm_client.requests.post", return_value=FakeResponse(200, good_body("Paris"))):
            response = self.client.post("/v1/route/stream", json={"prompt": "What is the capital of France?"}, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertLess(response.text.index("event: decision"), response.text.index("event: result"))
        self.assertIn('"usage_source": "provider"', response.text)
        self.assertNotIn("matched_prompt", response.text)

    def test_sse_missing_auth_and_provider_errors(self):
        self.assertEqual(self.client.post("/v1/route/stream", json={"prompt":"hello"}).status_code, 401)
        with mock.patch("src.llm_client.requests.post", return_value=FakeResponse(401, {})):
            response = self.client.post("/v1/route/stream", json={"prompt":"hello"},headers=self.headers)
        self.assertIn("event: route_error", response.text)
        self.assertIn('"provider_attempts": 1', response.text)

    def test_bad_force_route_is_rejected(self):
        body = {"prompt": "hello", "force_route": "banana"}
        response = self.client.post("/v1/route", json=body, headers=self.headers)
        self.assertEqual(response.status_code, 422)

    def test_model_failure_gives_502(self):
        with mock.patch("src.llm_client.requests.post", return_value=FakeResponse(401, {})):
            response = self.client.post("/v1/route", json={"prompt": "hello there"}, headers=self.headers)
        self.assertEqual(response.status_code, 502)

    def test_empty_completion_usage_is_recorded_without_becoming_a_success(self):
        body = good_body(None, 100, 50)
        body["choices"][0]["finish_reason"] = "length"
        prices = {"FAST_INPUT_PRICE": "1", "FAST_OUTPUT_PRICE": "2"}
        payload = {"prompt": "What is the capital of France?"}
        with mock.patch.dict(os.environ, prices), mock.patch(
            "src.llm_client.requests.post", return_value=FakeResponse(200, body)
        ) as post:
            error = self.client.post("/v1/route", json=payload, headers=self.headers)
            streamed_error = self.client.post("/v1/route/stream", json=payload, headers=self.headers)
            self.assertEqual(post.call_count, 2, "failed responses must not enter cache")

        self.assertEqual(error.status_code, 502)
        self.assertIn("event: route_error", streamed_error.text)
        self.assertNotIn("event: result", streamed_error.text)
        stats = self.client.get("/v1/stats", headers=self.headers).json()
        self.assertEqual(stats["errors"], 2)
        self.assertEqual(stats["total_requests"], 0)
        self.assertEqual(stats["failed_reported_usage_calls"], 2)
        self.assertEqual(stats["provider_reported_input_tokens"], 200)
        self.assertEqual(stats["provider_reported_output_tokens"], 100)
        self.assertAlmostEqual(stats["total_spent"], (200 + 2 * 100) / 1_000_000)
        self.assertEqual(stats["total_saved"], 0)

    def test_stats_endpoint(self):
        response = self.client.get("/v1/stats", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertIn("total_requests", response.json())


if __name__ == "__main__":
    unittest.main()
