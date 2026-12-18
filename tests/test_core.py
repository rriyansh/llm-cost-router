import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import requests

from src import llm_client
from src.cache import SemanticCache
from src.llm_client import LLMError
from src.router import QueryRouter
from src.security import (
    RateLimiter,
    RateLimitError,
    ValidationError,
    check_base_url,
    find_sensitive_data,
    redact_secrets,
    strip_images,
    validate_prompt,
)
from src.service import RouterService
from src.stats import StatsTracker

ENV = {
    "FAST_API_KEY": "gsk_test1234567890abcdef",
    "HEAVY_API_KEY": "gsk_heavy1234567890abcdef",
    "FAST_BASE_URL": "https://example.com/v1",
    "HEAVY_BASE_URL": "https://example.com/v1",
}


class FakeEmbedder:
    def embed(self, text):
        vector = np.zeros(384, dtype=np.float32)
        for word in text.lower().split():
            digest = hashlib.md5(word.encode("utf-8")).hexdigest()
            vector[int(digest, 16) % 384] += 1.0
        length = np.linalg.norm(vector)
        if length > 0:
            vector = vector / length
        return vector.astype(np.float32)


class FakeResponse:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self.body = body
        self.text = "error text"

    def json(self):
        if self.body is None:
            raise ValueError("no json")
        return self.body


def good_body(text="Hello", prompt_tokens=10, completion_tokens=20):
    return {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


class SecurityTests(unittest.TestCase):
    def test_validate_prompt_trims_text(self):
        self.assertEqual(validate_prompt("  hello  "), "hello")

    def test_validate_prompt_rejects_empty(self):
        with self.assertRaises(ValidationError):
            validate_prompt("   ")

    def test_validate_prompt_rejects_long_text(self):
        with self.assertRaises(ValidationError):
            validate_prompt("a" * 5000)

    def test_validate_prompt_removes_control_characters(self):
        self.assertEqual(validate_prompt("hi\x00there"), "hithere")

    def test_sensitive_data_detection(self):
        self.assertIn("email address", find_sensitive_data("mail me at a@b.com"))
        self.assertIn("credit card number", find_sensitive_data("card 4111 1111 1111 1111"))
        self.assertIn("API key", find_sensitive_data("my key is sk-abcdefghijklmnop1234"))
        self.assertIn("password", find_sensitive_data("password: hunter2"))
        self.assertEqual(find_sensitive_data("What is the capital of France?"), [])

    def test_base_url_rules(self):
        self.assertTrue(check_base_url("https://api.groq.com/openai/v1"))
        self.assertTrue(check_base_url("http://localhost:11434/v1"))
        self.assertFalse(check_base_url("http://api.example.com/v1"))
        self.assertFalse(check_base_url("ftp://example.com"))
        self.assertFalse(check_base_url(""))

    def test_redact_secrets(self):
        self.assertEqual(redact_secrets("bad key abc123", ["abc123"]), "bad key ***")

    def test_strip_images(self):
        text = "hi ![x](http://evil.com/a.png) there"
        self.assertEqual(strip_images(text), "hi [image removed] there")

    def test_rate_limiter(self):
        limiter = RateLimiter(2, 60)
        limiter.check()
        limiter.check()
        with self.assertRaises(RateLimitError):
            limiter.check()


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.folder.name, "cache.json")
        self.embedder = FakeEmbedder()

    def tearDown(self):
        self.folder.cleanup()

    def test_hit_and_miss(self):
        cache = SemanticCache(file_path=self.path)
        vector = self.embedder.embed("capital of france")
        cache.add("capital of france", vector, "Paris", "simple")
        text, score, matched = cache.search(vector)
        self.assertEqual(text, "Paris")
        self.assertEqual(matched, "capital of france")
        other = self.embedder.embed("quantum chromodynamics lattice")
        text, score, matched = cache.search(other)
        self.assertIsNone(text)

    def test_cosine_uses_direction_after_rounded_embeddings_are_reloaded(self):
        query = np.full(128, 1 / np.sqrt(128), dtype=np.float32)
        cache = SemanticCache(file_path=self.path)
        cache.add("first prompt", query, "Paris", "simple", scope="profile")
        loaded = SemanticCache(file_path=self.path)
        self.assertEqual(loaded.search(query, 1.0, scope="profile"), ("Paris", 1.0, "first prompt"))
        self.assertIsNone(loaded.search(query, 1.0, scope="other")[0])

    def test_cosine_skips_zero_and_nonfinite_embedding_directions(self):
        cache = SemanticCache(file_path=self.path)
        cache.add("valid prompt", np.array([1.0, 0.0]), "Valid", "simple")
        cache.add("empty direction", np.zeros(2), "Do not reuse", "simple")
        self.assertEqual(cache.search(np.zeros(2), 0.0), (None, 0.0, ""))
        self.assertEqual(cache.search(np.array([np.nan, 0.0]), 0.9), (None, 0.0, ""))
        self.assertEqual(cache.search(np.array([-1.0, 0.0]), 0.0), (None, -1.0, ""))

    def test_custom_threshold(self):
        cache = SemanticCache(file_path=self.path)
        vector = self.embedder.embed("capital of france")
        cache.add("capital of france", vector, "Paris", "simple")
        close = self.embedder.embed("capital of france please")
        text, score, matched = cache.search(close, threshold=0.99)
        self.assertIsNone(text)
        text, score, matched = cache.search(close, threshold=0.5)
        self.assertEqual(text, "Paris")

    def test_data_survives_restart(self):
        cache = SemanticCache(file_path=self.path)
        vector = self.embedder.embed("capital of france")
        cache.add("capital of france", vector, "Paris", "simple")
        reloaded = SemanticCache(file_path=self.path)
        self.assertEqual(reloaded.size(), 1)
        text, score, matched = reloaded.search(vector)
        self.assertEqual(text, "Paris")

    def test_different_embedding_dimensions_survive_restart(self):
        first = np.array([1.0, 0.0])
        second = np.array([1.0, 0.0, 0.0])
        cache = SemanticCache(file_path=self.path)
        cache.add("old profile", first, "Old answer", "simple", scope="old")
        cache.add("new profile", second, "New answer", "complex", scope="new")
        loaded = SemanticCache(file_path=self.path)
        self.assertEqual(loaded.size(), 2)
        self.assertEqual(loaded.search(first, scope="old")[0], "Old answer")
        self.assertEqual(loaded.search(second, scope="new")[0], "New answer")
        self.assertIsNone(loaded.search(first, scope="new")[0])

    def test_oldest_item_is_removed_when_full(self):
        cache = SemanticCache(file_path=self.path, max_items=2)
        first = self.embedder.embed("alpha one")
        cache.add("alpha one", first, "A", "simple")
        cache.add("beta two", self.embedder.embed("beta two"), "B", "simple")
        cache.add("gamma three", self.embedder.embed("gamma three"), "C", "simple")
        self.assertEqual(cache.size(), 2)
        text, score, matched = cache.search(first)
        self.assertIsNone(text)

    def test_expired_items_are_dropped_on_load(self):
        cache = SemanticCache(file_path=self.path, ttl_hours=1)
        cache.add("old one", self.embedder.embed("old one"), "Old", "simple")
        cache.created[0] = cache.created[0] - 7200
        cache.save()
        reloaded = SemanticCache(file_path=self.path, ttl_hours=1)
        self.assertEqual(reloaded.size(), 0)

    def test_corrupt_file_is_ignored(self):
        with open(self.path, "w", encoding="utf-8") as file:
            file.write("this is not json")
        cache = SemanticCache(file_path=self.path)
        self.assertEqual(cache.size(), 0)

    def test_malformed_persisted_cache_is_ignored_before_use(self):
        valid = {
            "prompts": ["question"], "responses": ["answer"], "routes": ["simple"],
            "created": [4_102_444_800], "embeddings": [[1.0]], "scopes": [None],
        }
        for field, value in (
            ("prompts", [1]), ("routes", [{}]), ("responses", "a"),
            ("scopes", {"key": None}), ("created", ["NaN"]), ("created", [10**400]),
        ):
            with self.subTest(field=field, value=value):
                with open(self.path, "w", encoding="utf-8") as file:
                    json.dump(dict(valid, **{field: value}), file)
                self.assertEqual(SemanticCache(file_path=self.path).list_items(), [])

    def test_clear(self):
        cache = SemanticCache(file_path=self.path)
        cache.add("x y", self.embedder.embed("x y"), "R", "complex")
        cache.clear()
        self.assertEqual(cache.size(), 0)
        self.assertEqual(SemanticCache(file_path=self.path).size(), 0)

    def test_list_items(self):
        cache = SemanticCache(file_path=self.path)
        cache.add("x y", self.embedder.embed("x y"), "R", "complex")
        items = cache.list_items(5)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["Answered by"], "Heavy model")


class StatsTests(unittest.TestCase):
    def test_record_summary_and_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "stats.json")
            stats = StatsTracker(file_path=path)
            stats.record("cache", 0.5, 0.0, 0.1)
            stats.record("simple", 0.2, 0.1, 0.3)
            stats.record_error()
            summary = stats.summary()
            self.assertEqual(summary["total_requests"], 2)
            self.assertEqual(summary["cache_hits"], 1)
            self.assertAlmostEqual(summary["hit_rate"], 50.0)
            self.assertEqual(summary["errors"], 1)
            reloaded = StatsTracker(file_path=path)
            self.assertEqual(reloaded.summary()["total_requests"], 2)
            reloaded.reset()
            self.assertEqual(reloaded.summary()["total_requests"], 0)


    def test_reload_ignores_unrepresentable_stats_and_keeps_valid_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "stats.json")
            with open(path, "w", encoding="utf-8") as snapshot:
                snapshot.write(
                    '{"total_requests": 4, "cache_hits": 1, "errors": 2, '
                    '"total_saved": 0.75, "total_spent": 1e999, "total_latency": NaN, '
                    '"provider_attempts": ' + ("9" * 400) + '}'
                )

            stats = StatsTracker(file_path=path)
            summary = stats.summary()
            self.assertEqual(summary["total_requests"], 4)
            self.assertEqual(summary["hit_rate"], 25.0)
            self.assertEqual(summary["errors"], 2)
            self.assertEqual(summary["total_saved"], 0.75)
            self.assertEqual(summary["total_spent"], 0.0)
            self.assertEqual(summary["average_latency"], 0.0)
            self.assertEqual(summary["provider_attempts"], 0)
            json.dumps(summary, allow_nan=False)

            stats.record("simple", 0.25, 0.5, 1.0, provider_attempts=1)
            reloaded = StatsTracker(file_path=path).summary()
            self.assertEqual(reloaded["total_requests"], 5)
            self.assertEqual(reloaded["total_saved"], 1.0)
            self.assertEqual(reloaded["total_spent"], 0.5)
            self.assertEqual(reloaded["provider_attempts"], 1)
            json.dumps(reloaded, allow_nan=False)


class RouterTests(unittest.TestCase):
    def test_simple_prefix_scoring_uses_a_word_boundary(self):
        embedding = np.array([1.0], dtype=np.float32)
        router = QueryRouter(lambda _: embedding)
        _, _, reasons = router.classify("  define cache  ", embedding)
        self.assertTrue(any("Starts like a simple question" in reason for reason in reasons))
        _, _, reasons = router.classify("defineX cache", embedding)
        self.assertFalse(any("Starts like a simple question" in reason for reason in reasons))

    def setUp(self):
        self.embedder = FakeEmbedder()
        self.router = QueryRouter(self.embedder.embed)

    def test_complex_prompt(self):
        prompt = "Explain step by step how to design a scalable microservices architecture"
        route, score, reasons = self.router.classify(prompt, self.embedder.embed(prompt))
        self.assertEqual(route, "complex")
        self.assertGreater(len(reasons), 1)

    def test_simple_prompt(self):
        prompt = "What is the capital of France?"
        route, score, reasons = self.router.classify(prompt, self.embedder.embed(prompt))
        self.assertEqual(route, "simple")

    def test_specialist_short_prompt_uses_heavy_route(self):
        prompt = "What is the dosage?"
        route, _, _ = self.router.classify(prompt, self.embedder.embed(prompt))
        self.assertEqual(route, "complex")

    def test_code_block_adds_points(self):
        prompt = "Fix this:\n```\nprint(1)\n```\nPlease refactor it in detail."
        route, score, reasons = self.router.classify(prompt, self.embedder.embed(prompt))
        self.assertEqual(route, "complex")


class LLMClientTests(unittest.TestCase):
    def test_redirect_is_not_treated_as_completion_even_if_body_looks_valid(self):
        with mock.patch.dict(os.environ, ENV), mock.patch(
            "src.llm_client.requests.post", return_value=FakeResponse(307, good_body())
        ) as post:
            with self.assertRaisesRegex(LLMError, "redirected") as failure:
                llm_client.call_llm("Hello", "simple")
            self.assertEqual(failure.exception.provider_attempts, 1)
            post.assert_called_once()
            self.assertFalse(post.call_args.kwargs["allow_redirects"])

    def setUp(self):
        self.env = mock.patch.dict(os.environ, ENV)
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_successful_call(self):
        response = FakeResponse(200, good_body("Hi", 100, 50))
        with mock.patch("src.llm_client.requests.post", return_value=response):
            result = llm_client.call_llm("hello", "simple")
        self.assertEqual(result["text"], "Hi")
        self.assertEqual(result["input_tokens"], 100)
        self.assertEqual(result["output_tokens"], 50)

    def test_non_text_content_is_rejected_without_losing_usage(self):
        for content in ({"text": "not a string"}, ["not a string"], 0, False):
            with self.subTest(content=content):
                response = FakeResponse(200, good_body(content))
                with mock.patch("src.llm_client.requests.post", return_value=response) as post:
                    with self.assertRaisesRegex(LLMError, "Unexpected API response format") as raised:
                        llm_client.call_llm("hello", "simple")
                post.assert_called_once()
                self.assertEqual(raised.exception.reported_input, 10)
                self.assertEqual(raised.exception.reported_output, 20)

    def test_missing_key(self):
        with mock.patch.dict(os.environ, {"FAST_API_KEY": ""}):
            with self.assertRaises(LLMError):
                llm_client.call_llm("hello", "simple")

    def test_placeholder_key_is_rejected(self):
        with mock.patch.dict(os.environ, {"FAST_API_KEY": "your_key_here"}):
            with self.assertRaises(LLMError):
                llm_client.call_llm("hello", "simple")

    def test_http_url_is_rejected(self):
        with mock.patch.dict(os.environ, {"FAST_BASE_URL": "http://example.com/v1"}):
            with self.assertRaises(LLMError):
                llm_client.call_llm("hello", "simple")

    def test_unauthorized_key(self):
        with mock.patch("src.llm_client.requests.post", return_value=FakeResponse(401, {})):
            with self.assertRaises(LLMError) as context:
                llm_client.call_llm("hello", "simple")
        self.assertIn("rejected", str(context.exception))

    def test_retry_then_success(self):
        responses = [FakeResponse(503, {}), FakeResponse(200, good_body("Ok"))]
        with mock.patch("src.llm_client.requests.post", side_effect=responses) as post:
            with mock.patch("src.llm_client.time.sleep"):
                result = llm_client.call_llm("hello", "simple")
        self.assertEqual(result["text"], "Ok")
        self.assertEqual(post.call_count, 2)

    def test_ambiguous_transport_errors_do_not_replay_the_post(self):
        for error_type in (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError):
            with self.subTest(error=error_type.__name__):
                responses = [error_type(ENV["FAST_API_KEY"]), FakeResponse(200, good_body("retry"))]
                with mock.patch("src.llm_client.requests.post", side_effect=responses) as post:
                    with mock.patch("src.llm_client.time.sleep") as wait:
                        with self.assertRaises(LLMError) as raised:
                            llm_client.call_llm("hello", "simple")
                self.assertEqual(post.call_count, 1)
                wait.assert_not_called()
                self.assertEqual(raised.exception.provider_attempts, 1)
                self.assertIsNone(raised.exception.reported_input)
                self.assertNotIn(ENV["FAST_API_KEY"], str(raised.exception))

    def test_connect_timeout_is_safe_to_retry(self):
        responses = [requests.exceptions.ConnectTimeout("connection timed out"), FakeResponse(200, good_body("Ok"))]
        with mock.patch("src.llm_client.requests.post", side_effect=responses) as post:
            with mock.patch("src.llm_client.time.sleep") as wait:
                result = llm_client.call_llm("hello", "simple")
        self.assertEqual(result["text"], "Ok")
        self.assertEqual(result["provider_attempts"], 2)
        self.assertEqual(post.call_count, 2)
        wait.assert_called_once()

    def test_retries_run_out(self):
        with mock.patch("src.llm_client.requests.post", return_value=FakeResponse(500, {})) as post:
            with mock.patch("src.llm_client.time.sleep"):
                with self.assertRaises(LLMError):
                    llm_client.call_llm("hello", "simple")
        self.assertEqual(post.call_count, 3)

    def test_empty_answer_is_an_error(self):
        response = FakeResponse(200, good_body("   "))
        with mock.patch("src.llm_client.requests.post", return_value=response):
            with self.assertRaises(LLMError):
                llm_client.call_llm("hello", "simple")

    def test_bad_json_shape(self):
        response = FakeResponse(200, {"unexpected": True})
        with mock.patch("src.llm_client.requests.post", return_value=response):
            with self.assertRaises(LLMError):
                llm_client.call_llm("hello", "simple")

    def test_error_message_hides_the_key(self):
        body = {"error": {"message": "Invalid key gsk_test1234567890abcdef"}}
        with mock.patch("src.llm_client.requests.post", return_value=FakeResponse(400, body)):
            with self.assertRaises(LLMError) as context:
                llm_client.call_llm("hello", "simple")
        self.assertNotIn("gsk_test1234567890abcdef", str(context.exception))

    def test_cost_and_savings(self):
        prices = {
            "FAST_INPUT_PRICE": "1",
            "FAST_OUTPUT_PRICE": "2",
            "HEAVY_INPUT_PRICE": "3",
            "HEAVY_OUTPUT_PRICE": "6",
        }
        with mock.patch.dict(os.environ, prices):
            self.assertAlmostEqual(llm_client.calculate_cost("simple", 1_000_000, 500_000), 2.0)
            self.assertAlmostEqual(llm_client.calculate_saved("cache", 1_000_000, 500_000), 6.0)
            self.assertAlmostEqual(llm_client.calculate_saved("simple", 1_000_000, 500_000), 4.0)
            self.assertAlmostEqual(llm_client.calculate_saved("complex", 1_000_000, 500_000), 0.0)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        cache = SemanticCache(file_path=os.path.join(self.folder.name, "cache.json"))
        stats = StatsTracker(file_path=os.path.join(self.folder.name, "stats.json"))
        limiter = RateLimiter(100, 60)
        self.service = RouterService(
            embedder=FakeEmbedder(), cache=cache, stats=stats, limiter=limiter
        )
        self.env = mock.patch.dict(os.environ, ENV)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.folder.cleanup()

    def test_miss_then_hit(self):
        response = FakeResponse(200, good_body("Paris"))
        with mock.patch("src.llm_client.requests.post", return_value=response) as post:
            first = self.service.handle("What is the capital of France?")
            second = self.service.handle("What is the capital of France?")
        self.assertEqual(first["error"], "")
        self.assertNotEqual(first["route"], "cache")
        self.assertTrue(first["stored_in_cache"])
        self.assertEqual(second["route"], "cache")
        self.assertEqual(second["text"], "Paris")
        self.assertEqual(post.call_count, 1)
        self.assertGreater(second["saved"], 0)
        self.assertEqual(self.service.stats.summary()["cache_hits"], 1)

    def test_exact_hit_skips_embeddings_and_model(self):
        response = FakeResponse(200, good_body("Paris"))
        with mock.patch("src.llm_client.requests.post", return_value=response) as post:
            self.service.handle("What is the capital of France?")
            with mock.patch.object(self.service.embedder, "embed", side_effect=AssertionError("unexpected embedding")):
                self.assertEqual(self.service.handle("What is the capital of France?")["route"], "cache")
        self.assertEqual(post.call_count, 1)

    def test_expired_forced_and_model_changed_requests_go_upstream(self):
        prompt = "What is the capital of France?"
        with mock.patch("src.llm_client.requests.post", return_value=FakeResponse(200, good_body("Paris"))) as post:
            self.service.handle(prompt)
            self.assertEqual(self.service.handle(prompt, force_route="complex")["route"], "complex")
            with mock.patch.dict(os.environ, {"FAST_MODEL": "another-model"}):
                self.assertNotEqual(self.service.handle(prompt)["route"], "cache")
            for i in range(len(self.service.cache.created)):
                self.service.cache.created[i] = 0
            self.assertNotEqual(self.service.handle(prompt)["route"], "cache")
        self.assertEqual(post.call_count, 4)

    def test_semantic_is_opt_in_and_sensitive_bypasses_cache(self):
        prompt = "What is the capital of France?"
        other = "What is the capital of France, please?"
        sensitive = "Send Paris to user@example.com"
        with mock.patch("src.llm_client.requests.post", return_value=FakeResponse(200, good_body("Paris"))) as post:
            self.service.handle(prompt)
            self.assertEqual(self.service.handle(other, threshold=.1)["route"], "cache")
            self.assertNotEqual(self.service.handle(other)["route"], "cache")
            self.assertNotEqual(self.service.handle(sensitive, threshold=0)["route"], "cache")
        self.assertEqual(post.call_count, 3)

    def test_decision_is_yielded_before_provider_call(self):
        with mock.patch("src.llm_client.requests.post", return_value=FakeResponse(200, good_body())) as post:
            stream = self.service.stream("What is the capital of France?")
            event, decision = next(stream)
            self.assertEqual((event, decision["route"]), ("decision", "simple"))
            post.assert_not_called()
            event, result = next(stream)
            self.assertEqual((event, result["usage_source"]), ("result", "provider"))
            post.assert_called_once()
            self.assertEqual(result["reported_input_tokens"], 10)
            self.assertEqual(result["reported_output_tokens"], 20)

    def test_fixture_baseline_vs_routed_reported_tokens(self):
        workload = ["What is the capital of France?"] * 8 + [
            "Design and evaluate a detailed migration strategy."
        ]
        def provider_response(*args, **kwargs):
            payload = kwargs["json"]
            if "8b" in payload["model"]:
                self.assertEqual(payload["max_tokens"], 192)
                return FakeResponse(200, good_body("Paris", 30, 20))
            return FakeResponse(200, good_body("Detailed response", 30, 100))
        with mock.patch("src.llm_client.requests.post", side_effect=provider_response) as post:
            baseline = [self.service.handle(p, force_route="complex", use_cache=False) for p in workload]
            self.assertEqual(post.call_count, 9)
            post.reset_mock()
            self.service.stats.reset()
            routed = [self.service.handle(p) for p in workload]
            self.assertEqual(post.call_count, 2)
        self.assertEqual(sum(r["input_tokens"] + r["output_tokens"] for r in baseline), 1170)
        self.assertEqual(sum(r["input_tokens"] + r["output_tokens"] for r in routed), 180)
        self.assertEqual([r["route"] for r in routed], ["simple"] + ["cache"] * 7 + ["complex"])
        self.assertEqual({r["usage_source"] for r in routed[1:8]}, {"none"})
        summary = self.service.stats.summary()
        self.assertEqual(summary["provider_attempts"], 2)
        self.assertEqual(summary["provider_reported_input_tokens"], 60)
        self.assertEqual(summary["provider_reported_output_tokens"], 120)

    def test_failed_completion_only_records_confirmed_usage(self):
        malformed = FakeResponse(200, {"usage": {"completion_tokens": 19, "prompt_tokens": True}})
        rejected = FakeResponse(401, {})
        env = {"FAST_OUTPUT_PRICE": "2"}
        with mock.patch.dict(os.environ, env), mock.patch(
            "src.llm_client.requests.post", side_effect=[malformed, rejected]
        ):
            first = self.service.handle("Check usage", force_route="simple")
            second = self.service.handle("Check usage again", force_route="simple")

        self.assertEqual(first["error_type"], "llm")
        self.assertEqual(second["error_type"], "llm")
        summary = self.service.stats.summary()
        self.assertEqual(summary["errors"], 2)
        self.assertEqual(summary["provider_attempts"], 2)
        self.assertEqual(summary["provider_reported_input_tokens"], 0)
        self.assertEqual(summary["provider_reported_output_tokens"], 19)
        self.assertEqual(summary["failed_reported_usage_calls"], 1)
        self.assertEqual(summary["estimated_usage_calls"], 0)
        self.assertEqual(summary["total_requests"], 0)
        self.assertAlmostEqual(summary["total_spent"], 19 * 2 / 1_000_000)
        self.assertEqual(StatsTracker(self.service.stats.file_path).summary(), summary)

    def test_unreported_usage_and_truncated_response_are_explicit(self):
        response = FakeResponse(200, {"choices":[{"message":{"content":"Partial answer"},"finish_reason":"length"}],
                                      "usage":{"prompt_tokens":12}})
        with mock.patch("src.llm_client.requests.post", return_value=response):
            result = self.service.handle("What is the capital of France?")
        self.assertTrue(result["truncated"])
        self.assertFalse(result["stored_in_cache"])
        self.assertEqual(result["usage_source"], "mixed")
        self.assertEqual(result["reported_input_tokens"], 12)
        self.assertIsNone(result["reported_output_tokens"])
        self.assertGreater(result["output_tokens"], 0)
        self.assertEqual(self.service.stats.summary()["partially_reported_calls"], 1)

    def test_cold_service_serves_exact_cache_and_forced_route_without_loading_embeddings(self):
        prompt = "What is the capital of France?"
        response = FakeResponse(200, good_body("Paris"))
        with mock.patch("src.llm_client.requests.post", return_value=response) as post:
            self.service.handle(prompt)
            with mock.patch("src.service.create_local_embedder", side_effect=RuntimeError("secret local path")) as load:
                cold = RouterService(cache=self.service.cache, stats=self.service.stats, limiter=self.service.limiter)
                self.assertEqual(cold.handle(prompt)["route"], "cache")
                self.assertEqual(cold.handle("Force a short answer", force_route="simple")["route"], "simple")
                load.assert_not_called()
                miss = cold.handle("A new unforced query")
                load.assert_called_once()
                self.assertEqual(miss["error_type"], "embedding")
                self.assertNotIn("secret local path", miss["error"])
        self.assertEqual(post.call_count, 2)

    def test_cache_can_be_turned_off(self):
        response = FakeResponse(200, good_body("Paris"))
        with mock.patch("src.llm_client.requests.post", return_value=response) as post:
            self.service.handle("What is the capital of France?", use_cache=False)
            self.service.handle("What is the capital of France?", use_cache=False)
        self.assertEqual(post.call_count, 2)
        self.assertEqual(self.service.cache.size(), 0)

    def test_sensitive_prompt_is_not_cached(self):
        response = FakeResponse(200, good_body("Four"))
        with mock.patch("src.llm_client.requests.post", return_value=response):
            result = self.service.handle("My email is john@example.com what is 2 plus 2")
        self.assertEqual(result["error"], "")
        self.assertIn("email address", result["sensitive"])
        self.assertFalse(result["stored_in_cache"])
        self.assertEqual(self.service.cache.size(), 0)

    def test_forced_route(self):
        response = FakeResponse(200, good_body("Hi"))
        with mock.patch("src.llm_client.requests.post", return_value=response):
            result = self.service.handle("hello there", force_route="complex")
        self.assertEqual(result["route"], "complex")

    def test_invalid_force_route(self):
        result = self.service.handle("hello there", force_route="banana")
        self.assertEqual(result["error_type"], "validation")

    def test_empty_prompt(self):
        result = self.service.handle("   ")
        self.assertEqual(result["error_type"], "validation")

    def test_model_error_is_reported_and_counted(self):
        with mock.patch("src.llm_client.requests.post", return_value=FakeResponse(401, {})):
            result = self.service.handle("What is the capital of France?")
        self.assertEqual(result["error_type"], "llm")
        self.assertEqual(self.service.stats.summary()["errors"], 1)
        self.assertEqual(self.service.cache.size(), 0)

    def test_rate_limit(self):
        self.service.limiter = RateLimiter(1, 60)
        response = FakeResponse(200, good_body("Hi"))
        with mock.patch("src.llm_client.requests.post", return_value=response):
            first = self.service.handle("first question here")
            second = self.service.handle("second question here")
        self.assertEqual(first["error"], "")
        self.assertEqual(second["error_type"], "rate_limit")


if __name__ == "__main__":
    unittest.main()
