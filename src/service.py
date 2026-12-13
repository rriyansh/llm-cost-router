import hashlib
import json
import time
from threading import RLock

from src.cache import SemanticCache
from src.config import (
    PREFIXES,
    RATE_LIMIT_REQUESTS,
    RATE_LIMIT_SECONDS,
    get_model_config,
    is_key_configured,
)
from src.llm_client import LLMError, calculate_saved, call_llm, estimate_tokens
from src.router import QueryRouter
from src.security import (
    RateLimiter,
    RateLimitError,
    ValidationError,
    check_base_url,
    find_sensitive_data,
    validate_prompt,
)
from src.stats import StatsTracker

LABELS = {
    "cache": "Cache Hit",
    "simple": "Routed to Fast Model",
    "complex": "Routed to Heavy Model",
}

VALID_FORCE_ROUTES = ("simple", "complex")
EMBEDDING_UNAVAILABLE = (
    "The local embedding model is unavailable. Check the model installation or "
    "choose a fast or heavy route explicitly."
)


def empty_result():
    return {
        "error": "",
        "error_type": "",
        "route": "",
        "label": "",
        "text": "",
        "model": "-",
        "similarity": 0.0,
        "matched_prompt": "",
        "score": None,
        "reasons": [],
        "latency": 0.0,
        "saved": 0.0,
        "spent": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "sensitive": [],
        "stored_in_cache": False,
        "provider_attempts": 0,
        "reported_input_tokens": None,
        "reported_output_tokens": None,
        "usage_source": "none",
        "truncated": False,
        "cost_basis": "configured_prices",
    }


def fail(result, error_type, message):
    result["error"] = message
    result["error_type"] = error_type
    return result


def get_setup_status():
    status = {}
    for route in PREFIXES:
        config = get_model_config(route)
        status[route] = {
            "model": config["model"],
            "key_ready": is_key_configured(route),
            "url_ok": check_base_url(config["base_url"]),
        }
    return status


def cache_scope():
    # This workbench has one authenticated operator. A profile change must not
    # return a response produced by a different provider, model or token cap.
    fields = ("base_url", "model", "output_token_limit")
    configs = [get_model_config(route) for route in PREFIXES]
    profile = ["exact-first-v1", [tuple(config[key] for key in fields) for config in configs]]
    return hashlib.sha256(json.dumps(profile, ensure_ascii=True).encode()).hexdigest()


class EmbeddingUnavailable(Exception):
    """Local semantic model could not be initialized or evaluated."""


def create_local_embedder():
    from src.embedder import Embedder

    return Embedder()


class RouterService:
    def __init__(self, embedder=None, cache=None, stats=None, limiter=None):
        if cache is None:
            cache = SemanticCache()
        if stats is None:
            stats = StatsTracker()
        if limiter is None:
            limiter = RateLimiter(RATE_LIMIT_REQUESTS, RATE_LIMIT_SECONDS)
        self._embedder = embedder
        self._router = None
        self._model_lock = RLock()
        self.cache = cache
        self.stats = stats
        self.limiter = limiter

    @property
    def embedder(self):
        with self._model_lock:
            if self._embedder is None:
                try:
                    self._embedder = create_local_embedder()
                except Exception as error:
                    raise EmbeddingUnavailable from error
            return self._embedder

    def _embed(self, text):
        # Do not leak model download paths or low-level provider errors via SSE.
        try:
            return self.embedder.embed(text)
        except Exception as error:
            raise EmbeddingUnavailable from error

    @property
    def router(self):
        with self._model_lock:
            if self._router is None:
                self._router = QueryRouter(self._embed)
            return self._router

    def handle(self, prompt, force_route=None, threshold=None, use_cache=True):
        for event, result in self.stream(prompt, force_route, threshold, use_cache):
            if event == "result":
                return result

    def stream(self, prompt, force_route=None, threshold=None, use_cache=True):
        result = empty_result()

        try:
            clean = validate_prompt(prompt)
        except ValidationError as error:
            yield "result", fail(result, "validation", str(error))
            return

        if force_route is not None and force_route not in VALID_FORCE_ROUTES:
            yield "result", fail(result, "validation", "force_route must be 'simple' or 'complex'.")
            return
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            yield "result", fail(result, "validation", "threshold must be between 0 and 1.")
            return

        try:
            self.limiter.check()
        except RateLimitError as error:
            yield "result", fail(result, "rate_limit", str(error))
            return

        start_time = time.perf_counter()
        result["sensitive"] = find_sensitive_data(clean)
        cache_allowed = use_cache and force_route is None and not result["sensitive"]
        cached_text = None
        similarity = 0.0
        matched_prompt = ""
        embedding = None
        if cache_allowed:
            scope = cache_scope()
            cached_text, _ = self.cache.search_exact(clean, scope)
            if cached_text is not None:
                similarity, matched_prompt = 1.0, clean
            elif threshold is not None:
                try:
                    embedding = self._embed(clean)
                except EmbeddingUnavailable:
                    self.stats.record_error()
                    yield "result", fail(result, "embedding", EMBEDDING_UNAVAILABLE)
                    return
                cached_text, similarity, matched_prompt = self.cache.search(
                    embedding, threshold, scope=scope
                )
        result["similarity"] = similarity

        if cached_text is not None:
            route = "cache"
            score = None
            reasons = [
                "Exact prompt reused without an embedding or provider call." if matched_prompt == clean
                else "Opt-in semantic match reused without a provider call."
            ]
            text = cached_text
            model = "-"
            input_tokens = output_tokens = 0
            spent = 0.0
            result["matched_prompt"] = matched_prompt
            yield "decision", {"route": route, "score": score, "reasons": reasons}
        else:
            if force_route is None:
                try:
                    if embedding is None:
                        embedding = self._embed(clean)
                    route, score, reasons = self.router.classify(clean, embedding)
                except EmbeddingUnavailable:
                    self.stats.record_error()
                    yield "result", fail(result, "embedding", EMBEDDING_UNAVAILABLE)
                    return
            else:
                route = force_route
                score = None
                reasons = ["The route was chosen manually in the settings."]
            yield "decision", {"route": route, "score": score, "reasons": reasons}
            try:
                llm_result = call_llm(clean, route)
            except LLMError as error:
                result["provider_attempts"] = error.provider_attempts
                self.stats.record_error(
                    error.provider_attempts, reported_input=error.reported_input,
                    reported_output=error.reported_output, reported_cost=error.reported_cost,
                )
                yield "result", fail(result, "llm", str(error))
                return
            text = llm_result["text"]
            model = llm_result["model"]
            input_tokens = llm_result["input_tokens"]
            output_tokens = llm_result["output_tokens"]
            spent = llm_result["cost"]
            for key in ("provider_attempts", "reported_input_tokens", "reported_output_tokens", "usage_source", "truncated"):
                result[key] = llm_result[key]
            if cache_allowed and not result["truncated"] and not find_sensitive_data(text):
                self.cache.add(clean, embedding, text, route, scope=scope)
                result["stored_in_cache"] = True

        latency = time.perf_counter() - start_time
        # A same-token heavy-tier comparison is a modelled baseline, not an
        # invoice. Cached requests incur zero provider tokens; use local text
        # estimates only for that hypothetical baseline.
        baseline_input = estimate_tokens(clean) if route == "cache" else input_tokens
        baseline_output = estimate_tokens(text) if route == "cache" else output_tokens
        saved = calculate_saved(route, baseline_input, baseline_output)
        self.stats.record(
            route, saved, spent, latency,
            provider_attempts=result["provider_attempts"],
            reported_input=result["reported_input_tokens"],
            reported_output=result["reported_output_tokens"],
            usage_source=result["usage_source"],
        )

        result["route"] = route
        result["label"] = LABELS[route]
        result["text"] = text
        result["model"] = model
        result["score"] = score
        result["reasons"] = reasons
        result["latency"] = latency
        result["saved"] = saved
        result["spent"] = spent
        result["input_tokens"] = input_tokens
        result["output_tokens"] = output_tokens
        yield "result", result
