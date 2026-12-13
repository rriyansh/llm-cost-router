import hashlib
import json
import time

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


class RouterService:
    def __init__(self, embedder=None, cache=None, stats=None, limiter=None):
        if embedder is None:
            from src.embedder import Embedder

            embedder = Embedder()
        if cache is None:
            cache = SemanticCache()
        if stats is None:
            stats = StatsTracker()
        if limiter is None:
            limiter = RateLimiter(RATE_LIMIT_REQUESTS, RATE_LIMIT_SECONDS)
        self.embedder = embedder
        self.cache = cache
        self.stats = stats
        self.limiter = limiter
        self.router = QueryRouter(embedder.embed)

    def handle(self, prompt, force_route=None, threshold=None, use_cache=True):
        result = empty_result()

        try:
            clean = validate_prompt(prompt)
        except ValidationError as error:
            return fail(result, "validation", str(error))

        if force_route is not None and force_route not in VALID_FORCE_ROUTES:
            return fail(result, "validation", "force_route must be 'simple' or 'complex'.")
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            return fail(result, "validation", "threshold must be between 0 and 1.")

        try:
            self.limiter.check()
        except RateLimitError as error:
            return fail(result, "rate_limit", str(error))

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
                embedding = self.embedder.embed(clean)
                cached_text, similarity, matched_prompt = self.cache.search(
                    embedding, threshold, scope=scope
                )
        result["similarity"] = similarity

        if cached_text is not None:
            route = "cache"
            score = None
            reasons = ["A very similar question was answered before, so no model was called."]
            text = cached_text
            model = "-"
            input_tokens = estimate_tokens(clean)
            output_tokens = estimate_tokens(cached_text)
            spent = 0.0
            result["matched_prompt"] = matched_prompt
        else:
            if force_route is None:
                if embedding is None:
                    embedding = self.embedder.embed(clean)
                route, score, reasons = self.router.classify(clean, embedding)
            else:
                route = force_route
                score = None
                reasons = ["The route was chosen manually in the settings."]
            try:
                llm_result = call_llm(clean, route)
            except LLMError as error:
                self.stats.record_error()
                return fail(result, "llm", str(error))
            text = llm_result["text"]
            model = llm_result["model"]
            input_tokens = llm_result["input_tokens"]
            output_tokens = llm_result["output_tokens"]
            spent = llm_result["cost"]
            if cache_allowed and not find_sensitive_data(text):
                self.cache.add(clean, embedding, text, route, scope=scope)
                result["stored_in_cache"] = True

        latency = time.perf_counter() - start_time
        saved = calculate_saved(route, input_tokens, output_tokens)
        self.stats.record(route, saved, spent, latency)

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
        return result
