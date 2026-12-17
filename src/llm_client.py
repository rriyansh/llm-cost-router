import time

import requests

from src.config import (
    MAX_RETRIES,
    PREFIXES,
    REQUEST_TIMEOUT,
    get_model_config,
    is_key_configured,
)
from src.security import check_base_url, redact_secrets

RETRY_STATUS_CODES = (429, 500, 502, 503, 504)


class LLMError(Exception):
    def __init__(self, message, provider_attempts=0, *, reported_input=None,
                 reported_output=None, reported_cost=0.0):
        super().__init__(message)
        self.provider_attempts = provider_attempts
        self.reported_input = reported_input
        self.reported_output = reported_output
        self.reported_cost = reported_cost


def estimate_tokens(text):
    return max(1, len(text) // 4)


def calculate_cost(route, input_tokens, output_tokens):
    config = get_model_config(route)
    input_cost = input_tokens * config["input_price"]
    output_cost = output_tokens * config["output_price"]
    return (input_cost + output_cost) / 1_000_000


def calculate_saved(route, input_tokens, output_tokens):
    heavy_cost = calculate_cost("complex", input_tokens, output_tokens)
    if route == "cache":
        actual_cost = 0.0
    elif route == "simple":
        actual_cost = calculate_cost("simple", input_tokens, output_tokens)
    else:
        actual_cost = heavy_cost
    saved = heavy_cost - actual_cost
    if saved < 0:
        return 0.0
    return saved


def wait_before_retry(attempt):
    if attempt < MAX_RETRIES:
        time.sleep(2**attempt)


def read_error_message(response, secrets):
    try:
        message = response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        message = response.text
    return redact_secrets(str(message), secrets)[:300]


def read_count(value, fallback):
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return fallback


def read_text(data):
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise LLMError("Unexpected API response format.")
    if content is None:
        return ""
    if not isinstance(content, str):
        raise LLMError("Unexpected API response format.")
    return content


def send_request(url, headers, payload, secrets):
    last_error = "unknown error"
    for attempt in range(MAX_RETRIES + 1):
        attempts = attempt + 1
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=REQUEST_TIMEOUT,
                allow_redirects=False,
            )
        except requests.exceptions.ConnectTimeout as error:
            # Requests marks this pre-connection timeout safe to retry.
            last_error = redact_secrets(error, secrets)[:300]
            wait_before_retry(attempt)
            continue
        except requests.exceptions.RequestException as error:
            # A dropped connection or read timeout can follow a received POST.
            detail = redact_secrets(error, secrets)[:300]
            raise LLMError(
                "The provider request did not complete and was not retried: " + detail,
                attempts,
            ) from None

        if response.status_code in RETRY_STATUS_CODES:
            last_error = f"status {response.status_code}"
            wait_before_retry(attempt)
            continue

        if response.status_code in (401, 403):
            raise LLMError("The API key was rejected. Check your key in the .env file.", attempts)

        if 300 <= response.status_code < 400:
            raise LLMError("The provider redirected this request. Check the configured base URL.", attempts)

        if response.status_code >= 400:
            message = read_error_message(response, secrets)
            raise LLMError(f"API error {response.status_code}: {message}", attempts)

        try:
            body = response.json()
        except ValueError:
            raise LLMError("The API did not return valid JSON.", attempts)
        if not isinstance(body, dict):
            raise LLMError("Unexpected API response format.", attempts)
        return body, attempts

    raise LLMError("The API request failed after several tries: " + last_error, attempts)


def call_llm(prompt, route):
    if route not in PREFIXES:
        raise LLMError("Route must be 'simple' or 'complex'.")

    config = get_model_config(route)
    if not is_key_configured(route):
        raise LLMError(
            config["prefix"] + "_API_KEY is missing. Add it to your .env file."
        )
    if not check_base_url(config["base_url"]):
        raise LLMError(
            config["prefix"]
            + "_BASE_URL must start with https:// (http:// is only allowed for localhost)."
        )

    url = config["base_url"].rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": "Bearer " + config["api_key"],
        "Content-Type": "application/json",
    }
    payload = {
        "model": config["model"],
        "messages": [{"role": "user", "content": prompt}],
    }
    if config["output_token_limit"] > 0:
        payload["max_tokens"] = config["output_token_limit"]

    data, attempts = send_request(url, headers, payload, [config["api_key"]])
    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    reported_input_tokens = read_count(usage.get("prompt_tokens"), None)
    reported_output_tokens = read_count(usage.get("completion_tokens"), None)
    try:
        text = read_text(data)
        if not text.strip():
            raise LLMError("The model returned an empty answer. Try again, or raise the tier output token limit.")
    except LLMError as error:
        # An unusable completion can still have billable tokens. Account only
        # for reported counts here; missing counts cannot be safely estimated.
        raise LLMError(
            str(error), attempts, reported_input=reported_input_tokens, reported_output=reported_output_tokens,
            reported_cost=calculate_cost(route, reported_input_tokens or 0, reported_output_tokens or 0),
        ) from error

    input_tokens = (
        reported_input_tokens if reported_input_tokens is not None else estimate_tokens(prompt)
    )
    output_tokens = (
        reported_output_tokens if reported_output_tokens is not None else estimate_tokens(text)
    )
    cost = calculate_cost(route, input_tokens, output_tokens)

    return {
        "text": text,
        "model": config["model"],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost": cost,
        "reported_input_tokens": reported_input_tokens,
        "reported_output_tokens": reported_output_tokens,
        "usage_source": (
            "provider" if None not in (reported_input_tokens, reported_output_tokens)
            else "estimated" if reported_input_tokens is None and reported_output_tokens is None
            else "mixed"
        ),
        "provider_attempts": attempts,
        "truncated": data["choices"][0].get("finish_reason") == "length",
    }
