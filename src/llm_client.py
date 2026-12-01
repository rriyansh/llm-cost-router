
import os

import requests
from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

PREFIXES = {"simple": "FAST", "complex": "HEAVY"}

DEFAULTS = {
    "simple": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.1-8b-instant",
        "input_price": 0.05,
        "output_price": 0.08,
    },
    "complex": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
        "input_price": 0.15,
        "output_price": 0.75,
    },
}


def get_config(route):
    prefix = PREFIXES[route]
    defaults = DEFAULTS[route]
    return {
        "prefix": prefix,
        "api_key": os.getenv(prefix + "_API_KEY", ""),
        "base_url": os.getenv(prefix + "_BASE_URL", defaults["base_url"]),
        "model": os.getenv(prefix + "_MODEL", defaults["model"]),
        "input_price": float(os.getenv(prefix + "_INPUT_PRICE", defaults["input_price"])),
        "output_price": float(os.getenv(prefix + "_OUTPUT_PRICE", defaults["output_price"])),
    }


def estimate_tokens(text):
    return max(1, len(text) // 4)


def calculate_cost(route, input_tokens, output_tokens):
    config = get_config(route)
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


def call_llm(prompt, route):
    if route not in PREFIXES:
        raise ValueError("Route must be 'simple' or 'complex'.")

    config = get_config(route)
    if config["api_key"] == "":
        raise ValueError(config["prefix"] + "_API_KEY is missing. Please add it in your .env file.")

    url = config["base_url"].rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": "Bearer " + config["api_key"],
        "Content-Type": "application/json",
    }
    payload = {
        "model": config["model"],
        "messages": [{"role": "user", "content": prompt}],
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as error:
        raise RuntimeError("API request failed: " + str(error))

    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("Unexpected API response format.")

    usage = data.get("usage", {})
    input_tokens = usage.get("prompt_tokens", estimate_tokens(prompt))
    output_tokens = usage.get("completion_tokens", estimate_tokens(text))
    cost = calculate_cost(route, input_tokens, output_tokens)

    return {
        "text": text,
        "model": config["model"],
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost": cost,
    }
