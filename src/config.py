import math
import os

from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CACHE_FILE = os.path.join(DATA_DIR, "cache_store.json")
STATS_FILE = os.path.join(DATA_DIR, "stats.json")
GUIDE_FILE = os.path.join(PROJECT_ROOT, "guide.md")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_THRESHOLD = 0.90
MAX_PROMPT_CHARS = 4000
MAX_CACHE_ITEMS = 500
CACHE_TTL_HOURS = 168
RATE_LIMIT_REQUESTS = 20
RATE_LIMIT_SECONDS = 60
REQUEST_TIMEOUT = 60
MAX_RETRIES = 2
MIN_API_TOKEN_LENGTH = 16

PREFIXES = {"simple": "FAST", "complex": "HEAVY"}
ROUTE_NAMES = {"simple": "Fast model", "complex": "Heavy model"}
PLACEHOLDER_KEY = "your_key_here"
PLACEHOLDER_TOKEN = "change_me_to_a_long_random_string"

MODEL_DEFAULTS = {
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


def read_float(name, default):
    try:
        number = float(os.getenv(name, ""))
    except ValueError:
        return default
    if not math.isfinite(number) or number < 0:
        return default
    return number


def read_int(name, default):
    try:
        number = int(os.getenv(name, ""))
    except ValueError:
        return default
    if number < 0:
        return default
    return number


def get_model_config(route):
    prefix = PREFIXES[route]
    defaults = MODEL_DEFAULTS[route]
    base_url = os.getenv(prefix + "_BASE_URL", "").strip() or defaults["base_url"]
    model = os.getenv(prefix + "_MODEL", "").strip() or defaults["model"]
    # A small answer budget is useful on fast factual prompts; explicit legacy
    # OUTPUT_TOKEN_LIMIT keeps its existing meaning (including 0 = provider default).
    limit = read_int("OUTPUT_TOKEN_LIMIT", 192 if route == "simple" else 0)
    return {
        "prefix": prefix,
        "api_key": os.getenv(prefix + "_API_KEY", "").strip(),
        "base_url": base_url,
        "model": model,
        "input_price": read_float(prefix + "_INPUT_PRICE", defaults["input_price"]),
        "output_price": read_float(prefix + "_OUTPUT_PRICE", defaults["output_price"]),
        "output_token_limit": read_int(prefix + "_OUTPUT_TOKEN_LIMIT", limit),
    }


def is_key_configured(route):
    key = get_model_config(route)["api_key"]
    return key != "" and key != PLACEHOLDER_KEY


def get_api_access_token():
    return os.getenv("API_ACCESS_TOKEN", "").strip()


def is_api_token_ready():
    token = get_api_access_token()
    return len(token) >= MIN_API_TOKEN_LENGTH and token != PLACEHOLDER_TOKEN
