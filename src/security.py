import re
import threading
import time
from collections import deque
from urllib.parse import urlparse

from src.config import MAX_PROMPT_CHARS

CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
CARD_PATTERN = re.compile(r"\b(?:\d[ -]?){13,16}\b")
IMAGE_PATTERN = re.compile(r"!\[[^\]]*\]\([^)]*\)")

SENSITIVE_PATTERNS = {
    "email address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "API key": re.compile(
        r"\b(?:sk|gsk|pk|api|key|token)[-_](?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{16,}\b",
        re.IGNORECASE,
    ),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "password": re.compile(r"password\s*[:=]\s*\S+", re.IGNORECASE),
}


class ValidationError(Exception):
    pass


class RateLimitError(Exception):
    pass


def clean_prompt(prompt):
    if prompt is None:
        return ""
    text = CONTROL_CHARS.sub("", str(prompt))
    return text.strip()


def validate_prompt(prompt):
    text = clean_prompt(prompt)
    if text == "":
        raise ValidationError("Please type a prompt first.")
    if len(text) > MAX_PROMPT_CHARS:
        raise ValidationError(
            f"Prompt is too long. The maximum is {MAX_PROMPT_CHARS} characters."
        )
    return text


def passes_luhn(digits):
    total = 0
    for position, digit in enumerate(reversed(digits)):
        if position % 2 == 1:
            digit = digit * 2
            if digit > 9:
                digit = digit - 9
        total = total + digit
    return total % 10 == 0


def looks_like_card_number(text):
    for match in CARD_PATTERN.finditer(text):
        digits = [int(char) for char in match.group() if char.isdigit()]
        if 13 <= len(digits) <= 16 and passes_luhn(digits):
            return True
    return False


def find_sensitive_data(text):
    found = []
    for name, pattern in SENSITIVE_PATTERNS.items():
        if pattern.search(text):
            found.append(name)
    if looks_like_card_number(text):
        found.append("credit card number")
    return found


def redact_secrets(message, secrets):
    safe_message = str(message)
    for secret in secrets:
        if secret:
            safe_message = safe_message.replace(secret, "***")
    return safe_message


def check_base_url(url):
    parsed = urlparse(url)
    if parsed.scheme == "https" and parsed.netloc != "":
        return True
    if parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1"):
        return True
    return False


def strip_images(text):
    return IMAGE_PATTERN.sub("[image removed]", text)


class RateLimiter:
    def __init__(self, max_requests, window_seconds):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.timestamps = deque()
        self.lock = threading.Lock()

    def check(self):
        with self.lock:
            now = time.monotonic()
            while self.timestamps and now - self.timestamps[0] > self.window_seconds:
                self.timestamps.popleft()
            if len(self.timestamps) >= self.max_requests:
                wait_seconds = int(self.window_seconds - (now - self.timestamps[0])) + 1
                raise RateLimitError(
                    f"Too many requests. Please wait {wait_seconds} seconds."
                )
            self.timestamps.append(now)
