import math
import threading

from src.config import STATS_FILE
from src.storage import read_json_file, write_json_safely


class StatsTracker:
    def __init__(self, file_path=STATS_FILE):
        self.file_path = file_path
        self.lock = threading.RLock()
        self.data = self.default_data()
        self.load()

    def default_data(self):
        return {
            "total_requests": 0,
            "cache_hits": 0,
            "fast_requests": 0,
            "heavy_requests": 0,
            "errors": 0,
            "total_saved": 0.0,
            "total_spent": 0.0,
            "total_latency": 0.0,
            "provider_attempts": 0,
            "provider_reported_input_tokens": 0,
            "provider_reported_output_tokens": 0,
            "fully_reported_calls": 0,
            "partially_reported_calls": 0,
            "estimated_usage_calls": 0,
            "failed_reported_usage_calls": 0,
        }

    def load(self):
        stored = read_json_file(self.file_path)
        if not isinstance(stored, dict):
            return
        for key in self.data:
            value = stored.get(key)
            is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if not is_number or value < 0:
                continue
            try:
                if math.isfinite(value):
                    self.data[key] = value
            except OverflowError:
                # Persisted arbitrary-size integers may not fit in a float.
                continue

    def save(self):
        return write_json_safely(self.file_path, self.data)

    def record(self, route, saved, spent, latency, *, provider_attempts=0,
               reported_input=None, reported_output=None, usage_source="none"):
        with self.lock:
            self.data["total_requests"] += 1
            if route == "cache":
                self.data["cache_hits"] += 1
            elif route == "simple":
                self.data["fast_requests"] += 1
            else:
                self.data["heavy_requests"] += 1
            self.data["total_saved"] += saved
            self.data["total_spent"] += spent
            self.data["total_latency"] += latency
            self.data["provider_attempts"] += provider_attempts
            self.data["provider_reported_input_tokens"] += reported_input or 0
            self.data["provider_reported_output_tokens"] += reported_output or 0
            key = {"provider": "fully_reported_calls", "mixed": "partially_reported_calls",
                   "estimated": "estimated_usage_calls"}.get(usage_source)
            if key:
                self.data[key] += 1
            self.save()

    def record_error(self, provider_attempts=0, *, reported_input=None, reported_output=None, reported_cost=0.0):
        with self.lock:
            self.data["errors"] += 1
            self.data["provider_attempts"] += provider_attempts
            if reported_input is not None or reported_output is not None:
                self.data["failed_reported_usage_calls"] += 1
                self.data["provider_reported_input_tokens"] += reported_input or 0
                self.data["provider_reported_output_tokens"] += reported_output or 0
                self.data["total_spent"] += reported_cost
            self.save()

    def summary(self):
        with self.lock:
            summary = dict(self.data)
            total = summary["total_requests"]
            if total > 0:
                summary["hit_rate"] = summary["cache_hits"] / total * 100
                summary["average_latency"] = summary["total_latency"] / total
            else:
                summary["hit_rate"] = 0.0
                summary["average_latency"] = 0.0
            return summary

    def reset(self):
        with self.lock:
            self.data = self.default_data()
            self.save()
