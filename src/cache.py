import math
import threading
import time

import numpy as np

from src.config import (
    CACHE_FILE,
    CACHE_TTL_HOURS,
    DEFAULT_THRESHOLD,
    MAX_CACHE_ITEMS,
    ROUTE_NAMES,
)
from src.storage import read_json_file, write_json_safely


class SemanticCache:
    def __init__(
        self,
        threshold=DEFAULT_THRESHOLD,
        file_path=CACHE_FILE,
        max_items=MAX_CACHE_ITEMS,
        ttl_hours=CACHE_TTL_HOURS,
    ):
        self.threshold = threshold
        self.file_path = file_path
        self.max_items = max_items
        self.ttl_seconds = ttl_hours * 3600
        self.lock = threading.RLock()
        self.reset_lists()
        self.load()

    def reset_lists(self):
        self.prompts = []
        self.responses = []
        self.routes = []
        self.created = []
        self.vectors = []
        self.scopes = []

    def search_exact(self, prompt, scope):
        with self.lock:
            self.remove_expired()
            for i in range(len(self.prompts) - 1, -1, -1):
                if self.scopes[i] == scope and self.prompts[i] == prompt:
                    return self.responses[i], self.routes[i]
            return None, None

    def search(self, query_embedding, threshold=None, *, scope=None):
        limit = self.threshold if threshold is None else threshold
        with self.lock:
            self.remove_expired()
            query = np.asarray(query_embedding, dtype=np.float64)
            if query.ndim != 1 or not np.isfinite(query).all():
                return None, 0.0, ""
            query_norm = np.linalg.norm(query)
            if not np.isfinite(query_norm) or query_norm == 0:
                return None, 0.0, ""
            eligible = [
                i for i, vector in enumerate(self.vectors)
                if vector.shape == query.shape and (scope is None or self.scopes[i] == scope)
            ]
            if not eligible:
                return None, 0.0, ""
            matrix = np.asarray([self.vectors[i] for i in eligible], dtype=np.float64)
            norms = np.linalg.norm(matrix, axis=1)
            usable = np.isfinite(norms) & (norms > 0)
            if not usable.any():
                return None, 0.0, ""
            valid_indices = np.flatnonzero(usable)
            # Persisted vectors are rounded, so their norm can differ from 1.
            # Compare directions rather than letting rounding change the score.
            scores = (matrix[usable] @ (query / query_norm)) / norms[usable]
            position = int(np.argmax(scores))
            best_index = eligible[int(valid_indices[position])]
            best_score = float(np.clip(scores[position], -1.0, 1.0))
            if 1.0 - best_score <= 4 * np.finfo(np.float64).eps:
                best_score = 1.0
            if best_score >= limit:
                return self.responses[best_index], best_score, self.prompts[best_index]
            return None, best_score, ""

    def add(self, prompt, embedding, response, route, *, scope=None):
        with self.lock:
            self.remove_expired()
            while len(self.prompts) >= self.max_items:
                self.remove_at(0)
            self.prompts.append(prompt)
            self.responses.append(response)
            self.routes.append(route)
            self.created.append(time.time())
            self.vectors.append(np.array(embedding, dtype=np.float32))
            self.scopes.append(scope)
            self.save()

    def remove_at(self, index):
        self.prompts.pop(index)
        self.responses.pop(index)
        self.routes.pop(index)
        self.created.pop(index)
        self.vectors.pop(index)
        self.scopes.pop(index)

    def remove_expired(self):
        now = time.time()
        removed = 0
        index = 0
        while index < len(self.created):
            if now - self.created[index] > self.ttl_seconds:
                self.remove_at(index)
                removed += 1
            else:
                index += 1
        return removed

    def size(self):
        with self.lock:
            self.remove_expired()
            return len(self.prompts)

    def clear(self):
        with self.lock:
            self.reset_lists()
            self.save()

    def list_items(self, limit=20):
        with self.lock:
            self.remove_expired()
            now = time.time()
            items = []
            for index in range(len(self.prompts) - 1, -1, -1):
                if len(items) >= limit:
                    break
                age_minutes = int((now - self.created[index]) / 60)
                items.append(
                    {
                        "Prompt": self.prompts[index][:80],
                        "Answered by": ROUTE_NAMES.get(self.routes[index], "Unknown"),
                        "Age (minutes)": age_minutes,
                    }
                )
            return items

    def save(self):
        data = {
            "prompts": self.prompts,
            "responses": self.responses,
            "routes": self.routes,
            "created": self.created,
            "scopes": self.scopes,
            "embeddings": [
                [round(float(number), 6) for number in vector] for vector in self.vectors
            ],
        }
        return write_json_safely(self.file_path, data)

    def load(self):
        data = read_json_file(self.file_path)
        if not isinstance(data, dict):
            return
        try:
            prompts, responses, routes, created, embeddings = (
                data[key] for key in ("prompts", "responses", "routes", "created", "embeddings")
            )
            if not all(isinstance(column, list) for column in (prompts, responses, routes, created, embeddings)):
                return
            scopes = data.get("scopes", [None] * len(prompts))
            if not isinstance(scopes, list):
                return
            if not all(isinstance(value, str) for column in (prompts, responses, routes) for value in column):
                return
            if not all(type(value) in (int, float) and math.isfinite(value) for value in created):
                return
            vectors = [np.array(item, dtype=np.float32) for item in embeddings]
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        sizes = {len(prompts), len(responses), len(routes), len(created), len(vectors), len(scopes)}
        if len(sizes) != 1:
            return
        if len(vectors) > 0:
            for vector in vectors:
                if vector.ndim != 1 or not np.isfinite(vector).all():
                    return
        with self.lock:
            self.prompts = prompts
            self.responses = responses
            self.routes = routes
            self.created = created
            self.vectors = vectors
            self.scopes = scopes
            removed = self.remove_expired()
            if removed > 0:
                self.save()
