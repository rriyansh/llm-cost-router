
import json
import os

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_FILE = os.path.join(PROJECT_ROOT, "cache_store.json")


class SemanticCache:
    def __init__(self, threshold=0.90, file_path=CACHE_FILE):
        self.threshold = threshold
        self.file_path = file_path
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.prompts = []
        self.responses = []
        self.embeddings = []
        self.load()

    def embed(self, text):
        vector = self.model.encode(text, normalize_embeddings=True)
        return np.array(vector, dtype=np.float32)

    def search(self, query_embedding):
        if len(self.embeddings) == 0:
            return None, 0.0
        matrix = np.array(self.embeddings, dtype=np.float32)
        scores = matrix @ query_embedding
        best_index = int(np.argmax(scores))
        best_score = float(scores[best_index])
        if best_score >= self.threshold:
            return self.responses[best_index], best_score
        return None, best_score

    def add(self, prompt, embedding, response):
        self.prompts.append(prompt)
        self.responses.append(response)
        self.embeddings.append(embedding)
        self.save()

    def size(self):
        return len(self.prompts)

    def clear(self):
        self.prompts = []
        self.responses = []
        self.embeddings = []
        self.save()

    def save(self):
        data = {
            "prompts": self.prompts,
            "responses": self.responses,
            "embeddings": [vector.tolist() for vector in self.embeddings],
        }
        with open(self.file_path, "w", encoding="utf-8") as file:
            json.dump(data, file)

    def load(self):
        if not os.path.exists(self.file_path):
            return
        try:
            with open(self.file_path, "r", encoding="utf-8") as file:
                data = json.load(file)
            self.prompts = data["prompts"]
            self.responses = data["responses"]
            self.embeddings = [
                np.array(vector, dtype=np.float32) for vector in data["embeddings"]
            ]
        except (json.JSONDecodeError, KeyError):
            self.prompts = []
            self.responses = []
            self.embeddings = []
