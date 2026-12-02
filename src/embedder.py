import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL


class Embedder:
    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)

    def embed(self, text):
        vector = self.model.encode(text, normalize_embeddings=True)
        return np.array(vector, dtype=np.float32)
