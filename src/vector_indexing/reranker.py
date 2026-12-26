import torch
from sentence_transformers import CrossEncoder


class NotesReranker:
    """Cross-encoder that rescores (query, chunk) pairs; multilingual, handles Hebrew."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", max_length: int = 1024):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        if device == "cuda":
            self.model.model.half()

    def rerank(self, query: str, hits: list[dict], top_k: int = 5, batch_size: int = 16) -> list[dict]:
        if not hits:
            return []
        scores = self.model.predict(
            [(query, h["text"]) for h in hits],
            batch_size=batch_size,
            convert_to_numpy=True,
        )
        for h, s in zip(hits, scores):
            h["rerank_score"] = float(s)
        return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_k]
