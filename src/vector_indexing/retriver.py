from vector_store import NotesVectorStore
from reranker import NotesReranker

class NotesRetriever:
    def __init__(self):
        self.store = NotesVectorStore()
        self.reranker = NotesReranker()

    def retrieve(self,
                 query: str,
                 top_k: int = 5,
                 fetch_k: int = 20,
                 **filters) -> list[dict]:
        candidates = self.store.hybrid_search(query=query, limit=fetch_k, **filters)
        return self.reranker.rerank(query=query, hits=candidates, top_k=top_k)