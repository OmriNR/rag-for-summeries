from vector_indexing.vector_store import NotesVectorStore


class NotesRetriever:
    def __init__(self, store: NotesVectorStore):
        self.store = store

    def retrieve(self, query: str, top_k: int = 5, fetch_k: int = 20, **filters) -> list[dict]:
        return self.store.search(query, limit=top_k, candidates=fetch_k, **filters)
