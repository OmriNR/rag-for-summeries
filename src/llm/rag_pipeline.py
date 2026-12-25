from llm.llm_client import LocalLLMClient
from llm.prompt_builder import build_messages
from vector_indexing.retriver import NotesRetriever
from vector_indexing.vector_store import NotesVectorStore

SOURCE_KEYS = ("course", "lecture", "subtopic", "type", "source")


class RAGPipeline:
    def __init__(self, store: NotesVectorStore):
        self.retriever = NotesRetriever(store)
        self.llm = LocalLLMClient()

    def ask(self, question: str, top_k: int = 5, **filters) -> dict:
        """Return {"stream": iterator of answer tokens, "sources": list}."""
        chunks = self.retriever.retrieve(question, top_k=top_k, **filters)
        if not chunks:
            return {"stream": iter(["לא נמצאו קטעים רלוונטיים בסיכומים."]), "sources": []}

        sources = [
            {**{k: c.get(k) for k in SOURCE_KEYS}, "score": c.get("rerank_score")}
            for c in chunks
        ]
        return {"stream": self.llm.stream(build_messages(question, chunks)), "sources": sources}
