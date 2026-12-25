from vector_indexing.retriver import NotesRetriever
from prompt_builder import build_messages
from llm_client import LocalLLMClient

class RAGPipeline:
    def __init__(self, model_path: str):
        self.retriever = NotesRetriever()
        self.llm = LocalLLMClient(model_path)

    def ask(self,
            question: str,
            top_k: int = 5,
            stream: bool = True,
            **filters) -> dict:
        chunks = self.retriever.retrieve(query=question, top_k=top_k, **filters)
        if not chunks:
            return {"answer": "לא נמצאו קטעים רלוונטיים בסיכומים.", "sources": []}

        messages = build_messages(chunks)
        sources = [
            {
                "course": c.get("course"),
                "lecture": c.get("lecture"),
                "subtopic": c.get("subtopic"),
                "type": c.get("type"),
                "source": c.get("source"),
                "score": c.get("rerank_score", c.get("score"))
            }
            for c in chunks
        ]

        if stream:
            return {"stream": self.llm.generate(messages=messages), "sources": sources}

        answer = self.llm.generate(messages=messages)
        return {"answer": answer, "sources": sources}