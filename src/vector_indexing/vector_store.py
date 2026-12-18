import uuid
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams
)

class NotesVectorStore:
    def __init__(
            self,
            db_path = "./rag_db",
            collection_name: str = "degree_notes",
            model_name: str = "BAAI/bge-m3"
    ):
        self.collection_name = collection_name
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        if device == "cuda":
            self.model.half()
        self.client = QdrantClient(path=db_path)
        self._ensure_collection()

    def _ensure_collection(self):
        if not self.client.collection_exists(self.collection_name):
            vector_size = self.model.get_embedding_dimension()
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )

    def index_chunks(self, chunks: list[dict], batch_size: int = 128):
        if not chunks:
            return

        texts = [c["text"] for c in chunks]
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        points = []
        for idx, (chunk, vector) in enumerate(zip(chunks, embeddings)):
            unique_key = f"{chunk['metadata']['source']}_{idx}"
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_key))

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload={"text": chunk["text"], **chunk["metadata"]}
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        print(f"Qdrant indexed {len(points)} points")

    def delete_by_source(self, source: str):
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="source", match=MatchValue(value=source))]
            )
        )

    def search(
            self,
            query: str,
            limit: int = 5,
            course: str | None = None,
            block_type: str | None = None,
            year: str | None = None,
            semester: str | None = None,
            related_topics: list[str] | None = None,
    ) -> list[dict]:
        query_vector = self.model.encode(query, normalize_embeddings=True).tolist()

        conditions = []
        if course:
            conditions.append(FieldCondition(key="course", match=MatchValue(value=course)))
        if block_type:
            conditions.append(FieldCondition(key="type", match=MatchValue(value=block_type)))
        if year:
            conditions.append(FieldCondition(key="year", match=MatchValue(value=year)))
        if semester:
            conditions.append(FieldCondition(key="semester", match=MatchValue(value=semester)))
        if related_topics:
            conditions.append(
                FieldCondition(key="related_topics", match=MatchAny(any=related_topics))
            )

        query_filter = Filter(must=conditions) if conditions else None

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
        )

        return [
            {"score": hit.score, **hit.payload}
            for hit in response.points
        ]