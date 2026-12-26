import os
import threading
import uuid

import numpy as np
from tqdm import tqdm
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    PointStruct,
    Prefetch,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from vector_indexing.reranker import NotesReranker

DENSE = "dense"
SPARSE = "sparse"


class NotesVectorStore:
    def __init__(
            self,
            qdrant_url: str | None = None,
            collection_name: str = "degree_notes",
            model_name: str = "BAAI/bge-m3",
            reranker_model: str = "BAAI/bge-reranker-v2-m3",
    ):
        self.collection_name = collection_name
        self.reranker_model = reranker_model
        self._reranker: NotesReranker | None = None

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)

        # bge-m3's sparse head: relu(Linear(hidden -> 1)) gives a weight per token.
        # SentenceTransformer does not load it, so it is loaded from the model repo.
        sparse_path = hf_hub_download(model_name, "sparse_linear.pt")
        self.sparse_linear = torch.nn.Linear(self.model.get_embedding_dimension(), 1)
        self.sparse_linear.load_state_dict(torch.load(sparse_path, map_location="cpu"))
        self.sparse_linear.to(device).eval()
        if device == "cuda":
            self.model.half()
            self.sparse_linear.half()
        self.special_ids = set(self.model.tokenizer.all_special_ids)

        # The sync thread and user queries share the model.
        self._model_lock = threading.Lock()

        self.client = QdrantClient(
            location=qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333")
        )
        self._ensure_collection()

    @property
    def reranker(self) -> NotesReranker:
        # Loaded on first search, so indexing does not pay for it.
        if self._reranker is None:
            self._reranker = NotesReranker(self.reranker_model)
        return self._reranker

    def _ensure_collection(self):
        if self.client.collection_exists(self.collection_name):
            vectors = self.client.get_collection(self.collection_name).config.params.vectors
            if not isinstance(vectors, dict) or DENSE not in vectors:
                raise RuntimeError(
                    f"Collection '{self.collection_name}' uses the old single-vector layout. "
                    "Delete the rag_db folder and rebuild the index (build_index.py)."
                )
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                DENSE: VectorParams(size=self.model.get_embedding_dimension(), distance=Distance.COSINE)
            },
            # No IDF modifier: bge-m3 sparse weights are already learned term importances.
            sparse_vectors_config={SPARSE: SparseVectorParams()},
        )

    def _to_sparse(self, token_embs: torch.Tensor, input_ids: torch.Tensor) -> SparseVector:
        with torch.no_grad():
            w = torch.relu(self.sparse_linear(token_embs)).squeeze(-1).float().cpu().tolist()
        weights: dict[int, float] = {}
        for tid, wt in zip(input_ids.tolist(), w):
            if tid in self.special_ids or wt <= 0:
                continue
            weights[tid] = max(wt, weights.get(tid, 0.0))
        return SparseVector(indices=list(weights.keys()), values=list(weights.values()))

    def _encode_batch(self, texts: list[str]) -> tuple[np.ndarray, list[SparseVector]]:
        """One forward pass per text batch, yielding both the dense and the sparse vector."""
        with self._model_lock:
            outs = self.model.encode(texts, batch_size=len(texts), output_value=None)
        dense, sparse = [], []
        for out in outs:
            emb = out["sentence_embedding"].float()
            dense.append(torch.nn.functional.normalize(emb, dim=-1).cpu().numpy())
            mask = out["attention_mask"].bool()
            sparse.append(self._to_sparse(out["token_embeddings"][mask], out["input_ids"][mask]))
        return np.stack(dense), sparse

    def _encode_by_token_budget(
            self, texts: list[str], max_batch_size: int, max_tokens_per_batch: int
    ) -> tuple[np.ndarray, list[SparseVector]]:
        """Encode texts in length-sorted batches capped by total padded tokens.

        Attention memory grows with batch_size * seq_len^2, so a fixed batch size
        that is fast for short chunks runs out of memory on the longest ones.
        """
        max_len = self.model.max_seq_length
        with self._model_lock:
            token_ids = self.model.tokenizer(texts, add_special_tokens=True)["input_ids"]
        lengths = [min(len(ids), max_len) for ids in token_ids]
        order = sorted(range(len(texts)), key=lambda i: lengths[i], reverse=True)

        batches, current = [], []
        for i in order:
            # Sorted longest-first, so the first item sets the padded length.
            padded_len = lengths[current[0]] if current else lengths[i]
            if current and (
                    len(current) >= max_batch_size
                    or (len(current) + 1) * padded_len > max_tokens_per_batch
            ):
                batches.append(current)
                current = []
            current.append(i)
        if current:
            batches.append(current)

        dim = self.model.get_embedding_dimension()
        dense = np.zeros((len(texts), dim), dtype=np.float32)
        sparse: list[SparseVector | None] = [None] * len(texts)
        for batch in tqdm(batches, desc="Embedding", disable=len(batches) < 5):
            batch_dense, batch_sparse = self._encode_batch([texts[i] for i in batch])
            dense[batch] = batch_dense
            for i, sv in zip(batch, batch_sparse):
                sparse[i] = sv
        return dense, sparse

    def index_chunks(
            self,
            chunks: list[dict],
            max_batch_size: int = 128,
            max_tokens_per_batch: int = 16384,
    ):
        if not chunks:
            return

        texts = [c["text"] for c in chunks]
        dense, sparse = self._encode_by_token_budget(texts, max_batch_size, max_tokens_per_batch)

        points = []
        for idx, chunk in enumerate(chunks):
            unique_key = f"{chunk['metadata']['source']}_{idx}"
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_key))

            points.append(
                PointStruct(
                    id=point_id,
                    vector={DENSE: dense[idx].tolist(), SPARSE: sparse[idx]},
                    payload={"text": chunk["text"], **chunk["metadata"]}
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)

    def indexed_files(self) -> dict[str, str]:
        """Map every indexed source file to the content hash it was indexed from."""
        files, offset = {}, None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=1000,
                offset=offset,
                with_payload=["source", "file_hash"],
            )
            for p in points:
                files[p.payload["source"]] = p.payload.get("file_hash", "")
            if offset is None:
                return files

    def replace_source(self, source: str, chunks: list[dict]):
        self.delete_by_source(source)
        self.index_chunks(chunks)

    def delete_by_source(self, source: str):
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="source", match=MatchValue(value=source))]
            )
        )

    @staticmethod
    def _build_filter(
            course: str | None = None,
            block_type: str | None = None,
            year: str | None = None,
            semester: str | None = None,
            related_topics: list[str] | None = None,
    ) -> Filter | None:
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
        return Filter(must=conditions) if conditions else None

    def hybrid_search(
            self, query: str, limit: int = 30, query_filter: Filter | None = None
    ) -> list[dict]:
        """Dense + sparse retrieval fused with Reciprocal Rank Fusion."""
        q_dense, q_sparse = self._encode_batch([query])
        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                Prefetch(query=q_dense[0].tolist(), using=DENSE, filter=query_filter, limit=limit),
                Prefetch(query=q_sparse[0], using=SPARSE, filter=query_filter, limit=limit),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            query_filter=query_filter,
            limit=limit,
        )
        return [{"score": p.score, **p.payload} for p in response.points]

    def search(
            self,
            query: str,
            limit: int = 5,
            course: str | None = None,
            block_type: str | None = None,
            year: str | None = None,
            semester: str | None = None,
            related_topics: list[str] | None = None,
            candidates: int = 30,
            rerank: bool = True,
    ) -> list[dict]:
        query_filter = self._build_filter(course, block_type, year, semester, related_topics)
        hits = self.hybrid_search(query, limit=max(candidates, limit), query_filter=query_filter)
        if not rerank:
            return hits[:limit]
        return self.reranker.rerank(query, hits, top_k=limit)
