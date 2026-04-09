from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .config import AppConfig
from .types import ChunkRecord


class QdrantVectorStore:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.client = QdrantClient(
            host=config.qdrant_host,
            port=config.qdrant_port,
            https=config.qdrant_https,
        )

    def ensure_collection(self, recreate: bool = False) -> None:
        if recreate and self.client.collection_exists(self.config.qdrant_collection):
            self.client.delete_collection(self.config.qdrant_collection)

        if not self.client.collection_exists(self.config.qdrant_collection):
            self.client.create_collection(
                collection_name=self.config.qdrant_collection,
                vectors_config=VectorParams(size=self.config.embedding_dim, distance=Distance.COSINE),
            )

    def upsert_chunks(self, chunks: list[ChunkRecord], vectors: list[list[float]]) -> None:
        points: list[PointStruct] = []
        for chunk, vector in zip(chunks, vectors, strict=False):
            payload: dict[str, Any] = {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "source_file": chunk.source_file,
                "page": chunk.page,
                "section": chunk.section,
                "anchor": chunk.anchor,
                "block_type": chunk.block_type,
            }
            payload.update(chunk.meta)
            # Qdrant point ids must be unsigned int or UUID. We map chunk_id -> stable UUID.
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id))
            points.append(PointStruct(id=point_id, vector=vector, payload=payload))
        if points:
            self.client.upsert(collection_name=self.config.qdrant_collection, points=points)

    def dense_search(self, query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
        result = self.client.query_points(
            collection_name=self.config.qdrant_collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        hits = result.points if hasattr(result, "points") else result
        rows: list[dict[str, Any]] = []
        for rank, hit in enumerate(hits, start=1):
            payload = hit.payload or {}
            rows.append(
                {
                    "rank": rank,
                    "id": payload.get("chunk_id", str(hit.id)),
                    "score": float(hit.score),
                    "text": payload.get("text", ""),
                    "method": "dense",
                    "payload": payload,
                }
            )
        return rows
