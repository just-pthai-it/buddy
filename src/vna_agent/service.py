from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunk_cache import load_chunk_cache, save_chunk_cache
from .config import AppConfig
from .gemini_client import GeminiService
from .ingestion import MarkerIngestionService
from .orchestrator import OrchestratorAgent
from .rag_agent import DocumentRAGAgent
from .types import ChunkRecord
from .vector_store import QdrantVectorStore


@dataclass
class AppServices:
    config: AppConfig
    gemini: GeminiService
    vector_store: QdrantVectorStore
    ingestion: MarkerIngestionService
    rag_agent: DocumentRAGAgent
    orchestrator: OrchestratorAgent

    def ingest_files(self, pdf_paths: list[Path]) -> dict:
        new_chunks = self.ingestion.ingest_pdfs(pdf_paths)
        existing = [] if self.config.qdrant_recreate_collection else load_chunk_cache(self.config.index_cache_path)
        by_id = {c.chunk_id: c for c in existing}
        for chunk in new_chunks:
            by_id[chunk.chunk_id] = chunk
        chunks = list(by_id.values())
        self.vector_store.ensure_collection(recreate=self.config.qdrant_recreate_collection)
        vectors = self.gemini.embed_texts([c.text for c in chunks])
        self.vector_store.upsert_chunks(chunks, vectors)
        save_chunk_cache(self.config.index_cache_path, chunks)
        self.rag_agent.refresh_from_cache()
        return {
            "files": [p.name for p in pdf_paths],
            "chunks_indexed": len(new_chunks),
            "chunks_total": len(chunks),
            "collection": self.config.qdrant_collection,
        }


def build_services() -> AppServices:
    config = AppConfig.from_env()
    config.ensure_paths()
    gemini = GeminiService(config)
    vector_store = QdrantVectorStore(config)
    vector_store.ensure_collection(recreate=config.qdrant_recreate_collection)

    ingestion = MarkerIngestionService(config, gemini)
    rag_agent = DocumentRAGAgent(config, gemini, vector_store)
    orchestrator = OrchestratorAgent(gemini, rag_agent)

    return AppServices(
        config=config,
        gemini=gemini,
        vector_store=vector_store,
        ingestion=ingestion,
        rag_agent=rag_agent,
        orchestrator=orchestrator,
    )


def find_chunk_by_id(index_cache_path: Path, chunk_id: str) -> ChunkRecord | None:
    for chunk in load_chunk_cache(index_cache_path):
        if chunk.chunk_id == chunk_id:
            return chunk
    return None
