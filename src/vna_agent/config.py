from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    gemini_api_key: str
    gemini_api_keys: list[str]
    gemini_chat_model: str
    gemini_embedding_model: str
    gemini_vision_model: str
    gemini_embed_batch_size: int
    gemini_embed_debug_payload: bool
    gemini_embed_debug_path: Path
    gemini_max_retries: int
    gemini_retry_base_seconds: float
    gemini_retry_max_seconds: float
    datalab_api_key: str
    datalab_base_url: str
    datalab_mode: str
    datalab_poll_interval_seconds: float
    datalab_max_polls: int
    datalab_request_timeout_seconds: int
    job_retry_base_seconds: int
    job_retry_max_seconds: int
    cohere_api_key: str
    cohere_rerank_model: str
    qdrant_host: str
    qdrant_port: int
    qdrant_https: bool
    qdrant_collection: str
    qdrant_recreate_collection: bool
    embedding_dim: int
    chunk_size: int
    chunk_overlap: int
    top_k_dense: int
    top_k_bm25: int
    top_k_rrf: int
    top_k_rerank: int
    rrf_k: int
    data_dir: Path
    uploads_dir: Path
    index_cache_path: Path
    ingest_jobs_path: Path
    ingest_jobs_archive_path: Path

    @classmethod
    def from_env(cls) -> "AppConfig":
        data_dir = Path(os.getenv("DATA_DIR", "data")).resolve()
        uploads_dir = Path(os.getenv("UPLOADS_DIR", str(data_dir / "uploads"))).resolve()
        index_cache_path = Path(
            os.getenv("INDEX_CACHE_PATH", str(data_dir / "index" / "chunks_cache.json"))
        ).resolve()
        gemini_embed_debug_path = Path(
            os.getenv("GEMINI_EMBED_DEBUG_PATH", str(data_dir / "index" / "embed_debug_payloads.jsonl"))
        ).resolve()
        ingest_jobs_path = Path(
            os.getenv("INGEST_JOBS_PATH", str(data_dir / "index" / "ingest_jobs.json"))
        ).resolve()
        ingest_jobs_archive_path = Path(
            os.getenv("INGEST_JOBS_ARCHIVE_PATH", str(data_dir / "index" / "ingest_jobs_archive.jsonl"))
        ).resolve()

        primary_gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        raw_gemini_keys = os.getenv("GEMINI_API_KEYS", "").strip()
        parsed_gemini_keys = [
            key.strip()
            for key in raw_gemini_keys.replace("\n", ",").replace(";", ",").split(",")
            if key.strip()
        ]
        if primary_gemini_key:
            parsed_gemini_keys = [primary_gemini_key] + [
                key for key in parsed_gemini_keys if key != primary_gemini_key
            ]

        return cls(
            gemini_api_key=primary_gemini_key,
            gemini_api_keys=parsed_gemini_keys,
            gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
            gemini_embedding_model=os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001"),
            gemini_vision_model=os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash"),
            gemini_embed_batch_size=int(os.getenv("GEMINI_EMBED_BATCH_SIZE", "100")),
            gemini_embed_debug_payload=os.getenv("GEMINI_EMBED_DEBUG_PAYLOAD", "false").lower()
            == "true",
            gemini_embed_debug_path=gemini_embed_debug_path,
            gemini_max_retries=int(os.getenv("GEMINI_MAX_RETRIES", "4")),
            gemini_retry_base_seconds=float(os.getenv("GEMINI_RETRY_BASE_SECONDS", "1.0")),
            gemini_retry_max_seconds=float(os.getenv("GEMINI_RETRY_MAX_SECONDS", "20.0")),
            datalab_api_key=os.getenv("DATALAB_API_KEY", "").strip(),
            datalab_base_url=os.getenv("DATALAB_BASE_URL", "https://www.datalab.to").strip(),
            datalab_mode=os.getenv("DATALAB_MODE", "balanced").strip() or "balanced",
            datalab_poll_interval_seconds=float(os.getenv("DATALAB_POLL_INTERVAL_SECONDS", "2.0")),
            datalab_max_polls=int(os.getenv("DATALAB_MAX_POLLS", "600")),
            datalab_request_timeout_seconds=int(os.getenv("DATALAB_REQUEST_TIMEOUT_SECONDS", "120")),
            job_retry_base_seconds=int(os.getenv("JOB_RETRY_BASE_SECONDS", "30")),
            job_retry_max_seconds=int(os.getenv("JOB_RETRY_MAX_SECONDS", "900")),
            cohere_api_key=os.getenv("COHERE_API_KEY", "").strip(),
            cohere_rerank_model=os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5"),
            qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
            qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
            qdrant_https=os.getenv("QDRANT_HTTPS", "false").lower() == "true",
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "vna_internal_docs"),
            qdrant_recreate_collection=os.getenv("QDRANT_RECREATE_COLLECTION", "false").lower()
            == "true",
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "768")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
            top_k_dense=int(os.getenv("TOP_K_DENSE", "6")),
            top_k_bm25=int(os.getenv("TOP_K_BM25", "6")),
            top_k_rrf=int(os.getenv("TOP_K_RRF", "6")),
            top_k_rerank=int(os.getenv("TOP_K_RERANK", "3")),
            rrf_k=int(os.getenv("RRF_K", "60")),
            data_dir=data_dir,
            uploads_dir=uploads_dir,
            index_cache_path=index_cache_path,
            ingest_jobs_path=ingest_jobs_path,
            ingest_jobs_archive_path=ingest_jobs_archive_path,
        )

    def ensure_paths(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.index_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.ingest_jobs_path.parent.mkdir(parents=True, exist_ok=True)
        self.ingest_jobs_archive_path.parent.mkdir(parents=True, exist_ok=True)
        self.gemini_embed_debug_path.parent.mkdir(parents=True, exist_ok=True)
