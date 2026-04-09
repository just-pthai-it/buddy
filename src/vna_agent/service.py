from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path

from .chunk_cache import load_chunk_cache, save_chunk_cache
from .config import AppConfig
from .gemini_client import GeminiRateLimitError, GeminiService
from .ingestion import MarkerIngestionService
from .orchestrator import OrchestratorAgent
from .rag_agent import DocumentRAGAgent
from .types import ChunkRecord
from .vector_store import QdrantVectorStore

JOBS_LOCK = threading.Lock()
REFRESH_LOCK = threading.Lock()
logger = logging.getLogger("uvicorn.error")


@dataclass
class AppServices:
    config: AppConfig
    gemini: GeminiService
    vector_store: QdrantVectorStore
    ingestion: MarkerIngestionService
    rag_agent: DocumentRAGAgent
    orchestrator: OrchestratorAgent

    def submit_ingest_jobs(self, pdf_paths: list[Path]) -> dict:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with JOBS_LOCK:
            jobs = self._load_jobs()
            submitted: list[dict] = []
            for pdf_path in pdf_paths:
                job_id = str(uuid.uuid4())
                base = {
                    "job_id": job_id,
                    "source_file": pdf_path.name,
                    "pdf_path": str(pdf_path),
                    "status": "processing",
                    "remote_status": "submitted",
                    "request_id": "",
                    "request_check_url": "",
                    "out_dir": "",
                    "markdown_path": "",
                    "error": "",
                    "poll_count": 0,
                    "created_at": now,
                    "updated_at": now,
                    "chunks_indexed": 0,
                    "chunks_total": 0,
                    "retry_count": 0,
                    "next_retry_at": "",
                }
                try:
                    details = self.ingestion.submit_pdf_job(pdf_path)
                    base.update(details)
                except Exception as exc:
                    base["status"] = "failed"
                    base["error"] = str(exc)
                base["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                jobs.append(base)
                submitted.append(base)
                self._append_job_archive_event("job_submitted", base)
            self._save_jobs(jobs)
        return {"jobs": submitted, "submitted": len(submitted)}

    def import_request_job(self, request_id: str, source_file: str | None = None) -> dict:
        rid = request_id.strip()
        if not rid:
            raise ValueError("request_id is required")

        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        stem = Path(source_file or f"{rid}.pdf").stem
        out_dir = self.config.data_dir / "marker_output" / stem
        base = {
            "job_id": str(uuid.uuid4()),
            "source_file": source_file or f"{rid}.pdf",
            "pdf_path": "",
            "status": "processing",
            "remote_status": "submitted",
            "request_id": rid,
            "request_check_url": f"{self.config.datalab_base_url.rstrip('/')}/api/v1/marker/{rid}",
            "out_dir": str(out_dir),
            "markdown_path": "",
            "error": "",
            "poll_count": 0,
            "created_at": now,
            "updated_at": now,
            "chunks_indexed": 0,
            "chunks_total": 0,
        }

        with JOBS_LOCK:
            jobs = self._load_jobs()
            jobs.append(base)
            self._save_jobs(jobs)
            self._append_job_archive_event("job_imported", base)
        return {"job": base}

    def get_ingest_jobs(self, refresh: bool = False) -> list[dict]:
        if refresh:
            self.refresh_ingest_jobs()
        return self._get_jobs_snapshot()

    def refresh_and_get_ingest_jobs(self) -> list[dict]:
        self.refresh_ingest_jobs()
        return self._get_jobs_snapshot()

    def refresh_ingest_jobs(self) -> dict:
        indexed = 0
        failed = 0
        changed = False

        with REFRESH_LOCK:
            with JOBS_LOCK:
                jobs = self._load_jobs()

            updates_by_job_id: dict[str, dict] = {}
            for job in jobs:
                job_id = str(job.get("job_id", "")).strip()
                if not job_id:
                    continue
                status = str(job.get("status", "")).lower()
                now_ts = time.time()
                if status == "waiting_retry":
                    next_retry_ts = _parse_iso_to_ts(str(job.get("next_retry_at", "")).strip())
                    if next_retry_ts is not None and now_ts < next_retry_ts:
                        continue
                    status = "completed"
                retryable_failed = (
                    status == "failed"
                    and str(job.get("remote_status", "")).lower() in {"complete", "completed", "success", "succeeded", "done", "unknown", "submitted", ""}
                    and (bool(str(job.get("markdown_path", "")).strip()) or bool(str(job.get("request_id", "")).strip()))
                    and int(job.get("chunks_indexed", 0)) == 0
                )
                if status not in {"processing", "completed"} and not retryable_failed:
                    continue

                updates: dict = {}
                try:
                    current = dict(job)
                    if retryable_failed:
                        resume_updates = self.ingestion.resume_pdf_job(current)
                        if resume_updates:
                            current.update(resume_updates)
                            updates.update(resume_updates)
                    elif status == "processing":
                        poll_updates = self.ingestion.poll_pdf_job(current)
                        if poll_updates:
                            current.update(poll_updates)
                            updates.update(poll_updates)
                    elif status == "completed":
                        updates["status"] = "completed"

                    if str(current.get("status", "")).lower() == "completed":
                        new_chunks = self.ingestion.chunks_from_job(current)
                        index_result = self._index_chunks(new_chunks)
                        updates["status"] = "indexed"
                        updates["chunks_indexed"] = index_result["chunks_indexed"]
                        updates["chunks_total"] = index_result["chunks_total"]
                        updates["error"] = ""
                        updates["next_retry_at"] = ""
                        updates["retry_count"] = int(current.get("retry_count", 0))
                        indexed += 1
                except GeminiRateLimitError as exc:
                    logger.warning(
                        "Ingest job rate-limited: job_id=%s source_file=%s request_id=%s error=%s",
                        job.get("job_id"),
                        job.get("source_file"),
                        job.get("request_id"),
                        str(exc),
                    )
                    retry_count = int(job.get("retry_count", 0)) + 1
                    backoff = min(
                        max(1, self.config.job_retry_max_seconds),
                        max(1, self.config.job_retry_base_seconds) * (2 ** max(0, retry_count - 1)),
                    )
                    updates["status"] = "waiting_retry"
                    updates["retry_count"] = retry_count
                    updates["next_retry_at"] = _ts_to_iso(time.time() + backoff)
                    updates["error"] = str(exc)
                except Exception as exc:
                    logger.exception(
                        "Ingest job failed: job_id=%s source_file=%s request_id=%s",
                        job.get("job_id"),
                        job.get("source_file"),
                        job.get("request_id"),
                    )
                    updates["status"] = "failed"
                    updates["error"] = str(exc)
                    failed += 1
                finally:
                    if updates:
                        updates["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                        updates_by_job_id[job_id] = updates

            if updates_by_job_id:
                with JOBS_LOCK:
                    latest_jobs = self._load_jobs()
                    for job in latest_jobs:
                        job_id = str(job.get("job_id", "")).strip()
                        job_updates = updates_by_job_id.get(job_id)
                        if not job_updates:
                            continue
                        job.update(job_updates)
                        changed = True
                    if changed:
                        self._save_jobs(latest_jobs)
                        for job in latest_jobs:
                            job_id = str(job.get("job_id", "")).strip()
                            job_updates = updates_by_job_id.get(job_id)
                            if not job_updates:
                                continue
                            self._append_job_archive_event("job_updated", job)
        return {"indexed": indexed, "failed": failed}

    def ingest_files(self, pdf_paths: list[Path]) -> dict:
        new_chunks = self.ingestion.ingest_pdfs(pdf_paths)
        result = self._index_chunks(new_chunks)
        return {"files": [p.name for p in pdf_paths], **result}

    def _index_chunks(self, new_chunks: list[ChunkRecord]) -> dict:
        existing = [] if self.config.qdrant_recreate_collection else load_chunk_cache(self.config.index_cache_path)
        by_id = {c.chunk_id: c for c in existing}
        upsert_candidates: list[ChunkRecord] = []
        for chunk in new_chunks:
            previous = by_id.get(chunk.chunk_id)
            if previous is None or _chunk_changed(previous, chunk):
                upsert_candidates.append(chunk)
            by_id[chunk.chunk_id] = chunk
        chunks = list(by_id.values())
        self.vector_store.ensure_collection(recreate=self.config.qdrant_recreate_collection)
        if upsert_candidates:
            vectors = self.gemini.embed_texts([c.text for c in upsert_candidates])
            self.vector_store.upsert_chunks(upsert_candidates, vectors)
        save_chunk_cache(self.config.index_cache_path, chunks)
        self.rag_agent.refresh_from_cache()
        return {
            "chunks_indexed": len(upsert_candidates),
            "chunks_total": len(chunks),
            "collection": self.config.qdrant_collection,
        }

    def _load_jobs(self) -> list[dict]:
        if not self.config.ingest_jobs_path.exists():
            return []
        try:
            data = json.loads(self.config.ingest_jobs_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        if isinstance(data, list):
            return data
        return []

    def _save_jobs(self, jobs: list[dict]) -> None:
        self.config.ingest_jobs_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.ingest_jobs_path.write_text(
            json.dumps(jobs, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _append_job_archive_event(self, event_type: str, job: dict) -> None:
        entry = {
            "event": event_type,
            "event_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "job": job,
        }
        self.config.ingest_jobs_archive_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config.ingest_jobs_archive_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _get_jobs_snapshot(self) -> list[dict]:
        with JOBS_LOCK:
            jobs = self._load_jobs()
        jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
        return jobs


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


def _chunk_changed(old: ChunkRecord, new: ChunkRecord) -> bool:
    return (
        old.text != new.text
        or old.source_file != new.source_file
        or old.page != new.page
        or old.section != new.section
        or old.anchor != new.anchor
        or old.block_type != new.block_type
        or old.meta != new.meta
    )


def _ts_to_iso(value: float) -> str:
    return datetime.fromtimestamp(value, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_to_ts(value: str) -> float | None:
    if not value:
        return None
    try:
        dt = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None
