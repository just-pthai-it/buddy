# Detailed Flow (VNA Multi-Agent POC)

This document describes the end-to-end runtime flow from PDF upload to grounded answer generation.

If you want a simpler, non-technical version, see [docs/FLOW_HUMAN.md](docs/FLOW_HUMAN.md).

## 1) Components and responsibilities

- `api.py`
  - HTTP entrypoints for UI, chat, ingest submit, ingest job polling, and citation lookup.
- `service.py`
  - Builds all services once (`build_services`) and wires dependencies.
  - Handles ingest orchestration (`ingest_files`).
- `ingestion.py` (Datalab-backed ingestion service)
  - Datalab Marker API PDF parsing.
  - Block parsing, image/chart enrichment, chunking.
- `vector_store.py` (`QdrantVectorStore`)
  - Collection create/recreate, dense upsert/search.
- `rag_agent.py` (`DocumentRAGAgent`)
  - Query rewrite, dense retrieval, BM25 retrieval, RRF, optional Cohere rerank, final grounded generation.
- `orchestrator.py` (`OrchestratorAgent`)
  - Intent classification + route to RAG or direct response.

## 2) Service bootstrap flow

1. First request hits API.
2. `get_services()` calls `build_services()` if singleton not initialized.
3. `AppConfig.from_env()` loads env config.
   - required for end-to-end run: `GEMINI_API_KEY`, `DATALAB_API_KEY`
   - advanced tuning keys are optional (`DATALAB_*`, retrieval knobs, chunk knobs)
4. `GeminiService` validates `GEMINI_API_KEY`.
5. `QdrantVectorStore.ensure_collection()` creates collection if missing.
6. `DocumentRAGAgent` loads `INDEX_CACHE_PATH` for BM25 corpus.
7. `OrchestratorAgent` starts with in-memory session map.

## 3) Ingestion flow (PDF -> Qdrant)

Entry points:

- `POST /ingest` (multipart `files`)
- `GET /ingest/jobs`
- `POST /ingest/jobs/refresh`
- CLI `vna-ingest <pdfs...>`

Flow per batch:

1. API saves uploaded files under:
   - `UPLOADS_DIR/<timestamp>/file.pdf`
2. `AppServices.submit_ingest_jobs(pdf_paths)` is called.
3. For each PDF:
   - submit to Datalab Marker API.
   - persist job metadata (`request_id`, `request_check_url`, status) into `INGEST_JOBS_PATH`.
4. UI reads jobs from `GET /ingest/jobs`.
5. If active jobs exist, UI triggers `POST /ingest/jobs/refresh`.
6. During refresh:
   - app polls Datalab for each processing job.
   - when complete, persists markdown under `DATA_DIR/marker_output/<file-stem>/`.
   - `_parse_markdown_blocks(...)` creates block records:
     - `text`, `source_file`, `page`, `section`, `block_type`, `anchor`
   - `_enrich_image_blocks(...)`:
     - for `figure` blocks, call Gemini vision summary
     - append `[image_analysis]` section into block text
   - `_chunk_blocks(...)` creates final chunks with overlap:
     - stable fields: `chunk_id`, `text`, `source_file`, `page`, `section`, `anchor`, `block_type`
7. Merge new chunks with existing cache (unless recreate mode).
8. `GeminiService.embed_texts(...)` embeds only changed/new chunks.
9. `QdrantVectorStore.upsert_chunks(...)` writes vectors + payload.
10. Save full chunk cache to `INDEX_CACHE_PATH`.
11. `DocumentRAGAgent.refresh_from_cache()` rebuilds BM25 index.
12. Mark job as `indexed` (or `failed`).

Submit payload:

- `status=accepted`, `jobs[]`

## 4) Chat flow (user query -> answer)

Entry point:

- `POST /chat` with `session_id`, `message`

Flow:

1. `OrchestratorAgent.chat(...)` loads/creates session state.
2. Build short context from recent turns.
3. `_classify_intent(...)` via Gemini JSON route:
   - `small_talk`
   - `document_qa`
   - `follow_up`
   - `out_of_scope`
4. Route:
   - `small_talk`: direct Gemini reply, no retrieval/citation.
   - `out_of_scope`: policy response, no retrieval/citation.
   - `document_qa` or `follow_up`: call `DocumentRAGAgent.answer(...)`.

RAG sub-flow:

1. `_rewrite_query(...)` for follow-up disambiguation using session context.
2. `_dense_search(...)`:
   - embed query with Gemini
   - search Qdrant `TOP_K_DENSE`
3. `_bm25_search(...)`:
   - lexical score on local cache `TOP_K_BM25`
4. `_rrf(...)`:
   - fuse dense + bm25 with `1 / (RRF_K + rank)`
   - keep `TOP_K_RRF`
5. `_cohere_rerank(...)`:
   - if `COHERE_API_KEY` exists: rerank top candidates
   - otherwise fallback to RRF-only shortlist
6. `_generate_grounded_answer(...)`:
   - pass retrieved chunks to Gemini
   - enforce JSON output with `answer_text` + `grounded`
7. Build citations from selected chunks.
8. Return:
   - `answer_text`, `evidence_status`, `citations`, `pipeline_trace`

## 5) Citation flow

1. `POST /chat` response includes `citations[]` with:
   - `source_file`, `page_or_section`, `chunk_id`, `anchor`
2. Frontend links each citation to:
   - `GET /source/{chunk_id}`
3. Source endpoint resolves chunk from local cache and returns full metadata + chunk text.

## 6) Data and storage

- Qdrant collection:
  - name: `QDRANT_COLLECTION`
  - vector size: `EMBEDDING_DIM`
  - distance: cosine
- Local files:
  - uploads: `UPLOADS_DIR`
  - parsed markdown output: `DATA_DIR/marker_output`
  - chunk cache: `INDEX_CACHE_PATH`

## 7) Runtime modes in `pipeline_trace`

- `mode: "cohere_rerank"` when Cohere rerank is enabled.
- `mode: "rrf_only"` when `COHERE_API_KEY` is absent.
- `mode: "no_evidence"` when no usable candidates are found.

## 8) Failure points to watch

- Missing `GEMINI_API_KEY` -> service initialization fails.
- Missing `DATALAB_API_KEY` -> ingest fails before parse.
- Datalab API/network issues -> ingest fails with upstream HTTP/status error.
- Invalid Qdrant host/port -> dense retrieval/upsert fails.
- Empty index cache + empty collection -> likely `insufficient` evidence.
- Gemini 429/quota: client retries with exponential backoff, then surfaces explicit rate-limit error.
