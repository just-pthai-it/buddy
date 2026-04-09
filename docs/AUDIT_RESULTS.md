# Audit Results

Date: 2026-04-09  
Scope: Code audit for runtime correctness, reliability, security exposure, and test gaps.

## High Severity

### 1) Local `vna-web` may not load `.env` before service init
- Impact: Local non-Docker run can fail with `Missing GEMINI_API_KEY` even when `.env` exists.
- References:
  - `src/vna_agent/web.py:6`
  - `src/vna_agent/service.py:48`
  - `src/vna_agent/gemini_client.py:23`
- Recommendation: Load dotenv in web entrypoint (or FastAPI startup) before first `build_services()` call.

### 2) Malformed LLM JSON is treated as grounded
- Impact: Invalid model output can be returned as trusted grounded answer.
- Reference:
  - `src/vna_agent/rag_agent.py:217`
- Recommendation: On JSON parse failure, set `grounded=false` and return explicit insufficient-evidence response.

### 3) Cohere rerank failure can break QA flow
- Impact: Cohere API/network errors can fail `/chat` for `document_qa` instead of graceful fallback.
- Reference:
  - `src/vna_agent/rag_agent.py:173`
- Recommendation: Wrap Cohere rerank in `try/except` and fallback to RRF candidates.

## Medium Severity

### 1) Public ingest/source endpoints with wildcard CORS
- Impact: Unauthorized indexing and data exposure risk.
- References:
  - `src/vna_agent/api.py:22`
  - `src/vna_agent/api.py:65`
  - `src/vna_agent/api.py:92`
- Recommendation: Add auth (API key/JWT), tighten CORS, protect `/ingest` and `/source`.

### 2) Unbounded session map growth
- Impact: Memory growth over long-running service.
- References:
  - `src/vna_agent/orchestrator.py:32`
  - `src/vna_agent/orchestrator.py:35`
- Recommendation: Add TTL/LRU eviction and max-session guard.

### 3) Upload flow reads entire file into memory
- Impact: Large uploads can cause memory pressure/OOM.
- Reference:
  - `src/vna_agent/api.py:80`
- Recommendation: Add size limits and stream writes in chunks.

### 4) Silent vector/chunk mismatch risk
- Impact: Potential partial indexing when vector count differs from chunk count.
- References:
  - `src/vna_agent/vector_store.py:33`
  - `src/vna_agent/service.py:33`
- Recommendation: Validate equal lengths and fail fast when mismatch detected.

## Low Severity

### 1) Raw internal error text can be indexed
- Impact: Internal exception text may appear in retrieved user-facing content.
- Reference:
  - `src/vna_agent/ingestion.py:82`
- Recommendation: Store generic error marker in chunk text, keep details only in server logs.

## Missing Tests

### 1) No API-level tests for `/chat`, `/ingest`, `/source`
- Impact: Endpoint contract regressions may ship unnoticed.
- References:
  - `tests/test_orchestrator.py:1`
  - `tests/test_rrf.py:1`
- Recommendation: Add FastAPI `TestClient` tests for success + failure paths.

### 2) No tests for critical failure handling
- Impact: Reliability and safety behaviors remain unverified.
- References:
  - `src/vna_agent/gemini_client.py:75`
  - `src/vna_agent/rag_agent.py:166`
  - `src/vna_agent/rag_agent.py:217`
- Recommendation: Add unit tests with mocked provider failures (rate limit, rerank error, malformed JSON).

## Notes

- Categories with no findings: none.
- This file is a baseline snapshot before remediation patches.
