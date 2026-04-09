# VNA Multi-Agent POC

FastAPI + Jinja web app for document-grounded QA with two-agent routing and hybrid retrieval.

## Architecture

- `OrchestratorAgent`: classify and route user intent
  - `small_talk`
  - `document_qa`
  - `follow_up`
  - `out_of_scope`
- `DocumentRAGAgent`: grounded retrieval and answer generation with citations

Retrieval strategy:

1. Dense retrieval from Qdrant
2. BM25 lexical retrieval from local chunk cache
3. RRF (Reciprocal Rank Fusion)
4. Optional Cohere rerank (enabled when `COHERE_API_KEY` is set)
5. Final Gemini answer constrained to retrieved context

Ingestion strategy (Datalab Marker API):

1. Parse PDF via Datalab Marker API (`/api/v1/marker`) to Markdown blocks
2. Track metadata (`source_file`, `page`, `section`, `chunk_id`, `anchor`, `block_type`)
3. Enrich image/chart blocks using Gemini vision summary
4. Chunk text
5. Embed and upsert into Qdrant
6. Persist local cache for BM25 + citation lookup

For full internal flow, see [docs/FLOW.md](docs/FLOW.md).

## Project layout

- `src/vna_agent/api.py`: FastAPI routes (`/`, `/chat`, `/ingest`, `/source/{chunk_id}`)
- `src/vna_agent/orchestrator.py`: intent routing + session context
- `src/vna_agent/rag_agent.py`: dense + BM25 + RRF + optional Cohere rerank
- `src/vna_agent/ingestion.py`: Datalab Marker API PDF ingestion
- `src/vna_agent/vector_store.py`: Qdrant collection and search/upsert
- `src/vna_agent/service.py`: dependency wiring and ingest orchestration
- `templates/`, `static/`: Jinja UI and front-end scripts

## Prerequisites

- Python `>=3.10`
- Docker Desktop (for local Qdrant and/or app container)
- Gemini API key (`GEMINI_API_KEY`)
- Datalab API key (`DATALAB_API_KEY`)
- Cohere API key optional (`COHERE_API_KEY`)

## Environment setup

Copy and edit env file:

```bash
copy .env.example .env
```

Required:

- `GEMINI_API_KEY`
- `DATALAB_API_KEY`

Optional:

- `COHERE_API_KEY` (if missing, pipeline falls back to `rrf_only`)
- `DATALAB_BASE_URL` (default `https://www.datalab.to`; override for on-prem/self-hosted Datalab)

Main runtime keys:

- `QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_COLLECTION`
- `TOP_K_DENSE`, `TOP_K_BM25`, `TOP_K_RRF`, `TOP_K_RERANK`, `RRF_K`
- `CHUNK_SIZE`, `CHUNK_OVERLAP`
- `DATA_DIR`, `UPLOADS_DIR`, `INDEX_CACHE_PATH`
- `INGEST_JOBS_PATH` (persisted async ingest job state)
- `GEMINI_MAX_RETRIES`, `GEMINI_RETRY_BASE_SECONDS`, `GEMINI_RETRY_MAX_SECONDS`
- `DATALAB_BASE_URL`, `DATALAB_MODE`
- `DATALAB_POLL_INTERVAL_SECONDS`, `DATALAB_MAX_POLLS`, `DATALAB_REQUEST_TIMEOUT_SECONDS`

Minimal quickstart config:

- Set only `GEMINI_API_KEY` and `DATALAB_API_KEY`
- Keep all other keys at defaults from `.env.example`

## Run with Docker (recommended)

```bash
docker compose up --build
```

Services:

- Web app: `http://localhost:8000`
- Qdrant: `http://localhost:6333`

Current service/container naming in compose:

- service `vna-app` / container `vna-app`
- service `qdrant` / container `vna-qdrant`

## Run locally (without app container)

Create env and install:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

Start local Qdrant:

```bash
docker compose up -d qdrant
```

Run web server:

```bash
vna-web
```

## Ingest PDFs

### Option 1: Web UI

- Open `http://localhost:8000`
- Use `Upload & Index` (request returns quickly and creates async ingest jobs)
- Watch `Ingest Jobs` panel for `processing -> completed -> indexed` transition

### Option 2: CLI

```bash
vna-ingest path\to\doc1.pdf path\to\doc2.pdf
```

Ingest result returns:

- `files`
- `jobs[]` with `request_id`, `request_check_url`, status metadata

Notes:

- Ingest progress/errors are written to container logs (`docker compose logs -f vna-app`).
- If a file is not a valid PDF, ingest now returns HTTP `400` with a clear message (`Invalid or corrupted PDF file`).
- Datalab parsing is remote; large files depend on network/API latency rather than local OCR memory.

## Chat usage

### Web UI

- Chat on `/`
- Citations are clickable and open `/source/{chunk_id}`

### API

`POST /chat`

```json
{
  "session_id": "demo-session",
  "message": "Chinh sach remote cua nhan vien moi la gi?"
}
```

Response fields:

- `answer_text`
- `intent`
- `evidence_status`
- `citations[]`
- `pipeline_trace`

`GET /source/{chunk_id}` returns citation metadata + chunk text.

Ingest monitoring endpoint:

- `GET /ingest/jobs` (read-only status)
- `POST /ingest/jobs/refresh` (poll Datalab + progress processing/indexing)

## Useful commands

- Interactive terminal chat:

```bash
vna-agent-cli
```

- One-shot terminal query:

```bash
vna-agent-cli --query "Noi dung tai lieu nay la gi?"
```

## Rate limit handling (Gemini free tier)

- Gemini calls use exponential backoff with jitter.
- On repeated 429/quota errors, API returns HTTP `429` with a clear message.
- Tune retry behavior using:
  - `GEMINI_MAX_RETRIES`
  - `GEMINI_RETRY_BASE_SECONDS`
  - `GEMINI_RETRY_MAX_SECONDS`
