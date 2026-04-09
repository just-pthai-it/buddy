# VNA POC Flow (Human-Friendly)

This version explains the app in plain language, without implementation details.

## What this app does

The system helps users ask questions about uploaded PDF documents and get answers with clear sources.

It has two main parts:

1. A **conversation coordinator** that decides what type of question the user asked.
2. A **document assistant** that searches the indexed documents and answers based on evidence.

## End-to-end story

### 1) You upload PDF files

- You upload one or more PDFs from the web UI (or CLI).
- The app stores those files in its upload folder.
- The app immediately creates ingest jobs and returns job ids.
- UI shows a job list (`processing`, `completed`, `indexed`, `failed`) and refreshes by polling.

### 2) The app reads and structures the PDF

- The app sends each PDF to Datalab Marker API using saved `request_id` / `request_check_url`.
- The UI polls backend job status endpoint, and backend polls Datalab job status.
- When Datalab is done, backend stores markdown locally.
- The output is broken into smaller pieces (chunks), each with metadata such as:
  - file name
  - page/section
  - chunk id
- If a chunk is related to an image/chart, the app can add a short visual summary.

### 3) The app indexes content for fast search

- Each chunk is converted into embeddings.
- Chunks + embeddings are saved to Qdrant.
- A local cache is also maintained for lexical retrieval and citation lookup.

### 4) A user asks a question

- The coordinator first classifies the question:
  - greeting/small talk
  - document question
  - follow-up question
  - out-of-scope
- If it is a document/follow-up question, the document assistant starts retrieval.

### 5) The document assistant finds evidence

- It searches using multiple methods:
  - dense search (semantic)
  - BM25 search (keyword)
- It combines candidates with RRF.
- If Cohere key exists, it reranks candidates with Cohere.
- It then asks Gemini to produce a final answer using only retrieved evidence.

### 6) User gets answer + citations

- The response includes:
  - answer text
  - evidence status
  - citation list
  - pipeline trace (which mode was used)
- Citation links can be opened to inspect the original chunk and metadata.

## How to think about failures

- If upload/index fails:
  - usually invalid PDF, Datalab API issue, or missing key.
- If embedding hits rate limit:
  - job moves to `waiting_retry` and retries automatically with backoff.
- If chat answer has no evidence:
  - either documents were not indexed yet, or the question is not covered by uploaded content.
- If Cohere key is missing:
  - app still works, just uses RRF-only mode.

## Minimal keys to run

- `GEMINI_API_KEY`
- `DATALAB_API_KEY`

Everything else can stay at defaults unless you need tuning.
