from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

try:
    import cohere
except Exception:  # pragma: no cover - optional dependency at runtime
    cohere = None

from .chunk_cache import load_chunk_cache
from .config import AppConfig
from .gemini_client import GeminiService
from .types import Citation, ChunkRecord, RAGResult
from .vector_store import QdrantVectorStore


@dataclass
class Candidate:
    rank: int
    score: float
    chunk: ChunkRecord
    method: str


class DocumentRAGAgent:
    def __init__(self, config: AppConfig, gemini: GeminiService, vector_store: QdrantVectorStore) -> None:
        self.config = config
        self.gemini = gemini
        self.vector_store = vector_store
        self.chunks = load_chunk_cache(config.index_cache_path)
        self._refresh_bm25()
        self._cohere = (
            cohere.ClientV2(api_key=config.cohere_api_key)
            if (cohere is not None and config.cohere_api_key)
            else None
        )

    def refresh_from_cache(self) -> None:
        self.chunks = load_chunk_cache(self.config.index_cache_path)
        self._refresh_bm25()

    def answer(self, user_query: str, conversation_context: str = "") -> RAGResult:
        rewritten_query = self._rewrite_query(user_query, conversation_context)
        dense = self._dense_search(rewritten_query)
        bm25 = self._bm25_search(rewritten_query)
        fused = self._rrf({"dense": dense, "bm25": bm25})[: self.config.top_k_rrf]
        reranked = self._cohere_rerank(rewritten_query, fused)

        if not reranked:
            return RAGResult(
                answer_text="Toi khong tim thay bang chung phu hop trong tai lieu hien co.",
                evidence_status="insufficient",
                citations=[],
                pipeline_trace={
                    "query": rewritten_query,
                    "dense_count": len(dense),
                    "bm25_count": len(bm25),
                    "rrf_count": len(fused),
                    "cohere_enabled": bool(self._cohere),
                    "mode": "no_evidence",
                },
            )

        answer = self._generate_grounded_answer(rewritten_query, reranked)
        citations = [
            Citation(
                source_file=c.chunk.source_file,
                page_or_section=f"page {c.chunk.page}" if c.chunk.page else (c.chunk.section or "unknown"),
                chunk_id=c.chunk.chunk_id,
                anchor=c.chunk.anchor,
            )
            for c in reranked
        ]
        evidence_status = "grounded" if answer.get("grounded", True) else "insufficient"
        return RAGResult(
            answer_text=answer.get("answer_text", "").strip(),
            evidence_status=evidence_status,
            citations=citations,
            pipeline_trace={
                "query": rewritten_query,
                "dense_count": len(dense),
                "bm25_count": len(bm25),
                "rrf_count": len(fused),
                "reranked_count": len(reranked),
                "cohere_enabled": bool(self._cohere),
                "mode": "cohere_rerank" if self._cohere else "rrf_only",
            },
        )

    def _refresh_bm25(self) -> None:
        corpus = [self._tokenize(chunk.text) for chunk in self.chunks] or [["empty"]]
        self._bm25 = BM25Okapi(corpus)

    def _rewrite_query(self, query: str, conversation_context: str) -> str:
        if not conversation_context.strip():
            return query.strip()
        prompt = (
            "Ban viet lai follow-up query de ro nghia hon cho truy hoi tai lieu.\n"
            "Tra ve 1 cau duy nhat, khong giai thich.\n\n"
            f"Context hoi dap gan day:\n{conversation_context}\n\n"
            f"Follow-up query:\n{query}"
        )
        rewritten = self.gemini.complete(prompt)
        return rewritten.strip() or query.strip()

    def _dense_search(self, query: str) -> list[Candidate]:
        vector = self.gemini.embed_texts([query])[0]
        rows = self.vector_store.dense_search(vector, top_k=self.config.top_k_dense)
        candidates: list[Candidate] = []
        for row in rows:
            payload = row["payload"]
            chunk = ChunkRecord(
                chunk_id=payload.get("chunk_id", row["id"]),
                text=payload.get("text", ""),
                source_file=payload.get("source_file", "unknown"),
                page=payload.get("page"),
                section=payload.get("section"),
                anchor=payload.get("anchor"),
                block_type=payload.get("block_type", "text"),
                score=row["score"],
            )
            candidates.append(Candidate(rank=row["rank"], score=row["score"], chunk=chunk, method="dense"))
        return candidates

    def _bm25_search(self, query: str) -> list[Candidate]:
        if not self.chunks:
            return []
        scores = self._bm25.get_scores(self._tokenize(query))
        top_idx = np.argsort(scores)[::-1][: self.config.top_k_bm25]
        results: list[Candidate] = []
        for rank, idx in enumerate(top_idx, start=1):
            chunk = self.chunks[int(idx)]
            results.append(
                Candidate(
                    rank=rank,
                    score=float(scores[int(idx)]),
                    chunk=chunk,
                    method="bm25",
                )
            )
        return results

    def _rrf(self, rankings: dict[str, list[Candidate]]) -> list[Candidate]:
        fused_scores: dict[str, float] = {}
        by_id: dict[str, Candidate] = {}
        for _, items in rankings.items():
            for item in items:
                doc_id = item.chunk.chunk_id
                fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (self.config.rrf_k + item.rank)
                by_id[doc_id] = item
        merged: list[Candidate] = []
        for doc_id, score in fused_scores.items():
            ref = by_id[doc_id]
            merged.append(Candidate(rank=0, score=score, chunk=ref.chunk, method="rrf"))
        merged.sort(key=lambda x: x.score, reverse=True)
        for i, item in enumerate(merged, start=1):
            item.rank = i
        return merged

    def _cohere_rerank(self, query: str, candidates: list[Candidate]) -> list[Candidate]:
        if not candidates:
            return []
        if not self._cohere:
            return candidates[: self.config.top_k_rerank]

        documents = [c.chunk.text for c in candidates]
        response = self._cohere.rerank(
            model=self.config.cohere_rerank_model,
            query=query,
            documents=documents,
            top_n=min(self.config.top_k_rerank, len(documents)),
        )
        reranked: list[Candidate] = []
        for new_rank, item in enumerate(response.results, start=1):
            original = candidates[item.index]
            reranked.append(
                Candidate(
                    rank=new_rank,
                    score=float(item.relevance_score),
                    chunk=original.chunk,
                    method="cohere_rerank",
                )
            )
        return reranked

    def _generate_grounded_answer(self, query: str, candidates: list[Candidate]) -> dict[str, Any]:
        context_parts = []
        for i, c in enumerate(candidates, start=1):
            tag = f"[Chunk {i}] file={c.chunk.source_file} page={c.chunk.page} section={c.chunk.section} chunk={c.chunk.chunk_id}"
            context_parts.append(f"{tag}\n{c.chunk.text}")
        context_text = "\n\n".join(context_parts)

        prompt = (
            "Ban la VNA Internal Document RAG Agent.\n"
            "Chi su dung context duoc cung cap. Khong duoc suy doan.\n"
            "Neu khong du bang chung, dat grounded=false va tra loi thieu du lieu.\n"
            "Tra ve JSON voi schema:\n"
            "{"
            '"answer_text": string,'
            '"grounded": boolean'
            "}\n\n"
            f"Cau hoi: {query}\n\n"
            f"Context:\n{context_text}"
        )
        raw = self.gemini.complete(prompt)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
        try:
            return json.loads(cleaned)
        except Exception:
            return {"answer_text": raw.strip(), "grounded": True}

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[\w\-/\.]+", text.lower())
