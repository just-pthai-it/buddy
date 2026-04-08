from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    source_file: str
    page: int | None = None
    section: str | None = None
    anchor: str | None = None
    block_type: str = "text"
    score: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Citation:
    source_file: str
    page_or_section: str
    chunk_id: str
    anchor: str | None = None


@dataclass
class RAGResult:
    answer_text: str
    evidence_status: str
    citations: list[Citation]
    pipeline_trace: dict[str, Any]


@dataclass
class ChatTurn:
    role: str
    content: str
    intent: str | None = None
