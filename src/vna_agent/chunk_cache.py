from __future__ import annotations

import json
from pathlib import Path

from .types import ChunkRecord


def save_chunk_cache(path: Path, chunks: list[ChunkRecord]) -> None:
    payload = [
        {
            "chunk_id": c.chunk_id,
            "text": c.text,
            "source_file": c.source_file,
            "page": c.page,
            "section": c.section,
            "anchor": c.anchor,
            "block_type": c.block_type,
            "meta": c.meta,
        }
        for c in chunks
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_chunk_cache(path: Path) -> list[ChunkRecord]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks: list[ChunkRecord] = []
    for item in data:
        chunks.append(
            ChunkRecord(
                chunk_id=item["chunk_id"],
                text=item["text"],
                source_file=item["source_file"],
                page=item.get("page"),
                section=item.get("section"),
                anchor=item.get("anchor"),
                block_type=item.get("block_type", "text"),
                meta=item.get("meta", {}),
            )
        )
    return chunks
