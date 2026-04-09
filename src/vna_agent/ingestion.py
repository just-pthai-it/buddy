from __future__ import annotations

import logging
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import fitz

from .config import AppConfig
from .gemini_client import GeminiService
from .types import ChunkRecord

IMAGE_PATTERN = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<path>[^)]+)\)")
HEADER_PATTERN = re.compile(r"^(#{1,6})\s+(.*)$")
PAGE_PATTERN = re.compile(r"page\s*[:#-]?\s*(\d+)", flags=re.IGNORECASE)
logger = logging.getLogger("uvicorn.error")
MARKER_LOCK = threading.Lock()


@dataclass
class ParsedBlock:
    text: str
    source_file: str
    page: int | None
    section: str | None
    block_type: str
    anchor: str
    image_path: Path | None = None


class MarkerIngestionService:
    def __init__(self, config: AppConfig, gemini: GeminiService) -> None:
        self.config = config
        self.gemini = gemini

    def ingest_pdfs(self, pdf_paths: list[Path]) -> list[ChunkRecord]:
        chunks: list[ChunkRecord] = []
        for pdf_path in pdf_paths:
            chunks.extend(self._ingest_one(pdf_path))
        return chunks

    def _ingest_one(self, pdf_path: Path) -> list[ChunkRecord]:
        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Only PDF is supported in v1 marker pipeline: {pdf_path}")
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        _validate_pdf_file(pdf_path)

        marker_out = self.config.data_dir / "marker_output" / pdf_path.stem
        marker_out.mkdir(parents=True, exist_ok=True)
        markdown_path = _run_marker(
            pdf_path,
            marker_out,
            timeout_seconds=self.config.marker_timeout_seconds,
        )
        blocks = _parse_markdown_blocks(markdown_path, pdf_path.name)
        enriched = self._enrich_image_blocks(blocks, markdown_path.parent)
        return _chunk_blocks(
            enriched,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

    def _enrich_image_blocks(self, blocks: list[ParsedBlock], base_dir: Path) -> list[ParsedBlock]:
        out: list[ParsedBlock] = []
        for block in blocks:
            if block.block_type != "figure" or not block.image_path:
                out.append(block)
                continue

            resolved_image = (base_dir / block.image_path).resolve()
            if not resolved_image.exists():
                out.append(block)
                continue
            try:
                summary = self.gemini.summarize_image(resolved_image, context_hint=block.text)
                updated_text = f"{block.text}\n\n[image_analysis]\n{summary}"
                out.append(
                    ParsedBlock(
                        text=updated_text,
                        source_file=block.source_file,
                        page=block.page,
                        section=block.section,
                        block_type=block.block_type,
                        anchor=block.anchor,
                        image_path=block.image_path,
                    )
                )
            except Exception as exc:
                fallback = f"{block.text}\n\n[image_analysis_error] {exc}"
                out.append(
                    ParsedBlock(
                        text=fallback,
                        source_file=block.source_file,
                        page=block.page,
                        section=block.section,
                        block_type=block.block_type,
                        anchor=block.anchor,
                        image_path=block.image_path,
                    )
                )
        return out


def _run_marker(pdf_path: Path, out_dir: Path, timeout_seconds: int) -> Path:
    candidates = [
        ["marker_single", str(pdf_path), "--output_dir", str(out_dir), "--output_format", "markdown"],
        ["marker_single", str(pdf_path), str(out_dir)],
    ]
    last_error = ""
    for cmd in candidates:
        try:
            with MARKER_LOCK:
                logger.info(
                    "Marker command start: pdf=%s timeout=%ss cmd=%s",
                    str(pdf_path),
                    timeout_seconds,
                    " ".join(cmd),
                )
                # Avoid capture_output so marker progress/errors are visible in container logs.
                subprocess.run(cmd, check=True, timeout=timeout_seconds)
            md_files = sorted(out_dir.rglob("*.md"))
            if md_files:
                logger.info("Marker command success: pdf=%s markdown=%s", str(pdf_path), str(md_files[0]))
                return md_files[0]
            logger.warning("Marker command finished but no markdown found: out_dir=%s", str(out_dir))
        except subprocess.TimeoutExpired as exc:
            logger.warning("Marker timeout: cmd=%s timeout=%ss", " ".join(cmd), timeout_seconds)
            last_error = (
                f"marker timeout after {timeout_seconds}s for file {pdf_path.name}. "
                "Try a smaller PDF or increase MARKER_TIMEOUT_SECONDS."
            )
        except Exception as exc:
            logger.warning("Marker command failed: cmd=%s error=%s", " ".join(cmd), str(exc))
            last_error = str(exc)
    raise RuntimeError(
        "Marker parsing failed. Ensure marker-pdf is installed and CLI `marker_single` is available. "
        f"Last error: {last_error}"
    )


def _validate_pdf_file(pdf_path: Path) -> None:
    try:
        with fitz.open(pdf_path):
            pass
    except Exception as exc:
        raise ValueError(
            f"Invalid or corrupted PDF file: {pdf_path.name}. "
            "Please open/export the file again and re-upload."
        ) from exc


def _parse_markdown_blocks(markdown_path: Path, source_file: str) -> list[ParsedBlock]:
    lines = markdown_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    blocks: list[ParsedBlock] = []
    current_section: str | None = None
    current_page: int | None = None
    buffer: list[str] = []
    anchor_idx = 0

    def flush_buffer() -> None:
        nonlocal anchor_idx
        if not buffer:
            return
        text = "\n".join(buffer).strip()
        buffer.clear()
        if not text:
            return
        image_match = IMAGE_PATTERN.search(text)
        if image_match:
            block_type = "figure"
            image_path = Path(image_match.group("path"))
        else:
            block_type = "text"
            image_path = None
        blocks.append(
            ParsedBlock(
                text=text,
                source_file=source_file,
                page=current_page,
                section=current_section,
                block_type=block_type,
                anchor=f"blk-{anchor_idx}",
                image_path=image_path,
            )
        )
        anchor_idx += 1

    for line in lines:
        header_match = HEADER_PATTERN.match(line.strip())
        if header_match:
            flush_buffer()
            current_section = header_match.group(2).strip()
            continue

        page_match = PAGE_PATTERN.search(line)
        if page_match:
            current_page = int(page_match.group(1))

        if not line.strip():
            flush_buffer()
            continue
        buffer.append(line)
    flush_buffer()
    return blocks


def _chunk_blocks(blocks: list[ParsedBlock], chunk_size: int, chunk_overlap: int) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    idx = 0
    for block in blocks:
        text = block.text
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"{Path(block.source_file).stem}-{idx}",
                        text=piece,
                        source_file=block.source_file,
                        page=block.page,
                        section=block.section,
                        anchor=f"{block.anchor}:{start}-{end}",
                        block_type=block.block_type,
                    )
                )
                idx += 1
            if end >= len(text):
                break
            start = max(0, end - chunk_overlap)
    return chunks
