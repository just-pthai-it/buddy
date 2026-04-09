from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin

import fitz
import requests

from .config import AppConfig
from .gemini_client import GeminiService
from .types import ChunkRecord

IMAGE_PATTERN = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<path>[^)]+)\)")
HEADER_PATTERN = re.compile(r"^(#{1,6})\s+(.*)$")
PAGE_PATTERN = re.compile(r"page\s*[:#-]?\s*(\d+)", flags=re.IGNORECASE)
SUCCESS_STATES = {"complete", "completed", "success", "succeeded", "done"}
FAILED_STATES = {"failed", "error", "cancelled", "canceled"}
logger = logging.getLogger("uvicorn.error")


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
        if not self.config.datalab_api_key:
            raise RuntimeError("Missing DATALAB_API_KEY. Set it in .env before ingest.")
        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Only PDF is supported in v1 pipeline: {pdf_path}")
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        _validate_pdf_file(pdf_path)

        marker_out = self.config.data_dir / "marker_output" / pdf_path.stem
        marker_out.mkdir(parents=True, exist_ok=True)
        markdown_path = _run_datalab_marker(
            pdf_path=pdf_path,
            out_dir=marker_out,
            config=self.config,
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


def _run_datalab_marker(pdf_path: Path, out_dir: Path, config: AppConfig) -> Path:
    base_url = config.datalab_base_url.rstrip("/")
    submit_url = f"{base_url}/api/v1/marker"
    headers = {"X-Api-Key": config.datalab_api_key}
    data = {"output_format": "markdown", "mode": config.datalab_mode}

    logger.info("Datalab marker submit: url=%s file=%s mode=%s", submit_url, pdf_path.name, config.datalab_mode)
    with pdf_path.open("rb") as fp:
        response = requests.post(
            submit_url,
            headers=headers,
            data=data,
            files={"file": (pdf_path.name, fp, "application/pdf")},
            timeout=config.datalab_request_timeout_seconds,
        )
    _raise_for_http_error(response, "Datalab submit")
    payload = response.json()

    result_payload = _wait_for_datalab_result(
        base_url=base_url,
        submit_payload=payload,
        headers=headers,
        poll_interval=config.datalab_poll_interval_seconds,
        max_polls=config.datalab_max_polls,
        timeout_seconds=config.datalab_request_timeout_seconds,
    )
    markdown = _extract_markdown(result_payload)
    if not markdown.strip():
        raise RuntimeError("Datalab marker returned empty markdown.")

    markdown_path = out_dir / f"{pdf_path.stem}.md"
    markdown_path.write_text(markdown, encoding="utf-8")
    metadata_path = out_dir / f"{pdf_path.stem}.datalab.json"
    metadata_path.write_text(json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Datalab marker success: file=%s markdown=%s", pdf_path.name, str(markdown_path))
    return markdown_path


def _wait_for_datalab_result(
    base_url: str,
    submit_payload: dict,
    headers: dict[str, str],
    poll_interval: float,
    max_polls: int,
    timeout_seconds: int,
) -> dict:
    status = str(submit_payload.get("status", "")).lower()
    if status in SUCCESS_STATES:
        return submit_payload
    if status in FAILED_STATES:
        raise RuntimeError(f"Datalab marker failed immediately: {submit_payload}")

    check_url = submit_payload.get("request_check_url") or submit_payload.get("check_url")
    request_id = submit_payload.get("request_id") or submit_payload.get("id")
    if not check_url and request_id:
        check_url = f"{base_url}/api/v1/marker/{request_id}"
    if not check_url:
        raise RuntimeError(f"Datalab response missing status endpoint: {submit_payload}")
    if isinstance(check_url, str) and not check_url.startswith("http"):
        check_url = urljoin(base_url + "/", check_url.lstrip("/"))

    for attempt in range(1, max_polls + 1):
        time.sleep(max(0.1, poll_interval))
        poll = requests.get(check_url, headers=headers, timeout=timeout_seconds)
        _raise_for_http_error(poll, f"Datalab poll attempt={attempt}")
        payload = poll.json()
        state = str(payload.get("status", "")).lower()
        success = payload.get("success")
        if state in SUCCESS_STATES or success is True:
            return payload
        if state in FAILED_STATES or success is False:
            raise RuntimeError(f"Datalab marker failed: {payload}")

    raise RuntimeError(
        f"Datalab marker did not complete after {max_polls} polls. "
        "Increase DATALAB_MAX_POLLS or DATALAB_POLL_INTERVAL_SECONDS."
    )


def _raise_for_http_error(response: requests.Response, phase: str) -> None:
    if response.status_code < 400:
        return
    detail = response.text.strip()
    if len(detail) > 500:
        detail = detail[:500] + "...(truncated)"
    raise RuntimeError(f"{phase} failed: HTTP {response.status_code}. {detail}")


def _extract_markdown(payload: dict) -> str:
    candidates = [
        payload.get("markdown"),
        payload.get("result", {}).get("markdown") if isinstance(payload.get("result"), dict) else None,
        payload.get("output", {}).get("markdown") if isinstance(payload.get("output"), dict) else None,
        payload.get("data", {}).get("markdown") if isinstance(payload.get("data"), dict) else None,
    ]
    for value in candidates:
        if isinstance(value, str) and value.strip():
            return value
    return ""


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
