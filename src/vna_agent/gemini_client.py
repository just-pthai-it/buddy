from __future__ import annotations

import json
import logging
import random
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from google import genai
from google.genai import types

from .config import AppConfig

T = TypeVar("T")
logger = logging.getLogger("uvicorn.error")


class GeminiRateLimitError(RuntimeError):
    pass


class GeminiService:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        keys = config.gemini_api_keys[:] if config.gemini_api_keys else []
        if not keys and config.gemini_api_key:
            keys = [config.gemini_api_key]
        if not keys:
            raise ValueError("Missing GEMINI_API_KEY")
        self._api_keys = keys
        self._active_key_idx = 0
        self._lock = threading.Lock()
        self.client = genai.Client(api_key=self._api_keys[self._active_key_idx])

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        batch_size = max(1, min(100, self.config.gemini_embed_batch_size))
        total_batches = (len(texts) + batch_size - 1) // batch_size
        logger.info(
            "Gemini embed start: texts=%s batch_size=%s total_batches=%s model=%s",
            len(texts),
            batch_size,
            total_batches,
            self.config.gemini_embedding_model,
        )
        all_vectors: list[list[float]] = []
        for batch_idx, i in enumerate(range(0, len(texts), batch_size), start=1):
            batch = texts[i : i + batch_size]
            char_count = sum(len(t) for t in batch)
            token_proxy = max(1, char_count // 4)
            logger.info(
                "Gemini embed batch call: at=%s batch=%s/%s input_texts=%s chars=%s token_proxy~%s",
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                batch_idx,
                total_batches,
                len(batch),
                char_count,
                token_proxy,
            )
            if self.config.gemini_embed_debug_payload:
                self._record_embed_debug_payload(
                    batch_idx=batch_idx,
                    total_batches=total_batches,
                    batch=batch,
                )
            response = self._with_retries(
                lambda b=batch: self.client.models.embed_content(
                    model=self.config.gemini_embedding_model,
                    contents=b,
                    config={"output_dimensionality": self.config.embedding_dim},
                )
            )
            all_vectors.extend(item.values for item in response.embeddings)
            logger.info(
                "Gemini embed batch success: batch=%s/%s input_texts=%s vectors=%s",
                batch_idx,
                total_batches,
                len(batch),
                len(response.embeddings),
            )
        logger.info("Gemini embed complete: vectors_total=%s", len(all_vectors))
        return all_vectors

    def complete(self, prompt: str, *, model: str | None = None) -> str:
        response = self._with_retries(
            lambda: self.client.models.generate_content(
                model=model or self.config.gemini_chat_model,
                contents=prompt,
            )
        )
        return (response.text or "").strip()

    def json_response(self, prompt: str, *, model: str | None = None) -> dict[str, Any]:
        text = self.complete(prompt, model=model)
        text = text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        return json.loads(text)

    def summarize_image(self, image_path: Path, context_hint: str = "") -> str:
        image_bytes = image_path.read_bytes()
        part = types.Part.from_bytes(data=image_bytes, mime_type=_guess_mime_type(image_path))
        prompt = (
            "Ban la tro ly trich xuat du lieu tu hinh anh/diagram trong tai lieu noi bo.\n"
            "Hay tom tat ngan gon noi dung hinh, neu co so lieu thi liet ke cac so lieu chinh.\n"
            "Tra ve 3 dong: (1) summary, (2) key_facts, (3) warning neu khong chac chan.\n"
            f"Ngu canh caption/van ban lien quan: {context_hint}"
        )
        response = self._with_retries(
            lambda: self.client.models.generate_content(
                model=self.config.gemini_vision_model,
                contents=[prompt, part],
            )
        )
        return (response.text or "").strip()

    def _with_retries(self, fn: Callable[[], T]) -> T:
        max_retries = max(0, self.config.gemini_max_retries)
        attempt = 0
        tried_rate_limit_keys: set[int] = set()
        while True:
            try:
                return fn()
            except Exception as exc:
                error_text = str(exc)
                is_rate_limited = _is_rate_limited_error(error_text)
                if is_rate_limited:
                    current_idx = self._get_active_key_idx()
                    tried_rate_limit_keys.add(current_idx)
                    switched = self._switch_to_next_untried_key(tried_rate_limit_keys)
                    if switched:
                        logger.warning(
                            "Gemini rate-limited on key index=%s; switched to next key index=%s",
                            current_idx,
                            self._get_active_key_idx(),
                        )
                        continue
                    logger.warning(
                        "Gemini rate-limit key rotation exhausted: keys_exhausted_in_round=true "
                        "attempt=%s active_key_idx=%s keys_total=%s",
                        attempt,
                        current_idx,
                        len(self._api_keys),
                    )

                is_retryable = is_rate_limited or _is_retryable_error(error_text)
                if attempt >= max_retries or not is_retryable:
                    if is_rate_limited:
                        raise GeminiRateLimitError(
                            "Gemini API dang bi gioi han toc do (429/quota). "
                            "Vui long thu lai sau."
                        ) from exc
                    raise
                backoff = min(
                    self.config.gemini_retry_max_seconds,
                    self.config.gemini_retry_base_seconds * (2**attempt),
                )
                jitter = random.uniform(0.0, max(0.1, backoff * 0.15))
                time.sleep(backoff + jitter)
                attempt += 1
                tried_rate_limit_keys.clear()
        raise RuntimeError("Unreachable retry state")

    def _get_active_key_idx(self) -> int:
        with self._lock:
            return self._active_key_idx

    def _switch_to_next_untried_key(self, tried_indices: set[int]) -> bool:
        with self._lock:
            if len(self._api_keys) <= 1:
                return False
            for offset in range(1, len(self._api_keys)):
                idx = (self._active_key_idx + offset) % len(self._api_keys)
                if idx in tried_indices:
                    continue
                self._active_key_idx = idx
                self.client = genai.Client(api_key=self._api_keys[self._active_key_idx])
                return True
            return False

    def _record_embed_debug_payload(
        self,
        *,
        batch_idx: int,
        total_batches: int,
        batch: list[str],
    ) -> None:
        payload = {
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "batch": f"{batch_idx}/{total_batches}",
            "request_payload": {
                "model": self.config.gemini_embedding_model,
                "contents": batch,
                "config": {"output_dimensionality": self.config.embedding_dim},
            },
        }
        with self.config.gemini_embed_debug_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
        logger.info(
            "Gemini embed debug payload recorded: batch=%s/%s path=%s",
            batch_idx,
            total_batches,
            str(self.config.gemini_embed_debug_path),
        )


def _guess_mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    return "image/png"


def _is_rate_limited_error(error_text: str) -> bool:
    lower = error_text.lower()
    signals = [
        "429",
        "rate limit",
        "too many requests",
        "resource_exhausted",
        "quota",
    ]
    return any(signal in lower for signal in signals)


def _is_retryable_error(error_text: str) -> bool:
    lower = error_text.lower()
    transient = [
        "timeout",
        "timed out",
        "deadline exceeded",
        "unavailable",
        "internal",
        "503",
        "500",
    ]
    return any(signal in lower for signal in transient)
