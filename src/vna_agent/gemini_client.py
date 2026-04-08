from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from .config import AppConfig


class GeminiService:
    def __init__(self, config: AppConfig) -> None:
        if not config.gemini_api_key:
            raise ValueError("Missing GEMINI_API_KEY")
        self.config = config
        self.client = genai.Client(api_key=config.gemini_api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.models.embed_content(
            model=self.config.gemini_embedding_model,
            contents=texts,
            config={"output_dimensionality": self.config.embedding_dim},
        )
        return [item.values for item in response.embeddings]

    def complete(self, prompt: str, *, model: str | None = None) -> str:
        response = self.client.models.generate_content(
            model=model or self.config.gemini_chat_model,
            contents=prompt,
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
        response = self.client.models.generate_content(
            model=self.config.gemini_vision_model,
            contents=[prompt, part],
        )
        return (response.text or "").strip()


def _guess_mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    return "image/png"
