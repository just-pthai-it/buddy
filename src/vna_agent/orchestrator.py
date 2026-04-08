from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .gemini_client import GeminiService
from .rag_agent import DocumentRAGAgent
from .types import ChatTurn, Citation, RAGResult

INTENTS = {"small_talk", "document_qa", "follow_up", "out_of_scope"}


@dataclass
class SessionState:
    turns: list[ChatTurn] = field(default_factory=list)

    def add(self, role: str, content: str, intent: str | None = None) -> None:
        self.turns.append(ChatTurn(role=role, content=content, intent=intent))
        if len(self.turns) > 20:
            self.turns = self.turns[-20:]

    def context_text(self) -> str:
        recent = self.turns[-8:]
        return "\n".join([f"{t.role}: {t.content}" for t in recent])


class OrchestratorAgent:
    def __init__(self, gemini: GeminiService, rag_agent: DocumentRAGAgent) -> None:
        self.gemini = gemini
        self.rag_agent = rag_agent
        self.sessions: dict[str, SessionState] = {}

    def chat(self, session_id: str, message: str) -> dict[str, Any]:
        state = self.sessions.setdefault(session_id, SessionState())
        context = state.context_text()
        intent = self._classify_intent(message, context)

        if intent == "small_talk":
            answer = self._small_talk_reply(message)
            citations: list[Citation] = []
            evidence_status = "n/a"
            trace: dict[str, Any] = {"intent": intent, "route": "orchestrator"}
        elif intent == "out_of_scope":
            answer = (
                "Toi chi ho tro cau hoi lien quan den tai lieu noi bo VNA da duoc nap. "
                "Ban vui long hoi trong pham vi tai lieu."
            )
            citations = []
            evidence_status = "n/a"
            trace = {"intent": intent, "route": "orchestrator"}
        else:
            rag: RAGResult = self.rag_agent.answer(message, conversation_context=context)
            answer = rag.answer_text
            citations = rag.citations
            evidence_status = rag.evidence_status
            trace = {"intent": intent, "route": "rag", **rag.pipeline_trace}

        state.add("user", message, intent=intent)
        state.add("assistant", answer)
        return {
            "answer_text": answer,
            "intent": intent,
            "evidence_status": evidence_status,
            "citations": [
                {
                    "source_file": c.source_file,
                    "page_or_section": c.page_or_section,
                    "chunk_id": c.chunk_id,
                    "anchor": c.anchor,
                }
                for c in citations
            ],
            "pipeline_trace": trace,
        }

    def _classify_intent(self, message: str, context: str) -> str:
        prompt = (
            "Ban la intent router cho chatbot noi bo.\n"
            "Chi tra ve JSON: {\"intent\": \"small_talk|document_qa|follow_up|out_of_scope\"}.\n"
            "Dinh nghia:\n"
            "- small_talk: chao hoi, hoi tham chung.\n"
            "- document_qa: cau hoi tra cuu noi dung tai lieu.\n"
            "- follow_up: cau hoi tiep noi tu ngu canh truoc do.\n"
            "- out_of_scope: khong lien quan tai lieu noi bo.\n\n"
            f"Context:\n{context}\n\nUser: {message}"
        )
        raw = self.gemini.complete(prompt)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
        try:
            parsed = json.loads(cleaned)
            intent = str(parsed.get("intent", "")).strip()
        except Exception:
            intent = ""
        if intent not in INTENTS:
            lower = message.lower()
            if any(k in lower for k in ["xin chao", "hello", "hi", "cam on"]):
                return "small_talk"
            if any(k in lower for k in ["theo tai lieu", "chinh sach", "quy dinh", "bao cao", "pdf"]):
                return "document_qa"
            return "follow_up" if context else "document_qa"
        return intent

    def _small_talk_reply(self, message: str) -> str:
        prompt = (
            "Ban la tro ly lich suat. Tra loi ngan gon, than thien bang tieng Viet.\n"
            f"Tin nhan nguoi dung: {message}"
        )
        reply = self.gemini.complete(prompt)
        return reply or "Xin chao! Ban can toi tra cuu tai lieu nao?"
