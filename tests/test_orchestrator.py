from __future__ import annotations

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vna_agent.orchestrator import OrchestratorAgent
from vna_agent.types import RAGResult


class FakeGemini:
    def __init__(self, intent: str = "document_qa") -> None:
        self.intent = intent

    def complete(self, prompt: str) -> str:
        if '"intent"' in prompt:
            return f'{{"intent":"{self.intent}"}}'
        return "Xin chao!"


class FakeRAG:
    def answer(self, user_query: str, conversation_context: str = "") -> RAGResult:
        return RAGResult(
            answer_text="Tra loi co can cu.",
            evidence_status="grounded",
            citations=[],
            pipeline_trace={"mode": "rrf_only"},
        )


class OrchestratorTests(unittest.TestCase):
    def test_small_talk_route(self) -> None:
        agent = OrchestratorAgent(FakeGemini(intent="small_talk"), FakeRAG())
        out = agent.chat("s1", "xin chao")
        self.assertEqual(out["intent"], "small_talk")
        self.assertEqual(out["pipeline_trace"]["route"], "orchestrator")

    def test_document_route(self) -> None:
        agent = OrchestratorAgent(FakeGemini(intent="document_qa"), FakeRAG())
        out = agent.chat("s1", "quy dinh nghi phep")
        self.assertEqual(out["intent"], "document_qa")
        self.assertEqual(out["pipeline_trace"]["route"], "rag")

    def test_out_of_scope(self) -> None:
        agent = OrchestratorAgent(FakeGemini(intent="out_of_scope"), FakeRAG())
        out = agent.chat("s1", "du doan ty gia usd")
        self.assertEqual(out["intent"], "out_of_scope")
        self.assertEqual(out["citations"], [])


if __name__ == "__main__":
    unittest.main()
