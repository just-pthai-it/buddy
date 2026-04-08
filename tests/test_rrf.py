from __future__ import annotations

import types
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vna_agent.rag_agent import Candidate, DocumentRAGAgent
from vna_agent.types import ChunkRecord


class RRFTests(unittest.TestCase):
    def test_rrf_merges_dense_and_bm25(self) -> None:
        agent = DocumentRAGAgent.__new__(DocumentRAGAgent)
        agent.config = types.SimpleNamespace(rrf_k=60)

        c1 = Candidate(rank=1, score=0.9, chunk=ChunkRecord("a", "x", "f.pdf"), method="dense")
        c2 = Candidate(rank=2, score=0.8, chunk=ChunkRecord("b", "y", "f.pdf"), method="dense")
        c3 = Candidate(rank=1, score=5.0, chunk=ChunkRecord("b", "y", "f.pdf"), method="bm25")

        fused = DocumentRAGAgent._rrf(agent, {"dense": [c1, c2], "bm25": [c3]})
        self.assertEqual(fused[0].chunk.chunk_id, "b")
        self.assertEqual(fused[1].chunk.chunk_id, "a")


if __name__ == "__main__":
    unittest.main()
