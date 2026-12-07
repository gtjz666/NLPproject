import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from retrieval.evaluate import evaluate_retrieval, load_eval_cases
from retrieval.vector_db import VectorCollection


class FakeEmbedder:
    def __init__(self):
        self.queries = []

    def embed_query(self, query):
        self.queries.append(query)
        return [0.1, 0.2, 0.3]


class FakeEvalVectorDB:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def query(self, query_embedding, top_k=5):
        self.calls.append({"embedding": query_embedding, "top_k": top_k})
        return self.results[:top_k]


class FakeCollection:
    def query(self, **kwargs):
        self.kwargs = kwargs
        return {
            "ids": [["id-1"]],
            "documents": [["content"]],
            "metadatas": [
                [
                    {
                        "source": "doc-a.pdf",
                        "page_no": 3,
                        "content_type": "table",
                        "chunk_index": 8,
                        "table_index": 0,
                        "extraction_method": "table_pymupdf",
                        "unsafe": "secret",
                    }
                ]
            ],
            "distances": [[0.18]],
        }


class RetrievalEvaluateTest(unittest.TestCase):
    def test_vector_query_returns_safe_metadata_subset(self):
        vector_db = VectorCollection.__new__(VectorCollection)
        vector_db.collection = FakeCollection()
        vector_db._ensure_expected_dim = lambda dim: None

        results = vector_db.query([0.1, 0.2, 0.3], top_k=1)

        self.assertEqual(results[0]["source"], "doc-a.pdf")
        metadata = results[0]["metadata"]
        self.assertEqual(metadata["page_no"], 3)
        self.assertEqual(metadata["content_type"], "table")
        self.assertEqual(metadata["chunk_index"], 8)
        self.assertAlmostEqual(metadata["score"], 0.82)
        self.assertNotIn("unsafe", metadata)

    def test_evaluate_retrieval_marks_expected_source_hit(self):
        embedder = FakeEmbedder()
        vector_db = FakeEvalVectorDB(
            [
                {
                    "source": "doc-a.pdf",
                    "score": 0.82,
                    "metadata": {
                        "source": "doc-a.pdf",
                        "page_no": 2,
                        "content_type": "text",
                        "chunk_index": 3,
                        "score": 0.82,
                    },
                }
            ]
        )

        results = evaluate_retrieval(
            [{"id": "q1", "question": "什么是采样定理？", "expected_sources": ["doc-a.pdf"]}],
            embedder=embedder,
            vector_db=vector_db,
            top_k=3,
            relevance_threshold=0.3,
        )

        self.assertEqual(embedder.queries, ["什么是采样定理？"])
        self.assertEqual(vector_db.calls[0]["top_k"], 3)
        self.assertTrue(results[0]["hit_expected_source"])
        self.assertFalse(results[0]["low_relevance"])
        self.assertEqual(results[0]["top_hits"][0]["page_no"], 2)

    def test_evaluate_retrieval_marks_miss_and_low_relevance(self):
        results = evaluate_retrieval(
            [{"question": "解释傅里叶变换", "expected_source": "missing.pdf"}],
            embedder=FakeEmbedder(),
            vector_db=FakeEvalVectorDB([{"source": "doc-b.pdf", "score": 0.1}]),
            top_k=1,
            relevance_threshold=0.3,
        )

        self.assertFalse(results[0]["hit_expected_source"])
        self.assertTrue(results[0]["low_relevance"])
        self.assertEqual(results[0]["max_score"], 0.1)

    def test_same_file_wrong_page_does_not_count_as_evidence(self):
        results = evaluate_retrieval(
            [{"question": "哪里定义长度？", "expected_source": "book.pdf", "expected_pages": [99]}],
            embedder=FakeEmbedder(),
            vector_db=FakeEvalVectorDB([{
                "source": "book.pdf", "score": 0.9, "metadata": {"page_no": 1},
            }]),
        )
        self.assertTrue(results[0]["hit_expected_source"])
        self.assertFalse(results[0]["hit_expected_evidence"])
        self.assertEqual(results[0]["max_score"], 0.9)

    def test_load_eval_cases_accepts_jsonl(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.write_text(
                json.dumps({"question": "q", "expected_source": "a.pdf"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            cases = load_eval_cases(path)

        self.assertEqual(cases[0]["id"], "line-1")
        self.assertEqual(cases[0]["question"], "q")


if __name__ == "__main__":
    unittest.main()
