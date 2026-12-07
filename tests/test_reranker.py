import unittest

from retrieval.reranker import LLMReranker, NoopReranker


class StaticProvider:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.reply


class NoopRerankerTest(unittest.TestCase):
    def test_returns_top_k_indices_in_order(self):
        candidates = [{}, {}, {}, {}]
        self.assertEqual(NoopReranker().rerank("q", candidates, 2), [0, 1])

    def test_clamps_top_k_to_candidates(self):
        self.assertEqual(NoopReranker().rerank("q", [{}, {}], 5), [0, 1])


class LLMRerankerTest(unittest.TestCase):
    def _candidates(self, n: int) -> list[dict]:
        return [
            {"content": f"c{i}", "source": f"s{i}", "score": 0.9 - i * 0.1}
            for i in range(n)
        ]

    def test_returns_empty_for_no_candidates(self):
        reranker = LLMReranker(StaticProvider("ignored"))
        self.assertEqual(reranker.rerank("q", [], top_k=3), [])

    def test_returns_empty_for_zero_top_k(self):
        reranker = LLMReranker(StaticProvider('{"indices": [0]}'))
        self.assertEqual(reranker.rerank("q", self._candidates(2), top_k=0), [])

    def test_parses_clean_json_response(self):
        reranker = LLMReranker(StaticProvider('{"indices": [2, 0]}'))
        result = reranker.rerank("q", self._candidates(3), top_k=2)
        self.assertEqual(result, [2, 0])

    def test_parses_json_embedded_in_prose(self):
        reranker = LLMReranker(
            StaticProvider('好，这是排名：{"indices": [1, 0]} 完毕')
        )
        result = reranker.rerank("q", self._candidates(2), top_k=2)
        self.assertEqual(result, [1, 0])

    def test_falls_back_to_digits_when_json_missing(self):
        reranker = LLMReranker(StaticProvider("我推荐顺序：1, 0"))
        result = reranker.rerank("q", self._candidates(2), top_k=2)
        self.assertEqual(result, [1, 0])

    def test_pads_with_remaining_candidates_when_response_short(self):
        reranker = LLMReranker(StaticProvider('{"indices": [0]}'))
        result = reranker.rerank("q", self._candidates(3), top_k=3)
        # 模型只返回 0，需要补齐 1 和 2
        self.assertEqual(result, [0, 1, 2])

    def test_drops_out_of_range_and_duplicate_indices(self):
        reranker = LLMReranker(
            StaticProvider('{"indices": [99, 0, 0, -1, 1]}')
        )
        result = reranker.rerank("q", self._candidates(2), top_k=2)
        self.assertEqual(result, [0, 1])

    def test_unparseable_response_falls_back_to_vector_order(self):
        reranker = LLMReranker(StaticProvider("¯\\_(ツ)_/¯"))
        result = reranker.rerank("q", self._candidates(3), top_k=2)
        self.assertEqual(result, [0, 1])


if __name__ == "__main__":
    unittest.main()
