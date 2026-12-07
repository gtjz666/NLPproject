import unittest

from agent.evidence import supported_claims
from retrieval.hybrid import BM25Index, fuse_rankings


class HybridEvidenceTest(unittest.TestCase):
    def test_keyword_branch_recovers_acronym_without_faking_vector_score(self):
        target = {"id": "correct", "content": "HMM 的状态序列", "source": "lecture.pdf", "score": 0}
        near_miss = {"id": "other", "content": "CRF 的状态序列", "source": "lecture.pdf", "score": 0.8}
        lexical = BM25Index([target, near_miss]).query("HMM", 5)
        fused = fuse_rankings([near_miss], lexical, 5)
        self.assertEqual([item["id"] for item in fused], ["other", "correct"])
        self.assertEqual(fused[1]["score"], 0)

    def test_rejects_wrong_unit_and_unrelated_literal(self):
        context = [{"content": "输入峰峰值为2V，电阻与电流同相。"}]
        self.assertFalse(supported_claims("输入峰峰值为2mV [1]。", context))
        self.assertFalse(supported_claims("输入峰峰值为2A [1]。", context))
        self.assertFalse(supported_claims("考试日期为周五 [1]。", context))

    def test_accepts_supported_yes_no_with_following_source(self):
        self.assertTrue(supported_claims(
            "不需要。信号不经过载波调制而直接传输 [1]。",
            [{"content": "信号不经过载波调制而直接传输。"}],
        ))
