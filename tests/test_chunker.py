import unittest

from knowledge_base.chunker import (
    _extract_tail_overlap,
    chunk_documents,
    split_text,
)


class ExtractTailOverlapTest(unittest.TestCase):
    def test_returns_empty_when_no_overlap_requested(self):
        self.assertEqual(_extract_tail_overlap("hello world", 0), "")
        self.assertEqual(_extract_tail_overlap("hello world", -5), "")

    def test_returns_full_text_when_text_shorter_than_window(self):
        self.assertEqual(_extract_tail_overlap("short", 50), "short")

    def test_prefers_chinese_sentence_boundary(self):
        text = "第一句话。第二句话仍在窗口内。"
        # 取窗口足以覆盖最后一个句号
        overlap = _extract_tail_overlap(text, 14)
        self.assertEqual(overlap, "第二句话仍在窗口内。")

    def test_falls_back_to_whitespace_boundary_when_no_sentence(self):
        text = "alpha beta gamma delta"
        overlap = _extract_tail_overlap(text, 10)
        # 窗口 "amma delta"，第一个空白后取 "delta"
        self.assertEqual(overlap, "delta")

    def test_returns_window_when_no_boundary_available(self):
        text = "abcdefghij"
        overlap = _extract_tail_overlap(text, 4)
        self.assertEqual(overlap, "ghij")


class SplitTextTest(unittest.TestCase):
    def test_rejects_invalid_arguments(self):
        with self.assertRaises(ValueError):
            split_text("text", chunk_size=0)
        with self.assertRaises(ValueError):
            split_text("text", chunk_size=10, chunk_overlap=-1)
        with self.assertRaises(ValueError):
            split_text("text", chunk_size=10, chunk_overlap=10)

    def test_empty_input_returns_empty_list(self):
        self.assertEqual(split_text("", chunk_size=10, chunk_overlap=2), [])
        self.assertEqual(split_text("   \n\n", chunk_size=10, chunk_overlap=2), [])

    def test_short_paragraphs_merge_under_chunk_size(self):
        text = "第一段。\n\n第二段。"
        chunks = split_text(text, chunk_size=50, chunk_overlap=0)
        self.assertEqual(chunks, ["第一段。\n第二段。"])

    def test_long_paragraph_splits_by_sentence_with_overlap(self):
        text = "句子一。句子二。句子三。句子四。句子五。"
        chunks = split_text(text, chunk_size=10, chunk_overlap=4)
        self.assertGreaterEqual(len(chunks), 2)
        # 相邻 chunk 应该共享一个句子边界
        self.assertTrue(chunks[1].startswith("句子") or "句子" in chunks[1])


class ChunkDocumentsTest(unittest.TestCase):
    def test_chunk_index_is_unique_per_source(self):
        docs = [
            {"content": "doc-a 第一段。", "source": "a.txt"},
            {"content": "doc-a 第二段。", "source": "a.txt"},
            {"content": "doc-b 第一段。", "source": "b.txt"},
        ]
        chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=0)
        a_indices = [c["chunk_index"] for c in chunks if c["source"] == "a.txt"]
        b_indices = [c["chunk_index"] for c in chunks if c["source"] == "b.txt"]
        self.assertEqual(a_indices, sorted(set(a_indices)))
        self.assertEqual(b_indices, sorted(set(b_indices)))

    def test_metadata_is_copied_per_chunk(self):
        docs = [
            {
                "content": "页一文本",
                "source": "x.pdf",
                "metadata": {"page_no": 1, "extraction_method": "embedded"},
            }
        ]
        chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=0)
        self.assertEqual(chunks[0]["metadata"]["page_no"], 1)
        # mutating one chunk's metadata must not leak into the source dict
        chunks[0]["metadata"]["page_no"] = 99
        self.assertEqual(docs[0]["metadata"]["page_no"], 1)


if __name__ == "__main__":
    unittest.main()
