import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from knowledge_base import chunker
from knowledge_base import loader
from knowledge_base.build_kb import _store_chunks


READABLE_TEXT = "实验目的：观察信号通过 RC 电路后的响应，并记录 MATLAB 仿真结果。"
BROKEN_TEXT = "\u3162\u0d11\u3116 \u1200\u1201\u1202 \u3131\u3132\u3133 \ufffd" * 8


class FakePage:
    def __init__(self, text, tables=None):
        self.text = text
        self.tables = tables or []

    def get_text(self, mode):
        self.mode = mode
        return self.text

    def find_tables(self):
        return types.SimpleNamespace(tables=self.tables)


class FakeTable:
    def __init__(self, rows):
        self.rows = rows

    def extract(self):
        return self.rows


class FakeDoc:
    def __init__(self, pages):
        self.pages = pages
        self.closed = False

    def __iter__(self):
        return iter(self.pages)

    def close(self):
        self.closed = True


class RecordingEmbedder:
    def embed_texts(self, texts):
        return [[float(i), 0.0, 0.0] for i, _ in enumerate(texts)]


class RecordingVectorDB:
    def __init__(self):
        self.calls = []

    def add(self, **kwargs):
        self.calls.append(kwargs)


class PdfLoaderQualityTest(unittest.TestCase):
    def _patch_fitz(self, pages):
        def make_page(page):
            if isinstance(page, dict):
                return FakePage(page.get("text", ""), page.get("tables", []))
            return FakePage(page)

        fake_fitz = types.SimpleNamespace(
            open=lambda path: FakeDoc([make_page(page) for page in pages])
        )
        return patch.dict(sys.modules, {"fitz": fake_fitz})

    def test_text_quality_accepts_readable_chinese(self):
        quality = loader.assess_text_quality(READABLE_TEXT)

        self.assertTrue(quality.usable)
        self.assertGreaterEqual(quality.score, 0.9)

    def test_text_quality_rejects_broken_pdf_glyphs(self):
        quality = loader.assess_text_quality(BROKEN_TEXT)

        self.assertFalse(quality.usable)
        self.assertIn(quality.reason, {"replacement_chars", "suspicious_glyphs"})

    def test_broken_pdf_page_uses_ocr_fallback(self):
        with (
            self._patch_fitz([BROKEN_TEXT]),
            patch("knowledge_base.loader._get_ocr_unavailable_reason", return_value=None),
            patch("knowledge_base.loader._ocr_page", return_value=READABLE_TEXT),
        ):
            pages = loader.load_pdf_pages("broken.pdf", source="broken.pdf")

        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["content"], READABLE_TEXT)
        self.assertEqual(pages[0]["source"], "broken.pdf")
        self.assertEqual(pages[0]["metadata"]["page_no"], 1)
        self.assertEqual(pages[0]["metadata"]["extraction_method"], "ocr")
        self.assertEqual(pages[0]["metadata"]["content_type"], "text")
        self.assertGreaterEqual(pages[0]["metadata"]["text_quality"], 0.9)

    def test_broken_pdf_page_is_skipped_when_ocr_unavailable(self):
        with (
            self._patch_fitz([BROKEN_TEXT]),
            patch(
                "knowledge_base.loader._get_ocr_unavailable_reason",
                return_value="tesseract missing",
            ),
            patch("knowledge_base.loader._ocr_page") as mock_ocr,
        ):
            pages = loader.load_pdf_pages("broken.pdf", source="broken.pdf")

        self.assertEqual(pages, [])
        mock_ocr.assert_not_called()

    def test_load_documents_returns_pdf_pages_with_metadata(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            (raw / "doc.pdf").write_bytes(b"%PDF")
            with (
                self._patch_fitz([READABLE_TEXT, BROKEN_TEXT]),
                patch("knowledge_base.loader._get_ocr_unavailable_reason", return_value=None),
                patch("knowledge_base.loader._ocr_page", return_value=READABLE_TEXT),
            ):
                docs = loader.load_documents(str(raw))

        self.assertEqual(len(docs), 2)
        self.assertEqual([doc["source"] for doc in docs], ["doc.pdf", "doc.pdf"])
        self.assertEqual([doc["metadata"]["page_no"] for doc in docs], [1, 2])
        self.assertEqual(docs[0]["metadata"]["extraction_method"], "embedded")
        self.assertEqual(docs[1]["metadata"]["extraction_method"], "ocr")

    def test_pdf_table_is_loaded_as_markdown_document(self):
        table = FakeTable([
            ["参数", "数值"],
            ["R", "1kΩ"],
            ["C", "10uF"],
        ])
        with self._patch_fitz([{"text": READABLE_TEXT, "tables": [table]}]):
            docs = loader.load_pdf_pages("table.pdf", source="table.pdf")

        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0]["metadata"]["content_type"], "text")
        self.assertEqual(docs[1]["metadata"]["content_type"], "table")
        self.assertEqual(docs[1]["metadata"]["page_no"], 1)
        self.assertEqual(docs[1]["metadata"]["table_index"], 0)
        self.assertEqual(docs[1]["metadata"]["extraction_method"], "table_pymupdf")
        self.assertIn("| 参数 | 数值 |", docs[1]["content"])
        self.assertIn("| R | 1kΩ |", docs[1]["content"])

    def test_broken_pdf_table_is_skipped(self):
        table = FakeTable([
            ["AE↯³Ụ據", "列2", "1δ"],
            [BROKEN_TEXT, "——", "1 ȯ"],
        ])
        reports = []

        with self._patch_fitz([{"text": READABLE_TEXT, "tables": [table]}]):
            docs = loader.load_pdf_pages(
                "broken-table.pdf",
                source="broken-table.pdf",
                pdf_reports=reports,
            )

        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["metadata"]["content_type"], "text")
        self.assertEqual(reports[0]["table_blocks"], 0)
        self.assertEqual(reports[0]["skipped_table_blocks"], 1)
        self.assertGreaterEqual(
            reports[0]["table_skip_reasons"].get("replacement_chars", 0)
            + reports[0]["table_skip_reasons"].get("suspicious_glyphs", 0),
            1,
        )

    def test_pdf_page_without_tables_only_returns_text_document(self):
        with self._patch_fitz([READABLE_TEXT]):
            docs = loader.load_pdf_pages("no-table.pdf", source="no-table.pdf")

        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["metadata"]["content_type"], "text")

    def test_chunk_documents_preserves_page_metadata_and_unique_indices(self):
        chunks = chunker.chunk_documents(
            [
                {
                    "content": READABLE_TEXT,
                    "source": "doc.pdf",
                    "metadata": {"page_no": 1, "extraction_method": "embedded"},
                },
                {
                    "content": READABLE_TEXT,
                    "source": "doc.pdf",
                    "metadata": {"page_no": 2, "extraction_method": "ocr"},
                },
                {
                    "content": "| 参数 | 数值 |\n| --- | --- |\n| R | 1kΩ |",
                    "source": "doc.pdf",
                    "metadata": {
                        "page_no": 2,
                        "content_type": "table",
                        "table_index": 0,
                        "extraction_method": "table_pymupdf",
                    },
                },
            ],
            chunk_size=200,
            chunk_overlap=0,
        )

        self.assertEqual([chunk["chunk_index"] for chunk in chunks], [0, 1, 2])
        self.assertEqual([chunk["metadata"]["page_no"] for chunk in chunks], [1, 2, 2])
        self.assertEqual(chunks[2]["metadata"]["content_type"], "table")

    def test_store_chunks_writes_pdf_metadata_to_vector_db(self):
        vector_db = RecordingVectorDB()

        chunks = chunker.chunk_documents(
            [
                {
                    "content": READABLE_TEXT,
                    "source": "doc.pdf",
                    "metadata": {
                        "page_no": 3,
                        "extraction_method": "ocr",
                        "text_quality": 0.92,
                        "content_type": "text",
                    },
                }
            ]
        )
        _store_chunks(chunks, RecordingEmbedder(), vector_db, batch_size=10)

        self.assertEqual(len(chunks), 1)
        metadata = vector_db.calls[0]["metadatas"][0]
        self.assertEqual(metadata["source"], "doc.pdf")
        self.assertEqual(metadata["page_no"], 3)
        self.assertEqual(metadata["extraction_method"], "ocr")
        self.assertEqual(metadata["text_quality"], 0.92)
        self.assertEqual(metadata["content_type"], "text")


if __name__ == "__main__":
    unittest.main()
