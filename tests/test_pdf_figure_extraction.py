import sys
import types
import unittest
from unittest.mock import patch

from knowledge_base import loader


READABLE_TEXT = (
    "实验目的：观察信号通过 RC 电路后的响应，并记录 MATLAB 仿真结果。"
    "我们将分别考察幅频特性、相频特性，以及阶跃响应的时延变化。"
)


class FakePage:
    def __init__(self, text: str, images: list[tuple] | None = None, parent=None):
        self.text = text
        self._images = images or []
        self.parent = parent

    def get_text(self, mode):
        return self.text

    def find_tables(self):
        return types.SimpleNamespace(tables=[])

    def get_images(self, full=False):
        del full
        return self._images


class FakeDoc:
    def __init__(self, pages):
        self.pages = pages
        for page in pages:
            if getattr(page, "parent", None) is None:
                page.parent = self

    def __iter__(self):
        return iter(self.pages)

    def close(self):
        return None

    def extract_image(self, xref):
        return self.images_by_xref.get(xref)


class PdfFigureExtractionTest(unittest.TestCase):
    def _patch_fitz(self, doc):
        fake_fitz = types.SimpleNamespace(open=lambda path: doc)
        return patch.dict(sys.modules, {"fitz": fake_fitz})

    def test_load_pdf_pages_collects_figure_bytes(self):
        page = FakePage(text=READABLE_TEXT, images=[(101,)])
        doc = FakeDoc([page])
        doc.images_by_xref = {
            101: {
                "image": b"\x89PNG\r\n\x1a\nfake-png-bytes",
                "ext": "png",
                "width": 800,
                "height": 600,
            }
        }
        figures: list[dict] = []

        with self._patch_fitz(doc):
            documents = loader.load_pdf_pages(
                "fake.pdf",
                source="fake.pdf",
                figure_buffer=figures,
                figure_min_pixels=100,
            )

        self.assertTrue(any(d["metadata"].get("content_type", "text") == "text" for d in documents))
        self.assertEqual(len(figures), 1)
        self.assertEqual(figures[0]["source"], "fake.pdf")
        self.assertEqual(figures[0]["page_no"], 1)
        self.assertEqual(figures[0]["mime_type"], "image/png")
        self.assertEqual(figures[0]["width"], 800)
        self.assertTrue(figures[0]["sha256"])

    def test_small_figures_are_filtered_out(self):
        page = FakePage(text=READABLE_TEXT, images=[(202,)])
        doc = FakeDoc([page])
        doc.images_by_xref = {
            202: {
                "image": b"icon",
                "ext": "png",
                "width": 16,
                "height": 16,
            }
        }
        figures: list[dict] = []

        with self._patch_fitz(doc):
            loader.load_pdf_pages(
                "fake.pdf",
                source="fake.pdf",
                figure_buffer=figures,
                figure_min_pixels=100,
            )

        self.assertEqual(figures, [])

    def test_figure_buffer_none_skips_extraction(self):
        page = FakePage(text=READABLE_TEXT, images=[(303,)])
        doc = FakeDoc([page])
        doc.images_by_xref = {
            303: {"image": b"x", "ext": "png", "width": 800, "height": 600}
        }

        with self._patch_fitz(doc):
            documents = loader.load_pdf_pages(
                "fake.pdf",
                source="fake.pdf",
                figure_buffer=None,
            )

        self.assertTrue(documents)

    def test_render_page_fallback_triggers_when_no_embedded_images(self):
        # 页面没有 get_images()，但矢量绘图条数足够多，应该触发整页渲染。
        page = FakePage(text=READABLE_TEXT, images=[])
        # 模拟 60 条矢量绘图
        page.get_drawings = lambda: [{"rect": (0, 0, 1, 1)}] * 60
        doc = FakeDoc([page])
        doc.images_by_xref = {}
        figures: list[dict] = []

        with self._patch_fitz(doc), patch(
            "knowledge_base.loader._render_page_as_figure",
            return_value={
                "image_bytes": b"rendered-png",
                "ext": "png",
                "mime_type": "image/png",
                "width": 1200,
                "height": 1500,
                "sha256": "deadbeef",
                "source": "fake.pdf",
                "page_no": 1,
                "figure_index": 0,
                "is_full_page_render": True,
            },
        ):
            loader.load_pdf_pages(
                "fake.pdf",
                source="fake.pdf",
                figure_buffer=figures,
                figure_render_page_fallback=True,
                figure_render_page_drawing_threshold=50,
            )

        self.assertEqual(len(figures), 1)
        self.assertTrue(figures[0]["is_full_page_render"])

    def test_render_page_fallback_skips_when_drawings_below_threshold(self):
        page = FakePage(text=READABLE_TEXT, images=[])
        page.get_drawings = lambda: [{"rect": (0, 0, 1, 1)}] * 5
        doc = FakeDoc([page])
        doc.images_by_xref = {}
        figures: list[dict] = []

        with self._patch_fitz(doc):
            loader.load_pdf_pages(
                "fake.pdf",
                source="fake.pdf",
                figure_buffer=figures,
                figure_render_page_fallback=True,
                figure_render_page_drawing_threshold=50,
            )

        self.assertEqual(figures, [])


if __name__ == "__main__":
    unittest.main()
