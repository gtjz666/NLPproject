import shutil
import unittest
from pathlib import Path

from knowledge_base.figure_describer import (
    FigureDescriberCache,
    _looks_decorative,
    filter_unique_figures,
)


class FilterUniqueFiguresTest(unittest.TestCase):
    def _figure(self, source: str, sha: str, index: int) -> dict:
        return {
            "source": source,
            "sha256": sha,
            "figure_index": index,
            "page_no": index + 1,
        }

    def test_drops_repeats_at_threshold(self):
        figures = [
            self._figure("a.pdf", "logo", i) for i in range(3)
        ] + [self._figure("a.pdf", "fig1", 0)]

        result = filter_unique_figures(figures, duplicate_threshold=3)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["sha256"], "fig1")

    def test_keeps_repeats_below_threshold(self):
        figures = [self._figure("a.pdf", "logo", i) for i in range(2)]

        result = filter_unique_figures(figures, duplicate_threshold=3)

        self.assertEqual(len(result), 2)

    def test_dedup_is_per_source(self):
        figures = [
            self._figure("a.pdf", "shared", 0),
            self._figure("b.pdf", "shared", 0),
            self._figure("b.pdf", "shared", 1),
            self._figure("b.pdf", "shared", 2),
        ]

        result = filter_unique_figures(figures, duplicate_threshold=3)

        # b.pdf 出现 3 次被丢，a.pdf 留下来
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source"], "a.pdf")


class LooksDecorativeTest(unittest.TestCase):
    def test_first_line_decorative(self):
        self.assertTrue(_looks_decorative("装饰图"))
        self.assertTrue(_looks_decorative("装饰图。"))
        self.assertTrue(_looks_decorative("装饰性图"))

    def test_real_description_not_marked_decorative(self):
        self.assertFalse(
            _looks_decorative(
                "电路图。元件包括电阻 R 和电容 C ...\n关键词：RC 滤波；低通；时间常数"
            )
        )

    def test_empty_text_is_not_decorative(self):
        self.assertFalse(_looks_decorative(""))


class FigureDescriberCacheTest(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / ".test_tmp" / "figure-cache"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.root.parent, ignore_errors=True)

    def test_put_and_get_roundtrip(self):
        cache = FigureDescriberCache(self.root / "cache.json")
        key = FigureDescriberCache.make_key("sha-1", "5.1 RC 低通")
        cache.put(key, {"text": "电路图...", "is_decorative": False, "model": "x"})

        # 新实例从磁盘加载
        cache2 = FigureDescriberCache(self.root / "cache.json")
        self.assertEqual(cache2.get(key)["text"], "电路图...")

    def test_make_key_includes_heading(self):
        key1 = FigureDescriberCache.make_key("sha", "ch1")
        key2 = FigureDescriberCache.make_key("sha", "ch2")
        self.assertNotEqual(key1, key2)

    def test_make_key_handles_none_heading(self):
        key = FigureDescriberCache.make_key("sha", "")
        self.assertTrue(key.startswith("sha:"))


if __name__ == "__main__":
    unittest.main()
