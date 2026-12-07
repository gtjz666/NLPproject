import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fitz

from knowledge_base import chunker
from knowledge_base.build_kb import _emit_pdf_quality_report, _file_hash, build_knowledge_base
from knowledge_base.figure_describer import FigureDescription, FigureDescriberError
from retrieval.vector_db import VectorCollection, VectorDB


class LocalEmbedder:
    def embed_texts(self, texts):
        return [[1.0, 0.0] for _ in texts]


class BuildPublicationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name, "raw")
        self.raw.mkdir()
        index = str(Path(tmp.name, "chroma"))
        self.writer = VectorDB(index)
        self.reader = VectorDB(index)
        for db in (self.reader, self.writer):
            if hasattr(db.client, "close"):
                self.addCleanup(db.client.close)
        self.addCleanup(patch.stopall)
        patch("retrieval.vector_db.VectorDB", return_value=self.writer).start()
        self.embed = patch("retrieval.embedder.Embedder", return_value=LocalEmbedder()).start()
        patch("knowledge_base.build_kb.EMBEDDING_BATCH_SIZE", 1).start()
        self.messages = []

    def build(self, *, extract_figures=False, **kwargs):
        build_knowledge_base(str(self.raw), progress_callback=self.messages.append,
                             extract_figures=extract_figures, **kwargs)

    def write(self, name, value):
        (self.raw / name).write_text(value, encoding="utf-8")

    def contents(self):
        return {row["content"] for row in self.reader.query([1.0, 0.0], top_k=20)}

    def manifest(self):
        return json.loads((self.raw / "manifest.json").read_text(encoding="utf-8"))

    def test_first_incremental_noop_then_delete(self):
        self.write("a.txt", "one")
        self.write("b.txt", "two")
        with patch("builtins.print") as output:
            self.build(incremental=True)
        output.assert_not_called()
        self.assertTrue(self.messages)
        self.assertEqual(set(self.manifest()), {"a.txt", "b.txt"})
        self.assertEqual(self.contents(), {"one", "two"})

        self.embed.reset_mock()
        self.build(incremental=True)
        self.assertIn("知识库已是最新，无需更新", self.messages)
        (self.raw / "a.txt").unlink()
        self.build(incremental=True)
        self.assertEqual(self.contents(), {"two"})
        self.assertEqual(set(self.manifest()), {"b.txt"})
        (self.raw / "b.txt").unlink()
        self.build(incremental=True)
        self.assertEqual(self.reader.count(), 0)
        self.assertEqual(self.manifest(), {})
        self.embed.assert_not_called()

    def test_build_errors_preserve_index_and_manifest_then_retry(self):
        self.write("a.txt", "old")
        self.write("b.txt", "removed later")
        self.build()
        previous = self.manifest()
        self.assertEqual(self.contents(), {"old", "removed later"})

        self.write("a.txt", "new")
        (self.raw / "b.txt").unlink()
        self.write("c.txt", "also new")
        for mode in ({"incremental": True}, {"clear_existing": True}):
            with self.subTest(mode=mode):
                with patch.object(LocalEmbedder, "embed_texts",
                                  side_effect=[[[1.0, 0.0]], RuntimeError("offline failure")]):
                    with self.assertRaisesRegex(RuntimeError, "offline failure"):
                        self.build(**mode)
                self.assertEqual(self.contents(), {"old", "removed later"})
                self.assertEqual(self.manifest(), previous)
                self.assertEqual(len(self.writer.client.list_collections()), 1)
        with patch.object(VectorCollection, "add", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.build(incremental=True)
        self.assertEqual(self.contents(), {"old", "removed later"})
        self.assertEqual(self.manifest(), previous)

        self.build(incremental=True)
        self.assertEqual(self.contents(), {"new", "also new"})
        self.assertEqual(set(self.manifest()), {"a.txt", "c.txt"})

    def test_small_indexes_checkpoint_on_first_write(self):
        checkpoints = self.writer.persist_dir.glob
        self.writer.add(["old"], ["old"], [[1.0, 0.0]], [{"source": "a.txt"}])
        original = set(checkpoints("*/index_metadata.pickle"))
        self.assertEqual(len(original), 1)

        self.write("a.txt", "new")
        self.build(clear_existing=True)
        self.assertEqual(len(set(checkpoints("*/index_metadata.pickle")) - original), 1)
        self.assertEqual(self.contents(), {"new"})

    def test_unchanged_old_index_is_upgraded_once_using_stored_vectors(self):
        self.write("a.txt", "old")
        root = str(self.raw.resolve())
        manifests = {root: {"a.txt": _file_hash(self.raw / "a.txt")}, "other-root": {"b.txt": "hash"}}
        name = "knowledge_old"
        old = self.writer.client.create_collection(name, metadata={"hnsw:space": "cosine"})
        old.upsert(ids=["one", "two"], documents=["old", "other"], embeddings=[[1., 0.], [0., 1.]],
                   metadatas=[{"source": "a.txt"}, {"source": "b.txt"}])
        self.writer._manifest_path(name).write_text(json.dumps(manifests), encoding="utf-8")
        self.writer._pointer.write_text(name, encoding="utf-8")

        with patch.object(VectorCollection, "add", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.build(incremental=True)
        self.assertEqual(self.writer._pointer.read_text(), name)
        self.assertEqual(self.contents(), {"old", "other"})

        self.build(incremental=True)
        upgraded = self.writer._pointer.read_text()
        self.assertNotEqual(upgraded, name)
        self.assertEqual(self.writer.published_manifests(), manifests)
        self.assertEqual(self.manifest(), manifests[root])
        hit = self.reader.query([0., 1.], top_k=1)[0]
        self.assertEqual((hit["content"], hit["source"], hit["score"]), ("other", "b.txt", 1.0))
        self.build(incremental=True)
        self.assertEqual(self.writer._pointer.read_text(), upgraded)
        self.embed.assert_not_called()

    def test_unreadable_source_preserved_but_parsed_empty_replaces_old_chunks(self):
        self.write("note.txt", "previous")
        self.build(incremental=True)
        original = self.manifest()
        self.write("note.txt", "updated")
        with patch("knowledge_base.loader.load_document", side_effect=OSError("read failed")):
            with self.assertRaisesRegex(RuntimeError, "note.txt"):
                self.build(incremental=True)
        self.assertEqual(self.contents(), {"previous"})
        self.assertEqual(self.manifest(), original)
        self.write("note.txt", "")
        self.build(incremental=True)
        self.assertEqual(self.reader.count(), 0)
        self.assertNotEqual(self.manifest(), original)

    def test_hash_once_per_source_and_split_once_per_build(self):
        self.write("pages.pdf", "local parser fixture")
        pages = [{"source": "pages.pdf", "content": f"page {i}"} for i in range(4)]
        with (
            patch("knowledge_base.loader.load_documents", return_value=pages),
            patch("knowledge_base.build_kb._file_hash", wraps=_file_hash) as digest,
            patch("knowledge_base.chunker.chunk_documents", wraps=chunker.chunk_documents) as split,
        ):
            self.build(clear_existing=True)
        self.assertEqual(digest.call_count, 1)
        self.assertEqual(split.call_count, 1)
        self.assertEqual(self.reader.count(), 4)

    def test_image_only_pdf_is_searchable_without_ocr(self):
        source = "diagrams.pdf"
        images_dir = self.raw.parent / "figures"
        # Two distinct embedded bitmaps, with neither a text layer nor vector drawings.
        with fitz.open() as pdf:
            for horizontal in (True, False):
                pixels = bytes(
                    0 if 60 <= (y if horizontal else x) < 68 else 255
                    for y in range(128) for x in range(128)
                )
                image = fitz.Pixmap(fitz.csGRAY, 128, 128, pixels, False)
                page = pdf.new_page(width=128, height=128)
                page.insert_image(page.rect, stream=image.tobytes("png"))
            pdf.save(self.raw / source)

        descriptions = ["水平参考线", "垂直参考线"]
        with (
            patch("config.FIGURE_IMAGE_DIR", str(images_dir)),
            patch("config.FIGURE_MIN_PIXELS", 100),
            patch("knowledge_base.loader._get_ocr_unavailable_reason", return_value="offline"),
            patch("knowledge_base.figure_describer.FigureDescriber.from_config") as factory,
        ):
            describer = factory.return_value
            describer.model = "offline-test"
            for mode in ({"incremental": True}, {"clear_existing": True}):
                with self.subTest(mode=mode):
                    self.messages.clear()
                    describer.describe.reset_mock()
                    describer.describe.side_effect = [
                        FigureDescription(text, False, describer.model) for text in descriptions
                    ]
                    self.build(extract_figures=True, **mode)
                    calls = describer.describe.call_args_list
                    self.assertEqual([call.kwargs["page_no"] for call in calls], [1, 2])
                    self.assertIn("  入库文本页数: 0", self.messages)
                    self.assertIn("  跳过正文页数: 2", self.messages)
                    self.assertIn("  入库图块数: 2", self.messages)
                    hits = self.reader.query([1.0, 0.0], top_k=2)
                    self.assertEqual(len(hits), 2)
                    self.assertEqual({hit["metadata"]["page_no"] for hit in hits}, {1, 2})
                    for hit in hits:
                        meta = hit["metadata"]
                        index = meta["page_no"] - 1
                        self.assertEqual(hit["source"], source)
                        self.assertEqual(meta["content_type"], "figure")
                        self.assertIn(descriptions[index], hit["content"])
                        thumbnail = Path(meta["image_path"])
                        self.assertEqual(thumbnail.parent, images_dir)
                        self.assertEqual(thumbnail.read_bytes(), calls[index].args[0])
                    self.assertEqual(self.manifest(), {source: _file_hash(self.raw / source)})

            # A failed description leaves no indexable text in this PDF.
            # Rebuilding must preserve its last successful figure entries.
            describer.describe.side_effect = FigureDescriberError("offline failure")
            with self.assertRaisesRegex(RuntimeError, source):
                self.build(extract_figures=True, clear_existing=True)
            self.assertEqual(self.contents(), {hit["content"] for hit in hits})

    def test_manifest_mirror_recovery_uses_committed_version(self):
        self.write("a.txt", "initial")
        self.build(incremental=True)
        self.write("a.txt", "changed")
        with patch("knowledge_base.build_kb._save_manifest", side_effect=OSError("locked")):
            self.build(incremental=True)
        self.assertEqual(self.contents(), {"changed"})
        self.embed.reset_mock()
        self.build(incremental=True)
        self.embed.assert_not_called()
        self.assertEqual(self.manifest()["a.txt"], _file_hash(self.raw / "a.txt"))

    def test_legacy_index_remains_searchable_during_build_and_failed_publish(self):
        self.write("a.txt", "old")
        legacy = self.writer.client.create_collection("knowledge", metadata={"hnsw:space": "cosine"})
        legacy.upsert(ids=["old-id"], documents=["old"], embeddings=[[1.0, 0.0]],
                      metadatas=[{"source": "a.txt"}])
        manifest_path = self.raw / "manifest.json"
        manifest_path.write_text(json.dumps({"a.txt": _file_hash(self.raw / "a.txt")}))
        old_manifest = self.manifest()
        self.write("a.txt", "new")
        replace = Path.replace

        def fail_publication(temp, destination):
            if destination.name == "knowledge.active":
                raise OSError("publication failed")
            return replace(temp, destination)

        def embed_while_reading_old(texts):
            self.assertEqual(self.contents(), {"old"})
            return [[1.0, 0.0] for _ in texts]

        with patch.object(LocalEmbedder, "embed_texts", side_effect=embed_while_reading_old):
            with patch.object(Path, "replace", fail_publication):
                with self.assertRaisesRegex(OSError, "publication failed"):
                    self.build(incremental=True)
            self.assertEqual(self.contents(), {"old"})
            self.assertEqual(self.manifest(), old_manifest)
            self.build(incremental=True)
        self.assertEqual(self.contents(), {"new"})
        self.assertEqual(self.manifest()["a.txt"], _file_hash(self.raw / "a.txt"))


class BuildQualityReportTest(unittest.TestCase):
    def test_pdf_quality_report_emits_build_summary(self):
        messages = []

        _emit_pdf_quality_report(
            messages.append,
            {
                "pdf_reports": [
                    {
                        "source": "doc.pdf",
                        "total_pages": 3,
                        "indexed_pages": 2,
                        "ocr_pages": 1,
                        "skipped_pages": 1,
                        "skip_reasons": {"ocr_unavailable": 1},
                        "quality_scores": [0.9, 0.8],
                        "table_blocks": 2,
                        "skipped_table_blocks": 1,
                        "table_skip_reasons": {"suspicious_glyphs": 1},
                    }
                ]
            },
        )

        self.assertIn("\n[OCR 构建质量报告]", messages)
        self.assertIn("  总页数: 3", messages)
        self.assertIn("  入库文本页数: 2", messages)
        self.assertIn("  OCR 页数: 1", messages)
        self.assertIn("  跳过原因: ocr_unavailable: 1", messages)
        self.assertIn("  平均文本质量: 0.850", messages)
        self.assertIn("  表格块数: 2", messages)
        self.assertIn("  跳过表格块数: 1", messages)
        self.assertIn("  表格跳过原因: suspicious_glyphs: 1", messages)

    def test_pdf_quality_report_is_silent_without_pdf_pages(self):
        messages = []

        _emit_pdf_quality_report(messages.append, {"pdf_reports": []})

        self.assertEqual(messages, [])


if __name__ == "__main__":
    unittest.main()
