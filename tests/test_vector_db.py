import unittest

from retrieval.vector_db import VectorCollection, _safe_metadata_subset


class FakeStoringCollection:
    def __init__(self, count_value=0, sample_dim=None):
        self.count_value = count_value
        self.sample_dim = sample_dim
        self.upserted = None

    def count(self):
        return self.count_value

    def get(self, limit, include):
        del limit, include
        if self.sample_dim is None:
            return {"embeddings": []}
        return {"embeddings": [[0.0] * self.sample_dim]}

    def upsert(self, **kwargs):
        self.upserted = kwargs


def _make_vector_db(tmp_path, collection):
    db = VectorCollection.__new__(VectorCollection)
    db.persist_dir = str(tmp_path)
    db.collection_name = "knowledge"
    db.collection = collection
    return db


class SafeMetadataSubsetTest(unittest.TestCase):
    def test_drops_default_placeholders(self):
        meta = {
            "source": "doc.pdf",
            "course_id": "default",
            "unit": "default",
            "chapter": "ch01",
            "page_no": 3,
            "secret": "drop-me",
        }

        result = _safe_metadata_subset(meta, score=0.5)

        self.assertEqual(result["source"], "doc.pdf")
        self.assertEqual(result["chapter"], "ch01")
        self.assertEqual(result["page_no"], 3)
        self.assertNotIn("course_id", result)
        self.assertNotIn("unit", result)
        self.assertNotIn("secret", result)
        self.assertEqual(result["score"], 0.5)

    def test_drops_none_values_silently(self):
        result = _safe_metadata_subset(
            {"source": "doc.pdf", "page_no": None}, score=0.0
        )
        self.assertNotIn("page_no", result)


class VectorDBDimensionTest(unittest.TestCase):
    def setUp(self):
        # Each test gets its own temp directory via addCleanup
        from pathlib import Path
        from tempfile import TemporaryDirectory

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_path = Path(tmp.name)

    def test_first_write_records_dim_in_sidecar_file(self):
        collection = FakeStoringCollection()
        db = _make_vector_db(self.tmp_path, collection)

        db.add(
            ids=["a"],
            documents=["hello"],
            embeddings=[[0.1, 0.2, 0.3]],
            metadatas=[{"source": "doc"}],
        )

        self.assertEqual(db.get_expected_dim(), 3)
        self.assertIsNotNone(collection.upserted)

    def test_second_write_with_mismatched_dim_raises(self):
        collection = FakeStoringCollection()
        db = _make_vector_db(self.tmp_path, collection)
        db.add(
            ids=["a"],
            documents=["hello"],
            embeddings=[[0.1, 0.2, 0.3]],
            metadatas=[{"source": "doc"}],
        )

        with self.assertRaises(ValueError) as ctx:
            db.add(
                ids=["b"],
                documents=["world"],
                embeddings=[[0.1, 0.2]],
                metadatas=[{"source": "doc"}],
            )

        self.assertIn("embedding 维度不一致", str(ctx.exception))

    def test_query_dimension_must_match(self):
        collection = FakeStoringCollection()
        db = _make_vector_db(self.tmp_path, collection)
        db._save_expected_dim_to_file(4)

        with self.assertRaises(ValueError):
            db.query([0.1, 0.2, 0.3], top_k=1)

    def test_inferred_dim_when_sidecar_missing_but_collection_has_data(self):
        collection = FakeStoringCollection(count_value=1, sample_dim=5)
        db = _make_vector_db(self.tmp_path, collection)

        self.assertEqual(db.get_expected_dim(), 5)
        # Side-effect: writing it down for next time
        self.assertEqual(db._load_expected_dim_from_file(), 5)


if __name__ == "__main__":
    unittest.main()
