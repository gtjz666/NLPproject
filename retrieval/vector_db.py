"""
向量数据库封装
使用 ChromaDB 进行向量存储和检索
"""

import os
import hashlib
import json
import logging
import uuid
from contextlib import contextmanager
from pathlib import Path

import chromadb
from filelock import FileLock

from atomic_file import atomic_writer
from config import CHROMA_PATH


SAFE_METADATA_KEYS = {
    "source",
    "page_no",
    "content_type",
    "chunk_index",
    "table_index",
    "extraction_method",
    "course_id",
    "unit",
    "chapter",
    "knowledge_point",
    "doc_type",
    "figure_index",
    "image_path",
}


# 历史构建可能写入了 "default" 这种占位字符串作为 course_id/unit。
# 读路径在这里统一过滤掉，避免把占位值当真，污染下游过滤逻辑。
_PLACEHOLDER_METADATA_VALUES: dict[str, set[str]] = {
    "course_id": {"default"},
    "unit": {"default"},
}


def _safe_metadata_subset(metadata: dict, score: float) -> dict:
    safe = {}
    for key in SAFE_METADATA_KEYS:
        value = metadata.get(key)
        if value is None:
            continue
        if isinstance(value, str) and value in _PLACEHOLDER_METADATA_VALUES.get(key, set()):
            continue
        safe[key] = value
    safe["score"] = score
    return safe


class VectorCollection:
    """One concrete Chroma collection with its own dimension metadata."""

    def __init__(self, persist_dir, collection):
        self.persist_dir = persist_dir
        self.collection = collection
        self.collection_name = collection.name

    def _dim_file_path(self) -> str:
        """embedding 维度侧边文件路径。"""
        return os.path.join(
            self.persist_dir,
            f"{self.collection_name}.embedding_dim.json",
        )

    def _load_expected_dim_from_file(self) -> int | None:
        """从侧边文件加载 embedding 维度。"""
        path = self._dim_file_path()
        if not os.path.exists(path):
            return None

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            value = data.get("embedding_dim")
            if value is None:
                return None
            return int(value)
        except Exception:
            return None

    def _save_expected_dim_to_file(self, dim: int):
        """把 embedding 维度写入侧边文件。"""
        path = self._dim_file_path()
        payload = {"embedding_dim": int(dim)}
        with atomic_writer(path, encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _set_collection_expected_dim(self, dim: int):
        """记录集合的 embedding 维度。

        chroma collection metadata 创建后修改受版本限制，这里统一持久化到侧
        边文件，配合首次写入时的自动推断保证后续维度校验。
        """
        self._save_expected_dim_to_file(dim)

    def get_expected_dim(self) -> int | None:
        """
        获取集合期望维度。

        - 若侧边文件已记录 embedding_dim，直接返回
        - 若侧边文件缺失但集合已有数据，自动推断并写回侧边文件
        - 若集合为空，返回 None
        """
        expected_dim = self._load_expected_dim_from_file()
        if expected_dim is not None:
            return expected_dim

        inferred_dim = self._infer_dim_from_collection()
        if inferred_dim is not None:
            self._set_collection_expected_dim(inferred_dim)
        return inferred_dim

    def _infer_dim_from_collection(self) -> int | None:
        """当 metadata 尚未记录时，从现有数据推断维度。"""
        if self.collection.count() == 0:
            return None

        sample = self.collection.get(limit=1, include=["embeddings"])
        sample_embeddings = sample.get("embeddings")
        if sample_embeddings is None or len(sample_embeddings) == 0:
            return None

        first = sample_embeddings[0]
        if first is None:
            return None
        return len(first)

    def _ensure_expected_dim(self, actual_dim: int):
        """
        校验并维护集合维度约束：
        - 首次写入时记录维度
        - 后续写入/查询时必须一致
        """
        expected_dim = self.get_expected_dim()
        if expected_dim is None:
            self._set_collection_expected_dim(actual_dim)
            return

        if int(actual_dim) != int(expected_dim):
            raise ValueError(
                "embedding 维度不一致："
                f"当前向量维度={actual_dim}，集合期望维度={expected_dim}。"
                "请确认 EMBEDDING_PROVIDER/EMBEDDING_FALLBACK_PROVIDER 是否混用不同维度，"
                "必要时使用 --clear 全量重建。"
            )

    def add(
        self,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict] = None,
    ):
        """
        添加文档到向量数据库

        Args:
            ids: 文档 ID 列表
            documents: 文档内容列表
            embeddings: 向量列表
            metadatas: 元数据列表（可选）
        """
        if not embeddings:
            return

        dims = {len(vec) for vec in embeddings if vec is not None}
        if len(dims) != 1:
            raise ValueError(
                f"当前批次存在多个 embedding 维度: {sorted(dims)}，请检查 embedding provider 或 fallback 配置"
            )

        batch_dim = dims.pop()
        self._ensure_expected_dim(batch_dim)

        self.collection.upsert(
            ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas
        )

    def query(self, query_embedding: list[float], top_k: int = 5) -> list[dict]:
        """
        检索相似文档

        Args:
            query_embedding: 查询向量
            top_k: 返回结果数量

        Returns:
            list[dict]: [{"content": str, "source": str, "score": float, "metadata": dict}, ...]
        """
        self._ensure_expected_dim(len(query_embedding))

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        formatted = []
        for i in range(len(ids)):
            meta = metas[i] or {}
            dist = dists[i] if i < len(dists) else 1.0
            score = max(0.0, min(1.0, 1 - float(dist)))
            safe_metadata = _safe_metadata_subset(meta, score)
            source = safe_metadata.get("source", "unknown")
            formatted.append(
                {
                    "id": ids[i],
                    "content": docs[i] if i < len(docs) else "",
                    "source": source,
                    "score": score,
                    "metadata": safe_metadata,
                }
            )
        return formatted

    def count(self) -> int:
        """
        获取集合中的文档数量

        Returns:
            int: 文档数量
        """
        return self.collection.count()

    def iter_documents(self, batch_size=500):
        for offset in range(0, self.count(), batch_size):
            batch = self.collection.get(limit=batch_size, offset=offset, include=["documents", "metadatas"])
            for chunk_id, content, meta in zip(batch["ids"], batch["documents"], batch["metadatas"]):
                metadata = _safe_metadata_subset(meta or {}, 0.0)
                yield {"id": chunk_id, "content": content, "source": metadata.get("source", "unknown"),
                       "score": 0.0, "metadata": metadata}

    def delete_by_source(self, source: str):
        """
        按来源删除所有相关 chunk

        Args:
            source: 文件来源路径
        """
        self.collection.delete(where={"source": source})

    def copy_retained_to(self, target, replaced_sources, batch_size):
        """Copy existing embeddings locally, skipping replaced or removed sources."""
        for offset in range(0, self.count(), batch_size):
            page = self.collection.get(
                limit=batch_size, offset=offset, include=["documents", "metadatas", "embeddings"]
            )
            keep = [
                i for i, meta in enumerate(page["metadatas"])
                if (meta or {}).get("source") not in replaced_sources
            ]
            if keep:
                target.add(
                    ids=[page["ids"][i] for i in keep],
                    documents=[page["documents"][i] for i in keep],
                    embeddings=[list(page["embeddings"][i]) for i in keep],
                    metadatas=[page["metadatas"][i] for i in keep],
                )


def _index_configuration():
    # A small collection must have a disk checkpoint before its reader is evicted.
    return {"hnsw": {"space": "cosine", "sync_threshold": 1}}


def resolve_index_path(path):
    requested = Path(path).expanduser().resolve()
    if os.name != "nt" or str(requested).isascii():
        return requested
    # Chroma 1.5.9 on Windows can publish metadata but omit HNSW binaries on Unicode paths.
    base = os.getenv("LOCALAPPDATA")
    if not base or not str(Path(base).resolve()).isascii():
        raise ValueError("请将 CHROMA_PATH 设置为仅含 ASCII 字符的本地目录。")
    namespace = hashlib.sha256(os.path.normcase(str(requested)).encode("utf-8")).hexdigest()[:16]
    return Path(base).resolve() / "project4nlp" / "chroma" / namespace


class VectorDB:
    """Resolve the published collection for every reader, including existing agents."""

    def __init__(self, persist_dir: str = None):
        requested = Path(persist_dir or CHROMA_PATH).expanduser().resolve()
        self.persist_dir = resolve_index_path(requested)
        if requested != self.persist_dir and requested.exists() and not self.persist_dir.exists():
            logging.getLogger(__name__).info("旧索引保留在原目录，请从资料重新构建 Windows 兼容索引。")
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.build_lock = FileLock(str(self.persist_dir / "knowledge.build.lock"))
        self._publish_lock = FileLock(str(self.persist_dir / "knowledge.publish.lock"))
        self._pointer = self.persist_dir / "knowledge.active"
        self._cached = None
        self._keyword_cache = None

    def _active(self):
        name = self._pointer.read_text(encoding="utf-8") if self._pointer.exists() else "knowledge"
        if self._cached is None or self._cached.collection_name != name:
            if name == "knowledge":
                collection = self.client.get_or_create_collection(
                    name=name, configuration=_index_configuration()
                )
            else:
                collection = self.client.get_collection(name=name)
            self._cached = VectorCollection(self.persist_dir, collection)
        return self._cached

    def _check_embedding(self, collection, identity):
        if identity is None:
            return
        expected = self._read_manifest(collection.collection_name).get("embedding")
        if expected is not None and expected != identity:
            raise ValueError("Embedding 模型或预处理与当前索引不一致，请重建知识库。")
        return expected is not None

    def query(self, query_embedding, top_k=5, *, embedding_identity=None):
        with self._publish_lock:
            active = self._active()
            self._check_embedding(active, embedding_identity)
            return active.query(query_embedding, top_k)

    def retrieve(self, query_text, query_embedding, top_k, *, embedding_identity=None, hybrid=True):
        from retrieval.hybrid import BM25Index, fuse_rankings

        with self._publish_lock:
            active = self._active()
            identity_verified = self._check_embedding(active, embedding_identity)
            dense = active.query(query_embedding, top_k)
            if not hybrid:
                return dense, identity_verified
            # Published generations have unique names. Explicit mutations invalidate the cache too.
            if self._keyword_cache is None or self._keyword_cache[0] != active.collection_name:
                self._keyword_cache = (active.collection_name, BM25Index(active.iter_documents()))
            lexical = self._keyword_cache[1].query(query_text, top_k)
            return fuse_rankings(dense, lexical, top_k), identity_verified

    def count(self):
        with self._publish_lock:
            return self._active().count()

    def get_expected_dim(self):
        with self._publish_lock:
            return self._active().get_expected_dim()

    def add(self, ids, documents, embeddings, metadatas=None):
        with self.build_lock, self._publish_lock:
            self._active().add(ids, documents, embeddings, metadatas)
            self._keyword_cache = None

    def delete_by_source(self, source):
        with self.build_lock, self._publish_lock:
            self._active().delete_by_source(source)
            self._keyword_cache = None

    def clear(self):
        with self.build_lock, self.stage({}, retain=False, replaced_sources=set(), batch_size=1):
            pass

    def _manifest_path(self, name):
        return self.persist_dir / f"{name}.manifest.json"

    def published_manifests(self):
        """Called under build_lock. None denotes the original unversioned collection."""
        name = self._active().collection_name
        if name == "knowledge":
            return None
        return self._read_manifest(name)["roots"]

    def _read_manifest(self, name):
        if name == "knowledge":
            return {}
        payload = json.loads(self._manifest_path(name).read_text(encoding="utf-8"))
        return payload if payload.get("schema") == 2 else {"roots": payload}

    def published_settings(self):
        return self._read_manifest(self._active().collection_name)

    def migrate_checkpoint_policy(self, manifests, batch_size):
        """Called under build_lock when an incremental build has no changed sources."""
        old = self._active()
        hnsw = old.collection.configuration.get("hnsw") or {}
        if hnsw.get("sync_threshold") == 1:
            return False

        count = old.count()
        settings = self._read_manifest(old.collection_name)
        with self.stage(manifests, retain=True, replaced_sources=set(), batch_size=batch_size,
                        recipes=settings.get("recipes"), embedding=settings.get("embedding")) as new:
            if new.count() != count:
                raise RuntimeError("旧索引复制不完整，已保留当前索引")
        return True

    def _discard(self, version):
        try:
            self.client.delete_collection(version.collection_name)
            Path(version._dim_file_path()).unlink(missing_ok=True)
            self._manifest_path(version.collection_name).unlink(missing_ok=True)
        except Exception:
            logging.getLogger(__name__).warning(
                "清理索引版本失败: %s", version.collection_name, exc_info=True
            )

    @contextmanager
    def stage(self, manifest, *, retain, replaced_sources, batch_size, recipes=None, embedding=None):
        """Caller holds build_lock. Publishing the pointer commits data and manifest together."""
        old = self._active()
        name = f"knowledge_{uuid.uuid4().hex}"
        collection = self.client.create_collection(
            name=name, configuration=_index_configuration()
        )
        new = VectorCollection(self.persist_dir, collection)
        try:
            if retain:
                old.copy_retained_to(new, replaced_sources, batch_size)
            yield new
            with atomic_writer(self._manifest_path(name), encoding="utf-8") as stream:
                json.dump({"schema": 2, "roots": manifest, "recipes": recipes or {},
                           "embedding": embedding}, stream, ensure_ascii=False)
            with self._publish_lock:
                with atomic_writer(self._pointer, encoding="utf-8") as stream:
                    stream.write(name)
                self._cached = new
                self._keyword_cache = None
        except Exception:
            self._discard(new)
            raise
        self._discard(old)
