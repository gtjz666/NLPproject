"""CPU Chinese embeddings, loaded only from the configured local cache."""

from pathlib import Path

from config import LOCAL_EMBEDDING_CACHE, LOCAL_EMBEDDING_MODEL
from providers.base import BaseLLMProvider


class LocalEmbeddingProvider(BaseLLMProvider):
    def __init__(self, model=None, cache_dir=None):
        self.model_name = model or LOCAL_EMBEDDING_MODEL
        self.embedding_model_name = self.model_name
        self.cache_dir = str(Path(cache_dir or LOCAL_EMBEDDING_CACHE).resolve())
        self._model = None

    def _load_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
                threads=4,
                providers=["CPUExecutionProvider"],
                local_files_only=True,
            )
        return self._model

    def chat(self, messages, **kwargs):
        raise NotImplementedError("本地向量模型仅用于检索，请配置独立的对话模型。")

    def embed(self, texts, **kwargs):
        if not texts:
            return []
        model = self._load_model()
        if kwargs.get("task_type") == "retrieval_query":
            vectors = model.query_embed(texts)
        else:
            vectors = model.passage_embed(texts)
        return [vector.tolist() for vector in vectors]
