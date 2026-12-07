"""
向量化封装
使用 Provider 抽象层进行文本向量化
"""
import logging
import hashlib
from pathlib import Path
from urllib.parse import urlsplit

from providers import create_embedding_provider
from config import (
    EMBEDDING_PROVIDER,
    EMBEDDING_FALLBACK_PROVIDER,
    GEMINI_API_KEY,
    OPENAI_API_KEY,
    EMBEDDING_REVISION,
    GEMINI_EMBEDDING_MODEL,
    LOCAL_EMBEDDING_CACHE,
    LOCAL_EMBEDDING_MODEL,
    OPENAI_BASE_URL,
    OPENAI_EMBEDDING_MODEL,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

def embedding_identity(provider_name, model, base_url="", cache_dir=LOCAL_EMBEDDING_CACHE):
    endpoint = ""
    if provider_name == "openai":
        url = urlsplit(str(base_url))
        endpoint = hashlib.sha256(
            f"{url.scheme}://{url.hostname}:{url.port}{url.path.rstrip('/')}".encode()
        ).hexdigest()
    revision = EMBEDDING_REVISION
    if provider_name == "local" and not revision:
        from fastembed import TextEmbedding

        spec = next((item for item in TextEmbedding.list_supported_models()
                     if item["model"].lower() == model.lower()), {})
        repository = (spec.get("sources") or {}).get("hf")
        if repository:
            ref = Path(cache_dir, "models--" + repository.replace("/", "--"), "refs", "main")
            if ref.is_file():
                revision = ref.read_text(encoding="utf-8").strip()
    return {
        "provider": provider_name, "model": model, "endpoint": endpoint,
        "revision": revision, "preprocessing": "retrieval_document/retrieval_query-v1",
    }


def configured_identity():
    provider = EMBEDDING_PROVIDER.strip().lower()
    model = {
        "openai": OPENAI_EMBEDDING_MODEL, "gemini": GEMINI_EMBEDDING_MODEL,
        "local": LOCAL_EMBEDDING_MODEL,
    }.get(provider, "")
    return embedding_identity(provider, model, OPENAI_BASE_URL)


class Embedder:
    """文本向量化器"""

    def __init__(
        self,
        provider_name: str = None,
        fallback_provider_name: str = None,
    ):
        """
        初始化向量化器
        
        Args:
            provider_name: Provider 名称，默认使用配置中的 EMBEDDING_PROVIDER
            fallback_provider_name: 降级 Provider 名称
        """
        self.provider_name = (provider_name or EMBEDDING_PROVIDER).strip().lower()
        self.fallback_provider_name = (
            (fallback_provider_name or EMBEDDING_FALLBACK_PROVIDER or "")
            .strip()
            .lower()
        )

        if self.fallback_provider_name == self.provider_name:
            self.fallback_provider_name = ""

        self.provider = create_embedding_provider(self.provider_name)
        self.allow_space_switch = True

    def lock_space(self):
        self.allow_space_switch = False

    @property
    def identity(self):
        return embedding_identity(
            self.provider_name, getattr(self.provider, "embedding_model_name", ""),
            getattr(self.provider, "base_url", OPENAI_BASE_URL),
            getattr(self.provider, "cache_dir", LOCAL_EMBEDDING_CACHE),
        )

    def _has_valid_key(self, provider_name: str) -> bool:
        """检查 Provider 是否配置了可用 Key（仅做基础校验）。"""
        if provider_name == "gemini":
            return bool(GEMINI_API_KEY and not GEMINI_API_KEY.startswith("YOUR_"))
        if provider_name == "openai":
            return bool(OPENAI_API_KEY and not OPENAI_API_KEY.startswith("YOUR_"))
        return True

    def _is_quota_or_rate_error(self, error: Exception) -> bool:
        """识别配额/限流类错误。"""
        message = str(error).lower()
        signals = [
            "resource_exhausted",
            "exceeded your current quota",
            "insufficient_quota",
            "rate limit",
            "429",
            "quota",
        ]
        return any(signal in message for signal in signals)

    def _switch_to_fallback(self) -> bool:
        """切换到 fallback provider；保留 fallback 名称用于状态查询。"""
        if not self.fallback_provider_name:
            return False

        if self.provider_name == self.fallback_provider_name:
            # 已经在 fallback 上，没有再可切换的目标
            return False

        if not self._has_valid_key(self.fallback_provider_name):
            return False

        previous = self.provider_name
        self.provider = create_embedding_provider(self.fallback_provider_name)
        self.provider_name = self.fallback_provider_name
        logger.warning(
            "Embedding provider=%s 不可用，已自动切换到 %s。"
            "下一次失败将直接抛出，请检查 fallback 的配额或 Key。",
            previous,
            self.provider_name,
        )
        return True

    def _embed_with_failover(self, texts: list[str], task_type: str) -> list[list[float]]:
        """执行向量化并在配额错误时尝试降级。"""
        try:
            return self.provider.embed(texts, task_type=task_type)
        except Exception as e:
            if self.allow_space_switch and self._is_quota_or_rate_error(e) and self._switch_to_fallback():
                return self.provider.embed(texts, task_type=task_type)

            hint_lines = [f"向量化失败（provider={self.provider_name}）: {e}"]
            if self._is_quota_or_rate_error(e):
                hint_lines.append("检测到配额或限流错误。")
                hint_lines.append(
                    "可选方案: 设置 EMBEDDING_PROVIDER=openai，或配置 EMBEDDING_FALLBACK_PROVIDER=openai 并提供 OPENAI_API_KEY。"
                )
            raise RuntimeError("\n".join(hint_lines)) from e

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        批量文本向量化
        
        Args:
            texts: 文本列表
        
        Returns:
            list[list[float]]: 向量列表
        """
        return self._embed_with_failover(texts, task_type="retrieval_document")

    def embed_query(self, query: str) -> list[float]:
        """
        单条查询向量化
        """
        result = self._embed_with_failover([query], task_type="retrieval_query")
        return result[0]
