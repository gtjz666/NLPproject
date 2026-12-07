"""
配置文件 - 集中管理所有配置项
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

CHAT_PROVIDERS = {"gemini", "anthropic", "openai"}
EMBEDDING_PROVIDERS = {"gemini", "openai", "local"}


def _get_bool(name: str, default: bool) -> bool:
    """从环境变量读取布尔值。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(
    name: str,
    default: int,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """读取整数环境变量，非法/空白时回退到默认值，并按上下界截断。"""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = int(raw.strip())
        except ValueError:
            value = default
    if min_value is not None and value < min_value:
        value = min_value
    if max_value is not None and value > max_value:
        value = max_value
    return value


def _get_float(
    name: str,
    default: float,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """读取浮点环境变量，非法/空白时回退到默认值，并按上下界截断。"""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        value = default
    else:
        try:
            value = float(raw.strip())
        except ValueError:
            value = default
    if min_value is not None and value < min_value:
        value = min_value
    if max_value is not None and value > max_value:
        value = max_value
    return value


def _is_valid_api_key(value: str | None) -> bool:
    """检查 API Key 是否看起来像可用值。"""
    if not value:
        return False
    stripped = value.strip()
    return bool(stripped) and not stripped.startswith("YOUR_")


def _provider_key(provider_name: str) -> tuple[str, str]:
    """返回 provider 对应的配置项名称和值。"""
    if provider_name == "gemini":
        return "GEMINI_API_KEY", GEMINI_API_KEY
    if provider_name == "anthropic":
        return "ANTHROPIC_API_KEY", ANTHROPIC_API_KEY
    if provider_name == "openai":
        return "OPENAI_API_KEY", OPENAI_API_KEY
    return "", ""


def validate_runtime_config(require_embedding: bool = False) -> list[str]:
    """
    校验当前运行配置，返回可读错误列表。

    Args:
            require_embedding: 是否同时校验向量化配置。

    Returns:
            list[str]: 配置错误；为空表示通过。
    """
    errors: list[str] = []
    provider = (PROVIDER or "").strip().lower()
    embedding_provider = (EMBEDDING_PROVIDER or "").strip().lower()
    fallback_provider = (EMBEDDING_FALLBACK_PROVIDER or "").strip().lower()

    if provider not in CHAT_PROVIDERS:
        errors.append(
            f"PROVIDER={PROVIDER!r} 不合法，只支持: {', '.join(sorted(CHAT_PROVIDERS))}"
        )
    else:
        key_name, key_value = _provider_key(provider)
        if not _is_valid_api_key(key_value):
            errors.append(f"{key_name} 未配置或仍是占位值，当前 PROVIDER={provider}")
        if provider == "anthropic" and not ANTHROPIC_MODEL.strip():
            errors.append("请设置 ANTHROPIC_MODEL 为账户支持的型号。")
        elif provider == "anthropic" and ANTHROPIC_MODEL in {
            "claude-sonnet-4-20250514", "claude-sonnet-4",
        }:
            errors.append("当前 Anthropic 型号已退役，请设置 ANTHROPIC_MODEL 为账户支持的型号。")
    if RERANK_BACKEND not in {"llm", "local"}:
        errors.append("RERANK_BACKEND 只支持 llm 或 local。")

    if require_embedding:
        if embedding_provider == "anthropic":
            errors.append(
                "EMBEDDING_PROVIDER 不支持 anthropic，请使用 gemini 或 openai"
            )
        elif embedding_provider not in EMBEDDING_PROVIDERS:
            errors.append(
                "EMBEDDING_PROVIDER="
                f"{EMBEDDING_PROVIDER!r} 不合法，只支持: {', '.join(sorted(EMBEDDING_PROVIDERS))}"
            )
        elif embedding_provider != "local":
            key_name, key_value = _provider_key(embedding_provider)
            if not _is_valid_api_key(key_value):
                errors.append(
                    f"{key_name} 未配置或仍是占位值，当前 EMBEDDING_PROVIDER={embedding_provider}"
                )

        if fallback_provider:
            if fallback_provider == "anthropic":
                errors.append(
                    "EMBEDDING_FALLBACK_PROVIDER 不支持 anthropic，请使用 gemini 或 openai"
                )
            elif fallback_provider not in EMBEDDING_PROVIDERS:
                errors.append(
                    "EMBEDDING_FALLBACK_PROVIDER="
                    f"{EMBEDDING_FALLBACK_PROVIDER!r} 不合法，只支持空值、gemini 或 openai"
                )
            elif fallback_provider != "local":
                key_name, key_value = _provider_key(fallback_provider)
                if not _is_valid_api_key(key_value):
                    errors.append(
                        f"{key_name} 未配置或仍是占位值，当前 EMBEDDING_FALLBACK_PROVIDER={fallback_provider}"
                    )

    return errors


# ============================================================
# 模型提供商配置
# ============================================================

# 主对话模型提供商: gemini / anthropic / openai
PROVIDER = os.getenv("PROVIDER", "gemini")

# Embedding 模型提供商: gemini / openai (Anthropic 不支持)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "gemini")

LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
LOCAL_EMBEDDING_CACHE = os.getenv("LOCAL_EMBEDDING_CACHE", "./data/models")

# Embedding 失败时的降级提供商（留空表示不降级）
EMBEDDING_FALLBACK_PROVIDER = os.getenv("EMBEDDING_FALLBACK_PROVIDER", "")

# 向量化批大小（可按配额和稳定性调小）
EMBEDDING_BATCH_SIZE = _get_int("EMBEDDING_BATCH_SIZE", 50, min_value=1)

# ============================================================
# Google Gemini 配置
# ============================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-3.5-flash")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")

# ============================================================
# Anthropic 配置
# ============================================================

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "YOUR_ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "")

# ============================================================
# OpenAI 兼容配置
# ============================================================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# ============================================================
# 知识库配置
# ============================================================

CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma_db")
OCR_TESSDATA_PATH = os.getenv("OCR_TESSDATA_PATH", "")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 5  # 检索返回条数
EMBEDDING_REVISION = os.getenv("EMBEDDING_REVISION", "")
HYBRID_RETRIEVAL_ENABLED = _get_bool("HYBRID_RETRIEVAL_ENABLED", True)

# 低相关度策略（blindspot guard）
# 阈值参考：Gemini / OpenAI 等商用稠密向量在中文教材语境下的"无关基线"
# 通常落在 0.55–0.60，所以默认设到 0.70，让真正命中的资料才算高相关。
RELEVANCE_THRESHOLD = _get_float(
    "RELEVANCE_THRESHOLD",
    0.70,
    min_value=0.0,
    max_value=1.0,
)
LOW_CONFIDENCE_MODE = os.getenv("LOW_CONFIDENCE_MODE", "advisory").strip().lower()
if LOW_CONFIDENCE_MODE not in {"advisory", "strict"}:
    LOW_CONFIDENCE_MODE = "advisory"
LOW_CONFIDENCE_ALLOW_GENERAL = _get_bool("LOW_CONFIDENCE_ALLOW_GENERAL", True)

# 重排（rerank）
RERANK_ENABLED = _get_bool("RERANK_ENABLED", False)
RERANK_BACKEND = os.getenv("RERANK_BACKEND", "llm").strip().lower()
LOCAL_RERANK_MODEL = os.getenv("LOCAL_RERANK_MODEL", "BAAI/bge-reranker-v2-m3-int8")
LOCAL_RERANK_CACHE = os.getenv("LOCAL_RERANK_CACHE", LOCAL_EMBEDDING_CACHE)
RERANK_CANDIDATE_MULTIPLIER = _get_int(
    "RERANK_CANDIDATE_MULTIPLIER",
    3,
    min_value=1,
)
RERANK_MAX_CANDIDATES = _get_int("RERANK_MAX_CANDIDATES", 15, min_value=1)
RERANK_TEMPERATURE = _get_float(
    "RERANK_TEMPERATURE",
    0.0,
    min_value=0.0,
    max_value=2.0,
)
RERANK_MAX_TOKENS = _get_int("RERANK_MAX_TOKENS", 256, min_value=32)

# 连续对话：保留窗口内原文，滚动压缩更早的轮次。
MEMORY_ENABLED = _get_bool("MEMORY_ENABLED", True)
MEMORY_MAX_TURNS = _get_int(
    "MEMORY_MAX_TURNS",
    16,
    min_value=1,
)
MEMORY_SUMMARY_MAX_CHARS = _get_int(
    "MEMORY_SUMMARY_MAX_CHARS",
    1200,
    min_value=200,
)
MEMORY_SUMMARY_MAX_TOKENS = _get_int(
    "MEMORY_SUMMARY_MAX_TOKENS",
    400,
    min_value=64,
)

# 长期记忆文档
LONG_TERM_MEMORY_ENABLED = _get_bool("LONG_TERM_MEMORY_ENABLED", True)
LONG_TERM_MEMORY_PATH = os.getenv(
    "LONG_TERM_MEMORY_PATH",
    "data/memory/memory.md",
)
LONG_TERM_MEMORY_TEMPLATE_PATH = os.getenv(
    "LONG_TERM_MEMORY_TEMPLATE_PATH",
    "templates/memory.template.md",
)
LONG_TERM_MEMORY_DRAFT_MAX_TOKENS = _get_int(
    "LONG_TERM_MEMORY_DRAFT_MAX_TOKENS",
    400,
    min_value=64,
)

# ============================================================
# 图表入库（VLM 描述）配置
# ============================================================

# 是否在构建知识库时抽取 PDF 内嵌图片并生成 VLM 描述。
# 默认关闭：开启后每页有图就要调一次多模态 LLM，成本不可忽略。
# 在 Web UI 的"图表入库"开关里可以临时打开，CLI 也可以通过 --figures 触发。
FIGURE_EXTRACTION_ENABLED = _get_bool("FIGURE_EXTRACTION_ENABLED", False)

# 描述图表用的 provider，目前只支持 openai-compatible（mimo / 智谱 / OpenAI 等）。
# 单独配置而不复用 PROVIDER，避免把图表描述工作量摊在主对话 provider 上。
FIGURE_DESCRIBER_PROVIDER = (
    os.getenv("FIGURE_DESCRIBER_PROVIDER", "mimo").strip().lower()
)

# mimo / OpenAI 兼容端的描述模型与 endpoint。
MIMO_API_KEY = os.getenv("MIMO_API_KEY", "")
MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "")
MIMO_MODEL = os.getenv("MIMO_MODEL", "mimo-v2.5")

# 描述请求的生成参数。
FIGURE_DESCRIBER_MAX_TOKENS = _get_int(
    "FIGURE_DESCRIBER_MAX_TOKENS",
    32768,
    min_value=64,
)
FIGURE_DESCRIBER_TEMPERATURE = _get_float(
    "FIGURE_DESCRIBER_TEMPERATURE",
    0.2,
    min_value=0.0,
    max_value=1.5,
)

# 抽取阶段的过滤阈值。
# 像素阈值用来过滤页眉页脚 logo / 装饰边框这类小图。
FIGURE_MIN_PIXELS = _get_int("FIGURE_MIN_PIXELS", 100, min_value=1)
# 同一 PDF 内重复出现 ≥ 该阈值的图视为页眉页脚装饰，整书丢弃。
FIGURE_DUPLICATE_THRESHOLD = _get_int(
    "FIGURE_DUPLICATE_THRESHOLD",
    3,
    min_value=2,
)

# 矢量绘图页（电路、波形、框图）通常没有内嵌位图，需要渲染整页才能让 VLM
# 看到图。打开后，对每一页 get_images() 返回 0 但矢量绘图条数 ≥ 阈值的页，
# 渲染整页作为候选图。代价是每页一次 VLM 调用。
FIGURE_RENDER_PAGE_FALLBACK = _get_bool("FIGURE_RENDER_PAGE_FALLBACK", True)
FIGURE_RENDER_PAGE_ZOOM = _get_float(
    "FIGURE_RENDER_PAGE_ZOOM",
    1.5,
    min_value=1.0,
    max_value=4.0,
)
# 矢量绘图条数门槛：太低（< 30）会把所有正文页都渲染。教材正文页一般有
# 5-20 条线（标题底线、段落分隔），50 是一个比较稳的初始值。
FIGURE_RENDER_PAGE_DRAWING_THRESHOLD = _get_int(
    "FIGURE_RENDER_PAGE_DRAWING_THRESHOLD",
    50,
    min_value=1,
)

# 描述与缩略图本地存储路径。
FIGURE_CACHE_PATH = os.getenv("FIGURE_CACHE_PATH", "data/figures/cache.json")
FIGURE_IMAGE_DIR = os.getenv("FIGURE_IMAGE_DIR", "data/figures")

# ============================================================
# 路径配置
# ============================================================

RAW_DATA_DIR = "./data/raw"
SYSTEM_PROMPT_PATH = "./prompts/system_prompt.txt"
RAG_PROMPT_PATH = "./prompts/rag_prompt.txt"
