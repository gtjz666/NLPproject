"""
Provider 工厂函数
根据配置创建对应的 Provider 实例
"""
from importlib import import_module

from providers.base import BaseLLMProvider


_PROVIDER_IMPORTS = {
    "gemini": ("providers.gemini", "GeminiProvider"),
    "anthropic": ("providers.anthropic", "AnthropicProvider"),
    "openai": ("providers.openai_compat", "OpenAIProvider"),
}


def _load_provider_class(name: str):
    if name not in _PROVIDER_IMPORTS:
        raise ValueError(f"未知的 Provider: {name}，可选: {list(_PROVIDER_IMPORTS.keys())}")

    module_name, class_name = _PROVIDER_IMPORTS[name]
    module = import_module(module_name)
    return getattr(module, class_name)


def create_provider(name: str, **kwargs) -> BaseLLMProvider:
    """
    创建对话模型 Provider
    
    Args:
        name: 提供商名称 (gemini / anthropic / openai)
        **kwargs: 传递给 Provider 的额外参数
    
    Returns:
        BaseLLMProvider 实例
    """
    provider_class = _load_provider_class(name)
    return provider_class(**kwargs)


def create_embedding_provider(name: str, **kwargs) -> BaseLLMProvider:
    """
    创建 Embedding Provider
    
    Args:
        name: 提供商名称 (gemini / openai)
        **kwargs: 传递给 Provider 的额外参数
    
    Returns:
        BaseLLMProvider 实例（仅使用 embed 方法）
    """
    if name == "local":
        from providers.local_embedding import LocalEmbeddingProvider

        return LocalEmbeddingProvider(**kwargs)
    if name == "anthropic":
        raise ValueError("Anthropic 不支持 Embedding，请使用 gemini 或 openai")
    
    return create_provider(name, **kwargs)
