"""
模型提供商抽象基类
定义统一接口，所有提供商实现此接口
"""
from abc import ABC, abstractmethod


def content_parts(content) -> list[dict]:
    """Normalize text or multimodal content into internal parts."""
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": str(content)}]


def has_image_parts(content) -> bool:
    return any(part.get("type") == "image" for part in content_parts(content))


def assert_image_role_allowed(role: str, content) -> None:
    """
    Image parts are only meaningful on user messages. Refuse to forward image
    parts attached to system/assistant messages so we don't accidentally feed
    invalid payloads to providers (OpenAI rejects them outright; others either
    drop them silently or hallucinate from them).
    """
    if role == "user":
        return
    if not has_image_parts(content):
        return
    raise ValueError(
        f"role={role!r} 不允许包含图片内容；image part 只能出现在 user 消息中"
    )


class BaseLLMProvider(ABC):
    """所有模型提供商的统一接口"""

    @abstractmethod
    def chat(self, messages: list[dict], **kwargs) -> str:
        """
        发送对话，返回文本响应
        
        Args:
            messages: 统一格式的消息列表
                [
                    {"role": "system", "content": "..."},
                    {"role": "user", "content": "..."},
                    {"role": "assistant", "content": "..."}
                ]
                多模态 user content 可使用 parts:
                [
                    {"type": "text", "text": "..."},
                    {"type": "image", "mime_type": "image/png", "data_base64": "..."}
                ]
            **kwargs: 额外参数（temperature, max_tokens 等）
        
        Returns:
            str: 模型生成的文本响应
        """
        raise NotImplementedError

    @abstractmethod
    def embed(self, texts: list[str], **kwargs) -> list[list[float]]:
        """
        批量文本向量化
        
        Args:
            texts: 待向量化的文本列表
            **kwargs: 额外参数（如 task_type 等，由具体 Provider 决定）
        
        Returns:
            list[list[float]]: 向量列表，顺序与输入一致
        """
        raise NotImplementedError
