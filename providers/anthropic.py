"""
Anthropic Provider 实现
"""
import os

from providers.base import BaseLLMProvider, assert_image_role_allowed, content_parts
from config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude 模型提供商"""

    def __init__(self, api_key: str = None, model: str = None):
        """
        初始化 Anthropic Provider
        
        Args:
            api_key: API Key
            model: 模型名称
        """
        self.api_key = api_key or ANTHROPIC_API_KEY
        self.model_name = model or ANTHROPIC_MODEL
        
        # 初始化客户端
        import anthropic
        self.client = anthropic.Anthropic(api_key=self.api_key)

    def _to_anthropic_content(self, content):
        if not isinstance(content, list):
            return content

        converted = []
        for part in content_parts(content):
            if part.get("type") == "image":
                converted.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": part["mime_type"],
                            "data": part["data_base64"],
                        },
                    }
                )
            else:
                text = part.get("text", "")
                if text:
                    converted.append({"type": "text", "text": text})
        return converted or ""

    def chat(self, messages: list[dict], **kwargs) -> str:
        """
        发送对话请求
        
        将统一格式的消息转换为 Anthropic 格式：
        - system 消息 → system 参数
        - user/assistant 消息 → messages 参数
        """
        # 提取 system 消息
        system_content = None
        anthropic_messages = []
        
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            assert_image_role_allowed(role, content)
            
            if role == "system":
                system_content = content
            else:
                # Anthropic 使用 user/assistant 角色
                anthropic_messages.append({
                    "role": role,
                    "content": self._to_anthropic_content(content),
                })
        
        # 调用 API
        response = self.client.messages.create(
            model=self.model_name,
            system=system_content,
            messages=anthropic_messages,
            max_tokens=kwargs.get("max_tokens", 4096),
            **{k: v for k, v in kwargs.items() if k != "max_tokens"}
        )
        
        return response.content[0].text

    def embed(self, texts: list[str], **kwargs) -> list[list[float]]:
        """
        Anthropic 不支持 Embedding
        """
        raise NotImplementedError(
            "Anthropic 不支持 Embedding API。"
            "请在 config.py 中设置 EMBEDDING_PROVIDER='gemini' 或 'openai'"
        )
