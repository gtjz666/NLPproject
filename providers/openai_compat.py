"""
OpenAI 兼容 Provider 实现
支持 OpenAI API 及兼容服务（如 Azure OpenAI、本地模型等）
"""
import os
from openai import OpenAI

from providers.base import BaseLLMProvider, assert_image_role_allowed, content_parts
from config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_EMBEDDING_MODEL


class OpenAIProvider(BaseLLMProvider):
    """OpenAI 兼容模型提供商"""

    def __init__(self, api_key: str = None, base_url: str = None, 
                 model: str = None, embedding_model: str = None):
        """
        初始化 OpenAI Provider
        
        Args:
            api_key: API Key
            base_url: API 基础 URL（支持兼容服务）
            model: 对话模型名称
            embedding_model: Embedding 模型名称
        """
        self.api_key = api_key or OPENAI_API_KEY
        self.base_url = base_url or OPENAI_BASE_URL
        self.model_name = model or OPENAI_MODEL
        self.embedding_model_name = embedding_model or OPENAI_EMBEDDING_MODEL
        
        # 初始化客户端
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

    def _to_openai_content(self, content):
        if not isinstance(content, list):
            return content

        converted = []
        for part in content_parts(content):
            if part.get("type") == "image":
                converted.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                f"data:{part['mime_type']};base64,"
                                f"{part['data_base64']}"
                            )
                        },
                    }
                )
            else:
                converted.append({"type": "text", "text": part.get("text", "")})
        return converted

    def chat(self, messages: list[dict], **kwargs) -> str:
        """
        发送对话请求
        
        消息格式已经是 OpenAI 兼容格式，直接透传
        """
        for message in messages:
            assert_image_role_allowed(message.get("role", ""), message.get("content"))
        converted_messages = [
            {**message, "content": self._to_openai_content(message["content"])}
            for message in messages
        ]
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=converted_messages,
            **kwargs
        )
        return response.choices[0].message.content

    def chat_with_tools(self, messages: list[dict], tools: list[dict], *, allow_calls=True) -> dict:
        """Return a replayable assistant message from the native tool protocol."""
        client = self.client.with_options(timeout=30, max_retries=0)
        response = client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=tools,
            tool_choice="auto" if allow_calls else "none",
        )
        if not response.choices:
            raise ValueError("模型没有返回对话结果。")
        message = response.choices[0].message
        payload = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            payload["tool_calls"] = [
                {"id": call.id, "type": "function",
                 "function": {"name": call.function.name, "arguments": call.function.arguments}}
                for call in message.tool_calls
            ]
        reasoning = getattr(message, "reasoning_content", None)
        if reasoning is not None:
            payload["reasoning_content"] = reasoning
        return payload

    def embed(self, texts: list[str], **kwargs) -> list[list[float]]:
        """
        批量文本向量化
        """
        response = self.client.embeddings.create(
            model=self.embedding_model_name,
            input=texts
        )
        return [item.embedding for item in response.data]
