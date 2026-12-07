"""
Google Gemini Provider 实现
"""
import base64
import os
import google.generativeai as genai

from providers.base import BaseLLMProvider, assert_image_role_allowed, content_parts
from config import GEMINI_API_KEY, GEMINI_MODEL, GEMINI_EMBEDDING_MODEL


class GeminiProvider(BaseLLMProvider):
    """Google Gemini 模型提供商"""

    def __init__(self, api_key: str = None, model: str = None, embedding_model: str = None):
        """
        初始化 Gemini Provider
        
        Args:
            api_key: API Key，默认使用 config 中的配置
            model: 对话模型名称
            embedding_model: Embedding 模型名称
        """
        self.api_key = api_key or GEMINI_API_KEY
        self.model_name = model or GEMINI_MODEL
        self.embedding_model_name = embedding_model or GEMINI_EMBEDDING_MODEL
        
        # 配置 API Key
        genai.configure(api_key=self.api_key)
        
        # 初始化模型
        self.model = genai.GenerativeModel(model_name=self.model_name)

    def _to_gemini_parts(self, content) -> list[dict]:
        parts = []
        for part in content_parts(content):
            if part.get("type") == "image":
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": part["mime_type"],
                            "data": base64.b64decode(part["data_base64"]),
                        }
                    }
                )
            else:
                parts.append({"text": part.get("text", "")})
        return parts

    def chat(self, messages: list[dict], **kwargs) -> str:
        """
        发送对话请求
        
        将统一格式的消息转换为 Gemini 格式：
        - system 消息 → system_instruction
        - user/assistant 消息 → contents
        """
        # 提取 system 消息
        system_instruction = None
        contents = []
        
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            assert_image_role_allowed(role, content)
            
            if role == "system":
                system_instruction = content
            elif role == "user":
                contents.append({"role": "user", "parts": self._to_gemini_parts(content)})
            elif role == "assistant":
                contents.append({"role": "model", "parts": self._to_gemini_parts(content)})
        
        # 如果有 system_instruction，需要重新创建 model
        if system_instruction:
            model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=system_instruction
            )
        else:
            model = self.model

        temperature = kwargs.pop("temperature", None)
        max_tokens = kwargs.pop("max_tokens", None)

        generation_config = None
        if temperature is not None or max_tokens is not None:
            try:
                config_kwargs = {}
                if temperature is not None:
                    config_kwargs["temperature"] = temperature
                if max_tokens is not None:
                    config_kwargs["max_output_tokens"] = max_tokens
                generation_config = genai.types.GenerationConfig(**config_kwargs)
            except Exception:
                generation_config = None

        # 调用 API
        try:
            if generation_config is not None:
                response = model.generate_content(
                    contents, generation_config=generation_config, **kwargs
                )
            else:
                response = model.generate_content(contents, **kwargs)
        except TypeError:
            # Fallback for older SDKs that do not accept generation_config
            response = model.generate_content(contents)

        return response.text

    def embed(self, texts: list[str], **kwargs) -> list[list[float]]:
        """
        批量文本向量化
        """
        task_type = kwargs.get("task_type", "retrieval_document")
        result = genai.embed_content(
            model=self.embedding_model_name,
            content=texts,
            task_type=task_type
        )
        # 单条返回 {"embedding": [f, f, ...]}，多条返回 {"embedding": [[f,...], [f,...], ...]}
        embedding = result["embedding"]
        if len(texts) == 1 and isinstance(embedding[0], (int, float)):
            return [embedding]
        return embedding
