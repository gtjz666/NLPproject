"""
检索重排模块
基于 LLM 对初筛候选 chunk 进行二次排序
"""

import json
import re
from abc import ABC, abstractmethod


class BaseReranker(ABC):
    """重排器抽象接口。"""

    @abstractmethod
    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[int]:
        """
        对候选结果进行重排，返回候选索引列表（按优先级降序）。

        Args:
            query: 用户问题
            candidates: 候选文档列表
            top_k: 需要保留的最终结果数

        Returns:
            list[int]: 重排后的索引列表
        """
        raise NotImplementedError


class NoopReranker(BaseReranker):
    """空实现：保持向量检索原始顺序。"""

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[int]:
        del query
        return list(range(min(top_k, len(candidates))))


class LocalCrossEncoderReranker(BaseReranker):
    """CPU reranking from predownloaded FastEmbed weights."""

    def __init__(self, model_name, cache_dir):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.model = None

    def rerank(self, query, candidates, top_k):
        if not candidates or top_k <= 0:
            return []
        if self.model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self.model = TextCrossEncoder(
                self.model_name, cache_dir=self.cache_dir, threads=4,
                providers=["CPUExecutionProvider"], local_files_only=True,
            )
        passages = [self._passage(query, item) for item in candidates]
        scores = list(self.model.rerank(query, passages))
        if len(scores) != len(candidates):
            raise ValueError("本地重排返回的分数数量与候选数量不一致")
        return sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]

    @staticmethod
    def _passage(query, item):
        from retrieval.hybrid import tokens

        text = item["content"]
        query_tokens = set(tokens(query))
        size = 220
        windows = [text[start:start + size] for start in range(0, max(1, len(text) - size + 1), 110)]
        if len(text) > size:
            windows.append(text[-size:])
        selection = max(windows, key=lambda window: len(query_tokens.intersection(tokens(window))))
        return f"{item.get('source', '')}\n{selection}"


class LLMReranker(BaseReranker):
    """使用当前主对话模型进行轻量重排。"""

    def __init__(self, provider, temperature: float = 0.0, max_tokens: int = 256):
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[int]:
        if not candidates or top_k <= 0:
            return []

        prompt = self._build_prompt(query=query, candidates=candidates, top_k=top_k)
        messages = [
            {
                "role": "system",
                "content": "你是检索重排器。请仅输出 JSON，不要输出其他解释。",
            },
            {"role": "user", "content": prompt},
        ]

        response = self.provider.chat(
            messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        parsed = self._parse_indices(response, total_candidates=len(candidates))
        if not parsed:
            return list(range(min(top_k, len(candidates))))

        unique: list[int] = []
        for idx in parsed:
            if 0 <= idx < len(candidates) and idx not in unique:
                unique.append(idx)
            if len(unique) >= top_k:
                break

        # 防御性补齐：避免模型返回数量不足导致结果丢失。
        for idx in range(len(candidates)):
            if idx not in unique:
                unique.append(idx)
            if len(unique) >= top_k:
                break

        return unique

    def _build_prompt(self, query: str, candidates: list[dict], top_k: int) -> str:
        lines = [
            "任务：根据用户问题对候选资料进行相关性重排。",
            "输出要求：仅返回 JSON，格式为 {\"indices\": [i1, i2, ...]}。",
            "规则：indices 必须是 0-based 索引，按相关性从高到低排列。",
            f"仅返回前 {top_k} 个索引。",
            "",
            f"用户问题：{query}",
            "",
            "候选资料：",
        ]

        for i, item in enumerate(candidates):
            source = item.get("source", "unknown")
            score = item.get("score", 0.0)
            content = self._truncate_text(item.get("content", ""), max_len=500)
            lines.append(
                f"[{i}] source={source} | vector_score={score:.4f}\n{content}"
            )

        return "\n".join(lines)

    def _parse_indices(self, raw_text: str, total_candidates: int) -> list[int]:
        raw_text = (raw_text or "").strip()
        if not raw_text:
            return []

        payload = self._try_parse_json(raw_text)
        if payload is None:
            match = re.search(r"\{[\s\S]*\}", raw_text)
            if match:
                payload = self._try_parse_json(match.group(0))

        if isinstance(payload, dict):
            indices = payload.get("indices")
            if isinstance(indices, list):
                return self._normalize_indices(indices, total_candidates)

        # 容错：允许模型返回纯数字串。
        fallback = [int(x) for x in re.findall(r"\d+", raw_text)]
        return self._normalize_indices(fallback, total_candidates)

    def _try_parse_json(self, text: str):
        try:
            return json.loads(text)
        except Exception:
            return None

    def _normalize_indices(self, values: list, total_candidates: int) -> list[int]:
        normalized: list[int] = []
        for v in values:
            try:
                idx = int(v)
            except Exception:
                continue
            if 0 <= idx < total_candidates:
                normalized.append(idx)
        return normalized

    def _truncate_text(self, text: str, max_len: int = 500) -> str:
        text = (text or "").strip()
        if len(text) <= max_len:
            return text
        return text[:max_len] + "..."
