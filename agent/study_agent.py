"""
学习助手 Agent 核心
集成 RAG 检索与多模型对话
"""

import logging
import os
import re
from dataclasses import dataclass, field

from config import (
    PROVIDER,
    SYSTEM_PROMPT_PATH,
    TOP_K,
    RAG_PROMPT_PATH,
    RELEVANCE_THRESHOLD,
    LOW_CONFIDENCE_MODE,
    LOW_CONFIDENCE_ALLOW_GENERAL,
    RERANK_ENABLED,
    RERANK_CANDIDATE_MULTIPLIER,
    RERANK_MAX_CANDIDATES,
    RERANK_TEMPERATURE,
    RERANK_MAX_TOKENS,
    RERANK_BACKEND,
    LOCAL_RERANK_MODEL,
    LOCAL_RERANK_CACHE,
    HYBRID_RETRIEVAL_ENABLED,
    MEMORY_ENABLED,
    MEMORY_MAX_TURNS,
    MEMORY_SUMMARY_MAX_CHARS,
    MEMORY_SUMMARY_MAX_TOKENS,
    LONG_TERM_MEMORY_ENABLED,
    LONG_TERM_MEMORY_PATH,
    LONG_TERM_MEMORY_TEMPLATE_PATH,
    LONG_TERM_MEMORY_DRAFT_MAX_TOKENS,
)
from agent.learning_memory import (
    LearningMemoryStore,
    detect_learning_signals,
    learning_memory_path_for,
)
from agent.long_term_draft_extractor import LongTermDraftExtractor
from agent.long_term_memory import LongTermMemoryStore
from agent.evidence import citation_ids, supported_claims, unique_evidence
from providers import create_provider

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_TOPIC_MAX_CHARS = 160
_TOPIC_CHANGE = re.compile(r"^(?:换(?:个|一个)?话题|另一个问题)(?=[\s，,：:。！!？?]|$)[\s，,：:。！!？?]*")
_ACKNOWLEDGMENT = re.compile(r"^(?:好(?:的)?|谢谢(?:你)?|明白了|懂了|了解了|收到)$")
_FOLLOW_UP_REFERENCE = re.compile(
    r"^(?:那(?:么)?[\s，,]*)?(?:它(?:们)?|这两(?:个|种|者)|这(?:个|种|些)方法|"
    r"这种情况|(?:这|那|上)一题|(?:前|后)者|刚才那个|上面那个)"
)
_FOLLOW_UP_FRAGMENT = re.compile(
    r"^(?:那(?:么)?[\s，,]*)?(?:请)?(?:"
    r"(?:能(?:不)?能|可以)?再?举(?:个|一个|些|几个)?例(?:子)?(?:吗)?|"
    r"继续(?:讲|解释|展开)?|展开(?:讲讲|说说|一下)?|为什么|"
    r"有什么(?:区别|特点|用途)(?:呢)?|"
    r"(?:时间|空间)?复杂度(?:是多少|怎么(?:算|分析)|呢)?|"
    r"(?:怎么|如何)(?:实现|证明|推导|计算)(?:呢)?"
    r")$"
)


@dataclass
class AgentResponse:
    """学习助手结构化响应，便于 CLI 之外的调用方消费。"""

    answer: str
    used_rag: bool
    retrieval_failed: bool
    low_confidence: bool
    error: str | None = None
    citations: list[dict] = field(default_factory=list)
    status: str = "direct"


class StudyAgent:
    """RAG 学习助手 Agent"""

    def __init__(
        self,
        provider_name: str | None = None,
        system_prompt_path: str | None = None,
        *,
        index_dir: str | None = None,
        long_term_memory_path: str | None = None,
    ):
        """
        初始化学习助手

        Args:
            provider_name: Provider 名称，默认使用配置中的 PROVIDER
            system_prompt_path: 系统提示词文件路径
        """
        # 初始化对话模型
        self.provider = create_provider(provider_name or PROVIDER)

        # 检索组件（懒加载，首次使用 RAG 时才初始化）
        self._embedder = None
        self._vector_db = None
        self._index_dir = index_dir
        self._reranker = None

        # 加载系统提示词
        self.system_prompt = self._load_system_prompt(
            system_prompt_path or SYSTEM_PROMPT_PATH
        )
        # RAG 提示词模板缓存：避免每轮问答重复读盘
        self._rag_prompt_template: str | None = None

        # 低相关度策略
        self.relevance_threshold = RELEVANCE_THRESHOLD
        self.low_confidence_mode = LOW_CONFIDENCE_MODE
        self.low_confidence_allow_general = LOW_CONFIDENCE_ALLOW_GENERAL

        # 重排策略
        self.rerank_enabled = RERANK_ENABLED
        self.rerank_candidate_multiplier = RERANK_CANDIDATE_MULTIPLIER
        self.rerank_max_candidates = RERANK_MAX_CANDIDATES
        self.rerank_temperature = RERANK_TEMPERATURE
        self.rerank_max_tokens = RERANK_MAX_TOKENS
        self.hybrid_retrieval_enabled = HYBRID_RETRIEVAL_ENABLED
        self.rerank_backend = RERANK_BACKEND

        # 记忆策略
        self.memory_enabled = MEMORY_ENABLED
        self.memory_max_turns = MEMORY_MAX_TURNS
        self.memory_summary_max_chars = MEMORY_SUMMARY_MAX_CHARS
        self.memory_summary_max_tokens = MEMORY_SUMMARY_MAX_TOKENS
        self.memory_summary = ""
        self._conversation_topic = ""

        # 长期学习档案独立于本次会话的上下文。
        self._long_term_memory_path = long_term_memory_path or LONG_TERM_MEMORY_PATH
        self.long_term_memory_enabled = LONG_TERM_MEMORY_ENABLED
        self.long_term_memory_draft_max_tokens = LONG_TERM_MEMORY_DRAFT_MAX_TOKENS
        self.long_term_memory = (
            LongTermMemoryStore(
                self._long_term_memory_path,
                template_path=LONG_TERM_MEMORY_TEMPLATE_PATH,
            )
            if self.long_term_memory_enabled
            else None
        )
        self._learning_memory: LearningMemoryStore | None = None
        self._learning_memory_source_path: str | None = None

        # 最近一次检索状态（用于 prompt 融合）
        self._last_retrieval_state = self._default_retrieval_state()

        # 对话历史
        self.messages = []

        # 如果有系统提示词，添加到消息开头
        if self.system_prompt:
            self.messages.append({"role": "system", "content": self.system_prompt})

    @property
    def learning_memory(self) -> LearningMemoryStore | None:
        """与当前 long_term_memory 同目录绑定的结构化学习记忆库。"""
        if self.long_term_memory is None:
            return None
        target = str(learning_memory_path_for(self.long_term_memory.path))
        if self._learning_memory is None or self._learning_memory_source_path != target:
            self._learning_memory = LearningMemoryStore(target)
            self._learning_memory_source_path = target
        return self._learning_memory

    @property
    def embedder(self):
        """懒加载 Embedder"""
        if self._embedder is None:
            from retrieval.embedder import Embedder
            self._embedder = Embedder()
        return self._embedder

    @property
    def vector_db(self):
        """懒加载 VectorDB"""
        if self._vector_db is None:
            from retrieval.vector_db import VectorDB
            self._vector_db = VectorDB(self._index_dir) if self._index_dir else VectorDB()
        return self._vector_db

    @property
    def reranker(self):
        """懒加载重排器。"""
        if self._reranker is None:
            if self.rerank_enabled and self.rerank_backend == "local":
                from retrieval.reranker import LocalCrossEncoderReranker

                self._reranker = LocalCrossEncoderReranker(LOCAL_RERANK_MODEL, LOCAL_RERANK_CACHE)
            elif self.rerank_enabled:
                from retrieval.reranker import LLMReranker

                self._reranker = LLMReranker(
                    provider=self.provider,
                    temperature=self.rerank_temperature,
                    max_tokens=self.rerank_max_tokens,
                )
            else:
                from retrieval.reranker import NoopReranker

                self._reranker = NoopReranker()
        return self._reranker

    def _load_system_prompt(self, path: str) -> str:
        """
        加载系统提示词

        Args:
            path: 提示词文件路径

        Returns:
            str: 系统提示词内容
        """
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        return ""

    def _retrieve_context(self, query: str, top_k: int | None = None) -> list[dict]:
        """
        检索相关知识

        Args:
            query: 用户查询
            top_k: 返回结果数量

        Returns:
            list[dict]: 检索结果列表
        """
        top_k = top_k or TOP_K
        candidate_k = self._compute_candidate_k(top_k)

        # 向量化查询
        embedder = self.embedder
        if hasattr(embedder, "lock_space"):
            embedder.lock_space()
        query_embedding = embedder.embed_query(query)
        identity_verified = None
        vector_db = self.vector_db
        if hasattr(vector_db, "retrieve"):
            if self.hybrid_retrieval_enabled:
                candidate_k = max(candidate_k, self.rerank_max_candidates)
            candidates, identity_verified = vector_db.retrieve(
                query, query_embedding, candidate_k,
                embedding_identity=getattr(embedder, "identity", None), hybrid=self.hybrid_retrieval_enabled,
            )
        else:
            candidates = vector_db.query(query_embedding, top_k=candidate_k)
        candidates = unique_evidence(candidates)
        before_stats = self._score_stats(candidates)

        rerank_degraded = False
        if self.rerank_enabled and len(candidates) > 1:
            results, rerank_degraded = self._apply_rerank(query, candidates, top_k)
        else:
            results = candidates[:top_k]

        after_stats = self._score_stats(results)
        self._last_retrieval_state = self._assess_retrieval_confidence(results)
        self._last_retrieval_state.update(
            {
                "candidate_k": candidate_k,
                "retrieved_k": len(results),
                "rerank_enabled": self.rerank_enabled,
                "rerank_degraded": rerank_degraded,
                "max_score": after_stats["max"],
                "avg_score": after_stats["avg"],
                "raw_max_score": before_stats["max"],
                "raw_avg_score": before_stats["avg"],
                "index_identity_verified": identity_verified,
            }
        )

        logger.info(
            "RAG hits=%s max=%.3f avg=%.3f rerank=%s",
            len(results),
            after_stats["max"],
            after_stats["avg"],
            "on" if self.rerank_enabled else "off",
        )
        if rerank_degraded:
            logger.warning("RAG 重排失败，已回退到向量检索原始排序。")

        return results

    def _build_augmented_prompt(
        self,
        question: str,
        context: list[dict],
        retrieval_state: dict | None = None,
    ) -> str:
        state = retrieval_state or self._assess_retrieval_confidence(context)

        context_text = self._format_context(context)
        memory_summary = (self.memory_summary if self.memory_enabled else "") or "（暂无压缩上下文）"
        long_term_memory = self._long_term_memory_prompt_context()
        retrieval_notice = state.get("notice", "")

        template = self._load_rag_prompt()
        return template.format(
            context_text=context_text,
            question=question,
            memory_summary=memory_summary,
            long_term_memory=long_term_memory,
            retrieval_notice=retrieval_notice,
        )

    def _load_rag_prompt(self) -> str:
        if self._rag_prompt_template is not None:
            return self._rag_prompt_template

        if os.path.exists(RAG_PROMPT_PATH):
            with open(RAG_PROMPT_PATH, "r", encoding="utf-8") as f:
                template = f.read()
        else:
            template = (
                "基于以下参考资料回答问题。"
                '如果参考资料中没有相关内容，请明确说"我无法从知识库中找到相关信息"。\n'
                "参考资料前会有 [n] 编号，引用其内容时请用对应的 [n] 标注。\n\n"
                "较早对话的压缩上下文：\n{memory_summary}\n\n"
                "长期记忆：\n{long_term_memory}\n\n"
                "检索状态：\n{retrieval_notice}\n\n"
                "参考资料：\n{context_text}\n\n"
                "用户问题：{question}"
            )
        self._rag_prompt_template = template
        return template

    def _build_plain_prompt(self, question: str) -> str:
        context = ""
        if self.memory_enabled and self.memory_summary:
            context = f"<压缩上下文>\n{self.memory_summary}\n</压缩上下文>\n\n"
        long_term_memory = self._long_term_memory_prompt_context()
        if not self.long_term_memory_enabled:
            return context + question

        return (
            f"{context}{long_term_memory}\n\n"
            "<用户问题>\n"
            f"{question or '请根据本轮输入回答。'}\n"
            "</用户问题>\n\n"
            "请结合已确认长期记忆进行个性化回答。待确认草稿记忆只能作为可能的上下文线索，"
            "不要把它当作已确认事实。"
        )

    def _long_term_memory_prompt_context(self) -> str:
        if not self.long_term_memory_enabled or self.long_term_memory is None:
            return "（长期记忆已关闭）"

        try:
            snapshot = self.long_term_memory.snapshot()
        except Exception as e:
            logger.warning("读取长期记忆失败: %s", e)
            return "（长期记忆读取失败，本轮不要依赖长期记忆）"

        confirmed = snapshot.confirmed_markdown or "（暂无已确认长期记忆）"
        if snapshot.drafts:
            draft_lines = [
                f"- [待确认][{draft.category}] {draft.content}"
                for draft in snapshot.drafts
            ]
            drafts = "\n".join(draft_lines)
        else:
            drafts = "（暂无待确认草稿）"

        structured_block = ""
        if self.learning_memory is not None:
            try:
                structured_block = self.learning_memory.format_prompt_context()
            except Exception as e:
                logger.warning("读取结构化学习记忆失败: %s", e)

        parts = []
        if structured_block:
            parts.append(structured_block)
        parts.append(
            "<已确认长期记忆>\n"
            f"{confirmed}\n"
            "</已确认长期记忆>\n\n"
            "<待确认长期记忆草稿>\n"
            f"{drafts}\n"
            "</待确认长期记忆草稿>\n"
            "注意：待确认草稿只代表可能有用的线索，不能当作已确认事实。"
        )
        return "\n\n".join(parts)

    def _default_retrieval_state(self) -> dict:
        return {
            "is_low_confidence": False,
            "mode": self.low_confidence_mode,
            "allow_general": self.low_confidence_allow_general,
            "threshold": self.relevance_threshold,
            "retrieved_k": 0,
            "rerank_enabled": self.rerank_enabled,
            "rerank_degraded": False,
            "retrieval_failed": False,
            "max_score": 0.0,
            "avg_score": 0.0,
            "notice": "",
        }

    def _score_stats(self, results: list[dict]) -> dict:
        scores = [float(item.get("score", 0.0)) for item in results if item is not None]
        if not scores:
            return {"max": 0.0, "avg": 0.0, "min": 0.0}
        return {
            "max": max(scores),
            "avg": sum(scores) / len(scores),
            "min": min(scores),
        }

    def _compute_candidate_k(self, top_k: int) -> int:
        if not self.rerank_enabled:
            return top_k
        candidate_k = max(top_k, top_k * self.rerank_candidate_multiplier)
        return min(candidate_k, self.rerank_max_candidates)

    def _apply_rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int,
    ) -> tuple[list[dict], bool]:
        try:
            ranked_indices = self.reranker.rerank(query, candidates, top_k)
        except Exception as e:
            logger.warning("RAG 重排异常: %s", e)
            return candidates[:top_k], True

        if not ranked_indices:
            return candidates[:top_k], True

        ranked_indices = list(dict.fromkeys(
            idx for idx in ranked_indices if type(idx) is int and 0 <= idx < len(candidates)
        ))
        reranked = [candidates[idx] for idx in ranked_indices]
        if not reranked:
            return candidates[:top_k], True

        used = set(ranked_indices)
        reranked.extend(item for i, item in enumerate(candidates) if i not in used)
        return reranked[:top_k], False

    def _assess_retrieval_confidence(self, results: list[dict]) -> dict:
        state = self._default_retrieval_state()
        stats = self._score_stats(results)

        max_score = stats["max"]
        avg_score = stats["avg"]
        is_low_confidence = (not results) or (max_score < self.relevance_threshold)

        if not is_low_confidence:
            notice = (
                "本次检索命中较高相关资料，请优先依据参考资料回答，并保持来源一致。"
            )
        elif self.low_confidence_mode == "strict":
            notice = (
                "本次检索分数较低。【严格模式】"
                "禁止基于通用知识展开作答。逐条检查参考资料，"
                "只有资料直接支持时才作答并标注引用，否则说明资料不足。"
            )
        elif self.low_confidence_allow_general:
            notice = (
                "本次未检索到高相关度资料。"
                "你可以基于通用知识回答，但必须明确标注“该回答未经过私有知识库校验”。"
            )
        else:
            notice = (
                "本次未检索到高相关度资料。【谨慎模式】"
                "禁止使用通用知识展开完整解答；只允许给出方向性建议"
                "（如“建议查阅 X 章节”、“可以从 Y 角度切入”），不要直接给出答案、例子或公式推导。"
                "本条规则覆盖系统提示词中关于“未命中时使用通用知识”的默认行为。"
            )

        state.update(
            {
                "is_low_confidence": is_low_confidence,
                "mode": self.low_confidence_mode,
                "allow_general": self.low_confidence_allow_general,
                "threshold": self.relevance_threshold,
                "max_score": max_score,
                "avg_score": avg_score,
                "notice": notice,
            }
        )
        return state

    def _format_context(self, context: list[dict]) -> str:
        if not context:
            return "（未检索到可用参考资料）"
        lines = []
        for idx, item in enumerate(context, start=1):
            metadata = item.get("metadata") or {}
            source = metadata.get("source", item.get("source", "unknown"))
            page_no = metadata.get("page_no", item.get("page_no"))
            header = f"[{idx}] 来源: {source}"
            if page_no is not None:
                header += f" | 页码: {page_no}"
            lines.append(f"{header}\n{item['content']}")
        return "\n---\n".join(lines)

    def _citation_from_result(self, item: dict) -> dict:
        metadata = item.get("metadata") or {}
        citation = {
            "source": metadata.get("source", item.get("source", "unknown")),
            "content_type": metadata.get(
                "content_type",
                item.get("content_type", "text"),
            ),
        }

        for key in ("page_no", "chunk_index", "table_index", "figure_index", "image_path"):
            value = metadata.get(key, item.get(key))
            if value is not None:
                citation[key] = value

        score = metadata.get("score", item.get("score"))
        if score is not None:
            try:
                citation["score"] = float(score)
            except (TypeError, ValueError):
                pass

        return citation

    def _build_citations(self, context: list[dict]) -> list[dict]:
        return [
            {"id": number, **self._citation_from_result(item)}
            for number, item in enumerate(context, 1)
        ]

    def _conversation_messages(self) -> list[dict]:
        return [m for m in self.messages if m.get("role") in {"user", "assistant"}]

    def _history_turn_count(self) -> int:
        return sum(1 for m in self.messages if m.get("role") == "user")

    def _topic_for_question(self, question: str) -> str:
        """Return the previous user topic only for a recognized follow-up."""
        if not self.memory_enabled:
            return ""

        text = " ".join(question.split())
        if not text:
            self._conversation_topic = ""
            return ""

        topic_change = _TOPIC_CHANGE.match(text)
        if topic_change:
            self._conversation_topic = text[topic_change.end():][:_TOPIC_MAX_CHARS]
            return ""

        phrase = text.rstrip("。？?！!").rstrip()
        if _FOLLOW_UP_REFERENCE.match(phrase) or _FOLLOW_UP_FRAGMENT.fullmatch(phrase):
            return self._conversation_topic
        if phrase and not _ACKNOWLEDGMENT.fullmatch(phrase):
            self._conversation_topic = text[:_TOPIC_MAX_CHARS]
        return ""

    def _compress_overflow(self):
        """Keep recent turns verbatim and merge only evicted turns into the rolling context."""
        conversation = self._conversation_messages()
        keep_messages = self.memory_max_turns * 2
        if len(conversation) <= keep_messages:
            return

        to_summarize = conversation[:-keep_messages]
        recent = conversation[-keep_messages:]
        summary_request = self._build_summary_request(to_summarize)
        summary_messages = [
            {
                "role": "system",
                "content": (
                    "你负责压缩较早的对话上下文。合并已有上下文和本次移出窗口的问答，"
                    "保留目标、约束、数值及单位、已做决定和未解决的问题。"
                    "区分已确认事实和推测，直接输出可供后续问答参考的简短中文记录。"
                ),
            },
            {"role": "user", "content": summary_request},
        ]

        try:
            summary = self.provider.chat(
                summary_messages,
                temperature=0.0,
                max_tokens=self.memory_summary_max_tokens,
            )
        except Exception as e:
            logger.warning("上下文压缩失败，改用本地摘录: %s", e)
            summary = ""

        summary = summary.strip() if isinstance(summary, str) else ""
        if not summary:
            # 留出空间给刚移出窗口的问答，避免模型暂时不可用时丢掉整轮上下文。
            previous = self.memory_summary[: self.memory_summary_max_chars // 2]
            limit = (self.memory_summary_max_chars - len(previous)) // len(to_summarize)
            excerpts = [f"{m['role']}: {m['content']}"[:max(0, limit - 1)] for m in to_summarize]
            summary = "\n".join(filter(None, [previous, *excerpts]))

        self.memory_summary = summary[:self.memory_summary_max_chars]
        self.messages = []
        if self.system_prompt:
            self.messages.append({"role": "system", "content": self.system_prompt})
        self.messages.extend(recent)

    def _build_summary_request(self, messages: list[dict]) -> str:
        lines = [
            "将较早的上下文与本次移出的问答合并为一段记录。",
            "要求：",
            "1) 列出用户当前学习目标",
            "2) 列出已经解释过的关键知识点",
            "3) 列出仍待解决的问题",
            f"4) 记录不超过 {self.memory_summary_max_chars} 字",
            "",
            "已有压缩上下文（可为空）：",
            self.memory_summary or "（暂无）",
            "",
            "本次移出的对话：",
        ]

        for item in messages:
            role = item.get("role", "unknown")
            content = (item.get("content") or "").strip()
            lines.append(f"[{role}] {content}")

        return "\n".join(lines)

    def set_low_confidence_mode(self, mode: str):
        normalized = (mode or "").strip().lower()
        if normalized not in {"advisory", "strict"}:
            raise ValueError("LOW_CONFIDENCE_MODE 只支持 advisory 或 strict")
        self.low_confidence_mode = normalized

    def set_low_confidence_allow_general(self, enabled: bool):
        self.low_confidence_allow_general = bool(enabled)

    def set_relevance_threshold(self, threshold: float):
        try:
            value = float(threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError("relevance_threshold 必须是数字") from exc
        if value < 0.0 or value > 1.0:
            raise ValueError("relevance_threshold 必须在 [0.0, 1.0] 之间")
        self.relevance_threshold = value

    def set_rerank_enabled(self, enabled: bool):
        self.rerank_enabled = bool(enabled)
        self._reranker = None

    def set_memory_enabled(self, enabled: bool):
        self.memory_enabled = bool(enabled)
        if not self.memory_enabled:
            self.messages = [m for m in self.messages if m["role"] == "system"]
            self.memory_summary = ""
            self._conversation_topic = ""

    def set_long_term_memory_enabled(self, enabled: bool):
        self.long_term_memory_enabled = bool(enabled)
        if self.long_term_memory_enabled and self.long_term_memory is None:
            self.long_term_memory = LongTermMemoryStore(
                self._long_term_memory_path,
                template_path=LONG_TERM_MEMORY_TEMPLATE_PATH,
            )

    def _learning_memory_stats(self) -> dict:
        if not self.long_term_memory_enabled or self.learning_memory is None:
            return {"total": 0, "weak_count": 0, "reviewing_count": 0, "mastered_count": 0}
        try:
            return self.learning_memory.summary()
        except Exception:
            return {"total": 0, "weak_count": 0, "reviewing_count": 0, "mastered_count": 0}

    def get_runtime_status(self) -> dict:
        learning_stats = self._learning_memory_stats()
        return {
            "low_confidence_mode": self.low_confidence_mode,
            "low_confidence_allow_general": self.low_confidence_allow_general,
            "relevance_threshold": self.relevance_threshold,
            "rerank_enabled": self.rerank_enabled,
            "memory_enabled": self.memory_enabled,
            "memory_summary_enabled": self.memory_enabled,
            "history_limit": self.memory_max_turns,
            "history_turns": self._history_turn_count(),
            "has_memory_summary": bool(self.memory_summary),
            "long_term_memory_enabled": self.long_term_memory_enabled,
            "long_term_memory_draft_count": self._long_term_memory_draft_count(),
            "learning_memory_count": learning_stats["total"],
            "learning_memory_weak_count": learning_stats["weak_count"],
            "last_retrieval": {
                "is_low_confidence": self._last_retrieval_state.get(
                    "is_low_confidence", False
                ),
                "index_identity_verified": self._last_retrieval_state.get("index_identity_verified"),
                "retrieval_failed": self._last_retrieval_state.get(
                    "retrieval_failed", False
                ),
                "retrieved_k": self._last_retrieval_state.get("retrieved_k", 0),
                "max_score": self._last_retrieval_state.get("max_score", 0.0),
                "avg_score": self._last_retrieval_state.get("avg_score", 0.0),
                "rerank_enabled": self._last_retrieval_state.get(
                    "rerank_enabled", self.rerank_enabled
                ),
                "rerank_degraded": self._last_retrieval_state.get(
                    "rerank_degraded", False
                ),
            },
        }

    def _long_term_memory_draft_count(self) -> int:
        if not self.long_term_memory_enabled or self.long_term_memory is None:
            return 0
        try:
            return len(self.long_term_memory.snapshot().drafts)
        except Exception:
            return 0

    def get_long_term_memory_status(self) -> dict:
        if not self.long_term_memory_enabled or self.long_term_memory is None:
            return {
                "enabled": False,
                "path": None,
                "confirmed_markdown": "",
                "confirmed_sections": {},
                "drafts": [],
                "learning_items": [],
                "learning_summary": {"total": 0, "weak_count": 0, "reviewing_count": 0, "mastered_count": 0},
            }

        snapshot = self.long_term_memory.snapshot()
        learning_items = self.learning_memory.list_items() if self.learning_memory is not None else []
        learning_summary = self.learning_memory.summary() if self.learning_memory is not None else {
            "total": 0, "weak_count": 0, "reviewing_count": 0, "mastered_count": 0,
        }
        return {
            "enabled": True,
            "path": snapshot.path,
            "confirmed_markdown": snapshot.confirmed_markdown,
            "confirmed_sections": snapshot.confirmed_sections,
            "drafts": [draft.__dict__ for draft in snapshot.drafts],
            "learning_items": learning_items,
            "learning_summary": learning_summary,
        }

    def approve_memory_draft(self, draft_id: str) -> bool:
        if not self.long_term_memory_enabled or self.long_term_memory is None:
            return False
        return self.long_term_memory.approve_draft(draft_id) is not None

    def discard_memory_draft(self, draft_id: str) -> bool:
        if not self.long_term_memory_enabled or self.long_term_memory is None:
            return False
        return self.long_term_memory.discard_draft(draft_id) is not None

    def clear_long_term_memory(self) -> dict:
        if not self.long_term_memory_enabled or self.long_term_memory is None:
            return self.get_long_term_memory_status()
        self.long_term_memory.clear()
        if self.learning_memory is not None:
            self.learning_memory.clear()
        return self.get_long_term_memory_status()

    def _build_user_content(self, text: str, attachments: list[dict] | None = None):
        attachments = attachments or []
        if not attachments:
            return text

        parts = [{"type": "text", "text": text or "请根据上传的图片回答。"}]
        for attachment in attachments:
            parts.append(
                {
                    "type": "image",
                    "mime_type": attachment["mime_type"],
                    "data_base64": attachment["data_base64"],
                    "filename": attachment.get("filename", ""),
                }
            )
        return parts

    def ask_with_metadata(
        self,
        question: str,
        use_rag: bool = True,
        attachments: list[dict] | None = None,
    ) -> AgentResponse:
        """
        发送问题并获取结构化回答。

        Args:
            question: 用户问题
            use_rag: 是否使用 RAG 检索
            attachments: 当前轮图片附件，不写入长期历史

        Returns:
            AgentResponse: 回答文本与检索状态摘要
        """
        # 在检索前记录用户主题，证据不足时也能承接下一轮追问。
        topic = self._topic_for_question(question)
        retrieval_query = f"{question}\n{topic}" if topic else question
        context = []
        rag_query = use_rag and bool(question.strip())
        retrieval_state = self._default_retrieval_state()
        if rag_query:
            try:
                context = self._retrieve_context(retrieval_query)
                retrieval_state = self._last_retrieval_state
            except Exception as e:
                logger.warning("检索失败，降级为带限制说明的回答: %s", e)
                retrieval_state = self._default_retrieval_state()
                retrieval_state.update(
                    {
                        "is_low_confidence": True,
                        "retrieval_failed": True,
                        "notice": (
                            "检索流程发生异常，当前回答未经过私有知识库校验。"
                            "请明确告知用户该限制。"
                        ),
                    }
                )
                self._last_retrieval_state = retrieval_state

        retrieval_failed = retrieval_state["retrieval_failed"]
        low_confidence = retrieval_state["is_low_confidence"]
        allow_unverified = self.low_confidence_mode == "advisory" and self.low_confidence_allow_general
        lexical_evidence = any(item.get("keyword_score", 0) > 0 for item in context)
        no_evidence = not context or (retrieval_state["max_score"] <= 0 and not lexical_evidence)
        if rag_query and not allow_unverified and (
            retrieval_failed or no_evidence
            or (low_confidence and self.low_confidence_mode == "advisory")
        ):
            return AgentResponse(
                "课程资料检索失败，请稍后重试或检查知识库。" if retrieval_failed
                else "本次未找到足够的课程依据，请补充资料或缩小问题范围。",
                use_rag, retrieval_failed, low_confidence,
                status="retrieval_failed" if retrieval_failed else "insufficient_evidence",
            )

        unverified = rag_query and allow_unverified and low_confidence
        if unverified:
            context = []
        if rag_query:
            augmented_question = self._build_augmented_prompt(
                question,
                context,
                retrieval_state=retrieval_state,
            )
            if not unverified:
                augmented_question += (
                    "\n只写直接回答问题的必要事实，连续输出一至三句。"
                    "每个事实的句末附对应参考编号 [n]，尽量沿用资料术语与数值单位。"
                    "依据不足时只回答“资料不足”。"
                )
        else:
            augmented_question = self._build_plain_prompt(question)
        if topic:
            augmented_question += (
                f"\n\n上文用户提问（仅用于理解本轮所指的主题，不作为课程依据）：{topic}"
            )
        user_content = self._build_user_content(augmented_question, attachments)

        # 关键：仅当轮调用使用 augmented_question，不写入历史
        history = self.messages
        if not self.memory_enabled:
            history = [m for m in history if m["role"] == "system"]
        messages_for_call = history + [
            {"role": "user", "content": user_content}
        ]

        try:
            response_text = self.provider.chat(messages_for_call)
            if not isinstance(response_text, str) or not response_text.strip():
                raise ValueError("模型未返回可显示的文本")
        except Exception as e:
            logger.exception("模型调用失败")
            answer = f"抱歉，模型调用失败：{e}"
            return AgentResponse(
                answer=answer,
                used_rag=use_rag,
                retrieval_failed=bool(retrieval_state.get("retrieval_failed", False)),
                low_confidence=bool(retrieval_state.get("is_low_confidence", False)),
                error=str(e),
                status="model_error",
            )

        citations = []
        status = "direct"
        if rag_query:
            refs = citation_ids(response_text or "", len(context))
            if refs is None:
                return AgentResponse(
                    "回答包含无法对应到课程资料的引用，请缩小问题范围后重试。",
                    use_rag, retrieval_failed, low_confidence, status="invalid_citations",
                )
            if unverified:
                status = "unverified"
                if not response_text.startswith("该回答未经过私有知识库校验"):
                    response_text = "该回答未经过私有知识库校验。\n\n" + response_text
            elif not refs or not supported_claims(response_text, context):
                return AgentResponse(
                    "本次未找到足够的课程依据来确认回答，请补充资料或缩小问题范围。",
                    use_rag, retrieval_failed, low_confidence, status="insufficient_evidence",
                )
            else:
                status = "cited"
                citations = [item for item in self._build_citations(context) if item["id"] in refs]

        # 历史写入原始问题，避免污染
        if self.memory_enabled:
            self.messages.append({"role": "user", "content": question or "（图片）"})
            self.messages.append({"role": "assistant", "content": response_text})
            self._compress_overflow()
        self._generate_long_term_memory_drafts(question, response_text)
        return AgentResponse(
            answer=response_text,
            used_rag=use_rag,
            retrieval_failed=bool(retrieval_state.get("retrieval_failed", False)),
            low_confidence=bool(retrieval_state.get("is_low_confidence", False)),
            error=None,
            citations=citations,
            status=status,
        )

    def ask(self, question: str, use_rag: bool = True) -> str:
        """
        发送问题并获取回答。

        保留字符串返回值，兼容 CLI 与既有调用方。
        """
        return self.ask_with_metadata(question, use_rag=use_rag).answer

    def reset(self):
        """
        重置对话历史
        """
        self.messages = []
        self.memory_summary = ""
        self._conversation_topic = ""
        self._last_retrieval_state = self._default_retrieval_state()
        if self.system_prompt:
            self.messages.append({"role": "system", "content": self.system_prompt})

    def get_history(self) -> list[dict]:
        """
        获取对话历史

        Returns:
            list[dict]: 消息列表
        """
        return self.messages.copy()

    def _generate_long_term_memory_drafts(self, question: str, answer: str):
        if (
            not self.long_term_memory_enabled
            or self.long_term_memory is None
            or not question.strip()
            or not answer.strip()
        ):
            return

        if self.learning_memory is not None:
            for signal in detect_learning_signals(question):
                try:
                    self.learning_memory.record_result(
                        signal["topic"],
                        outcome=signal["outcome"],
                        note=signal.get("note", ""),
                    )
                except Exception as e:
                    logger.warning("记录对话学习信号失败: %s", e)

        # 每次现读 max_tokens，因为外部可能在测试或运行期内调过该字段。
        extractor = LongTermDraftExtractor(
            self.provider,
            self.long_term_memory,
            max_tokens=self.long_term_memory_draft_max_tokens,
            learning_memory=self.learning_memory,
        )
        extractor.extract(question, answer)

    # 兼容性入口：保留旧的内部方法名供测试和外部代码调用。
    def _build_memory_draft_request(self, question: str, answer: str) -> str:
        return LongTermDraftExtractor(
            self.provider,
            self.long_term_memory,
            max_tokens=self.long_term_memory_draft_max_tokens,
        )._build_request(question, answer)

    def _parse_memory_draft_response(self, raw: str) -> list[dict]:
        return LongTermDraftExtractor(
            self.provider,
            self.long_term_memory,
            max_tokens=self.long_term_memory_draft_max_tokens,
        )._parse_response(raw)

    def _strip_json_fence(self, text: str) -> str:
        return LongTermDraftExtractor._strip_json_fence(text)
