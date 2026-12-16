"""
Long-term memory draft extractor.

把"调用 LLM、解析 JSON、写 draft"这一段从 StudyAgent 里独立出来，方便
未来替换抽取策略，也让 study_agent 自己更专注于编排。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Iterable

from agent.long_term_memory import CONFIRMED_SECTIONS, LongTermMemoryStore

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class LongTermDraftExtractor:
    def __init__(
        self,
        provider,
        store: LongTermMemoryStore,
        *,
        max_tokens: int,
        max_drafts_per_turn: int = 5,
        max_content_chars: int = 240,
        learning_memory=None,
    ):
        self.provider = provider
        self.store = store
        self.max_tokens = max_tokens
        self.max_drafts_per_turn = max_drafts_per_turn
        self.max_content_chars = max_content_chars
        self.learning_memory = learning_memory

    def extract(self, question: str, answer: str) -> Iterable[dict]:
        """Run the LLM call, parse drafts, and persist them. Return drafts written."""
        if not question.strip() or not answer.strip():
            return []

        messages = [
            {
                "role": "system",
                "content": (
                    "你是长期记忆草稿提取器。你的任务是从学习对话中提取值得长期保存的"
                    "稳定信息，但只能写入待确认草稿。"
                    "只返回 JSON，不要输出解释。"
                ),
            },
            {"role": "user", "content": self._build_request(question, answer)},
        ]

        try:
            raw = self.provider.chat(
                messages,
                temperature=0.0,
                max_tokens=self.max_tokens,
            )
        except Exception as e:
            logger.warning("长期记忆草稿生成失败: %s", e)
            return []

        written = []
        for item in self._parse_response(raw):
            try:
                draft = self.store.add_draft(item["content"], category=item["category"])
            except OSError as e:
                logger.warning("保存长期记忆草稿失败: %s", e)
                break
            if draft is not None:
                written.append(item)
            self._sync_learning_memory(item)
        return written

    def _sync_learning_memory(self, item: dict) -> None:
        if self.learning_memory is None:
            return
        topic = str(item.get("topic") or "").strip()
        outcome = str(item.get("outcome") or "").strip().lower()
        category = item.get("category")
        if not outcome:
            if category == "薄弱点/常见误区":
                outcome = "wrong"
            elif category == "已掌握知识":
                outcome = "correct"
            elif category == "复习队列":
                outcome = "reviewing"
        if not topic or outcome not in {"correct", "wrong", "weak", "reviewing", "mastered"}:
            return
        try:
            self.learning_memory.record_result(topic, outcome=outcome, note=item.get("content", ""))
        except Exception as e:
            logger.warning("更新结构化学习记忆失败: %s", e)

    # ----- helpers ----------------------------------------------------

    def _build_request(self, question: str, answer: str) -> str:
        categories = "、".join(CONFIRMED_SECTIONS)
        return (
            "请判断下面这一轮学习对话是否暴露了值得长期保存的信息，例如用户偏好、"
            "当前学习目标、已掌握知识、薄弱点/常见误区、复习队列。\n"
            "只提取稳定、对后续学习有帮助的信息；不要保存一次性的寒暄、临时问题、"
            "答案正文中的普通知识点，除非它明确反映用户已经掌握或仍然薄弱。\n"
            f"类别只能从以下集合选择：{categories}。\n"
            "返回 JSON 数组，数组项格式为："
            '[{"category": "薄弱点/常见误区", "content": "用户对...", "topic": "知识点短名(可选)", "outcome": "wrong|correct|weak|mastered|reviewing(可选)"}]。'
            "如果涉及具体知识点的答错、答对、薄弱或已掌握，请尽量填写简短的 topic 和对应的 outcome。"
            "如果没有值得保存的信息，返回 []。\n\n"
            "<用户问题>\n"
            f"{question}\n"
            "</用户问题>\n\n"
            "<助手回答>\n"
            f"{answer}\n"
            "</助手回答>"
        )

    def _parse_response(self, raw: str) -> list[dict]:
        text = raw.strip() if isinstance(raw, str) else ""
        if not text:
            return []

        text = self._strip_json_fence(text)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\[[\s\S]*\]", text)
            if not match:
                return []
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                return []

        if isinstance(data, dict):
            data = data.get("drafts", [])
        if not isinstance(data, list):
            return []

        drafts = []
        for item in data[: self.max_drafts_per_turn]:
            if not isinstance(item, dict):
                continue
            category = str(item.get("category") or "").strip()
            content = str(item.get("content") or "").strip()
            if category not in CONFIRMED_SECTIONS or not content:
                continue
            entry = {"category": category, "content": content[: self.max_content_chars]}
            topic = str(item.get("topic") or "").strip()
            outcome = str(item.get("outcome") or "").strip().lower()
            if topic:
                entry["topic"] = topic[:60]
            if outcome in {"correct", "wrong", "weak", "reviewing", "mastered"}:
                entry["outcome"] = outcome
            drafts.append(entry)
        return drafts

    @staticmethod
    def _strip_json_fence(text: str) -> str:
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text)
        return text.strip()
