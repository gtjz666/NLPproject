"""
Long-term Markdown memory store for the study agent.
"""

from __future__ import annotations

import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

DEFAULT_MEMORY_TEMPLATE = """# 长期记忆

> 本文件用于保存本地学习助手的长期记忆。真实记忆文件属于本地私有数据，不应提交到版本控制。

## 已确认记忆

### 用户偏好
- 暂无

### 当前学习目标
- 暂无

### 已掌握知识
- 暂无

### 薄弱点/常见误区
- 暂无

### 复习队列
- 暂无

## 待确认草稿记忆

<!-- 草稿格式：- [id: mem_YYYYMMDDHHMMSS_xxxxxxxx] [类别] 内容 -->
- 暂无
"""

CONFIRMED_SECTIONS = [
    "用户偏好",
    "当前学习目标",
    "已掌握知识",
    "薄弱点/常见误区",
    "复习队列",
]

DRAFT_HEADING = "待确认草稿记忆"
DRAFT_PATTERN = re.compile(r"^- \[id: ([^\]]+)\] \[([^\]]+)\] (.+)$")
PLACEHOLDER_LINE = "- 暂无"


@dataclass
class MemoryDraft:
    id: str
    category: str
    content: str


@dataclass
class MemorySnapshot:
    path: str
    confirmed_sections: dict[str, list[str]] = field(default_factory=dict)
    confirmed_markdown: str = ""
    drafts: list[MemoryDraft] = field(default_factory=list)
    raw_markdown: str = ""


class LongTermMemoryStore:
    """Read and update a single Markdown file used as long-term memory."""

    # 同一个进程内多个 LongTermMemoryStore 实例可能指向同一个 memory 文件
    # （比如 web 层和 agent 各持一份）。按解析后的绝对路径共享一把 RLock，
    # 保证跨实例的"读—改—写"也互斥。
    _path_locks: dict[str, threading.RLock] = {}
    _path_locks_guard = threading.Lock()

    @classmethod
    def _lock_for_path(cls, path: Path) -> threading.RLock:
        key = str(path.resolve(strict=False))
        with cls._path_locks_guard:
            lock = cls._path_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                cls._path_locks[key] = lock
            return lock

    def __init__(
        self,
        path: str | Path,
        template_path: str | Path | None = None,
    ):
        self.path = Path(path)
        self.template_path = Path(template_path) if template_path else None
        # 读—改—写整段是非原子的，需要进程内互斥；
        # 跨进程并发不在保护范围（本地单用户场景下不需要）。
        self._lock = self._lock_for_path(self.path)

    def ensure_exists(self) -> Path:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists():
                self.path.write_text(self._template_text(), encoding="utf-8")
            return self.path

    def clear(self) -> MemorySnapshot:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(self._template_text(), encoding="utf-8")
            return self.snapshot()

    def snapshot(self) -> MemorySnapshot:
        with self._lock:
            text = self.read_text()
            sections = {
                section: self._section_lines(text, section)
                for section in CONFIRMED_SECTIONS
            }
            confirmed_markdown = self._confirmed_markdown(sections)
            return MemorySnapshot(
                path=str(self.path),
                confirmed_sections=sections,
                confirmed_markdown=confirmed_markdown,
                drafts=self._drafts(text),
                raw_markdown=text,
            )

    def read_text(self) -> str:
        with self._lock:
            self.ensure_exists()
            return self.path.read_text(encoding="utf-8")

    def add_draft(self, content: str, category: str = "用户偏好") -> MemoryDraft | None:
        content = self._normalize_content(content)
        if not content:
            return None

        normalized_category = self._coerce_category(category)
        if normalized_category is None:
            # 非法类别静默归类会拉低对应 section 的信噪比，直接丢弃。
            return None
        with self._lock:
            snapshot = self.snapshot()
            if self._is_duplicate(content, snapshot):
                return None

            draft = MemoryDraft(
                id=self._new_draft_id(),
                category=normalized_category,
                content=content,
            )
            drafts = [*snapshot.drafts, draft]
            self._write_snapshot(snapshot.confirmed_sections, drafts)
            return draft

    def approve_draft(self, draft_id: str) -> MemoryDraft | None:
        draft_id = (draft_id or "").strip()
        with self._lock:
            snapshot = self.snapshot()
            draft = next(
                (item for item in snapshot.drafts if item.id == draft_id),
                None,
            )
            if draft is None:
                return None

            sections = {
                key: list(value)
                for key, value in snapshot.confirmed_sections.items()
            }
            category = self._normalize_category(draft.category)
            lines = sections.setdefault(category, [])
            if self._normalize_for_compare(draft.content) not in {
                self._normalize_for_compare(line) for line in lines
            }:
                lines.append(draft.content)

            drafts = [item for item in snapshot.drafts if item.id != draft_id]
            self._write_snapshot(sections, drafts)
            return draft

    def discard_draft(self, draft_id: str) -> MemoryDraft | None:
        draft_id = (draft_id or "").strip()
        with self._lock:
            snapshot = self.snapshot()
            draft = next(
                (item for item in snapshot.drafts if item.id == draft_id),
                None,
            )
            if draft is None:
                return None

            drafts = [item for item in snapshot.drafts if item.id != draft_id]
            self._write_snapshot(snapshot.confirmed_sections, drafts)
            return draft

    def _template_text(self) -> str:
        if self.template_path and self.template_path.exists():
            return self.template_path.read_text(encoding="utf-8")
        return DEFAULT_MEMORY_TEMPLATE

    def _write_snapshot(
        self,
        sections: dict[str, list[str]],
        drafts: list[MemoryDraft],
    ):
        lines = [
            "# 长期记忆",
            "",
            "> 本文件用于保存本地学习助手的长期记忆。真实记忆文件属于本地私有数据，不应提交到版本控制。",
            "",
            "## 已确认记忆",
            "",
        ]

        for section in CONFIRMED_SECTIONS:
            lines.append(f"### {section}")
            section_lines = [
                self._normalize_content(item)
                for item in sections.get(section, [])
                if self._normalize_content(item)
            ]
            if section_lines:
                lines.extend(f"- {item}" for item in section_lines)
            else:
                lines.append(PLACEHOLDER_LINE)
            lines.append("")

        lines.extend(
            [
                f"## {DRAFT_HEADING}",
                "",
                "<!-- 草稿格式：- [id: mem_YYYYMMDDHHMMSS_xxxxxxxx] [类别] 内容 -->",
            ]
        )
        if drafts:
            for draft in drafts:
                category = self._normalize_category(draft.category)
                content = self._normalize_content(draft.content)
                if content:
                    lines.append(f"- [id: {draft.id}] [{category}] {content}")
        else:
            lines.append(PLACEHOLDER_LINE)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    def _section_lines(self, text: str, section: str) -> list[str]:
        body = self._extract_h3_body(text, section)
        return self._bullet_lines(body)

    def _drafts(self, text: str) -> list[MemoryDraft]:
        body = self._extract_h2_body(text, DRAFT_HEADING)
        drafts = []
        for line in body.splitlines():
            match = DRAFT_PATTERN.match(line.strip())
            if not match:
                continue
            draft_id, category, content = match.groups()
            content = self._normalize_content(content)
            if content:
                drafts.append(
                    MemoryDraft(
                        id=draft_id.strip(),
                        category=self._normalize_category(category),
                        content=content,
                    )
                )
        return drafts

    def _confirmed_markdown(self, sections: dict[str, list[str]]) -> str:
        lines = []
        for section in CONFIRMED_SECTIONS:
            values = sections.get(section, [])
            if not values:
                continue
            lines.append(f"### {section}")
            lines.extend(f"- {item}" for item in values)
            lines.append("")
        return "\n".join(lines).strip()

    def _extract_h2_body(self, text: str, heading: str) -> str:
        pattern = re.compile(
            rf"^## {re.escape(heading)}\s*\n(?P<body>.*?)(?=^## |\Z)",
            re.MULTILINE | re.DOTALL,
        )
        match = pattern.search(text)
        return match.group("body") if match else ""

    def _extract_h3_body(self, text: str, heading: str) -> str:
        pattern = re.compile(
            rf"^### {re.escape(heading)}\s*\n(?P<body>.*?)(?=^### |^## |\Z)",
            re.MULTILINE | re.DOTALL,
        )
        match = pattern.search(text)
        return match.group("body") if match else ""

    def _bullet_lines(self, body: str) -> list[str]:
        items = []
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line.startswith("- "):
                continue
            content = self._normalize_content(line[2:])
            if not content or content == "暂无":
                continue
            items.append(content)
        return items

    def _is_duplicate(self, content: str, snapshot: MemorySnapshot) -> bool:
        fingerprint = self._normalize_for_compare(content)
        for lines in snapshot.confirmed_sections.values():
            if fingerprint in {self._normalize_for_compare(item) for item in lines}:
                return True
        return fingerprint in {
            self._normalize_for_compare(item.content)
            for item in snapshot.drafts
        }

    def _normalize_content(self, content: str) -> str:
        content = re.sub(r"\s+", " ", str(content or "")).strip()
        content = content.removeprefix("- ").strip()
        return content

    def _normalize_category(self, category: str) -> str:
        """Normalize a category for write paths; falls back to 用户偏好.

        旧解析路径会读取磁盘中已有的 draft 行，那些数据无论是否合法都不应
        丢弃，所以这里仍保留兜底；新增 draft 走 _coerce_category。
        """
        coerced = self._coerce_category(category)
        return coerced or "用户偏好"

    def _coerce_category(self, category: str) -> str | None:
        """Return a valid category or None if it is not a known section."""
        category = str(category or "").strip()
        if not category:
            return None
        if category in CONFIRMED_SECTIONS:
            return category
        normalized = category.replace("／", "/")
        if normalized in CONFIRMED_SECTIONS:
            return normalized
        return None

    def _normalize_for_compare(self, content: str) -> str:
        return re.sub(r"\s+", "", str(content or "").strip().lower())

    def _new_draft_id(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        return f"mem_{timestamp}_{uuid.uuid4().hex[:8]}"
