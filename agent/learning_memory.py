"""Structured learning-state memory store (correct/wrong counts, recency, priority weights)."""

from __future__ import annotations

import json
import math
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from atomic_file import atomic_writer

SHANGHAI = timezone(timedelta(hours=8), "Asia/Shanghai")
VALID_MASTERY = ("weak", "reviewing", "mastered")
MASTERY_LABELS = {
    "weak": "薄弱",
    "reviewing": "复习中",
    "mastered": "已掌握",
}
_STATUS_BOOST = {
    "weak": 0.25,
    "reviewing": 0.05,
    "mastered": -0.25,
}

# Lightweight deterministic patterns for explicit user check-in / correction statements.
_CORRECTION_WEAK_PATTERNS = (
    re.compile(r"(?:误记|记错|搞错).{0,8}(?:掌握|会了?)\s*[「《\"'“]?([^\n，,。！？!?.；;「》\"'”]{2,36})"),
    re.compile(r"(?:其实|实际上)?(?:还?没(?:有)?掌握|还?不会|不太会|总是错|做错了|记错了|不熟(?:悉)?)\s*[「《\"'“]?([^\n，,。！？!?.；;「》\"'”]{2,36})"),
    re.compile(r"^[「《\"'“]?([^\n，,。！？!?.；;「》\"'”]{2,36}?)[」》\"'”]?\s*(?:我|其实|实际上)*\s*(?:还?没(?:有)?掌握|还?不会|不太会|做错了|答错了|记错了|不熟(?:悉)?)"),
)
_MASTERED_PATTERNS = (
    re.compile(r"(?:已经掌握了?|完全掌握了?|已经学会了?|答对了|做对了)\s*[「《\"'“]?([^\n，,。！？!?.；;「》\"'”]{2,36})"),
    re.compile(r"^[「《\"'“]?([^\n，,。！？!?.；;「》\"'”]{2,36}?)[」》\"'”]?\s*(?:我|其实|已经)*\s*(?:已经掌握了?|完全掌握了?|学会了|都会了|答对了|做对了)"),
)
_NOISE_TOPICS = {
    "这个", "那个", "这道题", "这题", "那道题", "上面那个", "刚才那个",
    "它", "它们", "这里", "那里", "这些", "那些", "我", "你", "其实", "其实我", "实际上", "实际上我", "系统",
}
_CLAUSE_SPLIT = re.compile(r"[，,。！？!?\n；;]+")


def _now_shanghai(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(SHANGHAI)
    if now.tzinfo is None:
        return now.replace(tzinfo=SHANGHAI)
    return now.astimezone(SHANGHAI)


def _normalize_topic(topic: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(topic or "")).strip(" ：:，,。！？!?.；;「」《》\"'“”()（）")
    cleaned = re.sub(r"^(?:关于|对于|这个|那个|知识点|词条|概念|系统|我)\s*", "", cleaned).strip()
    cleaned = re.sub(r"(?:我|其实|实际上|还|也|都)+$", "", cleaned).strip()
    return cleaned[:60]


def _topic_key(topic: str) -> str:
    return re.sub(r"\s+", "", _normalize_topic(topic)).lower()


def derive_mastery(correct_count: int, wrong_count: int) -> str:
    c = max(0, int(correct_count))
    w = max(0, int(wrong_count))
    total = c + w
    if w > 0 and (c == 0 or (w / total) >= 0.4):
        return "weak"
    if c >= 2 and total > 0 and (c / total) >= 0.75:
        return "mastered"
    return "reviewing"


def compute_priority_weight(
    correct_count: int,
    wrong_count: int,
    mastery: str,
    last_reviewed_at: str | None,
    *,
    now: datetime | None = None,
) -> float:
    """
    Compute review priority weight in [0.05, 1.0] (higher = more urgent to review).

    Formula:
      error_rate   = (wrong + 0.5) / (correct + wrong + 1.0)
      forgetting   = 1 - exp(-days_since_review / 3.0)
      status_boost = +0.25 (weak) | +0.05 (reviewing) | -0.25 (mastered)
      weight       = clamp(0.65 * error_rate + 0.25 * forgetting + status_boost, 0.05, 1.0)
    """
    c = max(0, int(correct_count))
    w = max(0, int(wrong_count))
    error_rate = (w + 0.5) / (c + w + 1.0)

    days = 0.0
    if last_reviewed_at:
        try:
            reviewed = datetime.fromisoformat(last_reviewed_at)
            if reviewed.tzinfo is None:
                reviewed = reviewed.replace(tzinfo=SHANGHAI)
            delta = (_now_shanghai(now) - reviewed.astimezone(SHANGHAI)).total_seconds()
            days = max(0.0, delta / 86400.0)
        except ValueError:
            days = 0.0
    forgetting = 1.0 - math.exp(-days / 3.0)
    boost = _STATUS_BOOST.get(mastery, 0.05)
    raw = 0.65 * error_rate + 0.25 * forgetting + boost
    if mastery == "weak":
        raw = max(0.65, raw)
    return round(max(0.05, min(1.0, raw)), 3)


def detect_learning_signals(question: str) -> list[dict]:
    """Detect explicit self-report / memory-correction intents from a user message."""
    text = (question or "").strip()
    if not text:
        return []
    clauses = [clause.strip() for clause in _CLAUSE_SPLIT.split(text) if clause.strip()]
    signals: list[dict] = []
    seen: set[str] = set()
    for clause in clauses:
        for pattern in _CORRECTION_WEAK_PATTERNS:
            match = pattern.search(clause)
            if not match:
                continue
            topic = _normalize_topic(match.group(1))
            key = _topic_key(topic)
            if len(key) >= 2 and topic not in _NOISE_TOPICS and key not in seen:
                seen.add(key)
                signals.append({"topic": topic, "outcome": "weak", "note": "对话中主动纠正/标记薄弱"})
            break
    if signals:
        return signals
    for clause in clauses:
        for pattern in _MASTERED_PATTERNS:
            match = pattern.search(clause)
            if not match:
                continue
            topic = _normalize_topic(match.group(1))
            key = _topic_key(topic)
            if len(key) >= 2 and topic not in _NOISE_TOPICS and key not in seen:
                seen.add(key)
                signals.append({"topic": topic, "outcome": "correct", "note": "对话中反馈已掌握/答对"})
            break
    return signals


def learning_memory_path_for(memory_md_path: str | Path) -> Path:
    path = Path(memory_md_path)
    return path.with_name("learning_memory.json")


class LearningMemoryStore:
    """Thread-safe atomic JSON store for structured learning progress & review priority."""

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

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = self._lock_for_path(self.path)

    def _read_raw(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        items = payload.get("items") if isinstance(payload, dict) else None
        return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []

    def _write_raw(self, items: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_writer(self.path, "w", encoding="utf-8") as stream:
            json.dump({"schema": 1, "items": items}, stream, ensure_ascii=False, indent=2)

    @staticmethod
    def _enrich(item: dict, now: datetime | None = None) -> dict:
        c = max(0, int(item.get("correct_count", 0)))
        w = max(0, int(item.get("wrong_count", 0)))
        mastery = item.get("mastery")
        if mastery not in VALID_MASTERY:
            mastery = derive_mastery(c, w)
        last_reviewed = item.get("last_reviewed_at")
        weight = compute_priority_weight(c, w, mastery, last_reviewed, now=now)
        return {
            "id": str(item.get("id") or f"lm_{uuid.uuid4().hex[:10]}"),
            "topic": _normalize_topic(item.get("topic", "")),
            "correct_count": c,
            "wrong_count": w,
            "mastery": mastery,
            "mastery_label": MASTERY_LABELS[mastery],
            "weight": weight,
            "last_reviewed_at": last_reviewed,
            "note": str(item.get("note") or "").strip()[:240],
            "manual_override": bool(item.get("manual_override", False)),
        }

    def list_items(self, *, sort_by_priority: bool = True, now: datetime | None = None) -> list[dict]:
        with self._lock:
            enriched = [self._enrich(item, now=now) for item in self._read_raw() if _normalize_topic(item.get("topic", ""))]
            if sort_by_priority:
                enriched.sort(key=lambda item: (-item["weight"], -item["wrong_count"], item["topic"]))
            return enriched

    def summary(self, *, now: datetime | None = None) -> dict:
        items = self.list_items(sort_by_priority=True, now=now)
        weak_count = sum(1 for i in items if i["mastery"] == "weak")
        reviewing_count = sum(1 for i in items if i["mastery"] == "reviewing")
        mastered_count = sum(1 for i in items if i["mastery"] == "mastered")
        return {
            "total": len(items),
            "weak_count": weak_count,
            "reviewing_count": reviewing_count,
            "mastered_count": mastered_count,
        }

    def top_weak_items(self, limit: int = 5, *, now: datetime | None = None) -> list[dict]:
        items = self.list_items(sort_by_priority=True, now=now)
        prioritized = [item for item in items if item["mastery"] != "mastered"]
        if not prioritized:
            prioritized = items
        return prioritized[: max(1, limit)]

    def record_result(
        self,
        topic: str,
        *,
        outcome: str,
        note: str = "",
        now: datetime | None = None,
    ) -> dict | None:
        cleaned_topic = _normalize_topic(topic)
        if not cleaned_topic:
            return None
        normalized_outcome = (outcome or "").strip().lower()
        if normalized_outcome not in {"correct", "wrong", "weak", "reviewing", "mastered"}:
            raise ValueError("outcome 只支持 correct / wrong / weak / reviewing / mastered")

        timestamp = _now_shanghai(now).isoformat(timespec="seconds")
        key = _topic_key(cleaned_topic)
        with self._lock:
            items = self._read_raw()
            target = next((item for item in items if _topic_key(item.get("topic", "")) == key), None)
            if target is None:
                target = {
                    "id": f"lm_{uuid.uuid4().hex[:10]}",
                    "topic": cleaned_topic,
                    "correct_count": 0,
                    "wrong_count": 0,
                    "mastery": "reviewing",
                    "last_reviewed_at": timestamp,
                    "note": "",
                    "manual_override": False,
                }
                items.append(target)

            c = max(0, int(target.get("correct_count", 0)))
            w = max(0, int(target.get("wrong_count", 0)))
            if normalized_outcome == "correct":
                c += 1
                target["manual_override"] = False
                mastery = derive_mastery(c, w)
            elif normalized_outcome == "wrong":
                w += 1
                target["manual_override"] = False
                mastery = derive_mastery(c, w)
            elif normalized_outcome == "weak":
                w = max(w + 1, 1) if target.get("mastery") != "weak" else max(w, 1)
                target["manual_override"] = True
                mastery = "weak"
            elif normalized_outcome == "mastered":
                c = max(c, 2)
                target["manual_override"] = True
                mastery = "mastered"
            else:
                target["manual_override"] = True
                mastery = "reviewing"

            target["correct_count"] = c
            target["wrong_count"] = w
            target["mastery"] = mastery
            target["last_reviewed_at"] = timestamp
            if note and note.strip():
                target["note"] = note.strip()[:240]
            target["weight"] = compute_priority_weight(c, w, mastery, timestamp, now=now)
            self._write_raw(items)
            return self._enrich(target, now=now)

    def upsert_item(
        self,
        topic: str,
        *,
        mastery: str | None = None,
        correct_count: int = 0,
        wrong_count: int = 0,
        note: str = "",
        now: datetime | None = None,
    ) -> dict:
        cleaned_topic = _normalize_topic(topic)
        if not cleaned_topic:
            raise ValueError("知识点名称不能为空")
        c = max(0, int(correct_count))
        w = max(0, int(wrong_count))
        if mastery is not None:
            mastery = mastery.strip().lower()
            if mastery not in VALID_MASTERY:
                raise ValueError("mastery 只支持 weak / reviewing / mastered")
            manual_override = True
        else:
            mastery = derive_mastery(c, w)
            manual_override = False

        timestamp = _now_shanghai(now).isoformat(timespec="seconds")
        key = _topic_key(cleaned_topic)
        with self._lock:
            items = self._read_raw()
            target = next((item for item in items if _topic_key(item.get("topic", "")) == key), None)
            if target is None:
                target = {"id": f"lm_{uuid.uuid4().hex[:10]}"}
                items.append(target)
            target.update(
                {
                    "topic": cleaned_topic,
                    "correct_count": c,
                    "wrong_count": w,
                    "mastery": mastery,
                    "last_reviewed_at": timestamp,
                    "note": str(note or "").strip()[:240],
                    "manual_override": manual_override,
                    "weight": compute_priority_weight(c, w, mastery, timestamp, now=now),
                }
            )
            self._write_raw(items)
            return self._enrich(target, now=now)

    def correct_item(
        self,
        item_id: str,
        *,
        topic: str | None = None,
        mastery: str | None = None,
        correct_count: int | None = None,
        wrong_count: int | None = None,
        note: str | None = None,
        now: datetime | None = None,
    ) -> dict | None:
        item_id = (item_id or "").strip()
        with self._lock:
            items = self._read_raw()
            target = next((item for item in items if item.get("id") == item_id), None)
            if target is None:
                return None

            if topic is not None:
                cleaned = _normalize_topic(topic)
                if not cleaned:
                    raise ValueError("知识点名称不能为空")
                target["topic"] = cleaned
            if correct_count is not None:
                target["correct_count"] = max(0, int(correct_count))
            if wrong_count is not None:
                target["wrong_count"] = max(0, int(wrong_count))
            if note is not None:
                target["note"] = str(note).strip()[:240]

            c = max(0, int(target.get("correct_count", 0)))
            w = max(0, int(target.get("wrong_count", 0)))
            if mastery is not None:
                normalized = mastery.strip().lower()
                if normalized not in VALID_MASTERY:
                    raise ValueError("mastery 只支持 weak / reviewing / mastered")
                target["mastery"] = normalized
                target["manual_override"] = True
            elif correct_count is not None or wrong_count is not None:
                target["mastery"] = derive_mastery(c, w)
                target["manual_override"] = False

            timestamp = _now_shanghai(now).isoformat(timespec="seconds")
            target["last_reviewed_at"] = timestamp
            target["weight"] = compute_priority_weight(c, w, target["mastery"], timestamp, now=now)
            self._write_raw(items)
            return self._enrich(target, now=now)

    def delete_item(self, item_id: str) -> bool:
        item_id = (item_id or "").strip()
        with self._lock:
            items = self._read_raw()
            remaining = [item for item in items if item.get("id") != item_id]
            if len(remaining) == len(items):
                return False
            self._write_raw(remaining)
            return True

    def clear(self) -> None:
        with self._lock:
            if self.path.exists():
                self._write_raw([])

    def format_prompt_context(self, limit: int = 6, *, now: datetime | None = None) -> str:
        items = self.list_items(sort_by_priority=True, now=now)
        if not items:
            return ""
        priority_items = [item for item in items if item["mastery"] != "mastered"][:limit]
        mastered_items = [item for item in items if item["mastery"] == "mastered"][:limit]

        lines = ["<结构化学习记忆（按薄弱权重降序）>"]
        if priority_items:
            lines.append("【需优先复习/薄弱知识点】")
            for item in priority_items:
                date_str = (item["last_reviewed_at"] or "")[:10] or "未知"
                note_part = f" | 备注: {item['note']}" if item["note"] else ""
                lines.append(
                    f"- {item['topic']} [{item['mastery_label']}] "
                    f"(对 {item['correct_count']} 次 / 错 {item['wrong_count']} 次 / "
                    f"复习权重 {item['weight']:.2f} / 最近复习 {date_str}){note_part}"
                )
        if mastered_items:
            names = "、".join(item["topic"] for item in mastered_items)
            lines.append(f"【已掌握知识点（无需重复基础概念）】{names}")
        lines.append(
            "使用原则：当用户请求复习、出题或学习建议时，优先调取并围绕上述权重最高的【薄弱/复习中】知识点展开；"
            "若用户纠正某知识点的掌握情况，须以用户的最新反馈为准。"
        )
        lines.append("</结构化学习记忆（按薄弱权重降序）>")
        return "\n".join(lines)
