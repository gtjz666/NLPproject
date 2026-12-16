"""End-to-end verification tests for Library Agent (A.5/A.3/C.1) and Structured Learning Memory (B.1)."""

import json
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import config
from agent.learning_memory import (
    LearningMemoryStore,
    compute_priority_weight,
    detect_learning_signals,
    learning_memory_path_for,
)
from agent.library.dialog import LibraryAgent
from agent.library.tools import SHANGHAI, LibraryTools
from agent.long_term_memory import LongTermMemoryStore
from agent.study_agent import StudyAgent
from tests.test_library_agent import ScriptedModel, model_call
from web.app import WebState, app, reset_state_for_tests
from web.local_setup import setup_router


class RecordingChatProvider:
    def __init__(self, reply="好的，我们从薄弱点开始复习。", extractor_reply="[]"):
        self.reply = reply
        self.extractor_reply = extractor_reply
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append(messages)
        system_text = messages[0].get("content", "") if messages else ""
        if "长期记忆草稿提取器" in system_text:
            return self.extractor_reply
        return self.reply

    def embed(self, texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]


class LibraryAgentEnhancementTest(unittest.TestCase):
    def setUp(self):
        self.tools = LibraryTools()
        self.day_now = datetime(2026, 12, 14, 10, 0, tzinfo=SHANGHAI)
        self.night_now = datetime(2026, 12, 14, 23, 30, tzinfo=SHANGHAI)

    def test_tolerant_parameter_normalization_and_aliases(self):
        # String floor, Chinese floor, room with suffix, int room, 1-digit hour, colloquial alias
        norm, res = self.tools.call(
            "query_seat_availability",
            {
                "library": "钱馆",
                "floor": "三楼",
                "room": "301 阅览室",
                "date": "2026-12-15",
                "start": "9:00",
                "end": "11:30",
            },
            self.day_now,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(norm["library"], "qian")
        self.assertEqual(norm["floor"], 3)
        self.assertEqual(norm["room"], "301")
        self.assertEqual(norm["start"], "09:00")
        self.assertEqual(norm["end"], "11:30")

        norm2, res2 = self.tools.call(
            "query_seat_availability",
            {"library": "本部", "floor": "2", "room": 201},
            self.day_now,
        )
        self.assertTrue(res2["ok"])
        self.assertEqual(norm2["library"], "baoshan")
        self.assertEqual(norm2["floor"], 2)
        self.assertEqual(norm2["room"], "201")

    def test_night_closed_hours_returns_friendly_clarify_and_preserves_followup(self):
        model = ScriptedModel(
            model_call("query_seat_availability", {"library": "qian", "floor": 3}),
            "当前闭馆。",
            model_call(
                "query_seat_availability",
                {"library": "qian", "floor": 3, "date": "2026-12-15", "start": "14:00", "end": "16:00"},
                "call-two",
            ),
            "明天下午两点到四点 301 可预约 001、004（模拟数据）。",
        )
        agent = LibraryAgent(model, clock=lambda: self.night_now)
        first = agent.ask("钱伟长馆三楼现在有空位吗？")
        self.assertEqual(first["status"], "clarify")
        self.assertIn("闭馆", first["answer"])
        self.assertIn("08:00–22:00", first["answer"])
        self.assertTrue(agent.pending)

        second = agent.ask("那明天下午两点到四点呢？")
        self.assertEqual(second["status"], "answered")
        # Prior closed-hours turn was carried in pending so the model had full context
        self.assertIn("钱伟长馆三楼现在有空位吗？", [m["content"] for m in model.requests[2][0] if m["role"] == "user"])

    def test_invalid_floor_remembers_context_for_immediate_correction(self):
        model = ScriptedModel(
            model_call("query_seat_availability", {"library": "qian", "floor": 9}),
            "没有九楼。",
            model_call("query_seat_availability", {"library": "qian", "floor": 3}, "call-two"),
            "钱伟长馆三楼当前有模拟空位。",
        )
        agent = LibraryAgent(model, clock=lambda: self.day_now)
        err = agent.ask("钱伟长馆九楼现在有空位吗？")
        self.assertEqual(err["status"], "error")
        self.assertIn("2楼或3楼", err["answer"])
        self.assertTrue(agent.pending)

        ok = agent.ask("那三楼呢？")
        self.assertEqual(ok["status"], "answered")

    def test_unprefixed_clarification_question_preserves_context(self):
        model = ScriptedModel(
            "请问您想查询宝山校本部图书馆还是钱伟长图书馆？",
            model_call("query_seat_availability", {"library": "qian", "floor": 3}),
            "钱伟长馆三楼有空位。",
        )
        agent = LibraryAgent(model, clock=lambda: self.day_now)
        first = agent.ask("三楼有空位吗？")
        self.assertEqual(first["status"], "clarify")
        self.assertIn("宝山校本部", first["answer"])
        self.assertTrue(agent.pending)
        second = agent.ask("钱伟长馆")
        self.assertEqual(second["status"], "answered")

    def test_setup_accepts_any_loopback_port_and_auto_configures_local_embedding(self):
        state = WebState()
        mini_app = FastAPI()
        mini_app.include_router(setup_router(state))
        client = TestClient(mini_app)

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(config, "__file__", str(Path(temp) / "config.py")), \
             patch.multiple(
                 config,
                 OPENAI_API_KEY="",
                 PROVIDER="gemini",
                 OPENAI_BASE_URL="https://api.deepseek.com",
                 OPENAI_MODEL="gpt-4o",
                 EMBEDDING_PROVIDER="gemini",
                 GEMINI_API_KEY="",
             ), \
             patch("web.local_setup.OpenAI") as factory:
            factory.return_value.__enter__.return_value.models.list.return_value.data = [
                SimpleNamespace(id="deepseek-chat"),
                SimpleNamespace(id="deepseek-reasoner"),
            ]
            res = client.post(
                "/api/setup/deepseek",
                json={"api_key": "sk-test-valid-key"},
                headers={"Origin": "http://127.0.0.1:8088"},
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["model"], "deepseek-chat")
            self.assertEqual(config.EMBEDDING_PROVIDER, "local")
            env_text = (Path(temp) / ".env").read_text(encoding="utf-8")
            self.assertIn("EMBEDDING_PROVIDER", env_text)
            self.assertIn("deepseek-chat", env_text)


class StructuredLearningMemoryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / ".test_tmp" / "learning_memory_demo"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.md_path = self.root / "memory.md"
        self.json_path = learning_memory_path_for(self.md_path)

    def tearDown(self):
        shutil.rmtree(self.root.parent, ignore_errors=True)

    def test_persistence_priority_weights_and_forgetting_decay(self):
        t0 = datetime(2026, 12, 10, 10, 0, tzinfo=SHANGHAI)
        t_later = t0 + timedelta(days=5)

        store = LearningMemoryStore(self.json_path)
        store.record_result("循环队列队满判断", outcome="wrong", note="忘记少用一个空间", now=t0)
        store.record_result("循环队列队满判断", outcome="wrong", now=t0)
        store.record_result("二叉树遍历", outcome="correct", now=t0)
        store.record_result("顺序表", outcome="correct", now=t0)
        store.record_result("顺序表", outcome="correct", now=t0)

        # Cross-session reload
        reloaded = LearningMemoryStore(self.json_path)
        items = reloaded.list_items(sort_by_priority=True, now=t0)
        self.assertEqual([i["topic"] for i in items], ["循环队列队满判断", "二叉树遍历", "顺序表"])
        self.assertEqual(items[0]["mastery"], "weak")
        self.assertEqual(items[1]["mastery"], "reviewing")
        self.assertEqual(items[2]["mastery"], "mastered")
        self.assertGreater(items[0]["weight"], items[1]["weight"])
        self.assertGreater(items[1]["weight"], items[2]["weight"])

        # Forgetting decay increases weight after 5 days
        w_t0 = compute_priority_weight(1, 0, "reviewing", t0.isoformat(), now=t0)
        w_t5 = compute_priority_weight(1, 0, "reviewing", t0.isoformat(), now=t_later)
        self.assertGreater(w_t5, w_t0)

    def test_memory_correction_and_dialogue_signal_detection(self):
        signals = detect_learning_signals("系统误记我已掌握快速排序，其实我还没掌握。")
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0]["topic"], "快速排序")
        self.assertEqual(signals[0]["outcome"], "weak")

        store = LearningMemoryStore(self.json_path)
        item = store.upsert_item("快速排序", mastery="mastered", correct_count=3, wrong_count=0)
        self.assertEqual(item["mastery"], "mastered")

        # Correct mistaken mastered status back to weak
        corrected = store.correct_item(item["id"], mastery="weak", wrong_count=2, note="分区边界经常写错")
        self.assertEqual(corrected["mastery"], "weak")
        self.assertEqual(corrected["wrong_count"], 2)
        self.assertGreater(corrected["weight"], 0.6)

    def test_with_vs_without_memory_toggle_and_auto_extraction(self):
        provider = RecordingChatProvider(
            reply="收到，我们先重点复习循环队列队满判断。",
            extractor_reply=json.dumps(
                [
                    {
                        "category": "薄弱点/常见误区",
                        "content": "用户对哈夫曼树带权路径长度计算不熟。",
                        "topic": "哈夫曼树WPL",
                        "outcome": "wrong",
                    }
                ],
                ensure_ascii=False,
            ),
        )
        with patch("agent.study_agent.create_provider", return_value=provider):
            agent = StudyAgent(long_term_memory_path=str(self.md_path))
        agent.set_memory_enabled(False)
        agent.set_long_term_memory_enabled(True)
        agent.long_term_memory = LongTermMemoryStore(self.md_path)
        agent.learning_memory.record_result("循环队列队满判断", outcome="wrong", note="易错")
        agent.learning_memory.record_result("顺序表", outcome="mastered")

        # 1. With long-term memory ON -> prompt injects weak point first
        agent.ask("请给我安排今天的复习重点", use_rag=False)
        prompt_with_memory = provider.calls[0][-1]["content"]
        self.assertIn("循环队列队满判断", prompt_with_memory)
        self.assertIn("需优先复习/薄弱知识点", prompt_with_memory)
        self.assertIn("已掌握知识点", prompt_with_memory)

        # Auto extraction also recorded "哈夫曼树WPL" into structured learning memory
        topics = [i["topic"] for i in agent.learning_memory.list_items()]
        self.assertIn("哈夫曼树WPL", topics)

        # 2. Dialogue self-correction updates structured memory directly
        agent.ask("顺序表我其实还没掌握", use_rag=False)
        seq_item = next(i for i in agent.learning_memory.list_items() if i["topic"] == "顺序表")
        self.assertEqual(seq_item["mastery"], "weak")

        # 3. With long-term memory OFF -> prompt injects NO memory, but saved data remains intact
        agent.set_long_term_memory_enabled(False)
        calls_before = len(provider.calls)
        agent.ask("请给我安排今天的复习重点", use_rag=False)
        prompt_without_memory = provider.calls[calls_before][-1]["content"]
        self.assertNotIn("循环队列队满判断", prompt_without_memory)
        self.assertNotIn("结构化学习记忆", prompt_without_memory)
        # Re-enabling restores persisted items
        agent.set_long_term_memory_enabled(True)
        self.assertGreaterEqual(len(agent.learning_memory.list_items()), 2)

    def test_web_api_learning_memory_crud_and_runtime_toggle(self):
        reset_state_for_tests()
        self.addCleanup(reset_state_for_tests)
        provider = RecordingChatProvider()
        with (
            patch("web.app.validate_runtime_config", return_value=[]),
            patch("web.app.LONG_TERM_MEMORY_ENABLED", True),
            patch("web.app.LONG_TERM_MEMORY_PATH", str(self.md_path)),
            patch("agent.study_agent.create_provider", return_value=provider),
            patch("agent.study_agent.LONG_TERM_MEMORY_PATH", str(self.md_path)),
        ):
            client = TestClient(app)
            # Create weak item
            created = client.post(
                "/api/memory/items",
                json={"topic": "递归与栈", "outcome": "wrong", "note": "调用栈容易画反"},
            )
            self.assertEqual(created.status_code, 201)
            item_id = created.json()["item"]["id"]
            self.assertEqual(created.json()["item"]["mastery"], "weak")

            # Review correct twice -> promotes to reviewing / mastered
            reviewed = client.post(f"/api/memory/items/{item_id}/review", json={"outcome": "correct"})
            self.assertEqual(reviewed.status_code, 200)
            self.assertEqual(reviewed.json()["item"]["correct_count"], 1)

            # Manual correction
            corrected = client.patch(
                f"/api/memory/items/{item_id}",
                json={"mastery": "weak", "wrong_count": 3, "note": "人工纠错：仍需强化"},
            )
            self.assertEqual(corrected.status_code, 200)
            self.assertEqual(corrected.json()["item"]["mastery"], "weak")
            self.assertEqual(corrected.json()["item"]["wrong_count"], 3)

            # Toggle long_term_memory_enabled OFF via /api/session/settings
            off = client.patch("/api/session/settings", json={"long_term_memory_enabled": False})
            self.assertEqual(off.status_code, 200)
            self.assertFalse(off.json()["runtime_status"]["long_term_memory_enabled"])
            self.assertFalse(client.get("/api/memory").json()["enabled"])

            # Toggle back ON -> persisted item is still there
            on = client.patch("/api/session/settings", json={"long_term_memory_enabled": True})
            self.assertEqual(on.status_code, 200)
            mem = client.get("/api/memory").json()
            self.assertTrue(mem["enabled"])
            self.assertEqual(len(mem["learning_items"]), 1)

            # Delete item
            deleted = client.delete(f"/api/memory/items/{item_id}")
            self.assertEqual(deleted.status_code, 200)
            self.assertEqual(deleted.json()["memory"]["learning_items"], [])


if __name__ == "__main__":
    unittest.main()
