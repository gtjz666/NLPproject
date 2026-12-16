import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.long_term_memory import LongTermMemoryStore
from agent.study_agent import AgentResponse, StudyAgent


class FakeProvider:
    def __init__(self):
        self.calls = []
        self.answer_reply = "mock-answer"
        self.summary_reply = "学习目标: 巩固PN结。已讲知识点: 结电容与扩散电流。未解决问题: 温度影响。"
        self.memory_reply = "[]"

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        system_text = messages[0]["content"] if messages else ""
        user_text = messages[-1]["content"] if messages else ""

        if "长期记忆草稿提取器" in system_text:
            return self.memory_reply

        if "你负责压缩较早的对话上下文" in system_text:
            return self.summary_reply

        if "任务：根据用户问题对候选资料进行相关性重排" in user_text:
            return '{"indices": [2, 0, 1]}'

        return self.answer_reply


class FakeEmbedder:
    def embed_query(self, query):
        del query
        return [0.1, 0.2, 0.3]


class RecordingEmbedder:
    def __init__(self):
        self.queries = []

    def embed_query(self, query):
        self.queries.append(query)
        return [0.1, 0.2, 0.3]


class FakeVectorDB:
    def __init__(self, results):
        self.results = results

    def query(self, query_embedding, top_k=5):
        del query_embedding
        return self.results[:top_k]


class BrokenVectorDB:
    def query(self, query_embedding, top_k=5):
        del query_embedding, top_k
        raise RuntimeError("vector db unavailable")


class BrokenReranker:
    def rerank(self, query, candidates, top_k):
        del query, candidates, top_k
        raise RuntimeError("rerank unavailable")


class FailingProvider:
    def chat(self, messages, **kwargs):
        del messages, kwargs
        raise RuntimeError("provider unavailable")


class StudyAgentFeaturesTest(unittest.TestCase):
    def _create_agent(self, provider):
        with patch("agent.study_agent.create_provider", return_value=provider):
            agent = StudyAgent(system_prompt_path="__missing_system_prompt__.txt")
        agent._embedder = FakeEmbedder()
        agent.rerank_backend = "llm"
        agent.long_term_memory_enabled = False
        agent.long_term_memory = None
        return agent

    def _enable_long_term_memory(self, agent, name="study-agent-memory"):
        root = Path.cwd() / ".test_tmp" / name
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(root.parent, ignore_errors=True))
        store = LongTermMemoryStore(root / "memory.md")
        agent.long_term_memory_enabled = True
        agent.long_term_memory = store
        agent.long_term_memory_draft_max_tokens = 200
        store.clear()
        return store

    def test_low_confidence_advisory_injects_notice(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.memory_enabled = False
        agent.relevance_threshold = 0.9
        agent.set_low_confidence_mode("advisory")
        agent.set_low_confidence_allow_general(True)

        agent._vector_db = FakeVectorDB(
            [
                {
                    "content": "这段内容相关性较弱",
                    "source": "doc-a.pdf",
                    "score": 0.12,
                }
            ]
        )

        answer = agent.ask("什么是PN结？", use_rag=True)
        self.assertEqual(answer, "该回答未经过私有知识库校验。\n\nmock-answer")

        prompt = provider.calls[-1][0][-1]["content"]
        self.assertIn("未检索到高相关度资料", prompt)
        self.assertIn("未经过私有知识库校验", prompt)

    def test_ask_with_metadata_returns_structured_success(self):
        provider = FakeProvider()
        provider.answer_reply = "PN结由P型和N型半导体接触形成。[1]"
        agent = self._create_agent(provider)
        agent.memory_enabled = False
        agent.relevance_threshold = 0.2
        agent._vector_db = FakeVectorDB(
            [
                {
                    "content": "PN结由P型和N型半导体接触形成。",
                    "source": "doc-a.pdf",
                    "score": 0.82,
                    "metadata": {
                        "source": "doc-a.pdf",
                        "page_no": 2,
                        "content_type": "text",
                        "chunk_index": 4,
                        "score": 0.82,
                    },
                }
            ]
        )

        response = agent.ask_with_metadata("什么是PN结？", use_rag=True)

        self.assertIsInstance(response, AgentResponse)
        self.assertEqual(response.answer, provider.answer_reply)
        self.assertEqual(response.status, "cited")
        self.assertTrue(response.used_rag)
        self.assertFalse(response.retrieval_failed)
        self.assertFalse(response.low_confidence)
        self.assertIsNone(response.error)
        self.assertEqual(response.citations[0]["source"], "doc-a.pdf")
        self.assertEqual(response.citations[0]["page_no"], 2)
        self.assertEqual(response.citations[0]["content_type"], "text")
        self.assertEqual(response.citations[0]["chunk_index"], 4)
        self.assertEqual(response.citations[0]["score"], 0.82)

    def test_ask_with_image_attachment_only_sends_image_for_current_turn(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.set_memory_enabled(True)
        attachment = {
            "filename": "plot.png",
            "mime_type": "image/png",
            "data_base64": "cG5n",
        }

        response = agent.ask_with_metadata(
            "解释这张图",
            use_rag=False,
            attachments=[attachment],
        )

        self.assertEqual(response.answer, "mock-answer")
        user_content = provider.calls[-1][0][-1]["content"]
        self.assertIsInstance(user_content, list)
        self.assertEqual(user_content[0]["type"], "text")
        self.assertEqual(user_content[1]["type"], "image")
        self.assertEqual(user_content[1]["filename"], "plot.png")
        self.assertEqual(agent.get_history()[-2]["content"], "解释这张图")
        self.assertIsInstance(agent.get_history()[-2]["content"], str)

    def test_rag_retrieval_uses_text_question_when_attachment_present(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.memory_enabled = False
        embedder = RecordingEmbedder()
        agent._embedder = embedder
        agent._vector_db = FakeVectorDB(
            [{"content": "图像题说明", "source": "doc.txt", "score": 0.8}]
        )

        agent.ask_with_metadata(
            "这张图对应哪个实验？",
            use_rag=True,
            attachments=[
                {
                    "filename": "photo.jpg",
                    "mime_type": "image/jpeg",
                    "data_base64": "anBn",
                }
            ],
        )

        self.assertEqual(embedder.queries, ["这张图对应哪个实验？"])
        self.assertIsInstance(provider.calls[-1][0][-1]["content"], list)

    def test_ask_remains_string_only(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.memory_enabled = False

        answer = agent.ask("hello", use_rag=False)

        self.assertEqual(answer, "mock-answer")
        self.assertIsInstance(answer, str)

    def test_low_confidence_strict_injects_strict_notice(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.memory_enabled = False
        agent.relevance_threshold = 0.8
        agent.set_low_confidence_mode("strict")

        agent._vector_db = FakeVectorDB(
            [
                {
                    "content": "相关性不够",
                    "source": "doc-b.pdf",
                    "score": 0.11,
                }
            ]
        )

        agent.ask("解释雪崩击穿", use_rag=True)
        prompt = provider.calls[-1][0][-1]["content"]

        self.assertIn("本次检索分数较低", prompt)
        self.assertIn("严格模式", prompt)
        self.assertIn("禁止基于通用知识展开作答", prompt)

    def test_strict_with_no_results_does_not_call_provider(self):
        provider = FakeProvider()
        provider.answer_reply = "考试在周五。[9]"
        agent = self._create_agent(provider)
        agent.set_low_confidence_mode("strict")
        agent._vector_db = FakeVectorDB([])

        response = agent.ask_with_metadata("考试在哪一天？")

        self.assertEqual(response.status, "insufficient_evidence")
        self.assertEqual(response.citations, [])
        self.assertEqual(provider.calls, [])

    def test_duplicate_retrieval_uses_stable_ids_for_used_sources(self):
        provider = FakeProvider()
        provider.answer_reply = "栈使用后进先出规则。[2]"
        agent = self._create_agent(provider)
        agent.set_low_confidence_mode("strict")
        first = {"content": "队列先进先出", "source": "queue.pdf", "score": 0.9}
        second = {"content": "栈使用后进先出规则。", "source": "stack.pdf", "score": 0.9}
        agent._vector_db = FakeVectorDB([first, first, second])

        response = agent.ask_with_metadata("栈有怎样的规则？")

        self.assertIn("[2] 来源: stack.pdf", provider.calls[0][0][-1]["content"])
        self.assertEqual([(item["id"], item["source"]) for item in response.citations], [(2, "stack.pdf")])

    def test_rerank_failure_falls_back_to_vector_order(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.memory_enabled = False
        agent.set_rerank_enabled(True)
        agent._reranker = BrokenReranker()

        vector_results = [
            {"content": "A", "source": "a", "score": 0.9},
            {"content": "B", "source": "b", "score": 0.8},
            {"content": "C", "source": "c", "score": 0.7},
        ]
        agent._vector_db = FakeVectorDB(vector_results)

        results = agent._retrieve_context("test", top_k=2)
        self.assertEqual([item["content"] for item in results], ["A", "B"])
        self.assertTrue(agent._last_retrieval_state["rerank_degraded"])

    def test_rerank_success_reorders_candidates(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.memory_enabled = False
        agent.set_rerank_enabled(True)

        vector_results = [
            {"content": "A", "source": "a", "score": 0.91},
            {"content": "B", "source": "b", "score": 0.90},
            {"content": "C", "source": "c", "score": 0.89},
        ]
        agent._vector_db = FakeVectorDB(vector_results)

        results = agent._retrieve_context("test", top_k=2)
        self.assertEqual([item["content"] for item in results], ["C", "A"])
        self.assertFalse(agent._last_retrieval_state["rerank_degraded"])

    def test_rolling_context_keeps_sixteen_turns_and_reaches_plain_and_rag_chat(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.set_memory_enabled(True)
        agent.memory_max_turns = 16
        for number in range(1, 17):
            agent.ask(f"问题-{number:02d}", use_rag=False)
        self.assertEqual(len(provider.calls), 16)
        self.assertFalse(agent.memory_summary)
        agent.ask("问题-17", use_rag=False)
        self.assertEqual(len(provider.calls), 18)
        compression = provider.calls[-1][0][-1]["content"]
        self.assertIn("问题-01", compression)
        self.assertNotIn("问题-02", compression)
        self.assertEqual(agent.get_runtime_status()["history_turns"], 16)
        self.assertEqual(agent.get_history()[0]["content"], "问题-02")

        for use_rag, oldest in ((False, "问题-02"), (True, "问题-03")):
            if use_rag:
                provider.answer_reply = "课程内容继续讨论。[1]"
                agent._vector_db = FakeVectorDB([{
                    "content": "课程内容继续讨论。", "source": "notes.txt", "score": 0.9,
                }])
            agent.ask("继续", use_rag=use_rag)
            answer_call, compress_call = provider.calls[-2:]
            messages = answer_call[0]
            self.assertEqual(len(messages), 33)
            self.assertEqual(messages[0]["content"], oldest)
            self.assertIn(provider.summary_reply, messages[-1]["content"])
            self.assertIn(provider.summary_reply, compress_call[0][-1]["content"])
            self.assertIn(oldest, compress_call[0][-1]["content"])

        agent.reset()
        self.assertEqual(agent.memory_summary, "")
        self.assertEqual(agent.get_history(), [])

    def test_disabling_conversation_clears_context_and_reenable_starts_fresh(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.system_prompt = "系统指令"
        agent.reset()
        agent.set_memory_enabled(True)
        agent.memory_max_turns = 1
        agent.ask("旧问题", use_rag=False)
        agent.ask("上一轮", use_rag=False)
        self.assertTrue(agent.memory_summary)
        agent.set_memory_enabled(False)
        for question in ("独立问题一", "独立问题二"):
            agent.ask(question, use_rag=False)
            self.assertEqual([m["content"] for m in provider.calls[-1][0]], ["系统指令", question])
        self.assertEqual(agent.get_runtime_status()["history_turns"], 0)
        self.assertFalse(agent.memory_summary)
        agent.set_memory_enabled(True)
        agent.ask("重新开始", use_rag=False)
        self.assertEqual([m["content"] for m in provider.calls[-1][0]], ["系统指令", "重新开始"])

    def test_follow_up_retrieves_course_evidence_using_last_user_topic(self):
        class QueryAwareDB:
            def retrieve(self, query, *args, **kwargs):
                if "二叉搜索树" in query and "复杂度" in query:
                    return [{
                        "content": "二叉搜索树查询的最坏时间复杂度是 O(n)。",
                        "source": "二叉搜索树.pdf",
                        "score": 0.95,
                    }], True
                return [], True

        provider = FakeProvider()
        provider.answer_reply = "二叉搜索树查询的最坏时间复杂度是 O(n)。[1]"
        agent = self._create_agent(provider)
        agent._embedder = RecordingEmbedder()
        agent._vector_db = QueryAwareDB()
        agent.set_low_confidence_mode("strict")
        question = "它的查询复杂度呢？"

        agent.set_memory_enabled(False)
        agent.ask("什么是二叉搜索树？")
        without_memory = agent.ask_with_metadata(question)
        self.assertEqual(without_memory.status, "insufficient_evidence")
        self.assertEqual(agent._embedder.queries[-1], question)

        agent.set_memory_enabled(True)
        first = agent.ask_with_metadata("什么是二叉搜索树？")
        self.assertEqual(first.status, "insufficient_evidence")
        result = agent.ask_with_metadata(question)
        self.assertEqual(result.status, "cited")
        self.assertEqual(result.citations[0]["source"], "二叉搜索树.pdf")
        self.assertEqual(agent._embedder.queries[-1], f"{question}\n什么是二叉搜索树？")
        self.assertEqual(agent.get_history()[0]["content"], question)
        self.assertEqual(len(provider.calls), 1)

    def test_chained_followups_keep_subject_after_older_turns_are_summarized(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.set_memory_enabled(True)
        agent.memory_max_turns = 1
        agent.set_low_confidence_mode("strict")
        agent._embedder = RecordingEmbedder()
        agent._vector_db = FakeVectorDB([])

        topic = "请讲解栈的基本操作"
        agent.ask(topic, use_rag=False)
        for question in ("再举个例子", "继续讲", "谢谢"):
            agent.ask(question, use_rag=False)
        self.assertEqual(agent.get_history()[0]["content"], "谢谢")
        self.assertTrue(agent.memory_summary)
        agent.ask("时间复杂度呢？")
        self.assertEqual(agent._embedder.queries[-1], f"时间复杂度呢？\n{topic}")

    def test_topics_do_not_leak_across_new_questions_reset_or_other_assistants(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        other = self._create_agent(provider)
        for assistant in (agent, other):
            assistant.set_memory_enabled(True)
            assistant.set_low_confidence_mode("strict")
            assistant._embedder = RecordingEmbedder()
            assistant._vector_db = FakeVectorDB([])

        agent.ask("什么是快速排序？")
        standalone = "散列表如何处理冲突？"
        agent.ask(standalone)
        self.assertEqual(agent._embedder.queries[-1], standalone)

        follow_up = "它的时间复杂度呢？"
        agent.ask(follow_up)
        self.assertEqual(agent._embedder.queries[-1], f"{follow_up}\n{standalone}")
        other.ask(follow_up)
        self.assertEqual(other._embedder.queries[-1], follow_up)

        agent.ask("换个话题")
        agent.ask(follow_up)
        self.assertEqual(agent._embedder.queries[-1], follow_up)
        agent.ask(standalone)
        agent.reset()
        agent.ask(follow_up)
        self.assertEqual(agent._embedder.queries[-1], follow_up)
        agent.ask(standalone)
        agent.set_memory_enabled(False)
        agent.set_memory_enabled(True)
        agent.ask(follow_up)
        self.assertEqual(agent._embedder.queries[-1], follow_up)

    def test_failed_or_empty_compression_keeps_bounded_context_and_recent_turn(self):
        for result in (RuntimeError("offline failure"), "", {"unexpected": "payload"}):
            with self.subTest(result=result):
                provider = FakeProvider()
                agent = self._create_agent(provider)
                agent.set_memory_enabled(True)
                agent.memory_max_turns = 1
                agent.memory_summary_max_chars = 80
                agent.ask("早期数值=8kHz", use_rag=False)
                with patch.object(provider, "chat", side_effect=["新答案", result]):
                    self.assertEqual(agent.ask("新问题", use_rag=False), "新答案")
                self.assertIn("8kHz", agent.memory_summary)
                self.assertLessEqual(len(agent.memory_summary), 80)
                self.assertEqual([m["content"] for m in agent.get_history()], ["新问题", "新答案"])

    def test_long_term_memory_is_injected_with_tentative_drafts(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.memory_enabled = False
        store = self._enable_long_term_memory(agent, "long-memory-inject")

        confirmed = store.add_draft("用户正在学习 PN 结。", "当前学习目标")
        store.approve_draft(confirmed.id)
        store.add_draft("用户可能偏好图示解释。", "用户偏好")

        agent.ask("继续讲", use_rag=False)

        prompt = provider.calls[0][0][-1]["content"]
        self.assertIn("<已确认长期记忆>", prompt)
        self.assertIn("用户正在学习 PN 结。", prompt)
        self.assertIn("<待确认长期记忆草稿>", prompt)
        self.assertIn("用户可能偏好图示解释。", prompt)
        self.assertIn("不能当作已确认事实", prompt)

    def test_successful_answer_generates_long_term_memory_draft(self):
        provider = FakeProvider()
        provider.memory_reply = (
            '[{"category": "当前学习目标", "content": "用户正在复习采样定理。"}]'
        )
        agent = self._create_agent(provider)
        agent.memory_enabled = False
        store = self._enable_long_term_memory(agent, "long-memory-draft")

        agent.ask("我想复习采样定理", use_rag=False)

        drafts = store.snapshot().drafts
        self.assertEqual(len(drafts), 1)
        self.assertEqual(drafts[0].category, "当前学习目标")
        self.assertEqual(drafts[0].content, "用户正在复习采样定理。")

    def test_failed_long_term_draft_write_still_returns_answer(self):
        provider = FakeProvider()
        provider.memory_reply = (
            '[{"category": "当前学习目标", "content": "用户正在复习采样定理。"}]'
        )
        agent = self._create_agent(provider)
        agent.set_memory_enabled(True)
        store = self._enable_long_term_memory(agent, "long-memory-unwritable")

        with patch.object(store, "add_draft", side_effect=OSError("disk unavailable")):
            result = agent.ask_with_metadata("我想复习采样定理", use_rag=False)
        self.assertEqual(result.status, "direct")
        self.assertEqual(result.answer, provider.answer_reply)
        self.assertEqual(agent.get_history()[-1]["content"], result.answer)
        self.assertEqual(store.snapshot().drafts, [])

    def test_retrieval_failure_injects_unverified_notice(self):
        provider = FakeProvider()
        agent = self._create_agent(provider)
        agent.memory_enabled = False
        agent._vector_db = BrokenVectorDB()
        agent.set_low_confidence_mode("advisory")
        agent.set_low_confidence_allow_general(True)

        answer = agent.ask("什么是采样定理？", use_rag=True)
        self.assertEqual(answer, "该回答未经过私有知识库校验。\n\nmock-answer")

        prompt = provider.calls[-1][0][-1]["content"]
        self.assertIn("检索流程发生异常", prompt)
        self.assertIn("未经过私有知识库校验", prompt)

        metadata = agent.ask_with_metadata("什么是采样定理？", use_rag=True)
        self.assertTrue(metadata.retrieval_failed)
        self.assertTrue(metadata.low_confidence)
        self.assertIsNone(metadata.error)

    def test_provider_failure_returns_user_readable_error(self):
        agent = self._create_agent(FailingProvider())
        agent.memory_enabled = False

        response = agent.ask_with_metadata("hello", use_rag=False)

        self.assertIn("模型调用失败", response.answer)
        self.assertIn("provider unavailable", response.answer)
        self.assertEqual(response.error, "provider unavailable")

    def test_provider_failure_does_not_write_long_term_memory_draft(self):
        agent = self._create_agent(FailingProvider())
        agent.memory_enabled = False
        store = self._enable_long_term_memory(agent, "long-memory-provider-failure")

        response = agent.ask_with_metadata("hello", use_rag=False)

        self.assertEqual(response.error, "provider unavailable")
        self.assertEqual(store.snapshot().drafts, [])


if __name__ == "__main__":
    unittest.main()
