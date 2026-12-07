import asyncio
import shutil
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from anyio import to_thread
from fastapi.testclient import TestClient

from agent.long_term_memory import LongTermMemoryStore
from agent.study_agent import AgentResponse
from web.app import ASSET_VERSION, BuildJob, _parse_chat_request, app, reset_state_for_tests, state


@contextmanager
def temporary_raw_dir(name):
    root = Path.cwd() / ".test_tmp" / name
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    try:
        yield str(root)
    finally:
        shutil.rmtree(root.parent, ignore_errors=True)


@contextmanager
def temporary_memory_files(name):
    root = Path.cwd() / ".test_tmp" / name
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    template = root / "memory.template.md"
    memory = root / "memory.md"
    template.write_text(
        """# 长期记忆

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

- 暂无
""",
        encoding="utf-8",
    )
    try:
        yield memory, template
    finally:
        shutil.rmtree(root.parent, ignore_errors=True)


class FakeAgent:
    def __init__(self):
        self.reset_called = False
        self.calls = []
        self.low_confidence_mode = "advisory"
        self.low_confidence_allow_general = True
        self.rerank_enabled = False
        self.memory_enabled = True
        self.relevance_threshold = 0.7

    def ask_with_metadata(self, message, use_rag=True, attachments=None):
        self.calls.append({
            "message": message,
            "use_rag": use_rag,
            "attachments": attachments or [],
        })
        return AgentResponse(
            answer=f"answer:{message}",
            used_rag=use_rag,
            retrieval_failed=False,
            low_confidence=False,
            error=None,
            citations=[
                {
                    "source": "doc-a.pdf",
                    "page_no": 3,
                    "content_type": "table",
                    "chunk_index": 2,
                    "score": 0.82,
                }
            ],
        )

    def get_runtime_status(self):
        return {
            "low_confidence_mode": self.low_confidence_mode,
            "low_confidence_allow_general": self.low_confidence_allow_general,
            "relevance_threshold": self.relevance_threshold,
            "history_turns": 1,
            "rerank_enabled": self.rerank_enabled,
            "memory_enabled": self.memory_enabled,
            "memory_summary_enabled": self.memory_enabled,
            "history_limit": 16,
            "has_memory_summary": False,
            "long_term_memory_enabled": True,
            "long_term_memory_draft_count": 0,
            "last_retrieval": {
                "retrieved_k": 1,
                "max_score": 0.8,
                "avg_score": 0.8,
                "retrieval_failed": False,
                "is_low_confidence": False,
                "rerank_enabled": self.rerank_enabled,
                "rerank_degraded": False,
            },
        }

    def reset(self):
        self.reset_called = True

    def set_low_confidence_mode(self, mode):
        self.low_confidence_mode = mode

    def set_low_confidence_allow_general(self, enabled):
        self.low_confidence_allow_general = enabled

    def set_rerank_enabled(self, enabled):
        self.rerank_enabled = enabled

    def set_memory_enabled(self, enabled):
        self.memory_enabled = enabled

    def set_relevance_threshold(self, threshold):
        self.relevance_threshold = float(threshold)


class ChatConcurrencyTest(unittest.IsolatedAsyncioTestCase):
    async def test_slow_chat_leaves_health_and_progress_responsive_and_preserves_order(self):
        reset_state_for_tests()
        self.addCleanup(reset_state_for_tests)
        agent = FakeAgent()
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        parsed = asyncio.Queue()
        phases = []

        async def observe_parse(request):
            result = await _parse_chat_request(request)
            parsed.put_nowait(result[0])
            return result

        def answer(message, **kwargs):
            phases.append(("start", message))
            if message == "first":
                loop.call_soon_threadsafe(started.set)
                if not release.wait(timeout=10):
                    raise AssertionError("Timed out waiting for the monitoring requests")
            response = FakeAgent.ask_with_metadata(agent, message, **kwargs)
            phases.append(("end", message))
            return response

        job = BuildJob("test-job", status="running", messages=["indexing"])
        state.jobs[job.job_id] = job
        # One default worker makes pool starvation deterministic, even with a small queue.
        pool = to_thread.current_default_thread_limiter()
        previous_limit = pool.total_tokens
        pool.total_tokens = 1
        self.addCleanup(setattr, pool, "total_tokens", previous_limit)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            with (
                patch("web.app.validate_runtime_config", return_value=[]),
                patch("web.app.StudyAgent", return_value=agent),
                patch.object(agent, "ask_with_metadata", side_effect=answer),
                patch("web.app._parse_chat_request", side_effect=observe_parse),
            ):
                requests = []
                try:
                    for message in ("first", "second", "third"):
                        request = client.post("/api/chat", json={"message": message})
                        requests.append(asyncio.create_task(request))
                        self.assertEqual(await asyncio.wait_for(parsed.get(), 5), message)
                        if message == "first":
                            await asyncio.wait_for(started.wait(), 5)

                    health, progress = await asyncio.wait_for(asyncio.gather(
                        client.get("/api/health"), client.get("/api/kb/jobs/test-job")
                    ), 5)
                    self.assertTrue(health.json()["ok"])
                    self.assertEqual(progress.json()["messages"], ["indexing"])
                    self.assertEqual(phases, [("start", "first")])
                finally:
                    release.set()
                    await asyncio.gather(*requests, return_exceptions=True)

        self.assertEqual(
            [task.result().json()["answer"] for task in requests],
            ["answer:first", "answer:second", "answer:third"],
        )
        self.assertEqual(phases, [
            ("start", "first"), ("end", "first"), ("start", "second"), ("end", "second"),
            ("start", "third"), ("end", "third"),
        ])


class WebAppTest(unittest.TestCase):
    def setUp(self):
        reset_state_for_tests()

    def test_index_returns_page(self):
        client = TestClient(app)
        response = client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("RAG 学习助手", response.text)
        self.assertIn("回答策略", response.text)
        self.assertIn("LLM 重排", response.text)
        self.assertIn("连续对话", response.text)
        self.assertIn("清空 memory", response.text)
        self.assertIn('id="memoryPanel"', response.text)
        self.assertIn('id="clearMemoryButton"', response.text)
        self.assertIn('id="knowledgePanel"', response.text)
        self.assertIn('id="kbFileInput"', response.text)
        self.assertIn('id="chatImageInput"', response.text)
        self.assertIn('id="thresholdSlider"', response.text)
        self.assertIn('id="thresholdNumber"', response.text)
        self.assertIn("/static/vendor/katex/katex.min.css", response.text)
        self.assertIn(f"v={ASSET_VERSION}", response.text)
        self.assertIn('id="assistantSelect"', response.text)
        self.assertIn('id="kbUploadMode"', response.text)
        self.assertIn("/static/vendor/marked/marked.min.js", response.text)
        self.assertIn("/static/vendor/dompurify/purify.min.js", response.text)
        self.assertIn("/static/vendor/katex/katex.min.js", response.text)
        self.assertIn("/static/vendor/katex/auto-render.min.js", response.text)
        self.assertEqual(response.headers.get("cache-control"), "no-cache, max-age=0")
        self.assertLess(
            response.text.index("/static/vendor/marked/marked.min.js"),
            response.text.index("/static/vendor/dompurify/purify.min.js"),
        )
        self.assertLess(
            response.text.index("/static/vendor/dompurify/purify.min.js"),
            response.text.index("/static/vendor/katex/katex.min.js"),
        )
        self.assertLess(
            response.text.index("/static/vendor/katex/katex.min.js"),
            response.text.index("/static/vendor/katex/auto-render.min.js"),
        )
        self.assertLess(
            response.text.index("/static/vendor/katex/auto-render.min.js"),
            response.text.index("/static/app.js"),
        )

    def test_static_assets_are_not_browser_cached(self):
        client = TestClient(app)
        response = client.get("/static/app.js")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("cache-control"), "no-cache, max-age=0")

    def test_static_app_enables_latex_rendering(self):
        script = (Path.cwd() / "web" / "static" / "app.js").read_text(
            encoding="utf-8"
        )

        self.assertIn("renderMathInElement", script)
        self.assertIn('left: "\\\\("', script)
        self.assertIn('left: "\\\\["', script)
        self.assertIn('left: "$$"', script)
        self.assertNotIn('left: "$"', script)
        self.assertIn("message-citations", script)
        self.assertIn("contentTypeLabel", script)
        self.assertNotIn("slice(-6)", script)
        self.assertIn("renderMarkdown", script)
        self.assertIn("marked.parse", script)
        self.assertIn("DOMPurify.sanitize", script)
        self.assertIn("protectMathDelimiters", script)
        self.assertIn('replace(/\\\\\\\\([()\\[\\]])/g, "\\\\$1")', script)
        self.assertIn('replace(/\\\\\\\\([A-Za-z])/g, "\\\\$1")', script)
        self.assertIn("buildMathRestoredFragment", script)
        self.assertIn("inlineCode.replaceWith", script)
        self.assertIn("!inlineCode.closest(\"pre\")", script)
        self.assertIn("hardenMarkdownLinks", script)
        self.assertIn("body.textContent = text || \"\";", script)
        self.assertIn("element.innerHTML = safeHtml", script)
        self.assertIn("target = \"_blank\"", script)
        self.assertIn("/api/memory", script)
        self.assertIn("clearMemory", script)
        self.assertIn("relevance_threshold", script)
        self.assertIn("commitThreshold", script)

    def test_status_returns_config_errors(self):
        with patch("web.app.validate_runtime_config", return_value=["missing key"]):
            client = TestClient(app)
            response = client.get("/api/status")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertFalse(data["can_chat"])
        self.assertIn("missing key", data["chat_errors"])

    def test_chat_returns_structured_response(self):
        with (
            patch("web.app.validate_runtime_config", return_value=[]),
            patch("web.app.StudyAgent", return_value=FakeAgent()),
        ):
            client = TestClient(app)
            response = client.post(
                "/api/chat",
                json={"message": "hello", "use_rag": True},
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["answer"], "answer:hello")
        self.assertTrue(data["used_rag"])
        self.assertFalse(data["retrieval_failed"])
        self.assertFalse(data["low_confidence"])
        self.assertEqual(data["citations"][0]["source"], "doc-a.pdf")
        self.assertEqual(data["citations"][0]["content_type"], "table")
        self.assertIn("runtime_status", data)

    def test_chat_accepts_multipart_image_attachment(self):
        fake_agent = FakeAgent()
        with (
            patch("web.app.validate_runtime_config", return_value=[]),
            patch("web.app.StudyAgent", return_value=fake_agent),
        ):
            client = TestClient(app)
            response = client.post(
                "/api/chat",
                data={"message": "看图", "use_rag": "false"},
                files={"images": ("plot.png", b"\x89PNG\r\n", "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake_agent.calls[-1]["message"], "看图")
        self.assertFalse(fake_agent.calls[-1]["use_rag"])
        attachment = fake_agent.calls[-1]["attachments"][0]
        self.assertEqual(attachment["filename"], "plot.png")
        self.assertEqual(attachment["mime_type"], "image/png")
        self.assertTrue(attachment["data_base64"])

    def test_chat_allows_image_without_text(self):
        fake_agent = FakeAgent()
        with (
            patch("web.app.validate_runtime_config", return_value=[]),
            patch("web.app.StudyAgent", return_value=fake_agent),
        ):
            client = TestClient(app)
            response = client.post(
                "/api/chat",
                data={"message": "", "use_rag": "true"},
                files={"images": ("photo.jpg", b"jpg", "image/jpeg")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake_agent.calls[-1]["message"], "")
        self.assertEqual(len(fake_agent.calls[-1]["attachments"]), 1)

    def test_chat_rejects_empty_multipart(self):
        client = TestClient(app)
        response = client.post("/api/chat", data={"message": "", "use_rag": "true"})

        self.assertEqual(response.status_code, 400)
        self.assertIn("不能为空", response.text)

    def test_chat_rejects_non_image_attachment(self):
        client = TestClient(app)
        response = client.post(
            "/api/chat",
            data={"message": "bad", "use_rag": "true"},
            files={"images": ("bad.txt", b"text", "text/plain")},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn(".png", response.text)

    def test_chat_rejects_too_many_images(self):
        client = TestClient(app)
        files = [
            ("images", (f"img{i}.png", b"png", "image/png"))
            for i in range(5)
        ]
        response = client.post(
            "/api/chat",
            data={"message": "too many", "use_rag": "true"},
            files=files,
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("最多", response.text)

    def test_chat_rejects_oversized_image(self):
        client = TestClient(app)
        response = client.post(
            "/api/chat",
            data={"message": "large", "use_rag": "true"},
            files={"images": ("large.png", b"x" * (8 * 1024 * 1024 + 1), "image/png")},
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("8 MB", response.text)

    def test_reset_calls_agent_reset(self):
        fake_agent = FakeAgent()
        with (
            patch("web.app.validate_runtime_config", return_value=[]),
            patch("web.app.StudyAgent", return_value=fake_agent),
        ):
            client = TestClient(app)
            response = client.post("/api/reset")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(fake_agent.reset_called)

    def test_memory_status_endpoint_creates_and_returns_memory(self):
        with temporary_memory_files("web-memory-status") as (memory, template):
            with (
                patch("web.app.LONG_TERM_MEMORY_PATH", str(memory)),
                patch("web.app.LONG_TERM_MEMORY_TEMPLATE_PATH", str(template)),
                patch("web.app.LONG_TERM_MEMORY_ENABLED", True),
            ):
                client = TestClient(app)
                response = client.get("/api/memory")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["enabled"])
        self.assertEqual(data["drafts"], [])
        self.assertIn("confirmed_markdown", data)

    def test_memory_approve_discard_and_clear_endpoints(self):
        with temporary_memory_files("web-memory-actions") as (memory, template):
            store = LongTermMemoryStore(memory, template_path=template)
            approve_draft = store.add_draft("用户正在复习采样定理。", "当前学习目标")
            discard_draft = store.add_draft("用户偏好先看例子。", "用户偏好")
            with (
                patch("web.app.LONG_TERM_MEMORY_PATH", str(memory)),
                patch("web.app.LONG_TERM_MEMORY_TEMPLATE_PATH", str(template)),
                patch("web.app.LONG_TERM_MEMORY_ENABLED", True),
            ):
                client = TestClient(app)
                approved = client.post(
                    f"/api/memory/drafts/{approve_draft.id}/approve"
                )
                discarded = client.post(
                    f"/api/memory/drafts/{discard_draft.id}/discard"
                )
                cleared = client.post("/api/memory/clear")

        self.assertEqual(approved.status_code, 200)
        self.assertEqual(discarded.status_code, 200)
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.json()["memory"]["drafts"], [])
        self.assertEqual(
            cleared.json()["memory"]["confirmed_sections"]["当前学习目标"],
            [],
        )

    def test_session_settings_updates_agent_runtime_policy(self):
        fake_agent = FakeAgent()
        with (
            patch("web.app.validate_runtime_config", return_value=[]),
            patch("web.app.StudyAgent", return_value=fake_agent),
        ):
            client = TestClient(app)
            response = client.patch(
                "/api/session/settings",
                json={
                    "low_confidence_mode": "strict",
                    "rerank_enabled": True,
                    "memory_enabled": False,
                },
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["runtime_status"]["low_confidence_mode"], "strict")
        self.assertTrue(data["runtime_status"]["rerank_enabled"])
        self.assertFalse(data["runtime_status"]["memory_enabled"])
        self.assertFalse(data["runtime_status"]["memory_summary_enabled"])

    def test_session_settings_rejects_config_errors(self):
        with patch("web.app.validate_runtime_config", return_value=["missing key"]):
            client = TestClient(app)
            response = client.patch(
                "/api/session/settings",
                json={"rerank_enabled": True},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("missing key", response.text)

    def test_session_settings_rejects_invalid_low_confidence_mode(self):
        with (
            patch("web.app.validate_runtime_config", return_value=[]),
            patch("web.app.StudyAgent", return_value=FakeAgent()),
        ):
            client = TestClient(app)
            response = client.patch(
                "/api/session/settings",
                json={"low_confidence_mode": "loose"},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("advisory", response.text)

    def test_session_settings_updates_relevance_threshold(self):
        fake_agent = FakeAgent()
        with (
            patch("web.app.validate_runtime_config", return_value=[]),
            patch("web.app.StudyAgent", return_value=fake_agent),
        ):
            client = TestClient(app)
            response = client.patch(
                "/api/session/settings",
                json={"relevance_threshold": 0.85},
            )

        self.assertEqual(response.status_code, 200)
        self.assertAlmostEqual(fake_agent.relevance_threshold, 0.85)
        self.assertAlmostEqual(
            response.json()["runtime_status"]["relevance_threshold"],
            0.85,
        )

    def test_session_settings_rejects_out_of_range_threshold(self):
        with (
            patch("web.app.validate_runtime_config", return_value=[]),
            patch("web.app.StudyAgent", return_value=FakeAgent()),
        ):
            client = TestClient(app)
            response = client.patch(
                "/api/session/settings",
                json={"relevance_threshold": 1.5},
            )

        self.assertEqual(response.status_code, 400)
        self.assertIn("0.0", response.text)

    def test_build_job_reports_progress(self):
        def fake_build(*args, progress_callback=None, **kwargs):
            del args, kwargs
            progress_callback("step-1")
            progress_callback("done-step")

        with (
            patch("web.app.validate_runtime_config", return_value=[]),
            patch("web.app.build_knowledge_base", side_effect=fake_build),
        ):
            client = TestClient(app)
            response = client.post(
                "/api/kb/build",
                json={
                    "input_dir": "data/raw",
                    "incremental": True,
                    "clear_existing": False,
                    "use_ocr": False,
                },
            )
            self.assertEqual(response.status_code, 200)
            job_id = response.json()["job_id"]

            data = None
            for _ in range(20):
                data = client.get(f"/api/kb/jobs/{job_id}").json()
                if data["status"] == "done":
                    break
                time.sleep(0.02)

        self.assertIsNotNone(data)
        self.assertEqual(data["status"], "done")
        self.assertEqual(data["messages"], ["step-1", "done-step"])

    def test_kb_file_upload_list_and_delete(self):
        with temporary_raw_dir("upload") as tmp:
            with patch("web.app.RAW_DATA_DIR", tmp):
                client = TestClient(app)

                upload = client.post(
                    "/api/kb/files",
                    files={"files": ("note.txt", b"first", "text/plain")},
                )
                self.assertEqual(upload.status_code, 200)
                self.assertEqual(upload.json()["files"][0]["path"], "note.txt")
                self.assertEqual((Path(tmp) / "note.txt").read_text(), "first")

                overwrite = client.post(
                    "/api/kb/files",
                    files={"files": ("note.txt", b"second", "text/plain")},
                )
                self.assertEqual(overwrite.status_code, 200)
                self.assertEqual((Path(tmp) / "note.txt").read_text(), "second")

                listing = client.get("/api/kb/files")
                self.assertEqual(listing.status_code, 200)
                self.assertEqual(
                    [item["path"] for item in listing.json()["files"]],
                    ["note.txt"],
                )

                deleted = client.delete("/api/kb/files/note.txt")
                self.assertEqual(deleted.status_code, 200)
                self.assertFalse((Path(tmp) / "note.txt").exists())

    def test_kb_file_upload_rejects_unsupported_extension(self):
        with temporary_raw_dir("invalid-upload") as tmp:
            with patch("web.app.RAW_DATA_DIR", tmp):
                client = TestClient(app)
                response = client.post(
                    "/api/kb/files",
                    files={"files": ("script.exe", b"bad", "application/octet-stream")},
                )

        self.assertEqual(response.status_code, 400)
        self.assertIn(".pdf", response.text)

    def test_failed_replacement_preserves_original_file(self):
        with temporary_raw_dir("failed-replacement") as tmp, patch("web.app.RAW_DATA_DIR", tmp):
            original = Path(tmp, "note.txt")
            original.write_bytes(b"existing notes")
            client = TestClient(app)
            upload = {"files": ("note.txt", b"replacement", "text/plain")}
            with patch("web.app.MAX_KB_FILE_BYTES", 4):
                self.assertEqual(client.post("/api/kb/files", files=upload).status_code, 400)
            self.assertEqual(original.read_bytes(), b"existing notes")
            with patch("pathlib.Path.replace", side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    client.post("/api/kb/files", files=upload)
            self.assertEqual(original.read_bytes(), b"existing notes")
            self.assertEqual(list(Path(tmp).iterdir()), [original])

    def test_kb_file_list_ignores_manifest_and_unsupported_files(self):
        with temporary_raw_dir("list") as tmp:
            raw = Path(tmp)
            (raw / "manifest.json").write_text("{}", encoding="utf-8")
            (raw / "ignore.md").write_text("x", encoding="utf-8")
            (raw / "doc.pdf").write_bytes(b"%PDF")
            with patch("web.app.RAW_DATA_DIR", tmp):
                client = TestClient(app)
                response = client.get("/api/kb/files")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            [item["path"] for item in response.json()["files"]],
            ["doc.pdf"],
        )

    def test_kb_file_delete_rejects_path_traversal(self):
        with temporary_raw_dir("delete-traversal") as tmp:
            with patch("web.app.RAW_DATA_DIR", tmp):
                client = TestClient(app)
                response = client.delete("/api/kb/files/..%2Fsecret.txt")

        self.assertEqual(response.status_code, 400)


    def test_named_libraries_publish_only_successful_updates(self):
        paused = threading.Event()
        resume = threading.Event()

        def fake_build(input_dir, *, clear_existing, required_sources=None, index_dir, **kwargs):
            files = {path.name: path.read_bytes() for path in Path(input_dir).glob("*.txt")}
            self.assertEqual(Path(index_dir).parent, Path(input_dir).parent)
            if files.get("replacement.txt") == b"fail":
                self.assertTrue(clear_existing)
                self.assertEqual(required_sources, {"replacement.txt"})
                paused.set()
                resume.wait(5)
                raise RuntimeError("embedding unavailable")

        def wait_job(client, params, response, expected="done"):
            self.assertEqual(response.status_code, 200)
            url = f"/api/kb/jobs/{response.json()['job_id']}"
            for _ in range(100):
                job = client.get(url, params=params).json()
                if job["status"] in {"done", "failed"}:
                    self.assertEqual(job["status"], expected, job)
                    return
                time.sleep(0.02)
            self.fail("知识库更新未完成")

        with (
            TemporaryDirectory() as tmp,
            patch("web.app.RAW_DATA_DIR", str(Path(tmp) / "raw")),
            patch("web.app.validate_runtime_config", return_value=[]),
            patch("web.app.build_knowledge_base", side_effect=fake_build),
            TestClient(app) as client,
        ):
            def names(params):
                return {file["name"] for file in client.get("/api/kb/files", params=params).json()["files"]}

            def upload(params, name, body, mode="append"):
                return client.post("/api/kb/files", params=params, data={"mode": mode},
                                   files={"files": (name, body, "text/plain")})

            first = client.post("/api/assistants", json={"name": "数据结构"}).json()["id"]
            second = client.post("/api/assistants", json={"name": "通信原理"}).json()["id"]
            first_params, second_params = {"assistant": first}, {"assistant": second}
            self.assertEqual(client.patch(f"/api/assistants/{first}", json={"name": "数据结构 A"}).status_code, 200)
            self.assertIn("数据结构 A", client.get("/", params=first_params).text)
            self.assertEqual(names(first_params), set())
            wait_job(client, first_params, upload(first_params, "one.txt", b"first"))
            wait_job(client, first_params, upload(first_params, "two.txt", b"second"))
            self.assertEqual(names(first_params), {"one.txt", "two.txt"})
            self.assertEqual(names(second_params), set())

            failure = upload(first_params, "replacement.txt", b"fail", "replace")
            try:
                self.assertTrue(paused.wait(5))
                self.assertEqual(names(first_params), {"one.txt", "two.txt"})
                blocked = upload(first_params, "blocked.txt", b"busy")
                self.assertEqual(blocked.status_code, 409)
                job_url = f"/api/kb/jobs/{failure.json()['job_id']}"
                self.assertEqual(client.get(job_url, params=second_params).status_code, 404)
                wait_job(client, second_params, upload(second_params, "one.txt", b"other course"))
            finally:
                resume.set()
            wait_job(client, first_params, failure, "failed")
            self.assertEqual(names(first_params), {"one.txt", "two.txt"})

            wait_job(client, first_params, upload(first_params, "replacement.txt", b"new", "replace"))
            self.assertEqual(names(first_params), {"replacement.txt"})
            self.assertEqual(names(second_params), {"one.txt"})
            archive = Path(tmp) / "assistants" / first / "previous-uploads"
            self.assertEqual({file.read_bytes() for file in archive.glob("*/*.txt")}, {b"first", b"second"})
            deleted = client.delete("/api/kb/files/replacement.txt", params=first_params)
            wait_job(client, first_params, deleted)
            self.assertEqual(names(first_params), set())
            self.assertEqual(names({}), set())


if __name__ == "__main__":
    unittest.main()

