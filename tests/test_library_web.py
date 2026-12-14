import json
import unittest
from datetime import datetime
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from openai import OpenAI

from agent.library.dialog import LibraryAgent
from agent.library.tools import SHANGHAI
from providers.openai_compat import OpenAIProvider
from web.app import app, reset_state_for_tests, state


class LibraryWebTest(unittest.TestCase):
    def setUp(self):
        reset_state_for_tests()
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.addCleanup(reset_state_for_tests)

    def test_navigation_and_unconfigured_model(self):
        self.assertIn('href="/library"', self.client.get("/").text)
        page = self.client.get("/library")
        self.assertEqual(page.status_code, 200)
        self.assertIn("模拟数据", page.text)
        self.assertEqual(self.client.get("/static/library.js").status_code, 200)
        with patch("config.PROVIDER", "openai"), patch("config.validate_runtime_config", return_value=["missing"]):
            body = self.client.post("/api/library/chat", json={"message": "有座吗？"}).json()
        self.assertEqual((body["status"], body["trace"]), ("error", []))

    def test_native_sdk_transport_and_web_trace(self):
        requests = []

        def mock_transport(request):
            payload = json.loads(request.content)
            requests.append(payload)
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertEqual(payload["tool_choice"], "auto")
            if len(requests) == 1:
                self.assertEqual(len(payload["tools"]), 2)
                message = {"role": "assistant", "content": None, "reasoning_content": "测试回填",
                           "tool_calls": [{"id": "sample", "type": "function", "function": {
                               "name": "query_seat_availability", "arguments": json.dumps({
                                   "library": "qian", "room": "301", "date": "2026-12-15",
                                   "start": "14:00", "end": "16:00",
                               }),
                           }}]}
            else:
                history = payload["messages"]
                self.assertEqual(history[-2]["reasoning_content"], "测试回填")
                self.assertEqual(history[-1]["tool_call_id"], "sample")
                result = json.loads(history[-1]["content"])
                self.assertEqual(result["data"]["rooms"][0]["available_seats"], ["001", "004"])
                message = {"role": "assistant", "content": "模拟可预约 2 座，001、004。"}
            return httpx.Response(200, json={"id": "response", "created": 0, "model": "test-model",
                                            "object": "chat.completion", "choices": [
                                                {"index": 0, "message": message, "finish_reason": "stop"}
                                            ]})

        http = httpx.Client(transport=httpx.MockTransport(mock_transport))
        with OpenAI(api_key="test-key", base_url="http://localhost/v1", http_client=http) as client:
            with patch("providers.openai_compat.OpenAI", return_value=client):
                provider = OpenAIProvider(model="test-model")
            agent = LibraryAgent(provider, clock=lambda: datetime(2026, 12, 14, 10, tzinfo=SHANGHAI))
            with patch.object(state, "library_agent", agent):
                response = self.client.post("/api/library/chat", json={"message": "钱伟长馆 301 明天下午两点到四点"})
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result["status"], "answered")
                self.assertEqual(result["trace"][0]["tool"], "query_seat_availability")
                self.assertNotIn("reasoning_content", result["trace"][0])
                self.assertEqual(agent.confirmed["library"], "qian")
                self.assertTrue(self.client.post("/api/library/reset").json()["ok"])
                self.assertEqual(agent.confirmed, {})
        self.assertEqual(len(requests), 2)
