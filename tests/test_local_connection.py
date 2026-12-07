import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

import config
from providers.local_embedding import LocalEmbeddingProvider
from web.app import WebState
from web.assistants import AssistantSession
from web.local_setup import setup_router


class LocalEmbeddingTest(unittest.TestCase):
    def test_document_and_query_use_separate_methods_and_keep_input_order(self):
        provider = LocalEmbeddingProvider()
        model = MagicMock()
        provider._model = model
        model.passage_embed.return_value = iter([np.array([1., 0.]), np.array([0., 1.])])
        model.query_embed.return_value = iter([np.array([.5, .5])])
        self.assertEqual(provider.embed(["甲", "乙"]), [[1., 0.], [0., 1.]])
        self.assertEqual(provider.embed(["问题"], task_type="retrieval_query"), [[.5, .5]])
        model.passage_embed.assert_called_once_with(["甲", "乙"])
        model.query_embed.assert_called_once_with(["问题"])

    def test_local_embedding_needs_no_second_api_key(self):
        with patch.multiple(config, PROVIDER="openai", OPENAI_API_KEY="test-key",
                            EMBEDDING_PROVIDER="local", EMBEDDING_FALLBACK_PROVIDER="",
                            GEMINI_API_KEY=""):
            self.assertEqual(config.validate_runtime_config(require_embedding=True), [])


class LocalConnectionTest(unittest.TestCase):
    def setUp(self):
        self.state = WebState()
        app = FastAPI()
        app.include_router(setup_router(self.state))
        self.client = TestClient(app)

    def test_status_never_exposes_key(self):
        with patch.object(config, "OPENAI_API_KEY", "private-test-value"):
            response = self.client.get("/api/setup/status")
        self.assertTrue(response.json()["configured"])
        self.assertNotIn("private-test-value", response.text)

    def test_foreign_origin_cannot_change_credentials(self):
        with patch("web.local_setup.OpenAI") as client:
            response = self.client.post("/api/setup/deepseek", json={"api_key": "test-key-123"},
                                        headers={"Origin": "https://example.com"})
        self.assertEqual(response.status_code, 403)
        client.assert_not_called()

    def test_connection_error_never_writes_key_or_returns_exception_body(self):
        with patch("web.local_setup.OpenAI", side_effect=RuntimeError("private-test-value")), \
             patch("web.local_setup.set_key") as save:
            response = self.client.post("/api/setup/deepseek", json={"api_key": "private-test-value"})
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("private-test-value", response.text)
        save.assert_not_called()

    def test_invalid_key_length_is_not_reflected(self):
        response = self.client.post("/api/setup/deepseek", json={"api_key": "secret"})
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("secret", response.text)

    def test_success_saves_to_local_file_and_updates_live_connection(self):
        import agent.study_agent as agent_module
        import providers.openai_compat as provider_module

        self.state.agent = object()
        other = AssistantSession("named")
        other.agent = object()
        self.state.assistants["named"] = other

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(config, "__file__", str(Path(temp) / "config.py")), \
             patch.multiple(config, OPENAI_API_KEY="", PROVIDER="openai",
                            OPENAI_BASE_URL="https://api.deepseek.com", OPENAI_MODEL="deepseek-flash"), \
             patch.multiple(provider_module, OPENAI_API_KEY="", OPENAI_BASE_URL="https://api.deepseek.com",
                            OPENAI_MODEL="deepseek-flash"), \
             patch.object(agent_module, "PROVIDER", "openai"), \
             patch("web.local_setup.OpenAI") as factory:
            factory.return_value.__enter__.return_value.models.list.return_value.data = [
                SimpleNamespace(id="deepseek-flash")
            ]
            response = self.client.post("/api/setup/deepseek", json={"api_key": "private-test-value"})
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("private-test-value", response.text)
            self.assertIn("private-test-value", (Path(temp) / ".env").read_text(encoding="utf-8"))
            self.assertEqual(config.OPENAI_API_KEY, "private-test-value")
            self.assertEqual(provider_module.OPENAI_API_KEY, "private-test-value")
            self.assertIsNone(self.state.agent)
            self.assertIsNone(other.agent)


if __name__ == "__main__":
    unittest.main()
