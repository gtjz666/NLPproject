import unittest
from unittest.mock import patch

import config


class ConfigValidationTest(unittest.TestCase):
    def test_invalid_provider_returns_error(self):
        with patch.object(config, "PROVIDER", "bad-provider"):
            errors = config.validate_runtime_config()

        self.assertTrue(any("PROVIDER" in item and "不合法" in item for item in errors))

    def test_invalid_embedding_provider_returns_error(self):
        with (
            patch.object(config, "PROVIDER", "openai"),
            patch.object(config, "OPENAI_API_KEY", "test-key"),
            patch.object(config, "EMBEDDING_PROVIDER", "bad-embedding"),
            patch.object(config, "EMBEDDING_FALLBACK_PROVIDER", ""),
        ):
            errors = config.validate_runtime_config(require_embedding=True)

        self.assertTrue(
            any("EMBEDDING_PROVIDER" in item and "不合法" in item for item in errors)
        )

    def test_anthropic_embedding_provider_returns_error(self):
        with (
            patch.object(config, "PROVIDER", "openai"),
            patch.object(config, "OPENAI_API_KEY", "test-key"),
            patch.object(config, "EMBEDDING_PROVIDER", "anthropic"),
            patch.object(config, "EMBEDDING_FALLBACK_PROVIDER", ""),
        ):
            errors = config.validate_runtime_config(require_embedding=True)

        self.assertTrue(
            any("EMBEDDING_PROVIDER 不支持 anthropic" in item for item in errors)
        )

    def test_missing_embedding_key_returns_error_when_required(self):
        with (
            patch.object(config, "PROVIDER", "openai"),
            patch.object(config, "OPENAI_API_KEY", "test-key"),
            patch.object(config, "EMBEDDING_PROVIDER", "gemini"),
            patch.object(config, "GEMINI_API_KEY", ""),
            patch.object(config, "EMBEDDING_FALLBACK_PROVIDER", ""),
        ):
            errors = config.validate_runtime_config(require_embedding=True)

        self.assertTrue(any("GEMINI_API_KEY" in item for item in errors))

    def test_local_openai_style_non_empty_key_is_valid(self):
        with (
            patch.object(config, "PROVIDER", "openai"),
            patch.object(config, "OPENAI_API_KEY", "ollama"),
            patch.object(config, "EMBEDDING_PROVIDER", "openai"),
            patch.object(config, "EMBEDDING_FALLBACK_PROVIDER", ""),
        ):
            errors = config.validate_runtime_config(require_embedding=True)

        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
