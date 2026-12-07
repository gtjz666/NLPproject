import unittest
from types import SimpleNamespace
from unittest.mock import patch

from providers.factory import create_provider


class ProviderFactoryTest(unittest.TestCase):
    def test_create_provider_imports_only_requested_provider(self):
        class FakeGeminiProvider:
            def __init__(self, marker=False):
                self.marker = marker

        fake_module = SimpleNamespace(GeminiProvider=FakeGeminiProvider)

        with patch("providers.factory.import_module", return_value=fake_module) as import_module:
            provider = create_provider("gemini", marker=True)

        self.assertIsInstance(provider, FakeGeminiProvider)
        self.assertTrue(provider.marker)
        import_module.assert_called_once_with("providers.gemini")


if __name__ == "__main__":
    unittest.main()
