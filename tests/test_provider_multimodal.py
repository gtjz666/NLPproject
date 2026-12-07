import unittest

from providers.anthropic import AnthropicProvider
from providers.gemini import GeminiProvider
from providers.openai_compat import OpenAIProvider


IMAGE_PART = {
    "type": "image",
    "mime_type": "image/png",
    "data_base64": "cG5n",
    "filename": "plot.png",
}


class ProviderMultimodalTest(unittest.TestCase):
    def test_gemini_converts_text_and_image_parts(self):
        provider = GeminiProvider.__new__(GeminiProvider)

        parts = provider._to_gemini_parts(
            [{"type": "text", "text": "看图"}, IMAGE_PART]
        )

        self.assertEqual(parts[0], {"text": "看图"})
        self.assertEqual(parts[1]["inline_data"]["mime_type"], "image/png")
        self.assertEqual(parts[1]["inline_data"]["data"], b"png")

    def test_openai_converts_text_and_image_parts(self):
        provider = OpenAIProvider.__new__(OpenAIProvider)

        content = provider._to_openai_content(
            [{"type": "text", "text": "看图"}, IMAGE_PART]
        )

        self.assertEqual(content[0], {"type": "text", "text": "看图"})
        self.assertEqual(content[1]["type"], "image_url")
        self.assertEqual(
            content[1]["image_url"]["url"],
            "data:image/png;base64,cG5n",
        )

    def test_anthropic_converts_text_and_image_parts(self):
        provider = AnthropicProvider.__new__(AnthropicProvider)

        content = provider._to_anthropic_content(
            [{"type": "text", "text": "看图"}, IMAGE_PART]
        )

        self.assertEqual(content[0], {"type": "text", "text": "看图"})
        self.assertEqual(content[1]["type"], "image")
        self.assertEqual(content[1]["source"]["media_type"], "image/png")
        self.assertEqual(content[1]["source"]["data"], "cG5n")


if __name__ == "__main__":
    unittest.main()
