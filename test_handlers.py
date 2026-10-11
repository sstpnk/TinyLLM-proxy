import unittest

from tinyllm.handlers import _is_response_empty


def completion(message: dict) -> dict:
    return {"choices": [{"index": 0, "message": message}]}


class ResponseEmptinessTests(unittest.TestCase):
    def test_content_only_is_not_empty(self):
        self.assertFalse(_is_response_empty(completion({"content": "OK"})))

    def test_openrouter_reasoning_only_is_not_empty(self):
        data = completion(
            {
                "content": None,
                "reasoning": "Thinking Process:\n\n1. Analyze the request...",
            }
        )

        self.assertFalse(_is_response_empty(data))

    def test_deepseek_reasoning_content_only_is_not_empty(self):
        data = completion({"content": None, "reasoning_content": "step 1"})

        self.assertFalse(_is_response_empty(data))

    def test_reasoning_details_only_is_not_empty(self):
        data = completion(
            {
                "content": None,
                "reasoning_details": [
                    {"type": "reasoning.text", "text": "Thinking Process: ..."}
                ],
            }
        )

        self.assertFalse(_is_response_empty(data))

    def test_blank_content_without_reasoning_is_empty(self):
        self.assertTrue(_is_response_empty(completion({"content": "   "})))
        self.assertTrue(_is_response_empty(completion({"content": None})))
        self.assertTrue(_is_response_empty(completion({})))

    def test_blank_reasoning_does_not_mask_empty_content(self):
        data = completion({"content": None, "reasoning": "   "})

        self.assertTrue(_is_response_empty(data))

    def test_reasoning_details_without_text_is_empty(self):
        data = completion({"content": None, "reasoning_details": [{"type": "x"}]})

        self.assertTrue(_is_response_empty(data))

    def test_no_choices_is_empty(self):
        self.assertTrue(_is_response_empty({"choices": []}))
        self.assertTrue(_is_response_empty({}))

    def test_non_mapping_is_not_empty(self):
        self.assertFalse(_is_response_empty(None))
        self.assertFalse(_is_response_empty("text"))

    def test_malformed_message_does_not_crash(self):
        self.assertFalse(_is_response_empty({"choices": [{"message": "oops"}]}))


if __name__ == "__main__":
    unittest.main()
