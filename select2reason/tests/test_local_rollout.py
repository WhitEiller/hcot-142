from __future__ import annotations

import unittest

from local_rollout import (
    DEFAULT_SYSTEM_PROMPT,
    DIRECT_SUFFIX,
    first_boxed_answer,
    format_default_prompt,
)


class FakeTokenizer:
    eos_token = "<|endoftext|>"


class DirectAnswerTests(unittest.TestCase):
    def test_prompt_forbids_step_by_step_reasoning(self) -> None:
        self.assertIn("Do not reason or think step by step", DEFAULT_SYSTEM_PROMPT)
        self.assertIn(r"\boxed{FINAL_ANSWER}", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("Answer immediately", DIRECT_SUFFIX)

    def test_extracts_first_nested_boxed_answer_only(self) -> None:
        text = r"prefix \boxed{\frac{1}{2}} trailing explanation"
        self.assertEqual(first_boxed_answer(text), (r"\boxed{\frac{1}{2}}", True))

    def test_preserves_output_without_complete_box(self) -> None:
        self.assertEqual(first_boxed_answer(r"\boxed{1"), (r"\boxed{1", False))

    def test_default_prompt_uses_base_model_eos(self) -> None:
        prompt = format_default_prompt(FakeTokenizer(), "Be concise.", "Solve x=1.")
        self.assertTrue(prompt.startswith("System: Be concise.<|endoftext|>\nHuman:"))
        self.assertIn("Assistant:\\boxed{4}<|endoftext|>\nHuman:", prompt)
        self.assertTrue(prompt.endswith("<|endoftext|>\nAssistant:"))


if __name__ == "__main__":
    unittest.main()
