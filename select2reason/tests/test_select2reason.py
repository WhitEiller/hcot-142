from __future__ import annotations

import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from select2reason.answers import (
    answers_equal,
    extract_answer,
    extract_last_boxed,
    math_verify_answers_equal,
)
from select2reason.cli import main
from select2reason.ranking import descending_average_ranks, rank_items, selection_size
from select2reason.traces import normalized_trace_length


class AnswerTests(unittest.TestCase):
    def test_nested_boxed_answer(self) -> None:
        text = r"Reasoning... final: \boxed{\frac{1}{2}}"
        self.assertEqual(extract_last_boxed(text), r"\frac{1}{2}")
        self.assertEqual(extract_answer(text), r"\frac{1}{2}")

    def test_numeric_normalization(self) -> None:
        self.assertTrue(answers_equal("4.0", "4"))

    def test_math_verify_dependency_error_is_explicit(self) -> None:
        with mock.patch.dict("sys.modules", {"math_verify": None}):
            with self.assertRaisesRegex(RuntimeError, "math_verify is required"):
                math_verify_answers_equal(r"\\boxed{1}", "1")

    def test_math_verify_wraps_bare_latex_gold(self) -> None:
        parser = mock.Mock(side_effect=[[], ["gold"], ["prediction"]])
        verifier = mock.Mock(return_value=True)
        module = mock.Mock(parse=parser, verify=verifier)
        with mock.patch.dict("sys.modules", {"math_verify": module}):
            self.assertTrue(math_verify_answers_equal(r"\boxed{R\sqrt{3}}", r"R\sqrt{3}"))
        self.assertEqual(parser.call_args_list[1].args[0], r"\boxed{R\sqrt{3}}")


class TraceTests(unittest.TestCase):
    def test_exact_duplicate_steps_are_removed(self) -> None:
        response = "<think>first\n\nsecond\n\nfirst</think> answer"
        self.assertEqual(normalized_trace_length(response), 2)

    def test_different_steps_are_preserved(self) -> None:
        response = "<think>First\n\nfirst</think>"
        self.assertEqual(normalized_trace_length(response), 2)


class RankingTests(unittest.TestCase):
    def test_ties_receive_average_rank(self) -> None:
        self.assertEqual(descending_average_ranks([3, 3, 1]), [1.5, 1.5, 3.0])

    def test_paper_weight_prefers_joint_signal(self) -> None:
        ranked = rank_items([0.0, 0.5, 1.0], [5, 3, 1], weight=0.25)
        self.assertEqual(ranked[0].source_index, 0)
        self.assertEqual(ranked[1].source_index, 1)

    def test_fraction_rounds_up(self) -> None:
        self.assertEqual(selection_size(11, 0.1, None), 2)


class CliTests(unittest.TestCase):
    def test_label_and_select(self) -> None:
        records = [
            {
                "problem": "q1",
                "answer": "1",
                "solution": "<think>a</think> \\boxed{1}",
                "rollouts": ["\\boxed{1}", "\\boxed{0}"],
            },
            {
                "problem": "q2",
                "answer": "2",
                "solution": "<think>a\n\nb</think> \\boxed{2}",
                "rollouts": ["\\boxed{0}", "\\boxed{0}"],
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            labeled = root / "labeled.jsonl"
            selected = root / "selected.jsonl"
            source.write_text(
                "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
            )
            with mock.patch(
                "sys.argv",
                ["select2reason", "label", "--input", str(source), "--output", str(labeled)],
            ):
                main()
            with mock.patch(
                "sys.argv",
                [
                    "select2reason",
                    "select",
                    "--input",
                    str(labeled),
                    "--output",
                    str(selected),
                    "--count",
                    "1",
                    "--drop-field",
                    "rollouts",
                ],
            ):
                main()
            result = json.loads(selected.read_text(encoding="utf-8").strip())
            self.assertEqual(result["problem"], "q2")
            self.assertEqual(result["select2reason"]["difficulty"], 1.0)
            self.assertNotIn("rollouts", result)


if __name__ == "__main__":
    unittest.main()
