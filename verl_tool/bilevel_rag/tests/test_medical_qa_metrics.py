import unittest

from verl_tool.trainer.ppo.medical_qa_metrics import is_mirage_source, mirage_choice_accuracy


PROMPT = "Question: mechanism?\nOptions:\nA: Inhibition\nB: Stabilization\nC: Free radicals\nD: Cross-linking of DNA"
GROUND_TRUTH = {"target": ["D: Cross-linking of DNA"]}


class MedicalQAMetricsTest(unittest.TestCase):
    def test_accepts_equivalent_choice_formats(self):
        for answer in ("D", "D: Cross-linking of DNA", "Cross-linking of DNA", "The answer is option D"):
            with self.subTest(answer=answer):
                self.assertEqual(
                    mirage_choice_accuracy(f"<answer>{answer}</answer>", PROMPT, GROUND_TRUTH), 1.0
                )

    def test_rejects_wrong_or_malformed_answers(self):
        self.assertEqual(mirage_choice_accuracy("<answer>C</answer>", PROMPT, GROUND_TRUTH), 0.0)
        self.assertEqual(mirage_choice_accuracy("D", PROMPT, GROUND_TRUTH), 0.0)

    def test_scope_is_mirage_only(self):
        self.assertTrue(is_mirage_source("searchR1_mirage_medqa"))
        self.assertFalse(is_mirage_source("searchR1_nq"))


if __name__ == "__main__":
    unittest.main()
