import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_final import PLAN_DATA, validate_test_manifest


class FinalEvaluationChecks(unittest.TestCase):
    def test_official_rows_are_retained_with_eligibility_flags(self):
        frame = pd.DataFrame({"id": ["test:0", "test:1"], "eligible": [True, False]})
        validate_test_manifest(frame, "target", 2, 1)
        with self.assertRaisesRegex(ValueError, "test IDs"):
            validate_test_manifest(frame.iloc[:1], "target", 2, 1)
        with self.assertRaisesRegex(ValueError, "eligibility"):
            validate_test_manifest(frame.assign(eligible=True), "target", 2, 1)
        with self.assertRaisesRegex(ValueError, "test IDs"):
            validate_test_manifest(frame.assign(id=["test:0", "train:1"]), "target", 2, 1)

    def test_plan_retains_frozen_primary_models_and_shared_budgets(self):
        self.assertEqual(len(PLAN_DATA["source"]), 9)
        self.assertEqual(len(PLAN_DATA["target"]), 7)
        self.assertEqual(PLAN_DATA["budgets"], [10, 30, 100])
        self.assertEqual(PLAN_DATA["primary_source"], ["unigram_balanced", "minilm_balanced"])
