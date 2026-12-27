import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_qevasion import (LABEL_ORDER, aligned_probabilities, prediction_table,
                            score, validate_boundary, validate_cache)


class BaselineChecks(unittest.TestCase):
    def test_probabilities_follow_declared_label_order(self):
        class Model:
            classes_ = [LABEL_ORDER[2], LABEL_ORDER[0], LABEL_ORDER[1]]

            def predict_proba(self, _):
                return np.array([[0.1, 0.2, 0.7]])

        val = pd.DataFrame({"id": ["train:1"], "label": [LABEL_ORDER[1]]})
        predictions = prediction_table(val, aligned_probabilities(Model(), None))
        self.assertEqual(predictions.prediction.iloc[0], LABEL_ORDER[1])
        self.assertEqual(predictions[f"prob_{LABEL_ORDER[2]}"].iloc[0], 0.1)
        self.assertEqual(score(predictions)["by_class"][LABEL_ORDER[1]]["support"], 1)
        with self.assertRaises(ValueError):
            prediction_table(val, np.array([[0.1, 0.2, 0.2]]))

    def test_leak_checks(self):
        train = pd.DataFrame({"id": ["train:1"], "group_sha256": ["A"], "b": ["Same answer"]})
        val = pd.DataFrame({"id": ["train:2"], "group_sha256": ["B"], "b": [" SAME  answer "]})
        with self.assertRaisesRegex(ValueError, "Repeated answer"):
            validate_boundary(train, val)
        with self.assertRaisesRegex(ValueError, "group_sha256"):
            validate_boundary(train, val.assign(group_sha256="A", b="Different"))
        validate_boundary(train, val.assign(b="Different"))

    def test_cache_rejects_wrong_order_and_mutated_features(self):
        ids = np.array(["train:0", "train:1"])
        features = np.ones((2, 768), dtype=np.float32)
        content = {"key": np.array("key"), "ids": ids, "features": features,
                   "feature_sha256": np.array(hashlib.sha256(features.tobytes()).hexdigest())}
        np.testing.assert_array_equal(validate_cache(content, "key", ids), features)
        with self.assertRaisesRegex(ValueError, "ordered IDs"):
            validate_cache(content, "key", ids[::-1])
        with self.assertRaisesRegex(ValueError, "checksum"):
            validate_cache(content | {"features": features * 2}, "key", ids)
