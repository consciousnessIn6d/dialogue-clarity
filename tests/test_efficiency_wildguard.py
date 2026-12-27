import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from efficiency_wildguard import fitted_transforms, require_nested, validate_membership, vectorizer


class EfficiencyChecks(unittest.TestCase):
    def test_subset_preserves_whole_groups_and_strict_nesting(self):
        train = pd.DataFrame({"group": ["x", "x", "y", "z"]}, index=["1", "2", "3", "4"])
        validate_membership(train, ("group",), ["1", "2", "3"])
        with self.assertRaisesRegex(ValueError, "splits"):
            validate_membership(train, ("group",), ["1", "3"])
        with self.assertRaisesRegex(ValueError, "Invalid subset"):
            validate_membership(train, ("group",), ["1", "2", "validation"])
        require_nested({10: {"1", "2"}, 30: {"1", "2", "3"}, 100: set(train.index)})
        with self.assertRaisesRegex(ValueError, "not strictly nested"):
            require_nested({10: {"1", "2"}, 30: {"2", "3"}, 100: set(train.index)})

    def test_vocabulary_and_idf_fit_only_current_subset(self):
        chosen = ["shared token", "shared token", "shared other"]
        outside = ["exclusive forbidden", "exclusive forbidden"]
        tfidf = vectorizer((1, 2))
        X, V = fitted_transforms(tfidf, chosen, outside)
        self.assertEqual(X.shape[0], 3)
        self.assertEqual(V.nnz, 0)
        self.assertNotIn("exclusive", tfidf.vocabulary_)
        self.assertAlmostEqual(tfidf.idf_[tfidf.vocabulary_["token"]], 1 + np.log(4 / 3))

    def test_length_scaler_fit_only_current_subset(self):
        scaler = StandardScaler()
        train, val = fitted_transforms(scaler, [[2.0], [4.0]], [[100.0]])
        np.testing.assert_allclose(scaler.mean_, [3.0])
        np.testing.assert_allclose(train, [[-1], [1]])
        np.testing.assert_allclose(val, [[97]])
