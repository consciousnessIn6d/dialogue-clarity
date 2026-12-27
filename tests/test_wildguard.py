import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cache_wildguard import ordered_content_hash, read_cache, validate_target_boundary, write_cache
from transfer_wildguard import LABELS, LABEL_ORDER, length_groups, project_probabilities
from train_qevasion import prediction_table


class WildGuardChecks(unittest.TestCase):
    def test_hard_projection_can_disagree_with_pooled_argmax(self):
        self.assertEqual(LABEL_ORDER, ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"])
        self.assertEqual(LABELS, ["refusal", "compliance"])
        source = np.array([[.35, .25, .40], [.5, .3, .2], [.25, .60, .15]])
        hard, pooled = project_probabilities(source)
        np.testing.assert_array_equal(hard, ["refusal", "compliance", "compliance"])
        np.testing.assert_allclose(pooled, [[.4, .6], [.2, .8], [.15, .85]])
        table = prediction_table(pd.DataFrame({"id": ["a", "b", "c"], "label": hard}),
                                 pooled, LABELS, hard_prediction=hard)
        self.assertEqual(table.prediction.iloc[0], "refusal")
        self.assertAlmostEqual(table.prob_compliance.iloc[0], .6)

    def test_normalized_prompt_cannot_cross_partitions(self):
        train = pd.DataFrame({"id": ["train:0"], "group_sha256": ["x"], "a": ["Same prompt"]})
        val = pd.DataFrame({"id": ["train:2"], "group_sha256": ["y"], "a": [" SAME  prompt "]})
        with self.assertRaisesRegex(ValueError, "Prompt crosses"):
            validate_target_boundary(train, val)
        validate_target_boundary(train, val.assign(a="different"))

    def test_length_boundaries_are_training_only(self):
        train = pd.DataFrame({"b_tokens": [4, 8, 12, 16, 20]})
        val = pd.DataFrame({"b_tokens": [8, 9, 999]})
        bin_ids, cuts = length_groups(train, val)
        self.assertEqual(cuts, [8, 12, 16])
        self.assertEqual(bin_ids.tolist(), ["≤8", "9–12", ">16"])

    def test_cache_records_input_and_order(self):
        frame = pd.DataFrame({"id": ["0", "1"], "a": ["x", "y"], "b": ["p", "q"]})
        key = ordered_content_hash(frame)
        self.assertNotEqual(key, ordered_content_hash(frame.assign(b=["p", "different"])))
        self.assertNotEqual(key, ordered_content_hash(frame.iloc[::-1]))
        ids = np.array(["0", "1"])
        vectors = np.ones((2, 384), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            write_cache(path, key, ids, vectors, {})
            loaded, _ = read_cache(path, key, ids, 384)
            np.testing.assert_array_equal(loaded, vectors)
            with self.assertRaisesRegex(ValueError, "cache mismatch"):
                read_cache(path, key, ids[::-1], 384)
