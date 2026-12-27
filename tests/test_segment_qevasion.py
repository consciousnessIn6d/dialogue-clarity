import sys
import unittest
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from segment_qevasion import CONFIG, ROOT, TOKEN_LIMIT, check_reuse, chunk_ids, model_input


class SegmentationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        snapshot = ROOT / ".cache/verified" / CONFIG["tokenizer_revision"]
        cls.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)

    def test_boundaries_and_special_tokens(self):
        tokenizer = self.tokenizer
        for length, expected in [(254, [254]), (255, [254, 1]), (509, [254, 254, 1])]:
            with self.subTest(length=length):
                ids = list(range(1000, 1000 + length))
                chunks = chunk_ids(tokenizer, ids)
                self.assertEqual([len(chunk) for chunk in chunks], expected)
                self.assertEqual([i for chunk in chunks for i in chunk], ids)
                for chunk in chunks:
                    wrapped = model_input(tokenizer, chunk)
                    self.assertEqual(wrapped["input_ids"],
                                     [tokenizer.cls_token_id, *chunk, tokenizer.sep_token_id])
                    self.assertLessEqual(len(wrapped["input_ids"]), TOKEN_LIMIT)
                    self.assertEqual(len(wrapped["token_type_ids"]), len(wrapped["input_ids"]))

    def test_token_ids_match_original_tokenizer(self):
        text = "   Electrification isn't straightforward. " * 100 + "tail marker"
        tokenizer = self.tokenizer
        ids = tokenizer(text.strip(), add_special_tokens=False, truncation=False,
                        verbose=False)["input_ids"]
        chunks = chunk_ids(tokenizer, ids)
        native = tokenizer(text.strip(), add_special_tokens=True, truncation=True,
                           max_length=TOKEN_LIMIT)["input_ids"]
        self.assertEqual(model_input(tokenizer, chunks[0])["input_ids"], native)
        self.assertEqual([i for chunk in chunks for i in chunk], ids)
        self.assertEqual(chunks[-1][-2:], tokenizer("tail marker", add_special_tokens=False)["input_ids"])

    def test_bitwise_reuse(self):
        matrix = np.full((2, 768), 1 / np.sqrt(384), dtype=np.float32)
        modified = matrix.copy()
        modified[1, 384] *= -1
        long = np.array([False, True])
        check_reuse(modified, matrix, long)
        modified[0, 384] *= -1
        with self.assertRaisesRegex(ValueError, "Short features changed"):
            check_reuse(modified, matrix, long)
        modified[1, 0] *= -1
        with self.assertRaisesRegex(ValueError, "Question vectors changed"):
            check_reuse(modified, matrix, long)
