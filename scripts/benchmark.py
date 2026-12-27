"""CPU inference only, with synthetic English question/answer pairs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from datasets import Dataset
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

root = Path(__file__).resolve().parents[1]
model_id = "sentence-transformers/all-MiniLM-L6-v2"
parser = argparse.ArgumentParser()
parser.add_argument("--local-snapshot", type=Path,
                    help="Verified model directory named after the Hub commit SHA")
args = parser.parse_args()
pairs = [(f"When does service {i} start?", "The schedule is under review. " * n)
         for i, n in enumerate([2, 8, 24, 64] * 8)]
frame = pd.DataFrame(pairs, columns=["question", "answer"])
assert Dataset.from_pandas(frame).num_rows == 32
assert TfidfVectorizer().fit_transform(frame.question).shape[0] == 32
torch.set_num_threads(min(6, torch.get_num_threads()))
proc = psutil.Process()
rss_before = proc.memory_info().rss
start = time.perf_counter()
if args.local_snapshot:
    revision = args.local_snapshot.name
    model = SentenceTransformer(str(args.local_snapshot.resolve()), device="cpu", local_files_only=True)
else:
    revision = HfApi().model_info(model_id).sha
    model = SentenceTransformer(model_id, revision=revision, device="cpu",
                                cache_folder=str(root / ".cache/models"))
load_seconds = time.perf_counter() - start
model.encode(["A warm-up sentence."])
times = []
for _ in range(3):
    start = time.perf_counter()
    vectors = [model.encode(frame[col].tolist(), batch_size=8) for col in frame]
    features = np.concatenate(vectors, axis=1)
    times.append(time.perf_counter() - start)
assert features.shape == (32, 768) and np.isfinite(features).all()
memory = proc.memory_info()
result = dict(model=model_id, revision=revision, device=str(model.device),
              cpu_threads=torch.get_num_threads(), batch=8, pairs=32, max_tokens=model.max_seq_length,
              dimensions=features.shape, seconds=times, load_seconds=load_seconds,
              pairs_per_second=32 / float(np.median(times)), rss_before_mib=rss_before / 2**20,
              rss_after_mib=memory.rss / 2**20,
              process_peak_mib=(getattr(memory, "peak_wset", None) or memory.peak_rss) / 2**20)
out = root / "results/encoding.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(out.read_text(encoding="utf-8"))
