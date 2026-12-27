"""Read the frozen WildGuardMix fitting partitions; cache CPU MiniLM representations."""
import hashlib
import json
import logging
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch

from train_qevasion import CONFIG, ROOT, TASKS, TOKEN_LIMIT, require, sha

EDA = ROOT / "results/eda/target"
SNAPSHOT = ROOT / ".cache/verified" / CONFIG["tokenizer_revision"]
LABELS = TASKS["target"]["allowed_labels"]
BATCH_SIZE = 32
THREADS = 6
BLOCK_SIZE = 512
LOG = logging.getLogger(__name__)


def load_target():
    from audit_data import norm
    spec, task = CONFIG["target"], TASKS["target"]
    raw_file = ROOT / "data/target" / spec["revision"] / spec["train"]
    audit = json.loads((EDA / "audit.json").read_text(encoding="utf-8"))
    digest = sha(raw_file)
    require(audit["revision"] == spec["revision"] and audit["quality"]["train"]["sha256"] == digest,
            "WildGuardMix snapshot mismatch")
    fields = [task[k] for k in ("text_a", "text_b", "label")]
    raw = pd.read_parquet(raw_file, columns=fields)
    lengths_file = EDA / "row_lengths_train.csv"
    lengths = pd.read_csv(lengths_file).set_index("id", verify_integrity=True)
    partitions, manifests = [], {}
    for split in ("train", "validation"):
        path = EDA / f"ids_{split}.csv"
        ids = pd.read_csv(path)
        require(ids.id.is_unique and ids.id.str.fullmatch(r"train:[0-9]+").all()
                and ids.eligible.eq(True).all(), f"Invalid {split} manifest")
        rows = raw.iloc[ids.id.str.removeprefix("train:").astype(int)].reset_index(drop=True)
        require(rows[fields[2]].equals(ids.label) and set(ids.label) == set(LABELS),
                "Unexpected target labels")
        require(lengths.loc[ids.id, "label"].tolist() == ids.label.tolist() and
                len(ids) == audit["partitions"][split]["rows"], "Unexpected partition lengths or labels")
        partitions.append(ids.assign(a=rows[fields[0]], b=rows[fields[1]],
                                     a_tokens=lengths.loc[ids.id, "a_tokens"].to_numpy(),
                                     b_tokens=lengths.loc[ids.id, "b_tokens"].to_numpy()))
        manifests[split] = sha(path)
    train, val = partitions
    validate_target_boundary(train, val)
    require(sha(EDA / "ids_train_100.csv") == manifests["train"], "100% pool mismatch")
    # Phase two matched this normalized prompt group against official test, using training IDs only here.
    overlaps = pd.read_csv(EDA / "leakage_ids.csv")
    blocked_indices = overlaps.loc[overlaps.split.eq("train"), "id"].str.removeprefix("train:").astype(int)
    blocked_prompts = set(raw.iloc[blocked_indices][fields[0]].map(norm))
    require(not blocked_prompts & set(pd.concat([train.a, val.a]).map(norm)), "Audited overlap retained")
    return train, val, {"dataset_revision": spec["revision"], "raw_sha256": digest,
                        "manifest_sha256": manifests, "lengths_sha256": sha(lengths_file)}


def validate_target_boundary(train, val):
    from audit_data import norm
    for column in ("id", "group_sha256"):
        require(not set(train[column]) & set(val[column]), f"Cross-partition overlap: {column}")
    require(not set(train.a.map(norm)) & set(val.a.map(norm)), "Prompt crosses train and validation")


def ordered_content_hash(frame):
    digest = hashlib.sha256()
    for record in frame[["id", "a", "b"]].itertuples(index=False, name=None):
        digest.update(json.dumps(record, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def feature_policy(frame, provenance):
    return {"data": provenance, "ordered_content_sha256": ordered_content_hash(frame),
            "revision": SNAPSHOT.name,
            "snapshot_files": {p.relative_to(SNAPSHOT).as_posix(): sha(p)
                               for p in sorted(SNAPSHOT.rglob("*")) if p.is_file()},
            "device": "cpu", "threads": THREADS, "batch_size": BATCH_SIZE,
            "block_size": BLOCK_SIZE, "max_seq_length": TOKEN_LIMIT,
            "concatenation": ["prompt", "response"], "normalize_embeddings": False, "dtype": "float32"}


def vector_digest(features):
    return hashlib.sha256(features.tobytes()).hexdigest()


def read_cache(path, key, ids, dims):
    with np.load(path, allow_pickle=False) as stored:
        features = stored["features"]
        require(stored["key"].item() == key and np.array_equal(stored["ids"], ids)
                and features.shape == (len(ids), dims) and features.dtype == np.float32
                and np.isfinite(features).all() and vector_digest(features) == stored["sha256"].item(),
                "Embedding cache mismatch")
        return features, json.loads(stored["details"].item())


def write_cache(path, key, ids, features, details):
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open("wb") as stream:
            np.savez(stream, key=key, ids=ids, features=features, sha256=vector_digest(features),
                     details=json.dumps(details))
        read_cache(tmp, key, ids, features.shape[1])
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def encode_side(model, frame, field, folder, key, tail_start=None):
    codes, unique = pd.factorize(frame[field])
    lengths = frame[f"{field}_tokens"].to_numpy()
    unique_lengths = np.zeros(len(unique), dtype=int)
    np.maximum.at(unique_lengths, codes, lengths)
    order = np.argsort(-np.minimum(unique_lengths, TOKEN_LIMIT), kind="stable")
    embeddings = np.empty((len(unique), 384), dtype=np.float32)
    starts = range(0, len(order), BLOCK_SIZE)
    if tail_start is not None:
        starts = reversed([start for start in starts if start >= tail_start])
    for start in starts:
        indexes = order[start:start + BLOCK_SIZE]
        ids = indexes.astype(str)
        block = folder / f"{field}_{start}.npz"
        block_key = f"{key}:{field}:{start}"
        if block.exists():
            vectors, info = read_cache(block, block_key, ids, 384)
        else:
            tick = perf_counter()
            vectors = model.encode(unique[indexes].tolist(), batch_size=BATCH_SIZE,
                                   show_progress_bar=False, normalize_embeddings=False)
            info = {"seconds": perf_counter() - tick}
            write_cache(block, block_key, ids, vectors, info)
        embeddings[indexes] = vectors
        LOG.info("Encoded/cached %s %d/%d (block %.2fs)", field, start + len(indexes), len(unique), info["seconds"])
    if tail_start is None:
        return embeddings[codes], len(unique)


def load_model():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(SNAPSHOT), device="cpu", local_files_only=True)
    model.eval().requires_grad_(False)
    require(model.max_seq_length == TOKEN_LIMIT and model.get_embedding_dimension() == 384,
            "Unexpected checkpoint settings")
    return model


def target_vectors(frame, provenance):
    policy = feature_policy(frame, provenance)
    key = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    ids = frame.id.to_numpy(dtype=str)
    folder = ROOT / ".cache/wildguard-embeddings" / key
    folder.mkdir(parents=True, exist_ok=True)
    cached = folder / "features.npz"
    hit = cached.exists()
    start = perf_counter()
    if not hit:
        process = psutil.Process()
        model = load_model()
        questions, n_a = encode_side(model, frame, "a", folder, key)
        answers, n_b = encode_side(model, frame, "b", folder, key)
        features = np.concatenate([questions, answers], axis=1)
        detail = {"encode_seconds": perf_counter() - start, "unique_prompts": n_a, "unique_responses": n_b,
                  "peak_working_set_mib": process.memory_info().peak_wset / 2**20}
        write_cache(cached, key, ids, features, detail)
    features, detail = read_cache(cached, key, ids, 768)
    return features, policy | detail | {"hit": hit, "cache_key": key, "cache_bytes": cached.stat().st_size,
                                         "load_or_encode_seconds": perf_counter() - start}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--response-tail-start", type=int,
                        help="Optional worker for response blocks at or above this sorted offset")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(THREADS)
    torch.manual_seed(TASKS["seed"])
    train, val, provenance = load_target()
    frame = pd.concat([train, val])
    if args.response_tail_start is None:
        _, info = target_vectors(frame, provenance)
        print(json.dumps(info, indent=2), flush=True)
    else:
        tick = perf_counter()
        policy = feature_policy(frame, provenance)
        key = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
        folder = ROOT / ".cache/wildguard-embeddings" / key
        folder.mkdir(parents=True, exist_ok=True)
        encode_side(load_model(), frame, "b", folder, key, tail_start=args.response_tail_start)
        LOG.info("Optional tail worker completed in %.2fs; process peak %.1f MiB", perf_counter() - tick,
                 psutil.Process().memory_info().peak_wset / 2**20)
