"""Stage-four QEvasion ablation. Reads only the frozen train and validation IDs."""
import argparse
import hashlib
import json
import logging
import os
import random
import tempfile
import warnings
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from train_qevasion import (
    BATCH, CONFIG, LABEL_ORDER, MAX_ITER, OUT as BASELINE, ROOT, SEED, THREADS,
    TOKEN_LIMIT, aligned_probabilities, load_splits, record, require, save_json, sha,
    validate_cache, plt,
)

OUT = ROOT / "results/segmentation/source"
POLICY = {
    "version": 1,
    "limit": TOKEN_LIMIT,
    "chunks": "non-overlapping WordPiece IDs; add CLS and SEP to each input",
    "pooling": "equal-weight arithmetic mean of native sentence embeddings",
    "normalization": "checkpoint native L2 per chunk; final L2 after averaging",
    "short_answers": "reuse baseline vectors",
    "questions": "reuse baseline vectors",
    "batch_size": BATCH,
    "threads": THREADS,
}
LOG = logging.getLogger(__name__)


def chunk_ids(tokenizer, ids):
    budget = TOKEN_LIMIT - tokenizer.num_special_tokens_to_add(pair=False)
    require(budget > 0, "Invalid token budget")
    return [ids[start:start + budget] for start in range(0, len(ids), budget)]


def model_input(tokenizer, ids):
    wrapped = tokenizer.build_inputs_with_special_tokens(ids)
    require(len(wrapped) <= TOKEN_LIMIT, "Chunk exceeds model limit")
    output = {"input_ids": wrapped, "attention_mask": [1] * len(wrapped)}
    if "token_type_ids" in tokenizer.model_input_names:
        output["token_type_ids"] = tokenizer.create_token_type_ids_from_sequences(ids)
    return output


def check_reuse(features, baseline, long_mask):
    require(features[:, :384].tobytes() == baseline[:, :384].tobytes(), "Question vectors changed")
    require(features[~long_mask].tobytes() == baseline[~long_mask].tobytes(), "Short features changed")
    require(np.allclose(np.linalg.norm(features[:, 384:], axis=1), 1, atol=1e-5),
            "Unexpected answer vector norms")


def baseline_vectors(frame, snapshot, provenance):
    info = json.loads((BASELINE / "minilm_none_C1/config.json").read_text(encoding="utf-8"))
    require(info["revision"] == snapshot.name and info["provenance"] == provenance,
            "Stage-three baseline provenance mismatch")
    require(all(sha(snapshot / name) == digest for name, digest in info["snapshot_files"].items()),
            "Stage-three checkpoint differs from local snapshot")
    path = ROOT / ".cache/qevasion-embeddings" / info["cache"]
    with np.load(path, allow_pickle=False) as archive:
        features = validate_cache(archive, path.stem, frame.id.to_numpy(dtype=str))
    return features, info, sha(path)


def encode_long(frame, snapshot, baseline, long_mask):
    from sentence_transformers import SentenceTransformer
    process = psutil.Process()
    rss_start = process.memory_info().rss
    start = perf_counter()
    model = SentenceTransformer(str(snapshot), device="cpu", local_files_only=True)
    model.eval().requires_grad_(False)
    tokenizer = model.tokenizer
    specials = tokenizer.num_special_tokens_to_add(pair=False)
    require(model.max_seq_length == TOKEN_LIMIT and specials == 2, "Unexpected checkpoint limit")
    require(model.get_embedding_dimension() == 384 and model[2].__class__.__name__ == "Normalize",
            "Unexpected checkpoint architecture")
    codes, texts = pd.factorize(frame.loc[long_mask, "b"])
    segments, row_lengths, owners = [], [], []
    for owner, text in enumerate(texts):
        ids = tokenizer(text.strip(), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        chunks = chunk_ids(tokenizer, ids)
        require([token for chunk in chunks for token in chunk] == ids, "Incomplete answer coverage")
        row_lengths.append((len(ids) + specials, len(chunks)))
        segments.extend(model_input(tokenizer, chunk) for chunk in chunks)
        owners.extend([owner] * len(chunks))
    length_array = np.asarray(row_lengths)
    require(np.array_equal(length_array[codes, 0], frame.loc[long_mask, "answer_tokens"].to_numpy()),
            "Segmentation tokenizer lengths differ from audited lengths")
    LOG.info("Encoding %d chunks from %d unique long answers (%d rows)", len(segments), len(texts), len(codes))
    sums = np.zeros((len(texts), 384), dtype=np.float64)
    order = sorted(range(len(segments)), key=lambda i: -len(segments[i]["input_ids"]))
    for offset in range(0, len(order), BATCH):
        batch_ids = order[offset:offset + BATCH]
        inputs = tokenizer.pad([segments[i] for i in batch_ids], return_tensors="pt")
        require(inputs["input_ids"].shape[1] <= TOKEN_LIMIT, "Padded input exceeds model limit")
        with torch.inference_mode():
            output = model(dict(inputs))["sentence_embedding"].numpy()
        np.add.at(sums, [owners[i] for i in batch_ids], output)
        if offset % (BATCH * 60) == 0:
            LOG.info("Encoded %d/%d chunks", min(offset + BATCH, len(order)), len(order))
    means = sums / length_array[:, 1, None]
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    features = baseline.copy()
    features[long_mask, 384:] = means[codes].astype(np.float32)
    counts = np.ones(len(frame), dtype=np.int32)
    counts[long_mask] = length_array[codes, 1]
    memory = process.memory_info()
    detail = {"encode_seconds": perf_counter() - start, "unique_long_answers": len(texts),
              "encoded_chunks": len(segments), "rss_start_mib": rss_start / 2**20,
              "rss_after_mib": memory.rss / 2**20,
              "peak_working_set_mib": memory.peak_wset / 2**20}
    return features, counts, detail


def segmented_features(frame, snapshot, baseline, baseline_digest):
    ids = frame.id.to_numpy(dtype=str)
    long_mask = frame.answer_tokens.to_numpy() > TOKEN_LIMIT
    key = hashlib.sha256(json.dumps([baseline_digest, POLICY], sort_keys=True).encode()).hexdigest()
    folder = ROOT / ".cache/qevasion-segments"
    folder.mkdir(exist_ok=True)
    path = folder / f"{key}.npz"
    hit = path.exists()
    LOG.info("Segment cache %s", "hit" if hit else "miss")
    if not hit:
        features, counts, detail = encode_long(frame, snapshot, baseline, long_mask)
        check_reuse(features, baseline, long_mask)
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
            tmp = type(path)(handle.name)
            np.savez(handle, key=key, ids=ids, features=features, counts=counts,
                     detail=json.dumps(detail),
                     feature_sha256=hashlib.sha256(features.tobytes()).hexdigest())
        try:
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as archive:
        features = validate_cache(archive, key, ids)
        counts = archive["counts"]
        detail = json.loads(archive["detail"].item())
    expected = np.maximum(1, (frame.answer_tokens.to_numpy() - 2 + 253) // 254)
    require(np.array_equal(counts, expected), "Cached chunk counts disagree with complete token coverage")
    check_reuse(features, baseline, long_mask)
    return features, counts, detail | {"hit": hit, "cache": path.name, "cache_bytes": path.stat().st_size}


def fit(train, val, features, name, weight, source):
    start = perf_counter()
    model = LogisticRegression(C=1, solver="lbfgs", l1_ratio=0, tol=1e-4, max_iter=MAX_ITER,
                               random_state=SEED, class_weight=weight)
    with threadpool_limits(THREADS), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(features[:len(train)], train.label)
    seconds = perf_counter() - start
    require(not any(issubclass(w.category, ConvergenceWarning) for w in caught), f"{name} did not converge")
    tick = perf_counter()
    probabilities = aligned_probabilities(model, features[len(train):])
    config = {"C": 1, "solver": "lbfgs", "penalty": "l2", "tol": 1e-4,
              "max_iter": MAX_ITER, "n_iter": model.n_iter_.tolist(), "converged": True,
              "class_weight": weight, "fit_seconds": seconds, "predict_seconds": perf_counter() - tick,
              "features": 768, "seed": SEED, "device": "cpu", "representation": source}
    return record(name, config, val, probabilities, output=OUT)


def analyze(val, results):
    cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    pd.DataFrame(results).T[cols].to_csv(OUT / "comparison.csv", index_label="setting")
    pd.DataFrame([{"setting": name, "length_group": group, **{k: m[k] for k in cols},
                   **{f"support_{j}": m["by_class"][j]["support"] for j in LABEL_ORDER}}
                  for name, r in results.items() for group, m in r["by_length"].items()]).to_csv(
                      OUT / "length_groups.csv", index=False)
    pairs = val[["id", "label", "answer_tokens", "evasion_label"]].rename(columns={"label": "gold"}).set_index("id")
    pairs["over_256"] = pairs.answer_tokens.gt(TOKEN_LIMIT)
    for name in results:
        pp = pd.read_csv(OUT / name / "predictions.csv").set_index("id", verify_integrity=True)
        require(pp.gold.equals(pairs.gold), f"Validation gold mismatch in {name}")
        pairs[name] = pp.prediction
    for before, after in (("A", "C"), ("B", "D")):
        old, new = pairs[before].eq(pairs.gold), pairs[after].eq(pairs.gold)
        pairs[before + after] = np.select([~old & new, old & ~new, old & new],
                                        ["corrected", "regressed", "both_correct"], "both_wrong")
    pairs.to_csv(OUT / "paired_predictions.csv")
    pd.concat([pairs.groupby(["over_256", "gold", key]).size().rename("count").reset_index()
               .rename(columns={key: "outcome"}).assign(comparison=key) for key in ("AC", "BD")]).to_csv(
                   OUT / "paired_counts.csv", index=False)
    prior = set(pd.read_csv(BASELINE / "review_cases.csv").id)
    changed = pairs.A.ne(pairs.C) | pairs.B.ne(pairs.D)
    review = pairs.loc[pairs.index.isin(prior) | changed].copy()
    review["stage_three_candidate"] = review.index.isin(prior)
    review["key_information_after_cutoff"] = "to_review"
    review["missing_information_recovered"] = "to_review"
    review["possible_pooling_dilution"] = "to_review"
    review["alternative_error_explanation"] = "to_review"
    review.to_csv(OUT / "review_cases.csv")
    chart = pd.DataFrame({name: [r["macro_f1"], r["by_length"]["at_most_256"]["macro_f1"],
                                 r["by_length"]["over_256"]["macro_f1"]] for name, r in results.items()},
                         index=["Overall", "≤256 tokens", ">256 tokens"])
    ax = chart.plot.bar(rot=0, figsize=(8, 4), color=["#316887", "#b25c45", "#668455", "#8b7698"])
    ax.set(ylabel="Macro-F1", ylim=(0, 1), title="QEvasion validation · controlled ablation")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Setting", frameon=False)
    ax.figure.tight_layout()
    for ext in ("png", "pdf"):
        ax.figure.savefig(OUT / f"comparison.{ext}", dpi=220)
    plt.close(ax.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    train, val, provenance = load_splits()
    frame = pd.concat([train, val])
    snapshot = ROOT / ".cache/verified" / CONFIG["tokenizer_revision"]
    baseline, info, digest = baseline_vectors(frame, snapshot, provenance)
    results = {"A": fit(train, val, baseline, "A", None, "default truncation"),
               "B": fit(train, val, baseline, "B", "balanced", "default truncation")}
    require(sha(OUT / "A/predictions.csv") == sha(BASELINE / "minilm_none_C1/predictions.csv"),
            "Stage-three A predictions did not reproduce")
    LOG.info("A reproduced stage-three predictions byte-for-byte; B is newly fitted")
    segments, counts, detail = segmented_features(frame, snapshot, baseline, digest)
    results["C"] = fit(train, val, segments, "C", None, POLICY)
    results["D"] = fit(train, val, segments, "D", "balanced", POLICY)
    pd.DataFrame({"id": frame.id, "split": ["train"] * len(train) + ["validation"] * len(val),
                  "answer_tokens": frame.answer_tokens, "chunks": counts}).to_csv(
                      OUT / "chunk_counts.csv", index=False)
    analyze(val, results)
    distribution = {str(k): int(v) for k, v in sorted(pd.Series(counts).value_counts().items())}
    save_json(OUT / "run.json", {"data": provenance, "encoder_revision": info["revision"],
                                "baseline_cache_sha256": digest, "segment_policy": POLICY,
                                "chunks_per_row": distribution, **detail, "seconds": perf_counter() - start})
    LOG.info("Completed in %.2fs", perf_counter() - start)


if __name__ == "__main__":
    main()
