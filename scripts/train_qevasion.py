"""Fit and compare QEvasion baselines using the audited training and validation IDs."""
import hashlib
import json
import logging
import os
import platform
import random
import tempfile
import warnings
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from audit_data import CONFIG, LABELS, ROOT, TASKS, norm

LABEL_ORDER = LABELS["source"]
EDA = ROOT / "results/eda/source"
OUT = ROOT / "results/baselines/source"
SEED = TASKS["seed"]
C_GRID = (0.1, 1.0)
MAX_ITER = 1000
TOKEN_LIMIT = 256
BATCH = 8
THREADS = 6
LOG = logging.getLogger(__name__)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_splits():
    spec = CONFIG["source"]
    task = TASKS["source"]
    raw = ROOT / "data/source" / spec["revision"] / spec["train"]
    recorded = json.loads((EDA / "audit.json").read_text(encoding="utf-8"))
    digest = sha(raw)
    require(recorded["revision"] == spec["revision"] and
            recorded["quality"]["train"]["sha256"] == digest, "Official training snapshot hash mismatch")
    cols = [task["text_a"], task["text_b"], task["label"], "url", "title", "date",
            "president", "evasion_label"]
    original = pd.read_parquet(raw, columns=cols)
    lengths = pd.read_csv(EDA / "row_lengths_train.csv").set_index("id", verify_integrity=True)
    groups = original.url.map(norm).replace("", np.nan).fillna(
        original.title.map(norm) + "|" + original.date.map(norm))
    leaks = pd.read_csv(EDA / "leakage_ids.csv")
    risky_ids = leaks.loc[leaks.split.eq("train"), "id"].drop_duplicates()
    risky_groups = set(groups.iloc[risky_ids.str.removeprefix("train:").astype(int)])
    partitions, manifest_hashes = {}, {}
    for split in ("train", "validation"):
        file = EDA / f"ids_{split}.csv"
        ids = pd.read_csv(file)
        require(ids.id.is_unique and ids.id.str.fullmatch(r"train:[0-9]+").all() and
                ids.eligible.eq(True).all() and ids.group_sha256.notna().all(), f"Invalid {split} IDs")
        row_indices = ids.id.str.removeprefix("train:").astype(int)
        require(row_indices.max() < len(original), "Manifest refers to a nonexistent row")
        table = original.iloc[row_indices].reset_index(drop=True)
        actual = table[task["label"]].replace(task["aliases"])
        require(actual.equals(ids.label) and set(actual) == set(LABEL_ORDER), "Label mapping mismatch")
        require(lengths.loc[ids.id, "label"].tolist() == ids.label.tolist(), "Length table label mismatch")
        require(len(ids) == recorded["partitions"][split]["rows"], "Unexpected split size")
        require(not set(groups.iloc[row_indices]) & risky_groups, "Retained an audited leakage group")
        partitions[split] = ids.assign(a=table[task["text_a"]], b=table[task["text_b"]],
                                       president=table.president,
                                       evasion_label=table.evasion_label,
                                       answer_tokens=lengths.loc[ids.id, "b_tokens"].to_numpy())
        manifest_hashes[split] = sha(file)
    train, val = partitions.values()
    validate_boundary(train, val)
    return train, val, {"revision": spec["revision"], "raw_train_sha256": digest,
                        "manifest_sha256": manifest_hashes, "lengths_sha256": sha(EDA / "row_lengths_train.csv")}


def validate_boundary(train, val):
    for column in ("id", "group_sha256"):
        require(not set(train[column]) & set(val[column]), f"Cross-partition overlap: {column}")
    require(not set(train.b.map(norm)) & set(val.b.map(norm)), "Repeated answer across partitions")


def aligned_probabilities(model, X, label_order=LABEL_ORDER):
    positions = [list(model.classes_).index(label) for label in label_order]
    return model.predict_proba(X)[:, positions]


def prediction_table(val, probabilities, label_order=LABEL_ORDER, hard_prediction=None):
    require(probabilities.shape == (len(val), len(label_order)) and np.isfinite(probabilities).all()
            and (probabilities >= 0).all() and np.allclose(probabilities.sum(axis=1), 1),
            "Invalid probabilities")
    output = val[["id", "label"]].rename(columns={"label": "gold"}).copy()
    output["prediction"] = (np.asarray(label_order)[probabilities.argmax(axis=1)]
                            if hard_prediction is None else hard_prediction)
    require(output.prediction.isin(label_order).all(), "Invalid hard predictions")
    for index, label in enumerate(label_order):
        output[f"prob_{label}"] = probabilities[:, index]
    return output


def score(predictions, label_order=LABEL_ORDER):
    gold, pred = predictions.gold, predictions.prediction
    p, r, f, support = precision_recall_fscore_support(
        gold, pred, labels=label_order, zero_division=0)
    # Absent gold classes remain visible in per-class output. The fixed-label macro includes them.
    return {
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
        "by_class": {label: {"precision": float(p[i]), "recall": float(r[i]),
                             "f1": float(f[i]), "support": int(support[i])}
                     for i, label in enumerate(label_order)},
        "confusion_matrix": confusion_matrix(gold, pred, labels=label_order).tolist(),
        "label_order": label_order,
    }


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def record(name, model_config, val, probabilities, output=OUT):
    path = output / name
    path.mkdir(exist_ok=True)
    predictions = prediction_table(val, probabilities)
    predictions.to_csv(path / "predictions.csv", index=False)
    metrics = score(predictions)
    long = val.answer_tokens.gt(TOKEN_LIMIT)
    metrics["by_length"] = {key: score(predictions[mask]) for key, mask in
                            (("at_most_256", ~long), ("over_256", long)) if mask.any()}
    save_json(path / "metrics.json", metrics)
    save_json(path / "config.json", model_config)
    pd.DataFrame(metrics["confusion_matrix"], index=LABEL_ORDER, columns=LABEL_ORDER).to_csv(
        path / "confusion.csv", index_label="gold")
    errors = predictions[predictions.gold.ne(predictions.prediction)].join(
        val[["answer_tokens", "president", "evasion_label"]])
    errors.to_csv(path / "errors.csv", index=False)
    LOG.info("%s Accuracy %.4f Macro-F1 %.4f (%s)", name, metrics["accuracy"],
             metrics["macro_f1"], model_config)
    return metrics


def validate_cache(archive, key, ids):
    require(archive["key"].item() == key and np.array_equal(archive["ids"], ids),
            "Embedding key or ordered IDs mismatch")
    features = archive["features"]
    require(features.shape == (len(ids), 768) and features.dtype == np.float32
            and np.isfinite(features).all() and
            archive["feature_sha256"].item() == hashlib.sha256(features.tobytes()).hexdigest(),
            "Invalid embedding matrix or checksum")
    return features


def embeddings(frame, snapshot, provenance):
    policy = {"revision": snapshot.name, "snapshot_files": {
        p.relative_to(snapshot).as_posix(): sha(p) for p in sorted(snapshot.rglob("*")) if p.is_file()
    }, "max_seq_length": TOKEN_LIMIT, "concatenation": ["question", "interview_answer"],
        "normalize_embeddings": False, "dtype": "float32", "device": "cpu",
        "batch_size": BATCH, "threads": THREADS, "provenance": provenance}
    ids = frame.id.to_numpy(dtype=str)
    digest = hashlib.sha256(json.dumps([policy, ids.tolist()], sort_keys=True).encode()).hexdigest()
    folder = ROOT / ".cache/qevasion-embeddings"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{digest}.npz"
    LOG.info("MiniLM embeddings %s; cache %s", digest, "hit" if path.exists() else "miss")
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            return validate_cache(archive, digest, ids), policy | {"cache": path.name, "hit": True}
    from sentence_transformers import SentenceTransformer
    start = perf_counter()
    model = SentenceTransformer(str(snapshot), device="cpu", local_files_only=True)
    require(model.max_seq_length == TOKEN_LIMIT and model.get_sentence_embedding_dimension() == 384,
            "Unexpected encoder shape or truncation limit")
    model.eval()
    model.requires_grad_(False)
    vectors = []
    for col in ("a", "b"):
        codes, unique = pd.factorize(frame[col])
        LOG.info("Encoding %s: %d distinct texts", col, len(unique))
        encoded = model.encode(unique.tolist(), batch_size=BATCH, show_progress_bar=True,
                               normalize_embeddings=False)
        vectors.append(encoded[codes])
    features = np.concatenate(vectors, axis=1)
    blob_hash = hashlib.sha256(features.tobytes()).hexdigest()
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temporary:
        temp_path = Path(temporary.name)
        np.savez(temporary, key=digest, ids=ids, features=features, feature_sha256=blob_hash)
    try:
        with np.load(temp_path, allow_pickle=False) as archive:
            validate_cache(archive, digest, ids)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    return features, policy | {"cache": path.name, "hit": False, "encode_seconds": perf_counter() - start}


def compare_lr(prefix, X, V, train, val, representation, weights, results):
    for weight in weights:
        for c in C_GRID:
            model = LogisticRegression(C=c, class_weight=weight, solver="lbfgs", l1_ratio=0,
                                       max_iter=MAX_ITER, tol=1e-4, random_state=SEED)
            start = perf_counter()
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(THREADS):
                warnings.simplefilter("always")
                model.fit(X, train.label)
            elapsed = perf_counter() - start
            convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
            config = representation | {"features": X.shape[1], "C": c, "class_weight": weight,
                                        "solver": "lbfgs", "penalty": "l2", "tol": 1e-4, "max_iter": MAX_ITER,
                                        "n_iter": model.n_iter_.tolist(), "converged": not convergence,
                                        "warnings": [str(w.message) for w in caught], "fit_seconds": elapsed}
            name = f"{prefix}_{weight or 'none'}_C{c:g}"
            start = perf_counter()
            probabilities = aligned_probabilities(model, V)
            config["predict_seconds"] = perf_counter() - start
            results[name] = record(name, config, val, probabilities)


def comparison_plot(results, selected):
    names = ["Majority", "TF-IDF unigram", "TF-IDF uni + bigram", "MiniLM + LR"]
    scores = pd.DataFrame([results[name] for name in selected], index=names)
    ax = scores[["accuracy", "macro_f1"]].rename(
        columns={"accuracy": "Accuracy", "macro_f1": "Macro-F1"}).plot.bar(
            rot=0, figsize=(8, 3.8), color=["#316887", "#b25c45"])
    ax.set(ylim=(0, 1), ylabel="Score", title="QEvasion validation performance")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.figure.tight_layout()
    for extension in ("png", "pdf"):
        ax.figure.savefig(OUT / f"comparison.{extension}", dpi=220)
    plt.close(ax.figure)


def main():
    import torch
    import importlib.metadata
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "run.log", mode="w", encoding="utf-8"),
                                  logging.StreamHandler()])
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    train, val, provenance = load_splits()
    LOG.info("Fixed QEvasion splits: train %d, validation %d", len(train), len(val))
    summary = {"seed": SEED, "device": "cpu", "threads": THREADS, "python": platform.python_version(),
               "numpy": np.__version__, "scikit_learn": sklearn.__version__, "torch": str(torch.__version__),
               "sentence_transformers": importlib.metadata.version("sentence-transformers"),
               "data": provenance,
               "encoder_revision": CONFIG["tokenizer_revision"], "c_grid": C_GRID,
               "truncation": {split: {key: {"n": len(f), "over_256": int(f.answer_tokens.gt(256).sum())}
                                      for key, f in [("ALL", frame), *frame.groupby("label")]}
                              for split, frame in (("train", train), ("validation", val))}}
    results = {}
    tick = perf_counter()
    majority = train.label.value_counts().idxmax()
    majority_fit_seconds = perf_counter() - tick
    tick = perf_counter()
    majority_prob = np.zeros((len(val), len(LABEL_ORDER)))
    majority_prob[:, LABEL_ORDER.index(majority)] = 1
    results["majority"] = record("majority", {"majority_label": majority, "features": 0,
                                             "fit_seconds": majority_fit_seconds,
                                             "predict_seconds": perf_counter() - tick}, val, majority_prob)
    train_text = train.a + " [SEP] " + train.b
    val_text = val.a + " [SEP] " + val.b
    for prefix, grams in (("unigram", (1, 1)), ("bigram", (1, 2))):
        LOG.info("Fitting %s TF-IDF on training only", prefix)
        vectorizer = TfidfVectorizer(ngram_range=grams, min_df=2, sublinear_tf=True)
        tick = perf_counter()
        X = vectorizer.fit_transform(train_text)
        V = vectorizer.transform(val_text)
        compare_lr(prefix, X, V, train, val, {"n_gram_range": grams, "min_df": 2, "sublinear_tf": True,
                                             "vectorizer_defaults": "scikit-learn defaults for other options",
                                             "vectorization_seconds": perf_counter() - tick},
                   (None, "balanced"), results)
    snapshot = ROOT / ".cache/verified" / CONFIG["tokenizer_revision"]
    features, encoder_config = embeddings(pd.concat([train, val]), snapshot, provenance)
    compare_lr("minilm", features[:len(train)], features[len(train):], train, val, encoder_config, (None,), results)
    # Tie-breaking follows search order. Each family winner is selected on validation Macro-F1.
    selected = ["majority", *[max((name for name in results if name.startswith(prefix)),
                                  key=lambda name: results[name]["macro_f1"])
                               for prefix in ("unigram_", "bigram_", "minilm_")]]
    summary["family_winners"] = selected
    summary["seconds"] = perf_counter() - start
    save_json(OUT / "run.json", summary)
    pd.DataFrame.from_dict({name: {k: result[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
                            for name, result in results.items()}, orient="index").to_csv(
        OUT / "comparison.csv", index_label="run")
    comparison_plot(results, selected)
    LOG.info("Completed in %.2fs. Family winners %s", summary["seconds"], selected)


if __name__ == "__main__":
    main()
