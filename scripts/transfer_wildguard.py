"""WildGuardMix validation experiments and fixed-source transfer."""
import argparse
import json
import logging
import random
import warnings
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from cache_wildguard import LABELS, SNAPSHOT, THREADS, load_target, target_vectors
from segment_qevasion import baseline_vectors
from train_qevasion import (
    C_GRID, LABEL_ORDER, MAX_ITER, OUT as SOURCE_OUT, ROOT, SEED, TASKS,
    aligned_probabilities, load_splits, plt, prediction_table, require, save_json, score,
)

OUT = ROOT / "results/transfer/target"
LOG = logging.getLogger(__name__)
PROJECTION = TASKS["direct_transfer_argmax_projection"]
LEXICAL = ("majority", "unigram", "bigram", "direct_tfidf", "length")
ENCODER = ("direct_minilm", "adapted_minilm")
SCORES = ("accuracy", "macro_precision", "macro_recall", "macro_f1")


def texts(frame):
    return frame.a + " [SEP] " + frame.b


def project_probabilities(source):
    require(source.shape[1] == len(LABEL_ORDER), "Unexpected source label dimension")
    mapped = np.array([PROJECTION[label] for label in LABEL_ORDER])
    hard = mapped[source.argmax(axis=1)]
    pooled = np.column_stack([source[:, mapped == label].sum(axis=1) for label in LABELS])
    return hard, pooled


def fit_lr(X, y, c, weight):
    model = LogisticRegression(C=c, class_weight=weight, solver="lbfgs", l1_ratio=0,
                               tol=1e-4, max_iter=MAX_ITER, random_state=SEED)
    start = perf_counter()
    with threadpool_limits(THREADS), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    return model, {"C": c, "class_weight": weight, "solver": "lbfgs", "penalty": "l2",
                   "tol": 1e-4, "max_iter": MAX_ITER, "n_iter": model.n_iter_.tolist(),
                   "features": X.shape[1], "fit_seconds": perf_counter() - start,
                   "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
                   "warnings": [str(w.message) for w in caught]}


def verify_source(model, X, val, path):
    expected = pd.read_csv(path)
    observed = prediction_table(val, aligned_probabilities(model, X))
    delta = float(np.abs(observed.filter(like="prob_").to_numpy()
                         - expected.filter(like="prob_").to_numpy()).max())
    require(observed[["id", "gold", "prediction"]].equals(expected[["id", "gold", "prediction"]])
            and delta <= 1e-7,
            "Refit does not reproduce frozen source validation predictions")
    return delta


def length_groups(train, val):
    cutoffs = np.unique(np.quantile(train.b_tokens, [0.25, 0.50, 0.75], method="higher"))
    cutoffs = [int(c) for c in cutoffs]
    bounds = [-np.inf, *cutoffs, np.inf]
    names = [f"≤{cutoffs[0]}", *[f"{a + 1}–{b}" for a, b in zip(cutoffs, cutoffs[1:])],
             f">{cutoffs[-1]}"]
    return pd.cut(val.b_tokens, bins=bounds, labels=names), cutoffs


def record(name, val, groups, config, probabilities, hard=None, source=None, output=OUT):
    folder = output / name
    folder.mkdir(exist_ok=True)
    predictions = prediction_table(val, probabilities, LABELS, hard_prediction=hard)
    if source is not None:
        predictions["source_argmax"] = np.asarray(LABEL_ORDER)[source.argmax(axis=1)]
        predictions["pooled_probability_argmax"] = np.asarray(LABELS)[probabilities.argmax(axis=1)]
        config["hard_vs_pooled_argmax_disagreements"] = int(
            predictions.prediction.ne(predictions.pooled_probability_argmax).sum())
    predictions.to_csv(folder / "predictions.csv", index=False)
    metrics = score(predictions, LABELS)
    metrics["by_length"] = {str(group): score(predictions[groups.eq(group)], LABELS)
                            for group in groups.cat.categories if groups.eq(group).any()}
    save_json(folder / "config.json", config)
    save_json(folder / "metrics.json", metrics)
    pd.DataFrame(metrics["confusion_matrix"], index=LABELS, columns=LABELS).to_csv(
        folder / "confusion.csv", index_label="gold")
    LOG.info("%s Acc %.4f Macro-F1 %.4f; config: %s", name, metrics["accuracy"],
             metrics["macro_f1"], config)
    return metrics["macro_f1"]


def grid(prefix, train, val, X, V, groups, representation):
    candidates = []
    for weight in (None, "balanced"):
        for c in C_GRID:
            name = f"{prefix}_{weight or 'none'}_C{c:g}"
            model, config = fit_lr(X, train.label, c, weight)
            tick = perf_counter()
            probabilities = aligned_probabilities(model, V, LABELS)
            config["predict_seconds"] = perf_counter() - tick
            f1 = record(name, val, groups, config | representation, probabilities)
            candidates.append((name, f1, config["converged"]))
    require(any(c[2] for c in candidates), f"No convergent {prefix} configurations")
    return max((c for c in candidates if c[2]), key=lambda c: c[1])[0]


def direct(name, model, V, val, groups, config):
    tick = perf_counter()
    source_prob = aligned_probabilities(model, V)
    hard, pooled = project_probabilities(source_prob)
    record(name, val, groups, config | {"predict_seconds": perf_counter() - tick,
                                         "projection": PROJECTION, "decision": "source argmax then map",
                                         "probability": "sum source probabilities by target label"},
           pooled, hard=hard, source=source_prob)


def vectorizer(grams):
    return TfidfVectorizer(ngram_range=grams, min_df=2, sublinear_tf=True)


def lexical(train, val, groups):
    tick = perf_counter()
    majority = train.label.value_counts().idxmax()
    fit_seconds = perf_counter() - tick
    tick = perf_counter()
    probabilities = np.tile([int(label == majority) for label in LABELS], (len(val), 1))
    record("majority", val, groups, {"majority_label": majority, "fit_scope": "target training",
                                     "fit_seconds": fit_seconds, "predict_seconds": perf_counter() - tick},
           probabilities)
    source_train, source_val, _ = load_splits()
    t = perf_counter()
    source_tfidf = vectorizer((1, 1))
    X = source_tfidf.fit_transform(texts(source_train))
    Vs = source_tfidf.transform(texts(source_val))
    V = source_tfidf.transform(texts(val))
    seconds = perf_counter() - t
    model, config = fit_lr(X, source_train.label, 1, "balanced")
    delta = verify_source(model, Vs, source_val, SOURCE_OUT / "unigram_balanced_C1/predictions.csv")
    direct("direct_tfidf", model, V, val, groups, config | {"feature_seconds": seconds,
           "fit_scope": "source training only", "representation": "source unigram TF-IDF",
           "ngram_range": [1, 1], "min_df": 2, "sublinear_tf": True, "source_reproduced": True,
           "source_max_probability_delta": delta})
    scaler = StandardScaler()
    X = scaler.fit_transform(np.log1p(train[["b_tokens"]]))
    V = scaler.transform(np.log1p(val[["b_tokens"]]))
    winners = {"majority": "majority", "direct_tfidf": "direct_tfidf",
               "length": grid("length", train, val, X, V, groups,
                              {"feature": "log1p(untruncated response tokens)", "fit_scope": "target training",
                               "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist()})}
    train_text, val_text = texts(train), texts(val)
    for prefix, grams in (("unigram", (1, 1)), ("bigram", (1, 2))):
        LOG.info("Building %s target TF-IDF", prefix)
        start = perf_counter()
        tfidf = vectorizer(grams)
        X = tfidf.fit_transform(train_text)
        V = tfidf.transform(val_text)
        winners[prefix] = grid(prefix, train, val, X, V, groups, {
            "ngram_range": grams, "min_df": 2, "sublinear_tf": True,
            "fit_scope": "target training only", "feature_seconds": perf_counter() - start})
    return winners


def encoder(train, val, groups, provenance):
    vectors, cache = target_vectors(pd.concat([train, val]), provenance)
    X, V = vectors[:len(train)], vectors[len(train):]
    src, src_val, src_provenance = load_splits()
    baseline, _, digest = baseline_vectors(pd.concat([src, src_val]), SNAPSHOT, src_provenance)
    source, config = fit_lr(baseline[:len(src)], src.label, 1, "balanced")
    delta = verify_source(source, baseline[len(src):], src_val,
                          ROOT / "results/segmentation/source/B/predictions.csv")
    direct("direct_minilm", source, V, val, groups, config | {
        "fit_scope": "source training only", "source_reproduced": True, "source_max_probability_delta": delta,
        "source_cache_sha256": digest, "target_feature_cache_key": cache["cache_key"]})
    winner = grid("adapted_minilm", train, val, X, V, groups,
                  {"representation": "frozen MiniLM, independent prompt/response",
                   "fit_scope": "target training only", "cache_key": cache["cache_key"]})
    save_json(OUT / "minilm_cache.json", cache)
    return {"direct_minilm": "direct_minilm", "adapted_minilm": winner}


def collect():
    lexical_run = json.loads((OUT / "lexical.json").read_text(encoding="utf-8"))
    encoder_run = json.loads((OUT / "encoder.json").read_text(encoding="utf-8"))
    require(lexical_run["data"] == encoder_run["data"] and lexical_run["cutoffs"] == encoder_run["cutoffs"],
            "Stage provenance mismatch")
    winners = lexical_run["winners"] | encoder_run["winners"]
    results = {folder.name: json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
               for folder in OUT.iterdir() if (folder / "metrics.json").exists()}
    pd.DataFrame.from_dict({name: {k: m[k] for k in SCORES} for name, m in sorted(results.items())},
                           orient="index").to_csv(OUT / "all_configurations.csv", index_label="run")
    models = {name: results[winners[name]] for name in (*LEXICAL, *ENCODER)}
    table = pd.DataFrame([{"model": name, "run": winners[name], **{k: m[k] for k in SCORES}}
                          for name, m in models.items()])
    table.to_csv(OUT / "comparison.csv", index=False)
    pd.DataFrame([{"model": name, "label": label, **metrics["by_class"][label]}
                  for name, metrics in models.items() for label in LABELS]).to_csv(
                      OUT / "class_metrics.csv", index=False)
    pd.DataFrame([{"model": name, "interval": interval, **{k: m[k] for k in SCORES},
                   **{f"{label}_{stat}": m["by_class"][label][stat]
                      for label in LABELS for stat in ("support", "precision", "recall", "f1")}}
                  for name, metrics in models.items() for interval, m in metrics["by_length"].items()
                  ]).to_csv(OUT / "length_groups.csv", index=False)
    order = ["majority", "length", "unigram", "bigram", "direct_tfidf", "direct_minilm", "adapted_minilm"]
    names = ["Majority", "Length only", "Target unigram", "Target bigram", "Direct TF-IDF",
             "Direct MiniLM", "Adapted MiniLM"]
    frame = table.set_index("model").loc[order, ["accuracy", "macro_f1"]]
    frame.index = names
    ax = frame.rename(columns={"accuracy": "Accuracy", "macro_f1": "Macro-F1"}).plot.barh(
        figsize=(8, 5), color=["#316887", "#b25c45"], width=.75)
    ax.set(xlim=(0, 1), xlabel="Score", title="WildGuardMix validation · transfer and length")
    save_plot(ax, "comparison")
    length = pd.read_csv(OUT / "length_groups.csv")
    grid_table = length.pivot(index="interval", columns="model", values="macro_f1")
    grid_table = grid_table.reindex(length.interval.unique())
    grid_table = grid_table[["length", "unigram", "bigram", "adapted_minilm"]]
    grid_table.columns = ["Length only", "Target unigram", "Target bigram", "Adapted MiniLM"]
    ax = grid_table.plot(marker="o", figsize=(8, 4), color=["#316887", "#b25c45", "#668455", "#8b7698"])
    ax.set(ylim=(0, 1), xlabel="Full response length (tokens)", ylabel="Macro-F1",
           title="Validation by training-defined length intervals")
    ax.set_xticks(range(len(grid_table)), grid_table.index)
    save_plot(ax, "length_diagnostic")


def save_plot(ax, name, output=OUT):
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.figure.tight_layout()
    for ext in ("png", "pdf"):
        ax.figure.savefig(output / f"{name}.{ext}", dpi=220)
    plt.close(ax.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["lexical", "encoder", "summary", "all"], default="all")
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(OUT / f"{stage}.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    if stage == "summary":
        collect()
        return
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    train, val, provenance = load_target()
    groups, cutoffs = length_groups(train, val)
    LOG.info("Frozen partitions train=%d validation=%d, length cutoffs %s", len(train), len(val), cutoffs)
    for name, run in (("lexical", lambda: lexical(train, val, groups)),
                      ("encoder", lambda: encoder(train, val, groups, provenance))):
        if stage in (name, "all"):
            start = perf_counter()
            winners = run()
            save_json(OUT / f"{name}.json", {"winners": winners, "seconds": perf_counter() - start,
                                             "data": provenance, "cutoffs": cutoffs, "seed": SEED,
                                             "threads": THREADS, "device": "cpu"})
    if stage == "all":
        collect()


if __name__ == "__main__":
    main()
