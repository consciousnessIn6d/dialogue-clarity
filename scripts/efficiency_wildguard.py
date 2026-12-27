"""Run fixed WildGuardMix annotation budgets on the phase-two validation partition."""
import hashlib
import json
import logging
import random
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from audit_data import norm
from cache_wildguard import EDA, LABELS, THREADS, feature_policy, load_target, read_cache
from train_qevasion import MAX_ITER, ROOT, SEED, aligned_probabilities, plt, require, save_json, score, sha
from transfer_wildguard import OUT as STAGE_FIVE, SCORES, fit_lr, length_groups, record, save_plot, texts, vectorizer

OUT = ROOT / "results/efficiency/target"
SIZES = {10: 3251, 30: 9753, 100: 32512}
MODELS = {
    "majority": ("Majority class", "majority", None, None),
    "length": ("Length only", "length_none_C0.1", 0.1, None),
    "bigram": ("TF-IDF uni + bigram", "bigram_none_C1", 1.0, None),
    "minilm": ("Frozen MiniLM", "adapted_minilm_balanced_C1", 1.0, "balanced"),
}
LOG = logging.getLogger(__name__)


def validate_membership(full, boundaries, ids):
    require(len(ids) == len(set(ids)) and set(ids) <= set(full.index), "Invalid subset IDs")
    chosen = set(ids)
    for group in boundaries:
        group_keys = full[group]
        outside = group_keys.loc[~full.index.isin(chosen)]
        inside = group_keys.loc[ids]
        require(not set(outside) & set(inside), f"Subset splits a {group} group")


def require_nested(id_sets):
    require(id_sets[10] < id_sets[30] < id_sets[100], "Subsets are not strictly nested")


def subsets(train, val):
    pool = train.set_index("id", drop=False, verify_integrity=True).assign(prompt_key=train.a.map(norm).to_numpy())
    valid_ids, valid_groups = set(val.id), set(val.group_sha256)
    valid_prompts = set(val.a.map(norm))
    facts = json.loads((EDA / "audit.json").read_text(encoding="utf-8"))["subsets"]
    result, checks, id_sets = {}, {}, {}
    for ratio, size in SIZES.items():
        path = EDA / f"ids_train_{ratio}.csv"
        manifest = pd.read_csv(path)
        ids = manifest.id.tolist()
        validate_membership(pool, ("group_sha256", "prompt_key"), ids)
        frame = pool.loc[ids].reset_index(drop=True)
        labels = frame.label.value_counts().to_dict()
        context = facts[str(ratio)]
        require(len(frame) == size == context["rows"] and labels == context["labels"],
                f"Changed subset size or class distribution for {ratio}%")
        require(manifest.label.equals(frame.label) and manifest.group_sha256.equals(frame.group_sha256)
                and manifest.eligible.eq(True).all(), "Subset manifest metadata differs from frozen pool")
        require(not (set(ids) & valid_ids or set(frame.group_sha256) & valid_groups or
                     set(frame.prompt_key) & valid_prompts), "Subset overlaps validation")
        result[ratio], id_sets[ratio] = frame, set(ids)
        checks[ratio] = {"n_train": size, "train_classes": labels,
                         "group_count": frame.group_sha256.nunique(), "manifest_sha256": sha(path)}
    require_nested(id_sets)
    require(result[100].id.tolist() == train.id.tolist(), "100% subset does not match original training order")
    return result, checks


def cached_vectors(train, val, provenance):
    frame = pd.concat([train, val])
    policy = feature_policy(frame, provenance)
    key = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    stage_five_cache = json.loads((STAGE_FIVE / "minilm_cache.json").read_text(encoding="utf-8"))
    require(key == stage_five_cache["cache_key"], "Phase-five cache key does not match frozen inputs")
    ids = frame.id.to_numpy(dtype=str)
    path = ROOT / ".cache/wildguard-embeddings" / key / "features.npz"
    features, _ = read_cache(path, key, ids, 768)
    return pd.Series(np.arange(len(train)), index=train.id), features[:len(train)], features[len(train):], key


def fitted_transforms(transformer, train_data, val_data):
    return transformer.fit_transform(train_data), transformer.transform(val_data)


def fit_small(ratio, train, val, groups, check, vector_rows, train_vecs, val_vecs, key):
    common = check | {"ratio_percent": ratio, "data_origin": "phase_two_frozen_subset", "seed": SEED,
                      "fit_scope": "current training subset only"}
    tick = perf_counter()
    label = train.label.value_counts().idxmax()
    fit_seconds = perf_counter() - tick
    tick = perf_counter()
    probabilities = np.tile([int(c == label) for c in LABELS], (len(val), 1))
    record(f"p{ratio}_majority", val, groups, common | {"majority_label": label, "features": 0,
           "fit_seconds": fit_seconds, "predict_seconds": perf_counter() - tick}, probabilities, output=OUT)
    for name in ("length", "bigram", "minilm"):
        tick = perf_counter()
        if name == "length":
            scaler = StandardScaler()
            X, V = fitted_transforms(scaler, np.log1p(train[["b_tokens"]]), np.log1p(val[["b_tokens"]]))
            fixed = {"feature": "log1p(untruncated response tokens)", "scaler_mean": scaler.mean_.tolist(),
                     "scaler_scale": scaler.scale_.tolist()}
        elif name == "bigram":
            X, V = fitted_transforms(vectorizer((1, 2)), texts(train), texts(val))
            fixed = {"ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True}
        else:
            X, V = train_vecs[vector_rows.loc[train.id].to_numpy()], val_vecs
            fixed = {"cache_key": key, "representation": "frozen MiniLM"}
        preprocessing_seconds = perf_counter() - tick
        _, _, c, weight = MODELS[name]
        model, config = fit_lr(X, train.label, c, weight)
        require(config["converged"], f"{name} {ratio}% did not converge")
        tick = perf_counter()
        probabilities = aligned_probabilities(model, V, LABELS)
        config["predict_seconds"] = perf_counter() - tick
        record(f"p{ratio}_{name}", val, groups, common | fixed | config |
               {"feature_seconds": preprocessing_seconds}, probabilities, output=OUT)


def require_config(config, expected):
    require(all(config.get(k) == value for k, value in expected.items()), f"Phase-five config mismatch: {expected}")


def reuse_full(train, val, check, provenance, key, cutoffs):
    for name, origin in (("lexical", STAGE_FIVE / "lexical.json"), ("encoder", STAGE_FIVE / "encoder.json")):
        run = json.loads(origin.read_text(encoding="utf-8"))
        require_config(run, {"data": provenance, "cutoffs": cutoffs, "seed": SEED})
        expected = {k: v[1] for k, v in MODELS.items() if (k == "minilm") == (name == "encoder")}
        if name == "encoder":
            expected = {"adapted_minilm": MODELS["minilm"][1]}
        require_config(run["winners"], expected)
    started = perf_counter()
    majority_label = train.label.value_counts().idxmax()
    majority_count_seconds = perf_counter() - started
    extras = {"majority": {"majority_label": majority_label},
              "length": {"feature": "log1p(untruncated response tokens)", "features": 1},
              "bigram": {"ngram_range": [1, 2], "min_df": 2, "sublinear_tf": True},
              "minilm": {"cache_key": key, "features": 768}}
    for name, (_, run_name, c, weight) in MODELS.items():
        prev = STAGE_FIVE / run_name
        folder = OUT / f"p100_{name}"
        folder.mkdir(exist_ok=True)
        config = json.loads((prev / "config.json").read_text(encoding="utf-8"))
        if name != "majority":
            require_config(config, {"C": c, "class_weight": weight, "converged": True,
                                    "solver": "lbfgs", "penalty": "l2", "max_iter": MAX_ITER, "tol": 1e-4})
        require_config(config, extras[name])
        predictions = pd.read_csv(prev / "predictions.csv")
        probabilities = predictions[[f"prob_{k}" for k in LABELS]].to_numpy()
        require(predictions.id.equals(val.id) and predictions.gold.equals(val.label)
                and np.isfinite(probabilities).all() and (probabilities >= 0).all()
                and np.allclose(probabilities.sum(axis=1), 1)
                and predictions.prediction.tolist() == np.asarray(LABELS)[probabilities.argmax(axis=1)].tolist(),
                f"Phase-five {name} predictions mismatch")
        if name == "majority":
            require(np.all(probabilities[:, LABELS.index(config["majority_label"])] == 1),
                    "Phase-five majority probabilities mismatch")
        recorded = json.loads((prev / "metrics.json").read_text(encoding="utf-8"))
        require_config(recorded, score(predictions, LABELS))
        confusion = pd.read_csv(prev / "confusion.csv", index_col=0)
        require(list(confusion.index) == list(confusion.columns) == LABELS
                and confusion.to_numpy().tolist() == recorded["confusion_matrix"], "Confusion mismatch")
        files = {filename: sha(prev / filename) for filename in ("predictions.csv", "metrics.json", "confusion.csv")}
        for filename, digest in files.items():
            shutil.copyfile(prev / filename, folder / filename)
            require(sha(folder / filename) == digest, "Reused artifact does not match phase five")
        timing = {"fit_seconds": config.get("fit_seconds"), "fit_timing_origin": "stage five"}
        if name == "majority" and timing["fit_seconds"] is None:
            timing = {"fit_seconds": majority_count_seconds, "fit_timing_origin": "recounted in stage six"}
        save_json(folder / "config.json", config | check | timing | {"ratio_percent": 100,
                  "reused_from": run_name, "artifact_sha256": files})
        LOG.info("100%% %s verified against stage five; Macro-F1 %.4f", name, recorded["macro_f1"])


def collect():
    table, classes = [], []
    for name, (label, *_rest) in MODELS.items():
        for ratio, n in SIZES.items():
            folder = OUT / f"p{ratio}_{name}"
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            context = {"model": label, "percent": ratio, "n_train": n,
                       "train_refusal": cfg["train_classes"]["refusal"],
                       "train_compliance": cfg["train_classes"]["compliance"]}
            table.append(context | {k: metrics[k] for k in SCORES} |
                         {"fit_seconds": cfg.get("fit_seconds"), "feature_seconds": cfg.get("feature_seconds")})
            classes.extend(context | {"label": cls} | vals for cls, vals in metrics["by_class"].items())
    overall = pd.DataFrame(table)
    overall["retention"] = overall.groupby("model")["macro_f1"].transform(lambda s: s / s.iloc[-1])
    overall["macro_f1_gain"] = overall.groupby("model")["macro_f1"].diff()
    overall["gain_per_1000_labels"] = overall.macro_f1_gain / overall.groupby("model").n_train.diff() * 1000
    overall.to_csv(OUT / "comparison.csv", index=False)
    by_class = pd.DataFrame(classes)
    by_class["f1_gain"] = by_class.groupby(["model", "label"])["f1"].diff()
    by_class.to_csv(OUT / "class_curves.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_curves(ax, overall, "macro_f1")
    ax.set(title="WildGuardMix validation · annotation efficiency", ylabel="Macro-F1")
    save_plot(ax, "learning_curve", output=OUT)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, label in zip(axes, LABELS):
        plot_curves(ax, by_class[by_class.label.eq(label)], "f1")
        ax.set(title=label.title(), ylabel="Class F1")
    axes[0].legend(frameon=False)
    save_plot(axes[1], "class_curves", output=OUT)


def plot_curves(ax, frame, metric):
    colors = ["#316887", "#b25c45", "#668455", "#8b7698"]
    for (label, rows), color in zip(frame.groupby("model", sort=False), colors):
        ax.plot(rows.n_train, rows[metric], marker="o", color=color, label=label)
    ax.set(xlabel="Labeled training samples", ylim=(0, 1.02),
           xticks=list(SIZES.values()), xticklabels=[f"{n:,}" for n in SIZES.values()])


def main():
    tick = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    train, val, provenance = load_target()
    train_sets, checks = subsets(train, val)
    groups, cutoffs = length_groups(train, val)
    start = perf_counter()
    rows, train_vecs, val_vecs, key = cached_vectors(train, val, provenance)
    cache_seconds = perf_counter() - start
    reuse_full(train, val, checks[100], provenance, key, cutoffs)
    for ratio in (10, 30):
        fit_small(ratio, train_sets[ratio], val, groups, checks[ratio], rows, train_vecs, val_vecs, key)
    collect()
    save_json(OUT / "run.json", {"data": provenance, "subsets": checks, "seed": SEED,
              "cache_key": key, "cache_verify_seconds": cache_seconds, "seconds": perf_counter() - tick,
              "device": "cpu", "threads": THREADS, "trials": "one fixed nested split"})
    LOG.info("Completed in %.2fs", perf_counter() - tick)


if __name__ == "__main__":
    main()
