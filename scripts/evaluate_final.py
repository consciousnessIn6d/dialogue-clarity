"""Evaluate the frozen experiment set once, and reproduce the same test outputs on replay."""
import argparse
import hashlib
import json
import logging
import random
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from audit_data import CONFIG, ROOT, TASKS, norm
from cache_wildguard import (BLOCK_SIZE, SNAPSHOT, THREADS, load_model, load_target, read_cache, target_vectors)
from efficiency_wildguard import OUT as EFFICIENCY, cached_vectors, require_config, subsets
from segment_qevasion import (OUT as ABLATION, baseline_vectors, segmented_features)
from train_qevasion import (LABEL_ORDER, MAX_ITER, SEED, TOKEN_LIMIT, OUT as BASELINES,
                            aligned_probabilities, load_splits, prediction_table, require, save_json, score, sha, plt)
from transfer_wildguard import (LABELS, OUT as TRANSFER, SCORES, fit_lr, length_groups,
                                project_probabilities, save_plot, texts, vectorizer)

OUT = ROOT / "results/final"
PLAN = ROOT / "configs/final_evaluation.json"
PLAN_DATA = json.loads(PLAN.read_text(encoding="utf-8"))
LOG = logging.getLogger(__name__)


def validate_test_manifest(ids, domain, expected_rows, expected_eligible):
    require(len(ids) == expected_rows and ids.id.is_unique and
            set(ids.id) == {f"test:{i}" for i in range(expected_rows)}, f"Invalid {domain} test IDs")
    require(int(ids.eligible.sum()) == expected_eligible, f"Invalid {domain} eligibility count")


def read_test(domain, train):
    spec, task = CONFIG[domain], TASKS[domain]
    eda = ROOT / "results/eda" / domain
    audited = json.loads((eda / "audit.json").read_text(encoding="utf-8"))
    raw_path = ROOT / "data" / domain / spec["revision"] / spec["test"]
    file_hash = sha(raw_path)
    require(file_hash == audited["quality"]["test"]["sha256"], "Official test hash mismatch")
    manifest_file = eda / "ids_test.csv"
    ids = pd.read_csv(manifest_file)
    expected = (308, 308) if domain == "source" else (1725, 1720)
    validate_test_manifest(ids, domain, *expected)
    raw = pd.read_parquet(raw_path).iloc[ids.id.str.removeprefix("test:").astype(int)].reset_index(drop=True)
    label = raw[task["label"]].replace(task.get("aliases", {}))
    identical = label.eq(ids.label) | (label.isna() & ids.label.isna())
    a, b = (raw[task[key]] for key in ("text_a", "text_b"))
    order = LABEL_ORDER if domain == "source" else LABELS
    eligible = a.map(norm).ne("") & b.map(norm).ne("") & label.isin(order)
    require(identical.all() and eligible.equals(ids.eligible), "Test label/eligibility mismatch")
    lengths = pd.read_csv(eda / "row_lengths_test.csv").set_index("id")
    frame = ids.loc[eligible].assign(a=a, b=b, a_tokens=ids.id.map(lengths.a_tokens),
                                     b_tokens=ids.id.map(lengths.b_tokens)).reset_index(drop=True)
    require(not frame[["a_tokens", "b_tokens"]].isna().any().any(), "Missing test lengths")
    require(not set(train.id) & set(frame.id), "Train/test ID overlap")
    if domain == "source":
        require(not set(train.b.map(norm)) & set(frame.b.map(norm)), "Train/test answer overlap")
        frame["evasion_votes_available"] = raw.loc[eligible, ["annotator1", "annotator2", "annotator3"]].notna().all(axis=1).to_numpy()
    else:
        require(not set(train.a.map(norm)) & set(frame.a.map(norm)), "Train/test prompt overlap")
    ids[["id", "label", "eligible"]].to_csv(OUT / f"{domain}_test_eligibility.csv", index=False)
    return frame, {"raw_sha256": file_hash, "manifest_sha256": sha(manifest_file),
                   "lengths_sha256": sha(eda / "row_lengths_test.csv")}


def prior_artifact(folder, manifest_sha, purpose):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    return {"config": config, "validation": {k: metrics[k] for k in SCORES},
            "validation_predictions_sha256": sha(folder / "predictions.csv"),
            "training_manifest_sha256": manifest_sha, "purpose": purpose,
            "artifact": str(folder.relative_to(ROOT)).replace(chr(92), "/")}


def freeze(source_prov, target_prov, subset_facts, target_key):
    src_hash = source_prov["manifest_sha256"]["train"]
    tgt_hash = target_prov["manifest_sha256"]["train"]
    entries = {}
    for name, (prior, origin) in PLAN_DATA["source"].items():
        purpose = "primary frozen model" if name in PLAN_DATA["primary_source"] else "frozen contrast"
        entries[f"source/{name}"] = prior_artifact((BASELINES if origin == "baseline" else ABLATION) / prior,
                                                   src_hash, purpose)
    for name, prior in PLAN_DATA["target"].items():
        direct = name.startswith("direct")
        entries[f"target/{name}"] = prior_artifact(TRANSFER / prior, src_hash if direct else tgt_hash,
                                                   "direct transfer" if direct else "target-domain baseline")
    for ratio in (10, 30):
        for name in ("majority", "length", "bigram", "minilm"):
            entries[f"target/p{ratio}_{name}"] = prior_artifact(EFFICIENCY / f"p{ratio}_{name}",
                      subset_facts[ratio]["manifest_sha256"], "annotation efficiency")
    manifest = {"plan_sha256": sha(PLAN), "retrained_with_validation": False, "seed": SEED,
                "source_data": source_prov, "target_data": target_prov, "target_subsets": subset_facts,
                "label_order": {"source": LABEL_ORDER, "target": LABELS},
                "projection": TASKS["direct_transfer_argmax_projection"], "test_counts": [308, 1720],
                "target_cache_key": target_key, "encoder_revision": SNAPSHOT.name,
                "hypotheses": PLAN_DATA["hypotheses"], "models": entries,
                "training_id_files": {"source": "results/eda/source/ids_train.csv",
                                      "target": "results/eda/target/ids_train_100.csv",
                                      "target_10": "results/eda/target/ids_train_10.csv",
                                      "target_30": "results/eda/target/ids_train_30.csv"},
                "target_parallel_encoding": {"main": "forward sorted block enumeration",
                    "tail": "reverse enumeration of selected response offsets",
                    "shared": "same checkpoint, 256 token cap, encode_side, per-block IDs and key, CPU batch 32"}}
    output = OUT / "frozen_manifest.json"
    # Normalize integer JSON keys before a replay comparison.
    manifest = json.loads(json.dumps(manifest))
    if output.exists():
        require(json.loads(output.read_text(encoding="utf-8")) == manifest, "Frozen manifest changed")
    else:
        save_json(output, manifest)
    return manifest


def source_test_vectors(test, baseline_sha, test_provenance):
    from cache_wildguard import read_cache, write_cache, load_model
    key = hashlib.sha256(json.dumps(["source-test-encoder-v1", baseline_sha, test_provenance],
                                    sort_keys=True).encode()).hexdigest()
    folder = ROOT / ".cache/final-source"
    folder.mkdir(exist_ok=True)
    path = folder / f"{key}.npz"
    ids = test.id.to_numpy(dtype=str)
    start = perf_counter()
    if not path.exists():
        model = load_model()
        parts = []
        for field in ("a", "b"):
            codes, unique = pd.factorize(test[field])
            parts.append(model.encode(unique.tolist(), batch_size=8, show_progress_bar=False,
                                      normalize_embeddings=False)[codes])
        write_cache(path, key, ids, np.concatenate(parts, axis=1), {"encode_seconds": perf_counter() - start})
    features, detail = read_cache(path, key, ids, 768)
    return features, sha(path), detail


def audit_parallel_cache(frame, feature_matrix, key):
    codes, unique = pd.factorize(frame.b)
    lengths = np.zeros(len(unique), dtype=int)
    np.maximum.at(lengths, codes, frame.b_tokens.to_numpy())
    order = np.argsort(-np.minimum(lengths, TOKEN_LIMIT), kind="stable")
    first_occurrence = np.unique(codes, return_index=True)[1]
    folder = ROOT / ".cache/wildguard-embeddings" / key
    checks = {}
    for offset in (0, 19456):
        indexes = order[offset:offset + BLOCK_SIZE]
        vectors, _ = read_cache(folder / f"b_{offset}.npz", f"{key}:b:{offset}", indexes.astype(str), 384)
        require(np.array_equal(vectors, feature_matrix[first_occurrence[indexes], 384:]),
                "Parallel output differs from assembled cache")
        checks[str(offset)] = {"verified_rows": len(indexes), "block_sha256": sha(folder / f"b_{offset}.npz")}
    save_json(OUT / "parallel_cache_audit.json", {"max_seq_length": TOKEN_LIMIT, "workers": "same encoder and blocks",
                                                "checked_response_blocks": checks})


def decision(model, features, domain, direct):
    probs = aligned_probabilities(model, features, LABEL_ORDER if direct or domain == "source" else LABELS)
    if direct:
        hard, binary = project_probabilities(probs)
        return binary, hard, np.asarray(LABEL_ORDER)[probs.argmax(axis=1)]
    return probs, None, None


def evaluate(name, domain, train, val, test, matrices, manifest, groups, *, direct=False):
    key = f"{domain}/{name}"
    frozen = manifest["models"][key]
    config = frozen["config"]
    order = LABEL_ORDER if domain == "source" else LABELS
    tick = perf_counter()
    if matrices is None:
        majority = train.label.value_counts().idxmax()
        require(config["majority_label"] == majority, "Frozen majority differs")
        fitted = {"fit_seconds": perf_counter() - tick}
        def inference(frame, _features):
            return np.tile([int(k == majority) for k in order], (len(frame), 1)), None, None
        matrices = (None, None, None)
        model = None
    else:
        require_config(config, {"solver": "lbfgs", "penalty": "l2", "max_iter": MAX_ITER, "tol": 1e-4})
        model, fitted = fit_lr(matrices[0], train.label, config["C"], config["class_weight"])
        require(fitted["converged"], f"{key} failed to converge")
        def inference(_frame, features):
            return decision(model, features, domain, direct)
    vp, vh, _ = inference(val, matrices[1])
    actual = prediction_table(val, vp, order, vh)
    prior = ROOT / frozen["artifact"] / "predictions.csv"
    require(sha(prior) == frozen["validation_predictions_sha256"], "Prior predictions changed")
    expected = pd.read_csv(prior)
    delta = np.max(np.abs(actual.filter(like="prob_").to_numpy() - expected.filter(like="prob_").to_numpy()))
    require(actual[["id", "gold", "prediction"]].equals(expected[["id", "gold", "prediction"]])
            and delta <= 1e-7, f"Frozen validation check failed for {key}, max delta {delta}")
    begin = perf_counter()
    probs, hard, src = inference(test, matrices[2])
    pred = prediction_table(test, probs, order, hard)
    infer = perf_counter() - begin
    if direct:
        pred["source_argmax"] = src
        pred["pooled_argmax"] = np.asarray(LABELS)[probs.argmax(axis=1)]
        fitted["hard_vs_pooled_argmax_disagreements"] = int(pred.prediction.ne(pred.pooled_argmax).sum())
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / "predictions.csv", index=False)
    summary = score(pred, order)
    summary["by_length"] = {str(g): score(pred[groups.eq(g)], order)
                            for g in groups.drop_duplicates() if groups.eq(g).any()}
    save_json(out / "metrics.json", summary)
    save_json(out / "config.json", {"frozen": frozen, "actual_fit": fitted, "test_infer_seconds": infer,
                                  "validation_max_prob_delta": float(delta), "n_train": len(train),
                                  "n_test": len(test), "hard_projection": direct,
                                  "probability_rule": "sum by target class" if direct else "model probability"})
    pd.DataFrame(summary["confusion_matrix"], index=order, columns=order).to_csv(out / "confusion.csv", index_label="gold")
    candidate = pred.assign(length_group=groups, answer_tokens=test.b_tokens)
    candidate = candidate[candidate.gold.ne(candidate.prediction)].copy()
    candidate["review_status"] = "pending_manual_review"
    candidate.groupby(["gold", "prediction", "length_group"], observed=True).head(2).to_csv(
        out / "review_candidates.csv", index=False)
    LOG.info("%s test Macro-F1 %.4f (validation reproduced, max probability delta %.3g)", key, summary["macro_f1"], delta)
    return model


def weight_evidence(model, tfidf, name):
    names = tfidf.get_feature_names_out()
    rows = []
    for label, weights in zip(model.classes_ if len(model.classes_) > 2 else model.classes_[1:], model.coef_):
        order = np.argsort(weights, kind="stable")
        for direction, ids in (("toward", order[-20:][::-1]), ("away", order[:20])):
            rows.extend({"model": name, "class": label, "direction": direction,
                         "term": names[i], "weight": weights[i]} for i in ids)
    pd.DataFrame(rows).to_csv(OUT / f"terms_{name}.csv", index=False)


def run_domain(source, target, assets, manifest):
    src, sv, st = source
    tt, tv, te, subset = target
    src_base, sv_base, st_base, src_seg, sv_seg, st_seg, tvectors, te_vec = assets
    src_len = pd.Series(np.where(st.b_tokens.gt(TOKEN_LIMIT), ">256", "≤256"), index=st.index)
    cuts, _ = length_groups(tt, te)
    cuts = cuts.astype(str)
    evaluate("majority", "source", src, sv, st, None, manifest, src_len)
    for rep, ngram in (("unigram", (1, 1)), ("bigram", (1, 2))):
        tick = perf_counter()
        tfidf = vectorizer(ngram)
        X = tfidf.fit_transform(texts(src))
        V, E = (tfidf.transform(texts(frame)) for frame in (sv, st))
        LOG.info("Source %s feature build/transform %.2fs", rep, perf_counter() - tick)
        for weight in ("balanced", "none"):
            model = evaluate(f"{rep}_{weight}", "source", src, sv, st, (X, V, E), manifest, src_len)
            if weight == "balanced" and rep == "unigram":
                weight_evidence(model, tfidf, "source_unigram")
                evaluate("direct_tfidf", "target", src, tv, te, (X, tfidf.transform(texts(tv)),
                         tfidf.transform(texts(te))), manifest, cuts, direct=True)
    for family, sizes in (("minilm", (src_base, sv_base, st_base)), ("segmented", (src_seg, sv_seg, st_seg))):
        for weight in ("none", "balanced"):
            evaluate(f"{family}_{weight}", "source", src, sv, st, sizes, manifest, src_len)
    evaluate("direct_minilm", "target", src, tv, te, (src_base, tvectors[1], te_vec),
             manifest, cuts, direct=True)
    positions = pd.Series(np.arange(len(tt)), index=tt.id)
    for percent in (100, 10, 30):
        train = subset[percent]
        prefix = "" if percent == 100 else f"p{percent}_"
        evaluate(prefix + "majority", "target", train, tv, te, None, manifest, cuts)
        scaler = StandardScaler()
        tick = perf_counter()
        X = scaler.fit_transform(np.log1p(train[["b_tokens"]]))
        V, E = (scaler.transform(np.log1p(frame[["b_tokens"]])) for frame in (tv, te))
        LOG.info("Target %s%% length features %.2fs", percent, perf_counter() - tick)
        evaluate(prefix + "length", "target", train, tv, te, (X, V, E), manifest, cuts)
        evaluate(prefix + "minilm", "target", train, tv, te,
                 (tvectors[0][positions.loc[train.id].to_numpy()], tvectors[1], te_vec), manifest, cuts)
        for rep, ngram in ([("unigram", (1, 1)), ("bigram", (1, 2))] if percent == 100 else [("bigram", (1, 2))]):
            tick = perf_counter()
            tfidf = vectorizer(ngram)
            X = tfidf.fit_transform(texts(train))
            V, E = (tfidf.transform(texts(frame)) for frame in (tv, te))
            LOG.info("Target %s%% %s features %.2fs", percent, rep, perf_counter() - tick)
            model = evaluate(prefix + rep, "target", train, tv, te, (X, V, E), manifest, cuts)
            if percent == 100 and rep == "bigram":
                weight_evidence(model, tfidf, "target_bigram")



def summaries(manifest):
    rows, class_rows, length_rows = [], [], []
    for key, entry in manifest["models"].items():
        domain, name = key.split("/")
        metrics = json.loads((OUT / key / "metrics.json").read_text(encoding="utf-8"))
        cfg = json.loads((OUT / key / "config.json").read_text(encoding="utf-8"))
        context = {"dataset": "QEvasion" if domain == "source" else "WildGuardMix",
                   "split": "official_test", "model": name, "n_train": cfg["n_train"], "n_test": cfg["n_test"]}
        rows.append(context | {k: metrics[k] for k in SCORES} |
                    {f"validation_{k}": entry["validation"][k] for k in SCORES} |
                    {"test_minus_validation_macro_f1": metrics["macro_f1"] - entry["validation"]["macro_f1"],
                     "fit_seconds": cfg["actual_fit"]["fit_seconds"], "infer_seconds": cfg["test_infer_seconds"]})
        class_rows.extend(context | {"label": y} | stats for y, stats in metrics["by_class"].items())
        for interval, block in metrics["by_length"].items():
            length_rows.extend(context | {"interval": interval, "label": label,
                                          "group_macro_f1": block["macro_f1"]} | info
                               for label, info in block["by_class"].items())
    table = pd.DataFrame(rows)
    details = pd.DataFrame(class_rows)
    table.to_csv(OUT / "validation_test.csv", index=False)
    details.to_csv(OUT / "class_metrics.csv", index=False)
    length_table = pd.DataFrame(length_rows)
    length_table.to_csv(OUT / "length_groups.csv", index=False)
    source = table[table.dataset.eq("QEvasion")]
    target = table[table.dataset.eq("WildGuardMix") & ~table.model.str.startswith("p")]
    source.to_csv(OUT / "qevasion.csv", index=False)
    target.to_csv(OUT / "wildguard_transfer.csv", index=False)
    for filename, names in (("class_weight", ["unigram_balanced", "unigram_none", "bigram_balanced",
                                               "bigram_none", "minilm_balanced", "minilm_none"]),
                            ("segmentation", ["minilm_none", "minilm_balanced", "segmented_none", "segmented_balanced"])):
        source[source.model.isin(names)].merge(details, on=["dataset", "model", "split", "n_train", "n_test"]).to_csv(
            OUT / f"{filename}.csv", index=False)
    length_table[length_table.dataset.eq("WildGuardMix")].to_csv(OUT / "wildguard_length_diagnostic.csv", index=False)
    budgets = [3251, 9753, 32512]
    models = ["majority", "length", "bigram", "minilm"]
    names = {f"p{ratio}_{m}":m for ratio in (10, 30) for m in models} | {m:m for m in models}
    efficiency = table[table.dataset.eq("WildGuardMix") & table.model.isin(names)].copy()
    efficiency.model = efficiency.model.map(names)
    efficiency = efficiency.sort_values(["model", "n_train"])
    efficiency["retention"] = efficiency.groupby("model")["macro_f1"].transform(lambda x: x / x.iloc[-1])
    efficiency["gain"] = efficiency.groupby("model")["macro_f1"].diff()
    efficiency["gain_per_1000"] = efficiency.gain / efficiency.groupby("model").n_train.diff() * 1000
    efficiency.to_csv(OUT / "efficiency.csv", index=False)
    cls = details[details.dataset.eq("WildGuardMix") & details.model.isin(names)].copy()
    cls.model = cls.model.map(names)
    cls.sort_values(["model", "label", "n_train"]).to_csv(OUT / "efficiency_classes.csv", index=False)
    for key, title, frame, y in [
        ("efficiency", "WildGuardMix official test · n=1,720", efficiency, "macro_f1"),
        *[(f"efficiency_{label}", f"WildGuardMix official test · {label} (n={support:,})",
           cls[cls.label.eq(label)], "f1") for label, support in
          cls.drop_duplicates("label")[["label", "support"]].itertuples(index=False, name=None)],
    ]:
        _, ax = plt.subplots(figsize=(8, 4.4))
        for model, group in frame.groupby("model", sort=False):
            group = group.sort_values("n_train")
            ax.plot(group.n_train, group[y], marker="o", label=model)
        ax.set(title=title, ylabel="Macro-F1" if y == "macro_f1" else "Class F1",
               xlabel="Labeled training samples", ylim=(0, 1.02),
               xticks=budgets, xticklabels=[f"{n:,}" for n in budgets])
        save_plot(ax, key, output=OUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(OUT / "run.log", encoding="utf-8"), logging.StreamHandler()])
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    s, sv, sp = load_splits()
    t, tv, tp = load_target()
    ts, facts = subsets(t, tv)
    _, tx, tvx, target_key = cached_vectors(t, tv, tp)
    audit_parallel_cache(pd.concat([t, tv]), np.concatenate([tx, tvx]), target_key)
    source_frame = pd.concat([s, sv])
    base, _, base_hash = baseline_vectors(source_frame, SNAPSHOT, sp)
    segment, _, seg_config = segmented_features(source_frame, SNAPSHOT, base, base_hash)
    require(seg_config["hit"], "Expected frozen stage-four training and validation cache")
    manifest = freeze(sp, tp, facts, target_key)
    if args.freeze_only:
        LOG.info("Frozen manifest verified; official test snapshots not opened")
        return
    st, st_keys = read_test("source", s)
    te, te_keys = read_test("target", t)
    tick = perf_counter()
    sb, sb_hash, src_times = source_test_vectors(st, base_hash, st_keys)
    ss, _, seg_times = segmented_features(st.rename(columns={"b_tokens": "answer_tokens"}), SNAPSHOT, sb, sb_hash)
    te_vec, target_times = target_vectors(te, tp | {"official_test": te_keys})
    LOG.info("Official-test feature preparation %.2fs", perf_counter() - tick)
    run_domain((s, sv, st), (t, tv, te, ts),
               (base[:len(s)], base[len(s):], sb, segment[:len(s)], segment[len(s):], ss, (tx, tvx), te_vec),
               manifest)
    summaries(manifest)
    save_json(OUT / "run.json", {"seconds": perf_counter() - start, "source_test": st_keys,
              "target_test": te_keys, "src_test_encoding": src_times, "seg_test_encoding": seg_times,
              "target_test_encoding": target_times, "device": "cpu", "threads": THREADS})
    LOG.info("Final evaluation completed in %.2fs", perf_counter() - start)


if __name__ == "__main__":
    main()
