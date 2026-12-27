"""Audit pinned snapshots and freeze manifests. No model fitting or inference."""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
TASKS = json.loads((ROOT / "configs/tasks.json").read_text(encoding="utf-8"))
CONFIG = json.loads((ROOT / "configs/audit.json").read_text(encoding="utf-8"))
LABELS = {
    "source": ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"],
    "target": TASKS["target"]["allowed_labels"],
}
ANNOTATORS = ["annotator1", "annotator2", "annotator3"]


def norm(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split()) if isinstance(value, str) else ""


def counts(values):
    return {str(k): int(v) for k, v in values.value_counts(dropna=False).items()}


def inspect(raw):
    return {
        "columns": {col: str(dtype) for col, dtype in raw.dtypes.items()},
        "missing": {col: int(n) for col, n in raw.isna().sum().items()},
        "blank": {col: int(raw[col].map(lambda x: isinstance(x, str) and not x.strip()).sum())
                  for col in raw.select_dtypes(include=["object", "string"])},
    }


def prepare(raw, domain, split):
    task = TASKS[domain]
    a, b, label = (task[x] for x in ("text_a", "text_b", "label"))
    frame = raw[[a, b, label]].rename(columns={a: "a", b: "b", label: "label"}).copy()
    frame["label"] = frame.label.replace(task.get("aliases", {}))
    frame["label_origin"] = np.where(frame.label.notna(), "published", "unavailable")
    frame["id"] = [f"{split}:{i}" for i in range(len(frame))]
    frame["split"] = split
    frame["a_key"] = frame.a.map(norm)
    frame["b_key"] = frame.b.map(norm)
    frame["pair"] = list(zip(frame.a_key, frame.b_key))
    frame["group"] = frame.a_key
    if domain == "source":
        fallback = raw.title.map(norm) + "|" + raw.date.map(norm)
        frame["group"] = raw.url.map(norm).replace("", np.nan).fillna(fallback)
        frame["group"] = frame.group.mask(frame.group.eq("|"), frame.id)
    frame["valid_text"] = frame.a_key.ne("") & frame.b_key.ne("")
    frame["eligible"] = frame.valid_text & frame.label.isin(LABELS[domain])
    return frame


def duplicate_stats(frame, key):
    return {
        "repeated_rows": int(frame.duplicated(key, keep=False).sum()),
        "excess_rows": int(frame.duplicated(key).sum()),
        "conflicting_keys": int(frame.groupby(key).label.nunique().gt(1).sum()),
    }


def near_edges(values):
    # Binary word bigram cosine on normalized texts. Exclude short strings.
    keys = [k for k in sorted(set(values)) if len(k.split()) >= CONFIG["near_min_words"]]
    if not keys:
        return []
    matrix = CountVectorizer(binary=True, ngram_range=(2, 2), dtype=np.float32).fit_transform(keys)
    from sklearn.preprocessing import normalize
    matrix = normalize(matrix)
    edges = []
    for start in range(0, len(keys), 128):
        sim = (matrix[start:start + 128] @ matrix.T).tocoo()
        for i, j in zip(sim.row[sim.data >= CONFIG["near_cosine"]],
                        sim.col[sim.data >= CONFIG["near_cosine"]]):
            if start + i < j:
                edges.append((keys[start + i], keys[j]))
    return edges


def connected_groups(train, fields):
    parent = {group: group for group in train.group}
    def find(group):
        while group != parent[group]:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group
    by_key = {}
    for row in train.itertuples():
        for field in fields:
            key = (field, getattr(row, field))
            first = by_key.setdefault(key, row.group)
            parent[find(row.group)] = find(first)
    return train.group.map(find)


def near_family(values):
    parent = {}

    def root(key):
        while key in parent:
            key = parent[key]
        return key

    for a, b in near_edges(values):
        left, right = root(a), root(b)
        if left != right:
            parent[right] = left
    return values.map(root)


def freeze(frames, domain):
    train, test = (frames[s].copy() for s in ("train", "test"))
    train_text, test_text = train[train.valid_text], test[test.valid_text]
    keys = ("group", "pair", "b_key") if domain == "source" else ("group", "pair")
    risks = {}
    evidence = []
    excluded = set()
    for key in keys:
        left, right = train_text[key], test_text[key]
        shared = set(left) & set(right)
        hits = train_text[left.isin(shared)]
        for split, matches in (("train", hits), ("test", test_text[right.isin(shared)])):
            evidence.extend({"check": key, "split": split, "id": row_id} for row_id in matches.id)
        risks[key] = {"keys": len(shared), "train_rows": len(hits),
                      "test_rows": int(right.isin(shared).sum())}
        excluded.update(hits.group)
    if domain == "source":
        for field in ("a_key", "b_key"):
            left, right = set(train_text[field]), set(test_text[field])
            cross = [(a, b) for a, b in near_edges(left | right)
                     if (a in left and b in right) or (b in left and a in right)]
            hits = {k for pair in cross for k in pair}
            train_hits = train_text[train_text[field].isin(hits)]
            for split, matches in (("train", train_hits), ("test", test_text[test_text[field].isin(hits)])):
                evidence.extend({"check": f"near_{field}", "split": split, "id": row_id}
                                for row_id in matches.id)
            excluded.update(train_hits.group)
            risks[f"near_{field}"] = {"pairs": len(cross), "train_rows": len(train_hits),
                                      "test_rows": int(test_text[field].isin(hits).sum())}
        # Link repeated responses and near-duplicate question/answer families for validation.
        pool = train_text[~train_text.group.isin(excluded)]
        train["answer_family"] = near_family(pool.b_key)
        question_family = near_family(pool.a_key)
        # Short generic questions alone do not tie otherwise unrelated interviews together.
        train["question_family"] = question_family.where(
            pool.a_key.str.split().str.len().ge(CONFIG["near_min_words"]), pool.id)
    stages = {"raw": len(train), "nonempty_first_text": int(train.a_key.ne("").sum()),
              "nonempty_text_pair": int(train.valid_text.sum()),
              "valid_label": int(train.eligible.sum())}
    pool = train[train.eligible & ~train.group.isin(excluded)].copy()
    stages["after_cross_split_group_exclusion"] = len(pool)
    conflicts = pool.groupby("pair").label.nunique()
    pool = pool[~pool.pair.isin(conflicts[conflicts > 1].index)].copy()
    stages["after_conflicting_pair_exclusion"] = len(pool)
    group_cols = ("pair", "answer_family", "question_family") if domain == "source" else ("pair",)
    pool["component"] = connected_groups(pool, group_cols)
    pool = pool.drop_duplicates("pair").copy()
    stages["after_pair_deduplication"] = len(pool)
    seed = TASKS["seed"]
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    desired = pool.label.value_counts() * CONFIG["validation_fraction"]
    def distance(fold):
        subset = pool.iloc[fold[1]].label.value_counts().reindex(desired.index, fill_value=0)
        return float(((subset - desired).abs() / desired).sum())
    candidates = [fold for fold in folds.split(pool, pool.label, pool.component)
                  if all(pool.iloc[idx].label.nunique() == len(LABELS[domain]) for idx in fold)]
    train_idx, val_idx = min(candidates, key=distance)
    partitions = {"train": pool.iloc[train_idx], "validation": pool.iloc[val_idx], "test": test}
    assert not set(partitions["train"].component) & set(partitions["validation"].component)
    risks["excluded_training_groups"] = len(excluded)
    risks["test_filter"] = {"raw": len(test), "nonempty_text_pair": int(test.valid_text.sum()),
                            "eligible": int(test.eligible.sum())}
    return partitions, risks, stages, evidence


def nested(train):
    groups = pd.crosstab(train.component, train.label)
    sizes = groups.to_numpy()
    totals = sizes.sum(axis=0)
    rng = np.random.default_rng(TASKS["seed"])
    best = None
    for _ in range(64):
        order = rng.permutation(len(groups))
        cumulative = sizes[order].cumsum(axis=0)
        stops, score = [], 0
        for fraction in TASKS["target_train_fractions"][:-1]:
            error = np.abs(cumulative / totals - fraction).sum(axis=1)
            stop = int(error.argmin())
            stops.append(stop + 1)
            score += error[stop]
        if stops == sorted(stops) and (best is None or score < best[0]):
            best = (score, order, stops)
    _, order, stops = best
    return {str(round(fraction * 100)): train[train.component.isin(groups.index[order[:stop]])]
            for fraction, stop in zip(TASKS["target_train_fractions"], [*stops, len(groups)])}


def lengths(frame, tokenizer):
    table = frame[frame.valid_text].copy()
    for field in ("a", "b"):
        values = table[field]
        table[f"{field}_chars"] = values.str.len()
        table[f"{field}_words"] = values.str.split().str.len()
        tokens = []
        for offset in range(0, len(values), 256):
            tokens.extend(tokenizer(values.iloc[offset:offset + 256].tolist(), verbose=False,
                                    truncation=False, return_length=True)["length"])
        table[f"{field}_tokens"] = tokens
    return table


def summarize_lengths(table, limit):
    rows = []
    for name, subset in [("ALL", table), *table.groupby(table.label.fillna("(missing)"))]:
        for field in ("a", "b"):
            for unit in ("chars", "words", "tokens"):
                values = subset[f"{field}_{unit}"]
                cut = int(values.gt(limit).sum()) if unit == "tokens" else None
                rows.append({"label": str(name), "field": field, "unit": unit, "n": len(values),
                             "mean": values.mean(), "min": values.min(), "p25": values.quantile(.25),
                             "p50": values.median(), "p75": values.quantile(.75),
                             "p90": values.quantile(.9), "p95": values.quantile(.95), "max": values.max(),
                             "truncated": cut, "truncation_rate": cut / len(values) if cut is not None else None})
        max_side = subset[["a_tokens", "b_tokens"]].max(axis=1)
        cut = int(max_side.gt(limit).sum())
        rows.append({"label": str(name), "field": "either_side", "unit": "tokens",
                     "n": len(subset), "truncated": cut, "truncation_rate": cut / len(subset)})
    return rows


def figures(domain, frames, tables, folder, limit):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    colors = ["#316887", "#b25c45", "#668455"]
    raw_labels = pd.DataFrame({split: f.label.value_counts() for split, f in frames.items()})
    raw_labels = raw_labels.reindex(LABELS[domain]).fillna(0)
    ax = raw_labels.plot.bar(rot=0, color=colors, figsize=(7.2, 3.5))
    ax.set(ylabel="Samples", xlabel="Label", title="Label distribution by official split")
    save(ax.figure, folder / "labels")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), sharey=True)
    for ax, field, name in zip(axes, ("a", "b"), ("Question / prompt", "Answer / response")):
        for label, color in zip(LABELS[domain], colors):
            for split, style in (("train", "-"), ("test", "--")):
                values = np.sort(tables[split].loc[tables[split].label.eq(label), f"{field}_tokens"])
                if len(values):
                    ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
                            label=label if split == "train" else None, color=color, linestyle=style)
        ax.axvline(limit, color=".25", linestyle=":", label=f"Limit ({limit})")
        ax.set(xscale="log", xlabel="MiniLM tokens incl. special tokens", title=name)
    axes[0].set_ylabel("Cumulative sample fraction")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Lengths by class · solid: train · dashed: test")
    save(fig, folder / "length_tokens")


def save(fig, base):
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(base.with_suffix(f".{extension}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def audit(domain, tokenizer, limit):
    spec = CONFIG[domain]
    folder = ROOT / "data" / domain / spec["revision"]
    out = ROOT / "results/eda" / domain
    out.mkdir(parents=True, exist_ok=True)
    frames, raw_data, tables, quality = {}, {}, {}, {}
    for split in ("train", "test"):
        file = folder / spec[split]
        raw = pd.read_parquet(file)
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        raw_data[split] = raw
        frame = prepare(raw, domain, split)
        frames[split] = frame
        texts = frame[frame.valid_text]
        labeled = frame[frame.eligible]
        quality[split] = inspect(raw)
        quality[split].update({
            "parquet_schema": str(pq.read_schema(file)),
            "sha256": digest,
            "raw_rows": len(raw),
            "raw_label": counts(raw[TASKS[domain]["label"]]),
            "labels": counts(frame.label),
            "label_origin": counts(frame.label_origin),
            "invalid_label_nonempty_pair": int((frame.valid_text & ~frame.eligible).sum()),
            "nonempty_pairs": int(frame.valid_text.sum()),
            "eligible_pairs": int(frame.eligible.sum()),
            "any_empty_after_normalization": int((~frame.valid_text).sum()),
            "keys": {k: duplicate_stats(texts, k) for k in ("a_key", "b_key", "pair")},
            "pair_label_conflicts": duplicate_stats(labeled, "pair")["conflicting_keys"],
        })
        if domain == "source":
            quality[split]["raw_evasion"] = counts(raw.evasion_label)
            quality[split]["annotators"] = {col: counts(raw[col]) for col in ANNOTATORS}
            if split == "test":
                votes = raw[ANNOTATORS].apply(
                    lambda row: next((value for value, n in row.dropna().value_counts().items()
                                      if norm(value) and n >= 2), "No majority"), axis=1)
                quality[split]["derived_evasion_majority_for_eda"] = counts(votes)
        tables[split] = lengths(frame, tokenizer)
        tables[split][["id", "label", *[f"{side}_{unit}" for side in "ab"
                                        for unit in ("chars", "words", "tokens")]]].to_csv(
            out / f"row_lengths_{split}.csv", index=False)
    partitions, risks, stages, evidence = freeze(frames, domain)
    pd.DataFrame(evidence, columns=["check", "split", "id"]).to_csv(out / "leakage_ids.csv", index=False)
    subsets = nested(partitions["train"]) if domain == "target" else {}
    if subsets:
        assert set(subsets["10"].id) <= set(subsets["30"].id) <= set(subsets["100"].id)
    for name, frame in (partitions | {f"train_{k}": v for k, v in subsets.items()}).items():
        ids = frame[["id", "label", "label_origin", "eligible"]].copy()
        ids["group_sha256"] = frame.get("component", frame.group).map(
            lambda value: hashlib.sha256(value.encode()).hexdigest())
        ids.to_csv(out / f"ids_{name}.csv", index=False)
    lengths_summary = pd.DataFrame([dict(split=split, **row) for split, table in tables.items()
                                    for row in summarize_lengths(table, limit)])
    lengths_summary.to_csv(out / "length_summary.csv", index=False)
    figures(domain, frames, tables, out, limit)
    result = {"repo": TASKS[domain]["repo"], "revision": spec["revision"],
              "acquisition": json.loads((folder / "acquisition.json").read_text(encoding="utf-8")),
              "quality": quality, "cross_split": risks, "train_filter": stages,
              "partitions": {k: {"rows": len(f), "labels": counts(f[f.eligible].label)}
                             for k, f in partitions.items()},
              "subsets": {k: {"rows": len(f), "labels": counts(f.label)} for k, f in subsets.items()}}
    if domain == "source":
        # The official test evasion field is blank; plot annotator votes independently.
        fine = pd.DataFrame({"Train gold": raw_data["train"].evasion_label.value_counts(),
                             **{f"Test annotator {i}": raw_data["test"][c].value_counts()
                                for i, c in enumerate(ANNOTATORS, 1)}}).fillna(0)
        ax = fine.sort_index().plot.barh(figsize=(8.2, 5), color=["#316887", "#b25c45", "#668455", "#8b7698"])
        ax.set(xlabel="Samples within each annotation series", ylabel="Fine-grained label")
        save(ax.figure, out / "evasion_labels")
        source_counts = pd.DataFrame({s: raw.president.value_counts() for s, raw in raw_data.items()})
        source_counts.to_csv(out / "president_counts.csv")
    (out / "audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(domain, result["partitions"], result["subsets"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=list(LABELS))
    args = parser.parse_args()
    snapshot = ROOT / ".cache/verified" / CONFIG["tokenizer_revision"]
    limit = json.loads((snapshot / "sentence_bert_config.json").read_text())["max_seq_length"]
    audit(args.domain, AutoTokenizer.from_pretrained(snapshot, local_files_only=True), limit)
