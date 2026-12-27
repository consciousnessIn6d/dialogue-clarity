"""Summarize validation-only contrasts and select IDs for manual error review."""
import json

import pandas as pd

from train_qevasion import LABEL_ORDER, OUT, TOKEN_LIMIT, load_splits, save_json


def main():
    run = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
    _, val, provenance = load_splits()
    if run["data"] != provenance:
        raise ValueError("Results and current split provenance differ")
    long = val.set_index("id").answer_tokens.gt(TOKEN_LIMIT)
    winners = run["family_winners"]
    tables = {name: pd.read_csv(OUT / name / "predictions.csv").set_index("id", verify_integrity=True)
              .loc[val.id] for name in winners}
    for table in tables.values():
        if table.gold.tolist() != val.label.tolist():
            raise ValueError("Prediction gold differs from validation labels")
    minilm = tables[winners[-1]]
    comparisons = {}
    cases = []
    for name in winners[1:-1]:
        tfidf = tables[name]
        pair = tfidf[["gold", "prediction"]].rename(columns={"prediction": "tfidf_prediction"})
        pair["minilm_prediction"] = minilm.prediction
        pair["answer_tokens"] = val.set_index("id").answer_tokens
        pair["evasion_label"] = val.set_index("id").evasion_label
        a_correct = tfidf.gold.eq(tfidf.prediction)
        b_correct = minilm.gold.eq(minilm.prediction)
        pair["outcome"] = "both_correct"
        pair.loc[~a_correct & ~b_correct, "outcome"] = "both_wrong"
        pair.loc[a_correct & ~b_correct, "outcome"] = "tfidf_only"
        pair.loc[~a_correct & b_correct, "outcome"] = "minilm_only"
        grouped = pair.groupby([long.rename("over_256"), "gold", "outcome"]).size()
        comparisons[name] = grouped.rename("count").reset_index().to_dict(orient="records")
        for _, group in pair[~(a_correct & b_correct)].groupby([long, "gold", "outcome"]):
            cases.append(group.sort_values("answer_tokens", ascending=False).head(1).assign(tfidf_run=name))
    pd.concat(cases).to_csv(OUT / "review_cases.csv", index_label="id")
    save_json(OUT / "paired_errors.json", comparisons)


if __name__ == "__main__":
    main()
