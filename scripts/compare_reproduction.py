"""Compare isolated replay outputs with the original frozen local evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PHASES = {
    "source_baselines": ("results/baselines/source", 11),
    "source_segmentation": ("results/segmentation/source", 4),
    "target_transfer": ("results/transfer/target", 19),
    "target_efficiency": ("results/efficiency/target", 12),
    "official_test": ("results/final", 24),
}
ATOL = 1e-7


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_predictions(old, new):
    result = {"byte_identical": sha(old) == sha(new)}
    baseline, reproduced = pd.read_csv(old), pd.read_csv(new)
    result["order_and_gold_identical"] = baseline[["id", "gold"]].equals(reproduced[["id", "gold"]])
    if not result["order_and_gold_identical"] or list(baseline) != list(reproduced):
        return result | {"schema_identical": list(baseline) == list(reproduced), "equivalent": False}
    probability_columns = [col for col in baseline if col.startswith("prob_")]
    other = [col for col in baseline if col not in probability_columns]
    discrepancies = baseline[other].ne(reproduced[other])
    max_delta = float(np.max(np.abs(baseline[probability_columns].to_numpy() -
                                    reproduced[probability_columns].to_numpy())))
    return result | {"n_rows": len(baseline), "prediction_disagreements": int(discrepancies.prediction.sum()),
                     "other_columns_identical": not bool(discrepancies.any().any()),
                     "maximum_probability_delta": max_delta,
                     "equivalent": not discrepancies.any().any() and max_delta <= ATOL}


def compare(work):
    summary = {"probability_absolute_tolerance": ATOL, "phases": {}}
    for phase, (path, count) in PHASES.items():
        first, second = ROOT / path, work / path
        files = sorted(p.relative_to(first) for p in first.rglob("predictions.csv"))
        actual = {p.relative_to(second) for p in second.rglob("predictions.csv")}
        if len(files) != count or set(files) != actual:
            summary["phases"][phase] = {"expected": count, "found": len(actual),
                                        "missing": [str(p) for p in files if p not in actual],
                                        "complete": False}
            continue
        checks = {}
        for rel in files:
            original, replayed = first / rel, second / rel
            result = check_predictions(original, replayed)
            for artifact in ("metrics.json", "confusion.csv"):
                a, b = original.parent / artifact, replayed.parent / artifact
                result[f"{artifact}_identical"] = sha(a) == sha(b)
            checks[str(rel.parent).replace(chr(92), "/")] = result
        figures = sorted(p.relative_to(first) for p in first.glob("*.png"))
        figure_checks = {str(rel): {"png_exists": (second / rel).is_file(),
                                    "pdf_exists": (second / rel.with_suffix(".pdf")).is_file()}
                         for rel in figures}
        summary["phases"][phase] = {
            "complete": True, "cases": checks, "figures": figure_checks,
            "byte_identical_predictions": sum(c["byte_identical"] for c in checks.values()),
            "equivalent_predictions": sum(c["equivalent"] for c in checks.values()),
            "identical_metrics": sum(c["metrics.json_identical"] for c in checks.values()),
            "identical_confusions": sum(c["confusion.csv_identical"] for c in checks.values()),
            "maximum_probability_delta": max((c.get("maximum_probability_delta", 0) for c in checks.values())),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", help="Name under results/reproduction")
    name = parser.parse_args().workspace
    if not name or not all(c.isascii() and (c.isalnum() or c in "-_") for c in name):
        parser.error("invalid workspace name")
    root = ROOT / "results/reproduction" / name
    summary = compare(root)
    (root / "comparison_to_original.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, result in summary["phases"].items():
        print(name, {k: v for k, v in result.items() if k not in ("cases", "figures")})


if __name__ == "__main__":
    main()
