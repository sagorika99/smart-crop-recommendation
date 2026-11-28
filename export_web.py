"""Export the trained model and dataset summaries as JSON for the static web app (web/).

Run after train_model.py:  python export_web.py
The browser re-implements only KNN prediction (web/knn.js); tests/test_web_parity.py
checks it matches scikit-learn on every dataset row.
"""
import json
from pathlib import Path

import pandas as pd

from predict import DATA_PATH, FEATURES, LABELS, METRICS_PATH, TARGET, VALID_RANGES, load_model

WEB = Path(__file__).parent / "web"
TYPICAL_BAND = (0.1, 0.9)  # "typical" = 10th–90th percentile of a crop's samples
DECIMALS = 6


def export_model(pipe) -> dict:
    scaler, knn = pipe.named_steps["scaler"], pipe.named_steps["knn"]
    if knn.metric != "minkowski" or knn.p != 2 or knn.weights != "uniform":
        raise ValueError("web/knn.js only implements uniform-weight Euclidean KNN")
    return {
        "features": FEATURES,
        "classes": knn.classes_.tolist(),
        "k": int(knn.n_neighbors),
        "mean": scaler.mean_.round(DECIMALS).tolist(),
        "scale": scaler.scale_.round(DECIMALS).tolist(),
        "X": knn._fit_X.round(DECIMALS).tolist(),   # already standardized training rows
        "y": knn._y.tolist(),                        # indices into classes
    }


def export_data(df: pd.DataFrame, metrics: dict) -> dict:
    grouped = df.groupby(TARGET)[FEATURES]
    lo, hi, means = grouped.quantile(TYPICAL_BAND[0]), grouped.quantile(TYPICAL_BAND[1]), grouped.mean()
    return {
        "n_samples": len(df),
        "counts": df[TARGET].value_counts().to_dict(),
        "features": [{
            "key": f, "label": LABELS[f],
            "is_int": bool(pd.api.types.is_integer_dtype(df[f])),
            "valid": list(VALID_RANGES[f]),
            "min": float(df[f].min()), "max": float(df[f].max()),
            "median": round(float(df[f].median()), 2), "mean": round(float(df[f].mean()), 2),
        } for f in FEATURES],
        "crops": {crop: {
            "mean": means.loc[crop].round(2).tolist(),
            "p10": lo.loc[crop].round(2).tolist(),
            "p90": hi.loc[crop].round(2).tolist(),
        } for crop in means.index},
        "metrics": {key: metrics[key] for key in
                    ["best_k", "cv_accuracy_by_k", "test_accuracy", "n_test", "labels", "confusion_matrix"]}
                   | {"report": per_class(metrics["report"], metrics["labels"]),
                      "tree": metrics["tree"] | {"report": per_class(metrics["tree"]["report"], metrics["labels"])}},
    }


def per_class(report: dict, labels: list) -> dict:
    """Drop sklearn's accuracy/average rows; the page only shows per-crop scores."""
    return {c: report[c] for c in labels}


def main():
    df = pd.read_csv(DATA_PATH)
    metrics = json.loads(METRICS_PATH.read_text())
    WEB.mkdir(exist_ok=True)
    (WEB / "model.json").write_text(json.dumps(export_model(load_model()), separators=(",", ":")))
    (WEB / "data.json").write_text(json.dumps(export_data(df, metrics), separators=(",", ":")))
    print(f"Wrote {WEB / 'model.json'} and {WEB / 'data.json'}")


if __name__ == "__main__":
    main()
