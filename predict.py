"""Shared constants and the reusable prediction function."""
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "dataset" / "crop_data.csv"
MODEL_PATH = ROOT / "models" / "knn_pipeline.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

# Order must match training; the pipeline is fit on exactly these columns.
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"
LABELS = {
    "N": "Nitrogen (N)", "P": "Phosphorus (P)", "K": "Potassium (K)",
    "temperature": "Temperature (°C)", "humidity": "Humidity (%)",
    "ph": "Soil pH", "rainfall": "Rainfall (mm)",
}

# Physically valid bounds; anything outside is rejected as bad input.
VALID_RANGES = {
    "N": (0, 500), "P": (0, 500), "K": (0, 500),
    "temperature": (-20, 60), "humidity": (0, 100),
    "ph": (0, 14), "rainfall": (0, 5000),
}


def load_model(path=MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found at {path}. Run `python train_model.py` first.")
    return joblib.load(path)


def validate(values: dict) -> list[str]:
    errors = []
    for f in FEATURES:
        if f not in values:
            errors.append(f"Missing value: {f}")
            continue
        lo, hi = VALID_RANGES[f]
        if not lo <= float(values[f]) <= hi:
            errors.append(f"{f}={values[f]} is outside the valid range {lo}–{hi}")
    return errors


def predict_crop(values: dict, model=None, top_n=3):
    """Return (best_crop, [(crop, share_of_neighbours), ...]) for seven feature values."""
    errors = validate(values)
    if errors:
        raise ValueError("; ".join(errors))
    model = model or load_model()
    row = pd.DataFrame([[float(values[f]) for f in FEATURES]], columns=FEATURES)
    probs = model.predict_proba(row)[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda p: p[1], reverse=True)
    return model.predict(row)[0], [(c, float(p)) for c, p in ranked[:top_n] if p > 0]
