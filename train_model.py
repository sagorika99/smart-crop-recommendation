"""Train and evaluate the KNN crop classifier, then save the pipeline and metrics.

Run: python train_model.py
"""
import json

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from predict import DATA_PATH, FEATURES, METRICS_PATH, MODEL_PATH, TARGET

SEED = 42
K_CANDIDATES = [3, 5, 7]


def load_clean(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    df = df[FEATURES + [TARGET]]
    before = len(df)
    df = df.dropna().drop_duplicates()
    print(f"Rows: {before} -> {len(df)} after dropping missing/duplicates")
    print(f"Classes: {df[TARGET].nunique()}")
    return df


def main():
    df = load_clean()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    # Scaler lives inside the pipeline, so CV refits it per fold: no leakage.
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    search = GridSearchCV(pipe, {"knn__n_neighbors": K_CANDIDATES}, cv=5, scoring="accuracy")
    search.fit(X_train, y_train)

    cv_scores = dict(zip(K_CANDIDATES, search.cv_results_["mean_test_score"].round(4).tolist()))
    best_k = search.best_params_["knn__n_neighbors"]
    print(f"CV accuracy by k: {cv_scores} -> chosen k={best_k}")

    model = search.best_estimator_
    y_pred = model.predict(X_test)
    labels = sorted(y.unique())
    acc = accuracy_score(y_test, y_pred)
    print(f"Held-out test accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "best_k": best_k,
        "cv_accuracy_by_k": cv_scores,
        "test_accuracy": acc,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "labels": labels,
        "report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
    }, indent=2))
    print(f"Saved {MODEL_PATH} and {METRICS_PATH}")


if __name__ == "__main__":
    main()
