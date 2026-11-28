"""Train and evaluate the KNN crop classifier (the recommender) and a decision tree
(for comparison only), then save the KNN pipeline and both models' metrics.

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
from sklearn.tree import DecisionTreeClassifier, export_text

from predict import DATA_PATH, FEATURES, LABELS, METRICS_PATH, MODEL_PATH, TARGET

SEED = 42
CV_FOLDS = 5
K_CANDIDATES = [3, 5, 7]
DEPTH_CANDIDATES = [3, 5, 7, 10, 15, None]  # None = grow until leaves are pure
RULES_DEPTH = 3  # how many levels of the tree to print as readable rules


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


def depth_label(depth) -> str:
    return "unlimited" if depth is None else str(depth)


def evaluate(model, X_test, y_test, labels) -> dict:
    """Test-set metrics, computed identically for every model."""
    y_pred = model.predict(X_test)
    return {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
    }


def train_knn(X_train, y_train) -> GridSearchCV:
    # Scaler lives inside the pipeline, so CV refits it per fold: no leakage.
    pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])
    return GridSearchCV(pipe, {"knn__n_neighbors": K_CANDIDATES}, cv=CV_FOLDS, scoring="accuracy").fit(X_train, y_train)


def train_tree(X_train, y_train) -> GridSearchCV:
    # Trees split on one feature at a time, so they need no scaling.
    tree = DecisionTreeClassifier(random_state=SEED)
    return GridSearchCV(tree, {"max_depth": DEPTH_CANDIDATES}, cv=CV_FOLDS, scoring="accuracy").fit(X_train, y_train)


def train_and_evaluate(df: pd.DataFrame):
    """Return (fitted KNN pipeline, metrics). Both models share one split and one test set."""
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    labels = sorted(y.unique())

    knn_search = train_knn(X_train, y_train)
    knn = knn_search.best_estimator_
    knn_cv = dict(zip(K_CANDIDATES, knn_search.cv_results_["mean_test_score"].round(4).tolist()))

    tree_search = train_tree(X_train, y_train)
    tree = tree_search.best_estimator_
    tree_cv = {depth_label(d): s for d, s in
               zip(DEPTH_CANDIDATES, tree_search.cv_results_["mean_test_score"].round(4).tolist())}

    metrics = {
        "best_k": knn_search.best_params_["knn__n_neighbors"],
        "cv_accuracy_by_k": knn_cv,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "labels": labels,
        **evaluate(knn, X_test, y_test, labels),
        "tree": {
            "best_depth": depth_label(tree_search.best_params_["max_depth"]),
            "actual_depth": int(tree.get_depth()),
            "n_leaves": int(tree.get_n_leaves()),
            "cv_accuracy_by_depth": tree_cv,
            "feature_importance": dict(zip(FEATURES, tree.feature_importances_.round(4).tolist())),
            "rules": export_text(tree, feature_names=[LABELS[f] for f in FEATURES],
                                 max_depth=RULES_DEPTH, decimals=1),
            **evaluate(tree, X_test, y_test, labels),
        },
    }
    return knn, metrics


def main():
    knn, metrics = train_and_evaluate(load_clean())
    tree = metrics["tree"]
    print(f"KNN  CV accuracy by k:     {metrics['cv_accuracy_by_k']} -> k={metrics['best_k']}")
    print(f"Tree CV accuracy by depth: {tree['cv_accuracy_by_depth']} -> max_depth={tree['best_depth']}")
    print(f"Held-out test accuracy: KNN {metrics['test_accuracy']:.4f} | tree {tree['test_accuracy']:.4f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(knn, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved {MODEL_PATH} and {METRICS_PATH}")


if __name__ == "__main__":
    main()
