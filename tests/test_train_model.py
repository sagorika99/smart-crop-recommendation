import numpy as np
import pytest

from train_model import load_clean, train_and_evaluate


@pytest.fixture(scope="module")
def metrics():
    _, m = train_and_evaluate(load_clean())
    return m


def test_both_models_are_scored_on_the_same_test_set(metrics):
    knn_cm = np.array(metrics["confusion_matrix"])
    tree_cm = np.array(metrics["tree"]["confusion_matrix"])
    assert knn_cm.sum() == tree_cm.sum() == metrics["n_test"]
    # Row totals are the true crops of the test set, so they must match exactly.
    assert (knn_cm.sum(axis=1) == tree_cm.sum(axis=1)).all()


def test_accuracy_matches_confusion_matrix_diagonal(metrics):
    for m in (metrics, metrics["tree"]):
        cm = np.array(m["confusion_matrix"])
        assert np.trace(cm) / cm.sum() == pytest.approx(m["test_accuracy"])


def test_tree_results_are_complete(metrics):
    tree = metrics["tree"]
    assert sum(tree["feature_importance"].values()) == pytest.approx(1, abs=1e-3)
    assert tree["best_depth"] in tree["cv_accuracy_by_depth"]
    assert "class:" in tree["rules"]
    assert set(tree["report"]) >= set(metrics["labels"])
