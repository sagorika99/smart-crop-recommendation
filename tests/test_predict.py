import pytest

from predict import FEATURES, load_model, predict_crop

# First row of the dataset (a rice sample).
RICE = dict(zip(FEATURES, [90, 42, 43, 20.88, 82.0, 6.5, 202.9]))


@pytest.fixture(scope="module")
def model():
    return load_model()


def test_predicts_known_sample(model):
    crop, top = predict_crop(RICE, model=model)
    assert crop == "rice"
    assert top[0][0] == "rice"


def test_rejects_invalid_ph(model):
    with pytest.raises(ValueError, match="ph"):
        predict_crop({**RICE, "ph": 15}, model=model)


def test_rejects_missing_feature(model):
    bad = {k: v for k, v in RICE.items() if k != "rainfall"}
    with pytest.raises(ValueError, match="Missing value: rainfall"):
        predict_crop(bad, model=model)
