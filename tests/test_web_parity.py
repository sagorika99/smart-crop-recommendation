"""The browser KNN (web/knn.js) must predict exactly what the scikit-learn pipeline predicts."""
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from predict import DATA_PATH, FEATURES, load_model

ROOT = Path(__file__).parent.parent


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_knn_matches_sklearn_on_every_row():
    df = pd.read_csv(DATA_PATH)
    expected = load_model().predict(df[FEATURES]).tolist()

    out = subprocess.run(
        ["node", str(ROOT / "tests" / "web_parity.mjs")],
        input=df[FEATURES].to_json(orient="records"),
        capture_output=True, text=True, check=True,
    )
    actual = json.loads(out.stdout)

    mismatches = [(i, e, a) for i, (e, a) in enumerate(zip(expected, actual)) if e != a]
    assert not mismatches, f"{len(mismatches)} rows differ, first: {mismatches[:5]}"
