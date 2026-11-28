# Smart Crop Recommendation System

Recommends a crop from seven soil/climate measurements (N, P, K, temperature, humidity, pH, rainfall)
using a K-Nearest Neighbors classifier. Educational prototype. Predictions reflect the dataset, not agronomic guarantees.

## Run

```bash
pip install -r requirements.txt
python train_model.py      # trains, prints metrics, saves models/
streamlit run app.py       # opens the web app
python -m pytest tests     # tests
```

## Web version (Vercel)

`web/` is a static copy of the app that runs the KNN in the browser, so it deploys to Vercel
with no server. After retraining, regenerate its data and check it still matches scikit-learn:

```bash
python export_web.py       # writes web/model.json and web/data.json
python -m pytest tests     # includes a browser-vs-sklearn parity check on all 2,200 rows (needs node)
```

Preview locally with `python -m http.server -d web 8600`. `vercel.json` serves `web/` as-is
(no build step); `.vercelignore` keeps the Python files out of the upload.

## How it works

- `dataset/crop_data.csv`: 2,200 rows, 22 crops (public Crop Recommendation dataset).
- `train_model.py`: stratified 80/20 split → `StandardScaler` + KNN in one sklearn `Pipeline` →
  k chosen from {3, 5, 7} by 5-fold CV on the training set only → evaluated once on the test set.
  Because the scaler sits inside the pipeline, it is fit only on training data (no leakage) and the
  exact same scaling is applied to user input.
- `predict.py`: `predict_crop(values)` validates the seven inputs and returns the top crop plus neighbour vote shares.
- `app.py`: tabs for Recommend (form + result with "your field vs typical" comparison), Explore data,
  and Model (CV scores, confusion matrix, misclassifications, per-class metrics).
- `.streamlit/config.toml`: theme — Fraunces headings, Geist body, green accent, light and dark palettes.

Current result: k = 3, test accuracy ≈ 97.7%.
