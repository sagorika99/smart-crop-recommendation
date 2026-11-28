"""Smart Crop Recommendation System — Streamlit app.

Run: streamlit run app.py   (train first with: python train_model.py)
Theme (fonts, colours, light/dark) lives in .streamlit/config.toml.
"""
import html
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

from predict import DATA_PATH, FEATURES, METRICS_PATH, TARGET, VALID_RANGES, load_model, predict_crop

LABELS = {
    "N": "Nitrogen (N)", "P": "Phosphorus (P)", "K": "Potassium (K)",
    "temperature": "Temperature (°C)", "humidity": "Humidity (%)",
    "ph": "Soil pH", "rainfall": "Rainfall (mm)",
}
FORM_GROUPS = {"Soil": ["N", "P", "K", "ph"], "Climate": ["temperature", "humidity", "rainfall"]}
ACCENT = "#3d7f55"      # mid green: >=3:1 contrast on both light and dark backgrounds
PAPER = "#f6f4ee"       # matches theme.light.backgroundColor
CROP_CHART_HEIGHT = 560  # room for 22 horizontal bars with readable labels
TYPICAL_BAND = (0.1, 0.9)  # "typical" = 10th–90th percentile of the crop's samples
DISCLAIMER = (
    "Recommendations come from patterns learned from the dataset. They are not a "
    "guaranteed agronomic prescription or a substitute for qualified agricultural advice."
)

# Theme-neutral CSS: colours come from config.toml; this only adds type and motion polish.
CSS = """
<style>
.block-container {max-width: 1180px; padding-top: 3rem; padding-bottom: 5rem;}
h1 {letter-spacing: -0.025em; text-wrap: balance;}
h2, h3 {letter-spacing: -0.01em; text-wrap: balance;}
.eyebrow, .kicker {font-size: .75rem; font-weight: 600; letter-spacing: .12em;
                   text-transform: uppercase; opacity: .62;}
.lede {max-width: 60ch; font-size: 1.08rem; line-height: 1.6; opacity: .82; margin: 0;}
.crop-name {font-family: "Fraunces", serif; font-weight: 600; font-size: 2.9rem;
            line-height: 1.05; letter-spacing: -0.02em; margin: .2rem 0 .1rem;}
.stats {display: flex; flex-wrap: wrap; gap: 1rem 2.5rem; padding: 1.1rem 1.3rem;
        border: 1px solid rgba(128, 128, 128, .28); border-radius: .75rem;}
.stat-value {display: block; font-size: 2rem; line-height: 1.1; letter-spacing: -0.02em;
             font-variant-numeric: tabular-nums;}
.stat-label {font-size: .85rem; opacity: .68;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; letter-spacing: -0.02em;}
[data-testid="stFormSubmitButton"] button {transition: transform .15s ease, filter .2s ease;}
[data-testid="stFormSubmitButton"] button:hover {filter: brightness(1.1);}
[data-testid="stFormSubmitButton"] button:active {transform: translateY(1px) scale(.99);}
@media (prefers-reduced-motion: reduce) {* {transition: none !important;}}
</style>
"""

st.set_page_config(page_title="Crop advisor", page_icon="🌱", layout="wide")
st.html(CSS)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def get_model():
    return load_model()


try:
    df = load_data()
    model = get_model()
    metrics = json.loads(METRICS_PATH.read_text())
except FileNotFoundError as e:
    st.error(f"{e}\n\nRun `python train_model.py` and reload.")
    st.stop()


def render_hero():
    intro, stats = st.columns([3, 2], gap="large", vertical_alignment="bottom")
    with intro:
        st.html('<div class="eyebrow">Crop advisor · k-nearest neighbours</div>')
        st.title("Which crop suits this field?")
        st.html(f'<p class="lede">Enter seven soil and climate measurements. The model compares '
                f'them with {len(df):,} recorded field samples and suggests the crop grown under '
                f'the most similar conditions.</p>')
    with stats:  # a wrapping strip instead of st.metric columns, which stack tall on phones
        items = [(f"{len(df):,}", "field samples"), (str(df[TARGET].nunique()), "crops"),
                 (f"{metrics['test_accuracy']:.1%}", "test accuracy")]
        st.html('<div class="stats">' + "".join(
            f'<div><span class="stat-value">{v}</span><span class="stat-label">{l}</span></div>'
            for v, l in items) + "</div>")


def render_form():
    with st.form("predict"):
        values = {}
        for group, feats in FORM_GROUPS.items():
            st.html(f'<div class="kicker">{group}</div>')
            # One st.columns row per pair keeps field order when columns stack on phones.
            slots = [col for _ in range(0, len(feats), 2) for col in st.columns(2)]
            for f, slot in zip(feats, slots):
                lo, hi = VALID_RANGES[f]
                cast = int if pd.api.types.is_integer_dtype(df[f]) else float  # N/P/K are whole numbers
                values[f] = slot.number_input(
                    LABELS[f], min_value=cast(lo), max_value=cast(hi),
                    value=cast(round(df[f].median(), 2)),
                    help=f"Dataset range: {df[f].min():.1f} – {df[f].max():.1f}",
                )
        submitted = st.form_submit_button("Recommend crop", type="primary", width="stretch")
    st.caption("The form starts at the dataset's median values.")
    return values, submitted


def render_empty_result():
    with st.container(border=True):
        st.html('<div class="kicker">Your recommendation</div>')
        st.markdown(
            "Fill in the measurements and press **Recommend crop**. You will see:\n"
            "- the crop grown under the most similar conditions\n"
            "- how many of the closest field samples agree\n"
            "- how your field compares with that crop's typical conditions"
        )


def typical_comparison(crop, values):
    sub = df[df[TARGET] == crop][FEATURES]
    lo, hi = sub.quantile(TYPICAL_BAND[0]), sub.quantile(TYPICAL_BAND[1])
    rows = []
    for f in FEATURES:
        v = values[f]
        fit = "✓ ok" if lo[f] <= v <= hi[f] else ("↑ high" if v > hi[f] else "↓ low")
        rows.append({"Measurement": LABELS[f], "Yours": v,
                     "Typical range": f"{lo[f]:.1f} – {hi[f]:.1f}", "Fit": fit})
    return pd.DataFrame(rows)


def render_result(values):
    try:
        crop, top = predict_crop(values, model=model)
    except ValueError as e:
        st.error(str(e))
        return
    k = metrics["best_k"]
    with st.container(border=True):
        st.html(f'<div class="kicker">Recommended crop</div>'
                f'<div class="crop-name">{html.escape(crop.title())}</div>')
        st.caption(f"{round(top[0][1] * k)} of the {k} most similar field samples grew {crop}.")
        if len(top) > 1:
            st.write("Also close: " + ", ".join(
                f"{name.title()} ({round(share * k)} of {k})" for name, share in top[1:]))
        outside = [LABELS[f] for f in FEATURES if not df[f].min() <= values[f] <= df[f].max()]
        if outside:
            st.warning(f"Outside the range seen in training: {', '.join(outside)}. "
                       "The recommendation is less reliable.")
        st.caption(f"Your field vs. the middle 80% of recorded {crop} samples")
        st.dataframe(typical_comparison(crop, values), hide_index=True, width="stretch")
    st.caption(DISCLAIMER)


def render_explore():
    st.subheader("Typical conditions by crop")
    pick, _ = st.columns([1, 2])
    feature = pick.selectbox("Measurement", FEATURES, format_func=LABELS.get)
    means = df.groupby(TARGET, as_index=False)[feature].mean()
    st.bar_chart(means, x=TARGET, y=feature, horizontal=True, sort=f"-{feature}", color=ACCENT,
                 # horizontal=True puts x_label on the value axis
                 x_label=f"Average {LABELS[feature]}", y_label="Crop", height=CROP_CHART_HEIGHT)

    counts = df[TARGET].value_counts()
    if counts.nunique() == 1:  # identical bars carry no information; say it in words
        st.caption(f"The dataset is balanced: every crop has exactly {counts.iloc[0]} samples, "
                   "so overall accuracy is a fair summary of model performance.")
    else:
        st.subheader("Samples per crop")
        st.bar_chart(counts, horizontal=True, sort="-count", color=ACCENT, height=CROP_CHART_HEIGHT)

    st.subheader("Ranges in the dataset")
    summary = (df[FEATURES].describe().T[["min", "50%", "mean", "max"]]
               .rename(index=LABELS, columns={"min": "Min", "50%": "Median", "mean": "Mean", "max": "Max"}))
    st.dataframe(summary.round(2), width="stretch")


def render_model():
    st.subheader("Choosing k")
    st.caption("5-fold cross-validation on the training data only; the test set was not used to pick k.")
    with st.container(border=True):
        for col, (k, score) in zip(st.columns(len(metrics["cv_accuracy_by_k"])),
                                   metrics["cv_accuracy_by_k"].items()):
            col.metric(f"k = {k}" + (" · selected" if int(k) == metrics["best_k"] else ""), f"{score:.2%}")
    st.write(f"The selected model scored **{metrics['test_accuracy']:.2%}** on "
             f"{metrics['n_test']} held-out test samples it never saw during training.")

    st.subheader("Where it goes wrong")
    cm, labels = np.array(metrics["confusion_matrix"]), metrics["labels"]
    left, right = st.columns([3, 2], gap="large")
    with left:
        fig, ax = plt.subplots(figsize=(8, 8), facecolor=PAPER)
        disp = ConfusionMatrixDisplay(cm, display_labels=labels)
        disp.plot(ax=ax, xticks_rotation=90, colorbar=False, cmap="Greens")
        for text in disp.text_.ravel():  # hide the ~460 zero cells so mistakes stand out
            text.set_visible(text.get_text() != "0")
        ax.set_facecolor(PAPER)
        for spine in ax.spines.values():
            spine.set_visible(False)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.html('<div class="kicker">Misclassified test samples</div>')
        mistakes = pd.DataFrame(
            [(labels[i], labels[j], int(cm[i, j])) for i, j in zip(*np.nonzero(cm)) if i != j],
            columns=["True crop", "Predicted as", "Count"],
        ).sort_values("Count", ascending=False)
        st.dataframe(mistakes, hide_index=True, width="stretch")

    with st.expander("Precision, recall and F1 for every crop"):
        report = pd.DataFrame(metrics["report"]).T.drop(index=["accuracy"], errors="ignore")
        st.dataframe(report.round(3), width="stretch", height=(len(report) + 1) * 35 + 3)


render_hero()
recommend, explore, model_tab = st.tabs(["Recommend", "Explore data", "Model"])

with recommend:
    form_col, result_col = st.columns([5, 4], gap="large")
    with form_col:
        values, submitted = render_form()
    with result_col:
        if submitted:
            render_result(values)
        else:
            render_empty_result()

with explore:
    render_explore()

with model_tab:
    render_model()
