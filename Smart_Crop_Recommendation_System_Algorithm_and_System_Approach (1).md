# Smart Crop Recommendation System --- Algorithm & System Approach

## 1. Project Overview

The Smart Crop Recommendation System is a beginner-friendly
machine-learning web application that recommends a crop based on soil
nutrients and environmental measurements. The application will use a
dataset of agricultural observations to learn patterns between input
conditions and crop labels.

**Primary algorithm:** K-Nearest Neighbors (KNN) classifier\
**Optional comparison algorithm:** Decision Tree classifier\
**Application:** Python + Streamlit\
**No external AI API is required.**

This system is an educational decision-support prototype. Its
predictions are based on the dataset and are not guarantees of crop
suitability.

------------------------------------------------------------------------

## 2. Input Features and Prediction Target

The user will enter these seven numerical features:

  Feature       Description
  ------------- ---------------------------------------------------
  N             Nitrogen content in soil
  P             Phosphorus content in soil
  K             Potassium content in soil
  Temperature   Ambient temperature (dataset units, typically °C)
  Humidity      Relative humidity (dataset units, typically %)
  pH            Soil pH
  Rainfall      Rainfall (dataset units, typically mm)

**Target (label):** crop name, such as rice, maize, chickpea, or other
labels present in the dataset.

The dataset's units, ranges, and label set must be inspected before
building input controls.

------------------------------------------------------------------------

## 3. Selected Algorithm: K-Nearest Neighbors (KNN)

### Why KNN?

KNN is a simple supervised classification algorithm. It predicts the
class of a new observation by finding the nearest observations in the
training dataset and choosing the class most common among those
neighbors.

It is appropriate for a beginner project because: - It is intuitive and
straightforward to explain. - It can classify records into crop
categories. - It does not require a complex model-training process. - It
allows us to explore the role of distance and feature scaling.

### How KNN will work in this system

1.  Load the labeled crop dataset.
2.  Separate the seven input features from the crop label.
3.  Split the data into training and test sets.
4.  Standardize the input features using `StandardScaler`.
5.  Train a KNN classifier (start with `k=5`; test a few reasonable
    values such as 3, 5, and 7 using training-set cross-validation).
6.  When a user submits inputs, apply the **same fitted scaler** to the
    input.
7.  The KNN model finds the nearest training observations.
8.  The model predicts the crop class based on the neighbors' labels.
9.  Display the predicted crop in the application.

### Distance intuition

KNN commonly uses Euclidean distance to measure closeness. For two
observations with features, the distance is calculated as:

\[ d(x,y)=`\sqrt{\sum_{i=1}^{n}(x_i-y_i)^2}`{=tex} \]

Feature scaling is important because the input variables may have
different ranges. For example, rainfall may have values much larger than
pH. Standardization helps prevent one feature's numeric scale from
dominating the distance.

### Selecting K

We will initially use `k=5` as a simple starting point. We will also
compare a small number of values (for example, 3, 5, and 7) using
cross-validation on the training data. We will select the setting based
on the training cross-validation results, then evaluate the selected
model on the held-out test set. The test set will not be used to choose
K.

------------------------------------------------------------------------

## 4. Optional Algorithm: Decision Tree Classifier

Decision Tree can be included as a second model for comparison, rather
than making the project unnecessarily complicated.

A Decision Tree learns decision rules from the training records and
follows branches to produce a crop classification.

For example, the tree may split observations based on nutrient levels,
pH, or rainfall. The exact rules are learned from the dataset and should
not be assumed in advance.

If included: - Train it using the same train/test split. - Compare its
held-out test metrics with KNN. - Use a limited tree depth if needed to
reduce overfitting. - Visualize a small tree or its feature importance
if useful.

**Scope recommendation:** Complete KNN first. Add Decision Tree only
after the KNN pipeline and application are working.

------------------------------------------------------------------------

## 5. End-to-End System Workflow

``` mermaid
flowchart TD
    A[Crop Dataset CSV] --> B[Inspect and Clean Data]
    B --> C[Select Features and Crop Label]
    C --> D[Train/Test Split]
    D --> E[Fit StandardScaler on Training Features]
    E --> F[Train KNN Classifier]
    F --> G[Evaluate on Held-Out Test Set]
    G --> H[Save Scaler and Model]
    H --> I[Streamlit Application]
    J[User Enters N, P, K, Temperature, Humidity, pH, Rainfall] --> I
    I --> K[Load Saved Scaler and Model]
    K --> L[Scale User Input]
    L --> M[Predict Crop]
    M --> N[Display Recommendation and Dashboard]
```

------------------------------------------------------------------------

## 6. Model Development and Evaluation

### 6.1 Data preparation

-   Load the CSV file using Pandas.
-   Inspect column names, data types, missing values, duplicates, and
    label distribution.
-   Select the seven input features and crop-label target.
-   Remove or appropriately handle invalid or missing rows.
-   Avoid using the target label as an input feature.

### 6.2 Train/test split

Use a train/test split, such as 80% training and 20% testing. If
feasible, use stratification so the class distribution is reasonably
represented in both sets. Set a random seed to make the experiment
reproducible.

### 6.3 Prevent data leakage

Fit the scaler only on the training features. Transform the test
features and new user inputs with that fitted scaler. Do not fit or
refit the scaler on the test set or on an individual prediction.

### 6.4 Evaluation metrics

Use the following metrics to assess the classifier:

-   **Accuracy:** Overall proportion of correct predictions.
-   **Precision:** How many predictions for a class are correct.
-   **Recall:** How many examples of a class the model identifies.
-   **F1-score:** Combined measure of precision and recall.
-   **Confusion matrix:** Shows correct and incorrect predictions across
    classes.

Accuracy alone may not tell the whole story if crop labels are unevenly
represented.

------------------------------------------------------------------------

## 7. How the Web Application Will Run

We will use Streamlit to build a small multi-page application or a
single page with sections. A simple initial design can include:

### Page / Section A --- Home Dashboard

-   Project name and short description.
-   Dataset summary, if calculated from the dataset.
-   Number of crop classes in the dataset.
-   Basic charts showing crop-label distribution and feature summaries.

### Page / Section B --- Crop Prediction

A form with input controls for: - Nitrogen (N) - Phosphorus (P) -
Potassium (K) - Temperature - Humidity - Soil pH - Rainfall

On clicking **Recommend Crop**, the app will: 1. Validate the entered
values. 2. Create a feature row in the exact training-feature order. 3.
Load or reuse the saved scaler and KNN model. 4. Scale the input using
the saved scaler. 5. Predict the crop. 6. Display the result.

### Page / Section C --- Model Insights

-   Model evaluation metrics.
-   Confusion matrix.
-   Optional feature summaries.
-   Optional Decision Tree comparison, if implemented.

### Important interface note

The app should clearly state that the crop recommendation is based on
patterns learned from the dataset and should not be treated as a
guaranteed agronomic prescription.

------------------------------------------------------------------------

## 8. Proposed Project Structure

``` text
smart-crop-recommendation/
├── app.py
├── train_model.py
├── predict.py
├── requirements.txt
├── README.md
├── dataset/
│   └── crop_data.csv
├── models/
│   ├── knn_model.pkl
│   └── scaler.pkl
└── pages/
    ├── 1_Dashboard.py
    └── 2_Crop_Prediction.py
```

The structure may be simplified or adjusted during implementation. We
can start with only `app.py`, `train_model.py`, and the dataset, then
add modules and pages when needed.

------------------------------------------------------------------------

## 9. Libraries and Tools

  -----------------------------------------------------------------------
  Library / Tool                      Use
  ----------------------------------- -----------------------------------
  Python                              Main language

  Pandas                              Loading and manipulating the
                                      dataset

  NumPy                               Numeric operations

  Scikit-learn                        Train/test split, scaling, KNN,
                                      metrics, optional Decision Tree

  Streamlit                           Web interface

  Matplotlib                          Charts and confusion matrix
                                      visualization

  Joblib                              Saving and loading trained objects

  VS Code                             Development environment
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 10. Development Milestones

1.  **Dataset exploration:** Find, inspect, and understand the dataset.
2.  **Data preparation:** Clean the data and define feature columns and
    target.
3.  **KNN training:** Build the scaler and KNN pipeline; choose K using
    training cross-validation.
4.  **Evaluation:** Evaluate the selected model on the test set.
5.  **Save artifacts:** Save the fitted model and scaler.
6.  **Prediction function:** Build a reusable function that accepts
    seven values and returns a crop prediction.
7.  **Streamlit UI:** Create the form and result display.
8.  **Dashboard:** Add simple charts and metrics.
9.  **Testing:** Test realistic and edge-case inputs, and check the
    pipeline is consistent.
10. **Documentation:** Prepare README, screenshots, algorithm
    explanation, and presentation material.

------------------------------------------------------------------------

## 11. Scope and Limitations

-   The recommendation quality depends on the dataset's coverage,
    labels, and reliability.
-   The model does not directly account for local market prices, crop
    season, pest risks, seed availability, irrigation infrastructure, or
    all regional agronomic factors unless such information is
    represented in the dataset.
-   The model should not be presented as a guarantee or a substitute for
    qualified agricultural guidance.
-   The project is intentionally limited to basic classification
    algorithms and a simple web interface; no deep learning or external
    API is needed.

## 12. Summary of the Approach

The project will use KNN as its main classification algorithm.
Agricultural data will be cleaned, split into training and test sets,
and standardized. KNN will be trained and evaluated using standard
classification metrics. The fitted model and scaler will then be saved
and used by a Streamlit application. Users will enter seven agricultural
measurements and receive a crop recommendation, along with simple visual
analytics. A Decision Tree may be added later for comparison if time
permits.
