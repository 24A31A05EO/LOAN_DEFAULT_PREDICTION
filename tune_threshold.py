
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from xgboost import XGBClassifier

print("Loading original dataset...")

df = pd.read_csv(
    "dataset/application_train.csv",
    low_memory=False
)

X = df.drop(columns=["TARGET", "SK_ID_CURR"])
y = df["TARGET"]

# Split 85% development and 15% final testing
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42,
    stratify=y
)

# Split development into 70% training and 15% validation
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.15 / 0.85,
    random_state=42,
    stratify=y_dev
)

print("\nDataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# Identify feature types using training data
numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# Preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="median",
        add_indicator=True
    )),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=100
    ))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
], sparse_threshold=1.0)

print("\nFitting preprocessing on training data...")

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# Calculate class imbalance using training data only
scale_pos_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

print("\nTraining final XGBoost candidate...")

model = XGBClassifier(
    n_estimators=250,
    max_depth=5,
    learning_rate=0.05,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    n_jobs=-1,
    random_state=42
)

model.fit(X_train_processed, y_train)

# Select threshold using validation data only
val_probabilities = model.predict_proba(
    X_val_processed
)[:, 1]

thresholds = np.arange(0.05, 0.96, 0.01)

threshold_results = []

for threshold in thresholds:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_val, val_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, val_predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, val_predictions, zero_division=0
        ),
        "F2": fbeta_score(
            y_val, val_predictions, beta=2,
            zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

best_row = threshold_df.loc[
    threshold_df["F2"].idxmax()
]

best_threshold = float(best_row["Threshold"])

print("\n========== VALIDATION THRESHOLD RESULTS ==========")
print(threshold_df.loc[
    threshold_df["F2"].nlargest(5).index
].sort_values("Threshold").round(4).to_string(index=False))

print("\nSelected threshold:", round(best_threshold, 2))
print("Validation precision:", round(best_row["Precision"], 4))
print("Validation recall:", round(best_row["Recall"], 4))
print("Validation F1:", round(best_row["F1"], 4))
print("Validation F2:", round(best_row["F2"], 4))

# Evaluate only once on the untouched test set
test_probabilities = model.predict_proba(
    X_test_processed
)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\n========== FINAL TEST RESULTS ==========")

print("Accuracy:", round(
    accuracy_score(y_test, test_predictions), 4
))

print("Precision:", round(
    precision_score(y_test, test_predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, test_predictions, zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(y_test, test_predictions, zero_division=0), 4
))

print("F2 Score:", round(
    fbeta_score(
        y_test, test_predictions, beta=2,
        zero_division=0
    ), 4
))

print("ROC-AUC:", round(
    roc_auc_score(y_test, test_probabilities), 4
))

print("PR-AUC:", round(
    average_precision_score(y_test, test_probabilities), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

# Save final artifacts
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

joblib.dump(model, "models/final_xgboost.pkl")
joblib.dump(preprocessor, "models/final_preprocessor.pkl")

with open("models/decision_threshold.json", "w") as file:
    json.dump({"threshold": best_threshold}, file, indent=4)

threshold_df.to_csv(
    "reports/threshold_comparison.csv",
    index=False
)

print("\nFinal model, preprocessor and threshold saved!")
