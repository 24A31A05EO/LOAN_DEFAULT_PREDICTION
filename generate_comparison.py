
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

print("Loading test data...")

X_train, X_test, y_train, y_test = joblib.load(
    "models/processed_data.pkl"
)

model_files = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Decision Tree": "models/decision_tree.pkl",
    "Random Forest": "models/random_forest.pkl",
    "XGBoost": "models/xgboost.pkl",
    "Neural Network": "models/neural_network.pkl",
    "SGD Modified Huber": "models/linear_svm_sgd.pkl"
}

Path("reports").mkdir(exist_ok=True)

results = []
roc_data = []
pr_data = []

print("\nEvaluating all models...")

for name, file_path in model_files.items():

    print("Evaluating:", name)

    model = joblib.load(file_path)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "PR-AUC": average_precision_score(y_test, probabilities)
    })

    roc_data.append((name, model))
    pr_data.append((name, model))

# Save comparison table
comparison = pd.DataFrame(results)

comparison.to_csv(
    "reports/final_model_comparison.csv",
    index=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(comparison.round(4).to_string(index=False))

# Metric comparison chart
metrics = [
    "Accuracy", "Precision", "Recall",
    "F1 Score", "ROC-AUC", "PR-AUC"
]

comparison_plot = comparison.set_index("Model")[metrics]

comparison_plot.plot(
    kind="bar",
    figsize=(13, 7)
)

plt.title("Machine Learning Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Model")
plt.xticks(rotation=20)
plt.legend(loc="best")
plt.tight_layout()
plt.savefig("reports/model_comparison.png", dpi=300)
plt.close()

# ROC curve
plt.figure(figsize=(9, 7))

for name, model in roc_data:
    RocCurveDisplay.from_estimator(
        model, X_test, y_test, name=name, ax=plt.gca()
    )

plt.title("ROC Curve Comparison")
plt.tight_layout()
plt.savefig("reports/roc_curve_comparison.png", dpi=300)
plt.close()

# Precision-Recall curve
plt.figure(figsize=(9, 7))

for name, model in pr_data:
    PrecisionRecallDisplay.from_estimator(
        model, X_test, y_test, name=name, ax=plt.gca()
    )

plt.title("Precision-Recall Curve Comparison")
plt.tight_layout()
plt.savefig("reports/precision_recall_comparison.png", dpi=300)
plt.close()

print("\nAll reports generated successfully!")
print("Check the reports folder:")
print("- final_model_comparison.csv")
print("- model_comparison.png")
print("- roc_curve_comparison.png")
print("- precision_recall_comparison.png")
