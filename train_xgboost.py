
import time
import joblib

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

print("Loading processed data...")

X_train, X_test, y_train, y_test = joblib.load(
    "models/processed_data.pkl"
)

# Calculate class imbalance ratio
negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

scale_pos_weight = negative / positive

print("Scale positive weight:", round(scale_pos_weight, 2))

# Create XGBoost model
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

print("\nTraining XGBoost...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("\nMaking predictions...")

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("\n========== XGBOOST RESULTS ==========")

print("Accuracy:", round(
    accuracy_score(y_test, predictions), 4
))

print("Precision:", round(
    precision_score(y_test, predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, predictions, zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(y_test, predictions, zero_division=0), 4
))

print("ROC-AUC:", round(
    roc_auc_score(y_test, probabilities), 4
))

print("PR-AUC:", round(
    average_precision_score(y_test, probabilities), 4
))

print("Training Time:", round(training_time, 2), "seconds")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

joblib.dump(model, "models/xgboost.pkl")

print("\nXGBoost model saved successfully!")
