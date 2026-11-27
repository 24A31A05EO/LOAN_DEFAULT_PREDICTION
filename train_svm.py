
import time
import joblib

from sklearn.linear_model import SGDClassifier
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

model = SGDClassifier(
    loss="modified_huber",
    class_weight="balanced",
    alpha=0.0001,
    max_iter=1000,
    tol=0.001,
    random_state=42,
    n_jobs=-1
)

print("\nTraining linear SVM-style classifier...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("\n========== LINEAR SVM (SGD) RESULTS ==========")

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

joblib.dump(model, "models/linear_svm_sgd.pkl")

print("\nLinear SVM-style model saved successfully!")
