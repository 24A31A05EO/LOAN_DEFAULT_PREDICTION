
import time
import joblib

from sklearn.neural_network import MLPClassifier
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

model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    alpha=0.001,
    batch_size=2048,
    learning_rate_init=0.001,
    max_iter=30,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=5,
    random_state=42,
    verbose=True
)

print("\nTraining Neural Network...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("\nMaking predictions...")

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("\n========== NEURAL NETWORK RESULTS ==========")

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

print("Iterations:", model.n_iter_)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

joblib.dump(model, "models/neural_network.pkl")

print("\nNeural Network model saved successfully!")
