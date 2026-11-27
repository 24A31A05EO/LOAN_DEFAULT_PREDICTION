
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

print("Loading dataset...")

df = pd.read_csv(
    "dataset/application_train.csv",
    low_memory=False
)

X = df.drop(columns=["TARGET", "SK_ID_CURR"])
y = df["TARGET"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

preprocessor = joblib.load("models/preprocessor.pkl")

print("Transforming training data...")
X_train_processed = preprocessor.transform(X_train)

print("Transforming testing data...")
X_test_processed = preprocessor.transform(X_test)

joblib.dump(
    (X_train_processed, X_test_processed, y_train, y_test),
    "models/processed_data.pkl"
)

print("\nProcessed data saved successfully!")
print("Training shape:", X_train_processed.shape)
print("Testing shape:", X_test_processed.shape)
