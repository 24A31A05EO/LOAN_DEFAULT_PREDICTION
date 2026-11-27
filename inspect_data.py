
import pandas as pd
from pathlib import Path

file_path = Path("dataset/application_train.csv")

if not file_path.exists():
    raise FileNotFoundError(
        "application_train.csv not found inside dataset folder!"
    )

print("Loading dataset...")

df = pd.read_csv(file_path, low_memory=False)

print("\n========== DATASET OVERVIEW ==========")

print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATA TYPES ==========")
print(df.dtypes.value_counts())

print("\n========== MISSING VALUES ==========")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

print(missing)

print("\n========== DUPLICATE RECORDS ==========")
print("Duplicates:", df.duplicated().sum())

print("\n========== TARGET DISTRIBUTION ==========")
print(df["TARGET"].value_counts())

print("\n========== TARGET PERCENTAGES ==========")
print(df["TARGET"].value_counts(normalize=True) * 100)

print("\nDataset exploration completed!")
