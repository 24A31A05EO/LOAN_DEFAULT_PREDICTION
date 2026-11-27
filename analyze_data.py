
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv(
    "dataset/application_train.csv",
    low_memory=False
)

print("\n========== MISSING VALUE ANALYSIS ==========")

missing = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": df.isnull().mean() * 100
})

missing = missing[missing["Missing_Count"] > 0]
missing = missing.sort_values(
    by="Missing_Percentage",
    ascending=False
)

print("\nTop 20 columns with missing values:")
print(missing.head(20).round(2))

print("\n========== FEATURE TYPES ==========")

categorical = df.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical = df.select_dtypes(
    include=["number"]
).columns.tolist()

print("Categorical columns:", len(categorical))
print("Numerical columns:", len(numerical))

print("\nCategorical feature names:")
print(categorical)

print("\n========== HIGH MISSING VALUE COLUMNS ==========")

high_missing = missing[
    missing["Missing_Percentage"] > 50
]

print(high_missing)

print("\n========== TARGET DISTRIBUTION ==========")

print(df["TARGET"].value_counts())

print("\n========== GENERATING GRAPHS ==========")

Path("reports").mkdir(exist_ok=True)

df["TARGET"].value_counts().sort_index().plot(
    kind="bar",
    title="Loan Default Class Distribution",
    xlabel="Target (0 = No payment difficulties, 1 = Payment difficulties)",
    ylabel="Number of applicants"
)

plt.tight_layout()
plt.savefig("reports/target_distribution.png")
plt.close()

missing.head(20)["Missing_Percentage"].sort_values().plot(
    kind="barh",
    title="Top 20 Features with Missing Values",
    xlabel="Missing values (%)"
)

plt.tight_layout()
plt.savefig("reports/missing_values.png")
plt.close()

missing.to_csv("reports/missing_value_report.csv")

print("\nAnalysis completed!")
print("Graphs saved in reports folder.")
print("Missing value report saved.")
