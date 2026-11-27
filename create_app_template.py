
import pandas as pd

df = pd.read_csv("dataset/application_train.csv", nrows=5)

template = df.drop(columns=["TARGET", "SK_ID_CURR"])

template.to_csv("reports/sample_applicant_input.csv", index=False)

print("Sample applicant input template created!")
print("Number of input features:", len(template.columns))
print("File: reports/sample_applicant_input.csv")

