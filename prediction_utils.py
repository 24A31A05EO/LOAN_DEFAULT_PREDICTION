
import numpy as np
import pandas as pd


# Monetary fields that should not contain negative values
NON_NEGATIVE_COLUMNS = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE"
]


def prepare_input_data(input_df, preprocessor):
    """
    Validate applicant data and arrange features
    in the exact order expected by the preprocessor.
    """

    if not isinstance(input_df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    if input_df.empty:
        raise ValueError("The uploaded CSV contains no applicants.")

    if input_df.columns.duplicated().any():
        raise ValueError("Duplicate column names were found.")

    # Remove optional identifier and target columns
    input_df = input_df.drop(
        columns=["TARGET", "SK_ID_CURR"],
        errors="ignore"
    ).copy()

    required_columns = list(preprocessor.feature_names_in_)

    missing_columns = [
        col for col in required_columns
        if col not in input_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing {len(missing_columns)} required columns: "
            + ", ".join(missing_columns)
        )

    # Ignore extra columns and preserve training feature order
    input_df = input_df[required_columns].copy()

    # Validate monetary columns
    for col in NON_NEGATIVE_COLUMNS:
        if col in input_df.columns:
            values = pd.to_numeric(input_df[col], errors="coerce")

            invalid_text = input_df[col].notna() & values.isna()

            if invalid_text.any():
                raise ValueError(
                    f"Column '{col}' contains non-numeric values."
                )

            if not np.isfinite(values.dropna()).all():
                raise ValueError(
                    f"Column '{col}' contains infinite values."
                )

            if (values.dropna() < 0).any():
                raise ValueError(
                    f"Column '{col}' cannot contain negative values."
                )

            input_df[col] = values

    return input_df


def predict_applicants(input_df, model, preprocessor, threshold):
    """
    Preprocess applicant data and generate risk predictions.
    """

    if not 0 < threshold < 1:
        raise ValueError("Decision threshold must be between 0 and 1.")

    clean_df = prepare_input_data(input_df, preprocessor)

    processed_data = preprocessor.transform(clean_df)

    probabilities = model.predict_proba(processed_data)[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError("The model generated invalid prediction scores.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Prediction scores must be between 0 and 1.")

    predictions = (probabilities >= threshold).astype(int)

    results = pd.DataFrame({
        "Applicant_Number": range(1, len(clean_df) + 1),
        "Default_Risk_Probability": (probabilities * 100).round(2),
        "Predicted_Class": predictions,
        "Risk_Category": [
            "High Risk" if value == 1 else "Low Risk"
            for value in predictions
        ]
    })

    return results
def test_invalid_text_in_income_is_rejected(sample_data, artifacts):
    _, preprocessor, _ = artifacts

    data = sample_data.copy()
    data.loc[0, "AMT_INCOME_TOTAL"] = "invalid"

    with pytest.raises(ValueError, match="non-numeric"):
        prepare_input_data(data, preprocessor)


def test_infinite_income_is_rejected(sample_data, artifacts):
    _, preprocessor, _ = artifacts

    data = sample_data.copy()
    data.loc[0, "AMT_INCOME_TOTAL"] = float("inf")

    with pytest.raises(ValueError, match="infinite"):
        prepare_input_data(data, preprocessor)


def test_negative_credit_is_rejected(sample_data, artifacts):
    _, preprocessor, _ = artifacts

    data = sample_data.copy()
    data.loc[0, "AMT_CREDIT"] = -5000

    with pytest.raises(ValueError, match="negative"):
        prepare_input_data(data, preprocessor)


def test_infinite_prediction_probabilities_are_rejected(
    sample_data, artifacts, monkeypatch
):
    model, preprocessor, threshold = artifacts

    class InvalidModel:
        def predict_proba(self, data):
            return np.array([[0.5, float("inf")]] * len(data))

    with pytest.raises(ValueError, match="invalid prediction scores"):
        predict_applicants(
            sample_data,
            InvalidModel(),
            preprocessor,
            threshold
        )