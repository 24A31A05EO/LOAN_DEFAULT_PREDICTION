
import json
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import pytest

from prediction_utils import prepare_input_data, predict_applicants


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
SAMPLE_FILE = BASE_DIR / "reports" / "sample_applicant_input.csv"


@pytest.fixture(scope="module")
def artifacts():
    model = joblib.load(MODEL_DIR / "final_xgboost.pkl")
    preprocessor = joblib.load(MODEL_DIR / "final_preprocessor.pkl")

    with open(MODEL_DIR / "decision_threshold.json") as file:
        threshold = json.load(file)["threshold"]

    return model, preprocessor, threshold


@pytest.fixture
def sample_data():
    return pd.read_csv(SAMPLE_FILE)


def test_valid_input(sample_data, artifacts):
    model, preprocessor, threshold = artifacts

    results = predict_applicants(
        sample_data, model, preprocessor, threshold
    )

    assert len(results) == len(sample_data)
    assert "Risk_Category" in results.columns


def test_multiple_applicants(sample_data, artifacts):
    model, preprocessor, threshold = artifacts

    data = pd.concat([sample_data, sample_data], ignore_index=True)

    results = predict_applicants(
        data, model, preprocessor, threshold
    )

    assert len(results) == 10


def test_missing_values_are_handled(sample_data, artifacts):
    model, preprocessor, threshold = artifacts

    data = sample_data.copy()
    data.loc[0, data.columns[0]] = None

    results = predict_applicants(
        data, model, preprocessor, threshold
    )

    assert len(results) == len(data)


def test_extra_columns_are_ignored(sample_data, artifacts):
    model, preprocessor, threshold = artifacts

    data = sample_data.copy()
    data["EXTRA_TEST_COLUMN"] = 123

    results = predict_applicants(
        data, model, preprocessor, threshold
    )

    assert len(results) == len(sample_data)


def test_missing_required_column_is_rejected(sample_data, artifacts):
    _, preprocessor, _ = artifacts

    data = sample_data.drop(
        columns=[sample_data.columns[0]]
    )

    with pytest.raises(ValueError, match="Missing"):
        prepare_input_data(data, preprocessor)


def test_negative_income_is_rejected(sample_data, artifacts):
    _, preprocessor, _ = artifacts

    data = sample_data.copy()
    data.loc[0, "AMT_INCOME_TOTAL"] = -1000

    with pytest.raises(ValueError, match="negative"):
        prepare_input_data(data, preprocessor)


def test_zero_income_is_allowed(sample_data, artifacts):
    _, preprocessor, _ = artifacts

    data = sample_data.copy()
    data.loc[0, "AMT_INCOME_TOTAL"] = 0

    prepared = prepare_input_data(data, preprocessor)

    assert prepared.loc[0, "AMT_INCOME_TOTAL"] == 0


def test_empty_input_is_rejected(sample_data, artifacts):
    _, preprocessor, _ = artifacts

    data = sample_data.iloc[0:0]

    with pytest.raises(ValueError, match="no applicants"):
        prepare_input_data(data, preprocessor)


def test_duplicate_columns_are_rejected(sample_data, artifacts):
    _, preprocessor, _ = artifacts

    data = sample_data.copy()
    data.columns = list(data.columns[:-1]) + [data.columns[0]]

    with pytest.raises(ValueError, match="Duplicate"):
        prepare_input_data(data, preprocessor)


def test_invalid_threshold_is_rejected(sample_data, artifacts):
    model, preprocessor, _ = artifacts

    with pytest.raises(ValueError, match="threshold"):
        predict_applicants(
            sample_data, model, preprocessor, 1.5
        )


def test_prediction_probabilities_are_valid(sample_data, artifacts):
    model, preprocessor, threshold = artifacts

    results = predict_applicants(
        sample_data, model, preprocessor, threshold
    )

    probabilities = results["Default_Risk_Probability"]

    assert probabilities.between(0, 100).all()


def test_risk_categories_are_valid(sample_data, artifacts):
    model, preprocessor, threshold = artifacts

    results = predict_applicants(
        sample_data, model, preprocessor, threshold
    )

    assert set(results["Risk_Category"]).issubset(
        {"High Risk", "Low Risk"}
    )

def test_invalid_text_in_income_is_rejected(sample_data, artifacts):
    _, preprocessor, _ = artifacts

    data = sample_data.copy()
    data["AMT_INCOME_TOTAL"] = data["AMT_INCOME_TOTAL"].astype(object)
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
    sample_data, artifacts
):
    _, preprocessor, threshold = artifacts

    class InvalidModel:
        def predict_proba(self, data):
            return np.tile([0.5, float("inf")], (data.shape[0], 1))

    with pytest.raises(ValueError, match="invalid prediction scores"):
        predict_applicants(
            sample_data,
            InvalidModel(),
            preprocessor,
            threshold
        )

