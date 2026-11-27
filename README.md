# Loan Default Risk Prediction Using Machine Learning

🚀 **Live Application:** [Click here to try the Loan Default Risk Prediction App](https://loandefaultprediction-8gwmwqs5h5yz2z97n59eqy.streamlit.app/)

An interactive machine learning application that estimates loan repayment difficulty risk using applicant information.

## Project Overview

This project uses the Home Credit Default Risk dataset to identify applicants who may experience difficulties making loan repayments.

- TARGET = 1: Applicant experienced payment difficulties.
- TARGET = 0: Applicant did not experience the recorded payment difficulties.

## Features

- Individual applicant risk assessment
- Batch predictions using CSV uploads
- Risk probability and risk category
- Interactive Streamlit dashboard
- Model comparison and evaluation graphs
- Downloadable prediction results
- Input validation and preprocessing

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

## Final Model: XGBoost

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 71.02% |
| Precision | 17.14% |
| Recall | 67.53% |
| F1-score | 27.34% |
| F2-score | 42.53% |
| ROC-AUC | 76.03% |
| PR-AUC | 24.73% |

The decision threshold was selected using validation data. Final metrics were evaluated on a separate test set.

**Note:** The model has relatively low precision and may produce false-positive risk classifications. This is an educational prototype, not a tool for making real lending decisions.

## Exploratory Data Analysis

### Target Distribution

![Target Distribution](reports/target_distribution.png)

### Missing Value Analysis

![Missing Value Analysis](reports/missing_values.png)

## Model Evaluation

### Model Comparison

![Model Comparison](reports/model_comparison.png)

### ROC Curve

![ROC Curve](reports/roc_curve_comparison.png)

### Precision-Recall Curve

![Precision Recall Curve](reports/precision_recall_comparison.png)

## Analysis Reports

- [Final Model Comparison](reports/final_model_comparison.csv)
- [Model Comparison](reports/model_comparison.csv)
- [Missing Value Report](reports/missing_value_report.csv)
- [Threshold Comparison](reports/threshold_comparison.csv)

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

## Deployment

This project is designed for deployment using [Streamlit Community Cloud](https://share.streamlit.io/).

GitHub Repository: https://github.com/24A31A05EO/LOAN_DEFAULT_PREDICTION

## Dataset

[Home Credit Default Risk - Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk)

The original dataset is excluded from this repository because of its large size.

## Disclaimer

This project was developed for educational and academic purposes. Predictions are estimates and should not be treated as financial advice or definitive lending decisions.

