import os
from pathlib import Path

import pandas as pd

from backend import data_generator
from backend.model import ZenithScoreModel
from backend.explainer import ZenithExplainer


def test_train_model_and_predict(tmp_path):
    # 1. Generate synthetic data and save to a temp CSV
    df = data_generator.generate_beneficiary_data(200)
    csv_path = tmp_path / "beneficiaries_test.csv"
    df.to_csv(csv_path, index=False)

    # 2. Prepare model instance that writes artifacts to tmp_path
    model = ZenithScoreModel()
    model.model_path = str(tmp_path / "zenith_model.joblib")
    model.scaler_path = str(tmp_path / "zenith_scaler.joblib")
    model.columns_path = str(tmp_path / "feature_columns.joblib")

    # 3. Train model from dataframe (keeps artifact paths local)
    results = model.train_initial_model_from_dataframe(df)
    assert "accuracy" in results
    assert Path(model.model_path).exists()
    assert Path(model.scaler_path).exists()
    assert Path(model.columns_path).exists()

    # 4. Perform a prediction with a realistic sample
    sample = {
        "loan_repayment_status": 1,
        "loan_tenure_months": 12,
        "electricity_bill_paid_on_time": 1,
        "mobile_recharge_frequency": 3,
        "is_high_need": 0,
        "age": 30,
        "monthly_income": 15000,
        "employment_type": 2,
    }

    score = model.predict_score(sample)
    assert isinstance(score, int)
    assert 300 <= score <= 900


def test_explainer_generates_explanation(tmp_path):
    # 1. Generate data and train model as above
    df = data_generator.generate_beneficiary_data(150)
    csv_path = tmp_path / "beneficiaries_test.csv"
    df.to_csv(csv_path, index=False)

    model = ZenithScoreModel()
    model.model_path = str(tmp_path / "zenith_model.joblib")
    model.scaler_path = str(tmp_path / "zenith_scaler.joblib")
    model.columns_path = str(tmp_path / "feature_columns.joblib")

    model.train_initial_model_from_dataframe(df)

    # 2. Initialize explainer using the temporary CSV background data
    explainer = ZenithExplainer()
    # ensure explainer uses the same singleton model instance (paths already set)
    ok = explainer.initialize_explainer(data_path=str(csv_path))
    assert ok is True

    sample = {
        "loan_repayment_status": 1,
        "loan_tenure_months": 12,
        "electricity_bill_paid_on_time": 1,
        "mobile_recharge_frequency": 3,
        "is_high_need": 0,
        "age": 30,
        "monthly_income": 15000,
        "employment_type": 2,
    }

    explanation = explainer.generate_explanation(sample)
    assert isinstance(explanation, str)
    assert len(explanation) > 0
    assert "Unable to generate explanation" not in explanation
