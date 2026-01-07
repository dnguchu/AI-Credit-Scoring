# Zenith — Data Flow & Verification

This document describes the end-to-end path of data in the Zenith prototype: how synthetic data is generated, how the ML model is trained and persisted, how SHAP-based explainability is produced, how the API serves results, and how the frontend consumes them. It also contains quick verification commands and common troubleshooting steps.

## Overview

- Purpose: Local prototype for credit scoring with explainability.
- Storage: CSV files in the `backend/` folder for simplicity: `beneficiaries.csv`, `users.csv`, `score_history.csv`.
- Model persistence: joblib files saved at the repo root (or working directory): `zenith_model.joblib`, `zenith_scaler.joblib`, `feature_columns.joblib`.

## File map (where to look)

- Data generator: [backend/data_generator.py](backend/data_generator.py#L1-L200)
- Model implementation: [backend/model.py](backend/model.py#L1-L400)
- Explainer (SHAP): [backend/explainer.py](backend/explainer.py#L1-L400)
- API server: [backend/main.py](backend/main.py#L1-L400)
- Schemas: [backend/schemas.py](backend/schemas.py#L1-L200)
- Dashboard: [frontend/app.py](frontend/app.py#L1-L400)

## 1) Data generation

- Script: `backend/data_generator.py` generates realistic, labeled rows with a `creditworthy` target.
- Output: `beneficiaries.csv` with columns: loan_repayment_status, loan_tenure_months, electricity_bill_paid_on_time, mobile_recharge_frequency, is_high_need, age, monthly_income, employment_type, creditworthy, id.
- Typical usage to create initial data:

```bash
python backend/data_generator.py
```

## 2) Model training & persistence

- Entry points:
  - `backend/model.py` implements `ZenithScoreModel` and helper functions `train_initial_model()` and `update_model()`.
  - On app startup, `backend/main.py` triggers training via `train_initial_model()` if joblib files are missing.
- Artifacts created:
  - `zenith_model.joblib` — trained SGDClassifier
  - `zenith_scaler.joblib` — StandardScaler used for features
  - `feature_columns.joblib` — list of model feature column names
- Notes:
  - The model expects the feature columns to match those in `feature_columns.joblib` when making predictions or when the explainer computes SHAP values.
  - `ZenithScoreModel` uses `SGDClassifier` and supports online updates via `partial_fit` in `update_model()`.

## 3) Explainability (SHAP)

- Implementation: `backend/explainer.py` creates a `shap.LinearExplainer` using scaled background data taken from the training CSV (first ~50 rows).
- Typical flow:
  1. Load model + scaler + feature columns (via `ZenithScoreModel.load_model()`).
  2. Read background rows from `beneficiaries.csv`, scale with the saved scaler.
  3. Initialize `shap.LinearExplainer(model, background_data)`.
  4. Compute `shap_values` for an input and produce a natural-language explanation and a dictionary of `feature_impacts`.
- Common failures:
  - Model files not found or feature_columns mismatch → explainer cannot initialize.
  - Working directory not as expected: file paths are relative; run the server from repo root or ensure paths match.

## 4) API serving (FastAPI)

- Startup (lifespan): `backend/main.py` does:
  - Ensure CSV files exist (creates empty CSVs with headers if missing).
  - Bootstrap training data if CSV is nearly empty.
  - Create and train the model if joblib files are missing.
- Key endpoints:
  - `GET /beneficiaries/` — list recent beneficiaries (returns array of rows from `beneficiaries.csv`).
  - `GET /beneficiaries/{id}` — return a single beneficiary (ID compared as string).
  - `POST /beneficiaries/` — append a beneficiary to CSV.
  - `POST /beneficiaries/{id}/score` — loads beneficiary, forms model input, calls `ZenithScoreModel.predict_score()`, `ZenithExplainer.generate_explanation()`, saves to `score_history.csv`, and returns `ScoreResponse`.
  - `POST /predict` — stateless prediction endpoint used by the dashboard simulator.

## 5) Frontend flow (Streamlit)

- Location: `frontend/app.py`.
- On start, it checks `GET /health` to ensure backend is up.
- Sidebar fetches `/beneficiaries/` to populate dropdown (it expects `id` to exist and be non-empty).
- On selection, `POST /beneficiaries/{id}/score` is called to get `score`, `risk_need_category`, `explanation`, `recommendations`, and `feature_impacts`.
- The simulator merges adjusted features and calls `POST /predict` to see projected score and explanation.

## Verification & quick debug steps

1. Generate data (if none):

```bash
python backend/data_generator.py
```

2. Start API (from repo root):

```bash
uvicorn backend.main:app --reload --port 8000
```

3. Confirm beneficiaries list:

```bash
curl -s http://localhost:8000/beneficiaries/ | jq '. | length, .[0]'
```

4. Pick an `id` from the list and call score endpoint manually:

```bash
ID=<paste-id-here>
curl -s -X POST http://localhost:8000/beneficiaries/${ID}/score -H 'Content-Type: application/json' -d '{"beneficiary_id":"'$ID'","triggered_by":"manual"}' | jq
```

5. Stateless prediction test:

```bash
curl -s -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"loan_repayment_status":1,"loan_tenure_months":12,"electricity_bill_paid_on_time":1,"mobile_recharge_frequency":3,"is_high_need":0,"age":30,"monthly_income":15000,"employment_type":2}' | jq
```

6. Test model & explainer directly in Python:

```python
from backend.model import ZenithScoreModel
from backend.explainer import ZenithExplainer

m = ZenithScoreModel()
assert m.load_model(), "Model not found — train or check paths"
e = ZenithExplainer()
e.initialize_explainer()
sample = {"loan_repayment_status":1,"loan_tenure_months":12,"electricity_bill_paid_on_time":1,"mobile_recharge_frequency":3,"is_high_need":0,"age":30,"monthly_income":15000,"employment_type":2}
print(m.predict_score(sample))
print(e.generate_explanation(sample))
```

Run it from the repo root (so relative paths resolve):

```bash
python -c '...paste above snippet...'
```

## Common issues & fixes

- Explainer returns "Unable to generate explanation":
  - Confirm model artifacts exist (`zenith_model.joblib`, `zenith_scaler.joblib`, `feature_columns.joblib`).
  - Ensure `feature_columns` matches CSV columns used for SHAP background. If you retrained with different columns, regenerate the joblib `feature_columns`.
  - Run the direct Python test above to see explicit errors.

- Frontend shows "beneficiary not found":
  - ID type mismatch (integers vs strings). `backend/main.py` now normalizes `id` to strings when reading CSVs.
  - Ensure `beneficiaries.csv` has non-empty `id` column values.

- SHAP errors like shape mismatch:
  - Ensure the explainer uses the same scaler and feature ordering as the model. `feature_columns.joblib` is the source of truth.

## Next steps (recommendations)

- Add explicit tests (unit/integration) for endpoints `/predict` and `/beneficiaries/{id}/score`.
- Add a small script to validate artifact existence and feature alignment on startup.
- Consider moving CSV storage to SQLite or a lightweight DB before concurrent use.

---

Document created automatically. If you'd like, I can:
- Add the artifact-check script and call it in `backend/main.py` on startup.
- Create unit tests for the scoring and explainer endpoints.
