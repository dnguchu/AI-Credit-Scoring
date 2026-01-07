"""
Zenith Credit Scoring API - Local Standalone Version
Runs entirely locally using CSV files for storage. No external database required.
"""

import logging
import os
import pandas as pd
import numpy as np
import json
import uuid
from contextlib import asynccontextmanager
from typing import List, Optional, Dict
from datetime import datetime

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware

# --- Import only your core logic modules ---
# (We removed database.py)
from model import ZenithScoreModel, train_initial_model
from explainer import ZenithExplainer
from schemas import (
    BeneficiaryCreate, BeneficiaryResponse, 
    ScoreRequest, ScoreResponse, PredictionRequest,
    UserCreate, UserResponse 
)

# ============================================================================
# CONFIGURATION & FILE PATHS
# Use absolute paths relative to this backend package so the app works
# no matter the current working directory when executed.
# ============================================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("zenith_api")

BASE_DIR = os.path.dirname(__file__)
BENEFICIARIES_FILE = os.path.join(BASE_DIR, "beneficiaries.csv")
SCORE_HISTORY_FILE = os.path.join(BASE_DIR, "score_history.csv")
USERS_FILE = os.path.join(BASE_DIR, "users.csv")

# ============================================================================
# LOCAL DATA HELPERS (Replaces database.py)
# ============================================================================

def init_csv_files():
    """Create CSV files with headers if they don't exist."""
    # 1. Beneficiaries
    if not os.path.exists(BENEFICIARIES_FILE):
        df = pd.DataFrame(columns=[
            'id', 'user_id', 'beneficiary_code', 'loan_repayment_status', 
            'loan_tenure_months', 'electricity_bill_paid_on_time', 
            'mobile_recharge_frequency', 'is_high_need', 'age', 
            'monthly_income', 'employment_type', 'created_at'
        ])
        df.to_csv(BENEFICIARIES_FILE, index=False)
        logger.info(f"Created {BENEFICIARIES_FILE}")

    # 2. Score History
    if not os.path.exists(SCORE_HISTORY_FILE):
        df = pd.DataFrame(columns=[
            'id', 'beneficiary_id', 'credit_score', 'risk_category', 
            'explanation', 'calculated_at'
        ])
        df.to_csv(SCORE_HISTORY_FILE, index=False)
        logger.info(f"Created {SCORE_HISTORY_FILE}")

    # 3. Users (Simple local storage)
    if not os.path.exists(USERS_FILE):
        df = pd.DataFrame(columns=['id', 'email', 'first_name', 'last_name', 'role'])
        df.to_csv(USERS_FILE, index=False)

def read_beneficiaries_df() -> pd.DataFrame:
    """
    Read beneficiaries CSV and ensure the `id` column is a string.
    This makes lookups robust when IDs are integers in CSV but strings
    (e.g. UUIDs) are passed from the frontend.
    """
    if not os.path.exists(BENEFICIARIES_FILE):
        return pd.DataFrame()

    df = pd.read_csv(BENEFICIARIES_FILE)
    if 'id' in df.columns:
        # Convert id column to string for reliable comparisons
        df['id'] = df['id'].astype(str)
    return df

def bootstrap_model_data():
    """Ensure we have dummy data for the AI model to train on if file is empty."""
    if os.path.exists(BENEFICIARIES_FILE):
        df = pd.read_csv(BENEFICIARIES_FILE)
        if len(df) < 10:  # If file is nearly empty, generate training data
            logger.info("Generating initial training data...")
            # Generate 50 rows of dummy data matching your schema
            new_data = []
            for i in range(50):
                new_data.append({
                    'id': str(uuid.uuid4()),
                    'user_id': f"user_{i}",
                    'loan_repayment_status': np.random.choice([0, 1], p=[0.3, 0.7]),
                    'loan_tenure_months': np.random.randint(6, 24),
                    'electricity_bill_paid_on_time': np.random.choice([0, 1]),
                    'mobile_recharge_frequency': np.random.randint(1, 5),
                    'is_high_need': np.random.choice([0, 1]),
                    'age': np.random.randint(20, 60),
                    'monthly_income': np.random.choice([10000, 20000, 50000]),
                    'employment_type': np.random.choice([0, 1, 2]),
                    'creditworthy': np.random.choice([0, 1]), # Target column for training
                    'created_at': datetime.now().isoformat()
                })
            
            df_new = pd.DataFrame(new_data)
            # Merge or overwrite
            if not df.empty:
                df_new = pd.concat([df, df_new])
            df_new.to_csv(BENEFICIARIES_FILE, index=False)
            logger.info("Bootstrap data generated.")

# ============================================================================
# LIFESPAN & APP SETUP
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Starting Zenith API (Local Mode)...")
    
    # 1. Initialize CSVs
    init_csv_files()
    bootstrap_model_data()
    
    # 2. Check/Train Model
    model = ZenithScoreModel()
    if not model.load_model():
        logger.warning("Model not found. Training on local CSV data...")
        try:
            train_initial_model(BENEFICIARIES_FILE)
            logger.info("✅ Initial model trained.")
        except Exception as e:
            logger.error(f"Failed to train model: {e}")
            
    yield
    logger.info("🛑 Shutting down...")

app = FastAPI(
    title="Zenith Credit Scoring (Local)",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# DEPENDENCIES
# ============================================================================

def get_model():
    model = ZenithScoreModel()
    model.load_model()
    return model

def get_explainer():
    explainer = ZenithExplainer()
    explainer.initialize_explainer(BENEFICIARIES_FILE)
    return explainer

# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/")
def read_root():
    return {"status": "Running Locally", "storage": "CSV"}

@app.get("/health")
def health_check():
    """Health check endpoint for frontend connectivity."""
    return {"status": "healthy"}

# --- USER ENDPOINTS ---

@app.post("/users/", response_model=UserResponse)
async def create_user(user: UserCreate):
    df = pd.read_csv(USERS_FILE)
    
    if str(user.email) in df['email'].values.astype(str):
        raise HTTPException(status_code=400, detail="Email already exists")
    
    new_id = str(uuid.uuid4())
    new_user = {
        'id': new_id,
        'email': user.email,
        'first_name': user.first_name,
        'last_name': user.last_name,
        'role': 'beneficiary',
        'clerk_user_id': user.clerk_user_id,
        'created_at': datetime.now().isoformat(),
        'is_active': True
    }
    
    # Append to CSV
    new_df = pd.DataFrame([new_user])
    new_df.to_csv(USERS_FILE, mode='a', header=False, index=False)
    
    return new_user

# --- BENEFICIARY ENDPOINTS ---

@app.post("/beneficiaries/", response_model=Dict)
async def create_beneficiary(beneficiary: BeneficiaryCreate):
    # 1. Read existing data
    df = read_beneficiaries_df()
    
    # 2. Prepare new record
    new_id = str(uuid.uuid4())
    data = beneficiary.model_dump()
    data['id'] = new_id
    data['created_at'] = datetime.now().isoformat()
    # Ensure all required columns exist (simple mapping)
    row = {
        'id': new_id,
        'user_id': str(beneficiary.user_id),
        'beneficiary_code': data.get('beneficiary_code'),
        'loan_repayment_status': data.get('loan_repayment_status'),
        'loan_tenure_months': data.get('loan_tenure_months'),
        'electricity_bill_paid_on_time': data.get('electricity_bill_paid_on_time'),
        'mobile_recharge_frequency': data.get('mobile_recharge_frequency'),
        'is_high_need': 1 if data.get('is_high_need') else 0,
        'age': 30, # Default if not provided
        'monthly_income': data.get('monthly_income'),
        'employment_type': data.get('employment_type'),
        'created_at': datetime.now().isoformat()
    }

    # 3. Append and Save
    new_row_df = pd.DataFrame([row])
    # Handle empty CSV case
    if df.empty:
        new_row_df.to_csv(BENEFICIARIES_FILE, index=False)
    else:
        new_row_df.to_csv(BENEFICIARIES_FILE, mode='a', header=False, index=False)
    
    return {"id": new_id, "message": "Saved to local CSV"}

@app.get("/beneficiaries/{beneficiary_id}", response_model=Dict)
async def get_beneficiary(beneficiary_id: str):
    df = read_beneficiaries_df()
    # Filter by ID (compare string forms)
    record = df[df['id'] == str(beneficiary_id)]
    
    if record.empty:
        raise HTTPException(status_code=404, detail="Beneficiary not found")
    
    # Convert to dict and handle NaN
    data = record.iloc[0].replace({np.nan: None}).to_dict()
    return data

@app.get("/beneficiaries/")
async def list_beneficiaries():
    df = read_beneficiaries_df()
    if df.empty:
        return []
    # Return last 20 records
    return df.tail(20).replace({np.nan: None}).to_dict(orient='records')

# --- SCORING ENDPOINTS ---

@app.post("/beneficiaries/{beneficiary_id}/score", response_model=ScoreResponse)
async def calculate_score(
    beneficiary_id: str,
    trigger: ScoreRequest,
    model: ZenithScoreModel = Depends(get_model),
    explainer: ZenithExplainer = Depends(get_explainer)
):
    # 1. Fetch Data from CSV
    df = read_beneficiaries_df()
    record = df[df['id'] == str(beneficiary_id)]
    
    if record.empty:
        raise HTTPException(status_code=404, detail="Beneficiary not found")
    
    b_data = record.iloc[0].to_dict()

    # 2. Prepare Input for Model
    model_input = {
        'loan_repayment_status': int(b_data.get('loan_repayment_status', 0)),
        'loan_tenure_months': int(b_data.get('loan_tenure_months', 12)),
        'electricity_bill_paid_on_time': int(b_data.get('electricity_bill_paid_on_time', 0)),
        'mobile_recharge_frequency': int(b_data.get('mobile_recharge_frequency', 0)),
        'is_high_need': int(b_data.get('is_high_need', 0)),
        'age': int(b_data.get('age', 30)),
        'monthly_income': float(b_data.get('monthly_income', 0)),
        'employment_type': int(b_data.get('employment_type', 0))
    }

    # 3. Predict & Explain
    score = model.predict_score(model_input)
    risk_need = model.predict_risk_need(model_input)
    explanation = explainer.generate_explanation(model_input)
    
    shap_values, _ = explainer.get_shap_values(model_input)
    feature_impacts = {}
    if shap_values is not None:
        for i, col in enumerate(model.feature_columns):
             if i < len(shap_values):
                feature_impacts[col] = float(shap_values[i])
                
    recommendations = explainer._generate_recommendations(model_input, feature_impacts)

    # 4. Save Score to History CSV
    history_row = {
        'id': str(uuid.uuid4()),
        'beneficiary_id': beneficiary_id,
        'credit_score': score,
        'risk_category': risk_need,
        'explanation': explanation,
        'calculated_at': datetime.now().isoformat()
    }
    
    pd.DataFrame([history_row]).to_csv(SCORE_HISTORY_FILE, mode='a', header=not os.path.exists(SCORE_HISTORY_FILE), index=False)

    return ScoreResponse(
        score=score,
        risk_need_category=risk_need,
        explanation=explanation,
        recommendations=recommendations,
        feature_impacts=feature_impacts
    )

@app.post("/predict", response_model=ScoreResponse)
async def predict_stateless(
    request: PredictionRequest,
    model: ZenithScoreModel = Depends(get_model),
    explainer: ZenithExplainer = Depends(get_explainer)
):
    data = request.model_dump()
    
    score = model.predict_score(data)
    risk_need = model.predict_risk_need(data)
    explanation = explainer.generate_explanation(data)
    
    shap_values, _ = explainer.get_shap_values(data)
    feature_impacts = {}
    if shap_values is not None:
        for i, col in enumerate(model.feature_columns):
             if i < len(shap_values):
                feature_impacts[col] = float(shap_values[i])

    recommendations = explainer._generate_recommendations(data, feature_impacts)

    return ScoreResponse(
        score=score,
        risk_need_category=risk_need,
        explanation=explanation,
        recommendations=recommendations,
        feature_impacts=feature_impacts
    )

if __name__ == "__main__":
    import uvicorn
    # Clean start: Ensure files exist before running
    init_csv_files()
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)