"""
Zenith Credit Scoring Dashboard
Connected to Local Standalone Backend
"""

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List

# ============================================================================
# CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Zenith Credit Scoring",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Use localhost for local development
API_BASE_URL = "http://localhost:8000"

# ============================================================================
# API HELPERS
# ============================================================================

def get_all_beneficiaries():
    """Fetch list of beneficiaries"""
    try:
        response = requests.get(f"{API_BASE_URL}/beneficiaries/")
        if response.status_code == 200:
            return response.json()
        return []
    except Exception as e:
        st.error(f"Connection error: {e}")
        return []

def get_beneficiary_score_analysis(beneficiary_id: str):
    """
    Fetch raw data AND generate score analysis.
    This chains two API calls: Get Data -> Calculate Score
    """
    try:
        # 1. Get Score & Analysis
        payload = {"beneficiary_id": str(beneficiary_id), "triggered_by": "dashboard"}
        response = requests.post(f"{API_BASE_URL}/beneficiaries/{beneficiary_id}/score", json=payload)
        
        if response.status_code == 200:
            analysis = response.json()
            
            # 2. Get Raw Data (for context display)
            raw_response = requests.get(f"{API_BASE_URL}/beneficiaries/{beneficiary_id}")
            raw_data = raw_response.json() if raw_response.status_code == 200 else {}
            
            # Combine them
            return {**analysis, "features": raw_data}
        else:
            st.error(f"Analysis failed: {response.text}")
            return None
    except Exception as e:
        st.error(f"Connection error: {e}")
        return None

def simulate_prediction(current_features: Dict, changes: Dict):
    """
    Merge changes with current features and hit the stateless prediction endpoint.
    """
    try:
        # 1. Merge changes into current features
        simulation_data = current_features.copy()
        
        # Helper to safely update
        for key, value in changes.items():
            simulation_data[key] = value

        # Ensure required fields are present
        required_fields = [
            'loan_repayment_status', 'loan_tenure_months', 
            'electricity_bill_paid_on_time', 'mobile_recharge_frequency',
            'is_high_need', 'age', 'monthly_income', 'employment_type'
        ]
        
        # Filter to only send what the API expects
        clean_payload = {k: simulation_data.get(k, 0) for k in required_fields}
        
        # 2. Call Predict Endpoint
        response = requests.post(f"{API_BASE_URL}/predict", json=clean_payload)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Simulation failed: {response.text}")
            return None
            
    except Exception as e:
        st.error(f"Simulation connection error: {e}")
        return None

# ============================================================================
# VISUALIZATION COMPONENTS
# ============================================================================

def create_score_gauge(score: float):
    if score >= 750: color = "#51cf66"
    elif score >= 650: color = "#ffd43b"
    else: color = "#ff6b6b"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Credit Score"},
        gauge={
            'axis': {'range': [300, 900]},
            'bar': {'color': color},
            'steps': [
                {'range': [300, 650], 'color': '#ffe0e0'},
                {'range': [650, 750], 'color': '#fff4cc'},
                {'range': [750, 900], 'color': '#e0ffe0'}
            ]
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=20))
    return fig

def create_impact_chart(impacts: Dict[str, float]):
    if not impacts: return go.Figure()
    
    # Sort and take top 8
    sorted_items = sorted(impacts.items(), key=lambda x: abs(x[1]), reverse=True)[:8]
    df = pd.DataFrame(sorted_items, columns=['Feature', 'Impact'])
    
    colors = ['#51cf66' if x > 0 else '#ff6b6b' for x in df['Impact']]
    
    fig = go.Figure(go.Bar(
        y=df['Feature'], x=df['Impact'],
        orientation='h', marker=dict(color=colors),
        text=df['Impact'].round(3)
    ))
    
    fig.update_layout(
        title="Top Factors Influencing Score",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        yaxis={'categoryorder': 'total ascending'}
    )
    return fig

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    st.title("🎯 Zenith Credit Scoring")
    
    # Sidebar: Connect & Select
    with st.sidebar:
        st.header("Setup")
        try:
            health = requests.get(f"{API_BASE_URL}/health")
            if health.status_code != 200:
                st.warning("⚠️ Backend reachable but returned error.")
            else:
                st.success("✅ Backend Connected")
        except:
            st.error("❌ Backend Offline. Is uvicorn running?")
            st.stop()
            
        st.header("Select Beneficiary")
        beneficiaries = get_all_beneficiaries()
        
        if not beneficiaries:
            st.warning("No beneficiaries found in CSV.")
            st.stop()
            
        # --- FIXED DROPDOWN LOGIC ---
        # Only include beneficiaries with a valid ID to prevent crashes
        options = {}
        for b in beneficiaries:
            b_id = b.get('id')
            if b_id:  # Ensure ID is not None or Empty
                label = f"{str(b_id)[:8]}..."
                options[label] = b_id
        
        if not options:
            st.error("Beneficiary data exists but IDs are missing.")
            st.stop()

        selected_label = st.selectbox("Choose ID:", list(options.keys()))
        selected_id = options[selected_label]

    # Main Data Fetch
    data = get_beneficiary_score_analysis(selected_id)
    
    if not data:
        st.stop()
        
    features = data.get('features', {})
    
    # --- DASHBOARD TABS ---
    tab1, tab2 = st.tabs(["📊 Overview", "🎮 Simulator"])
    
    # TAB 1: OVERVIEW
    with tab1:
        # Metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Credit Score", f"{data['score']}")
        col2.metric("Risk Category", data['risk_need_category'])
        col3.metric("Income", f"${features.get('monthly_income', 0):,.0f}")
        
        st.divider()
        
        # Charts
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(create_score_gauge(data['score']), use_container_width=True)
        with c2:
            st.plotly_chart(create_impact_chart(data.get('feature_impacts', {})), use_container_width=True)
            
        # Explanation
        st.info(f"🧠 **AI Insight:** {data['explanation']}")
        
        # Raw Data Expander
        with st.expander("View Raw Feature Data"):
            st.json(features)

    # TAB 2: SIMULATOR
    with tab2:
        st.header("What-If Analysis")
        st.caption("Adjust sliders to see how changes affect the credit score.")
        
        col1, col2 = st.columns(2)
        
        changes = {}
        
        with col1:
            # Loan Repayment
            curr_repay = int(features.get('loan_repayment_status', 0) or 0)
            new_repay = st.radio("Loan Repayment Status", [0, 1], index=curr_repay, 
                               format_func=lambda x: "Bad History" if x==0 else "Good History")
            changes['loan_repayment_status'] = new_repay
            
            # Income
            curr_inc = float(features.get('monthly_income', 0) or 0)
            new_inc = st.slider("Monthly Income", 0.0, 100000.0, curr_inc, 1000.0)
            changes['monthly_income'] = new_inc

        with col2:
            # Bill Payment
            curr_bill = int(features.get('electricity_bill_paid_on_time', 0) or 0)
            new_bill = st.radio("Utility Bill Payment", [0, 1], index=curr_bill,
                              format_func=lambda x: "Late/Missed" if x==0 else "On Time")
            changes['electricity_bill_paid_on_time'] = new_bill
            
            # Mobile Recharge
            curr_mob = int(features.get('mobile_recharge_frequency', 0) or 0)
            new_mob = st.slider("Mobile Recharge Freq", 0, 10, curr_mob)
            changes['mobile_recharge_frequency'] = new_mob

        # Simulation Button
        if st.button("🚀 Simulate New Score", type="primary"):
            sim_result = simulate_prediction(features, changes)
            
            if sim_result:
                st.divider()
                sc1, sc2, sc3 = st.columns(3)
                
                diff = sim_result['score'] - data['score']
                
                sc1.metric("Current Score", data['score'])
                sc2.metric("Projected Score", sim_result['score'], delta=diff)
                sc3.metric("New Risk Level", sim_result['risk_need_category'])
                
                st.success(f"**AI Recommendation:** {sim_result['explanation']}")
                
                if sim_result['recommendations']:
                    st.write("### 💡 Specific Tips:")
                    for rec in sim_result['recommendations']:
                        st.markdown(f"- {rec}")

if __name__ == "__main__":
    main()