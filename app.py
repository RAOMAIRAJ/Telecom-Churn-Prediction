import streamlit as st
import pandas as pd
import numpy as np
import joblib

@st.cache_resource
def load_models():
    xgb_model = joblib.load('models/churn_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    model_columns = joblib.load('models/model_columns.pkl')
    return xgb_model, scaler, model_columns

xgb_model, scaler, model_columns = load_models()

st.title("📡 Telecom Customer Churn Predictor")
st.markdown("### Predict if a customer is likely to leave the network!")
st.sidebar.header("Customer Details")

tenure = st.sidebar.slider("Tenure (Months)", 0, 72, 12)
monthly_charges = st.sidebar.number_input("Monthly Bill ($)", 18.0, 120.0, 70.0)
total_charges = st.sidebar.number_input("Total Charges ($)", 18.0, 8000.0, 800.0)
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
paperless = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
payment = st.sidebar.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])

if st.sidebar.button("Predict Churn"):
    input_dict = {
        'gender': 'Male', 'SeniorCitizen': 0, 'Partner': 'No', 'Dependents': 'No',
        'tenure': tenure, 'PhoneService': 'Yes', 'MultipleLines': 'No',
        'InternetService': internet, 'OnlineSecurity': 'No', 'OnlineBackup': 'No',
        'DeviceProtection': 'No', 'TechSupport': tech_support, 'StreamingTV': 'No',
        'StreamingMovies': 'No', 'Contract': contract, 'PaperlessBilling': paperless,
        'PaymentMethod': payment, 'MonthlyCharges': monthly_charges, 'TotalCharges': total_charges
    }
    # Initialize dataframe with exactly matching model columns (all zeros)
    df_final = pd.DataFrame(columns=model_columns)
    df_final.loc[0] = 0
    
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    
    # Populate input values directly into the correct dummy columns
    for key, val in input_dict.items():
        if key in num_cols:
            df_final.loc[0, key] = val
        else:
            dummy_col = f"{key}_{val}"
            if dummy_col in model_columns:
                df_final.loc[0, dummy_col] = 1
                
    # Scale numerical columns
    df_final[num_cols] = scaler.transform(df_final[num_cols])
    prediction = xgb_model.predict(df_final)[0]
    probability = xgb_model.predict_proba(df_final)[0][1] * 100
    
    st.subheader("Prediction Result")
    if prediction == 1:
        st.error(f"⚠️ HIGH RISK: The customer is likely to CHURN! ({probability:.2f}% probability)")
        st.markdown("👉 **Action:** Call the customer immediately and offer a retention discount!")
    else:
        st.success(f"✅ LOW RISK: The customer is likely to STAY. ({probability:.2f}% probability to churn)")
        st.markdown("👉 **Action:** No immediate action required. Customer is loyal.")

st.markdown("---")
st.markdown("*Built with Python, XGBoost, and Streamlit*")
