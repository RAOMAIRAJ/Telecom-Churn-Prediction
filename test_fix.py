import pandas as pd
import joblib

xgb_model = joblib.load('models/churn_model.pkl')
scaler = joblib.load('models/scaler.pkl')
model_columns = joblib.load('models/model_columns.pkl')

input_dict = {
    'gender': 'Male', 'SeniorCitizen': 0, 'Partner': 'No', 'Dependents': 'No',
    'tenure': 1, 'PhoneService': 'Yes', 'MultipleLines': 'No',
    'InternetService': 'Fiber optic', 'OnlineSecurity': 'No', 'OnlineBackup': 'No',
    'DeviceProtection': 'No', 'TechSupport': 'No', 'StreamingTV': 'No',
    'StreamingMovies': 'No', 'Contract': 'Month-to-month', 'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check', 'MonthlyCharges': 80.0, 'TotalCharges': 80.0
}

df_final = pd.DataFrame(columns=model_columns)
df_final.loc[0] = 0

num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

for key, val in input_dict.items():
    if key in num_cols:
        df_final.loc[0, key] = val
    else:
        dummy_col = f"{key}_{val}"
        if dummy_col in model_columns:
            df_final.loc[0, dummy_col] = 1
            
df_final[num_cols] = scaler.transform(df_final[num_cols])
probability = xgb_model.predict_proba(df_final)[0][1] * 100

print(f"Probability of churn: {probability:.2f}%")
