import joblib
import pandas as pd
import numpy as np
import tensorflow as tf

# 1. LOAD MODEL & ARTIFACTS
print("Loading artifacts...")
try:
    model = tf.keras.models.load_model("dl_model.keras")
    encoders = joblib.load("dl_encoders.pkl")
    scaler = joblib.load("dl_scaler.pkl")
    print("Model and artifacts loaded successfully.")
except Exception as e:
    print(f"Error loading model/artifacts: {e}")
    print("Ensure you ran 'train_deep_learning.py' first.")
    exit()

# 2. DEFINE NEW TRANSACTION
# This is a sample FRAUD transaction based on the patterns we generated
new_transaction = {
    'tx_num': 'TXN_TEST_999', 
    'sndr_acct': 'ACC_12345',
    'rcvr_acct': 'ACC_67890',
    'date': '2025-12-31',
    'amt_usd': 4500.00,        # High amount
    'is_tangible': 'FALSE',     # Intangible
    'tx_type': 'Wire', 
    'time_of_day': '03:15',
    'sender_ip_country': 'US',
    'receiver_ip_country': 'US',
    'device_id': 'DEV_5555',
    'device_fingerprint_anomaly': 'TRUE', # Anomaly
    'velocity_24h': 20,         # High velocity
    'distance_from_home_ip': 5000, # Far away
    'is_weekend': 'FALSE',
    'avg_tx_amt_30d': 50.00,    # Low history
    'failed_login_attempts_prior': 5, # Frequent failures
    'account_age_days': 10,     # New account
    'beneficiary_is_new': 'TRUE',
    'tx_currency': 'USD',
    'mcc_risk_score': 5         # High risk
}

print("\n--- Analysing Transaction ---")
print(new_transaction)

# 3. PREPROCESS
# Convert to DataFrame
df = pd.DataFrame([new_transaction])

# Apply Encoders
for col, le in encoders.items():
    if col in df.columns:
        try:
             df[col] = le.transform(df[col].astype(str))
        except ValueError as e:
            # Handle unseen labels by defaulting to class 0
            print(f"Warning: Unseen label in column '{col}'. Defaulting to 0.")
            df[col] = 0

# Load feature names to ensure correct order
try:
    original_features = joblib.load("dl_features.pkl")
    # Reindex dataframe to match training order
    X_new = df[original_features]
except Exception as e:
    print(f"Warning: Could not load dl_features.pkl. Fallback to manual drop (Risky). Error: {e}")
    # Drop unused columns matching training (Fallback)
    X_new = df.drop(['is_fraud', 'tx_num', 'check_fraud', 'sndr_acct', 'rcvr_acct', 'date'], axis=1, errors='ignore')

# Scale Features
X_scaled = scaler.transform(X_new)

# 4. PREDICT
# Sigmoid output is a probability between 0 and 1
probability = model.predict(X_scaled)[0][0]

print("\n--- Deep Learning Prediction ---")
print(f"Fraud Probability Score: {probability:.8f}")

if probability > 0.5:
    print(f"🚨 FRAUD DETECTED! (Confidence: {probability:.2%})")
else:
    print(f"✅ Transaction Safe. (Fraud Probability: {probability:.2%})")
