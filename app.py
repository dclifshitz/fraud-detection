from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf

app = Flask(__name__)

# Load Model & Artifacts
try:
    print("Loading model artifacts...")
    model = tf.keras.models.load_model("dl_model.keras")
    encoders = joblib.load("dl_encoders.pkl")
    scaler = joblib.load("dl_scaler.pkl")
    print("Artifacts loaded.")
except Exception as e:
    print(f"Error loading artifacts: {e}")
    print("Please run 'train_deep_learning.py' first.")
    exit()

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Load feature names (CRITICAL FIX)
        try:
            original_features = joblib.load("dl_features.pkl")
        except:
             return "Error: dl_features.pkl not found. Please re-run train_deep_learning.py."

        # Extract features from form
        data = {
            'amt_usd': float(request.form['amt_usd']),
            'is_tangible': request.form['is_tangible'].title(), # Fix: Encoders expect 'True' not 'TRUE'
            'tx_type': request.form['tx_type'],
            'time_of_day': request.form['time_of_day'],
            'sender_ip_country': request.form['sender_ip_country'],
            'receiver_ip_country': request.form['receiver_ip_country'],
            'device_id': request.form['device_id'],
            'device_fingerprint_anomaly': request.form['device_fingerprint_anomaly'].title(), # Fix casing
            'velocity_24h': int(request.form['velocity_24h']),
            'distance_from_home_ip': int(request.form['distance_from_home_ip']),
            'is_weekend': request.form['is_weekend'].title(), # Fix casing
            'avg_tx_amt_30d': float(request.form['avg_tx_amt_30d']),
            'failed_login_attempts_prior': int(request.form['failed_login_attempts_prior']),
            'account_age_days': int(request.form['account_age_days']),
            'beneficiary_is_new': request.form['beneficiary_is_new'].title(), # Fix casing
            'tx_currency': request.form['tx_currency'],
            'mcc_risk_score': int(request.form['mcc_risk_score']),
        }
        
        # Create DataFrame
        df = pd.DataFrame([data])
        
        # Apply Encoders
        for col, le in encoders.items():
            if col in df.columns:
                try:
                    df[col] = le.transform(df[col].astype(str))
                except ValueError:
                    # Handle unseen label
                    df[col] = 0
        
        # Reorder DataFrame columns to EXACTLY match training order
        # This fixes the issue where scaler received wrong column order
        df = df[original_features]
        
        # Scaling
        # Scaler expects array of shape (1, n_features)
        feature_vector = scaler.transform(df)
        
        # Prediction
        prob = model.predict(feature_vector)[0][0]
        
        result_text = "Probably Fraud" if prob > 0.5 else "Probably Kosher"
        result_class = "fraud" if prob > 0.5 else "safe"
        confidence = f"{prob:.2%}" if prob > 0.5 else f"{(1-prob):.2%}"
        
        return render_template("index.html", 
                               result=result_text, 
                               confidence=confidence, 
                               result_class=result_class,
                               form_data=request.form) # Pass back data to repopulate form
                               
    except Exception as e:
        import traceback
        return f"Error: {e} <br> {traceback.format_exc()}"

if __name__ == "__main__":
    app.run(debug=True)
