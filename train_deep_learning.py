import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

print("TensorFlow Version:", tf.__version__)

# 1. LOAD DATA
DATA_FILE = 'transactions_100k.csv'
print(f"Loading {DATA_FILE}...")
df = pd.read_csv(DATA_FILE)

# 2. PREPROCESSING
print("Preprocessing...")

# A. Encoder (Categorical -> Numbers)
# For DL, typically we use One-Hot Encoding or Embeddings for high cardinality, 
# but for this simple demo, LabelEncoding + Scaling is a "quick and dirty" way that works reasonably well.
categorical_cols = df.select_dtypes(include=['object', 'bool']).columns
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# B. Features (X) & Target (y)
# Dropping columns that are likely noise or high cardinality identifiers as requested
X = df.drop(['is_fraud', 'tx_num', 'check_fraud', 'sndr_acct', 'rcvr_acct', 'date'], axis=1, errors='ignore') 

y = df['is_fraud']

# C. Scaling (Numerical -> Standard Range)
# Neural Networks struggle with values like 2025 vs 0.01. Scaling is mandatory.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. SPLIT
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 4. BUILD MODEL
print("Building Model...")
model = tf.keras.models.Sequential([
    # Input Layer implicitly defined by first Dense layer shape or can use Input(shape=(X_train.shape[1],))
    tf.keras.layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dropout(0.3), # Prevent overfitting
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid') # Binary Classification (0 or 1)
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# 5. TRAIN
print("Starting Training...")
history = model.fit(X_train, y_train, 
                    epochs=5, 
                    batch_size=32, 
                    validation_split=0.1,
                    verbose=1)

# 6. EVALUATE
print("\nEvaluating on Test Set...")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Predictions
y_pred_probs = model.predict(X_test)
y_pred = (y_pred_probs > 0.5).astype(int)

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred))

print("--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

# ==========================================
# 7. SAVE ARTIFACTS
# ==========================================
import joblib

print("\nSaving artifacts...")
model.save("dl_model.keras")
joblib.dump(encoders, "dl_encoders.pkl")
joblib.dump(scaler, "dl_scaler.pkl")
joblib.dump(X.columns.tolist(), "dl_features.pkl")
print("Saved dl_model.keras, dl_encoders.pkl, dl_scaler.pkl, dl_features.pkl")

