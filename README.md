# Fraud Detection System

A Deep Learning-based system to detect fraudulent financial transactions. It includes a synthetic data generator, a neural network training pipeline, and a web interface for real-time inference.

## 🚀 Features
- **Synthetic Data Generation**: Creates realistic transaction datasets with specific fraud patterns (high velocity, new beneficiaries, etc.).
- **Deep Learning Model**: Uses TensorFlow/Keras (Dense Neural Network) to learn complex fraud signals.
- **Web Interface**: A Flask-based UI to manually inspect transactions and get probability scores.

## 🛠️ Setup

1.  **Clone the repository**
2.  **Create a virtual environment**:
    ```bash
    python -m venv .venv
    # Windows:
    .\.venv\Scripts\Activate.ps1
    # Mac/Linux:
    source .venv/bin/activate
    ```
3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🏃 Usage

### 1. Generate Data (Optional)
The project works with `transactions_100k.csv`. To regenerate it:
```bash
python generate_large_dataset.py
```

### 2. Train Model
Trains the Neural Network and saves artifacts (`dl_model.keras`, `*.pkl`):
```bash
python train_deep_learning.py
```

### 3. Run Web UI
Starts the local web server at `http://127.0.0.1:5000`:
```bash
python app.py
```

### 4. Run CLI Prediction (Testing)
To test a specific hardcoded case via script:
```bash
python predict_deep_learning.py
```

## 🧪 Fraud Patterns
The model is trained to detect specific "High Risk" behaviors, such as:
- **High Amounts** (e.g., >$4,000) with **High Distance** from home IP.
- **Device Anomalies** (Fingerprint mismatch) combined with **Velocity** spikes.
- **New Beneficiaries** on **New Accounts**.

## 📂 Project Structure
- `app.py`: Flask Web Server.
- `train_deep_learning.py`: Model training script.
- `generate_large_dataset.py`: Data generation script.
- `templates/`: HTML files for the Web UI.
- `requirements.txt`: Python dependencies.
